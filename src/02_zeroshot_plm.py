"""Zero-shot cholesterol hotspot prediction using ESM-2 (8M & 150M) and sequence motif baselines,
plus caching per-residue ESM-2 embeddings and attention statistics for downstream probing/finetuning."""

import json
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer, EsmForMaskedLM

OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"
EMB_DIR = os.path.join(OUT_DIR, "embeddings")

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
HYDRO_SET = set("LIVFWYAM")
STEROL_SET = set("LIVFWY")
POLAR_CHG_SET = set("DENQKRST")
AROM_SET = set("WYF")


def find_motif_masks(seq):
    """Return binary and smoothed CRAC / CARC motif masks."""
    n = len(seq)
    crac = np.zeros(n, dtype=np.float32)
    carc = np.zeros(n, dtype=np.float32)
    for m in re.finditer(r"(?=([LV].{1,5}Y.{1,5}[KR]))", seq):
        s, e = m.start(1), m.end(1)
        crac[s:e] = 1.0
    for m in re.finditer(r"(?=([KR].{1,5}[YF].{1,5}[LV]))", seq):
        s, e = m.start(1), m.end(1)
        carc[s:e] = 1.0
    union = np.maximum(crac, carc)
    # Smooth window (sigma=2) for proximity scoring
    idx = np.arange(n)
    if union.sum() > 0:
        pos = idx[union > 0]
        dist = np.min(np.abs(idx[:, None] - pos[None, :]), axis=1)
        smooth = np.exp(-(dist ** 2) / (2.0 * 2.5 ** 2))
    else:
        smooth = np.zeros(n, dtype=np.float32)
    return crac, carc, union, smooth.astype(np.float32)


def seq_baselines(seq):
    """Compute sequence-only biophysical and motif scores."""
    n = len(seq)
    kd = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    # 19-aa sliding window hydrophobicity (TM helix proxy)
    w = 9
    tm_kd = np.array([kd[max(0, i - w):min(n, i + w + 1)].mean() for i in range(n)], dtype=np.float32)
    # Local 5-aa sterol-residue density
    sterol_aa = np.array([1.0 if a in STEROL_SET else 0.0 for a in seq], dtype=np.float32)
    sterol_win = np.array([sterol_aa[max(0, i - 2):min(n, i + 3)].mean() for i in range(n)], dtype=np.float32)
    crac, carc, union, union_smooth = find_motif_masks(seq)
    return {
        "Seq_CRAC": crac,
        "Seq_CARC": carc,
        "Seq_CRAC_CARC": union,
        "Seq_CRAC_CARC_smooth": union_smooth,
        "Seq_KyteDoolittle_TM19": tm_kd,
        "Seq_SterolAA_5aa": sterol_win,
    }


def extract_esm_features(model, tokenizer, seq, aa_token_ids, compute_strided_mlm=False, stride=15):
    """Run ESM-2 forward pass, returning hidden state, MLM probs, and attention summaries."""
    inp = tokenizer(seq, return_tensors="pt")
    input_ids = inp["input_ids"]
    L = len(seq)

    with torch.no_grad():
        out = model(**inp, output_hidden_states=True, output_attentions=True)

    # Last hidden state excluding <cls> and <eos>
    emb = out.hidden_states[-1][0, 1:L + 1].cpu().numpy().astype(np.float32)

    # Unmasked MLM probs over 20 canonical AAs
    logits = out.logits[0, 1:L + 1]  # (L, V)
    probs_all = torch.softmax(logits, dim=-1)
    aa_idx_list = [aa_token_ids[a] for a in "ACDEFGHIKLMNPQRSTVWY"]
    aa_probs_unmasked = probs_all[:, aa_idx_list].cpu().numpy().astype(np.float32)
    # Renormalize over 20 canonical AAs
    aa_probs_unmasked /= np.clip(aa_probs_unmasked.sum(axis=1, keepdims=True), 1e-8, None)

    # True strided masked-marginal probabilities (masks every `stride`-th residue at once)
    aa_probs_masked = None
    if compute_strided_mlm:
        mask_id = tokenizer.mask_token_id
        aa_probs_masked = np.zeros_like(aa_probs_unmasked)
        # Batch all stride offsets together
        batch_ids = []
        offset_positions = []
        for offset in range(stride):
            pos = list(range(offset, L, stride))
            if not pos:
                continue
            masked = input_ids.clone()
            for p in pos:
                masked[0, p + 1] = mask_id
            batch_ids.append(masked[0])
            offset_positions.append(pos)
        batch_tensor = torch.stack(batch_ids, dim=0)
        with torch.no_grad():
            m_logits = model(input_ids=batch_tensor).logits  # (B, L+2, V)
        m_probs = torch.softmax(m_logits, dim=-1)
        for b_idx, pos in enumerate(offset_positions):
            for p in pos:
                vec = m_probs[b_idx, p + 1, aa_idx_list].cpu().numpy()
                aa_probs_masked[p] = vec / np.clip(vec.sum(), 1e-8, None)

    # Attention summaries from last 2 layers (long-range |i-j| >= 6)
    # out.attentions is tuple of n_layers tensors of shape (1, n_heads, L+2, L+2)
    last_attn = torch.stack([a[0, :, 1:L + 1, 1:L + 1] for a in out.attentions[-2:]], dim=0)  # (2, H, L, L)
    attn_mean = last_attn.mean(dim=(0, 1)).cpu().numpy()  # (L, L)
    attn_max = last_attn.amax(dim=(0, 1)).cpu().numpy()   # (L, L)

    idx = np.arange(L)
    lr_mask = (np.abs(idx[:, None] - idx[None, :]) >= 6).astype(np.float32)
    attn_lr_mean = attn_mean * lr_mask
    attn_lr_max = attn_max * lr_mask

    # Symmetrized long-range attention degree & aromatic-anchor attention
    lr_deg = attn_lr_mean.sum(axis=0) + attn_lr_mean.sum(axis=1)
    lr_peak = np.maximum(attn_lr_max.max(axis=0), attn_lr_max.max(axis=1))
    arom_vec = np.array([1.0 if a in AROM_SET else 0.0 for a in seq], dtype=np.float32)
    sterol_vec = np.array([1.0 if a in STEROL_SET else 0.0 for a in seq], dtype=np.float32)
    attn_to_arom = (attn_lr_mean @ arom_vec) + (arom_vec @ attn_lr_mean)
    attn_to_sterol = (attn_lr_mean @ sterol_vec) + (sterol_vec @ attn_lr_mean)

    return {
        "emb": emb,
        "aa_probs_unmasked": aa_probs_unmasked,
        "aa_probs_masked": aa_probs_masked,
        "lr_deg": lr_deg.astype(np.float32),
        "lr_peak": lr_peak.astype(np.float32),
        "attn_to_arom": attn_to_arom.astype(np.float32),
        "attn_to_sterol": attn_to_sterol.astype(np.float32),
    }


def compute_esm_zeroshot_scores(seq, feat, prefix="ESM"):
    """Convert ESM-2 MLM probs, attention, and embeddings into zero-shot scores."""
    aa_order = "ACDEFGHIKLMNPQRSTVWY"
    aa_pos = {a: i for i, a in enumerate(aa_order)}

    probs = feat["aa_probs_masked"] if feat["aa_probs_masked"] is not None else feat["aa_probs_unmasked"]
    hydro_idx = [aa_pos[a] for a in HYDRO_SET]
    sterol_idx = [aa_pos[a] for a in STEROL_SET]
    polar_idx = [aa_pos[a] for a in POLAR_CHG_SET]
    arom_idx = [aa_pos[a] for a in AROM_SET]

    p_hydro = probs[:, hydro_idx].sum(axis=1)
    p_sterol = probs[:, sterol_idx].sum(axis=1)
    p_polar = probs[:, polar_idx].sum(axis=1)
    p_arom = probs[:, arom_idx].sum(axis=1)

    sterol_logodds = np.log((p_sterol + 1e-5) / (p_polar + 1e-5))
    # Smooth along local 3-aa helical neighborhood (i-1, i, i+1) vs single residue
    L = len(seq)
    sterol_lo_win3 = np.array([sterol_logodds[max(0, i - 1):min(L, i + 2)].mean() for i in range(L)], dtype=np.float32)

    # Evolutionary conservation (negative normalized entropy) & WT log-prob
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=1)
    cons = (np.log(20.0) - entropy).astype(np.float32)
    wt_prob = np.array([probs[i, aa_pos[a]] if a in aa_pos else 0.05 for i, a in enumerate(seq)], dtype=np.float32)
    wt_logp = np.log(np.clip(wt_prob, 1e-8, 1.0)).astype(np.float32)

    # Combined zero-shot biophysical + evolutionary constraint score (z-scored within protein)
    def znorm(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    sterol_x_cons = znorm(sterol_logodds) + 0.5 * znorm(cons)
    hydro_x_attn = znorm(sterol_logodds) + 0.3 * znorm(feat["attn_to_sterol"])

    # Zero-shot CRAC/CARC embedding similarity: cosine sim to canonical CRAC/CARC aromatic-aliphatic positions
    emb = feat["emb"]
    emb_norm = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    _, _, union, _ = find_motif_masks(seq)
    anchor_mask = (union > 0) & np.array([a in STEROL_SET for a in seq])
    if anchor_mask.sum() > 0:
        proto = emb_norm[anchor_mask].mean(axis=0)
        proto /= np.clip(np.linalg.norm(proto), 1e-8, None)
        emb_motif_sim = emb_norm @ proto
    else:
        emb_motif_sim = np.zeros(L, dtype=np.float32)

    return {
        f"{prefix}_MLM_Hydrophobic": p_hydro.astype(np.float32),
        f"{prefix}_MLM_SterolLogOdds": sterol_logodds.astype(np.float32),
        f"{prefix}_MLM_SterolLO_win3": sterol_lo_win3,
        f"{prefix}_MLM_Aromatic": p_arom.astype(np.float32),
        f"{prefix}_MLM_Conservation": cons,
        f"{prefix}_MLM_WTLogProb": wt_logp,
        f"{prefix}_MLM_Sterol_x_Cons": sterol_x_cons.astype(np.float32),
        f"{prefix}_Attn_LR_Degree": feat["lr_deg"],
        f"{prefix}_Attn_LR_Peak": feat["lr_peak"],
        f"{prefix}_Attn_to_Arom": feat["attn_to_arom"],
        f"{prefix}_Attn_to_Sterol": feat["attn_to_sterol"],
        f"{prefix}_Hydro_x_Attn": hydro_x_attn.astype(np.float32),
        f"{prefix}_Emb_MotifSim": emb_motif_sim.astype(np.float32),
    }


def eval_scores(y_true, scores_dict, protein_slices=None):
    """Compute pooled ROC-AUC, PR-AUC, Top-25 per-protein recall, and mean per-protein AUC."""
    results = {}
    for name, s in scores_dict.items():
        auc = float(roc_auc_score(y_true, s))
        ap = float(average_precision_score(y_true, s))
        res = {"roc_auc": round(auc, 4), "pr_auc": round(ap, 4)}
        if protein_slices is not None:
            per_aucs, top25_rec = [], []
            for start, end in protein_slices:
                yt = y_true[start:end]
                sc = s[start:end]
                if yt.sum() > 0 and yt.sum() < len(yt):
                    per_aucs.append(roc_auc_score(yt, sc))
                    top_idx = np.argsort(-sc)[:25]
                    top25_rec.append(yt[top_idx].sum() / yt.sum())
            res["mean_prot_auc"] = round(float(np.mean(per_aucs)), 4)
            res["top25_recall"] = round(float(np.mean(top25_rec)), 4)
        results[name] = res
    return results


def main():
    os.makedirs(EMB_DIR, exist_ok=True)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))

    models_cfg = [
        ("esm2_8m", "facebook/esm2_t6_8M_UR50D", True, 12),
        ("esm2_150m", "facebook/esm2_t30_150M_UR50D", False, 15),
    ]

    all_zs_atlas = {}
    all_zs_7fee = {}
    all_zs_sert = {}

    # Sequence-only baselines
    atlas_seq_scores = {k: [] for k in seq_baselines(atlas[0]["sequence"]).keys()}
    for rec in atlas:
        sb = seq_baselines(rec["sequence"])
        for k, v in sb.items():
            atlas_seq_scores[k].append(v)
    for k in atlas_seq_scores:
        all_zs_atlas[k] = np.concatenate(atlas_seq_scores[k])

    all_zs_7fee.update(seq_baselines(champ_7fee["sequence"]))
    all_zs_sert.update(seq_baselines(sert["seq_7lia"]))

    for tag, model_name, do_strided_atlas, stride in models_cfg:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        mod = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True, attn_implementation="eager")
        mod.eval()
        aa_token_ids = {a: tok.convert_tokens_to_ids(a) for a in "ACDEFGHIKLMNPQRSTVWY"}
        print(f"\nLoaded {model_name} in {time.time()-t0:.2f}s")

        # 1. Atlas 55 GPCRs
        t1 = time.time()
        atlas_embs = {}
        atlas_meta_feats = {}
        zs_accum = None
        for i, rec in enumerate(atlas):
            feat = extract_esm_features(
                mod, tok, rec["sequence"], aa_token_ids,
                compute_strided_mlm=do_strided_atlas, stride=stride
            )
            atlas_embs[rec["pdb_id"]] = feat["emb"]
            atlas_meta_feats[rec["pdb_id"]] = np.column_stack([
                feat["lr_deg"], feat["lr_peak"], feat["attn_to_arom"], feat["attn_to_sterol"]
            ])
            zs = compute_esm_zeroshot_scores(rec["sequence"], feat, prefix=tag)
            if zs_accum is None:
                zs_accum = {k: [] for k in zs}
            for k, v in zs.items():
                zs_accum[k].append(v)
        for k, v_list in zs_accum.items():
            all_zs_atlas[k] = np.concatenate(v_list)
        np.savez_compressed(os.path.join(EMB_DIR, f"atlas_{tag}.npz"), **atlas_embs)
        np.savez_compressed(os.path.join(EMB_DIR, f"atlas_{tag}_attn.npz"), **atlas_meta_feats)
        print(f"Processed 55 GPCRs ({tag}) in {time.time()-t1:.1f}s")

        # 2. CHAMP 7FEE (exact residue-by-residue masked MLM via stride=len? Use stride=10 for speed + exact on 150M!)
        # For 7FEE (290 aa) and SERT 7LIA (539 aa), stride=10 on 8M and stride=15 on 150M gives true masked marginals cleanly!
        feat_7fee = extract_esm_features(
            mod, tok, champ_7fee["sequence"], aa_token_ids,
            compute_strided_mlm=True, stride=15
        )
        np.savez_compressed(
            os.path.join(EMB_DIR, f"7fee_{tag}.npz"),
            emb=feat_7fee["emb"],
            aa_probs_masked=feat_7fee["aa_probs_masked"],
            attn_feats=np.column_stack([
                feat_7fee["lr_deg"], feat_7fee["lr_peak"], feat_7fee["attn_to_arom"], feat_7fee["attn_to_sterol"]
            ]),
        )
        all_zs_7fee.update(compute_esm_zeroshot_scores(champ_7fee["sequence"], feat_7fee, prefix=tag))

        # 3. SERT 7LIA + full UniProt P31645
        feat_sert = extract_esm_features(
            mod, tok, sert["seq_7lia"], aa_token_ids,
            compute_strided_mlm=True, stride=18
        )
        np.savez_compressed(
            os.path.join(EMB_DIR, f"sert_7lia_{tag}.npz"),
            emb=feat_sert["emb"],
            aa_probs_masked=feat_sert["aa_probs_masked"],
            attn_feats=np.column_stack([
                feat_sert["lr_deg"], feat_sert["lr_peak"], feat_sert["attn_to_arom"], feat_sert["attn_to_sterol"]
            ]),
        )
        all_zs_sert.update(compute_esm_zeroshot_scores(sert["seq_7lia"], feat_sert, prefix=tag))

        feat_sert_wt = extract_esm_features(
            mod, tok, sert["uniprot_seq"], aa_token_ids,
            compute_strided_mlm=False
        )
        np.savez_compressed(os.path.join(EMB_DIR, f"sert_wt_{tag}.npz"), emb=feat_sert_wt["emb"])

    # Evaluate zero-shot performance on all three benchmarks
    y_atlas = np.array([y for r in atlas for y in r["labels"]], dtype=np.int32)
    slices = []
    pos = 0
    for r in atlas:
        slices.append((pos, pos + r["n_res"]))
        pos += r["n_res"]

    res_atlas = eval_scores(y_atlas, all_zs_atlas, slices)
    y_7fee = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    res_7fee = eval_scores(y_7fee, all_zs_7fee)
    # Add Spearman correlation with continuous CHAMP MD contact duration (ps)
    ps_7fee = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
    for k, s in all_zs_7fee.items():
        rho, pval = spearmanr(s, ps_7fee)
        res_7fee[k]["spearman_ps"] = round(float(rho), 4)
        res_7fee[k]["spearman_p"] = float(f"{pval:.2e}")
        top25 = np.argsort(-s)[:25]
        res_7fee[k]["top25_recall"] = round(float(y_7fee[top25].sum() / y_7fee.sum()), 4)

    y_sert = np.array(sert["labels_7lia"], dtype=np.int32)
    res_sert = eval_scores(y_sert, all_zs_sert)
    for k, s in all_zs_sert.items():
        top30 = np.argsort(-s)[:30]
        res_sert[k]["top30_recall"] = round(float(y_sert[top30].sum() / y_sert.sum()), 4)

    summary = {
        "atlas_55_gpcrs": res_atlas,
        "champ_7fee": res_7fee,
        "sert_7lia": res_sert,
    }
    with open(os.path.join(OUT_DIR, "zeroshot_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(os.path.join(OUT_DIR, "zeroshot_scores_7fee.npz"), **all_zs_7fee)
    np.savez_compressed(os.path.join(OUT_DIR, "zeroshot_scores_sert.npz"), **all_zs_sert)
    np.savez_compressed(os.path.join(OUT_DIR, "zeroshot_scores_atlas.npz"), **all_zs_atlas)

    print("\n=== ZERO-SHOT RESULTS: 55 GPCRs (GPCRCholesterolAtlas, base rate 7.15%) ===")
    for k, v in sorted(res_atlas.items(), key=lambda x: -x[1]["roc_auc"]):
        print(f"  {k:28s} | ROC-AUC={v['roc_auc']:.4f} | PR-AUC={v['pr_auc']:.4f} | MeanProtAUC={v['mean_prot_auc']:.4f} | Top25Rec={v['top25_recall']:.4f}")

    print("\n=== ZERO-SHOT RESULTS: CB1 7FEE (CHAMP 22 outliers, base rate 7.59%) ===")
    for k, v in sorted(res_7fee.items(), key=lambda x: -x[1]["roc_auc"])[:12]:
        print(f"  {k:28s} | ROC-AUC={v['roc_auc']:.4f} | PR-AUC={v['pr_auc']:.4f} | Top25Rec={v['top25_recall']:.4f} | Spearman_ps={v['spearman_ps']:.4f}")

    print("\n=== ZERO-SHOT RESULTS: SERT 7LIA (17 xtal CHOL1+CHOL3, base rate 3.15%) ===")
    for k, v in sorted(res_sert.items(), key=lambda x: -x[1]["roc_auc"])[:12]:
        print(f"  {k:28s} | ROC-AUC={v['roc_auc']:.4f} | PR-AUC={v['pr_auc']:.4f} | Top30Rec={v['top30_recall']:.4f}")


if __name__ == "__main__":
    main()
