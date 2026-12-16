"""Control #3: Full-length WT UniProt GPCR deduplicated benchmark (35 unique receptors) and
Non-GPCR multi-pass TM cholesterol-bound expansion (23 proteins, <40% seq id) + SERT OOD test."""

import argparse
import copy
import gc
import json
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmModel, T5EncoderModel, T5Tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

STEROL_SET = set("LIVFWY")
POLAR_CHG_SET = set("DENQKRST")
NON_CLASS_A_GPCRS = {"P56726", "P34998", "Q9UBS5"}  # Smoothened, CRHR1, GABAB1


def deduplicate_gpcr_uniprot(records):
    """Merge PDB structures sharing the same UniProt ID (union labels & mapped masks)."""
    by_up = {}
    for r in records:
        u = r["uniprot_id"]
        if u not in by_up:
            by_up[u] = {
                "pdb_id": u,
                "uniprot_id": u,
                "pdb_list": [r["pdb_id"]],
                "superfamily": r["superfamily"],
                "family": r["family"],
                "super_fold": r["super_fold"],
                "sequence": r["sequence"],
                "labels": list(r["labels"]),
                "mapped_mask": list(r["mapped_mask"]),
            }
        else:
            by_up[u]["pdb_list"].append(r["pdb_id"])
            for i in range(len(r["labels"])):
                by_up[u]["labels"][i] = max(by_up[u]["labels"][i], r["labels"][i])
                by_up[u]["mapped_mask"][i] = max(by_up[u]["mapped_mask"][i], r["mapped_mask"][i])
    out = list(by_up.values())
    for r in out:
        r["n_res"] = len(r["sequence"])
        r["n_pos"] = sum(r["labels"])
    return out


class TokenHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TopT5Finetuner(nn.Module):
    def __init__(self, t5_model, start_block):
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in t5_model.encoder.block[start_block:]])
        self.final_ln = copy.deepcopy(t5_model.encoder.final_layer_norm)
        self.rel_attn_bias = copy.deepcopy(t5_model.encoder.block[0].layer[0].SelfAttention)
        for p in self.rel_attn_bias.parameters():
            p.requires_grad = False
        self.get_ext = t5_model.get_extended_attention_mask
        self.head = TokenHead(t5_model.config.d_model, dropout=0.35)

    def forward(self, h, attn_mask):
        B, T = attn_mask.shape
        ext_mask = self.get_ext(attn_mask, (B, T))
        pb = self.rel_attn_bias.compute_bias(T, T, device=h.device) + ext_mask
        for blk in self.blocks:
            h = blk(h, attention_mask=ext_mask, position_bias=pb)[0]
        h = self.final_ln(h)
        return self.head(h)


class TopEsmFinetuner(nn.Module):
    def __init__(self, esm_model, start_layer):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(l) for l in esm_model.encoder.layer[start_layer:]])
        self.ln_after = copy.deepcopy(esm_model.encoder.emb_layer_norm_after)
        self.head = TokenHead(esm_model.config.hidden_size, dropout=0.35)

    def forward(self, h, attn_mask):
        ext = attn_mask[:, None, None, :].to(dtype=torch.float32)
        ext_mask = (1.0 - ext) * torch.finfo(torch.float32).min
        for lyr in self.layers:
            out = lyr(h, attention_mask=ext_mask)
            h = out[0] if isinstance(out, tuple) else out
        if self.ln_after is not None:
            h = self.ln_after(h)
        return self.head(h)


def extract_features(family, mod, tok, seqs_dict, cache_layer_idx):
    mod.eval()
    embs, cached_h = {}, {}
    with torch.no_grad():
        for k, seq in seqs_dict.items():
            L = len(seq)
            cs = re.sub(r"[UZOB]", "X", seq)
            if family == "prott5":
                enc = tok(" ".join(list(cs)), return_tensors="pt")
                s_off = 0
            elif family == "ankh":
                enc = tok(cs, return_tensors="pt")
                s_off = 0
            else:
                enc = tok(cs, return_tensors="pt")
                s_off = 1
            out = mod(**enc, output_hidden_states=True)
            embs[k] = out.hidden_states[-1][0, s_off:s_off + L].cpu().numpy().astype(np.float32)
            cached_h[k] = out.hidden_states[cache_layer_idx][0].cpu()
    return embs, cached_h


def zeroshot_contrast(seq, emb):
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    sm = np.array([c in STEROL_SET for c in seq])
    pm = np.array([c in POLAR_CHG_SET for c in seq])
    ms = emb_n[sm].mean(axis=0); ms /= np.clip(np.linalg.norm(ms), 1e-8, None)
    mp = emb_n[pm].mean(axis=0); mp /= np.clip(np.linalg.norm(mp), 1e-8, None)
    return ((emb_n @ ms) - (emb_n @ mp)).astype(np.float32)


def train_top_blocks(family, base_mod, cached_h, start_idx, train_recs, val_recs, test_recs, extra_keys, epochs=12, seed=42, batch_size=4, mask_key=None):
    torch.manual_seed(seed)
    if family in ("prott5", "ankh"):
        model = TopT5Finetuner(base_mod, start_idx)
        s_off = 0
        bb_params = list(model.blocks.parameters()) + list(model.final_ln.parameters())
    else:
        model = TopEsmFinetuner(base_mod, start_idx)
        s_off = 1
        bb_params = list(model.layers.parameters()) + list(model.ln_after.parameters())

    if mask_key:
        all_y = np.concatenate([
            np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"])
            for r in train_recs
        ])
    else:
        all_y = np.concatenate([r["labels"] for r in train_recs])
    pos_w = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 3e-5, "weight_decay": 0.02},
        {"params": model.head.parameters(), "lr": 4e-4, "weight_decay": 0.02},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def collate(recs):
        B = len(recs)
        T = max(cached_h[r["uniprot_id"]].shape[0] for r in recs)
        D = cached_h[recs[0]["uniprot_id"]].shape[1]
        hp = torch.zeros((B, T, D), dtype=torch.float32)
        am = torch.zeros((B, T), dtype=torch.long)
        ym = torch.zeros((B, T), dtype=torch.float32)
        mm = torch.zeros((B, T), dtype=torch.bool)
        for bi, r in enumerate(recs):
            h = cached_h[r["uniprot_id"]]
            t = h.shape[0]
            L = len(r["sequence"])
            hp[bi, :t] = h
            am[bi, :t] = 1
            ym[bi, s_off:s_off + L] = torch.tensor(r["labels"], dtype=torch.float32)
            if mask_key and mask_key in r:
                mm[bi, s_off:s_off + L] = torch.tensor(r[mask_key], dtype=torch.bool)
            else:
                mm[bi, s_off:s_off + L] = True
        return hp, am, ym, mm

    def eval_items(keys, lens):
        model.eval()
        out = []
        with torch.no_grad():
            for k, L in zip(keys, lens):
                h = cached_h[k].unsqueeze(0)
                am = torch.ones((1, h.shape[1]), dtype=torch.long)
                out.append(torch.sigmoid(model(h, am)[0, s_off:s_off + L]).numpy())
        return out

    best_ap, best_state = -1.0, None
    rng = np.random.default_rng(seed)
    val_keys = [r["uniprot_id"] for r in val_recs]
    val_lens = [len(r["sequence"]) for r in val_recs]

    for _ in range(epochs):
        model.train()
        # Length-bucketed mini-batching avoids padding 350-aa GPCRs to 1021-aa channels
        noisy_lens = [(len(r["sequence"]) + rng.integers(-30, 31), i) for i, r in enumerate(train_recs)]
        noisy_lens.sort()
        batches = [ [train_recs[i] for _, i in noisy_lens[s:s + batch_size]] for s in range(0, len(noisy_lens), batch_size) ]
        for bi_ord in rng.permutation(len(batches)):
            batch_recs = batches[bi_ord]
            hp, am, ym, mm = collate(batch_recs)
            opt.zero_grad()
            logits = model(hp, am)
            l_elem = loss_fn(logits[mm], ym[mm])
            w = torch.where(ym[mm] > 0.5, pos_w, 1.0)
            loss = (l_elem * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        vp = eval_items(val_keys, val_lens)
        if mask_key:
            vp_m = np.concatenate([p[np.array(r[mask_key], dtype=bool)] if mask_key in r else p for p, r in zip(vp, val_recs)])
            vy_m = np.concatenate([np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"]) for r in val_recs])
        else:
            vp_m = np.concatenate(vp)
            vy_m = np.concatenate([r["labels"] for r in val_recs])
        ap = average_precision_score(vy_m, vp_m)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tp = eval_items([r["uniprot_id"] for r in test_recs], [len(r["sequence"]) for r in test_recs])
    ep = {k: eval_items([k], [L])[0] for k, L in extra_keys.items()} if extra_keys else {}
    return tp, ep


def run_model_control3(tag, family, model_name, start_idx, gpcr_wt, nongpcr, sert, champ_7fee):
    print(f"\n==================================================================")
    print(f"CONTROL 3: {tag} ({model_name})")
    print(f"==================================================================")
    t0 = time.time()
    if family == "prott5":
        tok = T5Tokenizer.from_pretrained(model_name, local_files_only=True, do_lower_case=False)
        mod = T5EncoderModel.from_pretrained(model_name, local_files_only=True).float().eval()
    elif family == "ankh":
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        mod = T5EncoderModel.from_pretrained(model_name, local_files_only=True).float().eval()
    else:
        try:
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            mod = EsmModel.from_pretrained(model_name, local_files_only=True).eval()
        except OSError:
            tok = AutoTokenizer.from_pretrained(model_name)
            mod = EsmModel.from_pretrained(model_name).eval()

    seqs = {}
    for r in gpcr_wt + nongpcr:
        seqs[r["uniprot_id"]] = r["sequence"]
    seqs["SERT_WT"] = sert["uniprot_seq"]
    seqs["SERT_7LIA"] = sert["seq_7lia"]

    embs, cached_h = extract_features(family, mod, tok, seqs, start_idx)
    print(f"Extracted {len(seqs)} full-length sequences in {time.time()-t0:.1f}s")

    # 1. Control 3A: 35 unique full-length WT GPCRs (Superfamily-Out 5-fold CV)
    oof_gpcr_wt = [None] * len(gpcr_wt)
    for f in range(5):
        vf = (f + 1) % 5
        tr = [r for r in gpcr_wt if r["super_fold"] not in (f, vf)]
        va = [r for r in gpcr_wt if r["super_fold"] == vf]
        te_idx = [i for i, r in enumerate(gpcr_wt) if r["super_fold"] == f]
        te = [gpcr_wt[i] for i in te_idx]
        tp, _ = train_top_blocks(family, mod, cached_h, start_idx, tr, va, te, {}, epochs=12, seed=42 + f, mask_key="mapped_mask")
        for idx, p in zip(te_idx, tp):
            oof_gpcr_wt[idx] = p

    y_wt_all = np.concatenate([r["labels"] for r in gpcr_wt])
    m_wt_all = np.concatenate([r["mapped_mask"] for r in gpcr_wt]).astype(bool)
    p_wt_all = np.concatenate(oof_gpcr_wt)
    zs_wt_all = np.concatenate([zeroshot_contrast(r["sequence"], embs[r["uniprot_id"]]) for r in gpcr_wt])

    res_3a = {
        "n_unique_gpcrs": len(gpcr_wt),
        "zs_mapped_auc": round(float(roc_auc_score(y_wt_all[m_wt_all], zs_wt_all[m_wt_all])), 4),
        "ft_all_wt_auc": round(float(roc_auc_score(y_wt_all, p_wt_all)), 4),
        "ft_all_wt_pr": round(float(average_precision_score(y_wt_all, p_wt_all)), 4),
        "ft_mapped_auc": round(float(roc_auc_score(y_wt_all[m_wt_all], p_wt_all[m_wt_all])), 4),
        "ft_mapped_pr": round(float(average_precision_score(y_wt_all[m_wt_all], p_wt_all[m_wt_all])), 4),
    }
    # Check CB1 P21554 full-length prediction vs CHAMP 7FEE 22 outliers
    cb1_idx = [i for i, r in enumerate(gpcr_wt) if r["uniprot_id"] == "P21554"][0]
    p_cb1_wt = oof_gpcr_wt[cb1_idx]
    atlas_wt_full = json.load(open(os.path.join(OUT_DIR, "atlas_uniprot_full.json")))
    cb1_rec = [r for r in atlas_wt_full if r["pdb_id"] == "7fee"][0]
    cmap_7fee = {int(k): int(v) for k, v in cb1_rec["construct_map"].items()}
    p_7fee_from_wt = np.array([p_cb1_wt[cmap_7fee[i]] for i in range(len(champ_7fee["resids"]))])
    res_3a["cb1_wt_champ22_auc"] = round(float(roc_auc_score(champ_7fee["labels_champ"], p_7fee_from_wt)), 4)
    res_3a["cb1_wt_champ22_pr"] = round(float(average_precision_score(champ_7fee["labels_champ"], p_7fee_from_wt)), 4)
    print(f"[{tag}] Control 3A (35 unique full-length WT GPCRs): {res_3a}")

    # 2. Control 3B: Non-GPCR 23 proteins (<40% seq id)
    # (a) Zero-shot & GPCR-only finetuned OOD on all 23 non-Class-A and 20 strict non-GPCRs
    zs_ng = np.concatenate([zeroshot_contrast(r["sequence"], embs[r["uniprot_id"]]) for r in nongpcr])
    y_ng = np.concatenate([r["labels"] for r in nongpcr])
    strict_mask = np.concatenate([np.full(r["n_res"], r["uniprot_id"] not in NON_CLASS_A_GPCRS, dtype=bool) for r in nongpcr])

    # Train GPCR-only model (using super_fold=3 as val) and predict on all 23 non-GPCRs + SERT
    tr_g = [r for r in gpcr_wt if r["super_fold"] != 3]
    va_g = [r for r in gpcr_wt if r["super_fold"] == 3]
    ng_keys = {r["uniprot_id"]: r["n_res"] for r in nongpcr}
    ng_keys["SERT_WT"] = len(sert["uniprot_seq"])
    ng_keys["SERT_7LIA"] = len(sert["seq_7lia"])
    _, gpcr_only_ex = train_top_blocks(family, mod, cached_h, start_idx, tr_g, va_g, [va_g[0]], ng_keys, epochs=12, seed=42, mask_key="mapped_mask")
    gpcr_only_ng = np.concatenate([gpcr_only_ex[r["uniprot_id"]] for r in nongpcr])

    # (b) 5-fold CV on Non-GPCRs alone, and Combined Multi-Fold Training (35 GPCRs + Non-GPCRs)
    for idx, r in enumerate(nongpcr):
        r["ng_fold"] = idx % 5
    oof_ng_only = [None] * len(nongpcr)
    oof_comb_ng = [None] * len(nongpcr)
    sert_comb_folds = []
    sert_comb_wt_folds = []
    for f in range(5):
        vf = (f + 1) % 5
        tr_ng = [r for r in nongpcr if r["ng_fold"] not in (f, vf)]
        va_ng = [r for r in nongpcr if r["ng_fold"] == vf]
        te_idx = [i for i, r in enumerate(nongpcr) if r["ng_fold"] == f]
        te_ng = [nongpcr[i] for i in te_idx]

        tp_ng, _ = train_top_blocks(family, mod, cached_h, start_idx, tr_ng, va_ng, te_ng, {}, epochs=12, seed=42 + f)
        for i, p in zip(te_idx, tp_ng):
            oof_ng_only[i] = p

        # Combined GPCRs + Non-GPCR train fold
        tr_comb = tr_g + tr_ng
        va_comb = va_g + va_ng
        tp_c, ex_c = train_top_blocks(
            family, mod, cached_h, start_idx, tr_comb, va_comb, te_ng,
            {"SERT_7LIA": len(sert["seq_7lia"]), "SERT_WT": len(sert["uniprot_seq"])},
            epochs=12, seed=100 + f, mask_key="mapped_mask"
        )
        for i, p in zip(te_idx, tp_c):
            oof_comb_ng[i] = p
        sert_comb_folds.append(ex_c["SERT_7LIA"])
        sert_comb_wt_folds.append(ex_c["SERT_WT"])

    oof_ng_only_cat = np.concatenate(oof_ng_only)
    oof_comb_ng_cat = np.concatenate(oof_comb_ng)
    sert_gpcr_only = gpcr_only_ex["SERT_7LIA"]
    sert_comb = np.mean(sert_comb_folds, axis=0)
    sert_wt_comb = np.mean(sert_comb_wt_folds, axis=0)

    # Evaluate SERT 7LIA & WT P31645
    y_sert = np.array(sert["labels_7lia"], dtype=np.int32)
    y_sert_wt = np.array(sert["labels_wt"], dtype=np.int32)
    chol1 = set(sert["sites"]["CHOL1_7LIA"]["7LIA_CLR_925"])
    chol3 = set(sert["sites"]["CHOL3_5I6X"]["5I6X_CLR_702"])
    y_c1 = np.array([1 if int(r) in chol1 else 0 for r in sert["resids_7lia"]], dtype=np.int32)
    y_c3 = np.array([1 if int(r) in chol3 else 0 for r in sert["resids_7lia"]], dtype=np.int32)

    res_3b = {
        "n_nongpcr_all": len(nongpcr),
        "n_nongpcr_strict": int(sum(1 for r in nongpcr if r["uniprot_id"] not in NON_CLASS_A_GPCRS)),
        "nongpcr_23": {
            "zeroshot_auc": round(float(roc_auc_score(y_ng, zs_ng)), 4),
            "zeroshot_pr": round(float(average_precision_score(y_ng, zs_ng)), 4),
            "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng, gpcr_only_ng)), 4),
            "gpcr_only_ood_pr": round(float(average_precision_score(y_ng, gpcr_only_ng)), 4),
            "nongpcr_cv_auc": round(float(roc_auc_score(y_ng, oof_ng_only_cat)), 4),
            "nongpcr_cv_pr": round(float(average_precision_score(y_ng, oof_ng_only_cat)), 4),
            "combined_cv_auc": round(float(roc_auc_score(y_ng, oof_comb_ng_cat)), 4),
            "combined_cv_pr": round(float(average_precision_score(y_ng, oof_comb_ng_cat)), 4),
        },
        "nongpcr_20_strict": {
            "zeroshot_auc": round(float(roc_auc_score(y_ng[strict_mask], zs_ng[strict_mask])), 4),
            "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng[strict_mask], gpcr_only_ng[strict_mask])), 4),
            "nongpcr_cv_auc": round(float(roc_auc_score(y_ng[strict_mask], oof_ng_only_cat[strict_mask])), 4),
            "combined_cv_auc": round(float(roc_auc_score(y_ng[strict_mask], oof_comb_ng_cat[strict_mask])), 4),
            "combined_cv_pr": round(float(average_precision_score(y_ng[strict_mask], oof_comb_ng_cat[strict_mask])), 4),
        },
        "sert_7lia_ood": {
            "gpcr_only_auc": round(float(roc_auc_score(y_sert, sert_gpcr_only)), 4),
            "gpcr_only_pr": round(float(average_precision_score(y_sert, sert_gpcr_only)), 4),
            "combined_multifold_auc": round(float(roc_auc_score(y_sert, sert_comb)), 4),
            "combined_multifold_pr": round(float(average_precision_score(y_sert, sert_comb)), 4),
            "combined_chol1_auc": round(float(roc_auc_score(y_c1, sert_comb)), 4),
            "combined_chol3_auc": round(float(roc_auc_score(y_c3, sert_comb)), 4),
            "sert_wt_full_auc": round(float(roc_auc_score(y_sert_wt, sert_wt_comb)), 4),
            "sert_wt_full_pr": round(float(average_precision_score(y_sert_wt, sert_wt_comb)), 4),
        },
    }
    print(f"[{tag}] Control 3B Non-GPCR 23: {res_3b['nongpcr_23']}")
    print(f"[{tag}] Control 3B Non-GPCR 20 strict: {res_3b['nongpcr_20_strict']}")
    print(f"[{tag}] Control 3B SERT OOD (GPCR-only vs Multi-Fold Combined): {res_3b['sert_7lia_ood']}")

    del mod
    gc.collect()
    return {"control3a_gpcr_uniprot_wt": res_3a, "control3b_nongpcr_and_sert": res_3b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["esm2_150m"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    atlas_wt_raw = json.load(open(os.path.join(OUT_DIR, "atlas_uniprot_full.json")))
    gpcr_wt = deduplicate_gpcr_uniprot(atlas_wt_raw)
    nongpcr = json.load(open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))

    specs = {
        "esm2_8m": ("esm", "facebook/esm2_t6_8M_UR50D", 0),
        "esm2_150m": ("esm", "facebook/esm2_t30_150M_UR50D", 27),
        "esm2_650m": ("esm", "facebook/esm2_t33_650M_UR50D", 31),
        "prott5_xl": ("prott5", "Rostlab/prot_t5_xl_half_uniref50-enc", 22),
        "ankh_large": ("ankh", "ElnaggarLab/ankh-large", 46),
    }

    out_path = os.path.join(OUT_DIR, f"control3_{'_'.join(args.models)}.json")
    results = {}
    for m in args.models:
        fam, name, idx = specs[m]
        results[m] = run_model_control3(m, fam, name, idx, gpcr_wt, nongpcr, sert, champ_7fee)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
