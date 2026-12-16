"""Benchmark ProtT5-XL, Ankh-Large, and ESM-2 650M for sequence-only cholesterol-binding
hotspot prediction: Zero-Shot, Frozen Probes (LogReg/RF/MLP), Top-Block Finetuning,
CHAMP 7FEE / SERT OOD matching, and ESM/T5 Attention Signature analysis."""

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
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmForMaskedLM, T5EncoderModel, T5Tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
STEROL_SET = set("LIVFWY")
POLAR_CHG_SET = set("DENQKRST")
HYDRO_SET = set("LIVFWYAM")
AROM_SET = set("WYF")


def tm_mask_from_seq(seq):
    kd = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    n = len(seq)
    tm = np.array([kd[max(0, i - 9):min(n, i + 10)].mean() for i in range(n)], dtype=np.float32)
    return tm > 0.0


def find_crac_carc_mask(seq):
    n = len(seq)
    union = np.zeros(n, dtype=np.float32)
    for pat in [r"(?=([LV].{1,5}Y.{1,5}[KR]))", r"(?=([KR].{1,5}[YF].{1,5}[LV]))"]:
        for m in re.finditer(pat, seq):
            union[m.start(1):m.end(1)] = 1.0
    return union


def compute_metrics(y_true, probs, protein_slices=None, tm_masks=None):
    res = {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
    }
    if tm_masks is not None:
        yt_tm = y_true[tm_masks]
        pr_tm = probs[tm_masks]
        if yt_tm.sum() > 0 and yt_tm.sum() < len(yt_tm):
            res["tm_roc_auc"] = round(float(roc_auc_score(yt_tm, pr_tm)), 4)
            res["tm_pr_auc"] = round(float(average_precision_score(yt_tm, pr_tm)), 4)
    if protein_slices is not None:
        paucs, t25 = [], []
        for s, e in protein_slices:
            yt = y_true[s:e]
            pr = probs[s:e]
            if yt.sum() > 0 and yt.sum() < len(yt):
                paucs.append(roc_auc_score(yt, pr))
                top = np.argsort(-pr)[:25]
                t25.append(yt[top].sum() / yt.sum())
        res["mean_prot_auc"] = round(float(np.mean(paucs)), 4)
        res["top25_recall"] = round(float(np.mean(t25)), 4)
    return res


def extract_model_outputs(family, model, tok, seqs_dict, cache_layer_idx):
    """Extract final embeddings, attention features, cached top-block inputs, and (for ESM) MLM probs."""
    model.eval()
    aa_order = "ACDEFGHIKLMNPQRSTVWY"
    aa_token_ids = [tok.convert_tokens_to_ids(a) for a in aa_order] if family == "esm" else None

    embs = {}
    attn_feats = {}
    cached_inputs = {}
    mlm_probs = {}
    attn_mats_6 = {}  # only stored for 7fee and sert_7lia

    for key, seq in seqs_dict.items():
        L = len(seq)
        clean_seq = re.sub(r"[UZOB]", "X", seq)
        if family == "prott5":
            enc = tok(" ".join(list(clean_seq)), return_tensors="pt")
            s_idx, e_idx = 0, L
        elif family == "ankh":
            enc = tok(clean_seq, return_tensors="pt")
            s_idx, e_idx = 0, L
        else:
            enc = tok(clean_seq, return_tensors="pt")
            s_idx, e_idx = 1, L + 1

        with torch.no_grad():
            out = model(**enc, output_hidden_states=True, output_attentions=True)

        assert out.hidden_states[-1].shape[1] >= e_idx, (family, key, out.hidden_states[-1].shape, L)
        emb = out.hidden_states[-1][0, s_idx:e_idx].cpu().numpy().astype(np.float32)
        embs[key] = emb
        cached_inputs[key] = out.hidden_states[cache_layer_idx][0].cpu()

        if family == "esm":
            logits = out.logits[0, s_idx:e_idx]
            probs = torch.softmax(logits, dim=-1)[:, aa_token_ids].cpu().numpy().astype(np.float32)
            probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
            mlm_probs[key] = probs

        # Last 2 layers attention summaries
        last2 = torch.stack([a[0, :, s_idx:e_idx, s_idx:e_idx] for a in out.attentions[-2:]], dim=0)
        a_mean = last2.mean(dim=(0, 1)).cpu().numpy()
        a_max = last2.amax(dim=(0, 1)).cpu().numpy()
        idx = np.arange(L)
        lr = (np.abs(idx[:, None] - idx[None, :]) >= 6).astype(np.float32)
        lr_mean = a_mean * lr
        lr_max = a_max * lr
        lr_deg = lr_mean.sum(axis=0) + lr_mean.sum(axis=1)
        lr_peak = np.maximum(lr_max.max(axis=0), lr_max.max(axis=1))
        arom_v = np.array([1.0 if c in AROM_SET else 0.0 for c in seq], dtype=np.float32)
        ster_v = np.array([1.0 if c in STEROL_SET else 0.0 for c in seq], dtype=np.float32)
        attn_to_arom = (lr_mean @ arom_v) + (arom_v @ lr_mean)
        attn_to_ster = (lr_mean @ ster_v) + (ster_v @ lr_mean)
        attn_feats[key] = np.column_stack([lr_deg, lr_peak, attn_to_arom, attn_to_ster]).astype(np.float32)

        if key in ("champ_7fee", "sert_7lia"):
            attn_mats_6[key] = torch.stack(
                [a[0, :, s_idx:e_idx, s_idx:e_idx] for a in out.attentions[-6:]], dim=0
            ).cpu()

    return embs, attn_feats, cached_inputs, mlm_probs, attn_mats_6


def compute_zeroshot_scores(seq, emb, attn_feat, mlm_prob=None):
    """Compute genuine label-free zero-shot scores."""
    L = len(seq)
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    ster_mask = np.array([c in STEROL_SET for c in seq])
    pol_mask = np.array([c in POLAR_CHG_SET for c in seq])

    mu_ster = emb_n[ster_mask].mean(axis=0)
    mu_ster /= np.clip(np.linalg.norm(mu_ster), 1e-8, None)
    mu_pol = emb_n[pol_mask].mean(axis=0)
    mu_pol /= np.clip(np.linalg.norm(mu_pol), 1e-8, None)
    emb_sterol_contrast = (emb_n @ mu_ster) - (emb_n @ mu_pol)

    crac_u = find_crac_carc_mask(seq)
    anchor = (crac_u > 0) & ster_mask
    if anchor.sum() > 0:
        proto = emb_n[anchor].mean(axis=0)
        proto /= np.clip(np.linalg.norm(proto), 1e-8, None)
        emb_motif_sim = emb_n @ proto
    else:
        emb_motif_sim = np.zeros(L, dtype=np.float32)

    def znorm(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    scores = {
        "ZS_Emb_SterolContrast": emb_sterol_contrast.astype(np.float32),
        "ZS_Emb_MotifSim": emb_motif_sim.astype(np.float32),
        "ZS_Attn_LR_Degree": attn_feat[:, 0],
        "ZS_Attn_to_Sterol": attn_feat[:, 3],
        "ZS_Emb_x_Attn": (znorm(emb_sterol_contrast) + 0.3 * znorm(attn_feat[:, 3])).astype(np.float32),
    }

    if mlm_prob is not None:
        aa_order = "ACDEFGHIKLMNPQRSTVWY"
        aa_pos = {a: i for i, a in enumerate(aa_order)}
        p_ster = mlm_prob[:, [aa_pos[a] for a in STEROL_SET]].sum(axis=1)
        p_pol = mlm_prob[:, [aa_pos[a] for a in POLAR_CHG_SET]].sum(axis=1)
        lo = np.log((p_ster + 1e-5) / (p_pol + 1e-5))
        ent = -np.sum(mlm_prob * np.log(np.clip(mlm_prob, 1e-8, 1.0)), axis=1)
        cons = np.log(20.0) - ent
        scores["ZS_MLM_SterolLogOdds"] = lo.astype(np.float32)
        scores["ZS_MLM_Sterol_x_Cons"] = (znorm(lo) + 0.5 * znorm(cons)).astype(np.float32)

    return scores


def train_mlp_probe(X_tr, y_tr, X_te, seed=42, epochs=35, lr=1e-3):
    torch.manual_seed(seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    pos = max(float(y_tr.sum()), 1.0)
    neg = max(float(len(y_tr) - pos), 1.0)
    pos_w = torch.tensor([neg / pos], dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(X_tr_s.shape[1], 128),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(128, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.float32)))
    dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X_te_s)).squeeze(-1)).numpy()


def fit_predict_probe(kind, X_tr, y_tr, X_te):
    if kind == "LogReg":
        sc = StandardScaler()
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=42)
        clf.fit(sc.fit_transform(X_tr), y_tr)
        return clf.predict_proba(sc.transform(X_te))[:, 1]
    elif kind == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=12
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)[:, 1]
    elif kind == "MLP":
        return train_mlp_probe(X_tr, y_tr, X_te)
    raise ValueError(kind)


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
    """Top-K T5Encoder blocks + final_layer_norm + TokenHead."""
    def __init__(self, t5_model, start_block):
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in t5_model.encoder.block[start_block:]])
        self.final_ln = copy.deepcopy(t5_model.encoder.final_layer_norm)
        self.rel_attn_bias = copy.deepcopy(t5_model.encoder.block[0].layer[0].SelfAttention)
        # Freeze rel_attn_bias q/k/v/o except keep relative_attention_bias frozen as constant lookup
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
    """Top-K ESM-2 encoder layers + emb_layer_norm_after + TokenHead."""
    def __init__(self, esm_model, start_layer):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(l) for l in esm_model.esm.encoder.layer[start_layer:]])
        self.ln_after = copy.deepcopy(esm_model.esm.encoder.emb_layer_norm_after)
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


def train_top_blocks_fold(family, base_model, cached_h, start_idx, train_recs, val_recs, test_recs, extra_keys=None, epochs=14, seed=42):
    torch.manual_seed(seed)
    if family in ("prott5", "ankh"):
        model = TopT5Finetuner(base_model, start_idx)
        s_off = 0
        backbone_params = list(model.blocks.parameters()) + list(model.final_ln.parameters())
    else:
        model = TopEsmFinetuner(base_model, start_idx)
        s_off = 1
        backbone_params = list(model.layers.parameters()) + list(model.ln_after.parameters())

    all_y = np.concatenate([r["labels"] for r in train_recs])
    pos_w = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": 3e-5, "weight_decay": 0.02},
        {"params": model.head.parameters(), "lr": 4e-4, "weight_decay": 0.02},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def collate(recs):
        B = len(recs)
        T = max(cached_h[r["pdb_id"]].shape[0] for r in recs)
        D = cached_h[recs[0]["pdb_id"]].shape[1]
        h_pad = torch.zeros((B, T, D), dtype=torch.float32)
        amask = torch.zeros((B, T), dtype=torch.long)
        y_mat = torch.zeros((B, T), dtype=torch.float32)
        m_mat = torch.zeros((B, T), dtype=torch.bool)
        for bi, r in enumerate(recs):
            h = cached_h[r["pdb_id"]]
            t = h.shape[0]
            L = len(r["sequence"])
            h_pad[bi, :t] = h
            amask[bi, :t] = 1
            y_mat[bi, s_off:s_off + L] = torch.tensor(r["labels"], dtype=torch.float32)
            m_mat[bi, s_off:s_off + L] = True
        return h_pad, amask, y_mat, m_mat

    def eval_items(items, seq_lens):
        model.eval()
        preds = []
        with torch.no_grad():
            for item, L in zip(items, seq_lens):
                key = item["pdb_id"] if isinstance(item, dict) else item
                h = cached_h[key].unsqueeze(0)
                am = torch.ones((1, h.shape[1]), dtype=torch.long)
                logits = model(h, am)[0, s_off:s_off + L]
                preds.append(torch.sigmoid(logits).numpy())
        return preds

    best_ap = -1.0
    best_state = None
    rng = np.random.default_rng(seed)
    val_lens = [len(r["sequence"]) for r in val_recs]

    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(train_recs))
        for start in range(0, len(order), 4):
            batch_recs = [train_recs[i] for i in order[start:start + 4]]
            hp, am, ym, mm = collate(batch_recs)
            opt.zero_grad()
            logits = model(hp, am)
            l_elem = loss_fn(logits[mm], ym[mm])
            weights = torch.where(ym[mm] > 0.5, pos_w, 1.0)
            loss = (l_elem * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        vp = np.concatenate(eval_items(val_recs, val_lens))
        vy = np.concatenate([r["labels"] for r in val_recs])
        ap = average_precision_score(vy, vp)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_preds = eval_items(test_recs, [len(r["sequence"]) for r in test_recs])
    extra_preds = {}
    if extra_keys:
        for k, L in extra_keys.items():
            extra_preds[k] = eval_items([k], [L])[0]
    return test_preds, extra_preds


def eval_attention_enrichment(attn_6, hs_mask, base_layer_idx):
    L = len(hs_mask)
    a_sym = 0.5 * (attn_6 + attn_6.transpose(-1, -2))
    a_mean = a_sym.mean(dim=(0, 1)).numpy()
    a_max = a_sym.amax(dim=(0, 1)).numpy()
    idx = np.arange(L)
    sep = np.abs(idx[:, None] - idx[None, :]) >= 8
    hs_pair = sep & (hs_mask[:, None] & hs_mask[None, :])
    non_pair = sep & (~hs_mask[:, None] & ~hs_mask[None, :])

    fold_mean = float(a_mean[hs_pair].mean() / (a_mean[non_pair].mean() + 1e-12))
    fold_max = float(a_max[hs_pair].mean() / (a_max[non_pair].mean() + 1e-12))
    _, p_mean = mannwhitneyu(a_mean[hs_pair], a_mean[non_pair], alternative="greater")
    _, p_max = mannwhitneyu(a_max[hs_pair], a_max[non_pair], alternative="greater")

    best_f, best_lh = 0.0, None
    for li in range(attn_6.shape[0]):
        for hi in range(attn_6.shape[1]):
            m = a_sym[li, hi].numpy()
            f = float(m[hs_pair].mean() / (m[non_pair].mean() + 1e-12))
            if f > best_f:
                best_f = f
                best_lh = f"L{base_layer_idx + li}H{hi}"
    return {
        "mean_fold": round(fold_mean, 3),
        "mean_p": float(f"{p_mean:.2e}"),
        "max_fold": round(fold_max, 3),
        "max_p": float(f"{p_max:.2e}"),
        "best_head": best_lh,
        "best_head_fold": round(best_f, 3),
    }


def run_benchmark_for_model(tag, family, model_name, cache_layer_idx, top_start_idx, atlas, champ_7fee, sert):
    print(f"\n======================================================================")
    print(f"RUNNING {tag} ({model_name})")
    print(f"======================================================================")
    t0 = time.time()
    if family == "prott5":
        tok = T5Tokenizer.from_pretrained(model_name, local_files_only=True, do_lower_case=False)
        mod = T5EncoderModel.from_pretrained(model_name, local_files_only=True).float().eval()
        attn_base_layer = 18
    elif family == "ankh":
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        mod = T5EncoderModel.from_pretrained(model_name, local_files_only=True).float().eval()
        attn_base_layer = 42
    else:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        mod = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True, attn_implementation="eager").eval()
        attn_base_layer = 27
    print(f"Loaded {tag} in {time.time()-t0:.2f}s")

    seqs_dict = {r["pdb_id"]: r["sequence"] for r in atlas}
    seqs_dict["champ_7fee"] = champ_7fee["sequence"]
    seqs_dict["sert_7lia"] = sert["seq_7lia"]

    t1 = time.time()
    embs, attn_feats, cached_h, mlm_probs, attn_mats_6 = extract_model_outputs(
        family, mod, tok, seqs_dict, cache_layer_idx
    )
    print(f"Extracted 57 proteins ({tag}) in {time.time()-t1:.1f}s | dim={embs['champ_7fee'].shape[1]}")

    # Dataset vectors
    y_all = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in atlas])
    tm_all = np.concatenate([tm_mask_from_seq(r["sequence"]) for r in atlas])
    slices = []
    pos = 0
    for r in atlas:
        slices.append((pos, pos + r["n_res"]))
        pos += r["n_res"]

    y_7fee = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    ps_7fee = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
    tm_7fee = tm_mask_from_seq(champ_7fee["sequence"])
    atlas_7fee_y = np.array([r for r in atlas if r["pdb_id"] == "7fee"][0]["labels"], dtype=np.int32)
    xtal_set = set(champ_7fee["xtal_clr_contacts"]["1201"]) | set(champ_7fee["xtal_clr_contacts"]["1202"])
    y_xtal = np.array([1 if rid in xtal_set else 0 for rid in champ_7fee["resids"]], dtype=np.int32)
    rid_to_idx_7fee = {int(r): i for i, r in enumerate(champ_7fee["resids"])}

    y_sert = np.array(sert["labels_7lia"], dtype=np.int32)
    tm_sert = tm_mask_from_seq(sert["seq_7lia"])
    chol1 = set(sert["sites"]["CHOL1_7LIA"]["7LIA_CLR_925"])
    chol3 = set(sert["sites"]["CHOL3_5I6X"]["5I6X_CLR_702"])
    y_c1 = np.array([1 if int(r) in chol1 else 0 for r in sert["resids_7lia"]], dtype=np.int32)
    y_c3 = np.array([1 if int(r) in chol3 else 0 for r in sert["resids_7lia"]], dtype=np.int32)

    def eval_7fee_full(sc):
        m = compute_metrics(y_7fee, sc, tm_masks=tm_7fee)
        m["atlas_27_auc"] = round(float(roc_auc_score(atlas_7fee_y, sc)), 4)
        m["xtal_clr_auc"] = round(float(roc_auc_score(y_xtal, sc)), 4)
        m["spearman_ps"] = round(float(spearmanr(sc, ps_7fee)[0]), 4)
        m["top25_recall"] = round(float(y_7fee[np.argsort(-sc)[:25]].sum() / y_7fee.sum()), 4)
        champ_pk = [pk["total_score"] for pk in champ_7fee["ranked_pockets"]]
        pred_pk = [float(np.mean(sc[[rid_to_idx_7fee[r] for r in pk["resids"] if r in rid_to_idx_7fee]])) for pk in champ_7fee["ranked_pockets"]]
        m["pocket_rank_rho"] = round(float(spearmanr(champ_pk, pred_pk)[0]), 4)
        return m

    def eval_sert_full(sc):
        m = compute_metrics(y_sert, sc, tm_masks=tm_sert)
        m["chol1_auc"] = round(float(roc_auc_score(y_c1, sc)), 4)
        m["chol3_auc"] = round(float(roc_auc_score(y_c3, sc)), 4)
        m["top50_recall"] = round(float(y_sert[np.argsort(-sc)[:50]].sum() / y_sert.sum()), 4)
        return m

    # 1. Zero-Shot
    zs_atlas_acc = None
    for r in atlas:
        zs_r = compute_zeroshot_scores(r["sequence"], embs[r["pdb_id"]], attn_feats[r["pdb_id"]], mlm_probs.get(r["pdb_id"]))
        if zs_atlas_acc is None:
            zs_atlas_acc = {k: [] for k in zs_r}
        for k, v in zs_r.items():
            zs_atlas_acc[k].append(v)
    zs_atlas = {k: np.concatenate(v) for k, v in zs_atlas_acc.items()}
    zs_7fee = compute_zeroshot_scores(champ_7fee["sequence"], embs["champ_7fee"], attn_feats["champ_7fee"], mlm_probs.get("champ_7fee"))
    zs_sert = compute_zeroshot_scores(sert["seq_7lia"], embs["sert_7lia"], attn_feats["sert_7lia"], mlm_probs.get("sert_7lia"))

    zs_res = {
        "atlas_super": {k: compute_metrics(y_all, v, slices, tm_all) for k, v in zs_atlas.items()},
        "champ_7fee": {k: eval_7fee_full(v) for k, v in zs_7fee.items()},
        "sert_7lia": {k: eval_sert_full(v) for k, v in zs_sert.items()},
    }
    print(f"\n[{tag}] ZERO-SHOT:")
    for k, v in sorted(zs_res["atlas_super"].items(), key=lambda x: -x[1]["roc_auc"])[:4]:
        print(f"  {k:24s} | GPCR_AUC={v['roc_auc']:.4f} PR={v['pr_auc']:.4f} | 7FEE_AUC={zs_res['champ_7fee'][k]['roc_auc']:.4f} | SERT_AUC={zs_res['sert_7lia'][k]['roc_auc']:.4f}")

    # 2. Frozen Probes (Superfamily-Out 5-fold CV, Leave-Cannabinoid-Out 7FEE, Cross-Family SERT, Permuted Ctrl)
    X_list = [np.hstack([embs[r["pdb_id"]], attn_feats[r["pdb_id"]]]) for r in atlas]
    y_list = [np.array(r["labels"], dtype=np.int32) for r in atlas]
    folds = np.array([r["super_fold"] for r in atlas])
    X_7fee = np.hstack([embs["champ_7fee"], attn_feats["champ_7fee"]])
    X_sert = np.hstack([embs["sert_7lia"], attn_feats["sert_7lia"]])

    non_cann = [i for i, r in enumerate(atlas) if r["family"] != "Cannabinoid"]
    X_tr_nc = np.vstack([X_list[i] for i in non_cann])
    y_tr_nc = np.concatenate([y_list[i] for i in non_cann])
    X_tr_all = np.vstack(X_list)
    y_tr_all = np.concatenate(y_list)

    probe_res = {"superfamily_out_cv": {}, "leave_cannabinoid_out_7fee": {}, "cross_family_sert": {}}
    rng = np.random.default_rng(123)
    for kind in ("LogReg", "RandomForest", "MLP"):
        oof = [None] * len(atlas)
        for f in range(5):
            tr_idx = [i for i in range(len(atlas)) if folds[i] != f]
            te_idx = [i for i in range(len(atlas)) if folds[i] == f]
            preds = fit_predict_probe(kind, np.vstack([X_list[i] for i in tr_idx]), np.concatenate([y_list[i] for i in tr_idx]), np.vstack([X_list[i] for i in te_idx]))
            p = 0
            for i in te_idx:
                L = len(y_list[i])
                oof[i] = preds[p:p + L]
                p += L
        probe_res["superfamily_out_cv"][kind] = compute_metrics(y_all, np.concatenate(oof), slices, tm_all)
        probe_res["leave_cannabinoid_out_7fee"][kind] = eval_7fee_full(fit_predict_probe(kind, X_tr_nc, y_tr_nc, X_7fee))
        probe_res["cross_family_sert"][kind] = eval_sert_full(fit_predict_probe(kind, X_tr_all, y_tr_all, X_sert))

    # Permutation control (LogReg)
    oof_perm = [None] * len(atlas)
    for f in range(5):
        tr_idx = [i for i in range(len(atlas)) if folds[i] != f]
        te_idx = [i for i in range(len(atlas)) if folds[i] == f]
        preds = fit_predict_probe("LogReg", np.vstack([X_list[i] for i in tr_idx]), np.concatenate([rng.permutation(y_list[i]) for i in tr_idx]), np.vstack([X_list[i] for i in te_idx]))
        p = 0
        for i in te_idx:
            L = len(y_list[i])
            oof_perm[i] = preds[p:p + L]
            p += L
    probe_res["permutation_ctrl"] = compute_metrics(y_all, np.concatenate(oof_perm))

    print(f"\n[{tag}] FROZEN PROBES (Superfamily-Out):")
    for kind in ("LogReg", "RandomForest", "MLP"):
        c = probe_res["superfamily_out_cv"][kind]
        f7 = probe_res["leave_cannabinoid_out_7fee"][kind]
        sr = probe_res["cross_family_sert"][kind]
        print(f"  {kind:12s} | GPCR_AUC={c['roc_auc']:.4f} PR={c['pr_auc']:.4f} TM={c['tm_roc_auc']:.4f} | 7FEE_AUC={f7['roc_auc']:.4f} PR={f7['pr_auc']:.4f} PkRho={f7['pocket_rank_rho']:.3f} | SERT_AUC={sr['roc_auc']:.4f} C1={sr['chol1_auc']:.4f} C3={sr['chol3_auc']:.4f}")
    print(f"  PermCtrl     | GPCR_AUC={probe_res['permutation_ctrl']['roc_auc']:.4f}")

    # 3. Top-Blocks Finetuning
    t2 = time.time()
    oof_ft = [None] * len(atlas)
    sert_ft_folds = []
    for f in range(5):
        val_f = (f + 1) % 5
        tr_recs = [r for r in atlas if r["super_fold"] not in (f, val_f)]
        va_recs = [r for r in atlas if r["super_fold"] == val_f]
        te_idx = [i for i, r in enumerate(atlas) if r["super_fold"] == f]
        te_recs = [atlas[i] for i in te_idx]
        t_preds, ex = train_top_blocks_fold(
            family, mod, cached_h, top_start_idx, tr_recs, va_recs, te_recs,
            extra_keys={"sert_7lia": len(sert["seq_7lia"])}, epochs=14, seed=42 + f
        )
        for idx, p in zip(te_idx, t_preds):
            oof_ft[idx] = p
        sert_ft_folds.append(ex["sert_7lia"])
    oof_ft_cat = np.concatenate(oof_ft)
    sert_ft_pred = np.mean(sert_ft_folds, axis=0)

    # Leave-Cannabinoid-Out 7FEE finetuning
    nc_recs = [r for r in atlas if r["family"] != "Cannabinoid"]
    tr_nc_recs = [r for r in nc_recs if r["super_fold"] != 3]
    va_nc_recs = [r for r in nc_recs if r["super_fold"] == 3]
    _, ex7 = train_top_blocks_fold(
        family, mod, cached_h, top_start_idx, tr_nc_recs, va_nc_recs, [va_nc_recs[0]],
        extra_keys={"champ_7fee": len(champ_7fee["sequence"])}, epochs=14, seed=99
    )
    p7_ft = ex7["champ_7fee"]

    ft_res = {
        "superfamily_out_cv": compute_metrics(y_all, oof_ft_cat, slices, tm_all),
        "leave_cannabinoid_out_7fee": eval_7fee_full(p7_ft),
        "cross_family_sert": eval_sert_full(sert_ft_pred),
        "finetune_time_s": round(time.time() - t2, 1),
    }
    print(f"\n[{tag}] TOP-BLOCKS FINETUNED ({ft_res['finetune_time_s']}s):")
    c, f7, sr = ft_res["superfamily_out_cv"], ft_res["leave_cannabinoid_out_7fee"], ft_res["cross_family_sert"]
    print(f"  GPCR_AUC={c['roc_auc']:.4f} PR={c['pr_auc']:.4f} TM={c['tm_roc_auc']:.4f} Top25={c['top25_recall']:.4f}")
    print(f"  7FEE_AUC={f7['roc_auc']:.4f} PR={f7['pr_auc']:.4f} Atlas27={f7['atlas_27_auc']:.4f} Xtal={f7['xtal_clr_auc']:.4f} Rho_ps={f7['spearman_ps']:.4f} PkRho={f7['pocket_rank_rho']:.3f} Top25={f7['top25_recall']:.3f}")
    print(f"  SERT_AUC={sr['roc_auc']:.4f} PR={sr['pr_auc']:.4f} CHOL1={sr['chol1_auc']:.4f} CHOL3={sr['chol3_auc']:.4f} Top50={sr['top50_recall']:.3f}")

    # 4. Attention enrichment
    attn_res = {
        "CB1_7FEE_CHAMP": eval_attention_enrichment(attn_mats_6["champ_7fee"], y_7fee.astype(bool), attn_base_layer),
        "SERT_7LIA_CHOL": eval_attention_enrichment(attn_mats_6["sert_7lia"], y_sert.astype(bool), attn_base_layer),
    }
    print(f"[{tag}] ATTENTION: 7FEE={attn_res['CB1_7FEE_CHAMP']} | SERT={attn_res['SERT_7LIA_CHOL']}")

    # Save per-model predictions for downstream comparison
    np.savez_compressed(
        os.path.join(OUT_DIR, f"preds_{tag}.npz"),
        ft_oof=oof_ft_cat,
        ft_7fee=p7_ft,
        ft_sert=sert_ft_pred,
        zs_7fee_best=zs_7fee["ZS_Emb_x_Attn"],
        zs_sert_best=zs_sert["ZS_Emb_x_Attn"],
    )

    del mod
    gc.collect()
    return {
        "model_name": model_name,
        "dim": int(embs["champ_7fee"].shape[1]),
        "zeroshot": zs_res,
        "frozen_probe": probe_res,
        "finetuned": ft_res,
        "attention": attn_res,
    }


def main():
    torch.set_num_threads(12)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))

    specs = [
        ("prott5_xl", "prott5", "Rostlab/prot_t5_xl_half_uniref50-enc", 22, 22),
        ("ankh_large", "ankh", "ElnaggarLab/ankh-large", 46, 46),
        ("esm2_650m", "esm", "facebook/esm2_t33_650M_UR50D", 31, 31),
    ]

    all_results = {}
    for tag, fam, name, cache_idx, top_idx in specs:
        all_results[tag] = run_benchmark_for_model(tag, fam, name, cache_idx, top_idx, atlas, champ_7fee, sert)
        # Checkpoint incrementally
        with open(os.path.join(OUT_DIR, "prott5_ankh_esm650_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
