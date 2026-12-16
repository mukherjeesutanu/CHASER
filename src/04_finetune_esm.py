"""Finetune ESM-2 (full 8M backbone & top-3 blocks of 150M) for residue-level cholesterol hotspot
prediction under strict Superfamily-Out CV, Leave-Cannabinoid-Out (7FEE), and Cross-Family OOD (SERT)."""

import copy
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer, EsmModel

OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def tm_mask_from_seq(seq):
    kd = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    n = len(seq)
    tm = np.array([kd[max(0, i - 9):min(n, i + 10)].mean() for i in range(n)], dtype=np.float32)
    return tm > 0.0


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


class TokenHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.3):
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


class FullEsm8MFinetuner(nn.Module):
    """Full ESM-2 8M backbone + residue classification head."""
    def __init__(self, base_esm):
        super().__init__()
        self.esm = copy.deepcopy(base_esm)
        self.head = TokenHead(self.esm.config.hidden_size, dropout=0.3)

    def forward(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(out.last_hidden_state)


class TopBlocksEsm150MFinetuner(nn.Module):
    """Top-K transformer blocks + final LayerNorm of ESM-2 150M + residue head."""
    def __init__(self, base_esm, start_layer=27):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(l) for l in base_esm.encoder.layer[start_layer:]])
        self.ln_after = copy.deepcopy(base_esm.encoder.emb_layer_norm_after)
        self.head = TokenHead(base_esm.config.hidden_size, dropout=0.35)

    def forward(self, h, extended_attention_mask):
        for layer_mod in self.layers:
            h = layer_mod(h, attention_mask=extended_attention_mask)
        if self.ln_after is not None:
            h = self.ln_after(h)
        return self.head(h)


def make_extended_mask(attn_mask):
    # Matches EsmModel extended_attention_mask: (B, 1, 1, L) with -inf on padded tokens
    ext = attn_mask[:, None, None, :].to(dtype=torch.float32)
    return (1.0 - ext) * torch.finfo(torch.float32).min


def train_full_8m_fold(base_esm, tok, train_recs, val_recs, test_recs, extra_test_seqs=None, epochs=12, seed=42):
    torch.manual_seed(seed)
    model = FullEsm8MFinetuner(base_esm)

    # Calculate class weight capped for stability
    all_y = np.concatenate([r["labels"] for r in train_recs])
    pos_w = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    opt = torch.optim.AdamW([
        {"params": model.esm.parameters(), "lr": 3e-5, "weight_decay": 0.01},
        {"params": model.head.parameters(), "lr": 5e-4, "weight_decay": 0.01},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def collate_batch(recs):
        seqs = [r["sequence"] for r in recs]
        enc = tok(seqs, return_tensors="pt", padding=True)
        B, T = enc["input_ids"].shape
        y_mat = torch.zeros((B, T), dtype=torch.float32)
        m_mat = torch.zeros((B, T), dtype=torch.bool)
        for bi, r in enumerate(recs):
            L = len(r["sequence"])
            y_mat[bi, 1:L + 1] = torch.tensor(r["labels"], dtype=torch.float32)
            m_mat[bi, 1:L + 1] = True
        return enc["input_ids"], enc["attention_mask"], y_mat, m_mat

    def eval_recs(recs):
        model.eval()
        preds = []
        with torch.no_grad():
            for r in recs:
                enc = tok(r["sequence"], return_tensors="pt")
                logits = model(enc["input_ids"], enc["attention_mask"])[0, 1:len(r["sequence"]) + 1]
                preds.append(torch.sigmoid(logits).numpy())
        return preds

    best_val_ap = -1.0
    best_state = None
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_recs))
        for start in range(0, len(order), 4):
            batch_recs = [train_recs[i] for i in order[start:start + 4]]
            ids, amask, ym, mm = collate_batch(batch_recs)
            opt.zero_grad()
            logits = model(ids, amask)
            l_elem = loss_fn(logits[mm], ym[mm])
            weights = torch.where(ym[mm] > 0.5, pos_w, 1.0)
            loss = (l_elem * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        val_preds = np.concatenate(eval_recs(val_recs))
        val_y = np.concatenate([r["labels"] for r in val_recs])
        val_ap = average_precision_score(val_y, val_preds)
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_preds = eval_recs(test_recs)
    extra_preds = {}
    if extra_test_seqs:
        model.eval()
        with torch.no_grad():
            for name, seq in extra_test_seqs.items():
                enc = tok(seq, return_tensors="pt")
                logits = model(enc["input_ids"], enc["attention_mask"])[0, 1:len(seq) + 1]
                extra_preds[name] = torch.sigmoid(logits).numpy()
    return test_preds, extra_preds


def precompute_150m_layer_inputs(base_esm, tok, seqs_dict, start_layer=27):
    """Run frozen layers 0..start_layer-1 once for every sequence."""
    base_esm.eval()
    cached = {}
    with torch.no_grad():
        for key, seq in seqs_dict.items():
            enc = tok(seq, return_tensors="pt")
            out = base_esm(enc["input_ids"], enc["attention_mask"], output_hidden_states=True)
            # hidden_states[start_layer] is exact input to encoder.layer[start_layer]
            cached[key] = out.hidden_states[start_layer][0].cpu()  # (L+2, D)
    return cached


def train_top3_150m_fold(base_esm, cached_h, train_recs, val_recs, test_recs, extra_keys=None, start_layer=27, epochs=16, seed=42):
    torch.manual_seed(seed)
    model = TopBlocksEsm150MFinetuner(base_esm, start_layer=start_layer)

    all_y = np.concatenate([r["labels"] for r in train_recs])
    pos_w = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    opt = torch.optim.AdamW([
        {"params": model.layers.parameters(), "lr": 3e-5, "weight_decay": 0.02},
        {"params": model.ln_after.parameters(), "lr": 3e-5, "weight_decay": 0.02},
        {"params": model.head.parameters(), "lr": 4e-4, "weight_decay": 0.02},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def collate_cached(recs):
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
            y_mat[bi, 1:L + 1] = torch.tensor(r["labels"], dtype=torch.float32)
            m_mat[bi, 1:L + 1] = True
        return h_pad, make_extended_mask(amask), y_mat, m_mat

    def eval_keys(recs_or_keys):
        model.eval()
        preds = []
        with torch.no_grad():
            for item in recs_or_keys:
                key = item["pdb_id"] if isinstance(item, dict) else item
                h = cached_h[key].unsqueeze(0)
                am = torch.ones((1, h.shape[1]), dtype=torch.long)
                logits = model(h, make_extended_mask(am))[0, 1:h.shape[1] - 1]
                preds.append(torch.sigmoid(logits).numpy())
        return preds

    best_val_ap = -1.0
    best_state = None
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_recs))
        for start in range(0, len(order), 4):
            batch_recs = [train_recs[i] for i in order[start:start + 4]]
            hp, ext_m, ym, mm = collate_cached(batch_recs)
            opt.zero_grad()
            logits = model(hp, ext_m)
            l_elem = loss_fn(logits[mm], ym[mm])
            weights = torch.where(ym[mm] > 0.5, pos_w, 1.0)
            loss = (l_elem * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        val_preds = np.concatenate(eval_keys(val_recs))
        val_y = np.concatenate([r["labels"] for r in val_recs])
        val_ap = average_precision_score(val_y, val_preds)
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_preds = eval_keys(test_recs)
    extra_preds = {}
    if extra_keys:
        ep_list = eval_keys(extra_keys)
        for k, p in zip(extra_keys, ep_list):
            extra_preds[k] = p
    return test_preds, extra_preds


def main():
    torch.set_num_threads(8)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))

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

    y_sert = np.array(sert["labels_7lia"], dtype=np.int32)
    tm_sert = tm_mask_from_seq(sert["seq_7lia"])

    summary = {}

    # ================= 1. Full ESM-2 8M Finetuning =================
    t0 = time.time()
    tok8 = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D", local_files_only=True)
    esm8 = EsmModel.from_pretrained("facebook/esm2_t6_8M_UR50D", local_files_only=True)
    print(f"Loaded ESM-2 8M in {time.time()-t0:.2f}s")

    oof_8m = [None] * len(atlas)
    sert_8m_folds = []
    t_cv = time.time()
    for f in range(5):
        val_f = (f + 1) % 5
        tr_recs = [r for r in atlas if r["super_fold"] not in (f, val_f)]
        va_recs = [r for r in atlas if r["super_fold"] == val_f]
        te_idx = [i for i, r in enumerate(atlas) if r["super_fold"] == f]
        te_recs = [atlas[i] for i in te_idx]
        t_preds, ex = train_full_8m_fold(
            esm8, tok8, tr_recs, va_recs, te_recs,
            extra_test_seqs={"sert_7lia": sert["seq_7lia"]}, epochs=12, seed=42 + f
        )
        for idx, p in zip(te_idx, t_preds):
            oof_8m[idx] = p
        sert_8m_folds.append(ex["sert_7lia"])
        print(f"  [FT ESM-2 8M] Super-fold {f} done ({time.time()-t_cv:.1f}s elapsed)")

    oof_8m_cat = np.concatenate(oof_8m)
    res_8m_cv = compute_metrics(y_all, oof_8m_cat, slices, tm_all)
    sert_8m_pred = np.mean(sert_8m_folds, axis=0)
    res_8m_sert = compute_metrics(y_sert, sert_8m_pred, tm_masks=tm_sert)
    res_8m_sert["top30_recall"] = round(float(y_sert[np.argsort(-sert_8m_pred)[:30]].sum() / y_sert.sum()), 4)

    # Dedicated Leave-Cannabinoid-Out for 7FEE (train on 4 non-cannabinoid folds, val on fold 3)
    non_cann = [r for r in atlas if r["family"] != "Cannabinoid"]
    tr_nc = [r for r in non_cann if r["super_fold"] != 3]
    va_nc = [r for r in non_cann if r["super_fold"] == 3]
    rec_7fee = {"pdb_id": "7fee", "sequence": champ_7fee["sequence"], "labels": champ_7fee["labels_champ"]}
    preds_7fee_8m_list, _ = train_full_8m_fold(esm8, tok8, tr_nc, va_nc, [rec_7fee], epochs=12, seed=99)
    p7_8m = preds_7fee_8m_list[0]
    res_8m_7fee = compute_metrics(y_7fee, p7_8m, tm_masks=tm_7fee)
    res_8m_7fee["spearman_ps"] = round(float(spearmanr(p7_8m, ps_7fee)[0]), 4)
    res_8m_7fee["top25_recall"] = round(float(y_7fee[np.argsort(-p7_8m)[:25]].sum() / y_7fee.sum()), 4)

    print(f"\n[FT ESM-2 8M] Superfamily-Out CV: {res_8m_cv}")
    print(f"[FT ESM-2 8M] Leave-Cannabinoid-Out 7FEE: {res_8m_7fee}")
    print(f"[FT ESM-2 8M] Cross-Family OOD SERT: {res_8m_sert}")

    summary["ft_esm2_8m_full"] = {
        "superfamily_out_cv": res_8m_cv,
        "leave_cannabinoid_out_7fee": res_8m_7fee,
        "cross_family_sert": res_8m_sert,
    }

    # ================= 2. Top-3 Transformer Blocks ESM-2 150M Finetuning =================
    t0 = time.time()
    tok150 = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    esm150 = EsmModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    seqs_all = {r["pdb_id"]: r["sequence"] for r in atlas}
    seqs_all["champ_7fee"] = champ_7fee["sequence"]
    seqs_all["sert_7lia"] = sert["seq_7lia"]
    cached_h = precompute_150m_layer_inputs(esm150, tok150, seqs_all, start_layer=27)
    print(f"\nPrecomputed ESM-2 150M layer-27 inputs in {time.time()-t0:.1f}s")

    oof_150m = [None] * len(atlas)
    sert_150m_folds = []
    t_cv = time.time()
    for f in range(5):
        val_f = (f + 1) % 5
        tr_recs = [r for r in atlas if r["super_fold"] not in (f, val_f)]
        va_recs = [r for r in atlas if r["super_fold"] == val_f]
        te_idx = [i for i, r in enumerate(atlas) if r["super_fold"] == f]
        te_recs = [atlas[i] for i in te_idx]
        t_preds, ex = train_top3_150m_fold(
            esm150, cached_h, tr_recs, va_recs, te_recs,
            extra_keys=["sert_7lia"], start_layer=27, epochs=16, seed=42 + f
        )
        for idx, p in zip(te_idx, t_preds):
            oof_150m[idx] = p
        sert_150m_folds.append(ex["sert_7lia"])
        print(f"  [FT ESM-2 150M top-3] Super-fold {f} done ({time.time()-t_cv:.1f}s elapsed)")

    oof_150m_cat = np.concatenate(oof_150m)
    res_150m_cv = compute_metrics(y_all, oof_150m_cat, slices, tm_all)
    sert_150m_pred = np.mean(sert_150m_folds, axis=0)
    res_150m_sert = compute_metrics(y_sert, sert_150m_pred, tm_masks=tm_sert)
    res_150m_sert["top30_recall"] = round(float(y_sert[np.argsort(-sert_150m_pred)[:30]].sum() / y_sert.sum()), 4)

    _, ex_7fee = train_top3_150m_fold(
        esm150, cached_h, tr_nc, va_nc, [],
        extra_keys=["champ_7fee"], start_layer=27, epochs=16, seed=99
    )
    p7_150m = ex_7fee["champ_7fee"]
    res_150m_7fee = compute_metrics(y_7fee, p7_150m, tm_masks=tm_7fee)
    res_150m_7fee["spearman_ps"] = round(float(spearmanr(p7_150m, ps_7fee)[0]), 4)
    res_150m_7fee["top25_recall"] = round(float(y_7fee[np.argsort(-p7_150m)[:25]].sum() / y_7fee.sum()), 4)

    print(f"\n[FT ESM-2 150M top-3] Superfamily-Out CV: {res_150m_cv}")
    print(f"[FT ESM-2 150M top-3] Leave-Cannabinoid-Out 7FEE: {res_150m_7fee}")
    print(f"[FT ESM-2 150M top-3] Cross-Family OOD SERT: {res_150m_sert}")

    summary["ft_esm2_150m_top3"] = {
        "superfamily_out_cv": res_150m_cv,
        "leave_cannabinoid_out_7fee": res_150m_7fee,
        "cross_family_sert": res_150m_sert,
    }

    with open(os.path.join(OUT_DIR, "finetune_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        os.path.join(OUT_DIR, "finetune_preds.npz"),
        oof_8m=oof_8m_cat,
        oof_150m=oof_150m_cat,
        p7_8m=p7_8m,
        p7_150m=p7_150m,
        sert_8m=sert_8m_pred,
        sert_150m=sert_150m_pred,
    )


if __name__ == "__main__":
    main()
