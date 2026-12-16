"""Train and serialize lightweight deployable PyTorch inference bundles for the Web App & CLI.

Creates:
  - models/esm2_150m_ft_top2.pt   (5-fold Superfamily-Out Top-2 block finetuned ensemble; ~0.5s CPU inference)
  - models/esm2_150m_mlp.pt       (5-fold Superfamily-Out frozen MLP ensemble + ZS contrast direction)
  - models/esm2_150m_joint_mlp.pt (5-fold combined GPCR + 23 non-Class-A TM frozen MLP ensemble)
  - models/esm2_8m_mlp.pt         (Ultra-fast ESM-2 8M 5-fold frozen MLP ensemble)
"""

import copy
import json
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata, spearmanr
from transformers import EsmModel, EsmTokenizer

ROOT = "/home/sutanu/projects/chol-hotspot-plm"
OUT_DIR = os.path.join(ROOT, "outputs")
EMB_DIR = os.path.join(OUT_DIR, "embeddings")
MOD_DIR = os.path.join(ROOT, "models")
os.makedirs(MOD_DIR, exist_ok=True)

STEROL_POS = set("LIVFWY")
STEROL_NEG = set("DENQKRST")
CRAC_RE = re.compile(r"[LV].{1,5}Y.{1,5}[RK]")
CARC_RE = re.compile(r"[RK].{1,5}[YF].{1,5}[LV]")


def roc_auc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(y_score)
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(prec[y_sorted == 1].sum() / n_pos)


class FrozenMLPHead(nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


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


class Top2Adapter(nn.Module):
    def __init__(self, base_esm, start_layer=28):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(l) for l in base_esm.encoder.layer[start_layer:]])
        self.ln_after = copy.deepcopy(base_esm.encoder.emb_layer_norm_after)
        self.head = TokenHead(base_esm.config.hidden_size, dropout=0.35)

    def forward(self, h, ext_mask):
        for layer_mod in self.layers:
            out = layer_mod(h, attention_mask=ext_mask)
            h = out[0] if isinstance(out, tuple) else out
        if self.ln_after is not None:
            h = self.ln_after(h)
        return self.head(h)


def fit_frozen_mlp(X_tr, y_tr, hidden=128, epochs=35, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    mean = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True)).astype(np.float32)
    Xs = ((X_tr - mean) / std).astype(np.float32)

    pos = max(float(y_tr.sum()), 1.0)
    neg = max(float(len(y_tr) - pos), 1.0)
    model = FrozenMLPHead(Xs.shape[1], hidden=hidden, dropout=0.35)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(neg / pos, 12.0)], dtype=torch.float32))

    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xs), torch.from_numpy(y_tr.astype(np.float32)))
    dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    return {
        "mean": mean.squeeze(0),
        "std": std.squeeze(0),
        "state_dict": model.state_dict(),
    }


def predict_frozen_mlp(fold_bundle, X):
    Xs = ((X - fold_bundle["mean"]) / fold_bundle["std"]).astype(np.float32)
    m = FrozenMLPHead(Xs.shape[1], hidden=128, dropout=0.35)
    m.load_state_dict(fold_bundle["state_dict"])
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.from_numpy(Xs))).numpy()


def compute_zs_contrast_dir(records, emb_dict):
    pos_vecs, neg_vecs = [], []
    for r in records:
        E = emb_dict[r["pdb_id"]].astype(np.float32)
        E_n = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        for ch, vec in zip(r["sequence"], E_n):
            if ch in STEROL_POS:
                pos_vecs.append(vec)
            elif ch in STEROL_NEG:
                neg_vecs.append(vec)
    mu_pos = np.mean(pos_vecs, axis=0)
    mu_neg = np.mean(neg_vecs, axis=0)
    v = (mu_pos - mu_neg).astype(np.float32)
    v /= (np.linalg.norm(v) + 1e-8)
    scores = [emb_dict[r["pdb_id"]].astype(np.float32) @ v for r in records]
    all_sc = np.concatenate(scores)
    return {
        "direction": v,
        "score_mean": float(all_sc.mean()),
        "score_std": float(all_sc.std() + 1e-8),
    }


def build_frozen_bundles(atlas, ng, tok, mod150):
    print("[1/3] Training ESM-2 8M & ESM-2 150M GPCR 5-fold MLP ensembles...")
    for tag, npz_name, hidden_dim, out_name in [
        ("esm2_8m", "atlas_esm2_8m.npz", 320, "esm2_8m_mlp.pt"),
        ("esm2_150m", "atlas_esm2_150m.npz", 640, "esm2_150m_mlp.pt"),
    ]:
        emb_raw = dict(np.load(os.path.join(EMB_DIR, npz_name), allow_pickle=True))
        zs = compute_zs_contrast_dir(atlas, emb_raw)
        folds_ckpt = []
        oof_p = np.zeros(sum(r["n_res"] for r in atlas), dtype=np.float32)
        oof_y = np.concatenate([np.array(r["labels"], dtype=np.int64) for r in atlas])
        slices = []
        off = 0
        for r in atlas:
            slices.append((off, off + r["n_res"]))
            off += r["n_res"]

        for f in range(5):
            X_tr = np.vstack([emb_raw[r["pdb_id"]] for r in atlas if r["super_fold"] != f]).astype(np.float32)
            y_tr = np.concatenate([np.array(r["labels"], dtype=np.int64) for r in atlas if r["super_fold"] != f])
            fb = fit_frozen_mlp(X_tr, y_tr, hidden=128, epochs=35, seed=42 + f)
            folds_ckpt.append(fb)
            for idx, r in enumerate(atlas):
                if r["super_fold"] == f:
                    s, e = slices[idx]
                    oof_p[s:e] = predict_frozen_mlp(fb, emb_raw[r["pdb_id"]].astype(np.float32))

        auc = roc_auc_np(oof_y, oof_p)
        pr = pr_auc_np(oof_y, oof_p)
        print(f"  {tag} Frozen MLP 5-fold OOF: ROC-AUC={auc:.4f}, PR-AUC={pr:.4f}")
        torch.save({
            "model_id": "facebook/esm2_t30_150M_UR50D" if tag == "esm2_150m" else "facebook/esm2_t6_8M_UR50D",
            "tag": tag,
            "kind": "frozen_mlp_5fold",
            "hidden_dim": hidden_dim,
            "mlp_hidden": 128,
            "folds": folds_ckpt,
            "zs_contrast": zs,
            "metrics": {"oof_roc_auc": round(auc, 4), "oof_pr_auc": round(pr, 4)},
        }, os.path.join(MOD_DIR, out_name))

    # Joint GPCR + Non-GPCR 150M MLP bundle
    print("[2/3] Extracting ESM-2 150M embeddings for 23 non-Class-A TM proteins & training Joint MLP...")
    emb150 = dict(np.load(os.path.join(EMB_DIR, "atlas_esm2_150m.npz"), allow_pickle=True))
    ng_embs = {}
    with torch.no_grad():
        for r in ng:
            seq = r["sequence"][:1022]  # safe max length for ESM-2 RoPE
            inp = tok(seq, return_tensors="pt", truncation=True, max_length=1024)
            out = mod150(**inp).last_hidden_state[0, 1:len(seq) + 1].numpy().astype(np.float32)
            ng_embs[r["uniprot_id"]] = out

    joint_folds = []
    oof_ng = {}
    for f in range(5):
        X_g = np.vstack([emb150[r["pdb_id"]] for r in atlas if r["super_fold"] != f]).astype(np.float32)
        y_g = np.concatenate([np.array(r["labels"], dtype=np.int64) for r in atlas if r["super_fold"] != f])
        X_n = np.vstack([ng_embs[r["uniprot_id"]] for r in ng if r["cg_fold"] != f]).astype(np.float32)
        y_n = np.concatenate([np.array(r["labels"][:len(ng_embs[r["uniprot_id"]])], dtype=np.int64) for r in ng if r["cg_fold"] != f])
        fb = fit_frozen_mlp(np.vstack([X_g, X_n]), np.concatenate([y_g, y_n]), hidden=128, epochs=35, seed=100 + f)
        joint_folds.append(fb)
        for r in ng:
            if r["cg_fold"] == f:
                oof_ng[r["uniprot_id"]] = predict_frozen_mlp(fb, ng_embs[r["uniprot_id"]])

    y19 = np.concatenate([np.array(r["labels"][:len(ng_embs[r["uniprot_id"]])], dtype=np.int64) for r in ng if not r.get("is_gpcr")])
    p19 = np.concatenate([oof_ng[r["uniprot_id"]] for r in ng if not r.get("is_gpcr")])
    auc19, pr19 = roc_auc_np(y19, p19), pr_auc_np(y19, p19)
    print(f"  Joint GPCR+NG23 MLP 5-fold NG-19 OOF: ROC-AUC={auc19:.4f}, PR-AUC={pr19:.4f}")
    zs150 = compute_zs_contrast_dir(atlas, emb150)
    torch.save({
        "model_id": "facebook/esm2_t30_150M_UR50D",
        "tag": "esm2_150m_joint",
        "kind": "frozen_mlp_5fold",
        "hidden_dim": 640,
        "mlp_hidden": 128,
        "folds": joint_folds,
        "zs_contrast": zs150,
        "metrics": {"ng19_oof_roc_auc": round(auc19, 4), "ng19_oof_pr_auc": round(pr19, 4)},
    }, os.path.join(MOD_DIR, "esm2_150m_joint_mlp.pt"))


def extract_layer28_cache(atlas, tok, mod150, start_layer=28):
    cache = {}
    with torch.no_grad():
        for r in atlas:
            inp = tok(r["sequence"], return_tensors="pt")
            B, L = inp["input_ids"].shape
            h = mod150.embeddings(inp["input_ids"])
            ext_mask = mod150.get_extended_attention_mask(inp["attention_mask"], (B, L))
            for li in range(start_layer):
                out = mod150.encoder.layer[li](h, attention_mask=ext_mask)
                h = out[0] if isinstance(out, tuple) else out
            cache[r["pdb_id"]] = (h.squeeze(0).numpy().astype(np.float32), inp["attention_mask"].squeeze(0).numpy().astype(np.int64))
    return cache


def build_ft_top2_bundle(atlas, tok, mod150):
    print("[3/3] Extracting ESM-2 150M layer-28 hidden states & training 5-fold Top-2 FT ensemble (12ep)...")
    t0 = time.time()
    start_layer = 28
    h28_cache = extract_layer28_cache(atlas, tok, mod150, start_layer=start_layer)
    print(f"  Extracted layer-28 states for {len(h28_cache)} GPCRs in {time.time() - t0:.1f}s")

    oof_p = np.zeros(sum(r["n_res"] for r in atlas), dtype=np.float32)
    oof_y = np.concatenate([np.array(r["labels"], dtype=np.int64) for r in atlas])
    slices = []
    off = 0
    for r in atlas:
        slices.append((off, off + r["n_res"]))
        off += r["n_res"]

    ft_folds = []
    for f in range(5):
        tf = time.time()
        torch.manual_seed(42 + f)
        adapter = Top2Adapter(mod150, start_layer=start_layer)
        tr_recs = [r for r in atlas if r["super_fold"] != f]
        te_recs = [(i, r) for i, r in enumerate(atlas) if r["super_fold"] == f]

        n_pos = sum(sum(r["labels"]) for r in tr_recs)
        n_tot = sum(r["n_res"] for r in tr_recs)
        pw = min(max((n_tot - n_pos) / max(n_pos, 1), 1.0), 10.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32))

        bb_params = list(adapter.layers.parameters()) + list(adapter.ln_after.parameters())
        opt = torch.optim.AdamW([
            {"params": bb_params, "lr": 3e-5, "weight_decay": 1e-2},
            {"params": adapter.head.parameters(), "lr": 4e-4, "weight_decay": 1e-2},
        ])
        epochs = 12
        total_steps = epochs * len(tr_recs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

        rng = np.random.RandomState(42 + f)
        adapter.train()
        for ep in range(epochs):
            order = rng.permutation(len(tr_recs))
            for idx in order:
                r = tr_recs[idx]
                h_np, am_np = h28_cache[r["pdb_id"]]
                h_t = torch.from_numpy(h_np).unsqueeze(0)
                am_t = torch.from_numpy(am_np).unsqueeze(0)
                ext_m = mod150.get_extended_attention_mask(am_t, h_t.shape[:2])
                y_t = torch.tensor(r["labels"], dtype=torch.float32)

                logits = adapter(h_t, ext_m)[0, 1:1 + len(r["sequence"])]
                loss = loss_fn(logits, y_t)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
                sched.step()

        adapter.eval()
        with torch.no_grad():
            for gi, r in te_recs:
                h_np, am_np = h28_cache[r["pdb_id"]]
                h_t = torch.from_numpy(h_np).unsqueeze(0)
                am_t = torch.from_numpy(am_np).unsqueeze(0)
                ext_m = mod150.get_extended_attention_mask(am_t, h_t.shape[:2])
                pr = torch.sigmoid(adapter(h_t, ext_m)[0, 1:1 + len(r["sequence"])]).numpy()
                s, e = slices[gi]
                oof_p[s:e] = pr

        ft_folds.append(adapter.state_dict())
        f_yt = np.concatenate([oof_y[slices[gi][0]:slices[gi][1]] for gi, _ in te_recs])
        f_pr = np.concatenate([oof_p[slices[gi][0]:slices[gi][1]] for gi, _ in te_recs])
        print(f"  Fold {f} FT Top-2 done in {time.time() - tf:.1f}s | Fold AUC={roc_auc_np(f_yt, f_pr):.4f}, PR={pr_auc_np(f_yt, f_pr):.4f}")

    auc = roc_auc_np(oof_y, oof_p)
    pr = pr_auc_np(oof_y, oof_p)
    print(f"  ESM-2 150M Top-2 FT 5-fold OOF: ROC-AUC={auc:.4f}, PR-AUC={pr:.4f}")

    emb150 = dict(np.load(os.path.join(EMB_DIR, "atlas_esm2_150m.npz"), allow_pickle=True))
    zs150 = compute_zs_contrast_dir(atlas, emb150)
    torch.save({
        "model_id": "facebook/esm2_t30_150M_UR50D",
        "tag": "esm2_150m_ft_top2",
        "kind": "ft_top2_5fold",
        "start_layer": start_layer,
        "hidden_dim": 640,
        "folds": ft_folds,
        "zs_contrast": zs150,
        "metrics": {"oof_roc_auc": round(auc, 4), "oof_pr_auc": round(pr, 4)},
    }, os.path.join(MOD_DIR, "esm2_150m_ft_top2.pt"))
    print(f"Saved all 4 inference bundles cleanly to {MOD_DIR}!")


if __name__ == "__main__":
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    ng = json.load(open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")))
    tok = EsmTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    mod150 = EsmModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True).eval()
    build_frozen_bundles(atlas, ng, tok, mod150)
    build_ft_top2_bundle(atlas, tok, mod150)
