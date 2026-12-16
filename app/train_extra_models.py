"""Train lightweight 5-fold Superfamily-Out MLP ensembles for ESM-2 650M, ProtT5-XL, Ankh-Large, and ESMC-6B."""

import argparse
import glob
import json
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata
from transformers import AutoTokenizer, EsmModel, T5EncoderModel, T5Tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
MOD_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MOD_DIR, exist_ok=True)

STEROL_POS = set("LIVFWY")
STEROL_NEG = set("DENQKRST")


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
    return float((tp / np.arange(1, len(y_sorted) + 1))[y_sorted == 1].sum() / n_pos)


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
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xs), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=512, shuffle=True,
    )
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
        "state_dict": {k: v.half() if v.dtype == torch.float32 else v for k, v in model.state_dict().items()},
    }


def predict_frozen_mlp(fold_bundle, X):
    Xs = ((X - fold_bundle["mean"]) / fold_bundle["std"]).astype(np.float32)
    m = FrozenMLPHead(Xs.shape[1], hidden=128, dropout=0.35)
    sd = {k: v.float() for k, v in fold_bundle["state_dict"].items()}
    m.load_state_dict(sd)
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
    v = (np.mean(pos_vecs, axis=0) - np.mean(neg_vecs, axis=0)).astype(np.float32)
    v /= (np.linalg.norm(v) + 1e-8)
    all_sc = np.concatenate([emb_dict[r["pdb_id"]].astype(np.float32) @ v for r in records])
    return {"direction": v, "score_mean": float(all_sc.mean()), "score_std": float(all_sc.std() + 1e-8)}


def load_and_extract(model_tag, atlas):
    embs = {}
    t0 = time.time()
    if model_tag == "esm2_650m":
        model_id = "facebook/esm2_t33_650M_UR50D"
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        mod = EsmModel.from_pretrained(model_id, local_files_only=True).eval()
        dim = 1280
        with torch.no_grad():
            for i, r in enumerate(atlas, 1):
                clean = re.sub(r"[UZOB]", "X", r["sequence"])
                enc = tok(clean, return_tensors="pt")
                embs[r["pdb_id"]] = mod(**enc).last_hidden_state[0, 1:1 + len(clean)].numpy().astype(np.float32)
                if i % 15 == 0:
                    print(f"  [{model_tag}] {i}/{len(atlas)} ({time.time() - t0:.1f}s)")
        return model_id, dim, embs

    elif model_tag == "prott5_xl":
        model_id = "Rostlab/prot_t5_xl_half_uniref50-enc"
        tok = T5Tokenizer.from_pretrained(model_id, do_lower_case=False, local_files_only=True)
        mod = T5EncoderModel.from_pretrained(model_id, torch_dtype=torch.float32, local_files_only=True).eval()
        dim = 1024
        with torch.no_grad():
            for i, r in enumerate(atlas, 1):
                clean = " ".join(list(re.sub(r"[UZOB]", "X", r["sequence"])))
                enc = tok(clean, return_tensors="pt")
                embs[r["pdb_id"]] = mod(**enc).last_hidden_state[0, :len(r["sequence"])].numpy().astype(np.float32)
                if i % 15 == 0:
                    print(f"  [{model_tag}] {i}/{len(atlas)} ({time.time() - t0:.1f}s)")
        return model_id, dim, embs

    elif model_tag == "ankh_large":
        model_id = "ElnaggarLab/ankh-large"
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        mod = T5EncoderModel.from_pretrained(model_id, torch_dtype=torch.float32, local_files_only=True).eval()
        dim = 1536
        with torch.no_grad():
            for i, r in enumerate(atlas, 1):
                clean = re.sub(r"[UZOB]", "X", r["sequence"])
                enc = tok(clean, return_tensors="pt")
                embs[r["pdb_id"]] = mod(**enc).last_hidden_state[0, :len(clean)].numpy().astype(np.float32)
                if i % 15 == 0:
                    print(f"  [{model_tag}] {i}/{len(atlas)} ({time.time() - t0:.1f}s)")
        return model_id, dim, embs

    elif model_tag == "esmc_6b":
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        from safetensors.torch import load_file
        snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--biohub--ESMC-6B/snapshots/*"))[0]
        idx = json.load(open(f"{snap}/model.safetensors.index.json"))

        def remap(k):
            if k.endswith("._extra_state"):
                return None
            nk = k[5:] if k.startswith("esmc.") else k
            if nk.startswith("lm_head."):
                nk = "sequence_head." + nk[len("lm_head."):]
            nk = nk.replace(".attn.layernorm_qkv.layer_norm_", ".attn.layernorm_qkv.0.")
            nk = nk.replace(".attn.layernorm_qkv.weight", ".attn.layernorm_qkv.1.weight")
            nk = nk.replace(".ffn.layer_norm_", ".ffn.0.")
            nk = nk.replace(".ffn.fc1_weight", ".ffn.1.weight")
            nk = nk.replace(".ffn.fc2_weight", ".ffn.3.weight")
            return nk

        sd = {}
        for fn in sorted(set(idx["weight_map"].values())):
            for k, v in load_file(f"{snap}/{fn}", device="cpu").items():
                nk = remap(k)
                if nk is not None:
                    sd[nk] = v
        tok = get_esmc_model_tokenizers()
        mod = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False)
        mod.load_state_dict(sd, strict=True)
        mod.eval()
        dim = 2560
        with torch.no_grad():
            for i, r in enumerate(atlas, 1):
                clean = re.sub(r"[UZOB]", "X", r["sequence"])
                ids = tok.encode(clean)
                out = mod(torch.tensor([ids], dtype=torch.long))
                embs[r["pdb_id"]] = out.embeddings[0, 1:1 + len(clean)].float().numpy().astype(np.float32)
                if i % 15 == 0:
                    print(f"  [{model_tag}] {i}/{len(atlas)} ({time.time() - t0:.1f}s)")
        return "biohub/ESMC-6B", dim, embs

    raise ValueError(model_tag)


def train_and_save(model_tag, atlas):
    print(f"=== Training 5-fold MLP ensemble for {model_tag} ===")
    model_id, dim, embs = load_and_extract(model_tag, atlas)
    zs = compute_zs_contrast_dir(atlas, embs)
    oof_p = np.zeros(sum(r["n_res"] for r in atlas), dtype=np.float32)
    oof_y = np.concatenate([np.array(r["labels"], dtype=np.int64) for r in atlas])
    slices = []
    off = 0
    for r in atlas:
        slices.append((off, off + r["n_res"]))
        off += r["n_res"]

    lr = 8e-4 if model_tag == "esmc_6b" else 1e-3
    folds = []
    for f in range(5):
        X_tr = np.vstack([embs[r["pdb_id"]] for r in atlas if r["super_fold"] != f]).astype(np.float32)
        y_tr = np.concatenate([np.array(r["labels"], dtype=np.int64) for r in atlas if r["super_fold"] != f])
        fb = fit_frozen_mlp(X_tr, y_tr, hidden=128, epochs=35, lr=lr, seed=42 + f)
        folds.append(fb)
        for idx, r in enumerate(atlas):
            if r["super_fold"] == f:
                s, e = slices[idx]
                oof_p[s:e] = predict_frozen_mlp(fb, embs[r["pdb_id"]])

    auc, pr = roc_auc_np(oof_y, oof_p), pr_auc_np(oof_y, oof_p)
    out_path = os.path.join(MOD_DIR, f"{model_tag}_mlp.pt")
    torch.save({
        "model_id": model_id,
        "tag": model_tag,
        "kind": "frozen_mlp_5fold",
        "hidden_dim": dim,
        "mlp_hidden": 128,
        "folds": folds,
        "zs_contrast": zs,
        "metrics": {"oof_roc_auc": round(auc, 4), "oof_pr_auc": round(pr, 4)},
    }, out_path)
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  Saved {out_path} ({sz_mb:.2f} MB) | OOF ROC-AUC={auc:.4f}, PR-AUC={pr:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=["esm2_650m", "prott5_xl", "ankh_large", "esmc_6b"])
    args = ap.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    for m in args.models:
        train_and_save(m, atlas)
