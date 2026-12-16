"""Control #2B: Multi-seed stability (seeds 42, 101, 202) for top-block finetuned ESM-2 150M and Ankh-Large."""

import argparse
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
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer, EsmModel, T5EncoderModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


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


def train_fold(family, base_model, cached_h, start_idx, train_recs, val_recs, test_recs, extra_keys, epochs, seed, batch_size=8):
    torch.manual_seed(seed)
    if family == "ankh":
        model = TopT5Finetuner(base_model, start_idx)
        s_off = 0
        bb_params = list(model.blocks.parameters()) + list(model.final_ln.parameters())
    else:
        model = TopEsmFinetuner(base_model, start_idx)
        s_off = 1
        bb_params = list(model.layers.parameters()) + list(model.ln_after.parameters())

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

    def eval_items(items, lens):
        model.eval()
        out = []
        with torch.no_grad():
            for it, L in zip(items, lens):
                k = it["pdb_id"] if isinstance(it, dict) else it
                h = cached_h[k].unsqueeze(0)
                am = torch.ones((1, h.shape[1]), dtype=torch.long)
                out.append(torch.sigmoid(model(h, am)[0, s_off:s_off + L]).numpy())
        return out

    best_ap, best_state = -1.0, None
    rng = np.random.default_rng(seed)
    val_lens = [len(r["sequence"]) for r in val_recs]

    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(train_recs))
        for start in range(0, len(order), batch_size):
            batch_recs = [train_recs[i] for i in order[start:start + batch_size]]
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
        vp = np.concatenate(eval_items(val_recs, val_lens))
        vy = np.concatenate([r["labels"] for r in val_recs])
        ap = average_precision_score(vy, vp)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tp = eval_items(test_recs, [len(r["sequence"]) for r in test_recs])
    ep = {k: eval_items([k], [L])[0] for k, L in extra_keys.items()} if extra_keys else {}
    return tp, ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["esm2_150m", "ankh_large"], required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))

    if args.model == "esm2_150m":
        fam = "esm"
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
        mod = EsmModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True).eval()
        start_idx, epochs = 27, 15
    else:
        fam = "ankh"
        tok = AutoTokenizer.from_pretrained("ElnaggarLab/ankh-large", local_files_only=True)
        mod = T5EncoderModel.from_pretrained("ElnaggarLab/ankh-large", local_files_only=True).float().eval()
        start_idx, epochs = 46, 14

    seqs_all = {r["pdb_id"]: r["sequence"] for r in atlas}
    seqs_all["champ_7fee"] = champ_7fee["sequence"]
    seqs_all["sert_7lia"] = sert["seq_7lia"]

    cached_h = {}
    with torch.no_grad():
        for k, s in seqs_all.items():
            cs = re.sub(r"[UZOB]", "X", s)
            enc = tok(cs, return_tensors="pt")
            out = mod(**enc, output_hidden_states=True)
            cached_h[k] = out.hidden_states[start_idx][0].cpu()
    print(f"[{args.model}] Cached hidden states for {len(cached_h)} seqs")

    y_all = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in atlas])
    y_7 = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    ps_7 = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
    y_s = np.array(sert["labels_7lia"], dtype=np.int32)
    chol1 = set(sert["sites"]["CHOL1_7LIA"]["7LIA_CLR_925"])
    chol3 = set(sert["sites"]["CHOL3_5I6X"]["5I6X_CLR_702"])
    y_c1 = np.array([1 if int(r) in chol1 else 0 for r in sert["resids_7lia"]], dtype=np.int32)
    y_c3 = np.array([1 if int(r) in chol3 else 0 for r in sert["resids_7lia"]], dtype=np.int32)

    nc_recs = [r for r in atlas if r["family"] != "Cannabinoid"]
    tr_nc = [r for r in nc_recs if r["super_fold"] != 3]
    va_nc = [r for r in nc_recs if r["super_fold"] == 3]

    seeds = [42, 101, 202]
    per_seed = []
    for seed in seeds:
        t0 = time.time()
        oof = [None] * len(atlas)
        sert_folds = []
        for f in range(5):
            val_f = (f + 1) % 5
            tr = [r for r in atlas if r["super_fold"] not in (f, val_f)]
            va = [r for r in atlas if r["super_fold"] == val_f]
            te_idx = [i for i, r in enumerate(atlas) if r["super_fold"] == f]
            te = [atlas[i] for i in te_idx]
            tp, ex = train_fold(fam, mod, cached_h, start_idx, tr, va, te, {"sert_7lia": len(sert["seq_7lia"])}, epochs, seed + f)
            for idx, p in zip(te_idx, tp):
                oof[idx] = p
            sert_folds.append(ex["sert_7lia"])
        oof_cat = np.concatenate(oof)
        sert_p = np.mean(sert_folds, axis=0)

        _, ex7 = train_fold(fam, mod, cached_h, start_idx, tr_nc, va_nc, [va_nc[0]], {"champ_7fee": len(champ_7fee["sequence"])}, epochs, seed + 50)
        p7 = ex7["champ_7fee"]

        row = {
            "seed": seed,
            "gpcr_auc": round(float(roc_auc_score(y_all, oof_cat)), 4),
            "gpcr_pr": round(float(average_precision_score(y_all, oof_cat)), 4),
            "fee7_auc": round(float(roc_auc_score(y_7, p7)), 4),
            "fee7_pr": round(float(average_precision_score(y_7, p7)), 4),
            "fee7_rho_ps": round(float(spearmanr(p7, ps_7)[0]), 4),
            "sert_auc": round(float(roc_auc_score(y_s, sert_p)), 4),
            "sert_pr": round(float(average_precision_score(y_s, sert_p)), 4),
            "sert_chol1_auc": round(float(roc_auc_score(y_c1, sert_p)), 4),
            "sert_chol3_auc": round(float(roc_auc_score(y_c3, sert_p)), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        per_seed.append(row)
        print(f"[{args.model}] seed={seed} ({row['elapsed_s']}s): {row}")

    summary = {"model": args.model, "per_seed": per_seed, "mean_std": {}}
    for k in ["gpcr_auc", "gpcr_pr", "fee7_auc", "fee7_pr", "fee7_rho_ps", "sert_auc", "sert_pr", "sert_chol1_auc", "sert_chol3_auc"]:
        vals = [r[k] for r in per_seed]
        summary["mean_std"][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}
    print(f"\n[{args.model}] 3-SEED SUMMARY (mean ± std):")
    for k, v in summary["mean_std"].items():
        print(f"  {k:16s}: {v['mean']:.4f} ± {v['std']:.4f}")

    out_path = os.path.join(OUT_DIR, f"control2b_multiseed_{args.model}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
