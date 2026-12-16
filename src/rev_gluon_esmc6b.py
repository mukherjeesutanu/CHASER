"""Revision Suite on gluon for biohub/ESMC-6B:
1. Save frozen Probe MLP OOF predictions + run all 3 permutation controls (LogReg, RF, MLP).
2. Equalized top-2 block (layers 78-79), 12-epoch finetuning on 55 GPCRs + 7FEE.
3. Fixed Control #3B (complex-grouped 5 folds, 19 strictly non-GPCR + 4 non-Class-A GPCR controls,
   SERT with/without dDAT homolog Q7K4Y6).
"""

import copy
import gc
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
from safetensors.torch import load_file
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
STEROL_SET = set("LIVFWY")
POLAR_CHG_SET = set("DENQKRST")
NON_CLASS_A_GPCRS = {"P56726", "Q9ULV1", "P34998", "Q9UBS5"}


def load_esmc_6b_local():
    snap = glob.glob("/home/suman/.cache/huggingface/hub/models--biohub--ESMC-6B/snapshots/*")[0]
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))
    def remap(k):
        if k.endswith("._extra_state"): return None
        nk = k[5:] if k.startswith("esmc.") else k
        if nk.startswith("lm_head."): nk = "sequence_head." + nk[len("lm_head."):]
        nk = nk.replace(".attn.layernorm_qkv.layer_norm_", ".attn.layernorm_qkv.0.")
        nk = nk.replace(".attn.layernorm_qkv.weight", ".attn.layernorm_qkv.1.weight")
        nk = nk.replace(".ffn.layer_norm_", ".ffn.0.")
        nk = nk.replace(".ffn.fc1_weight", ".ffn.1.weight")
        nk = nk.replace(".ffn.fc2_weight", ".ffn.3.weight")
        return nk
    sd = {}
    for fn in sorted(set(idx["weight_map"].values())):
        part = load_file(f"{snap}/{fn}", device="cpu")
        for k, v in part.items():
            nk = remap(k)
            if nk is not None: sd[nk] = v
    tok = get_esmc_model_tokenizers()
    mod = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False)
    mod.load_state_dict(sd, strict=True); mod.eval()
    return mod, tok


def zeroshot_contrast(seq, emb):
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    sm = np.array([c in STEROL_SET for c in seq]); pm = np.array([c in POLAR_CHG_SET for c in seq])
    mu_s = emb_n[sm].mean(axis=0); mu_s /= np.clip(np.linalg.norm(mu_s), 1e-8, None)
    mu_p = emb_n[pm].mean(axis=0); mu_p /= np.clip(np.linalg.norm(mu_p), 1e-8, None)
    return ((emb_n @ mu_s) - (emb_n @ mu_p)).astype(np.float32)


def train_mlp_probe(X_tr, y_tr, X_te, seed=42, epochs=35, lr=8e-4):
    torch.manual_seed(seed)
    sc = StandardScaler(); X_tr_s = sc.fit_transform(X_tr).astype(np.float32); X_te_s = sc.transform(X_te).astype(np.float32)
    pos = max(float(y_tr.sum()), 1.0); neg = max(float(len(y_tr) - pos), 1.0)
    pw = torch.tensor([neg / pos], dtype=torch.float32)
    model = nn.Sequential(nn.Linear(X_tr_s.shape[1], 128), nn.GELU(), nn.Dropout(0.35), nn.Linear(128, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.float32))), batch_size=512, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad(); loss_fn(model(xb).squeeze(-1), yb).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X_te_s)).squeeze(-1)).numpy()


def fit_predict_probe(kind, X_tr, y_tr, X_te, seed=42):
    if kind == "LogReg":
        sc = StandardScaler()
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(sc.fit_transform(X_tr), y_tr)
        return clf.predict_proba(sc.transform(X_te))[:, 1]
    elif kind == "RandomForest":
        clf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", random_state=seed, n_jobs=16)
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)[:, 1]
    elif kind == "MLP":
        return train_mlp_probe(X_tr, y_tr, X_te, seed=seed)
    raise ValueError(kind)


class TokenHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(dropout), nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)


class TopEsmcFinetuner(nn.Module):
    def __init__(self, base_esmc, start_block=78):
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in base_esmc.transformer.blocks[start_block:]])
        self.norm = copy.deepcopy(base_esmc.transformer.norm)
        self.head = TokenHead(2560, dropout=0.35)
    def forward(self, h, seq_id):
        B, T = seq_id.shape
        cid = torch.ones((B, T), dtype=torch.int64, device=h.device)
        for blk in self.blocks:
            h = blk(h, seq_id, None, None, cid)
        return self.head(self.norm(h))


def train_esmc_top2(base_esmc, cached_h, train_recs, val_recs, test_recs, extra_keys, id_field="pdb_id", epochs=12, seed=42, batch_size=4, mask_key=None):
    torch.manual_seed(seed)
    model = TopEsmcFinetuner(base_esmc, start_block=78)
    bb_params = list(model.blocks.parameters()) + list(model.norm.parameters())
    if mask_key:
        all_y = np.concatenate([np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"]) for r in train_recs])
    else:
        all_y = np.concatenate([r["labels"] for r in train_recs])
    pos_w = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    opt = torch.optim.AdamW([{"params": bb_params, "lr": 2.5e-5, "weight_decay": 0.02}, {"params": model.head.parameters(), "lr": 4e-4, "weight_decay": 0.02}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def collate(recs):
        B = len(recs); T = max(cached_h[r[id_field]].shape[0] for r in recs)
        hp = torch.zeros((B, T, 2560)); sid = torch.zeros((B, T), dtype=torch.bool)
        ym = torch.zeros((B, T)); mm = torch.zeros((B, T), dtype=torch.bool)
        for bi, r in enumerate(recs):
            h = cached_h[r[id_field]]; t = h.shape[0]; L = len(r["sequence"])
            hp[bi, :t] = h; sid[bi, :t] = True
            ym[bi, 1:L + 1] = torch.tensor(r["labels"], dtype=torch.float32)
            mm[bi, 1:L + 1] = torch.tensor(r[mask_key], dtype=torch.bool) if (mask_key and mask_key in r) else True
        return hp, sid, ym, mm

    def eval_keys(keys, lens):
        model.eval(); out = []
        with torch.no_grad():
            for k, L in zip(keys, lens):
                h = cached_h[k].unsqueeze(0); sid = torch.ones((1, h.shape[1]), dtype=torch.bool)
                out.append(torch.sigmoid(model(h, sid)[0, 1:L + 1]).numpy())
        return out

    best_ap, best_st = -1.0, None; rng = np.random.default_rng(seed)
    val_keys = [r[id_field] for r in val_recs]; val_lens = [len(r["sequence"]) for r in val_recs]
    for _ in range(epochs):
        model.train()
        nl = [(len(r["sequence"]) + rng.integers(-30, 31), i) for i, r in enumerate(train_recs)]
        nl.sort()
        batches = [[train_recs[i] for _, i in nl[s:s + batch_size]] for s in range(0, len(nl), batch_size)]
        for bi_ord in rng.permutation(len(batches)):
            hp, sid, ym, mm = collate(batches[bi_ord])
            opt.zero_grad(); logits = model(hp, sid); l = loss_fn(logits[mm], ym[mm])
            w = torch.where(ym[mm] > 0.5, pos_w, 1.0)
            (l * w).mean().backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        vp = eval_keys(val_keys, val_lens)
        if mask_key:
            vp_m = np.concatenate([p[np.array(r[mask_key], dtype=bool)] if mask_key in r else p for p, r in zip(vp, val_recs)])
            vy_m = np.concatenate([np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"]) for r in val_recs])
        else:
            vp_m = np.concatenate(vp); vy_m = np.concatenate([r["labels"] for r in val_recs])
        ap = average_precision_score(vy_m, vp_m)
        if ap > best_ap:
            best_ap = ap; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    tp = eval_keys([r[id_field] for r in test_recs], [len(r["sequence"]) for r in test_recs])
    ep = {k: eval_keys([k], [L])[0] for k, L in extra_keys.items()} if extra_keys else {}
    return tp, ep


def deduplicate_gpcr_uniprot(records):
    by_up = {}
    for r in records:
        u = r["uniprot_id"]
        if u not in by_up:
            by_up[u] = {"pdb_id": u, "uniprot_id": u, "super_fold": r["super_fold"], "sequence": r["sequence"], "labels": list(r["labels"]), "mapped_mask": list(r["mapped_mask"])}
        else:
            for i in range(len(r["labels"])):
                by_up[u]["labels"][i] = max(by_up[u]["labels"][i], r["labels"][i])
                by_up[u]["mapped_mask"][i] = max(by_up[u]["mapped_mask"][i], r["mapped_mask"][i])
    out = list(by_up.values())
    for r in out:
        r["n_res"] = len(r["sequence"])
    return out


def main():
    torch.set_num_threads(32)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    atlas_wt_raw = json.load(open(os.path.join(OUT_DIR, "atlas_uniprot_full.json")))
    gpcr_wt = deduplicate_gpcr_uniprot(atlas_wt_raw)
    nongpcr = json.load(open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))

    t0 = time.time()
    mod, tok = load_esmc_6b_local()
    print(f"Loaded ESMC-6B in {time.time()-t0:.1f}s")

    seqs_all = {r["pdb_id"]: r["sequence"] for r in atlas}
    seqs_all["champ_7fee"] = champ_7fee["sequence"]
    seqs_all["sert_7lia"] = sert["seq_7lia"]
    seqs_all["SERT_WT"] = sert["uniprot_seq"]
    for r in gpcr_wt + nongpcr:
        seqs_all[r["uniprot_id"]] = r["sequence"]

    embs, cached_h = {}, {}
    with torch.no_grad():
        for i, (k, seq) in enumerate(seqs_all.items(), 1):
            L = len(seq)
            x = tok(re.sub(r"[UZOB]", "X", seq), return_tensors="pt")["input_ids"]
            out = mod(sequence_tokens=x, sequence_id=(x != tok.pad_token_id))
            embs[k] = out.embeddings[0, 1:L + 1].cpu().numpy().astype(np.float32)
            cached_h[k] = out.hidden_states[77][0].cpu()
            if i % 30 == 0 or i == len(seqs_all):
                print(f"  Extract {i}/{len(seqs_all)} ({time.time()-t0:.1f}s)")

    y_all = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in atlas])
    y_list = [np.array(r["labels"], dtype=np.int32) for r in atlas]
    folds = np.array([r["super_fold"] for r in atlas])
    X_list = [embs[r["pdb_id"]] for r in atlas]

    # 1. Save Frozen Probe MLP OOF & run all 3 permutation controls
    oof_mlp = [None] * len(atlas)
    for f in range(5):
        tr = [i for i in range(len(atlas)) if folds[i] != f]; te = [i for i in range(len(atlas)) if folds[i] == f]
        pr = fit_predict_probe("MLP", np.vstack([X_list[i] for i in tr]), np.concatenate([y_list[i] for i in tr]), np.vstack([X_list[i] for i in te]), seed=42)
        p = 0
        for i in te:
            L = len(y_list[i]); oof_mlp[i] = pr[p:p + L]; p += L
    probe_mlp_oof = np.concatenate(oof_mlp)

    rng = np.random.default_rng(123)
    perm_res = {}
    for kind in ("LogReg", "RandomForest", "MLP"):
        oof_p = [None] * len(atlas)
        for f in range(5):
            tr = [i for i in range(len(atlas)) if folds[i] != f]; te = [i for i in range(len(atlas)) if folds[i] == f]
            pr = fit_predict_probe(kind, np.vstack([X_list[i] for i in tr]), np.concatenate([rng.permutation(y_list[i]) for i in tr]), np.vstack([X_list[i] for i in te]), seed=42 + f)
            p = 0
            for i in te:
                L = len(y_list[i]); oof_p[i] = pr[p:p + L]; p += L
        pc = np.concatenate(oof_p)
        perm_res[kind] = {"roc_auc": round(float(roc_auc_score(y_all, pc)), 4), "pr_auc": round(float(average_precision_score(y_all, pc)), 4)}
    print("ESMC-6B Perm Controls:", perm_res)

    # 2. Equalized Top-2 / 12-Epoch Finetuning Ablation (matching 150M, 650M, ProtT5, Ankh)
    oof_12 = [None] * len(atlas)
    for f in range(5):
        vf = (f + 1) % 5
        tr = [r for r in atlas if r["super_fold"] not in (f, vf)]
        va = [r for r in atlas if r["super_fold"] == vf]
        ti = [i for i, r in enumerate(atlas) if r["super_fold"] == f]
        tp, _ = train_esmc_top2(mod, cached_h, tr, va, [atlas[i] for i in ti], {}, epochs=12, seed=42 + f)
        for i, p in zip(ti, tp): oof_12[i] = p
    oof_12 = np.concatenate(oof_12)
    nc = [r for r in atlas if r["family"] != "Cannabinoid"]
    _, ex7 = train_esmc_top2(mod, cached_h, [r for r in nc if r["super_fold"] != 3], [r for r in nc if r["super_fold"] == 3], [], {"champ_7fee": len(champ_7fee["sequence"])}, epochs=12, seed=99)
    p7_12 = ex7["champ_7fee"]
    print(f"ESMC-6B 12ep GPCR AUC={roc_auc_score(y_all, oof_12):.4f} PR={average_precision_score(y_all, oof_12):.4f} | 7FEE AUC={roc_auc_score(champ_7fee['labels_champ'], p7_12):.4f}")

    # 3. Fixed Control #3B (complex-grouped cg_fold, 19 strictly non-GPCR, SERT with/without dDAT Q7K4Y6)
    y_ng = np.concatenate([r["labels"] for r in nongpcr])
    strict_m = np.concatenate([np.full(r["n_res"], r["uniprot_id"] not in NON_CLASS_A_GPCRS, dtype=bool) for r in nongpcr])
    zs_ng = np.concatenate([zeroshot_contrast(r["sequence"], embs[r["uniprot_id"]]) for r in nongpcr])

    tr_g = [r for r in gpcr_wt if r["super_fold"] != 3]
    va_g = [r for r in gpcr_wt if r["super_fold"] == 3]
    ng_keys = {r["uniprot_id"]: r["n_res"] for r in nongpcr}; ng_keys["sert_7lia"] = len(sert["seq_7lia"])
    _, gpcr_ex = train_esmc_top2(mod, cached_h, tr_g, va_g, [], ng_keys, id_field="uniprot_id", epochs=12, seed=42, mask_key="mapped_mask")
    gpcr_ng = np.concatenate([gpcr_ex[r["uniprot_id"]] for r in nongpcr])

    oof_ng, oof_comb, sert_comb_f, sert_wt_f, sert_noddat_f = [None] * len(nongpcr), [None] * len(nongpcr), [], [], []
    for f in range(5):
        vf = (f + 1) % 5
        tr_n = [r for r in nongpcr if r["cg_fold"] not in (f, vf)]
        va_n = [r for r in nongpcr if r["cg_fold"] == vf]
        ti = [i for i, r in enumerate(nongpcr) if r["cg_fold"] == f]
        te_n = [nongpcr[i] for i in ti]
        tp_n, _ = train_esmc_top2(mod, cached_h, tr_n, va_n, te_n, {}, id_field="uniprot_id", epochs=12, seed=42 + f)
        for i, p in zip(ti, tp_n): oof_ng[i] = p
        tp_c, ex_c = train_esmc_top2(mod, cached_h, tr_g + tr_n, va_g + va_n, te_n, {"sert_7lia": len(sert["seq_7lia"]), "SERT_WT": len(sert["uniprot_seq"])}, id_field="uniprot_id", epochs=12, seed=100 + f, mask_key="mapped_mask")
        for i, p in zip(ti, tp_c): oof_comb[i] = p
        sert_comb_f.append(ex_c["sert_7lia"]); sert_wt_f.append(ex_c["SERT_WT"])

        tr_nd = [r for r in tr_n if r["uniprot_id"] != "Q7K4Y6"]; va_nd = [r for r in va_n if r["uniprot_id"] != "Q7K4Y6"]
        _, ex_nd = train_esmc_top2(mod, cached_h, tr_g + tr_nd, va_g + va_nd, [], {"sert_7lia": len(sert["seq_7lia"])}, id_field="uniprot_id", epochs=12, seed=100 + f, mask_key="mapped_mask")
        sert_noddat_f.append(ex_nd["sert_7lia"])

    oof_ng_cat, oof_comb_cat = np.concatenate(oof_ng), np.concatenate(oof_comb)
    s_comb, s_wt, s_nd = np.mean(sert_comb_f, axis=0), np.mean(sert_wt_f, axis=0), np.mean(sert_noddat_f, axis=0)
    y_s = np.array(sert["labels_7lia"], dtype=np.int32); y_swt = np.array(sert["labels_wt"], dtype=np.int32)
    chol1 = set(sert["sites"]["CHOL1_7LIA"]["7LIA_CLR_925"]); chol3 = set(sert["sites"]["CHOL3_5I6X"]["5I6X_CLR_702"])
    y_c1 = np.array([1 if int(r) in chol1 else 0 for r in sert["resids_7lia"]], dtype=np.int32)
    y_c3 = np.array([1 if int(r) in chol3 else 0 for r in sert["resids_7lia"]], dtype=np.int32)

    out_json = {
        "perm_controls": perm_res,
        "top2_12ep": {
            "roc_auc": round(float(roc_auc_score(y_all, oof_12)), 4),
            "pr_auc": round(float(average_precision_score(y_all, oof_12)), 4),
            "cb1_7fee_auc": round(float(roc_auc_score(champ_7fee["labels_champ"], p7_12)), 4),
            "cb1_7fee_pr": round(float(average_precision_score(champ_7fee["labels_champ"], p7_12)), 4),
            "cb1_7fee_rho_ps": round(float(spearmanr(p7_12, champ_7fee["max_contact_ps"])[0]), 4),
        },
        "control3b": {
            "n_nongpcr_all": len(nongpcr),
            "n_nongpcr_strict": int(sum(1 for r in nongpcr if r["uniprot_id"] not in NON_CLASS_A_GPCRS)),
            "nongpcr_23": {
                "zeroshot_auc": round(float(roc_auc_score(y_ng, zs_ng)), 4),
                "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng, gpcr_ng)), 4),
                "nongpcr_cv_auc": round(float(roc_auc_score(y_ng, oof_ng_cat)), 4),
                "combined_cv_auc": round(float(roc_auc_score(y_ng, oof_comb_cat)), 4),
                "combined_cv_pr": round(float(average_precision_score(y_ng, oof_comb_cat)), 4),
            },
            "nongpcr_19_strict": {
                "zeroshot_auc": round(float(roc_auc_score(y_ng[strict_m], zs_ng[strict_m])), 4),
                "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng[strict_m], gpcr_ng[strict_m])), 4),
                "nongpcr_cv_auc": round(float(roc_auc_score(y_ng[strict_m], oof_ng_cat[strict_m])), 4),
                "combined_cv_auc": round(float(roc_auc_score(y_ng[strict_m], oof_comb_cat[strict_m])), 4),
                "combined_cv_pr": round(float(average_precision_score(y_ng[strict_m], oof_comb_cat[strict_m])), 4),
            },
            "sert_7lia_ood": {
                "gpcr_only_auc": round(float(roc_auc_score(y_s, gpcr_ex["sert_7lia"])), 4),
                "gpcr_only_pr": round(float(average_precision_score(y_s, gpcr_ex["sert_7lia"])), 4),
                "combined_multifold_auc": round(float(roc_auc_score(y_s, s_comb)), 4),
                "combined_multifold_pr": round(float(average_precision_score(y_s, s_comb)), 4),
                "combined_chol1_auc": round(float(roc_auc_score(y_c1, s_comb)), 4),
                "combined_chol3_auc": round(float(roc_auc_score(y_c3, s_comb)), 4),
                "combined_noddat_auc": round(float(roc_auc_score(y_s, s_nd)), 4),
                "combined_noddat_chol1": round(float(roc_auc_score(y_c1, s_nd)), 4),
                "combined_noddat_chol3": round(float(roc_auc_score(y_c3, s_nd)), 4),
                "sert_wt_full_auc": round(float(roc_auc_score(y_swt, s_wt)), 4),
            },
        },
    }
    with open(os.path.join(OUT_DIR, "rev_gluon_esmc6b.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    np.savez_compressed(os.path.join(OUT_DIR, "rev_gluon_esmc6b_oof.npz"), probe_mlp_oof=probe_mlp_oof, ft_oof_12ep=oof_12, ft_7fee_12ep=p7_12)
    print("Saved rev_gluon_esmc6b.json and npz.")


if __name__ == "__main__":
    main()
