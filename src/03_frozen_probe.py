"""Evaluate frozen ESM-2 per-residue embeddings (LogReg, RandomForest, MLP) with strict
Family-Out, Superfamily-Out, Leave-Cannabinoid-Out (7FEE), and Cross-Family (SERT) splits,
including TM-only evaluation and label-permutation controls."""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"
EMB_DIR = os.path.join(OUT_DIR, "embeddings")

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


def train_mlp_probe(X_tr, y_tr, X_te, seed=42, epochs=35, lr=1e-3, hidden=128):
    torch.manual_seed(seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    pos = max(float(y_tr.sum()), 1.0)
    neg = max(float(len(y_tr) - pos), 1.0)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(X_tr_s.shape[1], hidden),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(hidden, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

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
        probs = torch.sigmoid(model(torch.from_numpy(X_te_s)).squeeze(-1)).numpy()
    return probs


def fit_predict_probe(kind, X_tr, y_tr, X_te):
    if kind == "LogReg":
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=42)
        clf.fit(X_tr_s, y_tr)
        return clf.predict_proba(X_te_s)[:, 1]
    elif kind == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)[:, 1]
    elif kind == "MLP":
        return train_mlp_probe(X_tr, y_tr, X_te)
    else:
        raise ValueError(kind)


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


def run_cv_benchmark(atlas, embs_dict, attn_dict, fold_key="fold", kinds=("LogReg", "RandomForest", "MLP"), permute=False):
    n_prot = len(atlas)
    X_list = [np.hstack([embs_dict[r["pdb_id"]], attn_dict[r["pdb_id"]]]) for r in atlas]
    y_list = [np.array(r["labels"], dtype=np.int32) for r in atlas]
    tm_list = [tm_mask_from_seq(r["sequence"]) for r in atlas]
    folds = np.array([r[fold_key] for r in atlas])

    rng = np.random.default_rng(123)
    results = {}
    oof_preds = {}

    for kind in kinds:
        oof = [np.zeros(len(y_list[i]), dtype=np.float32) for i in range(n_prot)]
        for f in range(5):
            tr_idx = [i for i in range(n_prot) if folds[i] != f]
            te_idx = [i for i in range(n_prot) if folds[i] == f]
            X_tr = np.vstack([X_list[i] for i in tr_idx])
            if permute:
                y_tr = np.concatenate([rng.permutation(y_list[i]) for i in tr_idx])
            else:
                y_tr = np.concatenate([y_list[i] for i in tr_idx])
            X_te = np.vstack([X_list[i] for i in te_idx])
            preds = fit_predict_probe(kind, X_tr, y_tr, X_te)
            pos = 0
            for i in te_idx:
                L = len(y_list[i])
                oof[i] = preds[pos:pos + L]
                pos += L

        y_all = np.concatenate(y_list)
        p_all = np.concatenate(oof)
        tm_all = np.concatenate(tm_list)
        slices = []
        pos = 0
        for y in y_list:
            slices.append((pos, pos + len(y)))
            pos += len(y)
        results[kind] = compute_metrics(y_all, p_all, slices, tm_all)
        oof_preds[kind] = p_all
    return results, oof_preds


def main():
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))

    summary = {}
    for tag in ["esm2_8m", "esm2_150m"]:
        embs = dict(np.load(os.path.join(EMB_DIR, f"atlas_{tag}.npz")))
        attns = dict(np.load(os.path.join(EMB_DIR, f"atlas_{tag}_attn.npz")))

        res_fam, _ = run_cv_benchmark(atlas, embs, attns, fold_key="fold", kinds=("LogReg", "RandomForest", "MLP"))
        res_sup, oof_sup = run_cv_benchmark(atlas, embs, attns, fold_key="super_fold", kinds=("LogReg", "RandomForest", "MLP"))
        res_perm, _ = run_cv_benchmark(atlas, embs, attns, fold_key="super_fold", kinds=("LogReg",), permute=True)

        print(f"\n=== FROZEN PROBE ({tag}) | Family-Out 5-fold CV ===")
        for k, v in res_fam.items():
            print(f"  {k:12s} | ROC-AUC={v['roc_auc']:.4f} | PR-AUC={v['pr_auc']:.4f} | TM_AUC={v['tm_roc_auc']:.4f} | Top25Rec={v['top25_recall']:.4f}")

        print(f"=== FROZEN PROBE ({tag}) | Superfamily-Out 5-fold CV (max cross-fold seq id < 40%) ===")
        for k, v in res_sup.items():
            print(f"  {k:12s} | ROC-AUC={v['roc_auc']:.4f} | PR-AUC={v['pr_auc']:.4f} | TM_AUC={v['tm_roc_auc']:.4f} | Top25Rec={v['top25_recall']:.4f}")
        print(f"  PermutedCtrl | ROC-AUC={res_perm['LogReg']['roc_auc']:.4f} | PR-AUC={res_perm['LogReg']['pr_auc']:.4f}")

        # Leave-Cannabinoid-Out on CHAMP 7FEE
        non_cann = [r for r in atlas if r["family"] != "Cannabinoid"]
        X_tr_nc = np.vstack([np.hstack([embs[r["pdb_id"]], attns[r["pdb_id"]]]) for r in non_cann])
        y_tr_nc = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in non_cann])

        f7 = np.load(os.path.join(EMB_DIR, f"7fee_{tag}.npz"))
        X_7fee = np.hstack([f7["emb"], f7["attn_feats"]])
        y_7fee = np.array(champ_7fee["labels_champ"], dtype=np.int32)
        ps_7fee = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
        tm_7fee = tm_mask_from_seq(champ_7fee["sequence"])

        # Train on all 55 GPCRs for SERT out-of-family test
        X_tr_all = np.vstack([np.hstack([embs[r["pdb_id"]], attns[r["pdb_id"]]]) for r in atlas])
        y_tr_all = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in atlas])

        fs = np.load(os.path.join(EMB_DIR, f"sert_7lia_{tag}.npz"))
        X_sert = np.hstack([fs["emb"], fs["attn_feats"]])
        y_sert = np.array(sert["labels_7lia"], dtype=np.int32)
        tm_sert = tm_mask_from_seq(sert["seq_7lia"])

        res_7fee, preds_7fee = {}, {}
        res_sert, preds_sert = {}, {}
        print(f"\n=== LEAVE-CANNABINOID-OUT: CHAMP 7FEE ({tag}) ===")
        for kind in ("LogReg", "RandomForest", "MLP"):
            p7 = fit_predict_probe(kind, X_tr_nc, y_tr_nc, X_7fee)
            m7 = compute_metrics(y_7fee, p7, tm_masks=tm_7fee)
            rho, _ = spearmanr(p7, ps_7fee)
            m7["spearman_ps"] = round(float(rho), 4)
            m7["top25_recall"] = round(float(y_7fee[np.argsort(-p7)[:25]].sum() / y_7fee.sum()), 4)
            res_7fee[kind] = m7
            preds_7fee[kind] = p7
            print(f"  {kind:12s} | ROC-AUC={m7['roc_auc']:.4f} | PR-AUC={m7['pr_auc']:.4f} | TM_AUC={m7['tm_roc_auc']:.4f} | Top25Rec={m7['top25_recall']:.4f} | Spearman_ps={m7['spearman_ps']:.4f}")

        print(f"=== CROSS-FAMILY OOD TEST: SERT 7LIA ({tag}) ===")
        for kind in ("LogReg", "RandomForest", "MLP"):
            ps = fit_predict_probe(kind, X_tr_all, y_tr_all, X_sert)
            ms = compute_metrics(y_sert, ps, tm_masks=tm_sert)
            ms["top30_recall"] = round(float(y_sert[np.argsort(-ps)[:30]].sum() / y_sert.sum()), 4)
            res_sert[kind] = ms
            preds_sert[kind] = ps
            print(f"  {kind:12s} | ROC-AUC={ms['roc_auc']:.4f} | PR-AUC={ms['pr_auc']:.4f} | TM_AUC={ms['tm_roc_auc']:.4f} | Top30Rec={ms['top30_recall']:.4f}")

        np.savez_compressed(os.path.join(OUT_DIR, f"probe_preds_7fee_{tag}.npz"), **preds_7fee)
        np.savez_compressed(os.path.join(OUT_DIR, f"probe_preds_sert_{tag}.npz"), **preds_sert)
        np.savez_compressed(os.path.join(OUT_DIR, f"probe_oof_super_{tag}.npz"), **oof_sup)

        summary[tag] = {
            "family_out_cv": res_fam,
            "superfamily_out_cv": res_sup,
            "permutation_ctrl": res_perm,
            "leave_cannabinoid_out_7fee": res_7fee,
            "cross_family_sert": res_sert,
        }

    with open(os.path.join(OUT_DIR, "frozen_probe_results.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
