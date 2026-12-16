"""Revision Suite (Local):
1. Uniform ZS_Emb_SterolContrast for ESM-2 8M & 150M + full zero-shot range.
2. Permutation controls across ALL 3 frozen probes (LogReg, RF, MLP) for ESM-2 8M & 150M.
3. Context-aware 3D environment baseline (3D_Struct_Env_RF: 8A/12A C-alpha packing, HSE,
   hydrophobic rSASA patches, aromatic/sterol neighbor counts) + MD-free NanoShaper geometry on 7FEE.
4. 4-covariate Partial Spearman correlation on 7FEE (rSASA, |z-z_mid|, KD_win19, KD_res).
5. TM-matched 1,000-resample node-permutation + FWER max-head attention test (ESM-2 150M).
6. Equalized top-2 block (layers 28-29), 12-epoch finetuning ablation for ESM-2 150M.
"""

import copy
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_DIR = os.path.join(BASE_DIR, "data")
EMB_DIR = os.path.join(OUT_DIR, "embeddings")

MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA_ORDER)}
STEROL_SET = set("LIVFWY")
POLAR_CHG_SET = set("DENQKRST")
AROM_SET = set("WYF")


def kd_vectors(seq):
    kd = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    n = len(seq)
    win = np.array([kd[max(0, i - 9):min(n, i + 10)].mean() for i in range(n)], dtype=np.float32)
    return kd, win


def partial_spearman(x, y, covars):
    rx, ry = rankdata(x), rankdata(y)
    C = np.column_stack([np.ones(len(x)), rankdata(covars, axis=0)])
    bx, _, _, _ = np.linalg.lstsq(C, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(C, ry, rcond=None)
    return spearmanr(rx - C @ bx, ry - C @ by)


def compute_zs_sterol_contrast(seq, emb):
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    sm = np.array([c in STEROL_SET for c in seq])
    pm = np.array([c in POLAR_CHG_SET for c in seq])
    mu_s = emb_n[sm].mean(axis=0)
    mu_s /= np.clip(np.linalg.norm(mu_s), 1e-8, None)
    mu_p = emb_n[pm].mean(axis=0)
    mu_p /= np.clip(np.linalg.norm(mu_p), 1e-8, None)
    return ((emb_n @ mu_s) - (emb_n @ mu_p)).astype(np.float32)


def train_mlp_probe(X_tr, y_tr, X_te, seed=42, epochs=35, lr=1e-3):
    torch.manual_seed(seed)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float32)
    X_te_s = sc.transform(X_te).astype(np.float32)
    pos = max(float(y_tr.sum()), 1.0)
    neg = max(float(len(y_tr) - pos), 1.0)
    pw = torch.tensor([neg / pos], dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(X_tr_s.shape[1], 128),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(128, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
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


def fit_predict_probe(kind, X_tr, y_tr, X_te, seed=42):
    if kind == "LogReg":
        sc = StandardScaler()
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=seed)
        clf.fit(sc.fit_transform(X_tr), y_tr)
        return clf.predict_proba(sc.transform(X_te))[:, 1]
    elif kind == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=seed, n_jobs=8
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)[:, 1]
    elif kind == "MLP":
        return train_mlp_probe(X_tr, y_tr, X_te, seed=seed)
    raise ValueError(kind)


def compute_3d_env_features(pdb_path, resids, seq):
    parser = PDBParser(QUIET=True)
    sr = ShrakeRupley()
    struct = parser.get_structure("p", pdb_path)
    sr.compute(struct, level="R")
    res_obj = {res.id[1]: res for res in struct.get_residues()}
    L = len(resids)
    sasa = np.zeros(L, dtype=np.float32)
    rsasa = np.zeros(L, dtype=np.float32)
    ca_xyz = np.zeros((L, 3), dtype=np.float32)
    cb_xyz = np.zeros((L, 3), dtype=np.float32)
    valid = np.zeros(L, dtype=bool)
    for i, (rid, aa) in enumerate(zip(resids, seq)):
        ro = res_obj.get(int(rid))
        if ro is not None and "CA" in ro:
            valid[i] = True
            sasa[i] = float(getattr(ro, "sasa", 0.0))
            rsasa[i] = sasa[i] / MAX_ASA.get(aa, 200.0)
            ca_xyz[i] = ro["CA"].get_coord()
            cb_xyz[i] = ro["CB"].get_coord() if "CB" in ro else ca_xyz[i]
    z_ca = ca_xyz[:, 2]
    hydro_mask = np.array([a in "LIVFWYA" for a in seq])
    z_mid = float(np.median(z_ca[hydro_mask & valid]))
    abs_z = np.abs(z_ca - z_mid)
    kd, kd_win = kd_vectors(seq)

    # Local 3D packing & hydrophobic surface patches
    dmat = np.linalg.norm(ca_xyz[:, None, :] - ca_xyz[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 999.0)
    n_ca_8 = ((dmat <= 8.0) & valid[None, :]).sum(axis=1).astype(np.float32)
    n_ca_12 = ((dmat <= 12.0) & valid[None, :]).sum(axis=1).astype(np.float32)

    # Half-sphere exposure outward fraction along (CB - CA)
    vec = cb_xyz - ca_xyz
    vnorm = np.linalg.norm(vec, axis=1, keepdims=True)
    uvec = vec / np.clip(vnorm, 1e-6, None)
    hse_out = np.zeros(L, dtype=np.float32)
    for i in range(L):
        nb = (dmat[i] <= 10.0) & valid
        if nb.sum() > 0:
            disp = ca_xyz[nb] - ca_xyz[i]
            dots = disp @ uvec[i]
            hse_out[i] = float((dots > 0).mean())

    pos_kd = np.maximum(kd, 0.0)
    w8 = (dmat <= 8.0) & valid[None, :]
    w12 = (dmat <= 12.0) & valid[None, :]
    w10 = (dmat <= 10.0) & valid[None, :]
    patch_rsasa_8 = (w8 * rsasa[None, :]).sum(axis=1).astype(np.float32)
    patch_hydro_8 = (w8 * (rsasa * pos_kd)[None, :]).sum(axis=1).astype(np.float32)
    patch_hydro_12 = (w12 * (rsasa * pos_kd)[None, :]).sum(axis=1).astype(np.float32)

    arom_mask = np.array([a in AROM_SET for a in seq], dtype=np.float32)
    ster_mask = np.array([a in STEROL_SET for a in seq], dtype=np.float32)
    pol_mask = np.array([a in POLAR_CHG_SET for a in seq], dtype=np.float32)
    arom_10 = (w10 * arom_mask[None, :]).sum(axis=1).astype(np.float32)
    ster_10 = (w10 * ster_mask[None, :]).sum(axis=1).astype(np.float32)
    pol_10 = (w10 * pol_mask[None, :]).sum(axis=1).astype(np.float32)

    aa_oh = np.zeros((L, 20), dtype=np.float32)
    for i, a in enumerate(seq):
        if a in AA_IDX:
            aa_oh[i, AA_IDX[a]] = 1.0

    X_base = np.column_stack([rsasa, sasa, abs_z, z_ca - z_mid, kd, aa_oh]).astype(np.float32)
    X_env = np.column_stack([
        rsasa, sasa, abs_z, z_ca - z_mid,
        n_ca_8, n_ca_12, hse_out,
        patch_rsasa_8, patch_hydro_8, patch_hydro_12,
        arom_10, ster_10, pol_10,
        kd_win, kd, aa_oh
    ]).astype(np.float32)
    return X_base, X_env, rsasa, abs_z, kd, kd_win


def matched_node_attention_test(attn_sym, hs_mask, tm_mask, base_layer_idx, n_boot=1000, seed=42):
    """Draw n_boot random residue subsets of size N_hs matched on TM/non-TM composition,
    testing all |i-j|>=8 pairs induced by the sampled subset, with FWER max-stat across heads."""
    L = len(hs_mask)
    idx = np.arange(L)
    sep = np.abs(idx[:, None] - idx[None, :]) >= 8
    tri = np.triu(sep, k=8)

    tm_pos = np.where(hs_mask & tm_mask)[0]
    ntm_pos = np.where(hs_mask & (~tm_mask))[0]
    tm_pool = np.where((~hs_mask) & tm_mask)[0]
    ntm_pool = np.where((~hs_mask) & (~tm_mask))[0]
    n_tm, n_ntm = len(tm_pos), len(ntm_pos)

    a_mean = attn_sym.mean(dim=(0, 1)).numpy()
    a_max = attn_sym.amax(dim=(0, 1)).numpy()
    nL, nH = attn_sym.shape[0], attn_sym.shape[1]
    all_heads = attn_sym.numpy().reshape(nL * nH, L, L)
    # Use overall background (TM-matched pairs are normalized against background matrix)
    non_pair = tri & (~hs_mask[:, None] & ~hs_mask[None, :])
    bg_mean = float(a_mean[non_pair].mean())
    bg_max = float(a_max[non_pair].mean())
    bg_heads = all_heads[:, non_pair].mean(axis=1) + 1e-12

    hs_pair = tri & (hs_mask[:, None] & hs_mask[None, :])
    obs_mean = float(a_mean[hs_pair].mean() / (bg_mean + 1e-12))
    obs_max = float(a_max[hs_pair].mean() / (bg_max + 1e-12))
    obs_heads = all_heads[:, hs_pair].mean(axis=1) / bg_heads
    best_idx = int(np.argmax(obs_heads))
    bl, bh = divmod(best_idx, nH)
    obs_best_head = float(obs_heads[best_idx])

    rng = np.random.default_rng(seed)
    null_means, null_maxs, null_best_heads = [], [], []
    # Also compute matched non-hotspot pair baseline across the same 1,000 matched subsets
    for _ in range(n_boot):
        s_tm = rng.choice(tm_pool, size=n_tm, replace=False) if n_tm > 0 else np.array([], dtype=int)
        s_ntm = rng.choice(ntm_pool, size=n_ntm, replace=False) if n_ntm > 0 else np.array([], dtype=int)
        sub = np.concatenate([s_tm, s_ntm])
        # All |i-j| >= 8 upper triangle pairs among sub
        sub_mask = np.zeros(L, dtype=bool)
        sub_mask[sub] = True
        sp = tri & (sub_mask[:, None] & sub_mask[None, :])
        if sp.sum() == 0:
            continue
        null_means.append(float(a_mean[sp].mean() / (bg_mean + 1e-12)))
        null_maxs.append(float(a_max[sp].mean() / (bg_max + 1e-12)))
        h_folds = all_heads[:, sp].mean(axis=1) / bg_heads
        null_best_heads.append(float(np.max(h_folds)))

    null_means = np.array(null_means)
    null_maxs = np.array(null_maxs)
    null_best_heads = np.array(null_best_heads)
    # Fold enrichment relative to mean of TM-matched random 22-residue sets
    obs_vs_tm_mean = float(obs_mean / (null_means.mean() + 1e-12))
    obs_vs_tm_max = float(obs_max / (null_maxs.mean() + 1e-12))
    p_mean = float((1 + np.sum(null_means >= obs_mean)) / (len(null_means) + 1))
    p_max = float((1 + np.sum(null_maxs >= obs_max)) / (len(null_maxs) + 1))
    p_best_fwer = float((1 + np.sum(null_best_heads >= obs_best_head)) / (len(null_best_heads) + 1))
    return {
        "n_hs": int(hs_mask.sum()),
        "n_hs_tm": int(n_tm),
        "n_pairs_sep8": int(hs_pair.sum()),
        "fold_vs_global_bg": round(obs_mean, 3),
        "fold_vs_tm_matched": round(obs_vs_tm_mean, 3),
        "p_matched_mean": round(p_mean, 4),
        "max_fold_vs_tm_matched": round(obs_vs_tm_max, 3),
        "p_matched_max": round(p_max, 4),
        "best_head": f"L{base_layer_idx + bl}H{bh}",
        "best_head_fold_vs_global": round(obs_best_head, 3),
        "p_fwer_best_head": round(p_best_fwer, 4),
    }


def main():
    torch.set_num_threads(8)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))
    lftm_npz = np.load(os.path.join(OUT_DIR, "lftm_masks.npz"))
    lftm_all = lftm_npz["atlas_lftm"]
    lftm_7 = lftm_npz["lftm7"]

    y_all = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in atlas])
    y_7 = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    ps_7 = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
    y_s = np.array(sert["labels_7lia"], dtype=np.int32)
    folds = np.array([r["super_fold"] for r in atlas])

    # 1. Uniform ZS_Emb_SterolContrast & Full 3-probe Permutation Controls for ESM-2 8M & 150M
    print("=== 1. ZERO-SHOT CONTRAST & ALL-PROBE PERMUTATION CONTROLS (ESM-2 8M / 150M) ===")
    zs_oof, zs_7_sc, zs_s_sc = {}, {}, {}
    perm_res = {}
    for tag in ["esm2_8m", "esm2_150m"]:
        embs = dict(np.load(os.path.join(EMB_DIR, f"atlas_{tag}.npz")))
        attns = dict(np.load(os.path.join(EMB_DIR, f"atlas_{tag}_attn.npz")))
        f7 = np.load(os.path.join(EMB_DIR, f"7fee_{tag}.npz"))
        fs = np.load(os.path.join(EMB_DIR, f"sert_7lia_{tag}.npz"))

        zs_oof[tag] = np.concatenate([compute_zs_sterol_contrast(r["sequence"], embs[r["pdb_id"]]) for r in atlas])
        zs_7_sc[tag] = compute_zs_sterol_contrast(champ_7fee["sequence"], f7["emb"])
        zs_s_sc[tag] = compute_zs_sterol_contrast(sert["seq_7lia"], fs["emb"])
        print(f"  {tag} ZS_Emb_SterolContrast: AUC={roc_auc_score(y_all, zs_oof[tag]):.4f} "
              f"PR={average_precision_score(y_all, zs_oof[tag]):.4f} "
              f"LFTM_AUC={roc_auc_score(y_all[lftm_all], zs_oof[tag][lftm_all]):.4f}")

        X_list = [np.hstack([embs[r["pdb_id"]], attns[r["pdb_id"]]]) for r in atlas]
        y_list = [np.array(r["labels"], dtype=np.int32) for r in atlas]
        rng = np.random.default_rng(123)
        perm_res[tag] = {}
        for kind in ("LogReg", "RandomForest", "MLP"):
            oof_p = [None] * len(atlas)
            for f in range(5):
                tr = [i for i in range(len(atlas)) if folds[i] != f]
                te = [i for i in range(len(atlas)) if folds[i] == f]
                Xtr = np.vstack([X_list[i] for i in tr])
                ytr = np.concatenate([rng.permutation(y_list[i]) for i in tr])
                Xte = np.vstack([X_list[i] for i in te])
                pr = fit_predict_probe(kind, Xtr, ytr, Xte, seed=42 + f)
                pos = 0
                for i in te:
                    L = len(y_list[i])
                    oof_p[i] = pr[pos:pos + L]
                    pos += L
            pcat = np.concatenate(oof_p)
            perm_res[tag][kind] = {
                "roc_auc": round(float(roc_auc_score(y_all, pcat)), 4),
                "pr_auc": round(float(average_precision_score(y_all, pcat)), 4),
            }
        print(f"  {tag} Perm Controls: {perm_res[tag]}")

    # 2. Context-Aware 3D Environment Baseline (3D_Struct_Env_RF) + 7FEE NanoShaper Geometric Points
    print("\n=== 2. CONTEXT-AWARE 3D ENVIRONMENT BASELINE (3D_Struct_Env_RF) ===")
    Xbase_list, Xenv_list, y_list = [], [], []
    for r in atlas:
        p = r["pdb_id"]
        xb, xe, _, _, _, _ = compute_3d_env_features(os.path.join(DATA_DIR, "atlas", p, f"{p}_aa.pdb"), r["resids"], r["sequence"])
        Xbase_list.append(xb); Xenv_list.append(xe); y_list.append(np.array(r["labels"], dtype=np.int32))

    oof_env_rf = [None] * len(atlas)
    oof_base_rf = [None] * len(atlas)
    for f in range(5):
        tr = [i for i in range(len(atlas)) if folds[i] != f]
        te = [i for i in range(len(atlas)) if folds[i] == f]
        rf_b = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=8)
        rf_b.fit(np.vstack([Xbase_list[i] for i in tr]), np.concatenate([y_list[i] for i in tr]))
        pb = rf_b.predict_proba(np.vstack([Xbase_list[i] for i in te]))[:, 1]

        rf_e = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=8)
        rf_e.fit(np.vstack([Xenv_list[i] for i in tr]), np.concatenate([y_list[i] for i in tr]))
        pe = rf_e.predict_proba(np.vstack([Xenv_list[i] for i in te]))[:, 1]

        pos = 0
        for i in te:
            L = len(y_list[i])
            oof_base_rf[i] = pb[pos:pos + L]
            oof_env_rf[i] = pe[pos:pos + L]
            pos += L
    oof_base_rf = np.concatenate(oof_base_rf)
    oof_env_rf = np.concatenate(oof_env_rf)
    print(f"  3D_Struct_RF     : AUC={roc_auc_score(y_all, oof_base_rf):.4f} PR={average_precision_score(y_all, oof_base_rf):.4f} "
          f"LFTM_AUC={roc_auc_score(y_all[lftm_all], oof_base_rf[lftm_all]):.4f} LFTM_PR={average_precision_score(y_all[lftm_all], oof_base_rf[lftm_all]):.4f}")
    print(f"  3D_Struct_Env_RF : AUC={roc_auc_score(y_all, oof_env_rf):.4f} PR={average_precision_score(y_all, oof_env_rf):.4f} "
          f"LFTM_AUC={roc_auc_score(y_all[lftm_all], oof_env_rf[lftm_all]):.4f} LFTM_PR={average_precision_score(y_all[lftm_all], oof_env_rf[lftm_all]):.4f}")

    # Leave-Cannabinoid-Out 7FEE for 3D_Struct_Env_RF + MD-free NanoShaper geometric contributing_points
    xb7, xe7, rs7, az7, kd7, kd_win7 = compute_3d_env_features(os.path.join(DATA_DIR, "champ_7fee", "7fee_fixed.pdb"), champ_7fee["resids"], champ_7fee["sequence"])
    non_cann = [i for i, r in enumerate(atlas) if r["family"] != "Cannabinoid"]
    rf_b7 = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=8)
    rf_b7.fit(np.vstack([Xbase_list[i] for i in non_cann]), np.concatenate([y_list[i] for i in non_cann]))
    p7_base_rf = rf_b7.predict_proba(xb7)[:, 1]

    rf_e7 = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=8)
    rf_e7.fit(np.vstack([Xenv_list[i] for i in non_cann]), np.concatenate([y_list[i] for i in non_cann]))
    p7_env_rf = rf_e7.predict_proba(xe7)[:, 1]

    # Pure geometric NanoShaper pocket points (MD-free!)
    rid_to_idx7 = {int(r): i for i, r in enumerate(champ_7fee["resids"])}
    ns_geom = np.zeros(len(y_7), dtype=np.float32)
    for pk in champ_7fee["ranked_pockets"]:
        for r in pk["resids"]:
            if r in rid_to_idx7:
                ns_geom[rid_to_idx7[r]] = max(ns_geom[rid_to_idx7[r]], float(pk["contributing_points"]))

    # 3. 4-Covariate Partial Spearman across all models on 7FEE
    print("\n=== 3. 7FEE PARTIAL SPEARMAN CONTROLLING FOR (rSASA, Z, KD_win19, KD_res) ===")
    ft_esm = np.load(os.path.join(OUT_DIR, "finetune_preds.npz"))
    p_650 = np.load(os.path.join(OUT_DIR, "preds_esm2_650m.npz"))
    p_t5 = np.load(os.path.join(OUT_DIR, "preds_prott5_xl.npz"))
    p_ankh = np.load(os.path.join(OUT_DIR, "preds_ankh_large.npz"))
    p_esmc = np.load(os.path.join(OUT_DIR, "preds_esmc6b.npz"))

    models_7 = {
        "3D_Bilayer_SASA": rs7 * np.exp(-(az7 ** 2) / (2.0 * 12.0 ** 2)),
        "3D_NanoShaper_GeomPts": ns_geom,
        "3D_Struct_RF": p7_base_rf,
        "3D_Struct_Env_RF": p7_env_rf,
        "FT_ESM2_8M": ft_esm["p7_8m"],
        "FT_ESM2_150M": ft_esm["p7_150m"],
        "FT_ESM2_650M": p_650["ft_7fee"],
        "FT_ProtT5_XL": p_t5["ft_7fee"],
        "FT_Ankh_Large": p_ankh["ft_7fee"],
        "FT_ESMC_6B": p_esmc["ft_7fee"],
    }
    cov2 = np.column_stack([rs7, az7])
    cov3 = np.column_stack([rs7, az7, kd_win7])
    cov4 = np.column_stack([rs7, az7, kd_win7, kd7])
    res_7_partial = {}
    for nm, sc in models_7.items():
        auc7 = roc_auc_score(y_7, sc)
        pr7 = average_precision_score(y_7, sc)
        lf7 = roc_auc_score(y_7[lftm_7], sc[lftm_7])
        r_raw, _ = spearmanr(sc, ps_7)
        r2, p2 = partial_spearman(sc, ps_7, cov2)
        r3, p3 = partial_spearman(sc, ps_7, cov3)
        r4, p4 = partial_spearman(sc, ps_7, cov4)
        res_7_partial[nm] = {
            "champ22_auc": round(float(auc7), 4),
            "champ22_pr": round(float(pr7), 4),
            "lftm_auc": round(float(lf7), 4),
            "rho_raw": round(float(r_raw), 4),
            "rho_p_sasa_z": round(float(r2), 4), "p_sasa_z": float(f"{p2:.2e}"),
            "rho_p_sasa_z_kdw": round(float(r3), 4), "p_sasa_z_kdw": float(f"{p3:.2e}"),
            "rho_p_sasa_z_kdw_kdr": round(float(r4), 4), "p_sasa_z_kdw_kdr": float(f"{p4:.2e}"),
        }
        print(f"  {nm:21s} | AUC={auc7:.4f} LF-TM={lf7:.4f} | rho={r_raw:.4f} | +3D={r2:.4f}({p2:.1e}) | +KDw={r3:.4f}({p3:.1e}) | +KDw,r={r4:.4f}({p4:.1e})")

    # 4. Matched TM Node-Permutation + FWER Attention Test (ESM-2 150M)
    print("\n=== 4. MATCHED ATTENTION PERMUTATION TEST (ESM-2 150M) ===")
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    mod150 = EsmModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True, attn_implementation="eager")
    mod150.eval()
    attn_150m = {}
    for name, seq, hsm in [
        ("CB1_7FEE_CHAMP", champ_7fee["sequence"], y_7.astype(bool)),
        ("SERT_7LIA_CHOL", sert["seq_7lia"], y_s.astype(bool)),
    ]:
        L = len(seq)
        enc = tok(seq, return_tensors="pt")
        with torch.no_grad():
            out = mod150(**enc, output_attentions=True)
        attn = torch.stack([a[0, :, 1:L + 1, 1:L + 1] for a in out.attentions[-6:]], dim=0)
        attn_sym = 0.5 * (attn + attn.transpose(-1, -2))
        _, kw = kd_vectors(seq)
        attn_150m[name] = matched_node_attention_test(attn_sym, hsm, kw > 0, base_layer_idx=24, n_boot=1000)
        print(f"  ESM2-150M {name}: {attn_150m[name]}")

    # 5. Equalized ESM-2 150M Top-2 Blocks (layers 28-29), 12 Epochs Ablation
    print("\n=== 5. EQUALIZED TOP-2 / 12-EPOCH FINETUNE FOR ESM-2 150M ===")
    class Top2Esm150(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.layers = nn.ModuleList([copy.deepcopy(l) for l in base.encoder.layer[28:]])
            self.ln_after = copy.deepcopy(base.encoder.emb_layer_norm_after)
            self.head = nn.Sequential(nn.LayerNorm(640), nn.Dropout(0.35), nn.Linear(640, 128), nn.GELU(), nn.Dropout(0.35), nn.Linear(128, 1))
        def forward(self, h, ext_mask):
            for lyr in self.layers:
                out = lyr(h, attention_mask=ext_mask)
                h = out[0] if isinstance(out, tuple) else out
            h = self.ln_after(h)
            return self.head(h).squeeze(-1)

    seqs_all = {r["pdb_id"]: r["sequence"] for r in atlas}
    seqs_all["champ_7fee"] = champ_7fee["sequence"]
    seqs_all["sert_7lia"] = sert["seq_7lia"]
    cached_28 = {}
    with torch.no_grad():
        for k, s in seqs_all.items():
            enc = tok(s, return_tensors="pt")
            out = mod150(**enc, output_hidden_states=True)
            cached_28[k] = out.hidden_states[28][0].cpu()

    def run_150m_top2(tr_recs, va_recs, te_recs, extra_keys, seed=42, epochs=12):
        torch.manual_seed(seed)
        ftm = Top2Esm150(mod150)
        all_y = np.concatenate([r["labels"] for r in tr_recs])
        pw = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")
        opt = torch.optim.AdamW([
            {"params": list(ftm.layers.parameters()) + list(ftm.ln_after.parameters()), "lr": 3e-5, "weight_decay": 0.02},
            {"params": ftm.head.parameters(), "lr": 4e-4, "weight_decay": 0.02},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        rng = np.random.default_rng(seed)
        best_ap, best_st = -1.0, None
        def ev(items):
            ftm.eval(); out = []
            with torch.no_grad():
                for it in items:
                    k = it["pdb_id"] if isinstance(it, dict) else it
                    s = it["sequence"] if isinstance(it, dict) else seqs_all[k]
                    h = cached_28[k].unsqueeze(0)
                    em = torch.zeros((1, 1, 1, h.shape[1]), dtype=torch.float32)
                    out.append(torch.sigmoid(ftm(h, em)[0, 1:1 + len(s)]).numpy())
            return out
        for _ in range(epochs):
            ftm.train()
            ord_idx = rng.permutation(len(tr_recs))
            for st in range(0, len(ord_idx), 4):
                br = [tr_recs[i] for i in ord_idx[st:st + 4]]
                B = len(br); T = max(cached_28[r["pdb_id"]].shape[0] for r in br)
                hp = torch.zeros((B, T, 640)); em = torch.full((B, 1, 1, T), -1e9)
                ym = torch.zeros((B, T)); mm = torch.zeros((B, T), dtype=torch.bool)
                for bi, r in enumerate(br):
                    h = cached_28[r["pdb_id"]]; t = h.shape[0]; L = len(r["sequence"])
                    hp[bi, :t] = h; em[bi, 0, 0, :t] = 0.0
                    ym[bi, 1:1 + L] = torch.tensor(r["labels"], dtype=torch.float32)
                    mm[bi, 1:1 + L] = True
                opt.zero_grad()
                logits = ftm(hp, em)
                l = loss_fn(logits[mm], ym[mm])
                w = torch.where(ym[mm] > 0.5, pw, 1.0)
                (l * w).mean().backward()
                torch.nn.utils.clip_grad_norm_(ftm.parameters(), 1.0)
                opt.step()
            sched.step()
            vp = np.concatenate(ev(va_recs)); vy = np.concatenate([r["labels"] for r in va_recs])
            ap = average_precision_score(vy, vp)
            if ap > best_ap:
                best_ap = ap; best_st = {k: v.cpu().clone() for k, v in ftm.state_dict().items()}
        ftm.load_state_dict(best_st)
        return ev(te_recs), {k: ev([k])[0] for k in extra_keys}

    oof_150_t2 = [None] * len(atlas)
    for f in range(5):
        vf = (f + 1) % 5
        tr = [r for r in atlas if r["super_fold"] not in (f, vf)]
        va = [r for r in atlas if r["super_fold"] == vf]
        ti = [i for i, r in enumerate(atlas) if r["super_fold"] == f]
        tp, _ = run_150m_top2(tr, va, [atlas[i] for i in ti], [], seed=42 + f, epochs=12)
        for i, p in zip(ti, tp):
            oof_150_t2[i] = p
    oof_150_t2 = np.concatenate(oof_150_t2)
    nc = [r for r in atlas if r["family"] != "Cannabinoid"]
    _, ex7_t2 = run_150m_top2([r for r in nc if r["super_fold"] != 3], [r for r in nc if r["super_fold"] == 3], [], ["champ_7fee"], seed=99, epochs=12)
    p7_150_t2 = ex7_t2["champ_7fee"]
    eq_150 = {
        "roc_auc": round(float(roc_auc_score(y_all, oof_150_t2)), 4),
        "pr_auc": round(float(average_precision_score(y_all, oof_150_t2)), 4),
        "lftm_auc": round(float(roc_auc_score(y_all[lftm_all], oof_150_t2[lftm_all])), 4),
        "lftm_pr": round(float(average_precision_score(y_all[lftm_all], oof_150_t2[lftm_all])), 4),
        "cb1_7fee_auc": round(float(roc_auc_score(y_7, p7_150_t2)), 4),
        "cb1_7fee_rho_ps": round(float(spearmanr(p7_150_t2, ps_7)[0]), 4),
    }
    print("  ESM-2 150M (top-2, 12ep):", eq_150)

    out_json = {
        "zeroshot_sterol_contrast": {
            t: {
                "atlas_auc": round(float(roc_auc_score(y_all, zs_oof[t])), 4),
                "atlas_pr": round(float(average_precision_score(y_all, zs_oof[t])), 4),
                "lftm_auc": round(float(roc_auc_score(y_all[lftm_all], zs_oof[t][lftm_all])), 4),
                "lftm_pr": round(float(average_precision_score(y_all[lftm_all], zs_oof[t][lftm_all])), 4),
                "cb1_7fee_auc": round(float(roc_auc_score(y_7, zs_7_sc[t])), 4),
                "sert_7lia_auc": round(float(roc_auc_score(y_s, zs_s_sc[t])), 4),
            }
            for t in ["esm2_8m", "esm2_150m"]
        },
        "perm_controls_8m_150m": perm_res,
        "struct_3d_baselines": {
            "3D_Struct_RF": {
                "all_auc": round(float(roc_auc_score(y_all, oof_base_rf)), 4),
                "all_pr": round(float(average_precision_score(y_all, oof_base_rf)), 4),
                "lftm_auc": round(float(roc_auc_score(y_all[lftm_all], oof_base_rf[lftm_all])), 4),
                "lftm_pr": round(float(average_precision_score(y_all[lftm_all], oof_base_rf[lftm_all])), 4),
            },
            "3D_Struct_Env_RF": {
                "all_auc": round(float(roc_auc_score(y_all, oof_env_rf)), 4),
                "all_pr": round(float(average_precision_score(y_all, oof_env_rf)), 4),
                "lftm_auc": round(float(roc_auc_score(y_all[lftm_all], oof_env_rf[lftm_all])), 4),
                "lftm_pr": round(float(average_precision_score(y_all[lftm_all], oof_env_rf[lftm_all])), 4),
            },
        },
        "cb1_7fee_partial_4cov": res_7_partial,
        "attention_matched_150m": attn_150m,
        "esm2_150m_top2_12ep": eq_150,
    }
    with open(os.path.join(OUT_DIR, "rev1_local_results.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    np.savez_compressed(
        os.path.join(OUT_DIR, "rev1_local_oof.npz"),
        zs_sc_8m=zs_oof["esm2_8m"],
        zs_sc_150m=zs_oof["esm2_150m"],
        oof_3d_base_rf=oof_base_rf,
        oof_3d_env_rf=oof_env_rf,
        oof_150m_top2=oof_150_t2,
        p7_3d_base_rf=p7_base_rf,
        p7_3d_env_rf=p7_env_rf,
        p7_ns_geom=ns_geom,
        p7_150m_top2=p7_150_t2,
    )
    print("Saved rev1_local_results.json and rev1_local_oof.npz")


if __name__ == "__main__":
    main()
