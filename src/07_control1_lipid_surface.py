"""Control #1: Cholesterol-specific binding hotspot vs. generic lipid-exposed TM surface control.
Computes 3D Shrake-Rupley rSASA and membrane Z-slab geometry on all 55 Class A GPCRs and CB1 7FEE,
evaluates a 3D structural exposure baseline, and tests all pLMs strictly inside the Lipid-Facing TM
surface (LF-TM) subset and on 7FEE transient-vs-persistent MD contacts."""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"
DATA_DIR = "/home/sutanu/projects/chol-hotspot-plm/data"

# Tien et al. (2013) theoretical max ASA (Angstrom^2)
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


def compute_3d_surface_features(pdb_path, resids, seq):
    parser = PDBParser(QUIET=True)
    sr = ShrakeRupley()
    struct = parser.get_structure("prot", pdb_path)
    sr.compute(struct, level="R")

    res_obj = {}
    for res in struct.get_residues():
        res_obj[res.id[1]] = res

    sasa = np.zeros(len(resids), dtype=np.float32)
    rsasa = np.zeros(len(resids), dtype=np.float32)
    z_ca = np.zeros(len(resids), dtype=np.float32)
    for i, (rid, aa) in enumerate(zip(resids, seq)):
        r = res_obj.get(int(rid))
        if r is not None:
            sasa[i] = float(getattr(r, "sasa", 0.0))
            rsasa[i] = sasa[i] / MAX_ASA.get(aa, 200.0)
            if "CA" in r:
                z_ca[i] = float(r["CA"].get_coord()[2])
            else:
                coords = [a.get_coord()[2] for a in r.get_atoms()]
                z_ca[i] = float(np.mean(coords)) if coords else 0.0

    # Label-free membrane midplane estimate from hydrophobic residues
    hydro_mask = np.array([a in "LIVFWYA" for a in seq])
    z_mid = float(np.median(z_ca[hydro_mask])) if hydro_mask.sum() > 0 else float(np.median(z_ca))
    abs_z = np.abs(z_ca - z_mid)
    kd = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    aa_oh = np.zeros((len(seq), 20), dtype=np.float32)
    for i, a in enumerate(seq):
        if a in AA_IDX:
            aa_oh[i, AA_IDX[a]] = 1.0

    X_3d = np.column_stack([rsasa, sasa, abs_z, z_ca - z_mid, kd, aa_oh]).astype(np.float32)
    return X_3d, rsasa, abs_z


def partial_spearman(x, y, covars):
    """Rank-based partial Spearman correlation of x and y controlling for covars (N, K)."""
    from scipy.stats import rankdata
    rx = rankdata(x)
    ry = rankdata(y)
    C = np.column_stack([np.ones(len(x)), rankdata(covars, axis=0)])
    bx, _, _, _ = np.linalg.lstsq(C, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(C, ry, rcond=None)
    res_x = rx - C @ bx
    res_y = ry - C @ by
    return spearmanr(res_x, res_y)


def main():
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))

    # Compute 3D rSASA + membrane Z-depth for all 55 GPCRs
    X3d_list, rsasa_list, absz_list, y_list = [], [], [], []
    folds = np.array([r["super_fold"] for r in atlas])
    for r in atlas:
        pdb_path = os.path.join(DATA_DIR, "atlas", r["pdb_id"], f"{r['pdb_id']}_aa.pdb")
        X3d, rs, az = compute_3d_surface_features(pdb_path, r["resids"], r["sequence"])
        X3d_list.append(X3d)
        rsasa_list.append(rs)
        absz_list.append(az)
        y_list.append(np.array(r["labels"], dtype=np.int32))

    y_all = np.concatenate(y_list)
    rs_all = np.concatenate(rsasa_list)
    az_all = np.concatenate(absz_list)

    # Lipid-facing transmembrane surface (LF-TM): |z - z_mid| <= 16 A AND rSASA >= 0.20
    lftm_mask = (az_all <= 16.0) & (rs_all >= 0.20)
    print(f"55 GPCRs total residues: {len(y_all)}, hotspots: {y_all.sum()} ({100*y_all.mean():.2f}%)")
    print(f"LF-TM subset (|z-z_mid|<=16A & rSASA>=0.20): {lftm_mask.sum()} residues ({100*lftm_mask.mean():.1f}% of total), "
          f"hotspots captured: {y_all[lftm_mask].sum()}/{y_all.sum()} ({100*y_all[lftm_mask].sum()/y_all.sum():.1f}%), "
          f"LF-TM hotspot rate: {100*y_all[lftm_mask].mean():.2f}%")

    # Also evaluate strict core-surface (rSASA >= 0.25 & |z| <= 15)
    lftm_strict = (az_all <= 15.0) & (rs_all >= 0.25)
    print(f"LF-TM strict (|z-z_mid|<=15A & rSASA>=0.25): {lftm_strict.sum()} residues, "
          f"hotspots: {y_all[lftm_strict].sum()}/{y_all.sum()} ({100*y_all[lftm_strict].mean():.2f}% rate)")

    # 3D structural exposure heuristic + supervised 3D baseline (Superfamily-Out 5-fold CV)
    heur_3d = rs_all * np.exp(-(az_all ** 2) / (2.0 * 12.0 ** 2))
    oof_3d_lr = [None] * len(atlas)
    oof_3d_rf = [None] * len(atlas)
    for f in range(5):
        tr = [i for i in range(len(atlas)) if folds[i] != f]
        te = [i for i in range(len(atlas)) if folds[i] == f]
        X_tr = np.vstack([X3d_list[i] for i in tr])
        y_tr = np.concatenate([y_list[i] for i in tr])
        X_te = np.vstack([X3d_list[i] for i in te])

        sc = StandardScaler()
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500, random_state=42)
        lr.fit(sc.fit_transform(X_tr), y_tr)
        p_lr = lr.predict_proba(sc.transform(X_te))[:, 1]

        rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        p_rf = rf.predict_proba(X_te)[:, 1]

        pos = 0
        for i in te:
            L = len(y_list[i])
            oof_3d_lr[i] = p_lr[pos:pos + L]
            oof_3d_rf[i] = p_rf[pos:pos + L]
            pos += L
    oof_3d_lr = np.concatenate(oof_3d_lr)
    oof_3d_rf = np.concatenate(oof_3d_rf)

    # Load all sequence-only pLM OOF predictions
    zs_atlas = np.load(os.path.join(OUT_DIR, "zeroshot_scores_atlas.npz"))
    ft_esm = np.load(os.path.join(OUT_DIR, "finetune_preds.npz"))
    p_t5 = np.load(os.path.join(OUT_DIR, "preds_prott5_xl.npz"))
    p_ankh = np.load(os.path.join(OUT_DIR, "preds_ankh_large.npz"))
    p_650 = np.load(os.path.join(OUT_DIR, "preds_esm2_650m.npz"))

    eval_models = {
        "3D_Bilayer_SASA_Heuristic": heur_3d,
        "3D_Struct_LogReg (CV)": oof_3d_lr,
        "3D_Struct_RF (CV)": oof_3d_rf,
        "Seq_KyteDoolittle_TM19": zs_atlas["Seq_KyteDoolittle_TM19"],
        "ZeroShot_ESM2_8M": zs_atlas["esm2_8m_Hydro_x_Attn"],
        "FT_ESM2_8M (seq-only)": ft_esm["oof_8m"],
        "FT_ESM2_150M (seq-only)": ft_esm["oof_150m"],
        "FT_ESM2_650M (seq-only)": p_650["ft_oof"],
        "FT_ProtT5_XL (seq-only)": p_t5["ft_oof"],
        "FT_Ankh_Large (seq-only)": p_ankh["ft_oof"],
    }

    print("\n=== CONTROL 1A & 1B: 55 GPCRs Full vs. Lipid-Facing TM Surface Only (LF-TM) ===")
    res_55 = {}
    for name, sc in eval_models.items():
        auc_all = roc_auc_score(y_all, sc)
        ap_all = average_precision_score(y_all, sc)
        auc_lf = roc_auc_score(y_all[lftm_mask], sc[lftm_mask])
        ap_lf = average_precision_score(y_all[lftm_mask], sc[lftm_mask])
        auc_strict = roc_auc_score(y_all[lftm_strict], sc[lftm_strict])
        ap_strict = average_precision_score(y_all[lftm_strict], sc[lftm_strict])
        res_55[name] = {
            "all_auc": round(float(auc_all), 4),
            "all_pr": round(float(ap_all), 4),
            "lftm_auc": round(float(auc_lf), 4),
            "lftm_pr": round(float(ap_lf), 4),
            "lftm_strict_auc": round(float(auc_strict), 4),
            "lftm_strict_pr": round(float(ap_strict), 4),
        }
        print(
            f"  {name:27s} | ALL: AUC={auc_all:.4f} PR={ap_all:.4f} | "
            f"LF-TM (base {y_all[lftm_mask].mean():.3f}): AUC={auc_lf:.4f} PR={ap_lf:.4f} | "
            f"LF-TM_strict (base {y_all[lftm_strict].mean():.3f}): AUC={auc_strict:.4f} PR={ap_strict:.4f}"
        )

    # Control 1C: 7FEE transient CHOL contacts (ps > 0) vs persistent CHAMP outliers + partial Spearman controlling for 3D SASA/Z
    X3d_7, rs_7, az_7 = compute_3d_surface_features(
        os.path.join(DATA_DIR, "champ_7fee", "7fee_fixed.pdb"),
        champ_7fee["resids"],
        champ_7fee["sequence"],
    )
    y_7 = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    ps_7 = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
    contact_mask_7 = ps_7 > 0
    lftm_7 = (az_7 <= 16.0) & (rs_7 >= 0.20)

    # Train 3D structural baseline on non-cannabinoid GPCRs and predict on 7FEE
    non_cann = [i for i, r in enumerate(atlas) if r["family"] != "Cannabinoid"]
    rf3d_nc = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    rf3d_nc.fit(np.vstack([X3d_list[i] for i in non_cann]), np.concatenate([y_list[i] for i in non_cann]))
    p7_3d_rf = rf3d_nc.predict_proba(X3d_7)[:, 1]

    zs_7 = np.load(os.path.join(OUT_DIR, "zeroshot_scores_7fee.npz"))
    eval_7 = {
        "3D_Bilayer_SASA_Heuristic": rs_7 * np.exp(-(az_7 ** 2) / (2.0 * 12.0 ** 2)),
        "3D_Struct_RF (Leave-Cann)": p7_3d_rf,
        "ZeroShot_ESM2_8M": zs_7["esm2_8m_MLM_Sterol_x_Cons"],
        "FT_ESM2_150M (seq-only)": ft_esm["p7_150m"],
        "FT_ESM2_650M (seq-only)": p_650["ft_7fee"],
        "FT_ProtT5_XL (seq-only)": p_t5["ft_7fee"],
        "FT_Ankh_Large (seq-only)": p_ankh["ft_7fee"],
    }

    print(f"\n=== CONTROL 1C: CB1 7FEE — CHOL-Contacting Residues Only (ps>0: {contact_mask_7.sum()} res, 22 outliers) & LF-TM ({lftm_7.sum()} res, {y_7[lftm_7].sum()} outliers) ===")
    res_7 = {}
    covars_7 = np.column_stack([rs_7, az_7])
    for name, sc in eval_7.items():
        auc_all = roc_auc_score(y_7, sc)
        auc_cnt = roc_auc_score(y_7[contact_mask_7], sc[contact_mask_7])
        ap_cnt = average_precision_score(y_7[contact_mask_7], sc[contact_mask_7])
        auc_lf = roc_auc_score(y_7[lftm_7], sc[lftm_7])
        rho_raw, _ = spearmanr(sc, ps_7)
        rho_part, p_part = partial_spearman(sc, ps_7, covars_7)
        res_7[name] = {
            "all_auc": round(float(auc_all), 4),
            "chol_contact_auc": round(float(auc_cnt), 4),
            "chol_contact_pr": round(float(ap_cnt), 4),
            "lftm_auc": round(float(auc_lf), 4),
            "raw_spearman_ps": round(float(rho_raw), 4),
            "partial_spearman_ps_given_3d": round(float(rho_part), 4),
            "partial_p": float(f"{p_part:.2e}"),
        }
        print(
            f"  {name:27s} | AllAUC={auc_all:.4f} | ContactOnly(ps>0): AUC={auc_cnt:.4f} PR={ap_cnt:.4f} | "
            f"LF-TM_AUC={auc_lf:.4f} | PartialRho(ps|SASA,Z)={rho_part:.4f} (p={p_part:.2e})"
        )

    # Control 1D: SERT 7LIA rSASA + TM exposure check
    X3d_s, rs_s, az_s = compute_3d_surface_features(
        os.path.join(DATA_DIR, "sert", "7LIA.pdb"),
        sert["resids_7lia"],
        sert["seq_7lia"],
    )
    y_s = np.array(sert["labels_7lia"], dtype=np.int32)
    # 7LIA crystal coordinates are tilted ~32 deg relative to the z-axis (not OPM membrane-aligned),
    # so we define its hydrophobic TM region via 19-aa Kyte-Doolittle window > 0.
    print(f"\nSERT 7LIA CHOL1+3 median rSASA={np.median(rs_s[y_s==1]):.3f} vs all={np.median(rs_s):.3f}")
    kd_s = np.array([KD_SCALE.get(a, 0.0) for a in sert["seq_7lia"]], dtype=np.float32)
    tm_kd_s = np.array([kd_s[max(0, i-9):min(len(kd_s), i+10)].mean() for i in range(len(kd_s))])
    sert_surf_tm = (rs_s >= 0.20) & (tm_kd_s > 0.0)
    print(f"SERT lipid-exposed TM subset (rSASA>=0.20 & KD_TM>0): {sert_surf_tm.sum()} res, CHOL1+3 captured: {y_s[sert_surf_tm].sum()}/{y_s.sum()}")
    eval_s = {
        "3D_SASA_x_TM": rs_s * (tm_kd_s > 0.0),
        "FT_ESM2_150M": ft_esm["sert_150m"],
        "FT_ProtT5_XL": p_t5["ft_sert"],
        "FT_Ankh_Large": p_ankh["ft_sert"],
    }
    res_s = {}
    for name, sc in eval_s.items():
        a_all = roc_auc_score(y_s, sc)
        a_sf = roc_auc_score(y_s[sert_surf_tm], sc[sert_surf_tm])
        ap_sf = average_precision_score(y_s[sert_surf_tm], sc[sert_surf_tm])
        res_s[name] = {"all_auc": round(float(a_all), 4), "surf_tm_auc": round(float(a_sf), 4), "surf_tm_pr": round(float(ap_sf), 4)}
        print(f"  SERT {name:16s} | AllAUC={a_all:.4f} | Surf-TM_AUC={a_sf:.4f} PR={ap_sf:.4f}")

    with open(os.path.join(OUT_DIR, "control1_lipid_surface.json"), "w") as f:
        json.dump({"atlas_55": res_55, "cb1_7fee": res_7, "sert_7lia": res_s}, f, indent=2)


if __name__ == "__main__":
    main()
