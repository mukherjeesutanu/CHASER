"""Control #2A: Protein-level cluster bootstrap 95% CIs (n=2000) and paired bootstrap significance
tests across all zero-shot, 3D structural, frozen-probe, and finetuned pLM predictors."""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"
DATA_DIR = "/home/sutanu/projects/chol-hotspot-plm/data"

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


def get_3d_masks_and_rf(atlas):
    parser = PDBParser(QUIET=True)
    sr = ShrakeRupley()
    X3d_list, y_list, lf_list = [], [], []
    folds = np.array([r["super_fold"] for r in atlas])
    for r in atlas:
        p = r["pdb_id"]
        struct = parser.get_structure(p, os.path.join(DATA_DIR, "atlas", p, f"{p}_aa.pdb"))
        sr.compute(struct, level="R")
        res_obj = {res.id[1]: res for res in struct.get_residues()}
        sasa = np.zeros(len(r["resids"]), dtype=np.float32)
        rsasa = np.zeros(len(r["resids"]), dtype=np.float32)
        z_ca = np.zeros(len(r["resids"]), dtype=np.float32)
        for i, (rid, aa) in enumerate(zip(r["resids"], r["sequence"])):
            ro = res_obj.get(int(rid))
            if ro is not None:
                sasa[i] = float(getattr(ro, "sasa", 0.0))
                rsasa[i] = sasa[i] / MAX_ASA.get(aa, 200.0)
                z_ca[i] = float(ro["CA"].get_coord()[2]) if "CA" in ro else 0.0
        hydro_mask = np.array([a in "LIVFWYA" for a in r["sequence"]])
        z_mid = float(np.median(z_ca[hydro_mask]))
        abs_z = np.abs(z_ca - z_mid)
        kd = np.array([KD_SCALE.get(a, 0.0) for a in r["sequence"]], dtype=np.float32)
        aa_oh = np.zeros((len(r["sequence"]), 20), dtype=np.float32)
        for i, a in enumerate(r["sequence"]):
            if a in AA_IDX:
                aa_oh[i, AA_IDX[a]] = 1.0
        X3d_list.append(np.column_stack([rsasa, sasa, abs_z, z_ca - z_mid, kd, aa_oh]).astype(np.float32))
        y_list.append(np.array(r["labels"], dtype=np.int32))
        lf_list.append((abs_z <= 16.0) & (rsasa >= 0.20))

    oof_rf = [None] * len(atlas)
    for f in range(5):
        tr = [i for i in range(len(atlas)) if folds[i] != f]
        te = [i for i in range(len(atlas)) if folds[i] == f]
        rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
        rf.fit(np.vstack([X3d_list[i] for i in tr]), np.concatenate([y_list[i] for i in tr]))
        pr = rf.predict_proba(np.vstack([X3d_list[i] for i in te]))[:, 1]
        pos = 0
        for i in te:
            L = len(y_list[i])
            oof_rf[i] = pr[pos:pos + L]
            pos += L
    return y_list, lf_list, oof_rf


def protein_bootstrap_ci(y_list, score_list, lf_list, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(y_list)
    aucs, prs, lf_aucs, lf_prs, t25s = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = np.concatenate([y_list[i] for i in idx])
        sb = np.concatenate([score_list[i] for i in idx])
        lfb = np.concatenate([lf_list[i] for i in idx])
        aucs.append(roc_auc_score(yb, sb))
        prs.append(average_precision_score(yb, sb))
        lf_aucs.append(roc_auc_score(yb[lfb], sb[lfb]))
        lf_prs.append(average_precision_score(yb[lfb], sb[lfb]))
        t25s.append(np.mean([y_list[i][np.argsort(-score_list[i])[:25]].sum() / max(y_list[i].sum(), 1) for i in idx]))

    def ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    y_all = np.concatenate(y_list)
    s_all = np.concatenate(score_list)
    lf_all = np.concatenate(lf_list)
    return {
        "roc_auc": round(float(roc_auc_score(y_all, s_all)), 4),
        "roc_auc_ci95": ci(aucs),
        "pr_auc": round(float(average_precision_score(y_all, s_all)), 4),
        "pr_auc_ci95": ci(prs),
        "lftm_auc": round(float(roc_auc_score(y_all[lf_all], s_all[lf_all])), 4),
        "lftm_auc_ci95": ci(lf_aucs),
        "lftm_pr": round(float(average_precision_score(y_all[lf_all], s_all[lf_all])), 4),
        "lftm_pr_ci95": ci(lf_prs),
        "top25_recall": round(float(np.mean([y_list[i][np.argsort(-score_list[i])[:25]].sum() / max(y_list[i].sum(), 1) for i in range(N)])), 4),
        "top25_ci95": ci(t25s),
    }


def paired_bootstrap_diff(y_list, s_a_list, s_b_list, lf_list, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    N = len(y_list)
    d_auc, d_pr, d_lf_auc, d_lf_pr = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = np.concatenate([y_list[i] for i in idx])
        sa = np.concatenate([s_a_list[i] for i in idx])
        sb = np.concatenate([s_b_list[i] for i in idx])
        lfb = np.concatenate([lf_list[i] for i in idx])
        d_auc.append(roc_auc_score(yb, sa) - roc_auc_score(yb, sb))
        d_pr.append(average_precision_score(yb, sa) - average_precision_score(yb, sb))
        d_lf_auc.append(roc_auc_score(yb[lfb], sa[lfb]) - roc_auc_score(yb[lfb], sb[lfb]))
        d_lf_pr.append(average_precision_score(yb[lfb], sa[lfb]) - average_precision_score(yb[lfb], sb[lfb]))

    def summ(arr):
        arr = np.array(arr)
        return {
            "mean_diff": round(float(arr.mean()), 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            "p_one_sided": float(f"{max(np.mean(arr <= 0), 1.0/(n_boot+1)):.2e}"),
        }

    return {
        "delta_roc_auc": summ(d_auc),
        "delta_pr_auc": summ(d_pr),
        "delta_lftm_auc": summ(d_lf_auc),
        "delta_lftm_pr": summ(d_lf_pr),
    }


def main():
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    y_list, lf_list, oof_3d_rf = get_3d_masks_and_rf(atlas)

    zs_atlas = np.load(os.path.join(OUT_DIR, "zeroshot_scores_atlas.npz"))
    pr8 = np.load(os.path.join(OUT_DIR, "probe_oof_super_esm2_8m.npz"))
    pr150 = np.load(os.path.join(OUT_DIR, "probe_oof_super_esm2_150m.npz"))
    ft_esm = np.load(os.path.join(OUT_DIR, "finetune_preds.npz"))
    p_t5 = np.load(os.path.join(OUT_DIR, "preds_prott5_xl.npz"))
    p_ankh = np.load(os.path.join(OUT_DIR, "preds_ankh_large.npz"))
    p_650 = np.load(os.path.join(OUT_DIR, "preds_esm2_650m.npz"))

    def split_by_prot(flat):
        out, pos = [], 0
        for y in y_list:
            out.append(flat[pos:pos + len(y)])
            pos += len(y)
        return out

    models_split = {
        "Seq_CRAC_CARC": split_by_prot(zs_atlas["Seq_CRAC_CARC"]),
        "Seq_KyteDoolittle_TM19": split_by_prot(zs_atlas["Seq_KyteDoolittle_TM19"]),
        "3D_Struct_RF": oof_3d_rf,
        "ZeroShot_ESM2_8M": split_by_prot(zs_atlas["esm2_8m_Hydro_x_Attn"]),
        "Probe_ESM2_150M_MLP": split_by_prot(pr150["MLP"]),
        "FT_ESM2_8M": split_by_prot(ft_esm["oof_8m"]),
        "FT_ESM2_150M": split_by_prot(ft_esm["oof_150m"]),
        "FT_ESM2_650M": split_by_prot(p_650["ft_oof"]),
        "FT_ProtT5_XL": split_by_prot(p_t5["ft_oof"]),
        "FT_Ankh_Large": split_by_prot(p_ankh["ft_oof"]),
    }

    print("=== CONTROL 2A: PROTEIN-LEVEL 95% BOOTSTRAP CIs (N=55 GPCRs, 2000 resamples) ===")
    ci_res = {}
    for name, slist in models_split.items():
        r = protein_bootstrap_ci(y_list, slist, lf_list)
        ci_res[name] = r
        print(
            f"  {name:24s} | AUC={r['roc_auc']:.4f} {r['roc_auc_ci95']} | "
            f"PR={r['pr_auc']:.4f} {r['pr_auc_ci95']} | "
            f"LF-TM_AUC={r['lftm_auc']:.4f} {r['lftm_auc_ci95']} | "
            f"Top25={r['top25_recall']:.4f} {r['top25_ci95']}"
        )

    print("\n=== PAIRED PROTEIN-BOOTSTRAP COMPARISONS ===")
    pairs = [
        ("FT_Ankh_Large_vs_3D_Struct_RF", "FT_Ankh_Large", "3D_Struct_RF"),
        ("FT_ProtT5_XL_vs_3D_Struct_RF", "FT_ProtT5_XL", "3D_Struct_RF"),
        ("FT_ESM2_150M_vs_3D_Struct_RF", "FT_ESM2_150M", "3D_Struct_RF"),
        ("FT_Ankh_Large_vs_FT_ESM2_150M", "FT_Ankh_Large", "FT_ESM2_150M"),
        ("FT_ESM2_150M_vs_Probe_ESM2_150M_MLP", "FT_ESM2_150M", "Probe_ESM2_150M_MLP"),
        ("FT_Ankh_Large_vs_ZeroShot_ESM2_8M", "FT_Ankh_Large", "ZeroShot_ESM2_8M"),
    ]
    pair_res = {}
    for label, a, b in pairs:
        pr = paired_bootstrap_diff(y_list, models_split[a], models_split[b], lf_list)
        pair_res[label] = pr
        print(
            f"  {label:38s} | dAUC={pr['delta_roc_auc']['mean_diff']:+.4f} {pr['delta_roc_auc']['ci95']} (p={pr['delta_roc_auc']['p_one_sided']:.1e}) | "
            f"dPR={pr['delta_pr_auc']['mean_diff']:+.4f} {pr['delta_pr_auc']['ci95']} (p={pr['delta_pr_auc']['p_one_sided']:.1e}) | "
            f"dLF-TM_AUC={pr['delta_lftm_auc']['mean_diff']:+.4f} (p={pr['delta_lftm_auc']['p_one_sided']:.1e})"
        )

    with open(os.path.join(OUT_DIR, "control2a_bootstrap_ci.json"), "w") as f:
        json.dump({"bootstrap_ci95": ci_res, "paired_tests": pair_res}, f, indent=2)


if __name__ == "__main__":
    main()
