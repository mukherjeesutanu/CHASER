"""10,000-resample protein-cluster bootstrap 95% CIs and Holm-Bonferroni corrected
paired significance tests across EVERY predictor in Table 1 (parallelized across 8 cores)."""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from sklearn.metrics import average_precision_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_DIR = os.path.join(BASE_DIR, "data")

_G = {}


def _worker(chunk_indices):
    y_list = _G["y_list"]
    lf_list = _G["lf_list"]
    per_prot = _G["per_prot"]
    keys = list(per_prot.keys())
    out = {k: {"auc": [], "pr": [], "lf_auc": [], "lf_pr": [], "t25": []} for k in keys}
    for idx in chunk_indices:
        yb = np.concatenate([y_list[i] for i in idx])
        lfb = np.concatenate([lf_list[i] for i in idx])
        yb_lf = yb[lfb]
        for k in keys:
            sb = np.concatenate([per_prot[k][i] for i in idx])
            out[k]["auc"].append(roc_auc_score(yb, sb))
            out[k]["pr"].append(average_precision_score(yb, sb))
            out[k]["lf_auc"].append(roc_auc_score(yb_lf, sb[lfb]))
            out[k]["lf_pr"].append(average_precision_score(yb_lf, sb[lfb]))
            out[k]["t25"].append(np.mean([
                y_list[i][np.argsort(-per_prot[k][i])[:25]].sum() / max(y_list[i].sum(), 1)
                for i in idx
            ]))
    return out


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def main():
    t0 = time.time()
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    lftm_all = np.load(os.path.join(OUT_DIR, "lftm_masks.npz"))["atlas_lftm"]

    zs_atlas = np.load(os.path.join(OUT_DIR, "zeroshot_scores_atlas.npz"))
    rev1 = np.load(os.path.join(OUT_DIR, "rev1_local_oof.npz"))
    ft_esm = np.load(os.path.join(OUT_DIR, "finetune_preds.npz"))
    p_650 = np.load(os.path.join(OUT_DIR, "preds_esm2_650m.npz"))
    p_t5 = np.load(os.path.join(OUT_DIR, "preds_prott5_xl.npz"))
    p_ankh = np.load(os.path.join(OUT_DIR, "preds_ankh_large.npz"))
    p_esmc = np.load(os.path.join(OUT_DIR, "preds_esmc6b.npz"))
    pr_8m = np.load(os.path.join(OUT_DIR, "probe_oof_super_esm2_8m.npz"))
    pr_150m = np.load(os.path.join(OUT_DIR, "probe_oof_super_esm2_150m.npz"))
    gl_650 = np.load(os.path.join(OUT_DIR, "rev_gluon_esm650_oof.npz"))
    sol_t5 = np.load(os.path.join(OUT_DIR, "rev_solaris_prott5_oof.npz"))
    gl_ankh = np.load(os.path.join(OUT_DIR, "rev_gluon_ankh_oof.npz"))
    gl_npz = np.load(os.path.join(OUT_DIR, "rev_gluon_esmc6b_oof.npz"))
    gl_zs = np.load(os.path.join(OUT_DIR, "rev_gluon_esmc6b_zs.npz"))

    MAX_ASA = {"A":129.0,"R":274.0,"N":195.0,"D":193.0,"C":167.0,"Q":225.0,"E":223.0,"G":104.0,"H":224.0,"I":197.0,"L":201.0,"K":236.0,"M":224.0,"F":240.0,"P":159.0,"S":155.0,"T":172.0,"W":285.0,"Y":263.0,"V":174.0}
    parser = PDBParser(QUIET=True); sr = ShrakeRupley()
    heur_list = []
    for r in atlas:
        p = r["pdb_id"]
        st = parser.get_structure(p, os.path.join(DATA_DIR, "atlas", p, f"{p}_aa.pdb"))
        sr.compute(st, level="R")
        ro_map = {res.id[1]: res for res in st.get_residues()}
        rs = np.zeros(len(r["resids"]), dtype=np.float32)
        zc = np.zeros(len(r["resids"]), dtype=np.float32)
        for i, (rid, aa) in enumerate(zip(r["resids"], r["sequence"])):
            ro = ro_map.get(int(rid))
            if ro is not None:
                rs[i] = float(getattr(ro, "sasa", 0.0)) / MAX_ASA.get(aa, 200.0)
                zc[i] = float(ro["CA"].get_coord()[2]) if "CA" in ro else 0.0
        hm = np.array([a in "LIVFWYA" for a in r["sequence"]])
        az = np.abs(zc - float(np.median(zc[hm])))
        heur_list.append(rs * np.exp(-(az ** 2) / (2.0 * 12.0 ** 2)))
    heur_3d = np.concatenate(heur_list)

    models = {
        "Seq_CRAC_CARC": zs_atlas["Seq_CRAC_CARC"],
        "Seq_KyteDoolittle_TM19": zs_atlas["Seq_KyteDoolittle_TM19"],
        "3D_Bilayer_SASA": heur_3d,
        "3D_Struct_RF": rev1["oof_3d_base_rf"],
        "3D_Struct_Env_RF": rev1["oof_3d_env_rf"],
        "ZS_Contrast_ESM2_8M": rev1["zs_sc_8m"],
        "ZS_Contrast_ESM2_150M": rev1["zs_sc_150m"],
        "ZS_Contrast_ESM2_650M": gl_650["esm2_650m_zs_sc"],
        "ZS_Contrast_ProtT5_XL": sol_t5["prott5_xl_zs_sc"],
        "ZS_Contrast_Ankh_Large": gl_ankh["ankh_large_zs_sc"],
        "ZS_Contrast_ESMC_6B": gl_zs["zs_sc"],
        "Probe_MLP_ESM2_8M": pr_8m["MLP"],
        "Probe_MLP_ESM2_150M": pr_150m["MLP"],
        "Probe_MLP_ESM2_650M": gl_650["esm2_650m"],
        "Probe_MLP_ProtT5_XL": sol_t5["prott5_xl"],
        "Probe_MLP_Ankh_Large": gl_ankh["ankh_large"],
        "Probe_MLP_ESMC_6B": gl_npz["probe_mlp_oof"],
        "FT_ESM2_8M": ft_esm["oof_8m"],
        "FT_ESM2_150M_Top3": ft_esm["oof_150m"],
        "FT_ESM2_150M_Top2": rev1["oof_150m_top2"],
        "FT_ESM2_650M": p_650["ft_oof"],
        "FT_ProtT5_XL": p_t5["ft_oof"],
        "FT_Ankh_Large": p_ankh["ft_oof"],
        "FT_ESMC_6B_10ep": p_esmc["ft_oof"],
        "FT_ESMC_6B_12ep": gl_npz["ft_oof_12ep"],
    }

    y_list, lf_list = [], []
    per_prot = {k: [] for k in models}
    pos = 0
    for r in atlas:
        L = len(r["labels"])
        y_list.append(np.array(r["labels"], dtype=np.int32))
        lf_list.append(np.array(lftm_all[pos:pos + L], dtype=bool))
        for k, arr in models.items():
            per_prot[k].append(arr[pos:pos + L])
        pos += L

    N = len(y_list)
    n_boot = 10000
    rng = np.random.default_rng(42)
    boot_indices = [rng.integers(0, N, size=N) for _ in range(n_boot)]
    chunks = [boot_indices[i::8] for i in range(8)]

    _G["y_list"] = y_list
    _G["lf_list"] = lf_list
    _G["per_prot"] = per_prot

    boot_res = {k: {"auc": [], "pr": [], "lf_auc": [], "lf_pr": [], "t25": []} for k in models}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for part in ex.map(_worker, chunks):
            for k in models:
                for m in boot_res[k]:
                    boot_res[k][m].extend(part[k][m])

    print(f"Completed 10,000 resamples across {len(models)} models in {time.time()-t0:.1f}s")

    def ci95(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    y_cat = np.concatenate(y_list)
    summary_ci = {}
    for k, arr in models.items():
        summary_ci[k] = {
            "roc_auc": round(float(roc_auc_score(y_cat, arr)), 4),
            "roc_auc_ci95": ci95(boot_res[k]["auc"]),
            "pr_auc": round(float(average_precision_score(y_cat, arr)), 4),
            "pr_auc_ci95": ci95(boot_res[k]["pr"]),
            "lftm_auc": round(float(roc_auc_score(y_cat[lftm_all], arr[lftm_all])), 4),
            "lftm_auc_ci95": ci95(boot_res[k]["lf_auc"]),
            "lftm_pr": round(float(average_precision_score(y_cat[lftm_all], arr[lftm_all])), 4),
            "lftm_pr_ci95": ci95(boot_res[k]["lf_pr"]),
            "top25_recall": round(float(np.mean([y_list[i][np.argsort(-per_prot[k][i])[:25]].sum() / max(y_list[i].sum(), 1) for i in range(N)])), 4),
            "top25_ci95": ci95(boot_res[k]["t25"]),
        }

    pairs = [
        ("FT_Ankh_Large", "3D_Struct_Env_RF"),
        ("FT_ProtT5_XL", "3D_Struct_Env_RF"),
        ("FT_ESM2_150M_Top2", "3D_Struct_Env_RF"),
        ("FT_ESMC_6B_12ep", "3D_Struct_Env_RF"),
        ("FT_Ankh_Large", "3D_Struct_RF"),
        ("3D_Struct_Env_RF", "3D_Struct_RF"),
        ("FT_Ankh_Large", "FT_ESMC_6B_12ep"),
        ("FT_Ankh_Large", "FT_ESM2_150M_Top2"),
        ("FT_Ankh_Large", "Probe_MLP_Ankh_Large"),
        ("FT_Ankh_Large", "ZS_Contrast_ProtT5_XL"),
    ]
    paired = {}
    raw_p_auc, raw_p_lf, raw_p_pr, raw_p_lfp, pair_keys = [], [], [], [], []
    for a, b in pairs:
        pk = f"{a}_vs_{b}"
        pair_keys.append(pk)
        da = np.array(boot_res[a]["auc"]) - np.array(boot_res[b]["auc"])
        dp = np.array(boot_res[a]["pr"]) - np.array(boot_res[b]["pr"])
        dl = np.array(boot_res[a]["lf_auc"]) - np.array(boot_res[b]["lf_auc"])
        dlp = np.array(boot_res[a]["lf_pr"]) - np.array(boot_res[b]["lf_pr"])
        pa = float((1 + np.sum(da <= 0)) / (n_boot + 1))
        pp = float((1 + np.sum(dp <= 0)) / (n_boot + 1))
        pl = float((1 + np.sum(dl <= 0)) / (n_boot + 1))
        plp = float((1 + np.sum(dlp <= 0)) / (n_boot + 1))
        raw_p_auc.append(pa); raw_p_pr.append(pp); raw_p_lf.append(pl); raw_p_lfp.append(plp)
        paired[pk] = {
            "delta_roc_auc": {"mean": round(float(da.mean()), 4), "ci95": ci95(da), "p_raw": pa},
            "delta_pr_auc": {"mean": round(float(dp.mean()), 4), "ci95": ci95(dp), "p_raw": pp},
            "delta_lftm_auc": {"mean": round(float(dl.mean()), 4), "ci95": ci95(dl), "p_raw": pl},
            "delta_lftm_pr": {"mean": round(float(dlp.mean()), 4), "ci95": ci95(dlp), "p_raw": plp},
        }
    adj_auc = holm_bonferroni(raw_p_auc)
    adj_pr = holm_bonferroni(raw_p_pr)
    adj_lf = holm_bonferroni(raw_p_lf)
    adj_lfp = holm_bonferroni(raw_p_lfp)
    for pk, ha, hp, hl, hlp in zip(pair_keys, adj_auc, adj_pr, adj_lf, adj_lfp):
        paired[pk]["delta_roc_auc"]["p_holm"] = round(float(ha), 5)
        paired[pk]["delta_pr_auc"]["p_holm"] = round(float(hp), 5)
        paired[pk]["delta_lftm_auc"]["p_holm"] = round(float(hl), 5)
        paired[pk]["delta_lftm_pr"]["p_holm"] = round(float(hlp), 5)

    with open(os.path.join(OUT_DIR, "rev_bootstrap_10k.json"), "w") as f:
        json.dump({"n_boot": n_boot, "ci95": summary_ci, "paired_tests": paired}, f, indent=2)
    print("Saved rev_bootstrap_10k.json cleanly.")


if __name__ == "__main__":
    main()
