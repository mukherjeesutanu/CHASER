"""Match zero-shot, frozen-probe, and finetuned ESM-2 predictions against CHAMP paper observations
(CB1 7FEE outliers, contact persistence, ranked pockets, xtal CLR; SERT CHOL1 & CHOL3; and
ESM-2 attention signature analysis inspired by Sargsyan JCIM 2026)."""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer, EsmModel

OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"


def check_7fee_observations(champ_7fee, atlas, zs_7fee, pr8_7fee, pr150_7fee, ft_preds):
    resids = np.array(champ_7fee["resids"])
    resnames = champ_7fee["resnames"]
    y_champ = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    ps = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
    bw_map = {int(k): v["bw"] for k, v in champ_7fee["outliers_bw"].items()}

    # Also get GPCRCholesterolAtlas 7fee_hot_spots labels (27 residues)
    atlas_7fee = [r for r in atlas if r["pdb_id"] == "7fee"][0]
    y_atlas_7fee = np.array(atlas_7fee["labels"], dtype=np.int32)

    # Crystal CLR contacts
    xtal_1201 = set(champ_7fee["xtal_clr_contacts"]["1201"])
    xtal_1202 = set(champ_7fee["xtal_clr_contacts"]["1202"])
    y_xtal = np.array([1 if rid in (xtal_1201 | xtal_1202) else 0 for rid in resids], dtype=np.int32)

    models = {
        "Seq_CRAC_CARC": zs_7fee["Seq_CRAC_CARC"],
        "Seq_KyteDoolittle": zs_7fee["Seq_KyteDoolittle_TM19"],
        "ZeroShot_ESM2_8M": zs_7fee["esm2_8m_MLM_Sterol_x_Cons"],
        "ZeroShot_ESM2_150M": zs_7fee["esm2_150m_MLM_Sterol_x_Cons"],
        "Probe_ESM2_8M_MLP": pr8_7fee["MLP"],
        "Probe_ESM2_8M_RF": pr8_7fee["RandomForest"],
        "Probe_ESM2_150M_RF": pr150_7fee["RandomForest"],
        "Finetuned_ESM2_8M": ft_preds["p7_8m"],
        "Finetuned_ESM2_150M": ft_preds["p7_150m"],
    }

    print("=========================================================================")
    print("1. CB1 (7FEE) MATCHING AGAINST CHAMP PAPER OBSERVATIONS (LEAVE-CANNABINOID-OUT)")
    print("=========================================================================")
    summary_7fee = {}
    for mname, sc in models.items():
        auc_champ = roc_auc_score(y_champ, sc)
        ap_champ = average_precision_score(y_champ, sc)
        auc_atlas = roc_auc_score(y_atlas_7fee, sc)
        auc_xtal = roc_auc_score(y_xtal, sc)
        rho_ps, p_ps = spearmanr(sc, ps)
        top25 = np.argsort(-sc)[:25]
        rec25_champ = y_champ[top25].sum() / y_champ.sum()

        # Pocket ranking correlation (CHAMP's 7 NanoShaper pockets)
        rid_to_idx = {int(r): i for i, r in enumerate(resids)}
        champ_p_scores = []
        pred_p_scores_mean = []
        pred_p_scores_max = []
        for pk in champ_7fee["ranked_pockets"]:
            idxs = [rid_to_idx[r] for r in pk["resids"] if r in rid_to_idx]
            champ_p_scores.append(pk["total_score"])
            pred_p_scores_mean.append(float(np.mean(sc[idxs])))
            pred_p_scores_max.append(float(np.max(sc[idxs])))
        rho_pk_mean = spearmanr(champ_p_scores, pred_p_scores_mean)[0]
        rho_pk_max = spearmanr(champ_p_scores, pred_p_scores_max)[0]

        summary_7fee[mname] = {
            "champ_22_roc_auc": round(float(auc_champ), 4),
            "champ_22_pr_auc": round(float(ap_champ), 4),
            "champ_22_top25_rec": round(float(rec25_champ), 4),
            "atlas_27_roc_auc": round(float(auc_atlas), 4),
            "xtal_clr_roc_auc": round(float(auc_xtal), 4),
            "spearman_contact_ps": round(float(rho_ps), 4),
            "pocket_rank_spearman_mean": round(float(rho_pk_mean), 4),
            "pocket_rank_spearman_max": round(float(rho_pk_max), 4),
        }
        print(
            f"  {mname:20s} | CHAMP_AUC={auc_champ:.4f} PR={ap_champ:.4f} Top25={rec25_champ:.3f} "
            f"| Atlas_AUC={auc_atlas:.4f} | XtalCLR_AUC={auc_xtal:.4f} | Rho(ps)={rho_ps:.4f} | PocketRho={rho_pk_mean:.3f}"
        )

    # Detailed table of the 22 CHAMP outliers
    print("\n--- Residue-by-Residue Match on CHAMP 7FEE 22 Outliers ---")
    ranks = {m: np.argsort(np.argsort(-sc)) + 1 for m, sc in models.items()}
    outlier_rows = []
    for i, rid in enumerate(resids):
        if y_champ[i] == 1:
            outlier_rows.append({
                "resid": int(rid),
                "resname": resnames[i],
                "bw": bw_map.get(int(rid), ""),
                "max_ps": int(ps[i]),
                "in_xtal_clr": int(rid) in (xtal_1201 | xtal_1202),
                "zs_8m_rank": int(ranks["ZeroShot_ESM2_8M"][i]),
                "probe_8m_rank": int(ranks["Probe_ESM2_8M_MLP"][i]),
                "ft_8m_rank": int(ranks["Finetuned_ESM2_8M"][i]),
                "ft_150m_rank": int(ranks["Finetuned_ESM2_150M"][i]),
                "ft_8m_prob": round(float(models["Finetuned_ESM2_8M"][i]), 3),
                "ft_150m_prob": round(float(models["Finetuned_ESM2_150M"][i]), 3),
            })
    outlier_rows.sort(key=lambda x: -x["max_ps"])
    print(f"  {'ResID':>5s} {'AA':>3s} {'BW':>5s} {'MaxPS':>6s} {'Xtal':>4s} | {'ZS_8M_rk':>8s} {'Pr_8M_rk':>8s} {'FT_8M_rk':>8s} {'FT_150_rk':>9s} {'FT150_p':>7s}")
    for row in outlier_rows:
        print(
            f"  {row['resid']:5d} {row['resname']:>3s} {row['bw']:>5s} {row['max_ps']:6d} {str(row['in_xtal_clr']):>4s} | "
            f"{row['zs_8m_rank']:8d} {row['probe_8m_rank']:8d} {row['ft_8m_rank']:8d} {row['ft_150m_rank']:9d} {row['ft_150m_prob']:7.3f}"
        )

    # Pocket-by-pocket breakdown
    print("\n--- CHAMP 7FEE NanoShaper Pocket Ranking vs Sequence-Only PLM Predictions ---")
    rid_to_idx = {int(r): i for i, r in enumerate(resids)}
    pocket_rows = []
    for pk in champ_7fee["ranked_pockets"]:
        idxs = [rid_to_idx[r] for r in pk["resids"] if r in rid_to_idx]
        p_info = {
            "pocket_id": pk["pocket_id"],
            "champ_total_score": pk["total_score"],
            "champ_outlier_score": pk["outlier_score"],
            "zs_8m_mean": round(float(np.mean(models["ZeroShot_ESM2_8M"][idxs])), 3),
            "probe_8m_mean": round(float(np.mean(models["Probe_ESM2_8M_MLP"][idxs])), 3),
            "ft_8m_mean": round(float(np.mean(models["Finetuned_ESM2_8M"][idxs])), 3),
            "ft_150m_mean": round(float(np.mean(models["Finetuned_ESM2_150M"][idxs])), 3),
        }
        pocket_rows.append(p_info)
        print(
            f"  Pocket {pk['pocket_id']:2d} | CHAMP_Score={pk['total_score']:4d} (Outliers={pk['outlier_score']:4d}) | "
            f"ZS_8M={p_info['zs_8m_mean']:.3f} | Probe_8M={p_info['probe_8m_mean']:.3f} | "
            f"FT_8M={p_info['ft_8m_mean']:.3f} | FT_150M={p_info['ft_150m_mean']:.3f}"
        )

    return summary_7fee, outlier_rows, pocket_rows


def check_sert_observations(sert, zs_sert, pr8_sert, pr150_sert, ft_preds):
    resids = np.array(sert["resids_7lia"])
    seq = sert["seq_7lia"]
    y_sert = np.array(sert["labels_7lia"], dtype=np.int32)
    chol1 = set(sert["sites"]["CHOL1_7LIA"]["7LIA_CLR_925"])
    chol3 = set(sert["sites"]["CHOL3_5I6X"]["5I6X_CLR_702"])

    models = {
        "Seq_CRAC_CARC": zs_sert["Seq_CRAC_CARC"],
        "Seq_KyteDoolittle": zs_sert["Seq_KyteDoolittle_TM19"],
        "ZeroShot_ESM2_8M": zs_sert["esm2_8m_MLM_SterolLO_win3"],
        "ZeroShot_ESM2_150M": zs_sert["esm2_150m_MLM_Sterol_x_Cons"],
        "Probe_ESM2_8M_RF": pr8_sert["RandomForest"],
        "Probe_ESM2_8M_MLP": pr8_sert["MLP"],
        "Probe_ESM2_150M_RF": pr150_sert["RandomForest"],
        "Finetuned_ESM2_8M": ft_preds["sert_8m"],
        "Finetuned_ESM2_150M": ft_preds["sert_150m"],
    }

    print("\n=========================================================================")
    print("2. SERT (7LIA / 5I6X) CROSS-FAMILY OOD MATCH AGAINST CHOL1 & CHOL3 SITES")
    print("=========================================================================")
    summary_sert = {}
    y_c1 = np.array([1 if int(r) in chol1 else 0 for r in resids], dtype=np.int32)
    y_c3 = np.array([1 if int(r) in chol3 else 0 for r in resids], dtype=np.int32)
    for mname, sc in models.items():
        auc_all = roc_auc_score(y_sert, sc)
        ap_all = average_precision_score(y_sert, sc)
        auc_c1 = roc_auc_score(y_c1, sc)
        auc_c3 = roc_auc_score(y_c3, sc)
        top50 = np.argsort(-sc)[:50]
        rec50 = y_sert[top50].sum() / y_sert.sum()
        summary_sert[mname] = {
            "all_roc_auc": round(float(auc_all), 4),
            "all_pr_auc": round(float(ap_all), 4),
            "chol1_roc_auc": round(float(auc_c1), 4),
            "chol3_roc_auc": round(float(auc_c3), 4),
            "top50_recall": round(float(rec50), 4),
        }
        print(
            f"  {mname:20s} | All_AUC={auc_all:.4f} PR={ap_all:.4f} | "
            f"CHOL1_AUC={auc_c1:.4f} | CHOL3(572-580)_AUC={auc_c3:.4f} | Top50Rec={rec50:.3f}"
        )

    ranks = {m: np.argsort(np.argsort(-sc)) + 1 for m, sc in models.items()}
    print("\n--- SERT CHOL1 (TM1a/TM5/TM7) & CHOL3 (TM12 572-580) Residue Ranks (out of 539) ---")
    sert_rows = []
    for i, rid in enumerate(resids):
        if int(rid) in (chol1 | chol3):
            site = "CHOL1" if int(rid) in chol1 else "CHOL3"
            sert_rows.append({
                "resid": int(rid),
                "aa": seq[i],
                "site": site,
                "zs_8m_rank": int(ranks["ZeroShot_ESM2_8M"][i]),
                "probe_8m_rf_rank": int(ranks["Probe_ESM2_8M_RF"][i]),
                "ft_8m_rank": int(ranks["Finetuned_ESM2_8M"][i]),
                "ft_150m_rank": int(ranks["Finetuned_ESM2_150M"][i]),
            })
    print(f"  {'Site':>5s} {'ResID':>5s} {'AA':>2s} | {'ZS_8M_rk':>8s} {'Pr_8MRF_rk':>10s} {'FT_8M_rk':>8s} {'FT_150_rk':>9s}")
    for r in sert_rows:
        print(f"  {r['site']:>5s} {r['resid']:5d} {r['aa']:>2s} | {r['zs_8m_rank']:8d} {r['probe_8m_rf_rank']:10d} {r['ft_8m_rank']:8d} {r['ft_150m_rank']:9d}")

    return summary_sert, sert_rows


def analyze_attention_signatures(champ_7fee, sert):
    """Test whether ESM-2 long-range attention enriches hotspot-to-hotspot pocket couplings
    (inspired by Sargsyan, JCIM 2026)."""
    print("\n=========================================================================")
    print("3. INTERPRETABLE ESM-2 ATTENTION SIGNATURES (cf. Sargsyan JCIM 2026)")
    print("=========================================================================")
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    mod = EsmModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True, attn_implementation="eager")
    mod.eval()

    results = {}
    cases = [
        ("CB1_7FEE_CHAMP_outliers", champ_7fee["sequence"], np.array(champ_7fee["labels_champ"], dtype=bool)),
        ("SERT_7LIA_CHOL1_CHOL3", sert["seq_7lia"], np.array(sert["labels_7lia"], dtype=bool)),
    ]
    for name, seq, hs_mask in cases:
        L = len(seq)
        enc = tok(seq, return_tensors="pt")
        with torch.no_grad():
            out = mod(**enc, output_attentions=True)
        # Stack last 6 layers (layers 24..29): (6, 20, L, L)
        attn = torch.stack([a[0, :, 1:L + 1, 1:L + 1] for a in out.attentions[-6:]], dim=0)
        attn_sym = 0.5 * (attn + attn.transpose(-1, -2))
        attn_mean = attn_sym.mean(dim=(0, 1)).numpy()
        attn_max = attn_sym.amax(dim=(0, 1)).numpy()

        idx = np.arange(L)
        sep = np.abs(idx[:, None] - idx[None, :]) >= 8  # long-range pairs only
        hs_pair = sep & (hs_mask[:, None] & hs_mask[None, :])
        non_pair = sep & (~hs_mask[:, None] & ~hs_mask[None, :])

        hs_vals_mean = attn_mean[hs_pair]
        non_vals_mean = attn_mean[non_pair]
        hs_vals_max = attn_max[hs_pair]
        non_vals_max = attn_max[non_pair]

        fold_mean = float(hs_vals_mean.mean() / (non_vals_mean.mean() + 1e-12))
        fold_max = float(hs_vals_max.mean() / (non_vals_max.mean() + 1e-12))
        _, p_mean = mannwhitneyu(hs_vals_mean, non_vals_mean, alternative="greater")
        _, p_max = mannwhitneyu(hs_vals_max, non_vals_max, alternative="greater")

        # Also check best individual head in last 6 layers
        best_fold, best_layer_head = 0.0, None
        for li in range(attn.shape[0]):
            for hi in range(attn.shape[1]):
                mat = attn_sym[li, hi].numpy()
                f = float(mat[hs_pair].mean() / (mat[non_pair].mean() + 1e-12))
                if f > best_fold:
                    best_fold = f
                    best_layer_head = (24 + li, hi)

        results[name] = {
            "n_hs_pairs_sep8": int(hs_pair.sum() // 2),
            "mean_attn_fold_enrichment": round(fold_mean, 3),
            "mean_attn_pval": float(f"{p_mean:.2e}"),
            "max_attn_fold_enrichment": round(fold_max, 3),
            "max_attn_pval": float(f"{p_max:.2e}"),
            "best_head": f"L{best_layer_head[0]}H{best_layer_head[1]}",
            "best_head_fold": round(best_fold, 3),
        }
        print(
            f"  {name:25s} | sep>=8 hotspot-hotspot vs non-hotspot: "
            f"MeanFold={fold_mean:.2f}x (p={p_mean:.2e}) | MaxHeadFold={fold_max:.2f}x (p={p_max:.2e}) | "
            f"TopHead={best_layer_head} ({best_fold:.2f}x)"
        )
    return results


def main():
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))

    zs_7fee = dict(np.load(os.path.join(OUT_DIR, "zeroshot_scores_7fee.npz")))
    zs_sert = dict(np.load(os.path.join(OUT_DIR, "zeroshot_scores_sert.npz")))
    pr8_7fee = dict(np.load(os.path.join(OUT_DIR, "probe_preds_7fee_esm2_8m.npz")))
    pr150_7fee = dict(np.load(os.path.join(OUT_DIR, "probe_preds_7fee_esm2_150m.npz")))
    pr8_sert = dict(np.load(os.path.join(OUT_DIR, "probe_preds_sert_esm2_8m.npz")))
    pr150_sert = dict(np.load(os.path.join(OUT_DIR, "probe_preds_sert_esm2_150m.npz")))
    ft_preds = dict(np.load(os.path.join(OUT_DIR, "finetune_preds.npz")))

    s7, o7, p7 = check_7fee_observations(champ_7fee, atlas, zs_7fee, pr8_7fee, pr150_7fee, ft_preds)
    ss, os_rows = check_sert_observations(sert, zs_sert, pr8_sert, pr150_sert, ft_preds)
    attn_res = analyze_attention_signatures(champ_7fee, sert)

    with open(os.path.join(OUT_DIR, "champ_paper_matching.json"), "w") as f:
        json.dump({
            "cb1_7fee_summary": s7,
            "cb1_7fee_outliers": o7,
            "cb1_7fee_pockets": p7,
            "sert_summary": ss,
            "sert_residues": os_rows,
            "attention_signatures": attn_res,
        }, f, indent=2)


if __name__ == "__main__":
    main()
