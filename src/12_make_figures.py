"""Generate revised publication figures (PDF + 300-dpi PNG) strictly from verified outputs."""

import json
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_curve, average_precision_score
from transformers import AutoTokenizer, EsmModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(BASE_DIR, "manuscript", "figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"))
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300)
    plt.close(fig)


def make_fig1(b10):
    """Fig 1: 55 Class A GPCR structures (Superfamily-Out CV) & Control #1 LF-TM surface with 10,000-resample CIs."""
    ci = b10["ci95"]
    models = [
        ("CRAC/CARC\n(Motif)", ci["Seq_CRAC_CARC"], "#7f7f7f"),
        ("Kyte-Doolittle\n(TM19)", ci["Seq_KyteDoolittle_TM19"], "#9467bd"),
        ("3D Struct RF\n(SASA+Z)", ci["3D_Struct_RF"], "#8c564b"),
        ("3D Struct Env RF\n(+8/12A Pack+HSE)", ci["3D_Struct_Env_RF"], "#bcbd22"),
        ("ESM-2 8M\n(ZS Contrast)", ci["ZS_Contrast_ESM2_8M"], "#17becf"),
        ("ProtT5-XL\n(ZS Contrast)", ci["ZS_Contrast_ProtT5_XL"], "#17becf"),
        ("ESM-2 8M\n(FT Full)", ci["FT_ESM2_8M"], "#1f77b4"),
        ("ESM-2 150M\n(FT Top-2)", ci["FT_ESM2_150M_Top2"], "#1f77b4"),
        ("ESM-2 650M\n(FT Top-2)", ci["FT_ESM2_650M"], "#1f77b4"),
        ("ESMC-6B\n(FT Top-2)", ci["FT_ESMC_6B_12ep"], "#2ca02c"),
        ("ProtT5-XL\n(FT Top-2)", ci["FT_ProtT5_XL"], "#ff7f0e"),
        ("Ankh-Large\n(FT Top-2)", ci["FT_Ankh_Large"], "#d62728"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(models))
    w = 0.37

    aucs = [m[1]["roc_auc"] for m in models]
    prs = [m[1]["pr_auc"] for m in models]
    auc_err = [[m[1]["roc_auc"] - m[1]["roc_auc_ci95"][0] for m in models],
               [m[1]["roc_auc_ci95"][1] - m[1]["roc_auc"] for m in models]]
    pr_err = [[m[1]["pr_auc"] - m[1]["pr_auc_ci95"][0] for m in models],
              [m[1]["pr_auc_ci95"][1] - m[1]["pr_auc"] for m in models]]

    ax1.bar(x - w / 2, aucs, w, yerr=auc_err, capsize=2.2, color=[m[2] for m in models], alpha=0.9, label="ROC-AUC (95% CI)")
    ax1.bar(x + w / 2, prs, w, yerr=pr_err, capsize=2.2, color=[m[2] for m in models], alpha=0.45, hatch="///", edgecolor="black", linewidth=0.5, label="PR-AUC (95% CI)")
    ax1.axhline(0.50, color="gray", ls="--", lw=0.8)
    ax1.axhline(0.0715, color="black", ls=":", lw=0.8)
    ax1.text(len(models) - 0.4, 0.09, "Base rate = 0.0715", fontsize=7, ha="right", bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], rotation=35, ha="right", fontsize=7.2)
    ax1.set_ylim(0, 1.03)
    ax1.set_ylabel("Score")
    ax1.set_title("A. 55 Class A GPCR structures (Superfamily-Out 5-Fold CV)")
    ax1.legend(loc="upper left", frameon=True)

    lf_aucs = [m[1]["lftm_auc"] for m in models]
    lf_prs = [m[1]["lftm_pr"] for m in models]
    lf_auc_err = [[m[1]["lftm_auc"] - m[1]["lftm_auc_ci95"][0] for m in models],
                  [m[1]["lftm_auc_ci95"][1] - m[1]["lftm_auc"] for m in models]]
    lf_pr_err = [[m[1]["lftm_pr"] - m[1]["lftm_pr_ci95"][0] for m in models],
                 [m[1]["lftm_pr_ci95"][1] - m[1]["lftm_pr"] for m in models]]

    ax2.bar(x - w / 2, lf_aucs, w, yerr=lf_auc_err, capsize=2.2, color=[m[2] for m in models], alpha=0.9, label="LF-TM ROC-AUC (95% CI)")
    ax2.bar(x + w / 2, lf_prs, w, yerr=lf_pr_err, capsize=2.2, color=[m[2] for m in models], alpha=0.45, hatch="///", edgecolor="black", linewidth=0.5, label="LF-TM PR-AUC (95% CI)")
    ax2.axhline(0.50, color="gray", ls="--", lw=0.8)
    ax2.axhline(0.1920, color="black", ls=":", lw=0.8)
    ax2.text(len(models) - 0.4, 0.208, "LF-TM base rate = 0.192", fontsize=7, ha="right", bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in models], rotation=35, ha="right", fontsize=7.2)
    ax2.set_ylim(0, 0.92)
    ax2.set_ylabel("Score inside LF-TM")
    ax2.set_title("B. Lipid-Facing TM Surface Control (|z|≤16 Å, rSASA≥0.20)")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig1_gpcr_benchmark")


def make_fig2(champ, rev1):
    """Fig 2: Leave-Cannabinoid-Out match to CHAMP observations on CB1 (7FEE)."""
    y = np.array(champ["labels_champ"], dtype=np.int32)
    ps = np.array(champ["max_contact_ps"], dtype=np.float32)
    resids = np.array(champ["resids"])
    rid_to_idx = {int(r): i for i, r in enumerate(resids)}

    zs7 = np.load(f"{OUT_DIR}/zeroshot_scores_7fee.npz")
    rev_oof = np.load(f"{OUT_DIR}/rev1_local_oof.npz")
    p_150_t2 = rev_oof["p7_150m_top2"]
    p_ankh = np.load(f"{OUT_DIR}/preds_ankh_large.npz")["ft_7fee"]
    p_t5 = np.load(f"{OUT_DIR}/preds_prott5_xl.npz")["ft_7fee"]
    p_esmc = np.load(f"{OUT_DIR}/rev_gluon_esmc6b_oof.npz")["ft_7fee_12ep"]
    p_3d_env = rev_oof["p7_3d_env_rf"]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8))
    axA, axB, axC, axD = axes.ravel()

    # Panel A: PR curves on 7FEE (CHAMP 22 outliers)
    curves = [
        ("CRAC/CARC motif", zs7["Seq_CRAC_CARC"], "#7f7f7f", ":"),
        ("Kyte-Doolittle TM19", zs7["Seq_KyteDoolittle_TM19"], "#9467bd", "--"),
        ("3D Struct Env RF", p_3d_env, "#8c564b", "-."),
        ("FT ESM-2 150M (Top-2)", p_150_t2, "#1f77b4", "-"),
        ("FT ProtT5-XL (Top-2)", p_t5, "#ff7f0e", "-"),
        ("FT Ankh-Large (Top-2)", p_ankh, "#d62728", "-"),
        ("FT ESMC-6B (Top-2, 12ep)", p_esmc, "#2ca02c", "-"),
    ]
    for lbl, sc, col, ls in curves:
        prec, rec, _ = precision_recall_curve(y, sc)
        ap = average_precision_score(y, sc)
        axA.plot(rec, prec, color=col, ls=ls, lw=1.6, label=f"{lbl} ({ap:.3f})")
    axA.axhline(y.mean(), color="black", ls=":", lw=0.8)
    axA.set_xlabel("Recall (CHAMP 22 Outliers)")
    axA.set_ylabel("Precision")
    axA.set_title("A. Precision–Recall on Leave-Cannabinoid-Out CB1 (7FEE)")
    axA.legend(loc="upper right", fontsize=6.9, frameon=True)

    # Panel B: 4-Covariate Partial Spearman (| rSASA, |z|, KD_win19, KD_res)
    p4 = rev1["cb1_7fee_partial_4cov"]
    bar_keys = [
        ("3D NanoShaper\nGeom Pts", "3D_NanoShaper_GeomPts", "#7f7f7f"),
        ("3D Struct RF\n(SASA+Z)", "3D_Struct_RF", "#8c564b"),
        ("3D Struct Env\n(+Pack+HSE)", "3D_Struct_Env_RF", "#bcbd22"),
        ("3D Bilayer×\nSASA Heur.", "3D_Bilayer_SASA", "#17becf"),
        ("FT ESM-2\n150M", "FT_ESM2_150M", "#1f77b4"),
        ("FT ESM-2\n650M", "FT_ESM2_650M", "#1f77b4"),
        ("FT ESMC-6B\n(10ep)", "FT_ESMC_6B", "#2ca02c"),
        ("FT ProtT5-XL\n(Top-2)", "FT_ProtT5_XL", "#ff7f0e"),
        ("FT Ankh-Large\n(Top-2)", "FT_Ankh_Large", "#d62728"),
    ]
    xb = np.arange(len(bar_keys))
    vals = [p4[k]["rho_p_sasa_z_kdw_kdr"] for _, k, _ in bar_keys]
    pvals = [p4[k]["p_sasa_z_kdw_kdr"] for _, k, _ in bar_keys]
    axB.bar(xb, vals, 0.62, color=[c for _, _, c in bar_keys], edgecolor="black", lw=0.5)
    for xi, v, pv in zip(xb, vals, pvals):
        sig = "***" if pv < 1e-6 else ("*" if pv < 0.05 else "n.s.")
        axB.text(xi, v + 0.015, f"{v:.3f}\n({sig})", ha="center", va="bottom", fontsize=6.5)
    axB.axhline(0.0, color="black", lw=0.7)
    axB.set_xticks(xb)
    axB.set_xticklabels([lbl for lbl, _, _ in bar_keys], rotation=32, ha="right", fontsize=7.0)
    axB.set_ylim(0, 0.56)
    axB.set_ylabel("Partial Spearman ρ (| rSASA, Z, KD_win, KD_res)")
    axB.set_title("B. Persistence Correlation Controlling for 3D Geometry & Hydropathy")

    # Panel C: CHAMP 7 NanoShaper Pockets vs FT Ankh-Large Pocket Score
    pks = champ["ranked_pockets"]
    champ_scores = [pk["total_score"] for pk in pks]
    ankh_pk = [float(np.mean(p_ankh[[rid_to_idx[r] for r in pk["resids"] if r in rid_to_idx]])) for pk in pks]
    pk_ids = [f"P{pk['pocket_id']}" for pk in pks]
    axC.scatter(champ_scores, ankh_pk, s=55, color="#d62728", edgecolor="black", lw=0.7)
    pk_offsets = {"P6": (6, 2), "P7": (6, 5), "P9": (5, 4), "P14": (5, 3), "P12": (5, 3), "P15": (5, 3), "P11": (-20, 6)}
    for x0, y0, pid in zip(champ_scores, ankh_pk, pk_ids):
        axC.annotate(pid, (x0, y0), xytext=pk_offsets.get(pid, (5, 3)), textcoords="offset points", fontsize=8, fontweight="bold")
    rho_pk = spearmanr(champ_scores, ankh_pk)[0]
    axC.set_xlabel("CHAMP Ranked Pocket Total Score")
    axC.set_ylabel("Mean FT Ankh-Large Score in Pocket")
    axC.set_title(f"C. CHAMP NanoShaper Pocket Ranking Match (ρ = {rho_pk:.3f})")

    # Panel D: Residue-level profile along CB1 7FEE
    axD.plot(resids, p_ankh, color="#1f77b4", lw=1.0, alpha=0.85, label="FT Ankh-Large prob")
    xtal = set(champ["xtal_clr_contacts"]["1201"]) | set(champ["xtal_clr_contacts"]["1202"])
    out_x = [rid for rid, yi in zip(resids, y) if yi == 1]
    out_y = [p_ankh[rid_to_idx[rid]] for rid in out_x]
    axD.scatter(out_x, out_y, color="#d62728", s=28, zorder=4, label="CHAMP 22 outliers")
    xt_x = [rid for rid in resids if int(rid) in xtal]
    xt_y = [p_ankh[rid_to_idx[int(rid)]] for rid in xt_x]
    axD.scatter(xt_x, xt_y, facecolors="none", edgecolors="#2ca02c", s=65, lw=1.3, zorder=5, label="Xtal CLR 1201/1202")
    axD.set_xlabel("CB1 Residue ID (7FEE)")
    axD.set_ylabel("Predicted Hotspot Probability")
    axD.set_title("D. Sequence-Only Hotspot Profile Along CB1 (7FEE)")
    axD.set_ylim(-0.04, 1.08)
    axD.legend(loc="upper right", fontsize=7, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig2_cb1_7fee_champ")


def make_fig3(c3a_map, c3b_map):
    """Fig 3: Control #3 — 35 WT GPCRs, PDB-grouped 19 Strict Non-GPCRs, and SERT dDAT ablation."""
    order = [
        ("ESM-2 8M", "esm2_8m"),
        ("ESM-2 150M", "esm2_150m"),
        ("ESM-2 650M", "esm2_650m"),
        ("ProtT5-XL", "prott5_xl"),
        ("Ankh-Large", "ankh_large"),
        ("ESMC-6B", "esmc_6b"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(order))
    w = 0.25

    wt_full = [c3a_map[k]["ft_all_wt_auc"] for _, k in order]
    wt_map = [c3a_map[k]["ft_mapped_auc"] for _, k in order]
    ng_cv = [c3b_map[k]["nongpcr_19_strict"]["combined_cv_auc"] for _, k in order]

    ax1.bar(x - w, wt_full, w, color="#1f77b4", label="35 Unique WT GPCRs (Full Seq AUC)")
    ax1.bar(x, wt_map, w, color="#ff7f0e", label="35 WT GPCRs (Mapped Domain AUC)")
    ax1.bar(x + w, ng_cv, w, color="#2ca02c", label="19 Strict Non-GPCRs (Complex-Grouped CV)")
    ax1.axhline(0.50, color="gray", ls="--", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([n for n, _ in order], rotation=25, ha="right")
    ax1.set_ylim(0.45, 1.08)
    ax1.set_ylabel("ROC-AUC")
    ax1.set_title("A. Wild-Type GPCRs & Strict Non-GPCR Fold Generalization")
    ax1.legend(loc="upper left", ncol=1, fontsize=6.8, frameon=True)

    sert_g = [c3b_map[k]["sert_7lia_ood"]["gpcr_only_auc"] for _, k in order]
    sert_c = [c3b_map[k]["sert_7lia_ood"]["combined_multifold_auc"] for _, k in order]
    sert_nd = [c3b_map[k]["sert_7lia_ood"]["combined_noddat_auc"] for _, k in order]
    sert_c3 = [c3b_map[k]["sert_7lia_ood"]["combined_noddat_chol3"] for _, k in order]

    w2 = 0.20
    ax2.bar(x - 1.5 * w2, sert_g, w2, color="#7f7f7f", label="SERT (GPCR-only train)")
    ax2.bar(x - 0.5 * w2, sert_c, w2, color="#d62728", label="SERT (GPCR+23 Non-Class-A)")
    ax2.bar(x + 0.5 * w2, sert_nd, w2, color="#1f77b4", label="SERT (Excl. dDAT Q7K4Y6)")
    ax2.bar(x + 1.5 * w2, sert_c3, w2, color="#9467bd", label="SERT CHOL3 (Excl. dDAT)")
    ax2.axhline(0.50, color="gray", ls="--", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([n for n, _ in order], rotation=25, ha="right")
    ax2.set_ylim(0.45, 1.08)
    ax2.set_ylabel("ROC-AUC (Two-Site SERT Case Study)")
    ax2.set_title("B. OOD SERT Transfer & SLC6 Homolog Ablation (n_sites = 2)")
    ax2.legend(loc="upper left", ncol=2, fontsize=6.6, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig3_control3_wt_sert")


def make_fig4(champ, sert, rev1, rev_sol, rev_ankh):
    """Fig 4: Exploratory Attention Analysis with TM-Matched Permutation & Head-FWER p-values."""
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    mod = EsmModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True, attn_implementation="eager")
    mod.eval()

    def get_sep_profile(seq, mask):
        L = len(seq)
        with torch.no_grad():
            out = mod(**tok(seq, return_tensors="pt"), output_attentions=True)
        a = out.attentions[25][0, 0, 1:L + 1, 1:L + 1].numpy()
        a = 0.5 * (a + a.T)
        seps = np.arange(6, 26)
        hs_vals, bg_vals = [], []
        for d in seps:
            hs_d, bg_d = [], []
            for i in range(L - d):
                j = i + d
                if mask[i] and mask[j]:
                    hs_d.append(a[i, j])
                elif (not mask[i]) and (not mask[j]):
                    bg_d.append(a[i, j])
            hs_vals.append(np.mean(hs_d) if hs_d else 0.0)
            bg_vals.append(np.mean(bg_d) if bg_d else 0.0)
        return seps, np.array(hs_vals), np.array(bg_vals)

    seps, cb_hs, cb_bg = get_sep_profile(champ["sequence"], np.array(champ["labels_champ"], dtype=bool))
    _, sr_hs, sr_bg = get_sep_profile(sert["seq_7lia"], np.array(sert["labels_7lia"], dtype=bool))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    attn_dict = {
        "ESM-2 150M": rev1["attention_matched_150m"],
        "ESM-2 650M": rev_sol["esm2_650m"]["attention_matched"],
        "ProtT5-XL": rev_sol["prott5_xl"]["attention_matched"],
        "Ankh-Large": rev_ankh["ankh_large"]["attention_matched"],
    }
    m_names = ["ESM-2 150M", "ESM-2 650M", "ProtT5-XL", "Ankh-Large"]
    cb1_best = [attn_dict[m]["CB1_7FEE_CHAMP"]["best_head_fold_vs_global"] for m in m_names]
    cb1_pfwer = [attn_dict[m]["CB1_7FEE_CHAMP"]["p_fwer_best_head"] for m in m_names]
    sert_best = [attn_dict[m]["SERT_7LIA_CHOL"]["best_head_fold_vs_global"] for m in m_names]
    sert_pfwer = [attn_dict[m]["SERT_7LIA_CHOL"]["p_fwer_best_head"] for m in m_names]

    x = np.arange(len(m_names))
    w = 0.35
    ax1.bar(x - w / 2, cb1_best, w, color="#1f77b4", label="CB1 7FEE Peak Head (p_FWER)")
    ax1.bar(x + w / 2, sert_best, w, color="#d62728", label="SERT 7LIA Peak Head (p_FWER)")
    ax1.axhline(1.0, color="black", ls="--", lw=0.8)
    for xi, val, p in zip(x - w / 2, cb1_best, cb1_pfwer):
        ax1.text(xi, val + 0.2, f"{val:.2f}x\n(p={p:.2f})", ha="center", fontsize=6.6)
    for xi, val, p in zip(x + w / 2, sert_best, sert_pfwer):
        p_txt = "p<0.001" if p <= 0.001 + 1e-6 else (f"p={p:.3f}" if p < 0.05 else f"p={p:.2f}")
        ax1.text(xi, val + 0.2, f"{val:.2f}x\n({p_txt})", ha="center", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names)
    ax1.set_ylim(0, 14.2)
    ax1.set_ylabel("Peak Head Fold vs Global Background")
    ax1.set_title("A. Exploratory Attention Analysis & TM-Matched Head FWER")
    ax1.legend(loc="upper left", frameon=True)

    ax2.plot(seps, cb_hs, "o-", color="#1f77b4", lw=1.6, ms=4, label="CB1 7FEE hotspot pairs")
    ax2.plot(seps, cb_bg, "--", color="#1f77b4", lw=1.0, alpha=0.5, label="CB1 background pairs")
    ax2.plot(seps, sr_hs, "s-", color="#d62728", lw=1.6, ms=4, label="SERT CHOL1/3 pairs")
    ax2.plot(seps, sr_bg, "--", color="#d62728", lw=1.0, alpha=0.5, label="SERT background pairs")
    ax2.axvspan(7.5, 11.5, color="#ffeb99", alpha=0.45, label="2–3 α-helical turns (8–11 aa)")
    ax2.set_xlabel("Sequence Separation |i − j| (residues)")
    ax2.set_ylabel("Mean Symmetrized Attention (L25H0)")
    ax2.set_title("B. Illustrative Separation Profile (ESM-2 150M L25H0)")
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig4_attention_signatures")


def make_toc():
    """ACS Table of Contents graphic (3.25 in x 1.75 in)."""
    fig, ax = plt.subplots(figsize=(3.25, 1.75))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    ax.add_patch(plt.Rectangle((0.1, 0.4), 2.95, 4.6, fc="#eef4fa", ec="#1f77b4", lw=1.1))
    ax.text(1.57, 4.45, "Sequence Only", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#1f77b4")
    ax.text(1.57, 3.05, "ESM-2 (8M–650M)\nProtT5-XL\nAnkh-Large\nESMC-6B", ha="center", va="center", fontsize=5.3)
    ax.text(1.57, 1.15, "CRAC/CARC: 0.47\nZero-Shot: 0.80\nFinetuned: 0.91", ha="center", va="center", fontsize=5.2, fontweight="bold", color="#333333")

    ax.annotate("", xy=(3.52, 2.7), xytext=(3.08, 2.7), arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))

    ax.add_patch(plt.Rectangle((3.55, 0.4), 2.95, 4.6, fc="#fff5eb", ec="#ff7f0e", lw=1.1))
    ax.text(5.02, 4.45, "Beats 3D Surface", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#d95f02")
    ax.text(5.02, 2.90, "LF-TM: 0.795 vs 0.753\n7FEE Contact ρ=0.71\nPartial ρ=0.47\nPocket Rank ρ=0.82", ha="center", va="center", fontsize=5.0)
    ax.text(5.02, 1.10, "Controls for SASA,\nDepth & Hydropathy", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#a63603")

    ax.annotate("", xy=(6.97, 2.7), xytext=(6.53, 2.7), arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))

    ax.add_patch(plt.Rectangle((7.00, 0.4), 2.90, 4.6, fc="#edf8ed", ec="#2ca02c", lw=1.1))
    ax.text(8.45, 4.45, "OOD Transfer", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#2ca02c")
    ax.text(8.45, 2.90, "35 WT GPCRs: 0.927\n19 Strict Non-GPCR\nAUC: 0.778\nSERT CHOL1 & CHOL3", ha="center", va="center", fontsize=4.9)
    ax.text(8.45, 1.10, "No MD / PDB\nNeeded", ha="center", va="center", fontsize=5.2, fontweight="bold", color="#1b7837")

    fig.savefig(os.path.join(FIG_DIR, "toc_graphic.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "toc_graphic.png"), dpi=300)
    plt.close(fig)


def make_fig5(fig5_data, cbn_data, r2_stats):
    """Fig 5: Structure-level recovery with random nulls, CholBindNet Fig. 8 context, and out-of-design blind stress test."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.8, 9.4))

    # Panel A: 55 Class A GPCR structures (5-Fold Superfamily-Out CV vs. Zero-Shot Nulls & 3D Baselines)
    a55 = fig5_data["atlas_55_superfamily_out"]["methods"]
    gp_null = r2_stats["gpcr55_random_null"]
    specs_a = [
        ("Rand\nWhole", {"top1_5A": {"rate_pct": gp_null["random_whole_protein"]["top1_5A_pct"]}, "top1_exact": {"rate_pct": gp_null["random_whole_protein"]["top1_exact_pct"]}}, "#bbbbbb"),
        ("Rand\nLF-TM", {"top1_5A": {"rate_pct": gp_null["random_lftm_residue"]["top1_5A_pct"]}, "top1_exact": {"rate_pct": gp_null["random_lftm_residue"]["top1_exact_pct"]}}, "#999999"),
        ("CRAC/CARC", a55["CRAC_CARC"], "#7f7f7f"),
        ("KD_TM19", a55["KD_TM19"], "#9467bd"),
        ("fpocket\n(ZS Core)", a55["fpocket_3D"], "#8c564b"),
        ("ZS ProtT5", a55["ZS_ProtT5_XL"], "#17becf"),
        ("3D Struct\nEnv RF", a55["3D_Struct_Env_RF"], "#bcbd22"),
        ("FT ESM2\n8M (CV)", a55["FT_ESM2_8M"], "#1f77b4"),
        ("FT ESM2\n150M (CV)", a55["FT_ESM2_150M_Top2"], "#1f77b4"),
        ("FT ESM2\n650M (CV)", a55["FT_ESM2_650M"], "#1f77b4"),
        ("FT ESMC\n6B (CV)", a55["FT_ESMC_6B_12ep"], "#2ca02c"),
        ("FT ProtT5\nXL (CV)", a55["FT_ProtT5_XL"], "#ff7f0e"),
        ("FT Ankh\nLarge (CV)", a55["FT_Ankh_Large"], "#d62728"),
    ]
    x1 = np.arange(len(specs_a))
    w1 = 0.38
    vals_5a = [d["top1_5A"]["rate_pct"] for _, d, _ in specs_a]
    vals_ex = [d.get("top1_exact", {}).get("rate_pct", 0.0) for _, d, _ in specs_a]
    cols_a = [c for _, _, c in specs_a]

    ax1.bar(x1 - w1 / 2, vals_5a, w1, color=cols_a, edgecolor="black", lw=0.5, label="Top-1 within 5.0 Å of Hotspot (%)")
    ax1.bar(x1 + w1 / 2, vals_ex, w1, color=cols_a, alpha=0.45, hatch="///", edgecolor="black", lw=0.5, label="Top-1 Exact Hotspot Match (%)")

    for xi, v5, vex, (_, d, _) in zip(x1, vals_5a, vals_ex, specs_a):
        ax1.text(xi - w1 / 2, v5 + 1.5, f"{v5:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
        if "top1_exact" in d:
            ax1.text(xi + w1 / 2, vex + 1.5, f"{vex:.0f}", ha="center", va="bottom", fontsize=5.8)
        else:
            ax1.text(xi + w1 / 2, 2.5, "N/A", ha="center", va="bottom", fontsize=5.5, color="#555555")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([l for l, _, _ in specs_a], rotation=30, ha="right", fontsize=6.6)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Correctly Predicted Structures (% of 55 GPCRs)")
    ax1.set_title("A. 55 GPCRs: Superfamily-Out CV vs. Random Nulls & Zero-Shot 3D")
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel B: 19 Strictly Non-GPCR External Crystal CLR PDBs (Strict GPCR-OOD vs. Out-of-Design Blind fpocket+CBN)
    ng = fig5_data["ng19_external_gpcr_ood"]["methods"]
    ng_cbn = cbn_data["direct_blind_fpocket_rerank"]["ng19_blind_fpocket_rerank"]["methods"]
    ng_null = r2_stats["ng19_random_null"]
    specs_b = [
        ("Rand\nSeq", {"top1_5A": {"rate_pct": ng_null["top1_5A_pct"]}, "top3_5A": {"rate_pct": ng_null["top3_5A_pct"]}, "top5_5A": {"rate_pct": ng_null["top5_5A_pct"]}}, "#bbbbbb"),
        ("CRAC/CARC", ng["CRAC_CARC"], "#7f7f7f"),
        ("KD_TM19", ng["KD_TM19"], "#9467bd"),
        ("apo fpocket\n(3D Cavity)", ng["fpocket_3D"], "#8c564b"),
        ("fpocket +\nChol-GAT", ng_cbn["fpocket_plus_Chol_GAT"], "#a55194"),
        ("fpocket +\nChol-GNN", ng_cbn["fpocket_plus_Chol_GNN"], "#e377c2"),
        ("fpocket +\nChol-GCN", ng_cbn["fpocket_plus_Chol_GCN"], "#ce6dbd"),
        ("CHASER\n150M (MLP)", ng["CHASER_ESM2_150M_MLP"], "#17becf"),
        ("CHASER\n650M", ng["CHASER_ESM2_650M"], "#1f77b4"),
        ("CHASER\nProtT5", ng["CHASER_ProtT5_XL"], "#ff7f0e"),
        ("CHASER\nAnkh", ng["CHASER_Ankh_Large"], "#d62728"),
        ("CHASER\nESMC-6B", ng["CHASER_ESMC_6B"], "#2ca02c"),
    ]
    x2 = np.arange(len(specs_b))
    w2 = 0.27
    t1 = [d["top1_5A"]["rate_pct"] for _, d, _ in specs_b]
    t3 = [d["top3_5A"]["rate_pct"] for _, d, _ in specs_b]
    t5 = [d["top5_5A"]["rate_pct"] for _, d, _ in specs_b]
    cols_b = [c for _, _, c in specs_b]

    ax2.bar(x2 - w2, t1, w2, color=cols_b, edgecolor="black", lw=0.5, label="Top-1 ≤ 5.0 Å (%)")
    ax2.bar(x2, t3, w2, color=cols_b, alpha=0.62, hatch="..", edgecolor="black", lw=0.5, label="Top-3 ≤ 5.0 Å (%)")
    ax2.bar(x2 + w2, t5, w2, color=cols_b, alpha=0.35, hatch="///", edgecolor="black", lw=0.5, label="Top-5 ≤ 5.0 Å (%)")

    for xi, v1, v5 in zip(x2, t1, t5):
        ax2.text(xi - w2, v1 + 1.2, f"{v1:.0f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold",
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.25))
        ax2.text(xi + w2, v5 + 1.2, f"{v5:.0f}", ha="center", va="bottom", fontsize=5.3,
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.25))

    ax2.axhline(5.3, color="#555555", ls=":", lw=1.1, label="DiffDock (5.3%, n=57; reported in CBN Fig. 8)")
    ax2.axhline(13.0, color="#444444", ls="--", lw=1.1, label="Chai-1 (13.0%, n=23; reported in CBN Fig. 8)")
    ax2.axhline(20.0, color="#222222", ls="-.", lw=1.1, label="LABind (20.0%, n=5; reported in CBN Fig. 8)")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for l, _, _ in specs_b], rotation=30, ha="right", fontsize=6.5)
    ax2.set_ylim(0, 94)
    ax2.set_ylabel("Structures with CLR Site ≤ 5.0 Å (% of 19 Non-GPCRs)")
    ax2.set_title("B. 19 Non-GPCRs (GPCR-OOD): 1D CHASER vs. Out-of-Design fpocket+CBN")
    ax2.legend(loc="upper left", fontsize=5.8, frameon=True, ncol=2)

    # Panel C: CholBindNet Fig. 8 Reported Comparators + Direct Evaluation on NG-19 Crystal CLR
    pub = cbn_data["published_cholbindnet_fig8_csvs"]
    nat = cbn_data["direct_native_clr_evaluation"]["ng19_closest_clr_per_protein"]
    bars_c = [
        ("Chol-GNN\n(CBN Fig.8)", pub["Chol_GNN"]["thr05_mean_pct"], "#e377c2", "///"),
        ("Chol-3DCNN\n(CBN Fig.8)", pub["Chol_3DCNN"]["thr05_mean_pct"], "#f7b6d2", "///"),
        ("Chol-GCN\n(CBN Fig.8)", pub["Chol_GCN"]["thr05_mean_pct"], "#ce6dbd", "///"),
        ("Chol-GAT\n(CBN Fig.8)", pub["Chol_GAT"]["thr05_mean_pct"], "#a55194", "///"),
        ("Chol-GNN\n(NG-19 CLR)", nat["GNN"]["thr05_exp_mean_pct"], "#e377c2", ""),
        ("Chol-GCN\n(NG-19 CLR)", nat["GCN"]["thr05_exp_mean_pct"], "#ce6dbd", ""),
        ("Chol-GAT\n(NG-19 CLR)", nat["GAT"]["thr05_exp_mean_pct"], "#a55194", ""),
        ("AF3\n(best min)", pub["AlphaFold3"]["best_min_dist_le5A_pct"], "#393b79", ".."),
        ("P2Rank-FT\n(any pock)", pub["P2Rank"]["finetuned_any_pocket_mean_pct"], "#637939", ".."),
        ("P2Rank-FT\n(Top-3)", pub["P2Rank"]["finetuned_top3_mean_pct"], "#8ca252", ".."),
        ("LABind\n(n=5)", pub["LABind"]["paper_reported_singlechain_n5_pct"], "#843c39", ".."),
        ("Chai-1\n(n=23)", pub["Chai_1"]["paper_reported_pct"], "#ad494a", ".."),
        ("DiffDock\n(n=57)", pub["DiffDock"]["paper_reported_n57_pct"], "#d6616b", ".."),
    ]
    x3 = np.arange(len(bars_c))
    vals_c = [b[1] for b in bars_c]
    ax3.bar(x3, vals_c, 0.72, color=[b[2] for b in bars_c], hatch=[b[3] for b in bars_c], edgecolor="black", lw=0.6)
    ax3.axvline(6.5, color="#333333", ls="--", lw=1.0)
    ax3.text(3.0, 103.5, "Known 5 Å Crystal-CLR Classification", ha="center", fontsize=7.4, fontweight="bold")
    ax3.text(9.5, 103.5, "Blind Localization (Reported in CBN Fig. 8)", ha="center", fontsize=7.2, fontweight="bold")
    for xi, vc in zip(x3, vals_c):
        ax3.text(xi, vc + 1.5, f"{vc:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([b[0] for b in bars_c], rotation=32, ha="right", fontsize=6.7)
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Positive / Site Recovery Rate (%)")
    ax3.set_title("C. CholBindNet Fig. 8 (n=57, Reported) & Direct NG-19 Crystal-CLR Run")

    # Panel D: Threshold-Free Cavity Discrimination (AUROC) & Cutoff >= 0.5 Saturation under Blind Repurposing
    a55_cbn = cbn_data["direct_blind_fpocket_rerank"]["atlas55_blind_fpocket_rerank"]["methods"]
    groups_d = [
        ("NG-19\nChol-GNN", ng_cbn["fpocket_plus_Chol_GNN"]),
        ("NG-19\nChol-GCN", ng_cbn["fpocket_plus_Chol_GCN"]),
        ("NG-19\nChol-GAT", ng_cbn["fpocket_plus_Chol_GAT"]),
        ("GPCR-55\nChol-GNN", a55_cbn["fpocket_plus_Chol_GNN"]),
        ("GPCR-55\nChol-GCN", a55_cbn["fpocket_plus_Chol_GCN"]),
        ("GPCR-55\nChol-GAT", a55_cbn["fpocket_plus_Chol_GAT"]),
    ]
    x4 = np.arange(len(groups_d))
    w4 = 0.34
    tp_r = [g[1]["hit_pocket_ge05_pct"] for g in groups_d]
    fp_r = [g[1]["decoy_pocket_fp_ge05_pct"] for g in groups_d]
    aucs = [g[1]["pocket_auroc"] for g in groups_d]
    ax4.bar(x4 - w4 / 2, tp_r, w4, color="#2ca02c", edgecolor="black", lw=0.6, label="True Chol Cavity ≥ 0.5 (%)")
    ax4.bar(x4 + w4 / 2, fp_r, w4, color="#d62728", alpha=0.82, hatch="///", edgecolor="black", lw=0.6, label="Non-Chol Decoy Cavity ≥ 0.5 (%)")
    for xi, tpv, fpv, auc in zip(x4, tp_r, fp_r, aucs):
        ax4.text(xi - w4 / 2, tpv + 1.2, f"{tpv:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
        ax4.text(xi + w4 / 2, fpv + 1.2, f"{fpv:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
        ax4.text(xi, max(tpv, fpv) + 6.8, f"AUROC={auc:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                 bbox=dict(facecolor="#fff7e6", edgecolor="#cccccc", pad=1.2))
    ax4.axvline(2.5, color="#444444", ls=":", lw=1.0)
    ax4.set_xticks(x4)
    ax4.set_xticklabels([g[0] for g in groups_d], fontsize=7.5)
    ax4.set_ylim(0, 128)
    ax4.set_ylabel("fpocket Cavities Scored Positive at Default 0.5 (%)")
    ax4.set_title("D. Out-of-Design Blind Cavity Repurposing: Threshold-Free AUROC")
    ax4.legend(loc="upper center", ncol=2, fontsize=6.8, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig5_structure_recovery")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    champ = json.load(open(f"{OUT_DIR}/champ_7fee.json"))
    sert = json.load(open(f"{OUT_DIR}/sert_benchmark.json"))
    b10 = json.load(open(f"{OUT_DIR}/rev_bootstrap_10k.json"))
    rev1 = json.load(open(f"{OUT_DIR}/rev1_local_results.json"))
    rev_sol = json.load(open(f"{OUT_DIR}/rev_solaris_results.json"))
    rev_ankh = json.load(open(f"{OUT_DIR}/rev_gluon_ankh.json"))
    rev_esmc = json.load(open(f"{OUT_DIR}/rev_gluon_esmc6b.json"))
    esmc = json.load(open(f"{OUT_DIR}/esmc6b_results.json"))
    c3_pae = json.load(open(f"{OUT_DIR}/control3_ankh_large_prott5_xl.json"))
    fig5_data = json.load(open(f"{OUT_DIR}/rev_fig5_structure_recovery.json"))
    cbn_data = json.load(open(f"{OUT_DIR}/rev_cholbindnet_head2head.json"))
    r2_stats = json.load(open(f"{OUT_DIR}/rev_revision2_stats.json"))

    c3a_map = {
        "esm2_8m": json.load(open(f"{OUT_DIR}/control3_esm2_8m.json"))["esm2_8m"]["control3a_gpcr_uniprot_wt"],
        "esm2_150m": json.load(open(f"{OUT_DIR}/control3_esm2_150m.json"))["esm2_150m"]["control3a_gpcr_uniprot_wt"],
        "esm2_650m": json.load(open(f"{OUT_DIR}/control3_esm2_650m.json"))["esm2_650m"]["control3a_gpcr_uniprot_wt"],
        "prott5_xl": c3_pae["prott5_xl"]["control3a_gpcr_uniprot_wt"],
        "ankh_large": c3_pae["ankh_large"]["control3a_gpcr_uniprot_wt"],
        "esmc_6b": esmc["control3a_gpcr_uniprot_wt"],
    }
    c3b_map = {
        "esm2_8m": rev_sol["esm2_8m"]["control3b"],
        "esm2_150m": rev_sol["esm2_150m"]["control3b"],
        "esm2_650m": rev_sol["esm2_650m"]["control3b"],
        "prott5_xl": rev_sol["prott5_xl"]["control3b"],
        "ankh_large": rev_ankh["ankh_large"]["control3b"],
        "esmc_6b": rev_esmc["control3b"],
    }

    make_fig1(b10)
    make_fig2(champ, rev1)
    make_fig3(c3a_map, c3b_map)
    make_fig4(champ, sert, rev1, rev_sol, rev_ankh)
    make_fig5(fig5_data, cbn_data, r2_stats)
    make_toc()
    print("Regenerated all 5 figures + TOC graphic in", FIG_DIR)


if __name__ == "__main__":
    main()
