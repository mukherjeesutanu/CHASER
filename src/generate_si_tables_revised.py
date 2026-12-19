"""Generate revised SI Tables S1-S8 directly from verified revision JSON/NPZ outputs."""

import json
import os
import re
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{BASE_DIR}/outputs"
MS_DIR = f"{BASE_DIR}/manuscript"


def esc(s):
    s = str(s)
    for ch, rep in [("β", "$\\beta$"), ("δ", "$\\delta$"), ("κ", "$\\kappa$"), ("μ", "$\\mu$"), ("α", "$\\alpha$"), ("γ", "$\\gamma$")]:
        s = s.replace(ch, rep)
    return s.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def get_ranks(scores):
    order = np.argsort(-scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def main():
    os.makedirs(MS_DIR, exist_ok=True)
    atlas = json.load(open(f"{OUT}/atlas_dataset.json"))
    uprot = json.load(open(f"{OUT}/atlas_uniprot_full.json"))
    ng = json.load(open(f"{OUT}/nongpcr_chol_dataset.json"))
    cb1 = json.load(open(f"{OUT}/champ_7fee.json"))
    sert = json.load(open(f"{OUT}/sert_benchmark.json"))
    cpm = json.load(open(f"{OUT}/champ_paper_matching.json"))
    zs = json.load(open(f"{OUT}/zeroshot_results.json"))
    fp = json.load(open(f"{OUT}/frozen_probe_results.json"))
    pae = json.load(open(f"{OUT}/prott5_ankh_esm650_results.json"))
    esmc = json.load(open(f"{OUT}/esmc6b_results.json"))
    b10 = json.load(open(f"{OUT}/rev_bootstrap_10k.json"))
    rev1 = json.load(open(f"{OUT}/rev1_local_results.json"))
    rev_sol = json.load(open(f"{OUT}/rev_solaris_results.json"))
    rev_ankh = json.load(open(f"{OUT}/rev_gluon_ankh.json"))
    rev_esmc = json.load(open(f"{OUT}/rev_gluon_esmc6b.json"))
    c2b_esm = json.load(open(f"{OUT}/control2b_multiseed_esm2_150m.json"))
    c2b_ankh = json.load(open(f"{OUT}/control2b_multiseed_ankh_large.json"))

    rk150 = get_ranks(np.load(f"{OUT}/finetune_preds.npz")["p7_150m"])
    rk650 = get_ranks(np.load(f"{OUT}/preds_esm2_650m.npz")["ft_7fee"])
    rkpt5 = get_ranks(np.load(f"{OUT}/preds_prott5_xl.npz")["ft_7fee"])
    rkankh = get_ranks(np.load(f"{OUT}/preds_ankh_large.npz")["ft_7fee"])
    rkesmc = get_ranks(np.load(f"{OUT}/rev_gluon_esmc6b_oof.npz")["ft_7fee_12ep"])

    sk150 = get_ranks(np.load(f"{OUT}/finetune_preds.npz")["sert_150m"])
    sk650 = get_ranks(np.load(f"{OUT}/preds_esm2_650m.npz")["ft_sert"])
    skpt5 = get_ranks(np.load(f"{OUT}/preds_prott5_xl.npz")["ft_sert"])
    skankh = get_ranks(np.load(f"{OUT}/preds_ankh_large.npz")["ft_sert"])
    skesmc = get_ranks(np.load(f"{OUT}/preds_esmc6b.npz")["ft_sert"])

    lines = ["% Auto-generated from verified outputs/*.json and outputs/*.npz\n"]

    # Table S1: 55 GPCRs
    lines.append("{\\scriptsize")
    lines.append("\\begin{longtable}{llllrrrr}")
    lines.append("\\caption{Complete inventory of the 55 Class A GPCR structures from \\textit{GPCRCholesterolAtlas} mapped to 35 unique wild-type (WT) UniProt receptors and partitioned into five Superfamily-Out folds ($\\le 39.9\\%$ global sequence identity defined as $\\text{matches}/\\max(L_1,L_2)$; $\\le 42.4\\%$ under $\\min(L_1,L_2)$): Fold 1 Aminergic (15), Fold 2 Peptide (14), Fold 3 Protein+Steroid (8+2), Fold 4 Nucleotide+Melatonin (6+2), Fold 5 Lipid+MAS-related+Orphan (4+2+2).}\\\\")
    lines.append("\\toprule")
    lines.append("PDB & Receptor & Superfamily & UniProt & Fold & $N_{\\mathrm{res}}$ & $N_{\\mathrm{pos}}$ & Pos (\\%) \\\\")
    lines.append("\\midrule\\endfirsthead")
    lines.append("\\toprule PDB & Receptor & Superfamily & UniProt & Fold & $N_{\\mathrm{res}}$ & $N_{\\mathrm{pos}}$ & Pos (\\%) \\\\ \\midrule\\endhead")
    lines.append("\\bottomrule\\endfoot")
    umap = {r["pdb_id"]: r["uniprot_id"] for r in uprot}
    tot_res, tot_pos = 0, 0
    for r in sorted(atlas, key=lambda x: (x["super_fold"], x["superfamily"], x["receptor"], x["pdb_id"])):
        tot_res += r["n_res"]; tot_pos += r["n_pos"]
        lines.append(f"{esc(r['pdb_id'].upper())} & {esc(r['receptor'])} & {esc(r['superfamily'])} & {esc(umap.get(r['pdb_id'], '--'))} & {r['super_fold']+1} & {r['n_res']} & {r['n_pos']} & {100*r['n_pos']/r['n_res']:.1f} \\\\")
    lines.append("\\midrule")
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{Total (55 structures; 35 unique UniProt IDs)}}}} & \\textbf{{{tot_res}}} & \\textbf{{{tot_pos}}} & \\textbf{{{100*tot_pos/tot_res:.2f}}} \\\\")
    lines.append("\\end{longtable}\n}\n")

    # Table S2: 23 Non-Class-A TM proteins (19 strictly non-GPCR + 4 non-Class-A GPCR controls; complex-grouped folds)
    lines.append("{\\scriptsize")
    lines.append("\\begin{longtable}{llp{4.4cm}lrrrr}")
    lines.append("\\caption{Inventory of the 23 non-Class-A cholesterol-bound multi-pass transmembrane proteins ($\\ge 3$ TM helices, $<40\\%$ sequence identity, $5.0\\,\\text{\\AA}$ CLR contact cutoff), comprising 19 strictly non-GPCR proteins and 4 non-Class-A GPCR controls marked with * (Smoothened, Frizzled-4, CRHR1, GABA-B R1), assigned to five PDB-complex-grouped cross-validation folds (\\texttt{cg\\_fold}, keeping co-complex chains \\texttt{P19491}/\\texttt{Q6ZWS4} in \\texttt{6PEQ,6UCB} and \\texttt{Q9ULV1}/\\texttt{O95859} in \\texttt{35YU} in the same fold).}\\\\")
    lines.append("\\toprule")
    lines.append("UniProt & PDB ID(s) & Protein Name & TM & Fold & $N_{\\mathrm{res}}$ & $N_{\\mathrm{pos}}$ & Pos (\\%) \\\\")
    lines.append("\\midrule\\endfirsthead")
    lines.append("\\toprule UniProt & PDB ID(s) & Protein Name & TM & Fold & $N_{\\mathrm{res}}$ & $N_{\\mathrm{pos}}$ & Pos (\\%) \\\\ \\midrule\\endhead")
    lines.append("\\bottomrule\\endfoot")
    ng_res, ng_pos = 0, 0
    for r in sorted(ng, key=lambda x: (x["cg_fold"], -x["n_pos"])):
        ng_res += r["n_res"]; ng_pos += r["n_pos"]
        star = "*" if r.get("is_gpcr", False) else ""
        lines.append(f"{esc(r['uniprot_id'])}{star} & {esc(r['pdb_id'])} & {esc(r['name'][:54])} & {r['n_tm']} & {r['cg_fold']+1} & {r['n_res']} & {r['n_pos']} & {100*r['n_pos']/r['n_res']:.1f} \\\\")
    lines.append("\\midrule")
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{Total (23 proteins: 19 strictly non-GPCR + 4 non-Class-A GPCR*)}}}} & \\textbf{{{ng_res}}} & \\textbf{{{ng_pos}}} & \\textbf{{{100*ng_pos/ng_res:.2f}}} \\\\")
    lines.append("\\end{longtable}\n}\n")

    # Table S3A: Full Zero-Shot Variants across 6 models (transparency vs selection bias)
    lines.append("\\renewcommand{\\thetable}{S3A}")
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering\\scriptsize")
    lines.append("\\caption{Complete zero-shot pLM benchmark across all evaluated scoring formulations (addressing selection across zero-shot variants; Table~1 fixes \\texttt{ZS\\_Emb\\_SterolContrast} \\textit{a priori} across all six models).}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{llccccccc}")
    lines.append("\\toprule")
    lines.append("Model & Zero-Shot Formulation & Atlas AUC & Atlas PR & LF-TM AUC & Top-25 & 7FEE AUC & 7FEE $\\rho_{\\mathrm{ps}}$ & SERT AUC \\\\")
    lines.append("\\midrule")
    lines.append(f"Seq Baseline & CRAC/CARC & {zs['atlas_55_gpcrs']['Seq_CRAC_CARC']['roc_auc']:.4f} & {zs['atlas_55_gpcrs']['Seq_CRAC_CARC']['pr_auc']:.4f} & {b10['ci95']['Seq_CRAC_CARC']['lftm_auc']:.4f} & {zs['atlas_55_gpcrs']['Seq_CRAC_CARC']['top25_recall']:.4f} & {cpm['cb1_7fee_summary']['Seq_CRAC_CARC']['champ_22_roc_auc']:.4f} & {cpm['cb1_7fee_summary']['Seq_CRAC_CARC']['spearman_contact_ps']:.4f} & {cpm['sert_summary']['Seq_CRAC_CARC']['all_roc_auc']:.4f} \\\\")
    lines.append(f"Seq Baseline & KD\\_TM19 & {zs['atlas_55_gpcrs']['Seq_KyteDoolittle_TM19']['roc_auc']:.4f} & {zs['atlas_55_gpcrs']['Seq_KyteDoolittle_TM19']['pr_auc']:.4f} & {b10['ci95']['Seq_KyteDoolittle_TM19']['lftm_auc']:.4f} & {zs['atlas_55_gpcrs']['Seq_KyteDoolittle_TM19']['top25_recall']:.4f} & {cpm['cb1_7fee_summary']['Seq_KyteDoolittle']['champ_22_roc_auc']:.4f} & {cpm['cb1_7fee_summary']['Seq_KyteDoolittle']['spearman_contact_ps']:.4f} & {cpm['sert_summary']['Seq_KyteDoolittle']['all_roc_auc']:.4f} \\\\")
    lines.append("\\midrule")
    for m_lbl, t in [("ESM-2 8M", "esm2_8m"), ("ESM-2 150M", "esm2_150m")]:
        d = rev1["zeroshot_sterol_contrast"][t]
        t25 = b10["ci95"][f"ZS_Contrast_{m_lbl.replace('-','').replace(' ','_')}"]['top25_recall']
        lines.append(f"{m_lbl} & \\textbf{{ZS\\_Emb\\_SterolContrast (primary)}} & {d['atlas_auc']:.4f} & {d['atlas_pr']:.4f} & {d['lftm_auc']:.4f} & {t25:.4f} & {d['cb1_7fee_auc']:.4f} & -- & {d['sert_7lia_auc']:.4f} \\\\")
        lines.append(f"{m_lbl} & ZS\\_Hydro$\\times$Attn & {zs['atlas_55_gpcrs'][f'{t}_Hydro_x_Attn']['roc_auc']:.4f} & {zs['atlas_55_gpcrs'][f'{t}_Hydro_x_Attn']['pr_auc']:.4f} & -- & {zs['atlas_55_gpcrs'][f'{t}_Hydro_x_Attn']['top25_recall']:.4f} & {zs['champ_7fee'][f'{t}_Hydro_x_Attn']['roc_auc']:.4f} & -- & {zs['sert_7lia'][f'{t}_Hydro_x_Attn']['roc_auc']:.4f} \\\\")
        lines.append(f"{m_lbl} & ZS\\_MLM\\_SterolLogOdds & {zs['atlas_55_gpcrs'][f'{t}_MLM_SterolLogOdds']['roc_auc']:.4f} & {zs['atlas_55_gpcrs'][f'{t}_MLM_SterolLogOdds']['pr_auc']:.4f} & -- & {zs['atlas_55_gpcrs'][f'{t}_MLM_SterolLogOdds']['top25_recall']:.4f} & {zs['champ_7fee'][f'{t}_MLM_SterolLogOdds']['roc_auc']:.4f} & -- & {zs['sert_7lia'][f'{t}_MLM_SterolLogOdds']['roc_auc']:.4f} \\\\")
    for m_lbl, m_key, bkey in [("ESM-2 650M", "esm2_650m", "ZS_Contrast_ESM2_650M"), ("ProtT5-XL", "prott5_xl", "ZS_Contrast_ProtT5_XL"), ("Ankh-Large", "ankh_large", "ZS_Contrast_Ankh_Large")]:
        for zkey, zlbl in [("ZS_Emb_SterolContrast", "\\textbf{ZS\\_Emb\\_SterolContrast (primary)}"), ("ZS_Emb_MotifSim", "ZS\\_Emb\\_MotifSim"), ("ZS_Emb_x_Attn", "ZS\\_Emb$\\times$Attn")]:
            a = pae[m_key]["zeroshot"]["atlas_super"][zkey]
            c = pae[m_key]["zeroshot"]["champ_7fee"][zkey]
            s = pae[m_key]["zeroshot"]["sert_7lia"][zkey]
            lfv = f"{b10['ci95'][bkey]['lftm_auc']:.4f}" if zkey == "ZS_Emb_SterolContrast" else "--"
            lines.append(f"{m_lbl} & {zlbl} & {a['roc_auc']:.4f} & {a['pr_auc']:.4f} & {lfv} & {a['top25_recall']:.4f} & {c['roc_auc']:.4f} & {c['spearman_ps']:.4f} & {s['roc_auc']:.4f} \\\\")
    for zkey, zlbl in [("ZS_Emb_SterolContrast", "\\textbf{ZS\\_Emb\\_SterolContrast (primary)}"), ("ZS_Emb_MotifSim", "ZS\\_Emb\\_MotifSim"), ("ZS_MLM_SterolLogOdds", "ZS\\_MLM\\_SterolLogOdds")]:
        a = esmc["zeroshot"]["atlas_super"][zkey]
        c = esmc["zeroshot"]["champ_7fee"][zkey]
        s = esmc["zeroshot"]["sert_7lia"][zkey]
        lines.append(f"ESMC-6B & {zlbl} & {a['roc_auc']:.4f} & {a['pr_auc']:.4f} & {a['lftm_auc']:.4f} & {a['top25_recall']:.4f} & {c['roc_auc']:.4f} & {c['spearman_ps']:.4f} & {s['roc_auc']:.4f} \\\\")
    lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # Table S3B: Complete Frozen Probes + ALL 3 Permutation Controls (LogReg, RF, MLP) across all 6 models
    lines.append("\\renewcommand{\\thetable}{S3B}")
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering\\scriptsize")
    lines.append("\\caption{Complete frozen-probe benchmarks (LogReg, Random Forest, and \\textit{a priori} Table~1 probe MLP) alongside shuffled-label permutation controls executed across all three classifiers and all six models.}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{llccccccc}")
    lines.append("\\toprule")
    lines.append("Model & Probe / Control & Atlas AUC & Atlas PR & TM AUC & Top-25 & 7FEE AUC & 7FEE $\\rho_{\\mathrm{ps}}$ & SERT AUC \\\\")
    lines.append("\\midrule")
    perm_map = {
        "esm2_8m": rev1["perm_controls_8m_150m"]["esm2_8m"],
        "esm2_150m": rev1["perm_controls_8m_150m"]["esm2_150m"],
        "esm2_650m": rev_sol["esm2_650m"]["perm_controls"],
        "prott5_xl": rev_sol["prott5_xl"]["perm_controls"],
        "ankh_large": rev_ankh["ankh_large"]["perm_controls"],
        "esmc_6b": rev_esmc["perm_controls"],
    }
    for m_lbl, m_key, src in [("ESM-2 8M", "esm2_8m", fp), ("ESM-2 150M", "esm2_150m", fp), ("ESM-2 650M", "esm2_650m", pae), ("ProtT5-XL", "prott5_xl", pae), ("Ankh-Large", "ankh_large", pae), ("ESMC-6B", "esmc_6b", {"esmc_6b": esmc})]:
        block = src[m_key] if src is fp else src[m_key]["frozen_probe"]
        for clf in ["LogReg", "RandomForest", "MLP"]:
            a = block["superfamily_out_cv"][clf]
            c = block["leave_cannabinoid_out_7fee"][clf]
            s = block["cross_family_sert"][clf]
            rh = c.get("spearman_ps", c.get("spearman_contact_ps", 0.0))
            tag_lbl = f"\\textbf{{Probe {clf}}}" if clf == "MLP" else f"Probe {clf}"
            lines.append(f"{m_lbl} & {tag_lbl} & {a['roc_auc']:.4f} & {a['pr_auc']:.4f} & {a['tm_roc_auc']:.4f} & {a['top25_recall']:.4f} & {c['roc_auc']:.4f} & {rh:.4f} & {s['roc_auc']:.4f} \\\\")
        pm = perm_map[m_key]
        lines.append(f"{m_lbl} & Perm (LR / RF / MLP) AUC & \\multicolumn{{7}}{{l}}{{{pm['LogReg']['roc_auc']:.4f} / {pm['RandomForest']['roc_auc']:.4f} / {pm['MLP']['roc_auc']:.4f} (PR: {pm['LogReg']['pr_auc']:.4f} / {pm['RandomForest']['pr_auc']:.4f} / {pm['MLP']['pr_auc']:.4f})}} \\\\")
        lines.append("\\midrule")
    lines.pop()  # remove last midrule
    lines.append("\\bottomrule\\end{tabular}}")
    lines.append("\\begin{flushleft}\\scriptsize Note: Slight differences ($\\le 0.003$) between Table~S3B and Table~1 MLP rows for 650M/ProtT5/Ankh reflect independent worker MLP fits saved in full-resolution bootstrap OOF arrays.\\end{flushleft}")
    lines.append("\\end{table}\n\\setcounter{table}{3}\n\\renewcommand{\\thetable}{S\\arabic{table}}\n")

    # Table S4: 22 CHAMP Outliers on CB1 7FEE
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering\\scriptsize")
    lines.append("\\caption{Residue-level comparison of the 22 CHAMP kinetic outliers in human CB1 (\\texttt{7FEE}, $N=290$) with MD max contact duration, crystallographic cholesterol contacts (\\texttt{CLR 1201/1202}), and sequence-only finetuned pLM ranks (out of 290 residues; models adapted in the final two blocks).}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{rlcrccccc}")
    lines.append("\\toprule")
    lines.append("Resid & AA (BW) & Max Contact (ps) & Xtal CLR & ESM2-150M & ESM2-650M & ProtT5-XL & Ankh-Large & ESMC-6B (12ep) \\\\")
    lines.append("\\midrule")
    rid_to_idx = {int(rid): i for i, rid in enumerate(cb1["resids"])}
    for o in sorted(cpm["cb1_7fee_outliers"], key=lambda x: -x["max_ps"]):
        idx = rid_to_idx[int(o["resid"])]
        xt = "Yes" if o["in_xtal_clr"] else "No"
        bw = o["bw"] if o["bw"] else "--"
        lines.append(f"{o['resid']} & {o['resname']} ({esc(bw)}) & {o['max_ps']:,} & {xt} & {rk150[idx]} & {rk650[idx]} & {rkpt5[idx]} & {rkankh[idx]} & {rkesmc[idx]} \\\\")
    lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # Table S5: CB1 7FEE 7 NanoShaper Pockets
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering\\small")
    lines.append("\\caption{CHAMP NanoShaper pocket rankings in CB1 (\\texttt{7FEE}) compared against mean finetuned pLM hotspot probabilities across pocket-lining residues.}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{rrrrrr}")
    lines.append("\\toprule")
    lines.append("Pocket ID & CHAMP Total Score & CHAMP Outlier Score & Contributing Pts & FT ESM2-8M & FT ESM2-150M \\\\")
    lines.append("\\midrule")
    pts_map = {pk["pocket_id"]: pk["contributing_points"] for pk in cb1["ranked_pockets"]}
    for pk in cpm["cb1_7fee_pockets"]:
        lines.append(f"{pk['pocket_id']} & {pk['champ_total_score']:,} & {pk['champ_outlier_score']:,} & {pts_map[pk['pocket_id']]} & {pk['ft_8m_mean']:.3f} & {pk['ft_150m_mean']:.3f} \\\\")
    lines.append("\\midrule")
    lines.append(f"\\multicolumn{{6}}{{l}}{{Pocket-level Spearman $\\rho$: ESM2-150M = 0.7143; ESM2-650M = {pae['esm2_650m']['finetuned']['leave_cannabinoid_out_7fee']['pocket_rank_rho']:.4f}; ProtT5-XL = {pae['prott5_xl']['finetuned']['leave_cannabinoid_out_7fee']['pocket_rank_rho']:.4f}; Ankh-Large = {pae['ankh_large']['finetuned']['leave_cannabinoid_out_7fee']['pocket_rank_rho']:.4f}; Ankh MLP = {pae['ankh_large']['frozen_probe']['leave_cannabinoid_out_7fee']['MLP']['pocket_rank_rho']:.4f}; ESMC-6B = {esmc['finetuned']['leave_cannabinoid_out_7fee']['pocket_rank_rho']:.4f}}} \\\\")
    lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # Table S6: All 17 SERT CHOL1 + CHOL3 residues
    site_map = {int(sr["resid"]): sr["site"] for sr in cpm["sert_residues"]}
    site_map[85] = "CHOL1 (7MGW)"
    s_rows = []
    for i, (rid, lab) in enumerate(zip(sert["resids_7lia"], sert["labels_7lia"])):
        if lab == 1:
            s_rows.append((site_map.get(int(rid), "CHOL1"), int(rid), sert["seq_7lia"][i], sk150[i], sk650[i], skpt5[i], skankh[i], skesmc[i]))
    s_rows.sort()
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering\\scriptsize")
    lines.append("\\caption{Per-residue sequence-only GPCR-trained OOD ranks across all 17 crystallographic cholesterol contacts in human SERT (\\texttt{7LIA}/\\texttt{7MGW}/\\texttt{5I6X}, $N=539$ resolved residues; two binding clusters: \\texttt{CHOL1} and \\texttt{CHOL3}).}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{rlcccccc}")
    lines.append("\\toprule")
    lines.append("Resid & AA & Site & ESM2-150M & ESM2-650M & ProtT5-XL & Ankh-Large & ESMC-6B \\\\")
    lines.append("\\midrule")
    for st, rid, aa, r1, r2, r3, r4, r5 in s_rows:
        lines.append(f"{rid} & {aa} & {st} & {r1} & {r2} & {r3} & {r4} & {r5} \\\\")
    lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # Table S7: 10,000-Resample Paired Bootstrap & Holm-Bonferroni Adjusted P-values + 3-Seed Stability
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering\\scriptsize")
    lines.append("\\caption{Control \\#2A paired structure-level bootstrap differences ($n=10,000$ resamples; censored raw floor $1/10,001 < 10^{-4}$ and Holm--Bonferroni adjusted $p_{\\mathrm{Holm}}$ across 10 comparisons, censored floor $<0.0010$) and Control \\#2B three-seed training stability (seeds 42, 101, 202).}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("Paired Comparison & $\\Delta$ROC-AUC [95\\% CI] & $p_{\\mathrm{Holm}}$ ($p_{\\mathrm{raw}}$) & $\\Delta$PR-AUC [95\\% CI] & $\\Delta$LF-TM AUC [95\\% CI] ($p_{\\mathrm{Holm}}$) \\\\")
    lines.append("\\midrule")
    pt_lbls = [
        ("FT_Ankh_Large_vs_3D_Struct_Env_RF", "Ankh-Large vs 3D Struct Env RF"),
        ("FT_ProtT5_XL_vs_3D_Struct_Env_RF", "ProtT5-XL vs 3D Struct Env RF"),
        ("FT_ESM2_150M_Top2_vs_3D_Struct_Env_RF", "ESM-2 150M (Top-2) vs 3D Struct Env RF"),
        ("FT_ESMC_6B_12ep_vs_3D_Struct_Env_RF", "ESMC-6B (Top-2, 12ep) vs 3D Struct Env RF"),
        ("FT_Ankh_Large_vs_3D_Struct_RF", "Ankh-Large vs 3D Struct RF"),
        ("3D_Struct_Env_RF_vs_3D_Struct_RF", "3D Struct Env RF vs 3D Struct RF"),
        ("FT_Ankh_Large_vs_FT_ESMC_6B_12ep", "Ankh-Large vs ESMC-6B (Top-2, 12ep)"),
        ("FT_Ankh_Large_vs_FT_ESM2_150M_Top2", "Ankh-Large vs ESM-2 150M (Top-2, 12ep)"),
        ("FT_Ankh_Large_vs_Probe_MLP_Ankh_Large", "FT Ankh-Large vs Probe MLP Ankh-Large"),
        ("FT_Ankh_Large_vs_ZS_Contrast_ProtT5_XL", "FT Ankh-Large vs ZS Contrast ProtT5-XL"),
    ]
    for k, lbl in pt_lbls:
        d = b10["paired_tests"][k]
        a, pr, lf = d["delta_roc_auc"], d["delta_pr_auc"], d["delta_lftm_auc"]
        pr_str = "$<10^{-4}$" if a["p_raw"] < 1.1e-4 else f"{a['p_raw']:.4f}"
        ph_a = "$<0.0010$" if a["p_holm"] <= 0.0010 + 1e-9 else f"{a['p_holm']:.4f}"
        ph_lf = "$<0.0010$" if lf["p_holm"] <= 0.0010 + 1e-9 else f"{lf['p_holm']:.4f}"
        lines.append(f"{lbl} & {a['mean']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}] & {ph_a} ({pr_str}) & {pr['mean']:+.4f} [{pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}] & {lf['mean']:+.4f} [{lf['ci95'][0]:+.4f}, {lf['ci95'][1]:+.4f}] ({ph_lf}) \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{5}{l}{\\textbf{Three-Seed Stability (Mean $\\pm$ SD across seeds 42, 101, 202)}} \\\\")
    for lbl, ms in [("ESM-2 150M", c2b_esm["mean_std"]), ("Ankh-Large", c2b_ankh["mean_std"])]:
        lines.append(f"{lbl} & GPCR AUC: ${ms['gpcr_auc']['mean']:.4f}\\pm{ms['gpcr_auc']['std']:.4f}$ & -- & GPCR PR: ${ms['gpcr_pr']['mean']:.4f}\\pm{ms['gpcr_pr']['std']:.4f}$ & CB1 $\\rho_{{\\mathrm{{ps}}}}$: ${ms['fee7_rho_ps']['mean']:.4f}\\pm{ms['fee7_rho_ps']['std']:.4f}$ \\\\")
    lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # Table S8: Rigorous TM-Matched Permutation + Head FWER Attention Statistics
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering\\scriptsize")
    lines.append("\\caption{Exploratory long-range ($|i-j|\\ge 8$) hotspot--hotspot attention analysis using $1,000$ TM-matched non-hotspot residue subset permutations ($N_{\\mathrm{res}}=22$ on CB1 \\texttt{7FEE}, $N_{\\mathrm{res}}=17$ on SERT \\texttt{7LIA}; censored permutation floor $1/1,001 < 0.001$) and family-wise error rate (FWER) max-statistic correction across all attention heads in the top six encoder layers.}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{llccccc}")
    lines.append("\\toprule")
    lines.append("Model & Target & Mean Fold vs TM-Matched ($p_{\\mathrm{matched}}$) & Max Fold vs TM-Matched ($p_{\\mathrm{matched}}$) & Peak Head & Peak Fold vs BG & $p_{\\mathrm{FWER}}$ \\\\")
    lines.append("\\midrule")
    attn_src = [
        ("ESM-2 150M", rev1["attention_matched_150m"]),
        ("ESM-2 650M", rev_sol["esm2_650m"]["attention_matched"]),
        ("ProtT5-XL", rev_sol["prott5_xl"]["attention_matched"]),
        ("Ankh-Large", rev_ankh["ankh_large"]["attention_matched"]),
    ]
    for mlbl, ad in attn_src:
        for tlbl, tk in [("CB1 7FEE", "CB1_7FEE_CHAMP"), ("SERT 7LIA", "SERT_7LIA_CHOL")]:
            at = ad[tk]
            pm_mean = "$p<0.001$" if at["p_matched_mean"] <= 0.001 + 1e-6 else f"$p={at['p_matched_mean']:.3f}$"
            pm_max = "$p<0.001$" if at["p_matched_max"] <= 0.001 + 1e-6 else f"$p={at['p_matched_max']:.3f}$"
            pfw = "$<0.001$" if at["p_fwer_best_head"] <= 0.001 + 1e-6 else f"{at['p_fwer_best_head']:.3f}"
            lines.append(f"{mlbl} & {tlbl} & {at['fold_vs_tm_matched']:.3f} ({pm_mean}) & {at['max_fold_vs_tm_matched']:.3f} ({pm_max}) & {at['best_head']} & {at['best_head_fold_vs_global']:.3f}$\\times$ & {pfw} \\\\")
    lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # Table S9: Structure-level <= 5.0 A site recovery benchmark (CholBindNet Fig. 8 style)
    f5_path = f"{OUT}/rev_fig5_structure_recovery.json"
    if os.path.exists(f5_path):
        f5 = json.load(open(f5_path))
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering\\scriptsize")
        lines.append("\\caption{Structure-level site recovery rates ($\\le 5.0\\,\\text{\\AA}$ heavy-atom distance to native CHAMP hotspots on 55 Class~A GPCRs and to native crystal \\texttt{CLR} on 19 strictly non-GPCR PDBs; 95\\% Wilson binomial CIs), evaluated alongside analytic random residue null expectations, exact McNemar paired tests (GPCR-55 exact match: FT ProtT5-XL $52/55$ vs.\\ \\texttt{3D\\_Struct\\_Env\\_RF} $42/55$, $p=0.00635$), and zero-shot apo 3D \\texttt{fpocket} cavity predictions. Note that CHASER models on GPCR-55 are 5-fold Superfamily-Out cross-validated, whereas \\texttt{fpocket} receives no GPCR retraining.}")
        lines.append("\\resizebox{\\textwidth}{!}{%")
        lines.append("\\begin{tabular}{llcccc}")
        lines.append("\\toprule")
        lines.append("Benchmark & Method & Top-1 $\\le 5.0\\,\\text{\\AA}$ [95\\% CI] & Top-1 Exact & Top-3 $\\le 5.0\\,\\text{\\AA}$ & Top-5 $\\le 5.0\\,\\text{\\AA}$ \\\\")
        lines.append("\\midrule")
        r2_path = f"{OUT}/rev_revision2_stats.json"
        if os.path.exists(r2_path):
            r2s = json.load(open(r2_path))
            gpn = r2s["gpcr55_random_null"]
            lines.append(f"55 Class A GPCRs (Null) & Random whole-protein residue & {gpn['random_whole_protein']['top1_5A_pct']:.1f}\\% (expected) & {gpn['random_whole_protein']['top1_exact_pct']:.1f}\\% & {gpn['random_whole_protein']['top3_5A_pct']:.1f}\\% & {gpn['random_whole_protein']['top5_5A_pct']:.1f}\\% \\\\")
            lines.append(f"55 Class A GPCRs (Null) & Random LF-TM residue & {gpn['random_lftm_residue']['top1_5A_pct']:.1f}\\% (expected) & {gpn['random_lftm_residue']['top1_exact_pct']:.1f}\\% & {gpn['random_lftm_residue']['top3_5A_pct']:.1f}\\% & {gpn['random_lftm_residue']['top5_5A_pct']:.1f}\\% \\\\")
        a_ord = [
            ("CRAC / CARC", "CRAC_CARC"), ("KD\\_TM19", "KD_TM19"), ("fpocket (3D apo cavity)", "fpocket_3D"),
            ("ZS ProtT5-XL", "ZS_ProtT5_XL"), ("3D Struct Env RF", "3D_Struct_Env_RF"),
            ("CHASER FT ESM-2 8M", "FT_ESM2_8M"), ("CHASER FT ESM-2 150M", "FT_ESM2_150M_Top2"),
            ("CHASER FT ESM-2 650M", "FT_ESM2_650M"), ("CHASER FT ESMC-6B", "FT_ESMC_6B_12ep"),
            ("CHASER FT ProtT5-XL", "FT_ProtT5_XL"), ("CHASER FT Ankh-Large", "FT_Ankh_Large"),
        ]
        for lbl, key in a_ord:
            d = f5["atlas_55_superfamily_out"]["methods"][key]
            t1, t3, t5 = d["top1_5A"], d["top3_5A"], d["top5_5A"]
            ex_s = f"{d['top1_exact']['rate_pct']:.1f}\\% ({d['top1_exact']['hits']}/55)" if "top1_exact" in d else "--"
            lines.append(f"55 Class A GPCRs (SF-Out) & {lbl} & {t1['rate_pct']:.1f}\\% ({t1['hits']}/55) [{t1['ci95_pct'][0]:.1f}, {t1['ci95_pct'][1]:.1f}] & {ex_s} & {t3['rate_pct']:.1f}\\% & {t5['rate_pct']:.1f}\\% \\\\")
        lines.append("\\midrule")
        if os.path.exists(r2_path):
            ngn = r2s["ng19_random_null"]
            lines.append(f"19 Non-GPCR PDBs (Null) & Random protein sequence residue & {ngn['top1_5A_pct']:.1f}\\% (expected) & {ngn['top1_exact_pct']:.1f}\\% & {ngn['top3_5A_pct']:.1f}\\% & {ngn['top5_5A_pct']:.1f}\\% \\\\")
        n_ord = [
            ("CRAC / CARC", "CRAC_CARC"), ("KD\\_TM19", "KD_TM19"), ("fpocket (3D apo cavity)", "fpocket_3D"),
            ("CHASER ESM-2 8M (OOD)", "CHASER_ESM2_8M"), ("CHASER ESM-2 150M MLP (OOD)", "CHASER_ESM2_150M_MLP"),
            ("CHASER ESM-2 150M FT (OOD)", "CHASER_ESM2_150M_FT"), ("CHASER ESM-2 650M (OOD)", "CHASER_ESM2_650M"),
            ("CHASER ProtT5-XL (OOD)", "CHASER_ProtT5_XL"), ("CHASER Ankh-Large (OOD)", "CHASER_Ankh_Large"),
            ("CHASER ESMC-6B (OOD)", "CHASER_ESMC_6B"),
        ]
        for lbl, key in n_ord:
            d = f5["ng19_external_gpcr_ood"]["methods"][key]
            t1, t3, t5 = d["top1_5A"], d["top3_5A"], d["top5_5A"]
            lines.append(f"19 Non-GPCR PDBs (GPCR-OOD) & {lbl} & {t1['rate_pct']:.1f}\\% ({t1['hits']}/19) [{t1['ci95_pct'][0]:.1f}, {t1['ci95_pct'][1]:.1f}] & {t1['rate_pct']:.1f}\\% & {t3['rate_pct']:.1f}\\% & {t5['rate_pct']:.1f}\\% \\\\")
        lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    # Table S10: Direct Head-to-Head Evaluation of CholBindNet (Chol-GNN, Chol-GCN, Chol-GAT)
    cbn_path = f"{OUT}/rev_cholbindnet_head2head.json"
    if os.path.exists(cbn_path):
        cbn = json.load(open(cbn_path))
        r2s = json.load(open(f"{OUT}/rev_revision2_stats.json"))
        pub = cbn["published_cholbindnet_fig8_csvs"]
        nat_c = cbn["direct_native_clr_evaluation"]["ng19_closest_clr_per_protein"]
        nat_a = cbn["direct_native_clr_evaluation"]["ng19_all_crystal_clr_sites"]
        bl_ng = cbn["direct_blind_fpocket_rerank"]["ng19_blind_fpocket_rerank"]
        bl_gp = cbn["direct_blind_fpocket_rerank"]["atlas55_blind_fpocket_rerank"]
        w_ng = r2s["ng19_blind_cholbindnet_wilson_cis"]
        w_gp = r2s["gpcr55_blind_cholbindnet_wilson_cis"]
        w_nat = r2s["ng19_native_clr_wilson_cis"]
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering\\scriptsize")
        lines.append("\\caption{Direct evaluation of \\textbf{CholBindNet} (750 official weights across 5 experiments $\\times$ 50 bins; verified to $\\max|\\Delta|\\le 10^{-6}$ on \\texttt{6AWO}, \\texttt{7RM5}, \\texttt{7SK3}) across published Figure~8 comparators, intended crystal-CLR $5.0\\,\\text{\\AA}$ pocket classification on NG-19 ($18/19$ absent from CholBindNet \\texttt{TestEvaluationFiles}), and out-of-design blind \\texttt{fpocket} cavity reranking (reporting threshold-free Pocket AUROC first, 95\\% Wilson CIs, and default $\\ge 0.5$ rates).}")
        lines.append("\\resizebox{\\textwidth}{!}{%")
        lines.append("\\begin{tabular}{llcccc}")
        lines.append("\\toprule")
        lines.append("Regime / Dataset & Model / Pipeline & Positivity / Top-1 [95\\% CI] & Top-3 / Top-5 or Mean Score & Pocket AUROC & Decoy $\\ge 0.5$ / Note \\\\")
        lines.append("\\midrule")
        for lbl, key in [("Chol-GNN", "Chol_GNN"), ("Chol-3DCNN", "Chol_3DCNN"), ("Chol-GCN", "Chol_GCN"), ("Chol-GAT", "Chol_GAT")]:
            p = pub[key]
            lines.append(f"CBN Fig.~8 ($n=57$, reported) & {lbl} & {p['thr05_mean_pct']:.1f}\\% $\\pm$ {p['thr05_sd_pct']:.1f}\\% & Spy: {p['spy_pos_mean_pct']:.1f}\\% & -- & Intended $5\\,\\text{{\\AA}}$ Xtal CLR \\\\")
        lines.append(f"CBN Fig.~8 ($n=55$, reported) & AlphaFold~3 (min / ctr) & {pub['AlphaFold3']['best_min_dist_le5A_pct']:.1f}\\% / {pub['AlphaFold3']['best_center_dist_le5A_pct']:.1f}\\% & -- & -- & Ligand-free co-folding \\\\")
        lines.append(f"CBN Fig.~8 ($n=50$, reported) & P2Rank-FT / P2Rank reg. & {pub['P2Rank']['finetuned_any_pocket_mean_pct']:.1f}\\% any / {pub['P2Rank']['regular_any_pocket_le5A_pct']:.1f}\\% any & Top-3 FT: {pub['P2Rank']['finetuned_top3_mean_pct']:.1f}\\% (reg. {pub['P2Rank']['regular_top3_le5A_pct']:.1f}\\%) & -- & 3D cavity finder \\\\")
        lines.append(f"CBN Fig.~8 ($n=5,23,57$, rep.) & LABind / Chai-1 / DiffDock & {pub['LABind']['paper_reported_singlechain_n5_pct']:.1f}\\% / {pub['Chai_1']['within_5A_pct']:.1f}\\% ($13.0$\\% $\\le 10\\,\\text{{\\AA}}$) / {pub['DiffDock']['paper_reported_n57_pct']:.1f}\\% & -- & -- & General docking/ligand \\\\")
        lines.append("\\midrule")
        for arch in ["GNN", "GCN", "GAT"]:
            nc, na, wn = nat_c[arch], nat_a[arch], w_nat[arch]["closest_19_ge05"]
            ci = wn["ci95_pct"]
            lines.append(f"NG-19 known CLR ($n=19$ / $18$ novel) & Chol-{arch} (direct) & {nc['thr05_exp_mean_pct']:.1f}\\% (ens: {wn['hits']}/19 [{ci[0]:.1f}, {ci[1]:.1f}]; {nc['strict_nonoverlap']['thr05_exp_mean_pct']:.1f}\\% novel) & Mean {nc['mean_score']:.3f} ($n=134$ all: {na['thr05_exp_mean_pct']:.1f}\\%) & -- & Intended $5\\,\\text{{\\AA}}$ Xtal CLR \\\\")
        lines.append("\\midrule")
        fd = w_ng["fpocket_default"]
        lines.append(f"NG-19 blind ($1,801$ pockets) & apo \\texttt{{fpocket\\_atm}} default & {fd['top1_5A']['rate_pct']:.1f}\\% (3/19) [{fd['top1_5A']['ci95_pct'][0]:.1f}, {fd['top1_5A']['ci95_pct'][1]:.1f}] & {fd['top3_5A']['rate_pct']:.1f}\\% / {fd['top5_5A']['rate_pct']:.1f}\\% & -- & Cavity geometry only \\\\")
        for arch in ["GNN", "GCN", "GAT"]:
            m, wm = bl_ng["methods"][f"fpocket_plus_Chol_{arch}"], w_ng[f"fpocket_plus_Chol_{arch}"]
            ci = wm["top1_5A"]["ci95_pct"]
            lines.append(f"NG-19 out-of-design ($1,801$ pock.) & \\texttt{{fpocket}} + Chol-{arch} & {m['top1_5A']['rate_pct']:.1f}\\% ({m['top1_5A']['hits']}/19) [{ci[0]:.1f}, {ci[1]:.1f}] & {wm['top3_5A']['rate_pct']:.1f}\\% [{wm['top3_5A']['ci95_pct'][0]:.1f}, {wm['top3_5A']['ci95_pct'][1]:.1f}] / {wm['top5_5A']['rate_pct']:.1f}\\% & {m['pocket_auroc']:.4f} & {m['decoy_pocket_fp_ge05_pct']:.1f}\\% (hit {m['hit_pocket_ge05_pct']:.1f}\\%) \\\\")
        fgp = w_gp["fpocket_default"]
        lines.append(f"GPCR-55 blind ($1,124$ shells) & apo \\texttt{{fpocket\\_atm}} default & {fgp['top1_5A']['rate_pct']:.1f}\\% (49/55) [{fgp['top1_5A']['ci95_pct'][0]:.1f}, {fgp['top1_5A']['ci95_pct'][1]:.1f}] & 100.0\\% / 100.0\\% & -- & Lining shells (vs 40.0\\% vert.) \\\\")
        for arch in ["GNN", "GCN", "GAT"]:
            m, wm = bl_gp["methods"][f"fpocket_plus_Chol_{arch}"], w_gp[f"fpocket_plus_Chol_{arch}"]
            ci = wm["top1_5A"]["ci95_pct"]
            lines.append(f"GPCR-55 out-of-design ($1,124$ sh.) & \\texttt{{fpocket\\_atm}} + Chol-{arch} & {m['top1_5A']['rate_pct']:.1f}\\% ({m['top1_5A']['hits']}/55) [{ci[0]:.1f}, {ci[1]:.1f}] & {wm['top3_5A']['rate_pct']:.1f}\\% / {wm['top5_5A']['rate_pct']:.1f}\\% & {m['pocket_auroc']:.4f} & {m['decoy_pocket_fp_ge05_pct']:.1f}\\% (hit {m['hit_pocket_ge05_pct']:.1f}\\%) \\\\")
        lines.append("\\bottomrule\\end{tabular}}\n\\end{table}\n")

    with open(f"{MS_DIR}/si_tables_generated.tex", "w") as f:
        f.write("\n".join(lines))
    print("Wrote revised si_tables_generated.tex with", len(lines), "lines.")


if __name__ == "__main__":
    main()
