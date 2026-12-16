"""Offload Ankh-Large revision suite onto gluon (32 CPU threads) in parallel with solaris:
1. ZS_Emb_SterolContrast OOF + Frozen Probe MLP OOF + 3-probe Permutation Controls (LogReg, RF, MLP).
2. TM-matched 1,000-resample node-permutation + FWER max-head attention analysis on CB1 7FEE & SERT 7LIA.
3. Fixed Control #3B (complex-grouped cg_fold, 19 strictly non-GPCR + 4 non-Class-A GPCRs,
   SERT with/without dDAT Q7K4Y6).
"""

import os
import sys
import json
import gc
import time
import torch
import numpy as np
from transformers import AutoTokenizer, T5EncoderModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

# Reuse exact functions from rev_solaris_suite when placed in same src/ directory
from rev_solaris_suite import (
    OUT_DIR, NON_CLASS_A_GPCRS, tm_mask_from_seq, zeroshot_contrast,
    fit_predict_probe, matched_node_attention_test, extract_features,
    train_top_blocks, deduplicate_gpcr_uniprot,
)
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    torch.set_num_threads(32)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    atlas_wt_raw = json.load(open(os.path.join(OUT_DIR, "atlas_uniprot_full.json")))
    gpcr_wt = deduplicate_gpcr_uniprot(atlas_wt_raw)
    nongpcr = json.load(open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))

    y_all = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in atlas])
    y_list = [np.array(r["labels"], dtype=np.int32) for r in atlas]
    folds = np.array([r["super_fold"] for r in atlas])
    y_7 = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    y_s = np.array(sert["labels_7lia"], dtype=np.int32)
    y_swt = np.array(sert["labels_wt"], dtype=np.int32)
    chol1 = set(sert["sites"]["CHOL1_7LIA"]["7LIA_CLR_925"])
    chol3 = set(sert["sites"]["CHOL3_5I6X"]["5I6X_CLR_702"])
    y_c1 = np.array([1 if int(r) in chol1 else 0 for r in sert["resids_7lia"]], dtype=np.int32)
    y_c3 = np.array([1 if int(r) in chol3 else 0 for r in sert["resids_7lia"]], dtype=np.int32)

    t0 = time.time()
    mname = "ElnaggarLab/ankh-large"
    tok = AutoTokenizer.from_pretrained(mname)
    mod = T5EncoderModel.from_pretrained(mname).float().eval()
    print(f"Loaded Ankh-Large on gluon in {time.time()-t0:.1f}s")

    seqs = {r["uniprot_id"]: r["sequence"] for r in gpcr_wt + nongpcr}
    seqs["SERT_WT"] = sert["uniprot_seq"]; seqs["SERT_7LIA"] = sert["seq_7lia"]; seqs["CB1_7FEE"] = champ_7fee["sequence"]
    for r in atlas:
        seqs[r["pdb_id"]] = r["sequence"]

    embs, cached_h, attn_mats = extract_features("ankh", mod, tok, seqs, 46, attn_keys=("CB1_7FEE", "SERT_7LIA"))
    print(f"Extracted all sequences in {time.time()-t0:.1f}s")

    zs_sc_oof = np.concatenate([zeroshot_contrast(r["sequence"], embs[r["pdb_id"]]) for r in atlas])
    X_list = [embs[r["pdb_id"]] for r in atlas]
    oof_mlp = [None] * len(atlas)
    for f in range(5):
        tr = [i for i in range(len(atlas)) if folds[i] != f]; te = [i for i in range(len(atlas)) if folds[i] == f]
        pr = fit_predict_probe("MLP", np.vstack([X_list[i] for i in tr]), np.concatenate([y_list[i] for i in tr]), np.vstack([X_list[i] for i in te]), seed=42)
        p = 0
        for i in te:
            L = len(y_list[i]); oof_mlp[i] = pr[p:p + L]; p += L
    probe_mlp_oof = np.concatenate(oof_mlp)

    rng = np.random.default_rng(123)
    perm = {}
    for kind in ("LogReg", "RandomForest", "MLP"):
        oof_p = [None] * len(atlas)
        for f in range(5):
            tr = [i for i in range(len(atlas)) if folds[i] != f]; te = [i for i in range(len(atlas)) if folds[i] == f]
            pr = fit_predict_probe(kind, np.vstack([X_list[i] for i in tr]), np.concatenate([rng.permutation(y_list[i]) for i in tr]), np.vstack([X_list[i] for i in te]), seed=42 + f)
            p = 0
            for i in te:
                L = len(y_list[i]); oof_p[i] = pr[p:p + L]; p += L
        pc = np.concatenate(oof_p)
        perm[kind] = {"roc_auc": round(float(roc_auc_score(y_all, pc)), 4), "pr_auc": round(float(average_precision_score(y_all, pc)), 4)}
    print("Perm controls:", perm)

    attn_out = {}
    for aname, akey, seq, hsm in [("CB1_7FEE_CHAMP", "CB1_7FEE", champ_7fee["sequence"], y_7.astype(bool)), ("SERT_7LIA_CHOL", "SERT_7LIA", sert["seq_7lia"], y_s.astype(bool))]:
        attn_out[aname] = matched_node_attention_test(attn_mats[akey], hsm, tm_mask_from_seq(seq), base_layer_idx=42, n_boot=1000)
    print("Matched attention:", attn_out)

    # Fixed Control #3B
    y_ng = np.concatenate([r["labels"] for r in nongpcr])
    strict_m = np.concatenate([np.full(r["n_res"], r["uniprot_id"] not in NON_CLASS_A_GPCRS, dtype=bool) for r in nongpcr])
    zs_ng = np.concatenate([zeroshot_contrast(r["sequence"], embs[r["uniprot_id"]]) for r in nongpcr])

    tr_g = [r for r in gpcr_wt if r["super_fold"] != 3]
    va_g = [r for r in gpcr_wt if r["super_fold"] == 3]
    ng_keys = {r["uniprot_id"]: r["n_res"] for r in nongpcr}
    ng_keys["SERT_7LIA"] = len(sert["seq_7lia"]); ng_keys["SERT_WT"] = len(sert["uniprot_seq"])
    _, gpcr_only_ex = train_top_blocks("ankh", mod, cached_h, 46, tr_g, va_g, [], ng_keys, epochs=12, seed=42, mask_key="mapped_mask")
    gpcr_only_ng = np.concatenate([gpcr_only_ex[r["uniprot_id"]] for r in nongpcr])

    oof_ng_only, oof_comb_ng = [None] * len(nongpcr), [None] * len(nongpcr)
    sert_comb_folds, sert_wt_folds, sert_noddat_folds = [], [], []
    for f in range(5):
        vf = (f + 1) % 5
        tr_ng = [r for r in nongpcr if r["cg_fold"] not in (f, vf)]
        va_ng = [r for r in nongpcr if r["cg_fold"] == vf]
        te_idx = [i for i, r in enumerate(nongpcr) if r["cg_fold"] == f]
        te_ng = [nongpcr[i] for i in te_idx]

        tp_ng, _ = train_top_blocks("ankh", mod, cached_h, 46, tr_ng, va_ng, te_ng, {}, epochs=12, seed=42 + f)
        for i, p in zip(te_idx, tp_ng): oof_ng_only[i] = p

        tp_c, ex_c = train_top_blocks("ankh", mod, cached_h, 46, tr_g + tr_ng, va_g + va_ng, te_ng, {"SERT_7LIA": len(sert["seq_7lia"]), "SERT_WT": len(sert["uniprot_seq"])}, epochs=12, seed=100 + f, mask_key="mapped_mask")
        for i, p in zip(te_idx, tp_c): oof_comb_ng[i] = p
        sert_comb_folds.append(ex_c["SERT_7LIA"]); sert_wt_folds.append(ex_c["SERT_WT"])

        tr_nd = [r for r in tr_ng if r["uniprot_id"] != "Q7K4Y6"]; va_nd = [r for r in va_ng if r["uniprot_id"] != "Q7K4Y6"]
        _, ex_nd = train_top_blocks("ankh", mod, cached_h, 46, tr_g + tr_nd, va_g + va_nd, [], {"SERT_7LIA": len(sert["seq_7lia"])}, epochs=12, seed=100 + f, mask_key="mapped_mask")
        sert_noddat_folds.append(ex_nd["SERT_7LIA"])

    oof_ng_cat, oof_comb_cat = np.concatenate(oof_ng_only), np.concatenate(oof_comb_ng)
    s_gpcr = gpcr_only_ex["SERT_7LIA"]
    s_comb, s_wt_comb, s_noddat = np.mean(sert_comb_folds, axis=0), np.mean(sert_wt_folds, axis=0), np.mean(sert_noddat_folds, axis=0)

    c3b = {
        "n_nongpcr_all": len(nongpcr),
        "n_nongpcr_strict": int(sum(1 for r in nongpcr if r["uniprot_id"] not in NON_CLASS_A_GPCRS)),
        "nongpcr_23": {
            "zeroshot_auc": round(float(roc_auc_score(y_ng, zs_ng)), 4),
            "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng, gpcr_only_ng)), 4),
            "nongpcr_cv_auc": round(float(roc_auc_score(y_ng, oof_ng_cat)), 4),
            "combined_cv_auc": round(float(roc_auc_score(y_ng, oof_comb_cat)), 4),
            "combined_cv_pr": round(float(average_precision_score(y_ng, oof_comb_cat)), 4),
        },
        "nongpcr_19_strict": {
            "zeroshot_auc": round(float(roc_auc_score(y_ng[strict_m], zs_ng[strict_m])), 4),
            "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng[strict_m], gpcr_only_ng[strict_m])), 4),
            "nongpcr_cv_auc": round(float(roc_auc_score(y_ng[strict_m], oof_ng_cat[strict_m])), 4),
            "combined_cv_auc": round(float(roc_auc_score(y_ng[strict_m], oof_comb_cat[strict_m])), 4),
            "combined_cv_pr": round(float(average_precision_score(y_ng[strict_m], oof_comb_cat[strict_m])), 4),
        },
        "sert_7lia_ood": {
            "gpcr_only_auc": round(float(roc_auc_score(y_s, s_gpcr)), 4),
            "gpcr_only_pr": round(float(average_precision_score(y_s, s_gpcr)), 4),
            "gpcr_only_chol1": round(float(roc_auc_score(y_c1, s_gpcr)), 4),
            "gpcr_only_chol3": round(float(roc_auc_score(y_c3, s_gpcr)), 4),
            "combined_multifold_auc": round(float(roc_auc_score(y_s, s_comb)), 4),
            "combined_multifold_pr": round(float(average_precision_score(y_s, s_comb)), 4),
            "combined_chol1_auc": round(float(roc_auc_score(y_c1, s_comb)), 4),
            "combined_chol3_auc": round(float(roc_auc_score(y_c3, s_comb)), 4),
            "combined_noddat_auc": round(float(roc_auc_score(y_s, s_noddat)), 4),
            "combined_noddat_chol1": round(float(roc_auc_score(y_c1, s_noddat)), 4),
            "combined_noddat_chol3": round(float(roc_auc_score(y_c3, s_noddat)), 4),
            "sert_wt_full_auc": round(float(roc_auc_score(y_swt, s_wt_comb)), 4),
        },
    }
    res = {"ankh_large": {"perm_controls": perm, "attention_matched": attn_out, "control3b": c3b}}
    with open(os.path.join(OUT_DIR, "rev_gluon_ankh.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.savez_compressed(os.path.join(OUT_DIR, "rev_gluon_ankh_oof.npz"), ankh_large=probe_mlp_oof, ankh_large_zs_sc=zs_sc_oof)
    print(f"Done Ankh-Large on gluon in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
