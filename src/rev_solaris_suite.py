"""Revision Suite on solaris:
1. All 3 Frozen Probe Permutation Controls (LogReg, RF, MLP) + saved MLP OOF for ESM-2 650M, ProtT5-XL, Ankh-Large.
2. TM-matched 1,000-resample node-permutation + FWER max-head attention analysis on CB1 7FEE & SERT 7LIA.
3. Fixed Control #3 across ESM-2 8M, 150M, 650M, ProtT5-XL, Ankh-Large:
   - NON_CLASS_A_GPCRS = {P56726, Q9ULV1, P34998, Q9UBS5} -> 19 strictly non-GPCR TM proteins + 4 non-Class-A GPCR controls
   - Complex-grouped 5-fold CV (cg_fold, co-complex chains in 6PEQ/6UCB and 35YU stay in same fold)
   - SERT OOD with and without Q7K4Y6 (dDAT homolog, 50.6% ID to SERT) in combined training.
"""

import copy
import gc
import json
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmForMaskedLM, EsmModel, T5EncoderModel, T5Tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
STEROL_SET = set("LIVFWY")
POLAR_CHG_SET = set("DENQKRST")
NON_CLASS_A_GPCRS = {"P56726", "Q9ULV1", "P34998", "Q9UBS5"}  # Smoothened, Frizzled-4, CRHR1, GABA-B R1


def tm_mask_from_seq(seq):
    kd = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    n = len(seq)
    return np.array([kd[max(0, i - 9):min(n, i + 10)].mean() for i in range(n)], dtype=np.float32) > 0.0


def zeroshot_contrast(seq, emb):
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    sm = np.array([c in STEROL_SET for c in seq])
    pm = np.array([c in POLAR_CHG_SET for c in seq])
    mu_s = emb_n[sm].mean(axis=0); mu_s /= np.clip(np.linalg.norm(mu_s), 1e-8, None)
    mu_p = emb_n[pm].mean(axis=0); mu_p /= np.clip(np.linalg.norm(mu_p), 1e-8, None)
    return ((emb_n @ mu_s) - (emb_n @ mu_p)).astype(np.float32)


def train_mlp_probe(X_tr, y_tr, X_te, seed=42, epochs=35, lr=1e-3):
    torch.manual_seed(seed)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr).astype(np.float32)
    X_te_s = sc.transform(X_te).astype(np.float32)
    pos = max(float(y_tr.sum()), 1.0); neg = max(float(len(y_tr) - pos), 1.0)
    pw = torch.tensor([neg / pos], dtype=torch.float32)
    model = nn.Sequential(nn.Linear(X_tr_s.shape[1], 128), nn.GELU(), nn.Dropout(0.35), nn.Linear(128, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=512, shuffle=True
    )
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
        clf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", random_state=seed, n_jobs=12)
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


class TopT5Finetuner(nn.Module):
    def __init__(self, t5_model, start_block):
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in t5_model.encoder.block[start_block:]])
        self.final_ln = copy.deepcopy(t5_model.encoder.final_layer_norm)
        self.rel_attn_bias = copy.deepcopy(t5_model.encoder.block[0].layer[0].SelfAttention)
        for p in self.rel_attn_bias.parameters():
            p.requires_grad = False
        self.get_ext = t5_model.get_extended_attention_mask
        self.head = TokenHead(t5_model.config.d_model, dropout=0.35)
    def forward(self, h, attn_mask):
        B, T = attn_mask.shape
        ext_mask = self.get_ext(attn_mask, (B, T))
        pb = self.rel_attn_bias.compute_bias(T, T, device=h.device) + ext_mask
        for blk in self.blocks:
            h = blk(h, attention_mask=ext_mask, position_bias=pb)[0]
        return self.head(self.final_ln(h))


class TopEsmFinetuner(nn.Module):
    def __init__(self, esm_model, start_layer):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(l) for l in esm_model.encoder.layer[start_layer:]])
        self.ln_after = copy.deepcopy(esm_model.encoder.emb_layer_norm_after)
        self.head = TokenHead(esm_model.config.hidden_size, dropout=0.35)
    def forward(self, h, attn_mask):
        ext = attn_mask[:, None, None, :].to(dtype=torch.float32)
        ext_mask = (1.0 - ext) * torch.finfo(torch.float32).min
        for lyr in self.layers:
            out = lyr(h, attention_mask=ext_mask)
            h = out[0] if isinstance(out, tuple) else out
        if self.ln_after is not None:
            h = self.ln_after(h)
        return self.head(h)


def matched_node_attention_test(attn_sym, hs_mask, tm_mask, base_layer_idx, n_boot=1000, seed=42):
    L = len(hs_mask)
    idx = np.arange(L)
    tri = np.triu(np.abs(idx[:, None] - idx[None, :]) >= 8, k=8)
    tm_pos = np.where(hs_mask & tm_mask)[0]; ntm_pos = np.where(hs_mask & (~tm_mask))[0]
    tm_pool = np.where((~hs_mask) & tm_mask)[0]; ntm_pool = np.where((~hs_mask) & (~tm_mask))[0]
    n_tm, n_ntm = len(tm_pos), len(ntm_pos)
    a_mean = attn_sym.mean(dim=(0, 1)).numpy(); a_max = attn_sym.amax(dim=(0, 1)).numpy()
    nL, nH = attn_sym.shape[0], attn_sym.shape[1]
    all_heads = attn_sym.numpy().reshape(nL * nH, L, L)
    non_pair = tri & (~hs_mask[:, None] & ~hs_mask[None, :])
    bg_mean = float(a_mean[non_pair].mean()); bg_max = float(a_max[non_pair].mean())
    bg_heads = all_heads[:, non_pair].mean(axis=1) + 1e-12
    hs_pair = tri & (hs_mask[:, None] & hs_mask[None, :])
    obs_mean = float(a_mean[hs_pair].mean() / (bg_mean + 1e-12))
    obs_max = float(a_max[hs_pair].mean() / (bg_max + 1e-12))
    obs_heads = all_heads[:, hs_pair].mean(axis=1) / bg_heads
    bidx = int(np.argmax(obs_heads)); bl, bh = divmod(bidx, nH)
    obs_best_head = float(obs_heads[bidx])

    rng = np.random.default_rng(seed)
    null_means, null_maxs, null_best_heads = [], [], []
    for _ in range(n_boot):
        s_tm = rng.choice(tm_pool, size=n_tm, replace=False) if n_tm > 0 else np.array([], dtype=int)
        s_ntm = rng.choice(ntm_pool, size=n_ntm, replace=False) if n_ntm > 0 else np.array([], dtype=int)
        sub = np.concatenate([s_tm, s_ntm])
        sm = np.zeros(L, dtype=bool); sm[sub] = True
        sp = tri & (sm[:, None] & sm[None, :])
        if sp.sum() == 0:
            continue
        null_means.append(float(a_mean[sp].mean() / (bg_mean + 1e-12)))
        null_maxs.append(float(a_max[sp].mean() / (bg_max + 1e-12)))
        null_best_heads.append(float(np.max(all_heads[:, sp].mean(axis=1) / bg_heads)))

    null_means, null_maxs, null_best_heads = map(np.array, (null_means, null_maxs, null_best_heads))
    return {
        "n_hs": int(hs_mask.sum()), "n_hs_tm": int(n_tm), "n_pairs_sep8": int(hs_pair.sum()),
        "fold_vs_global_bg": round(obs_mean, 3),
        "fold_vs_tm_matched": round(float(obs_mean / (null_means.mean() + 1e-12)), 3),
        "p_matched_mean": round(float((1 + np.sum(null_means >= obs_mean)) / (len(null_means) + 1)), 4),
        "max_fold_vs_tm_matched": round(float(obs_max / (null_maxs.mean() + 1e-12)), 3),
        "p_matched_max": round(float((1 + np.sum(null_maxs >= obs_max)) / (len(null_maxs) + 1)), 4),
        "best_head": f"L{base_layer_idx + bl}H{bh}",
        "best_head_fold_vs_global": round(obs_best_head, 3),
        "p_fwer_best_head": round(float((1 + np.sum(null_best_heads >= obs_best_head)) / (len(null_best_heads) + 1)), 4),
    }


def extract_features(family, mod, tok, seqs_dict, cache_layer_idx, attn_keys=()):
    mod.eval()
    embs, cached_h, attn_mats = {}, {}, {}
    with torch.no_grad():
        for k, seq in seqs_dict.items():
            L = len(seq)
            cs = re.sub(r"[UZOB]", "X", seq)
            if family == "prott5":
                enc = tok(" ".join(list(cs)), return_tensors="pt"); s_idx, e_idx = 0, L
            elif family == "ankh":
                enc = tok(cs, return_tensors="pt"); s_idx, e_idx = 0, L
            else:
                enc = tok(cs, return_tensors="pt"); s_idx, e_idx = 1, L + 1
            need_attn = k in attn_keys
            out = mod(**enc, output_hidden_states=True, output_attentions=need_attn)
            embs[k] = out.hidden_states[-1][0, s_idx:e_idx].cpu().numpy().astype(np.float32)
            cached_h[k] = out.hidden_states[cache_layer_idx][0].cpu()
            if need_attn:
                a6 = torch.stack([a[0, :, s_idx:e_idx, s_idx:e_idx] for a in out.attentions[-6:]], dim=0)
                attn_mats[k] = 0.5 * (a6 + a6.transpose(-1, -2))
    return embs, cached_h, attn_mats


def train_top_blocks(family, mod, cached_h, start_idx, train_recs, val_recs, test_recs, extra_keys, epochs=12, seed=42, batch_size=4, mask_key=None):
    torch.manual_seed(seed)
    s_off = 0 if family in ("prott5", "ankh") else 1
    if family in ("prott5", "ankh"):
        model = TopT5Finetuner(mod, start_block=start_idx)
        bb_params = list(model.blocks.parameters()) + list(model.final_ln.parameters())
    else:
        model = TopEsmFinetuner(mod, start_layer=start_idx)
        bb_params = list(model.layers.parameters()) + (list(model.ln_after.parameters()) if model.ln_after is not None else [])
    if mask_key:
        all_y = np.concatenate([np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"]) for r in train_recs])
    else:
        all_y = np.concatenate([r["labels"] for r in train_recs])
    pos_w = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    opt = torch.optim.AdamW([{"params": bb_params, "lr": 3e-5, "weight_decay": 0.02}, {"params": model.head.parameters(), "lr": 4e-4, "weight_decay": 0.02}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def collate(recs):
        B = len(recs); T = max(cached_h[r["uniprot_id"]].shape[0] for r in recs); D = cached_h[recs[0]["uniprot_id"]].shape[1]
        hp = torch.zeros((B, T, D)); am = torch.zeros((B, T), dtype=torch.long)
        ym = torch.zeros((B, T)); mm = torch.zeros((B, T), dtype=torch.bool)
        for bi, r in enumerate(recs):
            h = cached_h[r["uniprot_id"]]; t = h.shape[0]; L = len(r["sequence"])
            hp[bi, :t] = h; am[bi, :t] = 1
            ym[bi, s_off:s_off + L] = torch.tensor(r["labels"], dtype=torch.float32)
            if mask_key and mask_key in r:
                mm[bi, s_off:s_off + L] = torch.tensor(r[mask_key], dtype=torch.bool)
            else:
                mm[bi, s_off:s_off + L] = True
        return hp, am, ym, mm

    def eval_items(items, lens):
        model.eval(); out = []
        with torch.no_grad():
            for it, L in zip(items, lens):
                k = it["uniprot_id"] if isinstance(it, dict) else it
                h = cached_h[k].unsqueeze(0); am = torch.ones((1, h.shape[1]), dtype=torch.long)
                out.append(torch.sigmoid(model(h, am)[0, s_off:s_off + L]).numpy())
        return out

    best_ap, best_st = -1.0, None
    rng = np.random.default_rng(seed)
    val_lens = [len(r["sequence"]) for r in val_recs]
    for _ in range(epochs):
        model.train()
        nl = [(len(r["sequence"]) + int(rng.integers(-30, 31)), i) for i, r in enumerate(train_recs)]
        nl.sort()
        batches = [[train_recs[i] for _, i in nl[s:s + batch_size]] for s in range(0, len(nl), batch_size)]
        for bi_ord in rng.permutation(len(batches)):
            hp, am, ym, mm = collate(batches[bi_ord])
            opt.zero_grad()
            logits = model(hp, am); l = loss_fn(logits[mm], ym[mm])
            w = torch.where(ym[mm] > 0.5, pos_w, 1.0)
            (l * w).mean().backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        vp = eval_items(val_recs, val_lens)
        if mask_key:
            vp_m = np.concatenate([p[np.array(r[mask_key], dtype=bool)] if mask_key in r else p for p, r in zip(vp, val_recs)])
            vy_m = np.concatenate([np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"]) for r in val_recs])
        else:
            vp_m = np.concatenate(vp); vy_m = np.concatenate([r["labels"] for r in val_recs])
        ap = average_precision_score(vy_m, vp_m)
        if ap > best_ap:
            best_ap = ap; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    return eval_items(test_recs, [len(r["sequence"]) for r in test_recs]), {k: eval_items([k], [L])[0] for k, L in extra_keys.items()}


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
    torch.set_num_threads(12)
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

    specs = [
        ("esm2_8m", "esm", "facebook/esm2_t6_8M_UR50D", 0, None, None),
        ("esm2_150m", "esm", "facebook/esm2_t30_150M_UR50D", 28, None, None),
        ("esm2_650m", "esm", "facebook/esm2_t33_650M_UR50D", 31, 33, 27),
        ("prott5_xl", "prott5", "Rostlab/prot_t5_xl_half_uniref50-enc", 22, 24, 18),
        ("ankh_large", "ankh", "ElnaggarLab/ankh-large", 46, 48, 42),
    ]

    results = {}
    probe_mlp_oof = {}

    for tag, fam, mname, start_idx, tot_layers, attn_base in specs:
        t0 = time.time()
        print(f"\n=== SOLARIS {tag} ===")
        if fam == "prott5":
            tok = T5Tokenizer.from_pretrained(mname, local_files_only=True, do_lower_case=False)
            mod = T5EncoderModel.from_pretrained(mname, local_files_only=True).float().eval()
        elif fam == "ankh":
            tok = AutoTokenizer.from_pretrained(mname, local_files_only=True)
            mod = T5EncoderModel.from_pretrained(mname, local_files_only=True).float().eval()
        else:
            try:
                tok = AutoTokenizer.from_pretrained(mname, local_files_only=True)
                mod = EsmModel.from_pretrained(mname, local_files_only=True).eval()
            except OSError:
                tok = AutoTokenizer.from_pretrained(mname)
                mod = EsmModel.from_pretrained(mname).eval()

        # Sequence dict
        seqs = {r["uniprot_id"]: r["sequence"] for r in gpcr_wt + nongpcr}
        seqs["SERT_WT"] = sert["uniprot_seq"]; seqs["SERT_7LIA"] = sert["seq_7lia"]; seqs["CB1_7FEE"] = champ_7fee["sequence"]
        if tag in ("esm2_650m", "prott5_xl", "ankh_large"):
            for r in atlas:
                seqs[r["pdb_id"]] = r["sequence"]

        attn_keys = ("CB1_7FEE", "SERT_7LIA") if attn_base is not None else ()
        embs, cached_h, attn_mats = extract_features(fam, mod, tok, seqs, start_idx, attn_keys=attn_keys)

        model_res = {}
        # A. 3-probe perm controls + MLP OOF + ZS Contrast OOF + Attention matched test for 650M, ProtT5, Ankh
        if tag in ("esm2_650m", "prott5_xl", "ankh_large"):
            X_list = [embs[r["pdb_id"]] for r in atlas]
            probe_mlp_oof[f"{tag}_zs_sc"] = np.concatenate([zeroshot_contrast(r["sequence"], embs[r["pdb_id"]]) for r in atlas])
            # Save MLP OOF
            oof_mlp = [None] * len(atlas)
            for f in range(5):
                tr = [i for i in range(len(atlas)) if folds[i] != f]; te = [i for i in range(len(atlas)) if folds[i] == f]
                pr = fit_predict_probe("MLP", np.vstack([X_list[i] for i in tr]), np.concatenate([y_list[i] for i in tr]), np.vstack([X_list[i] for i in te]), seed=42)
                p = 0
                for i in te:
                    L = len(y_list[i]); oof_mlp[i] = pr[p:p + L]; p += L
            probe_mlp_oof[tag] = np.concatenate(oof_mlp)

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
            model_res["perm_controls"] = perm
            print(f"  Perm controls: {perm}")

            attn_out = {}
            for aname, akey, seq, hsm in [("CB1_7FEE_CHAMP", "CB1_7FEE", champ_7fee["sequence"], y_7.astype(bool)), ("SERT_7LIA_CHOL", "SERT_7LIA", sert["seq_7lia"], y_s.astype(bool))]:
                attn_out[aname] = matched_node_attention_test(attn_mats[akey], hsm, tm_mask_from_seq(seq), base_layer_idx=attn_base, n_boot=1000)
            model_res["attention_matched"] = attn_out
            print(f"  Matched attention: {attn_out}")

        # B. Fixed Control #3B (complex-grouped 5 folds, 4 non-Class-A GPCRs excluded -> 19 strictly non-GPCR, + dDAT exclusion test on SERT)
        y_ng = np.concatenate([r["labels"] for r in nongpcr])
        strict_m = np.concatenate([np.full(r["n_res"], r["uniprot_id"] not in NON_CLASS_A_GPCRS, dtype=bool) for r in nongpcr])
        zs_ng = np.concatenate([zeroshot_contrast(r["sequence"], embs[r["uniprot_id"]]) for r in nongpcr])

        tr_g = [r for r in gpcr_wt if r["super_fold"] != 3]
        va_g = [r for r in gpcr_wt if r["super_fold"] == 3]
        ng_keys = {r["uniprot_id"]: r["n_res"] for r in nongpcr}
        ng_keys["SERT_7LIA"] = len(sert["seq_7lia"]); ng_keys["SERT_WT"] = len(sert["uniprot_seq"])
        _, gpcr_only_ex = train_top_blocks(fam, mod, cached_h, start_idx, tr_g, va_g, [], ng_keys, epochs=12, seed=42, mask_key="mapped_mask")
        gpcr_only_ng = np.concatenate([gpcr_only_ex[r["uniprot_id"]] for r in nongpcr])

        oof_ng_only = [None] * len(nongpcr)
        oof_comb_ng = [None] * len(nongpcr)
        sert_comb_folds, sert_wt_folds, sert_noddat_folds = [], [], []
        for f in range(5):
            vf = (f + 1) % 5
            tr_ng = [r for r in nongpcr if r["cg_fold"] not in (f, vf)]
            va_ng = [r for r in nongpcr if r["cg_fold"] == vf]
            te_idx = [i for i, r in enumerate(nongpcr) if r["cg_fold"] == f]
            te_ng = [nongpcr[i] for i in te_idx]

            tp_ng, _ = train_top_blocks(fam, mod, cached_h, start_idx, tr_ng, va_ng, te_ng, {}, epochs=12, seed=42 + f)
            for i, p in zip(te_idx, tp_ng):
                oof_ng_only[i] = p

            tp_c, ex_c = train_top_blocks(fam, mod, cached_h, start_idx, tr_g + tr_ng, va_g + va_ng, te_ng, {"SERT_7LIA": len(sert["seq_7lia"]), "SERT_WT": len(sert["uniprot_seq"])}, epochs=12, seed=100 + f, mask_key="mapped_mask")
            for i, p in zip(te_idx, tp_c):
                oof_comb_ng[i] = p
            sert_comb_folds.append(ex_c["SERT_7LIA"])
            sert_wt_folds.append(ex_c["SERT_WT"])

            # Also test combined SERT OOD excluding dDAT (Q7K4Y6, 50.6% ID to SERT)
            tr_nd = [r for r in tr_ng if r["uniprot_id"] != "Q7K4Y6"]
            va_nd = [r for r in va_ng if r["uniprot_id"] != "Q7K4Y6"]
            _, ex_nd = train_top_blocks(fam, mod, cached_h, start_idx, tr_g + tr_nd, va_g + va_nd, [], {"SERT_7LIA": len(sert["seq_7lia"])}, epochs=12, seed=100 + f, mask_key="mapped_mask")
            sert_noddat_folds.append(ex_nd["SERT_7LIA"])

        oof_ng_cat = np.concatenate(oof_ng_only); oof_comb_cat = np.concatenate(oof_comb_ng)
        s_gpcr = gpcr_only_ex["SERT_7LIA"]
        s_comb = np.mean(sert_comb_folds, axis=0)
        s_wt_comb = np.mean(sert_wt_folds, axis=0)
        s_noddat = np.mean(sert_noddat_folds, axis=0)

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
        model_res["control3b"] = c3b
        results[tag] = model_res
        print(f"  Control3B 19_strict: {c3b['nongpcr_19_strict']}")
        print(f"  Control3B SERT: {c3b['sert_7lia_ood']}")
        print(f"  Done {tag} in {time.time()-t0:.1f}s")
        with open(os.path.join(OUT_DIR, "rev_solaris_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        del mod, cached_h
        gc.collect()

    np.savez_compressed(os.path.join(OUT_DIR, "rev_solaris_probe_mlp_oof.npz"), **probe_mlp_oof)


if __name__ == "__main__":
    main()
