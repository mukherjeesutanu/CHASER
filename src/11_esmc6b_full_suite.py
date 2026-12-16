"""Full benchmark suite for biohub/ESMC-6B (6B params, 80 layers, d=2560) on gluon:
Zero-Shot (Emb + MLM), Frozen Probes (LogReg/RF/MLP + PermCtrl), Top-2-Block Finetuning,
CHAMP 7FEE / SERT matching, Control #1 (LF-TM & PartialRho), and Control #3 (WT GPCRs + Non-GPCRs)."""

import copy
import gc
import glob
import json
import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from esm.models.esmc import ESMC
from esm.tokenization import get_esmc_model_tokenizers

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
STEROL_SET = set("LIVFWY")
POLAR_CHG_SET = set("DENQKRST")
NON_CLASS_A_GPCRS = {"P56726", "P34998", "Q9UBS5"}


def tm_mask_from_seq(seq):
    kd = np.array([KD_SCALE.get(a, 0.0) for a in seq], dtype=np.float32)
    n = len(seq)
    tm = np.array([kd[max(0, i - 9):min(n, i + 10)].mean() for i in range(n)], dtype=np.float32)
    return tm > 0.0


def find_crac_carc_mask(seq):
    n = len(seq)
    union = np.zeros(n, dtype=np.float32)
    for pat in [r"(?=([LV].{1,5}Y.{1,5}[KR]))", r"(?=([KR].{1,5}[YF].{1,5}[LV]))"]:
        for m in re.finditer(pat, seq):
            union[m.start(1):m.end(1)] = 1.0
    return union


def partial_spearman(x, y, covars):
    rx, ry = rankdata(x), rankdata(y)
    C = np.column_stack([np.ones(len(x)), rankdata(covars, axis=0)])
    bx, _, _, _ = np.linalg.lstsq(C, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(C, ry, rcond=None)
    return spearmanr(rx - C @ bx, ry - C @ by)


def compute_metrics(y_true, probs, protein_slices=None, tm_masks=None, lftm_masks=None):
    res = {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
    }
    if tm_masks is not None:
        yt, pr = y_true[tm_masks], probs[tm_masks]
        if 0 < yt.sum() < len(yt):
            res["tm_roc_auc"] = round(float(roc_auc_score(yt, pr)), 4)
            res["tm_pr_auc"] = round(float(average_precision_score(yt, pr)), 4)
    if lftm_masks is not None:
        yt, pr = y_true[lftm_masks], probs[lftm_masks]
        if 0 < yt.sum() < len(yt):
            res["lftm_auc"] = round(float(roc_auc_score(yt, pr)), 4)
            res["lftm_pr"] = round(float(average_precision_score(yt, pr)), 4)
    if protein_slices is not None:
        paucs, t25 = [], []
        for s, e in protein_slices:
            yt, pr = y_true[s:e], probs[s:e]
            if 0 < yt.sum() < len(yt):
                paucs.append(roc_auc_score(yt, pr))
                t25.append(yt[np.argsort(-pr)[:25]].sum() / yt.sum())
        res["mean_prot_auc"] = round(float(np.mean(paucs)), 4)
        res["top25_recall"] = round(float(np.mean(t25)), 4)
    return res


def load_esmc_6b_local():
    snap = glob.glob("/home/suman/.cache/huggingface/hub/models--biohub--ESMC-6B/snapshots/*")[0]
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))

    def remap(k):
        if k.endswith("._extra_state"):
            return None
        nk = k[5:] if k.startswith("esmc.") else k
        if nk.startswith("lm_head."):
            nk = "sequence_head." + nk[len("lm_head."):]
        nk = nk.replace(".attn.layernorm_qkv.layer_norm_", ".attn.layernorm_qkv.0.")
        nk = nk.replace(".attn.layernorm_qkv.weight", ".attn.layernorm_qkv.1.weight")
        nk = nk.replace(".ffn.layer_norm_", ".ffn.0.")
        nk = nk.replace(".ffn.fc1_weight", ".ffn.1.weight")
        nk = nk.replace(".ffn.fc2_weight", ".ffn.3.weight")
        return nk

    sd = {}
    for fn in sorted(set(idx["weight_map"].values())):
        part = load_file(f"{snap}/{fn}", device="cpu")
        for k, v in part.items():
            nk = remap(k)
            if nk is not None:
                sd[nk] = v

    tok = get_esmc_model_tokenizers()
    mod = ESMC(d_model=2560, n_heads=40, n_layers=80, tokenizer=tok, use_flash_attn=False)
    mod.load_state_dict(sd, strict=True)
    mod.eval()
    return mod, tok


def extract_esmc(mod, tok, seqs_dict, cache_layer_idx=77):
    aa_order = "ACDEFGHIKLMNPQRSTVWY"
    aa_ids = [tok.convert_tokens_to_ids(a) for a in aa_order]
    embs, cached_h, mlm_probs = {}, {}, {}
    total = len(seqs_dict)
    t0 = time.time()
    with torch.no_grad():
        for i, (key, seq) in enumerate(seqs_dict.items(), 1):
            L = len(seq)
            cs = re.sub(r"[UZOB]", "X", seq)
            x = tok(cs, return_tensors="pt")["input_ids"]
            seq_id = x != tok.pad_token_id
            out = mod(sequence_tokens=x, sequence_id=seq_id)
            embs[key] = out.embeddings[0, 1:L + 1].cpu().numpy().astype(np.float32)
            cached_h[key] = out.hidden_states[cache_layer_idx][0].cpu()
            logits = out.sequence_logits[0, 1:L + 1]
            probs = torch.softmax(logits, dim=-1)[:, aa_ids].cpu().numpy().astype(np.float32)
            probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
            mlm_probs[key] = probs
            if i % 20 == 0 or i == total:
                print(f"  [ESMC-6B extract] {i}/{total} ({time.time()-t0:.1f}s)")
    return embs, cached_h, mlm_probs


def compute_zeroshot(seq, emb, mlm_prob):
    emb_n = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    sm = np.array([c in STEROL_SET for c in seq])
    pm = np.array([c in POLAR_CHG_SET for c in seq])
    ms = emb_n[sm].mean(axis=0); ms /= np.clip(np.linalg.norm(ms), 1e-8, None)
    mp = emb_n[pm].mean(axis=0); mp /= np.clip(np.linalg.norm(mp), 1e-8, None)
    emb_contrast = (emb_n @ ms) - (emb_n @ mp)

    crac_u = find_crac_carc_mask(seq)
    anc = (crac_u > 0) & sm
    if anc.sum() > 0:
        pr = emb_n[anc].mean(axis=0); pr /= np.clip(np.linalg.norm(pr), 1e-8, None)
        emb_motif = emb_n @ pr
    else:
        emb_motif = np.zeros(len(seq), dtype=np.float32)

    aa_order = "ACDEFGHIKLMNPQRSTVWY"
    aa_pos = {a: i for i, a in enumerate(aa_order)}
    p_ster = mlm_prob[:, [aa_pos[a] for a in STEROL_SET]].sum(axis=1)
    p_pol = mlm_prob[:, [aa_pos[a] for a in POLAR_CHG_SET]].sum(axis=1)
    lo = np.log((p_ster + 1e-5) / (p_pol + 1e-5))
    ent = -np.sum(mlm_prob * np.log(np.clip(mlm_prob, 1e-8, 1.0)), axis=1)
    cons = np.log(20.0) - ent

    def zn(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    return {
        "ZS_Emb_SterolContrast": emb_contrast.astype(np.float32),
        "ZS_Emb_MotifSim": emb_motif.astype(np.float32),
        "ZS_MLM_SterolLogOdds": lo.astype(np.float32),
        "ZS_MLM_Sterol_x_Cons": (zn(lo) + 0.5 * zn(cons)).astype(np.float32),
    }


def train_mlp_probe(X_tr, y_tr, X_te, seed=42, epochs=35, lr=8e-4):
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


def fit_predict_probe(kind, X_tr, y_tr, X_te):
    if kind == "LogReg":
        sc = StandardScaler()
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=42)
        clf.fit(sc.fit_transform(X_tr), y_tr)
        return clf.predict_proba(sc.transform(X_te))[:, 1]
    elif kind == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=16
        )
        clf.fit(X_tr, y_tr)
        return clf.predict_proba(X_te)[:, 1]
    elif kind == "MLP":
        return train_mlp_probe(X_tr, y_tr, X_te)
    raise ValueError(kind)


class TokenHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TopEsmcFinetuner(nn.Module):
    def __init__(self, base_esmc, start_block=78):
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in base_esmc.transformer.blocks[start_block:]])
        self.norm = copy.deepcopy(base_esmc.transformer.norm)
        self.head = TokenHead(2560, dropout=0.35)

    def forward(self, h, seq_id):
        B, T = seq_id.shape
        chain_id = torch.ones((B, T), dtype=torch.int64, device=h.device)
        for blk in self.blocks:
            h = blk(h, seq_id, None, None, chain_id)
        h = self.norm(h)
        return self.head(h)


def train_esmc_top2(base_esmc, cached_h, train_recs, val_recs, test_recs, extra_keys, id_field="pdb_id", epochs=10, seed=42, batch_size=4, mask_key=None):
    torch.manual_seed(seed)
    model = TopEsmcFinetuner(base_esmc, start_block=78)
    bb_params = list(model.blocks.parameters()) + list(model.norm.parameters())

    if mask_key:
        all_y = np.concatenate([
            np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"])
            for r in train_recs
        ])
    else:
        all_y = np.concatenate([r["labels"] for r in train_recs])
    pos_w = min(float((len(all_y) - all_y.sum()) / max(all_y.sum(), 1)), 10.0)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 2.5e-5, "weight_decay": 0.02},
        {"params": model.head.parameters(), "lr": 4e-4, "weight_decay": 0.02},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def collate(recs):
        B = len(recs)
        T = max(cached_h[r[id_field]].shape[0] for r in recs)
        D = 2560
        hp = torch.zeros((B, T, D), dtype=torch.float32)
        seq_id = torch.zeros((B, T), dtype=torch.bool)
        ym = torch.zeros((B, T), dtype=torch.float32)
        mm = torch.zeros((B, T), dtype=torch.bool)
        for bi, r in enumerate(recs):
            h = cached_h[r[id_field]]
            t = h.shape[0]
            L = len(r["sequence"])
            hp[bi, :t] = h
            seq_id[bi, :t] = True
            ym[bi, 1:L + 1] = torch.tensor(r["labels"], dtype=torch.float32)
            if mask_key and mask_key in r:
                mm[bi, 1:L + 1] = torch.tensor(r[mask_key], dtype=torch.bool)
            else:
                mm[bi, 1:L + 1] = True
        return hp, seq_id, ym, mm

    def eval_keys(keys, lens):
        model.eval()
        out = []
        with torch.no_grad():
            for k, L in zip(keys, lens):
                h = cached_h[k].unsqueeze(0)
                sid = torch.ones((1, h.shape[1]), dtype=torch.bool)
                out.append(torch.sigmoid(model(h, sid)[0, 1:L + 1]).numpy())
        return out

    best_ap, best_state = -1.0, None
    rng = np.random.default_rng(seed)
    val_keys = [r[id_field] for r in val_recs]
    val_lens = [len(r["sequence"]) for r in val_recs]

    for _ in range(epochs):
        model.train()
        noisy_lens = [(len(r["sequence"]) + rng.integers(-30, 31), i) for i, r in enumerate(train_recs)]
        noisy_lens.sort()
        batches = [[train_recs[i] for _, i in noisy_lens[s:s + batch_size]] for s in range(0, len(noisy_lens), batch_size)]
        for bi_ord in rng.permutation(len(batches)):
            hp, sid, ym, mm = collate(batches[bi_ord])
            opt.zero_grad()
            logits = model(hp, sid)
            l_elem = loss_fn(logits[mm], ym[mm])
            w = torch.where(ym[mm] > 0.5, pos_w, 1.0)
            loss = (l_elem * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        vp = eval_keys(val_keys, val_lens)
        if mask_key:
            vp_m = np.concatenate([p[np.array(r[mask_key], dtype=bool)] if mask_key in r else p for p, r in zip(vp, val_recs)])
            vy_m = np.concatenate([np.array(r["labels"])[np.array(r[mask_key], dtype=bool)] if mask_key in r else np.array(r["labels"]) for r in val_recs])
        else:
            vp_m = np.concatenate(vp)
            vy_m = np.concatenate([r["labels"] for r in val_recs])
        ap = average_precision_score(vy_m, vp_m)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tp = eval_keys([r[id_field] for r in test_recs], [len(r["sequence"]) for r in test_recs])
    ep = {k: eval_keys([k], [L])[0] for k, L in extra_keys.items()} if extra_keys else {}
    return tp, ep


def deduplicate_gpcr_uniprot(records):
    by_up = {}
    for r in records:
        u = r["uniprot_id"]
        if u not in by_up:
            by_up[u] = {
                "pdb_id": u, "uniprot_id": u, "superfamily": r["superfamily"],
                "family": r["family"], "super_fold": r["super_fold"],
                "sequence": r["sequence"], "labels": list(r["labels"]),
                "mapped_mask": list(r["mapped_mask"]),
            }
        else:
            for i in range(len(r["labels"])):
                by_up[u]["labels"][i] = max(by_up[u]["labels"][i], r["labels"][i])
                by_up[u]["mapped_mask"][i] = max(by_up[u]["mapped_mask"][i], r["mapped_mask"][i])
    out = list(by_up.values())
    for r in out:
        r["n_res"] = len(r["sequence"])
    return out


def main():
    torch.set_num_threads(32)
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    champ_7fee = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    sert = json.load(open(os.path.join(OUT_DIR, "sert_benchmark.json")))
    atlas_wt_raw = json.load(open(os.path.join(OUT_DIR, "atlas_uniprot_full.json")))
    gpcr_wt = deduplicate_gpcr_uniprot(atlas_wt_raw)
    nongpcr = json.load(open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")))
    lftm_npz = np.load(os.path.join(OUT_DIR, "lftm_masks.npz"))

    t0 = time.time()
    mod, tok = load_esmc_6b_local()
    print(f"Loaded ESMC-6B in {time.time()-t0:.1f}s")

    # Collect all unique sequences to run forward pass once per sequence
    seqs_all = {}
    for r in atlas:
        seqs_all[r["pdb_id"]] = r["sequence"]
    seqs_all["champ_7fee"] = champ_7fee["sequence"]
    seqs_all["sert_7lia"] = sert["seq_7lia"]
    seqs_all["SERT_WT"] = sert["uniprot_seq"]
    for r in gpcr_wt + nongpcr:
        seqs_all[r["uniprot_id"]] = r["sequence"]

    t1 = time.time()
    embs, cached_h, mlm_probs = extract_esmc(mod, tok, seqs_all, cache_layer_idx=77)
    print(f"Extracted all {len(seqs_all)} sequences in {time.time()-t1:.1f}s")

    # Dataset vectors
    y_all = np.concatenate([np.array(r["labels"], dtype=np.int32) for r in atlas])
    tm_all = np.concatenate([tm_mask_from_seq(r["sequence"]) for r in atlas])
    lf_all = lftm_npz["atlas_lftm"]
    slices, pos = [], 0
    for r in atlas:
        slices.append((pos, pos + r["n_res"]))
        pos += r["n_res"]

    y_7 = np.array(champ_7fee["labels_champ"], dtype=np.int32)
    ps_7 = np.array(champ_7fee["max_contact_ps"], dtype=np.float32)
    tm_7 = tm_mask_from_seq(champ_7fee["sequence"])
    lf_7 = lftm_npz["lftm7"]
    cov7 = np.column_stack([lftm_npz["rs7"], lftm_npz["az7"]])
    c_mask7 = ps_7 > 0
    atlas_7_y = np.array([r for r in atlas if r["pdb_id"] == "7fee"][0]["labels"], dtype=np.int32)
    xtal_set = set(champ_7fee["xtal_clr_contacts"]["1201"]) | set(champ_7fee["xtal_clr_contacts"]["1202"])
    y_xtal = np.array([1 if rid in xtal_set else 0 for rid in champ_7fee["resids"]], dtype=np.int32)
    rid_idx7 = {int(r): i for i, r in enumerate(champ_7fee["resids"])}

    y_s = np.array(sert["labels_7lia"], dtype=np.int32)
    tm_s = tm_mask_from_seq(sert["seq_7lia"])
    chol1 = set(sert["sites"]["CHOL1_7LIA"]["7LIA_CLR_925"])
    chol3 = set(sert["sites"]["CHOL3_5I6X"]["5I6X_CLR_702"])
    y_c1 = np.array([1 if int(r) in chol1 else 0 for r in sert["resids_7lia"]], dtype=np.int32)
    y_c3 = np.array([1 if int(r) in chol3 else 0 for r in sert["resids_7lia"]], dtype=np.int32)

    def eval_7(sc):
        m = compute_metrics(y_7, sc, tm_masks=tm_7, lftm_masks=lf_7)
        m["atlas_27_auc"] = round(float(roc_auc_score(atlas_7_y, sc)), 4)
        m["xtal_clr_auc"] = round(float(roc_auc_score(y_xtal, sc)), 4)
        m["chol_contact_auc"] = round(float(roc_auc_score(y_7[c_mask7], sc[c_mask7])), 4)
        m["chol_contact_pr"] = round(float(average_precision_score(y_7[c_mask7], sc[c_mask7])), 4)
        m["spearman_ps"] = round(float(spearmanr(sc, ps_7)[0]), 4)
        rho_p, p_p = partial_spearman(sc, ps_7, cov7)
        m["partial_rho_ps_given_3d"] = round(float(rho_p), 4)
        m["partial_p"] = float(f"{p_p:.2e}")
        m["top25_recall"] = round(float(y_7[np.argsort(-sc)[:25]].sum() / y_7.sum()), 4)
        cpk = [pk["total_score"] for pk in champ_7fee["ranked_pockets"]]
        ppk = [float(np.mean(sc[[rid_idx7[r] for r in pk["resids"] if r in rid_idx7]])) for pk in champ_7fee["ranked_pockets"]]
        m["pocket_rank_rho"] = round(float(spearmanr(cpk, ppk)[0]), 4)
        return m

    def eval_s(sc):
        m = compute_metrics(y_s, sc, tm_masks=tm_s)
        m["chol1_auc"] = round(float(roc_auc_score(y_c1, sc)), 4)
        m["chol3_auc"] = round(float(roc_auc_score(y_c3, sc)), 4)
        m["top50_recall"] = round(float(y_s[np.argsort(-sc)[:50]].sum() / y_s.sum()), 4)
        return m

    # 1. Zero-shot
    zs_acc = None
    for r in atlas:
        z = compute_zeroshot(r["sequence"], embs[r["pdb_id"]], mlm_probs[r["pdb_id"]])
        if zs_acc is None:
            zs_acc = {k: [] for k in z}
        for k, v in z.items():
            zs_acc[k].append(v)
    zs_atlas = {k: np.concatenate(v) for k, v in zs_acc.items()}
    zs_7 = compute_zeroshot(champ_7fee["sequence"], embs["champ_7fee"], mlm_probs["champ_7fee"])
    zs_s = compute_zeroshot(sert["seq_7lia"], embs["sert_7lia"], mlm_probs["sert_7lia"])
    zs_res = {
        "atlas_super": {k: compute_metrics(y_all, v, slices, tm_all, lf_all) for k, v in zs_atlas.items()},
        "champ_7fee": {k: eval_7(v) for k, v in zs_7.items()},
        "sert_7lia": {k: eval_s(v) for k, v in zs_s.items()},
    }
    print("\n[ESMC-6B] ZERO-SHOT:")
    for k, v in sorted(zs_res["atlas_super"].items(), key=lambda x: -x[1]["roc_auc"]):
        print(f"  {k:22s} | GPCR_AUC={v['roc_auc']:.4f} PR={v['pr_auc']:.4f} LF-TM={v['lftm_auc']:.4f} | 7FEE={zs_res['champ_7fee'][k]['roc_auc']:.4f} | SERT={zs_res['sert_7lia'][k]['roc_auc']:.4f}")

    # 2. Frozen Probes + Permutation Control
    X_list = [embs[r["pdb_id"]] for r in atlas]
    y_list = [np.array(r["labels"], dtype=np.int32) for r in atlas]
    folds = np.array([r["super_fold"] for r in atlas])
    non_cann = [i for i, r in enumerate(atlas) if r["family"] != "Cannabinoid"]
    X_tr_nc = np.vstack([X_list[i] for i in non_cann])
    y_tr_nc = np.concatenate([y_list[i] for i in non_cann])
    X_tr_all = np.vstack(X_list)
    y_tr_all = np.concatenate(y_list)

    probe_res = {"superfamily_out_cv": {}, "leave_cannabinoid_out_7fee": {}, "cross_family_sert": {}}
    rng = np.random.default_rng(123)
    for kind in ("LogReg", "RandomForest", "MLP"):
        oof = [None] * len(atlas)
        for f in range(5):
            tr = [i for i in range(len(atlas)) if folds[i] != f]
            te = [i for i in range(len(atlas)) if folds[i] == f]
            pr = fit_predict_probe(kind, np.vstack([X_list[i] for i in tr]), np.concatenate([y_list[i] for i in tr]), np.vstack([X_list[i] for i in te]))
            p = 0
            for i in te:
                L = len(y_list[i])
                oof[i] = pr[p:p + L]
                p += L
        probe_res["superfamily_out_cv"][kind] = compute_metrics(y_all, np.concatenate(oof), slices, tm_all, lf_all)
        probe_res["leave_cannabinoid_out_7fee"][kind] = eval_7(fit_predict_probe(kind, X_tr_nc, y_tr_nc, embs["champ_7fee"]))
        probe_res["cross_family_sert"][kind] = eval_s(fit_predict_probe(kind, X_tr_all, y_tr_all, embs["sert_7lia"]))

    oof_perm = [None] * len(atlas)
    for f in range(5):
        tr = [i for i in range(len(atlas)) if folds[i] != f]
        te = [i for i in range(len(atlas)) if folds[i] == f]
        pr = fit_predict_probe("LogReg", np.vstack([X_list[i] for i in tr]), np.concatenate([rng.permutation(y_list[i]) for i in tr]), np.vstack([X_list[i] for i in te]))
        p = 0
        for i in te:
            L = len(y_list[i])
            oof_perm[i] = pr[p:p + L]
            p += L
    probe_res["permutation_ctrl"] = compute_metrics(y_all, np.concatenate(oof_perm))
    print("\n[ESMC-6B] FROZEN PROBES:")
    for kind in ("LogReg", "RandomForest", "MLP"):
        c, f7, sr = probe_res["superfamily_out_cv"][kind], probe_res["leave_cannabinoid_out_7fee"][kind], probe_res["cross_family_sert"][kind]
        print(f"  {kind:12s} | GPCR_AUC={c['roc_auc']:.4f} PR={c['pr_auc']:.4f} LF-TM={c['lftm_auc']:.4f} | 7FEE={f7['roc_auc']:.4f} PkRho={f7['pocket_rank_rho']:.3f} | SERT={sr['roc_auc']:.4f} C1={sr['chol1_auc']:.4f} C3={sr['chol3_auc']:.4f}")
    print(f"  PermCtrl     | GPCR_AUC={probe_res['permutation_ctrl']['roc_auc']:.4f}")

    # 3. Top-2-Block Finetuning (55 GPCRs CV, 7FEE, SERT)
    t2 = time.time()
    oof_ft = [None] * len(atlas)
    sert_folds = []
    for f in range(5):
        vf = (f + 1) % 5
        tr = [r for r in atlas if r["super_fold"] not in (f, vf)]
        va = [r for r in atlas if r["super_fold"] == vf]
        te_idx = [i for i, r in enumerate(atlas) if r["super_fold"] == f]
        te = [atlas[i] for i in te_idx]
        tp, ex = train_esmc_top2(mod, cached_h, tr, va, te, {"sert_7lia": len(sert["seq_7lia"])}, epochs=10, seed=42 + f)
        for idx, p in zip(te_idx, tp):
            oof_ft[idx] = p
        sert_folds.append(ex["sert_7lia"])
    oof_ft_cat = np.concatenate(oof_ft)
    sert_ft = np.mean(sert_folds, axis=0)

    nc_recs = [r for r in atlas if r["family"] != "Cannabinoid"]
    tr_nc = [r for r in nc_recs if r["super_fold"] != 3]
    va_nc = [r for r in nc_recs if r["super_fold"] == 3]
    _, ex7 = train_esmc_top2(mod, cached_h, tr_nc, va_nc, [va_nc[0]], {"champ_7fee": len(champ_7fee["sequence"])}, epochs=10, seed=99)
    p7_ft = ex7["champ_7fee"]

    ft_res = {
        "superfamily_out_cv": compute_metrics(y_all, oof_ft_cat, slices, tm_all, lf_all),
        "leave_cannabinoid_out_7fee": eval_7(p7_ft),
        "cross_family_sert": eval_s(sert_ft),
        "finetune_time_s": round(time.time() - t2, 1),
    }
    print(f"\n[ESMC-6B] TOP-2 FINETUNED ({ft_res['finetune_time_s']}s):")
    print(f"  GPCR: {ft_res['superfamily_out_cv']}")
    print(f"  7FEE: {ft_res['leave_cannabinoid_out_7fee']}")
    print(f"  SERT: {ft_res['cross_family_sert']}")

    # 4. Control 3A & 3B (35 unique WT GPCRs + 23 Non-GPCRs + Multi-fold SERT)
    oof_wt = [None] * len(gpcr_wt)
    for f in range(5):
        vf = (f + 1) % 5
        tr = [r for r in gpcr_wt if r["super_fold"] not in (f, vf)]
        va = [r for r in gpcr_wt if r["super_fold"] == vf]
        te_idx = [i for i, r in enumerate(gpcr_wt) if r["super_fold"] == f]
        te = [gpcr_wt[i] for i in te_idx]
        tp, _ = train_esmc_top2(mod, cached_h, tr, va, te, {}, id_field="uniprot_id", epochs=10, seed=42 + f, mask_key="mapped_mask")
        for i, p in zip(te_idx, tp):
            oof_wt[i] = p

    y_wt = np.concatenate([r["labels"] for r in gpcr_wt])
    m_wt = np.concatenate([r["mapped_mask"] for r in gpcr_wt]).astype(bool)
    p_wt = np.concatenate(oof_wt)
    cb1_idx = [i for i, r in enumerate(gpcr_wt) if r["uniprot_id"] == "P21554"][0]
    cb1_rec = [r for r in atlas_wt_raw if r["pdb_id"] == "7fee"][0]
    cmap7 = {int(k): int(v) for k, v in cb1_rec["construct_map"].items()}
    p7_from_wt = np.array([oof_wt[cb1_idx][cmap7[i]] for i in range(len(champ_7fee["resids"]))])

    res_3a = {
        "n_unique_gpcrs": len(gpcr_wt),
        "ft_all_wt_auc": round(float(roc_auc_score(y_wt, p_wt)), 4),
        "ft_all_wt_pr": round(float(average_precision_score(y_wt, p_wt)), 4),
        "ft_mapped_auc": round(float(roc_auc_score(y_wt[m_wt], p_wt[m_wt])), 4),
        "ft_mapped_pr": round(float(average_precision_score(y_wt[m_wt], p_wt[m_wt])), 4),
        "cb1_wt_champ22_auc": round(float(roc_auc_score(y_7, p7_from_wt)), 4),
        "cb1_wt_champ22_pr": round(float(average_precision_score(y_7, p7_from_wt)), 4),
    }
    print(f"\n[ESMC-6B] Control 3A (35 unique WT GPCRs): {res_3a}")

    # Control 3B: Non-GPCR 23 + Combined Multi-fold
    zs_ng = np.concatenate([compute_zeroshot(r["sequence"], embs[r["uniprot_id"]], mlm_probs[r["uniprot_id"]])["ZS_Emb_SterolContrast"] for r in nongpcr])
    y_ng = np.concatenate([r["labels"] for r in nongpcr])
    strict_m = np.concatenate([np.full(r["n_res"], r["uniprot_id"] not in NON_CLASS_A_GPCRS, dtype=bool) for r in nongpcr])

    tr_g = [r for r in gpcr_wt if r["super_fold"] != 3]
    va_g = [r for r in gpcr_wt if r["super_fold"] == 3]
    ng_keys = {r["uniprot_id"]: r["n_res"] for r in nongpcr}
    ng_keys["sert_7lia"] = len(sert["seq_7lia"])
    _, gpcr_ex = train_esmc_top2(mod, cached_h, tr_g, va_g, [va_g[0]], ng_keys, id_field="uniprot_id", epochs=10, seed=42, mask_key="mapped_mask")
    gpcr_ng = np.concatenate([gpcr_ex[r["uniprot_id"]] for r in nongpcr])

    for i, r in enumerate(nongpcr):
        r["ng_fold"] = i % 5
    oof_ng, oof_comb, sert_comb_f, sert_wt_comb_f = [None] * len(nongpcr), [None] * len(nongpcr), [], []
    for f in range(5):
        vf = (f + 1) % 5
        tr_n = [r for r in nongpcr if r["ng_fold"] not in (f, vf)]
        va_n = [r for r in nongpcr if r["ng_fold"] == vf]
        te_idx = [i for i, r in enumerate(nongpcr) if r["ng_fold"] == f]
        te_n = [nongpcr[i] for i in te_idx]
        tp_n, _ = train_esmc_top2(mod, cached_h, tr_n, va_n, te_n, {}, id_field="uniprot_id", epochs=10, seed=42 + f)
        for i, p in zip(te_idx, tp_n):
            oof_ng[i] = p
        tp_c, ex_c = train_esmc_top2(mod, cached_h, tr_g + tr_n, va_g + va_n, te_n, {"sert_7lia": len(sert["seq_7lia"]), "SERT_WT": len(sert["uniprot_seq"])}, id_field="uniprot_id", epochs=10, seed=100 + f, mask_key="mapped_mask")
        for i, p in zip(te_idx, tp_c):
            oof_comb[i] = p
        sert_comb_f.append(ex_c["sert_7lia"])
        sert_wt_comb_f.append(ex_c["SERT_WT"])

    oof_ng_cat, oof_comb_cat = np.concatenate(oof_ng), np.concatenate(oof_comb)
    s_comb, s_wt_comb = np.mean(sert_comb_f, axis=0), np.mean(sert_wt_comb_f, axis=0)
    y_swt = np.array(sert["labels_wt"], dtype=np.int32)
    res_3b = {
        "nongpcr_23": {
            "zeroshot_auc": round(float(roc_auc_score(y_ng, zs_ng)), 4),
            "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng, gpcr_ng)), 4),
            "nongpcr_cv_auc": round(float(roc_auc_score(y_ng, oof_ng_cat)), 4),
            "combined_cv_auc": round(float(roc_auc_score(y_ng, oof_comb_cat)), 4),
            "combined_cv_pr": round(float(average_precision_score(y_ng, oof_comb_cat)), 4),
        },
        "nongpcr_20_strict": {
            "zeroshot_auc": round(float(roc_auc_score(y_ng[strict_m], zs_ng[strict_m])), 4),
            "gpcr_only_ood_auc": round(float(roc_auc_score(y_ng[strict_m], gpcr_ng[strict_m])), 4),
            "nongpcr_cv_auc": round(float(roc_auc_score(y_ng[strict_m], oof_ng_cat[strict_m])), 4),
            "combined_cv_auc": round(float(roc_auc_score(y_ng[strict_m], oof_comb_cat[strict_m])), 4),
            "combined_cv_pr": round(float(average_precision_score(y_ng[strict_m], oof_comb_cat[strict_m])), 4),
        },
        "sert_7lia_ood": {
            "gpcr_only_auc": round(float(roc_auc_score(y_s, gpcr_ex["sert_7lia"])), 4),
            "combined_multifold_auc": round(float(roc_auc_score(y_s, s_comb)), 4),
            "combined_multifold_pr": round(float(average_precision_score(y_s, s_comb)), 4),
            "combined_chol1_auc": round(float(roc_auc_score(y_c1, s_comb)), 4),
            "combined_chol3_auc": round(float(roc_auc_score(y_c3, s_comb)), 4),
            "sert_wt_full_auc": round(float(roc_auc_score(y_swt, s_wt_comb)), 4),
        },
    }
    print(f"[ESMC-6B] Control 3B Non-GPCR 23: {res_3b['nongpcr_23']}")
    print(f"[ESMC-6B] Control 3B Non-GPCR 20 strict: {res_3b['nongpcr_20_strict']}")
    print(f"[ESMC-6B] Control 3B SERT OOD: {res_3b['sert_7lia_ood']}")

    out_json = {
        "model_name": "biohub/ESMC-6B",
        "dim": 2560,
        "zeroshot": zs_res,
        "frozen_probe": probe_res,
        "finetuned": ft_res,
        "control3a_gpcr_uniprot_wt": res_3a,
        "control3b_nongpcr_and_sert": res_3b,
    }
    with open(os.path.join(OUT_DIR, "esmc6b_results.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    np.savez_compressed(
        os.path.join(OUT_DIR, "preds_esmc6b.npz"),
        ft_oof=oof_ft_cat,
        ft_7fee=p7_ft,
        ft_sert=sert_ft,
        sert_comb=s_comb,
        zs_7fee=zs_7["ZS_Emb_SterolContrast"],
    )


if __name__ == "__main__":
    main()
