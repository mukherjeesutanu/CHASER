"""Compute CholBindNet Figure-8 style structure-level site recovery rates (<= 5.0 A) across
55 Class A GPCRs (Superfamily-Out CV) and 19 strictly non-GPCR crystal CLR PDBs (GPCR-OOD),
including an explicit apo-PDB fpocket 3D cavity baseline."""

from collections import defaultdict
from difflib import SequenceMatcher
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.predictor import AA3TO1, HotspotEngine, compute_kd_tm, scan_crac_carc

OUT_DIR = os.path.join(ROOT, "outputs")
DATA_DIR = os.path.join(ROOT, "data")
ATLAS_DIR = os.path.join(DATA_DIR, "atlas")
NG_PDB_DIR = os.path.join(DATA_DIR, "nongpcr_pdb")


def run_fpocket_on_pdb(pdb_text: str):
    """Run fpocket on ligand-stripped PDB ATOM coordinates; return list of pocket alpha-sphere coords ordered by rank."""
    atom_lines = [l for l in pdb_text.splitlines() if l.startswith("ATOM  ")]
    if not atom_lines:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        in_pdb = os.path.join(tmp, "prot.pdb")
        with open(in_pdb, "w") as f:
            f.write("\n".join(atom_lines) + "\n")
        subprocess.run(["fpocket", "-f", in_pdb], cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        pdir = os.path.join(tmp, "prot_out", "pockets")
        if not os.path.isdir(pdir):
            return []
        # fpocket names pockets pocket1_atm.pdb, pocket2_atm.pdb, ... or pocket1_vert.pqr ordered by fpocket score
        p_files = []
        for fn in os.listdir(pdir):
            m = re.match(r"pocket(\d+)_vert\.pqr$", fn)
            if m:
                p_files.append((int(m.group(1)), os.path.join(pdir, fn), "pqr"))
        if not p_files:
            for fn in os.listdir(pdir):
                m = re.match(r"pocket(\d+)_atm\.pdb$", fn)
                if m:
                    p_files.append((int(m.group(1)), os.path.join(pdir, fn), "pdb"))
        p_files.sort(key=lambda x: x[0])
        pockets = []
        for _, path, kind in p_files:
            coords = []
            for l in open(path):
                if kind == "pqr" and l.startswith("ATOM"):
                    try:
                        coords.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
                    except ValueError:
                        # PQR whitespace fallback
                        parts = l.split()
                        if len(parts) >= 8:
                            coords.append([float(parts[5]), float(parts[6]), float(parts[7])])
                elif kind == "pdb" and l.startswith("ATOM"):
                    coords.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            if coords:
                pockets.append(np.array(coords, dtype=np.float32))
        return pockets


def parse_gpcr_res_coords(pdb_path):
    res_coords = defaultdict(list)
    for l in open(pdb_path):
        if l.startswith("ATOM  "):
            rid = int(l[22:26])
            res_coords[rid].append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return {k: np.array(v, dtype=np.float32) for k, v in res_coords.items()}


def min_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)))


def wilson_ci(k: int, n: int):
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def eval_atlas_55():
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    zs = np.load(os.path.join(OUT_DIR, "zeroshot_scores_atlas.npz"))
    r1 = np.load(os.path.join(OUT_DIR, "rev1_local_oof.npz"))
    ft_esm = np.load(os.path.join(OUT_DIR, "finetune_preds.npz"))
    p650 = np.load(os.path.join(OUT_DIR, "preds_esm2_650m.npz"))["ft_oof"]
    ppt5 = np.load(os.path.join(OUT_DIR, "preds_prott5_xl.npz"))["ft_oof"]
    pankh = np.load(os.path.join(OUT_DIR, "preds_ankh_large.npz"))["ft_oof"]
    pesmc = np.load(os.path.join(OUT_DIR, "rev_gluon_esmc6b_oof.npz"))["ft_oof_12ep"]
    zs_pt5 = np.load(os.path.join(OUT_DIR, "rev_solaris_prott5_oof.npz"))["prott5_xl_zs_sc"]

    predictors = {
        "CRAC_CARC": zs["Seq_CRAC_CARC"],
        "KD_TM19": zs["Seq_KyteDoolittle_TM19"],
        "3D_Struct_RF": r1["oof_3d_base_rf"],
        "3D_Struct_Env_RF": r1["oof_3d_env_rf"],
        "ZS_ProtT5_XL": zs_pt5,
        "FT_ESM2_8M": ft_esm["oof_8m"],
        "FT_ESM2_150M_Top2": r1["oof_150m_top2"],
        "FT_ESM2_650M": p650,
        "FT_ESMC_6B_12ep": pesmc,
        "FT_ProtT5_XL": ppt5,
        "FT_Ankh_Large": pankh,
    }

    hits = {name: {"top1_5A": 0, "top3_5A": 0, "top5_5A": 0, "top1_exact": 0, "top5_exact": 0} for name in predictors}
    hits["fpocket_3D"] = {"top1_5A": 0, "top3_5A": 0, "top5_5A": 0}

    off = 0
    for r in atlas:
        n = r["n_res"]
        resids = r["resids"]
        labels = np.array(r["labels"], dtype=np.int64)
        pdb_path = os.path.join(ATLAS_DIR, r["pdb_id"], f"{r['pdb_id']}_aa.pdb")
        rcoords = parse_gpcr_res_coords(pdb_path)
        hs_xyz = np.vstack([rcoords[resids[i]] for i in range(n) if labels[i] == 1 and resids[i] in rcoords])

        # Evaluate sequence/3D predictors
        for pname, arr in predictors.items():
            sc = arr[off:off + n]
            order = np.argsort(-sc, kind="mergesort")
            if labels[order[0]] == 1:
                hits[pname]["top1_exact"] += 1
            if labels[order[:5]].sum() > 0:
                hits[pname]["top5_exact"] += 1
            d1 = min_dist(rcoords[resids[order[0]]], hs_xyz)
            d3 = min(min_dist(rcoords[resids[i]], hs_xyz) for i in order[:3])
            d5 = min(min_dist(rcoords[resids[i]], hs_xyz) for i in order[:5])
            if d1 <= 5.0: hits[pname]["top1_5A"] += 1
            if d3 <= 5.0: hits[pname]["top3_5A"] += 1
            if d5 <= 5.0: hits[pname]["top5_5A"] += 1

        # Evaluate fpocket 3D pocket prediction on apo PDB
        pockets = run_fpocket_on_pdb(open(pdb_path).read())
        if pockets:
            if min_dist(pockets[0], hs_xyz) <= 5.0:
                hits["fpocket_3D"]["top1_5A"] += 1
            if any(min_dist(pk, hs_xyz) <= 5.0 for pk in pockets[:3]):
                hits["fpocket_3D"]["top3_5A"] += 1
            if any(min_dist(pk, hs_xyz) <= 5.0 for pk in pockets[:5]):
                hits["fpocket_3D"]["top5_5A"] += 1
        off += n

    out = {"n_structures": len(atlas), "methods": {}}
    for k, v in hits.items():
        rec = {}
        for mk, cnt in v.items():
            rate = cnt / len(atlas)
            lo, hi = wilson_ci(cnt, len(atlas))
            rec[mk] = {"hits": cnt, "n": len(atlas), "rate_pct": round(100 * rate, 1), "ci95_pct": [round(100 * lo, 1), round(100 * hi, 1)]}
        out["methods"][k] = rec
        print(f"[Atlas 55] {k:20s}: Top1<=5A={rec['top1_5A']['rate_pct']:5.1f}% ({v['top1_5A']}/55) | Top3<=5A={rec['top3_5A']['rate_pct']:5.1f}% | Top5<=5A={rec['top5_5A']['rate_pct']:5.1f}%")
    return out


def ng_protein_geometry_map(r):
    """Return list of PDB residue CA/heavy coords for each UniProt seq idx plus CLR heavy-atom array."""
    u_seq = r["sequence"]
    pids = [p.strip() for p in r["pdb_id"].split(",")]
    best_idx_coords = {}
    clr_all = []
    for pid in pids:
        pdb_path = os.path.join(NG_PDB_DIR, f"{pid}.pdb")
        if not os.path.exists(pdb_path):
            continue
        txt = open(pdb_path).read()
        chains = defaultdict(list)
        res_atoms = defaultdict(list)
        seen = set()
        has_clr = False
        for l in txt.splitlines():
            if l.startswith("ATOM  "):
                ch = l[21]
                rid = int(l[22:26])
                rn = l[17:20].strip()
                xyz = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
                res_atoms[(ch, rid)].append(xyz)
                if (ch, rid) not in seen:
                    seen.add((ch, rid))
                    chains[ch].append((rid, AA3TO1.get(rn, "X")))
            elif l.startswith("HETATM") and l[17:20].strip() == "CLR":
                has_clr = True
                clr_all.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if not best_idx_coords:
            # Map longest matching chain
            best_ch, best_blocks = None, -1
            for ch, rl in chains.items():
                cseq = "".join(a for _, a in rl)
                sm = SequenceMatcher(None, u_seq, cseq, autojunk=False)
                sc = sum(b.size for b in sm.get_matching_blocks())
                if sc > best_blocks:
                    best_blocks = sc
                    best_ch = (ch, rl, sm)
            if best_ch is not None:
                ch, rl, sm = best_ch
                for tag, i1, i2, j1, j2 in sm.get_opcodes():
                    if tag in ("equal", "replace"):
                        for k in range(min(i2 - i1, j2 - j1)):
                            rid = rl[j1 + k][0]
                            best_idx_coords[i1 + k] = np.array(res_atoms[(ch, rid)], dtype=np.float32)
    return pids[0], best_idx_coords, (np.array(clr_all, dtype=np.float32) if clr_all else None)


def eval_ng19_external(remote_preds, fp_cache=None):
    ng = json.load(open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")))
    ng19 = [r for r in ng if not r.get("is_gpcr", False)]
    eng = HotspotEngine()

    methods = [
        "CRAC_CARC", "KD_TM19", "fpocket_3D",
        "CHASER_ESM2_8M", "CHASER_ESM2_150M_MLP", "CHASER_ESM2_150M_FT",
        "CHASER_ESM2_650M", "CHASER_ProtT5_XL", "CHASER_Ankh_Large", "CHASER_ESMC_6B",
    ]
    hits = {m: {"top1_5A": 0, "top3_5A": 0, "top5_5A": 0} for m in methods}

    for r in ng19:
        uid = r["uniprot_id"]
        seq = r["sequence"]
        labels = np.array(r["labels"], dtype=np.int64)
        pid, idx_coords, clr_xyz = ng_protein_geometry_map(r)

        _, kd19, _ = compute_kd_tm(seq)
        tags, _, _ = scan_crac_carc(seq)
        crac_sc = np.array([1.0 if t else 0.0 for t in tags], dtype=np.float32)

        scores_map = {
            "CRAC_CARC": crac_sc,
            "KD_TM19": kd19,
            "CHASER_ESM2_8M": eng.predict_sequence(seq, model_key="esm2_8m_mlp")["_raw_probs"],
            "CHASER_ESM2_150M_MLP": eng.predict_sequence(seq, model_key="esm2_150m_mlp")["_raw_probs"],
            "CHASER_ESM2_150M_FT": eng.predict_sequence(seq, model_key="esm2_150m_ft_top2")["_raw_probs"],
            "CHASER_ESM2_650M": np.array(remote_preds["esm2_650m"][uid], dtype=np.float32),
            "CHASER_ProtT5_XL": np.array(remote_preds["prott5_xl"][uid], dtype=np.float32),
            "CHASER_Ankh_Large": np.array(remote_preds["ankh_large"][uid], dtype=np.float32),
            "CHASER_ESMC_6B": np.array(remote_preds["esmc_6b"][uid], dtype=np.float32),
        }

        for mname, sc in scores_map.items():
            order = np.argsort(-sc, kind="mergesort")
            def is_hit(idx):
                if labels[idx] == 1:
                    return True
                if clr_xyz is not None and idx in idx_coords:
                    return min_dist(idx_coords[idx], clr_xyz) <= 5.0
                return False

            if is_hit(order[0]): hits[mname]["top1_5A"] += 1
            if any(is_hit(i) for i in order[:3]): hits[mname]["top3_5A"] += 1
            if any(is_hit(i) for i in order[:5]): hits[mname]["top5_5A"] += 1

        if fp_cache and uid in fp_cache["per_pdb"]:
            fc = fp_cache["per_pdb"][uid]
            if fc["top1_5A"]: hits["fpocket_3D"]["top1_5A"] += 1
            if fc["top3_5A"]: hits["fpocket_3D"]["top3_5A"] += 1
            if fc["top5_5A"]: hits["fpocket_3D"]["top5_5A"] += 1
        else:
            pdb_text = open(os.path.join(NG_PDB_DIR, f"{pid}.pdb")).read()
            pockets = run_fpocket_on_pdb(pdb_text)
            if pockets and clr_xyz is not None:
                if min_dist(pockets[0], clr_xyz) <= 5.0: hits["fpocket_3D"]["top1_5A"] += 1
                if any(min_dist(pk, clr_xyz) <= 5.0 for pk in pockets[:3]): hits["fpocket_3D"]["top3_5A"] += 1
                if any(min_dist(pk, clr_xyz) <= 5.0 for pk in pockets[:5]): hits["fpocket_3D"]["top5_5A"] += 1

    out = {
        "n_structures": len(ng19),
        "published_cholbindnet_fig8_refs": {
            "DiffDock": {"hits": 3, "n": 57, "rate_pct": 5.3},
            "Chai-1": {"hits": 3, "n": 23, "rate_pct": 13.0},
            "LABind": {"hits": 1, "n": 5, "rate_pct": 20.0},
        },
        "methods": {},
    }
    for k, v in hits.items():
        rec = {}
        for mk, cnt in v.items():
            rate = cnt / len(ng19)
            lo, hi = wilson_ci(cnt, len(ng19))
            rec[mk] = {"hits": cnt, "n": len(ng19), "rate_pct": round(100 * rate, 1), "ci95_pct": [round(100 * lo, 1), round(100 * hi, 1)]}
        out["methods"][k] = rec
        print(f"[NG-19 OOD] {k:22s}: Top1<=5A={rec['top1_5A']['rate_pct']:5.1f}% ({v['top1_5A']}/19) | Top3<=5A={rec['top3_5A']['rate_pct']:5.1f}% | Top5<=5A={rec['top5_5A']['rate_pct']:5.1f}%")
    return out


if __name__ == "__main__":
    p_sol = json.load(open(os.path.join(OUT_DIR, "ng19_preds_solaris.json")))
    p_glu = json.load(open(os.path.join(OUT_DIR, "ng19_preds_gluon.json")))
    remote_preds = {**p_sol, **p_glu}
    part_path = os.path.join(OUT_DIR, "rev_fig5_partial_atlas_fpocket.json")
    if os.path.exists(part_path):
        part = json.load(open(part_path))
        atlas_res = part["atlas_55"]
        fp_cache = part["fpocket_ng19"]
    else:
        atlas_res = eval_atlas_55()
        fp_cache = None
    res = {
        "atlas_55_superfamily_out": atlas_res,
        "ng19_external_gpcr_ood": eval_ng19_external(remote_preds, fp_cache=fp_cache),
    }
    out_path = os.path.join(OUT_DIR, "rev_fig5_structure_recovery.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved", out_path)
