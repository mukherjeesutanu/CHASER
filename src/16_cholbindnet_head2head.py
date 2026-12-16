"""Direct head-to-head benchmark of CHASER against CholBindNet (Hernandez et al., Commun. Chem. 2026)
using CholBindNet's official trained GNN, GCN, and GAT model ensembles (5 experiments x 50 bins each = 750 models).

Evaluates three complementary regimes:
1. Implementation Verification: verifies our subgraph featurizer + PyTorch/PyG loader against
   CholBindNet Figure 8 reference scores on TestEvaluationFiles (6AWO, 7RM5, 7SK3).
2. Native Crystal-CLR 5.0 A Classification (CholBindNet's intended mode):
   scores all crystal CLR sites (closest-to-centroid and per-site) across our 19 strictly non-GPCR
   structures (NG-19), CB1 (7FEE), and SERT (7LIA/5I6X), checking overlap with CholBindNet's test set.
3. Blind De Novo Pocket Reranking (fpocket -> CholBindNet vs. 1D Sequence-Only CHASER):
   strips all HETATMs, runs apo fpocket cavity detection on NG-19 (19 PDBs), 55 Class A GPCRs,
   CB1 (7FEE), and SERT (7LIA), and evaluates whether Chol-GNN / Chol-GCN / Chol-GAT recover
   native cholesterol sites when crystal ligand coordinates are withheld.
4. Archives verified Figure 8 comparator CSV metrics from LynaLuo-Lab/CholBindNet.
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import glob
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CBN_REPO = "/tmp/CholBindNet_repo"
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
NG_PDB_DIR = os.path.join(DATA_DIR, "nongpcr_pdb")
ATLAS_DIR = os.path.join(DATA_DIR, "atlas")

# Exact atom type vocabulary from FilterAtomsGraphs.py (36 subtypes + UNKNOWN = 37)
BIGGEST_SET = [
    "C", "CA", "CB", "CD", "CD1", "CD2", "CE", "CE1", "CE2", "CE3",
    "CG", "CG1", "CG2", "CH2", "CZ", "CZ2", "CZ3",
    "O", "OH", "OD1", "OD2", "OE1", "OE2", "OG", "OG1",
    "N", "NE", "NE1", "NE2", "ND1", "ND2", "NZ", "NH1", "NH2",
    "SD", "SG",
    "UNKNOWN",
]
ATOM_TO_IDX = {a: i for i, a in enumerate(BIGGEST_SET)}


class GAT(torch.nn.Module):
    def __init__(self, in_channels=37, out_channels=32, dropout_p=0.1):
        super().__init__()
        self.gat = GATConv(in_channels, out_channels, heads=1, concat=True, edge_dim=1)
        self.pool = global_mean_pool
        self.dropout = nn.Dropout(p=dropout_p)
        self.norm = nn.BatchNorm1d(out_channels)
        self.linear = torch.nn.Linear(out_channels, 1)

    def forward(self, x, edge_index, edge_attr, batch):
        out, attn_weights = self.gat(x, edge_index, edge_attr, return_attention_weights=True)
        out = self.dropout(out)
        out = self.pool(out, batch)
        out = self.norm(out)
        out = self.dropout(out)
        out = self.linear(out)
        return out, attn_weights


class GCN(nn.Module):
    def __init__(self, input_dim=37):
        super().__init__()
        self.conv1 = GCNConv(input_dim, 32)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = GCNConv(32, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = GCNConv(64, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.dropout_gcn = nn.Dropout(0.2)
        self.dropout = nn.Dropout(0.6)
        self.fc1 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, data):
        x, edge_index, edge_weight, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = self.dropout_gcn(F.relu(self.bn1(self.conv1(x, edge_index, edge_weight))))
        x = self.dropout_gcn(F.relu(self.bn2(self.conv2(x, edge_index, edge_weight))))
        x = self.dropout_gcn(F.relu(self.bn3(self.conv3(x, edge_index, edge_weight))))
        x = global_mean_pool(x, batch)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.out(x)


class CNN2D(nn.Module):
    def __init__(self, input_channels=1):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(input_channels, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Sequential(nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.pool3 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 4 * 18, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.flatten(x)
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.fc2(x)


def read_spy_thresholds(csv_path):
    with open(csv_path) as f:
        vals = [float(r["average_score"]) for r in csv.DictReader(f)]
    arr = np.array(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "q25": float(np.quantile(arr, 0.25)),
        "q50": float(np.quantile(arr, 0.50)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def spy_minmax_label(score, spy):
    if score < spy["min"]:
        return "StrongNegative"
    if score < spy["mean"]:
        return "PseudoNegative"
    if score < spy["max"]:
        return "PseudoPositive"
    return "StrongPositive"


def load_cholbindnet_models(device):
    """Load all 250 models per architecture (5 experiments x 50 bins)."""
    bundle = {"GAT": [], "GCN": [], "GNN": []}
    for exp in range(1, 6):
        gat_ms = []
        for i in range(1, 51):
            m = GAT(37, 32).to(device)
            p = os.path.join(CBN_REPO, "GAT_Model", f"GATModels-5A_exp{exp}v2", "Models", f"model_bin_{i}.pth")
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            m.eval()
            gat_ms.append(m)
        gat_spy = read_spy_thresholds(os.path.join(CBN_REPO, "GAT_Model", f"GATModels-5A_exp{exp}v2", "NewResults", "SpyCaptureRates.csv"))
        bundle["GAT"].append((gat_ms, gat_spy))

        gcn_ms = []
        for i in range(1, 51):
            m = GCN(37).to(device)
            p = os.path.join(CBN_REPO, "GCN_Model", f"GCN-5A_Exp{exp}", "Models", f"model_bin_{i}.pth")
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            m.eval()
            gcn_ms.append(m)
        gcn_spy = read_spy_thresholds(os.path.join(CBN_REPO, "GCN_Model", f"GCN-5A_Exp{exp}", "Results", "SpyCaptureRates.csv"))
        bundle["GCN"].append((gcn_ms, gcn_spy))

        gnn_ms = []
        for i in range(1, 51):
            m = CNN2D(1).to(device)
            p = os.path.join(CBN_REPO, "GNN_Model", f"GNN-5A_Exp{exp}", "Models", f"model_bin_{i}.pth")
            sd = torch.load(p, map_location=device, weights_only=True)
            # Saved via nn.DataParallel -> strip 'module.' prefix for clean single-device inference
            sd_clean = {k.replace("module.", "", 1): v for k, v in sd.items()}
            m.load_state_dict(sd_clean)
            m.eval()
            gnn_ms.append(m)
        gnn_spy = read_spy_thresholds(os.path.join(CBN_REPO, "GNN_Model", f"GNN-5A_Exp{exp}", "NewResults", "SpyCaptureRates.csv"))
        bundle["GNN"].append((gnn_ms, gnn_spy))
    return bundle


def parse_heavy_pdb(pdb_path):
    """Parse protein heavy ATOMs and all CLR HETATMs matching FilterAtomsGraphs.py."""
    prot_atoms = []  # (idx, atom_name, resname, chain, resid, x, y, z)
    clr_by_key = defaultdict(list)  # (chain, resid) -> [(x,y,z), ...]
    with open(pdb_path) as f:
        for idx, line in enumerate(f):
            rec = line[:6].strip()
            if rec == "ATOM":
                aname = line[12:16].strip()
                if aname.startswith("H"):
                    continue
                rname = line[17:20].strip()
                ch = line[21].strip() or " "
                rid = line[22:26].strip()
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                prot_atoms.append((idx, aname, rname, ch, rid, x, y, z))
            elif rec == "HETATM" and line[17:20].strip() == "CLR":
                ch = line[21].strip() or " "
                rid = line[22:26].strip()
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                clr_by_key[(ch, rid)].append([x, y, z])
    return prot_atoms, {k: np.array(v, dtype=np.float64) for k, v in clr_by_key.items()}


def featurize_subgraph(sub_atoms, max_atoms=150):
    """Build exact CholBindNet GAT/GCN graph and GNN combined matrix from protein heavy-atom list."""
    n = len(sub_atoms)
    if n == 0:
        return None
    coords = np.array([[a[5], a[6], a[7]] for a in sub_atoms], dtype=np.float64)
    onehot = np.zeros((n, len(BIGGEST_SET)), dtype=np.float32)
    for i, a in enumerate(sub_atoms):
        onehot[i, ATOM_TO_IDX.get(a[1], ATOM_TO_IDX["UNKNOWN"])] = 1.0

    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=-1))
    with np.errstate(divide="ignore"):
        inv_d = 1.0 / dists
    np.fill_diagonal(inv_d, 1.0)
    inv_d = np.minimum(inv_d, 1.0).astype(np.float32)

    # PyG Data for GAT (row-normalized adj) and GCN (unnormalized inv_d)
    adj_gat = inv_d / (inv_d.sum(axis=1, keepdims=True) + 1e-8)
    r_g, c_g = np.nonzero(adj_gat > 0)
    data_gat = Data(
        x=torch.from_numpy(onehot),
        edge_index=torch.tensor(np.vstack([r_g, c_g]), dtype=torch.long),
        edge_attr=torch.tensor(adj_gat[r_g, c_g], dtype=torch.float32),
    )

    r_c, c_c = np.nonzero(inv_d > 0)
    data_gcn = Data(
        x=torch.from_numpy(onehot),
        edge_index=torch.tensor(np.vstack([r_c, c_c]), dtype=torch.long),
        edge_attr=torch.tensor(inv_d[r_c, c_c], dtype=torch.float32),
    )

    gnn_mat = None
    if n <= max_atoms:
        comb = inv_d @ onehot
        cmin, cmax = comb.min(), comb.max()
        if cmax > cmin:
            comb = (comb - cmin) / (cmax - cmin)
        else:
            comb = np.zeros_like(comb)
        gnn_mat = np.pad(comb, ((0, max_atoms - n), (0, 0)), mode="constant").astype(np.float32)

    return {"n_atoms": n, "gat": data_gat, "gcn": data_gcn, "gnn": gnn_mat}


@torch.no_grad()
def score_features_batched(feat_list, bundle, device, batch_size=1024):
    """Score a list of featurized subgraphs under GAT, GCN, and GNN across all 5 experiments x 50 bins."""
    n = len(feat_list)
    if n == 0:
        return []
    results = [{"n_atoms": f["n_atoms"]} for f in feat_list]

    # 1. GAT & GCN (handle any n_atoms, though record if >150)
    for arch, key in [("GAT", "gat"), ("GCN", "gcn")]:
        exp_scores = np.zeros((5, n), dtype=np.float64)
        exp_labels = []
        for s in range(0, n, batch_size):
            batch_data = Batch.from_data_list([f[key] for f in feat_list[s : s + batch_size]]).to(device)
            for e_idx, (models, _) in enumerate(bundle[arch]):
                probs_bins = []
                for m in models:
                    out = m(batch_data.x, batch_data.edge_index, batch_data.edge_attr, batch_data.batch)[0] if arch == "GAT" else m(batch_data)
                    probs_bins.append(torch.sigmoid(out.squeeze(-1)).cpu().numpy())
                exp_scores[e_idx, s : s + batch_size] = np.mean(probs_bins, axis=0)
        for i in range(n):
            per_exp = exp_scores[:, i].tolist()
            mean_all = float(np.mean(per_exp))
            spy_hits = sum(spy_minmax_label(per_exp[e], bundle[arch][e][1]) in ("PseudoPositive", "StrongPositive") for e in range(5))
            results[i][arch] = {
                "exp_scores": [round(x, 6) for x in per_exp],
                "mean_score": round(mean_all, 6),
                "pos_exp_count": int(sum(x >= 0.5 for x in per_exp)),
                "pos_mean": bool(mean_all >= 0.5),
                "spy_pos_exp_count": int(spy_hits),
            }

    # 2. GNN (CNN2D requires n_atoms <= 150)
    valid_idx = [i for i, f in enumerate(feat_list) if f["gnn"] is not None]
    exp_gnn = np.full((5, n), np.nan, dtype=np.float64)
    if valid_idx:
        for s in range(0, len(valid_idx), batch_size):
            idxs = valid_idx[s : s + batch_size]
            x_t = torch.tensor(np.stack([feat_list[j]["gnn"] for j in idxs]), dtype=torch.float32).unsqueeze(1).to(device)
            for e_idx, (models, _) in enumerate(bundle["GNN"]):
                probs_bins = []
                for m in models:
                    out = m(x_t).squeeze(-1)
                    probs_bins.append(torch.sigmoid(out).cpu().numpy())
                mean_batch = np.mean(probs_bins, axis=0)
                for local_j, orig_j in enumerate(idxs):
                    exp_gnn[e_idx, orig_j] = float(mean_batch[local_j])

    for i in range(n):
        if feat_list[i]["gnn"] is None:
            results[i]["GNN"] = None
        else:
            per_exp = exp_gnn[:, i].tolist()
            mean_all = float(np.mean(per_exp))
            spy_hits = sum(spy_minmax_label(per_exp[e], bundle["GNN"][e][1]) in ("PseudoPositive", "StrongPositive") for e in range(5))
            results[i]["GNN"] = {
                "exp_scores": [round(x, 6) for x in per_exp],
                "mean_score": round(mean_all, 6),
                "pos_exp_count": int(sum(x >= 0.5 for x in per_exp)),
                "pos_mean": bool(mean_all >= 0.5),
                "spy_pos_exp_count": int(spy_hits),
            }
    return results


def filter_atoms_around_points(prot_atoms, query_xyz, radius=5.0):
    pxyz = np.array([[a[5], a[6], a[7]] for a in prot_atoms], dtype=np.float64)
    d2 = np.min(np.sum((pxyz[:, None, :] - query_xyz[None, :, :]) ** 2, axis=-1), axis=1)
    return [prot_atoms[i] for i in np.where(d2 <= radius ** 2)[0]]


def verify_against_fig8(bundle, device):
    """Cross-check our graph builder + inference vs CholBindNet's Figure 8 Exp1 CSVs on 6AWO, 7RM5, 7SK3."""
    ref = {}
    for arch in ["GAT", "GCN", "GNN"]:
        fn = os.path.join(CBN_REPO, "Figure_Data", "Figure_8", f"{arch}_Exp1_ExternalPositives_scores.csv")
        with open(fn) as f:
            for r in csv.DictReader(f):
                pid = os.path.basename(r["filename"])[:4]
                if pid in ("6AWO", "7RM5", "7SK3"):
                    ref[(arch, pid)] = (float(r["average_score"]), int(r["number_atoms"]))

    feats = []
    pids = ["6AWO", "7RM5", "7SK3"]
    for pid in pids:
        pdb_path = os.path.join(CBN_REPO, "TestEvaluationFiles", f"{pid}.pdb")
        prot_atoms, clr_map = parse_heavy_pdb(pdb_path)
        centroid = np.mean([[a[5], a[6], a[7]] for a in prot_atoms], axis=0)
        best_k = min(clr_map.keys(), key=lambda k: np.linalg.norm(centroid - clr_map[k].mean(axis=0)))
        sub = filter_atoms_around_points(prot_atoms, clr_map[best_k], radius=5.0)
        feats.append(featurize_subgraph(sub))

    scored = score_features_batched(feats, bundle, device)
    diffs = []
    report = {}
    for pid, sc in zip(pids, scored):
        report[pid] = {"n_atoms": sc["n_atoms"]}
        for arch in ["GAT", "GCN", "GNN"]:
            got = sc[arch]["exp_scores"][0]
            exp_val, exp_n = ref[(arch, pid)]
            diff = abs(got - exp_val)
            diffs.append(diff)
            report[pid][arch] = {"got_exp1": got, "ref_exp1": exp_val, "abs_diff": round(diff, 6), "n_atoms_ref": exp_n}
    max_diff = max(diffs)
    print(f"[Verify TestEval vs Fig 8 Exp1] max |diff| across 6AWO/7RM5/7SK3 x (GAT,GCN,GNN) = {max_diff:.6f}")
    return {"max_abs_diff": round(max_diff, 6), "cases": report}


def run_fpocket_subgraphs(pdb_path):
    """Run fpocket on ligand-stripped protein ATOM records; return list of pocket heavy-atom tuples & coords."""
    atom_lines = [l for l in open(pdb_path) if l.startswith("ATOM  ")]
    if not atom_lines:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        in_pdb = os.path.join(tmp, "prot.pdb")
        with open(in_pdb, "w") as f:
            f.write("".join(atom_lines))
        subprocess.run(["fpocket", "-f", in_pdb], cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        pdir = os.path.join(tmp, "prot_out", "pockets")
        if not os.path.isdir(pdir):
            return []
        p_files = []
        for fn in os.listdir(pdir):
            m = re.match(r"pocket(\d+)_atm\.pdb$", fn)
            if m:
                p_files.append((int(m.group(1)), os.path.join(pdir, fn)))
        p_files.sort(key=lambda x: x[0])
        pockets = []
        for rank, path in p_files:
            atoms = []
            for idx, l in enumerate(open(path)):
                if l.startswith("ATOM  "):
                    aname = l[12:16].strip()
                    if aname.startswith("H"):
                        continue
                    rname = l[17:20].strip()
                    ch = l[21].strip() or " "
                    rid = l[22:26].strip()
                    x, y, z = float(l[30:38]), float(l[38:46]), float(l[46:54])
                    atoms.append((idx, aname, rname, ch, rid, x, y, z))
            if atoms:
                coords = np.array([[a[5], a[6], a[7]] for a in atoms], dtype=np.float64)
                pockets.append({"rank": rank, "atoms": atoms, "coords": coords})
        return pockets


def wilson_ci(k, n, z=1.95996):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return (max(0.0, ctr - hw), min(1.0, ctr + hw))


def auroc_exact(y_true, y_score):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    cmp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    return float(cmp.mean())


def summarize_fig8_csvs():
    """Exact published numbers from LynaLuo-Lab/CholBindNet Figure_Data/Figure_8 CSVs."""
    f8 = os.path.join(CBN_REPO, "Figure_Data", "Figure_8")
    out = {}
    for arch in ["GNN", "3DCNN", "GCN", "GAT"]:
        thr_rates, mm_rates = [], []
        for e in range(1, 6):
            fn = os.path.join(f8, f"{arch}_Exp{e}_ExternalPositives_{'labeled' if arch == '3DCNN' else 'scores'}.csv")
            with open(fn) as f:
                rows = list(csv.DictReader(f))
            thr_rates.append(100.0 * sum(x["threshold_label"] == "Positive" for x in rows) / len(rows))
            mm_rates.append(100.0 * sum(x["min_max_label"] != "Negative" for x in rows) / len(rows))
        out[f"Chol_{arch}"] = {
            "n_external": len(rows),
            "protocol": "5A known crystal-CLR pocket classification",
            "thr05_mean_pct": round(statistics.mean(thr_rates), 1),
            "thr05_sd_pct": round(statistics.stdev(thr_rates), 1),
            "thr05_per_exp_pct": [round(x, 1) for x in thr_rates],
            "spy_pos_mean_pct": round(statistics.mean(mm_rates), 1),
        }

    with open(os.path.join(f8, "af3_results.csv")) as f:
        af3 = list(csv.DictReader(f))
    out["AlphaFold3"] = {
        "n_external": len(af3),
        "best_min_dist_le5A_pct": round(100.0 * sum(float(r["best_min_atom_distance_A"]) <= 5.0 for r in af3 if r["best_min_atom_distance_A"]) / len(af3), 1),
        "best_center_dist_le5A_pct": round(100.0 * sum(float(r["best_center_distance_A"]) <= 5.0 for r in af3 if r["best_center_distance_A"]) / len(af3), 1),
    }

    with open(os.path.join(f8, "p2rank.csv")) as f:
        p2r = list(csv.DictReader(f))
    ft_any = [100.0 * sum(r[f"p2r_ft{i}_pocket_name"] not in ("", "not found") and float(r[f"p2r_ft{i}_distance_A"]) <= 5.0 for r in p2r) / len(p2r) for i in range(1, 6)]
    ft_top3 = [100.0 * sum(bool(r[f"p2r_ft{i}_pocket_rank"]) and float(r[f"p2r_ft{i}_pocket_rank"]) <= 3.0 and float(r[f"p2r_ft{i}_distance_A"]) <= 5.0 for r in p2r) / len(p2r) for i in range(1, 6)]
    out["P2Rank"] = {
        "n_sites": len(p2r),
        "regular_any_pocket_le5A_pct": round(100.0 * sum(r["p2r_reg_pocket_name"] not in ("", "not found") and float(r["p2r_reg_distance_A"]) <= 5.0 for r in p2r) / len(p2r), 1),
        "regular_top3_le5A_pct": round(100.0 * sum(bool(r["p2r_reg_pocket_rank"]) and float(r["p2r_reg_pocket_rank"]) <= 3.0 and float(r["p2r_reg_distance_A"]) <= 5.0 for r in p2r) / len(p2r), 1),
        "regular_top5_le5A_pct": round(100.0 * sum(bool(r["p2r_reg_pocket_rank"]) and float(r["p2r_reg_pocket_rank"]) <= 5.0 and float(r["p2r_reg_distance_A"]) <= 5.0 for r in p2r) / len(p2r), 1),
        "finetuned_any_pocket_mean_pct": round(statistics.mean(ft_any), 1),
        "finetuned_top3_mean_pct": round(statistics.mean(ft_top3), 1),
    }

    with open(os.path.join(f8, "chai1_folder_centroid_distances.csv")) as f:
        ch = list(csv.DictReader(f))
    out["Chai_1"] = {
        "n_external_subset": len(ch),
        "within_5A_pct": round(100.0 * sum(r["within_5A"] == "True" for r in ch) / len(ch), 1),
        "within_10A_pct": round(100.0 * sum(r["within_10A"] == "True" for r in ch) / len(ch), 1),
        "paper_reported_pct": 13.0,
    }

    with open(os.path.join(f8, "diffdock_perchain_folder_distances.csv")) as f:
        dd = list(csv.DictReader(f))
    out["DiffDock"] = {
        "n_pose_rows": len(dd),
        "paper_reported_n57_pct": 5.3,
        "per_chain_site_le5A_pct": round(100.0 * sum(r["within_5A"] == "True" for r in dd) / len(dd), 1),
    }
    out["LABind"] = {"paper_reported_singlechain_n5_pct": 20.0}
    return out


def eval_native_clr(bundle, device):
    """Evaluate Chol-GNN, Chol-GCN, and Chol-GAT on native crystal CLR sites in NG-19, CB1 (7FEE), and SERT (7LIA)."""
    cbn_test_pdbs = {os.path.basename(p)[:4].upper() for p in glob.glob(os.path.join(CBN_REPO, "TestEvaluationFiles", "*.pdb"))}
    with open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")) as f:
        ng_all = json.load(f)
    strict_ng = [r for r in ng_all if not r.get("is_gpcr", False)]

    ng_closest_feats, ng_closest_meta = [], []
    ng_all_feats, ng_all_meta = [], []
    pdb_overlap = {}

    for rec in strict_ng:
        pids = [p.strip().upper() for p in rec["pdb_id"].split(",")]
        overlap_here = [p for p in pids if p in cbn_test_pdbs]
        # Gather CLR sites across constituent PDBs (deduplicate by PDB)
        site_candidates = []
        closest_pick = None
        for pid in pids:
            pp = os.path.join(NG_PDB_DIR, f"{pid}.pdb")
            if not os.path.exists(pp):
                continue
            prot_atoms, clr_map = parse_heavy_pdb(pp)
            if not prot_atoms or not clr_map:
                continue
            centroid = np.mean([[a[5], a[6], a[7]] for a in prot_atoms], axis=0)
            for clr_key, clr_xyz in sorted(clr_map.items()):
                dist_ctr = float(np.linalg.norm(centroid - clr_xyz.mean(axis=0)))
                sub = filter_atoms_around_points(prot_atoms, clr_xyz, radius=5.0)
                if not sub:
                    continue
                feat = featurize_subgraph(sub)
                meta = {
                    "uniprot_id": rec["uniprot_id"],
                    "name": rec["name"],
                    "pdb_id": pid,
                    "clr_key": f"{clr_key[0]}:{clr_key[1]}",
                    "n_atoms": feat["n_atoms"],
                    "in_cbn_testeval": pid in cbn_test_pdbs,
                    "dist_to_centroid": round(dist_ctr, 2),
                }
                site_candidates.append((dist_ctr, feat, meta))
                ng_all_feats.append(feat)
                ng_all_meta.append(meta)
        if site_candidates:
            site_candidates.sort(key=lambda x: x[0])
            closest_pick = site_candidates[0]
            ng_closest_feats.append(closest_pick[1])
            ng_closest_meta.append(closest_pick[2])
        pdb_overlap[rec["uniprot_id"]] = {"pids": pids, "in_cbn_testeval": overlap_here, "n_clr_sites_found": len(site_candidates)}

    sc_closest = score_features_batched(ng_closest_feats, bundle, device)
    sc_all = score_features_batched(ng_all_feats, bundle, device)

    # Summarize NG-19 native CLR
    def summarize_sites(scores, metas):
        summary = {"n_entries": len(metas), "skipped_gt150_gnn": sum(1 for s in scores if s["GNN"] is None)}
        for arch in ["GNN", "GCN", "GAT"]:
            valid = [(s[arch], m) for s, m in zip(scores, metas) if s[arch] is not None]
            if not valid:
                continue
            # CholBindNet threshold>=0.5 per experiment, averaged over 5 experiments (Fig. 8 metric)
            exp_rates = [100.0 * sum(1 for v, _ in valid if v["exp_scores"][e] >= 0.5) / len(valid) for e in range(5)]
            mean_pos = sum(1 for v, _ in valid if v["pos_mean"])
            spy_rates = [100.0 * v["spy_pos_exp_count"] / 5.0 for v, _ in valid]
            summary[arch] = {
                "n_evaluated": len(valid),
                "mean_score": round(float(np.mean([v["mean_score"] for v, _ in valid])), 4),
                "thr05_exp_mean_pct": round(float(np.mean(exp_rates)), 1),
                "thr05_exp_sd_pct": round(float(np.std(exp_rates, ddof=1)), 1),
                "ensemble_mean_ge05_hits": int(mean_pos),
                "ensemble_mean_ge05_pct": round(100.0 * mean_pos / len(valid), 1),
                "spy_pos_mean_pct": round(float(np.mean(spy_rates)), 1),
            }
            # Strictly novel subset (not in CholBindNet TestEvaluationFiles)
            nov = [(v, m) for v, m in valid if not m["in_cbn_testeval"]]
            if nov:
                nov_rates = [100.0 * sum(1 for v, _ in nov if v["exp_scores"][e] >= 0.5) / len(nov) for e in range(5)]
                summary[arch]["strict_nonoverlap"] = {
                    "n_evaluated": len(nov),
                    "thr05_exp_mean_pct": round(float(np.mean(nov_rates)), 1),
                    "ensemble_mean_ge05_pct": round(100.0 * sum(1 for v, _ in nov if v["pos_mean"]) / len(nov), 1),
                }
        return summary

    # Per-protein recovery across ALL crystal CLR sites (PDB passes if >=1 native CLR scores >=0.5)
    by_uid = defaultdict(list)
    for sc, mt in zip(sc_all, ng_all_meta):
        by_uid[mt["uniprot_id"]].append((sc, mt))
    per_prot_any = {}
    for arch in ["GNN", "GCN", "GAT"]:
        hits, denom = 0, 0
        for uid, lst in by_uid.items():
            valid = [x[0][arch] for x in lst if x[0][arch] is not None]
            if not valid:
                continue
            denom += 1
            if any(v["pos_mean"] for v in valid):
                hits += 1
        per_prot_any[arch] = {"hits": hits, "n_proteins": denom, "rate_pct": round(100.0 * hits / max(denom, 1), 1)}

    # Also evaluate CB1 (7FEE) and SERT (7LIA, 5I6X) crystal CLR sites
    case_studies = {}
    for cname, pp in [
        ("CB1_7FEE", os.path.join(DATA_DIR, "champ_7fee", "7FEE_rcsb.pdb")),
        ("SERT_7LIA", os.path.join(DATA_DIR, "sert", "7LIA.pdb")),
        ("SERT_5I6X", os.path.join(DATA_DIR, "sert", "5I6X.pdb")),
    ]:
        if not os.path.exists(pp):
            continue
        prot_atoms, clr_map = parse_heavy_pdb(pp)
        c_feats, c_meta = [], []
        for clr_key, clr_xyz in sorted(clr_map.items()):
            sub = filter_atoms_around_points(prot_atoms, clr_xyz, radius=5.0)
            feat = featurize_subgraph(sub)
            c_feats.append(feat)
            c_meta.append({"clr_key": f"{clr_key[0]}:{clr_key[1]}", "n_atoms": feat["n_atoms"]})
        c_scores = score_features_batched(c_feats, bundle, device)
        case_studies[cname] = [{**m, **{a: s[a] for a in ["GNN", "GCN", "GAT"]}} for m, s in zip(c_meta, c_scores)]

    return {
        "overlap_summary": pdb_overlap,
        "ng19_closest_clr_per_protein": summarize_sites(sc_closest, ng_closest_meta),
        "ng19_all_crystal_clr_sites": summarize_sites(sc_all, ng_all_meta),
        "ng19_per_protein_any_clr_ge05": per_prot_any,
        "ng19_per_site_details": [{**m, **{a: s[a] for a in ["GNN", "GCN", "GAT"]}} for m, s in zip(ng_all_meta, sc_all)],
        "case_studies_native_clr": case_studies,
    }


def min_dist_pts(a_xyz, b_xyz):
    d2 = np.sum((a_xyz[:, None, :] - b_xyz[None, :, :]) ** 2, axis=-1)
    return float(np.sqrt(d2.min()))


def eval_blind_fpocket_rerank(bundle, device):
    """Run blind apo fpocket + CholBindNet cavity scoring on NG-19 (n=19), CB1 7FEE, SERT 7LIA, and 55 Atlas GPCRs."""
    # 1. NG-19 blind fpocket + CholBindNet
    with open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json")) as f:
        ng_all = json.load(f)
    strict_ng = [r for r in ng_all if not r.get("is_gpcr", False)]

    ng_pocket_feats = []
    ng_pocket_meta = []
    ng_proteins_pockets = defaultdict(list)

    # Run fpocket in parallel across NG-19 proteins
    ng_items = []
    for rec in strict_ng:
        pids = [p.strip().upper() for p in rec["pdb_id"].split(",")]
        clr_xyz_list = []
        first_pdb = None
        for pid in pids:
            pp = os.path.join(NG_PDB_DIR, f"{pid}.pdb")
            if not os.path.exists(pp):
                continue
            if first_pdb is None:
                first_pdb = pp
            _, cmap = parse_heavy_pdb(pp)
            for v in cmap.values():
                clr_xyz_list.append(v)
        ng_items.append((rec, first_pdb, np.vstack(clr_xyz_list)))

    with ProcessPoolExecutor(max_workers=8) as ex:
        ng_pockets_all = list(ex.map(run_fpocket_subgraphs, [it[1] for it in ng_items]))

    for (rec, first_pdb, clr_all), pockets in zip(ng_items, ng_pockets_all):
        for pk in pockets:
            d_clr = min_dist_pts(pk["coords"], clr_all)
            feat = featurize_subgraph(pk["atoms"])
            idx = len(ng_pocket_feats)
            ng_pocket_feats.append(feat)
            ng_pocket_meta.append({
                "uniprot_id": rec["uniprot_id"],
                "pdb_id": os.path.basename(first_pdb)[:4],
                "fpocket_rank": pk["rank"],
                "dist_to_clr": round(d_clr, 3),
                "is_hit_5A": bool(d_clr <= 5.0),
                "n_atoms": feat["n_atoms"],
            })
            ng_proteins_pockets[rec["uniprot_id"]].append(idx)

    print(f"Scoring {len(ng_pocket_feats)} NG-19 fpocket subgraphs...", flush=True)
    ng_scores = score_features_batched(ng_pocket_feats, bundle, device)
    ng_blind_summary = _summarize_blind_rerank("NG-19 (19 non-GPCR crystal CLR)", ng_proteins_pockets, ng_pocket_meta, ng_scores, n_total=len(strict_ng))

    # 2. 55 Class A GPCRs blind fpocket + CholBindNet
    with open(os.path.join(OUT_DIR, "atlas_dataset.json")) as f:
        atlas = json.load(f)

    at_pocket_feats = []
    at_pocket_meta = []
    at_proteins_pockets = defaultdict(list)
    at_pdbs = [os.path.join(ATLAS_DIR, rec["pdb_id"], f"{rec['pdb_id']}_aa.pdb") for rec in atlas]
    print(f"Running fpocket in parallel across {len(at_pdbs)} Atlas GPCRs...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        at_pockets_all = list(ex.map(run_fpocket_subgraphs, at_pdbs))

    for rec, pp, pockets in zip(atlas, at_pdbs, at_pockets_all):
        res_coords = defaultdict(list)
        for l in open(pp):
            if l.startswith("ATOM  "):
                rid = int(l[22:26])
                res_coords[rid].append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        hs_pts = [np.array(res_coords[rec["resids"][i]], dtype=np.float64) for i, lb in enumerate(rec["labels"]) if lb == 1 and rec["resids"][i] in res_coords]
        hs_xyz = np.vstack(hs_pts)
        for pk in pockets:
            d_hs = min_dist_pts(pk["coords"], hs_xyz)
            feat = featurize_subgraph(pk["atoms"])
            idx = len(at_pocket_feats)
            at_pocket_feats.append(feat)
            at_pocket_meta.append({
                "pdb_id": rec["pdb_id"],
                "fpocket_rank": pk["rank"],
                "dist_to_hotspot": round(d_hs, 3),
                "is_hit_5A": bool(d_hs <= 5.0),
                "n_atoms": feat["n_atoms"],
            })
            at_proteins_pockets[rec["pdb_id"]].append(idx)

    print(f"Scoring {len(at_pocket_feats)} Atlas 55 fpocket subgraphs...", flush=True)
    at_scores = score_features_batched(at_pocket_feats, bundle, device)
    at_blind_summary = _summarize_blind_rerank("Atlas 55 GPCRs (CHAMP MD)", at_proteins_pockets, at_pocket_meta, at_scores, n_total=len(atlas))

    # 3. 7FEE CB1 and 7LIA SERT blind fpocket + CholBindNet
    controls_blind = {}
    with open(os.path.join(OUT_DIR, "champ_7fee.json")) as f:
        c7 = json.load(f)
    # Use 7FEE_rcsb heavy ATOM coords of CHAMP hotspots (positive labels)
    # Build mapping from 7FEE_rcsb sequence residues (chain A) or 7FEE CLR + CHAMP hotspots via champ_7fee PDB
    with open(os.path.join(OUT_DIR, "sert_benchmark.json")) as f:
        sb = json.load(f)

    for cname, pp in [
        ("CB1_7FEE", os.path.join(DATA_DIR, "champ_7fee", "7FEE_rcsb.pdb")),
        ("SERT_7LIA", os.path.join(DATA_DIR, "sert", "7LIA.pdb")),
    ]:
        _, cmap = parse_heavy_pdb(pp)
        clr_all = np.vstack(list(cmap.values()))
        pockets = run_fpocket_subgraphs(pp)
        pfeats = [featurize_subgraph(pk["atoms"]) for pk in pockets]
        pscores = score_features_batched(pfeats, bundle, device)
        rows = []
        for pk, sc in zip(pockets, pscores):
            d_clr = min_dist_pts(pk["coords"], clr_all)
            rows.append({
                "fpocket_rank": pk["rank"],
                "n_atoms": pk["atoms"].__len__(),
                "dist_to_clr": round(d_clr, 2),
                "is_hit_5A": bool(d_clr <= 5.0),
                "GNN_score": sc["GNN"]["mean_score"] if sc["GNN"] else None,
                "GCN_score": sc["GCN"]["mean_score"],
                "GAT_score": sc["GAT"]["mean_score"],
            })
        controls_blind[cname] = {
            "n_fpocket_pockets": len(rows),
            "n_clr_hit_pockets": sum(1 for r in rows if r["is_hit_5A"]),
            "fpocket_top1_clr_hit": bool(rows and rows[0]["is_hit_5A"]),
            "gnn_top1_clr_hit": bool([r for r in rows if r["GNN_score"] is not None] and max([r for r in rows if r["GNN_score"] is not None], key=lambda x: x["GNN_score"])["is_hit_5A"]),
            "gcn_top1_clr_hit": bool(rows and max(rows, key=lambda x: x["GCN_score"])["is_hit_5A"]),
            "gat_top1_clr_hit": bool(rows and max(rows, key=lambda x: x["GAT_score"])["is_hit_5A"]),
            "top_pockets_preview": rows[:8],
        }

    return {
        "ng19_blind_fpocket_rerank": ng_blind_summary,
        "atlas55_blind_fpocket_rerank": at_blind_summary,
        "controls_blind_fpocket": controls_blind,
    }


def _summarize_blind_rerank(tag, prot_map, metas, scores, n_total):
    out = {
        "n_structures": n_total,
        "total_fpocket_pockets": len(metas),
        "pockets_le150_atoms": sum(1 for m in metas if m["n_atoms"] <= 150),
        "true_hit_pockets_5A": sum(1 for m in metas if m["is_hit_5A"]),
        "methods": {},
    }

    # Baseline apo fpocket ranking
    fp_hits = {1: 0, 3: 0, 5: 0}
    for pid, idxs in prot_map.items():
        idxs_sorted = sorted(idxs, key=lambda i: metas[i]["fpocket_rank"])
        for k in (1, 3, 5):
            if any(metas[i]["is_hit_5A"] for i in idxs_sorted[:k]):
                fp_hits[k] += 1
    out["methods"]["fpocket_default"] = {
        f"top{k}_5A": {"hits": fp_hits[k], "n": n_total, "rate_pct": round(100.0 * fp_hits[k] / n_total, 1)} for k in (1, 3, 5)
    }

    # Reranking with each CholBindNet architecture
    y_true_all = [1 if m["is_hit_5A"] else 0 for m in metas]
    for arch in ["GNN", "GCN", "GAT"]:
        valid_pairs = [(scores[i][arch]["mean_score"], y_true_all[i], metas[i]["n_atoms"]) for i in range(len(metas)) if scores[i][arch] is not None]
        y_v = [p[1] for p in valid_pairs]
        s_v = [p[0] for p in valid_pairs]
        auc = auroc_exact(y_v, s_v)
        pos_s = [p[0] for p in valid_pairs if p[1] == 1]
        neg_s = [p[0] for p in valid_pairs if p[1] == 0]
        neg_fp_rate = 100.0 * sum(x >= 0.5 for x in neg_s) / len(neg_s) if neg_s else 0.0
        pos_tp_rate = 100.0 * sum(x >= 0.5 for x in pos_s) / len(pos_s) if pos_s else 0.0

        rerank_hits = {1: 0, 3: 0, 5: 0}
        for pid, idxs in prot_map.items():
            # Keep pockets valid for that model (note GNN skips >150 atoms; fallback rank puts them last)
            idxs_sorted = sorted(
                idxs,
                key=lambda i: (-(scores[i][arch]["mean_score"]) if scores[i][arch] is not None else 1e9, metas[i]["fpocket_rank"]),
            )
            for k in (1, 3, 5):
                if any(metas[i]["is_hit_5A"] for i in idxs_sorted[:k]):
                    rerank_hits[k] += 1
        rec = {
            f"top{k}_5A": {"hits": rerank_hits[k], "n": n_total, "rate_pct": round(100.0 * rerank_hits[k] / n_total, 1)} for k in (1, 3, 5)
        }
        rec["pocket_auroc"] = round(auc, 4) if auc is not None else None
        rec["n_pockets_scored"] = len(valid_pairs)
        rec["n_hit_pockets_scored"] = len(pos_s)
        rec["n_decoy_pockets_scored"] = len(neg_s)
        rec["hit_pocket_ge05_pct"] = round(pos_tp_rate, 1)
        rec["decoy_pocket_fp_ge05_pct"] = round(neg_fp_rate, 1)
        out["methods"][f"fpocket_plus_Chol_{arch}"] = rec
        print(
            f"[{tag}] {arch:4s}: Top1={rec['top1_5A']['rate_pct']:5.1f}% Top3={rec['top3_5A']['rate_pct']:5.1f}% "
            f"Top5={rec['top5_5A']['rate_pct']:5.1f}% | pocket AUC={rec['pocket_auroc']} | "
            f"hit>=0.5={pos_tp_rate:.1f}% vs decoy>=0.5={neg_fp_rate:.1f}%"
        )
    print(f"[{tag}] fpocket_default: Top1={out['methods']['fpocket_default']['top1_5A']['rate_pct']:5.1f}% Top3={out['methods']['fpocket_default']['top3_5A']['rate_pct']:5.1f}% Top5={out['methods']['fpocket_default']['top5_5A']['rate_pct']:5.1f}%")
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading 750 CholBindNet checkpoints onto {device}...")
    bundle = load_cholbindnet_models(device)

    verif = verify_against_fig8(bundle, device)
    fig8_csvs = summarize_fig8_csvs()
    native_clr = eval_native_clr(bundle, device)
    blind_fp = eval_blind_fpocket_rerank(bundle, device)

    payload = {
        "verification_vs_cholbindnet_fig8": verif,
        "published_cholbindnet_fig8_csvs": fig8_csvs,
        "direct_native_clr_evaluation": native_clr,
        "direct_blind_fpocket_rerank": blind_fp,
    }
    out_path = os.path.join(OUT_DIR, "rev_cholbindnet_head2head.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
