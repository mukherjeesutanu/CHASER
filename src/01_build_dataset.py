"""Build unified cholesterol-binding hotspot dataset from CHAMP, GPCRCholesterolAtlas, and SERT structures."""

import csv
import json
import os
import re
from collections import defaultdict
import requests

DATA_DIR = "/home/sutanu/projects/chol-hotspot-plm/data"
OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HSD": "H", "HSE": "H", "HSP": "H",
}


def parse_pdb_sequence(pdb_path, chain_filter=None):
    """Return ordered list of (resid, resname3, aa1) from ATOM records."""
    seen = {}
    order = []
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            chain = line[21]
            if chain_filter is not None and chain != chain_filter:
                continue
            resid = int(line[22:26])
            resn = line[17:20].strip()
            if (chain, resid) not in seen:
                seen[(chain, resid)] = resn
                order.append((chain, resid, resn, AA3TO1.get(resn, "X")))
    return order


def parse_atlas_family_map(index_html_path):
    """Extract PDB -> (superfamily, family, receptor) from GPCRCholesterolAtlas index.html."""
    text = open(index_html_path).read()
    m = re.search(r"const gpcrData = (\{.*?\n\]\});", text, re.S)
    if not m:
        raise RuntimeError("Could not find gpcrData in index.html")
    js_obj = m.group(1)
    # Convert JS object literal keys to valid JSON
    js_obj = re.sub(r'(\b(?:name|children|pdb)\b)\s*:', r'"\1":', js_obj)
    data = json.loads(js_obj)

    pdb_meta = {}

    def walk(node, path):
        if "pdb" in node:
            rec = node["name"]
            superfam = path[1] if len(path) > 1 else rec
            fam = path[2] if len(path) > 2 else rec
            for p in node["pdb"]:
                pdb_meta[p.lower()] = {
                    "superfamily": superfam,
                    "family": fam,
                    "receptor": rec,
                }
        for ch in node.get("children", []):
            walk(ch, path + [node["name"]])

    walk(data, [])
    return pdb_meta


def kmer_jaccard(seq1, seq2, k=4):
    """Fast k-mer Jaccard similarity as proxy for sequence relatedness."""
    s1 = {seq1[i:i+k] for i in range(len(seq1) - k + 1)}
    s2 = {seq2[i:i+k] for i in range(len(seq2) - k + 1)}
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def seq_identity_global(seq1, seq2):
    """Approximate global sequence identity using Bio.Align if available."""
    from Bio.Align import PairwiseAligner
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq1, seq2)[0]
    matches = sum(
        1 for (a_start, a_end), (b_start, b_end) in zip(aln.aligned[0], aln.aligned[1])
        for i in range(a_end - a_start)
        if seq1[a_start + i] == seq2[b_start + i]
    )
    return matches / max(len(seq1), len(seq2))


def build_atlas_dataset():
    atlas_dir = os.path.join(DATA_DIR, "atlas")
    pdb_meta = parse_atlas_family_map(os.path.join(atlas_dir, "index.html"))
    pdbs = sorted(
        d for d in os.listdir(atlas_dir)
        if os.path.isdir(os.path.join(atlas_dir, d))
        and os.path.exists(os.path.join(atlas_dir, d, f"{d}_aa.pdb"))
    )

    records = []
    for p in pdbs:
        aa_path = os.path.join(atlas_dir, p, f"{p}_aa.pdb")
        hs_path = os.path.join(atlas_dir, p, f"{p}_hot_spots.pdb")
        res_list = parse_pdb_sequence(aa_path)
        hs_resids = set()
        with open(hs_path) as f:
            for line in f:
                if line.startswith("ATOM") and line[17:20].strip() != "DUM":
                    hs_resids.add(int(line[22:26]))
        resids = [r[1] for r in res_list]
        resnames = [r[2] for r in res_list]
        seq = "".join(r[3] for r in res_list)
        labels = [1 if rid in hs_resids else 0 for rid in resids]
        meta = pdb_meta.get(p, {"superfamily": "Unknown", "family": "Unknown", "receptor": p})
        records.append({
            "pdb_id": p,
            "superfamily": meta["superfamily"],
            "family": meta["family"],
            "receptor": meta["receptor"],
            "sequence": seq,
            "resids": resids,
            "resnames": resnames,
            "labels": labels,
            "n_res": len(seq),
            "n_pos": sum(labels),
        })

    # Verify max sequence identity between different families/superfamilies
    max_cross_fam_id = 0.0
    max_cross_super_id = 0.0
    max_pair_fam = None
    max_pair_super = None
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i]["family"] == records[j]["family"]:
                continue
            sid = seq_identity_global(records[i]["sequence"], records[j]["sequence"])
            if sid > max_cross_fam_id:
                max_cross_fam_id = sid
                max_pair_fam = (records[i]["pdb_id"], records[i]["family"], records[j]["pdb_id"], records[j]["family"])
            if records[i]["superfamily"] != records[j]["superfamily"] and sid > max_cross_super_id:
                max_cross_super_id = sid
                max_pair_super = (records[i]["pdb_id"], records[i]["superfamily"], records[j]["pdb_id"], records[j]["superfamily"])

    print(f"Atlas dataset: {len(records)} GPCRs, {sum(r['n_res'] for r in records)} residues, "
          f"{sum(r['n_pos'] for r in records)} hotspots ({100*sum(r['n_pos'] for r in records)/sum(r['n_res'] for r in records):.2f}%)")
    print(f"Max cross-family seq id: {max_cross_fam_id:.3f} {max_pair_fam}")
    print(f"Max cross-superfamily seq id: {max_cross_super_id:.3f} {max_pair_super}")

    # Assign 5 balanced family-level folds (keeping entire families together)
    fam_counts = defaultdict(int)
    for r in records:
        fam_counts[r["family"]] += 1
    sorted_fams = sorted(fam_counts.items(), key=lambda x: (-x[1], x[0]))
    fold_sizes = [0] * 5
    fam_to_fold = {}
    for fam, cnt in sorted_fams:
        best_f = min(range(5), key=lambda k: fold_sizes[k])
        fam_to_fold[fam] = best_f
        fold_sizes[best_f] += cnt
    for r in records:
        r["fold"] = fam_to_fold[r["family"]]

    # Also assign 5 balanced superfamily-level folds (strictest: Aminergic all together, Peptide all together, etc.)
    super_counts = defaultdict(int)
    for r in records:
        super_counts[r["superfamily"]] += 1
    sorted_supers = sorted(super_counts.items(), key=lambda x: (-x[1], x[0]))
    sfold_sizes = [0] * 5
    super_to_fold = {}
    for sup, cnt in sorted_supers:
        best_f = min(range(5), key=lambda k: sfold_sizes[k])
        super_to_fold[sup] = best_f
        sfold_sizes[best_f] += cnt
    for r in records:
        r["super_fold"] = super_to_fold[r["superfamily"]]
    print("Family-Out 5-fold GPCR counts:", fold_sizes)
    print("Superfamily-Out 5-fold GPCR counts:", sfold_sizes, super_to_fold)
    print("Cannabinoid fold:", fam_to_fold.get("Cannabinoid"), "super_fold:", super_to_fold.get("Lipid"))
    return records


def build_champ_7fee():
    champ_dir = os.path.join(DATA_DIR, "champ_7fee")
    res_list = parse_pdb_sequence(os.path.join(champ_dir, "7fee_fixed.pdb"))
    resids = [r[1] for r in res_list]
    resnames = [r[2] for r in res_list]
    seq = "".join(r[3] for r in res_list)

    outliers = {}
    with open(os.path.join(champ_dir, "7fee_outliers_MERGE.csv")) as f:
        for row in csv.DictReader(f):
            outliers[int(row["ResID"])] = {
                "resname": row["Resname"],
                "bw": row["BW_Notation"],
            }

    def read_max_contacts(path):
        d = {}
        with open(path) as f:
            for row in csv.DictReader(f):
                d[int(row["ResID"])] = int(row["Longest contact (ps)"])
        return d

    rep1 = read_max_contacts(os.path.join(champ_dir, "7fee_rep1_max_contacts.csv"))
    rep2 = read_max_contacts(os.path.join(champ_dir, "7fee_rep2_max_contacts.csv"))

    pockets = []
    with open(os.path.join(champ_dir, "7fee_ranked_pockets.csv")) as f:
        for row in csv.DictReader(f):
            pockets.append({
                "pocket_id": int(row["Pocket id"]),
                "resids": [int(x) for x in row["ResIDs"].split()],
                "contributing_points": int(row["Contributing Points"]),
                "outlier_score": int(row["Outlier Score"]),
                "total_score": int(row["Total Score"]),
            })

    # Crystallographic CLR contacts from RCSB 7FEE
    r = requests.get("https://files.rcsb.org/download/7FEE.pdb")
    open(os.path.join(champ_dir, "7FEE_rcsb.pdb"), "w").write(r.text)
    import numpy as np
    prot_atoms = []
    clr_atoms = []
    for l in r.text.splitlines():
        if l.startswith("ATOM") and l[21] == "A":
            prot_atoms.append((int(l[22:26]), np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])))
        elif l.startswith("HETATM") and l[17:20].strip() == "CLR":
            clr_atoms.append((int(l[22:26]), np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])))
    xtal_clr = {}
    for cid in sorted({c[0] for c in clr_atoms}):
        c_xyz = np.array([c[1] for c in clr_atoms if c[0] == cid])
        xtal_clr[str(cid)] = sorted({p[0] for p in prot_atoms if np.min(np.linalg.norm(c_xyz - p[1], axis=1)) <= 5.0})

    labels_champ = [1 if rid in outliers else 0 for rid in resids]
    max_contact_ps = [max(rep1.get(rid, 0), rep2.get(rid, 0)) for rid in resids]

    # Also fetch UniProt P21554 full CB1 sequence
    up_fasta = requests.get("https://rest.uniprot.org/uniprotkb/P21554.fasta").text
    up_seq = "".join(l.strip() for l in up_fasta.splitlines() if not l.startswith(">"))

    data = {
        "pdb_id": "7fee",
        "uniprot_id": "P21554",
        "uniprot_seq": up_seq,
        "sequence": seq,
        "resids": resids,
        "resnames": resnames,
        "labels_champ": labels_champ,
        "outliers_bw": outliers,
        "rep1_ps": [rep1.get(rid, 0) for rid in resids],
        "rep2_ps": [rep2.get(rid, 0) for rid in resids],
        "max_contact_ps": max_contact_ps,
        "ranked_pockets": pockets,
        "xtal_clr_contacts": xtal_clr,
    }
    print(f"CHAMP 7FEE: {len(seq)} residues, {sum(labels_champ)} CHAMP outliers, {len(pockets)} pockets, xtal CLR sites: {xtal_clr}")
    return data


def build_sert_benchmark():
    sert_dir = os.path.join(DATA_DIR, "sert")
    up_fasta = requests.get("https://rest.uniprot.org/uniprotkb/P31645.fasta").text
    up_seq = "".join(l.strip() for l in up_fasta.splitlines() if not l.startswith(">"))

    # Use 7LIA (WT human SERT, residues 79-617) and 5I6X (ts3 human SERT, residues 74-617)
    # Note: Verify exact alignment to P31645
    res_7lia = parse_pdb_sequence(os.path.join(sert_dir, "7LIA.pdb"), chain_filter="A")
    res_5i6x = parse_pdb_sequence(os.path.join(sert_dir, "5I6X.pdb"), chain_filter="A")

    # Verify residue numbering matches P31645 1-based indexing
    mismatches_7lia = [(r[1], r[3], up_seq[r[1] - 1]) for r in res_7lia if r[3] != up_seq[r[1] - 1]]
    mismatches_5i6x = [(r[1], r[3], up_seq[r[1] - 1]) for r in res_5i6x if r[3] != up_seq[r[1] - 1]]
    print("SERT 7LIA vs P31645 mismatches:", mismatches_7lia)
    print("SERT 5I6X vs P31645 ts3 mismatches:", mismatches_5i6x)
    assert len(mismatches_7lia) == 0, f"Unexpected 7LIA vs P31645 numbering mismatches: {mismatches_7lia}"
    assert len(mismatches_5i6x) <= 5, f"Too many 5I6X ts3 mismatches: {mismatches_5i6x}"

    # Extract crystallographic sterol contacts in P31645 numbering
    import numpy as np

    def get_clr_contacts(pdb_name, target_het=("CLR",)):
        txt = open(os.path.join(sert_dir, f"{pdb_name}.pdb")).read()
        prot_atoms, het_atoms = [], []
        for l in txt.splitlines():
            if l.startswith("ATOM") and l[21] == "A":
                prot_atoms.append((int(l[22:26]), np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])))
            elif l.startswith("HETATM") and l[17:20].strip() in target_het:
                het_atoms.append((l[17:20].strip(), int(l[22:26]), np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])))
        out = {}
        for rn, cid in sorted({(h[0], h[1]) for h in het_atoms}):
            c_xyz = np.array([h[2] for h in het_atoms if h[0] == rn and h[1] == cid])
            out[f"{pdb_name}_{rn}_{cid}"] = sorted({p[0] for p in prot_atoms if np.min(np.linalg.norm(c_xyz - p[1], axis=1)) <= 5.0})
        return out

    chol1_contacts = get_clr_contacts("7LIA")  # CLR 925 (TM1a/TM5/TM7)
    chol3_contacts = get_clr_contacts("5I6X")  # CLR 702 (TM12 572-580)
    chol1_mgw = get_clr_contacts("7MGW")
    chol3_awo = get_clr_contacts("6AWO")

    all_sert_chol = sorted(set().union(
        *chol1_contacts.values(),
        *chol3_contacts.values(),
        *chol1_mgw.values(),
        *chol3_awo.values(),
    ))

    # Also build WT 7LIA ordered sequence & labels on P31645 full sequence
    resids_wt = list(range(1, len(up_seq) + 1))
    labels_wt = [1 if rid in all_sert_chol else 0 for rid in resids_wt]

    resids_7lia = [r[1] for r in res_7lia]
    seq_7lia = "".join(r[3] for r in res_7lia)
    labels_7lia = [1 if rid in all_sert_chol else 0 for rid in resids_7lia]

    data = {
        "uniprot_id": "P31645",
        "uniprot_seq": up_seq,
        "resids_wt": resids_wt,
        "labels_wt": labels_wt,
        "seq_7lia": seq_7lia,
        "resids_7lia": resids_7lia,
        "labels_7lia": labels_7lia,
        "sites": {
            "CHOL1_7LIA": chol1_contacts,
            "CHOL1_7MGW": chol1_mgw,
            "CHOL3_5I6X": chol3_contacts,
            "CHOL3_6AWO": chol3_awo,
        },
        "all_xtal_chol_resids": all_sert_chol,
    }
    print(f"SERT benchmark: P31645 len={len(up_seq)}, 7LIA len={len(seq_7lia)}, known xtal CHOL1+CHOL3 resids ({len(all_sert_chol)}): {all_sert_chol}")
    return data


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    atlas = build_atlas_dataset()
    champ_7fee = build_champ_7fee()
    sert = build_sert_benchmark()

    with open(os.path.join(OUT_DIR, "atlas_dataset.json"), "w") as f:
        json.dump(atlas, f, indent=2)
    with open(os.path.join(OUT_DIR, "champ_7fee.json"), "w") as f:
        json.dump(champ_7fee, f, indent=2)
    with open(os.path.join(OUT_DIR, "sert_benchmark.json"), "w") as f:
        json.dump(sert, f, indent=2)
    print("Saved all datasets to", OUT_DIR)


if __name__ == "__main__":
    main()
