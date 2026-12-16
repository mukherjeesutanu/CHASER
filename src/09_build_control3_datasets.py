"""Control #3A & #3B Dataset Builder:
1) Maps all 55 Class A GPCRs from PDB constructs to full-length WT UniProt sequences.
2) Curates a non-GPCR multi-pass transmembrane cholesterol-binding dataset (<=3.5 A CLR in RCSB PDB)
   deduplicated by UniProt ID and clustered (<40% identity) for multi-fold training & SERT OOD testing."""

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
from Bio.Align import PairwiseAligner

OUT_DIR = "/home/sutanu/projects/chol-hotspot-plm/outputs"
DATA_DIR = "/home/sutanu/projects/chol-hotspot-plm/data"
NONGPCR_PDB_DIR = os.path.join(DATA_DIR, "nongpcr_pdb")

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HSD": "H", "HSE": "H", "HSP": "H", "MSE": "M",
}


def align_construct_to_uniprot(construct_seq, uniprot_seq):
    """Align PDB construct sequence to UniProt sequence, returning construct_idx -> uniprot_idx (0-based)."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    # Allow free end gaps on uniprot (construct is subsequence of uniprot)
    aligner.target_end_gap_score = 0.0
    aln = aligner.align(uniprot_seq, construct_seq)[0]
    mapping = {}
    matches = 0
    for (u_s, u_e), (c_s, c_e) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(u_e - u_s):
            mapping[c_s + k] = u_s + k
            if uniprot_seq[u_s + k] == construct_seq[c_s + k]:
                matches += 1
    return mapping, matches / max(len(construct_seq), 1)


def build_gpcr_uniprot_dataset():
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    pdbs = [r["pdb_id"].upper() for r in atlas]

    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        polymer_entities {
          rcsb_polymer_entity_container_identifiers { uniprot_ids }
          entity_poly { pdbx_seq_one_letter_code_can }
        }
      }
    }
    """
    res = requests.post("https://data.rcsb.org/graphql", json={"query": gql, "variables": {"ids": pdbs}}, timeout=30).json()
    pdb_to_ups = {}
    all_ups = set()
    for ent in res["data"]["entries"]:
        ups = []
        for pe in ent["polymer_entities"]:
            u = pe["rcsb_polymer_entity_container_identifiers"].get("uniprot_ids") or []
            ups.extend(u)
        pdb_to_ups[ent["rcsb_id"].lower()] = list(dict.fromkeys(ups))
        all_ups.update(ups)

    # Fetch UniProt sequences in parallel
    up_seqs = {}
    def fetch_up(acc):
        r = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", timeout=15)
        if r.status_code == 200:
            return acc, "".join(l.strip() for l in r.text.splitlines() if not l.startswith(">"))
        return acc, ""

    with ThreadPoolExecutor(max_workers=8) as ex:
        for acc, seq in ex.map(fetch_up, sorted(all_ups)):
            if seq:
                up_seqs[acc] = seq

    records_wt = []
    unique_ups = set()
    for r in atlas:
        p = r["pdb_id"]
        c_seq = r["sequence"]
        best_acc, best_map, best_id = None, None, -1.0
        for acc in pdb_to_ups[p]:
            if acc not in up_seqs:
                continue
            m, frac = align_construct_to_uniprot(c_seq, up_seqs[acc])
            if frac > best_id:
                best_id, best_acc, best_map = frac, acc, m
        assert best_acc is not None and best_id >= 0.70, (p, best_acc, best_id)
        unique_ups.add(best_acc)
        u_seq = up_seqs[best_acc]
        u_labels = [0] * len(u_seq)
        mapped_mask = [0] * len(u_seq)
        for ci, ui in best_map.items():
            mapped_mask[ui] = 1
            if r["labels"][ci] == 1:
                u_labels[ui] = 1
        records_wt.append({
            "pdb_id": p,
            "uniprot_id": best_acc,
            "superfamily": r["superfamily"],
            "family": r["family"],
            "receptor": r["receptor"],
            "super_fold": r["super_fold"],
            "fold": r["fold"],
            "sequence": u_seq,
            "labels": u_labels,
            "mapped_mask": mapped_mask,
            "construct_map": {str(ci): int(ui) for ci, ui in best_map.items()},
            "match_frac": round(best_id, 4),
            "n_res": len(u_seq),
            "n_pos": sum(u_labels),
        })

    print(f"Control 3A (GPCR Full-Length UniProt): {len(records_wt)} structures, {len(unique_ups)} unique UniProt receptors, "
          f"min match_frac={min(r['match_frac'] for r in records_wt):.3f}, total WT pos={sum(r['n_pos'] for r in records_wt)}")
    return records_wt


def build_nongpcr_dataset():
    os.makedirs(NONGPCR_PDB_DIR, exist_ok=True)
    atlas_wt = json.load(open(os.path.join(OUT_DIR, "atlas_uniprot_full.json")))
    gpcr_ups = {r["uniprot_id"] for r in atlas_wt}
    gpcr_ups.add("P31645")  # keep human SERT strictly held out as OOD test!

    # Query RCSB for CLR-bound structures <= 3.5 A
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_nonpolymer_instance_annotation.comp_id", "operator": "exact_match", "value": "CLR"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 3.5}},
            ],
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 500}},
    }
    hits = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=q, timeout=20).json()["result_set"]
    entry_ids = [h["identifier"] for h in hits]

    # GraphQL metadata in batches of 100
    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        struct { title }
        polymer_entities {
          rcsb_polymer_entity_container_identifiers { uniprot_ids auth_asym_ids }
          rcsb_polymer_entity { pdbx_description }
        }
      }
    }
    """
    cand_ups = defaultdict(list)  # uniprot_id -> [(pdb_id, asym_ids, desc)]
    for s in range(0, len(entry_ids), 100):
        res = requests.post("https://data.rcsb.org/graphql", json={"query": gql, "variables": {"ids": entry_ids[s:s+100]}}, timeout=30).json()
        for ent in res["data"]["entries"]:
            pid = ent["rcsb_id"]
            title = (ent["struct"] or {}).get("title", "").lower()
            for pe in ent["polymer_entities"]:
                ups = pe["rcsb_polymer_entity_container_identifiers"].get("uniprot_ids") or []
                chains = pe["rcsb_polymer_entity_container_identifiers"].get("auth_asym_ids") or []
                desc = (pe["rcsb_polymer_entity"] or {}).get("pdbx_description", "")
                if len(ups) != 1:
                    continue
                u = ups[0]
                if u in gpcr_ups:
                    continue
                txt = (desc + " " + title).lower()
                if any(bad in txt for bad in ["g protein", "g-protein", "gpcr", "arrestin", "antibody", "fab ", "nanobody", "rhodopsin", "cannabinoid", "serotonin receptor", "adrenergic", "opioid", "dopamine receptor", "adenosine receptor", "chemokine receptor", "muscarinic", "histamine receptor"]):
                    continue
                cand_ups[u].append((pid, chains, desc))

    print(f"Non-GPCR candidate UniProt IDs from 500 CLR entries: {len(cand_ups)}")

    # Filter via UniProt API for multi-pass transmembrane proteins (>= 3 TM helices) and reasonable length (150..1100 aa)
    def check_uniprot_tm(acc):
        r = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=15)
        if r.status_code != 200:
            return None
        d = r.json()
        seq = d.get("sequence", {}).get("value", "")
        if not (120 <= len(seq) <= 1100):
            return None
        feats = d.get("features", [])
        tm_feats = [f for f in feats if f.get("type") == "Transmembrane"]
        if len(tm_feats) < 3:
            return None
        # Exclude GPCRs by Pfam/InterPro/keywords (all classes: A, B, C, F)
        kw = " ".join(k.get("name", "") for k in d.get("keywords", [])).lower()
        pdesc = d.get("proteinDescription", {})
        pname = pdesc.get("recommendedName", {}).get("fullName", {}).get("value", "")
        if not pname:
            subs = pdesc.get("submissionNames") or []
            if subs:
                pname = subs[0].get("fullName", {}).get("value", "")
        non_class_a_kw = ["g-protein coupled receptor", "frizzled", "smoothened", "corticotropin-releasing", "gamma-aminobutyric acid type b", "metabotropic glutamate"]
        is_gpcr_ctrl = "g-protein coupled receptor" in kw or "g protein-coupled" in pname.lower() or any(k in pname.lower() for k in non_class_a_kw)
        return {"uniprot_id": acc, "name": pname, "n_tm": len(tm_feats), "sequence": seq, "is_gpcr": is_gpcr_ctrl}

    valid_tm = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for info in ex.map(check_uniprot_tm, list(cand_ups.keys())[:180]):
            if info is not None:
                valid_tm[info["uniprot_id"]] = info

    print(f"Verified multi-pass TM non-GPCR UniProt proteins (len 120-1100, >=3 TMs): {len(valid_tm)}")

    # Download up to 2 PDBs per valid UniProt protein and extract <=5.0 A CLR contacts mapped to UniProt
    def process_prot(acc):
        info = valid_tm[acc]
        u_seq = info["sequence"]
        clr_res_idx = set()
        used_pdbs = []
        for pid, chains, _ in cand_ups[acc][:2]:
            pdb_file = os.path.join(NONGPCR_PDB_DIR, f"{pid}.pdb")
            if not os.path.exists(pdb_file):
                rr = requests.get(f"https://files.rcsb.org/download/{pid}.pdb", timeout=20)
                if rr.status_code != 200:
                    continue
                open(pdb_file, "w").write(rr.text)
            txt = open(pdb_file).read()
            # Parse target chains ATOMs and CLR HETATMs
            chain_set = set(chains)
            prot_atoms = []
            res_seq_map = {}
            clr_atoms = defaultdict(list)
            for l in txt.splitlines():
                if l.startswith("ATOM") and l[21] in chain_set:
                    ch = l[21]
                    rid = int(l[22:26])
                    rn = l[17:20].strip()
                    xyz = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
                    prot_atoms.append((ch, rid, xyz))
                    if (ch, rid) not in res_seq_map:
                        res_seq_map[(ch, rid)] = AA3TO1.get(rn, "X")
                elif l.startswith("HETATM") and l[17:20].strip() == "CLR":
                    clr_atoms[(l[21], int(l[22:26]))].append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            if not clr_atoms or not res_seq_map:
                continue
            # Check each chain independently
            for ch in sorted(chain_set):
                ch_rids = sorted(rid for c, rid in res_seq_map if c == ch)
                if len(ch_rids) < 60:
                    continue
                c_seq = "".join(res_seq_map[(ch, rid)] for rid in ch_rids)
                cmap, frac = align_construct_to_uniprot(c_seq, u_seq)
                if frac < 0.70:
                    continue
                ch_atoms = [(rid, np.array(xyz)) for c, rid, xyz in prot_atoms if c == ch]
                # group coords per resid
                rid_coords = defaultdict(list)
                for rid, xyz in ch_atoms:
                    rid_coords[rid].append(xyz)
                rid_coords = {rid: np.array(v) for rid, v in rid_coords.items()}
                rid_to_ci = {rid: ci for ci, rid in enumerate(ch_rids)}

                for _, clr_xyz in clr_atoms.items():
                    cxyz = np.array(clr_xyz)
                    for rid, pxyz in rid_coords.items():
                        dmin = np.min(np.linalg.norm(pxyz[:, None, :] - cxyz[None, :, :], axis=-1))
                        if dmin <= 5.0:
                            ci = rid_to_ci[rid]
                            if ci in cmap:
                                clr_res_idx.add(cmap[ci])
                used_pdbs.append(pid)
                break  # one matching chain per PDB suffices
        if len(clr_res_idx) < 4:
            return None
        labels = [1 if i in clr_res_idx else 0 for i in range(len(u_seq))]
        return {
            "pdb_id": ",".join(dict.fromkeys(used_pdbs)),
            "uniprot_id": acc,
            "name": info["name"],
            "n_tm": info["n_tm"],
            "sequence": u_seq,
            "labels": labels,
            "n_res": len(u_seq),
            "n_pos": sum(labels),
        }

    records = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for rec in ex.map(process_prot, sorted(valid_tm.keys())):
            if rec is not None:
                records.append(rec)

    # Deduplicate by sequence similarity (<40% global identity clusters)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5

    kept = []
    for r in sorted(records, key=lambda x: -x["n_pos"]):
        too_close = False
        for k in kept:
            aln = aligner.align(r["sequence"], k["sequence"])[0]
            matches = sum(
                1 for (as_, ae), (bs, be) in zip(aln.aligned[0], aln.aligned[1])
                for i in range(ae - as_)
                if r["sequence"][as_ + i] == k["sequence"][bs + i]
            )
            if matches / max(len(r["sequence"]), len(k["sequence"])) > 0.40:
                too_close = True
                break
        if not too_close:
            kept.append(r)

    print(f"Control 3B (Non-GPCR CLR-bound multi-pass TM proteins, <40% seq id): {len(kept)} distinct proteins, "
          f"{sum(r['n_res'] for r in kept)} residues, {sum(r['n_pos'] for r in kept)} CLR-contact residues")
    for r in kept[:15]:
        print(f"  {r['uniprot_id']:8s} ({r['pdb_id']:9s}) len={r['n_res']:4d} TMs={r['n_tm']:2d} CLR_pos={r['n_pos']:2d} | {r['name'][:55]}")
    return kept


def main():
    t0 = time.time()
    gpcr_wt = build_gpcr_uniprot_dataset()
    with open(os.path.join(OUT_DIR, "atlas_uniprot_full.json"), "w") as f:
        json.dump(gpcr_wt, f, indent=2)

    nongpcr = build_nongpcr_dataset()
    with open(os.path.join(OUT_DIR, "nongpcr_chol_dataset.json"), "w") as f:
        json.dump(nongpcr, f, indent=2)
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
