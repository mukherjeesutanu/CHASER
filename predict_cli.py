#!/usr/bin/env python3
"""Command-line batch predictor for cholesterol-binding hotspots from FASTA sequences."""

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.predictor import MODEL_SPECS, HotspotEngine, map_scores_to_pdb, parse_fasta_or_raw


def main():
    ap = argparse.ArgumentParser(
        description="CHASER (CHolesterol Affinity Site Estimation from Representations): Sequence-only prediction of cholesterol-binding hotspots"
    )
    ap.add_argument("fasta", help="Input FASTA file (single or multi-sequence)")
    ap.add_argument("-o", "--output", default="chol_hotspots.csv", help="Output CSV path (default: chol_hotspots.csv)")
    ap.add_argument("--json", default=None, help="Optional summary JSON output path")
    ap.add_argument("--pdb", default=None, help="Optional input PDB file (only for single-sequence FASTA) to write B-factor heatmap PDB")
    ap.add_argument("--chain", default=None, help="Optional PDB chain ID when --pdb is supplied")
    ap.add_argument("--pdb-out", default="hotspots_annotated.pdb", help="Output B-factor PDB path when --pdb is used")
    ap.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="esm2_150m_ft_top2", help="Prediction ensemble")
    ap.add_argument("--threshold", type=float, default=0.50, help="Hotspot probability threshold (default: 0.50)")
    args = ap.parse_args()

    entries = parse_fasta_or_raw(open(args.fasta).read())
    if not entries:
        raise SystemExit(f"No valid sequences parsed from {args.fasta}")

    engine = HotspotEngine()
    summary_all = []
    with open(args.output, "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["sequence_id", "pos", "aa", "prob_hotspot", "std_folds", "rank", "zs_contrast", "kd_win19", "in_tm", "motif", "is_hotspot"])
        for seq_idx, (name, seq) in enumerate(entries):
            pred = engine.predict_sequence(seq, model_key=args.model, threshold=args.threshold)
            raw_probs = pred.pop("_raw_probs")
            for r in pred["residues"]:
                writer.writerow([
                    name, r["pos"], r["aa"], r["prob"], r["std"], r["rank"],
                    r["zs_contrast"], r["kd_win19"], int(r["in_tm"]), r["motif"], int(r["is_hotspot"]),
                ])
            if args.pdb and seq_idx == 0:
                mapped = map_scores_to_pdb(open(args.pdb).read(), seq, raw_probs, chain_id=args.chain)
                if mapped:
                    with open(args.pdb_out, "w") as pf:
                        pf.write(mapped["pdb_annotated"])
                    print(f"Wrote B-factor annotated PDB ({mapped['matched_residues']} mapped residues on chain {mapped['chain_id']}): {args.pdb_out}")
            print(f"[{name}] length={pred['length']}, predicted_hotspots={pred['n_predicted_hotspots']}, top_peak={pred['top_peak']['aa']}{pred['top_peak']['pos']} ({pred['top_peak']['prob']:.3f})")
            pred.pop("residues", None)
            summary_all.append({"name": name, **pred})

    print(f"Saved per-residue predictions CSV -> {args.output}")
    if args.json:
        with open(args.json, "w") as jf:
            json.dump(summary_all, jf, indent=2)
        print(f"Saved summary JSON -> {args.json}")


if __name__ == "__main__":
    main()
