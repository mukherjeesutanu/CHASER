---
title: CHASER
emoji: 🧬
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
license: mit
short_description: CHolesterol Affinity Site Estimation from Representations (pLMs)
---

# CHASER — CHolesterol Affinity Site Estimation from Representations

Interactive web server for **sequence-only prediction of membrane cholesterol-binding hotspots** across six protein language model families (`ESM-2 8M`, `ESM-2 150M` Finetuned Top-2 & Joint GPCR+Non-GPCR, `ESM-2 650M`, `ProtT5-XL`, `Ankh-Large`, and `ESMC-6B`), benchmarked against `GPCRCholesterolAtlas` and **CHAMP** Martini 3 coarse-grained MD simulations.

Unlike 3D structure-dependent tools (**CholBindNet**, **CCM**) or microsecond CG-MD workflows (**CHAMP**, **PyLipID**, **MemProtMD**), **CHASER** operates strictly from primary amino acid sequence in `<1s` per protein (with optional post-hoc `3Dmol.js` B-factor overlay).

## Features
- Paste FASTA/raw sequences, upload `.fasta`/`.pdb`, or auto-fetch from **UniProtKB** (with AlphaFold DB WT 3D structure) and **RCSB PDB**.
- Calibrated 5-fold Superfamily-Out ensemble probability ($\text{Mean} \pm \text{SD}$), standardized zero-shot `ZS_Emb_SterolContrast`, Kyte–Doolittle TM belt (`KD_win19 > 0`), and `CRAC`/`CARC` motif overlays.
- Interactive per-residue profile SVG, sequence heatmap strip, putative sterol-binding groove clusters, `3Dmol.js` structure mapping, and CSV/JSON/B-factor PDB downloads.
