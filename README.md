# CHASER — CHolesterol Affinity Site Estimation from Representations

**CHASER** (*CHolesterol Affinity Site Estimation from Representations*) is an open-source multi-model CLI and interactive web server for sequence-only prediction of membrane cholesterol-binding hotspots across **6 protein language models** (`ESM-2 8M`, `ESM-2 150M`, `ESM-2 650M`, `ProtT5-XL`, `Ankh-Large`, and `ESMC-6B`), benchmarked against **CHAMP** (*J. Chem. Inf. Model.* 2026, `66(19):12667`), `GPCRCholesterolAtlas`, crystallographic `CB1`/`SERT` sterol structures (`5.0 Å` heavy-atom cutoff), 35 deduplicated WT UniProt GPCRs, and a PDB-complex-grouped panel of 23 non-Class-A TM proteins (19 strictly non-GPCR, `>= 3` TM helices, `<40%` identity).

---

## Table 1 — 55 Class A GPCR structures (Superfamily-Out 5-Fold CV, `<= 39.9%` Cross-Fold Seq ID) + Control #1 (`LF-TM`) & Control #2A (10,000-Resample Structure-Cluster Bootstrap 95% CIs)
Base positive rate: `7.15%` (`1,120 / 15,669` residues); inside `LF-TM` (`|z - z_mid| <= 16 Å`, `rSASA >= 0.20`): `19.20%` (`734 / 3,823` residues). The Atlas scripts configure 14 epochs for Ankh-Large, ProtT5-XL and ESM-2 650M, and 12 for the revised ESM-2 150M and ESMC-6B. These are maximum budgets. The confidence intervals in this table resample structures.

The 55 structures represent 35 accessions. Resampling whole accessions gave a pooled LF-TM average precision gain of 0.0630 [0.0298, 0.0978] for fine-tuned Ankh-Large versus the structural environment forest. WT union labels cover 894 positives among 10,046 mapped positions. On NG-19, GPCR-only ESMC-6B scored 0.7490 ROC-AUC and joint training scored 0.7781.

Release v1.0.0 includes an Ankh-Large frozen probe. Use outputs/preds_ankh_large.npz (ft_oof) for the fine-tuned benchmark. Scores rank candidates and do not estimate binding free energies.

| Method | Regime | ROC-AUC [95% CI] | PR-AUC [95% CI] | LF-TM AUC [95% CI] | LF-TM PR | Top-25 Recall [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| `CRAC / CARC` | Motif baseline | 0.4676 [0.455, 0.480] | 0.0683 [0.065, 0.072] | 0.4663 [0.450, 0.482] | 0.1839 | 0.0606 [0.046, 0.075] |
| `KD_TM19` | Hydrophobicity | 0.7079 [0.694, 0.722] | 0.1301 [0.119, 0.144] | 0.5806 [0.556, 0.604] | 0.2268 | 0.1814 [0.161, 0.203] |
| `3D Bilayer x SASA` | 3D Geometry | 0.7779 [0.763, 0.793] | 0.1881 [0.175, 0.204] | 0.5827 [0.561, 0.604] | 0.2210 | 0.2839 [0.262, 0.307] |
| `3D Struct RF` (25-feat) | 3D SASA+Z+AA | 0.8744 [0.865, 0.884] | 0.3614 [0.340, 0.384] | 0.7229 [0.707, 0.740] | 0.3702 | 0.4121 [0.390, 0.435] |
| `3D Struct Env RF` (35-feat) | 3D SASA+Z+Pack+HSE | 0.8860 [0.876, 0.895] | 0.3891 [0.364, 0.415] | 0.7525 [0.735, 0.771] | 0.4244 | 0.4615 [0.436, 0.487] |
| `ESM-2 8M` (`Contrast`) | Zero-shot | 0.8042 [0.792, 0.817] | 0.1902 [0.177, 0.207] | 0.6494 [0.630, 0.670] | 0.2521 | 0.2960 [0.273, 0.319] |
| `ESM-2 150M` (`Contrast`) | Zero-shot | 0.7835 [0.773, 0.794] | 0.1710 [0.161, 0.183] | 0.6717 [0.655, 0.689] | 0.2954 | 0.2367 [0.214, 0.261] |
| `ESM-2 650M` (`Contrast`) | Zero-shot | 0.7772 [0.768, 0.787] | 0.1627 [0.151, 0.177] | 0.6764 [0.660, 0.693] | 0.2887 | 0.2268 [0.203, 0.252] |
| **`ProtT5-XL`** (`Contrast`) | **Zero-shot** | **0.8001** [0.789, 0.811] | **0.2378** [0.219, 0.261] | 0.6633 [0.646, 0.680] | **0.3072** | **0.3449** [0.317, 0.373] |
| `Ankh-Large` (`Contrast`) | Zero-shot | 0.7899 [0.778, 0.802] | 0.2013 [0.187, 0.220] | 0.6485 [0.632, 0.665] | 0.2686 | 0.3185 [0.294, 0.345] |
| `ESMC-6B` (`Contrast`) | Zero-shot | 0.7125 [0.698, 0.728] | 0.1336 [0.124, 0.145] | 0.5988 [0.577, 0.619] | 0.2375 | 0.1987 [0.179, 0.221] |
| `ESM-2 8M` (`MLP`) | Frozen probe | 0.8889 [0.879, 0.899] | 0.4261 [0.394, 0.459] | 0.7442 [0.723, 0.766] | 0.4276 | 0.4693 [0.443, 0.495] |
| `ESM-2 150M` (`MLP`) | Frozen probe | 0.8926 [0.883, 0.902] | 0.4395 [0.415, 0.464] | 0.7564 [0.738, 0.774] | 0.4455 | 0.5004 [0.477, 0.525] |
| `ESM-2 650M` (`MLP`) | Frozen probe | 0.8831 [0.873, 0.893] | 0.4127 [0.388, 0.440] | 0.7528 [0.731, 0.773] | 0.4439 | 0.4814 [0.455, 0.509] |
| `ProtT5-XL` (`MLP`) | Frozen probe | **0.9024** [0.894, 0.911] | 0.4422 [0.410, 0.475] | 0.7744 [0.756, 0.793] | 0.4616 | **0.5172** [0.491, 0.543] |
| `Ankh-Large` (`MLP`) | Frozen probe | 0.8986 [0.889, 0.908] | **0.4586** [0.430, 0.487] | **0.7843** [0.768, 0.800] | **0.4723** | 0.5131 [0.489, 0.538] |
| `ESMC-6B` (`MLP`) | Frozen probe | 0.8836 [0.872, 0.895] | 0.4148 [0.382, 0.448] | 0.7551 [0.734, 0.776] | 0.4356 | 0.4768 [0.451, 0.505] |
| `ESM-2 8M` (`Full`) | Finetuned | 0.8873 [0.877, 0.898] | 0.4067 [0.379, 0.438] | 0.7493 [0.728, 0.769] | 0.4233 | 0.4872 [0.461, 0.512] |
| `ESM-2 150M` (`Top-2`) | Finetuned | 0.9052 [0.897, 0.914] | 0.4494 [0.420, 0.483] | 0.7703 [0.752, 0.789] | 0.4656 | 0.5338 [0.509, 0.558] |
| `ESM-2 650M` (`Top-2`) | Finetuned | 0.8958 [0.885, 0.907] | 0.4299 [0.400, 0.467] | 0.7691 [0.746, 0.793] | 0.4500 | 0.5273 [0.496, 0.559] |
| `ESMC-6B` (`Top-2`) | Finetuned | 0.8995 [0.892, 0.907] | 0.4212 [0.393, 0.453] | 0.7746 [0.757, 0.793] | 0.4293 | 0.5163 [0.494, 0.541] |
| `ProtT5-XL` (`Top-2`) | Finetuned | 0.9075 [0.899, 0.916] | 0.4719 [0.435, 0.508] | 0.7902 [0.773, 0.807] | 0.4806 | **0.5503** [0.525, 0.576] |
| **`Ankh-Large`** (`Top-2`) | **Finetuned** | **0.9124** [0.904, 0.920] | **0.4810** [0.448, 0.516] | **0.7949** [0.778, 0.811] | **0.4874** | 0.5468 [0.522, 0.572] |

*(3-seed stability: `ESM-2 150M` = `0.9045 ± 0.0010` AUC, `0.4468 ± 0.0034` PR; `Ankh-Large` = `0.9108 ± 0.0004` AUC, `0.4711 ± 0.0065` PR. All-probe LogReg/RF/MLP label-permutation controls across all 6 encoders: `0.4597–0.5327`.)*

---

## Table 2 — CB1 (`7FEE`) Leave-Cannabinoid-Out Match to CHAMP Observations (with 4-Covariate Partial Spearman)
$\rho_{\mathrm{partial}}$ (4-cov) conditions simultaneously on `rSASA`, `|z - z_mid|`, `KD_win19`, and `KD_res`.

| Method | CHAMP-22 AUC | CHAMP-22 PR | LF-TM AUC | Xtal-CLR AUC | $\rho_{\mathrm{ps}}$ | $\rho_{\mathrm{partial}}$ (4-cov, $p$) | $\rho_{\mathrm{pocket}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CRAC / CARC` | 0.4729 | 0.0725 | — | 0.4657 | +0.0337 | — | -0.6071 |
| `KD_TM19` | 0.7751 | 0.2775 | — | 0.7522 | +0.5007 | — | +0.6429 |
| `3D NanoShaper GeomPts` | 0.6492 | 0.1270 | 0.5419 | — | +0.3257 | +0.1234 (0.0357) | — |
| `3D Bilayer x SASA` | 0.8528 | 0.3175 | 0.6537 | — | +0.5895 | +0.2296 (7.96e-5) | — |
| `3D Struct RF` (L-Cann) | 0.8680 | 0.3912 | 0.6088 | — | +0.5863 | +0.0799 (0.175) | — |
| `3D Struct Env RF` (L-Cann) | 0.8550 | 0.3802 | 0.6175 | — | +0.5736 | +0.1085 (0.0651) | — |
| `FT ESM-2 8M` | 0.8833 | 0.5108 | 0.7075 | 0.8544 | +0.6327 | +0.3451 (1.57e-9) | +0.7143 |
| `FT ESM-2 150M` (`Top-2`) | 0.8865 | 0.5194 | — | *(0.9174 Top-3)* | +0.6706 | +0.3764 (3.41e-11) | +0.7143 |
| **`FT ESM-2 650M`** (`Top-2`) | **0.9182** | 0.4544 | **0.7463** | 0.9094 | +0.6742 | +0.3507 (8.14e-10) | +0.6429 |
| `FT ProtT5-XL` (`Top-2`) | 0.8947 | 0.4943 | 0.6887 | 0.9067 | +0.6886 | +0.4085 (4.33e-13) | +0.7143 |
| **`FT Ankh-Large`** (`Top-2`) | 0.9043 | 0.4903 | 0.7038 | **0.9098** | **+0.7096** | **+0.4666** (4.36e-17) | **+0.8214** |
| **`FT ESMC-6B`** (`Top-2`) | 0.9008 | **0.5405** | *(0.7013 10ep)* | *(0.9013 10ep)* | +0.6770 | +0.3578 (3.46e-10) | +0.6429 |

---

## Table 3 — Control #3: 35 Deduplicated WT GPCRs, PDB-Complex-Grouped 23/19 Non-GPCR TM Proteins, and Two-Site SERT (`7LIA`) Case Study
No SERT winner is bolded because the 17 crystallographic positives collapse to only two physical binding sites (`CHOL1` and `CHOL3`, $n_{\mathrm{sites}} = 2$).

| Finetuned pLM | WT 35 Full (Mapped) | WT 35 PR | NG-23 GPCR-OOD | NG-19 Joint CV | NG-19 PR | SERT GPCR-Only (`C1`/`C3`) | SERT Excl. `dDAT` (`C1`/`C3`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ESM-2 8M` | 0.9043 (0.8798) | 0.3891 | 0.6761 | 0.6979 | 0.0896 | 0.7572 (0.826/0.615) | 0.8242 (0.822/0.854) |
| `ESM-2 150M` | 0.9224 (0.9004) | 0.4585 | 0.7313 | 0.7711 | 0.1138 | 0.6981 (0.739/0.678) | 0.7363 (0.737/0.770) |
| `ESM-2 650M` | 0.9193 (0.8976) | 0.4587 | 0.6946 | 0.7628 | 0.1229 | 0.7620 (0.862/0.677) | 0.8133 (0.874/0.775) |
| `ProtT5-XL` | 0.9255 (0.9065) | **0.4894** | 0.7169 | 0.7479 | 0.1148 | 0.7794 (0.818/0.736) | 0.7942 (0.799/0.809) |
| `Ankh-Large` | 0.9242 (0.9042) | 0.4695 | 0.7092 | 0.7550 | 0.1283 | 0.8052 (0.862/0.751) | 0.8208 (0.849/0.803) |
| **`ESMC-6B`** | **0.9275** (0.9029) | 0.4682 | **0.7379** | **0.7781** | **0.1369** | 0.7634 | 0.7872 (0.827/0.725) |

---

## CHASER Interactive Web App, CLI & Pretrained Weights

1. **Download prebuilt 5-fold ensembles across ALL 6 pLM families** (stored in `models/*.pt`; hosted via [GitHub Releases `v1.0.0`](https://github.com/mukherjeesutanu/CHASER/releases/tag/v1.0.0), or reproducible via `app/train_inference_bundle.py` and `app/train_extra_models.py`):
   ```bash
   python3 download_models.py          # downloads recommended default (esm2_150m_ft_top2.pt, 190 MB)
   python3 download_models.py --all    # downloads all 8 model ensembles across all 6 pLMs
   ```
   - `esm2_150m_ft_top2.pt` (Recommended CPU laptop default, 5-fold OOF AUC `0.9108`)
   - `ankh_large_mlp.pt` (`0.9000`), `prott5_xl_mlp.pt` (`0.9016`), `esm2_650m_mlp.pt` (`0.8805`), `esm2_150m_joint_mlp.pt` (GPCR+Non-GPCR), `esm2_150m_mlp.pt` (`0.8935`), `esm2_8m_mlp.pt` (`0.8891`), and `esmc_6b_mlp.pt` (`0.8834`, 24+ GB RAM/GPU).
2. **Launch the CHASER Web App GUI** (`http://127.0.0.1:7860`):
   ```bash
   python3 launch_app.py --open
   ```
3. **Run batch FASTA predictions from CLI**:
   ```bash
   python3 predict_cli.py my_proteins.fasta -o hotspots.csv --model esm2_150m_ft_top2
   ```
4. **Optional local Docker container**:
   ```bash
   docker build -t chaser .
   docker run --rm -p 7860:7860 chaser
   ```

---

## Comparison with CholBindNet & Other Cholesterol-Binding Tools

| Tool | Input | Labels / Ground Truth | Architecture | Niche & Limitations vs. CHASER |
|---|---|---|---|---|
| **CHASER** (This Work) | **1D Sequence** | **CHAMP CG-MD + Xtal CLR** | **6 pLMs (Zero-shot, MLP, Top-2 FT)** | **Structure-free `<1s`/seq; beats 35-feat 3D env inside `LF-TM`; predicts WT & MD persistence** |
| **CholBindNet** (2026) | 3D PDB | `>800` PDB Xtal CLR (`<= 5 A`) | 3D-CNN + GNN/GCN/GAT + PU learning | Atom-level 3D interpretability; requires solved/modeled 3D PDB; trained on static Xtal only |
| **PLiCat** (2025) | 1D Sequence | 8 general lipid classes | `ESMC-300M` + BERT | Broad multi-lipid typing & residue attribution; not falsified on kinetic MD vs. 3D `LF-TM` |
| **CHAMP / PyLipID / MemProtMD** | 3D PDB | Martini 3 / physical force field | Coarse-grained MD simulation | Physics-based binding kinetics; requires 3D structure + hours–days MD compute |
| **CRAC / CARC / CCM** | 1D Seq / 3D | Unparameterized motif | Regex / triad matching | Near-random on CHAMP/Atlas (`0.4676` ROC-AUC); misses `>90%` dynamic sites |

---

## Reproduce the receptor analyses

From the repository root, run the following with Python 3.9+ and NumPy (tested on Solaris with NumPy 1.26.4). Both scripts use the five saved inputs in `outputs/`. No model downloads or training are required.

```bash
python analysis/audit.py
python analysis/paired.py
```

- [Accession audit](analysis/audit.txt) checks fold separation and WT mapping. Each metric reports pooled scores, accession count, macro scores, Ankh wins, mean paired difference and 95% limits. The final raw-label check runs only when the original Atlas files are present under `data/atlas/<pdb>/<pdb>_hot_spots.pdb`.
- [Solaris results](analysis/paired.txt) list input hashes and paired differences for fine-tuned Ankh-Large versus the structural environment forest. Metric columns give ROC-AUC and average precision. Rows of limits are the 2.5th and 97.5th percentiles of 10,000 draws of 35 accessions with replacement (seed 20261219). Each draw retains all structures of each sampled accession. These intervals condition on saved predictions.
- Precision at five residues averaged **71.4% versus 58.2%** (paired gain 13.1 percentage points, 95% interval 5.1–20.6). Precision is calculated per construct, then averaged within each accession and across accessions. Multiple residues may belong to one site.

## Reproducibility, Dependencies & License
- **Dependencies:** `requirements.txt` (`torch`, `transformers`, `esm`, `biopython`, `scikit-learn`, `scipy`, `matplotlib`, `numpy`, `requests`).
- **License:** MIT (`LICENSE`).
- **Revision Pipeline Scripts:**
  - `src/rev_local_suite.py` (35-feat `3D_Struct_Env_RF`, NanoShaper baseline, 4-covariate partial Spearman, `ZS_Emb_SterolContrast` 8M/150M, revised 150M Top-2/12ep, all-probe permutations)
  - `src/rev_bootstrap_10k.py` (`10,000`-resample structure-cluster bootstrap + Holm-Bonferroni paired tests)
  - `src/16_cholbindnet_head2head.py` (direct 750-checkpoint CholBindNet head-to-head benchmark)
  - `src/generate_si_tables_revised.py` & `src/12_make_figures.py`
