**Prof. Suman Chakrabarty**
Department of Chemical and Biological Sciences
S. N. Bose National Centre for Basic Sciences
Block JD, Sector III, Salt Lake, Kolkata 700106, India
E-mail: sumanc@bose.res.in

December 15, 2026

**Prof. Kenneth M. Merz, Jr.**
Editor-in-Chief
*Journal of Chemical Information and Modeling*
Michigan State University, East Lansing, Michigan, USA

**Subject:** Submission of Manuscript *"CHASER: Protein Language Model-based Cholesterol Hotspot Prediction Matching Coarse-Grained MD Residence Kinetics"* for consideration as an Article in *Journal of Chemical Information and Modeling*

Dear Prof. Merz,

We are pleased to submit our manuscript entitled **"CHASER: Protein Language Model-based Cholesterol Hotspot Prediction Matching Coarse-Grained MD Residence Kinetics"** by Sutanu Mukhopadhyay and Suman Chakrabarty for consideration for publication as a full Article in *Journal of Chemical Information and Modeling*.

Two recent studies in *JCIM* motivated this investigation: (1) Sotillo-Núñez et al. (*J. Chem. Inf. Model.* 2026, 66, 12667–12681), who introduced the coarse-grained MD-based Cholesterol Hot Spot Automated Mapping Protocol (CHAMP) and *GPCRCholesterolAtlas*, and (2) Sargsyan (*J. Chem. Inf. Model.* 2026, 66, 3363–3367), who demonstrated that protein language model (pLM) embeddings and attention heads encode binding-site chemistry directly from sequence. Predicting membrane cholesterol hotspots directly from primary amino acid sequence is substantially harder than short-range metal coordination because canonical linear patterns (*CRAC*/*CARC*) perform near-randomly (ROC-AUC = 0.4676) and lipid-facing sterol grooves lack conserved catalytic triads.

We present a comprehensive six-model evaluation—spanning ESM-2 (8M, 150M, 650M), ProtT5-XL, Ankh-Large, and EvolutionaryScale's 6B-parameter ESMC-6B—paired with rigorous structural, statistical, and out-of-distribution (OOD) controls:

1. **Uniform zero-shot baseline and equalized architectural comparison:** Under an *a priori* uniform zero-shot contrast score (`ZS_Emb_SterolContrast`), pretrained pLMs capture membrane sterol propensity (ROC-AUC = 0.8001, PR-AUC = 0.2378 for ProtT5-XL; 0.8042 for ESM-2 8M) over sliding-window hydropathy (0.7079). Under an equalized top-2-block, 12-epoch adaptation protocol and 5-fold Superfamily-Out CV (`<= 39.9%` cross-fold identity), Ankh-Large achieves ROC-AUC = 0.9124 [95% CI: 0.9043, 0.9204] and PR-AUC = 0.4810, outperforming 6B MLM-only ESMC-6B (0.8995, p_Holm < 0.001 over 10,000 protein-cluster bootstrap resamples).
2. **Surpassing context-aware 3D structural baselines inside the lipid-facing TM zone:** On the strict lipid-facing transmembrane subset (`LF-TM`, containing 65.5% of all GPCR hotspots), sequence-only Ankh-Large achieves ROC-AUC = 0.7949 (PR-AUC = 0.4874), significantly beating both our original 25-feature 3D random forest (0.7229, p_Holm < 0.001) and an upgraded 35-feature context-aware `3D_Struct_Env_RF` incorporating 8–12 Å packing density, half-sphere exposure, and hydrophobic/aromatic patch features (ROC-AUC = 0.7525, PR-AUC = 0.4244, p_Holm < 0.001).
3. **Quantitative agreement with CHAMP MD kinetics and pockets on held-out CB1 (`7FEE`):** Under strict Leave-Cannabinoid-Out evaluation, sequence-only predictions reproduce CHAMP kinetic contact persistence (`rho = 0.7096`), remain strongly predictive under simultaneous four-covariate partial Spearman correlation controlling for 3D rSASA, bilayer depth, window hydropathy, and residue hydropathy (`rho_partial = +0.4666`, `p = 4.36e-17`, whereas `3D_Struct_Env_RF` drops to `p = 0.0651` and MD-free NanoShaper cavity geometry points obtain only 0.6492 ROC-AUC), and rank CHAMP's NanoShaper pockets (`rho_pocket = 0.8214`).
4. **Wild-type immunity, complex-grouped cross-topology transfer, and exploratory attention:** Full-sequence WT GPCR accuracy spans 0.9043–0.9275 across 35 deduplicated receptors (0.8798–0.9065 mapped domain), generalizes across a PDB-complex-grouped panel of 19 strictly non-GPCR multi-pass TM proteins (ROC-AUC = 0.7781, ESMC-6B), and resolves `CHOL1`/`CHOL3` sterol grooves in a qualitative two-site OOD case study on human SERT (`7LIA`/`5I6X`, including an ablation excluding 50.6%-ID *Drosophila* DAT), with late-layer specialized attention heads surviving TM-matched node permutation and head-FWER multiplicity correction on SERT (`p_FWER < 0.001` in Ankh-Large).

All datasets, reproducible Python scripts, the **CHASER** (*CHolesterol Affinity Site Estimation from Representations*) web GUI, CLI, Hugging Face Spaces Docker deployment package, Supporting Information tables, and publication figures are provided, together with a direct 750-checkpoint comparison against CholBindNet and positioning alongside CholMine, RosettaCholesterol, PLiCat, CHAMP, PyLipID, and MemProtMD. This manuscript represents original work not published or under consideration elsewhere, and all authors have approved its submission. No conflicts of interest exist between the authors and the suggested reviewers below.

### Suggested Reviewers

1. **Prof. Giovanni Bottegoni**
   Department of Biomolecular Sciences, University of Urbino Carlo Bo, Urbino, Italy
   E-mail: giovanni.bottegoni@uniurb.it
   *Rationale:* Senior author of CHAMP (*J. Chem. Inf. Model.* 2026) and *GPCRCholesterolAtlas*; direct expertise in coarse-grained MD mapping of GPCR cholesterol hotspots.

2. **Prof. Phillip J. Stansfeld**
   School of Life Sciences and Department of Chemistry, University of Warwick, Coventry, UK
   E-mail: Phillip.Stansfeld@warwick.ac.uk
   *Rationale:* Lead developer of *MemProtMD* and automated membrane protein–lipid simulation pipelines.

3. **Dr. Jana Selent**
   Hospital del Mar Research Institute (IMIM) and Universitat Pompeu Fabra, Barcelona, Spain
   E-mail: jana.selent@upf.edu
   *Rationale:* Leader of *GPCRmd* and expert in GPCR dynamics and cholesterol allostery.

4. **Prof. David Hoksza**
   Faculty of Mathematics and Physics, Charles University, Prague, Czech Republic
   E-mail: david.hoksza@matfyz.cuni.cz
   *Rationale:* Recent *Bioinformatics* (2025) benchmark author evaluating pLM embeddings vs. 3D structure for ligand-binding residue prediction.

5. **Prof. Mark S. P. Sansom**
   Department of Biochemistry, University of Oxford, Oxford, UK
   E-mail: mark.sansom@bioch.ox.ac.uk
   *Rationale:* Pioneer in coarse-grained molecular dynamics of cholesterol–membrane protein binding sites.

Thank you for considering our manuscript.

Sincerely,

**Suman Chakrabarty** (Corresponding Author)
On behalf of Sutanu Mukhopadhyay and Suman Chakrabarty
