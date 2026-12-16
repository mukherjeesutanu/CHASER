"""Generate a publication-grade ACS JCIM Table of Contents (TOC) graphic
purely from real project data and software rendering (no AI image generation):
  Left:   Colorful real GPCR TM4 MSA snapshot (from atlas_dataset.json) + conservation bars
  Center: Vector neural network + real CB1 Ankh-Large hotspot prediction trace
  Right:  Ray-traced PyMOL 3D membrane protein (CB1 7FEE) with CHAMP cholesterol hotspots as red spheres
          composited over an OPM-aligned lipid bilayer membrane slab.

Outputs 600-DPI-equivalent 1950x1050 PNG (3.25 in x 1.75 in ACS JCIM aspect 1.857:1) and PDF.
"""

import json
import math
import os
import re
import subprocess
import tempfile

import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs")
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
PYMOL_BIN = "/home/sutanu/anaconda3/envs/pymol_os/bin/pymol"

# Standard Clustal/Zappo residue color palette (distinct, colorblind-aware, crisp on white)
AA_COLORS = {
    **{a: "#f59e0b" for a in "LIVMA"},     # Aliphatic hydrophobic -> amber-gold
    **{a: "#7c3aed" for a in "WFY"},       # Aromatic -> deep violet
    **{a: "#10b981" for a in "STNQC"},     # Polar uncharged -> emerald
    **{a: "#2563eb" for a in "KRH"},       # Positively charged -> cobalt blue
    **{a: "#dc2626" for a in "DE"},        # Negatively charged -> crimson
    **{a: "#ec4899" for a in "PG"},        # Special conformation -> magenta-rose
}


def extract_real_gpcr_msa():
    """Extract real aligned 14-mer TM4 segments around W4.50 across 7 GPCR superfamilies."""
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    targets = [
        ("7FEE CB1", "7fee"),
        ("7WC4 5HT", "7wc4"),
        ("6DRZ M4R", "6drz"),
        ("8DPF A2A", "8dpf"),
        ("7SK3 B1R", "7sk3"),
        ("7CFN PR ", "7cfn"),
        ("8H8J GPR", "8h8j"),
    ]
    rows = []
    by_pdb = {r["pdb_id"].lower(): r for r in atlas}
    for label, pid in targets:
        r = by_pdb[pid]
        s = r["sequence"]
        m = re.search(r"[DE]R[YFW]", s)
        start = m.end()
        sub = s[start : start + 65]
        for j in range(18, min(48, len(sub))):
            if sub[j] == "W":
                wj = start + j
                win = s[wj - 5 : wj + 9]  # 14 columns, W4.50 at col 5
                if sum(c in "LIVFWYMA" for c in win) >= 8:
                    rows.append((label, win))
                    break
    return rows


def render_pymol_cb1(out_png: str):
    """Ray-trace OPM-aligned CB1 (7FEE) with 22 CHAMP hotspots as bright red spheres via PyMOL."""
    pdb_path = os.path.join(DATA_DIR, "atlas", "7fee", "7fee_aa.pdb")
    c7 = json.load(open(os.path.join(OUT_DIR, "champ_7fee.json")))
    hs_res = [str(c7["resids"][i]) for i, lb in enumerate(c7["labels_champ"]) if lb == 1]
    sel_expr = "+".join(hs_res)

    pml = f"""
load {pdb_path}, cb1
hide everything
remove hydro
select hotspots, resi {sel_expr}
select hs_ca, hotspots and name CA
show cartoon, cb1
set_color gpcr_steel, [0.23, 0.48, 0.72]
color gpcr_steel, cb1
set cartoon_fancy_helices, 1
set cartoon_helix_radius, 2.05
set cartoon_oval_length, 1.35
set cartoon_oval_width, 0.36
set cartoon_loop_radius, 0.25
show spheres, hs_ca
set_color hs_crimson, [0.88, 0.11, 0.14]
color hs_crimson, hs_ca
set sphere_scale, 1.32
set sphere_quality, 4
set ray_opaque_background, 0
bg_color white
set ray_trace_mode, 1
set ray_trace_gain, 0.08
set antialias, 2
set ambient, 0.44
set direct, 0.56
set reflect, 0.35
set spec_reflect, 0.45
set spec_power, 200
set depth_cue, 0
set orthoscopic, 1
reset
turn x, -90
turn y, 142
center cb1
zoom cb1, 2.5
ray 1100, 1450
png {out_png}, dpi=300
quit
"""
    with tempfile.NamedTemporaryFile("w", suffix=".pml", delete=False) as tf:
        tf.write(pml)
        pml_path = tf.name
    try:
        subprocess.run([PYMOL_BIN, "-c", "-Q", pml_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        if os.path.exists(pml_path):
            os.remove(pml_path)

    # Crop transparent border cleanly while preserving vertical membrane center
    im = Image.open(out_png).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
        im.save(out_png)
    return im


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    msa_rows = extract_real_gpcr_msa()

    tmp_3d = "/tmp/jcim_toc_cb1_pymol.png"
    im_3d = render_pymol_cb1(tmp_3d)

    # Real CB1 Ankh-Large prediction trace (residues around TM4-TM5 W241/I243/I245/I247)
    pankh = np.load(os.path.join(OUT_DIR, "preds_ankh_large.npz"))["ft_7fee"]

    # ACS JCIM TOC spec: 3.25 in x 1.75 in (ratio 1.857:1). Build at 2x (6.5 x 3.5 in) and save 300 DPI = 1950x1050 px
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    })
    fig = plt.figure(figsize=(6.5, 3.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle rounded cards for the 3 visual stages (use figure aspect 6.5/3.5 to keep circles truly round!)
    aspect = 6.5 / 3.5
    cards = [
        (0.014, 0.06, 0.342, 0.88, "#f8fafc", "#cbd5e1"),
        (0.396, 0.06, 0.252, 0.88, "#f8fafc", "#cbd5e1"),
        (0.688, 0.06, 0.298, 0.88, "#f8fafc", "#cbd5e1"),
    ]
    for x0, y0, w, h, fc, ec in cards:
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.006,rounding_size=0.018",
                             facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=1)
        ax.add_patch(box)

    # ---------------- PANEL 1: REAL GPCR MSA SNAPSHOT ----------------
    ax.text(0.185, 0.895, "Multiple Sequence Alignment", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#0f172a", zorder=4)
    ax.text(0.185, 0.842, "Class A GPCR TM4 (W4.50 motif)", ha="center", va="center",
            fontsize=6.4, color="#475569", zorder=4)

    n_cols = len(msa_rows[0][1])
    n_rows = len(msa_rows)
    grid_x0, grid_x1 = 0.095, 0.348
    grid_y0, grid_y1 = 0.195, 0.685
    cw = (grid_x1 - grid_x0) / n_cols
    rh = (grid_y1 - grid_y0) / n_rows

    # Conservation track directly above MSA columns
    cons_y0 = 0.702
    cons_h = 0.095
    for c in range(n_cols):
        col_aas = [seq[c] for _, seq in msa_rows]
        max_freq = max(col_aas.count(a) for a in set(col_aas)) / n_rows
        bar_col = "#dc2626" if c == 5 else ("#2563eb" if max_freq >= 0.50 else "#94a3b8")
        rect = patches.Rectangle((grid_x0 + c * cw + cw * 0.14, cons_y0), cw * 0.72, cons_h * max_freq,
                                 facecolor=bar_col, edgecolor="none", zorder=3)
        ax.add_patch(rect)
    ax.text(0.056, cons_y0 + cons_h * 0.42, "Cons.", ha="center", va="center", fontsize=6.0, color="#475569", fontweight="bold")

    # MSA colored tiles & amino acid single-letter codes
    for r_idx, (lbl, seq) in enumerate(msa_rows):
        y_top = grid_y1 - (r_idx + 1) * rh
        ax.text(grid_x0 - 0.007, y_top + rh * 0.5, lbl[:4], ha="right", va="center",
                fontsize=6.0, fontweight="bold" if r_idx == 0 else "normal",
                family="monospace", color="#b91c1c" if r_idx == 0 else "#334155", zorder=4)
        for c_idx, aa in enumerate(seq):
            bg = AA_COLORS.get(aa, "#64748b")
            tile = patches.Rectangle((grid_x0 + c_idx * cw, y_top), cw, rh,
                                     facecolor=bg, edgecolor="white", linewidth=0.5, alpha=0.92, zorder=2)
            ax.add_patch(tile)
            ax.text(grid_x0 + (c_idx + 0.5) * cw, y_top + rh * 0.48, aa, ha="center", va="center",
                    fontsize=5.9, fontweight="bold", family="monospace", color="white", zorder=3)

    # Highlight conserved W4.50 column
    w_box = patches.Rectangle((grid_x0 + 5 * cw, grid_y0), cw, grid_y1 - grid_y0,
                              facecolor="none", edgecolor="#0f172a", linewidth=1.2, zorder=5)
    ax.add_patch(w_box)

    # Color-coded compact chemistry swatches along bottom of Panel 1 (spaced cleanly to avoid overlap)
    swatches = [
        (0.023, "#f59e0b", "Aliph."),
        (0.085, "#7c3aed", "Arom."),
        (0.148, "#10b981", "Polar"),
        (0.207, "#2563eb", "Charged"),
        (0.282, "#ec4899", "Pro/Gly"),
    ]
    for sx, scol, slbl in swatches:
        ax.add_patch(patches.Rectangle((sx, 0.105), 0.011, 0.022, facecolor=scol, edgecolor="none", zorder=4))
        ax.text(sx + 0.014, 0.115, slbl, ha="left", va="center", fontsize=5.2, color="#334155", fontweight="bold", zorder=4)

    # ---------------- ARROW 1 ----------------
    arr1 = FancyArrowPatch((0.359, 0.50), (0.394, 0.50), arrowstyle="-|>,head_length=6.5,head_width=4.2",
                           linewidth=2.4, color="#0f172a", zorder=6)
    ax.add_patch(arr1)

    # ---------------- PANEL 2: NEURAL NETWORK ----------------
    ax.text(0.522, 0.895, "Protein Language Model", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#0f172a", zorder=4)
    ax.text(0.522, 0.842, "CHASER Neural Predictor", ha="center", va="center",
            fontsize=6.4, color="#475569", zorder=4)

    # Multi-layer neural network nodes (true aspect-corrected circles via Ellipse)
    layer_x = [0.432, 0.492, 0.552, 0.612]
    layer_n = [6, 5, 4, 2]
    layer_cols = ["#3b82f6", "#6366f1", "#8b5cf6", "#ef4444"]
    nn_y0, nn_y1 = 0.34, 0.77

    coords_by_layer = []
    for lx, n_nodes in zip(layer_x, layer_n):
        span = (nn_y1 - nn_y0) * (0.42 if n_nodes == 2 else (0.72 if n_nodes == 4 else (0.86 if n_nodes == 5 else 1.0)))
        ymid = 0.5 * (nn_y0 + nn_y1)
        ys = np.linspace(ymid - span / 2, ymid + span / 2, n_nodes)
        coords_by_layer.append([(lx, float(y)) for y in ys])

    rng = np.random.default_rng(7)
    for li in range(len(coords_by_layer) - 1):
        for (x1, y1) in coords_by_layer[li]:
            for (x2, y2) in coords_by_layer[li + 1]:
                wt = rng.uniform(0.25, 1.0)
                ec = "#dc2626" if (li == len(coords_by_layer) - 2 and y2 > 0.55 and wt > 0.55) else "#64748b"
                ax.plot([x1, x2], [y1, y2], color=ec, lw=0.45 + 0.75 * wt, alpha=0.25 + 0.45 * wt, zorder=2)

    for li, (pts, col) in enumerate(zip(coords_by_layer, layer_cols)):
        ry = 0.025 if li < 3 else 0.028
        rx = ry / aspect
        for ni, (nx, ny) in enumerate(pts):
            nc = ("#dc2626" if ni == 1 else "#94a3b8") if li == len(coords_by_layer) - 1 else col
            circ = patches.Ellipse((nx, ny), width=2 * rx, height=2 * ry,
                                   facecolor=nc, edgecolor="#0f172a", linewidth=0.85, zorder=4)
            ax.add_patch(circ)

    # Real Ankh-Large CB1 probability sparkline beneath NN nodes (TM4 region idx 122..172)
    sp_ax = fig.add_axes([0.415, 0.115, 0.214, 0.150])
    seg = pankh[122:172]
    sp_ax.fill_between(np.arange(len(seg)), seg, 0, color="#fecaca", alpha=0.85)
    sp_ax.plot(np.arange(len(seg)), seg, color="#dc2626", lw=1.25)
    sp_ax.axhline(0.5, color="#64748b", ls=":", lw=0.6)
    sp_ax.set_ylim(0, 1.05)
    sp_ax.set_xlim(0, len(seg) - 1)
    sp_ax.set_xticks([])
    sp_ax.set_yticks([])
    for sp in ("top", "right"):
        sp_ax.spines[sp].set_visible(False)
    sp_ax.spines["left"].set_color("#94a3b8")
    sp_ax.spines["bottom"].set_color("#94a3b8")
    sp_ax.set_title("Per-residue P(hotspot)", fontsize=5.9, color="#334155", fontweight="bold", pad=2.0)

    # ---------------- ARROW 2 ----------------
    arr2 = FancyArrowPatch((0.651, 0.50), (0.686, 0.50), arrowstyle="-|>,head_length=6.5,head_width=4.2",
                           linewidth=2.4, color="#0f172a", zorder=6)
    ax.add_patch(arr2)

    # ---------------- PANEL 3: REAL PYMOL 3D STRUCTURE + MEMBRANE ----------------
    ax.text(0.837, 0.895, "3D Membrane Protein", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#0f172a", zorder=4)
    ax.text(0.837, 0.842, "CB1 (7FEE) + Sterol Hotspots", ha="center", va="center",
            fontsize=6.4, color="#475569", zorder=4)

    # Subtle translucent bilayer slab across TM middle behind the PyMOL structure
    bilayer = patches.Rectangle((0.696, 0.29), 0.282, 0.36,
                                facecolor="#fef3c7", edgecolor="none", alpha=0.58, zorder=2)
    ax.add_patch(bilayer)
    ax.plot([0.696, 0.978], [0.65, 0.65], color="#d97706", ls="--", lw=0.95, alpha=0.8, zorder=2)
    ax.plot([0.696, 0.978], [0.29, 0.29], color="#d97706", ls="--", lw=0.95, alpha=0.8, zorder=2)
    ax.text(0.703, 0.630, "Lipid\nBilayer", fontsize=5.2, color="#b45309", fontweight="bold", va="top", zorder=3)

    # Place PyMOL RGBA image cleanly inside Panel 3
    ax_3d = fig.add_axes([0.722, 0.145, 0.236, 0.660], zorder=4)
    ax_3d.imshow(np.asarray(im_3d))
    ax_3d.axis("off")

    # True circular legend dot at bottom of Panel 3
    dot_ry = 0.015
    leg_dot = patches.Ellipse((0.752, 0.115), width=2 * dot_ry / aspect, height=2 * dot_ry,
                              facecolor="#e11d48", edgecolor="#7f1d1d", lw=0.7, zorder=5)
    ax.add_patch(leg_dot)
    ax.text(0.768, 0.115, "Cholesterol Hotspots", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#991b1b", zorder=5)

    out_png = os.path.join(FIG_DIR, "toc_graphic.png")
    out_pdf = os.path.join(FIG_DIR, "toc_graphic.pdf")
    fig.savefig(out_png, dpi=300)  # 6.5x3.5 in @ 300 dpi = 1950x1050 px (600 dpi @ 3.25x1.75 in ACS spec)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved real software-generated JCIM TOC -> {out_png} ({Image.open(out_png).size}) and {out_pdf}")


if __name__ == "__main__":
    main()
