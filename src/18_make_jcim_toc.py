"""Generate a text-free, software-only ACS JCIM Table of Contents (TOC) graphic
strictly adhering to ACS JCIM dimensions (3.25 in x 1.75 in = 8.25 cm x 4.45 cm):
  Left:   Colorful real GPCR TM4 MSA matrix + conservation histogram (from atlas_dataset.json)
  Center: Vector neural network + real CB1 Ankh-Large hotspot probability trace
  Right:  Ray-traced PyMOL 3D membrane protein (CB1 7FEE) with CHAMP cholesterol hotspots as red spheres
          composited over an OPM-aligned lipid bilayer membrane slab.

Exports exact 3.25 x 1.75 in vector-hybrid PDF plus 600-DPI PNG and LZW-compressed TIFF (1950 x 1050 px).
"""

import json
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

AA_COLORS = {
    **{a: "#f59e0b" for a in "LIVMA"},     # Aliphatic hydrophobic -> amber-gold
    **{a: "#7c3aed" for a in "WFY"},       # Aromatic -> deep violet
    **{a: "#10b981" for a in "STNQC"},     # Polar uncharged -> emerald
    **{a: "#2563eb" for a in "KRH"},       # Positively charged -> cobalt blue
    **{a: "#dc2626" for a in "DE"},        # Negatively charged -> crimson
    **{a: "#ec4899" for a in "PG"},        # Pro/Gly -> magenta-rose
}


def extract_real_gpcr_msa():
    """Extract real aligned 16-mer TM4 segments around W4.50 across 10 diverse Atlas GPCRs."""
    atlas = json.load(open(os.path.join(OUT_DIR, "atlas_dataset.json")))
    targets = [
        "7fee", "7wc4", "6drz", "8dpf", "7sk3",
        "7cfn", "8h8j", "6pt2", "7f9y", "8du3",
    ]
    rows = []
    by_pdb = {r["pdb_id"].lower(): r for r in atlas}
    for pid in targets:
        r = by_pdb[pid]
        s = r["sequence"]
        m = re.search(r"[DE]R[YFW]", s)
        start = m.end()
        sub = s[start : start + 65]
        for j in range(18, min(48, len(sub))):
            if sub[j] == "W":
                wj = start + j
                win = s[wj - 5 : wj + 11]  # 16 columns, W4.50 at col 5
                rows.append(win)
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
set_color gpcr_steel, [0.22, 0.48, 0.73]
color gpcr_steel, cb1
set cartoon_fancy_helices, 1
set cartoon_helix_radius, 2.05
set cartoon_oval_length, 1.35
set cartoon_oval_width, 0.36
set cartoon_loop_radius, 0.26
show spheres, hs_ca
set_color hs_crimson, [0.90, 0.11, 0.14]
color hs_crimson, hs_ca
set sphere_scale, 1.34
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
zoom cb1, 2.0
ray 1200, 1600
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

    im = Image.open(out_png).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
        im.save(out_png)
    return im


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    msa_rows = extract_real_gpcr_msa()

    tmp_3d = "/tmp/jcim_toc_cb1_pymol_notext.png"
    im_3d = render_pymol_cb1(tmp_3d)
    pankh = np.load(os.path.join(OUT_DIR, "preds_ankh_large.npz"))["ft_7fee"]

    # Exact ACS JCIM TOC size: 3.25 in x 1.75 in (8.25 cm x 4.45 cm)
    W_IN, H_IN = 3.25, 1.75
    aspect = W_IN / H_IN
    fig = plt.figure(figsize=(W_IN, H_IN), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cards = [
        (0.014, 0.055, 0.328, 0.89, "#f8fafc", "#cbd5e1"),
        (0.396, 0.055, 0.246, 0.89, "#f8fafc", "#cbd5e1"),
        (0.696, 0.055, 0.290, 0.89, "#f8fafc", "#cbd5e1"),
    ]
    for x0, y0, w, h, fc, ec in cards:
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.006,rounding_size=0.02",
                             facecolor=fc, edgecolor=ec, linewidth=0.65, zorder=1)
        ax.add_patch(box)

    # ---------------- PANEL 1: TEXT-FREE COLORFUL GPCR MSA ----------------
    n_cols = len(msa_rows[0])
    n_rows = len(msa_rows)
    grid_x0, grid_x1 = 0.032, 0.333
    grid_y0, grid_y1 = 0.095, 0.745
    cw = (grid_x1 - grid_x0) / n_cols
    rh = (grid_y1 - grid_y0) / n_rows

    # Conservation histogram above MSA columns
    cons_y0 = 0.770
    cons_h = 0.145
    for c in range(n_cols):
        col_aas = [seq[c] for seq in msa_rows]
        max_freq = max(col_aas.count(a) for a in set(col_aas)) / n_rows
        bar_col = "#dc2626" if c == 5 else ("#2563eb" if max_freq >= 0.50 else "#94a3b8")
        rect = patches.Rectangle((grid_x0 + c * cw + cw * 0.12, cons_y0), cw * 0.76, cons_h * max_freq,
                                 facecolor=bar_col, edgecolor="none", zorder=3)
        ax.add_patch(rect)

    # Colorful residue blocks with single-letter amino acids (all other titles/labels omitted)
    for r_idx, seq in enumerate(msa_rows):
        y_top = grid_y1 - (r_idx + 1) * rh
        for c_idx, aa in enumerate(seq):
            bg = AA_COLORS.get(aa, "#64748b")
            tile = patches.Rectangle((grid_x0 + c_idx * cw, y_top), cw, rh,
                                     facecolor=bg, edgecolor="white", linewidth=0.35, alpha=0.92, zorder=2)
            ax.add_patch(tile)
            ax.text(grid_x0 + (c_idx + 0.5) * cw, y_top + rh * 0.48, aa, ha="center", va="center",
                    fontsize=3.6, fontweight="bold", family="monospace", color="white", zorder=3)

    # Frame conserved W4.50 column cleanly
    w_box = patches.Rectangle((grid_x0 + 5 * cw, grid_y0), cw, grid_y1 - grid_y0,
                              facecolor="none", edgecolor="#0f172a", linewidth=0.85, zorder=5)
    ax.add_patch(w_box)

    # ---------------- ARROW 1 ----------------
    arr1 = FancyArrowPatch((0.351, 0.50), (0.391, 0.50), arrowstyle="-|>,head_length=3.0,head_width=2.1",
                           linewidth=1.5, color="#0f172a", zorder=6)
    ax.add_patch(arr1)

    # ---------------- PANEL 2: TEXT-FREE NEURAL NETWORK + SPARKLINE ----------------
    layer_x = [0.432, 0.492, 0.552, 0.612]
    layer_n = [6, 5, 4, 2]
    layer_cols = ["#3b82f6", "#6366f1", "#8b5cf6", "#ef4444"]
    nn_y0, nn_y1 = 0.345, 0.905

    coords_by_layer = []
    for lx, n_nodes in zip(layer_x, layer_n):
        span = (nn_y1 - nn_y0) * (0.42 if n_nodes == 2 else (0.70 if n_nodes == 4 else (0.85 if n_nodes == 5 else 1.0)))
        ymid = 0.5 * (nn_y0 + nn_y1)
        ys = np.linspace(ymid - span / 2, ymid + span / 2, n_nodes)
        coords_by_layer.append([(lx, float(y)) for y in ys])

    rng = np.random.default_rng(7)
    for li in range(len(coords_by_layer) - 1):
        for (x1, y1) in coords_by_layer[li]:
            for (x2, y2) in coords_by_layer[li + 1]:
                wt = rng.uniform(0.25, 1.0)
                ec = "#dc2626" if (li == len(coords_by_layer) - 2 and y2 > 0.60 and wt > 0.55) else "#64748b"
                ax.plot([x1, x2], [y1, y2], color=ec, lw=0.30 + 0.50 * wt, alpha=0.25 + 0.45 * wt, zorder=2)

    for li, (pts, col) in enumerate(zip(coords_by_layer, layer_cols)):
        ry = 0.030 if li < 3 else 0.034
        rx = ry / aspect
        for ni, (nx, ny) in enumerate(pts):
            nc = ("#dc2626" if ni == 1 else "#94a3b8") if li == len(coords_by_layer) - 1 else col
            circ = patches.Ellipse((nx, ny), width=2 * rx, height=2 * ry,
                                   facecolor=nc, edgecolor="#0f172a", linewidth=0.55, zorder=4)
            ax.add_patch(circ)

    # Real CB1 probability profile curve (zero text)
    sp_ax = fig.add_axes([0.415, 0.095, 0.214, 0.195])
    seg = pankh[122:172]
    sp_ax.fill_between(np.arange(len(seg)), seg, 0, color="#fecaca", alpha=0.85)
    sp_ax.plot(np.arange(len(seg)), seg, color="#dc2626", lw=0.9)
    sp_ax.axhline(0.5, color="#64748b", ls=":", lw=0.45)
    sp_ax.set_ylim(0, 1.05)
    sp_ax.set_xlim(0, len(seg) - 1)
    sp_ax.set_xticks([])
    sp_ax.set_yticks([])
    for sp in ("top", "right"):
        sp_ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        sp_ax.spines[sp].set_color("#94a3b8")
        sp_ax.spines[sp].set_linewidth(0.5)

    # ---------------- ARROW 2 ----------------
    arr2 = FancyArrowPatch((0.651, 0.50), (0.691, 0.50), arrowstyle="-|>,head_length=3.0,head_width=2.1",
                           linewidth=1.5, color="#0f172a", zorder=6)
    ax.add_patch(arr2)

    # ---------------- PANEL 3: REAL PYMOL 3D MEMBRANE PROTEIN + RED SPHERES ----------------
    bilayer = patches.Rectangle((0.698, 0.255), 0.281, 0.455,
                                facecolor="#fef3c7", edgecolor="none", alpha=0.60, zorder=2)
    ax.add_patch(bilayer)
    ax.plot([0.698, 0.979], [0.710, 0.710], color="#d97706", ls="--", lw=0.70, alpha=0.85, zorder=2)
    ax.plot([0.698, 0.979], [0.255, 0.255], color="#d97706", ls="--", lw=0.70, alpha=0.85, zorder=2)

    ax_3d = fig.add_axes([0.708, 0.075, 0.262, 0.850], zorder=4)
    ax_3d.imshow(np.asarray(im_3d))
    ax_3d.axis("off")

    out_png = os.path.join(FIG_DIR, "toc_graphic.png")
    out_pdf = os.path.join(FIG_DIR, "toc_graphic.pdf")
    out_tif = os.path.join(FIG_DIR, "toc_graphic.tif")
    fig.savefig(out_png, dpi=600)  # 3.25 x 1.75 in @ 600 DPI -> 1950 x 1050 px
    fig.savefig(out_pdf)
    plt.close(fig)

    # Also save LZW-compressed 600 DPI TIFF for ACS JCIM upload convenience
    Image.open(out_png).save(out_tif, compression="tiff_lzw", dpi=(600, 600))
    if os.path.exists(tmp_3d):
        os.remove(tmp_3d)
    print(f"Saved text-free JCIM TOC ({W_IN}x{H_IN} in, {Image.open(out_png).size} @ 600 DPI): {out_png}, {out_pdf}, {out_tif}")


if __name__ == "__main__":
    main()
