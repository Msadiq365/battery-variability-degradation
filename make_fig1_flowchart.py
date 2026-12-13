"""
make_fig1_flowchart.py  (Fig. 1: analysis pipeline schematic)

Usage:
    python make_fig1_flowchart.py [outdir]
Writes Fig_1_processing_flowchart.svg (editable) and .png (400 dpi) to outdir (default: revision_outputs).
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "none"  # keep SVG text editable
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "revision_outputs"
os.makedirs(OUT, exist_ok=True)

fig = plt.figure(figsize=(7.2, 7.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fc, ec=ec, lw=2.0))
    nt = title.count("\n") + 1
    ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=8,
            fontweight="bold", color="#1f2937" if ec == Gr else ec, linespacing=1.15)
    ax.text(x + w / 2, y + h - 1.3 - nt * 2.9 - 1.0, body, ha="center", va="top",
            fontsize=7, color="#111827", linespacing=1.3)


def arrow(x1, y1, x2, y2, c="#374151"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 lw=1.5, color=c, shrinkA=0, shrinkB=0))


B, G, O, P, Gr, FG = "#1d4ed8", "#15803d", "#c2410c", "#6d28d9", "#475569", "#f1f5f9"
FILL = {B: "#dbeafe", G: "#dcfce7", P: "#ede9fe", O: "#ffedd5"}
box(12, 89, 76, 10, "1. Raw data: Lu et al. (2022), 77 LISHEN LR1865SZ cells",
    "Two workbooks per cell: preliminary (cycles 1 to 21, 0.5C CC-CV charge)\n"
    "and protocol (101 cycles); both numbered from cycle 1", FG, Gr)
arrow(50, 89, 50, 86.4)
box(12, 74, 76, 12.4, "2. Processing",
    "Each workbook processed separately (no merge on cycle index)\n"
    "Excluded: cells #2, #10, #13, #16, #19 (missing a workbook)\n"
    "72 cells retained: 55 random-rate; 17 fixed-rate (1C: 4, 2C: 8, 3C: 5)", FG, Gr)
arrow(50, 74, 50, 71.4)
box(12, 59, 76, 12.4, "3. Per-cell quantities",
    "Q_ref = mean discharge capacity of preliminary cycles 2 to 6\n"
    "Charge level per cycle = median charge current mapped to 1C, 2C or 3C\n"
    "Retention on two bases: at the cycling rate, and in 1C blocks only", FG, Gr)
for xc in (13, 38, 63, 87.5):
    arrow(50, 59, xc, 54.3)
bw, bh, by = 23, 27, 27
box(1.5, by, bw, bh, "A. Fixed-rate\nreference curves",
    "17 fixed cells\nMean curve F_k(n)\nper charge rate\n(power law as\nsensitivity)\nCycles to 80%", FILL[B], B)
box(26.5, by, bw, bh, "B. Superposition\ntest",
    "55 random cells\nCycle-based (Miner)\nvs capacity-based\nResidual = obs − pred\nNull calibration,\nbootstrap, jackknife", FILL[G], G)
box(51.5, by, bw, bh, "C. Model\nbenchmark",
    "72 cells, target D_log\nRidge, RF, SVR,\nGP, XGBoost\nThree validation\nschemes (cell, group,\nfixed → random)", FILL[P], P)
box(76.5, by, bw - 1, bh, "D. Applied\ncase",
    "SAURAN 1-min PV\nand wind, 27 days\nEMA, ramp-rate,\nramp-rate + 1C cap\n15 min, 30 min, 1 h\nMonte Carlo cost", FILL[O], O)
arrow(24.7, by + 5, 26.3, by + 5, B)
oy = 11.5
for xc, t, c in ((13, "Fig. 2\nretention and life", B), (38, "Figs. 3, 4\nresiduals by basis", G),
                 (63, "Fig. 5\nR² by scheme", P), (87.5, "Fig. 6, Table 2\nlife and cost", O)):
    arrow(xc, by, xc, oy + 8.3, c)
    ax.add_patch(FancyBboxPatch((xc - 10.5, oy), 21, 8, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc="white", ec=c, lw=2.0))
    ax.text(xc, oy + 4, t, ha="center", va="center", fontsize=7, color="0.1", linespacing=1.3)
ax.text(50, 6.3, "Fixed-rate fade curves and laws from A are the inputs to B (superposition) and D (battery life)",
        ha="center", fontsize=7, color=B)
ax.text(50, 2.6, "Code: github.com/Msadiq365/battery-variability-degradation",
        ha="center", fontsize=7, color="0.35")
for ext in ("svg", "png"):
    fig.savefig(os.path.join(OUT, f"Fig_1_processing_flowchart.{ext}"), dpi=400, bbox_inches="tight")
print("written: Fig_1_processing_flowchart.svg and .png in", OUT)
