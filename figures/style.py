"""Springer Nature journal figure style shared by the make_figures.py scripts.

Widths: 84 mm (single column) or 174 mm (double column). 7 pt serif text,
0.5 pt axes lines, Okabe-Ito colours, no grid, no title inside the figure.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
SINGLE, DOUBLE = 84 * MM, 174 * MM

# Okabe-Ito colour-blind-safe palette
OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
    "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
    "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 150,
})


def new_fig(width, height_mm, **kw):
    return plt.subplots(figsize=(width, height_mm * MM), **kw)


def panel(ax, letter):
    """Bold panel letter, top-left outside the axes (multi-panel figures only)."""
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", ha="right", va="bottom")


def save(fig, outdir, name):
    os.makedirs(os.path.join(outdir, "png"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "pdf"), exist_ok=True)
    fig.savefig(os.path.join(outdir, "png", name + ".png"), dpi=600,
                bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(outdir, "pdf", name + ".pdf"),
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
