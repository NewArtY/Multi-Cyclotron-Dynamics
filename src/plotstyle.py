"""plotstyle.py -- shared IEEE single-column matplotlib style and save helper.

Publication standards: figsize ~ (3.5, 2.6) in, 8-9 pt fonts, mathtext (no LaTeX
dependency), light grid, colorblind-friendly palette (Wong 2011), distinct
linestyles/markers, no title (captions live in the paper).  Deterministic.
"""

from __future__ import annotations

import os
import matplotlib

matplotlib.use("Agg")  # headless, deterministic
import matplotlib.pyplot as plt

MC2_MEV = 0.5109989

# Colorblind-safe qualitative palette (Wong, Nature Methods 8:441, 2011).
COLORS = {
    "blue":      "#0072B2",
    "vermilion": "#D55E00",
    "green":     "#009E73",
    "orange":    "#E69F00",
    "skyblue":   "#56B4E9",
    "purple":    "#CC79A7",
    "yellow":    "#F0E442",
    "black":     "#000000",
    "grey":      "#999999",
}

_OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "figures", "output")


def apply_style():
    """Apply the IEEE single-column rcParams."""
    plt.rcParams.update({
        "figure.figsize": (3.5, 2.6),
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.autolayout": False,
        "mathtext.default": "regular",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,  # embed TrueType (editable text in the PDF)
        "ps.fonttype": 42,
    })


def save_fig(fig, name, outdir=None):
    """Save ``fig`` as both a vector PDF and a 300-dpi PNG in the output dir.

    Returns the list of written file paths.
    """
    if outdir is None:
        outdir = _OUTDIR
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, "%s.%s" % (name, ext))
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths
