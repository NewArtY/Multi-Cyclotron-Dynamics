"""Fig.3 -- <eps_k>/mc^2 vs initial kinetic energy eps_k0/mc^2 in [0, 5] for
b = 1, 2, 3.  Lines: analytic (1 + eps_k0)(b^2 + 1)/2 - 1 (slopes 1.0/2.5/5.0).
Symbols: numeric points from the genuine ODE integration (src.ode_integrate),
read from figures/output/fig3_numeric_points.csv (regenerated if absent).
Vertical dashed lines mark the NR and UR limits.
"""

import os
import sys
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt

from src.physics import avg_ek_vs_initial_energy, slope_vs_initial_energy
from src.ode_integrate import fig3_numeric_points
from src.plotstyle import apply_style, save_fig, COLORS

_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "output", "fig3_numeric_points.csv")


def _load_points():
    if not os.path.exists(_CSV):
        fig3_numeric_points(csv_path=_CSV)
    pts = {}
    with open(_CSV, newline="") as f:
        for row in csv.DictReader(f):
            b = float(row["b"])
            pts.setdefault(b, ([], []))
            pts[b][0].append(float(row["eps_k0"]))
            pts[b][1].append(float(row["eps_k_numeric"]))
    return pts


def make():
    apply_style()
    x = np.linspace(0.0, 5.0, 400)
    pts = _load_points()

    specs = [(1.0, COLORS["blue"], "o"),
             (2.0, COLORS["vermilion"], "s"),
             (3.0, COLORS["green"], "^")]

    fig, ax = plt.subplots()
    for b, c, mk in specs:
        y = avg_ek_vs_initial_energy(x, b)
        s = float(slope_vs_initial_energy(b))
        ax.plot(x, y, color=c, ls="-",
                label=r"$b=%d$ (slope %.2f)" % (int(b), s))
        if b in pts:
            xs = np.array(pts[b][0])
            ys = np.array(pts[b][1])
            ax.plot(xs, ys, ls="none", marker=mk, mfc="none", mec=c, mew=1.1)

    # NR and UR limit markers
    ax.axvline(0.3, color=COLORS["grey"], ls="--", lw=0.8)
    ax.axvline(3.0, color=COLORS["grey"], ls="--", lw=0.8)
    ax.text(0.32, 27.5, "NR", fontsize=7, color=COLORS["black"], va="top")
    ax.text(3.05, 27.5, "UR", fontsize=7, color=COLORS["black"], va="top")

    ax.set_xlim(0, 5)
    ax.set_ylim(0, 30)
    ax.set_xlabel(r"$\varepsilon_{k0}/mc^2$")
    ax.set_ylabel(r"$\langle\varepsilon_k\rangle/mc^2$")
    ax.legend(loc="upper left", fontsize=7.2, handlelength=2.0,
              title=r"lines: analytic;  symbols: ODE", title_fontsize=6.6)
    fig.tight_layout(pad=0.3)
    return save_fig(fig, "fig3")


if __name__ == "__main__":
    for p in make():
        print("wrote", os.path.basename(p))
