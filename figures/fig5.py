"""Fig.5 -- Comparative <eps_k>/mc^2 vs b in [0, 5] for the three configurations
on a log-y axis (to display e^{b^2} vs b^2 vs b together):
  curve 1  multi-cyclotron  (b^2 - 1)/2        (~ b^2, red;   valid b >= 1)
  curve 2  CP wave          sqrt(1+b^2/2) - 1  (~ b,   green)
  curve 3  Redmond          cosh(b^2/2) - 1    (~ e^{b^2}, blue)
Markers: crossing of curves 1 & 2 at b = 3^{1/4} ~= 1.316 (<eps_k> ~= 0.187 MeV);
point b = 2 on curve 1 = 1.5 mc^2 (~0.766 MeV).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt

from src.physics import (avg_ek_multicyclotron, avg_ek_cp_wave, avg_ek_redmond,
                         crossing_b, MC2_MEV)
from src.plotstyle import apply_style, save_fig, COLORS


def make():
    apply_style()
    b = np.linspace(0.0, 5.0, 700)
    b_multi = np.linspace(1.0, 5.0, 600)   # multi-cyclotron valid for b >= 1

    fig, ax = plt.subplots()
    ax.semilogy(b, avg_ek_redmond(b), color=COLORS["blue"], ls="-",
                label=r"3: Redmond $\cosh(b^2/2)-1\ (\sim e^{b^2})$")
    ax.semilogy(b_multi, avg_ek_multicyclotron(b_multi), color=COLORS["vermilion"],
                ls="--", label=r"1: multi-cyclotron $(b^2-1)/2\ (\sim b^2)$")
    ax.semilogy(b, avg_ek_cp_wave(b), color=COLORS["green"], ls="-.",
                label=r"2: CP wave $\sqrt{1+b^2/2}-1\ (\sim b)$")

    # crossing of curves 1 & 2
    bx, ex = crossing_b()
    ax.plot([bx], [ex], marker="o", ms=6, color=COLORS["black"], zorder=6)
    ax.annotate(r"$1\cap2$: $b\approx1.32$" "\n" r"$0.366\,mc^2\approx0.187$ MeV",
                xy=(bx, ex), xytext=(0.15, 0.02), fontsize=6.0,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=COLORS["black"]))

    # point b = 2 on multi-cyclotron
    y2 = float(avg_ek_multicyclotron(2.0))
    ax.plot([2.0], [y2], marker="D", ms=6, color=COLORS["vermilion"],
            mec=COLORS["black"], mew=0.7, zorder=6)
    ax.annotate(r"$b{=}2$ (curve 1): $1.5\,mc^2\approx0.766$ MeV",
                xy=(2.0, y2), xytext=(2.5, 45), fontsize=6.0,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=COLORS["black"]))

    ax.set_xlim(0, 5)
    ax.set_ylim(1e-2, 1e5)
    ax.set_xlabel(r"$b = c|\Pi_0|/\mathcal{I}$")
    ax.set_ylabel(r"$\langle\varepsilon_k\rangle/mc^2$")
    ax.legend(loc="upper left", fontsize=6.2, handlelength=2.2,
              frameon=True, framealpha=0.92, edgecolor=COLORS["grey"])
    fig.tight_layout(pad=0.3)
    return save_fig(fig, "fig5")


if __name__ == "__main__":
    for p in make():
        print("wrote", os.path.basename(p))
