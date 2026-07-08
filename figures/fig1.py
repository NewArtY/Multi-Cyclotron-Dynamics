"""Fig.1 -- Averaged kinetic energy vs dimensionless amplitude b for the three
field configurations, with the N=1 Bessel-truncation approximation and the TRUE
analytic crossing of curves 2 and 3.

<eps_k>/mc^2 vs b in [0, 3]:
  curve 1  Redmond          cosh(b^2/2) - 1
  curve 2  multi-cyclotron  (b^2 - 1)/2                       (solid)
           N=1 approx       (J0(1)^2 + 2 J1(1)^2)(b^2-1)/2    (dashed, coeff ~0.973)
  curve 3  CP wave          sqrt(1 + b^2/2) - 1
Crossing of curves 2 & 3 at b = 3^{1/4} ~= 1.316, <eps_k> = (sqrt3-1)/2 ~= 0.366
mc^2 (~0.19 MeV).  Initial conditions: particle at rest.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt

from src.physics import (avg_ek_redmond, avg_ek_multicyclotron, avg_ek_cp_wave,
                         crossing_b, n1_coeff, MC2_MEV)
from src.plotstyle import apply_style, save_fig, COLORS


def make():
    apply_style()
    b = np.linspace(0.0, 3.0, 600)

    redmond = avg_ek_redmond(b)
    multi = avg_ek_multicyclotron(b)
    coeff = n1_coeff()
    multi_n1 = coeff * (b**2 - 1.0) / 2.0
    cp = avg_ek_cp_wave(b)

    bx, ex = crossing_b()

    fig, ax = plt.subplots()
    ax.plot(b, redmond, color=COLORS["blue"], ls="-", label=r"1: Redmond  $\cosh(b^2/2)-1$")
    ax.plot(b, multi, color=COLORS["vermilion"], ls="-",
            label=r"2: multi-cyclotron  $(b^2-1)/2$")
    ax.plot(b, multi_n1, color=COLORS["vermilion"], ls="--",
            label=r"2: $N{=}1$ approx ($%.3f$)" % coeff)
    ax.plot(b, cp, color=COLORS["green"], ls="-.",
            label=r"3: CP wave  $\sqrt{1+b^2/2}-1$")

    # true crossing marker (curves 2 & 3)
    ax.plot([bx], [ex], marker="o", ms=6, mfc="none", mec=COLORS["black"],
            mew=1.3, zorder=5)
    ax.annotate(r"$b_{\mathrm{cross}}=3^{1/4}\approx1.316$" "\n"
                r"$\langle\varepsilon_k\rangle\approx0.366\,mc^2\approx0.19$ MeV",
                xy=(bx, ex), xytext=(1.55, 1.55), fontsize=6.8,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=COLORS["black"]))

    ax.set_xlim(0, 3)
    ax.set_ylim(-0.5, 5.0)
    ax.set_xlabel(r"$b = c|\Pi_0|/\mathcal{I}$")
    ax.set_ylabel(r"$\langle\varepsilon_k\rangle/mc^2$")
    ax.axhline(0.0, color=COLORS["grey"], lw=0.5, ls=":")
    ax.legend(loc="upper left", fontsize=6.6, handlelength=2.2)
    fig.tight_layout(pad=0.3)
    return save_fig(fig, "fig1")


if __name__ == "__main__":
    for p in make():
        print("wrote", os.path.basename(p))
