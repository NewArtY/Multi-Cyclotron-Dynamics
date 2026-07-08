"""Fig.2 -- Universal-parabola collapse: <eps_k>/mc^2 vs b in [1, 3] for
self-modulation depths M = 0, 1, 3.  Because sum_n J_n(M)^2 = 1 (Parseval),

    <eps_k>(M) = [ 1 + b^2 * sum_n J_n(M)^2 ] / 2 - 1  =  (b^2 - 1)/2

is independent of M -- the three curves coincide with the universal parabola.
The collapse IS the physical result (Section VI.A/VI.D).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt

from src.physics import parseval_sum
from src.plotstyle import apply_style, save_fig, COLORS


def _avg_ek_M(b, M, nmax=60):
    """Averaged energy with the Parseval factor kept explicit (mc^2 units, h=0)."""
    S = float(parseval_sum(M, nmax))
    return 0.5 * (1.0 + b**2 * S) - 1.0, S


def make():
    apply_style()
    b = np.linspace(1.0, 3.0, 500)
    universal = (b**2 - 1.0) / 2.0

    fig, ax = plt.subplots()
    # universal parabola as a wide grey backdrop
    ax.plot(b, universal, color=COLORS["grey"], lw=5.0, alpha=0.5,
            solid_capstyle="round", label=r"universal  $(b^2-1)/2$")

    specs = [(0, COLORS["blue"], ":", "M = 0"),
             (1, COLORS["vermilion"], "-", "M = 1"),
             (3, COLORS["green"], "--", "M = 3")]
    S_values = {}
    for M, c, ls, lab in specs:
        y, S = _avg_ek_M(b, M)
        S_values[M] = S
        ax.plot(b, y, color=c, ls=ls, lw=1.5, label=lab)

    ax.set_xlim(1, 3)
    ax.set_ylim(0, 4)
    ax.set_xlabel(r"$b = c|\Pi_0|/\mathcal{I}$")
    ax.set_ylabel(r"$\langle\varepsilon_k\rangle/mc^2$")
    txt = (r"$\sum_n J_n^2(M)=1$" "\n"
           r"$M{=}0{:}\ %.6f$" "\n" r"$M{=}1{:}\ %.6f$" "\n" r"$M{=}3{:}\ %.6f$"
           % (S_values[0], S_values[1], S_values[3]))
    ax.text(1.08, 3.05, txt, fontsize=6.6, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec=COLORS["grey"], lw=0.5))
    ax.legend(loc="lower right", fontsize=7.2, handlelength=2.4)
    fig.tight_layout(pad=0.3)
    return save_fig(fig, "fig2")


if __name__ == "__main__":
    for p in make():
        print("wrote", os.path.basename(p))
