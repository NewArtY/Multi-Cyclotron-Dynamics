"""Fig.4 -- Bessel spectral amplitudes |J_n(M)|, n = 0..5, vs modulation depth
M in [0, 10].  Vertical dashed lines at the J_0 nulls (2.4048, 5.5201, 8.6537).
Bold dashed curve: Carson's rule N = M + 2 sqrt(M), scaled as N/10 to share the
axis.  Parseval identity sum_n J_n^2 = 1 is verified to ~1e-15 (annotated).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt

from src.physics import Jn, carson_N, j0_zeros, parseval_sum
from src.plotstyle import apply_style, save_fig, COLORS


def make():
    apply_style()
    M = np.linspace(0.0, 10.0, 800)

    order_colors = [COLORS["black"], COLORS["blue"], COLORS["vermilion"],
                    COLORS["green"], COLORS["orange"], COLORS["purple"]]
    styles = ["-", "--", "-.", ":", "-", "--"]

    fig, ax = plt.subplots()
    for n in range(6):
        ax.plot(M, np.abs(Jn(n, M)), color=order_colors[n], ls=styles[n],
                lw=1.3, label=r"$|J_%d|$" % n)

    # Carson N/10
    ax.plot(M, carson_N(M) / 10.0, color=COLORS["skyblue"], ls="--", lw=2.2,
            label=r"Carson $N/10$")

    # J0 nulls
    zeros = j0_zeros(3)
    for z in zeros:
        ax.axvline(z, color=COLORS["grey"], ls="--", lw=0.7)
    ax.text(0.15, 0.055,
            r"$J_0$ nulls: %.4f, %.4f, %.4f" % (zeros[0], zeros[1], zeros[2]),
            fontsize=6.0, ha="left", va="bottom", color=COLORS["black"])

    # Parseval verification annotation (upper-centre gap)
    devs = [abs(float(parseval_sum(m, 60)) - 1.0) for m in (1, 3, 5, 8, 10)]
    ax.text(1.75, 0.80,
            r"$\sum_n J_n^2(M)=1$" "\n" r"(max dev $%.1e$)" % max(devs),
            fontsize=6.2, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec=COLORS["grey"], lw=0.5))

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(r"self-modulation depth  $M$")
    ax.set_ylabel(r"$|J_n(M)|$  (Carson: $N/10$)")
    ax.legend(loc="upper right", ncol=2, fontsize=6.2, handlelength=1.6,
              columnspacing=0.9, frameon=True, framealpha=0.92,
              edgecolor=COLORS["grey"])
    fig.tight_layout(pad=0.3)
    return save_fig(fig, "fig4")


if __name__ == "__main__":
    for p in make():
        print("wrote", os.path.basename(p))
