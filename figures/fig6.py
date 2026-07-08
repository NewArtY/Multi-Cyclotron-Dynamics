"""Fig.6 -- Dependence of <eps_k>/mc^2 on the injection entry phase phi in
[0, 2*pi] for M = 0, 0.5, 1, 2 at b = 2, h = 0.  Instantaneous (phase-resolved)
energy from the N=1 sideband cross-terms:

  <eps_k>(phi) = mean + (b^2/2)[ 2 J0(M) J1(M) cos phi + J1(M)^2 cos 2phi ],
  mean = 1.5 mc^2  (b = 2).

The cos-2phi amplitude J1(M)^2 * b^2/2 = 0 / 0.117 / 0.387 / 0.665 for
M = 0 / 0.5 / 1 / 2.  The phase-average (horizontal dashed line) is 1.5 mc^2
independent of M -- the translational-symmetry result of Section VI.B.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt

from src.physics import Jn
from src.plotstyle import apply_style, save_fig, COLORS

B = 2.0
MEAN = 1.5   # (b^2 - 1)/2 at b = 2


def _ek_phi(phi, M):
    j0 = Jn(0, M)
    j1 = Jn(1, M)
    return MEAN + (B**2 / 2.0) * (2.0 * j0 * j1 * np.cos(phi)
                                  + j1**2 * np.cos(2.0 * phi))


def make():
    apply_style()
    phi = np.linspace(0.0, 2.0 * np.pi, 600)

    specs = [(0.0, COLORS["blue"], "-"),
             (0.5, COLORS["green"], "--"),
             (1.0, COLORS["orange"], "-."),
             (2.0, COLORS["vermilion"], ":")]

    fig, ax = plt.subplots()
    for M, c, ls in specs:
        amp = float(Jn(1, M)**2 * B**2 / 2.0)   # cos-2phi amplitude
        ax.plot(phi, _ek_phi(phi, M), color=c, ls=ls, lw=1.5,
                label=r"$M=%.1f$ ($J_1^2 b^2/2=%.3f$)" % (M, amp))

    ax.axhline(MEAN, color=COLORS["grey"], ls="--", lw=1.0)
    ax.text(0.15, MEAN + 0.05, r"phase-avg $=1.5\,mc^2$ (all $M$)",
            fontsize=6.6, color=COLORS["black"], va="bottom")

    ax.set_xlim(0, 2 * np.pi)
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_xlabel(r"injection phase  $\phi_{\mathrm{entry}}$")
    ax.set_ylabel(r"$\langle\varepsilon_k\rangle/mc^2$")
    ax.legend(loc="upper right", fontsize=6.4, handlelength=2.2)
    fig.tight_layout(pad=0.3)
    return save_fig(fig, "fig6")


if __name__ == "__main__":
    for p in make():
        print("wrote", os.path.basename(p))
