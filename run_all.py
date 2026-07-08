"""run_all.py -- reproduce every verification number and regenerate all figures.

Run from anywhere:  python code/run_all.py   (or  python run_all.py  inside code/).

Steps
-----
1. physics.py self-test (closed-form values, Parseval, crossing, zeros, slopes).
2. ode_integrate.py: ODE invariant |Pi|^2=const check + Fig.3 numeric average vs
   closed form + CSV of the Fig.3 numeric symbols.
3. Regenerate all six figures (12 files: fig1..6 .pdf + .png).
4. Print a PASS/FAIL table of every verification number vs its target/tolerance.

Deterministic; ASCII-only stdout (cp1251-safe on Windows).
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np

from src.physics import (avg_ek_multicyclotron, avg_ek_cp_wave, avg_ek_redmond,
                         avg_ek_vs_initial_energy, slope_vs_initial_energy,
                         parseval_sum, j0_zeros, crossing_b, n1_coeff, Jn, MC2_MEV)
from src.ode_integrate import integrate_pi, fig3_numeric_points
import src.plotstyle  # noqa: F401  (ensures Agg backend set before pyplot use)

OUTDIR = os.path.join(_HERE, "figures", "output")

_checks = []  # (name, actual, target, tol, unit)


def check(name, actual, target, tol, unit=""):
    _checks.append((name, float(actual), float(target), float(tol), unit))


def run_verifications():
    # --- crossing of curves 2 & 3 ---
    bx, ex = crossing_b()
    check("crossing b_cross (3^1/4)", bx, 1.3161, 1e-3)
    check("crossing <eps_k>/mc^2", ex, 0.36603, 1e-4, "mc^2")
    check("crossing <eps_k> MeV", ex * MC2_MEV, 0.18704, 1e-3, "MeV")

    # --- Parseval sums (nmax=60) ---
    for M in (0, 1, 3, 5, 8, 10):
        check("Parseval sum M=%d" % M, float(parseval_sum(M, 60)), 1.0, 1e-12)

    # --- J0 zeros ---
    z = j0_zeros(3)
    for zz, tgt in zip(z, (2.4048, 5.5201, 8.6537)):
        check("J0 zero ~%.4f" % tgt, zz, tgt, 1e-3)

    # --- Fig.3 slopes ---
    for b, tgt in ((1, 1.0), (2, 2.5), (3, 5.0)):
        check("slope (b^2+1)/2 b=%d" % b, float(slope_vs_initial_energy(b)), tgt, 1e-9)

    # --- config values at b=2 ---
    check("multi-cyclotron b=2 /mc^2", float(avg_ek_multicyclotron(2.0)), 1.5, 1e-9, "mc^2")
    check("multi-cyclotron b=2 MeV", float(avg_ek_multicyclotron(2.0)) * MC2_MEV,
          0.7665, 1e-3, "MeV")
    # CP wave at b=2 = sqrt(3)-1 (authoritative Fig.5 target 0.374 MeV);
    # the prompt's 'sqrt2-1=0.4142' is the b=sqrt(2) value -- flagged, not used.
    check("CP wave b=2 /mc^2", float(avg_ek_cp_wave(2.0)), np.sqrt(3.0) - 1.0, 1e-9, "mc^2")
    check("CP wave b=2 MeV", float(avg_ek_cp_wave(2.0)) * MC2_MEV, 0.374, 2e-3, "MeV")

    # --- N=1 truncation coeff ---
    check("N=1 coeff J0(1)^2+2J1(1)^2", n1_coeff(), 0.973, 1e-3)

    # --- Fig.6 oscillation amplitudes J1(M)^2 * b^2/2 at b=2 ---
    for M, tgt in ((0.0, 0.000), (0.5, 0.117), (1.0, 0.387), (2.0, 0.665)):
        check("Fig6 amp M=%.1f" % M, float(Jn(1, M)**2 * 2.0), tgt, 2e-3)

    # --- ODE invariant |Pi|^2 = const ---
    _, _, info = integrate_pi(n_periods=4, n_eval=40001)
    check("ODE invariant max|dev|", info["max_inv_dev"], 0.0, 1e-8)
    check("ODE phase-law max err", info["max_phase_err"], 0.0, 1e-6)

    # --- Fig.3 numeric average vs closed form (+ write CSV) ---
    rows, max_err, csv_path = fig3_numeric_points(
        csv_path=os.path.join(OUTDIR, "fig3_numeric_points.csv"))
    check("Fig3 numeric-vs-closed max err", max_err, 0.0, 1e-6)
    return csv_path


def regenerate_figures():
    import importlib
    made = []
    for i in range(1, 7):
        mod = importlib.import_module("figures.fig%d" % i)
        paths = mod.make()
        made.extend(paths)
    return made


def main():
    print("=" * 70)
    print("run_all.py  --  reproduce verification numbers and regenerate figures")
    print("=" * 70)

    csv_path = run_verifications()

    # figures (import path: add code/ already on sys.path; figures is a dir)
    sys.path.insert(0, _HERE)
    made = regenerate_figures()

    # ---- report ----
    print("\nVERIFICATION TABLE (actual vs target)")
    print("-" * 70)
    print("%-32s %14s %12s %-6s" % ("quantity", "actual", "target", "PASS"))
    print("-" * 70)
    n_pass = 0
    for name, actual, target, tol, unit in _checks:
        ok = abs(actual - target) <= tol
        n_pass += ok
        aval = ("%.6g" % actual)
        tval = ("%.6g" % target)
        print("%-32s %14s %12s %-6s %s"
              % (name[:32], aval, tval, "PASS" if ok else "FAIL",
                 ("[" + unit + "]") if unit else ""))
    print("-" * 70)
    print("%d / %d checks PASS" % (n_pass, len(_checks)))

    # ---- file inventory ----
    print("\nOUTPUT FILES")
    print("-" * 70)
    expected = ["fig%d.pdf" % i for i in range(1, 7)] + \
               ["fig%d.png" % i for i in range(1, 7)] + \
               ["fig3_numeric_points.csv"]
    all_ok = True
    for fn in expected:
        p = os.path.join(OUTDIR, fn)
        exists = os.path.exists(p)
        all_ok &= exists
        size = os.path.getsize(p) if exists else 0
        print("  %-28s %s (%d bytes)" % (fn, "OK " if exists else "MISSING", size))

    print("-" * 70)
    overall = (n_pass == len(_checks)) and all_ok
    print("OVERALL: %s" % ("ALL PASS" if overall else "SOME FAILURES -- see above"))
    print("=" * 70)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
