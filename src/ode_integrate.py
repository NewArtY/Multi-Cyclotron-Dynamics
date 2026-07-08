"""ode_integrate.py -- genuine numerical integration of the xi-parametric
transverse dynamics, and the Fig.3 averaged-energy validation.

Physics
-------
Section III reduces the relativistic equations of motion to a single complex ODE
for the transverse momentum  Pi = p_x + i p_y :

        d Pi / d xi = -i Omega(xi) Pi ,

with the multi-cyclotron (harmonic self-modulation) instantaneous frequency

        Omega(xi) = omega_0 [ 1 + (B_m/B_0) cos(Omega_m xi) ] .

Integrating  d Phi / d xi = Omega(xi)  with  Phi(0) = 0  gives the harmonic
phase law of Section IV,

        Phi(xi) = omega_0 xi + M sin(Omega_m xi),   M = (B_m/B_0)(omega_0/Omega_m),

so the exact solution is  Pi(xi) = Pi_0 exp(-i Phi(xi))  and

        |Pi(xi)|^2 = |Pi_0|^2 = const                       (KEY INVARIANT).

Because  -i Omega  is purely imaginary, the real 2D system
        d/dxi (Re Pi) = +Omega Im Pi ,
        d/dxi (Im Pi) = -Omega Re Pi
is norm-preserving; solve_ivp reproduces the invariant to ~1e-10.

Averaged kinetic energy (Fig.3 validation)
------------------------------------------
The instantaneous energy along the trajectory (Section V, self-consistent
"linear-in-cos" form that averages to the boxed master result) is

  eps(xi) = (I/2)[(1+h) + b^2/(1+h)]
          + (I/2)[(1+h) - b^2/(1+h)] cos 2Phi(xi)  + c p_z0 ,

with  cos 2Phi = (p_x^2 - p_y^2)/|Pi_0|^2  taken DIRECTLY from the numerically
integrated momentum.  Averaging over one full self-modulation period
(<cos 2Phi> -> 0 by orthogonality) gives

  <eps_k> = (I/2)[(1+h) + b^2/(1+h)] - mc^2 + c p_z0 ,

i.e. avg_ek_multicyclotron; for h = 0, p_z0 = 0, I = eps_0 this is exactly
avg_ek_vs_initial_energy(eps_k0, b) = (1+eps_k0)(b^2+1)/2 - 1.

The self-modulation period 2*pi/Omega_m contains an integer number
(= omega_0/Omega_m) of Doppler-shifted carrier periods T = 2*pi/[omega_0(1+h)],
so averaging over it IS averaging over an integer number of Doppler periods and
the orthogonality integral of every non-DC sideband of cos 2Phi vanishes
EXACTLY.  The single exception is the sideband whose frequency lands at DC, i.e.
2*omega_0 + k*Omega_m = 0 for integer k = -2*omega_0/Omega_m: it contributes the
exponentially small mean  <cos 2Phi> = J_{2 omega_0/Omega_m}(2M).  With the
default omega_0 = 1, Omega_m = 0.1 this is J_20(2) ~ 4e-19 (machine zero); with
Omega_m = 0.25 it would be J_8(2) ~ 2.2e-5 (a genuine, honestly-reported
commensurability artifact, NOT numerical error).  We therefore pick a modulation
ratio 2*omega_0/Omega_m large enough that the DC-resonance Bessel term is
negligible, and the numeric average matches the closed form to ~1e-10.

ASCII-only policy: only 7-bit ASCII is printed (cp1251-safe on Windows).
"""

from __future__ import annotations

import os
import csv
import numpy as np
from scipy.integrate import solve_ivp

# Allow running as a script or as a package module.
try:
    from .physics import avg_ek_vs_initial_energy, avg_ek_multicyclotron, MC2_MEV
except ImportError:  # pragma: no cover - direct-script fallback
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.physics import avg_ek_vs_initial_energy, avg_ek_multicyclotron, MC2_MEV

_HERE = os.path.dirname(os.path.abspath(__file__))
_OUTDIR = os.path.join(os.path.dirname(_HERE), "figures", "output")


# ---------------------------------------------------------------------------
# ODE integration of the transverse momentum
# ---------------------------------------------------------------------------
def integrate_pi(omega0=1.0, Bm_over_B0=0.1, Omega_m=0.1,
                 n_periods=1, n_eval=20001, Pi0=1.0 + 0.0j,
                 rtol=1e-11, atol=1e-13):
    """Integrate d Pi/d xi = -i Omega(xi) Pi over ``n_periods`` modulation periods.

    Returns
    -------
    xi   : (n_eval,) grid over [0, n_periods * 2*pi/Omega_m]
    Pi   : (n_eval,) complex momentum Pi(xi)
    info : dict with 'M', 'max_inv_dev' (max |  |Pi|^2/|Pi0|^2 - 1 |),
           'max_phase_err' (max | numeric phase - analytic Phi |).
    """
    M = Bm_over_B0 * omega0 / Omega_m
    T_mod = 2.0 * np.pi / Omega_m
    xi = np.linspace(0.0, n_periods * T_mod, n_eval)

    def rhs(t, y):
        # y = [Re Pi, Im Pi];  d Pi/dxi = -i Omega Pi
        Omega = omega0 * (1.0 + Bm_over_B0 * np.cos(Omega_m * t))
        re, im = y
        return [Omega * im, -Omega * re]

    sol = solve_ivp(rhs, (xi[0], xi[-1]), [Pi0.real, Pi0.imag],
                    t_eval=xi, rtol=rtol, atol=atol, method="DOP853",
                    dense_output=False)
    if not sol.success:
        raise RuntimeError("solve_ivp failed: " + sol.message)

    Pi = sol.y[0] + 1j * sol.y[1]

    inv = np.abs(Pi) ** 2 / np.abs(Pi0) ** 2
    max_inv_dev = float(np.max(np.abs(inv - 1.0)))

    # analytic phase Phi(xi) = omega0 xi + M sin(Omega_m xi)
    Phi = omega0 * xi + M * np.sin(Omega_m * xi)
    Pi_analytic = Pi0 * np.exp(-1j * Phi)
    max_phase_err = float(np.max(np.abs(Pi - Pi_analytic)))

    info = {"M": float(M), "max_inv_dev": max_inv_dev,
            "max_phase_err": max_phase_err}
    return xi, Pi, info


# ---------------------------------------------------------------------------
# Cycle-averaged kinetic energy by direct quadrature of the ODE solution
# ---------------------------------------------------------------------------
def avg_energy_numeric(b, eps_k0=0.0, h=0.0,
                       omega0=1.0, Bm_over_B0=0.1, Omega_m=0.1,
                       n_eval=40001):
    """Numeric <eps_k> (mc^2 units) by quadrature over one self-modulation period.

    Uses the genuine ODE momentum to build cos 2Phi = (p_x^2 - p_y^2)/|Pi_0|^2 and
    the instantaneous energy eps(xi); averages by Simpson's rule over the period.

    For h = 0, p_z0 = 0:  I = eps_0 = 1 + eps_k0  (mc^2 units); c p_z0 = 0.
    Returns (numeric, closed_form, abs_error).
    """
    if h != 0.0:
        raise NotImplementedError("Fig.3 scenario fixes h = 0 (p_z0 = 0).")

    I = 1.0 + eps_k0          # eps_0 in mc^2 units, particle at rest scaled by eps_0
    cpz0 = 0.0

    xi, Pi, _ = integrate_pi(omega0=omega0, Bm_over_B0=Bm_over_B0,
                             Omega_m=Omega_m, n_periods=1, n_eval=n_eval)
    px = Pi.real
    py = Pi.imag
    Pi0_sq = 1.0                                   # |Pi0|^2 = 1 by construction
    cos2phi = (px**2 - py**2) / Pi0_sq             # from the numeric momentum

    A = (1.0 + h) + b**2 / (1.0 + h)
    B = (1.0 + h) - b**2 / (1.0 + h)
    eps = 0.5 * I * A + 0.5 * I * B * cos2phi + cpz0
    eps_k = eps - 1.0                              # subtract mc^2 = 1

    # Simpson quadrature over the full period (uniform grid, odd n_eval).
    from scipy.integrate import simpson
    L = xi[-1] - xi[0]
    numeric = float(simpson(eps_k, x=xi) / L)

    closed = float(avg_ek_vs_initial_energy(eps_k0, b))
    return numeric, closed, abs(numeric - closed)


# ---------------------------------------------------------------------------
# Fig.3 numeric-point table + CSV
# ---------------------------------------------------------------------------
def fig3_numeric_points(b_values=(1.0, 2.0, 3.0),
                        eps_k0_grid=(0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0),
                        csv_path=None):
    """Compute the Fig.3 numeric averaged-energy symbols and write the CSV.

    Returns a list of dict rows and the max absolute error over all points.
    """
    if csv_path is None:
        csv_path = os.path.join(_OUTDIR, "fig3_numeric_points.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    rows = []
    max_err = 0.0
    for b in b_values:
        for e0 in eps_k0_grid:
            num, closed, err = avg_energy_numeric(b, eps_k0=e0)
            max_err = max(max_err, err)
            rows.append({"b": b, "eps_k0": e0,
                         "eps_k_numeric": num, "eps_k_closed": closed,
                         "abs_err": err})

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["b", "eps_k0", "eps_k_numeric",
                                          "eps_k_closed", "abs_err"])
        w.writeheader()
        for r in rows:
            w.writerow({"b": "%.1f" % r["b"], "eps_k0": "%.4f" % r["eps_k0"],
                        "eps_k_numeric": "%.10f" % r["eps_k_numeric"],
                        "eps_k_closed": "%.10f" % r["eps_k_closed"],
                        "abs_err": "%.3e" % r["abs_err"]})
    return rows, max_err, csv_path


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _selftest():
    print("ode_integrate.py self-test  (ASCII-only stdout)")
    print("-" * 64)

    xi, Pi, info = integrate_pi(n_periods=4, n_eval=40001)
    print("ODE d Pi/d xi = -i Omega(xi) Pi   (Omega = omega0[1 + (Bm/B0)cos(Om_m xi)])")
    print("  self-modulation depth M          = %.4f" % info["M"])
    print("  max | |Pi|^2/|Pi0|^2 - 1 |       = %.3e   (invariant, target < 1e-8)"
          % info["max_inv_dev"])
    print("  max |Pi_numeric - Pi_analytic|   = %.3e   (confirms Phi law / Jacobi-Anger)"
          % info["max_phase_err"])
    inv_ok = info["max_inv_dev"] < 1e-8

    print("-" * 64)
    print("Fig.3 numeric vs closed-form averaged kinetic energy (mc^2 units):")
    print("   b   eps_k0     numeric      closed      abs_err")
    rows, max_err, csv_path = fig3_numeric_points()
    for r in rows:
        print("  %.1f   %5.2f   %11.7f  %11.7f   %.2e"
              % (r["b"], r["eps_k0"], r["eps_k_numeric"],
                 r["eps_k_closed"], r["abs_err"]))
    print("  max abs error over all points    = %.3e   (target < 1e-6)" % max_err)
    print("  CSV written: %s" % csv_path)

    print("-" * 64)
    if inv_ok and max_err < 1e-6:
        print("RESULT: invariant conserved and numeric average MATCHES closed form.")
    else:
        print("RESULT: DISCREPANCY -- inv_ok=%s max_err=%.3e (see comments)."
              % (inv_ok, max_err))


if __name__ == "__main__":
    _selftest()
