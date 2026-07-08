"""physics.py -- closed-form energy formulas and Bessel-spectrum helpers.

All energies are returned in units of the electron rest energy  mc^2, unless a
name ends in ``_mev``.  For an electron  mc^2 = 0.5109989 MeV.

Notation (see the manuscript, Sections IV-VI)
---------------------------------------------
    b         dimensionless field / transverse-momentum amplitude, b = c|Pi_0| / I
    h         Doppler-shift parameter,  h = c p_z0 / (I - c p_z0)
    I         integral of motion, I = eps_0 - c p_z0  (in mc^2 units below)
    M         self-modulation depth,  M = (B_m/B_0) (omega_0/Omega_m)
    eps_k0    initial kinetic energy (mc^2 units)

Authoritative averaged kinetic energy (Section V, simplified/boxed result):

    <eps_k> = I b^2 / [2(1+h)] + I (1+h)/2 - mc^2 + c p_z0.

For the rest-particle reference case (h = 0, I = mc^2, p_z0 = 0) this reduces to
    <eps_k> = mc^2 (b^2 - 1) / 2.

ASCII-only policy: this module prints nothing but 7-bit ASCII, so it is safe on
Windows consoles using the cp1251 code page.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jv, jn_zeros

# Electron rest energy in MeV (CODATA-rounded value used throughout the paper).
MC2_MEV = 0.5109989


# ---------------------------------------------------------------------------
# Averaged kinetic energy -- three field configurations + initial-energy scan
# ---------------------------------------------------------------------------
def avg_ek_multicyclotron(b, h=0.0, *, I=1.0, cpz0=0.0):
    """Averaged kinetic energy in the multi-cyclotron magnetic field (mc^2 units).

        <eps_k> = I b^2 / [2(1+h)] + I (1+h)/2 - 1 + cpz0        (mc^2 = 1)

    With the default rest-particle normalisation (I = 1, cpz0 = 0) and h = 0 this
    reduces exactly to (b^2 - 1)/2.

    Parameters
    ----------
    b : array_like
        Dimensionless field amplitude.
    h : float
        Doppler-shift parameter (default 0 -> particle initially at rest).
    I : float, keyword-only
        Integral of motion in mc^2 units (default 1 = rest particle).
    cpz0 : float, keyword-only
        c p_z0 in mc^2 units (default 0).
    """
    b = np.asarray(b, dtype=float)
    return I * b**2 / (2.0 * (1.0 + h)) + I * (1.0 + h) / 2.0 - 1.0 + cpz0


def avg_ek_cp_wave(b):
    """Averaged kinetic energy in a circularly polarized plane wave (mc^2 units).

        <eps_k> = sqrt(1 + b^2/2) - 1        (sublinear ~ b/sqrt(2) for large b)
    """
    b = np.asarray(b, dtype=float)
    return np.sqrt(1.0 + b**2 / 2.0) - 1.0


def avg_ek_redmond(b):
    """Averaged kinetic energy in the Redmond field, autoresonant regime (mc^2).

        <eps_k> = cosh(b^2/2) - 1            (exponential ~ e^{b^2} for large b)
    """
    b = np.asarray(b, dtype=float)
    return np.cosh(b**2 / 2.0) - 1.0


def avg_ek_vs_initial_energy(eps_k0, b):
    """Averaged kinetic energy vs initial kinetic energy (mc^2 units, h = 0, p_z0 = 0).

        <eps_k> = (1 + eps_k0) (b^2 + 1)/2 - 1

    (uses eps_0 = mc^2 + eps_k0, hence eps_0/mc^2 = 1 + eps_k0, I = eps_0).
    The slope with respect to eps_k0 is (b^2 + 1)/2.
    """
    eps_k0 = np.asarray(eps_k0, dtype=float)
    b = np.asarray(b, dtype=float)
    return (1.0 + eps_k0) * (b**2 + 1.0) / 2.0 - 1.0


def slope_vs_initial_energy(b):
    """d<eps_k>/d(eps_k0) = (b^2 + 1)/2  (Fig.3 slopes)."""
    b = np.asarray(b, dtype=float)
    return (b**2 + 1.0) / 2.0


# ---------------------------------------------------------------------------
# Bessel-spectrum helpers (Jacobi-Anger decomposition, Section IV)
# ---------------------------------------------------------------------------
def Jn(n, M):
    """Bessel function of the first kind, integer order n, argument M."""
    return jv(n, M)


def parseval_sum(M, nmax=60):
    """Parseval / addition-theorem sum  sum_{n=-nmax}^{nmax} J_n(M)^2.

    Equals 1 exactly in the limit nmax -> infinity (Abramowitz & Stegun 9.1.76).
    Because J_{-n} = (-1)^n J_n, J_{-n}^2 = J_n^2, so
        sum_{-nmax}^{nmax} = J_0^2 + 2 sum_{n=1}^{nmax} J_n^2.
    """
    M = np.asarray(M, dtype=float)
    n = np.arange(1, nmax + 1)
    # broadcast: result has the shape of M
    j0 = jv(0, M)
    tail = np.sum(jv(n[:, None], np.atleast_1d(M)[None, :]) ** 2, axis=0)
    tail = tail.reshape(np.shape(M))
    return j0**2 + 2.0 * tail


def carson_N(M):
    """Carson's-rule number of significant sidebands, N ~= M + 2 sqrt(M)."""
    M = np.asarray(M, dtype=float)
    return M + 2.0 * np.sqrt(M)


def n1_coeff():
    """Truncation coefficient of the N = 1 approximation at M = 1:

        J_0(1)^2 + 2 J_1(1)^2 ~= 0.973   (=> ~2.7% error of the N=1 method).
    """
    return float(jv(0, 1.0) ** 2 + 2.0 * jv(1, 1.0) ** 2)


def j0_zeros(k=3):
    """First k positive zeros of J_0 (Fig.4 nulls): 2.4048, 5.5201, 8.6537, ..."""
    return jn_zeros(0, k)


# ---------------------------------------------------------------------------
# Analytic crossing of the multi-cyclotron and CP-wave curves
# ---------------------------------------------------------------------------
def crossing_b():
    """Analytic crossing of  (b^2-1)/2 = sqrt(1 + b^2/2) - 1.

    Solving:  (b^2+1)/2 = sqrt(1 + b^2/2)  =>  b^2 = sqrt(3)  =>  b = 3^{1/4}.
    The common ordinate is (b_cross^2 - 1)/2 = (sqrt(3) - 1)/2.

    Returns
    -------
    (b_cross, eps_cross) : both floats, eps_cross in mc^2 units.
    """
    b_cross = 3.0 ** 0.25
    eps_cross = (np.sqrt(3.0) - 1.0) / 2.0
    # numerical self-consistency assertions
    assert abs(avg_ek_multicyclotron(b_cross) - eps_cross) < 1e-12
    assert abs(avg_ek_cp_wave(b_cross) - eps_cross) < 1e-12
    assert abs(avg_ek_multicyclotron(b_cross) - avg_ek_cp_wave(b_cross)) < 1e-12
    return b_cross, float(eps_cross)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _selftest():
    print("physics.py self-test  (energies in mc^2 units unless MeV stated)")
    print("mc^2 = %.7f MeV" % MC2_MEV)
    print("-" * 64)

    b_cross, eps_cross = crossing_b()
    print("crossing of curves 2 & 3 (multi-cyclotron vs CP wave):")
    print("  b_cross   = %.5f   (expect 1.3161, = 3^{1/4})" % b_cross)
    print("  <eps_k>   = %.5f mc^2 = %.5f MeV   (expect 0.36603 mc^2)"
          % (eps_cross, eps_cross * MC2_MEV))

    print("-" * 64)
    print("Parseval sums  sum_{-60}^{60} J_n(M)^2  (expect 1 to ~1e-15):")
    for M in (0, 1, 3, 5, 8, 10):
        s = float(parseval_sum(M, 60))
        print("  M=%2d  sum = %.15f   dev = %.2e" % (M, s, abs(s - 1.0)))

    print("-" * 64)
    z = j0_zeros(3)
    print("first three J_0 zeros: %.4f %.4f %.4f  (expect 2.4048 5.5201 8.6537)"
          % (z[0], z[1], z[2]))

    print("-" * 64)
    print("Fig.3 slopes (b^2+1)/2  (expect 1.0, 2.5, 5.0):")
    for b in (1, 2, 3):
        print("  b=%d  slope = %.3f" % (b, float(slope_vs_initial_energy(b))))

    print("-" * 64)
    m2 = float(avg_ek_multicyclotron(2.0))
    cp2 = float(avg_ek_cp_wave(2.0))
    print("multi-cyclotron at b=2: %.4f mc^2 = %.4f MeV  (expect 1.5 mc^2 = 0.7665 MeV)"
          % (m2, m2 * MC2_MEV))
    print("CP wave at b=2:         %.4f mc^2 = %.4f MeV" % (cp2, cp2 * MC2_MEV))
    print("  NOTE: avg_ek_cp_wave(2) = sqrt(1+2)-1 = sqrt(3)-1 = %.4f mc^2 = %.4f MeV."
          % (cp2, cp2 * MC2_MEV))
    print("  The prompt's parenthetical 'sqrt2-1 = 0.4142' is the CP value at b=sqrt(2),")
    print("  NOT at b=2; the authoritative Fig.5 target is 0.374 MeV (= sqrt(3)-1).")

    print("-" * 64)
    print("N=1 truncation coeff J0(1)^2 + 2 J1(1)^2 = %.4f  (expect 0.973)"
          % n1_coeff())


if __name__ == "__main__":
    _selftest()
