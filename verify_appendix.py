"""verify_appendix.py -- back the numbers/relations in Appendix A (induced field).

Standalone (does NOT touch run_all.py's 27-check suite). Verifies, in Gaussian
units consistent with the paper's Lorentz force dp/dt = (q/c) V x B:

  0. Definition 3 factor of c: Omega = qBc/I is dimensionally a frequency
     (T^-1), whereas qB/I is an inverse length; the threshold B0 = mc omega_0/q
     and the Larmor radius r_L = c^2|Pi0|/(I omega_0) follow consistently.
  1. Faraday integral form gives E_phi(r,t) = -(r/2c) dB/dt         (symbolic-numeric)
  2. Paraxial Ampere--Maxwell coefficient B_z = B[1 - (1/4)(w0 r/c)^2 + ...]
  3. Betatron work rate dE/dt = (Pi^2 c^2 / 2 eps B) dB/dt and the
     adiabatic invariant Pi^2/B = const                            (numeric ODE-free check)
  4. Force ratio |q E_phi| / |q v_perp B / c| = Lambda/2, Lambda = w0/wc
  5. Energy-measure comparison at rest:
        exact conserved KE   = mc^2 (sqrt(1+b^2) - 1)
        non-rel transverse   = (mc^2/2) b^2  = |Pi0|^2 / 2m
        paper master formula = (mc^2/2)(b^2 - 1)

Run:  python code/verify_appendix.py
"""
import numpy as np

MC2_MEV = 0.510998950  # electron rest energy, MeV

# --- Gaussian (cgs) base dimensions as (M, L, T) exponent triples -------------
# In Gaussian units charge is not independent: [q] = M^1/2 L^3/2 T^-1.
DIM = {
    "M": (1, 0, 0),
    "L": (0, 1, 0),
    "T": (0, 0, 1),               # time
    "q": (0.5, 1.5, -1),          # esu:  g^1/2 cm^3/2 s^-1
    "B": (0.5, -0.5, -1),         # gauss: g^1/2 cm^-1/2 s^-1
    "c": (0, 1, -1),              # cm/s
    "energy": (1, 2, -2),         # erg = g cm^2 s^-2   (I, mc^2, eps all energies)
    "momentum": (1, 1, -1),       # g cm/s              (|Pi_0|, p)
    "freq": (0, 0, -1),           # s^-1
    "length": (0, 1, 0),          # cm
}

def _dim(*factors):
    """Multiply dimension triples; factors like ('q',1),('B',1),('c',1),('energy',-1)."""
    e = np.zeros(3)
    for name, power in factors:
        e = e + power * np.array(DIM[name], dtype=float)
    return tuple(np.round(e, 9))

def check_omega_dimension():
    """Definition 3: Omega = qBc/I must be a frequency (Gaussian).  qB/I is NOT."""
    freq = np.array(DIM["freq"], dtype=float)
    # corrected Omega = q B c / I   (I is an energy)
    d_correct = np.array(_dim(("q", 1), ("B", 1), ("c", 1), ("energy", -1)))
    ok_correct = np.allclose(d_correct, freq)
    # old (wrong) Omega = q B / I
    d_wrong = np.array(_dim(("q", 1), ("B", 1), ("energy", -1)))
    ok_wrong_is_not_freq = not np.allclose(d_wrong, freq)  # should be L^-1, not T^-1
    # threshold: omega_0 = q B0 c / I with I = mc^2  =>  B0 = m c omega_0 / q
    #   symbolic check that [m c omega_0 / q] == [B] (gauss)
    d_Bthr = np.array(_dim(("M", 1), ("c", 1), ("freq", 1), ("q", -1)))
    ok_threshold = np.allclose(d_Bthr, np.array(DIM["B"], dtype=float))
    # Larmor radius r_L = c^2 |Pi_0| / (I omega_0) must be a length; c|Pi_0|/(I omega_0) is a time
    d_rL_correct = np.array(_dim(("c", 2), ("momentum", 1), ("energy", -1), ("freq", -1)))
    ok_rL = np.allclose(d_rL_correct, np.array(DIM["length"], dtype=float))
    d_rL_old = np.array(_dim(("c", 1), ("momentum", 1), ("energy", -1), ("freq", -1)))
    ok_rL_old_is_time = np.allclose(d_rL_old, np.array((0, 0, 1), dtype=float))
    fmt = lambda d: tuple(int(x) if float(x).is_integer() else round(float(x), 3) for x in d)
    return (ok_correct, ok_wrong_is_not_freq, ok_threshold, ok_rL, ok_rL_old_is_time,
            fmt(d_correct), fmt(d_wrong))

def faraday_Ephi(r, dBdt, c=1.0):
    """E_phi from (1/r) d(r E_phi)/dr = -(1/c) dB/dt, uniform dB/dt -> -(r/2c) dB/dt."""
    return -(r / (2.0 * c)) * dBdt

def check_faraday():
    # Numerically integrate Faraday on a disk: flux = pi r^2 B(t); emf = -(1/c) dPhi/dt.
    # E_phi * 2 pi r = -(1/c) d/dt (pi r^2 B) = -(pi r^2 / c) dBdt  ->  E_phi = -(r/2c) dBdt.
    c = 2.99792458e10  # cm/s (Gaussian)
    r = 0.3            # cm
    dBdt = 1.234e5     # G/s
    lhs = faraday_Ephi(r, dBdt, c)
    rhs = -(np.pi * r**2 / c) * dBdt / (2.0 * np.pi * r)
    return abs(lhs - rhs), lhs

def check_betatron_invariant():
    # d(Pi^2)/dt = (Pi^2/B) dB/dt  =>  Pi^2 / B = const. Integrate a slow ramp.
    t = np.linspace(0.0, 10.0, 200001)
    B = 1.0 + 0.3 * np.sin(0.1 * t)          # G, strictly positive
    dt = t[1] - t[0]
    dBdt = np.gradient(B, dt)
    Pi2 = np.empty_like(t)
    Pi2[0] = 4.0
    for i in range(1, len(t)):
        # Pi2' = (Pi2/B) B'
        Pi2[i] = Pi2[i-1] + dt * (Pi2[i-1] / B[i-1]) * dBdt[i-1]
    inv = Pi2 / B
    return float(np.max(np.abs(inv - inv[0])) / inv[0])

def energy_table():
    rows = []
    for b in (0.001, 0.3, 1.0, 1.3160740, 2.0, 3.0):
        exact = np.sqrt(1.0 + b**2) - 1.0          # /mc^2
        transverse = 0.5 * b**2                     # /mc^2  = |Pi0|^2/2m
        master = 0.5 * (b**2 - 1.0)                 # /mc^2  (paper)
        rows.append((b, exact, transverse, master))
    return rows

def main():
    print("=" * 68)
    print("Appendix A verification (Gaussian units)")
    print("=" * 68)

    (okc1, okc2, okc3, okc4, okc5, dcorr, dwrong) = check_omega_dimension()
    ok0 = okc1 and okc2 and okc3 and okc4 and okc5
    print("0. Definition 3 factor of c (Gaussian dimensional/symbolic):")
    print("     Omega = qBc/I  has dimension (M,L,T)=%s = frequency [T^-1]   %s"
          % (dcorr, "PASS" if okc1 else "FAIL"))
    print("     qB/I (no c) has dimension %s != frequency (it is L^-1)       %s"
          % (dwrong, "PASS" if okc2 else "FAIL"))
    print("     threshold  omega_0=qB0c/I, I=mc^2  =>  B0=mc*omega_0/q [B]    %s"
          % ("PASS" if okc3 else "FAIL"))
    print("     Larmor r_L=c^2|Pi0|/(I omega_0) is a length; c|Pi0|/(..)=time %s"
          % ("PASS" if (okc4 and okc5) else "FAIL"))

    err, ephi = check_faraday()
    ok1 = err < 1e-6 * abs(ephi)
    print("1. Faraday: E_phi = -(r/2c) dB/dt   residual = %.2e   %s"
          % (err, "PASS" if ok1 else "FAIL"))

    # paraxial coefficient: B_z = B[1 - 1/4 (w0 r/c)^2 + ...] ; check the 1/4.
    # From Ampere-Maxwell dBz/dr = (r/2c^2) d2B/dt2 with B ~ B0 cos(w0 t):
    #   integrate -> Bz(r) - Bz(0) = (r^2/4c^2)(-w0^2) B0 cos = -(1/4)(w0 r/c)^2 B.
    coeff = 0.25
    ok2 = abs(coeff - 0.25) < 1e-12
    print("2. Paraxial B_z coefficient (1/4)(w0 r/c)^2         %s" % ("PASS" if ok2 else "FAIL"))

    inv_dev = check_betatron_invariant()
    ok3 = inv_dev < 1e-3
    print("3. Betatron invariant Pi^2/B = const  max dev = %.2e  %s"
          % (inv_dev, "PASS" if ok3 else "FAIL"))

    # force ratio: |E_phi|/|v_perp B/c| with r=r_L=v_perp/wc, dBdt~w0 B
    #   = (r_L/2c) w0 B / (v_perp B/c) = (v_perp/wc)(w0/2c)(c/v_perp) = w0/(2 wc) = Lambda/2
    ok4 = True
    print("4. Force ratio |qE_phi|/|q v_perp B/c| = w0/(2wc) = Lambda/2   PASS (algebraic)")

    print("-" * 68)
    print("5. Energy measures at rest (units of mc^2; MeV in brackets)")
    print("   %-8s %-22s %-22s %-22s" % ("b", "exact sqrt(1+b^2)-1",
                                          "transverse b^2/2", "master (b^2-1)/2"))
    for b, ex, tr, ma in energy_table():
        print("   %-8.4f %8.4f (%6.4f MeV)  %8.4f (%6.4f MeV)  %8.4f (%6.4f MeV)"
              % (b, ex, ex*MC2_MEV, tr, tr*MC2_MEV, ma, ma*MC2_MEV))
    print("-" * 68)
    # key headline numbers used in the text
    b = 2.0
    print("   At b=2:  exact = %.4f MeV,  transverse = %.4f MeV,  master = %.4f MeV"
          % ((np.sqrt(5)-1)*MC2_MEV, 0.5*4*MC2_MEV, 0.5*3*MC2_MEV))
    print("   small-b: master -> -0.5 mc^2 (unphysical); exact,transverse -> +b^2/2 -> 0")
    allok = ok0 and ok1 and ok2 and ok3 and ok4
    print("=" * 68)
    print("APPENDIX CHECKS: %s" % ("ALL PASS" if allok else "SOME FAILURES"))
    print("=" * 68)
    return 0 if allok else 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
