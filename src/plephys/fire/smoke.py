"""Ceiling jet and smoke-control correlations.

Sources:
- Alpert (1972) ceiling-jet correlations, SFPE Handbook 5th ed. Ch. 14 (unconfined smooth
  ceiling, steady fire, SI: Q kW, H and r m, dT K, U m/s).  Temperature constants 16.9 / 5.38
  and the r/H = 0.18 switch verified against Evans & Stroup, NBSIR 85-3167 (1985) Eqs. 3-4 and
  the DETACT-QS listing.  The velocity constants appear in three roundings of the same fit:
  0.95 / 0.2 (Evans & Stroup, "recast into metric form"), 0.947 / 0.197 x (Q/H)^(1/3) (r/H)^(-5/6)
  (Johansson et al., Interflam 2013, quoting Alpert), and 0.96 / 0.195 used here (common
  textbook / NUREG-1805 form; that source not re-read). They differ by <= 2.5 %.
- NFPA 92 (2021) "Standard for Smoke Control Systems", Ch. 5 / Annex: smoke-layer filling with no
  exhaust (steady and t-squared fires), axisymmetric plume mass flow, plume temperature,
  plugholing limit, minimum separation of exhaust inlets. SI forms. Ranges are checked and
  reported, not silently extrapolated.
- Verified (Dec 2026) against published worked output: the filling equations reproduce the
  ASMET example output of Klote, NIST IR 5516 (1994) App. (17.4 m, 1290 s, 10.7 m, 1237 s); plume
  mass flow, plume temperature/density, plugholing limit and inlet separation reproduce the
  AtriumCalc v1.1 (ASHRAE, Klote; "same as NFPA 92 5.5.1.1") Appendix A sample output.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, strict

CP_AIR = 1.0  # kJ/(kg K), as used in NFPA 92 SI plume temperature equation


@strict(Q="W", H="m", r="m", T_amb="K")
def alpert_ceiling_jet(Q, H, r, T_amb=Q_(20, "degC")):
    """Alpert maximum ceiling-jet temperature rise and velocity at radius r below a ceiling of
    height H above the fuel:
      r/H <= 0.18 : dT = 16.9 Q^(2/3) / H^(5/3);   r/H > 0.18 : dT = 5.38 (Q/r)^(2/3) / H
      r/H <= 0.15 : U  = 0.96 (Q/H)^(1/3);         r/H > 0.15 : U  = 0.195 Q^(1/3) H^(1/2) / r^(5/6)
    Q total HRR in kW. Steady fire, unconfined flat ceiling, ceiling far from walls.
    """
    Qk, Hm, rm = mag(Q, "kW"), mag(H, "m"), mag(r, "m")
    if Hm <= 0 or rm < 0:
        raise ValueError("need H > 0, r >= 0")
    x = rm / Hm
    dT = 16.9 * Qk ** (2 / 3) / Hm ** (5 / 3) if x <= 0.18 else 5.38 * (Qk / rm) ** (2 / 3) / Hm
    U = 0.96 * (Qk / Hm) ** (1 / 3) if x <= 0.15 else 0.195 * Qk ** (1 / 3) * Hm ** 0.5 / rm ** (5 / 6)
    return {"dT": Q_(dT, "K"), "T": Q_(mag(T_amb, "K") + dT, "K").to("degC"),
            "velocity": Q_(U, "m/s"), "r_over_H": x,
            "region": "plume impingement" if x <= 0.18 else "ceiling jet"}


def _nfpa92_range(AH2, zH, lo=0.9, hi=14.0):
    notes = []
    if not lo <= AH2 <= hi:
        notes.append(f"A/H^2 = {AH2:.3g} outside the tested range {lo:g}-{hi:g}")
    if zH < 0.2:
        notes.append(f"z/H = {zH:.3g} < 0.2: below the correlation's valid range")
    if zH > 1.0:
        notes.append("z/H > 1: layer has not formed yet (z = H used)")
    return notes


@strict(Q="W", H="m", A="m**2", t="s")
def nfpa92_clear_height_steady(Q, H, A, t):
    """NFPA 92 smoke-layer interface height, steady fire, no exhaust:
    z/H = 1.11 - 0.28 ln[(t Q^(1/3) / H^(4/3)) / (A/H^2)]   (SI: t s, Q kW, H m, A m^2).
    Valid for A/H^2 = 0.9-14 and z/H >= 0.2; z is capped at H."""
    Hm, AH2 = mag(H, "m"), mag(A, "m**2") / mag(H, "m") ** 2
    ts = mag(t, "s")
    if ts <= 0:
        return {"z": Q_(Hm, "m"), "z_over_H": 1.0, "notes": []}
    zH = 1.11 - 0.28 * math.log((ts * mag(Q, "kW") ** (1 / 3) / Hm ** (4 / 3)) / AH2)
    notes = _nfpa92_range(AH2, zH)
    zH = min(zH, 1.0)
    return {"z": Q_(zH * Hm, "m"), "z_over_H": zH, "notes": notes}


@strict(Q="W", H="m", A="m**2", z="m")
def nfpa92_time_to_height_steady(Q, H, A, z):
    """Inverse of the steady filling equation: time for the interface to fall to z:
    t = (A/H^2) H^(4/3) Q^(-1/3) exp((1.11 - z/H) / 0.28)."""
    Hm = mag(H, "m")
    AH2 = mag(A, "m**2") / Hm ** 2
    zH = mag(z, "m") / Hm
    t = AH2 * Hm ** (4 / 3) / mag(Q, "kW") ** (1 / 3) * math.exp((1.11 - zH) / 0.28)
    return {"t": Q_(t, "s"), "notes": _nfpa92_range(AH2, zH)}


@strict(t_g="s", H="m", A="m**2", t="s")
def nfpa92_clear_height_t2(t_g, H, A, t):
    """NFPA 92 interface height for a t-squared fire, no exhaust:
    z/H = 0.91 [t / (t_g^(2/5) H^(4/5) (A/H^2)^(3/5))]^(-1.45);  t_g = growth time to 1055 kW.
    Valid for A/H^2 = 1.0-23 (not the 0.9-14 of the steady equation) and z/H >= 0.2 (NFPA 92B /
    Klote, NIST IR 5516 Sec. 5.2, 1994)."""
    Hm = mag(H, "m")
    AH2 = mag(A, "m**2") / Hm ** 2
    ts = mag(t, "s")
    if ts <= 0:
        return {"z": Q_(Hm, "m"), "z_over_H": 1.0, "notes": []}
    zH = 0.91 * (ts / (mag(t_g, "s") ** 0.4 * Hm ** 0.8 * AH2 ** 0.6)) ** (-1.45)
    notes = _nfpa92_range(AH2, zH, 1.0, 23.0)
    zH = min(zH, 1.0)
    return {"z": Q_(zH * Hm, "m"), "z_over_H": zH, "notes": notes}


@strict(Qc="W", z="m", T_amb="K", p="Pa")
def nfpa92_plume_mass_flow(Qc, z, T_amb=Q_(20, "degC"), p=Q_(101325, "Pa")):
    """NFPA 92 axisymmetric plume mass flow at height z above the fuel (SI, Qc convective kW):
      limiting flame height z_l = 0.166 Qc^(2/5)
      z >  z_l : m = 0.071 Qc^(1/3) z^(5/3) + 0.0018 Qc
      z <= z_l : m = 0.032 Qc^(3/5) z
    Plume temperature T_p = T_amb + Qc / (m cp), cp = 1.0 kJ/(kg K); volumetric flow at T_p from
    the ideal gas law. Qc is typically 0.7 Q.
    """
    Qk, zm = mag(Qc, "kW"), mag(z, "m")
    zl = 0.166 * Qk ** 0.4
    m = 0.071 * Qk ** (1 / 3) * zm ** (5 / 3) + 0.0018 * Qk if zm > zl else 0.032 * Qk ** 0.6 * zm
    T0 = mag(T_amb, "K")
    Tp = T0 + Qk / (m * CP_AIR)
    rho = mag(p, "Pa") * 0.0289647 / (8.314462618 * Tp)
    return {"mass_flow": Q_(m, "kg/s"), "z_flame_limit": Q_(zl, "m"),
            "T_plume": Q_(Tp, "K").to("degC"), "rho_plume": Q_(rho, "kg/m**3"),
            "volume_flow": Q_(m / rho, "m**3/s")}


@strict(d="m", T_s="K", T_amb="K")
def nfpa92_plugholing_limit(d, T_s, T_amb, gamma=1.0):
    """Maximum volumetric exhaust through one inlet without plugholing (NFPA 92, SI):
    V_max = 4.16 gamma d^(5/2) ((T_s - T_0)/T_0)^(1/2); d = smoke depth below the lowest point of
    the inlet; gamma = 1 for inlets more than two diameters from a wall, 0.5 for inlets near a
    wall (as given in NFPA 92)."""
    Ts, T0 = mag(T_s, "K"), mag(T_amb, "K")
    if Ts <= T0:
        raise ValueError("smoke must be hotter than ambient")
    return Q_(4.16 * float(gamma) * mag(d, "m") ** 2.5 * math.sqrt((Ts - T0) / T0), "m**3/s")


@strict(V="m**3/s")
def nfpa92_min_inlet_separation(V):
    """Minimum edge-to-edge separation of exhaust inlets S_min = 0.9 V^(1/2) (NFPA 92, SI)."""
    return Q_(0.9 * math.sqrt(mag(V, "m**3/s")), "m")
