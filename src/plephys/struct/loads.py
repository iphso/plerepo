"""Lateral-load arithmetic: diaphragm shear/chord forces, ASCE 7 seismic coefficient and
diaphragm force bounds, wind velocity pressure.

Clause numbers below are ASCE 7-16; ASCE 7-22 keeps the same equations for these items except
the velocity pressure (Kd moved out of qz in 7-22; ``wind_qz(..., edition="7-22")``).
Fuller, edition-aware toolkits: asce7_snow, asce7_wind, asce7_seismic, diaphragm, deck, walls.
All inputs/outputs are pint quantities.
"""

from __future__ import annotations

from ..units import Q_, mag, q


def simple_span_diaphragm(w, L, d):
    """Uniform load w (force/length) on a simply supported diaphragm of span L and depth d.
    Returns support reaction V, unit shear v = V/d, midspan moment M, chord force T = M/d."""
    w, L, d = q(w), q(L), q(d)
    V = w * L / 2
    M = w * L**2 / 8
    return {"V": V.to("kip"), "v": (V / d).to("plf"), "M": M.to("kip*ft"), "chord": (M / d).to("kip")}


def seismic_cs(SDS, SD1, R, Ie, T, TL, S1=0.0):
    """ASCE 7-16 12.8.1.1: seismic response coefficient Cs with its upper and lower limits."""
    T, TL = mag(T, "s"), mag(TL, "s")
    RI = float(R) / float(Ie)
    cs = float(SDS) / RI
    cap = float(SD1) / (T * RI) if T <= TL else float(SD1) * TL / (T**2 * RI)
    floor = max(0.044 * float(SDS) * float(Ie), 0.01)
    if float(S1) >= 0.6:
        floor = max(floor, 0.5 * float(S1) / RI)
    governs = "Eq 12.8-2" if cs <= cap else ("Eq 12.8-3" if T <= TL else "Eq 12.8-4")
    val = min(cs, cap)
    if val < floor:
        val, governs = floor, "minimum (12.8-5/6)"
    return {"Cs": val, "governs": governs, "Cs_12_8_2": cs, "cap": cap, "floor": floor}


def diaphragm_fpx(sum_Fi, sum_wi, wpx, SDS, Ie):
    """ASCE 7-16 12.10.1.1, Eq 12.10-1 with its bounds 0.2 SDS Ie wpx <= Fpx <= 0.4 SDS Ie wpx."""
    raw = (q(sum_Fi) / q(sum_wi)).to("dimensionless") * q(wpx)
    lo = 0.2 * float(SDS) * float(Ie) * q(wpx)
    hi = 0.4 * float(SDS) * float(Ie) * q(wpx)
    val = min(max(raw, lo), hi)
    governs = "Eq 12.10-1" if lo <= raw <= hi else ("Eq 12.10-2 (min)" if raw < lo else "Eq 12.10-3 (max)")
    return {"Fpx": val.to("kip"), "raw": raw.to("kip"), "min": lo.to("kip"), "max": hi.to("kip"), "governs": governs}


def wind_qz(V, Kz, Kzt=1.0, Kd=0.85, Ke=1.0, edition="7-16"):
    """Velocity pressure (psf). ASCE 7-16 Eq 26.10-1: qz = 0.00256 Kz Kzt Kd Ke V^2 (V in mph;
    the SI form 0.613 ... V[m/s]^2 Pa is the same equation).  ASCE 7-22 Eq 26.10-1 drops Kd
    (qz = 0.00256 Kz Kzt Ke V^2) and applies Kd in the pressure equations - pass
    edition="7-22" to get that form.  See asce7_wind for the full wind toolkit."""
    from .asce7_wind import velocity_pressure

    return velocity_pressure(V, Kz, Kzt, Kd, Ke, edition)["qz"]
