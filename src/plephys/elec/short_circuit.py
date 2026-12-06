"""Three-phase bolted fault cascade by the ohmic (complex impedance) method.

Source -> transformer -> cable -> bus, each element R + jX referred to the bus voltage.
Independent check: the Bussmann point-to-point "f-factor" method (cable f = sqrt3 L I / (C n E)).

References: IEEE 551 (Violet Book), IEEE 141 ch. 4; Bussmann SPD "Short-circuit current
calculations" (point-to-point method).

Units: voltages, powers, currents, impedances per length and lengths must carry units (bare
numbers raise UnitsError). %Z, X/R, multipliers and the Bussmann C constant are plain numbers.
Impedances passed between functions are complex ohms referred to the stated voltage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..units import Q_, mag, q, strict

SQ3 = math.sqrt(3)


def _z_from_mag_xr(zmag: float, xr: float) -> complex:
    r = zmag / math.sqrt(1 + xr * xr)
    return complex(r, r * xr)


@strict(S_sc="VA", V="V")
def z_utility(S_sc, V, xr=15.0) -> complex:
    """Utility source impedance (ohm at V) from available 3-phase fault MVA (or kA via S=sqrt3 V I)."""
    return _z_from_mag_xr(mag(V, "V") ** 2 / mag(S_sc, "VA"), xr)


@strict(S="VA", V="V")
def z_transformer(S, V, z_pct, xr=None) -> complex:
    """Transformer impedance referred to V (secondary). z_pct is the nameplate %Z (e.g. 5.75).
    Default X/R ~ typical dry/liquid range
    scaled with size if not given (prefer the nameplate/test value)."""
    if xr is None:
        kva = mag(S, "kVA")
        xr = 4.0 if kva < 500 else 6.0 if kva < 2000 else 8.0
    zbase = mag(V, "V") ** 2 / mag(S, "VA")
    return _z_from_mag_xr(float(z_pct) / 100 * zbase, xr)


@strict(R_per_len="ohm/ft", X_per_len="ohm/ft", length="ft")
def z_cable(R_per_len, X_per_len, length, sets=1) -> complex:
    r = mag(R_per_len, "ohm/ft") * mag(length, "ft") / sets
    x = mag(X_per_len, "ohm/ft") * mag(length, "ft") / sets
    return complex(r, x)


@dataclass
class Fault:
    I_sym: "Q_"
    xr: float
    Z: complex
    I_peak: "Q_"
    I_asym_rms_half_cycle: "Q_"


@strict(V="V")
def fault_3ph(V, *impedances: complex) -> Fault:
    """Bolted 3-phase fault at V through series impedances (all referred to V)."""
    Z = sum(impedances, 0j)
    v = mag(V, "V")
    I = v / (SQ3 * abs(Z))
    xr = Z.imag / Z.real if Z.real > 0 else float("inf")
    # IEEE C37.010 / IEC 60909 peak factor kappa = 1.02 + 0.98 e^{-3/(X/R)}
    kappa = 1.02 + 0.98 * math.exp(-3 / xr) if math.isfinite(xr) else 2.0
    # asymmetric rms at half cycle: sqrt(1 + 2 e^{-2 pi / (X/R)})
    asym = math.sqrt(1 + 2 * math.exp(-2 * math.pi / xr)) if math.isfinite(xr) else math.sqrt(3)
    return Fault(Q_(I, "A").to("kA"), xr, Z, Q_(kappa * math.sqrt(2) * I, "A").to("kA"),
                 Q_(asym * I, "A").to("kA"))


@strict(V_from="V", V_to="V")
def refer(Z: complex, V_from, V_to) -> complex:
    """Refer an impedance across a transformer: Z * (V_to/V_from)^2."""
    return Z * (mag(V_to, "V") / mag(V_from, "V")) ** 2


# ---- independent check: Bussmann point-to-point ----------------------------------------------

@strict(S="VA", V="V", I_util_primary_avail="A", V_primary="V")
def p2p_transformer_secondary(S, V, z_pct, I_util_primary_avail=None, V_primary=None) -> "Q_":
    """Bussmann point-to-point at a transformer secondary.
    Infinite source: I = FLA * 100 / Z%.
    Finite source: f = Isc_p * Vp * sqrt3 * Z% / (100000 * kVA); M = 1/(1+f);
    Isc_s = (Vp/Vs) * M * Isc_p."""
    z = float(z_pct)
    if I_util_primary_avail is None:
        fla = mag(S, "VA") / (SQ3 * mag(V, "V"))
        return Q_(fla * 100 / z, "A").to("kA")
    ip, vp = mag(I_util_primary_avail, "A"), mag(V_primary, "V")
    f = ip * vp * SQ3 * z / (100000 * mag(S, "kVA"))
    return Q_(vp / mag(V, "V") * ip / (1 + f), "A").to("kA")


@strict(I_start="A", length="ft", V="V")
def p2p_cable(I_start, length, C, V, sets=1) -> "Q_":
    """Bussmann: f = sqrt3 L I / (C n E); I_end = I_start / (1 + f). C is the conductor constant
    from the Bussmann table (ft-A/V-ish units; pass the bare number)."""
    i = mag(I_start, "A")
    f = SQ3 * mag(length, "ft") * i / (float(C) * sets * mag(V, "V"))
    return Q_(i / (1 + f), "A").to("kA")


@strict(motor_fla="A")
def motor_contribution(motor_fla, multiplier=4.0) -> "Q_":
    """Induction-motor contribution, commonly 4x FLA (Bussmann) to ~6x (locked-rotor)."""
    return (q(motor_fla) * multiplier).to("kA")


@strict(rated_current="A")
def inverter_contribution(rated_current, multiplier=1.2) -> "Q_":
    """Inverter-based DER fault contribution: typically 1.1-1.5 x rated; use the datasheet value."""
    return (q(rated_current) * multiplier).to("kA")


@strict(I_fault="A", rating="A")
def interrupting_margin(I_fault, rating, limit_frac=1.0) -> dict:
    ratio = float((q(I_fault) / q(rating)).to("").magnitude)
    return {"ratio": ratio, "ok": ratio <= limit_frac, "limit_frac": limit_frac}

