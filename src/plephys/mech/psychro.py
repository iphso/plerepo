"""Moist-air psychrometrics.

Primary method: CoolProp HAPropsSI (Hyland-Wexler / ASHRAE RP-1485 real-gas humid air).
Independent check: ideal-gas relations with the Magnus-type saturation pressure that StoneLab's
spray-tower model uses (Buck 1981 form). The two agree to well under 1 % in HVAC ranges, so a
large disagreement means a bad input (e.g. RH given in percent instead of a fraction).

All functions take and return pint quantities. Pressure defaults to standard sea-level.
Temperatures, pressures, elevations and air flows must carry units (a bare number is refused:
68 could be degF or degC). rh (fraction 0..1) and W (kg_w/kg_da) are dimensionless.
"""

from __future__ import annotations

import math

from CoolProp.HumidAirProp import HAPropsSI

from ..units import Q_, mag, q, strict

P_STD = Q_(101325.0, "Pa")


@strict(z="m")
def pressure_at_elevation(z) -> "Q_":
    """Standard-atmosphere barometric pressure (ASHRAE Fundamentals ch. 1, eq. 3)."""
    z_m = mag(z, "m")
    return Q_(101.325 * (1 - 2.25577e-5 * z_m) ** 5.2559, "kPa").to("Pa")


def _rh(rh) -> float:
    r = float(q(rh).to("dimensionless").magnitude)
    if not 0 <= r <= 1:
        raise ValueError(f"relative humidity must be a fraction 0..1, got {r} (percent passed?)")
    return r


@strict(T_db="degC", T_wb="degC", T_dp="degC", P="Pa")
def state(T_db, *, rh=None, T_wb=None, W=None, T_dp=None, P=P_STD) -> dict:
    """Full moist-air state from dry bulb plus one of rh / T_wb / W / T_dp.

    Returns dry bulb, wet bulb, dew point, humidity ratio W (kg_w/kg_da), relative humidity,
    enthalpy h (per kg dry air), specific volume v (per kg dry air) and moist-air density.
    """
    given = [(k, v) for k, v in (("R", rh), ("B", T_wb), ("W", W), ("D", T_dp)) if v is not None]
    if len(given) != 1:
        raise ValueError("give exactly one of rh, T_wb, W, T_dp")
    key, val = given[0]
    if key == "R":
        x = _rh(val)
    elif key == "W":
        x = float(q(val).to("dimensionless").magnitude)
    else:
        x = mag(val, "K")
    T, p = mag(T_db, "K"), mag(P, "Pa")
    f = lambda out: HAPropsSI(out, "T", T, "P", p, key, x)  # noqa: E731
    W_ = f("W")
    v_da = f("Vda")
    return {
        "T_db": Q_(T, "K").to("degC"),
        "T_wb": Q_(f("B"), "K").to("degC"),
        "T_dp": Q_(f("D"), "K").to("degC"),
        "W": Q_(W_, "dimensionless"),
        "rh": Q_(f("R"), "dimensionless"),
        "h": Q_(f("H"), "J/kg").to("kJ/kg"),
        "v": Q_(v_da, "m**3/kg"),
        "rho": Q_((1 + W_) / v_da, "kg/m**3"),
        "P": Q_(p, "Pa"),
    }


# ---- independent ideal-gas method (check) --------------------------------------------------

@strict(T="degC")
def p_sat_magnus(T) -> "Q_":
    """Saturation vapour pressure over water, Buck (1981) form (as in StoneLab spray_tower)."""
    t = mag(T, "degC")
    return Q_(611.21 * math.exp((18.678 - t / 234.5) * (t / (257.14 + t))), "Pa")


@strict(T_db="degC", P="Pa")
def humidity_ratio_ideal(T_db, rh, P=P_STD) -> "Q_":
    pv = _rh(rh) * mag(p_sat_magnus(T_db), "Pa")
    return Q_(0.621945 * pv / (mag(P, "Pa") - pv), "dimensionless")


@strict(T_db="degC")
def enthalpy_ideal(T_db, W) -> "Q_":
    """ASHRAE Fundamentals ch. 1 eq. 32: h = 1.006 t + W (2501 + 1.86 t)  [kJ/kg_da]."""
    t = mag(T_db, "degC")
    w = float(q(W).to("dimensionless").magnitude)
    return Q_(1.006 * t + w * (2501 + 1.86 * t), "kJ/kg")


# ---- air-side loads ------------------------------------------------------------------------

@strict(V_dot="m**3/s")
def air_mass_flow(V_dot, s: dict) -> "Q_":
    """Dry-air mass flow for a volumetric flow measured at state s."""
    return (q(V_dot) / s["v"]).to("kg/s")


@strict(V_dot="m**3/s")
def coil_load(V_dot, s_in: dict, s_out: dict) -> dict:
    """Total / sensible / latent load for air going from s_in to s_out (positive = cooling)."""
    m = air_mass_flow(V_dot, s_in)
    total = (m * (s_in["h"] - s_out["h"])).to("kW")
    cp_moist = Q_(1.006, "kJ/(kg*K)") + s_in["W"] * Q_(1.86, "kJ/(kg*K)")
    sensible = (m * cp_moist * (s_in["T_db"].to("K") - s_out["T_db"].to("K"))).to("kW")
    return {"m_da": m, "total": total, "sensible": sensible, "latent": total - sensible,
            "condensate": (m * (s_in["W"] - s_out["W"])).to("kg/h")}
