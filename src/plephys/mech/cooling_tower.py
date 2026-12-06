"""Evaporative cooling towers: range/approach, Merkel number, water balance.

References:
- Merkel integral with the 4-point Chebyshev rule: CTI ATC-105 / ASHRAE HVAC Systems &
  Equipment ch. 40.
- Water balance (evaporation, drift, blowdown, cycles of concentration): ASHRAE S&E ch. 40;
  evaporation is estimated as 0.00085 x flow per degF of range (about 1 % of flow per 10 degF).
"""

from __future__ import annotations

from CoolProp.HumidAirProp import HAPropsSI

from ..units import Q_, mag, q
from .psychro import P_STD

CP_W = 4.186  # kJ/(kg K)


def range_approach(T_hot, T_cold, T_wb) -> dict:
    """Range = hot - cold water; approach = cold water - entering wet bulb; effectiveness."""
    th, tc, twb = (mag(x, "degC") for x in (T_hot, T_cold, T_wb))
    rng, app = th - tc, tc - twb
    if app <= 0:
        raise ValueError("approach <= 0: cold water cannot reach the entering wet bulb")
    return {"range": Q_(rng, "delta_degC"), "approach": Q_(app, "delta_degC"),
            "effectiveness": Q_(rng / (rng + app), "dimensionless")}


def _h_sat(t_c: float, p: float) -> float:
    return HAPropsSI("H", "T", t_c + 273.15, "R", 1.0, "P", p) / 1000.0  # kJ/kg_da


def merkel_number(T_hot, T_cold, T_wb, L_over_G, P=P_STD) -> "Q_":
    """KaV/L = integral cp dT / (h_sat(Tw) - h_air) by Chebyshev 4-point (CTI ATC-105).

    Air enthalpy rises along the tower by (L/G) cp dTw from its inlet value at T_wb saturation.
    """
    th, tc, twb = (mag(x, "degC") for x in (T_hot, T_cold, T_wb))
    lg = float(q(L_over_G).to("dimensionless").magnitude)
    p = mag(P, "Pa")
    h_in = _h_sat(twb, p)
    rng = th - tc
    total = 0.0
    for frac in (0.1, 0.4, 0.6, 0.9):
        tw = tc + frac * rng
        ha = h_in + lg * CP_W * frac * rng
        dh = _h_sat(tw, p) - ha
        if dh <= 0:
            raise ValueError("air reaches saturation enthalpy of water: L/G too high for this duty")
        total += 1.0 / dh
    return Q_(CP_W * rng / 4.0 * total, "dimensionless")


def water_balance(flow, T_range, cycles, *, drift_frac=0.0005, evap_per_degF=0.00085) -> dict:
    """Make-up = evaporation + drift + blowdown, with blowdown = E/(C-1) - D (min 0).

    `evap_per_degF` is the common 0.00085 x flow x range(degF) estimate (about 1 % of flow per
    10 degF); use a psychrometric heat balance instead when air states are known.
    """
    c = float(q(cycles).to("dimensionless").magnitude)
    if c <= 1:
        raise ValueError("cycles of concentration must exceed 1")
    f = q(flow)
    r_F = mag(T_range, "delta_degF")
    evap = f * evap_per_degF * r_F
    drift = f * drift_frac
    blow = evap / (c - 1) - drift
    blow = blow if blow.magnitude > 0 else blow * 0
    return {"evaporation": evap, "drift": drift, "blowdown": blow,
            "makeup": evap + drift + blow}


def heat_rejected(flow_mass, T_range) -> "Q_":
    return (q(flow_mass) * Q_(CP_W, "kJ/(kg*K)") * q(T_range).to("delta_degC")).to("kW")
