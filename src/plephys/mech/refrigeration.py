"""Vapour-compression refrigeration cycle and refrigerant line pressure drop (CoolProp).

Cycle (single stage; ASHRAE Fundamentals ch. 2 "Thermodynamics and Refrigeration Cycles";
Cengel & Boles, Thermodynamics, ch. 11):
  1 compressor suction: P_evap, T = T_sat,dew(P_evap) + superheat
  2 discharge: P_cond, h2 = h1 + (h2s - h1)/eta_is  (h2s at s1)
  3 condenser exit: P_cond, T = T_sat,bubble(P_cond) - subcooling (saturated liquid if 0)
  4 evaporator inlet: h4 = h3 (isenthalpic throttling)
  q_evap = h1 - h4 ; w = h2 - h1 ; q_cond = h2 - h3 ; COP_c = q_evap/w ; COP_h = q_cond/w.
  Saturation pressures from the DEW temperature for both evaporator and condenser (AHRI 540
  convention -- matters only for zeotropic blends). Carnot COP = T_evap/(T_cond - T_evap).
Refrigerant names are CoolProp fluid names: 'R134a', 'R410A', 'R32', 'R22', 'R407C', 'R717'
(ammonia), 'R744' (CO2, subcritical only here), 'R1234yf', 'R513A' ...
Line sizing: Darcy-Weisbach with Colebrook on CoolProp properties; the pressure drop is also
expressed as the equivalent saturation-temperature drop (ASHRAE Refrigeration ch. 1, the
"1 K / 2 F per line" design criterion is an input you compare against).
Temperatures, pressures, mass flows, capacities and lengths carry units.
"""

from __future__ import annotations

import math

from CoolProp.CoolProp import PropsSI

from ..units import Q_, mag, strict
from .piping import colebrook


def _st(name, P, T, h, s, x=None):
    d = {"P": Q_(P, "Pa").to("kPa"), "T": Q_(T, "K").to("degC"), "h": Q_(h, "J/kg").to("kJ/kg"),
         "s": Q_(s, "J/(kg*K)").to("kJ/(kg*K)")}
    if x is not None:
        d["quality"] = x
    d["name"] = name
    return d


@strict(T_evap="degC", T_cond="degC", P_evap="Pa", P_cond="Pa", superheat="delta_degC",
        subcooling="delta_degC", capacity="W", m_dot="kg/s")
def vapor_compression_cycle(refrigerant: str, T_evap=None, T_cond=None, P_evap=None, P_cond=None,
                            superheat=Q_(0, "delta_degC"), subcooling=Q_(0, "delta_degC"),
                            eta_isentropic: float = 1.0, capacity=None, m_dot=None,
                            eta_volumetric: float = 1.0) -> dict:
    """Single-stage vapour-compression cycle state points and performance (see module doc).

    Give the evaporator by T_evap (saturated dew) or P_evap, the condenser by T_cond (dew) or
    P_cond. Optional capacity (refrigeration effect, e.g. '10 ton_r') or m_dot to get flows,
    compressor power, heat rejection and suction volume flow (displacement = V_suction/eta_vol).
    """
    f = refrigerant
    Pe = mag(P_evap, "Pa") if P_evap is not None else PropsSI("P", "T", mag(T_evap, "K"), "Q", 1, f)
    Pc = mag(P_cond, "Pa") if P_cond is not None else PropsSI("P", "T", mag(T_cond, "K"), "Q", 1, f)
    if Pc <= Pe:
        raise ValueError("condensing pressure must exceed evaporating pressure")
    Te_dew = PropsSI("T", "P", Pe, "Q", 1, f)
    Tc_dew = PropsSI("T", "P", Pc, "Q", 1, f)
    Tc_bub = PropsSI("T", "P", Pc, "Q", 0, f)
    sh, sc = mag(superheat, "delta_degC"), mag(subcooling, "delta_degC")
    if sh > 0:
        T1 = Te_dew + sh
        h1, s1 = PropsSI("H", "P", Pe, "T", T1, f), PropsSI("S", "P", Pe, "T", T1, f)
    else:
        T1 = Te_dew
        h1, s1 = PropsSI("H", "P", Pe, "Q", 1, f), PropsSI("S", "P", Pe, "Q", 1, f)
    v1 = 1 / PropsSI("D", "P", Pe, "H", h1, f)
    h2s = PropsSI("H", "P", Pc, "S", s1, f)
    eta = float(eta_isentropic)
    h2 = h1 + (h2s - h1) / eta
    T2, s2 = PropsSI("T", "P", Pc, "H", h2, f), PropsSI("S", "P", Pc, "H", h2, f)
    if sc > 0:
        T3 = Tc_bub - sc
        h3, s3 = PropsSI("H", "P", Pc, "T", T3, f), PropsSI("S", "P", Pc, "T", T3, f)
    else:
        T3 = Tc_bub
        h3, s3 = PropsSI("H", "P", Pc, "Q", 0, f), PropsSI("S", "P", Pc, "Q", 0, f)
    h4 = h3
    T4, s4 = PropsSI("T", "P", Pe, "H", h4, f), PropsSI("S", "P", Pe, "H", h4, f)
    x4 = PropsSI("Q", "P", Pe, "H", h4, f)
    qe, w, qc = h1 - h4, h2 - h1, h2 - h3
    out = {
        "states": [_st("1 suction", Pe, T1, h1, s1), _st("2 discharge", Pc, T2, h2, s2),
                   _st("3 liquid", Pc, T3, h3, s3), _st("4 evaporator inlet", Pe, T4, h4, s4, x4)],
        "q_evap": Q_(qe, "J/kg").to("kJ/kg"), "w_comp": Q_(w, "J/kg").to("kJ/kg"),
        "q_cond": Q_(qc, "J/kg").to("kJ/kg"), "COP_cooling": qe / w, "COP_heating": qc / w,
        "COP_carnot": Te_dew / (Tc_dew - Te_dew), "pressure_ratio": Pc / Pe,
        "T_discharge": Q_(T2, "K").to("degC"), "flash_quality": x4,
        "v_suction": Q_(v1, "m**3/kg"),
    }
    out["second_law_efficiency"] = out["COP_cooling"] / out["COP_carnot"]
    md = None
    if capacity is not None:
        md = mag(capacity, "W") / qe
    elif m_dot is not None:
        md = mag(m_dot, "kg/s")
    if md is not None:
        out.update({
            "m_dot": Q_(md, "kg/s"), "capacity": Q_(md * qe, "W").to("kW"),
            "compressor_power": Q_(md * w, "W").to("kW"), "heat_rejection": Q_(md * qc, "W").to("kW"),
            "suction_volume_flow": Q_(md * v1, "m**3/s").to("cfm"),
            "displacement": Q_(md * v1 / float(eta_volumetric), "m**3/s").to("cfm"),
            "kW_per_ton": (Q_(md * w, "W") / Q_(md * qe, "W").to("ton_r")).to("kW/ton_r"),
        })
    return out


@strict(T_evap="degC", T_cond="degC")
def carnot_cop(T_evap, T_cond) -> dict:
    """Reversed-Carnot COPs: cooling Tl/(Th - Tl), heating Th/(Th - Tl) (absolute temperatures)."""
    tl, th = mag(T_evap, "K"), mag(T_cond, "K")
    return {"COP_cooling": tl / (th - tl), "COP_heating": th / (th - tl)}


@strict(T_sat="degC", m_dot="kg/s", D="m", L="m", roughness="m", T="degC", capacity="W")
def refrigerant_line(refrigerant: str, line: str, T_sat, D, L, m_dot=None, capacity=None,
                     cycle: dict | None = None, T=None, roughness=Q_(0.0015, "mm")) -> dict:
    """Pressure drop in a refrigerant line (single phase) and its saturation-temperature penalty.

    line: 'suction' (saturated vapour at T_sat, or superheated at T), 'discharge' (vapour at
    the condensing pressure; give T = discharge temperature), 'liquid' (saturated liquid at the
    condensing T_sat, or subcooled at T). L = total equivalent length (pipe + fittings).
    Mass flow m_dot, or capacity together with a `cycle` dict from vapor_compression_cycle
    (m_dot = capacity / q_evap). Drawn copper roughness 1.5 um default.
    Returns velocity, Re, f, dp, and dT_sat = Tsat(P) - Tsat(P - dp) (for liquid lines the
    loss of subcooling margin is what matters; dT_sat is still reported).
    """
    f = refrigerant
    Ts = mag(T_sat, "K")
    P = PropsSI("P", "T", Ts, "Q", 1 if line in ("suction", "discharge") else 0, f)
    if line in ("suction", "discharge"):
        if T is None:
            if line == "discharge":
                raise ValueError("give the discharge temperature T")
            rho, mu = PropsSI("D", "P", P, "Q", 1, f), PropsSI("V", "P", P, "Q", 1, f)
        else:
            rho, mu = PropsSI("D", "P", P, "T", mag(T, "K"), f), PropsSI("V", "P", P, "T", mag(T, "K"), f)
    elif line == "liquid":
        if T is None:
            rho, mu = PropsSI("D", "P", P, "Q", 0, f), PropsSI("V", "P", P, "Q", 0, f)
        else:
            rho, mu = PropsSI("D", "P", P, "T", mag(T, "K"), f), PropsSI("V", "P", P, "T", mag(T, "K"), f)
    else:
        raise ValueError("line: 'suction', 'discharge' or 'liquid'")
    if m_dot is not None:
        md = mag(m_dot, "kg/s")
    elif capacity is not None and cycle is not None:
        md = mag(capacity, "W") / mag(cycle["q_evap"], "J/kg")
    else:
        raise ValueError("give m_dot, or capacity with a cycle dict")
    d = mag(D, "m")
    A = math.pi * d * d / 4
    V = md / (rho * A)
    Re = rho * V * d / mu
    fr = 64 / Re if Re < 2300 else colebrook(Re, mag(roughness, "m") / d)
    dp = fr * mag(L, "m") / d * rho * V * V / 2
    q_ = 1 if line != "liquid" else 0
    T_down = PropsSI("T", "P", P - dp, "Q", q_, f) if dp < P else float("nan")
    return {"m_dot": Q_(md, "kg/s"), "V": Q_(V, "m/s").to("ft/min"), "rho": Q_(rho, "kg/m**3"),
            "Re": Re, "f": fr, "dp": Q_(dp, "Pa").to("psi"),
            "dT_sat": Q_(Ts - T_down if line != "liquid" else PropsSI("T", "P", P, "Q", 0, f) - T_down,
                         "delta_degC").to("delta_degF")}


@strict(T_sat="degC", height="m")
def liquid_line_static_loss(refrigerant: str, T_sat, height) -> dict:
    """Static pressure change for a vertical liquid-line rise (rho g h at saturated liquid
    density) and the equivalent loss of subcooling (ASHRAE Refrigeration ch. 1)."""
    f = refrigerant
    Ts = mag(T_sat, "K")
    P = PropsSI("P", "T", Ts, "Q", 0, f)
    rho = PropsSI("D", "P", P, "Q", 0, f)
    dp = rho * 9.80665 * mag(height, "m")
    T2 = PropsSI("T", "P", P - dp, "Q", 0, f)
    return {"dp": Q_(dp, "Pa").to("psi"), "subcooling_lost": Q_(Ts - T2, "delta_degC").to("delta_degF")}
