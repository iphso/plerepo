"""Cooling-coil process lines: apparatus dew point (ADP), bypass factor (BF), sensible heat
ratio, air-stream mixing.

The bypass-factor model (Carrier, *Handbook of Air Conditioning System Design* Part 1 ch. 8;
ASHRAE Fundamentals ch. 1 / Systems ch. 23 "coil process line"; McQuiston, Parker & Spitler 6e
sec. 3.x) treats the leaving air as a mix of a fraction BF that bypasses the coil at the
entering state and (1 - BF) that leaves saturated at the ADP:

    BF = (t_leave - t_adp)/(t_enter - t_adp) = (W_l - W_adp)/(W_e - W_adp) ~ (h_l - h_adp)/(h_e - h_adp)
    contact factor CF = 1 - BF ; BF(n rows) = BF(1 row)^n  (BF = exp(-hA/(m cp)), Carrier).

The ADP is where the straight line through the entering and leaving states (on the t-W chart)
meets the saturation curve. Saturation from CoolProp humid air (via psychro.state).
Temperatures and pressure carry units; BF, SHR, W are plain floats.
"""

from __future__ import annotations

import math

from CoolProp.HumidAirProp import HAPropsSI
from scipy.optimize import brentq

from ..units import Q_, mag, q, strict
from . import psychro as ps

CP_DA = 1.006   # kJ/(kg K) dry air (ASHRAE Fundamentals ch. 1 eq. 30)
CP_V = 1.86     # kJ/(kg K) water vapour
HG0 = 2501.0    # kJ/kg


def _w(s: dict) -> float:
    return float(q(s["W"]).to("dimensionless").magnitude)


def _wsat(t_c: float, p: float) -> float:
    return _w(ps.state(Q_(t_c, "degC"), rh=1.0, P=Q_(p, "Pa")))


def _p(s: dict) -> float:
    return mag(s.get("P", ps.P_STD), "Pa")


def adp_from_states(s_enter: dict, s_leave: dict) -> dict:
    """Apparatus dew point and bypass factor from entering and leaving air states (psychro.state
    dicts). Extends the straight t-W process line to saturation. Raises for a heating /
    humidifying process (no ADP)."""
    te, tl = mag(s_enter["T_db"], "degC"), mag(s_leave["T_db"], "degC")
    we, wl = _w(s_enter), _w(s_leave)
    p = _p(s_enter)
    if tl >= te:
        raise ValueError("leaving dry bulb must be below entering for a cooling-coil ADP")
    slope = (wl - we) / (tl - te)
    f = lambda t: we + slope * (t - te) - _wsat(t, p)  # noqa: E731
    lo = tl
    if f(lo) > 0:
        raise ValueError("leaving state is supersaturated (beyond the saturation curve)")
    while f(lo) <= 0:
        lo -= 5
        if lo < tl - 80:
            raise ValueError("process line does not reach saturation (check states)")
    t_adp = brentq(f, lo, tl, xtol=1e-9)
    bf = (tl - t_adp) / (te - t_adp)
    s_adp = ps.state(Q_(t_adp, "degC"), rh=1.0, P=Q_(p, "Pa"))
    return {"T_adp": Q_(t_adp, "degC"), "W_adp": s_adp["W"], "h_adp": s_adp["h"], "BF": bf,
            "CF": 1 - bf, "BF_by_W": (wl - _w(s_adp)) / (we - _w(s_adp)) if we != _w(s_adp) else None,
            "state_adp": s_adp}


@strict(T_adp="degC")
def leaving_state(s_enter: dict, T_adp, BF: float) -> dict:
    """Leaving-air state from entering state, ADP and bypass factor (mixing BF of entering air
    with (1 - BF) saturated air at the ADP: W and h mix linearly; the dry bulb follows from h, W)."""
    bf = float(BF)
    if not 0 <= bf < 1:
        raise ValueError("BF must be in [0, 1)")
    p = _p(s_enter)
    s_adp = ps.state(T_adp, rh=1.0, P=Q_(p, "Pa"))
    w = bf * _w(s_enter) + (1 - bf) * _w(s_adp)
    h = bf * mag(s_enter["h"], "kJ/kg") + (1 - bf) * mag(s_adp["h"], "kJ/kg")
    return _state_from_hw(h, w, p)


def _state_from_hw(h_kj: float, w: float, p: float) -> dict:
    # invert h(T, W) with CoolProp humid air
    t_k = HAPropsSI("T", "H", h_kj * 1000.0, "P", p, "W", w)
    return ps.state(Q_(t_k, "K"), W=w, P=Q_(p, "Pa"))


@strict(T_enter="degC", T_leave="degC", T_adp="degC")
def bypass_factor(T_enter, T_leave, T_adp) -> float:
    """BF = (t_leave - t_adp)/(t_enter - t_adp)  (dry-bulb form, Carrier Part 1 ch. 8)."""
    te, tl, ta = mag(T_enter, "degC"), mag(T_leave, "degC"), mag(T_adp, "degC")
    return (tl - ta) / (te - ta)


def bypass_factor_rows(BF_one_row: float, rows: int) -> float:
    """BF for n rows from the one-row value, BF_n = BF_1^n (each row an equal NTU; Carrier)."""
    return float(BF_one_row) ** int(rows)


def bypass_factor_ntu(NTU_air: float) -> float:
    """BF = exp(-NTU_air), NTU_air = h_o A_o / (m_air cp) (Carrier; McQuiston 6e eq. 14-xx)."""
    return math.exp(-float(NTU_air))


def sensible_heat_ratio(s_enter: dict, s_leave: dict) -> float:
    """SHR = sensible / total for the process s_enter -> s_leave (uses psychro.coil_load split)."""
    r = ps.coil_load(Q_(1, "m**3/s"), s_enter, s_leave)
    return float((r["sensible"] / r["total"]).to("").magnitude)


def adp_from_shr(s_room: dict, SHR: float) -> dict:
    """ADP on the room sensible-heat-ratio line: the line through the room state with
    dW/dt = cp_ma (1 - SHR) / (SHR * h_fg) (cp_ma = 1.006 + 1.86 W; h_fg ~ 2501 kJ/kg;
    ASHRAE Fundamentals ch. 1 protractor relation), intersected with saturation."""
    shr = float(SHR)
    if not 0 < shr <= 1:
        raise ValueError("SHR must be in (0, 1]")
    tr, wr, p = mag(s_room["T_db"], "degC"), _w(s_room), _p(s_room)
    slope = (CP_DA + CP_V * wr) * (1 - shr) / (shr * HG0)
    f = lambda t: wr + slope * (t - tr) - _wsat(t, p)  # noqa: E731
    lo = tr
    while f(lo) <= 0:
        lo -= 5
        if lo < tr - 80:
            raise ValueError("SHR line does not reach saturation")
    t = brentq(f, lo, tr, xtol=1e-9)
    s_adp = ps.state(Q_(t, "degC"), rh=1.0, P=Q_(p, "Pa"))
    return {"T_adp": Q_(t, "degC"), "W_adp": s_adp["W"], "state_adp": s_adp, "slope_dW_dT": slope}


@strict(V1="m**3/s", V2="m**3/s")
def mix(V1, s1: dict, V2, s2: dict) -> dict:
    """Adiabatic mixing of two air streams (ASHRAE Fundamentals ch. 1 eq. 43-45): dry-air
    mass-weighted W and h; volumetric flows are converted with each stream's specific volume.
    Returns the mixed state plus the outdoor-air mass fraction x2 (of stream 2)."""
    m1 = mag(V1, "m**3/s") / mag(s1["v"], "m**3/kg")
    m2 = mag(V2, "m**3/s") / mag(s2["v"], "m**3/kg")
    x = m2 / (m1 + m2)
    w = (1 - x) * _w(s1) + x * _w(s2)
    h = (1 - x) * mag(s1["h"], "kJ/kg") + x * mag(s2["h"], "kJ/kg")
    s = _state_from_hw(h, w, _p(s1))
    s["mass_fraction_2"] = x
    s["m_da"] = Q_(m1 + m2, "kg/s")
    return s


@strict(V_dot="m**3/s", T_adp="degC")
def coil_process(V_dot, s_enter: dict, T_adp, BF: float) -> dict:
    """Leaving state + coil loads for flow V_dot (at the entering state) through a coil with the
    given ADP and BF. Loads from psychro.coil_load (total by enthalpy, sensible by moist cp)."""
    s_l = leaving_state(s_enter, T_adp, BF)
    loads = ps.coil_load(V_dot, s_enter, s_l)
    tot = loads["total"]
    return {"leaving": s_l, **loads, "SHR": float((loads["sensible"] / tot).to("").magnitude)
            if tot.magnitude else None}
