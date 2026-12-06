"""Air-side duct design: friction, equivalent diameters, sizing methods, fittings, fans.

Sources: ASHRAE Handbook - Fundamentals (2017/2021) ch. 21 "Duct Design":
  eq. 19 Re = rho V Dh / mu (IP standard air Re = 8.56 D V, D in, V fpm);
  eq. 20 Colebrook;  eq. 21/22 Altshul-Tsal f' = 0.11 (eps/D + 68/Re)^0.25,
         f = f' if f' >= 0.018 else 0.85 f' + 0.0028;
  eq. 24 hydraulic diameter Dh = 4A/P;  eq. 25 Huebscher rectangular equivalent
         De = 1.30 (ab)^0.625 / (a+b)^0.25;  eq. 26-27 flat oval De = 1.55 AR^0.625 / P^0.25,
         AR = pi b^2/4 + b(a - b), P = pi b + 2(a - b);
  velocity pressure Pv = rho V^2 / 2 (IP standard air: Pv = (V/4005)^2 in.wg, V fpm);
  fitting loss dPt = C Pv (C from the fitting database / project -- an INPUT);
  Table 1 roughness: galvanized steel, beaded slip seams 1.2 m spacing 0.09 mm (0.0003 ft) =
  "medium smooth" -- the default; pass the project's value.
Independent check (tests): Wright (1945) friction-chart fit dp/100ft = 0.109136 Q^1.9 / D^5.02
(in.wg per 100 ft, cfm, in; galvanized, standard air) -- `friction_rate_wright`.
Fans: AMCA 201 / ASHRAE Systems ch. 21 fan laws Q ~ N D^3, P ~ rho N^2 D^2, W ~ rho N^3 D^5;
system curve dP = k Q^2 (+ static); system effect dP_SEF = C_SEF Pv (AMCA 201 factor = INPUT).
Static regain: SMACNA HVAC Systems Duct Design 4e ch. 7 / ASHRAE ch. 21 -- regain
R (Pv_up - Pv_down) balances friction + fitting losses of the next section (R input, ~0.5-0.9).
  UNVERIFIED against a published numeric example: the openly reachable worked examples (e.g. ASHRAE
  Guide 1959 ch. 21 Example 7, R = 0.5) size from charts with rounded duct sizes, so no number
  could be pinned; tests check only the balance identity (regain = loss in every section).
Standard air: 1.204 kg/m^3 (0.075 lb/ft^3), mu = 1.81e-5 Pa s, 20 degC, 101.325 kPa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from ..units import Q_, mag, require, strict
from .piping import colebrook

RHO_STD = Q_(1.204, "kg/m**3")
MU_STD = Q_(1.81e-5, "Pa*s")
EPS_GALV = Q_(0.09, "mm")


# ------------------------------------------------------------------------------------------------
# geometry
# ------------------------------------------------------------------------------------------------

@strict(a="m", b="m")
def equivalent_diameter_rect(a, b) -> "Q_":
    """Huebscher circular equivalent of a rectangular duct (equal flow, friction and length),
    ASHRAE Fundamentals ch. 21 eq. 25: De = 1.30 (ab)^0.625 / (a+b)^0.25."""
    x, y = mag(a, "m"), mag(b, "m")
    return Q_(1.30 * (x * y) ** 0.625 / (x + y) ** 0.25, "m").to(a.units)


@strict(a="m", b="m")
def equivalent_diameter_flat_oval(a, b) -> "Q_":
    """Flat-oval equivalent diameter, ASHRAE ch. 21 eq. 26-27 (a = major, b = minor axis):
    De = 1.55 AR^0.625 / P^0.25, AR = pi b^2/4 + b(a-b), P = pi b + 2(a-b)."""
    x, y = mag(a, "m"), mag(b, "m")
    if y > x:
        raise ValueError("a is the major axis (a >= b)")
    AR = math.pi * y * y / 4 + y * (x - y)
    P = math.pi * y + 2 * (x - y)
    return Q_(1.55 * AR ** 0.625 / P ** 0.25, "m").to(a.units)


@strict(a="m", b="m", D="m")
def duct_section(D=None, a=None, b=None, shape=None) -> dict:
    """Area, perimeter, hydraulic diameter Dh = 4A/P and equivalent diameter De of a round (D),
    rectangular (a x b) or flat-oval (shape='flat_oval', a major x b minor) duct."""
    if D is not None:
        d = mag(D, "m")
        A, P, De = math.pi * d * d / 4, math.pi * d, d
    elif a is not None and b is not None:
        x, y = mag(a, "m"), mag(b, "m")
        if shape == "flat_oval":
            A = math.pi * y * y / 4 + y * (x - y)
            P = math.pi * y + 2 * (x - y)
            De = 1.55 * A ** 0.625 / P ** 0.25
        else:
            A, P = x * y, 2 * (x + y)
            De = 1.30 * (x * y) ** 0.625 / (x + y) ** 0.25
    else:
        raise ValueError("give D, or a and b")
    return {"area": Q_(A, "m**2"), "perimeter": Q_(P, "m"), "Dh": Q_(4 * A / P, "m"),
            "De": Q_(De, "m")}


# ------------------------------------------------------------------------------------------------
# friction
# ------------------------------------------------------------------------------------------------

@strict(V="m/s", rho="kg/m**3")
def velocity_pressure(V, rho=RHO_STD) -> "Q_":
    """Pv = rho V^2 / 2 (ASHRAE ch. 21 eq. 7). Standard air: Pv[in.wg] = (V[fpm]/4005)^2."""
    return Q_(0.5 * mag(rho, "kg/m**3") * mag(V, "m/s") ** 2, "Pa").to("in_wc")


def altshul_tsal(Re: float, eD: float) -> float:
    """ASHRAE ch. 21 eq. 21-22 explicit Darcy friction factor (Altshul-Tsal)."""
    fp = 0.11 * (float(eD) + 68.0 / float(Re)) ** 0.25
    return fp if fp >= 0.018 else 0.85 * fp + 0.0028


@strict(flow="m**3/s", D="m", a="m", b="m", L="m", roughness="m", rho="kg/m**3", mu="Pa*s")
def duct_friction(flow, D=None, a=None, b=None, L=Q_(100, "ft"), roughness=EPS_GALV, rho=RHO_STD,
                  mu=MU_STD, shape=None, basis="Dh", method="colebrook") -> dict:
    """Darcy-Weisbach friction loss in a straight duct (ASHRAE ch. 21 eq. 18):
    dp_f = f (L/Dh) rho V^2/2, f by Colebrook (eq. 20) or Altshul-Tsal (eq. 22).

    Non-round ducts: basis='Dh' uses the actual velocity Q/A with the hydraulic diameter (the
    Darcy form ASHRAE ch. 21 recommends); basis='De' treats the duct as the equivalent round
    (Huebscher/flat-oval De) -- the friction-chart method. They differ by a few percent.
    Returns velocity, velocity pressure, Re, f, dp over L and the friction rate per 100 ft.
    """
    sec = duct_section(D=D, a=a, b=b, shape=shape)
    Qm = mag(flow, "m**3/s")
    if basis == "De":
        Dh = mag(sec["De"], "m")
        A = math.pi * Dh * Dh / 4
    elif basis == "Dh":
        Dh, A = mag(sec["Dh"], "m"), mag(sec["area"], "m**2")
    else:
        raise ValueError("basis 'Dh' or 'De'")
    V = Qm / A
    r, m_ = mag(rho, "kg/m**3"), mag(mu, "Pa*s")
    Re = r * V * Dh / m_
    eD = mag(roughness, "m") / Dh
    if Re < 2300:
        f = 64 / Re
    elif method == "colebrook":
        f = colebrook(Re, eD)
    elif method == "altshul":
        f = altshul_tsal(Re, eD)
    else:
        raise ValueError("method 'colebrook' or 'altshul'")
    Lm = mag(L, "m")
    pv = 0.5 * r * V * V
    dp = f * Lm / Dh * pv
    return {"V": Q_(V, "m/s").to("ft/min"), "Pv": Q_(pv, "Pa").to("in_wc"), "Re": Re, "f": f,
            "Dh": Q_(Dh, "m").to("in"), "dp": Q_(dp, "Pa").to("in_wc"),
            "friction_rate": Q_(dp / Lm * 30.48, "Pa").to("in_wc")}  # per 100 ft


@strict(flow="cfm", D="in")
def friction_rate_wright(flow, D) -> "Q_":
    """Friction-chart fit for galvanized round duct, standard air (Wright 1945; ASHRAE friction
    chart basis): dp/100 ft = 0.109136 Q^1.9 / D^5.02 [in.wg; cfm; in]. Check method only."""
    return Q_(0.109136 * mag(flow, "cfm") ** 1.9 / mag(D, "in") ** 5.02, "in_wc")


# ------------------------------------------------------------------------------------------------
# sizing
# ------------------------------------------------------------------------------------------------

def _round_up(d_in: float, sizes) -> float | None:
    if sizes is None:
        return None
    s = sorted(mag(require(x, "in", "standard_sizes"), "in") for x in sizes)
    return next((x for x in s if x >= d_in - 1e-9), None)


@strict(flow="m**3/s", friction_rate="in_wc", roughness="m", rho="kg/m**3", mu="Pa*s",
        standard_sizes="in")
def size_round_equal_friction(flow, friction_rate, roughness=EPS_GALV, rho=RHO_STD, mu=MU_STD,
                              standard_sizes=None, method="colebrook") -> dict:
    """Equal-friction sizing: round diameter giving `friction_rate` (pressure per 100 ft) at
    `flow`. Optionally rounds up to the smallest of `standard_sizes` (list of lengths) and
    reports the friction rate and velocity at that size."""
    target = mag(friction_rate, "Pa")
    g = lambda d: mag(duct_friction(Q_(mag(flow, "m**3/s"), "m**3/s"), D=Q_(d, "m"), L=Q_(100, "ft"),  # noqa: E731
                                    roughness=roughness, rho=rho, mu=mu, method=method)["dp"], "Pa") - target
    d = brentq(g, 0.01, 10.0, xtol=1e-9)
    out = {"D": Q_(d, "m").to("in"),
           "V": Q_(mag(flow, "m**3/s") / (math.pi * d * d / 4), "m/s").to("ft/min")}
    ds = _round_up(Q_(d, "m").to("in").magnitude, standard_sizes)
    if standard_sizes is not None:
        if ds is None:
            raise ValueError("required diameter exceeds the largest standard size")
        r = duct_friction(flow, D=Q_(ds, "in"), roughness=roughness, rho=rho, mu=mu, method=method)
        out.update({"D_selected": Q_(ds, "in"), "friction_rate_selected": r["friction_rate"],
                    "V_selected": r["V"]})
    return out


@strict(flow="m**3/s", velocity="m/s", standard_sizes="in")
def size_round_velocity(flow, velocity, standard_sizes=None) -> dict:
    """Velocity method: D = sqrt(4Q / (pi V)); optional round-up to a standard size."""
    d = math.sqrt(4 * mag(flow, "m**3/s") / (math.pi * mag(velocity, "m/s")))
    out = {"D": Q_(d, "m").to("in")}
    ds = _round_up(out["D"].magnitude, standard_sizes)
    if standard_sizes is not None:
        if ds is None:
            raise ValueError("required diameter exceeds the largest standard size")
        out["D_selected"] = Q_(ds, "in")
        out["V_selected"] = Q_(mag(flow, "m**3/s") / (math.pi * (ds * 0.0254) ** 2 / 4),
                               "m/s").to("ft/min")
    return out


@strict(De="m", b="m", increment="in")
def rect_for_equivalent(De, b, increment=None) -> dict:
    """Width a of a rectangular duct of fixed side b with Huebscher De equal to the target
    (inverse of ASHRAE eq. 25). Optional round-up of a to `increment` (e.g. '2 in')."""
    t, y = mag(De, "m"), mag(b, "m")
    g = lambda x: 1.30 * (x * y) ** 0.625 / (x + y) ** 0.25 - t  # noqa: E731
    a = brentq(g, 1e-4, 100.0, xtol=1e-10)
    out = {"a": Q_(a, "m").to("in"), "aspect_ratio": max(a, y) / min(a, y)}
    if increment is not None:
        inc = mag(increment, "in")
        a_sel = math.ceil(Q_(a, "m").to("in").magnitude / inc - 1e-9) * inc
        out["a_selected"] = Q_(a_sel, "in")
        out["De_selected"] = equivalent_diameter_rect(Q_(a_sel, "in"), Q_(y, "m").to("in"))
    return out


@strict(De="m")
def rect_for_aspect(De, aspect_ratio: float) -> dict:
    """Rectangular a x b (a = AR b) with Huebscher De equal to the target."""
    ar = float(aspect_ratio)
    t = mag(De, "m")
    # De = 1.30 (AR b^2)^0.625/((AR+1) b)^0.25 = 1.30 AR^0.625 b^1.0 / (AR+1)^0.25
    b = t * (ar + 1) ** 0.25 / (1.30 * ar ** 0.625)
    return {"a": Q_(ar * b, "m").to("in"), "b": Q_(b, "m").to("in")}


@strict(V="m/s", Pv="Pa", rho="kg/m**3")
def fitting_loss(C: float, V=None, Pv=None, rho=RHO_STD) -> "Q_":
    """Total-pressure loss of a fitting dPt = C Pv (ASHRAE ch. 21 eq. 37). C is referenced to the
    section whose velocity is given -- take it from the fitting table the project uses."""
    pv = mag(Pv, "Pa") if Pv is not None else mag(velocity_pressure(V, rho), "Pa")
    return Q_(float(C) * pv, "Pa").to("in_wc")


@strict(D_first="m", roughness="m", rho="kg/m**3", mu="Pa*s")
def static_regain_sizing(sections: list, D_first, R: float = 0.75, roughness=EPS_GALV,
                         rho=RHO_STD, mu=MU_STD) -> list:
    """Static-regain sizing of a trunk (SMACNA Duct Design 4e ch. 7; ASHRAE ch. 21).

    sections: list of dicts {'flow': Q, 'L': length, 'C': fitting loss coefficient (on this
    section's velocity, default 0)} in flow order; the first section has diameter D_first.
    Each later section's diameter is chosen so the static regain from the velocity drop equals
    its losses:  R (Pv_up - Pv) = dp_friction(D) + C Pv,  so static pressure stays constant at
    every take-off. Returns per-section D, V, Pv, friction loss, regain and static change.
    """
    r = float(R)
    out = []
    d_prev = mag(D_first, "m")
    for i, s in enumerate(sections):
        Qm = mag(require(s["flow"], "m**3/s", f"sections[{i}].flow"), "m**3/s")
        L = require(s.get("L", 0), "m", f"sections[{i}].L")
        C = float(s.get("C", 0.0))

        def losses(d):
            fr = duct_friction(Q_(Qm, "m**3/s"), D=Q_(d, "m"), L=L, roughness=roughness, rho=rho, mu=mu)
            pv = mag(fr["Pv"], "Pa")
            return mag(fr["dp"], "Pa") + C * pv, pv

        if i == 0:
            d = d_prev
            loss, pv = losses(d)
            regain = 0.0
        else:
            pv_up = out[-1]["_pv"]
            g = lambda d: r * (pv_up - losses(d)[1]) - losses(d)[0]  # noqa: E731
            lo, hi = 0.02, 10.0
            if g(hi) < 0:
                raise ValueError(f"section {i}: no diameter regains its losses (upstream Pv too low)")
            if g(lo) > 0:
                lo = 0.001
            d = brentq(g, lo, hi, xtol=1e-9)
            loss, pv = losses(d)
            regain = r * (pv_up - pv)
        out.append({"D": Q_(d, "m").to("in"), "V": Q_(Qm / (math.pi * d * d / 4), "m/s").to("ft/min"),
                    "Pv": Q_(pv, "Pa").to("in_wc"), "loss": Q_(loss, "Pa").to("in_wc"),
                    "regain": Q_(regain, "Pa").to("in_wc"),
                    "static_change": Q_(regain - loss if i else -loss, "Pa").to("in_wc"), "_pv": pv})
    for o in out:
        o.pop("_pv")
    return out


# ------------------------------------------------------------------------------------------------
# fans
# ------------------------------------------------------------------------------------------------

@strict(flow="cfm", pressure="in_wc", power="W")
def fan_laws(flow, pressure, power=None, speed_ratio=1.0, diameter_ratio=1.0,
             density_ratio=1.0) -> dict:
    """Fan laws (AMCA 201; ASHRAE Systems ch. 21 Table 2), geometrically similar fans:
    Q2 = Q1 (N2/N1)(D2/D1)^3;  P2 = P1 (rho2/rho1)(N2/N1)^2 (D2/D1)^2;
    W2 = W1 (rho2/rho1)(N2/N1)^3 (D2/D1)^5. Ratios are new/old."""
    n, d, r = float(speed_ratio), float(diameter_ratio), float(density_ratio)
    out = {"flow": (flow * n * d ** 3).to("cfm"), "pressure": (pressure * r * n * n * d * d).to("in_wc")}
    if power is not None:
        out["power"] = (power * r * n ** 3 * d ** 5).to("hp")
    return out


@strict(flow="m**3/s", pressure="Pa")
def fan_power(flow, pressure, eff_fan: float = 1.0, eff_motor: float = 1.0,
              eff_drive: float = 1.0) -> dict:
    """Air power = Q dPt (IP: hp = cfm in.wg / 6356); shaft = air / eff_fan;
    input = shaft / (eff_drive eff_motor)."""
    air = Q_(mag(flow, "m**3/s") * mag(pressure, "Pa"), "W")
    shaft = air / float(eff_fan)
    return {"air_power": air.to("hp"), "shaft_power": shaft.to("hp"),
            "input_power": (shaft / (float(eff_motor) * float(eff_drive))).to("kW")}


@strict(flow="m**3/s", pressure="Pa", static="Pa")
def system_curve_k(flow, pressure, static=Q_(0, "Pa")) -> "Q_":
    """k in dP = static + k Q^2 through a design point (Pa per (m^3/s)^2)."""
    return Q_((mag(pressure, "Pa") - mag(static, "Pa")) / mag(flow, "m**3/s") ** 2, "Pa*s**2/m**6")


@strict(V_outlet="m/s", rho="kg/m**3")
def system_effect(C_sef: float, V_outlet, rho=RHO_STD) -> "Q_":
    """System-effect pressure loss dP = C_SEF Pv (AMCA 201 sec. 8; C_SEF from the AMCA 201 /
    ASHRAE Systems system-effect curves for the inlet/outlet condition -- an INPUT)."""
    return Q_(float(C_sef) * mag(velocity_pressure(V_outlet, rho), "Pa"), "Pa").to("in_wc")


@dataclass
class FanCurve:
    """Fan pressure-flow curve from catalogue points (flows and pressures with units).

    Fitted with a monotone PCHIP through the points (or 'quadratic' least squares). Speed changes
    use the fan laws: Q ~ N, P ~ N^2 (`at_speed`). power: optional shaft power points.
    """
    flows: list
    pressures: list
    power: list | None = None
    fit: str = "pchip"
    speed_ratio: float = 1.0
    _q: list = field(init=False, repr=False)
    _p: list = field(init=False, repr=False)

    def __post_init__(self):
        self._q = [mag(x, "m**3/s") for x in require(list(self.flows), "m**3/s", "flows")]
        self._p = [mag(x, "Pa") for x in require(list(self.pressures), "Pa", "pressures")]
        if any(b <= a for a, b in zip(self._q, self._q[1:])):
            raise ValueError("flows must be strictly increasing")
        if self.fit == "pchip":
            from scipy.interpolate import PchipInterpolator
            self._f = PchipInterpolator(self._q, self._p, extrapolate=False)
        else:
            c = np.polyfit(self._q, self._p, 2)
            self._f = np.poly1d(c)
        self._w = None
        if self.power is not None:
            from scipy.interpolate import PchipInterpolator
            w = [mag(x, "W") for x in require(list(self.power), "W", "power")]
            self._w = PchipInterpolator(self._q, w, extrapolate=False)

    def pressure(self, flow) -> "Q_":
        """Fan pressure at flow (fan-law scaled)."""
        n = self.speed_ratio
        qq = mag(require(flow, "m**3/s", "flow", allow_none=False), "m**3/s") / n
        if qq < self._q[0] - 1e-12 or qq > self._q[-1] + 1e-12:
            raise ValueError("flow outside the catalogue curve")
        return Q_(float(self._f(qq)) * n * n, "Pa").to("in_wc")

    def shaft_power(self, flow) -> "Q_":
        if self._w is None:
            raise ValueError("no power data")
        n = self.speed_ratio
        qq = mag(require(flow, "m**3/s", "flow", allow_none=False), "m**3/s") / n
        return Q_(float(self._w(qq)) * n ** 3, "W").to("hp")

    def at_speed(self, speed_ratio: float) -> "FanCurve":
        return FanCurve(self.flows, self.pressures, self.power, self.fit, float(speed_ratio))

    def operating_point(self, k, static=0) -> dict:
        """Intersection with the system curve dP = static + k Q^2 (k from system_curve_k)."""
        kk = mag(require(k, "Pa*s**2/m**6", "k", allow_none=False), "Pa*s**2/m**6")
        st = mag(require(static, "Pa", "static"), "Pa")
        n = self.speed_ratio
        g = lambda qq: float(self._f(qq / n)) * n * n - (st + kk * qq * qq)  # noqa: E731
        lo, hi = self._q[0] * n, self._q[-1] * n
        if g(lo) < 0 or g(hi) > 0:
            raise ValueError("system curve does not cross the fan curve within the catalogue range")
        qq = brentq(g, lo, hi, xtol=1e-12)
        out = {"flow": Q_(qq, "m**3/s").to("cfm"), "pressure": Q_(st + kk * qq * qq, "Pa").to("in_wc")}
        if self._w is not None:
            out["shaft_power"] = self.shaft_power(Q_(qq, "m**3/s"))
        return out
