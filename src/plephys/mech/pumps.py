"""Centrifugal pump curves, system curves, operating points, parallel/series units, affinity laws,
NPSH and power.

- `PumpCurve`: head (and optionally efficiency, NPSHr) vs flow from catalogue points, fitted as a
  least-squares quadratic / cubic, or interpolated (PCHIP monotone, or linear). Asking for a flow
  beyond the last catalogue point raises ValueError (operation beyond the published curve is not
  acceptable per most specs and every vendor note); `extrapolate=True` lifts that.
  `.parallel(n)`, `.series(n)`, `.affinity(speed_ratio, diameter_ratio)` return derived curves.
- `SystemCurve`: static head + k Q^2 + Darcy pipe segments + rated-point components, with terms
  evaluated either at the total flow (shared path) or at each unit's share (per-unit hose /
  strainer of parallel skids).
- `operating_point` (numeric, brentq) and `operating_point_quadratic` (closed form) for checking.
- `check_duty`, `min_units_for_duty`: can n units deliver flow Q against the system?
- `hydraulic_power`, `brake_power`, `motor_input`, `bhp_us`, `npsh_available`, `specific_speed`.

References: DOE-HDBK-1012/3-92 Module 5 (pump laws, parallel/series, NPSH); Karassik, Pump
Handbook 4e ch. 2; Hydraulic Institute ANSI/HI 9.6.1 (NPSH margin) and 1.3; Cengel & Cimbala
Fluid Mechanics ch. 14 (operating point, affinity laws).
Units: outputs in flow gpm, head ft of the pumped liquid. Every dimensional INPUT (catalogue
flows/heads/NPSHr, duty flows, static head, component drops, k, powers, temperatures) must carry
units ("600 gpm", Q_([0, 150, 300], "gpm")); bare numbers are refused (UnitsError). Efficiencies,
speed/diameter ratios, SG and stage counts are plain floats. Exception: operating_point_quadratic
is a pure closed-form check on bare coefficients in one consistent unit set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from ..units import Q_, mag, q, require, strict
from . import piping

G = 9.80665


def _fit(x, y, kind):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if kind in ("quadratic", "cubic"):
        deg = 2 if kind == "quadratic" else 3
        if len(x) < deg + 1:
            raise ValueError(f"{kind} fit needs >= {deg + 1} points")
        c = np.polyfit(x, y, deg)
        return (lambda z: float(np.polyval(c, z))), c[::-1]  # ascending coefficients
    if kind == "pchip":
        p = PchipInterpolator(x, y, extrapolate=True)
        return (lambda z: float(p(z))), None
    if kind == "linear":
        def lin(z):
            if z < x[0]:
                i = 0
            elif z > x[-1]:
                i = len(x) - 2
            else:
                return float(np.interp(z, x, y))
            return float(y[i] + (y[i + 1] - y[i]) * (z - x[i]) / (x[i + 1] - x[i]))
        return lin, None
    raise ValueError("kind must be quadratic, cubic, pchip or linear")


def _seq(xs, unit, name):
    """Catalogue column: a pint array quantity or a list of scalars, each with units."""
    if hasattr(xs, "units"):
        return list(np.atleast_1d(require(xs, unit, name)))
    return require(list(xs), unit, name)


@dataclass
class PumpCurve:
    """One pump (or a derived arrangement) from catalogue points.

    flows / heads: catalogue points with units (e.g. Q_([0, 300, 600], "gpm"), or lists of
    quantities / strings like "300 gpm"). fit: 'quadratic' (default; the usual
    hand-calc form H = a + bQ + cQ^2), 'cubic', 'pchip' (passes through every point), 'linear'.
    eff: optional efficiencies (fraction) at the same flows; npshr: optional NPSHr (lengths).
    """
    flows: list
    heads: list
    fit: str = "quadratic"
    eff: list | None = None
    npshr: list | None = None
    name: str = "pump"
    extrapolate: bool = False
    # arrangement / scaling (set by parallel/series/affinity)
    n_parallel: int = 1
    n_series: int = 1
    q_scale: float = 1.0
    h_scale: float = 1.0
    _h: object = field(init=False, repr=False)
    _e: object = field(init=False, repr=False, default=None)
    _n: object = field(init=False, repr=False, default=None)
    coeffs: object = field(init=False, default=None)

    def __post_init__(self):
        self._qp = [mag(x, "gpm") for x in _seq(self.flows, "gpm", "flows")]
        self._hp = [mag(x, "ft") for x in _seq(self.heads, "ft", "heads")]
        if any(b <= a for a, b in zip(self._qp, self._qp[1:])):
            raise ValueError("catalogue flows must be strictly increasing")
        self._h, self.coeffs = _fit(self._qp, self._hp, self.fit)
        if self.eff is not None:
            self._e, _ = _fit(self._qp, [float(e) for e in self.eff], "pchip")
        if self.npshr is not None:
            npv = [mag(x, "ft") for x in _seq(self.npshr, "ft", "npshr")]
            self._n, _ = _fit(self._qp, npv, "pchip")

    # -- the single-unit base curve in its own catalogue units ---------------------------------
    @property
    def q_max(self) -> "Q_":
        """Largest flow of the published curve for this arrangement."""
        return Q_(self._qp[-1] * self.q_scale * self.n_parallel, "gpm")

    def _q_unit(self, flow) -> float:
        Qg = mag(require(flow, "gpm", "flow", allow_none=False), "gpm")
        qu = Qg / self.n_parallel / self.q_scale
        if not self.extrapolate and (qu > self._qp[-1] * (1 + 1e-9) or qu < -1e-12):
            raise ValueError(
                f"{self.name}: {Qg:.1f} gpm is {qu:.1f} gpm per unit at catalogue speed, beyond "
                f"the published curve (0..{self._qp[-1]:.0f} gpm)")
        return qu

    def head(self, flow) -> "Q_":
        """Head developed by the arrangement at total flow."""
        return Q_(self._h(self._q_unit(flow)) * self.h_scale * self.n_series, "ft")

    def efficiency(self, flow) -> float:
        """Pump efficiency (affinity-scaled curves keep efficiency at the corresponding point)."""
        if self._e is None:
            raise ValueError("no efficiency data")
        return self._e(self._q_unit(flow))

    def npsh_required(self, flow) -> "Q_":
        if self._n is None:
            raise ValueError("no NPSHr data")
        # NPSHr scales ~ N^2 like head (affinity); series stages: first stage governs
        return Q_(self._n(self._q_unit(flow)) * self.h_scale, "ft")

    def _derive(self, **kw):
        d = PumpCurve(self.flows, self.heads, self.fit, self.eff, self.npshr, self.name,
                      self.extrapolate, self.n_parallel, self.n_series, self.q_scale, self.h_scale)
        for k, v in kw.items():
            setattr(d, k, v)
        return d

    def parallel(self, n: int) -> "PumpCurve":
        """n identical units in parallel: share flow equally, each develops the head at Q/n."""
        return self._derive(n_parallel=self.n_parallel * n, name=f"{n}x{self.name} parallel")

    def series(self, n: int) -> "PumpCurve":
        """n identical units in series: same flow, heads add."""
        return self._derive(n_series=self.n_series * n, name=f"{n}x{self.name} series")

    def affinity(self, speed_ratio=1.0, diameter_ratio=1.0) -> "PumpCurve":
        """Affinity laws: Q ~ N D, H ~ (N D)^2, P ~ (N D)^3. The impeller-trim form (D ratio) is
        approximate -- accurate within ~5-10 % for trims to ~80 % of full diameter (Karassik)."""
        r = float(speed_ratio) * float(diameter_ratio)
        if diameter_ratio < 0.75 or diameter_ratio > 1.0 + 1e-9:
            raise ValueError("impeller trim ratio outside 0.75-1.0: affinity law unreliable")
        return self._derive(q_scale=self.q_scale * r, h_scale=self.h_scale * r * r,
                            name=f"{self.name} x{r:.3f}")

    def shutoff_head(self) -> "Q_":
        return self.head(Q_(0, "gpm"))


@strict(flow="gpm", head="ft", power="W")
def affinity_point(flow, head, power=None, speed_ratio=1.0, diameter_ratio=1.0) -> dict:
    """Scale one duty point by the affinity laws (Q2 = Q1 r, H2 = H1 r^2, P2 = P1 r^3)."""
    r = float(speed_ratio) * float(diameter_ratio)
    out = {"flow": q(flow) * r, "head": q(head) * r * r}
    if power is not None:
        out["power"] = q(power) * r**3
    return out


# ---------------------------------------------------------------------------------------------
# System curve
# ---------------------------------------------------------------------------------------------

@dataclass
class Component:
    """A component with a rated pressure drop: dP = dP_rated (Q/Q_rated)^2. dp in head (ft) or
    pressure (converted with rho). dp_max: allowable drop (checked, not added)."""
    name: str
    dp_rated: object
    Q_rated: object
    dp_max: object | None = None

    def __post_init__(self):
        self.dp_rated = require(self.dp_rated, ("ft", "psi"), f"Component {self.name!r} dp_rated",
                                allow_none=False)
        self.Q_rated = require(self.Q_rated, "gpm", f"Component {self.name!r} Q_rated",
                               allow_none=False)
        self.dp_max = require(self.dp_max, ("ft", "psi"), f"Component {self.name!r} dp_max")


@dataclass
class SystemCurve:
    """Required head H(Q, n) = static + k Q^2 + shared losses at Q + per-unit losses at Q/n.

    static: static lift (a length), positive when the pump lifts the liquid.
    k: pure quadratic coefficient H = k Q^2 with units, e.g. Q_(1.5e-4, "ft/gpm**2").
    shared_segments / shared_components: on the common path (carry the total flow).
    per_unit_segments / per_unit_components: duplicated for EACH parallel unit (its own hose,
      strainer), evaluated at that unit's share Q/n and counted once (the paths are in parallel).
    fl: fluid dict from piping.fluid(); rho is used to turn pressure drops into head.
    """
    static: object = field(default_factory=lambda: Q_(0.0, "ft"))
    k: float = 0.0
    shared_segments: list = field(default_factory=list)
    shared_components: list = field(default_factory=list)
    per_unit_segments: list = field(default_factory=list)
    per_unit_components: list = field(default_factory=list)
    fl: dict | None = None
    seg_kw: dict = field(default_factory=dict)

    def __post_init__(self):
        self.static = require(self.static, "ft", "static", allow_none=False)
        self.k = require(self.k, "ft/gpm**2", "k", allow_none=False)
        self._k = mag(self.k, "ft/gpm**2")

    def _comp_head(self, c: Component, flow):
        dp = q(c.dp_rated)
        h = dp.to("ft") if dp.dimensionality == Q_(1, "ft").dimensionality else \
            piping.pressure_to_head(dp, self.fl["rho"] if self.fl else Q_(998.2, "kg/m**3"))
        r = float((q(flow) / q(c.Q_rated)).to("").magnitude)
        return h * r * r

    def breakdown(self, flow, n_units=1) -> dict:
        Qt = require(flow, "gpm", "flow", allow_none=False).to("gpm")
        Qu = Qt / n_units
        rows = {"static": q(self.static).to("ft"), "k_Q2": Q_(self._k * Qt.m**2, "ft")}
        for s in self.shared_segments:
            rows[f"pipe:{s.name}"] = piping.segment_loss(s, Qt, self.fl, **self.seg_kw)["h"]
        for c in self.shared_components:
            rows[f"comp:{c.name}"] = self._comp_head(c, Qt)
        for s in self.per_unit_segments:
            rows[f"unit_pipe:{s.name}"] = piping.segment_loss(s, Qu, self.fl, **self.seg_kw)["h"]
        for c in self.per_unit_components:
            rows[f"unit_comp:{c.name}"] = self._comp_head(c, Qu)
        return rows

    def head(self, flow, n_units=1) -> "Q_":
        return sum(self.breakdown(flow, n_units).values(), Q_(0.0, "ft"))

    def component_checks(self, flow, n_units=1) -> list:
        """Each component's scaled drop vs its allowable (dp_max)."""
        flow = require(flow, "gpm", "flow", allow_none=False)
        out = []
        for c, Qc in [(c, q(flow)) for c in self.shared_components] + \
                     [(c, q(flow) / n_units) for c in self.per_unit_components]:
            h = self._comp_head(c, Qc)
            row = {"component": c.name, "dp": h}
            if c.dp_max is not None:
                m = q(c.dp_max)
                lim = m.to("ft") if m.dimensionality == h.dimensionality else \
                    piping.pressure_to_head(m, self.fl["rho"] if self.fl else Q_(998.2, "kg/m**3"))
                row.update(limit=lim, margin=float(((lim - h) / lim).to("").magnitude),
                           ok=bool(h <= lim))
            out.append(row)
        return out


# ---------------------------------------------------------------------------------------------
# Operating point and duty checks
# ---------------------------------------------------------------------------------------------

def operating_point(pump: PumpCurve, system: SystemCurve, n_units=1) -> dict:
    """Intersection of `n_units` of `pump` in parallel with the system curve (system per-unit
    terms evaluated at Q/n). Numeric (brentq) over [0, curve end]. Raises ValueError if the
    curves do not cross within the published curve (no acceptable operating point)."""
    arr = pump.parallel(n_units) if n_units > 1 else pump
    qmax = arr.q_max.m

    def resid(Qg):
        return arr.head(Q_(Qg, "gpm")).m - system.head(Q_(Qg, "gpm"), n_units).m

    if resid(0.0) < 0:
        raise ValueError("system static head exceeds pump shutoff head: no flow")
    if resid(qmax) > 0:
        raise ValueError(
            f"pump curve and system curve do not intersect within the published curve "
            f"(at {qmax:.0f} gpm pump head still exceeds system head): duty point beyond curve")
    Qop = brentq(resid, 0.0, qmax, xtol=1e-9)
    Qq = Q_(Qop, "gpm")
    out = {"flow": Qq, "head": arr.head(Qq), "flow_per_unit": Qq / n_units, "n_units": n_units}
    if pump._e is not None:
        out["efficiency"] = arr.efficiency(Qq)
    return out


def operating_point_quadratic(a, b, c, H_static, k) -> float:
    """Closed form for pump H = a + bQ + cQ^2 and system H = H_s + kQ^2. Deliberately takes BARE
    coefficients in one consistent unit set (e.g. ft and gpm; returns Q in that flow unit): it is
    an independent algebraic check on operating_point, not a units-aware tool.
    (c - k) Q^2 + b Q + (a - H_s) = 0, positive root."""
    A, B, C = c - k, b, a - H_static
    if abs(A) < 1e-300:
        return -C / B
    disc = B * B - 4 * A * C
    if disc < 0:
        raise ValueError("no real intersection")
    roots = [(-B + s * math.sqrt(disc)) / (2 * A) for s in (1, -1)]
    pos = [r for r in roots if r >= 0]
    if not pos:
        raise ValueError("no positive intersection")
    return min(pos)


@strict(flow="gpm")
def check_duty(pump: PumpCurve, system: SystemCurve, flow, n_units=1) -> dict:
    """Can n_units parallel units deliver `flow` against the system? Each unit runs at flow/n and
    must develop the system head (with per-unit terms at flow/n). margin = (H_avail - H_req) /
    H_avail (fraction of available head left). A flow beyond the published curve -> ok False."""
    H_req = system.head(flow, n_units)
    try:
        H_av = pump.parallel(n_units).head(flow) if n_units > 1 else pump.head(flow)
    except ValueError as e:
        return {"ok": False, "reason": str(e), "H_required": H_req, "H_available": None,
                "margin": None, "flow_per_unit": q(flow).to("gpm") / n_units}
    margin = float(((H_av - H_req) / H_av).to("").magnitude)
    return {"ok": H_av >= H_req, "reason": "head" if H_av < H_req else "",
            "H_required": H_req, "H_available": H_av, "margin": margin,
            "flow_per_unit": q(flow).to("gpm") / n_units, "breakdown": system.breakdown(flow, n_units)}


@strict(flow="gpm")
def min_units_for_duty(pump: PumpCurve, system: SystemCurve, flow, n_max=6) -> dict:
    """Smallest number of parallel units that delivers `flow` against the system."""
    for n in range(1, n_max + 1):
        r = check_duty(pump, system, flow, n)
        if r["ok"]:
            return {"n_units": n, **r}
    raise ValueError(f"{n_max} units cannot deliver {q(flow).to('gpm'):.0f}")


# ---------------------------------------------------------------------------------------------
# Power, NPSH, specific speed
# ---------------------------------------------------------------------------------------------

@strict(flow="gpm", head="ft", rho="kg/m**3")
def hydraulic_power(flow, head, rho=Q_(998.2, "kg/m**3")) -> "Q_":
    """Water power P_w = rho g Q H."""
    return (q(rho) * Q_(G, "m/s**2") * q(flow) * q(head)).to("kW")


@strict(flow="gpm", head="ft", rho="kg/m**3")
def brake_power(flow, head, eff_pump, rho=Q_(998.2, "kg/m**3")) -> "Q_":
    """Shaft (brake) power = rho g Q H / eta_pump."""
    return (hydraulic_power(flow, head, rho) / float(eff_pump)).to("kW")


@strict(flow="gpm", head="ft")
def bhp_us(flow, head, eff_pump, sg=1.0) -> "Q_":
    """US hand form: BHP = Q[gpm] H[ft] SG / (3960 eta). (3960 = 33000 ft*lbf/min/hp / 8.333 lb/gal)"""
    return Q_(mag(flow, "gpm") * mag(head, "ft") * float(sg) / (3960 * float(eff_pump)), "hp")


@strict(shaft_power="W")
def motor_input(shaft_power, eff_motor, eff_drive=1.0) -> "Q_":
    """Electrical input = shaft / (eta_motor eta_drive)."""
    return (q(shaft_power) / (float(eff_motor) * float(eff_drive))).to("kW")


@strict(demand="W", available="W")
def power_check(demand, available) -> dict:
    """Electrical demand vs available supply; margin = (avail - demand)/avail."""
    d, a = q(demand).to("kW"), q(available).to("kW")
    return {"demand": d, "available": a, "margin": float(((a - d) / a).m), "ok": bool(d <= a)}


@strict(T="degC")
def vapor_pressure(T) -> "Q_":
    """Water saturation pressure at T (CoolProp IAPWS-95)."""
    return Q_(PropsSI("P", "T", mag(T, "K"), "Q", 0, "Water"), "Pa")


@strict(T="degC", z_suction="ft", h_loss_suction="ft", P_surface="psi", rho="kg/m**3",
        V_suction="ft/s")
def npsh_available(T, z_suction, h_loss_suction, P_surface=Q_(14.696, "psi"), rho=None,
                   V_suction=None) -> dict:
    """NPSHa = (P_surface - P_vapor)/(rho g) + z_s - h_fs  [+ V^2/2g if P_surface is a gauge
    reading at the suction flange rather than a free-surface pressure; pass V_suction then].
    P_surface absolute. z_suction: liquid level ABOVE the pump centreline (+) or below (-).
    HI 9.6.1: require NPSHa >= NPSHr x margin ratio (1.1-2.0 by application)."""
    if rho is None:
        rho = Q_(PropsSI("D", "T", mag(T, "K"), "P", 101325, "Water"), "kg/m**3")
    pv = vapor_pressure(T)
    hp = ((q(P_surface) - pv) / (q(rho) * Q_(G, "m/s**2"))).to("ft")
    hv = piping.velocity_head(V_suction) if V_suction is not None else Q_(0, "ft")
    npsha = hp + q(z_suction).to("ft") - q(h_loss_suction).to("ft") + hv
    return {"NPSHa": npsha, "h_pressure": hp, "P_vapor": pv.to("psi")}


@strict(npsha="ft", npshr="ft")
def npsh_margin(npsha, npshr, ratio_required=1.0) -> dict:
    ratio = float((q(npsha) / q(npshr)).to("").magnitude)
    return {"ratio": ratio, "ok": ratio >= ratio_required, "margin": q(npsha) - q(npshr)}


@strict(flow="gpm", head="ft")
def specific_speed(rpm, flow, head, stages=1) -> float:
    """US specific speed N_s = N sqrt(Q[gpm]) / H[ft per stage]^0.75 at BEP."""
    return float(rpm) * math.sqrt(mag(flow, "gpm")) / (mag(head, "ft") / stages) ** 0.75
