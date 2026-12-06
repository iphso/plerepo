"""Open-channel and storm-drain hydraulics: sections, Manning normal depth, critical depth,
Froude number, specific energy, hydraulic jump, gradually-varied flow, pipe HGL with junction losses.

Everything is computed internally in SI (m, s, m^3/s) with Manning in the SI form
V = (1/n) R^(2/3) S^(1/2); the U.S. form V = (1.486/n) R^(2/3) S^(1/2) is the same equation
(1.486 = 3.2808^(1/3)), so n values are unit-free and identical in both systems.
Outputs are pint quantities in U.S. customary units (ft, cfs, ft/s); call ``.to(...)`` for SI.
Dimensional inputs (lengths, depths, discharges, elevations) MUST carry units ("6 ft", "50 cfs");
a bare number is refused (UnitsError) because it could be ft or m. Slopes (ft/ft), Manning n,
side slopes z (H:V), Froude numbers and step counts are dimensionless plain floats.
Section methods A(y), P(y), T(y), conveyance(y, n) are the internal SI float kernels (y in m).

References
- Chow, V.T. (1959) *Open-Channel Hydraulics*, McGraw-Hill: ch. 3 (specific energy, critical
  flow), ch. 5-6 (Manning, normal depth), ch. 9-10 (GVF, direct and standard step), ch. 15 (jump).
- Henderson, F.M. (1966) *Open Channel Flow*, ch. 2-4.
- FHWA HEC-22 (3rd ed., 2009 / 4th ed. 2024) *Urban Drainage Design Manual*, ch. 7 (storm drain
  HGL / EGL; junction losses h = K V^2/2g on the outlet-pipe velocity; exit loss on the EGL).

Sign conventions: depth y measured from the lowest point of the section (thalweg / pipe invert);
bed slope S0 positive downhill in the flow direction; station x increases DOWNSTREAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from ..units import Q_, mag, q, require, strict

G = 9.80665  # m/s^2 standard gravity
FT = 0.3048


def _m(x, unit="m") -> float:
    """INTERNAL: magnitude in SI; bare floats are taken as already SI (float kernels only).
    Public entry points validate their inputs with ``strict``/``require`` first."""
    if hasattr(x, "units"):
        return mag(x, unit)
    return float(x)


def _flow(x) -> float:
    return _m(x, "m**3/s")


def _ft(x_m: float):
    return Q_(x_m / FT, "ft")


def _cfs(x: float):
    return Q_(x, "m**3/s").to("cfs")


def _fps(x: float):
    return Q_(x, "m/s").to("ft/s")


# ---------------------------------------------------------------------------------------------
# Cross sections
# ---------------------------------------------------------------------------------------------

class Section:
    """Base class. Subclasses implement area, wetted perimeter and top width at depth y (SI)."""

    y_max: float = math.inf  # deepest depth for which the geometry is defined (m)

    def A(self, y: float) -> float:  # noqa: N802
        raise NotImplementedError

    def P(self, y: float) -> float:  # noqa: N802
        raise NotImplementedError

    def T(self, y: float) -> float:  # noqa: N802
        raise NotImplementedError

    def R(self, y: float) -> float:  # noqa: N802
        p = self.P(y)
        return self.A(y) / p if p > 0 else 0.0

    def conveyance(self, y: float, n: float) -> float:
        """K = (1/n) A R^(2/3) (SI) so that Q = K sqrt(Sf). Subdivided sections override."""
        return self.A(y) * self.R(y) ** (2 / 3) / n

    def alpha(self, y: float, n: float) -> float:
        """Energy (Coriolis) coefficient; 1 for a single-n section."""
        return 1.0

    def A_ybar(self, y: float) -> float:  # noqa: N802
        """First moment of flow area about the water surface, A * centroid depth (m^3).
        Generic numeric form: integral_0^y (y - eta) T(eta) d eta."""
        return quad(lambda e: (y - e) * self.T(e), 0.0, y, limit=200)[0]

    def props(self, y) -> dict:
        """Geometry at depth y (a pint length, e.g. "2 ft")."""
        ym = _m(require(y, "m", "y", allow_none=False))
        return {"y": _ft(ym), "A": Q_(self.A(ym), "m**2").to("ft**2"),
                "P": _ft(self.P(ym)), "T": _ft(self.T(ym)), "R": _ft(self.R(ym)),
                "D_hyd": _ft(self.A(ym) / self.T(ym)) if self.T(ym) > 0 else Q_(math.inf, "ft")}


@dataclass
class Trapezoidal(Section):
    """Trapezoid with bottom width b and side slopes z1, z2 (H:V, e.g. 3 for 3H:1V).
    b = 0 gives a triangle; z1 = z2 = 0 gives a rectangle. Optional depth limit y_max."""

    b: object = 0.0
    z1: float = 0.0
    z2: float | None = None
    depth_limit: object = None

    def __post_init__(self):
        self.b = _m(require(self.b, "m", "b"))
        self.depth_limit = require(self.depth_limit, "m", "depth_limit")
        self.z2 = self.z1 if self.z2 is None else float(self.z2)
        self.z1 = float(self.z1)
        self.y_max = _m(self.depth_limit) if self.depth_limit is not None else math.inf
        if self.b < 0 or self.z1 < 0 or self.z2 < 0 or (self.b == 0 and self.z1 + self.z2 == 0):
            raise ValueError("invalid trapezoid: need b >= 0, z >= 0 and a non-zero width")

    def A(self, y):
        return y * (self.b + 0.5 * (self.z1 + self.z2) * y)

    def P(self, y):
        return self.b + y * (math.sqrt(1 + self.z1**2) + math.sqrt(1 + self.z2**2))

    def T(self, y):
        return self.b + (self.z1 + self.z2) * y

    def A_ybar(self, y):
        # rectangle b*y*y/2 + two triangles z*y^2/2 * y/3
        return self.b * y * y / 2 + (self.z1 + self.z2) * y**3 / 6


def Rectangular(b, depth_limit=None) -> Trapezoidal:  # noqa: N802
    """Rectangular channel of width b."""
    return Trapezoidal(b=b, z1=0.0, z2=0.0, depth_limit=depth_limit)


def Triangular(z1, z2=None, depth_limit=None) -> Trapezoidal:  # noqa: N802
    """V (triangular) channel / gutter with side slopes z1, z2 (H:V)."""
    return Trapezoidal(b=0.0, z1=z1, z2=z2, depth_limit=depth_limit)


@dataclass
class Circular(Section):
    """Circular conduit of inside diameter D, flowing part-full (y <= D).

    theta = 2 acos(1 - 2y/D); A = D^2/8 (theta - sin theta); P = D theta / 2; T = D sin(theta/2).
    """

    D: object = 1.0

    def __post_init__(self):
        self.D = _m(require(self.D, "m", "D", allow_none=False))
        if self.D <= 0:
            raise ValueError("diameter must be positive")
        self.y_max = self.D

    def _theta(self, y):
        if y < 0 or y > self.D * (1 + 1e-12):
            raise ValueError(f"depth {y:.4g} m outside 0..D for circular section")
        return 2 * math.acos(max(-1.0, min(1.0, 1 - 2 * y / self.D)))

    def A(self, y):
        t = self._theta(y)
        return self.D**2 / 8 * (t - math.sin(t))

    def P(self, y):
        return self.D * self._theta(y) / 2

    def T(self, y):
        return self.D * math.sin(self._theta(y) / 2)

    @property
    def A_full(self):
        return math.pi * self.D**2 / 4


@dataclass
class Irregular(Section):
    """Natural / surveyed section from (station, elevation) points, left to right.

    Optional Manning subdivision: ``n_breaks`` = interior station breakpoints (e.g. bank stations)
    and ``n_values`` = n for each of the len(n_breaks)+1 subsections. Conveyance is summed by
    subsection (HEC-RAS default method; vertical subdivision walls are not wetted perimeter);
    the energy coefficient alpha = (sum K_i^3/A_i^2) / (K^3/A^2) (Chow eq. 2-?/HEC-RAS 2.4).
    The section is valid up to the LOWER of the two end-point elevations (no glass walls).
    """

    stations: list = field(default_factory=list)
    elevations: list = field(default_factory=list)
    n_breaks: list | None = None
    n_values: list | None = None

    def __post_init__(self):
        self.x = np.array([_m(s) for s in require(list(self.stations), "m", "stations")], float)
        self.z = np.array([_m(e) for e in require(list(self.elevations), "m", "elevations")], float)
        if len(self.x) < 3 or len(self.x) != len(self.z) or np.any(np.diff(self.x) < 0):
            raise ValueError("need >= 3 points with non-decreasing stations")
        self.zmin = float(self.z.min())
        self.y_max = float(min(self.z[0], self.z[-1]) - self.zmin)
        self.breaks = [_m(b) for b in require(list(self.n_breaks or []), "m", "n_breaks")]
        if self.n_values is not None and len(self.n_values) != len(self.breaks) + 1:
            raise ValueError("n_values must have len(n_breaks)+1 entries")

    def _sub(self, y, xlo=-math.inf, xhi=math.inf):
        """(A, P, T) of the wetted part between stations xlo and xhi."""
        wse = self.zmin + y
        A = P = T = 0.0
        for i in range(len(self.x) - 1):
            x1, x2, z1, z2 = self.x[i], self.x[i + 1], self.z[i], self.z[i + 1]
            if x2 == x1:  # vertical wall: belongs to the side the water is on
                wet_right = z2 < z1
                if (xlo <= x1 < xhi) if wet_right else (xlo < x1 <= xhi):
                    lo, hi = min(z1, z2), max(z1, z2)
                    P += max(0.0, min(hi, wse) - lo)
                continue
            # clip segment to [xlo, xhi]
            a, b = max(x1, xlo), min(x2, xhi)
            if b <= a:
                continue
            za = z1 + (z2 - z1) * (a - x1) / (x2 - x1)
            zb = z1 + (z2 - z1) * (b - x1) / (x2 - x1)
            da, db = wse - za, wse - zb
            if da <= 0 and db <= 0:
                continue
            if da >= 0 and db >= 0:
                w = b - a
                A += w * (da + db) / 2
                P += math.hypot(w, zb - za)
                T += w
            else:  # partially wet: cut at the waterline
                f = da / (da - db)
                xc = a + f * (b - a)
                if da > 0:
                    w = xc - a
                    A += w * da / 2
                    P += math.hypot(w, wse - za)
                else:
                    w = b - xc
                    A += w * db / 2
                    P += math.hypot(w, wse - zb)
                T += w
        return A, P, T

    def _check(self, y):
        if y < 0 or y > self.y_max + 1e-9:
            raise ValueError(f"depth {y:.4g} m above the lower section end point "
                             f"({self.y_max:.4g} m); extend the survey")

    def A(self, y):
        self._check(y)
        return self._sub(y)[0]

    def P(self, y):
        self._check(y)
        return self._sub(y)[1]

    def T(self, y):
        self._check(y)
        return self._sub(y)[2]

    def _subsections(self, y):
        edges = [-math.inf] + self.breaks + [math.inf]
        return [self._sub(y, edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    def conveyance(self, y, n):
        self._check(y)
        if self.n_values is None:
            return super().conveyance(y, n)
        K = 0.0
        for (a, p, _t), ni in zip(self._subsections(y), self.n_values):
            if a > 0 and p > 0:
                K += a * (a / p) ** (2 / 3) / float(ni)
        return K

    def alpha(self, y, n):
        if self.n_values is None:
            return 1.0
        subs = self._subsections(y)
        A_tot = sum(s[0] for s in subs)
        Ks, As = [], []
        for (a, p, _t), ni in zip(subs, self.n_values):
            if a > 0 and p > 0:
                Ks.append(a * (a / p) ** (2 / 3) / float(ni))
                As.append(a)
        K = sum(Ks)
        return sum(k**3 / a**2 for k, a in zip(Ks, As)) / (K**3 / A_tot**2)


# ---------------------------------------------------------------------------------------------
# Uniform flow (Manning)
# ---------------------------------------------------------------------------------------------

def _n(sec: Section, n):
    if n is None:
        if isinstance(sec, Irregular) and sec.n_values is not None:
            return 1.0  # unused; subdivided conveyance carries its own n
        raise ValueError("Manning n required")
    return float(n)


@strict(y="m")
def manning_Q(section: Section, y, S, n=None) -> dict:  # noqa: N802
    """Uniform-flow discharge at depth y: Q = (1/n) A R^(2/3) S^(1/2) (SI) = (1.486/n)... (US).
    Chow (1959) eq. 5-7. S is the friction (= bed, for uniform flow) slope, ft/ft."""
    ym, s = _m(y), float(S)
    if s <= 0:
        raise ValueError("slope must be positive for uniform flow")
    Qm = section.conveyance(ym, _n(section, n)) * math.sqrt(s)
    A = section.A(ym)
    return {"Q": _cfs(Qm), "V": _fps(Qm / A), "A": Q_(A, "m**2").to("ft**2"), "R": _ft(section.R(ym))}


@strict(Q="m**3/s")
def normal_depth(section: Section, Q, S, n=None) -> dict:
    """Normal depth y_n solving Q = K(y) sqrt(S) by bracketed root finding (brentq).

    For a circular conduit, Q(y) peaks at y/D ~ 0.938 (Q_max ~ 1.076 Q_full); if Q_full < Q <=
    Q_max two depths satisfy Manning: the LOWER one is returned and ``two_roots`` is set. If
    Q > Q_max the pipe cannot carry Q in open-channel flow: ValueError (analyse as pressure flow).
    Returns y_n, A, V, Froude, critical depth and regime (mild/steep)."""
    Qm, s = _flow(Q), float(S)
    nn = _n(section, n)
    if Qm <= 0 or s <= 0:
        raise ValueError("Q and S must be positive")
    f = lambda y: section.conveyance(y, nn) * math.sqrt(s) - Qm  # noqa: E731
    two_roots = False
    if isinstance(section, Circular):
        D = section.D
        from scipy.optimize import minimize_scalar
        res = minimize_scalar(lambda y: -section.conveyance(y, nn), bounds=(0.5 * D, D), method="bounded",
                              options={"xatol": 1e-10})
        y_peak, Qmax = res.x, -res.fun * math.sqrt(s)
        Qfull = section.conveyance(D, nn) * math.sqrt(s)
        if Qm > Qmax:
            raise ValueError(f"Q = {Qm:.4g} m3/s exceeds the open-channel maximum {Qmax:.4g} m3/s of the "
                             f"pipe (Q_full = {Qfull:.4g}); the pipe surcharges - use pressure-flow HGL")
        two_roots = Qm > Qfull
        yn = brentq(f, 1e-9 * D, y_peak, xtol=1e-12)
    else:
        hi = section.y_max if math.isfinite(section.y_max) else 1.0
        while not math.isfinite(section.y_max) and f(hi) < 0:
            hi *= 2
            if hi > 1e5:
                raise ValueError("normal depth not bracketed")
        if f(hi) < 0:
            raise ValueError("Q exceeds the section capacity at its maximum depth")
        yn = brentq(f, 1e-12, hi, xtol=1e-12)
    yc = critical_depth(section, Q, n=n)["y_c"].to("m").magnitude
    A, T = section.A(yn), section.T(yn)
    V = Qm / A
    Fr = V / math.sqrt(G * A / T) if T > 0 else math.inf
    return {"y_n": _ft(yn), "A": Q_(A, "m**2").to("ft**2"), "V": _fps(V), "Fr": Fr,
            "y_c": _ft(yc), "regime": "subcritical (mild)" if yn > yc else "supercritical (steep)",
            "two_roots": two_roots}


@strict(q_unit="m**2/s")
def wide_channel_normal_depth(q_unit, S, n) -> "Q_":
    """Closed form for a very wide rectangular channel (R ~ y): y_n = (q n / sqrt(S))^(3/5) (SI).
    q_unit is discharge per unit width. Independent check on normal_depth()."""
    qm = _m(q_unit, "m**2/s")
    return _ft((qm * float(n) / math.sqrt(float(S))) ** 0.6)


@strict(D="m")
def pipe_full_flow(D, S, n) -> dict:
    """Manning full-pipe capacity: Q_full = (1/n)(pi D^2/4)(D/4)^(2/3) S^(1/2) (SI);
    US: Q = 0.463/n D^(8/3) S^(1/2) with D in ft (HEC-22 eq. 7-?)."""
    Dm, s = _m(D), float(S)
    A = math.pi * Dm**2 / 4
    Qm = A * (Dm / 4) ** (2 / 3) * math.sqrt(s) / float(n)
    return {"Q_full": _cfs(Qm), "V_full": _fps(Qm / A), "A_full": Q_(A, "m**2").to("ft**2")}


@strict(Q="m**3/s", D="m")
def friction_slope_full(Q, D, n) -> float:
    """Pressure-flow friction slope in a full circular pipe: Sf = (Q n / (A R^(2/3)))^2 (SI),
    = (Q n / (1.486 A R^(2/3)))^2 (US). HEC-22 eq. 7-?."""
    Qm, Dm = _flow(Q), _m(D)
    A = math.pi * Dm**2 / 4
    return (Qm * float(n) / (A * (Dm / 4) ** (2 / 3))) ** 2


# ---------------------------------------------------------------------------------------------
# Critical flow, Froude, specific energy, momentum, hydraulic jump
# ---------------------------------------------------------------------------------------------

@strict(Q="m**3/s", y="m")
def froude(section: Section, Q, y) -> float:
    """Fr = V / sqrt(g D_h), D_h = A/T (Chow eq. 1-?)."""
    return _froude(section, _flow(Q), _m(y))


def _froude(section, Qm, ym):
    A, T = section.A(ym), section.T(ym)
    return Qm / A / math.sqrt(G * A / T)


@strict(Q="m**3/s")
def critical_depth(section: Section, Q, n=None) -> dict:
    """Critical depth from Q^2 alpha T / (g A^3) = 1 (Chow eq. 4-3); alpha from the section's
    conveyance subdivision (1 for simple sections). Also returns E_c and V_c."""
    Qm = _flow(Q)
    if Qm <= 0:
        raise ValueError("Q must be positive")
    nn = float(n) if n is not None else 0.013

    def f(y):
        T = section.T(y)
        a = section.alpha(y, nn) if not isinstance(section, Trapezoidal) else 1.0
        return a * Qm**2 * T / (G * section.A(y) ** 3) - 1.0

    if isinstance(section, Circular):
        hi = section.D * (1 - 1e-9)
    else:
        hi = section.y_max if math.isfinite(section.y_max) else 1.0
        while not math.isfinite(section.y_max) and f(hi) > 0:
            hi *= 2
    if f(hi) > 0:
        raise ValueError("critical depth above the section's maximum depth")
    yc = brentq(f, 1e-12, hi, xtol=1e-12)
    A = section.A(yc)
    return {"y_c": _ft(yc), "V_c": _fps(Qm / A), "E_c": _ft(yc + Qm**2 / (2 * G * A**2))}


@strict(q_unit="m**2/s")
def critical_depth_rectangular(q_unit) -> "Q_":
    """Closed form y_c = (q^2/g)^(1/3) for a rectangular channel (q per unit width)."""
    qm = _m(q_unit, "m**2/s")
    return _ft((qm**2 / G) ** (1 / 3))


@strict(Q="m**3/s", y="m")
def specific_energy(section: Section, Q, y) -> "Q_":
    """E = y + alpha V^2/2g (Chow eq. 3-?), alpha = 1 for simple sections."""
    ym, Qm = _m(y), _flow(Q)
    return _ft(ym + Qm**2 / (2 * G * section.A(ym) ** 2))


@strict(Q="m**3/s", E="m")
def alternate_depths(section: Section, Q, E) -> dict:
    """Subcritical and supercritical depths having specific energy E (ValueError if E < E_c)."""
    Qm, Em = _flow(Q), _m(E)
    yc = critical_depth(section, Q)["y_c"].to("m").magnitude
    f = lambda y: y + Qm**2 / (2 * G * section.A(y) ** 2) - Em  # noqa: E731
    if f(yc) > 1e-12:
        raise ValueError("E is below the critical specific energy for this Q")
    y_sup = brentq(f, 1e-9 * max(yc, 1e-6), yc, xtol=1e-12)
    hi = min(Em, section.y_max * (1 - 1e-12)) if math.isfinite(section.y_max) else Em
    y_sub = brentq(f, yc, hi, xtol=1e-12) if f(hi) > 0 else None
    return {"y_supercritical": _ft(y_sup), "y_subcritical": _ft(y_sub) if y_sub else None, "y_c": _ft(yc)}


@strict(Q="m**3/s", y="m")
def momentum_function(section: Section, Q, y) -> float:
    """Specific force M = Q^2/(g A) + A ybar (m^3), Chow eq. 3-?. Conserved across a jump."""
    return _momentum(section, _flow(Q), _m(y))


def _momentum(section, Qm, ym):
    return Qm**2 / (G * section.A(ym)) + section.A_ybar(ym)


@strict(Q="m**3/s", y1="m")
def hydraulic_jump(section: Section, Q, y1) -> dict:
    """Sequent depth by conservation of the momentum function M(y1) = M(y2) (any prismatic
    section, horizontal frictionless floor). Returns y2, Fr1, energy loss E1 - E2, jump length
    estimate L ~ 6.1 y2 (USBR EM-25 rectangular-basin average for Fr1 4.5-13; indicative only).
    Given a subcritical y1 the supercritical conjugate is returned instead."""
    y1m, Qm = _m(y1), _flow(Q)
    yc = critical_depth(section, Q)["y_c"].to("m").magnitude
    M1 = _momentum(section, Qm, y1m)
    f = lambda y: _momentum(section, Qm, y) - M1  # noqa: E731
    if abs(y1m - yc) < 1e-12:
        raise ValueError("y1 equals critical depth: no jump")
    if y1m < yc:
        hi = 2 * yc
        while f(hi) < 0:
            hi *= 2
            if math.isfinite(section.y_max) and hi > section.y_max:
                raise ValueError("sequent depth exceeds section depth")
        y2 = brentq(f, yc, hi, xtol=1e-12)
    else:
        y2 = brentq(f, 1e-9 * yc, yc, xtol=1e-12)
    E1 = y1m + Qm**2 / (2 * G * section.A(y1m) ** 2)
    E2 = y2 + Qm**2 / (2 * G * section.A(y2) ** 2)
    return {"y1": _ft(y1m), "y2": _ft(y2), "Fr1": _froude(section, Qm, y1m), "Fr2": _froude(section, Qm, y2),
            "E_loss": _ft(E1 - E2), "L_jump_approx": _ft(6.1 * max(y1m, y2))}


@strict(y1="m")
def jump_rectangular(y1, Fr1) -> dict:
    """Belanger closed form for a rectangular channel: y2/y1 = (sqrt(1 + 8 Fr1^2) - 1)/2;
    head loss dE = (y2 - y1)^3 / (4 y1 y2) (Chow eqs. 3-20, 15-?)."""
    y1m, F = _m(y1), float(Fr1)
    y2 = y1m * (math.sqrt(1 + 8 * F * F) - 1) / 2
    return {"y2": _ft(y2), "E_loss": _ft((y2 - y1m) ** 3 / (4 * y1m * y2))}


# ---------------------------------------------------------------------------------------------
# Gradually varied flow
# ---------------------------------------------------------------------------------------------

def _Sf(section, Qm, y, nn):
    return (Qm / section.conveyance(y, nn)) ** 2


def _E(section, Qm, y, nn=0.013):
    a = section.alpha(y, nn)
    return y + a * Qm**2 / (2 * G * section.A(y) ** 2)


@strict(Q="m**3/s", y_start="m", y_end="m")
def gvf_direct_step(section: Section, Q, S0, n, y_start, y_end, steps=200) -> dict:
    """Direct-step method (prismatic channel): dx = (E2 - E1) / (S0 - Sf_avg), Sf_avg the
    arithmetic mean of the end friction slopes (Chow sec. 10-2). Returns station offsets
    (positive = downstream of the start point) for depths stepped from y_start to y_end.
    y_end must lie between y_start and y_n (the profile approaches normal depth asymptotically)."""
    Qm, s0, nn = _flow(Q), float(S0), _n(section, n)
    ys = np.linspace(_m(y_start), _m(y_end), int(steps) + 1)
    x = [0.0]
    for y1, y2 in zip(ys[:-1], ys[1:]):
        sf = 0.5 * (_Sf(section, Qm, y1, nn) + _Sf(section, Qm, y2, nn))
        denom = s0 - sf
        if abs(denom) < 1e-15:
            raise ValueError("reached normal depth: S0 = Sf")
        x.append(x[-1] + (_E(section, Qm, y2, nn) - _E(section, Qm, y1, nn)) / denom)
    return {"x": Q_(np.array(x) / FT, "ft"), "y": Q_(ys / FT, "ft")}


@strict(Q="m**3/s", stations="m", bed_elevations="m", wse_control="m")
def gvf_standard_step(section, Q, n, stations, bed_elevations, wse_control, regime="subcritical") -> dict:
    """Standard-step water-surface profile (Chow sec. 10-3, HEC-RAS energy equation):
        WS2 + a2 V2^2/2g = WS1 + a1 V1^2/2g + L * (Sf1 + Sf2)/2
    solved for each section from the control. ``stations`` increase downstream; for a
    subcritical profile the control is the DOWNSTREAM water-surface elevation and the computation
    runs upstream; for supercritical the control is UPSTREAM. ``section`` may be one Section
    (prismatic) or a list (one per station). If no root exists in the required regime the depth
    defaults to critical (flagged), as HEC-RAS does."""
    Qm = _flow(Q)
    xs = [_m(s) for s in stations]
    zb = [_m(z) for z in bed_elevations]
    if any(b <= a for a, b in zip(xs[:-1], xs[1:])):
        raise ValueError("stations must increase downstream")
    secs = section if isinstance(section, (list, tuple)) else [section] * len(xs)
    nn = n if isinstance(n, (list, tuple)) else [n] * len(xs)
    N = len(xs)
    order = range(N - 1, -1, -1) if regime == "subcritical" else range(N)
    order = list(order)
    ws = [None] * N
    flags = [""] * N
    ws[order[0]] = _m(wse_control)
    for k in range(1, N):
        i_prev, i = order[k - 1], order[k]
        sp, si = secs[i_prev], secs[i]
        npv, ni = _n(sp, nn[i_prev]), _n(si, nn[i])
        yp = ws[i_prev] - zb[i_prev]
        Hp = ws[i_prev] + _E(sp, Qm, yp, npv) - yp
        Sfp = _Sf(sp, Qm, yp, npv)
        L = abs(xs[i] - xs[i_prev])
        yc = critical_depth(si, Q, n=ni)["y_c"].to("m").magnitude

        def resid(y):
            Hi = zb[i] + _E(si, Qm, y, ni)
            loss = L * 0.5 * (Sfp + _Sf(si, Qm, y, ni))
            # moving upstream: H_i = H_prev + loss ; downstream: H_i = H_prev - loss
            return Hi - (Hp + loss) if regime == "subcritical" else Hi - (Hp - loss)

        try:
            if regime == "subcritical":
                hi = si.y_max * (1 - 1e-9) if math.isfinite(si.y_max) else max(4 * yp, 4 * yc)
                y = brentq(resid, yc, hi, xtol=1e-12)
            else:
                y = brentq(resid, 1e-6 * yc, yc, xtol=1e-12)
        except ValueError:
            y, flags[i] = yc, "critical depth assumed (no energy solution in regime)"
        ws[i] = zb[i] + y
    depth = [w - z for w, z in zip(ws, zb)]
    vel = [Qm / secs[i].A(depth[i]) for i in range(N)]
    return {"x": Q_(np.array(xs) / FT, "ft"), "wse": Q_(np.array(ws) / FT, "ft"),
            "y": Q_(np.array(depth) / FT, "ft"), "V": Q_(np.array(vel), "m/s").to("ft/s"), "flags": flags}


@strict(Q="m**3/s", y0="m", x_span="m")
def gvf_ode(section: Section, Q, S0, n, y0, x_span) -> dict:
    """Independent check: integrate dy/dx = (S0 - Sf) / (1 - Fr^2) (Chow eq. 9-13) with RK45
    (rtol 1e-10). x_span = (x0, x1) in length units; integrate upstream with x1 < x0."""
    Qm, s0, nn = _flow(Q), float(S0), _n(section, n)

    def rhs(_x, yv):
        y = yv[0]
        A, T = section.A(y), section.T(y)
        Fr2 = Qm**2 * T / (G * A**3)
        return [(s0 - _Sf(section, Qm, y, nn)) / (1 - Fr2)]

    x0, x1 = _m(x_span[0]), _m(x_span[1])
    sol = solve_ivp(rhs, (x0, x1), [_m(y0)], rtol=1e-10, atol=1e-12, dense_output=True)
    if not sol.success:
        raise ValueError(sol.message)
    return {"x": Q_(sol.t / FT, "ft"), "y": Q_(sol.y[0] / FT, "ft"),
            "y_at": lambda x: _ft(float(sol.sol(_m(require(x, "m", "x", allow_none=False)))[0]))}


# ---------------------------------------------------------------------------------------------
# Storm-drain HGL / EGL with junction losses
# ---------------------------------------------------------------------------------------------

def _pipe_free_surface(sec: "Circular", Qm, S0, nn, y_dn, L):
    """Free-surface profile in a circular pipe from the downstream depth y_dn, integrated
    UPSTREAM over length L (Chow eq. 9-13). Returns (y_up, regime, x_surcharge) where
    x_surcharge is the distance from the OUTLET at which the depth reaches the crown (None if it
    never does). Steep pipes: an S1 profile that falls to critical depth marks a hydraulic jump;
    upstream of it the flow is supercritical at normal depth."""
    D = sec.D
    nd = normal_depth(sec, Q_(Qm, "m**3/s"), S0, nn)
    yn, yc = nd["y_n"].to("m").magnitude, nd["y_c"].to("m").magnitude
    steep = yn <= yc
    if y_dn <= yc * (1 + 1e-6):
        if steep:
            return yn, "part-full, supercritical (steep), normal depth", None
        y0 = yc * 1.001  # free outfall: critical depth at the outlet, M2 drawdown upstream
        regime = "part-full, M2 drawdown from critical depth at outlet"
    else:
        y0 = min(y_dn, D * 0.999)
        regime = ("part-full, S1 backwater (steep pipe drowned)" if steep else
                  ("part-full, M1 backwater" if y0 > yn else "part-full, M2 drawdown"))
    if not steep and abs(y0 - yn) < 1e-9 * D:
        return yn, "part-full, normal depth", None

    def rhs(_x, yv):
        y = min(max(yv[0], 1e-9), D)
        A, T = sec.A(y), sec.T(y)
        Fr2 = Qm**2 * T / (G * A**3)
        return [(S0 - _Sf(sec, Qm, y, nn)) / (1 - Fr2)]

    def hit_crown(_x, yv):
        return yv[0] - D * 0.9999
    hit_crown.terminal, hit_crown.direction = True, 1

    def hit_crit(_x, yv):
        return yv[0] - yc * 1.0005
    hit_crit.terminal, hit_crit.direction = True, -1

    sol = solve_ivp(rhs, (L, 0.0), [y0], rtol=1e-9, atol=1e-12, events=[hit_crown, hit_crit],
                    max_step=L / 20)
    if sol.t_events[0].size:
        return D, regime + " -> surcharged upstream", L - float(sol.t_events[0][0])
    if sol.t_events[1].size:
        return yn, regime + " -> hydraulic jump in pipe, supercritical upstream", None
    return float(sol.y[0][-1]), regime, None


@strict(tailwater="m")
def storm_drain_hgl(reaches: list[dict], tailwater, K_exit=1.0, exit_loss_on="EGL") -> dict:
    """Backwater HGL/EGL through a storm-drain run of circular pipes, walking upstream from the
    outfall (FHWA HEC-22 ch. 7 energy-grade-line method; gradually-varied flow in part-full reaches).

    ``reaches``: list in FLOW order (most upstream first). Each dict:
        name, D, L, n, Q, inv_up, inv_dn  (pipe inverts at the upstream / downstream ends),
        K_j  : loss coefficient at the UPSTREAM structure of this reach, applied to this
               (outgoing) pipe's velocity head: h_j = K_j V^2/2g (HEC-22 / most county manuals),
        rim  : rim / grate elevation of the upstream structure (optional, for freeboard),
        struct : name of the upstream structure (optional).
    ``tailwater``: water-surface elevation at the outfall.
    Outfall: EGL = TW + K_exit V^2/2g and HGL_pipe = EGL - V^2/2g (not below TW) when
    exit_loss_on="EGL" (HEC-22); exit_loss_on="HGL" adds K_exit V^2/2g directly to the HGL
    (conservative practice in some manuals). For each reach:
      * outlet submerged (downstream HGL >= crown) or S0 <= 0: pressure flow with
        Sf_full = (Q n/(A R^(2/3)))^2 until the rising HGL meets the falling crown, i.e. over
        x_p = (HGL_dn - crown_dn)/(S0 - Sf_full); beyond that the reach is free-surface;
      * free-surface: GVF from the downstream depth (critical depth at a free outfall);
        a profile reaching the crown turns into pressure flow for the rest of the reach;
        a steep pipe whose S1 profile falls to y_c has a jump: upstream depth = y_n.
      * Q > Q_full of the pipe: pressure flow the whole length.
      The upstream structure HGL = pipe HGL_up + K_j V^2/2g (V = pipe velocity at its upstream
      end), which becomes the tailwater of the next reach upstream. Freeboard = rim - HGL.
    Returns per-reach rows and the minimum freeboard.
    """
    tw = _m(tailwater)
    dims = {"D": "m", "L": "m", "Q": "m**3/s", "inv_up": "m", "inv_dn": "m", "rim": "m"}
    reaches = [{k: require(v, dims[k], f"reaches[{i}].{k}") if k in dims else v for k, v in r.items()}
               for i, r in enumerate(reaches)]
    rows = []
    hgl_dn_struct = tw
    for idx, r in enumerate(reversed(reaches)):
        D, L, nn, Qm = _m(r["D"]), _m(r["L"]), float(r["n"]), _flow(r["Q"])
        iu, idn = _m(r["inv_up"]), _m(r["inv_dn"])
        S0 = (iu - idn) / L
        sec = Circular(Q_(D, "m"))
        Af = sec.A_full
        Vf = Qm / Af
        hv_f = Vf**2 / (2 * G)
        Qfull = Af * (D / 4) ** (2 / 3) * math.sqrt(S0) / nn if S0 > 0 else 0.0
        if idx == 0:
            if exit_loss_on == "EGL":
                hgl_dn = max(tw + K_exit * hv_f - hv_f, tw)
            else:
                hgl_dn = tw + K_exit * hv_f
        else:
            hgl_dn = hgl_dn_struct
        Sf_full = (Qm * nn / (Af * (D / 4) ** (2 / 3))) ** 2
        crown_dn = idn + D
        x_surch = None
        if S0 <= 0 or Qm > Qfull:
            regime = "pressure (full length)" if S0 > 0 else "pressure (adverse/flat pipe)"
            hgl_up, y_up = hgl_dn + Sf_full * L, D
        elif hgl_dn >= crown_dn:
            if S0 <= Sf_full:
                regime, hgl_up, y_up = "pressure (full length)", hgl_dn + Sf_full * L, D
            else:
                xp = (hgl_dn - crown_dn) / (S0 - Sf_full)
                if xp >= L:
                    regime, hgl_up, y_up = "pressure (full length)", hgl_dn + Sf_full * L, D
                else:
                    y_up, reg2, _ = _pipe_free_surface(sec, Qm, S0, nn, D * 0.999, L - xp)
                    regime = f"pressure over {xp / FT:.2f} ft from outlet, then {reg2}"
                    hgl_up = iu + y_up
        else:
            y_up, regime, x_surch = _pipe_free_surface(sec, Qm, S0, nn, hgl_dn - idn, L)
            if x_surch is not None:
                hgl_up = idn + S0 * x_surch + D + Sf_full * (L - x_surch)
            else:
                hgl_up = iu + y_up
        V = Vf if y_up >= D * 0.999 else Qm / sec.A(y_up)
        hv = V**2 / (2 * G)
        Kj = float(r.get("K_j", 0.0))
        h_j = Kj * hv
        hgl_struct = hgl_up + h_j
        rim = _m(r["rim"]) if r.get("rim") is not None else None
        rows.append({"reach": r.get("name", f"R{len(reaches) - idx}"), "struct_up": r.get("struct"),
                     "regime": regime, "S0": S0, "Q_full": _cfs(Qfull), "Q_over_Q_full": Qm / Qfull if Qfull else math.inf,
                     "V_full": _fps(Vf), "V_up": _fps(V), "Sf_full": Sf_full,
                     "HGL_pipe_dn": _ft(hgl_dn), "HGL_pipe_up": _ft(hgl_up), "y_up": _ft(min(y_up, D)),
                     "h_junction": _ft(h_j), "HGL_structure": _ft(hgl_struct),
                     "EGL_structure": _ft(hgl_struct + hv),
                     "freeboard": _ft(rim - hgl_struct) if rim is not None else None})
        hgl_dn_struct = hgl_struct
    rows.reverse()
    fbs = [(r["freeboard"], r["struct_up"] or r["reach"]) for r in rows if r["freeboard"] is not None]
    out = {"rows": rows}
    if fbs:
        fb, where = min(fbs, key=lambda t: t[0].magnitude)
        out.update(min_freeboard=fb, min_freeboard_at=where)
    return out
