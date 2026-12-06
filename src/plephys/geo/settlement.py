"""Foundation settlement: vertical stress distribution, elastic / Schmertmann / layered-elastic
immediate settlement, 1-D primary consolidation (NC, OC, and crossing the preconsolidation stress),
Terzaghi time rate, laboratory parameter reduction (Casagrande sigma'_p, Cc/Cr, Taylor and
Casagrande c_v) and back-fitting of field settlement records (Asaoka, hyperbolic, Terzaghi curve).

Units: dimensional inputs (lengths, stresses, forces, moduli, times, c_v) must be pint quantities
or strings with units; bare numbers raise UnitsError (a bare 0 is accepted). Plain floats: Cc,
Cr, e0, nu, U, Tv, influence factors, void ratios and dial readings (only their shape is used).
Profile CALLABLES (Es_layers, dsigma_fn) follow their documented float/quantity conventions.

Sign convention: settlement and compressive stress are positive. Depth z is measured downward from
the loaded (bearing) surface unless stated otherwise.

References
- Das, Principles of Foundation Engineering (PFE), 7th ed., Ch. 5 (stress, settlement);
  Das, Principles of Geotechnical Engineering (PGE), Ch. 10-11.
- Newmark (1935) rectangle-corner influence factor; Westergaard (1938).
- Schmertmann, Hartman & Brown (1978), ASCE JGED 104(GT8) strain-influence method.
- Asaoka (1978), Soils & Foundations 18(4); Tan (1971) hyperbolic method.
- FHWA GEC 13 (FHWA-NHI-16-027) Eq. 5-14/5-15 (layered elastic / consolidation of the lower zone).
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from ..units import Q_, q, require, strict
from ._common import ft, psf, uw

# --------------------------------------------------------------------------------------------
# legacy API (used by tests/test_domains.py) -- signatures unchanged
# --------------------------------------------------------------------------------------------


@strict(H="ft", sigma0="psf", dsigma="psf", sigma_p="psf")
def consolidation(H, Cc, Cr, e0, sigma0, dsigma, sigma_p=None):
    """Primary consolidation settlement of a clay layer of thickness H (Das PGE Ch. 11,
    Eqs. 11.29-11.31). sigma0 = initial effective stress at mid-layer, dsigma = stress increase at
    mid-layer, sigma_p = preconsolidation stress (None -> NC).

    S = H/(1+e0) * [Cr log(sp/s0) + Cc log(s1/sp)] (crossing case); NC: Cc log(s1/s0);
    OC staying below sp: Cr log(s1/s0)."""
    H, s0, ds = q(H), q(sigma0), q(dsigma)
    sp = s0 if sigma_p is None else q(sigma_p).to(s0.units)
    if sp < s0 * (1 - 1e-9):
        raise ValueError("sigma_p < sigma0: underconsolidated layer (excess pore pressure); "
                         "this formula does not apply")
    s1 = s0 + ds
    k = H / (1 + float(e0))
    lg = lambda a, b: math.log10(float((a / b).to("dimensionless").magnitude))
    if s1 <= sp:
        case, S = "OC (stays below sigma_p)", k * float(Cr) * lg(s1, s0)
    elif s0 >= sp:
        case, S = "NC", k * float(Cc) * lg(s1, s0)
    else:
        case, S = "OC crossing sigma_p", k * (float(Cr) * lg(sp, s0) + float(Cc) * lg(s1, sp))
    return {"S": S.to("inch"), "case": case, "sigma_final": s1,
            "OCR": float((sp / s0).to("").magnitude)}


@strict(P="lbf", B="ft", L="ft", z="ft")
def stress_2to1(P, B, L, z):
    """Average vertical stress increase at depth z below a B x L footing carrying P (2:1 method)."""
    return (q(P) / ((q(B) + q(z)) * (q(L) + q(z)))).to("psf")


def time_factor(U):
    """Terzaghi Tv for average degree of consolidation U (fraction 0-1), Das PGE Eq. 11.46/11.47
    approximations (error < 0.5 % vs the exact series; see tv_from_u for the exact inverse)."""
    Up = 100 * float(U)
    if not 0 <= Up < 100:
        raise ValueError("U must be in [0, 1)")
    return math.pi / 4 * (Up / 100) ** 2 if Up <= 60 else 1.781 - 0.933 * math.log10(100 - Up)


@strict(cv="ft**2/day", H_dr="ft")
def consolidation_time(U, cv, H_dr):
    return (time_factor(U) * q(H_dr) ** 2 / q(cv)).to("day")


@strict(q_net="psf", B="ft", E="psf")
def elastic_settlement(q_net, B, E, nu, I=1.0):
    """Immediate settlement Se = q B (1 - nu^2) I / E (I = influence/shape factor)."""
    return (q(q_net) * q(B) * (1 - float(nu) ** 2) * float(I) / q(E)).to("inch")


# --------------------------------------------------------------------------------------------
# vertical stress beneath loaded areas
# --------------------------------------------------------------------------------------------


@strict(B="ft", L="ft", z="ft")
def newmark_corner_factor(B, L, z) -> float:
    """Boussinesq influence factor I at depth z under the CORNER of a uniformly loaded flexible
    B x L rectangle (Newmark 1935; Das PFE Eq. 5.19). dsigma = q * I.

    I = 1/(4 pi) [ 2mn sqrt(V)/(V + m^2 n^2) * (V+1)/V + atan2(2mn sqrt(V), V - m^2 n^2) ],
    m = B/z, n = L/z, V = m^2 + n^2 + 1. atan2 handles the pi branch Das notes for V < m^2 n^2."""
    b, l, zz = ft(B), ft(L), ft(z)
    if zz <= 0:
        return 0.25
    m, n = b / zz, l / zz
    V = m * m + n * n + 1
    a = 2 * m * n * math.sqrt(V)
    return (a / (V + m * m * n * n) * (V + 1) / V + math.atan2(a, V - m * m * n * n)) / (4 * math.pi)


@strict(B="ft", L="ft", z="ft")
def westergaard_corner_factor(B, L, z, nu=0.0) -> float:
    """Westergaard (1938) influence factor under the corner of a B x L rectangle (Das PFE Eq. 5.24
    for nu = 0): I = 1/(2 pi) * acot( sqrt(eta^2 (1/m^2 + 1/n^2) + eta^4/(m^2 n^2)) ),
    eta^2 = (1 - 2 nu)/(2 - 2 nu). Westergaard models a soil reinforced by rigid horizontal sheets
    (layered / aggregate-pier reinforced ground, GEC 13 Sec. 4.2.3.2)."""
    b, l, zz = ft(B), ft(L), ft(z)
    if not 0 <= nu < 0.5:
        raise ValueError("0 <= nu < 0.5")
    if zz <= 0:
        return 0.25
    m, n = b / zz, l / zz
    e2 = (1 - 2 * nu) / (2 - 2 * nu)
    x = math.sqrt(e2 * (1 / m**2 + 1 / n**2) + e2 * e2 / (m * m * n * n))
    return (math.pi / 2 - math.atan(x)) / (2 * math.pi)


@strict(Qload="lbf", r="ft", z="ft")
def boussinesq_point(Qload, r, z):
    """Vertical stress under a point load: dsigma = 3 Q z^3 / (2 pi R^5), R = sqrt(r^2+z^2)."""
    Qv, rr, zz = float(q(Qload).to("lbf").magnitude), ft(r), ft(z)
    R = math.hypot(rr, zz)
    return Q_(3 * Qv * zz**3 / (2 * math.pi * R**5), "psf")


@strict(Qload="lbf", r="ft", z="ft")
def westergaard_point(Qload, r, z, nu=0.0):
    """Westergaard point-load solution: dsigma = Q eta / (2 pi z^2) * [eta^2 + (r/z)^2]^(-3/2)."""
    Qv, rr, zz = float(q(Qload).to("lbf").magnitude), ft(r), ft(z)
    e2 = (1 - 2 * nu) / (2 - 2 * nu)
    return Q_(Qv * math.sqrt(e2) / (2 * math.pi * zz**2) * (e2 + (rr / zz) ** 2) ** -1.5, "psf")


def _rect_point_factor(fn, B, L, z, x, y):
    """Superpose corner solutions for a point at (x, y) relative to the rectangle centre (x along B,
    y along L). Works for points inside or outside the loaded area (signed sub-rectangles)."""
    b, l = ft(B), ft(L)
    xs = (x + b / 2, x - b / 2)  # distances to the two edges (signed)
    ys = (y + l / 2, y - l / 2)
    tot = 0.0
    for i, dx in enumerate(xs):
        for j, dy in enumerate(ys):
            sgn = (1 if i == 0 else -1) * (1 if j == 0 else -1)
            sx, sy = math.copysign(1, dx) if dx else 0, math.copysign(1, dy) if dy else 0
            if sx == 0 or sy == 0:
                continue
            tot += sgn * sx * sy * fn(Q_(abs(dx), "ft"), Q_(abs(dy), "ft"), z)
    return tot


@strict(q0="psf", B="ft", L="ft", z="ft", x="ft", y="ft")
def stress_rectangle(q0, B, L, z, x=0.0, y=0.0, method="boussinesq", nu=0.0):
    """Vertical stress increase at depth z below point (x, y) [lengths, from the centre of a
    flexible B x L rectangle carrying uniform q0]. method: 'boussinesq' (Newmark corner
    superposition), 'westergaard', or '2:1' (average over the spread area; centre only)."""
    qq = psf(q0)
    if method == "2:1":
        b, l, zz = ft(B), ft(L), ft(z)
        return Q_(qq * b * l / ((b + zz) * (l + zz)), "psf")
    x, y = ft(x), ft(y)
    if method == "boussinesq":
        I = _rect_point_factor(newmark_corner_factor, B, L, z, x, y)
    elif method == "westergaard":
        I = _rect_point_factor(lambda b, l, zz: westergaard_corner_factor(b, l, zz, nu), B, L, z, x, y)
    else:
        raise ValueError("method: boussinesq | westergaard | 2:1")
    return Q_(qq * I, "psf")


@strict(q0="psf", B="ft", L="ft", z="ft", x="ft", y="ft")
def stress_rectangle_numeric(q0, B, L, z, x=0.0, y=0.0):
    """Independent check: integrate the Boussinesq point solution over the rectangle (scipy)."""
    from scipy.integrate import dblquad

    qq, b, l, zz = psf(q0), ft(B), ft(L), ft(z)
    x, y = ft(x), ft(y)
    f = lambda yy, xx: 3 * zz**3 / (2 * math.pi * ((x - xx) ** 2 + (y - yy) ** 2 + zz**2) ** 2.5)
    val, _ = dblquad(f, -b / 2, b / 2, lambda _: -l / 2, lambda _: l / 2, epsabs=1e-10, epsrel=1e-9)
    return Q_(qq * val, "psf")


@strict(q0="psf", radius="ft", z="ft")
def stress_circle_center(q0, radius, z):
    """Below the centre of a uniformly loaded flexible circle: q [1 - (1 + (a/z)^2)^(-3/2)]."""
    a, zz = ft(radius), ft(z)
    return Q_(psf(q0) * (1 - (1 + (a / zz) ** 2) ** -1.5), "psf")


@strict(q0="psf", B="ft", z="ft", x="ft")
def stress_strip(q0, B, z, x=0.0):
    """Infinite strip of width B, uniform q (Boussinesq/Michell; Das PFE Eq. 5.13 form):
    dsigma = q/pi [ (ta - tb) + (sin 2ta - sin 2tb)/2 ], ta = atan((x + B/2)/z),
    tb = atan((x - B/2)/z); x from the strip centreline."""
    b, zz = ft(B), ft(z)
    xx = ft(x)
    ta, tb = math.atan2(xx + b / 2, zz), math.atan2(xx - b / 2, zz)
    return Q_(psf(q0) / math.pi * ((ta - tb) + (math.sin(2 * ta) - math.sin(2 * tb)) / 2), "psf")


# --------------------------------------------------------------------------------------------
# immediate / elastic settlement
# --------------------------------------------------------------------------------------------


def _profile_value(profile, z):
    """profile = callable(z_ft)->value, a number, or a list of (z_top_ft, z_bot_ft, value)."""
    if callable(profile):
        return profile(z)
    if isinstance(profile, (int, float)):
        return float(profile)
    for top, bot, v in profile:
        if top - 1e-9 <= z < bot + 1e-9:
            return v
    raise ValueError(f"depth {z:.2f} ft outside the supplied profile")


def _layers_ft(layers, unit, name="Es_layers"):
    """Normalise [(top, bottom, value)] (all with units) or a single value quantity into ft and
    `unit` magnitudes. A callable is a float kernel (z_ft -> value in `unit`) and passes as is."""
    if callable(layers):
        return layers
    if not isinstance(layers, (list, tuple)):
        return float(require(layers, unit, name, allow_none=False).to(unit).magnitude)
    out = []
    for i, (top, bot, v) in enumerate(layers):
        top, bot = (require(x, "ft", f"{name}[{i}] depth", allow_none=False) for x in (top, bot))
        out.append((ft(top), ft(bot), float(require(v, unit, f"{name}[{i}] value",
                                                    allow_none=False).to(unit).magnitude)))
    return out


@strict(q_net="psf", B="ft", L="ft", depth="ft", min_depth="ft", dz="ft", x="ft", y="ft")
def layered_elastic_settlement(q_net, B, L, Es_layers, depth=None, min_depth=None, dz="0.25 ft",
                               stress="2:1", x=0.0, y=0.0, nu=0.0):
    """Layered elastic compression s = sum(dsigma_i * H_i / Es_i) (GEC 13 Eq. 5-14 applied layer by
    layer), with dsigma at each sublayer mid-height from the chosen stress distribution
    ('2:1' average, 'boussinesq' or 'westergaard' at point (x, y) from the footing centre).

    Es_layers: list of (z_top, z_bot, Es) quantities with depths below the bearing surface, a
    single Es quantity, or a float callable z_ft -> Es_psf. depth: integration depth (default
    4B), raised to min_depth if given.
    Returns total settlement plus the per-layer table so the integration can be cited.
    """
    qq, b, l = psf(q_net), ft(B), ft(L)
    if b <= 0 or l <= 0:
        raise ValueError("B, L > 0")
    if b > l:
        b, l = l, b
    zmax = 4 * b if depth is None else ft(depth)
    if min_depth is not None:
        zmax = max(zmax, ft(min_depth))
    h = ft(dz)
    n = max(1, int(round(zmax / h)))
    h = zmax / n
    prof = _layers_ft(Es_layers, "psf")
    s = 0.0
    rows = []
    for i in range(n):
        zm = (i + 0.5) * h
        if stress == "2:1":
            ds = qq * b * l / ((b + zm) * (l + zm))
        else:
            ds = psf(stress_rectangle(Q_(qq, "psf"), Q_(b, "ft"), Q_(l, "ft"), Q_(zm, "ft"), x, y,
                                      method=stress, nu=nu))
        E = _profile_value(prof, zm)
        ds_i = ds * h / E
        s += ds_i
        rows.append((zm, ds, E, ds_i * 12))
    return {"S": Q_(s, "ft").to("inch"), "depth": Q_(zmax, "ft"), "n_layers": n,
            "dz": Q_(h, "ft"), "stress_method": stress,
            "layers": rows}  # (z_mid_ft, dsigma_psf, Es_psf, ds_in)


def schmertmann_iz(z_over_B, L_over_B=1.0, Izp=0.5, version="1978"):
    """Strain influence factor Iz (Schmertmann et al. 1978; rectangular interpolation of Salgado
    2008 / Das PFE Eq. 5.70): for 1 <= L/B <= 10,
      Iz(0) = 0.1 + 0.0111 (L/B - 1) <= 0.2,  zp/B = 0.5 + 0.0555 (L/B - 1) <= 1,
      z_max/B = 2 + 0.222 (L/B - 1) <= 4.
    version '1970': Iz = 0 at the base, 0.6 at B/2, 0 at 2B (Schmertmann 1970)."""
    r = min(max(float(L_over_B), 1.0), 10.0)
    if version == "1970":
        I0, zp, zm, Ip = 0.0, 0.5, 2.0, 0.6
    else:
        I0 = min(0.1 + 0.0111 * (r - 1), 0.2)
        zp = min(0.5 + 0.0555 * (r - 1), 1.0)
        zm = min(2 + 0.222 * (r - 1), 4.0)
        Ip = float(Izp)
    z = float(z_over_B)
    if z < 0 or z >= zm:
        return 0.0
    if z <= zp:
        return I0 + (Ip - I0) * z / zp
    return Ip * (zm - z) / (zm - zp)


@strict(q_net="psf", B="ft", L="ft", sigma_v0_base="psf", sigma_v_at_peak="psf", t="day")
def schmertmann(q_net, B, L, Es_layers, sigma_v0_base, sigma_v_at_peak=None, t="0.1 yr",
                version="1978", dz=None, creep=True):
    """Schmertmann strain-influence settlement (1978; Das PFE Sec. 5.11, Eq. 5.69):
        S = C1 C2 dq sum(Iz/Es dz),  C1 = 1 - 0.5 (sigma'_0 / dq) >= 0.5,
        C2 = 1 + 0.2 log10(t / 0.1 yr) (creep; set creep=False for C2 = 1).
    Izp = 0.5 + 0.1 sqrt(dq / sigma'_vp), sigma'_vp = effective overburden at the depth of peak Iz
    (pass sigma_v_at_peak; if omitted, Izp = 0.5 is used and flagged).
    sigma_v0_base = effective overburden at the footing base (q0 in C1).
    """
    dq, b, l = psf(q_net), ft(B), ft(L)
    if b > l:
        b, l = l, b
    s0 = psf(sigma_v0_base)
    C1 = max(1 - 0.5 * s0 / dq, 0.5)
    tyr = float(q(t).to("year").magnitude)
    if creep and tyr < 0.1:
        raise ValueError("t must be >= 0.1 yr for the creep factor")
    C2 = 1 + 0.2 * math.log10(tyr / 0.1) if creep else 1.0
    r = l / b
    if version == "1970":
        Izp, note = 0.6, "1970 profile"
    elif sigma_v_at_peak is None:
        Izp, note = 0.5, "Izp=0.5 (sigma'_vp not given)"
    else:
        Izp, note = 0.5 + 0.1 * math.sqrt(dq / psf(sigma_v_at_peak)), "Izp from sigma'_vp"
    zmax = (2.0 if version == "1970" else min(2 + 0.222 * (min(max(r, 1), 10) - 1), 4.0)) * b
    h = b / 200 if dz is None else ft(dz)
    n = max(10, int(math.ceil(zmax / h)))
    h = zmax / n
    prof = _layers_ft(Es_layers, "psf")
    acc = 0.0
    for i in range(n):
        zm = (i + 0.5) * h
        acc += schmertmann_iz(zm / b, r, Izp, version) / _profile_value(prof, zm) * h
    S = C1 * C2 * dq * acc
    return {"S": Q_(S, "ft").to("inch"), "C1": C1, "C2": C2, "Izp": Izp, "sum_Iz_dz_over_E": acc,
            "z_influence": Q_(zmax, "ft"), "note": note}


# --------------------------------------------------------------------------------------------
# consolidation: multi-sublayer, time rate
# --------------------------------------------------------------------------------------------


def consolidation_sublayers(sublayers, dsigma_fn):
    """Sum primary consolidation over sublayers.

    sublayers: list of dicts {H, z_mid, Cc, Cr, e0, sigma0, sigma_p (optional)} where z_mid is the
    depth used by dsigma_fn (a callable z_quantity -> stress quantity) for the stress increase.
    Returns total S and per-sublayer results."""
    tot = Q_(0, "inch")
    rows = []
    for sl in sublayers:
        ds = dsigma_fn(q(sl["z_mid"]))
        r = consolidation(sl["H"], sl["Cc"], sl["Cr"], sl["e0"], sl["sigma0"], ds, sl.get("sigma_p"))
        tot = tot + r["S"]
        rows.append({**r, "dsigma": q(ds).to("psf"), "z_mid": q(sl["z_mid"])})
    return {"S": tot.to("inch"), "sublayers": rows}


def u_from_tv(Tv: float, terms: int = 200) -> float:
    """Exact average degree of consolidation (Terzaghi series, Das PGE Eq. 11.43):
    U = 1 - sum 2/M^2 exp(-M^2 Tv), M = pi (2m + 1)/2."""
    Tv = float(Tv)
    if Tv <= 0:
        return 0.0
    if Tv < 1e-6:
        return math.sqrt(4 * Tv / math.pi)
    s = 0.0
    for m in range(terms):
        M = math.pi * (2 * m + 1) / 2
        s += 2 / M**2 * math.exp(-M * M * Tv)
    return 1 - s


def tv_from_u(U: float) -> float:
    """Exact inverse of u_from_tv (root solve)."""
    from scipy.optimize import brentq

    U = float(U)
    if not 0 <= U < 1:
        raise ValueError("U in [0, 1)")
    if U == 0:
        return 0.0
    return brentq(lambda t: u_from_tv(t) - U, 1e-12, 50)


@strict(t="day", cv="ft**2/day", H_dr="ft")
def degree_of_consolidation(t, cv, H_dr) -> float:
    """U(t) for instantaneous loading; H_dr = drainage path (half thickness if double drained)."""
    Tv = float((q(cv) * q(t) / q(H_dr) ** 2).to("").magnitude)
    return u_from_tv(Tv)


@strict(t="day", cv="ft**2/day", H_dr="ft", t_c="day")
def u_ramp(t, cv, H_dr, t_c) -> float:
    """Average U for a load applied linearly from 0 to t_c (Olson 1977 exact solution):
    t <= t_c: U = (Tv/Tc) [1 - (2/Tv) sum (1 - exp(-M^2 Tv))/M^4] ;
    t >  t_c: U = 1 - (2/Tc) sum (exp(M^2 Tc) - 1) exp(-M^2 Tv)/M^4."""
    Tv = float((q(cv) * q(t) / q(H_dr) ** 2).to("").magnitude)
    Tc = float((q(cv) * q(t_c) / q(H_dr) ** 2).to("").magnitude)
    if Tc <= 0:
        return u_from_tv(Tv)
    s = 0.0
    if Tv <= Tc:
        if Tv <= 0:
            return 0.0
        for m in range(200):
            M = math.pi * (2 * m + 1) / 2
            s += (1 - math.exp(-M * M * Tv)) / M**4
        return Tv / Tc * (1 - 2 / Tv * s)
    for m in range(200):
        M = math.pi * (2 * m + 1) / 2
        s += (math.expm1(M * M * Tc)) * math.exp(-M * M * Tv) / M**4 if M * M * Tc < 700 else 0.0
    return 1 - 2 / Tc * s


# --------------------------------------------------------------------------------------------
# laboratory parameter reduction (ASTM D2435)
# --------------------------------------------------------------------------------------------


@strict(sigmas="psf")
def compression_index(sigmas, es):
    """Least-squares slope -de/dlog10(sigma') through the given points (virgin branch -> Cc;
    rebound branch -> Cr / Cs). Returns (index, intercept e at sigma'=1 unit)."""
    x = np.log10([float(q(s).to("psf").magnitude) for s in sigmas])
    y = np.asarray(es, float)
    A = np.vstack([x, np.ones_like(x)]).T
    k, c = np.linalg.lstsq(A, y, rcond=None)[0]
    return -float(k), float(c)


@strict(sigmas="psf")
def casagrande_sigma_p(sigmas, es, n_virgin=3, n_fine=2000):
    """Preconsolidation stress by Casagrande's construction (ASTM D2435 App.; Das PGE 11.6) on the
    LOADING branch: fit a monotone cubic (PCHIP) to e vs log10 sigma', locate the point of maximum
    curvature (before the virgin line), bisect the angle between the horizontal and the tangent
    there, intersect the bisector with the virgin line fitted to the last n_virgin points.
    Also returns the bilinear (recompression line / virgin line intersection) estimate as an
    independent second method. Inputs: loading-branch stresses (quantities) and void ratios."""
    from scipy.interpolate import PchipInterpolator

    s = np.array([float(q(v).to("psf").magnitude) for v in sigmas])
    e = np.asarray(es, float)
    order = np.argsort(s)
    s, e = s[order], e[order]
    x = np.log10(s)
    Cc, c0 = compression_index([Q_(v, "psf") for v in s[-n_virgin:]], e[-n_virgin:])
    f = PchipInterpolator(x, e)
    d1, d2 = f.derivative(1), f.derivative(2)
    xv0 = x[-n_virgin]  # curvature search stops at the start of the virgin line
    xs = np.linspace(x[0], xv0, n_fine)
    kappa = np.abs(d2(xs)) / (1 + d1(xs) ** 2) ** 1.5
    i = int(np.argmax(kappa))
    xm, em, slope = xs[i], float(f(xs[i])), float(d1(xs[i]))
    ang = math.atan(slope) / 2  # bisector of horizontal (0) and tangent (atan(slope), negative)
    sb = math.tan(ang)
    # bisector: e = em + sb (x - xm); virgin: e = c0 - Cc x
    xp = (c0 - em + sb * xm) / (sb + Cc)
    # bilinear: recompression line through the first points up to the max-curvature point
    mask = x <= xm + 1e-12
    if mask.sum() >= 2:
        Cr_fit, cr0 = compression_index([Q_(v, "psf") for v in s[mask]], e[mask])
        xb = (c0 - cr0) / (Cc - Cr_fit)
    else:
        Cr_fit, xb = float("nan"), float("nan")
    return {"sigma_p": Q_(10**xp, "psf"), "sigma_p_bilinear": Q_(10**xb, "psf"),
            "sigma_max_curvature": Q_(10**xm, "psf"), "Cc": Cc, "Cr_loading_branch": Cr_fit}


@strict(t="day", H_dr="ft")
def taylor_cv(t, d, H_dr, n_initial=None):
    """Coefficient of consolidation by Taylor's sqrt(t) method (ASTM D2435 Method A):
    fit the initial straight line of d vs sqrt(t) (points 1..n_initial after t=0), draw a line
    with 1.15x the sqrt(t) abscissae, t90 at its first intersection with the curve;
    cv = 0.848 H_dr^2 / t90 (H_dr = drainage path at the increment, half the height if double
    drained). t: times (quantities), d: settlement/dial readings increasing with time."""
    tt = np.array([float(q(v).to("min").magnitude) for v in t])
    dd = np.asarray(d, float)
    dd = dd - dd[0] if tt[0] == 0 else dd
    rt = np.sqrt(tt)
    if n_initial is None:
        dfin = dd[-1]
        n_initial = max(2, int(np.sum((dd > 0) & (dd <= 0.6 * dfin))))
    sel = slice(1, 1 + n_initial) if tt[0] == 0 else slice(0, n_initial)
    k, d0 = np.polyfit(rt[sel], dd[sel], 1)
    # 1.15 line: d = d0 + (k/1.15) sqrt(t); find first crossing where curve falls below line
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import brentq

    g = PchipInterpolator(rt, dd)  # monotone cubic between readings (sparse lab data)
    h = lambda r: float(g(r)) - (d0 + k / 1.15 * r)
    grid = np.linspace(rt[sel][-1], rt[-1], 4000)
    vals = [h(r) for r in grid]
    idx = next((i for i in range(1, len(grid)) if vals[i - 1] > 0 >= vals[i]), None)
    if idx is None:
        raise ValueError("no intersection with the 1.15 line; check n_initial")
    r90 = brentq(h, grid[idx - 1], grid[idx])
    t90 = Q_(r90**2, "min")
    cv = (0.848 * q(H_dr) ** 2 / t90).to("cm**2/s")
    return {"cv": cv, "t90": t90, "d0": d0, "d90": d0 + k / 1.15 * r90, "slope": k}


@strict(t="day", H_dr="ft")
def casagrande_log_t_cv(t, d, H_dr, n_tail=3):
    """c_v by Casagrande's log(t) method: d0 from the parabolic rule (d(t1) - [d(4 t1) - d(t1)])
    using the first nonzero reading pair t1/4t1 (or nearest), d100 at the intersection of the
    steepest tangent of the primary part and the secondary line (last n_tail points);
    t50 at d50 = (d0+d100)/2; cv = 0.197 H_dr^2 / t50."""
    tt = np.array([float(q(v).to("min").magnitude) for v in t])
    dd = np.asarray(d, float)
    m = tt > 0
    tt, dd = tt[m], dd[m]
    lt = np.log10(tt)
    pair = next(((i, j) for i in range(len(tt)) for j in range(i + 1, len(tt))
                 if abs(tt[j] / tt[i] - 4) < 0.05), None)
    if pair is None:
        raise ValueError("need two early readings with t2 = 4 t1 for the parabolic d0 rule")
    i0, j0 = pair
    d0 = dd[i0] - (dd[j0] - dd[i0])
    ks, cs = np.polyfit(lt[-n_tail:], dd[-n_tail:], 1)
    slopes = np.diff(dd) / np.diff(lt)
    i = int(np.argmax(slopes))
    kp = slopes[i]
    cp = dd[i] - kp * lt[i]
    x100 = (cs - cp) / (kp - ks)
    d100 = cp + kp * x100
    d50 = (d0 + d100) / 2
    t50 = float(10 ** np.interp(d50, dd, lt))
    cv = (0.197 * q(H_dr) ** 2 / Q_(t50, "min")).to("cm**2/s")
    return {"cv": cv, "t50": Q_(t50, "min"), "d0": d0, "d100": d100}


# --------------------------------------------------------------------------------------------
# back-fitting field settlement records
# --------------------------------------------------------------------------------------------


@strict(times="day", settlements="inch", H_dr="ft")
def asaoka(times, settlements, H_dr=None, start=0):
    """Asaoka (1978) observational method. Readings must be at a CONSTANT interval dt after the
    end of loading. Regress s_i = b0 + b1 s_(i-1); final settlement s_ult = b0/(1 - b1) when
    0 < b1 < 1. If H_dr is given, c_v = -4 H_dr^2 ln(b1) / (pi^2 dt) (first-term Terzaghi;
    Asaoka's own approximation c_v = -5 H_dr^2 ln(b1)/(12 dt) is also returned).
    b1 >= 1 means the record is NOT decelerating: no final settlement can be projected (returned
    as converging=False, s_ult=None) -- typical while load is still being added or under creep."""
    tt = np.array([float(q(v).to("day").magnitude) for v in times])[start:]
    ss = np.array([float(q(v).to("inch").magnitude) for v in settlements])[start:]
    dts = np.diff(tt)
    if len(ss) < 4:
        raise ValueError("need at least 4 readings")
    if np.ptp(dts) > 0.05 * dts.mean():
        raise ValueError("Asaoka needs equal time intervals; resample first")
    dt = float(dts.mean())
    b1, b0 = np.polyfit(ss[:-1], ss[1:], 1)
    pred = b0 + b1 * ss[:-1]
    r2 = 1 - np.sum((ss[1:] - pred) ** 2) / np.sum((ss[1:] - ss[1:].mean()) ** 2)
    out = {"beta0": float(b0), "beta1": float(b1), "r2": float(r2), "dt": Q_(dt, "day"),
           "converging": bool(0 < b1 < 1)}
    if out["converging"]:
        out["s_ult"] = Q_(b0 / (1 - b1), "inch")
        out["U_now"] = float(ss[-1] / (b0 / (1 - b1)))
        if H_dr is not None:
            H = ft(H_dr)
            out["cv"] = Q_(-4 * H * H * math.log(b1) / (math.pi**2 * dt), "ft**2/day")
            out["cv_asaoka_5_12"] = Q_(-5 * H * H * math.log(b1) / (12 * dt), "ft**2/day")
    else:
        out["s_ult"] = None
        out["note"] = "beta1 >= 1: settlement rate not decreasing; final settlement not projectable"
    return out


@strict(times="day", settlements="inch", t0="day")
def hyperbolic_fit(times, settlements, t0=0.0):
    """Hyperbolic method (Tan 1971; Sridharan et al. 1987): (t - t0)/s = a + b (t - t0) for the
    settlement s accrued since t0; s_ult = 1/b. A negative or tiny b (accelerating record) is
    flagged as non-converging."""
    t0d = float(t0.to("day").magnitude) if hasattr(t0, "units") else 0.0  # default 0
    tt = np.array([float(q(v).to("day").magnitude) for v in times]) - t0d
    ss = np.array([float(q(v).to("inch").magnitude) for v in settlements])
    m = (tt > 0) & (ss != 0)
    b, a = np.polyfit(tt[m], tt[m] / ss[m], 1)
    out = {"a": float(a), "b": float(b), "converging": bool(b > 0 and a > 0)}
    out["s_ult"] = Q_(1 / b, "inch") if out["converging"] else None
    return out


@strict(times="day", settlements="inch", H_dr="ft", t_c="day", cv0="ft**2/day", s0="inch")
def fit_consolidation_curve(times, settlements, H_dr, t_c=None, cv0="1 ft**2/day", s0=None):
    """Least-squares fit of s(t) = s_ult * U(t) (Terzaghi; linear ramp loading to t_c if given) to
    a settlement record -> (s_ult, c_v). Use to back-figure c_v and the final settlement from
    monitoring. Reports the rms residual; a poor fit means the record is not primary
    consolidation under constant load (e.g., load still increasing)."""
    from scipy.optimize import least_squares

    tt = np.array([float(q(v).to("day").magnitude) for v in times])
    ss = np.array([float(q(v).to("inch").magnitude) for v in settlements])
    H = ft(H_dr)
    tc = 0.0 if t_c is None else float(q(t_c).to("day").magnitude)

    def model(p, t):
        su, lcv = p
        cv = math.exp(lcv)
        return np.array([su * (u_ramp(Q_(x, "day"), Q_(cv, "ft**2/day"), Q_(H, "ft"),
                                      Q_(tc, "day")) if tc > 0 else
                               u_from_tv(cv * x / H**2)) for x in t])

    p0 = [float(ss.max() * 1.5 if s0 is None else q(s0).to("inch").magnitude),
          math.log(float(q(cv0).to("ft**2/day").magnitude))]
    res = least_squares(lambda p: model(p, tt) - ss, p0, bounds=([1e-6, -20], [1e3, 10]))
    su, lcv = res.x
    rms = float(np.sqrt(np.mean(res.fun**2)))
    return {"s_ult": Q_(su, "inch"), "cv": Q_(math.exp(lcv), "ft**2/day"), "rms": Q_(rms, "inch"),
            "U_now": float(model(res.x, tt[-1:])[0] / su)}


@strict(s1="inch", s2="inch", spacing="ft")
def angular_distortion(s1, s2, spacing):
    """beta = |s1 - s2| / L (dimensionless) and 1/beta for comparison with limits like 1/500."""
    b = abs(float(((q(s1) - q(s2)) / q(spacing)).to("").magnitude))
    return {"beta": b, "one_over": (1 / b) if b > 0 else float("inf")}
