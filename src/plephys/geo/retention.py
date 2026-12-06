"""Earth retention: earth-pressure coefficients, layered pressure profiles, surcharge pressures,
apparent-pressure envelopes for braced / anchored walls, support loads, sheet-pile embedment
(cantilever and anchored free-earth support), tieback geometry and strand checks, basal heave,
hydraulic uplift (blow-in) of the excavation base, and dewatering flow / drawdown.

Conventions: depth z downward from the top of the retained ground (ft); lateral pressures
positive toward the excavation on the retained side; per unit length of wall (lbf/ft, lbf-ft/ft)
unless stated. Effective-stress earth pressure + pore pressure are kept separate.
Inputs: lengths, stresses, unit weights, forces, conductivities and flows must carry units (bare
numbers raise UnitsError; a bare 0 is accepted). Angles (phi, delta, beta, inclination) may be
bare numbers in DEGREES. Earth-pressure coefficients, OCR, FS are plain floats. Pressure
CALLABLES (rankine_side_fn output, p_back/p_front, support_loads pressure) are float kernels:
z in ft -> psf; build them with rankine_side_fn so the units are fixed.

References
- Das, Principles of Foundation Engineering (PFE) 7th ed.: Ch. 7 (Rankine Eq. 7.20/7.22, Coulomb
  Eq. 7.26/7.43, surcharge Eq. 7.37), Ch. 9 (sheet piles: cantilever in sand Eqs. 9.6-9.16,
  anchored free-earth Eq. 9.29-9.33), Ch. 10 (braced cuts; basal heave Eq. 10.39, Bjerrum-Eide).
- Peck (1969) apparent pressure diagrams; FHWA GEC 4 (FHWA-IF-99-015, Sabatini et al. 1999)
  Fig. 26/27 (trapezoidal apparent pressure; tributary-area and hinge methods; unbonded-length
  rules Sec. 5.2.4).
- Terzaghi (1954) / NAVFAC DM7.2 Fig. 7-11: line and point surcharge on rigid walls.
- Mayne & Kulhawy (1982) K0 = (1 - sin phi) OCR^sin phi.
- Powers et al., Construction Dewatering (2007): Dupuit-Thiem, Sichardt, equivalent well.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from ..units import Q_, mag, q, require, strict
from ._common import GAMMA_W_PCF, UW, check_layers, deg, ft, lbf, psf, uw

# --------------------------------------------------------------------------------------------
# coefficients
# --------------------------------------------------------------------------------------------


def rankine_ka(phi, beta=0.0) -> float:
    """Rankine active coefficient; backfill slope beta (deg) -> pressure acts parallel to the slope
    (Das PFE Eq. 7.20): Ka = cos b (cos b - sqrt(cos^2 b - cos^2 f)) / (cos b + sqrt(...))."""
    f, b = math.radians(deg(phi)), math.radians(deg(beta))
    if b > f:
        raise ValueError("backfill slope exceeds phi")
    r = math.sqrt(max(math.cos(b) ** 2 - math.cos(f) ** 2, 0.0))
    return math.cos(b) * (math.cos(b) - r) / (math.cos(b) + r)


def rankine_kp(phi, beta=0.0) -> float:
    f, b = math.radians(deg(phi)), math.radians(deg(beta))
    if b > f:
        raise ValueError("ground slope exceeds phi")
    r = math.sqrt(max(math.cos(b) ** 2 - math.cos(f) ** 2, 0.0))
    return math.cos(b) * (math.cos(b) + r) / (math.cos(b) - r)


def coulomb_ka(phi, delta=0.0, beta=0.0, theta=0.0) -> float:
    """Coulomb active coefficient (Das PFE Eq. 7.26). theta = inclination of the wall back from
    vertical (positive when the back leans away from the backfill... i.e. Das's theta), delta =
    wall friction, beta = backfill slope (Das's alpha). Pa = 1/2 Ka gamma H^2 acting at delta to
    the wall normal."""
    f, d, a, t = (math.radians(deg(x)) for x in (phi, delta, beta, theta))
    if a > f:
        raise ValueError("backfill slope exceeds phi")
    num = math.cos(f - t) ** 2
    root = math.sqrt(math.sin(d + f) * math.sin(f - a) / (math.cos(d + t) * math.cos(t - a)))
    return num / (math.cos(t) ** 2 * math.cos(d + t) * (1 + root) ** 2)


def coulomb_kp(phi, delta=0.0, beta=0.0, theta=0.0) -> float:
    """Coulomb passive coefficient (Das PFE Eq. 7.43). Unconservative for delta > phi/2 (planar
    wedge); prefer log-spiral values for large wall friction."""
    f, d, a, t = (math.radians(deg(x)) for x in (phi, delta, beta, theta))
    num = math.cos(f + t) ** 2
    arg = math.sin(f + d) * math.sin(f + a) / (math.cos(d - t) * math.cos(a - t))
    root = math.sqrt(arg)
    if root >= 1:
        raise ValueError("Coulomb Kp undefined (root >= 1)")
    return num / (math.cos(t) ** 2 * math.cos(d - t) * (1 - root) ** 2)


def k0(phi, OCR=1.0) -> float:
    """At-rest coefficient: Jaky (1944) K0 = 1 - sin phi, with Mayne & Kulhawy (1982) OCR^sin phi."""
    s = math.sin(math.radians(deg(phi)))
    return (1 - s) * float(OCR) ** s


# --------------------------------------------------------------------------------------------
# layered pressure profile
# --------------------------------------------------------------------------------------------


@strict(water_depth="ft", surcharge="psf")
def pressure_profile(layers, side="active", water_depth=None, surcharge=0.0, n=400,
                     tension_cutoff=True, K=None):
    """Lateral pressure profile on a vertical wall with level ground, layered soil, water table.

    layers: list of dicts {thickness, gamma, gamma_sat (optional), phi, c (optional), K (opt.)}
    from the ground surface down. side: 'active' | 'passive' | 'at_rest' (Rankine K = Ka / Kp /
    K0 per layer unless the layer gives K). Effective pressure
        sigma_h' = K sigma_v' -/+ 2 c sqrt(K)  (active minus, passive plus, at rest no c term)
    plus hydrostatic u below the water table (gamma_w = 62.4 pcf). Uniform surcharge q adds K q.
    Negative active effective pressure (tension zone) is set to 0 when tension_cutoff.
    Returns arrays (ft, psf) evaluated on both sides of every layer boundary and the water table,
    plus the resultant force and its depth (exact for the piecewise-linear profile)."""
    layers = check_layers(layers)
    qs = psf(surcharge)
    tops, Ls = [], []
    zc = 0.0
    for L in layers:
        t = ft(L["thickness"])
        Ls.append({"top": zc, "bot": zc + t, "g": uw(L["gamma"]),
                   "gs": uw(L.get("gamma_sat", L["gamma"])), "phi": deg(L.get("phi", 0.0)),
                   "c": psf(L.get("c", 0.0)), "K": L.get("K", K)})
        zc += t
    Htot = zc
    zw = math.inf if water_depth is None else ft(water_depth)

    def sv_u(z):
        sv = qs
        for L in Ls:
            a, b = L["top"], min(L["bot"], z)
            if b <= a:
                break
            dry = max(0.0, min(b, zw) - a)
            wet = max(0.0, b - max(a, zw))
            sv += L["g"] * dry + L["gs"] * wet
        u = GAMMA_W_PCF * max(0.0, z - zw)
        return sv, u

    def kval(L):
        if L["K"] is not None:
            return float(L["K"])
        if side == "active":
            return rankine_ka(L["phi"])
        if side == "passive":
            return rankine_kp(L["phi"])
        return k0(L["phi"])

    zs = []
    for L in Ls:
        zs += list(np.linspace(L["top"], L["bot"], max(3, int(n * (L["bot"] - L["top"]) / Htot))))
    if 0 < zw < Htot:
        zs.append(zw)
    rows = []
    for z in sorted(set(round(v, 9) for v in zs)):
        for L in Ls:  # evaluate for every layer that contains z (both sides of a boundary)
            if L["top"] - 1e-9 <= z <= L["bot"] + 1e-9:
                sv, u = sv_u(z)
                sve = sv - u
                Kk = kval(L)
                if side == "active":
                    sh = Kk * sve - 2 * L["c"] * math.sqrt(Kk)
                elif side == "passive":
                    sh = Kk * sve + 2 * L["c"] * math.sqrt(Kk)
                else:
                    sh = Kk * sve
                if tension_cutoff and side == "active":
                    sh = max(sh, 0.0)
                rows.append((z, sv, u, sve, Kk, sh, sh + u))
    arr = np.array(rows)
    z, tot = arr[:, 0], arr[:, 6]
    # insert tension-crack zero crossings so trapezoid integration stays exact
    F = float(np.trapezoid(tot, z)) if hasattr(np, "trapezoid") else float(np.trapz(tot, z))
    M = float(np.trapezoid(tot * z, z)) if hasattr(np, "trapezoid") else float(np.trapz(tot * z, z))
    return {"z": arr[:, 0], "sigma_v": arr[:, 1], "u": arr[:, 2], "sigma_v_eff": arr[:, 3],
            "K": arr[:, 4], "sigma_h_eff": arr[:, 5], "sigma_h_total": tot,
            "P": Q_(F, "lbf/ft"), "z_resultant": Q_(M / F if F else float("nan"), "ft"),
            "H": Q_(Htot, "ft")}


# --------------------------------------------------------------------------------------------
# surcharge
# --------------------------------------------------------------------------------------------


@strict(q0="psf", a="ft", b="ft", z="ft")
def strip_surcharge_pressure(q0, a, b, z) -> "Q_":
    """Lateral pressure on a RIGID wall from a strip surcharge q of width b starting a distance a
    from the wall (Boussinesq doubled for a rigid wall; Das PFE Eq. 7.37 form):
    sigma = (2q/pi) (beta - sin beta cos 2 alpha), beta = angle subtended by the strip,
    alpha = angle from vertical to the strip's mid-ray... computed from edge angles
    t1 = atan(a/z), t2 = atan((a+b)/z): beta = t2 - t1, alpha = (t1 + t2)/2."""
    qq, aa, bb, zz = psf(q0), ft(a), ft(b), ft(z)
    if zz <= 0:
        return Q_(0.0, "psf")
    t1, t2 = math.atan(aa / zz), math.atan((aa + bb) / zz)
    be, al = t2 - t1, (t1 + t2) / 2
    return Q_(2 * qq / math.pi * (be - math.sin(be) * math.cos(2 * al)), "psf")


@strict(q0="psf", a="ft", b="ft", H="ft")
def strip_surcharge_force(q0, a, b, H) -> dict:
    """Total lateral force over wall height H from the strip surcharge (Das PFE Eq. 7.38, Jarquio
    1981): P = q/90deg [H (theta2 - theta1)], theta1 = atan(a/H), theta2 = atan((a+b)/H) in
    degrees, with the resultant height above the base from Das Eq. 7.39."""
    qq, aa, bb, HH = psf(q0), ft(a), ft(b), ft(H)
    t1, t2 = math.degrees(math.atan(aa / HH)), math.degrees(math.atan((aa + bb) / HH))
    Pf = qq / 90 * HH * (t2 - t1)
    R1 = (aa + bb) ** 2 * (90 - t2)
    R2 = aa**2 * (90 - t1)
    zbar = HH - (HH**2 * (t2 - t1) - (R1 - R2) + 57.30 * bb * HH) / (2 * HH * (t2 - t1))
    return {"P": Q_(Pf, "lbf/ft"), "z_bar_above_base": Q_(zbar, "ft")}


@strict(QL="lbf/ft", x="ft", z="ft", H="ft")
def line_load_pressure(QL, x, z, H) -> "Q_":
    """Lateral pressure on a rigid wall of height H from a line load QL (force/length) parallel to
    the wall at distance x (Terzaghi 1954; NAVFAC DM7.2 Fig. 7-11):
    m = x/H, n = z/H; m <= 0.4: sigma = 0.20 QL n / (H (0.16 + n^2)^2);
    m > 0.4: sigma = 1.28 QL m^2 n / (H (m^2 + n^2)^2)."""
    Q, xx, zz, HH = float(q(QL).to("lbf/ft").magnitude), ft(x), ft(z), ft(H)
    m, n = xx / HH, zz / HH
    if m <= 0.4:
        s = 0.20 * Q * n / (HH * (0.16 + n * n) ** 2)
    else:
        s = 1.28 * Q * m * m * n / (HH * (m * m + n * n) ** 2)
    return Q_(s, "psf")


@strict(QL="lbf/ft", x="ft", H="ft")
def line_load_force(QL, x, H) -> dict:
    """Resultant of line_load_pressure: m <= 0.4: P = 0.55 QL at 0.60 H below top;
    m > 0.4: P = 0.64 QL / (m^2 + 1) (NAVFAC DM7.2 Fig. 7-11)."""
    Q, m = float(q(QL).to("lbf/ft").magnitude), ft(x) / ft(H)
    P = 0.55 * Q if m <= 0.4 else 0.64 * Q / (m * m + 1)
    return {"P": Q_(P, "lbf/ft"), "m": m}


@strict(Qp="lbf", x="ft", z="ft", H="ft")
def point_load_pressure(Qp, x, z, H) -> "Q_":
    """Lateral pressure on a rigid wall directly opposite a point load (NAVFAC DM7.2 Fig. 7-11):
    m <= 0.4: sigma = 0.28 Q n^2 / (H^2 (0.16 + n^2)^3);
    m > 0.4: sigma = 1.77 Q m^2 n^2 / (H^2 (m^2 + n^2)^3)."""
    Q, xx, zz, HH = lbf(Qp), ft(x), ft(z), ft(H)
    m, n = xx / HH, zz / HH
    if m <= 0.4:
        s = 0.28 * Q * n * n / (HH**2 * (0.16 + n * n) ** 3)
    else:
        s = 1.77 * Q * m * m * n * n / (HH**2 * (m * m + n * n) ** 3)
    return Q_(s, "psf")


# --------------------------------------------------------------------------------------------
# apparent pressure envelopes and support loads
# --------------------------------------------------------------------------------------------


@strict(H="ft", gamma=UW, su="psf")
def peck_apparent_pressure(H, gamma, soil="sand", phi=None, su=None, m=1.0, k_stiff=0.3) -> dict:
    """Peck (1969) apparent earth-pressure envelopes for braced cuts (Das PFE Sec. 10.2):
      sand        : p = 0.65 Ka gamma H, uniform over H.
      soft clay   : (gamma H / su > 4) p = max(gamma H [1 - m 4 su/(gamma H)], 0.3 gamma H);
                    0 at top -> p at 0.25H, uniform to H.
      stiff clay  : (gamma H / su <= 4) p = k gamma H, k = 0.2-0.4; 0 -> p at 0.25H, uniform to
                    0.75H, -> 0 at H.
    Returns p, the shape breakpoints ('points', floats in ft and psf) and the total load per ft."""
    HH, g = ft(H), uw(gamma)
    if soil == "sand":
        Ka = rankine_ka(phi)
        p = 0.65 * Ka * g * HH
        pts = [(0, p), (HH, p)]
    elif soil in ("soft_clay", "stiff_clay", "clay"):
        Ns = g * HH / psf(su)
        if soil == "clay":
            soil = "soft_clay" if Ns > 4 else "stiff_clay"
        if soil == "soft_clay":
            if Ns <= 4:
                raise ValueError("gamma H / su <= 4: use the stiff-clay envelope")
            p = max(g * HH * (1 - m * 4 / Ns), 0.3 * g * HH)
            pts = [(0, 0), (0.25 * HH, p), (HH, p)]
        else:
            p = float(k_stiff) * g * HH
            pts = [(0, 0), (0.25 * HH, p), (0.75 * HH, p), (HH, 0)]
    else:
        raise ValueError("soil: sand | soft_clay | stiff_clay | clay")
    tot = sum((z2 - z1) * (p1 + p2) / 2 for (z1, p1), (z2, p2) in zip(pts, pts[1:]))
    return {"p": Q_(p, "psf"), "points": pts, "P_total": Q_(tot, "lbf/ft"), "soil": soil}


@strict(P_total="lbf/ft", H="ft", H1="ft", Hn1="ft")
def fhwa_trapezoid(P_total, H, H1, Hn1) -> dict:
    """FHWA GEC 4 (Fig. 27) trapezoidal apparent pressure for anchored/braced walls:
    p = P_total / (H - H1/3 - Hn1/3), rising linearly from 0 at the top to p at 2/3 H1 and
    decreasing from p at 2/3 Hn1 above the base to 0 at the base. H1 = depth of the top support,
    Hn1 = distance from the lowest support to the excavation base. (One level: p = P/(2H/3).)
    P_total for sands is commonly 0.65 Ka gamma H^2 (Terzaghi & Peck) -- supply it."""
    P, HH, h1, hn = float(q(P_total).to("lbf/ft").magnitude), ft(H), ft(H1), ft(Hn1)
    p = P / (HH - h1 / 3 - hn / 3)
    pts = [(0.0, 0.0), (2 / 3 * h1, p), (HH - 2 / 3 * hn, p), (HH, 0.0)]
    return {"p": Q_(p, "psf"), "points": pts}


def _piecewise(points):
    """Breakpoints [(z, p)] with units -> float kernel z_ft -> psf. An envelope dict returned by
    peck_apparent_pressure / fhwa_trapezoid is accepted as is (its 'points' are ft, psf)."""
    if isinstance(points, dict):
        pts = [(float(a), float(b)) for a, b in points["points"]]
    else:
        pts = [(mag(require(a, "ft", f"pressure[{i}][0]", allow_none=False), "ft"),
                mag(require(b, "psf", f"pressure[{i}][1]", allow_none=False), "psf"))
               for i, (a, b) in enumerate(points)]
    zs = [a for a, _ in pts]
    ps = [b for _, b in pts]
    return lambda z: float(np.interp(z, zs, ps, left=0.0, right=0.0))


@strict(support_depths="ft", H="ft")
def support_loads(pressure, support_depths, H, method="hinge", n=4000) -> dict:
    """Strut/anchor loads (horizontal, per ft) from an apparent pressure diagram.

    pressure: callable z_ft (float) -> psf (float); or a list of (z, p) breakpoints WITH UNITS
    (e.g. [("0 ft", "0 psf"), ("4 ft", "800 psf"), ...], linear between); or the dict returned by
    peck_apparent_pressure / fhwa_trapezoid (whose 'points' are floats in ft, psf).
    method 'hinge' (FHWA GEC 4 hinge method): the wall is a cantilever above the top support,
    simply supported between supports, and the lowest span spans to a hinge at the excavation base
    (reaction R_base). method 'tributary': each support takes the load from the midpoint above to
    the midpoint below; the top support takes everything above it; the bottom support takes to the
    midpoint between it and the base, the rest goes to the base.
    Also returns the maximum bending moment in the wall from the hinge model."""
    pf = pressure if callable(pressure) else _piecewise(pressure)
    HH = ft(H)
    d = sorted(ft(v) for v in support_depths)
    if not d or d[0] <= 0 or d[-1] >= HH:
        raise ValueError("support depths must lie inside (0, H)")
    from scipy.integrate import quad

    F = lambda a, b: quad(pf, a, b, limit=200)[0]
    Mo = lambda a, b, zr: quad(lambda z: pf(z) * (z - zr), a, b, limit=200)[0]
    loads = [0.0] * len(d)
    spans = []  # (load start, support a, support b, Ra) for the moment diagram
    if method == "tributary":
        cuts = [0.0] + [(d[i] + d[i + 1]) / 2 for i in range(len(d) - 1)] + [(d[-1] + HH) / 2]
        for i in range(len(d)):
            loads[i] = F(cuts[i], cuts[i + 1])
        Rb = F(cuts[-1], HH)
    elif method == "hinge":
        # continuous over the top support, hinges at every lower support and at the base
        nodes = d + [HH]
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i + 1]
            start = 0.0 if i == 0 else a  # first span carries the cantilever above support 1
            Rb_ = Mo(start, b, a) / (b - a)
            Ra_ = F(start, b) - Rb_
            loads[i] += Ra_
            spans.append((start, a, b, Ra_))
            if i + 1 < len(d):
                loads[i + 1] += Rb_
            else:
                Rb = Rb_
    else:
        raise ValueError("method: hinge | tributary")
    Mmax, zM = 0.0, 0.0
    if method == "hinge":
        for z in np.linspace(0, HH, n // 10):
            if z <= d[0]:
                M = -quad(lambda s_: pf(s_) * (z - s_), 0, z)[0] if z > 0 else 0.0
            else:
                start, a, b, Ra_ = next(sp for sp in spans if sp[1] < z <= sp[2] + 1e-12)
                M = Ra_ * (z - a) - quad(lambda s_: pf(s_) * (z - s_), start, z, limit=200)[0]
            if abs(M) > abs(Mmax):
                Mmax, zM = M, z
    tot = F(0, HH)
    return {"loads": [Q_(v, "lbf/ft").to("kip/ft") for v in loads],
            "R_base": Q_(Rb, "lbf/ft").to("kip/ft"), "P_total": Q_(tot, "lbf/ft").to("kip/ft"),
            "M_max": Q_(Mmax, "lbf*ft/ft").to("kip*ft/ft") if method == "hinge" else None,
            "z_M_max": Q_(zM, "ft") if method == "hinge" else None, "method": method}


# --------------------------------------------------------------------------------------------
# sheet-pile embedment (generic numeric + Das closed forms)
# --------------------------------------------------------------------------------------------


@strict(water_depth="ft", surcharge="psf", z_offset="ft")
def rankine_side_fn(layers, water_depth=None, surcharge=0.0, side="active", z_offset=0.0):
    """Callable z_ft (measured from the TOP OF WALL) -> lateral pressure (effective + water, psf)
    for one side of a wall, ground surface at depth z_offset (e.g. the dredge line for the
    excavation side). Zero above the ground surface; the last layer extends indefinitely."""
    layers = check_layers(layers)
    qs = psf(surcharge)
    zw = math.inf if water_depth is None else ft(water_depth)
    off = ft(z_offset)
    Ls, zc = [], 0.0
    for L in layers:
        t = ft(L["thickness"]) if L.get("thickness") is not None else math.inf
        phi = deg(L.get("phi", 0.0))
        K = L.get("K")
        if K is None:
            K = rankine_ka(phi) if side == "active" else rankine_kp(phi)
        Ls.append((zc, zc + t, uw(L["gamma"]), uw(L.get("gamma_sat", L["gamma"])), float(K),
                   psf(L.get("c", 0.0))))
        zc += t

    def f(z):
        d = z - off
        if d < 0:
            return 0.0
        sv = qs
        for top, bot, g, gs, K, c in Ls:
            b = min(bot, d)
            if b <= top:
                break
            dry = max(0.0, min(b, zw) - top)
            wet = max(0.0, b - max(top, zw))
            sv += g * dry + gs * wet
        u = GAMMA_W_PCF * max(0.0, d - zw)
        for top, bot, g, gs, K, c in Ls:
            if top <= d < bot or bot == math.inf:
                if side == "active":
                    return max(K * (sv - u) - 2 * c * math.sqrt(K), 0.0) + u
                return K * (sv - u) + 2 * c * math.sqrt(K) + u
        return 0.0

    return f


def _quad_split(fn, a, b, brk=()):
    """scipy quad split at pressure-diagram kinks (dredge line, water tables) for accuracy."""
    from scipy.integrate import quad as _q

    if b <= a:
        return (0.0, 0.0)
    pts = [a] + [x for x in brk if a < x < b] + [b]
    return (sum(_q(fn, x0, x1, limit=200)[0] for x0, x1 in zip(pts, pts[1:])), 0.0)


def _integrals(fn, a, b, zr, brk=()):
    F = _quad_split(fn, a, b, brk)[0]
    M = _quad_split(lambda z: fn(z) * (z - zr), a, b, brk)[0]
    return F, M


@strict(H="ft", z_anchor="ft", D_max="ft", breaks="ft")
def anchored_free_earth(p_back, p_front, H, z_anchor, FS_passive=1.0, D_max=None,
                        breaks=()) -> dict:
    """Anchored (single-level) sheet pile by the FREE-EARTH SUPPORT method, generic numeric.

    p_back(z)  : driving pressure on the retained side (effective + water), z from the top (ft).
    p_front(z) : resisting pressure on the excavation side (zero above the dredge line H).
    Solve D such that the moment about the anchor of [p_back - p_front/FS_passive] over 0..H+D
    is zero; anchor force T = horizontal equilibrium. Returns D, T (per ft) and M_max (point of
    zero shear below the anchor). Design length typically adds 20-40 % to D when FS_passive = 1
    (Das PFE Sec. 9.9) -- that choice is left to the caller."""
    HH, za = ft(H), ft(z_anchor)
    fs = float(FS_passive)
    net = lambda z: p_back(z) - p_front(z) / fs
    from scipy.optimize import brentq

    brk = sorted({HH, za, *(ft(b) for b in breaks)})
    quad = lambda f, a, b, **kw: _quad_split(f, a, b, brk)

    def mom(D):
        return _integrals(net, 0, HH + D, za, brk)[1]

    Dmax = 3 * HH if D_max is None else ft(D_max)
    grid = np.linspace(1e-3, Dmax, 300)
    vals = [mom(x) for x in grid]
    idx = next((i for i in range(1, len(grid)) if vals[i - 1] > 0 >= vals[i]), None)
    if idx is None:
        raise ValueError("no embedment satisfies moment equilibrium within D_max")
    D = brentq(mom, grid[idx - 1], grid[idx], xtol=1e-9)
    T = _integrals(net, 0, HH + D, za, brk)[0]
    # max moment: shear V(z) = int_0^z net - T (z > za); find where V = 0

    def shear(z):
        return quad(net, 0, z, limit=200)[0] - (T if z > za else 0.0)

    zs = np.linspace(za + 1e-6, HH + D, 600)
    sh = [shear(z) for z in zs]
    k = next((i for i in range(1, len(zs)) if sh[i - 1] * sh[i] <= 0), None)
    if k is not None:
        z0 = brentq(shear, zs[k - 1], zs[k])
        Mmax = quad(lambda s: net(s) * (z0 - s), 0, z0, limit=200)[0] - T * (z0 - za)
    else:
        z0, Mmax = float("nan"), float("nan")
    return {"D": Q_(D, "ft"), "T": Q_(T, "lbf/ft").to("kip/ft"), "M_max": Q_(abs(Mmax), "lbf*ft/ft").to("kip*ft/ft"),
            "z_M_max": Q_(z0, "ft"), "FS_passive": fs, "method": "free-earth support (numeric)"}


@strict(H="ft", D_max="ft", breaks="ft")
def cantilever_embedment(p_back_active, p_front_passive, H, p_back_passive=None,
                         p_front_active=None, FS_passive=1.0, method="full", D_max=None,
                         breaks=()) -> dict:
    """Cantilever sheet pile embedment, generic numeric.

    method 'full' (Das PFE Sec. 9.4 / USS manual): the wall rotates about a pivot z0 below the
    dredge line; above z0 the net pressure is p_back_active - p_front_passive/FS, below z0 it is
    p_back_passive/FS - p_front_active. Solve horizontal force AND moment equilibrium for (D, z0).
    method 'simplified' (Teng/Blum): replace the region below the pivot by a concentrated force at
    the toe: moment about the toe of [p_back_active - p_front_passive/FS] = 0 gives D0; report D0
    and 1.2 D0 (the customary increase) and the toe force.
    Returns D, z0 and M_max (at zero shear)."""
    HH = ft(H)
    fs = float(FS_passive)
    from scipy.optimize import brentq

    brk = sorted({HH, *(ft(b) for b in breaks)})
    quad = lambda f, a, b, **kw: _quad_split(f, a, b, brk)
    up = lambda z: p_back_active(z) - p_front_passive(z) / fs
    Dmax = 4 * HH if D_max is None else ft(D_max)
    if method == "simplified":
        def mt(D):
            return quad(lambda z: up(z) * (HH + D - z), 0, HH + D, limit=400)[0]

        grid = np.linspace(1e-3, Dmax, 400)
        vals = [mt(x) for x in grid]
        idx = next((i for i in range(1, len(grid)) if vals[i - 1] > 0 >= vals[i]), None)
        if idx is None:
            raise ValueError("no embedment found")
        D0 = brentq(mt, grid[idx - 1], grid[idx])
        R = -quad(up, 0, HH + D0, limit=400)[0]
        out = {"D0": Q_(D0, "ft"), "D": Q_(1.2 * D0, "ft"), "R_toe": Q_(R, "lbf/ft").to("kip/ft"),
               "method": "simplified (toe force), D = 1.2 D0"}
    else:
        if p_back_passive is None or p_front_active is None:
            raise ValueError("full method needs p_back_passive and p_front_active")
        down = lambda z: p_back_passive(z) / fs - p_front_active(z)

        def z0_for(D):
            toe = HH + D
            Fup = lambda z0: quad(up, 0, z0, limit=400)[0] + quad(down, z0, toe, limit=400)[0]
            a, b = HH, toe
            fa, fb = Fup(a), Fup(b)
            if fa * fb > 0:
                return None
            return brentq(Fup, a, b, xtol=1e-10)

        def mt(D):
            toe = HH + D
            z0 = z0_for(D)
            if z0 is None:
                return None
            return (quad(lambda z: up(z) * (toe - z), 0, z0, limit=400)[0]
                    + quad(lambda z: down(z) * (toe - z), z0, toe, limit=400)[0])

        grid = np.linspace(0.05 * HH, Dmax, 400)
        prev = None
        D = None
        for x in grid:
            v = mt(x)
            if v is None:
                continue
            if prev is not None and prev[1] > 0 >= v:
                D = brentq(lambda y: mt(y), prev[0], x, xtol=1e-9)
                break
            prev = (x, v)
        if D is None:
            raise ValueError("no embedment found")
        z0 = z0_for(D)
        out = {"D": Q_(D, "ft"), "z0": Q_(z0, "ft"), "z0_below_dredge": Q_(z0 - HH, "ft"),
               "method": "full (pivot) method"}
    # max moment at zero shear above the pivot
    zs = np.linspace(1e-6, HH + ft(out["D"]) * (1 / 1.2 if method == "simplified" else 1), 800)
    sh = [quad(up, 0, z, limit=200)[0] for z in zs]
    k = next((i for i in range(1, len(zs)) if sh[i - 1] > 0 >= sh[i]), None)
    if k is not None:
        zm = brentq(lambda z: quad(up, 0, z, limit=200)[0], zs[k - 1], zs[k])
        M = quad(lambda s: up(s) * (zm - s), 0, zm, limit=200)[0]
        out.update({"M_max": Q_(M, "lbf*ft/ft").to("kip*ft/ft"), "z_M_max": Q_(zm, "ft")})
    out["FS_passive"] = fs
    return out


@strict(L1="ft", L2="ft", gamma=UW, gamma_sat=UW)
def das_cantilever_sand(L1, L2, gamma, gamma_sat, phi) -> dict:
    """Closed-form cantilever sheet pile in granular soil, water table at L1 below the top on both
    sides, dredge at L1 + L2 (Das PFE 7th ed. Eqs. 9.6-9.16, no FS on Kp):
      s2 = (g L1 + g' L2) Ka; L3 = s2 / (g'(Kp - Ka)); P = net-diagram area to the zero point;
      s5 = (g L1 + g' L2) Kp + g' L3 (Kp - Ka);
      L4^4 + A1 L4^3 - A2 L4^2 - A3 L4 - A4 = 0;  D = L3 + L4."""
    l1, l2, g, gs = ft(L1), ft(L2), uw(gamma), uw(gamma_sat)
    gp = gs - GAMMA_W_PCF
    Ka, Kp = rankine_ka(phi), rankine_kp(phi)
    s1 = g * l1 * Ka
    s2 = (g * l1 + gp * l2) * Ka
    L3 = s2 / (gp * (Kp - Ka))
    P1, P2, P3, P4 = 0.5 * s1 * l1, s1 * l2, 0.5 * (s2 - s1) * l2, 0.5 * s2 * L3
    P = P1 + P2 + P3 + P4
    # moments about the zero-pressure point (depth l1 + l2 + L3)
    zbar = (P1 * (L3 + l2 + l1 / 3) + P2 * (L3 + l2 / 2) + P3 * (L3 + l2 / 3) + P4 * (2 * L3 / 3)) / P
    s5 = (g * l1 + gp * l2) * Kp + gp * L3 * (Kp - Ka)
    k = gp * (Kp - Ka)
    A1 = s5 / k
    A2 = 8 * P / k
    A3 = 6 * P * (2 * zbar * k + s5) / k**2
    A4 = P * (6 * zbar * s5 + 4 * P) / k**2
    roots = np.roots([1, A1, -A2, -A3, -A4])
    L4 = max(r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0)
    # maximum moment (Das Eqs. 9.17-9.18): zero shear at z' below the zero-pressure point
    zp = math.sqrt(2 * P / k)
    Mmax = P * (zbar + zp) - 0.5 * k * zp**2 * zp / 3
    return {"D": Q_(L3 + L4, "ft"), "L3": Q_(L3, "ft"), "L4": Q_(L4, "ft"), "P": Q_(P, "lbf/ft"),
            "z_bar": Q_(zbar, "ft"), "Ka": Ka, "Kp": Kp,
            "M_max": Q_(Mmax, "lbf*ft/ft").to("kip*ft/ft"), "z_M_max_below_dredge": Q_(L3 + zp, "ft")}


@strict(L1="ft", L2="ft", l1="ft", gamma=UW, gamma_sat=UW)
def das_anchored_sand(L1, L2, l1, gamma, gamma_sat, phi) -> dict:
    """Closed-form anchored sheet pile, free-earth support, granular soil (Das PFE 7th Eqs.
    9.29-9.33): water at L1 both sides, dredge at L1+L2, anchor at l1 below the top (l2 = L1 - l1):
      L4^3 + 1.5 L4^2 (l2 + L2 + L3) - 3P [(L1 + L2 + L3) - (z_bar + l1)] / (g'(Kp - Ka)) = 0;
      D = L3 + L4;  F = P - 1/2 g'(Kp - Ka) L4^2 (anchor force per ft)."""
    L1_, L2_, l1_ = ft(L1), ft(L2), ft(l1)
    g, gs = uw(gamma), uw(gamma_sat)
    gp = gs - GAMMA_W_PCF
    Ka, Kp = rankine_ka(phi), rankine_kp(phi)
    s1 = g * L1_ * Ka
    s2 = (g * L1_ + gp * L2_) * Ka
    L3 = s2 / (gp * (Kp - Ka))
    P1, P2, P3, P4 = 0.5 * s1 * L1_, s1 * L2_, 0.5 * (s2 - s1) * L2_, 0.5 * s2 * L3
    P = P1 + P2 + P3 + P4
    zbar = (P1 * (L3 + L2_ + L1_ / 3) + P2 * (L3 + L2_ / 2) + P3 * (L3 + L2_ / 3) + P4 * (2 * L3 / 3)) / P
    l2_ = L1_ - l1_
    k = gp * (Kp - Ka)
    coeffs = [1, 1.5 * (l2_ + L2_ + L3), 0, -3 * P * ((L1_ + L2_ + L3) - (zbar + l1_)) / k]
    roots = np.roots(coeffs)
    L4 = max(r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0)
    F = P - 0.5 * k * L4**2
    return {"D": Q_(L3 + L4, "ft"), "L3": Q_(L3, "ft"), "L4": Q_(L4, "ft"),
            "F_anchor": Q_(F, "lbf/ft"), "P": Q_(P, "lbf/ft"), "Ka": Ka, "Kp": Kp}


# --------------------------------------------------------------------------------------------
# tiebacks
# --------------------------------------------------------------------------------------------

STRAND_06_AREA_IN2 = 0.217   # ASTM A416 0.6-in 7-wire strand nominal area
STRAND_06_FPU_KSI = 270.0    # Grade 270 -> 58.6 kip minimum breaking strength


@strict(T_h="lbf/ft", spacing="ft", H="ft", z_anchor="ft", tau_bond="psf", d_hole="ft",
        Q_transfer="lbf/ft", strand_area="in**2", fpu="psi", min_unbonded="ft", min_bond="ft")
def tieback_design(T_h, spacing, inclination, H, z_anchor, phi, tau_bond=None, d_hole=None,
                   Q_transfer=None, FS_bond=2.0, n_strands=None, strand_area="0.217 in**2",
                   fpu="270 ksi", test_factor=1.33, min_unbonded="15 ft",
                   min_bond="15 ft") -> dict:
    """Ground-anchor (tieback) design per FHWA GEC 4 (FHWA-IF-99-015) / PTI DC35.1.

    Design load (along the tendon) DL = T_h * spacing / cos(inclination).
    Tendon: DL <= 0.60 fpu A, test load (test_factor DL, typically 1.33) <= 0.80 fpu A.
    Bond length L_b = FS_bond * DL / (pi d tau) [tau = ULTIMATE grout-ground bond] or
    DL / Q_transfer [Q_transfer = allowable load transfer per ft]; not less than min_bond.
    Unbonded length: distance along the tendon from the wall to the Rankine active plane
    (through the excavation base at 45 + phi/2), plus max(5 ft, H/5); not less than min_unbonded.
    """
    th = float(q(T_h).to("lbf/ft").magnitude)
    s = ft(spacing)
    a = math.radians(deg(inclination))
    DL = th * s / math.cos(a)
    out = {"DL": Q_(DL, "lbf").to("kip"), "horizontal_per_anchor": Q_(th * s, "lbf").to("kip")}
    A1 = float(q(strand_area).to("in**2").magnitude)
    f = float(q(fpu).to("ksi").magnitude)
    per = A1 * f
    need = max(DL / 1000 / (0.6 * per), test_factor * DL / 1000 / (0.8 * per))
    ns = math.ceil(need - 1e-9) if n_strands is None else int(n_strands)
    out.update({"strands_required": math.ceil(need - 1e-9), "n_strands": ns,
                "GUTS": Q_(ns * per, "kip"), "DL_over_GUTS": DL / 1000 / (ns * per),
                "TL_over_GUTS": test_factor * DL / 1000 / (ns * per),
                "tendon_ok": DL / 1000 <= 0.6 * ns * per + 1e-9 and test_factor * DL / 1000 <= 0.8 * ns * per + 1e-9,
                "test_load": Q_(test_factor * DL, "lbf").to("kip")})
    if tau_bond is not None:
        cap_per_ft = math.pi * ft(d_hole) * psf(tau_bond)  # ultimate lbf/ft
        Lb = FS_bond * DL / cap_per_ft
    elif Q_transfer is not None:
        Lb = DL / float(q(Q_transfer).to("lbf/ft").magnitude)
    else:
        Lb = None
    if Lb is not None:
        out["bond_length_calc"] = Q_(Lb, "ft")
        out["bond_length"] = Q_(max(Lb, ft(min_bond)), "ft")
    HH, za = ft(H), ft(z_anchor)
    t = math.tan(math.pi / 4 - math.radians(deg(phi)) / 2)
    s_plane = (HH - za) * t / (math.cos(a) + t * math.sin(a))
    Lu = max(s_plane + max(5.0, 0.2 * HH), ft(min_unbonded))
    out.update({"dist_to_active_plane": Q_(s_plane, "ft"), "unbonded_length": Q_(Lu, "ft")})
    return out


# --------------------------------------------------------------------------------------------
# base stability
# --------------------------------------------------------------------------------------------


@strict(H="ft", B="ft", su="psf", gamma=UW, surcharge="psf", D_hard="ft")
def basal_heave_terzaghi(H, B, su, gamma, surcharge=0.0, D_hard=None) -> dict:
    """Terzaghi (1943) bottom heave of a braced cut in clay (Das PFE Eq. 10.39):
    FS = 5.7 su B1 / ((gamma H + q) B1 - su H), B1 = 0.7 B, or D (depth to a hard stratum below
    the base) when D < 0.7 B. Uses su of the clay below the base (and along the sides)."""
    HH, b, s, g, qq = ft(H), ft(B), psf(su), uw(gamma), psf(surcharge)
    B1 = 0.7 * b
    if D_hard is not None and ft(D_hard) < B1:
        B1 = ft(D_hard)
    den = (g * HH + qq) * B1 - s * HH
    FS = 5.7 * s * B1 / den if den > 0 else float("inf")
    return {"FS": FS, "B1": Q_(B1, "ft"), "method": "Terzaghi (1943)"}


@strict(H="ft", B="ft", su="psf", gamma=UW, L="ft", surcharge="psf")
def basal_heave_bjerrum_eide(H, B, su, gamma, L=None, surcharge=0.0) -> dict:
    """Bjerrum & Eide (1956): FS = su Nc / (gamma H + q), Nc from Skempton (1951):
    Nc = 5 (1 + 0.2 min(H/B, 2.5)) (1 + 0.2 B/L)  (strip 5.0 -> 7.5; square 6.0 -> 9.0)."""
    HH, b, s, g, qq = ft(H), ft(B), psf(su), uw(gamma), psf(surcharge)
    r = 0.0 if L is None else b / ft(L)
    Nc = 5 * (1 + 0.2 * min(HH / b, 2.5)) * (1 + 0.2 * r)
    return {"FS": s * Nc / (g * HH + qq), "Nc": Nc, "method": "Bjerrum-Eide (1956), Skempton Nc"}


@strict(head_elev="ft", plug_bottom_elev="ft", plug_top_elev="ft",
        water_in_excavation_elev="ft")
def hydraulic_uplift(plug_layers, head_elev, plug_bottom_elev, plug_top_elev=None,
                     water_in_excavation_elev=None, FS_required=None) -> dict:
    """Uplift (blow-in / basal hydraulic failure) of the soil plug between the excavation base and
    an underlying confined aquifer:  FS = sum(gamma_i t_i) / u_base,
    u_base = gamma_w (head_elev - plug_bottom_elev) (minus water standing in the excavation,
    which adds weight gamma_w (water elev - plug top)). plug_layers: [(thickness, gamma_total)].
    Returns FS, the head that gives FS_required and the drawdown of the aquifer needed."""
    plug_layers = [(require(t, "ft", f"plug_layers[{i}] thickness", allow_none=False),
                    require(g, UW, f"plug_layers[{i}] gamma", allow_none=False))
                   for i, (t, g) in enumerate(plug_layers)]
    W = sum(ft(t) * uw(g) for t, g in plug_layers)
    T = sum(ft(t) for t, _ in plug_layers)
    zb = ft(plug_bottom_elev)
    zt = zb + T if plug_top_elev is None else ft(plug_top_elev)
    if water_in_excavation_elev is not None:
        W += GAMMA_W_PCF * max(0.0, ft(water_in_excavation_elev) - zt)
    u = GAMMA_W_PCF * (ft(head_elev) - zb)
    FS = W / u if u > 0 else float("inf")
    out = {"FS": FS, "W_plug": Q_(W, "psf"), "u_base": Q_(u, "psf"), "plug_thickness": Q_(T, "ft")}
    if FS_required is not None:
        h_allow = zb + W / (GAMMA_W_PCF * float(FS_required))
        out.update({"ok": FS >= float(FS_required), "head_allowable_elev": Q_(h_allow, "ft"),
                    "drawdown_required": Q_(max(0.0, ft(head_elev) - h_allow), "ft")})
    return out


# --------------------------------------------------------------------------------------------
# dewatering
# --------------------------------------------------------------------------------------------


@strict(drawdown="ft", k="ft/s")
def sichardt_radius(drawdown, k) -> "Q_":
    """Sichardt radius of influence R = 3000 s sqrt(k)  (R, s in m; k in m/s). Empirical."""
    s = float(q(drawdown).to("m").magnitude)
    kk = float(q(k).to("m/s").magnitude)
    return Q_(3000 * s * math.sqrt(kk), "m").to("ft")


@strict(drawdown="ft", k="ft/s", H="ft")
def kusakin_radius(drawdown, k, H) -> "Q_":
    """Kusakin R = 575 s sqrt(H k) (R, s, H in m; k in m/s) for unconfined aquifers."""
    s, kk, HH = float(q(drawdown).to("m").magnitude), float(q(k).to("m/s").magnitude), float(q(H).to("m").magnitude)
    return Q_(575 * s * math.sqrt(HH * kk), "m").to("ft")


@strict(k="ft/s", H="ft", h_w="ft", R="ft", r_w="ft")
def well_flow_unconfined(k, H, h_w, R, r_w) -> "Q_":
    """Dupuit-Thiem fully penetrating well, unconfined: Q = pi k (H^2 - h_w^2) / ln(R/r_w);
    H, h_w = saturated thickness before / at the well (above the aquifer base)."""
    Qv = math.pi * q(k) * (q(H) ** 2 - q(h_w) ** 2) / math.log(float((q(R) / q(r_w)).to("")))
    return Qv.to("gpm")


@strict(k="ft/s", b="ft", s_w="ft", R="ft", r_w="ft")
def well_flow_confined(k, b, s_w, R, r_w) -> "Q_":
    """Thiem confined aquifer: Q = 2 pi k b s_w / ln(R/r_w) (s_w = drawdown at the well)."""
    Qv = 2 * math.pi * q(k) * q(b) * q(s_w) / math.log(float((q(R) / q(r_w)).to("")))
    return Qv.to("gpm")


@strict(a="ft", b="ft")
def equivalent_well_radius(a, b) -> "Q_":
    """Equivalent radius of a rectangular excavation a x b: r_e = sqrt(a b / pi) (Powers 2007)."""
    return (q(a) * q(b) / math.pi) ** 0.5


@strict(k="ft/s", point="ft", R="ft", H="ft", b="ft")
def drawdown_multiwell(k, wells, point, R, H=None, b=None) -> "Q_":
    """Drawdown at `point` (x, y) from wells [(x, y, Q)] (coordinates are lengths and Q a flow,
    all with units) by superposition of Thiem solutions:
    confined (give aquifer thickness b): s = sum Q_i ln(R/r_i) / (2 pi k b);
    unconfined (give saturated thickness H): H^2 - h^2 = sum Q_i ln(R/r_i) / (pi k)."""
    kk = float(q(k).to("ft/day").magnitude)
    RR = ft(R)
    x0, y0 = (ft(v) for v in point)
    if (H is None) == (b is None):
        raise ValueError("give H (unconfined) or b (confined)")
    acc = 0.0
    for i, (x, y, Qw) in enumerate(wells):
        x, y = (ft(require(v, "ft", f"wells[{i}] coordinate", allow_none=False)) for v in (x, y))
        Qw = require(Qw, "ft**3/s", f"wells[{i}] Q", allow_none=False)
        r = max(math.hypot(x - x0, y - y0), 1e-6)
        if r < RR:
            acc += float(q(Qw).to("ft**3/day").magnitude) * math.log(RR / r)
    if b is not None:
        return Q_(acc / (2 * math.pi * kk * ft(b)), "ft")
    HH = ft(H)
    h2 = HH * HH - acc / (math.pi * kk)
    if h2 < 0:
        raise ValueError("aquifer dewatered at the point (h^2 < 0)")
    return Q_(HH - math.sqrt(h2), "ft")


@strict(z="ft", wt_initial="ft", wt_final="ft")
def drawdown_stress_increase(z, wt_initial, wt_final) -> "Q_":
    """Increase in vertical effective stress at depth z when the phreatic surface is lowered from
    wt_initial to wt_final (depths), soil staying saturated (capillary) above the new table --
    the usual design assumption: d_sigma' = gamma_w * (min(z, wt_final) - wt_initial)+ ."""
    zz, w0, w1 = ft(z), ft(wt_initial), ft(wt_final)
    return Q_(GAMMA_W_PCF * max(0.0, min(zz, w1) - w0), "psf")
