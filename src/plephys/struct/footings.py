"""Footings with moment / eccentricity, combined and strap footings (ACI 318-19 Ch 13).

Companion to ``struct.concrete`` (concentric spread footings, shear / flexure / development
primitives). Everything here is statics on a rigid footing. Soil pressure is linear, has no
tension, and the footing is rigid (the conventional "rigid method", e.g. ACI 336.2R; Bowles,
Foundation Analysis and Design 5th ed. section 4-6; Das, Principles of Foundation Engineering
section 6.x). Strength checks reuse the ACI 318-19 primitives in ``struct.concrete``.

Axes and signs. The footing has length L along x and width B along y, with the origin at the
footing centroid. Mx is the moment about the x-axis, so the pressure varies with y: Mx = P*ey.
My is the moment about the y-axis, so the pressure varies with x: My = P*ex. Positive moments
raise the pressure on the +y / +x side.

Pressure cases (``footing_pressure``):
* inside the kern (|ex|/L + |ey|/B <= 1/6), full contact: q = P/A (1 +/- 6ex/L +/- 6ey/B),
  which is trapezoidal, or triangular at the kern boundary;
* one-way outside the kern (ey = 0, ex > L/6), partial contact: triangular block of length
  3(L/2 - ex), qmax = 2P / (3B(L/2 - ex));
* biaxial outside the kern, partial contact: solved exactly. The pressure plane over the
  contact polygon (the rectangle clipped by the neutral axis) meets the three equilibrium
  equations, iterated to a fixed point and then polished with a Newton solve. A closed-form
  check is the corner-triangle case: x0 = 4(L/2 - ex), y0 = 4(B/2 - ey), qmax = 6P/(x0 y0).
Meyerhof's effective footing B' = B - 2ey, L' = L - 2ex (used with bearing capacity) is
reported alongside.
"""

from __future__ import annotations

import math

import numpy as np

from ..units import Q_, mag, strict
from . import concrete as _c

# ================================ polygon integration ============================================


def _clip(poly, a, b, c):
    """Clip a convex polygon (list of (x, y)) to the half plane a + b x + c y >= 0
    (Sutherland-Hodgman)."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp = a + b * p[0] + c * p[1]
        fq = a + b * q[0] + c * q[1]
        if fp >= 0:
            out.append(p)
        if (fp >= 0) != (fq >= 0):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _moments(poly):
    """Exact integrals over a polygon of [1, x, y] x [1, x, y] (3x3 matrix), fan-triangulated.
    For a triangle, int g h dA = A/12 (sum g_i h_i + sum g_i sum h_i) for linear g, h."""
    M = np.zeros((3, 3))
    if len(poly) < 3:
        return M
    x0, y0 = poly[0]
    for i in range(1, len(poly) - 1):
        (x1, y1), (x2, y2) = poly[i], poly[i + 1]
        A = 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
        V = np.array([[1, x0, y0], [1, x1, y1], [1, x2, y2]], dtype=float)
        S = V.sum(axis=0)
        M += A / 12.0 * (V.T @ V + np.outer(S, S))
    return M


def _rect(L, B):
    return [(-L / 2, -B / 2), (L / 2, -B / 2), (L / 2, B / 2), (-L / 2, B / 2)]


def _solve_contact(P, ex, ey, L, B):
    """Linear no-tension pressure plane q = a + b x + c y on a rigid L x B rectangle.
    Returns (a, b, c, contact polygon)."""
    rect = _rect(L, B)
    rhs = np.array([P, P * ex, P * ey])
    poly = rect
    coef = np.linalg.solve(_moments(poly), rhs)
    for _ in range(500):
        newpoly = _clip(rect, *coef)
        if len(newpoly) < 3:
            raise ValueError("no contact: resultant outside the footing")
        new = np.linalg.solve(_moments(newpoly), rhs)
        if np.allclose(new, coef, rtol=1e-12, atol=1e-12 * abs(P) / (L * B)):
            coef, poly = new, newpoly
            break
        coef = 0.5 * (coef + new)  # damped fixed point
        poly = newpoly

    # Newton polish on the exact (piecewise-smooth) equilibrium equations
    def resid(cf):
        pg = _clip(rect, *cf)
        return _moments(pg) @ cf - rhs if len(pg) >= 3 else rhs

    from scipy.optimize import fsolve
    sol, info, ier, _msg = fsolve(resid, coef, full_output=True, xtol=1e-13)
    if ier == 1 and np.linalg.norm(resid(sol)) <= 1e-9 * abs(P):
        coef = sol
    if np.linalg.norm(resid(coef)) > 1e-6 * abs(P):
        raise ValueError("no-tension contact solution did not converge")
    return float(coef[0]), float(coef[1]), float(coef[2]), _clip(rect, *coef)


def _poly_area(poly):
    return float(_moments(poly)[0, 0]) if len(poly) >= 3 else 0.0


# ================================ soil pressure ==================================================

@strict(P="lbf", B="ft", L="ft", Mx="lbf*ft", My="lbf*ft", ex="ft", ey="ft")
def footing_pressure(P, B, L, Mx=Q_(0, "lbf*ft"), My=Q_(0, "lbf*ft"), ex=None, ey=None) -> dict:
    """Soil pressure under a rigid rectangular footing B (along y) x L (along x) with a vertical
    load P and moments (no tension, linear pressure; Bowles 5th ed. 4-6, Das 6.x, ACI 336.2R).

    P: total vertical load at footing base (include footing/soil weight if it should count).
    Mx = P ey (about x axis, pressure varies along B); My = P ex (about y axis, varies along L).
    ``ex``/``ey`` may be given directly instead (they then override the moments).
    Returns qmax, qmin (0 under partial contact), corner pressures, contact area and fraction,
    ex, ey, kern check (|ex|/L + |ey|/B <= 1/6), case ('uniform', 'trapezoidal', 'triangular',
    'partial contact (one-way)', 'partial contact (biaxial)'), the pressure-plane coefficients
    and Meyerhof's effective dimensions B' = B - 2|ey|, L' = L - 2|ex| with q' = P/(B'L').
    """
    p = mag(P, "lbf")
    if p <= 0:
        raise ValueError("P must be > 0 (downward)")
    Bf, Lf = mag(B, "ft"), mag(L, "ft")
    exf = mag(ex, "ft") if ex is not None else mag(My, "lbf*ft") / p
    eyf = mag(ey, "ft") if ey is not None else mag(Mx, "lbf*ft") / p
    if abs(exf) >= Lf / 2 or abs(eyf) >= Bf / 2:
        raise ValueError("resultant outside the footing: overturning")
    A = Bf * Lf
    kern_ratio = abs(exf) / Lf + abs(eyf) / Bf
    a, b, c, poly = _solve_contact(p, exf, eyf, Lf, Bf)
    corners = {}
    for nm, (x, y) in {"(+L/2,+B/2)": (Lf / 2, Bf / 2), "(+L/2,-B/2)": (Lf / 2, -Bf / 2),
                       "(-L/2,+B/2)": (-Lf / 2, Bf / 2), "(-L/2,-B/2)": (-Lf / 2, -Bf / 2)}.items():
        corners[nm] = Q_(max(0.0, a + b * x + c * y), "psf")
    qs = [mag(v, "psf") for v in corners.values()]
    Ac = _poly_area(poly)
    full = Ac >= A * (1 - 1e-9)
    if abs(exf) < 1e-12 and abs(eyf) < 1e-12:
        case = "uniform"
    elif full and kern_ratio < 1 / 6 - 1e-9:
        case = "trapezoidal"
    elif full:
        case = "triangular"
    elif abs(eyf) < 1e-12 or abs(exf) < 1e-12:
        case = "partial contact (one-way)"
    else:
        case = "partial contact (biaxial)"
    Bp, Lp = Bf - 2 * abs(eyf), Lf - 2 * abs(exf)
    out = {"qmax": Q_(max(qs), "psf"), "qmin": Q_(min(qs), "psf"), "corners": corners,
           "q_average": Q_(p / A, "psf"), "contact_area": Q_(Ac, "ft**2"),
           "contact_fraction": Ac / A, "full_contact": full, "case": case,
           "ex": Q_(exf, "ft"), "ey": Q_(eyf, "ft"), "kern_ratio": kern_ratio,
           "within_kern": kern_ratio <= 1 / 6 + 1e-12,
           "plane_psf": {"q0": a, "dq_dx_per_ft": b, "dq_dy_per_ft": c},
           "B_eff": Q_(Bp, "ft"), "L_eff": Q_(Lp, "ft"), "q_eff_meyerhof": Q_(p / (Bp * Lp), "psf")}
    if case == "partial contact (one-way)":
        if abs(eyf) < 1e-12:
            out["contact_length"] = Q_(3 * (Lf / 2 - abs(exf)), "ft")
        else:
            out["contact_length"] = Q_(3 * (Bf / 2 - abs(eyf)), "ft")
    return out


@strict(P="lbf", B="ft", L="ft", e="ft")
def footing_pressure_one_way(P, B, L, e) -> dict:
    """Closed-form one-way eccentric pressure (eccentricity e along L), the textbook formulas:
    e <= L/6: qmax,min = P/(BL) (1 +/- 6e/L);  e > L/6: qmax = 2P / (3B(L/2 - e)), contact
    length 3(L/2 - e) (Das, Principles of Foundation Engineering, Eqs for eccentric footings;
    Bowles 4-6)."""
    p, Bf, Lf, ef = mag(P, "lbf"), mag(B, "ft"), mag(L, "ft"), abs(mag(e, "ft"))
    if ef >= Lf / 2:
        raise ValueError("e >= L/2: overturning")
    if ef <= Lf / 6:
        return {"qmax": Q_(p / (Bf * Lf) * (1 + 6 * ef / Lf), "psf"),
                "qmin": Q_(p / (Bf * Lf) * (1 - 6 * ef / Lf), "psf"),
                "contact_length": Q_(Lf, "ft"), "full_contact": True}
    Lc = 3 * (Lf / 2 - ef)
    return {"qmax": Q_(2 * p / (3 * Bf * (Lf / 2 - ef)), "psf"), "qmin": Q_(0, "psf"),
            "contact_length": Q_(Lc, "ft"), "full_contact": False}


# ================================ stability ======================================================

@strict(N="lbf", H="lbf", M_overturning="lbf*ft", M_resisting="lbf*ft", passive="lbf",
        uplift="lbf", W_resist_uplift="lbf", B="ft", L="ft", c_a="psf")
def footing_stability(N, H, B, L, mu: float, M_overturning=Q_(0, "lbf*ft"),
                      M_resisting=None, passive=Q_(0, "lbf"), c_a=Q_(0, "psf"),
                      uplift=Q_(0, "lbf"), W_resist_uplift=None,
                      fs_sliding_req: float = 1.5, fs_overturning_req: float = 1.5,
                      fs_uplift_req: float = 1.5) -> dict:
    """Sliding, overturning and uplift of a footing (e.g. a shear-wall footing) by statics.

    Sliding: FS = (mu N' + c_a A' + Pp) / H, N' = N - uplift (net normal force at the base),
      A' = effective contact area (full B L if c_a = 0 the term vanishes; with c_a the
      Meyerhof effective area is used: (L - 2e) B, e = (M_ot - M_res_about_centre)/N' along L);
      mu = tan(delta) base friction coefficient from the geotechnical report.
    Overturning about the toe (edge at +L/2): FS = M_resisting / M_overturning. If
      ``M_resisting`` is None it is N' L/2 (vertical loads through the centroid).
    Uplift: FS = W_resist_uplift / uplift (W defaults to N).
    Required FS values are inputs (project criteria; typical 1.5 sliding / overturning).
    Also the resultant location from the toe and whether it is in the middle third.
    """
    n = mag(N, "lbf") - mag(uplift, "lbf")
    h = abs(mag(H, "lbf"))
    Lf, Bf = mag(L, "ft"), mag(B, "ft")
    mot = abs(mag(M_overturning, "lbf*ft"))
    mres = n * Lf / 2 if M_resisting is None else mag(M_resisting, "lbf*ft")
    if n <= 0:
        raise ValueError("net normal force <= 0: footing lifts off")
    x_res = (mres - mot) / n  # resultant distance from the toe
    e = Lf / 2 - x_res
    Aeff = max(Lf - 2 * abs(e), 0.0) * Bf
    res_slide = mu * n + mag(c_a, "psf") * Aeff + mag(passive, "lbf")
    fs_s = res_slide / h if h > 0 else math.inf
    fs_o = mres / mot if mot > 0 else math.inf
    up = mag(uplift, "lbf")
    w_up = mag(N, "lbf") if W_resist_uplift is None else mag(W_resist_uplift, "lbf")
    fs_u = w_up / up if up > 0 else math.inf
    return {"FS_sliding": fs_s, "sliding_ok": fs_s >= fs_sliding_req,
            "sliding_resistance": Q_(res_slide, "lbf").to("kip"),
            "FS_overturning": fs_o, "overturning_ok": fs_o >= fs_overturning_req,
            "FS_uplift": fs_u, "uplift_ok": fs_u >= fs_uplift_req,
            "resultant_from_toe": Q_(x_res, "ft"), "e": Q_(e, "ft"),
            "in_middle_third": abs(e) <= Lf / 6 + 1e-12,
            "N_net": Q_(n, "lbf").to("kip")}


# ================================ eccentric footing strength =====================================

def _region_int(a, b, c, L, B, halfplanes):
    """int q, int q x, int q y over (contact) intersect (each half plane (a,b,c) >= 0)."""
    poly = _clip(_rect(L, B), a, b, c)
    for hp in halfplanes:
        poly = _clip(poly, *hp)
        if len(poly) < 3:
            return 0.0, 0.0, 0.0
    v = _moments(poly) @ np.array([a, b, c])
    return float(v[0]), float(v[1]), float(v[2])


@strict(c1="inch", c2="inch", d="inch")
def punching_moment_transfer_section(c1, c2, d, location: str = "interior") -> dict:
    """Properties of the two-way critical section for eccentric shear (ACI 318-19 8.4.4.2,
    R8.4.4.2.3; 8.4.2.2.2 for gamma_f).

    c1: column side in the direction of the moment (perpendicular to the free edge for an edge
    column); c2: the other side. b1 = c1 + d (interior) or c1 + d/2 (edge); b2 = c2 + d.
    gamma_f = 1 / (1 + (2/3) sqrt(b1/b2)), gamma_v = 1 - gamma_f.
    Interior: Jc = 2[b1 d^3/12 + d b1^3/12] + 2 b2 d (b1/2)^2, cAB = cCD = b1/2.
    Edge (3 sides, moment perpendicular to the edge): the centroid lies
    cAB = b1^2 / (2 b1 + b2) from the inner face (the side parallel to the edge) and
    cCD = b1 - cAB from the free-edge ends of the legs;
    Jc = 2[b1 d^3/12 + d b1^3/12 + b1 d (b1/2 - cAB)^2] + b2 d cAB^2.
    Returns b1, b2, bo, Ac = bo d, Jc, cAB, cCD, gamma_f, gamma_v.
    """
    a, bb, dd = mag(c1, "inch"), mag(c2, "inch"), mag(d, "inch")
    b2 = bb + dd
    if location == "interior":
        b1 = a + dd
        bo = 2 * (b1 + b2)
        cab = ccd = b1 / 2
        J = 2 * (b1 * dd**3 / 12 + dd * b1**3 / 12) + 2 * b2 * dd * (b1 / 2) ** 2
    elif location == "edge":
        b1 = a + dd / 2
        bo = 2 * b1 + b2
        cab = b1**2 / (2 * b1 + b2)
        ccd = b1 - cab
        J = 2 * (b1 * dd**3 / 12 + dd * b1**3 / 12 + b1 * dd * (b1 / 2 - cab) ** 2) + b2 * dd * cab**2
    else:
        raise ValueError("location must be 'interior' or 'edge'")
    gf = 1.0 / (1.0 + (2.0 / 3.0) * math.sqrt(b1 / b2))
    return {"b1": Q_(b1, "inch"), "b2": Q_(b2, "inch"), "bo": Q_(bo, "inch"),
            "Ac": Q_(bo * dd, "inch**2"), "Jc": Q_(J, "inch**4"), "cAB": Q_(cab, "inch"),
            "cCD": Q_(ccd, "inch"), "gamma_f": gf, "gamma_v": 1 - gf}


@strict(Vu="lbf", Msc="lbf*inch", c1="inch", c2="inch", d="inch")
def punching_stress_moment_transfer(Vu, Msc, c1, c2, d, location: str = "interior") -> dict:
    """Two-way shear stress with unbalanced moment transfer (ACI 318-19 8.4.4.2.2,
    R8.4.4.2.3): vu = Vu/Ac +/- gamma_v Msc c / Jc at faces AB and CD.

    Vu: net factored shear on the critical section (column load less the soil reaction inside
    the section). Msc: factored unbalanced moment about the centroid of the critical section
    (for a footing, the column moment plus Pu times the column offset from the section centroid,
    less the moment of the soil reaction inside the section). Section from
    ``punching_moment_transfer_section``. Returns vu at AB and CD and the larger (vu_max), which
    is compared with phi vc (``concrete.two_way_shear_vc``)."""
    s = punching_moment_transfer_section(c1, c2, d, location)
    v0 = mag(Vu, "lbf") / mag(s["Ac"], "inch**2")
    m = abs(mag(Msc, "lbf*inch"))
    J = mag(s["Jc"], "inch**4")
    vab = v0 + s["gamma_v"] * m * mag(s["cAB"], "inch") / J
    vcd = v0 + s["gamma_v"] * m * mag(s["cCD"], "inch") / J
    return {**s, "vu_direct": Q_(v0, "psi"), "vu_AB": Q_(vab, "psi"), "vu_CD": Q_(vcd, "psi"),
            "vu_max": Q_(max(vab, vcd), "psi")}


@strict(Pu="lbf", B="ft", L="ft", c1="inch", c2="inch", d="inch", Mux="lbf*ft", Muy="lbf*ft")
def eccentric_footing_forces(Pu, B, L, c1, c2, d, Mux=Q_(0, "lbf*ft"), Muy=Q_(0, "lbf*ft")) -> dict:
    """Factored section forces in an isolated footing with a concentric column carrying Pu and
    moments Mux (about x, varies along B) and Muy (about y, varies along L), using the linear
    no-tension factored net soil pressure (``footing_pressure`` on Pu; footing and overburden
    weight excluded as for concentric footings).

    c1: column side along L (x); c2: along B (y). For each of the four column faces:
    Mu at the face (13.2.7.1) = integral of q (distance beyond face) over the projecting part,
    Vu one-way at d from the face (13.2.7.2 / 7.4.3.2) = integral of q beyond the section.
    Two-way at d/2 (22.6.4.1): Vu = Pu - soil reaction inside the section; the unbalanced
    moments about the section centroid Msc = Mu - moment of that soil reaction (for
    ``punching_stress_moment_transfer``, gamma_v Msc per 8.4.4.2).
    Worst face per direction is reported for design with ``concrete.required_flexural_steel``
    and ``concrete.one_way_shear_vc`` (width = full footing width).
    """
    pu = mag(Pu, "lbf")
    Lf, Bf = mag(L, "ft"), mag(B, "ft")
    a1, a2, dd = mag(c1, "ft"), mag(c2, "ft"), mag(d, "ft")
    ex = mag(Muy, "lbf*ft") / pu
    ey = mag(Mux, "lbf*ft") / pu
    pr = footing_pressure(Q_(pu, "lbf"), Q_(Bf, "ft"), Q_(Lf, "ft"), ex=Q_(ex, "ft"), ey=Q_(ey, "ft"))
    a, b, c = (pr["plane_psf"]["q0"], pr["plane_psf"]["dq_dx_per_ft"], pr["plane_psf"]["dq_dy_per_ft"])
    faces = {}
    # +x face: region x >= a1/2  -> half-plane (-a1/2) + 1*x >= 0
    for nm, (hp_face, hp_d, arm_sign, axis) in {
        "+L": ((-a1 / 2, 1, 0), (-(a1 / 2 + dd), 1, 0), 1, "x"),
        "-L": ((-a1 / 2, -1, 0), (-(a1 / 2 + dd), -1, 0), -1, "x"),
        "+B": ((-a2 / 2, 0, 1), (-(a2 / 2 + dd), 0, 1), 1, "y"),
        "-B": ((-a2 / 2, 0, -1), (-(a2 / 2 + dd), 0, -1), -1, "y"),
    }.items():
        F, Fx, Fy = _region_int(a, b, c, Lf, Bf, [hp_face])
        face_pos = a1 / 2 if axis == "x" else a2 / 2
        first = Fx if axis == "x" else Fy
        M = arm_sign * first - face_pos * F  # int q (s - face) over the projection
        V, _, _ = _region_int(a, b, c, Lf, Bf, [hp_d])
        faces[nm] = {"Mu": Q_(M, "lbf*ft").to("kip*ft"), "Vu_one_way": Q_(V, "lbf").to("kip")}
    # two-way: inside the rectangle |x| <= (a1+d)/2, |y| <= (a2+d)/2
    hx, hy = (a1 + dd) / 2, (a2 + dd) / 2
    Fin, Fxin, Fyin = _region_int(a, b, c, Lf, Bf, [(hx, -1, 0), (hx, 1, 0), (hy, 0, -1), (hy, 0, 1)])
    Vu2 = pu - Fin
    Msc_y = mag(Muy, "lbf*ft") - Fxin  # about y axis (varies along L); section centroid at 0
    Msc_x = mag(Mux, "lbf*ft") - Fyin
    worstL = max(("+L", "-L"), key=lambda k: faces[k]["Mu"])
    worstB = max(("+B", "-B"), key=lambda k: faces[k]["Mu"])
    return {"pressure": pr, "faces": faces,
            "Mu_L_direction": faces[worstL]["Mu"], "Mu_B_direction": faces[worstB]["Mu"],
            "Vu_one_way_L": max(faces["+L"]["Vu_one_way"], faces["-L"]["Vu_one_way"]),
            "Vu_one_way_B": max(faces["+B"]["Vu_one_way"], faces["-B"]["Vu_one_way"]),
            "two_way": {"Vu": Q_(Vu2, "lbf").to("kip"),
                        "soil_reaction_inside": Q_(Fin, "lbf").to("kip"),
                        "Msc_about_y": Q_(Msc_y, "lbf*ft").to("kip*ft"),
                        "Msc_about_x": Q_(Msc_x, "lbf*ft").to("kip*ft")}}


@strict(P_service="lbf", Pu="lbf", B="ft", L="ft", h="inch", c1="inch", c2="inch", fc="psi",
        fy="psi", qa="psf", Mx_service="lbf*ft", My_service="lbf*ft", Mux="lbf*ft",
        Muy="lbf*ft", cover="inch")
def check_eccentric_footing(P_service, Pu, B, L, h, c1, c2, fc, qa, fy=Q_(60, "ksi"),
                            Mx_service=Q_(0, "lbf*ft"), My_service=Q_(0, "lbf*ft"),
                            Mux=Q_(0, "lbf*ft"), Muy=Q_(0, "lbf*ft"), cover=Q_(3, "inch"),
                            bar_size: int = 8, lam: float = 1.0,
                            neglect_size_effect: bool = True, one_way_method: str = "c",
                            require_full_contact: bool = False) -> dict:
    """Check a rectangular spread footing B x L x h under a column with axial load and
    (bi)axial moment (ACI 318-19 Ch 13, 22.5, 22.6, 8.4.4.2; soil pressure by the rigid method).

    Service: qmax from ``footing_pressure(P_service, Mx_service, My_service)`` <= qa (pass
    P_service and qa on the same basis: gross with footing weight, or net); contact check.
    Strength: section forces from ``eccentric_footing_forces``; depth d_L = h - cover - db/2
    (bars along L, bottom layer), d_B = d_L - db; d_avg for two-way.
    Flexure: As = max(As,req, As,min) per direction (``required_flexural_steel``);
    one-way shear Vu <= phi Vc (Table 22.5.5.1 ``one_way_method``, rho_w from As);
    two-way: vu = Vu/(bo d) + gamma_v |Msc| c / Jc for each moment axis (summed for biaxial,
    as in R8.4.4.2.3) <= phi vc (Table 22.6.5.2, interior column).
    """
    db = _c.BARS[bar_size][0]
    hh, cv = mag(h, "inch"), mag(cover, "inch")
    dL = hh - cv - db / 2
    dB = dL - db
    d2 = 0.5 * (dL + dB)
    serv = footing_pressure(P_service, B, L, Mx_service, My_service)
    qok = mag(serv["qmax"], "psf") <= mag(qa, "psf") * (1 + 1e-9)
    fr = eccentric_footing_forces(Pu, B, L, c1, c2, Q_(d2, "inch"), Mux, Muy)
    res = {"service_pressure": serv, "bearing_ok": qok,
           "contact_ok": serv["full_contact"] or not require_full_contact,
           "d_L": Q_(dL, "inch"), "d_B": Q_(dB, "inch"), "forces": fr}
    for key, width, dd, Mu in (("L_bars", B, dL, fr["Mu_L_direction"]),
                               ("B_bars", L, dB, fr["Mu_B_direction"])):
        # each direction's one-way shear at d computed with that direction's depth
        fl = _c.required_flexural_steel(Mu, width, Q_(dd, "inch"), fc, fy, h=h)
        bw = mag(width, "inch")
        rho = mag(fl["As"], "inch**2") / (bw * dd)
        fdir = eccentric_footing_forces(Pu, B, L, c1, c2, Q_(dd, "inch"), Mux, Muy)
        Vu = fdir["Vu_one_way_L"] if key == "L_bars" else fdir["Vu_one_way_B"]
        ow = _c.one_way_shear_vc(fc, width, Q_(dd, "inch"), rho, lam,
                                 neglect_size_effect=neglect_size_effect, method=one_way_method)
        res[key] = {"Mu": Mu, "d": Q_(dd, "inch"), "As_req": fl["As_req"], "As_min": fl["As_min"],
                    "As": fl["As"], "Vu": Vu, "phiVc": ow["phiVc"],
                    "one_way_ok": Vu <= ow["phiVc"]}
    tw = _c.two_way_shear_vc(fc, c1, c2, Q_(d2, "inch"), "interior", lam, neglect_size_effect)
    sx = punching_stress_moment_transfer(fr["two_way"]["Vu"], fr["two_way"]["Msc_about_y"],
                                         c1, c2, Q_(d2, "inch"))
    sy = punching_stress_moment_transfer(fr["two_way"]["Vu"], fr["two_way"]["Msc_about_x"],
                                         c2, c1, Q_(d2, "inch"))
    vu = (mag(sx["vu_direct"], "psi") + mag(sx["vu_max"], "psi") - mag(sx["vu_direct"], "psi")
          + mag(sy["vu_max"], "psi") - mag(sy["vu_direct"], "psi"))
    res["two_way"] = {"Vu": fr["two_way"]["Vu"], "vu": Q_(vu, "psi"), "phi_vc": tw["phi_vc"],
                      "gamma_v_L": sx["gamma_v"], "gamma_v_B": sy["gamma_v"],
                      "ok": vu <= mag(tw["phi_vc"], "psi")}
    res["strength_ok"] = (res["two_way"]["ok"] and res["L_bars"]["one_way_ok"]
                          and res["B_bars"]["one_way_ok"])
    return res


# ================================ combined footing ===============================================

@strict(P1="lbf", P2="lbf", spacing="ft", qa_net="psf", x1="ft", L="ft", B="ft")
def combined_footing_size(P1, P2, spacing, qa_net, x1, L=None, B=None) -> dict:
    """Plan size of a combined footing for two columns so the soil pressure is uniform under the
    service loads (resultant at the footing centroid; Bowles 5th ed. 10-3/10-4, Das 8.x).

    x1: distance from the end of the footing at column 1 (e.g. the property line) to the centre
    of column 1; column 2 is ``spacing`` further along. Resultant from column 1:
    xr = P2 spacing / (P1 + P2).
    Rectangular (``L`` None): L = 2 (x1 + xr), B = (P1 + P2) / (qa_net L).
    Trapezoidal (``L`` given, both ends fixed): width B1 at the column-1 end and B2 at the other
    end from A = (P1+P2)/qa_net = (B1 + B2) L/2 and centroid xbar = x1 + xr =
    L (B1 + 2 B2) / (3 (B1 + B2)); valid for L/3 < xbar < 2L/3.
    With ``B`` given (rectangular), L is still set by the resultant and the uniform pressure
    is reported.
    qa_net: allowable net pressure (gross allowable less footing and overburden weight).
    """
    p1, p2 = mag(P1, "lbf"), mag(P2, "lbf")
    S = mag(spacing, "ft")
    q = mag(qa_net, "psf")
    x1f = mag(x1, "ft")
    P = p1 + p2
    xr = p2 * S / P
    xbar = x1f + xr
    A = P / q
    if L is None:
        Lf = 2 * xbar
        if B is None:
            Bf = A / Lf
        else:
            Bf = mag(B, "ft")
        return {"shape": "rectangular", "L": Q_(Lf, "ft"), "B": Q_(Bf, "ft"),
                "A_req": Q_(A, "ft**2"), "resultant_from_col1": Q_(xr, "ft"),
                "resultant_from_end": Q_(xbar, "ft"), "overhang_end2": Q_(Lf - x1f - S, "ft"),
                "q_service": Q_(P / (Bf * Lf), "psf")}
    Lf = mag(L, "ft")
    if not (Lf / 3 < xbar < 2 * Lf / 3):
        raise ValueError("resultant outside the middle third of L: no trapezoid exists")
    Ssum = 2 * A / Lf
    B2 = 3 * xbar * Ssum / Lf - Ssum
    B1 = Ssum - B2
    return {"shape": "trapezoidal", "L": Q_(Lf, "ft"), "B1": Q_(B1, "ft"), "B2": Q_(B2, "ft"),
            "A_req": Q_(A, "ft**2"), "resultant_from_col1": Q_(xr, "ft"),
            "resultant_from_end": Q_(xbar, "ft"), "q_service": Q_(q, "psf")}


@strict(P1u="lbf", P2u="lbf", x1="ft", x2="ft", L="ft", c1="inch", c2="inch", d="inch")
def combined_footing_forces(P1u, P2u, x1, x2, L, c1, c2, d=None, n: int = 401) -> dict:
    """Shear and moment along a rectangular combined footing treated as a beam on a linear
    (rigid) soil reaction under factored column loads (ACI 318-19 13.2.7, 13.3.4).

    x1, x2: column centres from the left end; c1, c2: column sizes along the footing.
    Soil line load w(x) = w0 + w1 (x - L/2) from vertical and moment equilibrium (uniform when
    the factored resultant is at mid-length). Column loads are point loads (moment at faces and
    shear at sections beyond the faces are unaffected).
    Sign: M > 0 sagging (tension at the bottom), V = sum of forces left of the section, up +.
    Returns the max negative moment (between columns, at zero shear) and its location, the
    moments at the column faces, the max positive moment outside the column footprints
    (critical sections at the faces), the centreline moments, shears at d from each inner/outer
    face (when ``d`` given and the face is not at the footing end), and the sampled diagram.
    """
    p1, p2 = mag(P1u, "lbf"), mag(P2u, "lbf")
    a, b, Lf = mag(x1, "ft"), mag(x2, "ft"), mag(L, "ft")
    if not 0 <= a < b <= Lf:
        raise ValueError("need 0 <= x1 < x2 <= L")
    P = p1 + p2
    xr = (p1 * a + p2 * b) / P
    w0 = P / Lf
    w1 = 12 * P * (xr - Lf / 2) / Lf**3
    if w0 - abs(w1) * Lf / 2 < -1e-9 * w0:
        raise ValueError("resultant outside the middle third: soil reaction would be tensile")

    def W(x):  # integral of w from 0 to x
        return w0 * x + w1 * (x * x / 2 - Lf * x / 2)

    def Mw(x):  # integral of w(s) (x - s) ds, 0..x
        return w0 * x * x / 2 + w1 * (x**3 / 6 - Lf * x * x / 4)

    def V(x):
        return W(x) - (p1 if x > a else 0) - (p2 if x > b else 0)

    def M(x):
        return Mw(x) - p1 * max(0.0, x - a) - p2 * max(0.0, x - b)

    # zero shear between columns: W(x) = p1
    from scipy.optimize import brentq
    xs = brentq(lambda x: W(x) - p1, a, b) if (W(a) - p1) * (W(b) - p1) <= 0 else None
    c1f, c2f = mag(c1, "ft"), mag(c2, "ft")
    faces = {"col1_left": a - c1f / 2, "col1_right": a + c1f / 2,
             "col2_left": b - c2f / 2, "col2_right": b + c2f / 2}
    out = {"w0": Q_(w0, "lbf/ft").to("kip/ft"), "w1": Q_(w1, "lbf/ft**2").to("kip/ft**2"),
           "resultant_from_left": Q_(xr, "ft"),
           "M_faces": {k: Q_(M(max(0.0, min(Lf, x))), "lbf*ft").to("kip*ft") for k, x in faces.items()}}
    if xs is not None:
        out["x_zero_shear"] = Q_(xs, "ft")
        out["M_neg_max"] = Q_(M(xs), "lbf*ft").to("kip*ft")
    grid = np.linspace(0, Lf, n)
    Ms = np.array([M(x) for x in grid])
    Vs = np.array([V(x) for x in grid])
    face_m = [M(max(0.0, min(Lf, x))) for x in faces.values()]
    outside = [(a - c1f / 2, a + c1f / 2), (b - c2f / 2, b + c2f / 2)]
    Ms_out = [m for x, m in zip(grid, Ms) if not any(lo < x < hi for lo, hi in outside)]
    # design positive moment: outside the column footprints (critical section at the face,
    # 13.2.7.1); the centreline value under a point load is reported separately
    out["M_pos_max"] = Q_(max(max(Ms_out), max(face_m), 0.0), "lbf*ft").to("kip*ft")
    out["M_at_centrelines"] = {"col1": Q_(M(a), "lbf*ft").to("kip*ft"),
                               "col2": Q_(M(b), "lbf*ft").to("kip*ft")}
    out["diagram"] = {"x": Q_(grid, "ft"), "V": Q_(Vs, "lbf").to("kip"), "M": Q_(Ms, "lbf*ft").to("kip*ft")}
    if d is not None:
        dd = mag(d, "ft")
        sec = {}
        for k, x in faces.items():
            xsct = x - dd if k.endswith("left") else x + dd
            if 0 < x < Lf and 0 < xsct < Lf:
                sec[k] = Q_(abs(V(xsct)), "lbf").to("kip")
        out["Vu_at_d"] = sec
        out["Vu_at_d_max"] = max(sec.values()) if sec else Q_(0, "kip")
    return out


@strict(P1u="lbf", P2u="lbf", x1="ft", x2="ft", L="ft", B="ft", h="inch", c1="inch",
        c2="inch", c1t="inch", c2t="inch", fc="psi", fy="psi", cover="inch")
def check_combined_footing(P1u, P2u, x1, x2, L, B, h, c1, c2, fc, fy=Q_(60, "ksi"),
                           c1t=None, c2t=None, cover=Q_(3, "inch"), bar_size: int = 8,
                           lam: float = 1.0, neglect_size_effect: bool = True,
                           one_way_method: str = "c", subtract_soil_in_punching: bool = True) -> dict:
    """Strength checks of a rectangular combined footing (ACI 318-19 Ch 13, 22.5, 22.6,
    8.4.4.2) for a given thickness h, using ``combined_footing_forces``.

    c1, c2: column sizes along L; c1t, c2t: sizes across (default square).
    d = h - cover - db/2 (longitudinal bars; the transverse bars are assumed in the other
    layer and use d - db). Longitudinal: top steel for the max negative moment, bottom steel
    for the max positive moment (As,min 0.0018 B h each, Table 24.4.3.2); one-way shear at d
    from the column faces (full width B). Two-way at each column (22.6.4.1): a column whose
    outer face is within d/2 of the footing end is an edge column (3-sided section) and the
    unbalanced moment Msc = Pu (x_centroid - x_col) - soil inside x (x_centroid - x_soil) is
    transferred by eccentric shear (gamma_v, Jc, 8.4.4.2.3); vu = Vu/(bo d) + gamma_v Msc c/Jc.
    Interior columns: Vu = Pu - soil inside (if ``subtract_soil_in_punching``).
    Transverse: each column's load spread over B; Mu = (Pu/B)(B - ct)^2/8 over a band
    of the column width plus d/2 each side (plus d/2 on one side only for an edge column), a
    common practice (Wight 7th ed. 15-6) and not a code requirement.
    """
    db = _c.BARS[bar_size][0]
    hh, cv = mag(h, "inch"), mag(cover, "inch")
    d = hh - cv - db / 2
    dt = d - db
    Bf, Lf = mag(B, "ft"), mag(L, "ft")
    fr = combined_footing_forces(P1u, P2u, x1, x2, L, c1, c2, Q_(d, "inch"))
    Bin = Bf * 12
    out = {"d": Q_(d, "inch"), "forces": fr}
    if "M_neg_max" in fr and fr["M_neg_max"].magnitude < 0:
        out["top_steel"] = _c.required_flexural_steel(-fr["M_neg_max"], Q_(Bin, "inch"), Q_(d, "inch"),
                                                      fc, fy, h=h)
    if fr["M_pos_max"].magnitude > 0:
        out["bottom_steel"] = _c.required_flexural_steel(fr["M_pos_max"], Q_(Bin, "inch"), Q_(d, "inch"),
                                                         fc, fy, h=h)
    rho = mag(out["top_steel"]["As"], "inch**2") / (Bin * d) if "top_steel" in out else 0.0018
    ow = _c.one_way_shear_vc(fc, Q_(Bin, "inch"), Q_(d, "inch"), rho, lam,
                             neglect_size_effect=neglect_size_effect, method=one_way_method)
    out["one_way"] = {"Vu": fr["Vu_at_d_max"], "phiVc": ow["phiVc"], "ok": fr["Vu_at_d_max"] <= ow["phiVc"]}
    w0 = mag(fr["w0"], "lbf/ft")
    w1 = mag(fr["w1"], "lbf/ft**2")
    cols = []
    ok_all = out["one_way"]["ok"]
    for Pu, xc, cl, ct in ((P1u, x1, c1, c1t or c1), (P2u, x2, c2, c2t or c2)):
        pu = mag(Pu, "lbf")
        xcf, clf, ctf = mag(xc, "ft"), mag(cl, "inch"), mag(ct, "inch")
        dft = d / 12
        left_edge = xcf - clf / 24 - dft / 2 <= 0
        right_edge = xcf + clf / 24 + dft / 2 >= Lf
        loc = "edge" if (left_edge or right_edge) else "interior"
        if loc == "edge":
            b1 = clf + d / 2
            if left_edge:
                x0, x1s = 0.0, (b1 / 12)
            else:
                x0, x1s = Lf - b1 / 12, Lf
        else:
            x0, x1s = xcf - (clf + d) / 24, xcf + (clf + d) / 24
        wid = (ctf + d) / 12
        # soil inside the section: int q dA over x0..x1s, width wid
        Fin = wid * (w0 - w1 * Lf / 2) / Bf * (x1s - x0) + wid * w1 / Bf * (x1s**2 - x0**2) / 2
        Fin_x = (wid * (w0 - w1 * Lf / 2) / Bf * (x1s**2 - x0**2) / 2
                 + wid * w1 / Bf * (x1s**3 - x0**3) / 3)
        if not subtract_soil_in_punching:
            Fin = Fin_x = 0.0
        Vu = pu - Fin
        sec = punching_moment_transfer_section(Q_(clf, "inch"), Q_(ctf, "inch"), Q_(d, "inch"), loc)
        if loc == "edge":
            xbar_in = mag(sec["cCD"], "inch")
            xcen = (xbar_in / 12) if left_edge else Lf - xbar_in / 12
            Msc = pu * (xcen - xcf) - (Fin * xcen - Fin_x)
            st = punching_stress_moment_transfer(Q_(Vu, "lbf"), Q_(Msc, "lbf*ft"), Q_(clf, "inch"),
                                                 Q_(ctf, "inch"), Q_(d, "inch"), "edge")
            vu = st["vu_max"]
        else:
            Msc = 0.0
            vu = Q_(Vu / (mag(sec["bo"], "inch") * d), "psi")
        tw = _c.two_way_shear_vc(fc, Q_(clf, "inch"), Q_(ctf, "inch"), Q_(d, "inch"), loc, lam,
                                 neglect_size_effect)
        # transverse band
        band = clf + (d / 2 if loc == "edge" else d)
        cant = (Bin - ctf) / 2
        Mt = pu / Bin * cant**2 / 2
        tfl = _c.required_flexural_steel(Q_(Mt, "lbf*inch"), Q_(band, "inch"), Q_(dt, "inch"),
                                         fc, fy, h=h)
        okc = vu <= tw["phi_vc"]
        ok_all = ok_all and okc
        cols.append({"location": loc, "Vu": Q_(Vu, "lbf").to("kip"),
                     "Msc": Q_(Msc, "lbf*ft").to("kip*ft"), "bo": sec["bo"],
                     "gamma_v": sec["gamma_v"], "Jc": sec["Jc"], "vu": vu,
                     "phi_vc": tw["phi_vc"], "two_way_ok": okc,
                     "transverse": {"band_width": Q_(band, "inch"), "Mu": Q_(Mt, "lbf*inch").to("kip*ft"),
                                    "As": tfl["As"], "As_req": tfl["As_req"], "d": Q_(dt, "inch")}})
    out["columns"] = cols
    out["strength_ok"] = ok_all
    return out


# ================================ strap footing ==================================================

@strict(P1="lbf", P2="lbf", spacing="ft", qa_net="psf", L1="ft", edge_to_col1="ft")
def strap_footing(P1, P2, spacing, qa_net, L1, edge_to_col1) -> dict:
    """Strap (cantilever) footing: exterior footing at a property line tied by a rigid strap
    beam to an interior footing (Bowles 5th ed. 10-6; Das 8.x). Statics with the strap carrying
    no soil reaction:

      e  = L1/2 - edge_to_col1 (exterior footing centre to column-1 centre),
      R1 = P1 S / (S - e)  (moment about the interior column),  R2 = P1 + P2 - R1,
      B1 = R1 / (qa_net L1)  (L1 along the strap, B1 across),
      interior footing square: side = sqrt(R2 / qa_net),
      strap + exterior footing as one beam from the edge (line reaction w = R1/L1 over L1):
      shear V = R1 - P1 in the strap (constant between footings); the maximum (hogging)
      moment is at zero shear x0 = P1/w from the edge: M = -P1 (x0/2 - edge_to_col1);
      the moment at the inner edge of the exterior footing is also reported; M = 0 at the
      interior column (statics check).
    Service loads give the sizes; call again with factored loads for strap design forces.
    """
    p1, p2 = mag(P1, "lbf"), mag(P2, "lbf")
    S, q = mag(spacing, "ft"), mag(qa_net, "psf")
    L1f, a = mag(L1, "ft"), mag(edge_to_col1, "ft")
    e = L1f / 2 - a
    if e <= 0 or e >= S:
        raise ValueError("need 0 < e < spacing")
    R1 = p1 * S / (S - e)
    R2 = p1 + p2 - R1
    if R2 <= 0:
        raise ValueError("interior column cannot balance the strap (R2 <= 0)")
    B1 = R1 / (q * L1f)
    side2 = math.sqrt(R2 / q)
    w = R1 / L1f  # line reaction under the exterior footing
    x0 = p1 / w  # zero-shear point from the edge (if beyond column 1)
    M_ext = w * x0**2 / 2 - p1 * (x0 - a) if x0 > a else 0.0
    M_edge = w * L1f**2 / 2 - p1 * (L1f - a)  # at the inner edge of exterior footing
    return {"e": Q_(e, "ft"), "R1": Q_(R1, "lbf").to("kip"), "R2": Q_(R2, "lbf").to("kip"),
            "B1": Q_(B1, "ft"), "L1": Q_(L1f, "ft"), "interior_side": Q_(side2, "ft"),
            "strap_shear": Q_(R1 - p1, "lbf").to("kip"),
            "strap_M_max": Q_(min(M_ext, M_edge), "lbf*ft").to("kip*ft"),
            "x_zero_shear_from_edge": Q_(x0, "ft"),
            "strap_M_at_ext_edge": Q_(M_edge, "lbf*ft").to("kip*ft")}
