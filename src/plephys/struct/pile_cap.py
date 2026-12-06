"""Pile caps: pile reactions under eccentric load, ACI 318-19 sectional checks (13.4.2) and a
strut-and-tie model (Ch 23).

Coordinates: the origin is at the column centre, with x and y in plan. Mx is about the x-axis,
so reactions vary with y. My is about the y-axis, so reactions vary with x. Positive values
load the +y / +x piles.

Sectional method (ACI 318-19 13.4.2):
* 13.4.2.1: d of the bottom reinforcement >= 12 in;
* 13.4.2.2: pile reactions are concentrated at the pile centroids;
* 13.4.2.3: one-way (22.5) and two-way (22.6) shear unless designed by strut-and-tie;
* 13.4.2.5: a pile whose centre is dp/2 or more outside the critical section counts fully. One
  dp/2 or more inside counts zero. Between those, the fraction is linear.
Flexure is taken at the column face (13.2.7.1) as the sum of R_i times the lever arm for the
piles beyond the face.

Strut-and-tie (13.2.6.3 permits Ch 23): ties at the level of the pile heads, struts from the
column node to each pile. ``pile_cap_stm`` reports the strut and tie forces and the 23.4 / 23.9
stress checks. Its beta factors are inputs because the code tables depend on the detailing.
"""

from __future__ import annotations

import math

import numpy as np

from ..units import Q_, mag, strict
from . import concrete as _c


def _xy(piles):
    out = []
    for i, p in enumerate(piles):
        if len(p) != 2:
            raise ValueError(f"piles[{i}] must be (x, y)")
        out.append((mag(p[0], "inch"), mag(p[1], "inch")))
    return np.array(out, dtype=float)


@strict(P="lbf", Mx="lbf*ft", My="lbf*ft", W_cap="lbf")
def pile_reactions(P, piles, Mx=Q_(0, "lbf*ft"), My=Q_(0, "lbf*ft"), W_cap=Q_(0, "lbf")) -> dict:
    """Pile reactions under a rigid cap with vertical load and biaxial moment: R_i = a + b x_i
    + c y_i from the three equilibrium equations (sum R = P + W, sum R x = My, sum R y = Mx),
    which reduces to the familiar R_i = P/n + My x_i / sum x^2 + Mx y_i / sum y^2 when the
    group is doubly symmetric about the origin (Bowles 5th ed. 18-11; CRSI Design Handbook).

    piles: list of (x, y) with units, measured from the column centre (the point where P,
    Mx, My act). W_cap: cap + soil weight, applied at the pile-group centroid.
    Returns the reactions, max / min (negative = tension / uplift), and the elastic group
    properties.
    """
    xy = _xy(piles)
    n = len(xy)
    if n < 1:
        raise ValueError("no piles")
    p, w = mag(P, "lbf"), mag(W_cap, "lbf")
    mx, my = mag(Mx, "lbf*inch"), mag(My, "lbf*inch")
    xc, yc = xy[:, 0].mean(), xy[:, 1].mean()
    A = np.column_stack([np.ones(n), xy[:, 0], xy[:, 1]])
    rhs = np.array([p + w, my + w * xc, mx + w * yc])
    G = A.T @ A
    if n < 3 or np.linalg.matrix_rank(G) < 3:
        # collinear / fewer than 3 piles: least-norm solution (the moment about the pile line
        # must be resisted otherwise)
        coef = np.linalg.lstsq(G, rhs, rcond=None)[0]
    else:
        coef = np.linalg.solve(G, rhs)
    R = A @ coef
    return {"R": Q_(R, "lbf").to("kip"), "R_max": Q_(R.max(), "lbf").to("kip"),
            "R_min": Q_(R.min(), "lbf").to("kip"), "uplift": bool(R.min() < 0),
            "n": n, "group_centroid": (Q_(xc, "inch"), Q_(yc, "inch")),
            "sum_x2": Q_(float(((xy[:, 0] - xc) ** 2).sum()), "inch**2"),
            "sum_y2": Q_(float(((xy[:, 1] - yc) ** 2).sum()), "inch**2")}


@strict(dist_outside="inch", dp="inch")
def pile_shear_fraction(dist_outside, dp) -> float:
    """Fraction of a pile reaction producing shear on a section (ACI 318-19 13.4.2.5):
    centre >= dp/2 outside -> 1; >= dp/2 inside -> 0; linear between.
    dist_outside: signed distance of the pile centre outside the section (negative = inside)."""
    s, D = mag(dist_outside, "inch"), mag(dp, "inch")
    return float(min(1.0, max(0.0, (s + D / 2) / D)))


def _rect_signed_dist(x, y, hx, hy):
    """Signed distance outside the rectangle |x|<=hx, |y|<=hy (Chebyshev-like: distance to the
    nearest side, negative inside), used for the 13.4.2.5 pile position."""
    dx, dy = abs(x) - hx, abs(y) - hy
    if dx <= 0 and dy <= 0:
        return max(dx, dy)
    return math.hypot(max(dx, 0.0), max(dy, 0.0))


@strict(Pu="lbf", c1="inch", c2="inch", Lx="inch", Ly="inch", h="inch", d="inch", dp="inch",
        fc="psi", fy="psi", Mux="lbf*ft", Muy="lbf*ft", W_cap_u="lbf")
def check_pile_cap(Pu, piles, c1, c2, Lx, Ly, d, dp, fc, fy=Q_(60, "ksi"), h=None,
                   Mux=Q_(0, "lbf*ft"), Muy=Q_(0, "lbf*ft"), W_cap_u=Q_(0, "lbf"),
                   reactions=None, lam: float = 1.0, one_way_method: str = "a",
                   neglect_size_effect: bool = False, rho_w=None) -> dict:
    """Sectional design checks of a rectangular pile cap Lx x Ly on piles of diameter dp under a
    column c1 (along x) x c2 (along y) at the cap centre (ACI 318-19 13.4.2, 22.5, 22.6).

    Pile reactions: ``reactions`` (list with force units) if given, else ``pile_reactions(Pu,
    piles, Mux, Muy)`` (factored; W_cap_u excluded from shear/moment by default because
    the cap weight is directly over the piles - pass W_cap_u to include it).
    Two-way at the column (22.6.4.1, section at d/2): Vu = sum R_i f_i with f_i from 13.4.2.5
    (signed distance of the pile centre outside the critical rectangle); vc per Table 22.6.5.2.
    One-way at d from each column face (22.5, critical section full cap width): Vu = sum R_i f_i.
    ``one_way_method`` 'a' (2 lambda sqrt(fc') bw d, as in most pile cap examples) or 'c'.
    Two-way at each pile (bo = pi (dp + d) for an interior pile; for a corner pile whose
    perimeter is cut by two edges bo = pi (dp + d)/4 + ex + ey, ex/ey = pile centre to the cap
    edges - the CRSI / StructurePoint simplification; edge piles pi (dp + d)/2 + 2 e).
    Flexure at each column face (13.2.7.1): Mu = sum over piles beyond the face of R_i x
    (distance from face), with full reaction; As per ``concrete.required_flexural_steel`` with
    As,min = 0.0018 b h (when h given). d >= 12 in (13.4.2.1).
    lambda_s: the size effect is applied by default (pile caps are not listed in 13.2.6.2);
    pass ``neglect_size_effect=True`` to follow an example that ignores it.
    """
    xy = _xy(piles)
    if reactions is not None:
        R = np.array([mag(r, "lbf") for r in reactions], dtype=float)
    else:
        R = np.asarray(pile_reactions(Pu, piles, Mux, Muy, W_cap_u)["R"].to("lbf").magnitude, dtype=float)
    a1, a2 = mag(c1, "inch"), mag(c2, "inch")
    dd, D = mag(d, "inch"), mag(dp, "inch")
    lx, ly = mag(Lx, "inch"), mag(Ly, "inch")
    f = mag(fc, "psi")
    out = {"R": Q_(R, "lbf").to("kip"), "d_ge_12in": dd >= 12.0}
    # two-way at column
    hx, hy = a1 / 2 + dd / 2, a2 / 2 + dd / 2
    fr2 = [pile_shear_fraction(Q_(_rect_signed_dist(x, y, hx, hy), "inch"), Q_(D, "inch")) for x, y in xy]
    Vu2 = float(np.dot(R, fr2))
    tw = _c.two_way_shear_vc(fc, c1, c2, d, "interior", lam, neglect_size_effect)
    out["two_way_column"] = {"Vu": Q_(Vu2, "lbf").to("kip"), "fractions": fr2, "bo": tw["bo"],
                             "phiVc": tw["phiVc"], "governs": tw["governs"],
                             "ok": Vu2 <= mag(tw["phiVc"], "lbf")}
    # one-way at d from faces
    ow_res = {}
    for key, coord, half, width in (("+x", 0, a1 / 2, ly), ("-x", 0, a1 / 2, ly),
                                    ("+y", 1, a2 / 2, lx), ("-y", 1, a2 / 2, lx)):
        sgn = 1 if key[0] == "+" else -1
        sec = half + dd
        frs = [pile_shear_fraction(Q_(sgn * p[coord] - sec, "inch"), Q_(D, "inch")) for p in xy]
        Vu = float(np.dot(np.maximum(R, 0), frs))
        rw = rho_w if rho_w is not None else 0.0018
        ow = _c.one_way_shear_vc(fc, Q_(width, "inch"), d, rw, lam, Av_ge_Avmin=False,
                                 neglect_size_effect=neglect_size_effect, method=one_way_method)
        ow_res[key] = {"Vu": Q_(Vu, "lbf").to("kip"), "fractions": frs, "phiVc": ow["phiVc"],
                       "ok": Vu <= mag(ow["phiVc"], "lbf")}
    out["one_way"] = ow_res
    # two-way at individual piles
    pr = []
    for (x, y), r in zip(xy, R):
        ex_ = lx / 2 - abs(x)
        ey_ = ly / 2 - abs(y)
        rad = (D + dd) / 2
        cut_x, cut_y = ex_ < rad, ey_ < rad
        if cut_x and cut_y:
            bo, kind = math.pi * (D + dd) / 4 + ex_ + ey_, "corner"
        elif cut_x or cut_y:
            bo, kind = math.pi * (D + dd) / 2 + 2 * (ex_ if cut_x else ey_), "edge"
        else:
            bo, kind = math.pi * (D + dd), "interior"
        ls = 1.0 if neglect_size_effect else _c.lambda_s(Q_(dd, "inch"))
        alpha = {"interior": 40, "edge": 30, "corner": 20}[kind]
        k = ls * _c._sqrt_fc(f, lam)
        vc = min(4 * k, (2 + alpha * dd / bo) * k)  # circular pile: beta = 1 -> (b) = 6 k > (a)
        phiVc = 0.75 * vc * bo * dd
        pr.append({"kind": kind, "bo": Q_(bo, "inch"), "Vu": Q_(r, "lbf").to("kip"),
                   "phiVc": Q_(phiVc, "lbf").to("kip"), "ok": r <= phiVc})
    out["two_way_piles"] = pr
    # flexure at column faces
    fl = {}
    for key, coord, half, width in (("+x", 0, a1 / 2, ly), ("-x", 0, a1 / 2, ly),
                                    ("+y", 1, a2 / 2, lx), ("-y", 1, a2 / 2, lx)):
        sgn = 1 if key[0] == "+" else -1
        arms = sgn * xy[:, coord] - half
        Mu = float(np.sum(np.where(arms > 0, R * arms, 0.0)))  # lbf*in
        ent = {"Mu": Q_(Mu, "lbf*inch").to("kip*ft"), "width": Q_(width, "inch")}
        if Mu > 0:
            rf = _c.required_flexural_steel(Q_(Mu, "lbf*inch"), Q_(width, "inch"), d, fc, fy, h=h)
            ent.update({"As_req": rf["As_req"], "As": rf.get("As", rf["As_req"]),
                        "As_min": rf.get("As_min")})
        fl[key] = ent
    out["flexure"] = fl
    out["ok"] = (out["two_way_column"]["ok"] and all(v["ok"] for v in ow_res.values())
                 and all(p["ok"] for p in pr) and out["d_ge_12in"])
    return out


@strict(Pu="lbf", c1="inch", c2="inch", z="inch", dp="inch", fc="psi", fy="psi")
def pile_cap_stm(Pu, piles, c1, c2, z, dp, fc, fy=Q_(60, "ksi"), reactions=None,
                 beta_s: float = 0.6, beta_n_column: float = 1.0, beta_n_pile: float = 0.6,
                 beta_c_column: float = 1.0, beta_c_pile: float = 1.0, phi: float = 0.75) -> dict:
    """Strut-and-tie model of a pile cap (ACI 318-19 Ch 23; 13.2.6.3 permits it).

    Geometry: column node at the top. The column load is split to the piles, with the node
    point for pile i offset from the column centre by (c1/4, c2/4) toward that pile (the usual
    3D model, e.g. Adebar, Kuchma and Collins 1990; CRSI Pile Cap Design Guide). The bottom
    node is at each pile centre at tie level, and z is the vertical lever arm between the
    nodes (input; often d - a/2 or about 0.9 d).
      strut i: horizontal run r_i = |(x_i - c1/4 sgn x_i, y_i - c2/4 sgn y_i)|,
               angle theta_i = atan(z / r_i) (23.2.7 requires theta >= 25 deg),
               F_strut = R_i / sin(theta_i).
      tie demand: the total tension crossing the section x = 0 is
               Tx = sum_{x_i>0} R_i (x_i - c1/4)/z, and Ty likewise. This is the moment about
               the column quarter point divided by z, i.e. the beam analogy.
      As,tie = T / (phi fy), phi = 0.75 (Table 21.2.1(g)).
    Strut / node checks (23.4.1, 23.9.1): fce = 0.85 beta_c beta_s fc' (strut) and
    0.85 beta_c beta_n fc' (node), with phi Fn = phi fce A.
      Column node face: the area is the column quarter c1 c2 / n_piles projected normal to
      each strut, A = (c1 c2/n) sin(theta).
      Pile node: A = (pi dp^2/4) sin(theta).
    Defaults are inputs, not code-mandated values: beta_s 0.6, beta_n 1.0 at the column node
    (CCC) and 0.6 at the pile node (CTT, Table 23.9.2), beta_c 1.0 (23.4.3 permits up to 2
    with confinement). Check them against the governing edition: ACI 318-19 Table 23.4.3
    gives beta_s 1.0 / 0.75 / 0.4 by strut type and detailing.
    """
    xy = _xy(piles)
    n = len(xy)
    if reactions is not None:
        R = np.array([mag(r, "lbf") for r in reactions], dtype=float)
    else:
        R = np.asarray(pile_reactions(Pu, piles)["R"].to("lbf").magnitude, dtype=float)
    a1, a2, zz, D = mag(c1, "inch"), mag(c2, "inch"), mag(z, "inch"), mag(dp, "inch")
    f, y = mag(fc, "psi"), mag(fy, "psi")
    struts = []
    Tx = Ty = 0.0
    fce_s = 0.85 * beta_c_column * beta_s * f
    ok = True
    for (x, yy), r in zip(xy, R):
        nx = x - math.copysign(a1 / 4, x) if abs(x) > a1 / 4 else 0.0
        ny = yy - math.copysign(a2 / 4, yy) if abs(yy) > a2 / 4 else 0.0
        run = math.hypot(nx, ny)
        th = math.atan2(zz, run) if run > 0 else math.pi / 2
        F = r / math.sin(th)
        if x > 0:
            Tx += r * nx / zz
        if yy > 0:
            Ty += r * ny / zz
        A_top = a1 * a2 / n * math.sin(th)
        A_pile = math.pi * D**2 / 4 * math.sin(th)
        cap_top = phi * min(fce_s, 0.85 * beta_c_column * beta_n_column * f) * A_top
        cap_pile = phi * min(0.85 * beta_c_pile * beta_s * f,
                             0.85 * beta_c_pile * beta_n_pile * f) * A_pile
        s_ok = F <= cap_top and F <= cap_pile and math.degrees(th) >= 25.0
        ok = ok and s_ok
        struts.append({"R": Q_(r, "lbf").to("kip"), "theta_deg": math.degrees(th),
                       "F": Q_(F, "lbf").to("kip"), "phiFn_column_node": Q_(cap_top, "lbf").to("kip"),
                       "phiFn_pile_node": Q_(cap_pile, "lbf").to("kip"), "ok": s_ok,
                       "angle_ok_25deg": math.degrees(th) >= 25.0})
    return {"struts": struts, "Tx": Q_(Tx, "lbf").to("kip"), "Ty": Q_(Ty, "lbf").to("kip"),
            "As_tie_x": Q_(Tx / (phi * y), "inch**2"), "As_tie_y": Q_(Ty / (phi * y), "inch**2"),
            "struts_ok": ok}
