"""ACI 318-19 reinforced concrete: shear, flexure, development, bearing, and spread footing design.

Scope: nonprestressed, normalweight or lightweight (lambda) concrete; footings carrying a
concentric column load (no moment / eccentricity, uniform soil reaction). Footings with moment
(kern, partial contact, biaxial), stability, combined and strap footings are in
``struct.footings``; pile caps (reactions, 13.4.2 shear, strut-and-tie) in ``struct.pile_cap``.

Clause references are ACI 318-19 (Building Code Requirements for Structural Concrete) unless
stated.  Changes from ACI 318-14 that matter here:

* one-way shear Vc: Table 22.5.5.1.  Members with Av < Av,min (footings, slabs without
  stirrups) use (c) Vc = [8 lambda_s lambda rho_w^(1/3) sqrt(fc') + Nu/(6Ag)] bw d; the 318-14
  form 2 lambda sqrt(fc') bw d is (a), permitted only where Av >= Av,min.
* size effect lambda_s = sqrt(2 / (1 + d/10)) <= 1 (d in inches, Eq 22.5.5.1.3), applied to
  one-way (c) and to all three two-way vc expressions (Table 22.6.5.2).  13.2.6.2 permits
  neglecting lambda_s for one-way shallow foundations, two-way isolated footings and combined /
  mat foundations (``neglect_size_effect``).
* tension-controlled limit eps_t >= eps_ty + 0.003 (Table 21.2.2; 318-14 used 0.005).
* psi_g (reinforcement grade) in development length (Table 25.4.2.5).

Factored vs service loads are kept separate everywhere: plan area from SERVICE loads and the
allowable soil pressure; shear, flexure and bearing from FACTORED loads and the factored net
soil pressure qu = Pu / A (footing and overburden weight excluded from qu because they are
carried directly by the soil beneath them and cause no shear or moment in the footing).

US customary internally (psi, in, lbf); every input/output is a pint quantity.
sqrt(fc') is limited to 100 psi (22.5.3.1, 22.6.3.1).
"""

from __future__ import annotations

import math

from ..units import Q_, mag, strict

ES = Q_(29000, "ksi")  # 20.2.2.2
PHI_SHEAR = 0.75  # Table 21.2.1(b)
PHI_BEARING = 0.65  # Table 21.2.1(d)
PHI_TENSION = 0.90  # Table 21.2.2 tension-controlled

# nominal bar diameters (in) and areas (in^2), ASTM A615 / ACI Appendix
BARS = {3: (0.375, 0.11), 4: (0.500, 0.20), 5: (0.625, 0.31), 6: (0.750, 0.44), 7: (0.875, 0.60),
        8: (1.000, 0.79), 9: (1.128, 1.00), 10: (1.270, 1.27), 11: (1.410, 1.56), 14: (1.693, 2.25),
        18: (2.257, 4.00)}


def bar(size: int) -> dict:
    """US bar No. ``size``: nominal diameter db and area Ab."""
    if size not in BARS:
        raise ValueError(f"no US bar No. {size}")
    d, a = BARS[size]
    return {"db": Q_(d, "inch"), "Ab": Q_(a, "inch**2"), "size": size}


def _sqrt_fc(fc_psi: float, lam: float = 1.0) -> float:
    if fc_psi <= 0:
        raise ValueError("fc' must be > 0")
    return float(lam) * min(math.sqrt(fc_psi), 100.0)


@strict(d="inch")
def lambda_s(d) -> float:
    """Size effect factor lambda_s = sqrt(2 / (1 + d/10)) <= 1.0, d in inches (ACI 318-19
    Eq 22.5.5.1.3; SI: sqrt(2/(1 + 0.004 d)), d mm).  1.0 for d <= 10 in."""
    dd = mag(d, "inch")
    if dd <= 0:
        raise ValueError("d must be > 0")
    return min(1.0, math.sqrt(2.0 / (1.0 + dd / 10.0)))


@strict(fc="psi")
def beta1(fc) -> float:
    """Equivalent stress-block factor beta1 (Table 22.2.2.4.3): 0.85 for 2500 <= fc' <= 4000 psi,
    0.85 - 0.05 (fc' - 4000)/1000 for 4000-8000 psi, 0.65 for fc' >= 8000 psi."""
    f = mag(fc, "psi")
    if f < 2500:
        raise ValueError("fc' below 2500 psi is outside 19.2.1.1 for structural concrete")
    return max(0.65, min(0.85, 0.85 - 0.05 * (f - 4000.0) / 1000.0))


@strict(fy="psi")
def phi_flexure(eps_t: float, fy=Q_(60, "ksi"), spiral: bool = False) -> dict:
    """Strength reduction factor from net tensile strain (ACI 318-19 Table 21.2.2).

    eps_ty = fy / Es (21.2.2.1).  Tension-controlled: eps_t >= eps_ty + 0.003, phi = 0.90.
    Compression-controlled: eps_t <= eps_ty, phi = 0.65 (tied/other) or 0.75 (spiral).
    Transition: linear, phi = 0.65 + 0.25 (eps_t - eps_ty)/0.003 (other) or
    0.75 + 0.15 (eps_t - eps_ty)/0.003 (spiral).
    """
    ety = mag(fy, "psi") / mag(ES, "psi")
    lo, span = (0.75, 0.15) if spiral else (0.65, 0.25)
    e = float(eps_t)
    if e >= ety + 0.003:
        phi, cls = 0.90, "tension-controlled"
    elif e <= ety:
        phi, cls = lo, "compression-controlled"
    else:
        phi, cls = lo + span * (e - ety) / 0.003, "transition"
    return {"phi": phi, "classification": cls, "eps_ty": ety}


# ================================ shear ==========================================================

@strict(fc="psi", bw="inch", d="inch", Nu="lbf", Ag="inch**2")
def one_way_shear_vc(fc, bw, d, rho_w=None, lam: float = 1.0, Av_ge_Avmin: bool = False,
                     Nu=Q_(0, "lbf"), Ag=None, neglect_size_effect: bool = False,
                     method: str | None = None) -> dict:
    """One-way shear strength Vc of a nonprestressed member (ACI 318-19 22.5.5.1, Table 22.5.5.1).

    Av >= Av,min: either (a) Vc = [2 lambda sqrt(fc') + Nu/(6 Ag)] bw d
                  or     (b) Vc = [8 lambda rho_w^(1/3) sqrt(fc') + Nu/(6 Ag)] bw d
    Av <  Av,min:        (c) Vc = [8 lambda_s lambda rho_w^(1/3) sqrt(fc') + Nu/(6 Ag)] bw d
    with Vc <= 5 lambda sqrt(fc') bw d (22.5.5.1.1), Vc >= 0, Nu/(6Ag) <= 0.05 fc' (Nu + for
    compression), rho_w = As / (bw d), lambda_s from Eq 22.5.5.1.3 (taken 1.0 when
    ``neglect_size_effect``, as 13.2.6.2 permits for footings and mats).
    ``method``: 'a', 'b' or 'c' to force an expression; default (c) when Av < Av,min, else (a).
    Returns Vc, phi Vc (phi = 0.75), the expression used and lambda_s.  Units: psi, in, lbf.
    """
    f, b, dd = mag(fc, "psi"), mag(bw, "inch"), mag(d, "inch")
    sf = _sqrt_fc(f, 1.0)
    nterm = 0.0
    if mag(Nu, "lbf") != 0:
        if Ag is None:
            raise ValueError("axial load Nu needs Ag")
        nterm = min(mag(Nu, "lbf") / (6 * mag(Ag, "inch**2")), 0.05 * f)
    m = method or ("a" if Av_ge_Avmin else "c")
    if m not in ("a", "b", "c"):
        raise ValueError("method must be 'a', 'b' or 'c'")
    ls = 1.0 if (neglect_size_effect or m != "c") else lambda_s(Q_(dd, "inch"))
    if m == "a":
        v = 2 * lam * sf + nterm
    else:
        if rho_w is None:
            raise ValueError("expressions (b)/(c) need rho_w = As/(bw d)")
        v = 8 * ls * lam * float(rho_w) ** (1 / 3) * sf + nterm
    vmax = 5 * lam * sf
    v = max(0.0, min(v, vmax))
    Vc = v * b * dd
    return {"Vc": Q_(Vc, "lbf").to("kip"), "phiVc": Q_(PHI_SHEAR * Vc, "lbf").to("kip"),
            "vc": Q_(v, "psi"), "expression": f"Table 22.5.5.1({m})", "lambda_s": ls,
            "capped_at_5_sqrt_fc": v >= vmax - 1e-12,
            "valid_for_Av": (m == "c") or Av_ge_Avmin}


ALPHA_S = {"interior": 40, "edge": 30, "corner": 20}  # 22.6.5.3


@strict(c1="inch", c2="inch", d="inch")
def punching_perimeter(c1, c2, d, location: str = "interior") -> dict:
    """Critical section for two-way shear at d/2 from a rectangular column (22.6.4.1).

    c1: column dimension perpendicular to the free edge (edge column) - for an interior column
    either orientation.  interior: bo = 2(c1 + d) + 2(c2 + d); edge (three sides):
    bo = 2(c1 + d/2) + (c2 + d); corner (two sides): bo = (c1 + d/2) + (c2 + d/2).
    Also the plan area enclosed by the section (used for Vu = qu (A - A_crit)).
    """
    a, b, dd = mag(c1, "inch"), mag(c2, "inch"), mag(d, "inch")
    if location == "interior":
        bo, A = 2 * (a + dd) + 2 * (b + dd), (a + dd) * (b + dd)
    elif location == "edge":
        bo, A = 2 * (a + dd / 2) + (b + dd), (a + dd / 2) * (b + dd)
    elif location == "corner":
        bo, A = (a + dd / 2) + (b + dd / 2), (a + dd / 2) * (b + dd / 2)
    else:
        raise ValueError("location must be 'interior', 'edge' or 'corner'")
    return {"bo": Q_(bo, "inch"), "A_crit": Q_(A, "inch**2"), "alpha_s": ALPHA_S[location]}


@strict(fc="psi", c1="inch", c2="inch", d="inch")
def two_way_shear_vc(fc, c1, c2, d, location: str = "interior", lam: float = 1.0,
                     neglect_size_effect: bool = False) -> dict:
    """Two-way shear stress capacity vc without shear reinforcement (ACI 318-19 Table 22.6.5.2).

    vc = least of  (a) 4 lambda_s lambda sqrt(fc')
                   (b) (2 + 4/beta) lambda_s lambda sqrt(fc')
                   (c) (2 + alpha_s d / bo) lambda_s lambda sqrt(fc')
    beta = long/short column side; alpha_s = 40 interior, 30 edge, 20 corner (22.6.5.3);
    bo at d/2 (22.6.4.1); lambda_s Eq 22.5.5.1.3 (1.0 if ``neglect_size_effect``, 13.2.6.2 for
    isolated footings).  d is the average of the two directions' effective depths (22.6.2.1).
    Returns vc, phi vc, phi Vc = phi vc bo d (phi = 0.75), each expression and bo.
    """
    f, a, b, dd = mag(fc, "psi"), mag(c1, "inch"), mag(c2, "inch"), mag(d, "inch")
    per = punching_perimeter(c1, c2, d, location)
    bo = mag(per["bo"], "inch")
    beta = max(a, b) / min(a, b)
    ls = 1.0 if neglect_size_effect else lambda_s(Q_(dd, "inch"))
    k = ls * _sqrt_fc(f, lam)
    va = 4 * k
    vb = (2 + 4 / beta) * k
    vcc = (2 + per["alpha_s"] * dd / bo) * k
    vc = min(va, vb, vcc)
    gov = "a" if vc == va else ("b" if vc == vb else "c")
    Vc = vc * bo * dd
    return {"vc": Q_(vc, "psi"), "phi_vc": Q_(PHI_SHEAR * vc, "psi"),
            "Vc": Q_(Vc, "lbf").to("kip"), "phiVc": Q_(PHI_SHEAR * Vc, "lbf").to("kip"),
            "vc_a": Q_(va, "psi"), "vc_b": Q_(vb, "psi"), "vc_c": Q_(vcc, "psi"),
            "governs": f"Table 22.6.5.2({gov})", "bo": per["bo"], "A_crit": per["A_crit"],
            "beta": beta, "alpha_s": per["alpha_s"], "lambda_s": ls}


# ================================ flexure ========================================================

@strict(As="inch**2", b="inch", d="inch", fc="psi", fy="psi")
def flexural_strength(As, b, d, fc, fy) -> dict:
    """Design moment strength of a singly reinforced rectangular section (22.2, 22.3).

    a = As fy / (0.85 fc' b); c = a / beta1; eps_t = 0.003 (d - c)/c (22.2.2.1, steel yielding
    assumed and checked: eps_t >= eps_ty); Mn = As fy (d - a/2); phi from eps_t (Table 21.2.2).
    """
    A, bb, dd, f, y = (mag(As, "inch**2"), mag(b, "inch"), mag(d, "inch"), mag(fc, "psi"),
                       mag(fy, "psi"))
    a = A * y / (0.85 * f * bb)
    c = a / beta1(fc)
    et = 0.003 * (dd - c) / c
    ph = phi_flexure(et, fy)
    Mn = A * y * (dd - a / 2)
    return {"a": Q_(a, "inch"), "c": Q_(c, "inch"), "eps_t": et, "phi": ph["phi"],
            "classification": ph["classification"], "Mn": Q_(Mn, "lbf*inch").to("kip*ft"),
            "phiMn": Q_(ph["phi"] * Mn, "lbf*inch").to("kip*ft"), "steel_yields": et >= ph["eps_ty"]}


@strict(b="inch", h="inch", fy="psi")
def min_flexural_steel(b, h, fy=Q_(60, "ksi")) -> dict:
    """Minimum flexural steel for footings / slabs: As,min = rho Ag (Ag = b h), ACI 318-19
    13.3.3.1 / 7.6.1.1 / 8.6.1.1 referring to Table 24.4.3.2:
    fy < 60 ksi: rho = 0.0020;  fy >= 60 ksi: rho = max(0.0018 x 60000/fy, 0.0014).
    Also the maximum bar spacing min(3h, 18 in) (7.7.2.3 / 8.7.2.2)."""
    y, bb, hh = mag(fy, "psi"), mag(b, "inch"), mag(h, "inch")
    rho = 0.0020 if y < 60000 else max(0.0018 * 60000 / y, 0.0014)
    return {"As_min": Q_(rho * bb * hh, "inch**2"), "rho_min": rho,
            "s_max": Q_(min(3 * hh, 18.0), "inch")}


@strict(Mu="lbf*inch", b="inch", d="inch", fc="psi", fy="psi")
def required_flexural_steel(Mu, b, d, fc, fy, h=None) -> dict:
    """Tension steel for a factored moment, rectangular section (22.2-22.3, Table 21.2.2).

    Closed form with phi = 0.9: Rn = Mu / (phi b d^2), rho = (0.85 fc'/fy)(1 - sqrt(1 - 2 Rn /
    (0.85 fc'))), As = rho b d.  The strain eps_t is then checked; if the section is not
    tension-controlled (eps_t < eps_ty + 0.003) phi is iterated from the strain.  Also reports
    eps_t >= 0.004 (the 9.3.3.1 / 7.3.3.1 / 8.3.3.1 limit for beams and slabs) and, when ``h``
    is given, As,min = 0.0018 b h (Table 24.4.3.2) and the design As = max(required, min).
    Raises if the section is over-reinforced (no real root).
    """
    M, bb, dd, f, y = (mag(Mu, "lbf*inch"), mag(b, "inch"), mag(d, "inch"), mag(fc, "psi"),
                       mag(fy, "psi"))
    phi = PHI_TENSION
    for _ in range(50):
        Rn = M / (phi * bb * dd * dd)
        disc = 1 - 2 * Rn / (0.85 * f)
        if disc < 0:
            raise ValueError("section too small: Mu exceeds the singly reinforced capacity")
        rho = 0.85 * f / y * (1 - math.sqrt(disc))
        A = rho * bb * dd
        chk = flexural_strength(Q_(A, "inch**2"), b, d, fc, fy)
        if abs(chk["phi"] - phi) < 1e-9:
            break
        phi = chk["phi"]
    out = {"As_req": Q_(A, "inch**2"), "rho": rho, "a": chk["a"], "c": chk["c"],
           "eps_t": chk["eps_t"], "phi": phi, "classification": chk["classification"],
           "eps_t_ge_0_004": chk["eps_t"] >= 0.004}
    if h is not None:
        mn = min_flexural_steel(b, h, fy)
        out.update({"As_min": mn["As_min"], "s_max": mn["s_max"],
                    "As": max(out["As_req"], mn["As_min"]), "min_governs": mn["As_min"] > out["As_req"]})
    return out


# ================================ development ====================================================

def _psi_g(fy_psi: float) -> float:
    """Table 25.4.2.5 reinforcement grade factor: Grade 40/60 1.0, Grade 80 1.15, Grade 100 1.3."""
    if fy_psi <= 60000:
        return 1.0
    if fy_psi <= 80000:
        return 1.15
    return 1.3


@strict(Atr="inch**2", s="inch")
def ktr(Atr, s, n: int) -> "Q_":
    """Transverse reinforcement index Ktr = 40 Atr / (s n) (ACI 318-19 Eq 25.4.2.4b; inch-pound,
    the 40 carries psi units implicitly). Atr: total area of transverse reinforcement within
    spacing s crossing the potential plane of splitting; n: number of bars being developed or
    spliced along that plane. Ktr = 0 is always permitted as a design simplification."""
    if n < 1:
        raise ValueError("n >= 1")
    return Q_(40.0 * mag(Atr, "inch**2") / (mag(s, "inch") * n), "inch")


@strict(db="inch", fy="psi", center_spacing="inch", Ktr="inch")
def ktr_requirement_25_4_2_2(db, fy, center_spacing, Ktr=Q_(0, "inch")) -> dict:
    """ACI 318-19 25.4.2.2: for longitudinal bars with fy >= 80,000 psi spaced closer than 6 in.
    on centre, transverse reinforcement shall give Ktr >= 0.5 db. Returns whether the rule
    applies, the Ktr required and whether the given Ktr satisfies it."""
    d, y, sc = mag(db, "inch"), mag(fy, "psi"), mag(center_spacing, "inch")
    applies = y >= 80000 and sc < 6.0
    req = 0.5 * d if applies else 0.0
    return {"applies": applies, "Ktr_required": Q_(req, "inch"), "Ktr": Ktr,
            "ok": (not applies) or mag(Ktr, "inch") >= req - 1e-12}


@strict(db="inch", fy="psi", fc="psi", clear_cover="inch", clear_spacing="inch", cb="inch",
        Ktr="inch", center_spacing="inch")
def development_length_tension(db, fy, fc, lam: float = 1.0, top_bar: bool = False,
                               epoxy: bool = False, clear_cover=None, clear_spacing=None,
                               min_stirrups: bool = False, method: str = "simplified",
                               cb=None, Ktr=Q_(0, "inch"), center_spacing=None) -> dict:
    """Tension development length ld of a straight deformed bar (ACI 318-19 25.4.2).

    simplified (Table 25.4.2.3):
      case 1 - clear spacing >= db, clear cover >= db and minimum stirrups throughout ld, OR
               clear spacing >= 2 db and clear cover >= db:
               No. 6 and smaller ld = fy psi_t psi_e psi_g / (25 lambda sqrt(fc')) db
               No. 7 and larger  ld = fy psi_t psi_e psi_g / (20 lambda sqrt(fc')) db
      other cases: 3 fy psi_t psi_e psi_g / (50 lambda sqrt(fc')) db (No. 6-)
                   3 fy psi_t psi_e psi_g / (40 lambda sqrt(fc')) db (No. 7+)
    general (Eq 25.4.2.4a): ld = 3/40 fy/(lambda sqrt(fc')) psi_t psi_e psi_s psi_g /
      ((cb + Ktr)/db) db, (cb + Ktr)/db <= 2.5; cb = lesser of cover to bar centre and half the
      centre-to-centre spacing (pass ``cb``; Ktr = 0 permitted).
    Factors (Table 25.4.2.5): psi_t 1.3 top bars (> 12 in fresh concrete below) else 1.0;
    psi_e 1.5 epoxy with cover < 3 db or clear spacing < 6 db, 1.2 other epoxy, 1.0 uncoated;
    psi_t psi_e <= 1.7; psi_s 0.8 for No. 6 and smaller (general eq only), 1.0 No. 7+;
    psi_g by grade.  ld >= 12 in (25.4.2.1).  sqrt(fc') <= 100 psi (25.4.1.4).
    25.4.2.2 (fy >= 80 ksi bars at < 6 in centre spacing need Ktr >= 0.5 db): checked when
    ``center_spacing`` is given (pass Ktr from ``ktr``); otherwise flagged.
    """
    d, y, f = mag(db, "inch"), mag(fy, "psi"), mag(fc, "psi")
    sf = _sqrt_fc(f, lam)
    pt = 1.3 if top_bar else 1.0
    if epoxy:
        tight = ((clear_cover is not None and mag(clear_cover, "inch") < 3 * d)
                 or (clear_spacing is not None and mag(clear_spacing, "inch") < 6 * d)
                 or clear_cover is None or clear_spacing is None)
        pe = 1.5 if tight else 1.2
    else:
        pe = 1.0
    pte = min(pt * pe, 1.7)
    pg = _psi_g(y)
    small = d <= 0.75 + 1e-9  # No. 6 and smaller
    if method == "simplified":
        if clear_cover is None or clear_spacing is None:
            raise ValueError("simplified method needs clear_cover and clear_spacing (case check)")
        cc, cs = mag(clear_cover, "inch"), mag(clear_spacing, "inch")
        case1 = cc >= d and ((cs >= d and min_stirrups) or cs >= 2 * d)
        if case1:
            denom = 25.0 if small else 20.0
            ld = y * pte * pg / (denom * sf) * d
            form = f"Table 25.4.2.3 case 1: fy psi_t psi_e psi_g / ({denom:g} lambda sqrt(fc')) db"
        else:
            k = 3 / 50 if small else 3 / 40
            ld = k * y * pte * pg / sf * d
            form = f"Table 25.4.2.3 other: {'3/50' if small else '3/40'} fy psi_t psi_e psi_g / (lambda sqrt(fc')) db"
        ps = None
    elif method == "general":
        if cb is None:
            raise ValueError("general method needs cb")
        ps = 0.8 if small else 1.0
        conf = min((mag(cb, "inch") + mag(Ktr, "inch")) / d, 2.5)
        ld = 3 / 40 * y / sf * pte * ps * pg / conf * d
        form = "Eq 25.4.2.4a"
        case1 = None
    else:
        raise ValueError("method must be 'simplified' or 'general'")
    ld_final = max(ld, 12.0)
    return {"ld": Q_(ld_final, "inch"), "ld_calc": Q_(ld, "inch"), "ld_over_db": ld / d,
            "psi_t": pt, "psi_e": pe, "psi_g": pg, "psi_s": ps, "case1": case1, "form": form,
            "needs_Ktr_check_25_4_2_2": y >= 80000 and center_spacing is None,
            "Ktr_25_4_2_2": (None if center_spacing is None
                             else ktr_requirement_25_4_2_2(db, fy, center_spacing, Ktr))}


@strict(db="inch", fy="psi", fc="psi")
def development_length_compression(db, fy, fc, lam: float = 1.0, psi_r: float = 1.0) -> dict:
    """Compression development length ldc (ACI 318-19 25.4.9.2):
    ldc = max(fy psi_r / (50 lambda sqrt(fc')) db, 0.0003 fy psi_r db) >= 8 in (25.4.9.1);
    psi_r = 0.75 with the confining reinforcement of Table 25.4.9.3, else 1.0."""
    d, y = mag(db, "inch"), mag(fy, "psi")
    sf = _sqrt_fc(mag(fc, "psi"), lam)
    a = y * psi_r / (50 * sf) * d
    b = 0.0003 * y * psi_r * d
    return {"ldc": Q_(max(a, b, 8.0), "inch"), "ldc_a": Q_(a, "inch"), "ldc_b": Q_(b, "inch")}


# ================================ bearing ========================================================

@strict(fc="psi", A1="inch**2", A2="inch**2")
def bearing_strength(fc, A1, A2=None) -> dict:
    """Design bearing strength (ACI 318-19 22.8.3.2, Table 22.8.3.2; phi = 0.65, 21.2.1(d)).

    Supporting surface wider on all sides than the loaded area:
      Bn = min(sqrt(A2/A1), 2) x 0.85 fc' A1   (a)/(b)
    otherwise (A2 None): Bn = 0.85 fc' A1 (c).
    A2: base of the largest frustum (1 vertical : 2 horizontal) geometrically similar to and
    concentric with A1 that fits wholly in the support (see ``a2_concentric``).
    """
    f, a1 = mag(fc, "psi"), mag(A1, "inch**2")
    r = 1.0 if A2 is None else min(math.sqrt(mag(A2, "inch**2") / a1), 2.0)
    Bn = r * 0.85 * f * a1
    return {"Bn": Q_(Bn, "lbf").to("kip"), "phiBn": Q_(PHI_BEARING * Bn, "lbf").to("kip"),
            "sqrt_A2_A1": r}


@strict(c1="inch", c2="inch", B="inch", L="inch", h="inch")
def a2_concentric(c1, c2, B, L, h) -> "Q_":
    """A2 for a column c1 x c2 centred on a B x L footing of thickness h (R22.8.3.2):
    A2 = (c1 + 2x)(c2 + 2x), x = least of the edge distances (B-c1)/2, (L-c2)/2 and 2h (the
    1:2 frustum must lie wholly within the footing depth)."""
    a, b = mag(c1, "inch"), mag(c2, "inch")
    x = min((mag(B, "inch") - a) / 2, (mag(L, "inch") - b) / 2, 2 * mag(h, "inch"))
    if x < 0:
        raise ValueError("column larger than footing")
    return Q_((a + 2 * x) * (b + 2 * x), "inch**2")


@strict(Pu="lbf", c1="inch", c2="inch", fc_col="psi", fc_ftg="psi", B="inch", L="inch",
        h="inch", fy="psi")
def column_footing_transfer(Pu, c1, c2, fc_col, fc_ftg, B, L, h, fy=Q_(60, "ksi")) -> dict:
    """Transfer of a factored column load to the footing by bearing (ACI 318-19 16.3).

    phi Bn on the footing (22.8.3.2 with A2 from ``a2_concentric``) and on the column base
    (0.85 fc'_col A1, Table 22.8.3.2(c)); excess carried by dowels:
    As,dowel = (Pu - phi Bn,min) / (phi fy) with phi = 0.65, and As,dowel >= 0.005 Ag of the
    column (16.3.4.1).
    """
    A1 = mag(c1, "inch") * mag(c2, "inch")
    ftg = bearing_strength(fc_ftg, Q_(A1, "inch**2"), a2_concentric(c1, c2, B, L, h))
    col = bearing_strength(fc_col, Q_(A1, "inch**2"))
    pb = min(mag(ftg["phiBn"], "lbf"), mag(col["phiBn"], "lbf"))
    pu = mag(Pu, "lbf")
    As_str = max(0.0, (pu - pb) / (PHI_BEARING * mag(fy, "psi")))
    As_min = 0.005 * A1
    return {"phiBn_footing": ftg["phiBn"], "phiBn_column": col["phiBn"],
            "bearing_ok": pu <= pb, "As_dowel_strength": Q_(As_str, "inch**2"),
            "As_dowel_min": Q_(As_min, "inch**2"), "As_dowel": Q_(max(As_str, As_min), "inch**2"),
            "sqrt_A2_A1": ftg["sqrt_A2_A1"]}


# ================================ spread footing =================================================

def _ceil_to(x: float, step: float) -> float:
    return math.ceil(x / step - 1e-9) * step


@strict(PD="lbf", PL="lbf", qa="psf", c1="inch", c2="inch", fc="psi", fy="psi",
        overburden="psf", gamma_c="lbf/ft**3", h="inch", B="inch", L="inch", cover="inch", Pu="lbf",
        round_to="inch", h_step="inch", fc_col="psi", P_other_service="lbf")
def design_spread_footing(PD, PL, qa, c1, fc, fy=Q_(60, "ksi"), c2=None, *, overburden=Q_(0, "psf"),
                          gamma_c=Q_(150, "pcf_f"), h=None, B=None, L=None, cover=Q_(3, "inch"),
                          bar_size: int = 8, Pu=None, P_other_service=Q_(0, "lbf"),
                          lam: float = 1.0, neglect_size_effect: bool = True,
                          depth: str = "layers", one_way_method: str = "c",
                          round_to=Q_(1, "inch"), h_step=Q_(1, "inch"), fc_col=None,
                          h_max=Q_(120, "inch")) -> dict:
    """Size and check an isolated spread footing under a concentric column load (ACI 318-19
    Ch 13 with 22.5, 22.6, 22.2, 25.4, 22.8; loads ASCE 7 2.3.1).

    SERVICE (plan size, 13.3.1.1):
      q_net = qa - gamma_c h - overburden  (overburden = soil fill, slab, surcharge above the
      footing, psf);  A_req = (PD + PL + P_other_service) / q_net.
      Square footing B = L = sqrt(A_req) rounded up to ``round_to``; if ``B`` is given it is used
      as the width and L = A_req / B rounded up (L >= B is not enforced; c1 runs along L);
      if both ``B`` and ``L`` are given they are used as is (and the service pressure checked).
    FACTORED (strength):
      Pu = max(1.4 PD, 1.2 PD + 1.6 PL) unless ``Pu`` is given; qu = Pu / (B L) (net; the
      footing and overburden weight cause no shear or moment).
      two-way at d/2 (22.6.4.1): Vu = qu (B L - (c1+d)(c2+d)) <= phi Vc (Table 22.6.5.2),
        d = average depth (22.6.2.1);
      one-way at d from the column face each way (7.4.3.2 / 13.2.7.2):
        Vu = qu x width x (cantilever - d) <= phi Vc (Table 22.5.5.1 ``one_way_method``, default
        (c) because footings have Av < Av,min; rho_w from the design As of that direction);
      flexure at the column face (13.2.7.1): Mu = qu x width x cantilever^2 / 2;
        As = max(As,req, 0.0018 b h) (13.3.3.1, Table 24.4.3.2); short-direction band
        gamma_s = 2/(beta + 1) of As within a width B centred on the column (13.3.3.3(b));
      development of bottom bars beyond the column face: available = cantilever - cover >= ld
        (simplified Table 25.4.2.3, bottom bars) (13.2.8.3);
      bearing / dowels (16.3, 22.8) when ``fc_col`` is given.
    depth: 'layers' - long bars in the bottom layer d = h - cover - db/2, short bars on top of
      them d = h - cover - 3 db/2, two-way uses the average; 'average' - average depth for all;
      'min' - the upper-layer depth for all.
    If ``h`` is None the thickness is increased in ``h_step`` steps from the 13.3.1.2 minimum
    (6 in above the bottom bars) until every strength check passes; otherwise the given h is
    checked.  lambda_s is neglected by default (13.2.6.2 permits it for isolated footings).
    """
    pd, pl = mag(PD, "lbf"), mag(PL, "lbf")
    a1 = mag(c1, "inch")
    a2 = a1 if c2 is None else mag(c2, "inch")
    f, y = mag(fc, "psi"), mag(fy, "psi")
    bdat = bar(bar_size)
    db, Ab = mag(bdat["db"], "inch"), mag(bdat["Ab"], "inch**2")
    cv = mag(cover, "inch")
    P_serv = pd + pl + mag(P_other_service, "lbf")
    pu = mag(Pu, "lbf") if Pu is not None else max(1.4 * pd, 1.2 * pd + 1.6 * pl)
    combo = "given" if Pu is not None else ("1.4D" if 1.4 * pd >= 1.2 * pd + 1.6 * pl else "1.2D + 1.6L")
    qa_psf = mag(qa, "psf")
    gc = mag(gamma_c, "pcf_f")
    ob = mag(overburden, "psf")
    step = mag(round_to, "inch")
    if B is None and L is not None:
        raise ValueError("give B alone or both B and L")
    if depth not in ("layers", "average", "min"):
        raise ValueError("depth must be 'layers', 'average' or 'min'")

    def check(hh: float) -> dict:
        qnet = qa_psf - gc * hh / 12.0 - ob
        if qnet <= 0:
            raise ValueError("allowable pressure exhausted by footing weight and overburden")
        A_req = P_serv / qnet  # ft^2
        if B is not None and L is not None:
            Bi, Li = mag(B, "inch"), mag(L, "inch")
        elif B is None:
            Bi = _ceil_to(math.sqrt(A_req) * 12.0, step)
            Li = Bi
        else:
            Bi = mag(B, "inch")
            Li = max(_ceil_to(A_req * 144.0 / Bi, step), a1)
        A_in2 = Bi * Li
        q_serv = P_serv / (A_in2 / 144.0)
        qu = pu / A_in2  # psi
        d_bot, d_top = hh - cv - db / 2, hh - cv - 1.5 * db
        d_avg = 0.5 * (d_bot + d_top)
        if depth == "layers":
            dL, dB, d2 = d_bot, d_top, d_avg
        elif depth == "average":
            dL = dB = d2 = d_avg
        else:
            dL = dB = d2 = d_top
        if min(dL, dB) <= 0:
            raise ValueError("thickness too small for cover and bars")
        # two-way
        tw = two_way_shear_vc(Q_(f, "psi"), Q_(a1, "inch"), Q_(a2, "inch"), Q_(d2, "inch"),
                              "interior", lam, neglect_size_effect)
        Vu2 = qu * (A_in2 - mag(tw["A_crit"], "inch**2"))
        # directions: 'L' bars run along L (span cantilever (L - c1)/2, width B)
        dirs = {}
        for key, span, col, width, dd in (("L", Li, a1, Bi, dL), ("B", Bi, a2, Li, dB)):
            cant = (span - col) / 2.0
            Mu = qu * width * cant**2 / 2.0
            fl = required_flexural_steel(Q_(Mu, "lbf*inch"), Q_(width, "inch"), Q_(dd, "inch"),
                                         Q_(f, "psi"), Q_(y, "psi"), h=Q_(hh, "inch"))
            As = mag(fl["As"], "inch**2")
            nbar = max(2, math.ceil(As / Ab - 1e-9))
            As_prov = nbar * Ab
            spacing = (width - 2 * cv - db) / (nbar - 1)
            rho_w = As_prov / (width * dd)
            Vu1 = qu * width * max(cant - dd, 0.0)
            ow = one_way_shear_vc(Q_(f, "psi"), Q_(width, "inch"), Q_(dd, "inch"), rho_w, lam,
                                  Av_ge_Avmin=False, neglect_size_effect=neglect_size_effect,
                                  method=one_way_method)
            ld = development_length_tension(bdat["db"], Q_(y, "psi"), Q_(f, "psi"), lam,
                                            clear_cover=Q_(cv, "inch"),
                                            clear_spacing=Q_(spacing - db, "inch"))
            avail = cant - cv
            dirs[key] = {
                "span": Q_(span, "inch").to("ft"), "width": Q_(width, "inch").to("ft"),
                "d": Q_(dd, "inch"), "cantilever": Q_(cant, "inch").to("ft"),
                "Mu": Q_(Mu, "lbf*inch").to("kip*ft"), "As_req": fl["As_req"],
                "As_min": fl["As_min"], "As": fl["As"], "n_bars": nbar,
                "As_provided": Q_(As_prov, "inch**2"), "spacing": Q_(spacing, "inch"),
                "spacing_ok": spacing <= mag(fl["s_max"], "inch"), "eps_t": fl["eps_t"],
                "phi_flexure": fl["phi"], "rho_w": rho_w,
                "Vu_one_way": Q_(Vu1, "lbf").to("kip"), "phiVc_one_way": ow["phiVc"],
                "one_way_ok": Vu1 <= mag(ow["phiVc"], "lbf"), "one_way_expression": ow["expression"],
                "ld": ld["ld"], "ld_available": Q_(avail, "inch"), "development_ok": avail >= mag(ld["ld"], "inch"),
            }
        beta = max(Li, Bi) / min(Li, Bi)
        gs = 2.0 / (beta + 1.0)
        ok_two = Vu2 <= mag(tw["phiVc"], "lbf")
        ok = ok_two and all(v["one_way_ok"] for v in dirs.values())
        out = {
            "h": Q_(hh, "inch"), "B": Q_(Bi, "inch").to("ft"), "L": Q_(Li, "inch").to("ft"),
            "service": {"P": Q_(P_serv, "lbf").to("kip"), "q_net_allow": Q_(qnet, "psf"),
                        "A_req": Q_(A_req, "ft**2"), "A": Q_(A_in2 / 144.0, "ft**2"),
                        "q_net_applied": Q_(q_serv, "psf"),
                        "bearing_ok": q_serv <= qnet * (1 + 1e-9)},
            "factored": {"Pu": Q_(pu, "lbf").to("kip"), "combination": combo,
                         "qu": Q_(qu, "psi").to("ksf")},
            "two_way": {"d": Q_(d2, "inch"), "bo": tw["bo"], "Vu": Q_(Vu2, "lbf").to("kip"),
                        "vu": Q_(Vu2 / (mag(tw["bo"], "inch") * d2), "psi"),
                        "phi_vc": tw["phi_vc"], "phiVc": tw["phiVc"], "governs": tw["governs"],
                        "lambda_s": tw["lambda_s"], "ok": ok_two},
            "long_direction": dirs["L"], "short_direction": dirs["B"],
            "short_band": {"beta": beta, "gamma_s": gs, "band_width": Q_(min(Bi, Li), "inch").to("ft"),
                           "As_band": (gs * dirs["B"]["As"]).to("inch**2")},
            "strength_ok": ok,
            "development_ok": all(v["development_ok"] for v in dirs.values()),
            "size_effect_neglected": neglect_size_effect,
        }
        if fc_col is not None:
            out["transfer"] = column_footing_transfer(Q_(pu, "lbf"), Q_(a1, "inch"), Q_(a2, "inch"),
                                                      fc_col, Q_(f, "psi"), Q_(Bi, "inch"),
                                                      Q_(Li, "inch"), Q_(hh, "inch"), Q_(y, "psi"))
        return out

    if h is not None:
        return check(mag(h, "inch"))
    hs = mag(h_step, "inch")
    hh = _ceil_to(6.0 + cv + 2 * db, hs)  # 13.3.1.2: >= 6 in above bottom reinforcement
    hmax = mag(h_max, "inch")
    while hh <= hmax:
        try:
            r = check(hh)
        except ValueError:  # flexure over-reinforced at this depth: go thicker
            r = None
        if r is not None and r["strength_ok"]:
            return r
        hh += hs
    raise ValueError(f"no thickness up to {hmax} in satisfies the shear checks")
