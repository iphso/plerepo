"""Temporary structures: supported scaffolds (29 CFR 1926 Subpart L), shore / falsework posts
(catalogue tables, Euler, AISC 360-16 E3), timber members (NDS 2018), base plates (AISC 360 J8 /
AISC Design Guide 1), mobile and tower crane checks (load charts, outrigger reactions, pad
pressure, power-line clearance 29 CFR 1926.1408), rigging (sling angles, centre-of-gravity load
share) and wind on temporary structures (ASCE 37-14 construction-period wind speed).

Every code coefficient that a project document could set differently is an argument with the
standard's value as the documented default.
"""

from __future__ import annotations

import math

import numpy as np
import pint

from ..units import Q_, mag, require, strict

# =============================================================================================
# 29 CFR 1926.451 supported scaffolds
# =============================================================================================

OSHA_1926_451 = {
    "capacity_factor": (4, "1926.451(a)(1): each scaffold and component supports its own weight and at least 4 x the maximum intended load"),
    "suspension_rope_factor": (6, "1926.451(a)(4): suspension rope >= 6 x maximum intended load"),
    "min_platform_width_in": (18, "1926.451(b)(2): platforms and walkways at least 18 in wide"),
    "max_front_edge_gap_in": (14, "1926.451(b)(3): front edge <= 14 in from the face of the work unless guardrails/PFAS"),
    "max_plank_gap_in": (1, "1926.451(b)(1)(i): space between planks and uprights <= 1 in"),
    "max_open_space_justified_in": (9.5, "1926.451(b)(1)(ii): where a wider space is necessary, plank as fully as possible; remaining open space <= 9.5 in"),
    "min_end_overhang_in": (6, "1926.451(b)(4): each end extends over the centerline of its support >= 6 in (unless cleated/restrained)"),
    "max_end_overhang_10ft_in": (12, "1926.451(b)(5)(i): platform <= 10 ft long extends <= 12 in beyond support unless designed/guarded"),
    "max_end_overhang_over10ft_in": (18, "1926.451(b)(5)(ii): platform > 10 ft long extends <= 18 in beyond support unless designed/guarded"),
    "min_overlap_in": (12, "1926.451(b)(7): overlapped platforms overlap >= 12 in over supports unless restrained"),
    "tie_height_to_base_ratio": (4, "1926.451(c)(1): supported scaffolds with h/b > 4:1 restrained by guying, tying or bracing"),
    "tie_vertical_narrow_ft": (20, "1926.451(c)(1)(ii): ties every 20 ft or less for scaffolds 3 ft wide or less"),
    "tie_vertical_wide_ft": (26, "1926.451(c)(1)(ii): ties every 26 ft or less for scaffolds wider than 3 ft"),
    "tie_horizontal_ft": (30, "1926.451(c)(1)(ii): ties at each end and at horizontal intervals <= 30 ft from one end"),
    "access_required_ft": (2, "1926.451(e)(1): access when platform > 2 ft above or below the point of access"),
    "ladder_rest_platform_ft": (35, "1926.451(e)(2)(iii): rest platforms at 35 ft maximum vertical intervals"),
    "fall_protection_ft": (10, "1926.451(g)(1): fall protection for employees > 10 ft above a lower level"),
    "toprail_min_in": (38, "1926.451(g)(4)(ii): toprail 38-45 in above platform (scaffolds manufactured/placed in service after 1 Jan 2000)"),
    "toprail_max_in": (45, "1926.451(g)(4)(ii)"),
    "toprail_load_lb": (200, "1926.451(g)(4)(vii): toprail withstands 200 lb (100 lb on single/two-point adjustable suspension)"),
    "midrail_load_lb": (150, "1926.451(g)(4)(ix): midrails withstand 150 lb (75 lb ...)"),
    "toeboard_load_lb": (50, "1926.451(h)(4)(i): toeboards withstand 50 lb"),
    "toeboard_min_in": (3.5, "1926.451(h)(4)(ii): toeboards at least 3.5 in high"),
    "power_line_clearance_insulated_ft": (3, "1926.451(f)(6): < 300 V insulated: 3 ft"),
    "power_line_clearance_ft": (10, "1926.451(f)(6): uninsulated lines < 50 kV: 10 ft (+0.4 in per kV over 50 kV)"),
}


@strict(ultimate_capacity="lbf", max_intended_load="lbf", self_weight="lbf")
def scaffold_capacity_check(ultimate_capacity, max_intended_load, self_weight=Q_(0, "lbf"),
                            factor: float = 4.0) -> dict:
    """29 CFR 1926.451(a)(1): a scaffold (or component) shall support without failure its own
    weight and at least ``factor`` (4) times the maximum intended load.
    Required ultimate = self_weight + factor x MIL.  Returns required, ratio and ok."""
    req = self_weight + factor * max_intended_load
    return {"required_ultimate": req.to("lbf"), "provided": ultimate_capacity.to("lbf"),
            "ratio": float(ultimate_capacity / req), "ok": bool(ultimate_capacity >= req * (1 - 1e-12))}


@strict(max_intended_load="lbf", plank_capacity="lbf", plank_width="inch", min_width="inch",
        plank_weight="lbf", platform_self_weight="lbf", frame_width="inch", max_open_space="inch")
def scaffold_planks(max_intended_load, plank_capacity, plank_width, min_width=Q_(18, "inch"),
                    factor: float = 4.0, plank_weight=Q_(0, "lbf"),
                    platform_self_weight=Q_(0, "lbf"), frame_width=None,
                    max_open_space=Q_(1, "inch")) -> dict:
    """Planks per platform bay, satisfying ALL of:

    - capacity, 1926.451(a)(1): the platform supports its OWN WEIGHT plus ``factor`` (4) x the
      maximum intended load: n * plank_capacity >= platform_self_weight + n * plank_weight
      + factor * MIL  (plank_weight = weight of one plank in the bay; platform_self_weight =
      any other dead weight carried by the planks). Leaving the self-weight out is a common
      error that can under-plank by one;
    - width, 1926.451(b)(2): n * plank_width >= min_width (18 in);
    - full planking, 1926.451(b)(1)(i)/(ii) (when ``frame_width``, the clear width between
      the uprights, is given): open space = frame_width - n * plank_width <= max_open_space.
      1 in is the rule (b)(1)(i); 9.5 in is allowed only where a wider space is shown to be
      necessary and the platform is planked as fully as possible (b)(1)(ii) -- pass
      max_open_space="9.5 in" if the project documents adopt that.

    Returns the governing n, n by each rule, platform width, open space, the required and
    provided capacity and ok flags. ok is False when no n fits within frame_width."""
    net = plank_capacity - plank_weight
    if net.magnitude <= 0:
        raise ValueError("plank weight >= plank capacity")
    n_cap = math.ceil(float((factor * max_intended_load + platform_self_weight) / net) - 1e-9)
    n_w = math.ceil(float(min_width / plank_width) - 1e-9)
    n_full = 0
    if frame_width is not None:
        n_full = math.ceil(float((frame_width - max_open_space) / plank_width) - 1e-9)
    n = max(n_cap, n_w, n_full, 1)
    req = factor * max_intended_load + platform_self_weight + n * plank_weight
    out = {"planks": n, "by_capacity": n_cap, "by_width": n_w,
           "platform_width": (n * plank_width).to("inch"),
           "platform_capacity": (n * plank_capacity).to("lbf"),
           "required_capacity": req.to("lbf"),
           "capacity_ok": bool(n * plank_capacity >= req * (1 - 1e-12))}
    if frame_width is not None:
        n_max = math.floor(float(frame_width / plank_width) + 1e-9)
        out.update(by_full_planking=n_full, max_planks_in_frame=n_max,
                   open_space=(frame_width - n * plank_width).to("inch"),
                   fits=bool(n <= n_max))
    out["ok"] = out["capacity_ok"] and out.get("fits", True)
    return out


@strict(frame_width="inch", platform_width="inch", max_open_space="inch")
def scaffold_open_space_check(frame_width, platform_width, max_open_space=Q_(1, "inch")) -> dict:
    """1926.451(b)(1): each platform fully planked between the front uprights and the guardrail
    supports. (i) space between adjacent units and between the platform and the uprights
    <= 1 in; (ii) where a wider space is shown to be necessary, plank as fully as possible and
    the remaining open space <= 9.5 in (pass max_open_space="9.5 in" when that applies)."""
    gap = frame_width - platform_width
    return {"open_space": gap.to("inch"), "limit": max_open_space.to("inch"),
            "ok": bool(gap <= max_open_space * (1 + 1e-12))}


@strict(face_length="ft", bay_length="ft")
def scaffold_bays(face_length, bay_length) -> int:
    """Number of bays along a face: ceil(face length / bay length)."""
    return math.ceil(float(face_length / bay_length) - 1e-9)


@strict(height="ft", base_width="ft", lift_height="ft", narrow_width="ft", narrow_interval="ft",
        wide_interval="ft", first_member="ft")
def scaffold_tie_levels(height, base_width, lift_height=None, members=None, ratio: float = 4.0,
                        narrow_width=Q_(3, "ft"), narrow_interval=Q_(20, "ft"), wide_interval=Q_(26, "ft"),
                        rule: str = "closest", first_member=None) -> dict:
    """Vertical tie (guy / brace) levels of a supported scaffold, 29 CFR 1926.451(c)(1)(ii).

    Ties are required when height / base width > ``ratio`` (4).  They are installed at the
    horizontal member closest to the 4:1 height, then repeated vertically at horizontal members
    every 20 ft or less (scaffold 3 ft wide or less) or 26 ft or less (wider than 3 ft); the
    top tie is placed no farther than the 4:1 height from the top.

    Horizontal members are at ``members`` (list of elevations above the base) or every
    ``lift_height`` (frame height) from ``first_member`` (default one lift) up to the height.
    rule="closest": each tie at the member closest to its nominal level (4b, 4b + s, ...);
    rule="not_exceeding": each subsequent tie at the highest member not more than s above the
    previous tie (never exceeds the interval).  Extra ties are added until top - last tie <= 4b.
    Returns the tie elevations (ft), the nominal levels, the interval used and h/b."""
    H, b = mag(height, "ft"), mag(base_width, "ft")
    hb = H / b
    s = mag(narrow_interval if b <= mag(narrow_width, "ft") + 1e-9 else wide_interval, "ft")
    if members is not None:
        mem = sorted(mag(require(m, "ft", "members"), "ft") for m in members)
    elif lift_height is not None:
        lh = mag(lift_height, "ft")
        z = mag(first_member, "ft") if first_member is not None else lh
        mem = []
        while z <= H + 1e-9:
            mem.append(round(z, 9))
            z += lh
    else:
        raise ValueError("give lift_height or members")
    if hb <= ratio + 1e-12:
        return {"tie_levels_ft": [], "required": False, "height_to_base": hb, "interval_ft": s, "nominal_ft": []}
    if not mem:
        raise ValueError("no horizontal members below the scaffold height")
    z4 = ratio * b

    def closest(z):
        return min(mem, key=lambda m: (abs(m - z), m))

    ties, nominal = [closest(z4)], [z4]
    while H - ties[-1] > z4 + 1e-9:
        if rule == "closest":
            nz = nominal[-1] + s
            t = closest(nz)
            if t <= ties[-1]:
                t = min([m for m in mem if m > ties[-1]], default=ties[-1])
        elif rule == "not_exceeding":
            nz = ties[-1] + s
            cands = [m for m in mem if ties[-1] < m <= nz + 1e-9]
            if not cands:
                raise ValueError("no horizontal member within the tie interval above the previous tie")
            t = max(cands)
        else:
            raise ValueError("rule must be 'closest' or 'not_exceeding'")
        if t == ties[-1]:
            break
        nominal.append(nz)
        ties.append(t)
    return {"tie_levels_ft": ties, "required": True, "height_to_base": hb, "interval_ft": s,
            "nominal_ft": nominal, "four_to_one_height_ft": z4,
            "top_gap_ok": H - ties[-1] <= z4 + 1e-9}


@strict(length="ft", max_spacing="ft")
def scaffold_tie_columns(length, max_spacing=Q_(30, "ft")) -> dict:
    """Horizontal tie positions along the scaffold, 1926.451(c)(1)(ii): at each end and at
    horizontal intervals not exceeding 30 ft measured from one end.
    Columns = ceil(L / s) + 1 (2 at minimum); positions evenly spaced."""
    L, s = mag(length, "ft"), mag(max_spacing, "ft")
    n = max(math.ceil(L / s - 1e-9), 1) + 1
    return {"columns": n, "positions_ft": [L * i / (n - 1) for i in range(n)], "spacing_ft": L / (n - 1)}


@strict(toprail_height="inch", platform_height="ft", front_edge_gap="inch", platform_width="inch")
def scaffold_platform_check(platform_height=None, toprail_height=None, front_edge_gap=None,
                            platform_width=None, front_guardrail: bool = False,
                            min_toprail=Q_(38, "inch"), max_toprail=Q_(45, "inch"),
                            fall_height=Q_(10, "ft"), min_width=Q_(18, "inch"),
                            max_front_gap=Q_(14, "inch")) -> dict:
    """Platform rules of 29 CFR 1926.451: width >= 18 in (b)(2); front edge <= 14 in from the
    work unless a front guardrail (b)(3); fall protection above 10 ft (g)(1); toprail 38-45 in
    (g)(4)(ii); access needed above 2 ft (e)(1).  Each supplied item is checked."""
    out = {"checks": {}}
    c = out["checks"]
    if platform_width is not None:
        c["width"] = platform_width >= require(min_width, "inch", "min_width")
    if front_edge_gap is not None:
        c["front_edge"] = bool(front_guardrail or front_edge_gap <= require(max_front_gap, "inch", "max_front_gap"))
    if platform_height is not None:
        out["fall_protection_required"] = bool(platform_height > require(fall_height, "ft", "fall_height"))
        out["access_required"] = bool(platform_height > Q_(2, "ft"))
    if toprail_height is not None:
        c["toprail"] = bool(min_toprail <= toprail_height <= max_toprail)
    out["ok"] = all(bool(v) for v in c.values())
    return out


@strict(length="ft", overhang="inch")
def plank_end_check(overhang, length) -> dict:
    """Plank / platform end overhang beyond the support centreline, 1926.451(b)(4)-(5):
    at least 6 in (unless cleated or restrained) and not more than 12 in for platforms 10 ft
    or shorter, 18 in for longer platforms (unless designed for the cantilever or guarded)."""
    o, L = mag(overhang, "inch"), mag(length, "ft")
    mx = 12.0 if L <= 10 + 1e-9 else 18.0
    return {"min_ok": o >= 6.0 - 1e-9, "max_ok": o <= mx + 1e-9, "max_in": mx, "ok": 6.0 - 1e-9 <= o <= mx + 1e-9}


@strict(leg_load="lbf", sill_area="ft**2", allowable="psf", sill_width="ft", sill_length="ft")
def mudsill_bearing(leg_load, allowable, sill_area=None, sill_width=None, sill_length=None, legs: int = 1) -> dict:
    """Ground bearing under a mud sill (1926.451(c)(2) adequate firm foundation):
    q = legs x leg load / bearing area <= allowable.  Area = sill_area or width x length."""
    A = sill_area if sill_area is not None else sill_width * sill_length
    qv = (legs * leg_load / A).to("psf")
    return {"pressure": qv, "allowable": allowable.to("psf"), "ok": bool(qv <= allowable * (1 + 1e-12)),
            "required_area": (legs * leg_load / allowable).to("ft**2")}


# =============================================================================================
# shores and columns
# =============================================================================================

def interpolate_table(x, xs: list, ys: list, extrapolate: bool = False):
    """Linear interpolation in a capacity table (x ascending).  Quantities keep units.  Outside the
    table raises unless ``extrapolate`` (then the end segment is extended)."""
    def m(v, ref):
        return float(v.to(ref.units).magnitude) if isinstance(v, pint.Quantity) else float(v)
    xu = xs[0] if isinstance(xs[0], pint.Quantity) else None
    yu = ys[0] if isinstance(ys[0], pint.Quantity) else None
    X = [m(v, xu) if xu is not None else float(v) for v in xs]
    Y = [m(v, yu) if yu is not None else float(v) for v in ys]
    xv = m(x, xu) if xu is not None else float(x)
    if any(b <= a for a, b in zip(X, X[1:])):
        raise ValueError("table x values must be strictly ascending")
    if (xv < X[0] - 1e-9 or xv > X[-1] + 1e-9) and not extrapolate:
        raise ValueError(f"{xv} outside table range {X[0]}..{X[-1]}")
    if xv <= X[0]:
        i = 0
    elif xv >= X[-1]:
        i = len(X) - 2
    else:
        i = max(k for k in range(len(X) - 1) if X[k] <= xv)
    y = Y[i] + (Y[i + 1] - Y[i]) * (xv - X[i]) / (X[i + 1] - X[i])
    return Q_(y, yu.units) if yu is not None else y


@strict(E="psi", I="inch**4", L="ft")
def euler_buckling(E, I, L, K: float = 1.0, FS: float = 1.0) -> dict:
    """Euler critical load Pcr = pi^2 E I / (K L)^2 and allowable Pcr / FS (elastic, pin-ended
    equivalent length K L)."""
    P = (math.pi ** 2 * E * I / (K * L) ** 2).to("lbf")
    return {"Pcr": P, "allowable": P / FS, "KL": (K * L).to("ft")}


@strict(Fy="psi", E="psi", Ag="inch**2", r="inch", L="ft")
def aisc_column_e3(Fy, Ag, r, L, K: float = 1.0, E=Q_(29000, "ksi"), phi: float = 0.90,
                   omega: float = 1.67) -> dict:
    """Flexural buckling of members without slender elements, AISC 360-16 E3.

    Lc = K L; Fe = pi^2 E / (Lc/r)^2 (E3-4);
    Lc/r <= 4.71 sqrt(E/Fy) (Fy/Fe <= 2.25): Fcr = 0.658^(Fy/Fe) Fy (E3-2); else Fcr = 0.877 Fe (E3-3);
    Pn = Fcr Ag (E3-1); LRFD phi_c Pn (phi = 0.90), ASD Pn / Omega (1.67).
    ``r`` is the governing (least) radius of gyration.  Lc/r > 200 is flagged (E2 user note)."""
    Lc = (K * L).to("inch")
    sl = float(Lc / r)
    Fe = (math.pi ** 2 * E / sl ** 2).to("ksi")
    lim = 4.71 * math.sqrt(float(E / Fy))
    if sl <= lim:
        Fcr = (0.658 ** float(Fy / Fe)) * Fy
        eq = "E3-2 (inelastic)"
    else:
        Fcr = 0.877 * Fe
        eq = "E3-3 (elastic)"
    Pn = (Fcr * Ag).to("kip")
    return {"Lc_over_r": sl, "Fe": Fe, "Fcr": Fcr.to("ksi"), "Pn": Pn, "phiPn": phi * Pn, "Pn_over_omega": Pn / omega,
            "equation": eq, "limit_4_71": lim, "slenderness_over_200": sl > 200}


# ---- NDS 2018 timber -------------------------------------------------------------------------

def nds_cp(FcE_over_Fc_star: float, c: float = 0.8) -> float:
    """Column stability factor, NDS 2018 Eq. 3.7-1:
    CP = (1 + a)/(2c) - sqrt([(1 + a)/(2c)]^2 - a/c),  a = FcE / Fc*.
    c = 0.8 sawn lumber, 0.85 round timber poles and piles, 0.9 structural glued laminated
    timber, structural composite lumber and CLT."""
    a = float(FcE_over_Fc_star)
    x = (1 + a) / (2 * c)
    return x - math.sqrt(x * x - a / c)


@strict(Fc="psi", Emin="psi", b="inch", d="inch", le="ft", le_b="ft", le_d="ft", P="lbf")
def nds_column(Fc, Emin, b, d, le=None, le_b=None, le_d=None, CD: float = 1.0, CM: float = 1.0,
               Ct: float = 1.0, CF: float = 1.0, Ci: float = 1.0, CT: float = 1.0, c: float = 0.8,
               slenderness_limit: float = 50.0, P=None) -> dict:
    """Axially loaded solid rectangular timber column, NDS 2018 3.7.

    Fc* = Fc CD CM Ct CF Ci (Fc multiplied by all applicable factors except CP);
    Emin' = Emin CM Ct Ci CT; FcE = 0.822 Emin' / (le/d)^2 for the governing axis
    (largest le/d; ``le`` applies to both axes unless le_b / le_d given);
    CP Eq. 3.7-1; Fc' = Fc* CP; allowable P = Fc' b d.  le/d <= 50 (3.7.1.4; 75 permitted
    during construction) -- pass ``slenderness_limit``.  All adjustment factors are inputs from
    the NDS Supplement / project documents (CD load duration, CM wet service, Ct temperature,
    CF size, Ci incising, CT buckling stiffness)."""
    lb = le_b if le_b is not None else le
    ld = le_d if le_d is not None else le
    if lb is None or ld is None:
        raise ValueError("give le (or le_b and le_d)")
    sb = float(lb / b)
    sd = float(ld / d)
    sl = max(sb, sd)
    Fcs = Fc * CD * CM * Ct * CF * Ci
    Em = Emin * CM * Ct * Ci * CT
    FcE = 0.822 * Em / sl ** 2
    a = float(FcE / Fcs)
    CP = nds_cp(a, c)
    Fcp = Fcs * CP
    cap = (Fcp * b * d).to("lbf")
    out = {"le_over_d": sl, "Fc_star": Fcs.to("psi"), "Emin_prime": Em.to("psi"), "FcE": FcE.to("psi"),
           "CP": CP, "Fc_prime": Fcp.to("psi"), "P_allow": cap, "slenderness_ok": sl <= slenderness_limit + 1e-9}
    if P is not None:
        out["fc"] = (P / (b * d)).to("psi")
        out["ratio"] = float(P / cap)
        out["ok"] = bool(P <= cap) and out["slenderness_ok"]
    return out


@strict(lu="ft", d="inch")
def nds_effective_length(lu, d, case: str = "uniform_simple") -> pint.Quantity:
    """Effective unbraced length le for bending members, NDS 2018 Table 3.3.3 (common cases):
    "cantilever_uniform": lu/d < 7: 1.33 lu, else 0.90 lu + 3d;
    "cantilever_point_end": lu/d < 7: 1.87 lu, else 1.44 lu + 3d;
    "uniform_simple": lu/d < 7: 2.06 lu, else 1.63 lu + 3d;
    "point_center_no_brace": lu/d < 7: 1.80 lu, else 1.37 lu + 3d;
    "point_center_braced": 1.11 lu;  "two_equal_points_braced": 1.68 lu;
    "any" (conservative for any loading, lu/d < 7: 2.06 lu; 7 <= lu/d <= 14.3: 1.63 lu + 3d;
    lu/d > 14.3: 1.84 lu)."""
    L, D = mag(lu, "inch"), mag(d, "inch")
    r = L / D
    t = {"cantilever_uniform": (1.33, 0.90, 3), "cantilever_point_end": (1.87, 1.44, 3),
         "uniform_simple": (2.06, 1.63, 3), "point_center_no_brace": (1.80, 1.37, 3)}
    if case in t:
        a1, a2, k = t[case]
        le = a1 * L if r < 7 else a2 * L + k * D
    elif case == "point_center_braced":
        le = 1.11 * L
    elif case == "two_equal_points_braced":
        le = 1.68 * L
    elif case == "any":
        le = 2.06 * L if r < 7 else (1.63 * L + 3 * D if r <= 14.3 else 1.84 * L)
    else:
        raise ValueError(f"unknown case {case!r}")
    return Q_(le, "inch").to("ft")


@strict(Fb="psi", Emin="psi", b="inch", d="inch", le="ft", M="lbf*ft")
def nds_beam(Fb, Emin, b, d, le, CD: float = 1.0, CM: float = 1.0, Ct: float = 1.0, CF: float = 1.0,
             Cfu: float = 1.0, Ci: float = 1.0, Cr: float = 1.0, CT: float = 1.0, M=None) -> dict:
    """Bending of a rectangular timber beam about its strong axis with lateral stability, NDS 2018
    3.3.3: RB = sqrt(le d / b^2) <= 50 (Eq. 3.3-5); FbE = 1.20 Emin' / RB^2;
    Fb* = Fb CD CM Ct CF Cfu Ci Cr (all factors except CL); CL = (1 + a)/1.9 -
    sqrt([(1 + a)/1.9]^2 - a/0.95), a = FbE / Fb* (Eq. 3.3-6); Fb' = Fb* CL (sawn lumber: CL and
    Cfu not combined in practice; CV for glulam is not applied here).  S = b d^2 / 6."""
    RB = math.sqrt(float(le * d / b ** 2))
    Em = Emin * CM * Ct * Ci * CT
    FbE = 1.20 * Em / RB ** 2
    Fbs = Fb * CD * CM * Ct * CF * Cfu * Ci * Cr
    a = float(FbE / Fbs)
    x = (1 + a) / 1.9
    CL = x - math.sqrt(x * x - a / 0.95)
    Fbp = Fbs * CL
    S = (b * d ** 2 / 6).to("inch**3")
    Mall = (Fbp * S).to("lbf*ft")
    out = {"RB": RB, "RB_ok": RB <= 50, "FbE": FbE.to("psi"), "Fb_star": Fbs.to("psi"), "CL": CL,
           "Fb_prime": Fbp.to("psi"), "S": S, "M_allow": Mall}
    if M is not None:
        out["fb"] = (M / S).to("psi")
        out["ratio"] = float(M / Mall)
        out["ok"] = bool(M <= Mall) and RB <= 50
    return out


@strict(Fv="psi", b="inch", d="inch", V="lbf")
def nds_shear(Fv, b, d, V=None, CD: float = 1.0, CM: float = 1.0, Ct: float = 1.0, Ci: float = 1.0) -> dict:
    """Shear parallel to grain of a rectangular member, NDS 2018 3.4.2: fv = 3V/(2bd) <= Fv' =
    Fv CD CM Ct Ci; allowable V = 2 Fv' b d / 3."""
    Fvp = Fv * CD * CM * Ct * Ci
    Va = (2 * Fvp * b * d / 3).to("lbf")
    out = {"Fv_prime": Fvp.to("psi"), "V_allow": Va}
    if V is not None:
        out["fv"] = (1.5 * V / (b * d)).to("psi")
        out["ok"] = bool(V <= Va)
    return out


@strict(Fc_perp="psi", lb="inch", P="lbf", area="inch**2")
def nds_bearing_perp(Fc_perp, area, P=None, lb=None, CM: float = 1.0, Ct: float = 1.0, Ci: float = 1.0) -> dict:
    """Compression perpendicular to grain (e.g. a shore post or base plate on a timber sill),
    NDS 2018 3.10.2/3.10.4: Fc_perp' = Fc_perp CM Ct Ci Cb, bearing area factor
    Cb = (lb + 0.375)/lb for lb < 6 in (lb in inches, bearing not nearer than 3 in to the member
    end), else 1.0."""
    Cb = 1.0
    if lb is not None:
        L = mag(lb, "inch")
        Cb = (L + 0.375) / L if L < 6 else 1.0
    Fp = Fc_perp * CM * Ct * Ci * Cb
    Pa = (Fp * area).to("lbf")
    out = {"Cb": Cb, "Fc_perp_prime": Fp.to("psi"), "P_allow": Pa}
    if P is not None:
        out["fc_perp"] = (P / area).to("psi")
        out["ok"] = bool(P <= Pa)
    return out


# ---- base plates ------------------------------------------------------------------------------

@strict(fc="psi", A1="inch**2", A2="inch**2")
def concrete_bearing(fc, A1, A2=None, phi: float = 0.65, omega: float = 2.31) -> dict:
    """Concrete bearing strength under a base plate, AISC 360-16 J8:
    Pp = 0.85 fc' A1 (full area, J8-1) or 0.85 fc' A1 sqrt(A2/A1) <= 1.7 fc' A1 (J8-2);
    LRFD phi_c = 0.65, ASD Omega_c = 2.31."""
    r = 1.0 if A2 is None else min(math.sqrt(float(A2 / A1)), 2.0)
    Pp = (0.85 * fc * A1 * r).to("kip")
    return {"Pp": Pp, "phiPp": phi * Pp, "Pp_over_omega": Pp / omega, "sqrt_A2_A1": r}


@strict(P="lbf", B="inch", N="inch", d="inch", bf="inch", Fy="psi", fc="psi", A2="inch**2")
def base_plate_thickness(P, B, N, d, bf, Fy, fc, A2=None, section: str = "W", design: str = "LRFD") -> dict:
    """Minimum base plate thickness for a concentrically loaded column, AISC Design Guide 1
    (2nd ed.) Sec. 3.1: m = (N - 0.95 d)/2, n = (B - 0.8 bf)/2 (W shape; "HSS": 0.95 both
    ways; "pipe": 0.8 D both ways with d = bf = D), n' = sqrt(d bf)/4 (W shapes only),
    X = [4 d bf / (d + bf)^2] Pu / (phi Pp), lambda = 2 sqrt(X) / (1 + sqrt(1 - X)) <= 1,
    l = max(m, n, lambda n');  LRFD t = l sqrt(2 Pu / (0.9 Fy B N));
    ASD t = l sqrt(2 Pa 1.67 / (Fy B N)).  Bearing per AISC 360 J8 (``concrete_bearing``).
    ``P`` is Pu (LRFD) or Pa (ASD)."""
    A1 = B * N
    cb = concrete_bearing(fc, A1, A2)
    sec = section.upper()
    fm, fn = {"W": (0.95, 0.80), "HSS": (0.95, 0.95), "PIPE": (0.80, 0.80)}[sec]
    m = (N - fm * d) / 2
    n = (B - fn * bf) / 2
    if design.upper() == "LRFD":
        avail = cb["phiPp"]
        k = 2 * P / (0.9 * Fy * B * N)
    else:
        avail = cb["Pp_over_omega"]
        k = 2 * P * 1.67 / (Fy * B * N)
    lam_np = Q_(0, "inch")
    X = None
    lam = None
    if sec == "W":
        X = float(4 * d * bf / (d + bf) ** 2 * P / avail)
        lam = min(1.0, 2 * math.sqrt(X) / (1 + math.sqrt(max(1 - X, 0.0)))) if X <= 1 else 1.0
        lam_np = lam * (d * bf) ** 0.5 / 4
    l_ = max(m.to("inch"), n.to("inch"), lam_np.to("inch"))
    t = (l_ * k.to("dimensionless") ** 0.5).to("inch")
    return {"t_min": t, "m": m.to("inch"), "n": n.to("inch"), "lambda_n_prime": lam_np.to("inch"), "X": X,
            "lambda": lam, "l": l_, "bearing_available": avail, "bearing_ok": bool(P <= avail)}


# =============================================================================================
# cranes
# =============================================================================================

@strict(radius="ft")
def crane_chart_capacity(radius, chart_radii: list, chart_capacities: list, derate: float = 1.0,
                         extrapolate: bool = False) -> dict:
    """Rated capacity at a radius by linear interpolation in a load chart (radii ascending,
    capacities in force/mass units).  ``derate`` multiplies the chart (e.g. 0.75 / 0.85 rules
    of a lift plan).  Outside the chart raises unless ``extrapolate``.  Interpolation is what
    the task document permits; many manufacturers require the next longer radius instead --
    pass the chart value then."""
    radii = [require(r, "ft", "chart_radii") if not isinstance(r, (int, float)) else Q_(r, "ft") for r in chart_radii]
    cap = interpolate_table(radius, radii, list(chart_capacities), extrapolate=extrapolate)
    if not isinstance(cap, pint.Quantity):
        raise ValueError("chart capacities need units (e.g. '15500 lbf')")
    return {"rated": cap, "allowed": cap * derate}


def plan_distance(a, b) -> pint.Quantity:
    """Horizontal distance between two plan points (x, y) given as length quantities, e.g. a
    crane standing position and a pick or zone centroid."""
    ax, ay = (require(v, "ft", "a") for v in a)
    bx, by = (require(v, "ft", "b") for v in b)
    return (((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5).to("ft")


@strict(load="lbf", radius="ft", rigging="lbf")
def crane_lift_check(load, radius, chart_radii: list, chart_capacities: list, rigging=Q_(0, "lbf"),
                     max_radius=None, percent_of_chart: float = 100.0) -> dict:
    """Pick check: gross load (load + rigging, hook block, etc.) <= percent_of_chart/100 x the
    interpolated rated capacity at the radius, and radius <= max working radius."""
    gross = (load + rigging).to("lbf")
    cc = crane_chart_capacity(radius, chart_radii, chart_capacities, percent_of_chart / 100.0)
    rad_ok = True if max_radius is None else bool(radius <= require(max_radius, "ft", "max_radius"))
    return {"gross_load": gross, "rated": cc["rated"].to("lbf"), "allowed": cc["allowed"].to("lbf"),
            "utilisation": float(gross / cc["allowed"]), "ok": bool(gross <= cc["allowed"]) and rad_ok,
            "radius_ok": rad_ok}


TABLE_A_1408 = [(50, 10), (200, 15), (350, 20), (500, 25), (750, 35), (1000, 45)]


@strict(voltage="V")
def power_line_min_clearance(voltage) -> dict:
    """Minimum clearance distance from energized overhead lines, 29 CFR 1926.1408 Table A:
    up to 50 kV 10 ft; > 50-200 kV 15 ft; > 200-350 kV 20 ft; > 350-500 kV 25 ft;
    > 500-750 kV 35 ft; > 750-1000 kV 45 ft; over 1000 kV as established by the utility owner /
    a registered professional engineer.  Also returns the 1926.1408(a)(2) trigger distance
    (20 ft up to 350 kV, 50 ft over 350 kV) within which Option (1), (2) or (3) applies."""
    kv = mag(voltage, "kV")
    for lim, ft in TABLE_A_1408:
        if kv <= lim + 1e-9:
            return {"min_clearance": Q_(ft, "ft"), "band_kV": lim, "trigger_distance": Q_(20 if kv <= 350 else 50, "ft")}
    return {"min_clearance": None, "band_kV": None, "trigger_distance": Q_(50, "ft"),
            "note": "over 1000 kV: as established by the utility owner/operator or a registered PE"}


@strict(distance_to_line="ft", needed_radius="ft", voltage="V", max_radius="ft")
def power_line_demarcation(distance_to_line, needed_radius, voltage, max_radius=None) -> dict:
    """1926.1408(a)(2) Option (3) work-zone demarcation for a crane at a standing position:
    Table A minimum approach for the voltage; the demarcated radius must be at least the radius
    the work needs and at most (distance from the crane to the line - minimum approach).
    Also reports whether the crane at its maximum working radius could come within the
    1926.1408(a)(2) trigger distance (20 ft / 50 ft) of the line."""
    t = power_line_min_clearance(voltage)
    if t["min_clearance"] is None:
        raise ValueError("over 1000 kV: clearance must be established by the utility")
    upper = (distance_to_line - t["min_clearance"]).to("ft")
    out = {"min_approach": t["min_clearance"], "max_demarcated_radius": upper,
           "feasible": bool(needed_radius <= upper), "needed_radius": needed_radius.to("ft")}
    if max_radius is not None:
        out["within_trigger_at_max_radius"] = bool(distance_to_line - max_radius < t["trigger_distance"])
    return out


def outrigger_reactions(loads: list, supports: list) -> dict:
    """Support reactions of a rigid crane base on point supports (outriggers, crawler corners,
    tower-crane base corners).

    ``loads``: [{"W": force, "x": length, "y": length}] (crane, counterweight, load + hook at the
    radius and slew angle...).  ``supports``: [(x, y)] coordinates (lengths).
    The support reactions vary linearly over the plan (rigid base on equal-stiffness supports):
    R_i = a + b x_i + c y_i with sum R = V, sum R x = V xg, sum R y = V yg - for four supports
    in a rectangle this is the familiar R = V/4 +/- V ex/(2 a) +/- V ey/(2 b).  A support that
    would go into tension (lift off) is dropped and the rest re-solved (three supports are
    statically determinate).  Returns reactions, the resultant location and which lifted off."""
    W = [mag(require(l["W"], "lbf", "W"), "lbf") for l in loads]
    X = [mag(require(l["x"], "ft", "x"), "ft") for l in loads]
    Y = [mag(require(l["y"], "ft", "y"), "ft") for l in loads]
    V = sum(W)
    xg = sum(w * x for w, x in zip(W, X)) / V
    yg = sum(w * y for w, y in zip(W, Y)) / V
    pts = [(mag(require(p[0], "ft", "support x"), "ft"), mag(require(p[1], "ft", "support y"), "ft")) for p in supports]
    active = list(range(len(pts)))
    R = [0.0] * len(pts)
    lifted = []
    while True:
        P = np.array([[1.0, pts[i][0], pts[i][1]] for i in active])
        # minimise sum R^2 subject to equilibrium <=> R = P c with P^T P c = [V, V xg, V yg]
        rhs = np.array([V, V * xg, V * yg])
        c = np.linalg.lstsq(P.T @ P, rhs, rcond=None)[0]
        r = P @ c
        if len(active) <= 3 or r.min() >= -1e-9 * V:
            for k, i in enumerate(active):
                R[i] = float(r[k])
            break
        drop = active[int(np.argmin(r))]
        lifted.append(drop)
        active.remove(drop)
    stable = all(x >= -1e-6 * V for x in R)
    return {"reactions": [Q_(x, "lbf") for x in R], "max": Q_(max(R), "lbf"), "total": Q_(V, "lbf"),
            "resultant_xy_ft": (xg, yg), "lifted_off": lifted, "stable": stable}


@strict(reaction="lbf", pad_width="ft", pad_length="ft", allowable="psf", pad_weight="lbf")
def outrigger_pad(reaction, pad_width, pad_length=None, allowable=None, pad_weight=Q_(0, "lbf")) -> dict:
    """Bearing pressure under an outrigger float / pad / crane mat: q = (R + pad weight) / (B L)
    (square pad when pad_length omitted; uniform pressure, rigid pad).  With ``allowable``
    returns the check and the minimum square pad side sqrt(R / q_allow)."""
    L = pad_length if pad_length is not None else pad_width
    qv = ((reaction + pad_weight) / (pad_width * L)).to("psf")
    out = {"pressure": qv, "area": (pad_width * L).to("ft**2")}
    if allowable is not None:
        out["ok"] = bool(qv <= allowable * (1 + 1e-12))
        out["required_area"] = ((reaction + pad_weight) / allowable).to("ft**2")
        out["min_square_side"] = (out["required_area"] ** 0.5).to("ft")
    return out


# =============================================================================================
# rigging
# =============================================================================================

def sling_angle_factor(angle_deg: float) -> float:
    """Sling angle (load) factor 1 / sin(theta), theta measured from the HORIZONTAL
    (ASME B30.9; 60 deg -> 1.155, 45 deg -> 1.414, 30 deg -> 2.000)."""
    th = math.radians(float(angle_deg))
    if th <= 0 or th > math.pi / 2 + 1e-12:
        raise ValueError("sling angle must be in (0, 90] degrees from horizontal")
    return 1.0 / math.sin(th)


@strict(load="lbf", height="ft", length="ft")
def sling_tension(load, n_legs: int = 2, angle_deg: float | None = None, height=None, length=None,
                  effective_legs: int | None = None) -> dict:
    """Tension per leg of a symmetric multi-leg bridle with the hook over the centre of gravity:
    T = (W / n) / sin(theta) = (W / n) (L / H), theta from horizontal (ASME B30.9).
    ``effective_legs``: legs assumed to carry the load (rigging practice for 3- and 4-leg
    bridles on rigid loads is 2 -- ASME B30.9 / P30.1).  Gives theta from H/L if not given."""
    if angle_deg is None:
        if height is None or length is None:
            raise ValueError("give angle_deg or height and length of the leg")
        angle_deg = math.degrees(math.asin(float(height / length)))
    n = effective_legs or n_legs
    f = sling_angle_factor(angle_deg)
    T = (load / n * f).to("lbf")
    return {"tension": T, "angle_factor": f, "angle_deg": angle_deg, "legs_carrying": n,
            "horizontal_component": (load / n / math.tan(math.radians(angle_deg))).to("lbf")}


@strict(load="lbf", d1="ft", d2="ft", height="ft")
def two_leg_unequal(load, d1, d2, height) -> dict:
    """Two-leg bridle with the hook directly above the centre of gravity, attachment points at
    horizontal distances d1 and d2 from the CG and a common vertical height H below the hook:
    vertical shares V1 = W d2/(d1 + d2), V2 = W d1/(d1 + d2); leg lengths L_i = sqrt(d_i^2 + H^2);
    tensions T_i = V_i L_i / H.  (Equal horizontal components: V1 d1 / H = V2 d2 / H.)"""
    V1 = (load * d2 / (d1 + d2)).to("lbf")
    V2 = (load * d1 / (d1 + d2)).to("lbf")
    L1 = ((d1 ** 2 + height ** 2) ** 0.5).to("ft")
    L2 = ((d2 ** 2 + height ** 2) ** 0.5).to("ft")
    T1 = (V1 * L1 / height).to("lbf")
    T2 = (V2 * L2 / height).to("lbf")
    return {"V1": V1, "V2": V2, "T1": T1, "T2": T2, "L1": L1, "L2": L2,
            "angle1_deg": math.degrees(math.atan2(float(height / Q_(1, 'ft')), float(d1 / Q_(1, 'ft')))),
            "angle2_deg": math.degrees(math.atan2(float(height / Q_(1, 'ft')), float(d2 / Q_(1, 'ft')))),
            "horizontal": (V1 * d1 / height).to("lbf")}


@strict(load="lbf", d1="ft", d2="ft")
def cg_load_share(load, d1, d2) -> dict:
    """Load on each of two lift points / cranes (tandem lift) from the CG position:
    R1 = W d2 / (d1 + d2), R2 = W d1 / (d1 + d2), d_i horizontal distance from point i to the
    CG (statics of a simply supported rigid load)."""
    return {"R1": (load * d2 / (d1 + d2)).to("lbf"), "R2": (load * d1 / (d1 + d2)).to("lbf")}


# =============================================================================================
# wind on temporary structures (ASCE 37-14)
# =============================================================================================

ASCE37_WIND_FACTORS = [(42 / 365.25, 0.75), (1.0, 0.80), (2.0, 0.85), (5.0, 0.90)]


@strict(duration="week")
def asce37_wind_factor(duration) -> float:
    """Construction-period wind speed factor applied to the ASCE/SEI 7-10 basic wind speed,
    ASCE/SEI 37-14 6.2.1: less than six weeks 0.75; from six weeks to one year 0.8; from one to
    two years 0.85; from two to five years 0.9; > 5 years 1.0 (no reduction; ASCE 37 covers
    construction exposure up to five years).  Values checked against the scraped 37-14 6.2.1
    text and S.K. Ghosh Associates, "Wind Loads on Temporary Structures"
    (https://www.skghoshassociates.com/blog/wind-loads-on-temporary-structures/); identical to
    ASCE 37-02.  Hurricane-prone regions (6.2.1.1): the 115 mph speed may be reduced by these
    factors only for a construction period between November 1 and June 30; commentary
    C6.2.1 permits factors below 0.75 for < 6 weeks only with a statistical analysis of local
    seasonal wind data.  Pass the factor explicitly to ``temporary_wind_pressure`` when a
    document gives it."""
    yrs = mag(duration, "year")
    if yrs < ASCE37_WIND_FACTORS[0][0] - 1e-9:
        return ASCE37_WIND_FACTORS[0][1]
    for lim, f in ASCE37_WIND_FACTORS[1:]:
        if yrs <= lim + 1e-12:
            return f
    return 1.0


@strict(V="mph", area="ft**2")
def temporary_wind_pressure(V, factor: float = 1.0, Kz: float = 1.0, Kzt: float = 1.0, Kd: float = 0.85,
                            G: float = 0.85, Cf: float = 1.0, area=None, Ke: float = 1.0) -> dict:
    """Wind on a temporary structure: design speed Vc = factor x V (ASCE 37-14 6.2.1 reduction),
    qz = 0.00256 Kz Kzt Kd Ke Vc^2 psf (V mph; ASCE 7-16 Eq. 26.10-1 form), p = qz G Cf and
    F = p Af for the projected area (open frames: use the gross area x solidity or the
    Cf of the member set as the governing document directs)."""
    Vc = float(factor) * mag(V, "mph")
    qz = 0.00256 * Kz * Kzt * Kd * Ke * Vc ** 2
    p = qz * G * Cf
    out = {"Vc": Q_(Vc, "mph"), "qz": Q_(qz, "psf"), "p": Q_(p, "psf")}
    if area is not None:
        out["F"] = Q_(p * mag(area, "ft**2"), "lbf")
    return out
