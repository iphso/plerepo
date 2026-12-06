"""Deep foundations: single-pile axial capacity (alpha, beta, Nordlund, Meyerhof SPT, toe
resistance), Broms lateral capacity, and pile-group efficiency / block failure.

References
- FHWA-NHI-16-009, Design and Construction of Driven Pile Foundations (GEC 12, Hannigan et al.
  2016), Vol. I Ch. 7: alpha method (Tomlinson; API RP 2A alpha), effective-stress beta method
  (Fellenius), Nordlund method (chart terms K_delta, C_F, delta/phi, alpha_t, N'q, q_L are
  read from the GEC 12 charts and passed as INPUTS), Meyerhof SPT method, group
  efficiency / block failure.
- Das, Principles of Foundation Engineering (PFE) 7th ed. Ch. 11: alpha / beta / lambda
  methods, Meyerhof toe, Broms lateral, Converse-Labarre efficiency,
  block capacity of groups in clay (Nc* from Skempton).
- API RP 2A-WSD: alpha = 0.5 psi^-0.5 (psi <= 1), 0.5 psi^-0.25 (psi > 1), alpha <= 1,
  psi = su / sigma'v.
- Broms (1964a,b) lateral capacity of piles in cohesive / cohesionless soils.

Conventions: depth z down from the ground surface (ft); forces in lbf (reported kip). Layer
dicts: thickness, gamma (moist above the water table, saturated below; the code subtracts water
below ``water_depth``), and the strength parameters the chosen method needs.
"""

from __future__ import annotations

import math
from typing import Sequence

from scipy.optimize import brentq

from ..units import Q_, mag, require, strict
from ._common import GAMMA_W_PCF, UW, check_layers, deg, ft, psf, uw

_PILE_LAYER_DIMS = {"thickness": "ft", "gamma": UW, "su": "psf", "c": "psf", "fs_max": "psf"}


# ---------------------------------------------------------------------------------------------
# side-friction building blocks
# ---------------------------------------------------------------------------------------------

def alpha_api(su_over_sigma_v: float) -> float:
    """API RP 2A adhesion factor: alpha = 0.5 psi^-0.5 for psi <= 1, 0.5 psi^-0.25 for psi > 1,
    alpha <= 1.0, psi = su / sigma'v."""
    psi = float(su_over_sigma_v)
    if psi <= 0:
        raise ValueError("psi must be > 0")
    a = 0.5 * psi ** -0.5 if psi <= 1.0 else 0.5 * psi ** -0.25
    return min(a, 1.0)


def beta_coefficient(phi, OCR: float = 1.0, delta_over_phi: float = 1.0, K: float | None = None) -> dict:
    """beta = K tan(delta) (effective-stress method, Das PFE / Burland 1973):
    K = (1 - sin phi') sqrt(OCR) unless given, delta = delta_over_phi x phi'."""
    f = math.radians(deg(phi))
    k = (1 - math.sin(f)) * math.sqrt(float(OCR)) if K is None else float(K)
    d = float(delta_over_phi) * f
    return {"beta": k * math.tan(d), "K": k, "delta_deg": math.degrees(d)}


def nordlund_unit_side(sigma_v, phi, K_delta: float, C_F: float, delta_over_phi: float,
                       omega=0.0) -> "Q_":
    """Nordlund unit side resistance (FHWA-NHI-16-009 Ch. 7, Nordlund 1963/1979):
    fs = K_delta C_F sigma'v sin(delta + omega) / cos(omega), per unit pile-surface area
    (perimeter C_d x length).  K_delta, C_F (correction for delta/phi != 1) and delta/phi come
    from the GEC 12 charts for the pile type and displaced volume - pass them in.  omega = taper
    angle (0 for uniform piles)."""
    sv = psf(require(sigma_v, "psf", "sigma_v"))
    f = deg(phi)
    d = math.radians(float(delta_over_phi) * f)
    w = math.radians(deg(omega))
    return Q_(float(K_delta) * float(C_F) * sv * math.sin(d + w) / math.cos(w), "psf")


# ---------------------------------------------------------------------------------------------
# toe resistance
# ---------------------------------------------------------------------------------------------

@strict(su="psf", area="ft**2")
def toe_clay(su, area, Nc: float = 9.0) -> dict:
    """Toe resistance in clay Qp = Nc su Ap, Nc = 9 (Skempton; FHWA GEC 12, Das PFE)."""
    return {"Qp": Q_(float(Nc) * psf(su) * mag(area, "ft**2"), "lbf").to("kip"), "Nc": Nc}


@strict(sigma_v_toe="psf", area="ft**2", q_limit="psf")
def toe_sand_nordlund(sigma_v_toe, area, alpha_t: float, Nq_prime: float, q_limit=None) -> dict:
    """Nordlund/Thurman toe resistance (FHWA-NHI-16-009): Rp = alpha_t N'q p_t At <= q_L At,
    p_t = effective overburden at the toe (GEC 12 does not apply a limiting stress to p_t; the
    limiting unit toe resistance q_L from the chart caps it).  alpha_t, N'q, q_L: chart inputs."""
    qt = float(alpha_t) * float(Nq_prime) * psf(sigma_v_toe)
    capped = q_limit is not None and qt > psf(q_limit)
    if capped:
        qt = psf(q_limit)
    return {"Qp": Q_(qt * mag(area, "ft**2"), "lbf").to("kip"), "q_t": Q_(qt, "ksf"),
            "limited_by_qL": capped}


@strict(sigma_v_toe="psf", area="ft**2", pa="psf")
def toe_sand_meyerhof(sigma_v_toe, area, phi, Nq_star: float | None = None, pa=Q_(2116.2, "psf")) -> dict:
    """Meyerhof toe in sand (Das PFE 7th, Meyerhof's method):
    Qp = Ap q' Nq* <= Ap (0.5 pa Nq* tan phi'), Nq* read from Meyerhof's chart (input)."""
    if Nq_star is None:
        raise ValueError("pass Nq_star from Meyerhof's chart (Das PFE Fig. 11.13)")
    A = mag(area, "ft**2")
    q1 = A * psf(sigma_v_toe) * float(Nq_star)
    ql = A * 0.5 * psf(pa) * float(Nq_star) * math.tan(math.radians(deg(phi)))
    return {"Qp": Q_(min(q1, ql), "lbf").to("kip"), "Qp_unlimited": Q_(q1, "lbf").to("kip"),
            "Qp_limit": Q_(ql, "lbf").to("kip"), "limited": ql < q1}


@strict(D_b="ft", b="ft", area="ft**2")
def meyerhof_spt_toe(N160: float, D_b, b, area, soil: str = "sand") -> dict:
    """Meyerhof SPT toe resistance (FHWA-NHI-16-009 Ch. 7): q_t = 0.8 (N1)60 D_b / b (ksf)
    <= q_l = 8 (N1)60 ksf (sands and gravels) or 6 (N1)60 ksf (nonplastic silts).
    D_b = embedment into the bearing stratum, b = pile diameter/width; N160 averaged near the toe."""
    qt = 0.8 * float(N160) * ft(D_b) / ft(b)
    ql = (8.0 if soil == "sand" else 6.0) * float(N160)
    q = min(qt, ql)
    return {"Qp": Q_(q * 1000 * mag(area, "ft**2"), "lbf").to("kip"), "q_t": Q_(q, "ksf"),
            "q_l": Q_(ql, "ksf"), "limited": ql < qt}


def meyerhof_spt_side(N160: float, displacement: bool = True) -> "Q_":
    """Meyerhof SPT unit side resistance in cohesionless soil (FHWA-NHI-16-009):
    displacement piles fs = (N1)60 / 50 tsf <= 1 tsf; nondisplacement (H-piles)
    fs = (N1)60 / 100 tsf <= 1 tsf."""
    fs = min(float(N160) / (50.0 if displacement else 100.0), 1.0)
    return Q_(fs, "ton_force/ft**2").to("ksf")


# ---------------------------------------------------------------------------------------------
# layered single-pile capacity
# ---------------------------------------------------------------------------------------------

@strict(L="ft", perimeter="ft", toe_area="ft**2", water_depth="ft", sigma_v_limit="psf")
def pile_axial_capacity(layers: Sequence[dict], L, perimeter, toe_area, water_depth=None,
                        toe: dict | None = None, n_slices: int = 40, sigma_v_limit=None,
                        FS: float | None = None, resistance_factor: float | None = None) -> dict:
    """Static axial capacity of a single pile by layered integration.

    Each layer dict: thickness, gamma, method and its parameters:
      'alpha'    su, alpha (given) or alpha_rule='api' (API RP 2A from su/sigma'v)
                 fs = alpha su
      'beta'     beta (given) or phi (+ OCR, delta_over_phi, K) -> beta_coefficient;
                 fs = beta sigma'v
      'nordlund' phi, K_delta, C_F, delta_over_phi (+ omega); fs per ``nordlund_unit_side``
      'meyerhof_spt'  N160 (+ displacement); fs per ``meyerhof_spt_side``
      'none'     no side resistance (e.g. scour / downdrag zone / casing)
    optional fs_max (psf) caps the layer's unit side resistance.
    sigma'v at each slice from the layer unit weights and ``water_depth`` (water unit weight
    62.4 pcf); ``sigma_v_limit`` optionally caps sigma'v (critical-depth practice - not used by
    GEC 12, default None).  Side resistance = sum fs x perimeter x dz (midpoint rule,
    n_slices per layer).
    toe dict: {'method': 'clay', 'su':..} | {'method': 'nordlund', 'alpha_t', 'Nq_prime',
    'q_limit'} | {'method': 'meyerhof_spt', 'N160', 'D_b', 'b'} | {'method': 'beta_toe', 'Nt'}
    (q_t = Nt sigma'v toe, Fellenius) | {'method': 'given', 'q_t': psf}.
    Returns Qs, Qp, Qult, per-layer side resistance, sigma'v at the toe and, if given, the
    allowable Qult/FS or factored resistance_factor x Qult.
    """
    Lp = ft(L)
    per = ft(perimeter)
    At = mag(toe_area, "ft**2")
    zw = None if water_depth is None else ft(water_depth)
    lay = []
    for i, ly in enumerate(layers):
        chk = {k: require(v, _PILE_LAYER_DIMS[k], f"layers[{i}].{k}") if k in _PILE_LAYER_DIMS else v
               for k, v in ly.items()}
        lay.append(chk)
    svlim = None if sigma_v_limit is None else psf(sigma_v_limit)

    tops = []
    z = 0.0
    for ly in lay:
        tops.append(z)
        z += ft(ly["thickness"])
    if z < Lp - 1e-9:
        raise ValueError("layers do not reach the pile toe")

    def sigma_v(zz: float) -> float:
        s = 0.0
        for t, ly in zip(tops, lay):
            h = ft(ly["thickness"])
            seg = max(0.0, min(zz, t + h) - t)
            if seg <= 0:
                break
            s += uw(ly["gamma"]) * seg
        u = 0.0 if zw is None else max(0.0, zz - zw) * GAMMA_W_PCF
        sv = s - u
        return sv if svlim is None else min(sv, svlim)

    out_layers, Qs = [], 0.0
    for i, (t, ly) in enumerate(zip(tops, lay)):
        h = ft(ly["thickness"])
        zb = min(t + h, Lp)
        if zb <= t:
            break
        m = ly.get("method", "alpha")
        dz = (zb - t) / n_slices
        q_layer = 0.0
        fs_samples = []
        for k in range(n_slices):
            zc = t + (k + 0.5) * dz
            sv = sigma_v(zc)
            if m == "alpha":
                su = psf(ly["su"])
                if "alpha" in ly:
                    a = float(ly["alpha"])
                elif ly.get("alpha_rule", "api") == "api":
                    a = alpha_api(su / sv)
                else:
                    raise ValueError(f"layers[{i}]: give alpha or alpha_rule='api'")
                fs = a * su
            elif m == "beta":
                b = float(ly["beta"]) if "beta" in ly else beta_coefficient(
                    ly["phi"], ly.get("OCR", 1.0), ly.get("delta_over_phi", 1.0), ly.get("K"))["beta"]
                fs = b * sv
            elif m == "nordlund":
                fs = mag(nordlund_unit_side(Q_(sv, "psf"), ly["phi"], ly["K_delta"], ly["C_F"],
                                            ly["delta_over_phi"], ly.get("omega", 0.0)), "psf")
            elif m == "meyerhof_spt":
                fs = mag(meyerhof_spt_side(ly["N160"], ly.get("displacement", True)), "psf")
            elif m == "none":
                fs = 0.0
            else:
                raise ValueError(f"layers[{i}]: unknown method {m!r}")
            if ly.get("fs_max") is not None:
                fs = min(fs, psf(ly["fs_max"]))
            fs_samples.append(fs)
            q_layer += fs * per * dz
        Qs += q_layer
        out_layers.append({"top": Q_(t, "ft"), "bottom": Q_(zb, "ft"), "method": m,
                           "Qs": Q_(q_layer, "lbf").to("kip"),
                           "fs_avg": Q_(sum(fs_samples) / len(fs_samples), "psf")})

    sv_toe = sigma_v(Lp)
    Qp, toe_info = 0.0, {}
    if toe is not None:
        tm = toe.get("method")
        if tm == "clay":
            r = toe_clay(toe["su"], Q_(At, "ft**2"), toe.get("Nc", 9.0))
        elif tm == "nordlund":
            r = toe_sand_nordlund(Q_(sv_toe, "psf"), Q_(At, "ft**2"), toe["alpha_t"],
                                  toe["Nq_prime"], toe.get("q_limit"))
        elif tm == "meyerhof_spt":
            r = meyerhof_spt_toe(toe["N160"], toe["D_b"], toe["b"], Q_(At, "ft**2"),
                                 toe.get("soil", "sand"))
        elif tm == "beta_toe":
            r = {"Qp": Q_(float(toe["Nt"]) * sv_toe * At, "lbf").to("kip")}
        elif tm == "given":
            r = {"Qp": Q_(psf(require(toe["q_t"], "psf", "toe.q_t")) * At, "lbf").to("kip")}
        else:
            raise ValueError(f"unknown toe method {tm!r}")
        Qp = mag(r["Qp"], "lbf")
        toe_info = r
    Qu = Qs + Qp
    out = {"Qs": Q_(Qs, "lbf").to("kip"), "Qp": Q_(Qp, "lbf").to("kip"),
           "Qult": Q_(Qu, "lbf").to("kip"), "sigma_v_toe": Q_(sv_toe, "psf"),
           "layers": out_layers, "toe": toe_info}
    if FS is not None:
        out["Qallow"] = Q_(Qu / float(FS), "lbf").to("kip")
    if resistance_factor is not None:
        out["Qr"] = Q_(Qu * float(resistance_factor), "lbf").to("kip")
    return out


# ---------------------------------------------------------------------------------------------
# Broms lateral capacity
# ---------------------------------------------------------------------------------------------

@strict(D="ft", L="ft", cu="psf", My="lbf*ft", e="ft")
def broms_cohesive(D, L, cu, My, e=Q_(0, "ft"), head: str = "free") -> dict:
    """Broms (1964a) ultimate lateral load of a pile in cohesive soil (undrained, cu).

    Soil resistance zero over 1.5 D below the surface, then 9 cu D (per unit length).
    f = Hu / (9 cu D) = depth below 1.5D to the point of zero shear (max moment).
    Free head (load at height e above ground):
      short (soil failure): Mmax = Hu (e + 1.5D + 0.5f) = 2.25 cu D g^2, L = 1.5D + f + g;
      long (pile yields):   Hu (e + 1.5D + 0.5f) = My.
    Fixed head (e = 0):
      short:        Hu = 9 cu D (L - 1.5D);
      intermediate: My = 2.25 cu D g^2 - 9 cu D f (1.5D + 0.5f), g = L - 1.5D - f;
      long:         Hu = 2 My / (1.5D + 0.5f).
    Returns Hu (the least of the applicable modes), the governing mode and each mode's Hu.
    """
    d, l, c, my, ee = ft(D), ft(L), psf(cu), mag(My, "lbf*ft"), ft(e)
    k = 9 * c * d
    modes = {}
    if head == "free":
        def short(H):
            f = H / k
            g = l - 1.5 * d - f
            if g < 0:
                return -1e30
            return 2.25 * c * d * g * g - H * (ee + 1.5 * d + 0.5 * f)
        Hmax = k * (l - 1.5 * d)
        modes["short"] = brentq(short, 1e-9, Hmax, xtol=1e-9)
        modes["long"] = brentq(lambda H: H * (ee + 1.5 * d + 0.5 * H / k) - my, 1e-9, 1e12, xtol=1e-9)
    elif head == "fixed":
        modes["short"] = k * (l - 1.5 * d)

        def inter(H):
            f = H / k
            g = l - 1.5 * d - f
            return 2.25 * c * d * g * g - 9 * c * d * f * (1.5 * d + 0.5 * f) - my
        try:
            modes["intermediate"] = brentq(inter, 1e-9, k * (l - 1.5 * d), xtol=1e-9)
        except ValueError:
            pass
        modes["long"] = brentq(lambda H: H * (1.5 * d + 0.5 * H / k) - 2 * my, 1e-9, 1e12, xtol=1e-9)
    else:
        raise ValueError("head: free or fixed")
    gov = min(modes, key=modes.get)
    return {"Hu": Q_(modes[gov], "lbf").to("kip"), "mode": gov,
            "modes": {m: Q_(v, "lbf").to("kip") for m, v in modes.items()},
            "f": Q_(modes[gov] / k, "ft")}


@strict(D="ft", L="ft", gamma=UW, My="lbf*ft", e="ft")
def broms_cohesionless(D, L, gamma, phi, My, e=Q_(0, "ft"), head: str = "free") -> dict:
    """Broms (1964b) ultimate lateral load of a pile in cohesionless soil.
    Soil resistance 3 Kp gamma' z D, Kp = tan^2(45 + phi/2) (use buoyant gamma below water).
    Free head: short Hu = 0.5 gamma D L^3 Kp / (e + L);
               long  Hu (e + 0.54 sqrt(Hu / (gamma D Kp))) = My.
    Fixed head: short Hu = 1.5 gamma L^2 D Kp;
               intermediate My = 0.5 gamma D L^3 Kp - Hu L;
               long  Hu (e + 0.54 sqrt(Hu/(gamma D Kp))) = 2 My (e = 0 for a fixed head).
    Returns Hu = least applicable mode, the mode and each mode's Hu."""
    d, l, g, my, ee = ft(D), ft(L), uw(gamma), mag(My, "lbf*ft"), ft(e)
    kp = math.tan(math.radians(45 + deg(phi) / 2)) ** 2
    modes = {}
    longf = lambda H, Mt: H * (ee + 0.54 * math.sqrt(H / (g * d * kp))) - Mt
    if head == "free":
        modes["short"] = 0.5 * g * d * l ** 3 * kp / (ee + l)
        modes["long"] = brentq(longf, 1e-9, 1e12, args=(my,), xtol=1e-9)
    elif head == "fixed":
        modes["short"] = 1.5 * g * l * l * d * kp
        hi = (0.5 * g * d * l ** 3 * kp - my) / l
        if hi > 0:
            modes["intermediate"] = hi
        modes["long"] = brentq(longf, 1e-9, 1e12, args=(2 * my,), xtol=1e-9)
    else:
        raise ValueError("head: free or fixed")
    gov = min(modes, key=modes.get)
    return {"Hu": Q_(modes[gov], "lbf").to("kip"), "mode": gov, "Kp": kp,
            "modes": {m: Q_(v, "lbf").to("kip") for m, v in modes.items()}}


# ---------------------------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------------------------

@strict(D="ft", s="ft")
def converse_labarre(n1: int, n2: int, D, s) -> dict:
    """Converse-Labarre group efficiency (Das PFE 7th, pile groups):
    eta = 1 - theta [(n1 - 1) n2 + (n2 - 1) n1] / (90 n1 n2), theta = atan(D/s) in degrees;
    n1 rows x n2 piles per row, D pile diameter, s centre-to-centre spacing."""
    th = math.degrees(math.atan(ft(D) / ft(s)))
    n1, n2 = int(n1), int(n2)
    eta = 1 - th * ((n1 - 1) * n2 + (n2 - 1) * n1) / (90.0 * n1 * n2)
    return {"eta": eta, "theta_deg": th}


@strict(D="ft", s="ft", perimeter="ft")
def group_efficiency_perimeter(n1: int, n2: int, D, s, perimeter=None) -> dict:
    """Das PFE block-perimeter efficiency of a group in sand:
    eta = [2 (n1 + n2 - 2) s + 4 D] / (p n1 n2), p = pile perimeter (default pi D);
    eta > 1 is taken as 1 (eta_used)."""
    n1, n2 = int(n1), int(n2)
    p = math.pi * ft(D) if perimeter is None else ft(perimeter)
    eta = (2 * (n1 + n2 - 2) * ft(s) + 4 * ft(D)) / (p * n1 * n2)
    return {"eta": eta, "eta_used": min(eta, 1.0)}


@strict(Lg="ft", Bg="ft", L="ft", cu_base="psf")
def block_capacity_clay(Lg, Bg, L, cu_base, layers: Sequence[dict], Nc_star: float | None = None) -> dict:
    """Ultimate capacity of a pile group in clay as a block (Das PFE 7th / FHWA GEC 12):
    Qg = Lg Bg cu_base Nc* + sum 2 (Lg + Bg) cu_i dL_i.
    Lg, Bg: plan dimensions of the block (outside-to-outside of the piles), L pile length,
    layers: [{'thickness', 'cu'}] along the shaft from the surface.
    Nc*: given, or Skempton Nc* = 5 (1 + 0.2 L/Bg)(1 + 0.2 Bg/Lg) <= 9 (rectangular)."""
    lg, bg, l = ft(Lg), ft(Bg), ft(L)
    if Nc_star is None:
        Nc_star = min(5 * (1 + 0.2 * l / bg) * (1 + 0.2 * bg / lg), 9.0)
    side, z = 0.0, 0.0
    for i, ly in enumerate(layers):
        h = ft(require(ly["thickness"], "ft", f"layers[{i}].thickness"))
        use = max(0.0, min(z + h, l) - z)
        side += 2 * (lg + bg) * psf(require(ly["cu"], "psf", f"layers[{i}].cu")) * use
        z += h
    base = lg * bg * psf(cu_base) * float(Nc_star)
    return {"Qg_block": Q_(base + side, "lbf").to("kip"), "base": Q_(base, "lbf").to("kip"),
            "side": Q_(side, "lbf").to("kip"), "Nc_star": Nc_star}


def group_capacity(n: int, Q_single, eta: float = 1.0, Q_block=None) -> dict:
    """Group ultimate capacity = min(eta x n x Q_single, Q_block) (Das PFE / FHWA GEC 12:
    clay groups take the lesser of the sum of individual capacities and block failure)."""
    qs = require(Q_single, "lbf", "Q_single", allow_none=False)
    indiv = (float(eta) * int(n) * qs).to("kip")
    if Q_block is None:
        return {"Qg": indiv, "governs": "individual"}
    qb = require(Q_block, "lbf", "Q_block").to("kip")
    return {"Qg": min(indiv, qb), "governs": "block" if qb < indiv else "individual",
            "Q_individual_sum": indiv, "Q_block": qb}
