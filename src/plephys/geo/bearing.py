"""Shallow-foundation bearing capacity, contact pressure and stability.

General bearing-capacity equation (UFC 3-220-20 (DM7-2, 2025) Eq. 5-15; Das PFE 7th ed. Eq. 3.21):

    q_ult = c Nc Psi_c + q Nq Psi_q + 0.5 gamma B' Ngamma Psi_gamma,
    Psi = s * d * i * b * g  (shape, depth, load-inclination, base-tilt, ground-slope factors)

Methods implemented with their OWN factor sets (DM7-2 5-3.3: factors are not interchangeable):
  terzaghi  -- Terzaghi (1943) upper bound; shape factors only (DM7-2 Table 5-5).
               Ngamma: 'coduto' (Coduto et al. 2016 fit used in DM7-2 Table 5-2) or pass Ngamma=.
  meyerhof  -- Meyerhof (1963) (DM7-2 Table 5-6; Das PFE Table 3.4): Ng = (Nq-1) tan(1.4 phi).
  hansen    -- Brinch Hansen (1970) (DM7-2 Tables 5-7/5-8; Bowles 5th ed. Table 4-5):
               Ng = 1.5 (Nq-1) tan phi; phi = 0 uses Hansen's additive form (DM7-2 Eq. 5-21).
               variant='dm7_2' applies DM7-2 Table 5-8 literally (sc multiplied by cos phi,
               dc = 1 + k (1-sin phi)^2 Nq/Nc), which is lower than the de Beer/Vesic
               correspondence form used by default (dc = dq - (1-dq)/(Nc tan phi)).
  vesic     -- Vesic (1973/1975) (Das PFE Eq. 3.21 + Table 3.4 / GEC 6 Table 5-2 shape):
               Ng = 2 (Nq+1) tan phi; inclination with exponent m = (2 + B/L)/(1 + B/L).
Nq = tan^2(45 + phi/2) e^(pi tan phi), Nc = (Nq - 1) cot phi (5.14 at phi = 0) for all but
Terzaghi (Nq = a^2 / (2 cos^2(45 + phi/2)), a = e^((0.75 pi - phi/2) tan phi), Nc = 5.7 at 0).

Eccentric load: effective dimensions B' = B - 2 eB, L' = L - 2 eL (Meyerhof 1953; DM7-2
Eq. 5-8/5-9); B' is used for the shape factors and the Ngamma term, the actual B for the depth
factors (DM7-2 5-3.3 "conservatively").

Groundwater (drained analysis only; DM7-2 Fig. 5-6 / Das PFE Sec. 3.6):
  Dw <= Df       : q = gamma Dw + gamma' (Df - Dw); gamma in Ng term = gamma'
  Df < Dw < Df+B : q = gamma Df;  gamma_bar = gamma' + (Dw - Df)/B (gamma - gamma')
  Dw >= Df + B   : no correction.  gamma' = gamma_sat - 62.4 pcf.
  gw_method='aashto' instead multiplies the q and gamma terms by C_wq = 0.5 + 0.5 Dw/Df <= 1 and
  C_wgamma = 0.5 + 0.5 Dw/(1.5B + Df) <= 1 (FHWA GEC 6 Eq. 5-9/5-10, moist gamma).

Net allowable bearing pressure (FS on the ultimate):
  net_convention='dm7_2' (default): q_all,net = q_ult/FS - sigma_zD   (DM7-2 App. B-3.3)
  net_convention='das'            : q_all,net = (q_ult - q)/FS         (Das PFE Eq. 3.48)
  The DM7-2 form is the more conservative of the two.

Units: dimensional inputs must be pint quantities (any consistent unit) or strings with units;
bare numbers raise UnitsError (a bare 0 is accepted). Results in psf/ksf/kip. Angles (phi, beta,
eta, delta) as bare numbers in DEGREES or angle quantities. FS, phi_b, factors: plain floats.
"""

from __future__ import annotations

import math

import numpy as np

from ..units import Q_, q, strict
from ._common import GAMMA_W_PCF, UW, deg, ft, lbf, psf, uw

METHODS = ("terzaghi", "meyerhof", "hansen", "vesic")


# --------------------------------------------------------------------------------------------
# bearing capacity factors
# --------------------------------------------------------------------------------------------


def nq_reissner(phi) -> float:
    p = math.radians(deg(phi))
    return math.tan(math.pi / 4 + p / 2) ** 2 * math.exp(math.pi * math.tan(p))


def bearing_factors(phi, method="vesic", terzaghi_ngamma="coduto") -> dict:
    """Nc, Nq, Ngamma for a friction angle (degrees) and method (see module docstring)."""
    f = deg(phi)
    if not 0 <= f <= 50:
        raise ValueError("phi outside 0-50 deg")
    p = math.radians(f)
    if method == "terzaghi":
        a = math.exp((0.75 * math.pi - p / 2) * math.tan(p))
        Nq = a * a / (2 * math.cos(math.pi / 4 + p / 2) ** 2)
        Nc = 1.5 * math.pi + 1 if f == 0 else (Nq - 1) / math.tan(p)  # 5.71 at phi=0
        if terzaghi_ngamma == "coduto":
            Ng = 2 * (Nq + 1) * math.tan(p) / (1 + 0.4 * math.sin(4 * p))
        else:
            raise ValueError("terzaghi_ngamma: 'coduto' (or pass Ngamma explicitly)")
        return {"Nc": Nc, "Nq": Nq, "Ngamma": Ng}
    Nq = nq_reissner(f)
    Nc = 2 + math.pi if f == 0 else (Nq - 1) / math.tan(p)
    if method == "meyerhof":
        Ng = (Nq - 1) * math.tan(1.4 * p)
    elif method == "hansen":
        Ng = 1.5 * (Nq - 1) * math.tan(p)
    elif method == "vesic":
        Ng = 2 * (Nq + 1) * math.tan(p)
    else:
        raise ValueError(f"method must be one of {METHODS}")
    return {"Nc": Nc, "Nq": Nq, "Ngamma": Ng}


# --------------------------------------------------------------------------------------------
# general bearing capacity
# --------------------------------------------------------------------------------------------


def _overburden_and_gamma(Df, Bg, gamma, gamma_sat, Dw, drained, gw_method):
    """Return (q, gamma_for_Ngamma, Cwq, Cwg, case)."""
    if Dw is None or not drained:
        return gamma * Df, gamma, 1.0, 1.0, "no groundwater correction"
    gs = gamma if gamma_sat is None else gamma_sat
    gp = gs - GAMMA_W_PCF
    if gw_method == "aashto":
        Cwq = 1.0 if Df <= 0 else min(0.5 + 0.5 * Dw / Df, 1.0)
        Cwg = min(0.5 + 0.5 * Dw / (1.5 * Bg + Df), 1.0)
        return gamma * Df, gamma, Cwq, Cwg, "AASHTO C_w factors (GEC 6 Eq. 5-9/5-10)"
    if Dw <= Df:
        return gamma * Dw + gp * (Df - Dw), gp, 1.0, 1.0, "case 1: Dw <= Df"
    if Dw < Df + Bg:
        return gamma * Df, gp + (Dw - Df) / Bg * (gamma - gp), 1.0, 1.0, "case 2: Df < Dw < Df+B"
    return gamma * Df, gamma, 1.0, 1.0, "case 3: Dw >= Df+B (no correction)"


@strict(B="ft", Df="ft", c="psf", gamma=UW, L="ft", gamma_sat=UW, Dw="ft", eB="ft", eL="ft",
        H="lbf", V="lbf", ca="psf", q_overburden="psf", gamma_below=UW)
def bearing_capacity(B, Df, c, phi, gamma, L=None, method="vesic", FS=None, *, gamma_sat=None,
                     Dw=None, eB=0.0, eL=0.0, H=0.0, V=None, H_along="B", beta=0.0, eta=0.0,
                     shape=None, depth_factors=True, ca=None, q_overburden=None,
                     gamma_below=None, drained=None, gw_method="das", variant="standard",
                     net_convention="dm7_2", Ngamma=None, hansen_alpha=(5.0, 5.0)) -> dict:
    """Ultimate and allowable bearing capacity of a shallow footing.

    B, L       : footing width and length (L=None -> strip). shape='circle' for a circle of
                 diameter B (B/L = 1 in the shape factors).
    Df         : embedment depth to the bearing surface.
    c, phi     : effective c', phi' (drained) or su with phi=0 (undrained).
    gamma      : moist/total unit weight; gamma_sat for groundwater cases; Dw depth of water
                 below ground surface (None = deep).
    eB, eL     : load eccentricities along B and L -> effective B', L'.
    H, V       : horizontal and vertical load for inclination factors (H along B or L).
    beta, eta  : ground slope and base tilt (deg) -- Hansen/Vesic only.
    q_overburden, gamma_below : override sigma'_zD and the Ngamma-term unit weight (layered sites).
    drained    : default True when phi > 0. Undrained analysis uses total stresses (no GW corr.).
    FS         : factor of safety -> q_all_gross, q_all_net (see net_convention).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    b = ft(B)
    l = float("inf") if L is None else ft(L)
    if shape == "circle":
        l = b
    if b <= 0 or l <= 0:
        raise ValueError("B, L > 0")
    if l < b:
        b, l = l, b
        eB, eL = eL, eB
        H_along = "L" if H_along == "B" else "B"
    df = ft(Df)
    eb, el = ft(eB), ft(eL)
    Bp = b - 2 * abs(eb)
    Lp = l - 2 * abs(el) if math.isfinite(l) else l
    if Bp <= 0 or Lp <= 0:
        raise ValueError("resultant outside the footing (B' or L' <= 0)")
    if Lp < Bp:
        Bp, Lp = Lp, Bp
    BL = 0.0 if not math.isfinite(Lp) else Bp / Lp
    cc = psf(c)
    f = deg(phi)
    p = math.radians(f)
    g = uw(gamma)
    gsat = None if gamma_sat is None else uw(gamma_sat)
    if drained is None:
        drained = f > 0
    if f == 0 and drained:
        raise ValueError("phi = 0 with drained=True is not meaningful")
    dw = None if Dw is None else ft(Dw)
    qo, gN, Cwq, Cwg, gwcase = _overburden_and_gamma(df, Bp, g, gsat, dw, drained, gw_method)
    if q_overburden is not None:
        qo = psf(q_overburden)
    if gamma_below is not None:
        gN = uw(gamma_below)
    fac = bearing_factors(f, method)
    if Ngamma is not None:
        fac["Ngamma"] = float(Ngamma)
    Nc, Nq, Ng = fac["Nc"], fac["Nq"], fac["Ngamma"]
    k = df / b if df <= b else math.atan(df / b)
    Hh = lbf(H)
    A_eff = Bp * (Lp if math.isfinite(Lp) else 1.0)
    Vv = None if V is None else lbf(V)
    if Hh and Vv is None:
        raise ValueError("give V with H")
    ca_ = cc if ca is None else psf(ca)
    bt, et = math.radians(deg(beta)), math.radians(deg(eta))

    s = {"c": 1.0, "q": 1.0, "g": 1.0}
    d = {"c": 1.0, "q": 1.0, "g": 1.0}
    i = {"c": 1.0, "q": 1.0, "g": 1.0}
    bb = {"c": 1.0, "q": 1.0, "g": 1.0}
    gg = {"c": 1.0, "q": 1.0, "g": 1.0}
    notes = []
    additive_c = None

    if method == "terzaghi":
        if Hh or bt or et:
            raise ValueError("Terzaghi method: no inclined load, slope or tilted base (DM7-2 Table 5-3)")
        if shape == "circle":
            s = {"c": 1.3, "q": 1.0, "g": 0.6}
        else:  # interpolate strip (B/L=0) -> square (B/L=1), DM7-2 5-3.3.1
            s = {"c": 1 + 0.3 * BL, "q": 1.0, "g": 1 - 0.2 * BL}
        depth_factors = False
    elif method == "meyerhof":
        if bt or et:
            raise ValueError("Meyerhof (1963) factors do not cover sloping ground / tilted base")
        Kp = math.tan(math.pi / 4 + p / 2) ** 2
        w = min(f / 10.0, 1.0)  # phi=0 -> 1.0 factors on q/gamma; phi>=10 -> full; linear between
        s = {"c": 1 + 0.2 * Kp * BL, "q": 1 + w * 0.1 * Kp * BL, "g": 1 + w * 0.1 * Kp * BL}
        kD = df / b
        d = {"c": 1 + 0.2 * math.sqrt(Kp) * kD, "q": 1 + w * 0.1 * math.sqrt(Kp) * kD,
             "g": 1 + w * 0.1 * math.sqrt(Kp) * kD}
        if Hh:
            th = math.atan(Hh / Vv)
            i = {"c": (1 - 2 * th / math.pi) ** 2, "q": (1 - 2 * th / math.pi) ** 2,
                 "g": (max(1 - th / p, 0.0) ** 2) if p > 0 else 0.0}
            s = {"c": 1.0, "q": 1.0, "g": 1.0}
            notes.append("Meyerhof: shape factors set to 1 under inclined load (DM7-2 Table 5-6 note A)")
    elif method == "hansen":
        if f == 0:
            sc_ = 0.2 * BL
            dc_ = 0.4 * k
            ic_ = 0.0
            if Hh:
                if Hh > A_eff * ca_:
                    raise ValueError("H exceeds A' ca: sliding")
                ic_ = 0.5 - 0.5 * math.sqrt(1 - Hh / (A_eff * ca_))
                sc_ = 0.2 * (1 - 2 * ic_) * BL if H_along == "B" else sc_
            bc_ = et / (math.pi / 2 + 1)
            gc_ = bt / (math.pi / 2 + 1)
            additive_c = 1 + sc_ + (dc_ if depth_factors else 0) - ic_ - bc_ - gc_
            notes.append("Hansen phi=0 additive Psi_c (DM7-2 Eq. 5-21)")
        else:
            tp = math.tan(p)
            denom = (Vv + A_eff * ca_ / tp) if Vv is not None else None
            a1, a2 = hansen_alpha
            if Hh:
                iq = max(1 - 0.5 * Hh / denom, 0.0) ** a1
                ig = max(1 - (0.7 - math.degrees(et) / 450) * Hh / denom, 0.0) ** a2
                ic = iq - (1 - iq) / (Nq - 1)
                i = {"c": ic, "q": iq, "g": ig}
            sc = 1 + Nq / Nc * BL * (i["c"] if Hh else 1.0)
            if variant == "dm7_2":
                sc = 1 + BL * Nq / Nc * math.cos(p) * (i["c"] if Hh else 1.0)
            s = {"c": sc, "q": 1 + math.sin(p) * BL * (i["q"] if Hh else 1.0),
                 "g": max(1 - 0.4 * BL * (i["g"] if Hh else 1.0), 0.6)}
            dq = 1 + 2 * tp * (1 - math.sin(p)) ** 2 * k
            dc = dq - (1 - dq) / (Nc * tp)
            if variant == "dm7_2":
                dc = 1 + k * (1 - math.sin(p)) ** 2 * Nq / Nc
            d = {"c": dc, "q": dq, "g": 1.0}
            bq = math.exp(-2 * et * tp)
            bb = {"c": 1 - et / (math.pi / 2 + 1), "q": bq, "g": math.exp(-2.7 * et * tp)}
            gq = (1 - 0.5 * math.tan(bt)) ** 5
            gg = {"c": 1 - bt / (math.pi / 2 + 1), "q": gq, "g": gq}
    elif method == "vesic":
        tp = math.tan(p) if f > 0 else 0.0
        s = {"c": 1 + Nq / Nc * BL, "q": 1 + BL * tp, "g": max(1 - 0.4 * BL, 0.6)}
        if f == 0:
            d = {"c": 1 + 0.4 * k, "q": 1.0, "g": 1.0}
        else:
            dq = 1 + 2 * tp * (1 - math.sin(p)) ** 2 * k
            d = {"c": dq - (1 - dq) / (Nc * tp), "q": dq, "g": 1.0}
        if Hh:
            if H_along == "B":
                r = Bp / Lp if math.isfinite(Lp) else 0.0
                m = (2 + r) / (1 + r)  # m_B (Vesic 1975)
            else:
                m = (2 + Lp / Bp) / (1 + Lp / Bp) if math.isfinite(Lp) else 1.0  # m_L
            if f == 0:
                i = {"c": 1 - m * Hh / (A_eff * ca_ * Nc), "q": 1.0, "g": 1.0}
            else:
                base = max(1 - Hh / (Vv + A_eff * ca_ / tp), 0.0)
                iq = base**m
                i = {"c": iq - (1 - iq) / (Nc * tp), "q": iq, "g": base ** (m + 1)}
        if f == 0:
            bb = {"c": 1 - 2 * et / (math.pi + 2), "q": 1.0, "g": 1.0}
            gg = {"c": 1 - 2 * bt / (math.pi + 2), "q": 1.0, "g": 1.0}
        else:
            bq = (1 - et * tp) ** 2
            bb = {"c": bq - (1 - bq) / (Nc * tp), "q": bq, "g": bq}
            gq = (1 - math.tan(bt)) ** 2
            gg = {"c": gq - (1 - gq) / (Nc * tp), "q": gq, "g": gq}

    if not depth_factors:
        d = {"c": 1.0, "q": 1.0, "g": 1.0}
    Psi = {t: s[t] * d[t] * i[t] * bb[t] * gg[t] for t in "cqg"}
    if additive_c is not None:
        Psi["c"] = additive_c
    term_c = cc * Nc * Psi["c"]
    term_q = qo * Nq * Psi["q"] * Cwq
    term_g = 0.5 * gN * Bp * Ng * Psi["g"] * Cwg
    qult = term_c + term_q + term_g
    out = {
        "method": method, "q_ult": Q_(qult, "psf").to("ksf"), "Nc": Nc, "Nq": Nq, "Ngamma": Ng,
        "shape": s, "depth": d, "inclination": i, "base": bb, "ground": gg, "Psi": Psi,
        "terms_psf": {"c": term_c, "q": term_q, "gamma": term_g},
        "q_overburden": Q_(qo, "psf"), "gamma_Ngamma": Q_(gN, "lbf/ft**3"),
        "Cwq": Cwq, "Cwgamma": Cwg, "groundwater": gwcase, "B_eff": Q_(Bp, "ft"),
        "L_eff": Q_(Lp, "ft") if math.isfinite(Lp) else None, "k_depth": k,
        "drained": drained, "notes": notes,
    }
    if FS is not None:
        FS = float(FS)
        qa = qult / FS
        qn_dm = qa - qo
        qn_das = (qult - qo) / FS
        qn = qn_dm if net_convention == "dm7_2" else qn_das
        out.update({"FS": FS, "q_all_gross": Q_(qa, "psf").to("ksf"),
                    "q_all_net": Q_(qn, "psf").to("ksf"),
                    "q_all_net_dm7_2": Q_(qn_dm, "psf").to("ksf"),
                    "q_all_net_das": Q_(qn_das, "psf").to("ksf"),
                    "net_convention": net_convention})
        if math.isfinite(Lp):
            out["Q_all_gross_on_A_eff"] = Q_(qa * Bp * Lp, "lbf").to("kip")
    return out


@strict(B="ft", Df="ft", c="psf", gamma=UW, L="ft")
def bearing_multi_method(B, Df, c, phi, gamma, L=None, FS=None,
                         methods=("terzaghi", "meyerhof", "hansen", "vesic"), **kw) -> dict:
    """Run several widely accepted methods (UFC 3-220-01 2-4.7.1 requires >= 3) and report each
    q_ult / q_all_net, the governing (least) value and the spread max/min."""
    res = {}
    for m in methods:
        try:
            res[m] = bearing_capacity(B, Df, c, phi, gamma, L=L, method=m, FS=FS, **kw)
        except ValueError as exc:  # e.g. Terzaghi with inclined load
            res[m] = {"error": str(exc)}
    ok = {m: r for m, r in res.items() if "q_ult" in r}
    if not ok:
        raise ValueError("no method applicable")
    key = "q_all_net" if FS is not None else "q_ult"
    least = min(ok, key=lambda m: ok[m][key].m)
    most = max(ok, key=lambda m: ok[m][key].m)
    return {"results": res, "governing_method": least, "governing": ok[least][key],
            "spread_ratio": float(ok[most]["q_ult"].m / ok[least]["q_ult"].m),
            "basis": key}


@strict(q_nominal="psf", B_eff="ft", L_eff="ft")
def lrfd_bearing_resistance(q_nominal, phi_b, B_eff=None, L_eff=None) -> dict:
    """Factored bearing resistance q_R = phi_b q_n (AASHTO LRFD 10.6.3.1; phi_b from the governing
    code, e.g. 0.45-0.50 for theoretical methods in sand/clay -- caller supplies it)."""
    qR = q(q_nominal) * float(phi_b)
    out = {"q_R": qR.to("ksf"), "phi_b": float(phi_b)}
    if B_eff is not None and L_eff is not None:
        out["R_R"] = (qR * q(B_eff) * q(L_eff)).to("kip")
    return out


# --------------------------------------------------------------------------------------------
# contact pressure, kern, sliding, overturning, uplift
# --------------------------------------------------------------------------------------------


@strict(P="lbf", B="ft", L="ft", M_B="lbf*ft", M_L="lbf*ft")
def contact_pressure(P, B, L, M_B=0.0, M_L=0.0, n_grid=161) -> dict:
    """Soil contact pressure under a rigid rectangular footing (no tension), B x L.

    M_B : moment producing eccentricity along B (e_B = M_B / P); M_L likewise along L.
    One-way, |e| <= B/6: q = P/(BL) (1 +- 6e/B) (trapezoid);
    one-way, B/6 < |e| < B/2: q_max = 2P / (3 L (B/2 - e)) (triangle), contact length 3(B/2 - e).
    Two-way inside the kern (6eB/B + 6eL/L <= 1): q = P/A +- M_B/S_B +- M_L/S_L at the corners.
    Two-way outside the kern: numerical solution of the no-tension plane (independent method).
    Also returns Meyerhof effective B' x L' and the uniform pressure P/(B'L').
    """
    Pv = lbf(P)
    if Pv <= 0:
        raise ValueError("P must be compressive (> 0)")
    b, l = ft(B), ft(L)
    mb = 0.0 if not hasattr(M_B, "units") else float(M_B.to("lbf*ft").magnitude)  # default 0.0
    ml = 0.0 if not hasattr(M_L, "units") else float(M_L.to("lbf*ft").magnitude)
    eb, el = mb / Pv, ml / Pv
    if abs(eb) >= b / 2 or abs(el) >= l / 2:
        raise ValueError("resultant outside the footing: overturning")
    A = b * l
    kern = 6 * abs(eb) / b + 6 * abs(el) / l
    out = {"e_B": Q_(eb, "ft"), "e_L": Q_(el, "ft"), "kern_ratio": kern,
           "in_kern": kern <= 1 + 1e-12, "in_middle_third": abs(eb) <= b / 6 + 1e-12 and abs(el) <= l / 6 + 1e-12,
           "B_eff": Q_(b - 2 * abs(eb), "ft"), "L_eff": Q_(l - 2 * abs(el), "ft"),
           "q_uniform_eff": Q_(Pv / ((b - 2 * abs(eb)) * (l - 2 * abs(el))), "psf").to("ksf"),
           "q_avg": Q_(Pv / A, "psf").to("ksf")}
    if kern <= 1 + 1e-12:
        qmax = Pv / A * (1 + 6 * abs(eb) / b + 6 * abs(el) / l)
        qmin = Pv / A * (1 - 6 * abs(eb) / b - 6 * abs(el) / l)
        out.update({"q_max": Q_(qmax, "psf").to("ksf"), "q_min": Q_(max(qmin, 0.0), "psf").to("ksf"),
                    "distribution": "trapezoidal" if qmin > 1e-9 * qmax else "triangular",
                    "contact_fraction": 1.0})
        return out
    if el == 0 or eb == 0:
        e, w, ll = (abs(eb), b, l) if el == 0 else (abs(el), l, b)
        x = 3 * (w / 2 - e)
        qmax = 2 * Pv / (3 * ll * (w / 2 - e))
        out.update({"q_max": Q_(qmax, "psf").to("ksf"), "q_min": Q_(0.0, "ksf"),
                    "distribution": "triangular (partial contact)", "contact_length": Q_(x, "ft"),
                    "contact_fraction": x / w})
        return out
    r = _contact_pressure_numeric(Pv, b, l, eb, el, n_grid)
    out.update(r)
    return out


@strict(Pv="lbf", b="ft", l="ft", eb="ft", el="ft")
def contact_pressure_numeric(Pv, b, l, eb, el, n_grid=161) -> dict:
    """Solve q(x, y) = max(0, a + bx x + by y) with resultant P at eccentricities (eb, el) on an
    n x n midpoint grid. Pv a force, b, l, eb, el lengths (all with units). Used for biaxial
    loading outside the kern and as an independent check of the closed forms."""
    return _contact_pressure_numeric(lbf(Pv), ft(b), ft(l), ft(eb), ft(el), n_grid)


def _contact_pressure_numeric(Pv, b, l, eb, el, n_grid=161) -> dict:
    """Float core of contact_pressure_numeric (Pv in lbf, lengths in ft)."""
    from scipy.optimize import fsolve

    xs = (np.arange(n_grid) + 0.5) / n_grid * b - b / 2
    ys = (np.arange(n_grid) + 0.5) / n_grid * l - l / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dA = (b / n_grid) * (l / n_grid)

    def resid(p):
        qq = np.maximum(0.0, p[0] + p[1] * X + p[2] * Y)
        F = qq.sum() * dA
        return [F / Pv - 1, (qq * X).sum() * dA / Pv - eb, (qq * Y).sum() * dA / Pv - el]

    A = b * l
    p0 = [Pv / A, 12 * Pv * eb / (b**3 * l), 12 * Pv * el / (l**3 * b)]
    sol = fsolve(resid, p0, xtol=1e-12)
    qq = np.maximum(0.0, sol[0] + sol[1] * X + sol[2] * Y)
    corners = [sol[0] + sol[1] * sx * b / 2 + sol[2] * sy * l / 2 for sx in (-1, 1) for sy in (-1, 1)]
    return {"q_max": Q_(max(corners), "psf").to("ksf"), "q_min": Q_(max(min(corners), 0.0), "psf").to("ksf"),
            "distribution": "partial contact (numeric)", "contact_fraction": float((qq > 0).mean()),
            "plane": tuple(float(v) for v in sol)}


@strict(V="lbf", H="lbf", B="ft", L="ft", ca="psf", P_passive="lbf")
def sliding_check(V, H, B, L=None, phi_base=None, delta=None, ca=0.0, P_passive=0.0,
                  passive_fraction=1.0, FS_required=None) -> dict:
    """Sliding of a footing: R = V tan(delta) + ca A + f_p P_p ; FS = R / H.
    delta = base friction angle (pass delta directly, or phi_base and it is taken as 2/3 phi_base
    unless delta is given); passive_fraction limits the passive credit (e.g. 0.5).
    L=None: per unit length (V, H per ft; A = B x 1 ft)."""
    Vv, Hh = lbf(V), lbf(H)
    if delta is None:
        if phi_base is None:
            raise ValueError("give delta or phi_base")
        dl = 2 / 3 * deg(phi_base)
    else:
        dl = deg(delta)
    A = ft(B) * (ft(L) if L is not None else 1.0)
    fr = Vv * math.tan(math.radians(dl))
    ad = psf(ca) * A
    pp = float(passive_fraction) * lbf(P_passive)
    R = fr + ad + pp
    FS = R / Hh if Hh > 0 else float("inf")
    out = {"FS": FS, "R": Q_(R, "lbf").to("kip"), "friction": Q_(fr, "lbf").to("kip"),
           "adhesion": Q_(ad, "lbf").to("kip"), "passive_credit": Q_(pp, "lbf").to("kip"),
           "delta_deg": dl}
    if FS_required is not None:
        out["ok"] = FS >= float(FS_required)
    return out


@strict(M_resisting="lbf*ft", M_overturning="lbf*ft")
def overturning_check(M_resisting, M_overturning, FS_required=None) -> dict:
    Mr = float(q(M_resisting).to("lbf*ft").magnitude)
    Mo = float(q(M_overturning).to("lbf*ft").magnitude)
    FS = Mr / Mo if Mo > 0 else float("inf")
    out = {"FS": FS}
    if FS_required is not None:
        out["ok"] = FS >= float(FS_required)
    return out


@strict(V="lbf", M="lbf*ft", B="ft")
def resultant_location(V, M, B) -> dict:
    """Eccentricity e = M/V of the resultant from the footing centre along B and the middle-third
    (e <= B/6) and middle-half (e <= B/4) checks."""
    Vv = lbf(V)
    Mm = float(q(M).to("lbf*ft").magnitude)
    b = ft(B)
    e = Mm / Vv
    return {"e": Q_(e, "ft").to("inch"), "B_over_6": Q_(b / 6, "ft").to("inch"),
            "middle_third": abs(e) <= b / 6 + 1e-12, "middle_half": abs(e) <= b / 4 + 1e-12,
            "x_from_toe": Q_(b / 2 - abs(e), "ft")}


@strict(resisting_weights="lbf", uplift="lbf")
def uplift_check(resisting_weights, uplift, factor=1.0, FS_required=None) -> dict:
    """FS = factor * sum(resisting weights) / uplift (e.g. factor 0.6 for 0.6D)."""
    R = float(factor) * sum(lbf(w) for w in resisting_weights)
    U = lbf(uplift)
    FS = R / U if U > 0 else float("inf")
    out = {"FS": FS, "R": Q_(R, "lbf").to("kip"), "U": Q_(U, "lbf").to("kip")}
    if FS_required is not None:
        out["ok"] = FS >= float(FS_required)
    return out
