"""Hydraulic structures: weirs, orifices, culverts (FHWA HDS-5), stage-discharge rating curves,
and riprap sizing (Isbash, FHWA HEC-11, USACE EM 1110-2-1601, HEC-14 outlet apron).

Weir / orifice coefficients depend on geometry and head and are tabulated differently in each
manual (Brater & King Table 5-3, USBR *Design of Small Dams* Fig. 9-23..9-26, county manuals):
pass the coefficient the governing document uses. The equations here are dimensionally
consistent: a U.S. weir coefficient C (ft^0.5/s) is converted internally to the dimensionless
discharge coefficient Cd via C = Cd (2/3) sqrt(2 g) (so C = 3.33 <-> Cd = 0.623).

Outputs: U.S. customary (cfs, ft, ft/s, in) pint quantities.
Inputs: every length, head, elevation, discharge and velocity must carry units ("2 ft", "50 cfs");
a bare number is refused (UnitsError). Coefficients (C_us in ft^0.5/s by convention, Cd, n, Ss,
SF, k_e), slopes (ft/ft) and angles given as *_deg floats are plain numbers.

References
- Brater, King, Lindell & Wei (1996) *Handbook of Hydraulics* 7th ed., ch. 4 (orifices), ch. 5
  (weirs: Francis contractions L' = L - 0.1 N H; broad-crested).
- Kindsvater & Carter (1957); ISO 1438 / USBR *Water Measurement Manual* (2001) ch. 7:
  Q = Ce (2/3) sqrt(2g) (L + kb)(H + kh), Ce = 0.602 + 0.075 H/P (full width), kh = 0.003 ft.
- USBR (1987) *Design of Small Dams* sec. 9.13: ogee Q = C L_e H_e^1.5, L_e = L' - 2(N K_p + K_a) H_e.
- Villemonte (1947) submerged weirs: Q_s = Q_f [1 - (H2/H1)^n]^0.385.
- FHWA HDS-5 (2012) *Hydraulic Design of Highway Culverts*, 3rd ed.: inlet-control form 1/2
  and submerged equations (App. A), outlet control H = [1 + k_e + 29 n^2 L / R^1.33] V^2/2g (US),
  h_o = max(TW, (d_c + D)/2).
- Isbash (1936), USACE EM 1110-2-1601: V = C sqrt(2 g (Ss-1)) D^0.5, C = 0.86 (high turbulence)
  or 1.20 (low turbulence).
- FHWA HEC-11 (1989) eq. 4: D50 = 0.001 C V^3 / (d_avg^0.5 K1^1.5) ft, C = 1.61 SF^1.5/(Ss-1)^1.5,
  K1 = sqrt(1 - sin^2 theta / sin^2 phi).
- USACE EM 1110-2-1601 (1994) eq. 3-3 (Maynord): D30 = SF Cs Cv CT d [ (gw/(gs-gw))^0.5 V/sqrt(K1 g d)]^2.5.
- FHWA HEC-14 (2006) eq. 10.4 riprap apron at pipe outlets: D50 = 0.2 D (Q/(sqrt(g) D^2.5))^(4/3) (D/TW).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from ..units import Q_, mag, require, strict
from .hydraulics import Circular, G, critical_depth

FT = 0.3048
SQ2G = math.sqrt(2 * G)


def _m(x, unit="m"):
    """Dimensional inputs must be pint quantities (no silent unit guess)."""
    if not hasattr(x, "units"):
        raise TypeError(f"pass a pint quantity (expected units compatible with {unit!r}), got {x!r}")
    return mag(x, unit)


def _cfs(x):
    return Q_(x, "m**3/s").to("cfs")


def C_us_to_Cd(C_us) -> float:  # noqa: N802
    """U.S. weir coefficient (Q = C L H^1.5, ft-s) -> dimensionless Cd in Q = Cd 2/3 sqrt(2g) L H^1.5."""
    return float(C_us) / (2 / 3 * math.sqrt(2 * G / FT))


def Cd_to_C_us(Cd) -> float:  # noqa: N802
    return float(Cd) * 2 / 3 * math.sqrt(2 * G / FT)


def C_si_to_us(C_si) -> float:  # noqa: N802
    """SI weir coefficient (m^0.5/s) -> U.S. (ft^0.5/s): multiply by sqrt(3.2808) = 1.811."""
    return float(C_si) / math.sqrt(FT)


# ---------------------------------------------------------------------------------------------
# Weirs
# ---------------------------------------------------------------------------------------------

@strict(L="m", H="m", approach_velocity="m/s")
def weir_rectangular(L, H, C_us=None, Cd=None, contractions=0, approach_velocity=None) -> dict:
    """Rectangular weir Q = Cd (2/3) sqrt(2g) L' H_e^1.5 with Francis end contractions
    L' = L - 0.1 N H (Brater & King eq. 5-?) and optional approach-velocity head
    H_e = H + V_a^2/2g. Give either the U.S. coefficient C_us (Q = C L H^1.5) or Cd.
    Default when neither is given: Cd = 0.62 (Rehbock limit for high P/H, C = 3.33)."""
    if C_us is not None and Cd is not None:
        raise ValueError("give C_us or Cd, not both")
    cd = C_us_to_Cd(C_us) if C_us is not None else (float(Cd) if Cd is not None else 0.62)
    Lm, Hm = _m(L), _m(H)
    if Hm <= 0:
        return {"Q": Q_(0.0, "cfs"), "L_eff": Q_(Lm, "m").to("ft"), "Cd": cd}
    Le = Lm - 0.1 * int(contractions) * Hm
    if Le <= 0:
        raise ValueError("end contractions exceed crest length")
    He = Hm + (_m(approach_velocity, "m/s") ** 2 / (2 * G) if approach_velocity is not None else 0.0)
    Qm = cd * 2 / 3 * SQ2G * Le * He**1.5
    return {"Q": _cfs(Qm), "L_eff": Q_(Le, "m").to("ft"), "H_e": Q_(He, "m").to("ft"), "Cd": cd,
            "C_us": Cd_to_C_us(cd)}


@strict(L="m", H="m", P="m", B="m")
def weir_kindsvater_carter(L, H, P, B=None) -> dict:
    """Sharp-crested rectangular weir by Kindsvater-Carter (USBR WMM ch. 7, ISO 1438).
    Full-width (B = L or None): Ce = 0.602 + 0.075 H/P, kb = -0.001 ft, kh = 0.003 ft.
    Contracted weirs need the L/B-dependent Ce and kb charts: not embedded -> ValueError.
    Validity: H/P <= 2.5, H >= 0.1 ft, P >= 0.33 ft."""
    Lf, Hf, Pf = _m(L, "ft"), _m(H, "ft"), _m(P, "ft")
    if B is not None and abs(_m(B, "ft") - Lf) > 1e-9:
        raise ValueError("contracted Kindsvater-Carter needs chart Ce(L/B); use weir_rectangular")
    if Hf / Pf > 2.5 or Hf < 0.1 or Pf < 0.33:
        raise ValueError("outside Kindsvater-Carter validity (H/P<=2.5, H>=0.1 ft, P>=0.33 ft)")
    Ce = 0.602 + 0.075 * Hf / Pf
    Le, He = Lf - 0.001, Hf + 0.003
    Qc = Ce * 2 / 3 * math.sqrt(2 * 32.174) * Le * He**1.5
    return {"Q": Q_(Qc, "cfs"), "Ce": Ce}


@strict(H="m")
def weir_v_notch(theta_deg, H, Cd=0.58) -> dict:
    """Triangular (V-notch) sharp-crested weir: Q = Cd (8/15) sqrt(2g) tan(theta/2) H^2.5.
    Cd ~ 0.58 for a fully contracted 90-degree notch (USBR WMM Table 7-?)."""
    Hm = _m(H)
    Qm = float(Cd) * 8 / 15 * SQ2G * math.tan(math.radians(float(theta_deg)) / 2) * Hm**2.5
    return {"Q": _cfs(Qm)}


@strict(L="m", H="m", approach_velocity="m/s", H_downstream="m")
def weir_broad_crested(L, H, C_us=None, approach_velocity=None, H_downstream=None) -> dict:
    """Broad-crested weir Q = C L H^1.5. With C_us omitted the ideal critical-depth value is used:
    Q = (2/3)^1.5 sqrt(g) L H^1.5 -> C = 3.087 ft^0.5/s (Cd = 0.577) - an UPPER bound; field
    broad-crested / embankment weirs run C ~ 2.6-3.1 depending on head and crest breadth
    (Brater & King Table 5-3): pass the governing manual's value.
    Submergence by Villemonte with n = 1.5 when H_downstream (head above crest downstream) given."""
    Lm, Hm = _m(L), _m(H)
    if Hm <= 0:
        return {"Q": Q_(0.0, "cfs"), "C_us": C_us}
    if C_us is None:
        cd = (2 / 3) ** 1.5 * math.sqrt(G) / (2 / 3 * SQ2G)
    else:
        cd = C_us_to_Cd(C_us)
    He = Hm + (_m(approach_velocity, "m/s") ** 2 / (2 * G) if approach_velocity is not None else 0.0)
    Qm = cd * 2 / 3 * SQ2G * Lm * He**1.5
    sub = 1.0
    if H_downstream is not None:
        h2 = _m(H_downstream)
        if h2 > 0:
            sub = villemonte_factor(He, h2, 1.5)
    yc = 2 / 3 * He
    return {"Q": _cfs(Qm * sub), "Q_free": _cfs(Qm), "submergence_factor": sub, "C_us": Cd_to_C_us(cd),
            "y_c_on_crest": Q_(yc, "m").to("ft"), "V_c_on_crest": Q_(math.sqrt(G * yc), "m/s").to("ft/s")}


def villemonte_factor(H1, H2, n=1.5) -> float:
    """Villemonte (1947): Q_s/Q_f = [1 - (H2/H1)^n]^0.385, n = 1.5 rectangular, 2.5 V-notch.
    H1, H2: two heads as lengths with units, or two bare numbers in the SAME unit (only the
    ratio matters, so bare numbers are unambiguous). Mixing a quantity and a bare number raises."""
    if hasattr(H1, "units") != hasattr(H2, "units"):
        raise ValueError("villemonte_factor: give both heads with units or both as bare numbers "
                         "in the same unit")
    h1 = _m(require(H1, "m", "H1")) if hasattr(H1, "units") else float(H1)
    h2 = _m(require(H2, "m", "H2")) if hasattr(H2, "units") else float(H2)
    r = h2 / h1
    if r >= 1:
        return 0.0
    return (1 - r**n) ** 0.385


@strict(L_net="m", H_e="m")
def weir_ogee(L_net, H_e, C_us, N_piers=0, K_p=0.0, K_a=0.0) -> dict:
    """USBR Design of Small Dams eq. 9-?: Q = C L_e H_e^1.5, L_e = L' - 2(N K_p + K_a) H_e.
    C from the USBR curves (C_0 vs P/H_d, corrected for H_e/H_d, upstream slope, apron and
    submergence) - pass the corrected value (U.S. units; C_0 <= ~3.95 for a high vertical-face
    crest at design head)."""
    L, He = _m(L_net, "ft"), _m(H_e, "ft")
    Le = L - 2 * (int(N_piers) * float(K_p) + float(K_a)) * He
    if Le <= 0:
        raise ValueError("contractions exceed crest length")
    return {"Q": Q_(float(C_us) * Le * He**1.5, "cfs"), "L_e": Q_(Le, "ft")}


# ---------------------------------------------------------------------------------------------
# Orifices
# ---------------------------------------------------------------------------------------------

@strict(area="m**2", head_to_centroid="m")
def orifice(area, head_to_centroid, Cd=0.6) -> dict:
    """Submerged / free orifice Q = Cd A sqrt(2 g h), h = head on the centroid (free discharge)
    or the difference of upstream and downstream water surfaces (submerged)."""
    A, h = _m(area, "m**2"), _m(head_to_centroid)
    Qm = float(Cd) * A * SQ2G * math.sqrt(max(h, 0.0))
    return {"Q": _cfs(Qm), "V": Q_(Qm / A if A else 0.0, "m/s").to("ft/s")}


@strict(b="m", z_invert="m", height="m", wse="m", tailwater="m")
def orifice_rectangular_integrated(b, z_invert, height, wse, Cd=0.6, tailwater=None) -> dict:
    """Rectangular orifice (width b, opening from z_invert to z_invert + height) at water surface
    wse. Three regimes (Brater & King ch. 4; HEC-22 sec. 8.4.2 / county outlet-structure practice):
      * wse <= invert: Q = 0
      * invert < wse < top: weir flow over the invert, Q = Cd_w (2/3) sqrt(2g) b h^1.5 with the
        same Cd (continuity with the integrated orifice at wse = top),
      * wse >= top: integrated orifice Q = Cd (2/3) sqrt(2g) b (h_b^1.5 - h_t^1.5), h_b/h_t heads
        on bottom/top edges; if a tailwater above the centroid is given, the submerged form
        Q = Cd A sqrt(2g (wse - TW)) is used.
    Returns the governing regime and the centroid-head formula value for comparison."""
    bm, zi, hgt, ws = _m(b), _m(z_invert), _m(height), _m(wse)
    A = bm * hgt
    if ws <= zi:
        return {"Q": Q_(0.0, "cfs"), "regime": "dry"}
    if ws < zi + hgt:
        Qm = float(Cd) * 2 / 3 * SQ2G * bm * (ws - zi) ** 1.5
        return {"Q": _cfs(Qm), "regime": "weir (partially full opening)"}
    zc = zi + hgt / 2
    if tailwater is not None and _m(tailwater) > zc:
        dh = ws - _m(tailwater)
        Qm = float(Cd) * A * SQ2G * math.sqrt(max(dh, 0.0))
        return {"Q": _cfs(Qm), "regime": "submerged orifice"}
    hb, ht = ws - zi, ws - zi - hgt
    Qm = float(Cd) * 2 / 3 * SQ2G * bm * (hb**1.5 - ht**1.5)
    Qc = float(Cd) * A * SQ2G * math.sqrt(ws - zc)
    return {"Q": _cfs(Qm), "regime": "orifice (integrated)", "Q_centroid_formula": _cfs(Qc)}


@strict(D="m", z_invert="m", wse="m", tailwater="m")
def orifice_circular(D, z_invert, wse, Cd=0.6, tailwater=None) -> dict:
    """Circular orifice of diameter D with invert z_invert at water surface wse (free outfall):
    Q = Cd sqrt(2g) * integral over the wetted opening of w(z) sqrt(wse - z) dz (ideal-fluid
    orifice integrated over the opening; for a partly full opening this is the same integral cut
    at the water surface). Well above the crown it tends to Cd A sqrt(2g h_centroid).
    Submerged (tailwater above centroid, opening full): Q = Cd A sqrt(2g (wse - TW))."""
    Dm, zi, ws = _m(D), _m(z_invert), _m(wse)
    if ws <= zi:
        return {"Q": Q_(0.0, "cfs"), "regime": "dry"}
    if tailwater is not None and _m(tailwater) > zi + Dm / 2 and ws >= zi + Dm:
        A = math.pi * Dm**2 / 4
        Qm = float(Cd) * A * SQ2G * math.sqrt(max(ws - _m(tailwater), 0.0))
        return {"Q": _cfs(Qm), "regime": "submerged orifice"}
    from scipy.integrate import quad
    r = Dm / 2
    top = min(ws, zi + Dm)
    w = lambda z: 2 * math.sqrt(max(r * r - (z - zi - r) ** 2, 0.0))  # noqa: E731
    I = quad(lambda z: w(z) * math.sqrt(max(ws - z, 0.0)), zi, top, limit=200)[0]
    Qm = float(Cd) * SQ2G * I
    return {"Q": _cfs(Qm), "regime": "orifice" if ws >= zi + Dm else "partially full opening"}


# ---------------------------------------------------------------------------------------------
# Rating curves
# ---------------------------------------------------------------------------------------------

@strict(elevations="m")
def combined_rating(elevations, outlets: dict) -> dict:
    """Stage-discharge table summing independent outlets (each a callable wse_quantity -> Q
    quantity, e.g. lambda z: weir_broad_crested(L, z - crest, C).Q). Returns per-outlet columns.
    Valid only when the outlets do not interact (no shared riser/barrel control): check the
    barrel/outlet-pipe capacity separately and cap with min()."""
    zs = list(elevations)
    cols = {k: [] for k in outlets}
    tot = []
    for z in zs:
        s = 0.0
        for k, fn in outlets.items():
            v = fn(z)
            v = v["Q"] if isinstance(v, dict) else v
            v = v.to("cfs").m
            cols[k].append(v)
            s += v
        tot.append(s)
    return {"elevation": Q_([z.to("ft").m for z in zs], "ft"), "Q": Q_(tot, "cfs"),
            "by_outlet": {k: Q_(v, "cfs") for k, v in cols.items()}}


# ---------------------------------------------------------------------------------------------
# Culverts (FHWA HDS-5)
# ---------------------------------------------------------------------------------------------

# HDS-5 (2012) Appendix A Table A.1 inlet-control coefficients (U.S. units).
# key: (form, K, M, c, Y)
HDS5_INLET = {
    "concrete_pipe_square_edge_headwall": (1, 0.0098, 2.0, 0.0398, 0.67),
    "concrete_pipe_groove_end_headwall": (1, 0.0018, 2.0, 0.0292, 0.74),
    "concrete_pipe_groove_end_projecting": (1, 0.0045, 2.0, 0.0317, 0.69),
    "cmp_headwall": (1, 0.0078, 2.0, 0.0379, 0.69),
    "cmp_mitered": (1, 0.0210, 1.33, 0.0463, 0.75),
    "cmp_projecting": (1, 0.0340, 1.50, 0.0553, 0.54),
}


@strict(Q="m**3/s", D="m")
def culvert_inlet_control(Q, D, S, inlet="concrete_pipe_square_edge_headwall", coeffs=None, Ku=1.0) -> dict:
    """HDS-5 inlet-control headwater for a circular culvert (U.S. eqs., Ku = 1.0):
      unsubmerged form 1: HW/D = Hc/D + K (Q/(A D^0.5))^M - 0.5 S   (Hc = d_c + V_c^2/2g)
      unsubmerged form 2: HW/D = K (Q/(A D^0.5))^M
      submerged:          HW/D = c (Q/(A D^0.5))^2 + Y - 0.5 S
    Unsubmerged applies for Q/(A D^0.5) <= 3.5, submerged for >= 4.0; between them the two
    are linearly interpolated (HDS-5 sec. 3.1.2). Pass ``coeffs`` = (form, K, M, c, Y) from
    HDS-5 Table A.1 for other inlets. (HDS-5 2012 uses -0.5S; mitered inlets +0.7S.)"""
    form, K, M, c, Y = coeffs if coeffs is not None else HDS5_INLET[inlet]
    Qc, Df, s = _m(Q, "cfs"), _m(D, "ft"), float(S)
    A = math.pi * Df**2 / 4
    x = Qc / (A * Df**0.5)
    slope_term = 0.7 * s if inlet == "cmp_mitered" else -0.5 * s
    if form == 1:
        cd = critical_depth(Circular(Q_(Df, "ft")), Q_(Qc, "cfs"))
        Hc = cd["E_c"].to("ft").m
        unsub = Hc / Df + K * x**M + slope_term
    else:
        unsub = K * x**M
    sub = c * x**2 + Y + slope_term
    if x <= 3.5:
        hwd, regime = unsub, "unsubmerged"
    elif x >= 4.0:
        hwd, regime = sub, "submerged"
    else:
        # evaluate the two regimes at the limits and interpolate
        def at(xx):
            Qx = xx * A * Df**0.5
            if form == 1:
                hc = critical_depth(Circular(Q_(Df, "ft")), Q_(Qx, "cfs"))["E_c"].to("ft").m
                u = hc / Df + K * xx**M + slope_term
            else:
                u = K * xx**M
            return u, c * xx**2 + Y + slope_term
        u35, _ = at(3.5)
        _, s40 = at(4.0)
        hwd = u35 + (s40 - u35) * (x - 3.5) / 0.5
        regime = "transition"
    return {"HW": Q_(hwd * Df, "ft"), "HW_over_D": hwd, "Q_over_AD05": x, "regime": regime}


@strict(Q="m**3/s", D="m", L="m", TW="m", inv_out="m")
def culvert_outlet_control(Q, D, L, n, S, TW, ke=0.5, inv_out=None) -> dict:
    """HDS-5 full-flow outlet control for a circular barrel (U.S.):
      H = [1 + k_e + 29 n^2 L / R^1.33] V^2/2g, h_o = max(TW depth, (d_c + D)/2),
      HW = H + h_o - S L   (HW measured from the inlet invert).
    TW is the tailwater DEPTH above the outlet invert."""
    Qc, Df, Lf, s = _m(Q, "cfs"), _m(D, "ft"), _m(L, "ft"), float(S)
    A, R = math.pi * Df**2 / 4, Df / 4
    V = Qc / A
    H = (1 + float(ke) + 29 * float(n) ** 2 * Lf / R**1.33) * V**2 / (2 * 32.174)
    dc = critical_depth(Circular(Q_(Df, "ft")), Q_(Qc, "cfs"))["y_c"].to("ft").m
    dc = min(dc, Df)
    ho = max(_m(TW, "ft"), (dc + Df) / 2)
    HW = H + ho - s * Lf
    return {"HW": Q_(HW, "ft"), "H_losses": Q_(H, "ft"), "h_o": Q_(ho, "ft"), "V": Q_(V, "ft/s"),
            "d_c": Q_(dc, "ft")}


@strict(Q="m**3/s", D="m", L="m", TW="m")
def culvert_headwater(Q, D, L, n, S, TW, ke=0.5, inlet="concrete_pipe_square_edge_headwall") -> dict:
    """Controlling headwater = max(inlet control, outlet control) per HDS-5."""
    ic = culvert_inlet_control(Q, D, S, inlet)
    oc = culvert_outlet_control(Q, D, L, n, S, TW, ke)
    gov = "inlet" if ic["HW"] >= oc["HW"] else "outlet"
    return {"HW": max(ic["HW"], oc["HW"]), "governs": gov, "inlet": ic, "outlet": oc}


# ---------------------------------------------------------------------------------------------
# Riprap
# ---------------------------------------------------------------------------------------------

@strict(V="m/s")
def riprap_isbash(V, Ss=2.65, turbulence="high") -> dict:
    """Isbash (USACE EM 1110-2-1601 / HEC-14 sec. 10.?): D = V^2 / (2 g C^2 (Ss - 1)),
    C = 0.86 high turbulence (jets, outlet scour) or 1.20 low turbulence. D is the equivalent
    stone diameter (~D50). Also returns stone weight W = (pi/6) gamma_s D^3."""
    C = {"high": 0.86, "low": 1.20}[turbulence]
    Vm = _m(V, "m/s")
    D = Vm**2 / (2 * G * C * C * (float(Ss) - 1))
    W = math.pi / 6 * float(Ss) * 1000 * G * D**3
    return {"D50": Q_(D, "m").to("inch"), "W50": Q_(W, "N").to("lbf"), "C": C}


@strict(V="m/s", d_avg="m")
def riprap_hec11(V, d_avg, Ss=2.65, SF=1.2, bank_angle_deg=None, repose_deg=42.0) -> dict:
    """FHWA HEC-11 (1989) eq. 4 (U.S.): D50 = 0.001 C V^3 / (d_avg^0.5 K1^1.5) ft, with
    C = Csg Csf = [2.12/(Ss-1)^1.5] [(SF/1.2)^1.5] and K1 = sqrt(1 - sin^2(theta)/sin^2(phi))
    (theta = bank angle from horizontal, phi = riprap angle of repose; K1 = 1 for a channel bed).
    V = average channel velocity (ft/s), d_avg = average flow depth (ft). Validity per HEC-11:
    SF 1.2 (straight, uniform) to 1.5-2.0 (bends, high turbulence)."""
    Vf, d = _m(V, "ft/s"), _m(d_avg, "ft")
    K1 = 1.0
    if bank_angle_deg is not None:
        th, ph = math.radians(float(bank_angle_deg)), math.radians(float(repose_deg))
        if th >= ph:
            raise ValueError("bank steeper than riprap angle of repose")
        K1 = math.sqrt(1 - math.sin(th) ** 2 / math.sin(ph) ** 2)
    Csg = 2.12 / (float(Ss) - 1) ** 1.5
    Csf = (float(SF) / 1.2) ** 1.5
    D50 = 0.001 * Csg * Csf * Vf**3 / (d**0.5 * K1**1.5)
    return {"D50": Q_(D50, "ft").to("inch"), "K1": K1, "C": Csg * Csf}


@strict(V="m/s", d="m")
def riprap_usace(V, d, Ss=2.65, SF=1.1, Cs=0.30, Cv=1.0, CT=1.0, K1=1.0, d85_d15=None) -> dict:
    """USACE EM 1110-2-1601 eq. 3-3: D30 = SF Cs Cv CT d [ (gw/(gs-gw))^0.5 V / sqrt(K1 g d) ]^2.5.
    Cs = 0.30 angular / 0.375 rounded stone; Cv = 1.0 straight channels (1.25 at ends of
    concrete channels), CT = 1.0 for d85/d15 1.7-5.2; SF >= 1.1. d = local depth.
    D50 ~ 1.2 D30 for typical gradations (d85/d15 ~ 2) - the caller should use the actual gradation."""
    Vm, dm = _m(V, "m/s"), _m(d)
    D30 = float(SF) * Cs * Cv * CT * dm * ((1 / (float(Ss) - 1)) ** 0.5 * Vm / math.sqrt(float(K1) * G * dm)) ** 2.5
    return {"D30": Q_(D30, "m").to("inch"), "D50_approx": Q_(1.2 * D30, "m").to("inch")}


@strict(Q="m**3/s", D="m", TW="m")
def riprap_outlet_apron_hec14(Q, D, TW) -> dict:
    """FHWA HEC-14 (2006) eq. 10.4 riprap apron at a circular pipe outlet (U.S.):
    D50 = 0.2 D (Q / (sqrt(g) D^2.5))^(4/3) (D / TW). TW = tailwater depth; HEC-14 states that
    if TW is unknown use 0.4 D. Apron length/width rules (HEC-14 Table 10.?) are manual-specific
    and are not embedded."""
    Qc, Df, tw = _m(Q, "cfs"), _m(D, "ft"), _m(TW, "ft")
    if tw <= 0:
        raise ValueError("TW must be > 0 (use 0.4 D when unknown)")
    D50 = 0.2 * Df * (Qc / (math.sqrt(32.174) * Df**2.5)) ** (4 / 3) * (Df / tw)
    return {"D50": Q_(D50, "ft").to("inch"), "Q_over_D25": Qc / Df**2.5}


@strict(q_unit="m**2/s")
def chute_flow_on_slope(q_unit, slope, n) -> dict:
    """Uniform (normal) flow per unit width down an embankment face or chute (wide channel):
    y_n = (q n / sqrt(S))^(3/5) SI; V = q / y_n. Gives the velocity for riprap / ACB checks
    downstream of an overflow spillway (conservative: assumes the flow reaches normal depth)."""
    qm = _m(q_unit, "m**2/s")
    s = float(slope)
    yn = (qm * float(n) / math.sqrt(s)) ** 0.6
    return {"y_n": Q_(yn, "m").to("ft"), "V": Q_(qm / yn, "m/s").to("ft/s"),
            "Fr": qm / yn / math.sqrt(G * yn)}
