"""Substation ground grid design to IEEE Std 80-2013 (Guide for Safety in AC Substation Grounding).

Clause / equation numbers are IEEE 80-2013.  The chain an exam or design task follows:

1. surface-layer derating Cs (eq 27, 15.3), tolerable body current constants k = 0.116 (50 kg)
   and 0.157 (70 kg) (eq 6-7, 8.3);
2. tolerable step / touch voltages (eq 29-30 for 50 kg, 31-32 for 70 kg; 8.4);
3. grid resistance - Sverak (eq 52, 14.2) or Schwarz (eq 53-58, 14.3);
4. maximum grid current IG = Df Sf 3I0 (eq 64; Df eq 79/Table 10, 15.10);
5. GPR = IG Rg (16.5.1 step 6);
6. mesh voltage Em = rho Km Ki IG / LM (eq 80-89) and step voltage Es = rho Ks Ki IG / LS
   (eq 92-94), 16.5;
7. conductor size from fault current (eq 37 with Table 1 material constants, or eq 41 with Kf of
   Table 2).

Validity of the 16.5 simplified mesh/step equations (16.5.2): n <= 25, 0.25 m <= h <= 2.5 m,
d < 0.25 h, D > 2.5 m; grid of equally spaced conductors.  ``mesh_step_voltages`` reports these as
flags rather than refusing.

Units: lengths, resistivities (ohm*m), currents, times carry units; Cs, K-factors, n, X/R and
per-unit factors are plain numbers.  Internally SI (m, ohm*m, A, s).
"""

from __future__ import annotations

import math

from ..units import Q_, mag, strict

K_BODY = {50: 0.116, 70: 0.157}  # eq 6 / eq 7: k = sqrt(S_B), sqrt(0.0135) and sqrt(0.0246)


# ---- tolerable voltages -----------------------------------------------------------------------

@strict(rho="ohm*m", rho_s="ohm*m", h_s="m")
def surface_layer_factor(rho, rho_s, h_s) -> float:
    """Surface layer derating factor Cs (IEEE 80-2013 eq 27, 7.4):

        Cs = 1 - 0.09 (1 - rho/rho_s) / (2 hs + 0.09)     (hs in m)

    within 5 % of the analytic (Figure 11) value.  No surface layer (rho_s = rho or hs = 0):
    Cs = 1.  Note IEEE 80 Annex B rounds Cs to 0.74 before computing the tolerable voltages."""
    r, rs, hs = mag(rho, "ohm*m"), mag(rho_s, "ohm*m"), mag(h_s, "m")
    if hs <= 0:
        return 1.0
    return 1.0 - 0.09 * (1.0 - r / rs) / (2.0 * hs + 0.09)


@strict(rho_s="ohm*m", t_s="s")
def tolerable_step_touch(rho_s, t_s, Cs: float = 1.0, body_kg: int = 70) -> dict:
    """Tolerable step and touch voltages (IEEE 80-2013 8.4):

        E_step  = (1000 + 6   Cs rho_s) k / sqrt(ts)     (eq 29 / eq 31)
        E_touch = (1000 + 1.5 Cs rho_s) k / sqrt(ts)     (eq 30 / eq 32)

    k = 0.116 for a 50 kg body, 0.157 for 70 kg (eq 6, 7).  rho_s: surface material (or native
    soil when there is no surface layer, then Cs = 1); ts: shock duration (fault clearing time),
    0.03-3 s range of Dalziel's equation.  Returns both body weights plus the requested one."""
    rs, ts = mag(rho_s, "ohm*m"), mag(t_s, "s")
    if body_kg not in K_BODY:
        raise ValueError("body_kg must be 50 or 70")
    out = {}
    for kg, k in K_BODY.items():
        f = k / math.sqrt(ts)
        out[f"E_step{kg}"] = Q_((1000.0 + 6.0 * Cs * rs) * f, "V")
        out[f"E_touch{kg}"] = Q_((1000.0 + 1.5 * Cs * rs) * f, "V")
    out["E_step"] = out[f"E_step{body_kg}"]
    out["E_touch"] = out[f"E_touch{body_kg}"]
    out["Cs"] = Cs
    out["duration_in_dalziel_range"] = 0.03 <= ts <= 3.0
    return out


# ---- grid resistance --------------------------------------------------------------------------

@strict(rho="ohm*m", L_T="m", A="m**2", h="m")
def grid_resistance_sverak(rho, L_T, A, h=Q_(0, "m")) -> "Q_":
    """Grid resistance, Sverak (IEEE 80-2013 eq 52, 14.2):

        Rg = rho [ 1/LT + 1/sqrt(20 A) (1 + 1/(1 + h sqrt(20/A))) ]

    LT total buried length (grid conductors + rods), A grid area (m^2), h burial depth (m).
    h = 0 reduces to the Laurent-Niemann eq 51."""
    r, lt, a, hh = mag(rho, "ohm*m"), mag(L_T, "m"), mag(A, "m**2"), mag(h, "m")
    rg = r * (1.0 / lt + 1.0 / math.sqrt(20.0 * a) * (1.0 + 1.0 / (1.0 + hh * math.sqrt(20.0 / a))))
    return Q_(rg, "ohm")


def _schwarz_k(h: float, A: float, x: float) -> tuple[float, float]:
    """k1, k2 of IEEE 80-2013 Figure 25 (eq 57-58 curves) linearly interpolated in h/sqrt(A):
    curve A h = 0:            k1 = -0.04x + 1.41, k2 = 0.15x + 5.50
    curve B h = sqrt(A)/10:   k1 = -0.05x + 1.20, k2 = 0.10x + 4.68
    curve C h = sqrt(A)/6:    k1 = -0.05x + 1.13, k2 = -0.05x + 4.40
    x = length / width of the grid."""
    pts = [(0.0, -0.04 * x + 1.41, 0.15 * x + 5.50),
           (0.1, -0.05 * x + 1.20, 0.10 * x + 4.68),
           (1 / 6, -0.05 * x + 1.13, -0.05 * x + 4.40)]
    r = h / math.sqrt(A)
    if r >= pts[-1][0]:
        return pts[-1][1], pts[-1][2]
    for (r0, a0, b0), (r1, a1, b1) in zip(pts, pts[1:]):
        if r <= r1:
            t = (r - r0) / (r1 - r0)
            return a0 + t * (a1 - a0), b0 + t * (b1 - b0)
    return pts[-1][1], pts[-1][2]


@strict(rho="ohm*m", L_c="m", A="m**2", h="m", d="m", L_r="m", b_rod="m")
def grid_resistance_schwarz(rho, L_c, A, h, d, length_width_ratio: float = 1.0, n_rods: int = 0,
                            L_r=None, b_rod=None, k1: float | None = None,
                            k2: float | None = None) -> dict:
    """Grid (and rod) resistance, Schwarz (IEEE 80-2013 14.3, eq 53-58):

        R1 = rho/(pi Lc) [ ln(2Lc/a') + k1 Lc/sqrt(A) - k2 ]                       (eq 54)
        R2 = rho/(2 pi nR Lr) [ ln(4Lr/b) - 1 + 2 k1 Lr/sqrt(A) (sqrt(nR) - 1)^2 ]   (eq 55)
        Rm = rho/(pi Lc) [ ln(2Lc/Lr) + k1 Lc/sqrt(A) - k2 + 1 ]                     (eq 56)
        Rg = (R1 R2 - Rm^2) / (R1 + R2 - 2 Rm)                                       (eq 53)

    a' = sqrt(a 2h) for buried conductors (a = d/2), a' = a at the surface; k1, k2 from
    Figure 25 interpolated in h/sqrt(A) for the given length/width ratio unless passed.
    b_rod: rod radius (m).  No rods: Rg = R1."""
    r, lc, a, hh, dd = (mag(rho, "ohm*m"), mag(L_c, "m"), mag(A, "m**2"), mag(h, "m"),
                        mag(d, "m"))
    kk1, kk2 = _schwarz_k(hh, a, float(length_width_ratio))
    if k1 is not None:
        kk1 = float(k1)
    if k2 is not None:
        kk2 = float(k2)
    rad = dd / 2.0
    ap = math.sqrt(rad * 2.0 * hh) if hh > 0 else rad
    R1 = r / (math.pi * lc) * (math.log(2 * lc / ap) + kk1 * lc / math.sqrt(a) - kk2)
    out = {"R1": Q_(R1, "ohm"), "k1": kk1, "k2": kk2, "a_prime": Q_(ap, "m")}
    if n_rods and n_rods > 0:
        if L_r is None or b_rod is None:
            raise ValueError("rods need L_r (rod length) and b_rod (rod radius)")
        lr, b = mag(L_r, "m"), mag(b_rod, "m")
        nr = int(n_rods)
        R2 = r / (2 * math.pi * nr * lr) * (math.log(4 * lr / b) - 1
                                            + 2 * kk1 * lr / math.sqrt(a) * (math.sqrt(nr) - 1) ** 2)
        Rm = r / (math.pi * lc) * (math.log(2 * lc / lr) + kk1 * lc / math.sqrt(a) - kk2 + 1)
        Rg = (R1 * R2 - Rm * Rm) / (R1 + R2 - 2 * Rm)
        out.update({"R2": Q_(R2, "ohm"), "Rm": Q_(Rm, "ohm")})
    else:
        Rg = R1
    out["Rg"] = Q_(Rg, "ohm")
    return out


# ---- fault current to grid --------------------------------------------------------------------

@strict(t_f="s", f="Hz")
def decrement_factor(t_f, X_over_R: float, f=Q_(60, "Hz")) -> float:
    """Decrement factor Df (IEEE 80-2013 eq 79, Table 10):

        Df = sqrt(1 + Ta/tf (1 - exp(-2 tf / Ta))),   Ta = X/(omega R) = (X/R)/(2 pi f)

    tf: fault duration.  E.g. tf = 0.5 s, X/R = 20, 60 Hz -> 1.052 (Table 10)."""
    tf = mag(t_f, "s")
    ta = float(X_over_R) / (2 * math.pi * mag(f, "Hz"))
    if ta <= 0:
        return 1.0
    return math.sqrt(1.0 + ta / tf * (1.0 - math.exp(-2.0 * tf / ta)))


@strict(I_3I0="A")
def grid_current(I_3I0, Sf: float = 1.0, Df: float = 1.0, growth: float = 1.0) -> dict:
    """Maximum grid current IG = Df x Sf x Ig-symmetric, Ig = Sf 3I0 (IEEE 80-2013 eq 63-64),
    optionally times a system-growth factor Cp (15.9).  Sf = split factor (share of the
    zero-sequence fault current that flows between grid and remote earth, 15.9 / Annex C)."""
    i = mag(I_3I0, "A")
    Ig = float(Sf) * i
    IG = float(Df) * Ig * float(growth)
    return {"Ig": Q_(Ig, "A"), "IG": Q_(IG, "A"), "Sf": Sf, "Df": Df, "Cp": growth}


# ---- mesh and step voltage --------------------------------------------------------------------

@strict(L_c="m", L_p="m", A="m**2", L_x="m", L_y="m", D_m="m")
def geometric_n(L_c, L_p, A, L_x=None, L_y=None, D_m=None, shape: str = "auto") -> dict:
    """Effective number of parallel conductors n = na nb nc nd (IEEE 80-2013 eq 85-89):

        na = 2 Lc / Lp;  nb = sqrt(Lp / (4 sqrt(A)));  nc = (Lx Ly / A)^(0.7 A / (Lx Ly));
        nd = Dm / sqrt(Lx^2 + Ly^2)
    nb = 1 for square grids; nc = 1 for square and rectangular; nd = 1 for square,
    rectangular and L-shaped.  shape: 'square', 'rectangular', 'L', 'other' or 'auto'
    (square if Lp = 4 sqrt(A), else other when Lx/Ly/Dm are given)."""
    lc, lp, a = mag(L_c, "m"), mag(L_p, "m"), mag(A, "m**2")
    na = 2 * lc / lp
    nb = math.sqrt(lp / (4 * math.sqrt(a)))
    if shape == "auto":
        shape = "square" if abs(nb - 1.0) < 1e-9 else ("other" if L_x is not None else "rectangular")
    nc = nd = 1.0
    if shape == "square":
        nb = 1.0
    elif shape in ("L", "other"):
        if L_x is None or L_y is None:
            raise ValueError("L-shaped / irregular grids need L_x and L_y")
        lx, ly = mag(L_x, "m"), mag(L_y, "m")
        nc = (lx * ly / a) ** (0.7 * a / (lx * ly))
        if shape == "other":
            if D_m is None:
                raise ValueError("irregular grid needs D_m (max distance between two grid points)")
            nd = mag(D_m, "m") / math.sqrt(lx * lx + ly * ly)
    elif shape != "rectangular":
        raise ValueError("shape must be square, rectangular, L, other or auto")
    return {"n": na * nb * nc * nd, "na": na, "nb": nb, "nc": nc, "nd": nd, "shape": shape}


@strict(D="m", h="m", d="m")
def mesh_factor_Km(D, h, d, n: float, rods_on_perimeter: bool = False,
                   h0=Q_(1.0, "m")) -> dict:
    """Spacing factor for mesh voltage Km (IEEE 80-2013 eq 81-84):

        Km = 1/(2 pi) [ ln( D^2/(16 h d) + (D + 2h)^2/(8 D d) - h/(4 d) )
                        + Kii/Kh ln( 8 / (pi (2n - 1)) ) ]
        Kii = 1 with rods along the perimeter / corners (eq 82),
            = 1 / (2n)^(2/n) with no rods or few rods not on the perimeter (eq 83);
        Kh  = sqrt(1 + h/h0), h0 = 1 m (eq 84).
    D: conductor spacing; h: depth; d: conductor diameter."""
    DD, hh, dd = mag(D, "m"), mag(h, "m"), mag(d, "m")
    n = float(n)
    kii = 1.0 if rods_on_perimeter else 1.0 / (2 * n) ** (2.0 / n)
    kh = math.sqrt(1.0 + hh / mag(h0, "m"))
    t1 = math.log(DD**2 / (16 * hh * dd) + (DD + 2 * hh) ** 2 / (8 * DD * dd) - hh / (4 * dd))
    t2 = kii / kh * math.log(8.0 / (math.pi * (2 * n - 1)))
    return {"Km": (t1 + t2) / (2 * math.pi), "Kii": kii, "Kh": kh}


@strict(D="m", h="m")
def step_factor_Ks(D, h, n: float) -> float:
    """Spacing factor for step voltage Ks (IEEE 80-2013 eq 94, 0.25 m <= h <= 2.5 m):

        Ks = 1/pi [ 1/(2h) + 1/(D + h) + 1/D (1 - 0.5^(n-2)) ]"""
    DD, hh = mag(D, "m"), mag(h, "m")
    return (1 / (2 * hh) + 1 / (DD + hh) + 1 / DD * (1 - 0.5 ** (float(n) - 2))) / math.pi


def irregularity_Ki(n: float) -> float:
    """Irregularity factor Ki = 0.644 + 0.148 n (IEEE 80-2013 eq 89)."""
    return 0.644 + 0.148 * float(n)


@strict(rho="ohm*m", I_G="A", L_c="m", L_p="m", A="m**2", D="m", h="m", d="m", L_R="m",
        L_r="m", L_x="m", L_y="m", D_m="m")
def mesh_step_voltages(rho, I_G, L_c, L_p, A, D, h, d, L_R=Q_(0, "m"), L_r=None, L_x=None,
                       L_y=None, D_m=None, rods_on_perimeter: bool | None = None,
                       shape: str = "auto") -> dict:
    """Mesh (touch) and step voltages of a grid (IEEE 80-2013 16.5, eq 80-94).

        Em = rho Km Ki IG / LM        (eq 80)
          LM = Lc + LR                                         no rods / rods not on perimeter (eq 90)
          LM = Lc + [1.55 + 1.22 Lr/sqrt(Lx^2 + Ly^2)] LR      rods in corners / perimeter (eq 91)
        Es = rho Ks Ki IG / LS,  LS = 0.75 Lc + 0.85 LR        (eq 92-93)
    Lc total horizontal conductor, LR total rod length, Lr one rod length, Lp perimeter.
    rods_on_perimeter defaults to (L_R > 0).  Lx/Ly default to sqrt(A) (square).
    The n used for Km/Ki/Ks comes from ``geometric_n``.  Returns Em, Es, every factor and the
    16.5.2 validity flags (n <= 25, 0.25 <= h <= 2.5 m, d < 0.25h, D > 2.5 m)."""
    r, ig = mag(rho, "ohm*m"), mag(I_G, "A")
    lc, LR = mag(L_c, "m"), mag(L_R, "m")
    if rods_on_perimeter is None:
        rods_on_perimeter = LR > 0
    side = math.sqrt(mag(A, "m**2"))
    lx = mag(L_x, "m") if L_x is not None else side
    ly = mag(L_y, "m") if L_y is not None else side
    gn = geometric_n(L_c, L_p, A, L_x, L_y, D_m, shape)
    n = gn["n"]
    km = mesh_factor_Km(D, h, d, n, rods_on_perimeter)
    ki = irregularity_Ki(n)
    ks = step_factor_Ks(D, h, n)
    if rods_on_perimeter and LR > 0:
        if L_r is None:
            raise ValueError("rods on the perimeter need L_r (single rod length) for eq 91")
        LM = lc + (1.55 + 1.22 * mag(L_r, "m") / math.sqrt(lx * lx + ly * ly)) * LR
    else:
        LM = lc + LR
    LS = 0.75 * lc + 0.85 * LR
    Em = r * km["Km"] * ki * ig / LM
    Es = r * ks * ki * ig / LS
    hh, dd, DD = mag(h, "m"), mag(d, "m"), mag(D, "m")
    return {"Em": Q_(Em, "V"), "Es": Q_(Es, "V"), "Km": km["Km"], "Kii": km["Kii"],
            "Kh": km["Kh"], "Ki": ki, "Ks": ks, "n": n, "na": gn["na"], "nb": gn["nb"],
            "nc": gn["nc"], "nd": gn["nd"], "LM": Q_(LM, "m"), "LS": Q_(LS, "m"),
            "validity": {"n_le_25": n <= 25, "h_0_25_to_2_5_m": 0.25 <= hh <= 2.5,
                         "d_lt_0_25h": dd < 0.25 * hh, "D_gt_2_5_m": DD > 2.5}}


@strict(rho="ohm*m", rho_s="ohm*m", h_s="m", t_s="s", I_3I0="A", L_c="m", L_p="m", A="m**2",
        D="m", h="m", d="m", L_R="m", L_r="m", L_x="m", L_y="m", D_m="m", b_rod="m")
def ground_grid_design(rho, rho_s, h_s, t_s, I_3I0, L_c, L_p, A, D, h, d, *, Sf: float = 1.0,
                       Df: float = 1.0, body_kg: int = 70, L_R=Q_(0, "m"), L_r=None,
                       n_rods: int = 0, L_x=None, L_y=None, D_m=None,
                       rods_on_perimeter: bool | None = None, resistance: str = "sverak",
                       round_Cs: int | None = None, b_rod=None) -> dict:
    """IEEE 80-2013 16.4 design procedure (Figure 33) for one trial grid:

    Cs (eq 27) -> tolerable E_step/E_touch (8.4) -> Rg (Sverak eq 52, or Schwarz eq 53-58 with
    ``resistance='schwarz'``) -> IG = Df Sf 3I0 (eq 64) -> GPR = IG Rg; if GPR < E_touch the
    design is safe without further checks (step 6) -> Em, Es (16.5) -> Em <= E_touch and
    Es <= E_step (steps 9-10).  ``round_Cs`` (e.g. 2) rounds Cs as Annex B does (0.74).
    LT = Lc + LR for the Sverak resistance."""
    Cs = surface_layer_factor(rho, rho_s, h_s)
    if round_Cs is not None:
        Cs = round(Cs, int(round_Cs))
    tol = tolerable_step_touch(rho_s, t_s, Cs, body_kg)
    LT = Q_(mag(L_c, "m") + mag(L_R, "m"), "m")
    if resistance == "sverak":
        Rg = grid_resistance_sverak(rho, LT, A, h)
        rdet = None
    elif resistance == "schwarz":
        ratio = (mag(L_x, "m") / mag(L_y, "m")) if (L_x is not None and L_y is not None) else 1.0
        rdet = grid_resistance_schwarz(rho, L_c, A, h, d, max(ratio, 1 / ratio), n_rods, L_r, b_rod)
        Rg = rdet["Rg"]
    else:
        raise ValueError("resistance must be 'sverak' or 'schwarz'")
    gc = grid_current(I_3I0, Sf, Df)
    IG = gc["IG"]
    gpr = (IG * Rg).to("V")
    ms = mesh_step_voltages(rho, IG, L_c, L_p, A, D, h, d, L_R, L_r, L_x, L_y, D_m,
                            rods_on_perimeter)
    touch_ok = ms["Em"] <= tol["E_touch"]
    step_ok = ms["Es"] <= tol["E_step"]
    return {"Cs": Cs, "E_touch_tolerable": tol["E_touch"], "E_step_tolerable": tol["E_step"],
            "tolerable": tol, "Rg": Rg, "resistance_detail": rdet, "L_T": LT, "IG": IG,
            "GPR": gpr, "GPR_below_touch": gpr <= tol["E_touch"], **ms,
            "touch_ok": touch_ok, "step_ok": step_ok,
            "safe": bool(gpr <= tol["E_touch"] or (touch_ok and step_ok))}


# ---- conductor sizing -------------------------------------------------------------------------

# IEEE 80-2013 Table 1 material constants: alpha_r (1/degC at 20 degC), K0 (degC), Tm fusing
# (degC), rho_r (micro-ohm cm at 20 degC), TCAP (J/(cm^3 degC)).  Cited defaults; verify against
# the task's copy of Table 1.
MATERIALS = {
    "copper_annealed": (0.00393, 234.0, 1083.0, 1.72, 3.42),
    "copper_hard_drawn": (0.00381, 242.0, 1084.0, 1.78, 3.42),
    "copper_clad_steel_40": (0.00378, 245.0, 1084.0, 4.40, 3.85),
    "copper_clad_steel_30": (0.00378, 245.0, 1084.0, 5.86, 3.85),
    "aluminum_ec": (0.00403, 228.0, 657.0, 2.86, 2.56),
    "steel_1020": (0.00160, 605.0, 1510.0, 15.90, 3.28),
    "stainless_304": (0.00130, 749.0, 1400.0, 72.00, 4.03),
    "zinc_coated_steel_rod": (0.00320, 293.0, 419.0, 20.10, 3.93),
}


@strict(I="A", t_c="s", T_a="degC", T_m="degC")
def conductor_size(I, t_c, material: str = "copper_annealed", T_a=Q_(40, "degC"), T_m=None,
                   constants: tuple | None = None) -> dict:
    """Minimum ground conductor cross-section (IEEE 80-2013 eq 37, 11.3.1):

        A_mm2 = I_kA / sqrt( (TCAP 1e-4 / (tc alpha_r rho_r)) ln((K0 + Tm)/(K0 + Ta)) )
    (kcmil form eq 40: A_kcmil = 197.4 A_mm2/100... = A_mm2 x 1.9735).  ``constants`` =
    (alpha_r, K0, Tm, rho_r, TCAP) overrides Table 1; ``T_m`` overrides the fusing temperature
    (e.g. 250 degC for bolted / 450 degC for brazed connections)."""
    ar, k0, tm, rr, tcap = constants if constants is not None else MATERIALS[material]
    if T_m is not None:
        tm = mag(T_m, "degC")
    ta = mag(T_a, "degC")
    i_ka = mag(I, "kA")
    tc = mag(t_c, "s")
    den = math.sqrt(tcap * 1e-4 / (tc * ar * rr) * math.log((k0 + tm) / (k0 + ta)))
    a_mm2 = i_ka / den
    return {"A": Q_(a_mm2, "mm**2"), "A_kcmil": Q_(a_mm2 * 1.973525, "kcmil"),
            "d_solid": Q_(math.sqrt(4 * a_mm2 / math.pi), "mm"), "T_m": Q_(tm, "degC")}
