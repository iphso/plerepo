"""Underground cable ampacity: Neher-McGrath (NEC 310.14(B)(2) "engineering supervision",
IEEE Std 835 / AIEE paper 57-660, 1957) with the IEC 60287 forms of the same components.

Steady-state heat balance for the hottest conductor (per conductor, per metre):

    Tc - Ta = Wc [Ri] + Wd Ri / 2 + Wcable_tot [Rsd + Rd] + dT_earth          (1)

    Wc = I^2 Rac(Tc)                          conductor loss per conductor, W/m
    Wcable_tot = n (Wc (1 + Ys) + Wd)         loss of the whole cable (n conductors) in the duct
    dT_earth   = earth rise at the duct, by superposition over every loaded duct k (image method):
        own duct  p:  W_p [rho/2pi ln(Dx/Do) + LF rho/2pi ln(4 L_p / Dx)]
        each other k: LF W_k rho/2pi ln(d'_pk / d_pk)
        concrete-envelope correction (Neher-McGrath Eq. 41 / IEC 60287-2-1 2.2.7.3):
                      LF (rho_e - rho_c)/2pi G_b SUM_k W_k
    where the cyclic part of the losses is multiplied by the loss factor (LF, the "load factor" of
    NEC/Neher-McGrath applied to the earth portion beyond Dx), dielectric loss Wd is constant.

Single-duct closed form (Neher-McGrath Eq. 1 / NEC 310.14(B)(2)):
    I = sqrt( (Tc - (Ta + dTd)) / (Rdc (1 + Yc) R'ca) )

Components:
- conductor DC and AC resistance with skin and proximity effect (IEC 60287-1-1 2.1.1-2.1.4);
- insulation (IEC 60287-2-1 Eq. 1 / Neher-McGrath Eq. 47): T1 = rho/2pi ln(Di/dc);
- cable surface to duct (air space) (IEC 60287-2-1 2.2.7.1, Table 4 constants U, V, Y; the
  Neher-McGrath A', B', C' constants are the same numbers in inch units);
- duct wall: rho/2pi ln(Do/Di);
- earth (image method, exact u + sqrt(u^2 - 1) or Neher-McGrath 4L/D);
- duct bank equivalent radius r_b and geometric factor G_b (Neher-McGrath Eq. 41-42,
  IEC 60287-2-1 Eq. for "cables in ducts in a concrete bank", valid y/x < 3).

Validated against: the IEEE Std 399-1997 clause 13.5 3x5 duct-bank example (computed conductor
temperatures, Figure 13-4) - see tests/test_elec_cable_thermal.py.

Units: thermal resistivity in K*m/W (1 degC-cm/W "RHO" = 0.01 K*m/W; pass "90 cm*K/W"),
thermal resistances per unit length in K*m/W, losses in W/m, lengths and temperatures with units.
Thermal "ohm-ft" of IEEE 399/835 equals K*ft/W (pass "1.43 K*ft/W").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..units import Q_, mag, require, strict
from .tables import interpolate_table  # noqa: F401  (re-exported for table-based ampacity)

TWO_PI = 2 * math.pi

#: IEC 60287-2-1 Table 4 constants (U, V, Y) for cable-to-duct thermal resistance
#: T = U / (1 + 0.1 (V + Y theta_m) De), De cable OD in mm, theta_m mean fill temperature degC.
#: (Neher-McGrath A' = 3.28 U [thermal ohm-ft], B' = 2.54 V, C' = 2.54 Y with De in inches.)
#: Labeled default; override with the study's values.
DUCT_CONSTANTS = {
    "metallic": (5.2, 1.4, 0.011),
    "fibre_in_air": (5.2, 0.83, 0.006),
    "fibre_in_concrete": (5.2, 0.91, 0.010),
    "asbestos_cement_in_air": (5.2, 1.2, 0.006),
    "asbestos_cement_in_concrete": (5.2, 1.1, 0.011),
    "earthenware": (1.87, 0.28, 0.0036),
    "gas_pressure_pipe": (0.95, 0.46, 0.0021),
    "oil_pressure_pipe": (0.26, 0.0, 0.0026),
}

_T0 = {"cu": 234.5, "al": 228.1}   # inferred zero-resistance temperature (IEEE / ICEA), degC


def _mat(material: str) -> str:
    m = material.lower()
    if m.startswith("c"):
        return "cu"
    if m.startswith("a"):
        return "al"
    raise ValueError("material: 'cu' or 'al'")


# ---- conductor resistance ---------------------------------------------------------------------

@strict(R_ref="ohm/m", T_ref="degC", T="degC")
def resistance_at_temperature(R_ref, T_ref, T, material="cu") -> "Q_":
    """R(T) = R_ref (T0 + T)/(T0 + T_ref); T0 = 234.5 (Cu), 228.1 (Al) (IEEE 835 / ICEA;
    equivalent to IEC 60287 alpha20 = 0.00393 Cu, 0.00403 Al)."""
    t0 = _T0[_mat(material)]
    return (R_ref * (t0 + mag(T, "degC")) / (t0 + mag(T_ref, "degC"))).to("ohm/m")


@strict(R_dc="ohm/m", f="Hz", d_c="mm", s="mm")
def skin_proximity(R_dc, f=Q_(60, "Hz"), d_c=None, s=None, ks=1.0, kp=1.0,
                   arrangement="three", shaped=False) -> dict:
    """Skin and proximity effect factors, IEC 60287-1-1 2.1.2 and 2.1.4:
        xs^2 = 8 pi f ks 1e-7 / R'      ys = xs^4 / (192 + 0.8 xs^4)       (xs <= 2.8)
        xp^2 = 8 pi f kp 1e-7 / R'      Fp = xp^4 / (192 + 0.8 xp^4)
        three cores / three single-core: yp = Fp (dc/s)^2 [0.312 (dc/s)^2 + 1.18/(Fp + 0.27)]
        two cores / two single-core:     yp = 2.9 Fp (dc/s)^2
    R' = DC resistance at operating temperature (ohm/m); dc conductor diameter; s centre-to-centre
    spacing. ks = kp = 1 for round stranded (IEC 60287-1-1 Table 2: compact segmental ks=0.435,
    dried/impregnated kp=0.8; check the table). Omit d_c/s for skin effect only.
    shaped=True: multi-core cable with shaped (sector) conductors, IEC 60287-1-1 2.1.4.1.2 -
    yp is 2/3 of the round-conductor value, with d_c = dx (diameter of the equivalent circular
    conductor of equal area and compaction) and s = dx + t (t = insulation thickness between
    conductors); the caller passes those d_c and s.
    Skin effect alone (ks = 1) reproduces the classic 60 Hz skin-effect ac/dc ratio table
    (Okonite Engineering Data Table 1-5, 65 degC, "skin effect only": 350 kcmil Cu 1.009,
    500 kcmil 1.018, 1000 kcmil 1.067). Those tables - and the Yc data of the IEEE Std 399-1997
    clause 13.5 duct-bank example (0.018 for 500 kcmil, 0.009 for 350 kcmil 3/C) - neglect the
    proximity effect; for a 3/C cable the IEC proximity term can double or triple Yc, so compare
    with ys, not ys + yp, when matching such data.
    Returns {"ys", "yp", "Rac_over_Rdc"}. For cables in magnetic conduit IEC 60287-1-1 2.1.5 and
    the NEC/ICEA practice multiply (ys + yp) by 1.5 (pass the factor via ``magnetic_factor`` of
    ac_resistance)."""
    r = mag(R_dc, "ohm/m")
    fz = mag(f, "Hz")
    xs2 = 8 * math.pi * fz * ks * 1e-7 / r
    ys = xs2 ** 2 / (192 + 0.8 * xs2 ** 2)
    yp = 0.0
    if d_c is not None and s is not None:
        xp2 = 8 * math.pi * fz * kp * 1e-7 / r
        F = xp2 ** 2 / (192 + 0.8 * xp2 ** 2)
        ratio = mag(d_c, "mm") / mag(s, "mm")
        if arrangement in ("three", "3"):
            yp = F * ratio ** 2 * (0.312 * ratio ** 2 + 1.18 / (F + 0.27))
        elif arrangement in ("two", "2"):
            yp = 2.9 * F * ratio ** 2
        else:
            raise ValueError("arrangement: 'three' or 'two'")
        if shaped:
            yp *= 2.0 / 3.0
    return {"ys": ys, "yp": yp, "Rac_over_Rdc": 1 + ys + yp}


@strict(R_dc_ref="ohm/m", T_ref="degC", T="degC", f="Hz", d_c="mm", s="mm")
def ac_resistance(R_dc_ref, T_ref, T, material="cu", f=Q_(60, "Hz"), d_c=None, s=None,
                  ks=1.0, kp=1.0, arrangement="three", magnetic_factor=1.0,
                  shaped=False) -> dict:
    """AC resistance at operating temperature: Rac = Rdc(T) (1 + m (ys + yp)) (IEC 60287-1-1
    Eq. 1; m = magnetic_factor, 1.5 for cables in steel conduit/pipe). Returns
    {"R_ac", "R_dc", "ys", "yp", "Yc"} with Yc = m (ys + yp) (Neher-McGrath Ycs + Ycp)."""
    rdc = resistance_at_temperature(R_dc_ref, T_ref, T, material)
    sp = skin_proximity(rdc, f, d_c, s, ks, kp, arrangement, shaped)
    yc = magnetic_factor * (sp["ys"] + sp["yp"])
    return {"R_ac": (rdc * (1 + yc)).to("ohm/m"), "R_dc": rdc, "ys": sp["ys"], "yp": sp["yp"],
            "Yc": yc}


# ---- thermal resistances ----------------------------------------------------------------------

@strict(rho="K*m/W", D_outer="mm", D_inner="mm")
def cylinder_resistance(rho, D_outer, D_inner) -> "Q_":
    """Thermal resistance of a cylindrical layer: rho/2pi ln(Do/Di) (IEC 60287-2-1 Eq. 1 for
    insulation of a single-core cable; duct wall; jacket). K*m/W."""
    return Q_(mag(rho, "K*m/W") / TWO_PI * math.log(mag(D_outer, "mm") / mag(D_inner, "mm")), "K*m/W")


@strict(D_cable="mm", T_mean="degC")
def cable_to_duct_resistance(D_cable, T_mean=Q_(60, "degC"), duct="fibre_in_concrete", U=None,
                             V=None, Y=None) -> "Q_":
    """Thermal resistance between cable surface and duct inner wall (air space),
    IEC 60287-2-1 2.2.7.1: T4' = U / (1 + 0.1 (V + Y theta_m) De), De in mm (for several cables
    in one duct use the equivalent diameter: 2 cables 1.65 d, 3 cables 2.15 d, 4 cables 2.5 d).
    Neher-McGrath Rsd = n' A'/(1 + (B' + C' Tm) De') is the same equation in inch units.
    duct: key of DUCT_CONSTANTS, or pass U, V, Y. PVC/PE duct in concrete is commonly modeled as
    'fibre_in_concrete' (Neher-McGrath practice) - state the assumption. Result is per CABLE
    (multiplies the total heat of the cable(s) in the duct)."""
    if U is None or V is None or Y is None:
        u, v, y = DUCT_CONSTANTS[duct]
        U, V, Y = (u if U is None else U), (v if V is None else V), (y if Y is None else Y)
    de = mag(D_cable, "mm")
    return Q_(U / (1 + 0.1 * (V + Y * mag(T_mean, "degC")) * de), "K*m/W")


@strict(D="mm")
def equivalent_diameter(D, n_cables: int) -> "Q_":
    """Equivalent diameter of n identical cables pulled into one duct (IEC 60287-2-1 2.2.7.1,
    Neher-McGrath De'): 1 -> d, 2 -> 1.65 d, 3 -> 2.15 d, 4 -> 2.5 d."""
    f = {1: 1.0, 2: 1.65, 3: 2.15, 4: 2.5}.get(int(n_cables))
    if f is None:
        raise ValueError("n_cables 1..4")
    return (D * f).to("mm")


@strict(rho="K*m/W", depth="mm", D="mm")
def earth_resistance(rho, depth, D, exact=True) -> "Q_":
    """Isolated buried cylinder, image method (IEC 60287-2-1 Eq. 5 / Neher-McGrath):
    T4 = rho/2pi ln(u + sqrt(u^2 - 1)), u = 2L/D (exact=True) or rho/2pi ln(4L/D)
    (Neher-McGrath approximation). depth L to the centre."""
    u = 2 * mag(depth, "mm") / mag(D, "mm")
    g = math.log(u + math.sqrt(u * u - 1)) if exact else math.log(2 * u)
    return Q_(mag(rho, "K*m/W") / TWO_PI * g, "K*m/W")


@strict(width="mm", height="mm")
def duct_bank_equivalent_radius(width, height) -> "Q_":
    """Equivalent radius of a rectangular duct bank (Neher-McGrath Eq. 42, IEC 60287-2-1 2.2.7.3):
        ln r_b = 1/2 (x/y)(4/pi - x/y) ln(1 + y^2/x^2) + ln(x/2),  x = shorter, y = longer side
    (valid for y/x < 3)."""
    a, b = mag(width, "mm"), mag(height, "mm")
    x, y = min(a, b), max(a, b)
    if y / x >= 3:
        raise ValueError("duct bank aspect ratio >= 3: r_b formula not valid")
    lnr = 0.5 * (x / y) * (4 / math.pi - x / y) * math.log(1 + y * y / (x * x)) + math.log(x / 2)
    return Q_(math.exp(lnr), "mm")


@strict(depth_center="mm", width="mm", height="mm")
def duct_bank_geometric_factor(depth_center, width, height) -> float:
    """G_b = ln(u + sqrt(u^2 - 1)), u = L_G / r_b (Neher-McGrath Eq. 41 in natural-log form;
    IEC 60287-2-1). The concrete-envelope correction to each cable's external thermal resistance
    is (rho_earth - rho_concrete)/2pi * N * G_b for N equally loaded cables."""
    rb = duct_bank_equivalent_radius(width, height).to("mm").magnitude
    u = mag(depth_center, "mm") / rb
    return math.log(u + math.sqrt(u * u - 1))


# ---- multi-duct temperature / ampacity solver -------------------------------------------------

@dataclass
class DuctCable:
    """One duct (or direct-buried cable) position and the cable in it.

    x, y: horizontal position and DEPTH below grade of the duct centre.
    I: current per conductor. n: current-carrying conductors in the duct (3 for a 3/C cable or a
    triplex/3 single-core set). R_dc_ref at T_ref; Yc = skin+proximity fraction (Rac = Rdc(1+Yc));
    Ys: shield/sheath loss fraction of conductor loss. W_d: dielectric loss per conductor.
    R_ins: insulation (+jacket) thermal resistance PER CONDUCTOR (multiplies one conductor's loss).
    D_cable: overall diameter of the cable or equivalent diameter of the group in the duct
    (for R_sd); D_duct_in, D_duct_out, rho_duct: duct wall. Set R_sd / R_duct explicitly to bypass
    the formulas. For direct burial set D_duct_out = D_cable and R_sd = R_duct = 0.
    """
    x: "Q_"
    y: "Q_"
    I: "Q_"
    R_dc_ref: "Q_"
    R_ins: "Q_"
    D_cable: "Q_"
    D_duct_out: "Q_"
    D_duct_in: "Q_" = None
    T_ref: "Q_" = Q_(25, "degC")
    material: str = "cu"
    n: int = 3
    Yc: float = 0.0
    Ys: float = 0.0
    W_d: "Q_" = Q_(0.0, "W/m")
    rho_duct: "Q_" = Q_(6.0, "K*m/W")
    duct_type: str = "fibre_in_concrete"
    R_sd: "Q_" = None
    R_duct: "Q_" = None
    name: str = ""


def _dc(d: DuctCable | dict) -> DuctCable:
    if isinstance(d, DuctCable):
        obj = d
    else:
        obj = DuctCable(**d)
    for nm, ref in (("x", "m"), ("y", "m"), ("I", "A"), ("R_dc_ref", "ohm/m"), ("R_ins", "K*m/W"),
                    ("D_cable", "mm"), ("D_duct_out", "mm"), ("D_duct_in", "mm"), ("T_ref", "degC"),
                    ("W_d", "W/m"), ("rho_duct", "K*m/W"), ("R_sd", "K*m/W"), ("R_duct", "K*m/W")):
        setattr(obj, nm, require(getattr(obj, nm), ref, f"duct.{nm}"))
    return obj


@strict(T_ambient="degC", rho_earth="K*m/W", rho_concrete="K*m/W", bank_width="mm",
        bank_height="mm", bank_depth_top="mm", Dx="mm")
def duct_bank_temperatures(ducts: list, T_ambient, rho_earth, rho_concrete=None, bank_width=None,
                           bank_height=None, bank_depth_top=None, LF=1.0, Dx=Q_(211, "mm"),
                           exact_images=False, max_iter=50) -> dict:
    """Steady conductor temperature in every duct (Neher-McGrath with mutual heating by images),
    iterating Rac(Tc) and the mean air-space temperature.

    ducts: list of DuctCable (or dicts of its fields). rho_concrete + bank_* (width, height,
    depth to the TOP of the envelope) enable the concrete envelope correction G_b; without them
    the medium is uniform rho_earth (direct burial or ducts in earth).
    LF: loss (load) factor applied to the cyclic losses beyond the Neher-McGrath fictitious
    diameter Dx (Dx = 211 mm = 8.3 in for a daily cycle, Neher-McGrath Eq. 30); LF = 1 for
    continuous load. exact_images: ln(u+sqrt(u^2-1)) instead of ln(4L/Dx).
    Returns {"T": [degC per duct], "hottest", "T_max", "G_b", "rows": [...]} where each row
    gives the temperature-rise breakdown (K): dT_ins, dT_duct (air space + wall), dT_self_earth,
    dT_mutual, dT_bank, and the thermal resistances used (K*m/W)."""
    ds = [_dc(d) for d in ducts]
    ta = mag(T_ambient, "degC")
    rhoe = mag(rho_earth, "K*m/W")
    rhoc = mag(rho_concrete, "K*m/W") if rho_concrete is not None else rhoe
    dx = mag(Dx, "m")
    gb = 0.0
    if rho_concrete is not None and bank_width is not None:
        lg = mag(bank_depth_top, "mm") + mag(bank_height, "mm") / 2
        gb = duct_bank_geometric_factor(Q_(lg, "mm"), bank_width, bank_height)
    xs = [mag(d.x, "m") for d in ds]
    ys = [mag(d.y, "m") for d in ds]
    N = len(ds)

    def ln_image(p, k):
        if p == k:
            L = ys[p]
            if exact_images:
                u = 2 * L / dx
                return math.log(u + math.sqrt(u * u - 1))
            return math.log(4 * L / dx)
        dpk = math.hypot(xs[p] - xs[k], ys[p] - ys[k])
        dpk_img = math.hypot(xs[p] - xs[k], ys[p] + ys[k])
        return math.log(dpk_img / dpk)

    # precompute floats (the loop runs many times inside duct_bank_ampacity)
    pre = []
    for d in ds:
        t0 = _T0[_mat(d.material)]
        if d.R_sd is not None:
            sd = ("fixed", mag(d.R_sd, "K*m/W"))
        elif d.D_duct_in is None:
            sd = ("fixed", 0.0)
        else:
            U, V, Y = DUCT_CONSTANTS[d.duct_type]
            sd = ("iec", (U, V, Y, mag(d.D_cable, "mm")))
        if d.R_duct is not None:
            rdw = mag(d.R_duct, "K*m/W")
        elif d.D_duct_in is None:
            rdw = 0.0
        else:
            rdw = cylinder_resistance(d.rho_duct, d.D_duct_out, d.D_duct_in).magnitude
        pre.append(dict(r_ref=mag(d.R_dc_ref, "ohm/m"), t_ref=mag(d.T_ref, "degC"), t0=t0,
                        I=mag(d.I, "A"), wd1=mag(d.W_d, "W/m"), ri=mag(d.R_ins, "K*m/W"),
                        do=mag(d.D_duct_out, "m"), sd=sd, rdw=rdw))
    lnimg = [[ln_image(p, k) for k in range(N)] for p in range(N)]
    T = [ta + 40.0] * N
    Tm = [ta + 30.0] * N
    rows = []
    for _ in range(max_iter):
        wc, wcyc, wd, wtot = [], [], [], []
        for p, d in enumerate(ds):
            c = pre[p]
            rac = c["r_ref"] * (c["t0"] + T[p]) / (c["t0"] + c["t_ref"]) * (1 + d.Yc)
            w = c["I"] ** 2 * rac
            wc.append(w)
            wcyc.append(d.n * w * (1 + d.Ys))
            wd.append(d.n * c["wd1"])
            wtot.append(wcyc[-1] + wd[-1])
        # effective (time-averaged beyond Dx) losses
        weff = [LF * wcyc[k] + wd[k] for k in range(N)]
        sum_weff = sum(weff)
        newT, rows = [], []
        for p, d in enumerate(ds):
            c = pre[p]
            if c["sd"][0] == "fixed":
                rsd = c["sd"][1]
            else:
                U, V, Y, de = c["sd"][1]
                rsd = U / (1 + 0.1 * (V + Y * Tm[p]) * de)
            rdw, ri, do = c["rdw"], c["ri"], c["do"]
            # own duct: full losses out to Dx, effective losses beyond
            dT_self = wtot[p] * rhoc / TWO_PI * math.log(dx / do) \
                + weff[p] * rhoc / TWO_PI * lnimg[p][p]
            dT_mut = sum(weff[k] * rhoc / TWO_PI * lnimg[p][k] for k in range(N) if k != p)
            dT_bank = (rhoe - rhoc) / TWO_PI * gb * sum_weff
            dT_earth = dT_self + dT_mut + dT_bank
            dT_duct = wtot[p] * (rsd + rdw)
            dT_ins = wc[p] * ri + c["wd1"] * ri / 2
            tc = ta + dT_ins + dT_duct + dT_earth
            newT.append(tc)
            t_duct_in = ta + dT_earth + wtot[p] * rdw
            t_cable_surf = t_duct_in + wtot[p] * rsd
            Tm[p] = (t_duct_in + t_cable_surf) / 2
            rows.append({"name": d.name or f"duct{p + 1}", "T_conductor": tc,
                         "W_conductor": wc[p], "W_duct_total": wtot[p],
                         "R_ins": ri, "R_sd": rsd, "R_duct": rdw,
                         "dT_ins": dT_ins, "dT_duct": dT_duct, "dT_self_earth": dT_self,
                         "dT_mutual": dT_mut, "dT_bank": dT_bank})
        conv = max(abs(a - b) for a, b in zip(newT, T)) < 1e-4
        T = newT
        if conv:
            break
    for r in rows:
        r["T_conductor"] = Q_(r["T_conductor"], "degC")
        r["W_conductor"] = Q_(r["W_conductor"], "W/m")
        r["W_duct_total"] = Q_(r["W_duct_total"], "W/m")
    hot = max(range(N), key=lambda k: T[k])
    return {"T": [Q_(t, "degC") for t in T], "hottest": rows[hot]["name"],
            "T_max": Q_(T[hot], "degC"), "G_b": gb, "rows": rows}


@strict(T_max="degC", T_ambient="degC", rho_earth="K*m/W", rho_concrete="K*m/W",
        bank_width="mm", bank_height="mm", bank_depth_top="mm", Dx="mm")
def duct_bank_ampacity(ducts: list, T_max, T_ambient, rho_earth, rho_concrete=None,
                       bank_width=None, bank_height=None, bank_depth_top=None, LF=1.0,
                       Dx=Q_(211, "mm"), exact_images=False, loaded=None) -> dict:
    """Uniform ampacity: the largest current scale s such that every duct's conductor stays at or
    below T_max when duct p carries s * I_p (set I = "1 A" in every duct for a common ampacity per
    conductor; give relative currents to keep a load ratio). ``loaded``: indices of ducts whose
    current is scaled (others keep their I). Bisection on s with duct_bank_temperatures.
    Returns {"scale", "I": [per duct], "T": [...], "hottest"}."""
    ds = [_dc(d) for d in ducts]
    idx = set(range(len(ds))) if loaded is None else set(loaded)
    kw = dict(T_ambient=T_ambient, rho_earth=rho_earth, rho_concrete=rho_concrete,
              bank_width=bank_width, bank_height=bank_height, bank_depth_top=bank_depth_top,
              LF=LF, Dx=Dx, exact_images=exact_images)
    tmax = mag(T_max, "degC")

    def run(s):
        dd = []
        for k, d in enumerate(ds):
            dn = DuctCable(**{f: getattr(d, f) for f in d.__dataclass_fields__})
            if k in idx:
                dn.I = d.I * s
            dd.append(dn)
        return duct_bank_temperatures(dd, **kw), dd

    lo, hi = 0.0, 1.0
    while run(hi)[0]["T_max"].to("degC").magnitude < tmax:
        hi *= 2
        if hi > 1e7:
            raise ValueError("no finite ampacity found")
    for _ in range(40):
        mid = (lo + hi) / 2
        if run(mid)[0]["T_max"].to("degC").magnitude < tmax:
            lo = mid
        else:
            hi = mid
    res, dd = run(lo)
    return {"scale": lo, "I": [d.I.to("A") for d in dd], "T": res["T"], "hottest": res["hottest"],
            "T_max": res["T_max"]}


@strict(T_conductor="degC", T_ambient="degC", R_dc="ohm/m", R_ca_prime="K*m/W", dT_dielectric="K")
def neher_mcgrath_ampacity(T_conductor, T_ambient, R_dc, R_ca_prime, Yc=0.0,
                           dT_dielectric=Q_(0.0, "K")) -> "Q_":
    """Neher-McGrath Eq. 1 (NEC 310.14(B)(2) formula):
        I = sqrt( (Tc - (Ta + dTd)) / (Rdc (1 + Yc) R'ca) )
    Rdc at Tc (ohm/m), R'ca effective thermal resistance conductor-to-ambient per conductor
    (K*m/W, including n' multipliers, shield loss factor and load factor), dTd dielectric rise."""
    num = mag(T_conductor, "degC") - mag(T_ambient, "degC") - mag(dT_dielectric, "K")
    den = mag(R_dc, "ohm/m") * (1 + Yc) * mag(R_ca_prime, "K*m/W")
    return Q_(math.sqrt(max(num, 0.0) / den), "A")


@strict(rho_earth="K*m/W", depth="mm", D_x="mm", D_outer="mm")
def earth_resistance_with_load_factor(rho_earth, depth, D_outer, LF=1.0, F=1.0,
                                      D_x=Q_(211, "mm")) -> "Q_":
    """Neher-McGrath Eq. 30-32 effective earth thermal resistance (per unit of cable heat):
        R_e = rho/2pi [ ln(Dx/De) + LF ln(4 L F / Dx) ]
    F = product of image-distance ratios d'_pk/d_pk to the other equally loaded cables
    (mutual heating factor, Neher-McGrath Eq. 33)."""
    rho = mag(rho_earth, "K*m/W")
    dx, de, L = mag(D_x, "mm"), mag(D_outer, "mm"), mag(depth, "mm")
    return Q_(rho / TWO_PI * (math.log(dx / de) + LF * math.log(4 * L * F / dx)), "K*m/W")


def mutual_heating_factor(positions: list, p: int) -> float:
    """Neher-McGrath F = PRODUCT_{k != p} d'_pk / d_pk for cable p among positions [(x, depth), ...]
    (quantities or "1 ft" strings; image of k is mirrored in the ground surface)."""
    pts = [(mag(require(x, "m", "x"), "m"), mag(require(y, "m", "y"), "m")) for x, y in positions]
    xp, yp = pts[p]
    F = 1.0
    for k, (xk, yk) in enumerate(pts):
        if k == p:
            continue
        F *= math.hypot(xp - xk, yp + yk) / math.hypot(xp - xk, yp - yk)
    return F


@strict(T_max="degC", T_new="degC", T_ambient="degC", T_ambient_table="degC",
        rho_table="K*m/W", rho_new="K*m/W")
def table_ampacity_correction(T_max, T_ambient, T_ambient_table, T_new=None, rho_table=None,
                              rho_new=None, rho_exponent=0.5) -> float:
    """Factor to move a tabulated underground ampacity to other conditions:
    temperature (Neher-McGrath / NEC 310.15(B) form) sqrt((Tc' - Ta')/(Tc - Ta)) and, optionally,
    an approximate soil-resistivity factor (rho_table/rho_new)^rho_exponent (rough: earth is only
    part of R'ca; prefer a recomputation or the tabulated RHO columns)."""
    tc = mag(T_max, "degC")
    tcn = mag(T_new, "degC") if T_new is not None else tc
    f = math.sqrt((tcn - mag(T_ambient, "degC")) / (tc - mag(T_ambient_table, "degC")))
    if rho_table is not None and rho_new is not None:
        f *= (mag(rho_table, "K*m/W") / mag(rho_new, "K*m/W")) ** rho_exponent
    return f
