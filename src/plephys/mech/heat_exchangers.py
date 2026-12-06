"""Heat-exchanger rating and sizing: LMTD with F-correction, effectiveness-NTU, overall U.

Methods (all standard textbook relations; the `ht` library is used only in tests as an
independent implementation):

- LMTD for counterflow / parallel flow; F-correction for any configuration below, computed as
  F = NTU_counterflow(P, R) / NTU_config(P, R) (exact, follows from q = UA F LMTD_cf = eps Cmin dT_max),
  plus Bowman's closed form for the 1-shell / 2n-tube-pass exchanger as a second method
  (Bowman, Mueller & Nagle 1940; Incropera 7e Fig. 11S.1; TEMA).
- eps-NTU relations, Incropera & DeWitt 7e Table 11.3 / 11.4 and Kays & London (1984):
    counterflow, parallel, shell_tube (1 shell pass, 2n tube passes, N shells in series),
    crossflow_unmixed (exact series; Kays & London / Baclic 1990 -- the 'approx' Incropera
    form eps = 1-exp[(1/Cr)NTU^0.22(exp(-Cr NTU^0.78)-1)] is also offered),
    crossflow_cmax_mixed, crossflow_cmin_mixed, crossflow_both_mixed, and Cr = 0 (condenser /
    evaporator / boiler).
- Overall U from film coefficients, wall and fouling resistances (Incropera eq. 11.5;
  TEMA fouling factors are INPUTS -- take them from the project specification).
- Plate heat exchanger: channel geometry, Martin (1996) chevron Nu (via `ht`), counterflow eps-NTU.

Units: temperatures, capacity rates (W/K), UA (W/K), U (W/m^2K), h, areas, lengths and fouling
resistances (m^2K/W) carry units; NTU, eps, Cr, P, R, F are plain floats.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

from ..units import Q_, mag, strict

CONFIGS = ("counterflow", "parallel", "shell_tube", "crossflow_unmixed", "crossflow_unmixed_approx",
           "crossflow_cmax_mixed", "crossflow_cmin_mixed", "crossflow_both_mixed")


# ------------------------------------------------------------------------------------------------
# LMTD
# ------------------------------------------------------------------------------------------------

def _lm(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        raise ValueError(f"temperature cross (terminal differences {a:.4g}, {b:.4g}): LMTD undefined")
    return a if abs(a - b) < 1e-9 * max(a, b) else (a - b) / math.log(a / b)


@strict(T_hot_in="degC", T_hot_out="degC", T_cold_in="degC", T_cold_out="degC")
def lmtd(T_hot_in, T_hot_out, T_cold_in, T_cold_out, arrangement="counterflow") -> dict:
    """Log-mean temperature difference (Incropera 7e eq. 11.15 / 11.17).

    counterflow: dT1 = Th,i - Tc,o ; dT2 = Th,o - Tc,i.  parallel: dT1 = Th,i - Tc,i ; dT2 = Th,o - Tc,o.
    LMTD = (dT1 - dT2) / ln(dT1/dT2). Raises on a temperature cross.
    Returns {'dT1', 'dT2', 'LMTD'} as temperature differences.
    """
    thi, tho, tci, tco = (mag(x, "degC") for x in (T_hot_in, T_hot_out, T_cold_in, T_cold_out))
    if arrangement == "counterflow":
        d1, d2 = thi - tco, tho - tci
    elif arrangement == "parallel":
        d1, d2 = thi - tci, tho - tco
    else:
        raise ValueError("arrangement: 'counterflow' or 'parallel' (use f_correction for others)")
    return {"dT1": Q_(d1, "delta_degC"), "dT2": Q_(d2, "delta_degC"), "LMTD": Q_(_lm(d1, d2), "delta_degC")}


@strict(T_hot_in="degC", T_hot_out="degC", T_cold_in="degC", T_cold_out="degC")
def pr_parameters(T_hot_in, T_hot_out, T_cold_in, T_cold_out) -> dict:
    """Bowman P and R on the TUBE (cold) side convention: P = (tco - tci)/(Thi - tci),
    R = (Thi - Tho)/(tco - tci). Plain floats."""
    thi, tho, tci, tco = (mag(x, "degC") for x in (T_hot_in, T_hot_out, T_cold_in, T_cold_out))
    return {"P": (tco - tci) / (thi - tci), "R": (thi - tho) / (tco - tci)}


def f_bowman_1_2(P: float, R: float, shells: int = 1) -> float:
    """Bowman (1940) closed form F for N shell passes / 2N(or multiple) tube passes.

    For N shells the per-shell P is found first (Bowman; Kern eq. 7.43):
      X = (1 - R P)/(1 - P);  P1 = (X^(1/N) - 1)/(X^(1/N) - R)  (R != 1),  P1 = P/(N - (N-1)P) (R = 1).
    One shell, R != 1:
      F = sqrt(R^2+1)/(R-1) ln[(1-P)/(1-PR)] / ln{[2-P(R+1-sqrt(R^2+1))]/[2-P(R+1+sqrt(R^2+1))]}
    R = 1: F = [P sqrt2/(1-P)] / ln{[2-P(2-sqrt2)]/[2-P(2+sqrt2)]}.
    The result is multiplied back over N shells by F = NTU_cf(P,R) / (N * NTU_1shell(P1,R)), which
    is algebraically identical to Bowman's N-shell expression. Raises if P is beyond the limit.
    """
    P, R, N = float(P), float(R), int(shells)
    if N > 1:
        if abs(R - 1) < 1e-9:
            P1 = P / (N - (N - 1) * P)
        else:
            X = ((1 - R * P) / (1 - P)) ** (1 / N)
            P1 = (X - 1) / (X - R)
        f1 = f_bowman_1_2(P1, R, 1)
        # NTU (on the tube-side C) for counterflow over the whole and one shell
        ntu_cf = _ntu_cf_PR(P, R)
        ntu1 = _ntu_cf_PR(P1, R) / f1
        return ntu_cf / (N * ntu1)
    s = math.sqrt(R * R + 1)
    if abs(R - 1) < 1e-9:
        num = P * math.sqrt(2) / (1 - P)
        a, b = 2 - P * (2 - math.sqrt(2)), 2 - P * (2 + math.sqrt(2))
        if b <= 0:
            raise ValueError("P beyond the 1-2 exchanger limit (F undefined): add shells")
        return num / math.log(a / b)
    a, b = 2 - P * (R + 1 - s), 2 - P * (R + 1 + s)
    if b <= 0 or (1 - P * R) <= 0:
        raise ValueError("P beyond the 1-2 exchanger limit (F undefined): add shells")
    return (s / (R - 1)) * math.log((1 - P) / (1 - P * R)) / math.log(a / b)


def _ntu_cf_PR(P: float, R: float) -> float:
    """Counterflow NTU on the P-side capacity rate (P, R in Bowman convention)."""
    if abs(R - 1) < 1e-9:
        return P / (1 - P)
    return math.log((1 - R * P) / (1 - P)) / (1 - R)


# ------------------------------------------------------------------------------------------------
# effectiveness - NTU
# ------------------------------------------------------------------------------------------------

def effectiveness(NTU: float, Cr: float, config: str = "counterflow", shells: int = 1) -> float:
    """Heat-exchanger effectiveness eps = q / (Cmin (Th,i - Tc,i)).

    NTU = UA/Cmin, Cr = Cmin/Cmax (0..1). config one of CONFIGS (see module doc). For
    'shell_tube', `shells` = number of shell passes N (each with 2n tube passes, UA split equally);
    Incropera 7e eq. 11.30a / 11.31a. Cr = 0 gives 1 - exp(-NTU) for every configuration.
    'crossflow_cmax_mixed' = Cmax mixed / Cmin unmixed (eq. 11.33a);
    'crossflow_cmin_mixed' = Cmin mixed / Cmax unmixed (eq. 11.34a).
    """
    n, c = float(NTU), float(Cr)
    if n < 0 or not 0 <= c <= 1 + 1e-12:
        raise ValueError("need NTU >= 0 and 0 <= Cr <= 1")
    if n == 0:
        return 0.0
    if c < 1e-12:
        return 1 - math.exp(-n)
    if config == "counterflow":
        if abs(c - 1) < 1e-9:
            return n / (1 + n)
        e = math.exp(-n * (1 - c))
        return (1 - e) / (1 - c * e)
    if config == "parallel":
        return (1 - math.exp(-n * (1 + c))) / (1 + c)
    if config == "shell_tube":
        N = int(shells)
        n1 = n / N
        s = math.sqrt(1 + c * c)
        ex = math.exp(-n1 * s)
        e1 = 2 / (1 + c + s * (1 + ex) / (1 - ex))
        if N == 1:
            return e1
        if abs(c - 1) < 1e-9:
            return N * e1 / (1 + (N - 1) * e1)
        x = ((1 - e1 * c) / (1 - e1)) ** N
        return (x - 1) / (x - c)
    if config == "crossflow_unmixed":
        # exact series (Kays & London 1984; Baclic 1990)
        cn = c * n
        tot, term_a, term_b = 0.0, 0.0, 0.0
        sa, sb = 0.0, 0.0
        fa, fb = 1.0, 1.0  # n^m/m!, (c n)^m/m!
        for k in range(0, 400):
            if k > 0:
                fa *= n / k
                fb *= cn / k
            sa += fa
            sb += fb
            term_a = 1 - math.exp(-n) * sa
            term_b = 1 - math.exp(-cn) * sb
            add = term_a * term_b
            tot += add
            if add < 1e-16 * max(tot, 1e-300) and k > 3:
                break
        return tot / cn
    if config == "crossflow_unmixed_approx":
        return 1 - math.exp((1 / c) * n ** 0.22 * (math.exp(-c * n ** 0.78) - 1))
    if config == "crossflow_cmax_mixed":
        return (1 / c) * (1 - math.exp(-c * (1 - math.exp(-n))))
    if config == "crossflow_cmin_mixed":
        return 1 - math.exp(-(1 / c) * (1 - math.exp(-c * n)))
    if config == "crossflow_both_mixed":
        return 1 / (1 / (1 - math.exp(-n)) + c / (1 - math.exp(-c * n)) - 1 / n)
    raise ValueError(f"config must be one of {CONFIGS}")


def ntu_from_effectiveness(eps: float, Cr: float, config: str = "counterflow", shells: int = 1) -> float:
    """Inverse of `effectiveness`: closed forms for counterflow, parallel, 1-shell shell_tube,
    Cr = 0 and the two mixed/unmixed crossflows (Incropera 7e Table 11.4); numerical root
    otherwise. Raises if eps exceeds the configuration's maximum."""
    e, c = float(eps), float(Cr)
    if not 0 <= e < 1:
        raise ValueError("eps must be in [0, 1)")
    if e == 0:
        return 0.0
    if c < 1e-12:
        return -math.log(1 - e)
    try:
        if config == "counterflow":
            if abs(c - 1) < 1e-9:
                return e / (1 - e)
            return math.log((e - 1) / (e * c - 1)) / (c - 1)
        if config == "parallel":
            return -math.log(1 - e * (1 + c)) / (1 + c)
        if config == "shell_tube" and int(shells) == 1:
            s = math.sqrt(1 + c * c)
            E = (2 / e - (1 + c)) / s
            return -math.log((E - 1) / (E + 1)) / s
        if config == "crossflow_cmax_mixed":
            return -math.log(1 + math.log(1 - e * c) / c)
        if config == "crossflow_cmin_mixed":
            return -math.log(1 + c * math.log(1 - e)) / c
    except ValueError:
        raise ValueError(f"eps = {e} is not reachable for {config} at Cr = {c}") from None
    f = lambda x: effectiveness(x, c, config, shells) - e  # noqa: E731
    hi = 1.0
    while f(hi) < 0:
        hi *= 2
        if hi > 1e4:
            raise ValueError(f"eps = {e} is not reachable for {config} at Cr = {c}")
    return brentq(f, 1e-12, hi, xtol=1e-12)


@strict(T_hot_in="degC", T_hot_out="degC", T_cold_in="degC", T_cold_out="degC")
def f_correction(T_hot_in, T_hot_out, T_cold_in, T_cold_out, config="shell_tube", shells=1) -> dict:
    """LMTD correction factor F for a non-counterflow exchanger from its four terminal temperatures.

    q = U A F LMTD_cf. Computed exactly as F = NTU_cf / NTU_config at the same (eps, Cr), and for
    shell_tube also by Bowman's closed form (`F_bowman`, should agree to ~1e-9).
    Returns P, R (tube = cold side), eps, Cr, F, LMTD_cf, and the mean temperature difference F*LMTD.
    F < 0.75 is usually considered uneconomic (Kern; Incropera Ch. 11) -- flagged as `F_low`.
    """
    thi, tho, tci, tco = (mag(x, "degC") for x in (T_hot_in, T_hot_out, T_cold_in, T_cold_out))
    dth, dtc = thi - tho, tco - tci
    if dth <= 0 or dtc <= 0:
        raise ValueError("hot fluid must cool and cold fluid must warm")
    # capacity rates proportional to 1/dT
    Ch, Cc = 1 / dth, 1 / dtc
    Cmin, Cmax = min(Ch, Cc), max(Ch, Cc)
    Cr = Cmin / Cmax
    eps = (max(dth, dtc)) / (thi - tci)
    lm = _lm(thi - tco, tho - tci)
    ntu_cf = ntu_from_effectiveness(eps, Cr, "counterflow")
    ntu_x = ntu_from_effectiveness(eps, Cr, config, shells)
    F = ntu_cf / ntu_x
    out = {"P": dtc / (thi - tci), "R": dth / dtc, "eps": eps, "Cr": Cr, "F": F,
           "LMTD_cf": Q_(lm, "delta_degC"), "MTD": Q_(F * lm, "delta_degC"), "F_low": F < 0.75}
    if config == "shell_tube":
        out["F_bowman"] = f_bowman_1_2(out["P"], out["R"], shells)
    return out


# ------------------------------------------------------------------------------------------------
# rating / sizing
# ------------------------------------------------------------------------------------------------

@strict(m_dot="kg/s", cp="J/(kg*K)")
def capacity_rate(m_dot, cp) -> "Q_":
    """C = m_dot cp  [W/K]."""
    return (m_dot * cp).to("W/K")


@strict(UA="W/K", C_hot="W/K", C_cold="W/K", T_hot_in="degC", T_cold_in="degC")
def rate(UA, C_hot, C_cold, T_hot_in, T_cold_in, config="counterflow", shells=1) -> dict:
    """Rating: outlet temperatures and duty of an exchanger of known UA (eps-NTU method).

    NTU = UA/Cmin, eps = f(NTU, Cr, config), q = eps Cmin (Th,i - Tc,i),
    Th,o = Th,i - q/Ch, Tc,o = Tc,i + q/Cc  (Incropera 7e sec. 11.4).
    """
    ua, ch, cc = mag(UA, "W/K"), mag(C_hot, "W/K"), mag(C_cold, "W/K")
    thi, tci = mag(T_hot_in, "degC"), mag(T_cold_in, "degC")
    cmin, cmax = min(ch, cc), max(ch, cc)
    ntu, cr = ua / cmin, cmin / cmax
    eps = effectiveness(ntu, cr, config, shells)
    qq = eps * cmin * (thi - tci)
    return {"q": Q_(qq, "W").to("kW"), "eps": eps, "NTU": ntu, "Cr": cr,
            "T_hot_out": Q_(thi - qq / ch, "degC"), "T_cold_out": Q_(tci + qq / cc, "degC"),
            "q_max": Q_(cmin * (thi - tci), "W").to("kW")}


@strict(C_hot="W/K", C_cold="W/K", T_hot_in="degC", T_cold_in="degC", q="W", T_hot_out="degC",
        T_cold_out="degC")
def size_ua(C_hot, C_cold, T_hot_in, T_cold_in, q=None, T_hot_out=None, T_cold_out=None,
            config="counterflow", shells=1) -> dict:
    """Sizing: UA required for a duty. Give q, or one outlet temperature.

    Two independent routes are returned: eps-NTU (UA = NTU Cmin) and LMTD (UA = q / (F LMTD_cf));
    they agree to round-off when the problem is consistent.
    """
    ch, cc = mag(C_hot, "W/K"), mag(C_cold, "W/K")
    thi, tci = mag(T_hot_in, "degC"), mag(T_cold_in, "degC")
    if q is not None:
        qq = mag(q, "W")
    elif T_hot_out is not None:
        qq = ch * (thi - mag(T_hot_out, "degC"))
    elif T_cold_out is not None:
        qq = cc * (mag(T_cold_out, "degC") - tci)
    else:
        raise ValueError("give q, T_hot_out or T_cold_out")
    tho, tco = thi - qq / ch, tci + qq / cc
    cmin, cmax = min(ch, cc), max(ch, cc)
    eps, cr = qq / (cmin * (thi - tci)), cmin / cmax
    ntu = ntu_from_effectiveness(eps, cr, config, shells)
    ua_ntu = ntu * cmin
    if config == "parallel":
        lm, F = _lm(thi - tci, tho - tco), 1.0
    else:
        lm = _lm(thi - tco, tho - tci)
        F = 1.0 if config == "counterflow" else ntu_from_effectiveness(eps, cr, "counterflow") / ntu
    return {"q": Q_(qq, "W").to("kW"), "T_hot_out": Q_(tho, "degC"), "T_cold_out": Q_(tco, "degC"),
            "eps": eps, "Cr": cr, "NTU": ntu, "UA": Q_(ua_ntu, "W/K"), "F": F,
            "LMTD": Q_(lm, "delta_degC"), "UA_lmtd": Q_(qq / (F * lm), "W/K")}


# ------------------------------------------------------------------------------------------------
# overall coefficient
# ------------------------------------------------------------------------------------------------

@strict(h_i="W/(m**2*K)", h_o="W/(m**2*K)", D_i="m", D_o="m", k_wall="W/(m*K)", t_wall="m",
        R_f_i="m**2*K/W", R_f_o="m**2*K/W")
def overall_u(h_i, h_o, D_i=None, D_o=None, k_wall=None, t_wall=None, R_f_i=Q_(0, "m**2*K/W"),
              R_f_o=Q_(0, "m**2*K/W")) -> dict:
    """Overall heat-transfer coefficient with fouling (Incropera 7e eq. 11.5; ASHRAE Fund. ch. 4).

    Tube (give D_i, D_o; k_wall optional -- omitted = thin/ideal wall):
      1/(U_o A_o) = 1/(h_i A_i) + R_f_i/A_i + ln(D_o/D_i)/(2 pi k L) + R_f_o/A_o + 1/(h_o A_o)
      i.e. 1/U_o = (D_o/D_i)(1/h_i + R_f_i) + D_o ln(D_o/D_i)/(2k) + R_f_o + 1/h_o.
    Plane wall (no diameters): 1/U = 1/h_i + R_f_i + t_wall/k_wall + R_f_o + 1/h_o.
    Returns U_o (outer-area basis), U_i (inner-area basis; equal for a plane wall), the
    individual resistances on the outer-area basis, and the clean U (no fouling).
    """
    hi, ho = mag(h_i, "W/(m**2*K)"), mag(h_o, "W/(m**2*K)")
    rfi, rfo = mag(R_f_i, "m**2*K/W"), mag(R_f_o, "m**2*K/W")
    if D_i is not None and D_o is not None:
        di, do = mag(D_i, "m"), mag(D_o, "m")
        ratio = do / di
        rw = 0.0 if k_wall is None else do * math.log(ratio) / (2 * mag(k_wall, "W/(m*K)"))
        parts = {"inside_film": ratio / hi, "inside_fouling": ratio * rfi, "wall": rw,
                 "outside_fouling": rfo, "outside_film": 1 / ho}
    else:
        ratio = 1.0
        rw = 0.0 if (k_wall is None or t_wall is None) else mag(t_wall, "m") / mag(k_wall, "W/(m*K)")
        parts = {"inside_film": 1 / hi, "inside_fouling": rfi, "wall": rw,
                 "outside_fouling": rfo, "outside_film": 1 / ho}
    R = sum(parts.values())
    R_clean = R - parts["inside_fouling"] - parts["outside_fouling"]
    return {"U_o": Q_(1 / R, "W/(m**2*K)"), "U_i": Q_(ratio / R, "W/(m**2*K)"),
            "U_clean_o": Q_(1 / R_clean, "W/(m**2*K)"),
            "resistances_outer_basis": {k: Q_(v, "m**2*K/W") for k, v in parts.items()},
            "cleanliness_factor": R_clean / R}


@strict(U_clean="W/(m**2*K)", R_f_total="m**2*K/W")
def fouled_u(U_clean, R_f_total) -> dict:
    """U_fouled = 1/(1/U_clean + R_f); also the oversurface (A_fouled/A_clean - 1 = U_clean R_f)
    (TEMA RGP-T-2.4; Kern ch. 6)."""
    uc, rf = mag(U_clean, "W/(m**2*K)"), mag(R_f_total, "m**2*K/W")
    uf = 1 / (1 / uc + rf)
    return {"U_fouled": Q_(uf, "W/(m**2*K)"), "oversurface": uc * rf, "cleanliness_factor": uf / uc}


# ------------------------------------------------------------------------------------------------
# plate heat exchanger
# ------------------------------------------------------------------------------------------------

@strict(plate_width="m", plate_gap="m", plate_area="m**2", m_dot_hot="kg/s", m_dot_cold="kg/s")
def plate_hx_channels(n_plates: int, plate_width, plate_gap, plate_area, m_dot_hot=None,
                      m_dot_cold=None, passes: int = 1) -> dict:
    """Gasketed plate HX channel geometry (single-pass, 1-1 arrangement unless passes > 1).

    n_plates plates -> n_plates - 1 channels, split between the two fluids; thermal plates
    = n_plates - 2 (end plates do not transfer heat). Channel flow area = width * gap,
    hydraulic diameter Dh = 2 * gap (wide channel; enlargement factor ignored -- Shah & Sekulic 2003
    eq. 8.xx). Heat-transfer area = (n_plates - 2) * plate_area. Optionally the mass flux per
    channel G = m_dot / (channels_per_pass * width * gap).
    """
    n = int(n_plates)
    ch_total = n - 1
    ch_hot = math.ceil(ch_total / 2)
    ch_cold = ch_total - ch_hot
    w, b = mag(plate_width, "m"), mag(plate_gap, "m")
    out = {"channels_hot": ch_hot, "channels_cold": ch_cold, "thermal_plates": n - 2,
           "area": Q_((n - 2) * mag(plate_area, "m**2"), "m**2"),
           "channel_flow_area": Q_(w * b, "m**2"), "Dh": Q_(2 * b, "m")}
    if m_dot_hot is not None:
        out["G_hot"] = Q_(mag(m_dot_hot, "kg/s") / (ch_hot / passes * w * b), "kg/(m**2*s)")
    if m_dot_cold is not None:
        out["G_cold"] = Q_(mag(m_dot_cold, "kg/s") / (ch_cold / passes * w * b), "kg/(m**2*s)")
    return out


@strict(G="kg/(m**2*s)", Dh="m", mu="Pa*s", k="W/(m*K)")
def plate_channel_h(G, Dh, mu, k, Pr: float, chevron_angle_deg: float = 45.0) -> dict:
    """Single-phase chevron-plate channel coefficient, Martin (1996/1999) correlation
    Nu = 0.122 Pr^(1/3) [f Re^2 sin(2 phi)]^0.374 (VDI Heat Atlas; via ht.Nu_plate_Martin),
    valid ~200 < Re < 10000. Re = G Dh / mu."""
    import ht
    Re = mag(G, "kg/(m**2*s)") * mag(Dh, "m") / mag(mu, "Pa*s")
    Nu = ht.Nu_plate_Martin(Re, float(Pr), float(chevron_angle_deg))
    return {"Re": Re, "Nu": Nu, "h": Q_(Nu * mag(k, "W/(m*K)") / mag(Dh, "m"), "W/(m**2*K)"),
            "in_range": 200 <= Re <= 10000}
