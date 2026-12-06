"""Power factor correction, capacitor/harmonic resonance and IEEE 519-2014 harmonic limits.

References:
- PF correction: Qc = P (tan phi1 - tan phi2) (IEEE 1036 / IEEE 141 ch. 8); capacitor output
  varies with V^2: Q = Q_rated (V/V_rated)^2 (IEEE 18).
- Parallel resonance of shunt capacitors with the source: h_r = sqrt(S_sc / Q_c) (IEEE 1531,
  IEEE 519 / IEEE 141 8.4.3); behind a transformer only: h_r = sqrt(S_tx / (Q_c Z_tx_pu)).
- Detuned (series-reactor) banks: tuning order h_t = 1/sqrt(p), p = X_L/X_C; capacitor voltage
  rise V_c = V / (1 - p) (IEEE 1531).
- IEEE 519-2014 Table 1 (voltage distortion) and Table 2 (current distortion, 120 V-69 kV) are
  the cited defaults below - pass the task's tables to override.  Even harmonics are limited to
  25 % of the odd limits (Table 2 note).  TDD is referred to the maximum demand load current IL
  (12-month average of monthly peak demand), not the fundamental of the measurement.

Units: powers (kW, kVA), voltages, currents carry units.  The shared registry has no 'var'
unit: reactive power is expressed in kVA (read "kvar") and inputs take any VA-dimension unit.
pf, harmonic orders and percentages are plain numbers.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, require, strict

# IEEE 519-2014 Table 1: bus voltage at PCC (upper bound, V) -> (individual %, THD %)
IEEE519_VOLTAGE_LIMITS = [(1000.0, 5.0, 8.0), (69e3, 3.0, 5.0), (161e3, 1.5, 2.5),
                          (math.inf, 1.0, 1.5)]
# IEEE 519-2014 Table 2 (120 V - 69 kV): ISC/IL upper bound -> limits (% of IL) for
# 3<=h<11, 11<=h<17, 17<=h<23, 23<=h<35, 35<=h<=50, TDD
IEEE519_CURRENT_LIMITS = [(20.0, (4.0, 2.0, 1.5, 0.6, 0.3), 5.0),
                          (50.0, (7.0, 3.5, 2.5, 1.0, 0.5), 8.0),
                          (100.0, (10.0, 4.5, 4.0, 1.5, 0.7), 12.0),
                          (1000.0, (12.0, 5.5, 5.0, 2.0, 1.0), 15.0),
                          (math.inf, (15.0, 7.0, 6.0, 2.5, 1.4), 20.0)]
_BANDS = [(3, 11), (11, 17), (17, 23), (23, 35), (35, 51)]


@strict(P="W")
def pf_correction_kvar(P, pf_existing: float, pf_target: float) -> dict:
    """Capacitor kvar to raise the displacement power factor from pf1 to pf2 at real power P:

        Qc = P (tan(acos pf1) - tan(acos pf2))

    Also the apparent power and line current reduction (same V): S2/S1 = pf1/pf2, I2/I1 likewise,
    and the I^2R loss ratio (pf1/pf2)^2.  E.g. 100 kW, 0.70 -> 0.95: 69.1 kvar."""
    p = mag(P, "kW")
    p1, p2 = float(pf_existing), float(pf_target)
    if not (0 < p1 <= 1 and 0 < p2 <= 1):
        raise ValueError("power factors must be in (0, 1]")
    t1, t2 = math.tan(math.acos(p1)), math.tan(math.acos(p2))
    qc = p * (t1 - t2)
    s1, s2 = p / p1, p / p2
    return {"Qc": Q_(qc, "kVA"), "Q_before": Q_(p * t1, "kVA"), "Q_after": Q_(p * t2, "kVA"),
            "S_before": Q_(s1, "kVA"), "S_after": Q_(s2, "kVA"),
            "kVA_released": Q_(s1 - s2, "kVA"), "current_ratio": p1 / p2,
            "loss_ratio": (p1 / p2) ** 2}


@strict(S="VA", Qc="VA")
def pf_after_capacitor(S, pf: float, Qc) -> dict:
    """Power factor after adding Qc of capacitors to a load S at pf (lagging)."""
    s = mag(S, "kVA")
    p, q = s * float(pf), s * math.sin(math.acos(float(pf)))
    q2 = q - mag(Qc, "kVA")
    s2 = math.hypot(p, q2)
    return {"pf": p / s2, "leading": q2 < 0, "S": Q_(s2, "kVA"), "Q": Q_(q2, "kVA")}


@strict(Q_rated="VA", V="V", V_rated="V")
def capacitor_output(Q_rated, V, V_rated) -> "Q_":
    """Capacitor reactive output at an applied voltage: Q = Q_rated (V/V_rated)^2."""
    return (Q_rated * (mag(V, "V") / mag(V_rated, "V")) ** 2).to("kVA")


@strict(S_sc="VA", Qc="VA", S_tx="VA")
def resonant_harmonic(Qc, S_sc=None, S_tx=None, Z_tx_pu: float | None = None,
                      characteristic: tuple = (5, 7, 11, 13), margin: float = 0.1) -> dict:
    """Parallel resonant harmonic order of a shunt capacitor bank:

        h_r = sqrt(S_sc / Qc)                           (S_sc = short-circuit MVA at the bus)
        h_r = sqrt(S_tx / (Qc Z_tx_pu))                 (transformer-limited; source neglected)

    If both S_sc and the transformer are given, S_sc is taken as the bus value.  Flags a
    characteristic harmonic within +/- ``margin`` (fraction) of h_r."""
    qc = mag(Qc, "kVA")
    if S_sc is not None:
        ssc = mag(S_sc, "kVA")
        basis = "S_sc"
    elif S_tx is not None and Z_tx_pu is not None:
        ssc = mag(S_tx, "kVA") / float(Z_tx_pu)
        basis = "transformer"
    else:
        raise ValueError("give S_sc, or S_tx and Z_tx_pu")
    h = math.sqrt(ssc / qc)
    near = [k for k in characteristic if abs(k - h) <= margin * k]
    return {"h_r": h, "f_r_60Hz": Q_(60 * h, "Hz"), "S_sc_used": Q_(ssc, "kVA"), "basis": basis,
            "near_characteristic": near, "resonance_risk": bool(near)}


@strict(V="V")
def detuned_filter(p: float, V=None) -> dict:
    """Detuned capacitor bank with series reactor of p = X_L / X_C (e.g. 0.07 = 7 %):
    tuning order h_t = 1/sqrt(p) (7 % -> 3.78, 189 Hz at 50 Hz); capacitor terminal voltage
    V_c = V / (1 - p) - rate the capacitor for it."""
    pp = float(p)
    out = {"h_tuned": 1 / math.sqrt(pp), "voltage_rise_factor": 1 / (1 - pp)}
    if V is not None:
        out["V_capacitor"] = (V / (1 - pp)).to("V")
    return out


def _distortion(harmonics: dict, base: float) -> float:
    return 100.0 * math.sqrt(sum(float(v) ** 2 for h, v in harmonics.items() if int(h) > 1)) / base


@strict(V_pcc="V")
def ieee519_voltage_check(V_pcc, harmonics_pct: dict, table: list | None = None) -> dict:
    """Voltage distortion at the PCC against IEEE 519-2014 Table 1 (individual and THD %).
    harmonics_pct: {h: Vh as % of fundamental}.  THD = sqrt(sum Vh^2) (h >= 2)."""
    v = mag(V_pcc, "V")
    tab = table or IEEE519_VOLTAGE_LIMITS
    ind, thd_lim = next((i, t) for vmax, i, t in tab if v <= vmax)
    thd = _distortion(harmonics_pct, 100.0)
    worst = max((float(x) for h, x in harmonics_pct.items() if int(h) > 1), default=0.0)
    viol = [int(h) for h, x in harmonics_pct.items() if int(h) > 1 and float(x) > ind + 1e-12]
    return {"THD_pct": thd, "THD_limit_pct": thd_lim, "individual_limit_pct": ind,
            "max_individual_pct": worst, "violations": viol,
            "ok": thd <= thd_lim + 1e-12 and not viol}


@strict(I_sc="A", I_L="A")
def ieee519_current_check(I_sc, I_L, harmonics, table: list | None = None,
                          even_fraction: float = 0.25) -> dict:
    """Current distortion against IEEE 519-2014 Table 2 (120 V - 69 kV).

    harmonics: {h: Ih} with Ih in amperes (Quantity) or as % of IL (plain numbers).
    TDD = sqrt(sum Ih^2) / IL x 100 (h = 2..50).  Limit row by ISC/IL; even harmonics limited
    to ``even_fraction`` (25 %) of the odd band limit.  Pass ``table`` = [(ratio_upper,
    (5 band limits), TDD limit), ...] for other voltage classes (Tables 3, 4)."""
    isc, il = mag(I_sc, "A"), mag(I_L, "A")
    ratio = isc / il
    tab = table or IEEE519_CURRENT_LIMITS
    bands, tdd_lim = next((b, t) for r, b, t in tab if ratio < r)
    pct = {}
    for h, x in harmonics.items():
        pct[int(h)] = (100.0 * mag(require(x, "A", f"harmonics[{h}]"), "A") / il
                       if not isinstance(x, (int, float)) else float(x))
    rows, viol = [], []
    for h, x in sorted(pct.items()):
        if h < 2:
            continue
        lim = next((bands[i] for i, (lo, hi) in enumerate(_BANDS) if lo <= h < hi), 0.0)
        if h < 3:
            lim = bands[0]
        if h % 2 == 0:
            lim *= float(even_fraction)
        ok = x <= lim + 1e-12
        rows.append({"h": h, "pct_of_IL": x, "limit_pct": lim, "ok": ok})
        if not ok:
            viol.append(h)
    tdd = math.sqrt(sum(x * x for h, x in pct.items() if 2 <= h <= 50))
    return {"ISC_over_IL": ratio, "TDD_pct": tdd, "TDD_limit_pct": tdd_lim, "harmonics": rows,
            "violations": viol, "ok": tdd <= tdd_lim + 1e-12 and not viol}


def thd(harmonics: dict, fundamental: float | None = None) -> float:
    """THD (%) of a spectrum {h: magnitude} (plain numbers in one unit, or % of fundamental):
    THD = sqrt(sum_{h>=2} X_h^2) / X_1 x 100, X_1 = harmonics[1] unless ``fundamental`` given."""
    vals = {int(h): float(v) for h, v in harmonics.items()}
    base = float(fundamental) if fundamental is not None else vals.get(1)
    if not base:
        raise ValueError("fundamental magnitude needed")
    return _distortion(vals, base)
