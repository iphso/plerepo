"""Cooling-water chemistry: water-quality data (USGS Water Quality Portal CSV), calcium carbonate
scaling indices (Langelier, Ryznar, Practical/Puckorius) and allowable cycles of concentration.

pHs (Langelier saturation pH, the 'Carrier' four-factor form used by UFM/UFC 3-230-13 App. A,
ASHRAE Systems ch. 49 / Carrier Handbook of Air Conditioning System Design pt. 5):

    pHs = (9.3 + A + B) - (C + D)
    A = (log10 TDS[mg/L] - 1) / 10
    B = -13.12 log10(T[K]) + 34.55          (closed form)  or the factor-B temperature table
    C = log10(Ca hardness [mg/L as CaCO3]) - 0.4
    D = log10(M alkalinity [mg/L as CaCO3])

    LSI = pH - pHs          (> 0 scale forming)
    RSI = 2 pHs - pH        (< 6 scale forming)
    PSI = 2 pHs - pHeq      (Puckorius; pHeq from total alkalinity: pHeq = a log10(TA) + b, or
                             the pHeq-vs-alkalinity table)

The closed-form B and the table B differ by up to ~0.08 (e.g. 120 F: 1.645 vs 1.57) - use the one
the governing document prescribes. The pHeq slope is printed differently in different sources
(1.465 in Puckorius & Brooke and consistent with the pHeq table: 100 ppm -> 7.47; UFM 3-230-13
(2026) App. A-2.2b prints 1.485): the slope is therefore a REQUIRED argument.

Allowable cycles of concentration (UFM 3-230-13 sec. 5-3.2): the lowest of the limits of the
scale-forming salts the treatment does not address, e.g. silica C = 150 / SiO2_makeup (eq. 5-8),
and, with a scale-index qualified programme, the cycles at which the index reaches its limit
(:func:`max_cycles_for_index`).

Unit conversions to CaCO3 equivalents use equivalent weights (CaCO3 50.04, Ca 20.04,
Mg 12.15): Ca x 2.497, Mg x 4.118.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

from scipy.optimize import brentq

CA_TO_CACO3 = 100.0869 / 40.078  # 2.4973
MG_TO_CACO3 = 100.0869 / 24.305  # 4.1180

# UFM 3-230-13 (5 Feb 2026) App. A Table A-2 / UFC 3-230-13 App. A: factor B vs temperature (F).
# Same Puckorius table in Nalco / Betz handbooks.
B_TABLE_F = {
    32: 2.60, 34: 2.57, 36: 2.54, 38: 2.51, 40: 2.48, 42: 2.45, 44: 2.43, 46: 2.40, 48: 2.37,
    50: 2.34, 52: 2.31, 54: 2.28, 56: 2.25, 58: 2.22, 60: 2.20, 62: 2.17, 64: 2.14, 66: 2.11,
    68: 2.09, 70: 2.06, 72: 2.04, 74: 2.03, 76: 2.00, 78: 1.97, 80: 1.95, 82: 1.92, 84: 1.90,
    86: 1.88, 88: 1.86, 90: 1.84, 92: 1.82, 94: 1.80, 96: 1.78, 98: 1.76, 100: 1.74, 102: 1.72,
    104: 1.71, 106: 1.69, 108: 1.67, 110: 1.65, 112: 1.64, 114: 1.62, 116: 1.60, 118: 1.58,
    120: 1.57, 122: 1.55, 124: 1.53, 126: 1.51, 128: 1.50, 130: 1.48, 132: 1.46, 134: 1.44,
    136: 1.43, 138: 1.41, 140: 1.40, 142: 1.38, 144: 1.37, 146: 1.35, 148: 1.34, 150: 1.32,
    152: 1.31, 154: 1.29, 156: 1.28, 158: 1.27, 160: 1.26, 162: 1.24, 164: 1.23, 166: 1.22,
    168: 1.21, 170: 1.19, 172: 1.18, 174: 1.17, 176: 1.16}

# Same appendix, Table A-7: pHeq vs total alkalinity (ppm CaCO3), 10 ppm steps (Puckorius).
PHEQ_TABLE = [None, 6.00, 6.45, 6.70, 6.89, 7.03, 7.14, 7.24, 7.33, 7.40,
              7.47, 7.53, 7.59, 7.64, 7.68, 7.73, 7.77, 7.81, 7.84, 7.88,
              7.91, 7.94, 7.97, 8.00, 8.03, 8.05, 8.08, 8.10, 8.15, 8.15,
              8.17, 8.19, 8.21, 8.23, 8.25, 8.27, 8.29, 8.30, 8.32, 8.34,
              8.35, 8.37, 8.38, 8.40, 8.41, 8.43, 8.44, 8.46, 8.47, 8.48,
              8.49, 8.51, 8.52, 8.53, 8.54, 8.56, 8.57, 8.58, 8.59, 8.60,
              8.61, 8.62, 8.63, 8.64, 8.65, 8.66, 8.67, 8.67, 8.68, 8.70,
              8.71, 8.72, 8.73, 8.74, 8.74, 8.75, 8.76, 8.77, 8.78, 8.79,
              8.79, 8.80, 8.81, 8.82, 8.82, 8.83, 8.84, 8.85, 8.85, 8.86,
              8.87, 8.88, 8.88, 8.89, 8.90, 8.90, 8.91, 8.92, 8.92, 8.93]


# ================================================================================================
# Water Quality Portal results
# ================================================================================================

@dataclass
class WqpResult:
    date: str
    time: str
    characteristic: str
    fraction: str
    value: float | None
    raw_value: str
    unit: str
    pcode: str
    method: str
    detection: str
    activity: str
    status: str
    row: dict = field(repr=False, default_factory=dict)


def read_wqp_csv(path) -> list[WqpResult]:
    """Parse a Water Quality Portal 'results' CSV (narrow WQX format, one row per result).

    Values: non-numeric ResultMeasureValue (e.g. '<0.01', blank with 'Not Detected') -> None
    with the raw text kept. Units are kept verbatim ('mg/l', 'mg/l CaCO3', 'tons/ac ft', ...).
    """
    out = []
    with open(Path(path), newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            raw = (r.get("ResultMeasureValue") or "").strip()
            try:
                val = float(raw.replace(",", "")) if raw else None
            except ValueError:
                val = None
            out.append(WqpResult(
                date=(r.get("ActivityStartDate") or "").strip(),
                time=(r.get("ActivityStartTime/Time") or "").strip(),
                characteristic=(r.get("CharacteristicName") or "").strip(),
                fraction=(r.get("ResultSampleFractionText") or "").strip(),
                value=val, raw_value=raw,
                unit=(r.get("ResultMeasure/MeasureUnitCode") or "").strip(),
                pcode=(r.get("USGSPCode") or "").strip(),
                method=(r.get("ResultAnalyticalMethod/MethodName") or "").strip(),
                detection=(r.get("ResultDetectionConditionText") or "").strip(),
                activity=(r.get("ActivityIdentifier") or "").strip(),
                status=(r.get("ResultStatusIdentifier") or "").strip(),
                row=r))
    return out


def _is_conc_unit(unit: str) -> bool:
    u = unit.lower().replace(" ", "")
    return u.startswith("mg/l") or u.startswith("ug/l")


def _to_mg_l(r: WqpResult) -> float | None:
    if r.value is None:
        return None
    u = r.unit.lower().replace(" ", "")
    if u.startswith("ug/l"):
        return r.value / 1000.0
    if u.startswith("mg/l"):
        return r.value
    return None


# Preferred USGS parameter codes when a determinand is reported more than once on a date.
# TDS: 70300 = residue on evaporation at 180 C (measured) before 70301 (sum of constituents).
# Alkalinity: lab fixed-endpoint titration 29801 before field/IPT 39086 / 39036 / 00410.
# pH: field 00400 before lab 00403 (both returned in 'pH_all').
DEFAULT_PREFERENCE = {
    "Total dissolved solids": ["70300", "70301"],
    "Alkalinity": ["29801", "39086", "39036", "00410", "29802"],
    "pH": ["00400", "00403"],
    "Specific conductance": ["00095", "90095"],
}


def _pick(cands: list[WqpResult], name: str, preference: dict) -> WqpResult | None:
    if not cands:
        return None
    pref = preference.get(name, [])
    for pc in pref:
        for c in cands:
            if c.pcode == pc:
                return c
    return cands[0]


REQUIRED_FOR_COMPLETE = ("Calcium", "Alkalinity", "Total dissolved solids", "Sulfate", "Silica")


def analysis_dates(results: list[WqpResult], required=REQUIRED_FOR_COMPLETE,
                   fraction: str = "Dissolved") -> dict[str, bool]:
    """For each sampling date: True when every ``required`` determinand has a numeric result of
    the given fraction in a concentration unit (mg/L or ug/L; TDS loads in tons/... don't count)."""
    by_date: dict[str, set] = {}
    for r in results:
        by_date.setdefault(r.date, set())
        if r.value is not None and r.fraction.lower() == fraction.lower() and _is_conc_unit(r.unit):
            by_date[r.date].add(r.characteristic)
    return {d: all(req in s for req in required) for d, s in sorted(by_date.items())}


def analysis_of_record(results: list[WqpResult], required=REQUIRED_FOR_COMPLETE,
                       fraction: str = "Dissolved", preference: dict | None = None,
                       date: str | None = None, ca_to_caco3: float = CA_TO_CACO3) -> dict:
    """The most recent COMPLETE analysis (or the one on ``date``) as a dict of mg/L values.

    Dissolved results are used over recoverable/total; concentration units only; where a
    determinand is reported more than once the USGS parameter-code preference applies
    (TDS: measured residue on evaporation first). Calcium hardness as CaCO3 = Ca x ``ca_to_caco3``
    (default 100.09/40.08 = 2.4973; pass 2.497 if the governing memo fixes it) (never
    the 'Hardness, Ca, Mg' total hardness). Also returns which results were used.
    """
    pref = dict(DEFAULT_PREFERENCE)
    pref.update(preference or {})
    comp = analysis_dates(results, required, fraction)
    if date is None:
        good = [d for d, ok in comp.items() if ok]
        if not good:
            raise ValueError("no complete analysis in the result set")
        date = max(good)
    rows = [r for r in results if r.date == date]

    def get(name, frac=fraction, conc=True):
        c = [r for r in rows if r.characteristic == name and r.value is not None
             and (frac is None or r.fraction.lower() == frac.lower())
             and (not conc or _is_conc_unit(r.unit))]
        return _pick(c, name, pref)

    used = {}
    out: dict = {"date": date, "superseded_complete_dates": [d for d, ok in comp.items()
                                                             if ok and d < date]}
    for key, name in [("calcium", "Calcium"), ("magnesium", "Magnesium"), ("sodium", "Sodium"),
                      ("chloride", "Chloride"), ("sulfate", "Sulfate"), ("silica", "Silica"),
                      ("tds", "Total dissolved solids"), ("alkalinity_caco3", "Alkalinity"),
                      ("bicarbonate", "Bicarbonate")]:
        r = get(name)
        if r is not None:
            out[key] = _to_mg_l(r)
            used[key] = r
    ortho = get("Orthophosphate")
    if ortho is not None:
        out["orthophosphate"] = _to_mg_l(ortho)
        out["orthophosphate_unit"] = ortho.unit
        used["orthophosphate"] = ortho
    ph = [r for r in rows if r.characteristic == "pH" and r.value is not None]
    if ph:
        out["pH"] = _pick(ph, "pH", pref).value
        out["pH_all"] = {r.pcode: r.value for r in ph}
    t = [r for r in rows if r.characteristic == "Temperature, water" and r.value is not None]
    if t:
        out["temperature_C"] = t[0].value
    sc = [r for r in rows if r.characteristic == "Specific conductance" and r.value is not None]
    if sc:
        out["conductance_uS_cm"] = _pick(sc, "Specific conductance", pref).value
    if "calcium" in out:
        out["calcium_hardness_caco3"] = out["calcium"] * ca_to_caco3
    if "magnesium" in out and "calcium" in out:
        out["total_hardness_caco3_calc"] = out["calcium"] * CA_TO_CACO3 + out["magnesium"] * MG_TO_CACO3
    out["used"] = {k: (v.characteristic, v.fraction, v.value, v.unit, v.pcode, v.method)
                   for k, v in used.items()}
    return out


# ================================================================================================
# Scaling indices
# ================================================================================================

def factor_a(tds_mg_l: float) -> float:
    if tds_mg_l <= 0:
        raise ValueError("TDS must be positive")
    return (math.log10(tds_mg_l) - 1.0) / 10.0


def factor_b_closed_form(t_c: float) -> float:
    """B = -13.12 log10(T + 273.15) + 34.55 (T in C)."""
    return -13.12 * math.log10(t_c + 273.15) + 34.55


def factor_b_table(t_f: float, table: dict | None = None) -> float:
    """Factor B by linear interpolation in the temperature table (deg F keys). Raises outside."""
    tab = table or B_TABLE_F
    xs = sorted(tab)
    if not xs[0] <= t_f <= xs[-1]:
        raise ValueError(f"temperature {t_f} F outside factor-B table {xs[0]}..{xs[-1]} F")
    for i in range(1, len(xs)):
        if t_f <= xs[i]:
            x0, x1 = xs[i - 1], xs[i]
            return tab[x0] + (tab[x1] - tab[x0]) * (t_f - x0) / (x1 - x0)
    return tab[xs[-1]]


def factor_c(ca_hardness_caco3: float) -> float:
    return math.log10(ca_hardness_caco3) - 0.4


def factor_d(alkalinity_caco3: float) -> float:
    return math.log10(alkalinity_caco3)


def ph_saturation(*, tds: float, t_f: float, ca_hardness_caco3: float, alkalinity_caco3: float,
                  b_method: str = "table", b_table: dict | None = None) -> dict:
    """pHs = 9.3 + A + B - (C + D). ``b_method`` 'table' (linear interpolation, deg F) or
    'closed_form'. Concentrations mg/L (ppm); hardness and alkalinity as CaCO3."""
    A = factor_a(tds)
    if b_method == "table":
        B = factor_b_table(t_f, b_table)
    elif b_method == "closed_form":
        B = factor_b_closed_form((t_f - 32.0) / 1.8)
    else:
        raise ValueError("b_method must be 'table' or 'closed_form'")
    C = factor_c(ca_hardness_caco3)
    D = factor_d(alkalinity_caco3)
    return {"pHs": 9.3 + A + B - (C + D), "A": A, "B": B, "C": C, "D": D}


def ph_eq(alkalinity_caco3: float, slope: float, intercept: float = 4.54) -> float:
    """Puckorius equilibrium pH, pHeq = slope * log10(TA) + intercept. ``slope`` is required:
    1.465 (Puckorius & Brooke, consistent with the pHeq table) - check the governing document."""
    return slope * math.log10(alkalinity_caco3) + intercept


def ph_eq_table(alkalinity_caco3: float) -> float:
    """pHeq by linear interpolation in the Puckorius table (10..990 ppm as CaCO3)."""
    a = alkalinity_caco3
    if not 10 <= a <= 990:
        raise ValueError("table covers 10..990 ppm alkalinity")
    i = int(a // 10)
    if i >= 99:
        return PHEQ_TABLE[99]
    lo, hi = PHEQ_TABLE[i], PHEQ_TABLE[i + 1]
    return lo + (hi - lo) * (a - 10 * i) / 10.0


def scaling_indices(*, tds: float, t_f: float, ca_hardness_caco3: float, alkalinity_caco3: float,
                    ph: float | None = None, pheq_slope: float | None = None,
                    pheq_intercept: float = 4.54, pheq_method: str = "closed_form",
                    b_method: str = "table", b_table: dict | None = None) -> dict:
    """LSI and RSI (need measured ``ph``) and PSI (needs pHeq: closed form with ``pheq_slope``, or
    ``pheq_method='table'``) at the water temperature ``t_f`` (use the hottest waterside
    temperature, e.g. condenser leaving water, for scale on heat transfer surfaces)."""
    s = ph_saturation(tds=tds, t_f=t_f, ca_hardness_caco3=ca_hardness_caco3,
                      alkalinity_caco3=alkalinity_caco3, b_method=b_method, b_table=b_table)
    out = dict(s)
    if ph is not None:
        out["LSI"] = ph - s["pHs"]
        out["RSI"] = 2 * s["pHs"] - ph
    if pheq_method == "table":
        peq = ph_eq_table(alkalinity_caco3)
    elif pheq_slope is not None:
        peq = ph_eq(alkalinity_caco3, pheq_slope, pheq_intercept)
    else:
        peq = None
    if peq is not None:
        out["pHeq"] = peq
        out["PSI"] = 2 * s["pHs"] - peq
    return out


def circulating(makeup: dict, cycles: float, *, alkalinity_controlled: float | None = None) -> dict:
    """Circulating concentrations at ``cycles``: TDS, Ca hardness, silica, chloride, sulfate scale
    with cycles; alkalinity scales too unless held by acid feed at ``alkalinity_controlled``."""
    c = float(cycles)
    out = {}
    for k in ("tds", "calcium_hardness_caco3", "silica", "chloride", "sulfate", "calcium",
              "magnesium"):
        if k in makeup and makeup[k] is not None:
            out[k] = makeup[k] * c
    if alkalinity_controlled is not None:
        out["alkalinity_caco3"] = float(alkalinity_controlled)
    elif "alkalinity_caco3" in makeup:
        out["alkalinity_caco3"] = makeup["alkalinity_caco3"] * c
    return out


def max_cycles_for_index(makeup: dict, *, index: str, limit: float, t_f: float,
                         alkalinity_controlled: float | None = None, ph: float | None = None,
                         pheq_slope: float | None = None, pheq_intercept: float = 4.54,
                         pheq_method: str = "closed_form", b_method: str = "table",
                         c_max: float = 50.0) -> dict:
    """Largest cycles of concentration at which the index still meets its limit.

    index 'PSI' or 'RSI': must stay >= limit (they fall as water concentrates).
    index 'LSI': must stay <= limit. Solved by Brent's method on cycles in [1, c_max].
    """
    def idx(c):
        w = circulating(makeup, c, alkalinity_controlled=alkalinity_controlled)
        r = scaling_indices(tds=w["tds"], t_f=t_f, ca_hardness_caco3=w["calcium_hardness_caco3"],
                            alkalinity_caco3=w["alkalinity_caco3"], ph=ph, pheq_slope=pheq_slope,
                            pheq_intercept=pheq_intercept, pheq_method=pheq_method,
                            b_method=b_method)
        return r[index]

    sign = -1.0 if index.upper() == "LSI" else 1.0
    g = lambda c: sign * (idx(c) - limit)  # noqa: E731  >= 0 is acceptable
    if g(1.0) < 0:
        return {"cycles": None, "index_at_1": idx(1.0), "note": "limit not met even at 1 cycle"}
    if g(c_max) >= 0:
        return {"cycles": c_max, "note": "limit not reached within c_max"}
    c = brentq(g, 1.0, c_max, xtol=1e-10)
    return {"cycles": c, "index_at_limit": idx(c)}


def max_cycles_silica(silica_makeup: float, limit: float = 150.0) -> float:
    """UFM 3-230-13 eq. 5-8: C = limit / SiO2_makeup (limit 150 ppm SiO2 'safe, conservative')."""
    return limit / silica_makeup


def max_cycles_rough_caco3(alkalinity_caco3: float, ca_hardness_caco3: float, k: float) -> float:
    """UFM 3-230-13 eq. 5-5 form: C = sqrt(k / (TA x Ca)) - take k from the governing document."""
    return math.sqrt(k / (alkalinity_caco3 * ca_hardness_caco3))


def max_cycles_rough_caso4(ca_hardness_caco3: float, sulfate: float, k: float) -> float:
    """UFM 3-230-13 eq. 5-7 form: C = sqrt(k / (Ca x SO4)) - take k from the governing document."""
    return math.sqrt(k / (ca_hardness_caco3 * sulfate))


def max_cycles_constituent(makeup_conc: float, circulating_limit: float) -> float:
    """Generic: cycles at which a non-precipitating constituent (chloride, TDS, ...) reaches its
    circulating limit = limit / makeup. < 1 means the makeup already exceeds the limit."""
    return circulating_limit / makeup_conc


def floor_to(x: float, step: float = 0.01) -> float:
    """Round DOWN to a reporting step (a limit written to 2 decimals must not exceed the limit)."""
    return math.floor(x / step + 1e-9) * step
