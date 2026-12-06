"""Standard fire-resistance test curves and acceptance criteria; crossing times from traces.

Sources:
- ASTM E119 (also UL 263, NFPA 251), Sec. 5 "Time-Temperature Curve" control points 1000 degF at
  5 min, 1300 at 10, 1550 at 30, 1700 at 1 h, 1850 at 2 h, 2000 at 4 h, 2300 at 8 h or later; full
  curve in Appendix X1 Table X1.1 (reproduced below, degF). The tabulated "area above 68 degF"
  column of Table X1.1 is the piecewise-linear integral of these points (e.g. 2330 degF min at
  5 min, 7740 at 10 min), so linear interpolation between table rows is the standard's own basis.
- Analytic approximation of the E119 curve, T.T. Lie (ed.), Structural Fire Protection, ASCE
  Manual 78 (1992): T = 750 (1 - exp(-3.79553 sqrt(t_h))) + 170.41 sqrt(t_h) + T0  (degC).
- ISO 834-1 / EN 1363-1 / EN 1991-1-2 3.2.1: T = 20 + 345 log10(8 t + 1) (t min, degC).
- EN 1991-1-2 3.2.3 hydrocarbon curve T = 1080 (1 - 0.325 e^(-0.167 t) - 0.675 e^(-2.5 t)) + 20 and
  3.2.2 external fire curve T = 660 (1 - 0.687 e^(-0.32 t) - 0.313 e^(-3.8 t)) + 20.
- E119 conditions of acceptance (walls/floors): unexposed-surface AVERAGE rise of 250 degF (139 K)
  above initial; any SINGLE point rise 30 % in excess of that limit (325 degF, 181 K) ends the
  test (E119 Sec. 7.4 / heat-transmission criteria). Steel: protected columns and protected
  beams avg 1000 degF / any point 1200 degF; unrestrained steel beams (restrained-assembly
  classification) avg 1100 / point 1300 degF; reinforcing steel avg 1100 degF; prestressing steel
  avg 800 degF. These are DEFAULTS; every limit is an input.
  Verified (Dec 2026) against the E119-00 text (copy on slideshare "walls-astm-e119-2000"):
  alternative test of protection for steel columns, average at any of four levels 1000 degF
  (538 C), any point 1200 degF (649 C); alternative (unloaded) test for solid steel beams and
  girders - the ``protected_beam`` entry - the same 1000/1200 degF; floor/roof assemblies:
  steel beams average 1100 degF (593 C) / any location 1300 degF (704 C), reinforcing steel
  1100 degF, cold-drawn prestressing steel 800 degF (427 C); unexposed rise 250 degF (139 K),
  single point 325 degF (181 K).  Beam 1100/1300 also in R. Way, STRUCTURE (Sept 2026).
"""

from __future__ import annotations

import math

import numpy as np

from ..numerics._series import delta_K, series
from ..units import Q_, mag, q, strict

# ASTM E119 Table X1.1 (minutes, degF)
E119_TABLE_F = [
    (0, 68), (5, 1000), (10, 1300), (15, 1399), (20, 1462), (25, 1510), (30, 1550), (35, 1584),
    (40, 1613), (45, 1638), (50, 1661), (55, 1682), (60, 1700), (65, 1718), (70, 1735),
    (75, 1750), (80, 1765), (85, 1779), (90, 1792), (95, 1804), (100, 1815), (105, 1826),
    (110, 1835), (115, 1843), (120, 1850), (130, 1862), (140, 1875), (150, 1888), (160, 1900),
    (170, 1912), (180, 1925), (190, 1938), (200, 1950), (210, 1962), (220, 1975), (230, 1988),
    (240, 2000), (250, 2012), (260, 2025), (270, 2038), (280, 2050), (290, 2062), (300, 2075),
    (310, 2088), (320, 2100), (330, 2112), (340, 2125), (350, 2138), (360, 2150), (370, 2162),
    (380, 2175), (390, 2188), (400, 2200), (410, 2212), (420, 2225), (430, 2238), (440, 2250),
    (450, 2262), (460, 2275), (470, 2288), (480, 2300),
]
_E119_T = np.array([r[0] for r in E119_TABLE_F], float)
_E119_F = np.array([r[1] for r in E119_TABLE_F], float)

E119_STEEL_LIMITS = {  # member: (average limit degF, single-point limit degF or None)
    "column": (1000, 1200),
    "protected_beam": (1000, 1200),
    "unrestrained_beam": (1100, 1300),
    "reinforcing_steel": (1100, None),
    "prestressing_steel": (800, None),
}


@strict(t="s")
def astm_e119(t, method="table"):
    """ASTM E119 / UL 263 standard furnace temperature at time t.

    method "table": linear interpolation in E119 Table X1.1 (the standard's basis); held at
    2300 degF beyond 8 h. method "lie": Lie (1992) closed form with T0 = 20 degC (within 7 K of
    the table from 30 min to 2 h; -24 K at 10 min, +17 K at 4 h). 1 h -> 1700 degF (926.7 degC).
    """
    tm = mag(t, "min")
    if tm < 0:
        raise ValueError("t must be >= 0")
    if method == "table":
        return Q_(float(np.interp(tm, _E119_T, _E119_F)), "degF").to("degC")
    if method == "lie":
        th = math.sqrt(tm / 60)
        return Q_(750 * (1 - math.exp(-3.79553 * th)) + 170.41 * th + 20, "degC")
    raise ValueError("method must be 'table' or 'lie'")


@strict(t="s")
def ul263(t):
    """UL 263 standard time-temperature curve (identical to ASTM E119; table interpolation)."""
    return astm_e119(t)


@strict(t="s")
def e119_area_above_68F(t):
    """Area under the E119 curve above 68 degF from 0 to t (degF min), the furnace-severity measure
    of E119 Sec. 5.2 (Table X1.1 column). 1 h -> 82 330 degF min."""
    tm = mag(t, "min")
    tt = np.append(_E119_T[_E119_T < tm], tm) if tm <= _E119_T[-1] else np.append(_E119_T, tm)
    yy = np.interp(tt, _E119_T, _E119_F) - 68.0
    return Q_(float(np.trapezoid(yy, tt)), "delta_degF*min")


@strict(t="s", T_furnace="K")
def e119_furnace_severity(t, T_furnace):
    """Compare a measured furnace curve with E119 by area above 68 degF (trapezoidal).

    E119 Sec. 5.2 tolerance on the area: 10 % for tests of 1 h or less, 7.5 % for > 1 h to 2 h,
    5 % beyond 2 h. Returns both areas, the % deviation and whether it is within tolerance.
    """
    tt = series(t, "min", "t")
    TF = series(T_furnace, "degF", "T_furnace")
    area = float(np.trapezoid(TF - 68.0, tt))
    ref = mag(e119_area_above_68F(Q_(tt[-1], "min")), "delta_degF*min")
    dev = 100 * (area - ref) / ref
    tol = 10.0 if tt[-1] <= 60 else 7.5 if tt[-1] <= 120 else 5.0
    return {"area": Q_(area, "delta_degF*min"), "area_standard": Q_(ref, "delta_degF*min"),
            "deviation_pct": dev, "tolerance_pct": tol, "within_tolerance": abs(dev) <= tol}


@strict(t="s")
def iso834(t):
    """ISO 834 standard fire: T = 20 + 345 log10(8 t + 1), t in minutes -> degC."""
    return Q_(20 + 345 * math.log10(8 * mag(t, "min") + 1), "degC")


@strict(t="s")
def en1991_hydrocarbon(t):
    """EN 1991-1-2 hydrocarbon curve T = 1080 (1 - 0.325 e^(-0.167 t) - 0.675 e^(-2.5 t)) + 20."""
    tm = mag(t, "min")
    return Q_(1080 * (1 - 0.325 * math.exp(-0.167 * tm) - 0.675 * math.exp(-2.5 * tm)) + 20, "degC")


@strict(t="s")
def en1991_external(t):
    """EN 1991-1-2 external fire curve T = 660 (1 - 0.687 e^(-0.32 t) - 0.313 e^(-3.8 t)) + 20."""
    tm = mag(t, "min")
    return Q_(660 * (1 - 0.687 * math.exp(-0.32 * tm) - 0.313 * math.exp(-3.8 * tm)) + 20, "degC")


# ---------------------------------------------------------------- crossings
def _crossing(tt, yy, thr, direction="up"):
    """First time the piecewise-linear trace crosses thr (linear interpolation between samples).
    Returns (time, index_of_first_sample_at_or_past) or (None, None)."""
    s = 1.0 if direction == "up" else -1.0
    y = s * (yy - thr)
    if y[0] >= 0:
        return float(tt[0]), 0
    idx = np.nonzero(y >= 0)[0]
    if idx.size == 0:
        return None, None
    i = int(idx[0])
    t0, t1, y0, y1 = tt[i - 1], tt[i], yy[i - 1], yy[i]
    return float(t0 + (thr - y0) * (t1 - t0) / (y1 - y0)), i


@strict(t="s")
def threshold_crossing_time(t, y, threshold, direction="up"):
    """First time a sampled trace reaches ``threshold``, by linear interpolation between the
    bracketing samples (not the first sample past it).

    t: time quantity array; y and threshold: quantity array / quantity of the same dimension, or
    both plain floats. direction "up" (rising through) or "down". Returns the crossing time
    (None if never), the first sample at/after the crossing and its time.
    """
    tt = series(t, "s", "t")
    if hasattr(y, "units") or (isinstance(y, (list, tuple)) and y and hasattr(y[0], "units")):
        u = str(q(threshold).units)
        yy = series(y, u, "y")
        thr = float(q(threshold).magnitude)
    else:
        yy, thr = np.asarray(y, float), float(threshold)
    tc, i = _crossing(tt, yy, thr, direction)
    if tc is None:
        return {"t_cross": None, "crossed": False}
    return {"t_cross": Q_(tc, "s").to("min"), "crossed": True, "sample_index": i,
            "sample_time": Q_(float(tt[i]), "s").to("min")}


def _at(tt, yy, tc):
    return float(np.interp(tc, tt, yy))


@strict(t="s", T_initial="K", avg_rise="K", single_rise="K")
def e119_unexposed_criteria(t, T_points=None, T_avg=None, T_max=None, T_initial=None,
                            avg_rise=Q_(250, "delta_degF"), single_rise=None):
    """E119 heat-transmission (unexposed-surface) criteria from thermocouple traces.

    Give either T_points (n_times x n_TC temperature array, e.g. the nine unexposed TCs) or the
    AVERAGE trace T_avg and/or the MAXIMUM trace T_max. Limits:
      average: rise of avg_rise (default 250 degF = 139 K) above the initial average;
      single point: rise of single_rise (default 1.3 x avg_rise = 325 degF = 181 K) above that
      point's initial temperature (or T_initial / the first T_max sample if only T_max given).
    Crossing times are linearly interpolated between samples. Returns each crossing (min), the
    governing criterion and time (the earlier), the separation between the two criteria and,
    at the governing time, how far the hottest point sits above the mean.
    """
    tt = series(t, "s", "t")
    a_rise = delta_K(avg_rise, "avg_rise")
    s_rise = 1.3 * a_rise if single_rise is None else delta_K(single_rise, "single_rise")
    T0 = None if T_initial is None else mag(T_initial, "K")
    out = {"avg_limit_rise": Q_(a_rise, "K"), "single_limit_rise": Q_(s_rise, "K")}
    if T_points is not None:
        P = series(T_points, "K", "T_points")
        if P.ndim != 2 or P.shape[0] != tt.size:
            raise ValueError("T_points must be n_times x n_TC")
        avg = P.mean(axis=1)
        mx = P.max(axis=1)
        rise_pts = P - P[0] if T0 is None else P - T0
        per = []
        for j in range(P.shape[1]):
            tc, _ = _crossing(tt, rise_pts[:, j], s_rise)
            per.append(tc)
        hits = [(tc, j) for j, tc in enumerate(per) if tc is not None]
        t_single, tc_idx = min(hits) if hits else (None, None)
        out["single_point_crossings"] = [None if v is None else Q_(v, "s").to("min") for v in per]
        out["governing_tc_index"] = tc_idx
    else:
        avg = series(T_avg, "K", "T_avg")
        mx = series(T_max, "K", "T_max")
        t_single = None
        if mx is not None:
            base = T0 if T0 is not None else mx[0]
            t_single, _ = _crossing(tt, mx - base, s_rise)
    t_avg = None
    if avg is not None:
        base = T0 if T0 is not None else avg[0]
        out["avg_limit_temperature"] = Q_(base + a_rise, "K").to("degC")
        t_avg, _ = _crossing(tt, avg - base, a_rise)
    if mx is not None:
        base = T0 if T0 is not None else (mx[0] if T_points is None else None)
        if base is not None:
            out["single_limit_temperature"] = Q_(base + s_rise, "K").to("degC")
    out["t_average"] = None if t_avg is None else Q_(t_avg, "s").to("min")
    out["t_single_point"] = None if t_single is None else Q_(t_single, "s").to("min")
    cands = [(v, k) for v, k in ((t_avg, "average"), (t_single, "single_point")) if v is not None]
    if not cands:
        out.update(governing=None, t_governing=None,
                   note="no criterion reached within the record; endurance exceeds the record")
        return out
    tg, crit = min(cands)
    out["governing"] = crit
    out["t_governing"] = Q_(tg, "s").to("min")
    if t_avg is not None and t_single is not None:
        out["criteria_separation"] = Q_(abs(t_avg - t_single), "s").to("min")
    if avg is not None and mx is not None:
        out["max_minus_mean_at_governing"] = Q_(_at(tt, mx, tg) - _at(tt, avg, tg), "K")
    return out


@strict(t="s", avg_limit="K", single_limit="K")
def e119_steel_criteria(t, T_avg=None, T_max=None, T_points=None, member="column",
                        avg_limit=None, single_limit=None):
    """E119 steel-temperature criteria: time the average (and any single point) steel temperature
    reaches its limit. Defaults by ``member`` (degF avg / single): column 1000/1200,
    protected_beam 1000/1200, unrestrained_beam 1100/1300, reinforcing_steel 1100/-,
    prestressing_steel 800/-. Pass avg_limit / single_limit (absolute temperatures) to override.
    """
    tt = series(t, "s", "t")
    da, ds = E119_STEEL_LIMITS[member]
    aL = mag(avg_limit, "K") if avg_limit is not None else mag(Q_(da, "degF"), "K")
    sL = mag(single_limit, "K") if single_limit is not None else (
        None if ds is None else mag(Q_(ds, "degF"), "K"))
    if T_points is not None:
        P = series(T_points, "K", "T_points")
        avg, mx = P.mean(axis=1), P.max(axis=1)
    else:
        avg, mx = series(T_avg, "K", "T_avg"), series(T_max, "K", "T_max")
    ta = _crossing(tt, avg, aL)[0] if avg is not None else None
    ts = _crossing(tt, mx, sL)[0] if (mx is not None and sL is not None) else None
    cands = [(v, k) for v, k in ((ta, "average"), (ts, "single_point")) if v is not None]
    tg, crit = min(cands) if cands else (None, None)
    return {"member": member, "avg_limit": Q_(aL, "K").to("degF"),
            "single_limit": None if sL is None else Q_(sL, "K").to("degF"),
            "t_average": None if ta is None else Q_(ta, "s").to("min"),
            "t_single_point": None if ts is None else Q_(ts, "s").to("min"),
            "governing": crit, "t_governing": None if tg is None else Q_(tg, "s").to("min")}


@strict(endurance="s")
def fire_resistance_rating(endurance, ratings_min=(30, 45, 60, 90, 120, 180, 240)):
    """Largest standard rating (minutes) not exceeding the endurance time. E119 reports the
    endurance to the nearest minute; building codes classify in the listed steps (input)."""
    e = mag(endurance, "min")
    ok = [r for r in sorted(ratings_min) if r <= e + 1e-9]
    return {"endurance": Q_(round(e), "min"), "rating": Q_(ok[-1], "min") if ok else None,
            "next_rating": next((Q_(r, "min") for r in sorted(ratings_min) if r > e), None)}
