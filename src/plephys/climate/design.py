"""Climatic design values and scenario bins from hourly observations.

Percentiles (ASHRAE Handbook - Fundamentals ch. 14 convention): an annual cooling design value at
p % is the value EXCEEDED by p % of the observations of the whole period of record, taken as one
population (not seasonal); heating values use 99.6 % / 99 % (exceeded by that share, i.e. the
cold tail). Three ways of locating it are offered:

- ``'rank'``: sort descending, take the observation of rank ceil(p N) - the value at or above
  which p % of observations lie.
- ``'histogram'``: frequency distribution on the data resolution (1 F for LCD), accumulate from
  the warm end, return the bin in which the cumulative count first reaches p N. Identical to
  'rank' for data on the resolution grid - an independent check.
- ``'interpolated'``: each reported value v stands for [v - res/2, v + res/2]; the cumulative
  exceedance is linear inside a bin and solved for exactly p (ASHRAE-style interpolation).

Coincident means (MCWB at a dry-bulb design value, MCDB at a wet-bulb or dew-point value) are
the mean of the coincident element over observations whose design element lies within +/- res/2
of the design value.

Wet bulb: LCD reports a wet bulb (whole F) but not always; :func:`wet_bulb_F` computes it from dry
bulb, dew point (or RH) and pressure with the EnergyPlus psychrometric routines (PsyWFnTdpPb,
PsyTwbFnTdbWPb) or with CoolProp (Hyland-Wexler real-gas) as a check. Pressure: station pressure
of the observation, the mean station pressure of the record, or a standard-atmosphere value at
the station elevation.

Scenario bins: :func:`bin_observations` - 2-D bins on fixed edges at whole multiples of the bin
width measured from an origin (default 0 F); lower edge inclusive; mid-point = lower edge +
width/2; hours scaled so the bins total a target (8760 h per year by default).
"""

from __future__ import annotations

import math
from collections import defaultdict

from ..mech import eplus as ep
from ..units import Q_, mag

INHG_TO_PA = 3386.389


def f_to_c(f: float) -> float:
    return (f - 32.0) / 1.8


def c_to_f(c: float) -> float:
    return c * 1.8 + 32.0


def std_pressure_pa(elevation_m: float) -> float:
    """ASHRAE Fundamentals ch. 1 eq. 3: p = 101.325 (1 - 2.25577e-5 Z)^5.2559 kPa."""
    return 101325.0 * (1 - 2.25577e-5 * elevation_m) ** 5.2559


def mean_station_pressure_pa(obs) -> float:
    vals = [o.p_stn for o in obs if o.p_stn is not None]
    if not vals:
        raise ValueError("no station pressure in the record")
    return sum(vals) / len(vals) * INHG_TO_PA


def wet_bulb_F(db_F: float, *, dp_F: float | None = None, rh_pct: float | None = None,
               p_pa: float, method: str = "eplus") -> float:
    """Thermodynamic wet bulb [F] from dry bulb and dew point (or RH %) at pressure p [Pa]."""
    tdb = f_to_c(db_F)
    if method == "eplus":
        if dp_F is not None:
            w = ep.psy_w_fn_tdp_pb(f_to_c(dp_F), p_pa)
        elif rh_pct is not None:
            w = ep.psy_w_fn_tdb_rh_pb(tdb, rh_pct / 100.0, p_pa)
        else:
            raise ValueError("need dew point or RH")
        return c_to_f(ep.psy_twb_fn_tdb_w_pb(tdb, w, p_pa))
    if method == "coolprop":
        from CoolProp.HumidAirProp import HAPropsSI
        if dp_F is not None:
            dp_K = min(f_to_c(dp_F), tdb) + 273.15
            return c_to_f(HAPropsSI("B", "T", tdb + 273.15, "P", p_pa, "D", dp_K) - 273.15)
        if rh_pct is not None:
            return c_to_f(HAPropsSI("B", "T", tdb + 273.15, "P", p_pa, "R", rh_pct / 100.0) - 273.15)
        raise ValueError("need dew point or RH")
    raise ValueError("method must be 'eplus' or 'coolprop'")


def attach_wet_bulb(obs, *, source: str = "reported_else_computed", pressure: str | float = "station",
                    method: str = "eplus") -> dict:
    """Give every observation a wet bulb ``o.twb_F`` and return a summary.

    source: 'reported' (LCD wet bulb only; missing stay None), 'computed' (from DB + DP/RH),
            'reported_else_computed'.
    pressure: 'station' (each observation's station pressure, falling back to the record mean),
              'mean_station', 'standard' (elevation), or a number in Pa.
    """
    p_mean = None
    try:
        p_mean = mean_station_pressure_pa(obs)
    except ValueError:
        pass
    n_rep = n_comp = n_none = 0
    for o in obs:
        if isinstance(pressure, (int, float)):
            p = float(pressure)
        elif pressure == "station":
            p = o.p_stn * INHG_TO_PA if o.p_stn is not None else p_mean
        elif pressure == "mean_station":
            p = p_mean
        elif pressure == "standard":
            p = std_pressure_pa(o.elevation_m or 0.0)
        else:
            raise ValueError("bad pressure option")
        val = None
        if source in ("reported", "reported_else_computed") and o.wb is not None:
            val = o.wb
            n_rep += 1
        elif source in ("computed", "reported_else_computed") and o.db is not None and \
                (o.dp is not None or o.rh is not None) and p is not None:
            val = wet_bulb_F(o.db, dp_F=o.dp, rh_pct=None if o.dp is not None else o.rh, p_pa=p,
                             method=method)
            n_comp += 1
        else:
            n_none += 1
        o.twb_F = val
    return {"reported_used": n_rep, "computed": n_comp, "missing": n_none,
            "mean_station_pressure_Pa": p_mean}


# ---- percentiles ----------------------------------------------------------------------------------

def percentile_exceeded(values, pct: float, *, method: str = "rank", resolution: float = 1.0) -> float:
    """Value exceeded by ``pct`` percent of ``values`` (None ignored). See module docstring."""
    v = sorted((x for x in values if x is not None), reverse=True)
    n = len(v)
    if n == 0:
        raise ValueError("no values")
    p = pct / 100.0
    if not 0 < p < 1:
        raise ValueError("pct must be in (0, 100)")
    target = p * n
    if method == "rank":
        k = max(1, math.ceil(target - 1e-9))
        return v[k - 1]
    if method == "histogram":
        counts: dict[int, int] = defaultdict(int)
        for x in v:
            counts[round(x / resolution)] += 1
        cum = 0
        for b in sorted(counts, reverse=True):
            cum += counts[b]
            if cum >= target - 1e-9:
                return b * resolution
        return min(counts) * resolution
    if method == "interpolated":
        counts = defaultdict(int)
        for x in v:
            counts[round(x / resolution)] += 1
        cum = 0
        for b in sorted(counts, reverse=True):
            c = counts[b]
            if cum + c >= target:
                top = b * resolution + resolution / 2
                return top - (target - cum) / c * resolution
            cum += c
        return min(counts) * resolution - resolution / 2
    raise ValueError("method must be 'rank', 'histogram' or 'interpolated'")


def coincident_mean(obs, key: str, design_value: float, other: str, *, band: float = 0.5) -> dict:
    """Mean of ``other`` over observations whose ``key`` is within +/- band of design_value."""
    sel = [getattr(o, other) for o in obs
           if getattr(o, key, None) is not None and getattr(o, other, None) is not None
           and abs(getattr(o, key) - design_value) <= band + 1e-9]
    if not sel:
        return {"mean": None, "n": 0}
    return {"mean": sum(sel) / len(sel), "n": len(sel)}


def design_conditions(obs, *, method: str = "rank", resolution: float = 1.0,
                      cooling=(0.4, 1.0, 2.0), heating=(99.6, 99.0)) -> dict:
    """Annual design values over the whole record (``obs`` need ``twb_F`` - see attach_wet_bulb).

    Returns DB (with MCWB), WB (with MCDB, 'evaporation' values), DP (with MCDB) at the cooling
    percentiles and DB at the heating percentiles, plus counts.
    """
    db = [o.db for o in obs]
    wb = [getattr(o, "twb_F", None) for o in obs]
    dp = [o.dp for o in obs]
    out = {"n_db": sum(x is not None for x in db), "n_wb": sum(x is not None for x in wb),
           "n_dp": sum(x is not None for x in dp), "method": method}
    band = resolution / 2
    for p in cooling:
        d = percentile_exceeded(db, p, method=method, resolution=resolution)
        w = percentile_exceeded(wb, p, method=method, resolution=resolution)
        t = percentile_exceeded(dp, p, method=method, resolution=resolution)
        out[f"DB_{p}"] = d
        out[f"MCWB_at_DB_{p}"] = coincident_mean(obs, "db", d, "twb_F", band=band)["mean"]
        out[f"WB_{p}"] = w
        out[f"MCDB_at_WB_{p}"] = coincident_mean(obs, "twb_F", w, "db", band=band)["mean"]
        out[f"DP_{p}"] = t
        out[f"MCDB_at_DP_{p}"] = coincident_mean(obs, "dp", t, "db", band=band)["mean"]
    for p in heating:
        out[f"DB_{p}"] = percentile_exceeded(db, p, method=method, resolution=resolution)
    return out


def design_conditions_hourly(db, *, wb=None, dp=None, rh=None, pressure="101325 Pa",
                             method: str = "interpolated", resolution: float | None = None,
                             coincident_band: float | None = None, min_coincident: int = 1,
                             cooling=(0.4, 1.0, 2.0), heating=(99.6, 99.0)) -> dict:
    """ASHRAE-style annual design conditions from hourly arrays (EPW / TMY / any hourly series).

    db, wb, dp: sequences of pint temperatures, or ``Q_(array, 'degC')`` (None entries skipped);
    rh: relative humidity in percent (plain numbers) used when dp is not given; pressure: station
    pressure (a pint pressure; constant). At least one of dp / rh / wb is needed for moisture.
    Per hour: W from dp (PsyWFnTdpPb), else from db + rh, else from db + wb; wb computed from
    db + W (PsyTwbFnTdbWPb) when not given; h = PsyHFnTdbW (EnergyPlus routines).

    Values (ASHRAE Handbook - Fundamentals ch. 14 annual design conditions; the period of record
    is one population, which equals averaging the yearly cumulative frequency distributions when
    every year has the same number of hours):
      cooling p in (0.4, 1, 2) % exceeded:  DB with MCWB;  WB with MCDB ('evaporation');
        DP with HR and MCDB ('dehumidification'); enthalpy with MCDB;
      heating p in (99.6, 99) %: DB, and humidification DP with HR and MCDB (DP exceeded by p %,
        i.e. the dry tail).
    Percentile location: :func:`percentile_exceeded` (``method`` rank / histogram / interpolated
    on bins of ``resolution``; default 0.1 for degC-type data, 1.0 when every value is an
    integer F; ASHRAE's own procedure interpolates within the frequency distribution, so
    'interpolated' is the default). Coincident means: mean of the coincident element over hours
    whose design element lies within +/- ``coincident_band`` (default resolution/2; enthalpy
    0.05 kJ/kg) of the design value; the band is doubled until at least ``min_coincident``
    hours are inside (the band used for MCWB is reported) - widen it for short records. Results are pint quantities in the units of
    ``db``; HR in kg/kg (also g/kg), enthalpy in kJ/kg.
    """
    import numpy as _np

    def arr(x, name):
        if x is None:
            return None
        if hasattr(x, "magnitude") and hasattr(x, "units"):
            return _np.asarray(x.to("degC").magnitude, dtype=float)
        vals = []
        for v in x:
            if v is None:
                vals.append(_np.nan)
            elif hasattr(v, "to"):
                vals.append(float(v.to("degC").magnitude))
            else:
                raise ValueError(f"{name}: pass temperatures with units (e.g. Q_(array, 'degC'))")
        return _np.asarray(vals, dtype=float)

    T = arr(db, "db")
    unit = (db.units if hasattr(db, "units") else next(v for v in db if v is not None).units)
    out_unit = "degF" if "fahrenheit" in str(unit).lower() else "degC"
    n = len(T)
    WB, DP = arr(wb, "wb"), arr(dp, "dp")
    RH = None if rh is None else _np.asarray([_np.nan if v is None else float(v) for v in rh])
    P = mag(pressure, "Pa")
    W = _np.full(n, _np.nan)
    for i in range(n):
        if _np.isnan(T[i]):
            continue
        if DP is not None and not _np.isnan(DP[i]):
            W[i] = ep.psy_w_fn_tdp_pb(min(DP[i], T[i]), P)
        elif RH is not None and not _np.isnan(RH[i]):
            W[i] = ep.psy_w_fn_tdb_rh_pb(T[i], RH[i] / 100.0, P)
        elif WB is not None and not _np.isnan(WB[i]):
            W[i] = ep.psy_w_fn_tdb_twb_pb(T[i], min(WB[i], T[i]), P)
    if WB is None:
        WB = _np.array([ep.psy_twb_fn_tdb_w_pb(T[i], W[i], P) if not _np.isnan(W[i]) else _np.nan
                        for i in range(n)])
    if DP is None:
        DP = _np.array([ep.psy_tdp_fn_w_pb(W[i], P) if not _np.isnan(W[i]) else _np.nan
                        for i in range(n)])
    H = _np.array([ep.psy_h_fn_tdb_w(T[i], W[i]) / 1000.0 if not _np.isnan(W[i]) else _np.nan
                   for i in range(n)])
    conv = (lambda c: c * 1.8 + 32.0) if out_unit == "degF" else (lambda c: c)
    Tu, WBu, DPu = conv(T), conv(WB), conv(DP)
    if resolution is None:
        finite = Tu[~_np.isnan(Tu)]
        resolution = 1.0 if (out_unit == "degF" and _np.allclose(finite, _np.round(finite), atol=1e-6)) else 0.1
    band = resolution / 2 if coincident_band is None else float(coincident_band)

    def pct(x, p, res=resolution):
        return percentile_exceeded([None if _np.isnan(v) else float(v) for v in x], p,
                                   method=method, resolution=res)

    def cmean(key, val, other, b=band):
        ok = (~_np.isnan(key)) & (~_np.isnan(other))
        for _ in range(12):  # widen (x2) until at least min_coincident hours are found
            m = ok & (_np.abs(key - val) <= b + 1e-9)
            if m.sum() >= min_coincident:
                break
            b *= 2
        return (float(other[m].mean()) if m.any() else None), int(m.sum()), b

    def tq(v):
        return None if v is None else Q_(v, out_unit)

    out = {"n_hours": int(_np.sum(~_np.isnan(T))), "n_moist": int(_np.sum(~_np.isnan(W))),
           "pressure": Q_(P, "Pa"), "method": method, "resolution": resolution,
           "coincident_band": band}
    for p in cooling:
        d = pct(Tu, p)
        out[f"DB_{p}"] = tq(d)
        m, k, bb = cmean(Tu, d, WBu)
        out[f"MCWB_at_DB_{p}"], out[f"n_coincident_DB_{p}"] = tq(m), k
        out[f"band_coincident_DB_{p}"] = bb
        w = pct(WBu, p)
        out[f"WB_{p}"] = tq(w)
        out[f"MCDB_at_WB_{p}"] = tq(cmean(WBu, w, Tu)[0])
        t = pct(DPu, p)
        tc = (t - 32.0) / 1.8 if out_unit == "degF" else t
        hr = ep.psy_w_fn_tdp_pb(tc, P)
        out[f"DP_{p}"] = tq(t)
        out[f"HR_at_DP_{p}"] = Q_(hr, "kg/kg")
        out[f"HR_at_DP_{p}_g_per_kg"] = Q_(1000 * hr, "g/kg")
        out[f"MCDB_at_DP_{p}"] = tq(cmean(DPu, t, Tu)[0])
        hres = 0.1 if resolution < 1 else 1.0
        e = pct(H, p, hres)
        out[f"ENTH_{p}"] = Q_(e, "kJ/kg")
        out[f"MCDB_at_ENTH_{p}"] = tq(cmean(H, e, Tu, hres / 2)[0])
    for p in heating:
        out[f"DB_{p}"] = tq(pct(Tu, p))
        t = pct(DPu, p)
        tc = (t - 32.0) / 1.8 if out_unit == "degF" else t
        hr = ep.psy_w_fn_tdp_pb(tc, P)
        out[f"HUM_DP_{p}"] = tq(t)
        out[f"HUM_HR_at_DP_{p}"] = Q_(hr, "kg/kg")
        out[f"HUM_MCDB_at_DP_{p}"] = tq(cmean(DPu, t, Tu)[0])
    return out


# ---- bins -----------------------------------------------------------------------------------------

def bin_index(x: float, width: float, origin: float = 0.0) -> int:
    """Bin whose lower edge is the largest origin + k*width <= x (lower edge inclusive)."""
    return math.floor((x - origin) / width + 1e-12)


def bin_observations(obs, *, wb_width: float = 2.0, db_width: float = 5.0, origin: float = 0.0,
                     hours_total: float = 8760.0, db_floor_at_wb_mid: bool = True,
                     integer_hours: bool = False, extra: tuple[str, ...] = ()) -> list[dict]:
    """2-D wet-bulb x dry-bulb bins of the observations (need o.db and o.twb_F, deg F).

    Each bin: wb_lo, wb_mid, db_lo, db_mid (raised to wb_mid when db_floor_at_wb_mid and the
    dry-bulb mid-point is below it), count, hours = count / N * hours_total, mean coincident DB
    and WB, and means of any ``extra`` attributes. Observations lacking DB or WB are dropped
    (reported as 'dropped' on the first bin's dict key 'n_dropped').
    ``integer_hours`` rounds with the largest-remainder method so the hours still sum exactly to
    ``hours_total`` (when hours_total is whole).
    """
    acc: dict = {}
    dropped = 0
    for o in obs:
        wb = getattr(o, "twb_F", None)
        if o.db is None or wb is None:
            dropped += 1
            continue
        k = (bin_index(wb, wb_width, origin), bin_index(o.db, db_width, origin))
        a = acc.setdefault(k, {"n": 0, "sdb": 0.0, "swb": 0.0, **{f"s_{e}": 0.0 for e in extra},
                               **{f"n_{e}": 0 for e in extra}})
        a["n"] += 1
        a["sdb"] += o.db
        a["swb"] += wb
        for e in extra:
            val = getattr(o, e, None)
            if val is not None:
                a[f"s_{e}"] += val
                a[f"n_{e}"] += 1
    n = sum(a["n"] for a in acc.values())
    if n == 0:
        raise ValueError("no observations with both dry bulb and wet bulb")
    bins = []
    for (iw, idb), a in sorted(acc.items()):
        wb_lo = origin + iw * wb_width
        db_lo = origin + idb * db_width
        wb_mid = wb_lo + wb_width / 2
        db_mid = db_lo + db_width / 2
        b = {"wb_lo": wb_lo, "wb_mid": wb_mid, "db_lo": db_lo, "db_mid_raw": db_mid,
             "db_mid": max(db_mid, wb_mid) if db_floor_at_wb_mid else db_mid,
             "count": a["n"], "hours": a["n"] / n * hours_total,
             "mean_db": a["sdb"] / a["n"], "mean_wb": a["swb"] / a["n"]}
        for e in extra:
            b[f"mean_{e}"] = a[f"s_{e}"] / a[f"n_{e}"] if a[f"n_{e}"] else None
        bins.append(b)
    if integer_hours:
        floors = [math.floor(b["hours"]) for b in bins]
        short = int(round(hours_total - sum(floors)))
        order = sorted(range(len(bins)), key=lambda i: bins[i]["hours"] - floors[i], reverse=True)
        for j, i in enumerate(order):
            bins[i]["hours_int"] = floors[i] + (1 if j < short else 0)
    bins[0]["n_dropped"] = dropped
    return bins


def bins_check(bins, hours_total: float = 8760.0) -> dict:
    s = sum(b["hours"] for b in bins)
    return {"sum_hours": s, "target": hours_total, "error": s - hours_total,
            "n_bins": len(bins), "n_obs": sum(b["count"] for b in bins)}


def design_from_lcd(paths, *, station: str | None = None, wb_source: str = "reported_else_computed",
                    pressure: str | float = "station", method: str = "rank") -> dict:
    """Convenience: read LCD files, attach wet bulbs, return design conditions + record info."""
    from .lcd import read_lcd_files, summary
    obs = read_lcd_files(paths, station=station)
    info = attach_wet_bulb(obs, source=wb_source, pressure=pressure)
    d = design_conditions(obs, method=method)
    return {"design": d, "wet_bulb": info, "record": summary(obs), "observations": obs}


def to_quantities(design: dict) -> dict:
    """Design dict with temperature entries as pint quantities in deg F."""
    out = {}
    for k, v in design.items():
        if isinstance(v, float) and k.split("_")[0] in ("DB", "WB", "DP", "MCWB", "MCDB"):
            out[k] = Q_(v, "degF")
        else:
            out[k] = v
    return out


__all__ = ["wet_bulb_F", "attach_wet_bulb", "percentile_exceeded", "coincident_mean",
           "design_conditions", "design_conditions_hourly", "bin_observations", "bins_check", "design_from_lcd",
           "mean_station_pressure_pa", "std_pressure_pa", "mag"]
