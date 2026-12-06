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
           "design_conditions", "bin_observations", "bins_check", "design_from_lcd",
           "mean_station_pressure_pa", "std_pressure_pa", "mag"]
