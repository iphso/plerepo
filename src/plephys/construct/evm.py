"""Earned value management: PV / EV / AC, variances, indices, estimate at completion variants,
to-complete performance index, time-phased planned value from a cost-loaded schedule and
earned schedule.

Definitions (PMI, *Practice Standard for Earned Value Management*, 2nd ed., and PMBOK Guide
6th ed. Table 7-1; ANSI/EIA-748):
    SV = EV - PV          CV = EV - AC          SPI = EV / PV         CPI = EV / AC
    EAC (typical / CPI)          = BAC / CPI
    EAC (atypical, at budget)    = AC + (BAC - EV)
    EAC (CPI x SPI)              = AC + (BAC - EV) / (CPI x SPI)
    EAC (bottom-up)              = AC + ETC
    ETC = EAC - AC     VAC = BAC - EAC
    TCPI (to BAC) = (BAC - EV) / (BAC - AC)     TCPI (to EAC) = (BAC - EV) / (EAC - AC)
Earned schedule (Lipke 2003, "Schedule is different", The Measurable News): ES = C + I where C
is the number of whole periods for which the cumulative PV <= EV and
I = (EV - PV_C) / (PV_{C+1} - PV_C);  SV(t) = ES - AT,  SPI(t) = ES / AT.

Money (or labour-hours) values must carry units -- USD (``Q_(1200, "USD")``) or hours -- and all
of one call must share the dimension.  Indices are plain floats.
"""

from __future__ import annotations

import math

import pint

from ..units import Q_, require

_VAL = ("USD", "hour")


def _v(x, name):
    return require(x, _VAL, name, allow_none=True)


def earned_value(BAC, PV, EV, AC, ETC=None) -> dict:
    """Earned value status and forecasts (PMI EVM; see module docstring for every formula).

    BAC budget at completion, PV planned value, EV earned value, AC actual cost (all money or
    hours with units); ETC optional bottom-up estimate to complete.  Returns SV, CV, SPI, CPI,
    the EAC variants, ETC, VAC (for the CPI-based EAC), TCPI to BAC and percent complete /
    spent."""
    BAC, PV, EV, AC = _v(BAC, "BAC"), _v(PV, "PV"), _v(EV, "EV"), _v(AC, "AC")
    ETC = _v(ETC, "ETC")
    u = BAC.units
    PV, EV, AC = PV.to(u), EV.to(u), AC.to(u)
    spi = float(EV / PV) if PV.magnitude else math.nan
    cpi = float(EV / AC) if AC.magnitude else math.nan
    eac_cpi = BAC / cpi if cpi else math.nan * BAC
    eac_budget = AC + (BAC - EV)
    eac_comp = AC + (BAC - EV) / (cpi * spi) if cpi and spi else math.nan * BAC
    out = {"SV": EV - PV, "CV": EV - AC, "SPI": spi, "CPI": cpi,
           "EAC_cpi": eac_cpi, "EAC_budget_rate": eac_budget, "EAC_cpi_spi": eac_comp,
           "ETC_cpi": eac_cpi - AC, "VAC_cpi": BAC - eac_cpi,
           "TCPI_to_BAC": float((BAC - EV) / (BAC - AC)) if (BAC - AC).magnitude else math.inf,
           "percent_complete": float(EV / BAC) * 100, "percent_spent": float(AC / BAC) * 100,
           "percent_planned": float(PV / BAC) * 100}
    if ETC is not None:
        eac_bu = AC + ETC.to(u)
        out.update({"EAC_bottom_up": eac_bu, "VAC_bottom_up": BAC - eac_bu,
                    "TCPI_to_EAC": float((BAC - EV) / (eac_bu - AC)) if (eac_bu - AC).magnitude else math.inf})
    return out


def tcpi(BAC, EV, AC, EAC=None) -> float:
    """To-complete performance index: (BAC - EV) / (BAC - AC), or (BAC - EV) / (EAC - AC) when
    a target EAC is given (PMBOK 6th ed. Eq. 7.12/7.13)."""
    BAC, EV, AC, EAC = _v(BAC, "BAC"), _v(EV, "EV"), _v(AC, "AC"), _v(EAC, "EAC")
    tgt = BAC if EAC is None else EAC
    return float((BAC - EV) / (tgt - AC))


def planned_value_curve(activities: list[dict], starts: dict | None = None, horizon: int | None = None) -> dict:
    """Time-phased planned value (S-curve) from a cost-loaded schedule.

    ``activities``: [{"id", "duration", "budget": money}] with either "start" per activity or
    ``starts`` {id: start period}.  Budget is spread evenly over the working periods of the
    activity (a zero-duration activity books its budget at its start).  Returns per-period and
    cumulative PV (cumulative value at the END of each period) and BAC."""
    per = {}
    unit = None
    end = 0
    items = []
    for a in activities:
        aid = str(a["id"])
        b = _v(a["budget"], f"{aid}.budget")
        unit = unit or b.units
        s = float((starts or {}).get(aid, a.get("start", 0)))
        d = float(a.get("duration", 0))
        items.append((s, d, float(b.to(unit).magnitude)))
        end = max(end, int(math.ceil(s + d)) if d > 0 else int(s) + 1)
    n = horizon or end
    per = [0.0] * n
    for s, d, b in items:
        if d <= 0:
            if 0 <= int(s) < n:
                per[int(s)] += b
            continue
        rate = b / d
        for t in range(int(math.floor(s)), int(math.ceil(s + d))):
            ov = min(t + 1, s + d) - max(t, s)
            if 0 <= t < n and ov > 0:
                per[t] += rate * ov
    cum, c = [], 0.0
    for x in per:
        c += x
        cum.append(c)
    return {"per_period": Q_(per, unit), "cumulative": Q_(cum, unit), "BAC": Q_(sum(per), unit)}


def earned_value_from_progress(budgets: dict, percent_complete: dict) -> pint.Quantity:
    """EV = sum(budget_i x percent complete_i); percents as 0-100 (or fractions <= 1)."""
    tot = None
    for k, b in budgets.items():
        b = _v(b, k)
        p = float(percent_complete.get(k, 0.0))
        p = p / 100.0 if p > 1.0 else p
        tot = b * p if tot is None else tot + (b * p).to(tot.units)
    return tot


def earned_schedule(cumulative_PV: list, EV, actual_time: float) -> dict:
    """Earned schedule (Lipke 2003).  ``cumulative_PV``: cumulative planned value at the end of
    periods 1, 2, ... (money with units, or a pint array); EV cumulative earned value;
    ``actual_time`` AT in periods.  ES = C + (EV - PV_C) / (PV_{C+1} - PV_C);
    SV(t) = ES - AT; SPI(t) = ES / AT."""
    EV = _v(EV, "EV")
    if isinstance(cumulative_PV, pint.Quantity):
        pv = [float(x) for x in cumulative_PV.to(EV.units).magnitude]
    else:
        pv = [float(_v(x, f"cumulative_PV[{i}]").to(EV.units).magnitude) for i, x in enumerate(cumulative_PV)]
    ev = float(EV.magnitude)
    seq = [0.0] + pv
    C = 0
    for i in range(1, len(seq)):
        if seq[i] <= ev + 1e-12:
            C = i
        else:
            break
    if C >= len(seq) - 1:
        es = float(C)
    else:
        es = C + (ev - seq[C]) / (seq[C + 1] - seq[C])
    at = float(actual_time)
    return {"ES": es, "SV_t": es - at, "SPI_t": es / at if at else math.nan}
