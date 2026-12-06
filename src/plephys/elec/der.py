"""Distributed-generation interconnection screens and generator step loading.

Screen thresholds vary by utility tariff — pass them in from the task's screening procedure.
Defaults reflect common practice (FERC SGIP / CA Rule 21 style):
- penetration: aggregate DER <= 15 % of line-section annual peak load
- minimum-load: aggregate DER <= 100 % of minimum daytime load (often 10:00-16:00)
- fault: DER fault contribution + existing <= 87.5 % of device interrupting rating
"""

from __future__ import annotations

from datetime import time

from ..units import Q_, mag, q, strict


@strict(der_kw="kW", peak_load="kW")
def penetration(der_kw: list, peak_load, limit=0.15) -> dict:
    total = sum((q(x) for x in der_kw[1:]), q(der_kw[0])) if der_kw else Q_(0, "kW")
    r = float((total / q(peak_load)).to("").magnitude)
    return {"aggregate": total.to("kW"), "ratio": r, "limit": limit, "pass": r <= limit}


def windowed_extreme(times, values, start=time(10), end=time(16), how="min"):
    """Min (or max) of interval data whose timestamps fall in [start, end] each day.
    times: iterable of datetime; values: same-length quantities or floats (returned unchanged,
    so bare values carry whatever unit the caller used; quantities must be powers)."""
    sel = [(t, v) for t, v in zip(times, values) if start <= t.time() <= end]
    if not sel:
        raise ValueError("no samples in window")
    f = min if how == "min" else max
    return f(sel, key=lambda tv: mag(tv[1], "kW") if hasattr(tv[1], "units") else tv[1])


@strict(der_total="kW", min_daytime_load="kW")
def min_load_screen(der_total, min_daytime_load, limit=1.0) -> dict:
    r = float((q(der_total) / q(min_daytime_load)).to("").magnitude)
    return {"ratio": r, "limit": limit, "pass": r <= limit}


@strict(I_existing="A", I_der="A", device_rating="A")
def fault_screen(I_existing, I_der, device_rating, limit=0.875) -> dict:
    tot = q(I_existing) + q(I_der)
    r = float((tot / q(device_rating)).to("").magnitude)
    return {"total": tot.to("kA"), "ratio": r, "limit": limit, "pass": r <= limit}


@strict(S_step="kVA", S_gen="kVA")
def generator_step_dip(S_step, S_gen, xd_transient) -> "Q_":
    """Instantaneous voltage dip for a sudden kVA step on a generator (per-unit X'd):
    dip = X'd * S_step / (S_gen + X'd * S_step)   [Caterpillar/Cummins application guides].
    Uses the transient reactance; motor starting kVA should be locked-rotor kVA at the
    starting power factor."""
    xd = float(xd_transient)
    s, g = mag(S_step, "kVA"), mag(S_gen, "kVA")
    return Q_(100 * xd * s / (g + xd * s), "percent")
