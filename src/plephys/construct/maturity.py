"""Early-age concrete strength: maturity method (ASTM C1074), strength gain with time (ACI 209R-92
and fib Model Code 2010), and form-stripping / strike strength checks.

Maturity (ASTM C1074-19, Sec. 3 and Appendix X1):
* Nurse-Saul temperature-time factor  M(t) = sum (Ta - T0) dt   (Eq. 1); intervals with
  Ta < T0 contribute zero.  T0 datum temperature: C1074 X1 recommends -10 degC (14 degF)
  for Type I cement without admixtures at 0-40 degC curing when it has not been determined.
* Equivalent age (Arrhenius)  te = sum exp(-Q (1/Ta - 1/Ts)) dt   (Eq. 2), Ta, Ts absolute
  (K), Q = E / R.  C1074 X1: Q = 5000 K (E = 41.5 kJ/mol) for Type I cement without
  admixtures when not determined.  Ts reference temperature: an INPUT (20 degC is the usual
  value and the default here; some practice uses 23 degC).
* Equivalent age from the Nurse-Saul function: te = sum (Ta - T0)/(Ts - T0) dt   (Eq. 3 form).
* Strength-maturity relationships (fitted to the laboratory data, C1074 Sec. 9 / X1):
  logarithmic S = a + b ln(M) and hyperbolic S = Su k (t - t0) / (1 + k (t - t0)) (X1.2).

Strength gain with age:
* ACI 209R-92 Eq. 2-1: (fc')t = t / (a + b t) x (fc')28, Table 2.2.1:
  moist-cured Type I a = 4.0, b = 0.85; Type III a = 2.3, b = 0.92;
  steam-cured Type I a = 1.0, b = 0.95; Type III a = 0.70, b = 0.98.
* fib Model Code 2010 Eq. 5.1-50/51: fcm(t) = beta_cc(t) fcm, beta_cc = exp{s [1 - (28/t)^0.5]},
  s = 0.20 (CEM 42.5R, 52.5N/R), 0.25 (32.5R, 42.5N), 0.38 (32.5N).

Stripping: 29 CFR 1926.703(e)(1) forms and shores shall not be removed until the concrete has
gained sufficient strength to support its weight and superimposed loads; ACI 347.2R-17 compares
the load on a slab at a construction stage with its capacity at that age.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pint

from ..units import Q_, require, strict

_K0 = 273.15


def _temps_C(T) -> np.ndarray:
    T = require(T, "degC", "temperatures")
    if isinstance(T, (list, tuple)):
        return np.array([float(t.to("degC").magnitude) for t in T])
    return np.atleast_1d(np.asarray(T.to("degC").magnitude, dtype=float))


def _times_h(t, name="times") -> np.ndarray:
    t = require(t, "hour", name)
    if isinstance(t, (list, tuple)):
        return np.array([float(x.to("hour").magnitude) for x in t])
    return np.atleast_1d(np.asarray(t.to("hour").magnitude, dtype=float))


def _intervals(temps, times=None, interval=None):
    T = _temps_C(temps)
    if interval is not None:
        dt = np.full(len(T), float(require(interval, "hour", "interval").to("hour").magnitude))
        return T, dt
    if times is None:
        raise ValueError("give either a constant interval or the reading times")
    tt = _times_h(times)
    if len(tt) != len(T):
        raise ValueError("times and temperatures must have the same length")
    # trapezoid: average temperature of each interval between readings
    Tm = (T[1:] + T[:-1]) / 2.0
    return Tm, np.diff(tt)


@strict(datum="degC", interval="hour")
def nurse_saul_maturity(temperatures, times=None, interval=None, datum=Q_(-10, "degC")) -> dict:
    """Temperature-time factor M = sum (Ta - T0) dt, ASTM C1074 Eq. 1 (negative terms -> 0).

    Either ``interval`` (constant dt; each temperature is the average Ta of one interval) or
    ``times`` (reading times; Ta is the mean of consecutive readings).  ``datum`` T0 default
    -10 degC (C1074 X1 for Type I cement, no admixtures).  Returns M in degC*hour and degF*hour
    and the cumulative history (degC*hour)."""
    Ta, dt = _intervals(temperatures, times, interval)
    T0 = float(datum.to("degC").magnitude)
    inc = np.maximum(Ta - T0, 0.0) * dt
    M = float(inc.sum())
    return {"M_degC_h": M, "M_degF_h": M * 1.8, "M": Q_(M, "delta_degC*hour"),
            "cumulative_degC_h": np.cumsum(inc).tolist()}


@strict(reference="degC", interval="hour")
def equivalent_age(temperatures, times=None, interval=None, Q: float = 5000.0,
                   reference=Q_(20, "degC")) -> dict:
    """Equivalent age at the reference temperature (Arrhenius), ASTM C1074 Eq. 2:
    te = sum exp(-Q (1/Ta - 1/Ts)) dt, temperatures absolute (K), Q = E/R in kelvin
    (default 5000 K, C1074 X1).  Returns te (hours and days) and the age conversion factors."""
    Ta, dt = _intervals(temperatures, times, interval)
    Ts = float(reference.to("degC").magnitude) + _K0
    f = np.exp(-float(Q) * (1.0 / (Ta + _K0) - 1.0 / Ts))
    te = float((f * dt).sum())
    return {"te": Q_(te, "hour").to("day"), "te_hours": te, "factors": f.tolist()}


@strict(datum="degC", reference="degC", interval="hour")
def equivalent_age_nurse_saul(temperatures, times=None, interval=None, datum=Q_(-10, "degC"),
                              reference=Q_(20, "degC")) -> dict:
    """Equivalent age from the Nurse-Saul function: te = sum (Ta - T0)/(Ts - T0) dt
    (ASTM C1074 Eq. 3 form; linear age-conversion factor)."""
    Ta, dt = _intervals(temperatures, times, interval)
    T0, Ts = float(datum.to("degC").magnitude), float(reference.to("degC").magnitude)
    te = float((np.maximum(Ta - T0, 0.0) / (Ts - T0) * dt).sum())
    return {"te": Q_(te, "hour").to("day"), "te_hours": te}


@strict(strengths="psi")
def fit_strength_maturity(maturity: Sequence[float], strengths, form: str = "log",
                          ages=None) -> dict:
    """Fit the laboratory strength-maturity relationship (ASTM C1074 Sec. 9, Appendix X1).

    form="log": S = a + b ln(M) by least squares on ``maturity`` (temperature-time factor in
    degC*h, or equivalent age in hours - any consistent maturity index, plain numbers).
    form="hyperbolic": S = Su k (t - t0) / (1 + k (t - t0)) by nonlinear least squares, with
    ``maturity`` the equivalent age (or M) and t0 the age (maturity) at which strength
    development is assumed to begin.  Returns the coefficients, R^2 and a predictor note."""
    x = np.asarray([float(v) for v in maturity])
    if isinstance(strengths, (list, tuple)):
        y = np.array([float(s.to("psi").magnitude) for s in strengths])
    else:
        y = np.asarray(strengths.to("psi").magnitude, dtype=float)
    if form == "log":
        if np.any(x <= 0):
            raise ValueError("log fit needs maturity > 0")
        b, a = np.polyfit(np.log(x), y, 1)
        pred = a + b * np.log(x)
        out = {"form": "log", "a_psi": float(a), "b_psi": float(b)}
    elif form == "hyperbolic":
        from scipy.optimize import curve_fit

        def f(t, Su, k, t0):
            tt = np.maximum(t - t0, 0.0)
            return Su * k * tt / (1 + k * tt)
        p0 = (float(y.max()) * 1.2, 1.0 / max(float(np.median(x)), 1e-9), 0.0)
        (Su, k, t0), _ = curve_fit(f, x, y, p0=p0, maxfev=20000)
        pred = f(x, Su, k, t0)
        out = {"form": "hyperbolic", "Su_psi": float(Su), "k": float(k), "t0": float(t0)}
    else:
        raise ValueError("form must be 'log' or 'hyperbolic'")
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out["r2"] = 1 - ss_res / ss_tot if ss_tot else 1.0
    return out


def strength_from_maturity(fit: dict, maturity: float) -> pint.Quantity:
    """Estimated in-place strength from a ``fit_strength_maturity`` result at a maturity index
    (same index and units as the fit)."""
    m = float(maturity)
    if fit["form"] == "log":
        return Q_(fit["a_psi"] + fit["b_psi"] * math.log(m), "psi")
    tt = max(m - fit["t0"], 0.0)
    return Q_(fit["Su_psi"] * fit["k"] * tt / (1 + fit["k"] * tt), "psi")


@strict(target="psi")
def maturity_for_strength(fit: dict, target) -> float:
    """Maturity index needed to reach ``target`` strength from a fitted relationship (inverse
    of ``strength_from_maturity``)."""
    S = float(target.to("psi").magnitude)
    if fit["form"] == "log":
        return math.exp((S - fit["a_psi"]) / fit["b_psi"])
    Su, k = fit["Su_psi"], fit["k"]
    if S >= Su:
        raise ValueError("target at or above the limiting strength Su")
    return fit["t0"] + S / (k * (Su - S))


# ---- ACI 209 / fib MC2010 strength gain ----------------------------------------------------------

ACI209_AB = {("moist", "I"): (4.0, 0.85), ("moist", "III"): (2.3, 0.92),
             ("steam", "I"): (1.0, 0.95), ("steam", "III"): (0.70, 0.98)}


def _aci209_ab(cement, curing, a, b):
    if a is not None and b is not None:
        return float(a), float(b)
    key = (curing.lower(), str(cement).upper().replace("TYPE", "").strip())
    if key not in ACI209_AB:
        raise ValueError(f"no ACI 209R-92 Table 2.2.1 constants for {key}; pass a and b")
    return ACI209_AB[key]


@strict(fc28="psi", age="day")
def aci209_strength(fc28, age, cement: str = "I", curing: str = "moist", a: float | None = None,
                    b: float | None = None) -> dict:
    """Compressive strength at age t: (fc')t = t / (a + b t) (fc')28, ACI 209R-92 Eq. 2-1 with
    a, b from Table 2.2.1 (cement Type I or III, moist or steam curing) or given.  t in days.
    Returns the strength and the ratio to fc'28."""
    aa, bb = _aci209_ab(cement, curing, a, b)
    t = float(age.to("day").magnitude)
    if t <= 0:
        raise ValueError("age must be > 0")
    r = t / (aa + bb * t)
    return {"fc_t": fc28 * r, "ratio": r, "a": aa, "b": bb}


@strict(fc28="psi", target="psi")
def aci209_age_for_strength(fc28, target, cement: str = "I", curing: str = "moist",
                            a: float | None = None, b: float | None = None) -> pint.Quantity:
    """Age at which ACI 209R-92 Eq. 2-1 reaches ``target``: t = a r / (1 - b r),
    r = target / fc'28 (raises if r >= 1/b, the asymptote)."""
    aa, bb = _aci209_ab(cement, curing, a, b)
    r = float(target / fc28)
    if r * bb >= 1:
        raise ValueError(f"target ratio {r:.3f} is never reached (limit 1/b = {1 / bb:.3f})")
    return Q_(aa * r / (1 - bb * r), "day")


MC2010_S = {"32.5N": 0.38, "32.5R": 0.25, "42.5N": 0.25, "42.5R": 0.20, "52.5N": 0.20, "52.5R": 0.20}


@strict(fcm28="psi", age="day")
def mc2010_strength(fcm28, age, s: float | str = 0.25) -> dict:
    """fib Model Code 2010 Eq. 5.1-50/51: fcm(t) = exp{s [1 - (28/t)^0.5]} fcm; ``s`` a number
    or a cement class ("42.5R" -> 0.20, "42.5N" -> 0.25, "32.5N" -> 0.38).  t in days
    (temperature-adjusted age if available)."""
    ss = MC2010_S[s] if isinstance(s, str) else float(s)
    t = float(age.to("day").magnitude)
    beta = math.exp(ss * (1 - math.sqrt(28.0 / t)))
    return {"fc_t": fcm28 * beta, "beta_cc": beta, "s": ss}


# ---- stripping / striking -------------------------------------------------------------------------

@strict(fc_t="psi", fc28="psi", load_at_stage="psf", design_load="psf")
def stripping_check(fc_t, fc28, load_at_stage, design_load, mode: str = "sqrt",
                    min_ratio: float | None = None) -> dict:
    """Can a slab carry the load at a construction stage at its current strength?

    The capacity available at age t relative to the 28-day design capacity is taken as
    sqrt(fc'_t / fc'28) (mode="sqrt": shear / punching and cracking, which go with sqrt(fc') in
    ACI 318) or fc'_t / fc'28 (mode="linear", conservative; ACI 347.2R-17 practice).  The
    stage is acceptable when load_at_stage / design_load <= capacity ratio (both loads in the
    same basis, e.g. unfactored D + construction L versus D + L the slab was designed for).
    ``min_ratio`` additionally requires fc'_t >= min_ratio fc'28 (a specification stripping
    strength, e.g. 0.70).  29 CFR 1926.703(e)(1) requires sufficient strength before removal."""
    r = float(fc_t / fc28)
    cap = math.sqrt(r) if mode == "sqrt" else r if mode == "linear" else None
    if cap is None:
        raise ValueError("mode must be 'sqrt' or 'linear'")
    dem = float(load_at_stage / design_load)
    ok = dem <= cap + 1e-12 and (min_ratio is None or r >= float(min_ratio) - 1e-12)
    return {"strength_ratio": r, "capacity_ratio": cap, "demand_ratio": dem, "ok": ok,
            "required_fc_t": fc28 * (dem ** 2 if mode == "sqrt" else dem)}


def strike_day(pour_finish: float, strike_age: float, reshored: bool, full_strength_age: float = 28,
               reshore_until_full_strength: bool = True) -> dict:
    """Earliest strike day and reshore window for a slab (whole days on the same day counter).

    With reshoring the forms may be struck at ``strike_age`` after placing and the reshores stay
    until ``full_strength_age`` (29 CFR 1926.703(b)(10) and (e)(2) as typically stipulated);
    without reshoring the forms stay until ``full_strength_age``.  Ages count from the day the
    slab placement finishes (``pour_finish``)."""
    pf = float(pour_finish)
    if reshored:
        s = pf + float(strike_age)
        return {"strike_from": s, "reshore_from": s,
                "reshore_until": pf + float(full_strength_age) if reshore_until_full_strength else s}
    return {"strike_from": pf + float(full_strength_age), "reshore_from": None, "reshore_until": None}
