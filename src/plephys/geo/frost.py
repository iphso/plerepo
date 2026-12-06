"""Seasonal frost penetration: air freezing index, soil thermal properties, Stefan and modified
Berggren frost depth (single and multilayer), and the Berggren lambda coefficient.

Method (UFC 3-130-01 / TM 5-852-6 "Calculation methods for determination of depths of freeze
and thaw in soils", Aldrich & Paynter 1953):

    Stefan:            X = sqrt(48 k nF / L)                  (ft; k Btu/(ft hr degF), nF degF-days,
                                                                L Btu/ft^3; 48 = 2 x 24 hr/day)
    modified Berggren: X = lambda sqrt(48 k nF / L)
    lambda = f(alpha, mu): thermal ratio alpha = v0 / vs, fusion parameter mu = C vs / L,
             v0 = MAT - 32 degF (mean annual temperature above freezing), vs = nF / t
             (t = length of the freezing season, days), C = volumetric heat capacity.
    Surface freezing index nF = n x (air freezing index F), n = surface n-factor
             (typical values are tabulated in TM 5-852-6 / UFC 3-130-01; take n from the
             task's documents).

Lambda here is the exact two-phase Neumann solution with equal frozen / unfrozen diffusivity (the
assumption behind the Aldrich-Paynter lambda chart in TM 5-852-6 Fig. 2 / UFC 3-130-01):

    exp(-b^2)/erf(b) - alpha exp(-b^2)/erfc(b) = sqrt(pi) b / mu,      lambda = b sqrt(2 / mu)

(-> 1 as mu -> 0: the Stefan limit).  ``lam`` may instead be passed from the chart.

Soil properties: Kersten (1949) conductivity equations (as reproduced in TM 5-852-6 /
UFC 3-130-01 charts), heat capacity C = gamma_d (0.17 + w) unfrozen, gamma_d (0.17 + 0.5 w)
frozen (Btu/ft^3/degF, w as a fraction), latent heat L = 144 gamma_d w (Btu/ft^3).

Inputs: freezing index with units 'delta_degF*day' (or 'delta_degC*day'). A plain 'degF*day'
string is refused: pint converts an offset degF to kelvin before multiplying (1000 degF*day ->
811 K*day), a silent 45 % error.
"""

from __future__ import annotations

import math
from typing import Sequence

from scipy.optimize import brentq
from scipy.special import erf, erfc

from ..units import Q_, UnitsError, mag, q, require, strict
from ._common import UW, uw

K_UNIT = "Btu/(ft*hr*delta_degF)"
C_UNIT = "Btu/(ft**3*delta_degF)"
L_UNIT = "Btu/ft**3"
FI_UNIT = "delta_degF*day"


def _fi(x, name="freezing_index") -> float:
    """Freezing index in degF-days; refuses the offset-temperature trap (kelvin*day)."""
    v = require(x, FI_UNIT, name, allow_none=False)
    if "kelvin" in str(v.units) and "delta" not in str(v.units):
        raise UnitsError(f"{name}: pass the freezing index as 'delta_degF*day' or "
                         "'delta_degC*day' (an offset 'degF*day' is converted to kelvin by pint "
                         f"and silently wrong); got {v}")
    return float(v.to(FI_UNIT).magnitude)


def _temp_f(x, name) -> float:
    return float(require(x, "degF", name, allow_none=False).to("degF").magnitude)


# ---------------------------------------------------------------------------------------------
# freezing index from temperatures
# ---------------------------------------------------------------------------------------------

def freezing_index(daily_mean_temps, base=Q_(32, "degF")) -> dict:
    """Air freezing index of one freezing season from daily mean air temperatures
    (UFC 3-130-01 / TM 5-852-6 definition): the difference between the maximum and the minimum
    points of the cumulative degree-day curve sum(T_mean - 32 degF) through the season.

    daily_mean_temps: sequence of temperatures with units (e.g. Q_(array, 'degF') or a list of
    '25 degF').  Also returns the length of the freezing season (days between the max and the
    later min of the cumulative curve) and the mean temperature of the season below freezing.
    """
    t = require(daily_mean_temps, "degF", "daily_mean_temps", allow_none=False)
    if isinstance(t, (list, tuple)):
        vals = [float(v.to("degF").magnitude) for v in t]
    else:
        vals = [float(v) for v in t.to("degF").magnitude]
    b = _temp_f(base, "base")
    cum, c = [0.0], 0.0
    for v in vals:
        c += v - b
        cum.append(c)
    # largest drop from a running maximum to a later minimum
    best, i_max, run_max_i = 0.0, 0, 0
    best_pair = (0, 0)
    for j, cj in enumerate(cum):
        if cj > cum[run_max_i]:
            run_max_i = j
        drop = cum[run_max_i] - cj
        if drop > best:
            best, best_pair = drop, (run_max_i, j)
    i_max, i_min = best_pair
    days = i_min - i_max
    return {"freezing_index": Q_(best, FI_UNIT), "season_days": days,
            "start_index": i_max, "end_index": i_min,
            "vs": Q_(best / days if days else 0.0, "delta_degF")}


def design_freezing_index(seasonal_indices, method: str = "coldest3of30") -> dict:
    """Design air freezing index from a record of seasonal freezing indices (UFC 3-130-01 /
    TM 5-852-6): 'coldest3of30' = average of the 3 coldest seasons in the latest 30 years
    (design freezing index); 'coldest1of10' = coldest season of the latest 10 (the alternate
    when 30 years are not available); 'mean' = mean freezing index.  Seasonal values with units
    'delta_degF*day', oldest first."""
    v = [_fi(x, f"seasonal_indices[{i}]") for i, x in enumerate(seasonal_indices)]
    if method == "coldest3of30":
        rec = sorted(v[-30:], reverse=True)
        if len(rec) < 3:
            raise ValueError("need at least 3 seasons")
        val, used = sum(rec[:3]) / 3, rec[:3]
    elif method == "coldest1of10":
        rec = v[-10:]
        val, used = max(rec), [max(rec)]
    elif method == "mean":
        val, used = sum(v) / len(v), v
    else:
        raise ValueError("method: coldest3of30, coldest1of10, mean")
    return {"design_freezing_index": Q_(val, FI_UNIT), "seasons_used": [Q_(x, FI_UNIT) for x in used],
            "n_seasons": len(v), "method": method}


# ---------------------------------------------------------------------------------------------
# soil thermal properties
# ---------------------------------------------------------------------------------------------

@strict(gamma_d=UW)
def soil_thermal_properties(gamma_d, w, soil: str = "coarse") -> dict:
    """Thermal properties of a soil from dry unit weight and water content.

    Kersten (1949) equations (k in Btu in/(ft^2 hr degF); gamma_d pcf; w in percent):
      fine (silt-clay, >50 % silt+clay), w >= 7 %:
        unfrozen  k = (0.9 log10 w - 0.2) 10^(0.01 gamma_d)
        frozen    k = 0.01 x 10^(0.022 gamma_d) + 0.085 x 10^(0.008 gamma_d) w
      coarse (sand / gravel), w >= 1 %:
        unfrozen  k = (0.7 log10 w + 0.4) 10^(0.01 gamma_d)
        frozen    k = 0.076 x 10^(0.013 gamma_d) + 0.032 x 10^(0.0146 gamma_d) w
    Volumetric heat capacity (TM 5-852-6): Cu = gamma_d (0.17 + 1.0 w/100),
    Cf = gamma_d (0.17 + 0.5 w/100) Btu/(ft^3 degF); latent heat L = 144 gamma_d w/100 Btu/ft^3.
    ``w`` is the water content in percent (12 -> 12 %); a value < 1 is read as a fraction.
    Returns kf, ku, k_avg (average used by the modified Berggren equation), Cf, Cu, C_avg, L.
    Kersten's equations are fits (+/-25 %); the task's documents may prescribe chart values.
    """
    gd = uw(gamma_d)
    wp = float(w) * 100.0 if float(w) < 1.0 else float(w)
    if wp <= 0:
        raise ValueError("water content must be > 0")
    if soil == "fine":
        ku = (0.9 * math.log10(wp) - 0.2) * 10 ** (0.01 * gd)
        kf = 0.01 * 10 ** (0.022 * gd) + 0.085 * 10 ** (0.008 * gd) * wp
        valid = wp >= 7.0
    elif soil == "coarse":
        ku = (0.7 * math.log10(wp) + 0.4) * 10 ** (0.01 * gd)
        kf = 0.076 * 10 ** (0.013 * gd) + 0.032 * 10 ** (0.0146 * gd) * wp
        valid = wp >= 1.0
    else:
        raise ValueError("soil must be 'fine' or 'coarse'")
    ku, kf = ku / 12.0, kf / 12.0  # Btu in/(ft2 hr F) -> Btu/(ft hr F)
    Cu = gd * (0.17 + wp / 100.0)
    Cf = gd * (0.17 + 0.5 * wp / 100.0)
    L = 144.0 * gd * wp / 100.0
    return {"ku": Q_(ku, K_UNIT), "kf": Q_(kf, K_UNIT), "k_avg": Q_((ku + kf) / 2, K_UNIT),
            "Cu": Q_(Cu, C_UNIT), "Cf": Q_(Cf, C_UNIT), "C_avg": Q_((Cu + Cf) / 2, C_UNIT),
            "L": Q_(L, L_UNIT), "w_percent": wp, "kersten_valid_range": valid}


# ---------------------------------------------------------------------------------------------
# lambda coefficient
# ---------------------------------------------------------------------------------------------

def berggren_lambda(alpha: float, mu: float) -> float:
    """Modified Berggren correction coefficient lambda(alpha, mu) from the two-phase Neumann
    solution with equal frozen / unfrozen diffusivity:
        exp(-b^2)/erf(b) - alpha exp(-b^2)/erfc(b) = sqrt(pi) b / mu ;  lambda = b sqrt(2/mu)
    alpha = v0/vs (thermal ratio), mu = C vs / L (fusion parameter).  lambda -> 1 as mu -> 0.
    Reproduces the TM 5-852-6 / UFC 3-130-01 lambda chart (Aldrich & Paynter 1953) within chart
    reading accuracy."""
    a, m = float(alpha), float(mu)
    if m <= 0:
        return 1.0
    if a < 0:
        raise ValueError("alpha must be >= 0")

    def f(b):
        e = math.exp(-b * b)
        return e / erf(b) - a * e / erfc(b) - math.sqrt(math.pi) * b / m

    b = brentq(f, 1e-9, 10.0, xtol=1e-14)
    return b * math.sqrt(2.0 / m)


@strict(MAT="degF")
def thermal_ratio_fusion_parameter(freezing_index_surface, season_days: float, MAT, C, L) -> dict:
    """alpha = v0/vs and mu = C vs / L (TM 5-852-6): vs = nF / t (degF above... below 32 over the
    season), v0 = MAT - 32 degF.  C volumetric heat capacity (avg frozen/unfrozen), L latent
    heat."""
    nF = _fi(freezing_index_surface, "freezing_index_surface")
    vs = nF / float(season_days)
    v0 = _temp_f(MAT, "MAT") - 32.0
    Cv = mag(require(C, C_UNIT, "C"), C_UNIT)
    Lv = mag(require(L, L_UNIT, "L"), L_UNIT)
    return {"alpha": max(v0, 0.0) / vs, "mu": Cv * vs / Lv, "vs": Q_(vs, "delta_degF"),
            "v0": Q_(v0, "delta_degF")}


# ---------------------------------------------------------------------------------------------
# frost depth
# ---------------------------------------------------------------------------------------------

def stefan_depth(freezing_index_surface, k, L) -> "Q_":
    """Stefan frost depth X = sqrt(48 k nF / L) (TM 5-852-6 Eq. 1 form; ft, Btu, degF-days).
    k: frozen (or average) conductivity, L: volumetric latent heat, nF: SURFACE freezing index."""
    nF = _fi(freezing_index_surface, "freezing_index_surface")
    kk = mag(require(k, K_UNIT, "k"), K_UNIT)
    LL = mag(require(L, L_UNIT, "L"), L_UNIT)
    return Q_(math.sqrt(48.0 * kk * nF / LL), "ft")


def modified_berggren(air_freezing_index, n_factor: float = 1.0, *, k=None, C=None, L=None,
                      gamma_d=None, w=None, soil: str = "coarse", MAT=None,
                      season_days: float | None = None, lam: float | None = None) -> dict:
    """Frost penetration in a homogeneous soil by the modified Berggren equation
    (TM 5-852-6 / UFC 3-130-01):  X = lambda sqrt(48 k nF / L),  nF = n x F.

    Soil: give k (average of frozen and unfrozen), C (average) and L, or gamma_d + w (+ soil
    'fine'/'coarse') to use ``soil_thermal_properties``.  lambda: pass ``lam`` (e.g. read from the
    chart), else it is computed from alpha = (MAT - 32)/vs and mu = C vs / L with
    vs = nF / season_days (``berggren_lambda``).  If MAT / season_days are missing, lam must be
    given.  Returns X, the Stefan depth, lambda, alpha, mu and the properties used.
    """
    F = _fi(air_freezing_index, "air_freezing_index")
    nF = float(n_factor) * F
    props = None
    if gamma_d is not None:
        props = soil_thermal_properties(gamma_d, w, soil)
        k = k if k is not None else props["k_avg"]
        C = C if C is not None else props["C_avg"]
        L = L if L is not None else props["L"]
    if k is None or L is None:
        raise ValueError("give k, C, L or gamma_d and w")
    kk = mag(require(k, K_UNIT, "k"), K_UNIT)
    LL = mag(require(L, L_UNIT, "L"), L_UNIT)
    alpha = mu = None
    if lam is None:
        if MAT is None or season_days is None or C is None:
            raise ValueError("lambda needs MAT, season_days and C (or pass lam)")
        tp = thermal_ratio_fusion_parameter(Q_(nF, FI_UNIT), season_days, MAT, C, L)
        alpha, mu = tp["alpha"], tp["mu"]
        lam = berggren_lambda(alpha, mu)
    Xs = math.sqrt(48.0 * kk * nF / LL)
    out = {"X": Q_(lam * Xs, "ft"), "X_stefan": Q_(Xs, "ft"), "lambda": lam, "alpha": alpha,
           "mu": mu, "surface_freezing_index": Q_(nF, FI_UNIT), "k": Q_(kk, K_UNIT),
           "L": Q_(LL, L_UNIT)}
    if props is not None:
        out["properties"] = props
    return out


def modified_berggren_multilayer(air_freezing_index, layers: Sequence[dict], n_factor: float = 1.0,
                                 MAT=None, season_days: float | None = None,
                                 lam: float | None = None, max_iter: int = 50) -> dict:
    """Frost penetration through a layered profile (TM 5-852-6 multilayer modified Berggren).

    Each layer dict: thickness, and either k, C, L or gamma_d, w (+ 'soil').  The surface freezing
    index needed to freeze through layers 1..n is
        nF_n = (1/(24 lambda^2)) sum_i L_i d_i (sum_{j<i} R_j + R_i / 2),   R = d / k
    (degF-days with d ft, k Btu/(ft hr degF), L Btu/ft^3); the depth is found where this equals
    n x F, solving the partially frozen layer as a quadratic.  lambda is computed from weighted
    averages over the frozen depth: L_avg = sum L d / X, C_avg = sum C d / X, with
    alpha = v0/vs, mu = C_avg vs / L_avg (iterated with the depth), unless ``lam`` is given.
    The last layer is taken as extending indefinitely.
    """
    F = _fi(air_freezing_index, "air_freezing_index")
    nF = float(n_factor) * F
    Ls = []
    for i, ly in enumerate(layers):
        d = mag(require(ly["thickness"], "ft", f"layers[{i}].thickness", allow_none=False), "ft")
        if "gamma_d" in ly:
            p = soil_thermal_properties(ly["gamma_d"], ly["w"], ly.get("soil", "coarse"))
            k = ly.get("k", p["k_avg"])
            C = ly.get("C", p["C_avg"])
            L = ly.get("L", p["L"])
        else:
            k, C, L = ly["k"], ly.get("C"), ly["L"]
        Ls.append({"d": d, "k": mag(require(k, K_UNIT, f"layers[{i}].k"), K_UNIT),
                   "C": None if C is None else mag(require(C, C_UNIT, f"layers[{i}].C"), C_UNIT),
                   "L": mag(require(L, L_UNIT, f"layers[{i}].L"), L_UNIT)})

    def depth_for(lam_: float):
        target = nF * 24.0 * lam_ ** 2  # sum L d (Rabove + R/2)
        acc, Rab, z = 0.0, 0.0, 0.0
        for i, ly in enumerate(Ls):
            last = i == len(Ls) - 1
            full = ly["L"] * ly["d"] * (Rab + ly["d"] / (2 * ly["k"]))
            if acc + full >= target or last:
                # L x (Rab + x/(2k)) = rem  ->  (L/2k) x^2 + L Rab x - rem = 0
                rem = target - acc
                a, b = ly["L"] / (2 * ly["k"]), ly["L"] * Rab
                x = (-b + math.sqrt(b * b + 4 * a * rem)) / (2 * a)
                return z + x, i
            acc += full
            Rab += ly["d"] / ly["k"]
            z += ly["d"]
        raise AssertionError

    lam_used = 1.0 if lam is None else float(lam)
    alpha = mu = None
    X, idx = depth_for(lam_used)
    if lam is None:
        if MAT is None or season_days is None:
            raise ValueError("lambda needs MAT and season_days (or pass lam)")
        vs = nF / float(season_days)
        v0 = max(_temp_f(MAT, "MAT") - 32.0, 0.0)
        for _ in range(max_iter):
            rem, sL, sC = X, 0.0, 0.0
            for ly in Ls:
                dd = min(ly["d"], rem)
                if ly["C"] is None:
                    raise ValueError("layer heat capacity C needed to compute lambda")
                sL += ly["L"] * dd
                sC += ly["C"] * dd
                rem -= dd
                if rem <= 0:
                    break
            if rem > 0:
                sL += Ls[-1]["L"] * rem
                sC += Ls[-1]["C"] * rem
            alpha, mu = v0 / vs, (sC / X) * vs / (sL / X)
            new = berggren_lambda(alpha, mu)
            Xn, idx = depth_for(new)
            if abs(Xn - X) < 1e-6:
                X, lam_used = Xn, new
                break
            X, lam_used = Xn, new
    return {"X": Q_(X, "ft"), "lambda": lam_used, "alpha": alpha, "mu": mu,
            "layer_index": idx, "surface_freezing_index": Q_(nF, FI_UNIT)}


@strict(depth="ft", dz="ft")
def neumann_enthalpy_check(air_freezing_index, season_days: float, MAT, k, C, L, n_factor=1.0,
                           depth=Q_(40, "ft"), dz=Q_(0.05, "ft"), steps_per_day: int = 24) -> dict:
    """Second method: 1-D finite-difference (enthalpy) simulation of a semi-infinite soil,
    initially at MAT, whose surface is held at 32 degF - vs for ``season_days`` (vs = nF/t).
    Equal frozen/unfrozen k and C, latent heat L released at 32 degF (Neumann problem).
    Returns the frozen depth at the end of the season; compare with ``modified_berggren``."""
    nF = float(n_factor) * _fi(air_freezing_index, "air_freezing_index")
    vs = nF / float(season_days)
    T0 = _temp_f(MAT, "MAT") - 32.0  # degrees above freezing
    kk = mag(require(k, K_UNIT, "k"), K_UNIT) * 24.0  # Btu/(ft day F)
    Cc = mag(require(C, C_UNIT, "C"), C_UNIT)
    LL = mag(require(L, L_UNIT, "L"), L_UNIT)
    D, h = mag(depth, "ft"), mag(dz, "ft")
    n = int(round(D / h))
    dt = 1.0 / steps_per_day
    while kk * dt / (Cc * h * h) > 0.45:
        dt /= 2
    nsteps = int(round(float(season_days) / dt))
    import numpy as np
    # enthalpy per volume relative to frozen at 0: H = C T + L (T>0), H = C T (T<0)
    T = np.full(n + 1, T0)
    H = Cc * T + LL
    for _ in range(nsteps):
        T[0] = -vs
        flux = kk * (T[1:] - T[:-1]) / h
        H[1:-1] += dt / h * (flux[1:] - flux[:-1])
        Ti = np.where(H < 0, H / Cc, np.where(H > LL, (H - LL) / Cc, 0.0))
        T[1:-1] = Ti[1:-1]
    # frozen front: interpolate liquid fraction
    frac = np.clip(H / LL, 0, 1)  # 0 frozen, 1 thawed (for nodes at 0 degF)
    frac[0] = 0.0
    X = float(np.sum(1.0 - frac[1:]) * h)  # integrated frozen thickness
    return {"X": Q_(X, "ft")}
