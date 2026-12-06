"""Compaction quality assurance: Proctor curve reduction, zero-air-voids, percent compaction and
moisture-window acceptance per test location, test-frequency requirements, oversize correction
and lot statistics (percent within limits).

All acceptance LIMITS (minimum percent compaction, moisture window, test frequency) come from the
governing specification and are passed in by the caller -- nothing project-specific is embedded.

Units: densities / unit weights, areas, volumes and lift thicknesses must carry units (bare
numbers raise UnitsError). Moisture contents, Gs, S, percentages and lot values are plain numbers
(a moisture content > 1 is read as percent, <= 1 as a fraction; or pass "12 percent").

References
- ASTM D698 / D1557 (laboratory compaction; dry density rho_d = rho / (1 + w)).
- ASTM D4718 (oversize-particle correction).
- Das, Principles of Geotechnical Engineering, Ch. 6: zero-air-voids
  gamma_zav = Gs gamma_w / (1 + w Gs) (S = 1); general S: Gs gamma_w / (1 + w Gs / S).
- AASHTO R 9 / FHWA quality-assurance statistics: quality index Q = (mean - LSL)/s, PWL from the
  beta-distribution estimator.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..units import Q_, q, strict
from ._common import GAMMA_W_PCF, UW, uw


def _pcf(x) -> float:
    return uw(x)


def _frac(w) -> float:
    """Moisture content: accepts a fraction (0.12), a percent quantity (12 %) or a number > 1
    taken as percent."""
    if hasattr(w, "units"):
        return float(q(w).to("").magnitude)
    w = float(w)
    if 0.6 < w <= 2.0:   # e.g. 0.8 could be 80 % (impossible for fill) or 0.8 % (dry); 1.5 likewise
        raise ValueError(f"moisture content {w} is ambiguous between fraction and percent; "
                         f"pass e.g. '{w} percent' or a fraction")
    return w / 100 if w > 1 else w


@strict(wet=UW)
def dry_density(wet, w) -> "Q_":
    """rho_d = rho / (1 + w)."""
    return Q_(_pcf(wet) / (1 + _frac(w)), "lbf/ft**3")


@strict(gamma_w=UW)
def zav_dry_density(w, Gs, S=1.0, gamma_w=None) -> "Q_":
    """Dry unit weight at water content w and degree of saturation S:
    gamma_d = Gs gamma_w / (1 + w Gs / S) (S = 1: zero-air-voids curve)."""
    gw = GAMMA_W_PCF if gamma_w is None else _pcf(gamma_w)
    return Q_(float(Gs) * gw / (1 + _frac(w) * float(Gs) / float(S)), "lbf/ft**3")


@strict(gamma_d=UW, gamma_w=UW)
def saturation(gamma_d, w, Gs, gamma_w=None) -> float:
    """S = w Gs / e, e = Gs gamma_w / gamma_d - 1. S > 1 is physically impossible."""
    gw = GAMMA_W_PCF if gamma_w is None else _pcf(gamma_w)
    e = float(Gs) * gw / _pcf(gamma_d) - 1
    if e <= 0:
        return float("inf")
    return _frac(w) * float(Gs) / e


@strict(gd_points=UW)
def proctor_fit(w_points, gd_points, order=2, include=None, Gs=None) -> dict:
    """Fit the compaction curve and locate the peak.

    order=2 (default): least-squares parabola through the selected points (the common lab
    practice; peak where d(gamma_d)/dw = 0). order=3: cubic. include: indices of points to use
    (e.g. exclude a verification point). Also reports the highest measured point (method 2) and,
    if Gs is given, the degree of saturation of every point and any point above the ZAV curve."""
    w = np.array([_frac(x) for x in w_points])
    g = np.array([_pcf(x) for x in gd_points])
    idx = list(range(len(w))) if include is None else list(include)
    c = np.polyfit(w[idx], g[idx], order)
    dc = np.polyder(c)
    roots = [r.real for r in np.roots(dc) if abs(r.imag) < 1e-12 and w[idx].min() <= r.real <= w[idx].max()]
    if not roots:
        raise ValueError("no interior maximum: points do not bracket optimum")
    wopt = max(roots, key=lambda r: np.polyval(c, r))
    gmax = float(np.polyval(c, wopt))
    if np.polyval(np.polyder(dc), wopt) >= 0:
        raise ValueError("stationary point is not a maximum")
    out = {"gamma_d_max": Q_(gmax, "lbf/ft**3"), "w_opt": wopt, "coeffs": c.tolist(),
           "measured_peak": {"gamma_d": Q_(float(g.max()), "lbf/ft**3"), "w": float(w[int(np.argmax(g))])}}
    if Gs is not None:
        S = [saturation(Q_(gi, "lbf/ft**3"), wi, Gs) for wi, gi in zip(w, g)]
        out["saturation"] = S
        out["points_above_zav"] = [i for i, s in enumerate(S) if s > 1.0]
    return out


@strict(gamma_d_field=UW, gamma_d_max=UW)
def percent_compaction(gamma_d_field, gamma_d_max) -> float:
    return 100.0 * _pcf(gamma_d_field) / _pcf(gamma_d_max)


@strict(gamma_d_field=UW, gamma_d_max=UW)
def evaluate_test(gamma_d_field, w_field, gamma_d_max, w_opt, min_pct=95.0, w_low=None,
                  w_high=None, Gs=None, test_id=None) -> dict:
    """Acceptance of ONE field density test location against BOTH criteria (when a moisture
    window is given): percent compaction >= min_pct AND w_opt + w_low <= w <= w_opt + w_high
    (w_low/w_high in percentage points, e.g. -1 and +2). Density alone never passes a location
    if a moisture window is specified.
    Flags: percent compaction > 100 % (field denser than the reference: suspect the wrong or
    out-of-date Proctor for the material placed), and field gamma_d above the ZAV curve
    (S > 1, impossible -> wrong Gs, gauge error or wrong reference)."""
    pc = percent_compaction(gamma_d_field, gamma_d_max)
    wf, wo = 100 * _frac(w_field), 100 * _frac(w_opt)
    dev = wf - wo
    dens_ok = pc >= float(min_pct) - 1e-9
    moist_ok = None
    if w_low is not None or w_high is not None:
        lo = -math.inf if w_low is None else float(w_low)
        hi = math.inf if w_high is None else float(w_high)
        moist_ok = lo - 1e-9 <= dev <= hi + 1e-9
    flags = []
    if pc > 100.0:
        flags.append("percent compaction > 100%: reference Proctor may not represent the placed material")
    if Gs is not None:
        S = saturation(gamma_d_field, w_field, Gs)
        if S > 1.0:
            flags.append(f"above zero-air-voids (S = {S:.2f}): physically impossible")
    else:
        S = None
    passed = dens_ok and (moist_ok if moist_ok is not None else True)
    return {"id": test_id, "percent_compaction": pc, "moisture_deviation_pct_points": dev,
            "density_ok": dens_ok, "moisture_ok": moist_ok, "pass": passed, "S": S, "flags": flags}


@strict(gamma_d_max=UW)
def evaluate_tests(tests, gamma_d_max, w_opt, **kw) -> dict:
    """tests: iterable of dicts {id, gamma_d, w}. Returns per-test results and a summary. No
    averaging: each location is accepted or rejected on its own."""
    rows = [evaluate_test(t["gamma_d"], t["w"], gamma_d_max, w_opt, test_id=t.get("id"), **kw)
            for t in tests]
    return {"tests": rows, "n": len(rows), "n_pass": sum(r["pass"] for r in rows),
            "n_fail_density": sum(not r["density_ok"] for r in rows),
            "n_fail_moisture": sum(r["moisture_ok"] is False for r in rows),
            "all_pass": all(r["pass"] for r in rows),
            "flagged": [r["id"] for r in rows if r["flags"]]}


@strict(area="ft**2", area_per_test="ft**2", volume="yd**3", volume_per_test="yd**3")
def required_tests(area=None, area_per_test=None, n_lifts=1, volume=None, volume_per_test=None,
                   min_per_lift=1) -> dict:
    """Minimum number of field density tests from a frequency rule, rounding UP:
    per lift = max(min_per_lift, ceil(area / area_per_test)); total = per lift x n_lifts.
    If a volume rule is also given (e.g. 1 per X cy), the larger total governs."""
    out = {}
    per_lift = None
    if area is not None:
        a = float(q(area).to("ft**2").magnitude)
        ap = float(q(area_per_test).to("ft**2").magnitude)
        per_lift = max(int(min_per_lift), math.ceil(a / ap - 1e-9))
        out["per_lift"] = per_lift
        out["total_by_area"] = per_lift * int(n_lifts)
    if volume is not None:
        v = float(q(volume).to("yd**3").magnitude)
        vp = float(q(volume_per_test).to("yd**3").magnitude)
        out["total_by_volume"] = math.ceil(v / vp - 1e-9)
    out["total_required"] = max(out.get("total_by_area", 0), out.get("total_by_volume", 0))
    return out


@strict(thickness="ft", max_lift="ft")
def lifts_required(thickness, max_lift) -> int:
    """Number of lifts for a fill thickness with a maximum lift thickness (round up)."""
    return math.ceil(float((q(thickness) / q(max_lift)).to("").magnitude) - 1e-9)


@strict(gamma_d_fine=UW)
def oversize_correction(gamma_d_fine, w_fine, P_oversize, Gm_oversize, w_oversize=0.0) -> dict:
    """ASTM D4718 correction of the laboratory maximum dry density / optimum water content for
    oversize particles (P_oversize = percent by dry mass of oversize, Gm = bulk specific gravity):
      gamma_d,corr = 100 gamma_f k / (gamma_f P_c + k P_f), k = Gm gamma_w;
      w_corr = (w_f P_f + w_c P_c)/100."""
    gf = _pcf(gamma_d_fine)
    Pc = float(P_oversize)
    Pf = 100 - Pc
    k = float(Gm_oversize) * GAMMA_W_PCF
    gd = 100 * gf * k / (gf * Pc + k * Pf)
    wc = (_frac(w_fine) * Pf + _frac(w_oversize) * Pc) / 100
    return {"gamma_d_max_corr": Q_(gd, "lbf/ft**3"), "w_opt_corr": wc}


def lot_statistics(values, LSL=None, USL=None) -> dict:
    """Mean, sample standard deviation, quality indices and percent within limits (PWL) with the
    beta-distribution estimator used by AASHTO R 9 / FHWA QA specifications:
      Q_L = (mean - LSL)/s; PWL_L = 100 [1 - I_x(n/2 - 1, n/2 - 1)],
      x = max(0, min(1, 1/2 - Q_L sqrt(n) / (2 (n - 1)))); PWL = PWL_L + PWL_U - 100."""
    from scipy.stats import beta as _beta

    v = np.asarray([float(x) for x in values], float)
    n = len(v)
    if n < 3:
        raise ValueError("need n >= 3 for PWL")
    m, s = float(v.mean()), float(v.std(ddof=1))
    a = n / 2 - 1

    def pwl(Q):
        x = min(1.0, max(0.0, 0.5 - Q * math.sqrt(n) / (2 * (n - 1))))
        return 100 * (1 - _beta.cdf(x, a, a))

    out = {"n": n, "mean": m, "std": s}
    PL = PU = 100.0
    if LSL is not None:
        out["Q_L"] = (m - float(LSL)) / s if s > 0 else math.inf
        PL = pwl(out["Q_L"]) if s > 0 else (100.0 if m >= LSL else 0.0)
        out["PWL_L"] = PL
    if USL is not None:
        out["Q_U"] = (float(USL) - m) / s if s > 0 else math.inf
        PU = pwl(out["Q_U"]) if s > 0 else (100.0 if m <= USL else 0.0)
        out["PWL_U"] = PU
    out["PWL"] = PL + PU - 100
    return out
