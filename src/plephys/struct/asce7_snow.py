"""ASCE 7 roof snow loads: flat, sloped, minimum, unbalanced, drift, sliding, rain-on-snow.

Editions: ``edition="7-16"`` (ASCE/SEI 7-16 Chapter 7) or ``edition="7-22"`` (ASCE/SEI 7-22
Chapter 7). Where they differ:

=====================  ==================================  ==========================================
item                   7-16                                7-22
=====================  ==================================  ==========================================
flat roof  pf          0.7 Ce Ct Is pg   (Eq 7.3-1)        0.7 Ce Ct pg  (pg is the risk-category
                                                           specific, strength-level map value; no Is)
minimum    pm          Is pg (pg<=20) else 20 Is (7.3.4)   pg (pg<=pm,max) else pm,max (7.3.3; pm,max
                                                           by risk category, passed in)
drift height hd        0.43 lu^(1/3)(pg+10)^(1/4) - 1.5    1.5 sqrt(pg^0.74 lu^0.70 W2^1.7 / gamma)
                       (Fig 7.6-1)                         (Eq 7.6-1; W2 winter wind parameter)
windward drift width   4 x (0.75 hd)                       8 x (0.75 hd)  (rise:run 1:8)
rain-on-snow           +5 psf if 0<pg<=20 and slope<W/50   +8 psf if pg<=pm,max and slope<W/50
unbalanced W<=20 ft    leeward Is pg                       leeward pg
=====================  ==================================  ==========================================

Thermal factor Ct and exposure factor Ce are table look-ups; pass them in from the edition the
project uses (helper ``ce_table_7_16`` embeds 7-16 Table 7.3-1, which 7-22 keeps unchanged).
Snow density gamma = 0.13 pg + 14 <= 30 pcf (Eq 7.7-1) is the same in both editions.

Units: pg, pf in psf (force/area); heights in ft; gamma in pcf_f (lbf/ft^3, a unit weight).
Verification of the 7-22 items (Dec 2026; the standard's own text was not available, so these
rest on near-primary and secondary sources that reproduce it):

* hd, Eq 7.6-1, hd = 1.5 sqrt(pg^0.74 lu^0.70 W2^1.7 / gamma): form and placement of gamma
  confirmed by O'Rourke & Duntemann (members of the ASCE 7 snow subcommittee), STRUCTURE
  magazine 2021-22 "Structural Loads" columns; numerically reproduced to 0.01 ft for two
  independent worked examples: ASCE 7-22 Commentary C7.6.1 Example 1 (pg 30, lu 30, W2 0.55,
  gamma 17.9 -> hd 2.46 ft; as encoded in runtosolve/SnowDrifts.jl test/runtests.jl) and
  Prose Engineering "ASCE 7-22 snow load changes" (pg 60, lu 80, W2 0.45, gamma 21.8 ->
  hd 3.44 ft, windward 2.58 ft).
* The lu >= 20 ft floor is the 7-16 Fig 7.6-1 rule only.  ASCE 7-22 Eq 7.6-1 has no floor:
  Prose Engineering ("ASCE 7-22 snow load changes") cites Commentary C7.7 that the closed form
  "no longer needs the old 20 ft minimum lu", and runtosolve/SnowDrifts.jl applies none in
  its 7-22 branch (Eq 7.6-1 stays positive for any lu > 0, unlike the 7-16 relation).  Both
  are secondary reproductions; the 7-22 text itself was not read.  ``lu_min`` overrides.
* Windward drift: height 0.75 hd (hd from the lower-roof fetch), width "eight times the
  windward drift height" (= 6 hd) - 7-22 7.7.1 sentence as quoted on the ASCE Standards
  Exchange (collaborate.asce.org, "ASCE 7-22: is windward snow drift capped at hc?", 2024).
  Truncation at hc: the 7-22 sentence placing the hc cap reads as leeward-only; the ASCE
  thread did not settle it, and O'Rourke, Duntemann & Cocca (STRUCTURE, Feb 2025, "Roof snow
  drifts due to ground snow") state the maximum drift for either a leeward or windward step is
  a right triangle hc high and 8 hc long.  ``windward_drift`` caps at hc by default (that
  physical reading) and offers ``cap_at_hc=False`` for the literal reading.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, q

EDITIONS = ("7-16", "7-22")


def _ed(edition: str) -> str:
    e = str(edition).replace("ASCE", "").replace(" ", "").lstrip("-")
    if e not in EDITIONS:
        raise ValueError(f"edition must be one of {EDITIONS}, got {edition!r}")
    return e


# ASCE 7-16 Table 7.3-1 exposure factor Ce (unchanged in ASCE 7-22 Table 7.3-1).
_CE = {
    "B": {"fully": 0.9, "partially": 1.0, "sheltered": 1.2},
    "C": {"fully": 0.9, "partially": 1.0, "sheltered": 1.1},
    "D": {"fully": 0.8, "partially": 0.9, "sheltered": 1.0},
    "above_treeline": {"fully": 0.7, "partially": 0.8},
    "alaska_no_trees": {"fully": 0.7, "partially": 0.8},
}


def ce_table_7_16(terrain: str, exposure: str) -> float:
    """ASCE 7-16 Table 7.3-1 exposure factor Ce. terrain: 'B','C','D','above_treeline',
    'alaska_no_trees'; exposure: 'fully', 'partially', 'sheltered'."""
    try:
        return _CE[terrain][exposure]
    except KeyError as e:
        raise ValueError(f"no Ce for terrain={terrain!r}, exposure={exposure!r}") from e


def snow_density(pg) -> "Q_":
    """Snow unit weight gamma = 0.13 pg + 14 <= 30 pcf (ASCE 7-16/7-22 Eq 7.7-1), pg in psf."""
    p = mag(pg, "psf")
    if p < 0:
        raise ValueError("pg must be >= 0")
    return Q_(min(0.13 * p + 14.0, 30.0), "pcf_f")


def flat_roof_snow(pg, Ce, Ct, Is=1.0, edition="7-16") -> dict:
    """Flat roof snow load pf.

    7-16 Eq 7.3-1: pf = 0.7 Ce Ct Is pg.  7-22 Eq 7.3-1: pf = 0.7 Ce Ct pg (Is must be 1.0 or
    omitted: the 7-22 map pg is already risk-category specific).  Returns pf and the balanced
    snow depth hb = pf / gamma.
    """
    ed = _ed(edition)
    p = mag(pg, "psf")
    if ed == "7-22" and float(Is) != 1.0:
        raise ValueError("ASCE 7-22 has no snow importance factor; pass Is=1.0 (pg is per risk category)")
    pf = 0.7 * float(Ce) * float(Ct) * float(Is) * p
    gam = snow_density(pg)
    return {"pf": Q_(pf, "psf"), "gamma": gam, "hb": Q_(pf / mag(gam, "pcf_f"), "ft"),
            "equation": "0.7 Ce Ct Is pg" if ed == "7-16" else "0.7 Ce Ct pg", "edition": ed}


def minimum_snow(pg, Is=1.0, edition="7-16", pm_max=None, slope_deg=0.0, W=None) -> dict:
    """Minimum snow load for low-slope roofs.

    7-16 7.3.4: applies to monoslope/hip/gable roofs with slope < 15 deg (and curved roofs);
      pm = Is pg for pg <= 20 psf, pm = 20 Is for pg > 20 psf.
    7-22 7.3.3: pm = pg for pg <= pm,max, else pm,max; pm,max (psf) depends on risk category
      (published values 25/30/35/40 psf for RC I/II/III/IV) and must be passed in.
    Returns pm = 0 with applies=False when the slope is 15 deg or more.
    """
    ed = _ed(edition)
    p = mag(pg, "psf")
    applies = float(slope_deg) < 15.0
    if ed == "7-16":
        pm = float(Is) * p if p <= 20 else 20.0 * float(Is)
    else:
        if pm_max is None:
            raise ValueError("ASCE 7-22 minimum snow load needs pm_max (psf, by risk category)")
        cap = mag(pm_max, "psf")
        pm = p if p <= cap else cap
    return {"pm": Q_(pm if applies else 0.0, "psf"), "applies": applies, "edition": ed}


def sloped_roof_factor(slope_deg, Ct, slippery=False) -> float:
    """Roof slope factor Cs, ASCE 7-16 Fig 7.4-1 (7.4.1-7.4.3), unobstructed slippery surfaces
    only if ``slippery`` (and, for warm roofs, R >= 30 unventilated / R >= 20 ventilated).

    Cs = 1 up to a flat-limit slope, then linear to 0 at 70 deg:
      Ct <= 1.0 (warm):   slippery 5 deg,   other 30 deg
      Ct = 1.1:           slippery 10 deg,  other 37.5 deg
      Ct >= 1.2 (cold):   slippery 15 deg,  other 45 deg
    """
    s = float(slope_deg)
    if not 0 <= s <= 90:
        raise ValueError("slope must be 0..90 deg")
    ct = float(Ct)
    if ct <= 1.0:
        flat = 5.0 if slippery else 30.0
    elif ct < 1.2:
        if abs(ct - 1.1) > 1e-9:
            raise ValueError("Fig 7.4-1 has curves for Ct<=1.0, 1.1 and >=1.2 only")
        flat = 10.0 if slippery else 37.5
    else:
        flat = 15.0 if slippery else 45.0
    if s <= flat:
        return 1.0
    if s >= 70.0:
        return 0.0
    return (70.0 - s) / (70.0 - flat)


def sloped_roof_snow(pf, Cs) -> "Q_":
    """ps = Cs pf (ASCE 7-16/7-22 Eq 7.4-1)."""
    return (float(Cs) * q(pf)).to("psf")


def drift_height(pg, lu, edition="7-16", W2=None, gamma=None, lu_min=None) -> "Q_":
    """Leeward drift height hd (ft) for an upwind fetch lu.

    7-16 Fig 7.6-1: hd = 0.43 lu^(1/3) (pg + 10)^(1/4) - 1.5, lu >= 20 ft (lu < 20 -> 20).
    7-22 Eq 7.6-1: hd = 1.5 sqrt(pg^0.74 lu^0.70 W2^1.7 / gamma) (pg psf, lu ft, gamma pcf),
      W2 the winter wind parameter (0.25..0.65 typical), gamma from Eq 7.7-1 unless given.
      Verified (see module docstring): reproduces ASCE 7-22 Commentary C7.6.1 Example 1
      (hd = 2.46 ft).  No lu floor in 7-22 (C7.7 per Prose Engineering; SnowDrifts.jl) -
      lu_min defaults to 20 ft for 7-16 and 0 for 7-22; pass lu_min to override.
    Negative values are returned as 0.
    """
    ed = _ed(edition)
    if lu_min is None:
        lu_min = 20.0 if ed == "7-16" else 0.0
    lm = mag(lu_min, "ft") if hasattr(lu_min, "to") else float(lu_min)
    p, L = mag(pg, "psf"), max(mag(lu, "ft"), lm)
    if ed == "7-16":
        hd = 0.43 * L ** (1 / 3) * (p + 10.0) ** 0.25 - 1.5
    else:
        if W2 is None:
            raise ValueError("ASCE 7-22 drift height needs the winter wind parameter W2")
        w2 = float(W2)
        if not 0 < w2 <= 1:
            raise ValueError("W2 is a fraction of time, 0 < W2 <= 1")
        g = mag(gamma, "pcf_f") if gamma is not None else mag(snow_density(pg), "pcf_f")
        hd = 1.5 * math.sqrt(p**0.74 * L**0.70 * w2**1.7 / g)
    return Q_(max(hd, 0.0), "ft")


def drift_shape(h_drift, hc, gamma, run_per_rise=4.0, cap_factor=8.0) -> dict:
    """Triangular drift surcharge from a drift height and the clear height hc above balanced snow.

    ASCE 7-16 7.7.1: if h_drift <= hc: peak pd = h_drift gamma, width w = 4 h_drift.
    If h_drift > hc: peak pd = hc gamma, w = 4 h_drift^2 / hc <= 8 hc (same cross-sectional area,
    truncated).  ``run_per_rise`` = 4 (leeward, and 7-16 windward on 0.75 hd); 8 for the 7-22
    windward drift.  ``cap_factor`` is the 8 hc cap of 7.7.1.
    Returns peak surcharge pd (psf, over and above balanced), width w, height, truncated flag.
    hc <= 0 means no drift can form (returns zero).
    """
    hd, c, g = mag(h_drift, "ft"), mag(hc, "ft"), mag(gamma, "pcf_f")
    r = float(run_per_rise)
    if c <= 0 or hd <= 0:
        return {"pd": Q_(0.0, "psf"), "w": Q_(0.0, "ft"), "h": Q_(0.0, "ft"), "truncated": False}
    if hd <= c:
        h, w, trunc = hd, r * hd, False
    else:
        h, w, trunc = c, min(r * hd**2 / c, float(cap_factor) * c), True
    return {"pd": Q_(h * g, "psf"), "w": Q_(w, "ft"), "h": Q_(h, "ft"), "truncated": trunc}


def leeward_drift(pg, lu_upper, hc, edition="7-16", W2=None, gamma=None) -> dict:
    """Leeward drift at a roof step / against an obstruction: hd from the upper (source) roof
    fetch lu_upper, shape by drift_shape with run 4 (ASCE 7-16 7.7.1, 7-22 7.7.1)."""
    g = q(gamma) if gamma is not None else snow_density(pg)
    hd = drift_height(pg, lu_upper, edition, W2, g)
    out = drift_shape(hd, hc, g, 4.0)
    out.update({"hd": hd, "gamma": g, "type": "leeward"})
    return out


def windward_drift(pg, lu_lower, hc, edition="7-16", W2=None, gamma=None, cap_at_hc=True) -> dict:
    """Windward drift (7.7.1): height 0.75 hd with hd from the LOWER roof fetch lu_lower.

    7-16: width 4 x (0.75 hd) = 3 hd (rise:run 1:4); truncated at hc with the area-preserving
      rule w = 4 h^2/hc <= 8 hc (same as leeward).
    7-22: width "eight times the windward drift height" = 6 hd (rise:run 1:8).  With
      ``cap_at_hc`` (default) a drift taller than hc is truncated to height hc; the
      area-preserving width 8 h^2/hc always exceeds 8 hc there, so the result is the hc x 8 hc
      right triangle that O'Rourke, Duntemann & Cocca (STRUCTURE, Feb 2025) give as the
      maximum drift for leeward or windward steps.  ``cap_at_hc=False`` follows the literal
      7-22 wording (hc limit stated in the leeward sentence only): h = 0.75 hd, w = 6 hd.
      The 7-22 text on this point is ambiguous (ASCE Standards Exchange thread, 2024).
    """
    ed = _ed(edition)
    g = q(gamma) if gamma is not None else snow_density(pg)
    hd = drift_height(pg, lu_lower, ed, W2, g)
    run = 4.0 if ed == "7-16" else 8.0
    if cap_at_hc or ed == "7-16":
        out = drift_shape(0.75 * hd, hc, g, run)
    else:
        h = 0.75 * mag(hd, "ft")
        out = {"pd": Q_(h * mag(g, "pcf_f"), "psf"), "w": Q_(run * h, "ft"), "h": Q_(h, "ft"),
               "truncated": False}
    out.update({"hd": hd, "gamma": g, "type": "windward", "cap_at_hc": bool(cap_at_hc or ed == "7-16")})
    return out


def governing_drift(pg, lu_upper, lu_lower, hc, edition="7-16", W2=None, gamma=None) -> dict:
    """Larger of the leeward and windward drifts at a step (7.7.1: 'the larger of the two')."""
    lee = leeward_drift(pg, lu_upper, hc, edition, W2, gamma)
    wind = windward_drift(pg, lu_lower, hc, edition, W2, gamma)
    gov = lee if mag(lee["pd"], "psf") >= mag(wind["pd"], "psf") else wind
    return {"governing": gov["type"], "pd": gov["pd"], "w": gov["w"], "leeward": lee, "windward": wind}


def drift_surcharge_at(distance, pd, w) -> "Q_":
    """Surcharge (over balanced) at a distance from the face of a triangular drift of peak pd
    and width w: pd (1 - x/w) for 0 <= x <= w, else 0."""
    x, W = mag(distance, "ft"), mag(w, "ft")
    if x < 0:
        raise ValueError("distance from face must be >= 0")
    if W <= 0 or x >= W:
        return Q_(0.0, "psf")
    return (q(pd) * (1 - x / W)).to("psf")


def clear_height(h_obstruction, pf, gamma) -> "Q_":
    """hc = h - hb, hb = pf / gamma (ASCE 7 7.7.1). Drifts need not be considered where
    hc / hb < 0.2 (7.7.1) - see ``drift_required``."""
    hb = mag(pf, "psf") / mag(gamma, "pcf_f")
    return Q_(mag(h_obstruction, "ft") - hb, "ft")


def drift_required(h_obstruction, pf, gamma) -> dict:
    """7.7.1: drift loads not required where hc/hb < 0.2. 7.8 (projections): parapets and
    projections < 15 ft long need not be designed for drift (caller checks length)."""
    hb = mag(pf, "psf") / mag(gamma, "pcf_f")
    hc = mag(h_obstruction, "ft") - hb
    ratio = hc / hb if hb > 0 else math.inf
    return {"hb": Q_(hb, "ft"), "hc": Q_(hc, "ft"), "hc_over_hb": ratio, "required": ratio >= 0.2}


def unbalanced_gable(pg, ps, W, slope_rise_per_12, Is=1.0, edition="7-16", W2=None,
                     simply_supported_prismatic=False, gamma=None) -> dict:
    """Unbalanced snow for hip and gable roofs (ASCE 7-16 7.6.1 / Fig 7.6-2; 7-22 7.6.1).

    Not required for slope > 7 on 12 or < 1/2 on 12 (2.38 deg).
    W <= 20 ft with simply supported prismatic members spanning ridge to eave: windward 0,
      leeward uniform Is pg (7-16) / pg (7-22).
    Otherwise: windward 0.3 ps; leeward ps plus a rectangular surcharge hd gamma / sqrt(S)
      extending 8 sqrt(S) hd / 3 from the ridge, hd computed with lu = W, S = 12 / rise.
    """
    ed = _ed(edition)
    rise = float(slope_rise_per_12)
    if rise > 7.0 or rise < 0.5:
        return {"required": False}
    Wf = mag(W, "ft")
    if Wf <= 20.0 and simply_supported_prismatic:
        lee = float(Is) * mag(pg, "psf") if ed == "7-16" else mag(pg, "psf")
        return {"required": True, "windward": Q_(0.0, "psf"), "leeward_uniform": Q_(lee, "psf"),
                "case": "W<=20 ft"}
    g = q(gamma) if gamma is not None else snow_density(pg)
    hd = mag(drift_height(pg, W, ed, W2, g), "ft")
    S = 12.0 / rise
    return {"required": True, "windward": (0.3 * q(ps)).to("psf"), "leeward_base": q(ps).to("psf"),
            "surcharge": Q_(hd * mag(g, "pcf_f") / math.sqrt(S), "psf"),
            "surcharge_width": Q_(8 * math.sqrt(S) * hd / 3, "ft"), "hd": Q_(hd, "ft"), "S": S,
            "case": "general"}


def sliding_snow(pf, W_upper, lower_roof_width=None, height_difference=None, gamma=None) -> dict:
    """Sliding snow onto a lower roof (ASCE 7-16 7.9, same in 7-22).

    Load per unit length of eave = 0.4 pf W (W = horizontal distance eave to ridge of the
    upper roof), spread uniformly over 15 ft from the upper roof eave; if the lower roof is
    narrower than 15 ft the load is reduced proportionally (spread over the lower roof width).
    Sliding + balanced load on the lower roof is capped by the snow depth available (height
    difference x gamma) when both height_difference and gamma are given.
    pf here is the UPPER roof flat snow load.
    """
    line = 0.4 * mag(pf, "psf") * mag(W_upper, "ft")  # lbf/ft
    spread = 15.0
    total = line
    if lower_roof_width is not None and mag(lower_roof_width, "ft") < 15.0:
        spread = mag(lower_roof_width, "ft")
        total = line * spread / 15.0
    psl = total / spread
    out = {"line_load": Q_(total, "plf"), "spread": Q_(spread, "ft"), "p_sliding": Q_(psl, "psf")}
    if height_difference is not None and gamma is not None:
        out["cap_total_psf"] = Q_(mag(height_difference, "ft") * mag(gamma, "pcf_f"), "psf")
    return out


def rain_on_snow(pg, slope_deg, W, edition="7-16", pm_max=None) -> dict:
    """Rain-on-snow surcharge (applied to the balanced load only, not with drift/sliding/
    unbalanced/minimum loads).

    7-16 7.10: +5 psf when 0 < pg <= 20 psf and slope (deg) < W/50 (W in ft).
    7-22 7.10: +8 psf when pg <= pm,max and slope < W/50.
    """
    ed = _ed(edition)
    p = mag(pg, "psf")
    slope_ok = float(slope_deg) < mag(W, "ft") / 50.0
    if ed == "7-16":
        applies = 0 < p <= 20 and slope_ok
        add = 5.0
    else:
        if pm_max is None:
            raise ValueError("ASCE 7-22 rain-on-snow needs pm_max (psf)")
        applies = 0 < p <= mag(pm_max, "psf") and slope_ok
        add = 8.0
    return {"applies": applies, "surcharge": Q_(add if applies else 0.0, "psf")}


def design_roof_snow(pg, Ce, Ct, Is=1.0, edition="7-16", slope_deg=0.0, W=None, slippery=False,
                     pm_max=None) -> dict:
    """Balanced design snow for a roof: ps = Cs pf, compared with the minimum pm (low slope),
    plus rain-on-snow when W is given. Returns every intermediate and which governs."""
    ed = _ed(edition)
    f = flat_roof_snow(pg, Ce, Ct, Is, ed)
    Cs = sloped_roof_factor(slope_deg, Ct, slippery)
    ps = sloped_roof_snow(f["pf"], Cs)
    pm = minimum_snow(pg, Is, ed, pm_max, slope_deg)["pm"]
    ros = rain_on_snow(pg, slope_deg, W, ed, pm_max) if W is not None else {"applies": False,
                                                                           "surcharge": Q_(0, "psf")}
    balanced = ps + ros["surcharge"]
    gov = "ps = Cs pf" + (" + rain-on-snow" if ros["applies"] else "")
    design = balanced
    if mag(pm, "psf") > mag(balanced, "psf"):
        design, gov = pm, "minimum pm"
    return {"pf": f["pf"], "Cs": Cs, "ps": ps, "pm": pm, "rain_on_snow": ros["surcharge"],
            "design": design.to("psf"), "governs": gov, "gamma": f["gamma"], "hb": f["hb"]}
