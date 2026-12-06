"""Steel roof deck checks (SDI / AISI S100 / AISI S310 style), with the manufacturer's tables
passed in by the caller.

Gravity (ASD per SDI RD / manufacturer tables):
  allowable uniform load from bending  w = Fb S / (c_M L^2),  Fb = Fy / Omega_b (1.67)
    c_M = 1/8 single span, 1/8 double span (interior support), 1/10 triple span (interior
    support) - equal spans, uniform load (beam tables, e.g. AISC Manual Table 3-23 cases 1, 29,
    and the 3-span 0.100 wL^2 coefficient).
  deflection  delta = c_D w L^4 / (E I), c_D = 5/384 (single), 0.0054 (double), 0.0069 (triple)
  end / interior reactions  single 0.5 wL; double 0.375 / 1.25 wL; triple 0.4 / 1.1 wL.
Attachment (uplift):
  pull-over  Pnov = c d'w t Fu  (AISI S100-16 J4.4.2: c = 1.5; catalogues may publish their own
  coefficient - pass it), each support fastener of a 36/n pattern carries (cover/n) x span.
Diaphragm:
  design shear phi Sn (LRFD) or Sn / Omega (ASD) from a catalogue table; strict table lookup
  and interpolation helpers that refuse to extrapolate.

Units: loads psf, spans ft, S in^3/ft, I in^4/ft, strengths plf.
"""

from __future__ import annotations

import bisect
import math

import numpy as np

from ..units import Q_, mag, q

_CONT = {
    # moment coefficient c_M (M = c_M w L^2 at the governing section), deflection coefficient
    # c_D (delta = c_D w L^4 / EI), end reaction and max interior reaction coefficients (x wL)
    "single": {"cM": 1 / 8, "cD": 5 / 384, "R_end": 0.5, "R_int": 0.0},
    "double": {"cM": 1 / 8, "cD": 0.0054, "R_end": 0.375, "R_int": 1.25},
    "triple": {"cM": 1 / 10, "cD": 0.0069, "R_end": 0.4, "R_int": 1.10},
}


def _cont(continuity):
    try:
        return _CONT[continuity]
    except KeyError as e:
        raise ValueError(f"continuity must be one of {list(_CONT)}") from e


def allowable_uniform_load(S, Fy, span, continuity="triple", omega_b=1.67) -> "Q_":
    """Allowable (ASD) total uniform load from bending: w = (Fy/Omega_b) S / (c_M L^2).
    S: governing section modulus per unit width (in^3/ft; the negative Sn over interior
    supports for continuous spans, positive Sp for a single span)."""
    c = _cont(continuity)
    Fb = q(Fy) / float(omega_b)
    w = Fb * q(S) / (c["cM"] * q(span) ** 2)
    return w.to("psf")


def deflection(w, span, E, I, continuity="triple") -> "Q_":
    """delta = c_D w L^4 / (E I), w per unit width (psf with I per ft of width)."""
    c = _cont(continuity)
    # w [psf] x 1 ft width -> plf; I [in^4/ft] x 1 ft
    wl = q(w) * Q_(1, "ft")
    Iw = q(I) * Q_(1, "ft")
    return (c["cD"] * wl * q(span) ** 4 / (q(E) * Iw)).to("inch")


def deflection_check(w, span, E, I, limit_ratio=240.0, continuity="triple", abs_limit=None) -> dict:
    """Deflection under w against span/limit_ratio (and an absolute limit if given)."""
    d = deflection(w, span, E, I, continuity)
    lim = (q(span) / float(limit_ratio)).to("inch")
    if abs_limit is not None:
        lim = min(lim, q(abs_limit).to("inch"))
    return {"delta": d, "limit": lim, "ok": d <= lim, "ratio": float((d / lim).to("").magnitude)}


def load_for_deflection(span, E, I, limit_ratio=240.0, continuity="triple") -> "Q_":
    """Uniform load giving delta = span / limit_ratio."""
    c = _cont(continuity)
    lim = q(span) / float(limit_ratio)
    wl = lim * q(E) * q(I) * Q_(1, "ft") / (c["cD"] * q(span) ** 4)
    return (wl / Q_(1, "ft")).to("psf")


def reactions(w, span, continuity="triple") -> dict:
    """Support reactions per unit width (lbf/ft) for equal spans under uniform w."""
    c = _cont(continuity)
    wl = (q(w) * q(span)).to("plf")
    return {"end": c["R_end"] * wl, "interior": c["R_int"] * wl}


def gravity_check(w_total, span, S, Fy, E, I, w_deflection=None, continuity="triple",
                  omega_b=1.67, limit_ratio=240.0, R_end_allow=None, R_int_allow=None) -> dict:
    """Combined ASD gravity check of a deck panel: bending (allowable uniform load), deflection
    under w_deflection (live/snow; default w_total) and end/interior reactions (web crippling
    capacities passed in, lb/ft of width)."""
    wa = allowable_uniform_load(S, Fy, span, continuity, omega_b)
    out = {"w_allow": wa, "bending_ratio": float((q(w_total) / wa).to("").magnitude)}
    dc = deflection_check(w_deflection if w_deflection is not None else w_total, span, E, I,
                          limit_ratio, continuity)
    out["deflection"] = dc
    R = reactions(w_total, span, continuity)
    out["reactions"] = R
    ratios = [out["bending_ratio"], dc["ratio"]]
    if R_end_allow is not None:
        out["end_ratio"] = float((R["end"] / q(R_end_allow)).to("").magnitude)
        ratios.append(out["end_ratio"])
    if R_int_allow is not None and R["interior"].magnitude > 0:
        out["interior_ratio"] = float((R["interior"] / q(R_int_allow)).to("").magnitude)
        ratios.append(out["interior_ratio"])
    out["max_ratio"] = max(ratios)
    out["ok"] = out["max_ratio"] <= 1.0
    return out


# ---- attachment / uplift ---------------------------------------------------------------------


def pullover_strength(d_head, t, Fu, coeff=1.5) -> "Q_":
    """Nominal pull-over strength Pnov = coeff d'w t Fu (AISI S100-16 Eq J4.4.2-1 with
    coeff = 1.5; use the catalogue's coefficient when it publishes one)."""
    return (float(coeff) * q(d_head) * q(t) * q(Fu)).to("lbf")


def uplift_capacity(P_fastener, n_per_cover, span, cover_width=Q_(36, "inch")) -> "Q_":
    """Uplift (psf of roof) one support line of a cover/n pattern can carry in a uniform field:
    each fastener's tributary area is (cover / n) x span."""
    trib = q(cover_width) / int(n_per_cover) * q(span)
    return (q(P_fastener) / trib).to("psf")


def uplift_check(net_uplift, P_fastener_design, n_per_cover, span, dead_resisting=Q_(0, "psf"),
                 dead_factor=0.9, cover_width=Q_(36, "inch"), end_span_factor=1.0) -> dict:
    """Uplift on the attachment: demand = |net uplift| - dead_factor x dead_resisting (LRFD
    0.9D + 1.0W style; ASD 0.6D + 0.6W - pass the factored values), against the fastener
    capacity / tributary area.  end_span_factor scales the tributary span at an interior support
    of a continuous panel (e.g. 1.1 for the 3-span interior reaction) if the criteria call for it.
    """
    dem = abs(mag(net_uplift, "psf")) - float(dead_factor) * mag(dead_resisting, "psf")
    cap = uplift_capacity(P_fastener_design, n_per_cover, q(span) * float(end_span_factor), cover_width)
    return {"demand": Q_(max(dem, 0.0), "psf"), "capacity": cap, "ok": dem <= mag(cap, "psf"),
            "ratio": max(dem, 0.0) / mag(cap, "psf")}


def min_sidelap_connectors(span, max_spacing=Q_(36, "inch")) -> int:
    """Minimum sidelap connectors per span so that no gap along the sidelap exceeds
    max_spacing, counting the support fasteners at each end of the span as end points
    (a sidelap fastener at a support is a support fastener): n = ceil(L / s) - 1."""
    n = math.ceil(mag(span, "inch") / mag(max_spacing, "inch") - 1e-9) - 1
    return max(n, 0)


# ---- diaphragm tables ------------------------------------------------------------------------


def diaphragm_design_strength(Sn, phi=None, omega=None) -> "Q_":
    """LRFD phi Sn or ASD Sn / Omega (exactly one of phi / omega)."""
    if (phi is None) == (omega is None):
        raise ValueError("give exactly one of phi or omega")
    return (q(Sn) * float(phi) if phi is not None else q(Sn) / float(omega)).to("plf")


def table_lookup(rows, **keys) -> dict:
    """Exact row match in a list of dict rows (e.g. a catalogue table read from xlsx/pdf):
    table_lookup(rows, gage=20, pattern='36/7', sidelap='SCREW-10', ns=3).  Raises if 0 or >1
    rows match."""
    hits = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} rows match {keys}")
    return hits[0]


def interp_strict(xs, ys, x) -> float:
    """Linear interpolation in a table column; raises outside [min(xs), max(xs)] (no
    extrapolation).  Returns the exact tabulated value at a tabulated x."""
    X = np.asarray(xs, float)
    Y = np.asarray(ys, float)
    order = np.argsort(X)
    X, Y = X[order], Y[order]
    xv = float(x)
    if xv < X[0] - 1e-12 or xv > X[-1] + 1e-12:
        raise ValueError(f"{xv} outside table range [{X[0]}, {X[-1]}]")
    return float(np.interp(xv, X, Y))


def interp_bilinear_strict(xs, ys, Z, x, y) -> float:
    """Bilinear interpolation in a 2-D table Z[i][j] at (xs[i], ys[j]); no extrapolation."""
    X = list(map(float, xs))
    Yv = list(map(float, ys))
    Zm = np.asarray(Z, float)
    xv, yv = float(x), float(y)
    if not (X[0] <= xv <= X[-1] and Yv[0] <= yv <= Yv[-1]):
        raise ValueError("point outside table")
    i = min(max(bisect.bisect_right(X, xv) - 1, 0), len(X) - 2)
    j = min(max(bisect.bisect_right(Yv, yv) - 1, 0), len(Yv) - 2)
    tx = (xv - X[i]) / (X[i + 1] - X[i])
    ty = (yv - Yv[j]) / (Yv[j + 1] - Yv[j])
    return float((1 - tx) * (1 - ty) * Zm[i, j] + tx * (1 - ty) * Zm[i + 1, j]
                 + (1 - tx) * ty * Zm[i, j + 1] + tx * ty * Zm[i + 1, j + 1])


def select_cheapest(rows, demand_check, cost_key="cost") -> dict:
    """Cheapest row of a catalogue for which demand_check(row) is True (e.g. capacity >= demand
    and stiffness within limits).  Raises if none qualifies."""
    ok = [r for r in rows if demand_check(r)]
    if not ok:
        raise ValueError("no catalogue entry satisfies the check")
    return min(ok, key=lambda r: r[cost_key])
