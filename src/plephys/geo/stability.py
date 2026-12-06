"""Sliding stability of walls and gravity structures by the multiple-wedge limit-equilibrium method
of USACE EM 1110-2-2502 (Retaining and Flood Walls) and EM 1110-2-2100 (Stability
Analysis of Concrete Structures, App. B "multiple wedge analysis"), which follow ETL 1110-2-256.

Factor of safety is applied to the shear strength (EM 1110-2-2100 / EM 1110-2-2502 definition):
    FS = tau_f / tau ,  developed strength  tan(phi_d) = tan(phi)/FS ,  c_d = c/FS
and the FS is the value that brings the whole wedge system into horizontal equilibrium
(sum of interwedge force changes = 0, interwedge forces horizontal - the EM assumption).

Wedge equations (derived here; sign convention below), for each wedge i:
    N'_i = (V_i - U_i cos a_i + c_d L_i sin a_i) / (cos a_i - tan(phi_d) sin a_i)
    D_i  = N'_i (sin a_i + tan(phi_d) cos a_i) + U_i sin a_i + c_d L_i cos a_i - H_i
         = P_(i-1) - P_i   (interwedge force entering from the driving side minus leaving force)
    and sum_i D_i = 0 at the factor of safety (no external interwedge force at either end).
For a single horizontal base this is FS = ((V - U) tan phi + c L) / H.
Conventions: sliding is in +x. a_i = base angle from horizontal, POSITIVE when the base rises in
the direction of sliding (resisting / passive-side wedges), NEGATIVE when it descends (driving /
active-side wedges). V_i = all vertical load on the wedge (weight + surcharge + water above,
downward +). H_i = external horizontal load in the sliding direction (+), e.g. water pushing
the structure. U_i = uplift resultant on the wedge base (normal to the base). L_i = base length.

Required FS (EM 1110-2-2100 Table 3-2 for "normal" structures with ordinary site information):
usual 1.5, unusual 1.3, extreme 1.1; EM 1110-2-2502 (1989) used 1.5 / 1.33 for walls.  These are
defaults; take the governing values from the task's documents.
"""

from __future__ import annotations

import math
from typing import Sequence

from scipy.optimize import brentq

from ..units import Q_, require, strict
from ._common import UW, deg, uw

FS_REQUIRED_EM_1110_2_2100 = {"usual": 1.5, "unusual": 1.3, "extreme": 1.1}


def _wedge_f(w: dict, i: int) -> dict:
    g = lambda k, ref, default=0.0: (float(require(w[k], ref, f"wedges[{i}].{k}").to(
        {"lbf": "lbf", "ft": "ft", "psf": "psf"}[ref]).magnitude) if w.get(k) is not None else default)
    # forces per unit length are accepted as lbf/ft too (2-D analysis)
    def force(k):
        if w.get(k) is None:
            return 0.0
        v = require(w[k], ("lbf", "lbf/ft"), f"wedges[{i}].{k}")
        return float(v.to("lbf").magnitude) if v.dimensionality == Q_(1, "lbf").dimensionality \
            else float(v.to("lbf/ft").magnitude)
    a = deg(w.get("alpha", 0.0))
    L = g("L", "ft")
    return {"V": force("V"), "H": force("H"), "U": force("U"), "c": g("c", "psf"),
            "phi": deg(w.get("phi", 0.0)), "alpha": a, "L": L,
            "label": w.get("label", f"wedge {i + 1}")}


def _wedge_d(w: dict, FS: float):
    a = math.radians(w["alpha"])
    t = math.tan(math.radians(w["phi"])) / FS
    cd = w["c"] / FS
    den = math.cos(a) - t * math.sin(a)
    if den <= 1e-9:
        raise ValueError(f"{w['label']}: cos a - tan(phi_d) sin a <= 0 (base too steep)")
    N = (w["V"] - w["U"] * math.cos(a) + cd * w["L"] * math.sin(a)) / den
    D = N * (math.sin(a) + t * math.cos(a)) + w["U"] * math.sin(a) + cd * w["L"] * math.cos(a) - w["H"]
    return N, D


def wedge_system(wedges: Sequence[dict], FS: float) -> dict:
    """Interwedge forces of a multiple-wedge system at a trial FS (see module doc for the
    equations / sign convention).  Each wedge: V, H, U (force, or force per unit length for a
    2-D slice), L (base length), c, phi (deg), alpha (deg), label.  Wedges ordered from the
    driving end (upslope / retained side) to the resisting end.  Returns N' and D = P_in - P_out
    per wedge and the cumulative interwedge forces P_i (P_n = residual; 0 at the true FS)."""
    ws = [_wedge_f(w, i) for i, w in enumerate(wedges)]
    P, out = 0.0, []
    for w in ws:
        N, D = _wedge_d(w, float(FS))
        P = P - D  # P_i = P_(i-1) - D_i
        out.append({"label": w["label"], "N_eff": N, "D": D, "P_out": P, "N_negative": N < 0})
    return {"wedges": out, "residual": P}


def multi_wedge_fs(wedges: Sequence[dict], FS_required: float | None = None,
                   fs_bounds=(0.05, 50.0)) -> dict:
    """Factor of safety against sliding by the multiple-wedge method (EM 1110-2-2502 /
    EM 1110-2-2100 App. B): FS such that sum_i D_i(FS) = 0.  See ``wedge_system`` for the wedge
    dict.  Forces are per unit length (lbf/ft) or totals (lbf) - be consistent.
    Returns FS, per-wedge interwedge forces at FS, and ok vs FS_required.  A negative N'
    (tension on a base) is flagged; EM practice is then to drop that wedge / add a tension crack.
    """
    ws = [_wedge_f(w, i) for i, w in enumerate(wedges)]
    f = lambda F: sum(_wedge_d(w, F)[1] for w in ws)
    lo, hi = fs_bounds
    # a resisting wedge (alpha > 0) needs cos a - tan(phi)/FS sin a > 0 -> FS > tan(phi) tan(a)
    for w in ws:
        if w["alpha"] > 0:
            lo = max(lo, math.tan(math.radians(w["phi"])) * math.tan(math.radians(w["alpha"])) * (1 + 1e-6) + 1e-9)
    if f(lo) * f(hi) > 0:
        raise ValueError("no FS in bounds: the system is stable/unstable for every trial FS")
    FS = brentq(f, lo, hi, xtol=1e-12)
    sysr = wedge_system(wedges, FS)
    out = {"FS": FS, "wedges": sysr["wedges"],
           "any_tension": any(w["N_negative"] for w in sysr["wedges"])}
    if FS_required is not None:
        out["FS_required"] = float(FS_required)
        out["ok"] = FS >= float(FS_required)
    return out


@strict(V="lbf", H="lbf", U="lbf", L="ft", c="psf")
def single_plane_sliding_fs(V, H, U=Q_(0, "lbf"), L=Q_(0, "ft"), c=Q_(0, "psf"), phi=0.0,
                            alpha=0.0, FS_required=None) -> dict:
    """Single-wedge (structural wedge only) sliding FS on a plane base:
    horizontal base FS = ((V - U) tan phi + c L) / H; inclined base (alpha > 0 rising in the
    sliding direction) FS solved from the wedge equation.  Use for a structure whose driving
    and resisting earth forces are already included in H."""
    return multi_wedge_fs([{"V": V, "H": H, "U": U, "L": L, "c": c, "phi": phi, "alpha": alpha}],
                          FS_required)


def critical_wedge_angle(phi, FS: float = 1.0, side: str = "driving", beta=0.0, c_over=0.0) -> float:
    """Critical base angle of a soil wedge under horizontal ground with developed strength
    phi_d = atan(tan phi / FS) (EM 1110-2-2100 App. B): driving (active side)
    alpha = -(45 + phi_d/2); resisting (passive side) alpha = +(45 - phi_d/2), in degrees with
    the module's sign convention.  (Sloping ground / cohesion: search alpha numerically with
    ``multi_wedge_fs``.)"""
    pd = math.degrees(math.atan(math.tan(math.radians(deg(phi))) / float(FS)))
    if side == "driving":
        return -(45.0 + pd / 2.0)
    if side == "resisting":
        return 45.0 - pd / 2.0
    raise ValueError("side: driving or resisting")


@strict(H="ft", gamma=UW, surcharge="lbf/ft")
def soil_wedge(H, alpha, gamma, c=Q_(0, "psf"), phi=0.0, surcharge=Q_(0, "lbf/ft"),
               U=Q_(0, "lbf/ft"), Hx=Q_(0, "lbf/ft"), label=None) -> dict:
    """Triangular soil wedge (per unit length) of height H under a horizontal surface, base at
    angle alpha (deg, module sign convention): weight gamma H^2 / (2 tan|alpha|), base length
    H / sin|alpha|.  ``surcharge`` = total vertical surcharge resultant on the wedge top (lbf/ft).
    Returns a wedge dict for ``multi_wedge_fs``."""
    h = float(H.to("ft").magnitude)
    a = math.radians(abs(deg(alpha)))
    W = uw(gamma) * h * h / (2 * math.tan(a))
    return {"V": Q_(W, "lbf/ft") + require(surcharge, "lbf/ft", "surcharge"), "H": Hx, "U": U,
            "L": Q_(h / math.sin(a), "ft"), "c": c, "phi": phi, "alpha": deg(alpha),
            "label": label or ("driving soil wedge" if deg(alpha) < 0 else "resisting soil wedge")}
