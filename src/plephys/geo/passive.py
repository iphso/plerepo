"""Passive earth pressure with a curved (log-spiral) failure surface, cohesionless soil, vertical
wall, horizontal ground surface.

Planar Coulomb Kp is unconservative (too high) when the wall friction delta > ~phi/2; practice
(NAVFAC DM7.02 / UFC 3-220-20, FHWA, AASHTO 3.11.5.4) uses log-spiral values:

* ``logspiral_kp`` - Terzaghi's log-spiral + Rankine-zone trial-wedge method (Terzaghi 1943;
  Terzaghi, Peck & Mesri 1996; Das PFE Sec. "passive pressure, curved failure surface"), solved
  numerically: the spiral centre lies on the Rankine-zone boundary through the wall top, the
  spiral passes through the wall heel and joins a straight line at 45 - phi/2 (Rankine passive
  zone); moment equilibrium about the spiral centre (the frictional reaction on a log-spiral
  passes through its pole) gives Pp for each trial, minimised over the trial geometry.  This is
  the construction also used by Shields & Tolunay (1973) (they use slices; the results agree
  within a few percent).
* ``lancellotta_kp`` - Lancellotta (2002) closed-form lower-bound (horizontal component).
* ``caquot_kerisel_kp`` - reduction-factor approach of the Caquot-Kerisel chart
  (NAVFAC DM7.02 Fig. 7-5 / AASHTO Fig. 3.11.5.4-1): Kp(delta) = R(delta/phi) x Kp(delta = phi);
  both chart values are INPUTS read from the task's chart.

Kp is the total coefficient: Pp = 1/2 Kp gamma H^2 acting at delta to the wall normal
(horizontal component Kp cos delta).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ._common import deg


def _trial(phi: float, delta: float, s: float, H: float = 1.0, gamma: float = 1.0, npts: int = 400):
    """Pp for trial point C at distance s (multiples of H) along the Rankine boundary line from
    the wall top A descending at (45 - phi/2) into the backfill.  Returns (Pp, info) or None."""
    tf = math.tan(phi)
    th = math.pi / 4 - phi / 2  # Rankine passive planes at 45 - phi/2 to horizontal
    A = np.array([0.0, 0.0])
    B = np.array([0.0, -H])
    u = np.array([math.cos(th), -math.sin(th)])  # A -> C direction
    C = A + s * H * u
    # centre O on line CA extended beyond A: O = A - t u, t >= 0
    def geom(t):
        O = A - t * u
        rC = np.linalg.norm(C - O)
        rB = np.linalg.norm(B - O)
        aC = math.atan2(*(C - O)[::-1])
        aB = math.atan2(*(B - O)[::-1])
        dth = aC - aB  # sweep from B (more clockwise... ) to C
        return O, rC, rB, aC, aB, dth

    def f(t):
        O, rC, rB, aC, aB, dth = geom(t)
        return math.log(rC / rB) - dth * tf

    # the frictional reaction (at phi to the normal, opposing the outward/upward motion B -> C)
    # passes through the pole, so r grows from B to C: rC = rB exp(dth tan phi)
    ts = np.concatenate([[0.0], np.geomspace(1e-4, 200.0, 400)]) * H
    vals = [f(t) for t in ts]
    root = None
    for i in range(len(ts) - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            root = brentq(f, ts[i], ts[i + 1], xtol=1e-12)
            break
    if root is None:
        return None
    O, rC, rB, aC, aB, dth = geom(root)
    if dth < 0:
        return None
    ang = np.linspace(aB, aC, npts)
    r = rB * np.exp((ang - aB) * tf)
    spiral = np.column_stack([O[0] + r * np.cos(ang), O[1] + r * np.sin(ang)])  # B -> C
    d1 = -C[1]
    F1 = np.array([C[0], 0.0])
    poly = np.vstack([A, B, spiral[1:], F1])
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    area = 0.5 * cr.sum()
    cx = ((x + x2) * cr).sum() / (6 * area)
    cy = ((y + y2) * cr).sum() / (6 * area)
    W = gamma * abs(area)
    Kr = math.tan(math.pi / 4 + phi / 2) ** 2
    Pd = 0.5 * gamma * Kr * d1 * d1
    # moments about O (counter-clockwise +): M = (x - Ox) Fy - (y - Oy) Fx
    m = lambda px, py, fx, fy: (px - O[0]) * fy - (py - O[1]) * fx
    Mw = m(cx, cy, 0.0, -W)
    Md = m(C[0], C[1] + d1 / 3, -Pd, 0.0)
    mp = m(0.0, -2 * H / 3, math.cos(delta), -math.sin(delta))  # wall force on soil per unit Pp
    if abs(mp) < 1e-12:
        return None
    Pp = -(Mw + Md) / mp
    if not (Pp > 0) or mp <= 1e-9:  # wall force must resist rotation about the pole
        return None
    return Pp, {"W": W, "Pd": Pd, "O": O.tolist(), "C": C.tolist(), "theta": dth}


def logspiral_kp(phi, delta=0.0, return_details: bool = False):
    """Passive coefficient by Terzaghi's log-spiral trial-wedge method (vertical wall,
    horizontal backfill, c = 0), minimised numerically over the trial surface.  phi, delta in
    degrees (delta >= 0: wall friction acting downward on the passive soil - the usual case).
    Reduces to Rankine Kp = tan^2(45 + phi/2) for delta = 0."""
    f, d = math.radians(deg(phi)), math.radians(deg(delta))
    if not (0 < f < math.radians(50)):
        raise ValueError("phi must be in (0, 50) deg")
    th = math.pi / 4 - f / 2
    smax = 1.0 / math.sin(th)  # C at the wall-heel depth
    best = None
    grid = np.linspace(0.0, 3.0 * smax, 121)[1:]
    vals = []
    for s in grid:
        r = _trial(f, d, s)
        vals.append(np.inf if r is None else r[0])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(lambda s: (_trial(f, d, s) or (np.inf,))[0], bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-7})
    Pp = min(res.fun, vals[i])
    Kr = math.tan(math.pi / 4 + f / 2) ** 2
    Kp = 2 * Pp
    if not return_details:
        return Kp
    return {"Kp": Kp, "Kp_h": Kp * math.cos(d), "Kp_v": Kp * math.sin(d), "s_crit": res.x,
            "Kp_rankine": Kr}


def lancellotta_kp(phi, delta=0.0) -> dict:
    """Lancellotta (2002) analytical lower-bound passive coefficient, vertical wall, horizontal
    ground: Kp_h = cos d / (1 - sin f) [cos d + sqrt(sin^2 f - sin^2 d)] exp(2 theta tan f),
    2 theta = asin(sin d / sin f) + d.  Returns the horizontal (normal) component Kp_h and the
    total Kp = Kp_h / cos d."""
    f, d = math.radians(deg(phi)), math.radians(deg(delta))
    if d > f:
        raise ValueError("delta > phi")
    two_th = math.asin(math.sin(d) / math.sin(f)) + d
    kh = (math.cos(d) / (1 - math.sin(f)) * (math.cos(d) + math.sqrt(math.sin(f) ** 2 - math.sin(d) ** 2))
          * math.exp(two_th * math.tan(f)))
    return {"Kp_h": kh, "Kp": kh / math.cos(d)}


def caquot_kerisel_kp(Kp_delta_phi: float, R: float) -> dict:
    """Caquot-Kerisel reduction-factor approach (NAVFAC DM7.02 Fig. 7-5; AASHTO LRFD
    Fig. 3.11.5.4-1): Kp = R x Kp(delta = phi), with Kp(delta=phi) and R(delta/phi) read from
    the chart the task's documents give.  Returns Kp."""
    return {"Kp": float(R) * float(Kp_delta_phi)}
