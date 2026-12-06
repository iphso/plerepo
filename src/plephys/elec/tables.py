"""Interpolation in tabulated engineering data passed in from a task's documents (ampacity
tables, CU tables, correction-factor tables). Nothing is embedded here.

- ``interpolate_table``: multilinear interpolation on a rectangular grid (no extrapolation).
- ``interp_linear`` / ``interp_loglog``: 1-D interpolation, linear or in log-log space (TCC curves,
  log-scaled charts).
"""

from __future__ import annotations

import math


def interp_linear(xs: list, ys: list, x: float, extrapolate=False) -> float:
    """Piecewise-linear y(x) through sorted points; outside the range raises unless
    extrapolate=True (then the end segment is extended)."""
    pts = sorted(zip(map(float, xs), map(float, ys)))
    x = float(x)
    if not extrapolate and (x < pts[0][0] - 1e-12 or x > pts[-1][0] + 1e-12):
        raise ValueError(f"x={x} outside {pts[0][0]}..{pts[-1][0]}")
    k = 0
    while k < len(pts) - 2 and x > pts[k + 1][0]:
        k += 1
    (x0, y0), (x1, y1) = pts[k], pts[k + 1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def interp_loglog(xs: list, ys: list, x: float, extrapolate=False) -> float:
    """Interpolation linear in (log x, log y): straight lines on log-log paper."""
    lx = [math.log(float(v)) for v in xs]
    ly = [math.log(float(v)) for v in ys]
    return math.exp(interp_linear(lx, ly, math.log(float(x)), extrapolate))


def interpolate_table(table: dict, **coords) -> float:
    """Multilinear interpolation in a tabulated ampacity table (e.g. NEC Table 310.60(C)(77)
    columns or a manufacturer MV table read from the task's documents).

    table: {"axes": {"rho": [60, 90, 120], "LF": [50, 75, 100]}, "values": nested lists indexed in
    the axis order} or a flat {(v1, v2, ...): ampacity} dict with "axes" names under key
    "_axes". Axes may be ascending or descending (CU tables list reflectances high to low).
    Coordinates outside an axis raise (no extrapolation). Values are returned as floats
    in the table's unit (amperes)."""
    if "axes" in table:
        names = list(table["axes"])
        grids = [list(map(float, table["axes"][n])) for n in names]
        vals = table["values"]

        def get(idx):
            v = vals
            for i in idx:
                v = v[i]
            return float(v)
    else:
        names = list(table["_axes"])
        keys = [k for k in table if k != "_axes"]
        grids = [sorted({float(k[i]) for k in keys}) for i in range(len(names))]
        lut = {tuple(float(c) for c in k): float(v) for k, v in table.items() if k != "_axes"}

        def get(idx):
            return lut[tuple(grids[a][i] for a, i in enumerate(idx))]
    pos = []
    for n, g0 in zip(names, grids):
        desc = len(g0) > 1 and g0[0] > g0[-1]
        g = g0[::-1] if desc else g0
        if n not in coords:
            raise ValueError(f"missing coordinate {n!r}")
        x = float(coords[n].magnitude if hasattr(coords[n], "magnitude") else coords[n])
        if x < g[0] - 1e-12 or x > g[-1] + 1e-12:
            raise ValueError(f"{n}={x} outside the table range {g[0]}..{g[-1]}")
        if len(g) == 1:
            pos.append((0, 0, 0.0))
            continue
        j = max(0, min(len(g) - 2, next((i for i in range(len(g) - 1) if g[i + 1] >= x), len(g) - 2)))
        t = (x - g[j]) / (g[j + 1] - g[j])
        if desc:   # map back to the caller's (descending) index order
            m = len(g) - 1
            pos.append((m - j, m - j - 1, t))
        else:
            pos.append((j, j + 1, t))
    total = 0.0
    for corner in range(2 ** len(pos)):
        w, idx = 1.0, []
        for a, (j0, j1, t) in enumerate(pos):
            bit = (corner >> a) & 1
            w *= t if bit else (1 - t)
            idx.append(j1 if bit else j0)
        if w:
            total += w * get(idx)
    return total
