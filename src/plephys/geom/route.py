"""Orthogonal service routing: Hanan-grid A*, multi-terminal trees, MST, rectilinear Steiner
heuristic and trunk-and-branch layouts for serving parallel rows.

Method
- Obstacles are axis-aligned boxes, inflated by the service half-size plus clearance (so the
  centreline may run along an inflated face: the service then just touches the obstacle, which a
  tolerance-based clash check accepts).
- Routing graph: the Hanan grid of all inflated obstacle faces, the terminals, the bounds and any
  extra lines / elevation levels. Among axis-parallel box obstacles a shortest rectilinear path
  always exists on this grid (Hanan 1966; de Rezende, Lee & Wu 1989 for paths among
  rectangles), so A* on it returns an exact shortest orthogonal route; it is the orthogonal
  visibility graph with collinear nodes kept.
- A* state = (node, travel direction) so each change of direction costs ``bend_penalty``
  (length units) and each vertical move between levels costs ``level_change_penalty`` on top
  of its length. Heuristic: Manhattan distance (admissible).
- Elevation layers: if ``levels`` is given, horizontal travel happens only at those z values
  (one per service tier); vertical risers are allowed anywhere that is free.
- Trees: route_tree grows an obstacle-avoiding rectilinear Steiner tree by repeatedly
  connecting the nearest remaining terminal to ANY node of the tree built so far (multi-source
  A*; Prim-like sequential heuristic, cf. Kahng & Robins 1995 ch. 3).
- No-obstacle trees: Manhattan MST (Prim) and iterated 1-Steiner on the Hanan grid
  (Kahng & Robins 1992), MST <= 1.5 x optimal rectilinear Steiner (Hwang 1976).

Coordinates are plain numbers in ``unit``; lengths returned as quantities.
"""

from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from ..units import Q_
from ._common import L, Lopt, length_unit


def _lines(vals, lo, hi, snap):
    v = sorted(set(float(x) for x in vals if lo - 1e-12 <= x <= hi + 1e-12))
    out = []
    for x in v:
        if not out or x - out[-1] > snap:
            out.append(x)
    return np.array(out)


class _Grid:
    def __init__(self, axes, boxes, levels, dims):
        self.axes = axes
        self.dims = dims
        self.shape = tuple(len(a) for a in axes)
        self.blocked = np.zeros(self.shape, bool)
        # edge_blocked[d][idx] blocks the edge from idx to idx+e_d
        self.eblocked = [np.zeros(self.shape, bool) for _ in range(dims)]
        for lo, hi in boxes:
            sl_in, sl_edge = [], []
            for d in range(dims):
                a = axes[d]
                i0 = np.searchsorted(a, lo[d], side="right")   # first strictly > lo
                i1 = np.searchsorted(a, hi[d], side="left")    # first >= hi
                sl_in.append(slice(i0, i1))
                # edges [a_i, a_i+1] inside [lo, hi]: a_i >= lo and a_{i+1} <= hi
                j0 = np.searchsorted(a, lo[d], side="left")
                j1 = np.searchsorted(a, hi[d], side="right") - 1  # last index with a <= hi
                sl_edge.append(slice(j0, max(j0, j1)))
            self.blocked[tuple(sl_in)] = True
            for d in range(dims):
                s = list(sl_in)
                s[d] = sl_edge[d]
                self.eblocked[d][tuple(s)] = True
        self.hlevels = None
        if levels is not None and dims == 3:
            zs = axes[2]
            self.hlevels = np.zeros(len(zs), bool)
            for z in levels:
                k = int(np.argmin(np.abs(zs - z)))
                if abs(zs[k] - z) < 1e-9:
                    self.hlevels[k] = True

    def index(self, p):
        idx = []
        for d in range(self.dims):
            a = self.axes[d]
            k = int(np.argmin(np.abs(a - p[d])))
            if abs(a[k] - p[d]) > 1e-6 * max(1.0, abs(p[d])):
                raise ValueError(f"point {p} not on routing grid")
            idx.append(k)
        return tuple(idx)

    def coord(self, idx):
        return tuple(float(self.axes[d][idx[d]]) for d in range(self.dims))

    def _finalize(self):
        """Flatten lookup tables to Python sequences (fast scalar access in the A* loop)."""
        if getattr(self, "_fb", None) is not None:
            return
        self._fb = self.blocked.ravel().tolist()
        self._fe = [e.ravel().tolist() for e in self.eblocked]
        self._st = [int(np.prod(self.shape[d + 1:])) for d in range(self.dims)]
        self._ax = [a.tolist() for a in self.axes]
        self._hl = None if self.hlevels is None else self.hlevels.tolist()

    def neighbours(self, idx):
        self._finalize()
        st, fb, fe, ax, shp = self._st, self._fb, self._fe, self._ax, self.shape
        flat = sum(i * s for i, s in zip(idx, st))
        hl = self._hl
        for d in range(self.dims):
            if hl is not None and d < 2 and not hl[idx[2]]:
                continue
            i = idx[d]
            a = ax[d]
            if i + 1 < shp[d] and not fe[d][flat] and not fb[flat + st[d]]:
                nb = idx[:d] + (i + 1,) + idx[d + 1:]
                yield nb, d * 2 + 1, a[i + 1] - a[i]
            if i > 0 and not fe[d][flat - st[d]] and not fb[flat - st[d]]:
                nb = idx[:d] + (i - 1,) + idx[d + 1:]
                yield nb, d * 2, a[i] - a[i - 1]


def _prep(points, obstacles, unit, inflate, clearance, bounds, levels, extra_lines):
    dims = len(points[0])
    if dims not in (2, 3):
        raise ValueError("points must be [x, y] or [x, y, z]")
    c = Lopt(clearance, unit, "clearance") or 0.0
    if inflate is None:
        infl = [0.0] * dims
    elif isinstance(inflate, (list, tuple)):
        infl = [L(v, unit, "inflate") for v in inflate][:dims]
    else:
        infl = [L(inflate, unit, "inflate")] * dims
    infl = [v + c for v in infl]
    boxes = []
    for ob in obstacles:
        o = ob["box"] if isinstance(ob, dict) else ob
        lo = np.array(o[:dims], float) - infl
        hi = np.array(o[len(o) // 2:len(o) // 2 + dims], float) + infl
        boxes.append((lo, hi))
    pts = np.array(points, float)
    if bounds is None:
        allc = [pts] + [np.vstack([b[0], b[1]]) for b in boxes]
        allc = np.vstack(allc)
        pad = max(1.0, float(np.ptp(allc, axis=0).max()) * 0.05)
        blo, bhi = allc.min(0) - pad, allc.max(0) + pad
    else:
        blo, bhi = np.array(bounds[:dims], float), np.array(bounds[dims:2 * dims], float)
    for p in pts:
        for b in boxes:
            if np.all(p > b[0] + 1e-9) and np.all(p < b[1] - 1e-9):
                raise ValueError(f"terminal {p.tolist()} lies inside an (inflated) obstacle {b[0].tolist()}..{b[1].tolist()}")
    axes = []
    for d in range(dims):
        vals = [blo[d], bhi[d]] + list(pts[:, d])
        for lo, hi in boxes:
            vals += [lo[d], hi[d]]
        if extra_lines and d < len(extra_lines) and extra_lines[d]:
            vals += list(extra_lines[d])
        if d == 2 and levels is not None:
            vals += list(levels)
        axes.append(_lines(vals, blo[d], bhi[d], 1e-9))
    return _Grid(axes, boxes, levels, dims)


def _astar(grid, sources, goal_set, goal_pt, bend_penalty, level_penalty):
    """Multi-source A*; returns list of grid indices from a source to a goal."""
    dims = grid.dims

    grid._finalize()
    ax = grid._ax
    if goal_pt is None:
        def h(idx):
            return 0.0
    elif dims == 3:
        gx, gy, gz = goal_pt
        def h(idx):
            return abs(ax[0][idx[0]] - gx) + abs(ax[1][idx[1]] - gy) + abs(ax[2][idx[2]] - gz)
    else:
        gx, gy = goal_pt
        def h(idx):
            return abs(ax[0][idx[0]] - gx) + abs(ax[1][idx[1]] - gy)

    cnt = itertools.count()
    openh = []
    best = {}
    parent = {}
    for s in sources:
        st = (s, -1)
        best[st] = 0.0
        parent[st] = None
        heapq.heappush(openh, (h(s), 0.0, next(cnt), 0.0, st))
    while openh:
        f, _, _, g, st = heapq.heappop(openh)
        if g > best.get(st, math.inf) + 1e-12:
            continue
        node, dirn = st
        if node in goal_set:
            path = []
            while st is not None:
                path.append(st[0])
                st = parent[st]
            return path[::-1], g
        for nb, nd, ln in grid.neighbours(node):
            cost = ln
            if dirn >= 0 and nd != dirn and bend_penalty:
                cost += bend_penalty
            if dims == 3 and nd // 2 == 2 and level_penalty and dirn // 2 != 2:
                cost += level_penalty  # once per riser (entering vertical travel)
            ng = g + cost
            ns = (nb, nd if (bend_penalty or level_penalty) else -1)
            if ng < best.get(ns, math.inf) - 1e-12:
                best[ns] = ng
                parent[ns] = st
                heapq.heappush(openh, (ng + h(nb), -ng, next(cnt), ng, ns))  # ties: deepest first
    return None, math.inf


def _compress(coords):
    if len(coords) <= 2:
        return [list(c) for c in coords]
    out = [coords[0]]
    for i in range(1, len(coords) - 1):
        a, b, c = np.array(out[-1]), np.array(coords[i]), np.array(coords[i + 1])
        d1, d2 = b - a, c - b
        if np.linalg.norm(np.cross(d1, d2) if len(a) == 3 else [d1[0] * d2[1] - d1[1] * d2[0]]) < 1e-12 and d1 @ d2 > 0:
            continue
        out.append(coords[i])
    out.append(coords[-1])
    return [list(map(float, c)) for c in out]


def _poly_len(pts):
    return float(sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)))


def orthogonal_route(start: list, goal: list, obstacles: list, unit: str, inflate=None,
                     clearance=0, bounds: list | None = None, levels: list | None = None,
                     bend_penalty=0, level_change_penalty=0, extra_lines: list | None = None) -> dict:
    """Shortest axis-aligned route from start to goal avoiding box obstacles (2D or 3D).

    start, goal: [x, y] or [x, y, z] in ``unit``.
    obstacles: boxes [xmin, ymin, (zmin,) xmax, ymax, (zmax)] or {"box": [...], ...}.
    inflate: service half-size added to every obstacle, a length or per-axis list
      (e.g. ["150 mm", "150 mm", "50 mm"] for a 300 x 100 tray); clearance: extra length.
    bounds: [xmin, ymin, (zmin,) xmax, ymax, (zmax)] routing volume (default: everything + 5 %).
    levels: allowed z values for horizontal runs (service tiers); risers anywhere free.
    bend_penalty / level_change_penalty: extra cost per direction change / per riser (each
      start of vertical travel), as lengths (e.g. "500 mm" to prefer fewer fittings).
    extra_lines: optional per-axis lists of additional grid coordinates.
    Returns {"points": corner polyline, "length": Q, "bends": n, "segments": [[p0, p1], ...]}.
    Raises ValueError if no route exists."""
    u = length_unit(unit)
    grid = _prep([start, goal], obstacles, u, inflate, clearance, bounds, levels, extra_lines)
    bp = Lopt(bend_penalty, u, "bend_penalty") or 0.0
    lp = Lopt(level_change_penalty, u, "level_change_penalty") or 0.0
    s, g = grid.index(start), grid.index(goal)
    path, _ = _astar(grid, [s], {g}, grid.coord(g), bp, lp)
    if path is None:
        raise ValueError("no obstacle-free orthogonal route between start and goal")
    pts = _compress([grid.coord(i) for i in path])
    return {"points": pts, "length": Q_(_poly_len(pts), u), "bends": max(0, len(pts) - 2),
            "segments": [[pts[i], pts[i + 1]] for i in range(len(pts) - 1)]}


def route_tree(terminals: list, obstacles: list, unit: str, root: int = 0, inflate=None,
               clearance=0, bounds: list | None = None, levels: list | None = None,
               bend_penalty=0, level_change_penalty=0, extra_lines: list | None = None) -> dict:
    """Obstacle-avoiding rectilinear Steiner tree connecting all terminals (e.g. a service
    entry and one drop point per row / per unit), grown from terminals[root].

    Each step connects the terminal cheapest to reach from ANY point of the current tree
    (multi-source A*), so branches tee off existing runs. Arguments as in orthogonal_route.
    Returns {"branches": [{"terminal": i, "points": [...]}], "segments": [[p0,p1],...],
    "length": Q (total, shared runs counted once), "order": [terminal indices]}."""
    u = length_unit(unit)
    grid = _prep(terminals, obstacles, u, inflate, clearance, bounds, levels, extra_lines)
    bp = Lopt(bend_penalty, u, "bend_penalty") or 0.0
    lp = Lopt(level_change_penalty, u, "level_change_penalty") or 0.0
    tidx = [grid.index(t) for t in terminals]
    tree_nodes = {tidx[root]}
    remaining = set(range(len(terminals))) - {root}
    remaining = {i for i in remaining if tidx[i] not in tree_nodes}
    branches, order, edges = [], [root], set()
    while remaining:
        goals = {tidx[i]: i for i in remaining}
        path, _ = _astar(grid, list(tree_nodes), set(goals), None, bp, lp)
        if path is None:
            raise ValueError(f"terminals {sorted(remaining)} cannot be reached")
        reached = goals[path[-1]]
        for a, b in zip(path, path[1:]):
            edges.add((min(a, b), max(a, b)))
        tree_nodes.update(path)
        done = {i for i in remaining if tidx[i] in tree_nodes}
        remaining -= done
        order.append(reached)
        pts = _compress([grid.coord(i) for i in path])
        branches.append({"terminal": reached, "points": pts})
    total = sum(math.dist(grid.coord(a), grid.coord(b)) for a, b in edges)
    segs = [[p["points"][k], p["points"][k + 1]] for p in branches for k in range(len(p["points"]) - 1)]
    return {"branches": branches, "segments": segs, "length": Q_(total, u), "order": order}


def polyline_length(points: list, unit: str) -> dict:
    """Length of a polyline [[x,y(,z)],...] and its split into x / y / z travel."""
    u = length_unit(unit)
    p = np.array(points, float)
    d = np.abs(np.diff(p, axis=0))
    out = {"length": Q_(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), u)}
    for k, ax in enumerate("xyz"[:p.shape[1]]):
        out[ax] = Q_(float(d[:, k].sum()), u)
    return out


def segments_length(segments: list, unit: str, z_split=None) -> dict:
    """Total length of segments [[p0, p1], ...]; with z_split (a z value, e.g. finished floor)
    also the length below / above it (segments crossing it are split proportionally)."""
    u = length_unit(unit)
    tot = below = 0.0
    zs = Lopt(z_split, u, "z_split") if z_split is not None else None
    for a, b in segments:
        a, b = np.array(a, float), np.array(b, float)
        ln = float(np.linalg.norm(b - a))
        tot += ln
        if zs is not None and len(a) == 3:
            za, zb = a[2], b[2]
            if max(za, zb) <= zs:
                below += ln
            elif min(za, zb) < zs:
                below += ln * (zs - min(za, zb)) / abs(zb - za)
    out = {"length": Q_(tot, u)}
    if zs is not None:
        out["below"] = Q_(below, u)
        out["above"] = Q_(tot - below, u)
    return out


def _metric(a, b, metric):
    if metric == "manhattan":
        return float(np.abs(np.subtract(a, b)).sum())
    return float(math.dist(a, b))


def minimum_spanning_tree(points: list, unit: str, metric: str = "manhattan") -> dict:
    """Minimum spanning tree of points (Prim, O(n^2)); metric "manhattan" or "euclidean".

    Returns {"edges": [[i, j], ...], "length": Q}."""
    u = length_unit(unit)
    n = len(points)
    if n < 2:
        return {"edges": [], "length": Q_(0.0, u)}
    P = np.array(points, float)
    if metric == "manhattan":
        D = np.abs(P[:, None, :] - P[None, :, :]).sum(-1)
    elif metric == "euclidean":
        D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    else:
        raise ValueError("metric must be 'manhattan' or 'euclidean'")
    inT = np.zeros(n, bool)
    inT[0] = True
    best = D[0].copy()
    par = np.zeros(n, int)
    edges = []
    total = 0.0
    for _ in range(n - 1):
        cand = np.where(inT, np.inf, best)
        j = int(cand.argmin())
        edges.append([int(par[j]), j])
        total += float(D[par[j], j])
        inT[j] = True
        upd = D[j] < best
        best = np.where(upd, D[j], best)
        par = np.where(upd, j, par)
    return {"edges": edges, "length": Q_(total, u)}


def _mst_len(P):
    D = np.abs(P[:, None, :] - P[None, :, :]).sum(-1)
    n = len(P)
    inT = np.zeros(n, bool)
    inT[0] = True
    best = D[0].copy()
    tot = 0.0
    for _ in range(n - 1):
        cand = np.where(inT, np.inf, best)
        j = int(cand.argmin())
        tot += cand[j]
        inT[j] = True
        best = np.minimum(best, D[j])
    return tot


def rectilinear_steiner_tree(points: list, unit: str, max_steiner: int | None = None) -> dict:
    """Rectilinear Steiner tree (no obstacles, 2D) by iterated 1-Steiner on the Hanan grid
    (Kahng & Robins 1992): repeatedly add the Hanan point that most reduces the Manhattan MST.

    Returns {"steiner_points": [...], "edges": [[i, j], ...] over points + steiner points,
    "segments": axis-aligned [[p0, p1], ...] (each edge as an L: x first, then y),
    "length": Q, "mst_length": Q (terminals only)}."""
    u = length_unit(unit)
    T = np.array(points, float)[:, :2]
    xs, ys = sorted(set(T[:, 0])), sorted(set(T[:, 1]))
    cur = T.copy()
    base = _mst_len(cur)
    mst0 = base
    steiner = []
    limit = max_steiner if max_steiner is not None else len(T)
    existing = {tuple(p) for p in cur}
    while len(steiner) < limit:
        best_gain, best_p = 1e-9, None
        for x in xs:
            for y in ys:
                if (x, y) in existing:
                    continue
                g = base - _mst_len(np.vstack([cur, [x, y]]))
                if g > best_gain:
                    best_gain, best_p = g, (x, y)
        if best_p is None:
            break
        cur = np.vstack([cur, best_p])
        existing.add(best_p)
        steiner.append(list(best_p))
        base -= best_gain
        # drop Steiner points of degree <= 2 that no longer help
        changed = True
        while changed:
            changed = False
            for k in range(len(T), len(cur)):
                trial = np.delete(cur, k, axis=0)
                if _mst_len(trial) <= base + 1e-9:
                    cur = trial
                    base = _mst_len(cur)
                    changed = True
                    break
        steiner = [list(map(float, p)) for p in cur[len(T):]]
    m = minimum_spanning_tree(cur.tolist(), u)
    segs = []
    for i, j in m["edges"]:
        a, b = cur[i], cur[j]
        c = [float(b[0]), float(a[1])]
        if a[0] != b[0]:
            segs.append([[float(a[0]), float(a[1])], c])
        if a[1] != b[1]:
            segs.append([c, [float(b[0]), float(b[1])]])
    return {"steiner_points": steiner, "edges": m["edges"], "segments": segs,
            "length": m["length"], "mst_length": Q_(mst0, u)}


def trunk_and_branch(rows: list, unit: str, entry: list | None = None, coverage: float = 0.8,
                     trunk_at: float | None = None, row_axis: str = "x") -> dict:
    """Trunk-and-branch layout serving parallel rows: one straight trunk across the rows plus a
    branch along each row covering at least ``coverage`` of its length, optionally fed from an
    entry point. No obstacles (check the result with clash / orthogonal_route).

    rows: [{"id": "R1", "start": [x, y], "end": [x, y], "offset": d?}, ...] row centrelines,
      all parallel to ``row_axis`` ("x" or "y"); optional per-row "offset" moves the branch
      sideways (e.g. over the hot aisle) in ``unit``.
    entry: [x, y] service entry; connected to the trunk by an L (along rows, then along trunk).
    trunk_at: force the trunk's along-row coordinate; default the optimum.
    Cost (piecewise-linear convex in the trunk position t, so the optimum lies on a row end or the
    entry): sum_i [coverage*L_i + dist(t, [a_i, b_i])] + |t - entry_along| + trunk span.
    Returns {"trunk": [p0, p1], "branches": {id: [p0, p1]}, "feeder": [[p0,p1],...],
    "segments": [...], "length": Q, "trunk_at": t}."""
    u = length_unit(unit)
    ax = 0 if row_axis == "x" else 1
    cx = 1 - ax
    R = []
    for r in rows:
        s, e = list(map(float, r["start"])), list(map(float, r["end"]))
        if abs(s[cx] - e[cx]) > 1e-9:
            raise ValueError(f"row {r.get('id')} is not parallel to {row_axis}")
        a, b = sorted([s[ax], e[ax]])
        R.append((r.get("id", f"row{len(R) + 1}"), a, b, s[cx] + float(r.get("offset", 0.0))))

    def cost(t):
        c = 0.0
        for _, a, b, _ in R:
            c += coverage * (b - a) + max(0.0, a - t, t - b)
        if entry is not None:
            c += abs(t - entry[ax])
        return c

    if trunk_at is None:
        cands = [v for _, a, b, _ in R for v in (a, b)] + ([entry[ax]] if entry is not None else [])
        t = min(cands, key=lambda v: (cost(v), v))
        # flat optimum: centre the trunk within the optimal plateau
        plateau = [v for v in cands if abs(cost(v) - cost(t)) < 1e-9]
        t = (min(plateau) + max(plateau)) / 2 if cost((min(plateau) + max(plateau)) / 2) <= cost(t) + 1e-9 else t
    else:
        t = float(trunk_at)

    def P(along, cross):
        p = [0.0, 0.0]
        p[ax], p[cx] = along, cross
        return p

    branches = {}
    for rid, a, b, c in R:
        need = coverage * (b - a)
        if t < a:
            lo, hi = t, a + need
        elif t > b:
            lo, hi = b - need, t
        else:
            lo = min(max(t - need / 2, a), b - need)
            hi = lo + need
            lo, hi = min(lo, t), max(hi, t)
        branches[rid] = [P(lo, c), P(hi, c)]
    crosses = [c for *_, c in R] + ([entry[cx]] if entry is not None else [])
    trunk = [P(t, min(crosses)), P(t, max(crosses))]
    feeder = []
    if entry is not None and abs(entry[ax] - t) > 1e-12:
        feeder.append([list(map(float, entry[:2])), P(t, entry[cx])])
    segs = [trunk] + list(branches.values()) + feeder
    total = sum(math.dist(p, q) for p, q in segs)
    return {"trunk": trunk, "branches": branches, "feeder": feeder, "segments": segs,
            "length": Q_(total, u), "trunk_at": t}
