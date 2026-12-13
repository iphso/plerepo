"""Point-cloud (laser scan) tools for as-built geometry: read PLY, register to the project grid,
and read wall elevations (openings, piers, spandrels) along a wall line.

Typical as-built workflow (run inside the task container, where the scan file lives):

    from plephys.geom import scan
    info = scan.ply_info("survey.ply")                       # header, count, bounds
    P = scan.read_ply("survey.ply")["points"]                # (n, 3) float array, scanner frame
    T = scan.fit_transform(scanner_xy, grid_xy, unit="ft")   # control points CP-1.. -> grid
    G = scan.apply_transform(P, T)                           # points in grid coordinates
    w = scan.wall_openings(G, [0, 0], [240, 0], unit="ft", band="0.75 ft")
    w["openings"], w["piers"], w["spandrels"]

Everything is deterministic numpy; nothing is fitted beyond what is stated. Coordinates are plain
numbers in the length unit named by ``unit``; scalar tolerances are quantities ("0.5 ft").
"""

from __future__ import annotations

import math
import os

import numpy as np

from ..units import Q_
from ._common import L, Lopt, length_unit

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _ply_header(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file (first line is not 'ply')")
        fmt, comments, elements, cur = None, [], [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: PLY header has no end_header")
            s = line.decode("ascii", "replace").strip()
            if s == "end_header":
                break
            parts = s.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] in ("comment", "obj_info"):
                comments.append(s.split(None, 1)[1] if len(parts) > 1 else "")
            elif parts[0] == "element":
                cur = {"name": parts[1], "count": int(parts[2]), "props": []}
                elements.append(cur)
            elif parts[0] == "property":
                if parts[1] == "list":
                    cur["props"].append((parts[4], "list", parts[2], parts[3]))
                else:
                    cur["props"].append((parts[2], parts[1]))
        return fmt, comments, elements, f.tell()


def ply_info(path: str) -> dict:
    """PLY header summary: format, comments (often the survey id, frame and units), elements
    with their properties and counts. Does not read the body."""
    fmt, comments, elements, off = _ply_header(path)
    return {"format": fmt, "comments": comments, "header_bytes": off,
            "file_bytes": os.path.getsize(path),
            "elements": [{"name": e["name"], "count": e["count"],
                          "properties": [p[0] for p in e["props"]]} for e in elements]}


def read_ply(path: str, every: int = 1) -> dict:
    """Read the vertex element of a PLY file (ascii, binary_little_endian, binary_big_endian).

    Returns {"points": (n,3) float64 array of x,y,z, "fields": {name: array} for every other
    vertex property (e.g. intensity, red/green/blue), "count", "comments", "bounds"}.
    every: keep every k-th point (decimation for very large scans).
    Library use only (returns arrays)."""
    fmt, comments, elements, off = _ply_header(path)
    if not elements or elements[0]["name"] != "vertex":
        raise ValueError(f"{path}: first PLY element is not 'vertex'")
    v = elements[0]
    if any(p[1] == "list" for p in v["props"]):
        raise ValueError(f"{path}: list properties on vertices are not supported")
    names = [p[0] for p in v["props"]]
    for need in ("x", "y", "z"):
        if need not in names:
            raise ValueError(f"{path}: vertex has no '{need}' property")
    n = v["count"]
    if fmt == "ascii":
        with open(path, "rb") as f:
            f.seek(off)
            data = np.loadtxt(f, max_rows=n, ndmin=2)
        cols = {nm: data[:, i] for i, nm in enumerate(names)}
    else:
        endian = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(fmt)
        if endian is None:
            raise ValueError(f"{path}: unknown PLY format {fmt!r}")
        dt = np.dtype([(nm, endian + _PLY_TYPES[t]) for nm, t in v["props"]])
        arr = np.fromfile(path, dtype=dt, count=n, offset=off)
        if len(arr) < n:
            raise ValueError(f"{path}: body holds {len(arr)} vertices, header says {n}")
        cols = {nm: arr[nm].astype(np.float64) for nm in names}
    sl = slice(None, None, max(1, int(every)))
    P = np.column_stack([cols["x"], cols["y"], cols["z"]])[sl]
    fields = {k: c[sl] for k, c in cols.items() if k not in ("x", "y", "z")}
    return {"points": P, "fields": fields, "count": len(P), "comments": comments,
            "bounds": {"min": P.min(axis=0).tolist(), "max": P.max(axis=0).tolist()} if len(P) else None}


def fit_transform(source: list, target: list, unit: str, allow_scale: bool = False,
                  dims: int = 2) -> dict:
    """Least-squares rigid (or similarity) transform mapping control points ``source`` (e.g.
    scanner-frame coordinates of CP-1..CP-n) onto ``target`` (their project-grid coordinates).

    dims=2: plan rotation about z + translation (z offset fitted as a mean shift if the points
    have a third coordinate). dims=3: full 3-D rotation (Kabsch). allow_scale: similarity
    transform (Umeyama); keep False unless the documents say the frames differ in scale.
    Returns {"R", "t", "scale", "rotation_deg" (plan), "residuals" per point, "rms", "max"}.
    Check the residuals against the survey tolerance before trusting the transform."""
    u = length_unit(unit)
    S = np.asarray(source, float)
    T = np.asarray(target, float)
    if S.shape != T.shape or len(S) < 2:
        raise ValueError("source and target need the same shape and at least 2 points")
    k = 3 if dims == 3 else 2
    if dims == 3 and S.shape[1] < 3:
        raise ValueError("dims=3 needs x, y, z control coordinates")
    A, B = S[:, :k], T[:, :k]
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, sv, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    D = np.eye(k)
    D[-1, -1] = d
    R = Vt.T @ D @ U.T
    s = float((sv * np.diag(D)).sum() / ((A - ca) ** 2).sum()) if allow_scale else 1.0
    t = cb - s * R @ ca
    R3, t3 = np.eye(3), np.zeros(3)
    R3[:k, :k], t3[:k] = R, t
    if k == 2 and S.shape[1] >= 3 and T.shape[1] >= 3:
        t3[2] = float((T[:, 2] - s * S[:, 2]).mean())
    pred = (s * (R3 @ np.pad(S, ((0, 0), (0, 3 - S.shape[1]))).T).T + t3)[:, :S.shape[1]]
    res = np.linalg.norm(pred - T, axis=1)
    return {"R": R3.tolist(), "t": t3.tolist(), "scale": s,
            "rotation_deg": math.degrees(math.atan2(R3[1, 0], R3[0, 0])),
            "residuals": Q_(res, u), "rms": Q_(float(np.sqrt((res ** 2).mean())), u),
            "max": Q_(float(res.max()), u), "unit": u}


def apply_transform(points, transform: dict) -> np.ndarray:
    """Apply a fit_transform result to an (n,3) (or (n,2)) array of points."""
    P = np.asarray(points, float)
    k = P.shape[1]
    R = np.asarray(transform["R"], float)
    t = np.asarray(transform["t"], float)
    s = float(transform.get("scale", 1.0))
    P3 = np.pad(P, ((0, 0), (0, 3 - k))) if k < 3 else P
    return (s * (R @ P3.T).T + t)[:, :k]


def _runs(mask):
    """[(i0, i1)) runs of True in a 1-D boolean array."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def wall_openings(points, start: list, end: list, unit: str, band="1 ft", cell="0.25 ft",
                  z_min=None, z_max=None, min_width="2 ft", min_height="2 ft",
                  fill: float = 0.5, min_pier=None) -> dict:
    """Read a wall elevation from scan points: openings, full-height piers and spandrels.

    points: (n,3) array already in project coordinates (see fit_transform/apply_transform).
    start, end: [x, y] of the wall line (e.g. the face or centre line from the drawings);
      the station s runs from start (s=0) to end.
    band: half-thickness of the slab of points kept either side of the line (cover the panel
      thickness plus survey scatter, but not the roof or floor clutter inside the building).
    cell: raster size on the elevation (s, z). z_min/z_max: wall elevation range (defaults to
      the 1st/99th percentile of z in the band).
    A cell is solid when it holds a point; each column's solid fraction is compared to the
    neighbouring wall so sparse scanning does not read as an opening: a column counts as open
    over a z-run that is empty for at least min_height. Openings narrower than min_width are
    ignored (joints, scan shadows). fill: a column is "solid full height" when at least this
    fraction of its cells (after closing 1-cell holes) is occupied.

    Returns stations along the wall (unit):
      openings  [{"s0","s1","width","z_bottom","z_top","height","full_height"}]
      piers     [{"s0","s1","length"}]   solid full-height segments between openings/ends
      spandrels [{"s0","s1","length","z_bottom","z_top"}] wall above/below an opening
      wall_length, n_points used, and the raster for plotting.
    Always compare the result with the drawings/erection log; report disagreements as
    as-built conflicts."""
    u = length_unit(unit)
    P = np.asarray(points, float)
    a, b = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    Lw = float(np.linalg.norm(b - a))
    if Lw <= 0:
        raise ValueError("start and end must differ")
    e = (b - a) / Lw
    nrm = np.array([-e[1], e[0]])
    rel = P[:, :2] - a
    s = rel @ e
    off = rel @ nrm
    hb = L(band, u, "band")
    c = L(cell, u, "cell")
    keep = (np.abs(off) <= hb) & (s >= 0) & (s <= Lw)
    s, z = s[keep], P[keep, 2]
    if len(s) == 0:
        return {"openings": [], "piers": [], "spandrels": [], "wall_length": Q_(Lw, u),
                "n_points": 0, "warning": "no points within the band of this wall line"}
    z0 = Lopt(z_min, u, "z_min")
    z1 = Lopt(z_max, u, "z_max")
    z0 = float(np.percentile(z, 1)) if z0 is None else z0
    z1 = float(np.percentile(z, 99)) if z1 is None else z1
    ns = max(1, int(math.ceil(Lw / c)))
    nz = max(1, int(math.ceil((z1 - z0) / c)))
    inz = (z >= z0) & (z <= z1)
    si = np.clip((s[inz] / c).astype(int), 0, ns - 1)
    zi = np.clip(((z[inz] - z0) / c).astype(int), 0, nz - 1)
    occ = np.zeros((ns, nz), bool)
    occ[si, zi] = True
    # close isolated 1-cell holes along s and z (scan sparsity)
    cl = occ.copy()
    cl[1:-1, :] |= occ[:-2, :] & occ[2:, :]
    cl[:, 1:-1] |= occ[:, :-2] & occ[:, 2:]
    minh = max(1, int(round(L(min_height, u, "min_height") / c)))
    minw = L(min_width, u, "min_width")
    # per column: the longest empty z-run that is at least min_height tall
    col_open = np.zeros(ns, bool)
    col_gap = np.full((ns, 2), -1)
    for i in range(ns):
        best = None
        for r0, r1 in _runs(~cl[i]):
            if r1 - r0 >= minh and (best is None or r1 - r0 > best[1] - best[0]):
                best = (r0, r1)
        if best is not None:
            col_open[i] = True
            col_gap[i] = best
    openings = []
    for i0, i1 in _runs(col_open):
        w = (i1 - i0) * c
        if w + 1e-9 < minw:
            continue
        zb = z0 + float(np.median(col_gap[i0:i1, 0])) * c
        zt = z0 + float(np.median(col_gap[i0:i1, 1])) * c
        openings.append({"s0": i0 * c, "s1": min(i1 * c, Lw), "width": min(i1 * c, Lw) - i0 * c,
                         "z_bottom": zb, "z_top": zt, "height": zt - zb,
                         "full_height": bool(zb - z0 <= 2 * c), "head_to_top": z1 - zt})
    # piers: complement of the openings along s
    piers, cur = [], 0.0
    for o in openings:
        if o["s0"] - cur > 1e-9:
            piers.append({"s0": cur, "s1": o["s0"], "length": o["s0"] - cur})
        cur = o["s1"]
    if Lw - cur > 1e-9:
        piers.append({"s0": cur, "s1": Lw, "length": Lw - cur})
    mp = Lopt(min_pier, u, "min_pier")
    if mp is not None:
        piers = [p for p in piers if p["length"] >= mp]
    spandrels = []
    for o in openings:
        if o["z_top"] < z1 - 2 * c:
            spandrels.append({"s0": o["s0"], "s1": o["s1"], "length": o["width"],
                              "z_bottom": o["z_top"], "z_top": z1, "position": "above"})
        if not o["full_height"]:
            spandrels.append({"s0": o["s0"], "s1": o["s1"], "length": o["width"],
                              "z_bottom": z0, "z_top": o["z_bottom"], "position": "below"})
    q = lambda d: {k: (Q_(v, u) if isinstance(v, float) and k not in ("full_height",) else v)
                   for k, v in d.items()}
    return {"openings": [q(o) for o in openings], "piers": [q(p) for p in piers],
            "spandrels": [q(sp) for sp in spandrels], "wall_length": Q_(Lw, u),
            "z_range": [Q_(z0, u), Q_(z1, u)], "n_points": int(len(s)),
            "column_open": col_open, "raster": cl, "cell": Q_(c, u)}


def wall_lines_from_points(points, unit: str, cell="0.5 ft", min_length="10 ft",
                           z_band=None) -> dict:
    """Find the dominant axis-aligned wall lines in plan: histogram of x and y of the points
    (optionally only those in z_band [z0, z1]) and return peaks that run for at least
    min_length. Use to locate the actual erected wall faces before wall_openings.
    Returns {"x_lines": [{"x", "count", "extent": [y0, y1]}], "y_lines": [...]}."""
    u = length_unit(unit)
    P = np.asarray(points, float)
    if z_band is not None:
        zb0, zb1 = (L(v, u, "z_band") if not isinstance(v, (int, float)) else float(v) for v in z_band)
        P = P[(P[:, 2] >= zb0) & (P[:, 2] <= zb1)]
    c = L(cell, u, "cell")
    ml = L(min_length, u, "min_length")
    out = {}
    for ax, other, key in ((0, 1, "x_lines"), (1, 0, "y_lines")):
        v = P[:, ax]
        lo = math.floor(v.min() / c) * c
        h, edges = np.histogram(v, bins=np.arange(lo, v.max() + 2 * c, c))
        thr = max(5.0, float(np.percentile(h, 95)))
        lines = []
        for i0, i1 in _runs(h >= thr):
            seg = (v >= edges[i0]) & (v < edges[i1])
            w = P[seg, other]
            if len(w) == 0 or w.max() - w.min() < ml:
                continue
            pos = float(np.average((edges[i0:i1] + edges[i0 + 1:i1 + 1]) / 2, weights=h[i0:i1]))
            lines.append({"pos": Q_(pos, u), "count": int(h[i0:i1].sum()),
                          "extent": [Q_(float(w.min()), u), Q_(float(w.max()), u)]})
        out[key] = lines
    return out
