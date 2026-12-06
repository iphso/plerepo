"""2D site planning with shapely: areas, setbacks, buffers, buildable area, coverage, distance
checks, line of sight over structures, rectangle placement, nearest feature.

Method
- Polygon area: shoelace formula (exact for straight-edged polygons), returned in the square of
  the coordinate unit. Survey units: pass unit="survey_foot" for US survey feet
  (1 survey ft = 1200/3937 m) - pint converts to acres / ft**2 / m**2.
- Setbacks: a uniform setback is the inward offset (negative buffer, mitred corners: points
  whose distance to the boundary >= d). Per-edge setbacks remove, for every edge i, the set of
  points within d_i of that edge (edge buffered with round caps), i.e. the exact definition
  "no building within d_i of lot line i".
- Exclusions (wetlands, easements): polygon buffered outward by its buffer distance (round
  joins: true distance) and subtracted.
- Distances: shapely minimum Euclidean distance between geometries (0 if they intersect).
- Line of sight: 3D sight line from source to receiver against prismatic obstacles
  (footprint polygon + top height); blocked if the line passes below an obstacle top anywhere
  inside its footprint (the line height is linear along the path, so the check at the entry and
  exit of each footprint crossing is exact).

Coordinates are plain numbers in ``unit``; distances / buffers are length quantities.
"""

from __future__ import annotations

import math

from ..units import Q_
from ._common import L, length_unit


def _sh():
    import shapely
    from shapely import geometry
    return shapely, geometry


def _polygon(points):
    _, g = _sh()
    p = g.Polygon(points)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def _geom(obj):
    """[[x,y],...] closed ring -> Polygon; {"type": "line"/"point"/"polygon", "coords"} or a
    shapely geometry pass through."""
    _, g = _sh()
    if hasattr(obj, "geom_type"):
        return obj
    if isinstance(obj, dict):
        t = obj.get("type", "polygon").lower()
        c = obj.get("coords") or obj.get("points") or obj.get("polygon") or obj.get("point")
        if t == "point":
            return g.Point(c)
        if t in ("line", "linestring", "polyline"):
            return g.LineString(c)
        return _polygon(c)
    if len(obj) and isinstance(obj[0], (int, float)):
        return g.Point(obj)
    if len(obj) == 2:
        return g.LineString(obj)
    return _polygon(obj)


def _coords(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [list(map(float, c)) for c in geom.exterior.coords[:-1]]
    if geom.geom_type == "MultiPolygon":
        return [[list(map(float, c)) for c in p.exterior.coords[:-1]] for p in geom.geoms]
    return [list(map(float, c)) for c in getattr(geom, "coords", [])]


def polygon_area(points: list, unit: str, holes: list | None = None) -> dict:
    """Area and perimeter of a polygon [[x,y],...] (holes optional) by the shoelace formula.

    unit: coordinate unit ("m", "ft", "survey_foot", ...). Returns {"area": Q (unit**2),
    "area_acre": Q, "area_m2": Q, "perimeter": Q, "centroid": [x, y]}."""
    u = length_unit(unit)
    _, g = _sh()
    p = g.Polygon(points, holes or [])
    a = Q_(abs(p.area), f"{u}**2")
    return {"area": a, "area_acre": a.to("acre"), "area_m2": a.to("m**2"),
            "perimeter": Q_(p.length, u), "centroid": [p.centroid.x, p.centroid.y]}


def _envelope(parcel, u, setback, edge_setbacks):
    _, g = _sh()
    P = _polygon(parcel)
    if edge_setbacks is not None:
        pts = [tuple(c) for c in parcel]
        if len(edge_setbacks) != len(pts):
            raise ValueError(f"edge_setbacks needs {len(pts)} entries (one per edge)")
        out = P
        for i, d in enumerate(edge_setbacks):
            if d is None:
                continue
            dv = L(d, u, f"edge_setbacks[{i}]")
            if dv > 0:
                seg = g.LineString([pts[i], pts[(i + 1) % len(pts)]])
                out = out.difference(seg.buffer(dv, quad_segs=32))
        return P, out
    if setback is not None:
        return P, P.buffer(-L(setback, u, "setback"), join_style="mitre")
    return P, P


def setback_polygon(parcel: list, unit: str, setback=None, edge_setbacks: list | None = None) -> dict:
    """Buildable envelope inside a parcel after lot-line setbacks.

    setback: one distance for every edge (inward offset, mitred corners).
    edge_setbacks: one distance per parcel edge, edge i = parcel[i] -> parcel[i+1] (wrapping);
      None / 0 entries for edges without a setback. Exact distance-to-edge definition.
    Returns {"polygon": coords (or list of polygons if split), "area": Q, "geom_type"}."""
    u = length_unit(unit)
    _, out = _envelope(parcel, u, setback, edge_setbacks)
    return {"polygon": _coords(out), "area": Q_(out.area, f"{u}**2"), "geom_type": out.geom_type}


def buildable_area(parcel: list, unit: str, setback=None, edge_setbacks: list | None = None,
                   exclusions: list | None = None, keep_largest: bool = False) -> dict:
    """Buildable area = parcel minus setbacks minus buffered exclusions.

    exclusions: [{"id": "WET1", "polygon": [[x,y],...], "buffer": "8 m"}, ...] (wetlands,
      easements, floodplain); buffer optional (round joins = true distance).
    keep_largest: return only the largest remaining piece.
    Returns {"polygons": [coords, ...] (largest first), "area": Q, "pieces": n,
    "excluded_area": Q (exclusion + buffer area inside the parcel)}."""
    u = length_unit(unit)
    P, env = _envelope(parcel, u, setback, edge_setbacks)
    excl = None
    for ex in exclusions or []:
        e = _polygon(ex["polygon"])
        b = ex.get("buffer")
        if b is not None:
            bv = L(b, u, "exclusions.buffer")
            if bv:
                e = e.buffer(bv, quad_segs=32)
        excl = e if excl is None else excl.union(e)
    out = env.difference(excl) if excl is not None else env
    parts = list(out.geoms) if hasattr(out, "geoms") else ([out] if not out.is_empty else [])
    parts = [p for p in parts if p.area > 0]
    parts.sort(key=lambda p: -p.area)
    if keep_largest and parts:
        parts = parts[:1]
    return {"polygons": [_coords(p) for p in parts], "area": Q_(sum(p.area for p in parts), f"{u}**2"),
            "pieces": len(parts),
            "excluded_area": Q_(P.intersection(excl).area if excl is not None else 0.0, f"{u}**2")}


def coverage_ratios(parcel: list, footprints: list, unit: str, floors: list | None = None,
                    impervious: list | None = None) -> dict:
    """Lot coverage, floor-area ratio and impervious ratio.

    footprints: building polygons; floors: storeys per footprint (default 1) for FAR;
    impervious: extra paved polygons (roads, yards) added (union) to footprints.
    Returns {"parcel_area", "footprint_area", "coverage" (fraction), "gross_floor_area",
    "far", "impervious_area", "impervious_ratio"}."""
    u = length_unit(unit)
    shapely, _ = _sh()
    P = _polygon(parcel)
    fps = [_polygon(f) for f in footprints]
    fu = shapely.union_all(fps) if fps else _polygon([[0, 0], [0, 0], [0, 0]])
    fl = floors or [1] * len(fps)
    gfa = sum(f.area * n for f, n in zip(fps, fl))
    imp = shapely.union_all(fps + [_polygon(p) for p in (impervious or [])]) if fps or impervious else fu
    a2 = f"{u}**2"
    return {"parcel_area": Q_(P.area, a2), "footprint_area": Q_(fu.area, a2),
            "coverage": fu.area / P.area, "gross_floor_area": Q_(gfa, a2), "far": gfa / P.area,
            "impervious_area": Q_(imp.area, a2), "impervious_ratio": imp.area / P.area}


def distance_between(a, b, unit: str) -> dict:
    """Minimum distance between two features (point [x,y], line [[x,y],[x,y]], polygon
    [[x,y],...x3+], or {"type": "point"|"line"|"polygon", "coords": ...}).

    Returns {"distance": Q, "nearest_a": [x,y], "nearest_b": [x,y], "intersects": bool}."""
    u = length_unit(unit)
    from shapely.ops import nearest_points
    ga, gb = _geom(a), _geom(b)
    pa, pb = nearest_points(ga, gb)
    return {"distance": Q_(ga.distance(gb), u), "nearest_a": [pa.x, pa.y], "nearest_b": [pb.x, pb.y],
            "intersects": bool(ga.intersects(gb))}


def distance_checks(features: dict, rules: list, unit: str) -> dict:
    """Check minimum (and maximum) separations between named features.

    features: {"DH1": polygon, "WET1": polygon, "R1": [x, y], "ROAD": {"type":"line","coords":..}}
    rules: [{"a": "DH1", "b": "WET1", "min": "30 m"}, {"a": "GEN", "b": "R1", "min": "150 m"},
            {"a": "SUB", "b": "ENTRY", "max": "50 m"}]; "a"/"b" may be lists (every pair checked).
    Returns {"results": [{"a","b","distance","min","max","ok"}], "ok": all passed,
    "failures": n}."""
    u = length_unit(unit)
    geoms = {k: _geom(v) for k, v in features.items()}
    res = []
    for r in rules:
        As = r["a"] if isinstance(r["a"], list) else [r["a"]]
        Bs = r["b"] if isinstance(r["b"], list) else [r["b"]]
        mn = L(r["min"], u, "min") if r.get("min") is not None else None
        mx = L(r["max"], u, "max") if r.get("max") is not None else None
        for a in As:
            for b in Bs:
                d = geoms[a].distance(geoms[b])
                ok = (mn is None or d >= mn - 1e-9) and (mx is None or d <= mx + 1e-9)
                res.append({"a": a, "b": b, "distance": Q_(d, u),
                            "min": None if mn is None else Q_(mn, u),
                            "max": None if mx is None else Q_(mx, u), "ok": ok,
                            "margin": Q_((d - mn) if mn is not None else (mx - d), u)})
    return {"results": res, "ok": all(x["ok"] for x in res), "failures": sum(not x["ok"] for x in res)}


def line_of_sight(source: list, receiver: list, obstacles: list, unit: str) -> dict:
    """Is the 3D straight line source -> receiver blocked by prismatic obstacles?

    source, receiver: [x, y, z] (z = height above the common datum).
    obstacles: [{"id": "DH1", "polygon": [[x,y],...], "height": h (same unit), "base": 0}, ...]
    (buildings, berms modelled as prisms).
    Returns {"blocked": bool, "blockers": [ids], "clearance": {id: min(line z - top) over the
    footprint (negative = blocked)}, "distance_2d": Q, "distance_3d": Q}."""
    u = length_unit(unit)
    _, g = _sh()
    s, r = list(map(float, source)), list(map(float, receiver))
    line = g.LineString([s[:2], r[:2]])
    d2 = line.length
    blockers, clear = [], {}
    for ob in obstacles:
        poly = _polygon(ob["polygon"])
        h = float(ob["height"])
        inter = line.intersection(poly)
        if inter.is_empty:
            continue
        pts = []
        for part in getattr(inter, "geoms", [inter]):
            pts += list(part.coords)
        mins = math.inf
        for x, y in pts:
            t = 0.0 if d2 == 0 else math.dist(s[:2], (x, y)) / d2
            zl = s[2] + t * (r[2] - s[2])
            mins = min(mins, zl - h)
        oid = ob.get("id", f"obs{len(clear) + 1}")
        clear[oid] = Q_(mins, u)
        if mins < 0:
            blockers.append(oid)
    return {"blocked": bool(blockers), "blockers": blockers, "clearance": clear,
            "distance_2d": Q_(d2, u), "distance_3d": Q_(math.dist(s, r), u)}


def place_rectangle(region: list, width, depth, unit: str, target: list | None = None,
                    step=None, angles: list | None = None, avoid: list | None = None,
                    n: int = 5) -> list[dict]:
    """Candidate placements of a width x depth rectangle fully inside a region polygon.

    region: polygon coords (e.g. a buildable_area polygon); target: [x, y] to stay close to
    (candidates sorted by centre distance to it; default region centroid).
    step: search grid spacing (default min(width, depth)/4); angles: rotations in degrees
    (default [0, 90]); avoid: polygons the rectangle must not overlap (other buildings).
    Returns up to n {"center": [x,y], "angle": deg, "polygon": coords, "distance": Q}."""
    u = length_unit(unit)
    from shapely import affinity
    _, g = _sh()
    R = _polygon(region)
    w, dpt = L(width, u, "width"), L(depth, u, "depth")
    st = L(step, u, "step") if step is not None else min(w, dpt) / 4
    av = [_polygon(p) for p in (avoid or [])]
    tx, ty = target if target is not None else (R.centroid.x, R.centroid.y)
    base = g.box(-w / 2, -dpt / 2, w / 2, dpt / 2)
    minx, miny, maxx, maxy = R.bounds
    cands = []
    nx = int((maxx - minx) / st) + 1
    ny = int((maxy - miny) / st) + 1
    Rp = R.buffer(1e-9 * max(1.0, maxx - minx))
    for ang in (angles or [0, 90]):
        rb = affinity.rotate(base, ang, origin=(0, 0))
        for i in range(nx + 1):
            x = minx + i * st
            for j in range(ny + 1):
                y = miny + j * st
                rect = affinity.translate(rb, x, y)
                if not Rp.contains(rect):
                    continue
                if any(rect.intersection(a).area > 1e-9 for a in av):
                    continue
                cands.append((math.hypot(x - tx, y - ty), x, y, ang, rect))
    cands.sort(key=lambda c: c[0])
    return [{"center": [c[1], c[2]], "angle": c[3], "polygon": _coords(c[4]), "distance": Q_(c[0], u)}
            for c in cands[:n]]


def nearest_feature(point: list, features: list, unit: str) -> dict:
    """Nearest of a set of labelled features to a point (e.g. the wall nearest a device,
    measured to the wall centreline).

    features: [{"id": "W1", "coords": [[x,y],[x,y]], "type": "line", ...extra keys kept}, ...]
    (type "line" default for 2-point coords, "polygon", or "point").
    Returns {"id", "distance": Q, "feature": the feature dict, "ranking": [(id, distance)...]}."""
    u = length_unit(unit)
    _, g = _sh()
    pt = g.Point(point[:2])
    ranked = []
    for f in features:
        t = f.get("type") or ("line" if len(f["coords"]) == 2 else "polygon")
        geo = _geom({"type": t, "coords": f["coords"]})
        if t in ("polygon",):
            geo = geo.exterior if f.get("to_boundary", False) else geo
        ranked.append((pt.distance(geo), f))
    ranked.sort(key=lambda x: x[0])
    d, f = ranked[0]
    return {"id": f.get("id"), "distance": Q_(d, u), "feature": f,
            "ranking": [(x[1].get("id"), Q_(x[0], u)) for x in ranked]}


def offset_polyline(points: list, distance, unit: str, side: str = "left") -> list:
    """Parallel offset of a polyline (e.g. a road centreline -> edge, or a lot line -> setback
    line); side "left" / "right" of the travel direction. Returns coords."""
    u = length_unit(unit)
    _, g = _sh()
    d = L(distance, u, "distance")
    ls = g.LineString(points)
    off = ls.offset_curve(d if side == "left" else -d, join_style="mitre")
    return [list(map(float, c)) for c in off.coords]
