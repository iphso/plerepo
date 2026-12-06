"""DXF reading and writing with ezdxf: layers, block INSERTs, lengths, texts, units, takeoff.

Method
- Units: the drawing unit is the header variable $INSUNITS (AutoCAD DXF Reference, HEADER
  section; codes 0-21). 0 = "unitless": the caller must then say what the numbers mean
  (``assume_unit``); every reader refuses to guess.
- Model space only by default; block INSERTs are expanded recursively (nested blocks) with
  ezdxf's virtual-entity transformation, so the reported position of a nested insert is in world
  (WCS) coordinates. Paper-space layouts are read when ``space="paper"`` or ``"all"``.
- Lengths: LINE exact; ARC r*theta; CIRCLE 2*pi*r; LWPOLYLINE / 2D POLYLINE including bulges
  (bulge b = tan(theta/4); arc length = chord * theta / (2 sin(theta/2))); 3D POLYLINE by its
  vertices; SPLINE / ELLIPSE / HELIX by flattening to ``flatten_tol`` drawing units.
- Text: TEXT/ATTRIB position is the alignment point when the text is justified (ezdxf
  ``get_placement``), else the insertion point; MTEXT is returned as plain text (formatting codes
  stripped by ezdxf ``plain_text``).
- Takeoff: a symbol belongs to the smallest closed room polygon containing its insertion point
  (shapely point-in-polygon, boundary counts as inside). Rooms are named by the text inside them.

All returned coordinates are in drawing units; lengths and areas are pint quantities.
"""

from __future__ import annotations

import fnmatch
import math
import re
from collections import Counter, defaultdict

from ..units import Q_
from ._common import L, length_unit

# AutoCAD $INSUNITS codes -> pint unit names
INSUNITS = {
    0: None, 1: "inch", 2: "foot", 3: "mile", 4: "millimeter", 5: "centimeter", 6: "meter",
    7: "kilometer", 8: "microinch", 9: "thou", 10: "yard", 11: "angstrom", 12: "nanometer",
    13: "micrometer", 14: "decimeter", 15: "decameter", 16: "hectometer", 17: "gigameter",
    18: "astronomical_unit", 19: "light_year", 20: "parsec", 21: "survey_foot",
}
_UNIT_TO_CODE = {"in": 1, "inch": 1, "ft": 2, "foot": 2, "feet": 2, "mi": 3, "mile": 3,
                 "mm": 4, "millimeter": 4, "cm": 5, "centimeter": 5, "m": 6, "meter": 6,
                 "metre": 6, "km": 7, "kilometer": 7, "yd": 10, "yard": 10, "dm": 14,
                 "survey_foot": 21, "us_survey_foot": 21, "thou": 9, "unitless": 0, "none": 0}
_METRIC_CODES = {4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17}


def _ezdxf():
    import ezdxf
    return ezdxf


def _doc(src):
    if hasattr(src, "modelspace"):
        return src
    ez = _ezdxf()
    try:
        return ez.readfile(str(src))
    except ez.DXFStructureError:
        from ezdxf import recover
        doc, _ = recover.readfile(str(src))
        return doc


def _spaces(doc, space):
    if space == "model":
        return [doc.modelspace()]
    if space == "paper":
        return [lay for lay in doc.layouts if lay.name != "Model"]
    return list(doc.layouts)


def _match(name, pattern):
    if pattern is None:
        return True
    pats = pattern if isinstance(pattern, (list, tuple, set)) else [pattern]
    return any(fnmatch.fnmatchcase(str(name).upper(), str(p).upper()) for p in pats)


def dxf_units(src, assume_unit: str | None = None) -> str:
    """Drawing length unit of a DXF as a pint unit name, from $INSUNITS.

    src: path or ezdxf document. If $INSUNITS is 0 (unitless) or absent, ``assume_unit`` must be
    given (e.g. "ft"), otherwise ValueError - a unitless drawing is ambiguous."""
    doc = _doc(src)
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    u = INSUNITS.get(code)
    if u is None:
        if assume_unit is None:
            raise ValueError(f"DXF $INSUNITS={code} (unitless/unknown): pass assume_unit='ft' or 'mm' etc.")
        return length_unit(assume_unit)
    return u


def dxf_info(src, assume_unit: str | None = None) -> dict:
    """Overview of a DXF: version, unit ($INSUNITS), layers (with on/frozen/color), block
    definitions (with insert counts), entity counts by type and by layer, model-space extents.

    Use it first to learn the layer and block names a drawing uses."""
    doc = _doc(src)
    msp = doc.modelspace()
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    try:
        unit = dxf_units(doc, assume_unit)
    except ValueError:
        unit = None
    by_type, by_layer = Counter(), Counter()
    inserts = Counter()
    for e in msp:
        by_type[e.dxftype()] += 1
        by_layer[e.dxf.get("layer", "0")] += 1
        if e.dxftype() == "INSERT":
            inserts[e.dxf.name] += 1
    layers = [{"name": la.dxf.name, "color": la.dxf.get("color", 7), "on": la.is_on(),
               "frozen": la.is_frozen(), "linetype": la.dxf.get("linetype", "Continuous")}
              for la in doc.layers]
    blocks = [{"name": b.name, "entities": len(b), "inserts_in_model": inserts.get(b.name, 0),
               "attdefs": [a.dxf.tag for a in b.query("ATTDEF")]}
              for b in doc.blocks if not b.name.startswith("*")]
    ext = None
    try:
        from ezdxf import bbox
        bb = bbox.extents(msp, fast=True)
        if bb.has_data:
            ext = {"min": list(bb.extmin)[:2], "max": list(bb.extmax)[:2]}
    except Exception:  # noqa: BLE001
        pass
    return {"dxfversion": doc.dxfversion, "insunits": code, "unit": unit, "layers": layers,
            "blocks": blocks, "entities_by_type": dict(by_type),
            "entities_by_layer": dict(by_layer), "extents": ext,
            "layouts": [lay.name for lay in doc.layouts]}


def _walk(entities, depth=0, max_depth=16, parent=None):
    """Yield (entity, depth, parent_block_name) expanding INSERTs into world coordinates."""
    for e in entities:
        yield e, depth, parent
        if e.dxftype() == "INSERT" and depth < max_depth:
            try:
                virt = list(e.virtual_entities())
            except Exception:  # noqa: BLE001  (bad scale / missing block)
                virt = []
            yield from _walk(virt, depth + 1, max_depth, e.dxf.name)


def _insert_record(e, depth, parent):
    p = e.dxf.insert
    att = {}
    for a in getattr(e, "attribs", []):
        att[a.dxf.tag] = a.dxf.text
    return {"block": e.dxf.name, "layer": e.dxf.get("layer", "0"), "x": float(p.x),
            "y": float(p.y), "z": float(p.z), "rotation": float(e.dxf.get("rotation", 0.0)),
            "xscale": float(e.dxf.get("xscale", 1.0)), "yscale": float(e.dxf.get("yscale", 1.0)),
            "attribs": att, "depth": depth, "parent": parent}


def dxf_inserts(src, block=None, layer=None, nested: bool = True, space: str = "model",
                attrib_filter: dict | None = None) -> list[dict]:
    """Block references (INSERT) with world position, rotation, scale and attributes.

    block / layer: exact name, wildcard ("REC*") or list of either (case-insensitive).
    nested: also return INSERTs inside block definitions, transformed to world coordinates
    (``depth`` > 0 and ``parent`` = containing block name).
    attrib_filter: {"TAG": "value or wildcard"} keeps only inserts whose attributes match.
    Each record: block, layer, x, y, z, rotation (deg), xscale, yscale, attribs{tag: text},
    depth, parent. Coordinates in drawing units (see dxf_units)."""
    doc = _doc(src)
    out = []
    for sp in _spaces(doc, space):
        for e, depth, parent in _walk(sp, max_depth=16 if nested else 0):
            if e.dxftype() != "INSERT":
                continue
            r = _insert_record(e, depth, parent)
            if not (_match(r["block"], block) and _match(r["layer"], layer)):
                continue
            if attrib_filter and not all(_match(r["attribs"].get(k, ""), v)
                                         for k, v in attrib_filter.items()):
                continue
            out.append(r)
    return out


def dxf_count_blocks(src, by: str = "block", block=None, layer=None, nested: bool = True,
                     space: str = "model") -> dict:
    """Count INSERTs grouped by block name (by="block"), by layer (by="layer"), by an attribute
    value (by="attrib:TAG", e.g. "attrib:TYPE"), or by block+layer (by="block,layer").

    Returns {"counts": {key: n}, "total": n}. Filters as in dxf_inserts."""
    recs = dxf_inserts(src, block=block, layer=layer, nested=nested, space=space)
    c = Counter()
    for r in recs:
        if by == "block":
            k = r["block"]
        elif by == "layer":
            k = r["layer"]
        elif by == "block,layer":
            k = f"{r['block']}|{r['layer']}"
        elif by.startswith("attrib:"):
            k = r["attribs"].get(by.split(":", 1)[1], "(none)")
        else:
            raise ValueError("by must be 'block', 'layer', 'block,layer' or 'attrib:TAG'")
        c[k] += 1
    return {"counts": dict(sorted(c.items())), "total": sum(c.values())}


def _bulge_len(p, q, b):
    chord = math.dist(p, q)
    if abs(b) < 1e-12:
        return chord
    th = 4.0 * math.atan(abs(b))
    return chord * th / (2.0 * math.sin(th / 2.0))


def _entity_length(e, flatten_tol):
    t = e.dxftype()
    if t == "LINE":
        return math.dist(tuple(e.dxf.start), tuple(e.dxf.end))
    if t == "ARC":
        sweep = (e.dxf.end_angle - e.dxf.start_angle) % 360.0
        sweep = 360.0 if sweep == 0 and e.dxf.end_angle != e.dxf.start_angle else sweep
        return e.dxf.radius * math.radians(sweep)
    if t == "CIRCLE":
        return 2 * math.pi * e.dxf.radius
    if t == "LWPOLYLINE":
        pts = list(e.get_points("xyb"))
        n = len(pts)
        segs = n if e.closed else n - 1
        return sum(_bulge_len(pts[i][:2], pts[(i + 1) % n][:2], pts[i][2]) for i in range(segs))
    if t == "POLYLINE":
        vs = list(e.vertices)
        n = len(vs)
        if n < 2 or e.is_poly_face_mesh or e.is_polygon_mesh:
            return 0.0
        closed = e.is_closed
        segs = n if closed else n - 1
        tot = 0.0
        for i in range(segs):
            a, b = vs[i], vs[(i + 1) % n]
            pa, pb = tuple(a.dxf.location), tuple(b.dxf.location)
            if e.is_2d_polyline:
                tot += _bulge_len(pa[:2], pb[:2], a.dxf.get("bulge", 0.0))
            else:
                tot += math.dist(pa, pb)
        return tot
    if t in ("SPLINE", "ELLIPSE", "HELIX"):
        from ezdxf import path as ezpath
        pts = list(ezpath.make_path(e).flattening(flatten_tol))
        return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    return None


def dxf_lengths(src, layer=None, types=None, include_blocks: bool = False,
                assume_unit: str | None = None, flatten_tol: float = 0.01) -> dict:
    """Total linework length per layer (and per entity type), as pint quantities.

    layer: name / wildcard / list filter; types: e.g. ["LINE","LWPOLYLINE"] (default all
    linear types: LINE, ARC, CIRCLE, LWPOLYLINE, POLYLINE, SPLINE, ELLIPSE, HELIX).
    include_blocks: also measure linework inside INSERTs (world-scaled).
    flatten_tol: chord tolerance (drawing units) for splines/ellipses.
    Returns {"unit", "by_layer": {layer: Q}, "by_layer_type": {layer: {type: Q}}, "total": Q,
    "count": n}."""
    doc = _doc(src)
    unit = dxf_units(doc, assume_unit)
    tys = {t.upper() for t in types} if types else None
    by_layer = defaultdict(float)
    by_lt = defaultdict(lambda: defaultdict(float))
    n = 0
    for e, depth, _ in _walk(doc.modelspace(), max_depth=16 if include_blocks else 0):
        t = e.dxftype()
        if tys and t not in tys:
            continue
        lay = e.dxf.get("layer", "0")
        if not _match(lay, layer):
            continue
        ln = _entity_length(e, flatten_tol)
        if ln is None:
            continue
        by_layer[lay] += ln
        by_lt[lay][t] += ln
        n += 1
    return {"unit": unit,
            "by_layer": {k: Q_(v, unit) for k, v in sorted(by_layer.items())},
            "by_layer_type": {k: {t: Q_(v, unit) for t, v in d.items()} for k, d in sorted(by_lt.items())},
            "total": Q_(sum(by_layer.values()), unit), "count": n}


def _text_pos(e):
    t = e.dxftype()
    if t in ("TEXT", "ATTRIB"):
        try:
            from ezdxf.enums import TextEntityAlignment as A
            al, p1, p2 = e.get_placement()
        except Exception:  # noqa: BLE001
            return e.dxf.insert
        if al == A.LEFT or p2 is None:
            return p1
        if al in (A.ALIGNED, A.FIT):
            return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        return p2
    return e.dxf.insert


def dxf_texts(src, layer=None, pattern: str | None = None, include_blocks: bool = True,
              include_attribs: bool = True, space: str = "model") -> list[dict]:
    """TEXT, MTEXT (plain text) and optionally ATTRIB values with world positions.

    pattern: regular expression the text must match (re.search, case-insensitive).
    Records: text, type, layer, x, y, height, rotation, block (containing block or None)."""
    doc = _doc(src)
    rx = re.compile(pattern, re.I) if pattern else None
    out = []

    def rec(e, block):
        t = e.dxftype()
        if t == "MTEXT":
            txt = e.plain_text()
            h = e.dxf.get("char_height", 0.0)
        else:
            txt = e.dxf.text
            h = e.dxf.get("height", 0.0)
        if not _match(e.dxf.get("layer", "0"), layer):
            return
        if rx and not rx.search(txt or ""):
            return
        p = _text_pos(e)
        out.append({"text": txt, "type": t, "layer": e.dxf.get("layer", "0"), "x": float(p[0]),
                    "y": float(p[1]), "height": float(h), "rotation": float(e.dxf.get("rotation", 0.0)),
                    "block": block})

    for sp in _spaces(doc, space):
        for e, depth, parent in _walk(sp, max_depth=16 if include_blocks else 0):
            t = e.dxftype()
            if t in ("TEXT", "MTEXT"):
                rec(e, parent)
            elif t == "INSERT" and include_attribs:
                for a in e.attribs:
                    rec(a, e.dxf.name)
    return out


def dxf_polylines(src, layer=None, closed_only: bool = False, assume_unit: str | None = None) -> list[dict]:
    """LWPOLYLINE / 2D POLYLINE vertices (bulges ignored for the vertex list; length includes
    them), with closed flag, length and (closed) area as pint quantities.

    Use it to read room outlines, zone rectangles, wetland boundaries, etc."""
    doc = _doc(src)
    unit = dxf_units(doc, assume_unit)
    out = []
    for e in doc.modelspace():
        t = e.dxftype()
        if t not in ("LWPOLYLINE", "POLYLINE") or not _match(e.dxf.get("layer", "0"), layer):
            continue
        if t == "LWPOLYLINE":
            pts = [(float(x), float(y)) for x, y in e.get_points("xy")]
            closed = bool(e.closed)
        else:
            if e.is_poly_face_mesh or e.is_polygon_mesh:
                continue
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in e.vertices]
            closed = bool(e.is_closed)
        if len(pts) > 2 and math.dist(pts[0], pts[-1]) < 1e-9:
            pts = pts[:-1]
            closed = True
        if closed_only and not closed:
            continue
        area = None
        if closed and len(pts) >= 3:
            area = Q_(abs(_shoelace(pts)), f"{unit}**2")
        out.append({"layer": e.dxf.get("layer", "0"), "handle": e.dxf.handle, "points": pts,
                    "closed": closed, "length": Q_(_entity_length(e, 0.01), unit), "area": area})
    return out


def _shoelace(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def label_symbols(symbols: list[dict], texts: list[dict], max_distance: float | None = None,
                  one_to_one: bool = False, text_pattern: str | None = None) -> list[dict]:
    """Attach the nearest text label to each symbol (e.g. a tag next to a device symbol).

    symbols, texts: records with "x", "y" (as from dxf_inserts / dxf_texts; same drawing units).
    max_distance: ignore texts farther than this (drawing units); None = no limit.
    one_to_one: assign each text to at most one symbol by minimising total distance
    (Hungarian algorithm, scipy linear_sum_assignment); otherwise plain nearest neighbour.
    text_pattern: regex a text must match to be a candidate label.
    Returns copies of the symbols with "label" (text or None) and "label_distance"."""
    import numpy as np
    rx = re.compile(text_pattern, re.I) if text_pattern else None
    cand = [t for t in texts if not rx or rx.search(t["text"] or "")]
    out = [dict(s, label=None, label_distance=None) for s in symbols]
    if not cand or not symbols:
        return out
    S = np.array([[s["x"], s["y"]] for s in symbols], float)
    T = np.array([[t["x"], t["y"]] for t in cand], float)
    D = np.sqrt(((S[:, None, :] - T[None, :, :]) ** 2).sum(-1))
    lim = math.inf if max_distance is None else float(max_distance)
    if one_to_one:
        from scipy.optimize import linear_sum_assignment
        big = 1e12
        C = np.where(D <= lim, D, big)
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            if C[i, j] < big:
                out[i]["label"], out[i]["label_distance"] = cand[j]["text"], float(D[i, j])
    else:
        j = D.argmin(axis=1)
        for i, jj in enumerate(j):
            if D[i, jj] <= lim:
                out[i]["label"], out[i]["label_distance"] = cand[jj]["text"], float(D[i, jj])
    return out


def _poly(points):
    from shapely.geometry import Polygon
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def assign_to_polygons(points: list[dict], polygons: list[dict], outside: str = "(outside)") -> list[dict]:
    """Assign point records ({"x","y",...}) to named polygons ({"name","points":[[x,y],...]}).

    The smallest polygon containing the point (boundary inclusive) wins, so a room inside a
    larger zone is preferred. Returns copies with "zone" set (``outside`` when none)."""
    from shapely.geometry import Point
    polys = sorted(((_poly(p["points"]), p["name"]) for p in polygons), key=lambda t: t[0].area)
    out = []
    for r in points:
        pt = Point(r["x"], r["y"])
        z = next((nm for pg, nm in polys if pg.covers(pt)), outside)
        out.append(dict(r, zone=z))
    return out


def dxf_rooms(src, room_layer, name_layer=None, name_pattern: str | None = None,
              assume_unit: str | None = None) -> list[dict]:
    """Rooms = closed polylines on ``room_layer``, each named by a text lying inside it
    (texts on ``name_layer`` if given, optionally matching ``name_pattern``; the text nearest the
    polygon centroid wins). Unnamed rooms get "ROOM-<n>". Records: name, points, area (Q)."""
    from shapely.geometry import Point
    polys = dxf_polylines(src, layer=room_layer, closed_only=True, assume_unit=assume_unit)
    texts = dxf_texts(src, layer=name_layer, pattern=name_pattern)
    rooms = []
    for i, p in enumerate(polys):
        pg = _poly(p["points"])
        c = pg.centroid
        inside = [t for t in texts if pg.covers(Point(t["x"], t["y"]))]
        inside.sort(key=lambda t: (t["x"] - c.x) ** 2 + (t["y"] - c.y) ** 2)
        name = inside[0]["text"].strip() if inside else f"ROOM-{i + 1}"
        rooms.append({"name": name, "points": p["points"], "area": p["area"], "layer": p["layer"]})
    return rooms


def dxf_takeoff(src, room_layer=None, rooms: list[dict] | None = None, block=None, layer=None,
                by: str = "block", name_layer=None, nested: bool = True,
                assume_unit: str | None = None) -> dict:
    """Symbol takeoff: count INSERTs per key (block name, or attribute value with
    by="attrib:TAG") per room/zone polygon.

    Zones come from closed polylines on ``room_layer`` (named by texts inside, see dxf_rooms)
    or are given directly as rooms=[{"name", "points"}] (drawing units).
    Returns {"by_room": {room: {key: n}}, "totals": {key: n}, "rooms": [names], "items": [...]},
    where items carry each insert's position and assigned zone (for a locations schedule)."""
    if rooms is None:
        if room_layer is None:
            raise ValueError("give room_layer or rooms")
        rooms = dxf_rooms(src, room_layer, name_layer=name_layer, assume_unit=assume_unit)
    recs = dxf_inserts(src, block=block, layer=layer, nested=nested)
    recs = assign_to_polygons(recs, rooms)
    by_room = defaultdict(Counter)
    tot = Counter()
    for r in recs:
        k = r["block"] if by == "block" else r["attribs"].get(by.split(":", 1)[1], "(none)")
        r["key"] = k
        by_room[r["zone"]][k] += 1
        tot[k] += 1
    return {"by_room": {z: dict(sorted(c.items())) for z, c in sorted(by_room.items())},
            "totals": dict(sorted(tot.items())), "rooms": [r["name"] for r in rooms],
            "items": [{k: r[k] for k in ("key", "block", "layer", "x", "y", "zone", "attribs")}
                      for r in recs]}


def grid_bay(x: float, y: float, x_grids: dict, y_grids: dict, fmt: str = "{y}/{x}") -> str:
    """Structural-grid bay label of a plan point.

    x_grids: {"1": 0, "2": 30, ...} grid name -> x coordinate of each vertical grid line;
    y_grids: {"A": 0, "B": 24, ...} grid name -> y coordinate of each horizontal line.
    A point between lines 2 and 3 and between B and C has parts x="2-3", y="B-C"; a point on a
    line (within 1e-9) gets that line's name alone. fmt combines them (default "{y}/{x}" ->
    "B-C/2-3"; e.g. "{y}{x}" for other schedule conventions). Outside the grid the part is
    "<A" / ">G" (before the first / after the last line)."""
    def part(v, grids):
        items = sorted(grids.items(), key=lambda kv: kv[1])
        for nm, c in items:
            if abs(v - c) <= 1e-9:
                return str(nm)
        if v < items[0][1]:
            return f"<{items[0][0]}"
        if v > items[-1][1]:
            return f">{items[-1][0]}"
        for (n1, c1), (n2, c2) in zip(items, items[1:]):
            if c1 < v < c2:
                return f"{n1}-{n2}"
        return "?"
    return fmt.format(x=part(x, x_grids), y=part(y, y_grids))


# ---------------------------------------------------------------------------- writing

def write_dxf(path: str, entities: list[dict], unit: str, layers: dict | None = None,
              blocks: dict | None = None, dxfversion: str = "R2010") -> dict:
    """Write a DXF with the given drawing unit ($INSUNITS and $MEASUREMENT set from ``unit``).

    unit: "ft", "in", "mm", "m", "cm", "survey_foot", ...
    layers: {"S-DECK-ZONE": {"color": 3, "linetype": "CONTINUOUS"}, ...} (layers used by
    entities are created automatically with color 7).
    blocks: {"NAME": [entity dicts in block coordinates]} block definitions for "insert".
    entities: dicts with "type" and "layer":
      {"type":"line", "start":[x,y], "end":[x,y]}
      {"type":"polyline", "points":[[x,y],...], "closed":true}   (LWPOLYLINE; optional "bulges")
      {"type":"rect", "x0","y0","x1","y1"}                        (closed LWPOLYLINE)
      {"type":"circle", "center":[x,y], "radius":r}
      {"type":"arc", "center":[x,y], "radius":r, "start_angle":deg, "end_angle":deg}
      {"type":"text", "text":"Z1", "at":[x,y], "height":h, "align":"MIDDLE_CENTER", "rotation":0}
      {"type":"mtext", "text":"...", "at":[x,y], "height":h, "width":w}
      {"type":"point", "at":[x,y]}
      {"type":"insert", "block":"NAME", "at":[x,y], "rotation":0, "scale":1, "attribs":{"TAG":"v"}}
    Returns {"path", "entities": n, "insunits": code}."""
    ez = _ezdxf()
    from ezdxf.enums import TextEntityAlignment
    u = str(unit).strip()
    code = _UNIT_TO_CODE.get(u.lower())
    if code is None:
        length_unit(u)
        raise ValueError(f"unit {unit!r} has no $INSUNITS code; use one of {sorted(_UNIT_TO_CODE)}")
    doc = ez.new(dxfversion, setup=True)
    doc.header["$INSUNITS"] = code
    doc.header["$MEASUREMENT"] = 1 if code in _METRIC_CODES else 0
    for name, attrs in (layers or {}).items():
        doc.layers.add(name, color=int(attrs.get("color", 7)),
                       linetype=attrs.get("linetype", "Continuous"))

    def ensure_layer(nm):
        if nm not in doc.layers:
            doc.layers.add(nm, color=7)

    def add(container, ent):
        t = ent["type"].lower()
        lay = ent.get("layer", "0")
        ensure_layer(lay)
        da = {"layer": lay}
        if "color" in ent:
            da["color"] = int(ent["color"])
        if t == "line":
            container.add_line(tuple(ent["start"]), tuple(ent["end"]), dxfattribs=da)
        elif t in ("polyline", "lwpolyline"):
            pts = [tuple(p[:2]) for p in ent["points"]]
            if ent.get("bulges"):
                pts = [(p[0], p[1], b) for p, b in zip(pts, ent["bulges"])]
                container.add_lwpolyline(pts, format="xyb", close=bool(ent.get("closed")), dxfattribs=da)
            else:
                container.add_lwpolyline(pts, format="xy", close=bool(ent.get("closed")), dxfattribs=da)
        elif t == "rect":
            x0, y0, x1, y1 = ent["x0"], ent["y0"], ent["x1"], ent["y1"]
            container.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True, dxfattribs=da)
        elif t == "circle":
            container.add_circle(tuple(ent["center"]), ent["radius"], dxfattribs=da)
        elif t == "arc":
            container.add_arc(tuple(ent["center"]), ent["radius"], ent["start_angle"], ent["end_angle"],
                              dxfattribs=da)
        elif t == "text":
            da["height"] = ent.get("height", 1.0)
            da["rotation"] = ent.get("rotation", 0.0)
            txt = container.add_text(str(ent["text"]), dxfattribs=da)
            al = ent.get("align")
            if al:
                txt.set_placement(tuple(ent["at"]), align=TextEntityAlignment[al.upper()])
            else:
                txt.set_placement(tuple(ent["at"]))
        elif t == "mtext":
            da["char_height"] = ent.get("height", 1.0)
            if "width" in ent:
                da["width"] = ent["width"]
            m = container.add_mtext(str(ent["text"]), dxfattribs=da)
            m.dxf.insert = tuple(ent["at"])
        elif t == "point":
            container.add_point(tuple(ent["at"]), dxfattribs=da)
        elif t == "insert":
            sc = ent.get("scale", 1.0)
            da.update(rotation=ent.get("rotation", 0.0), xscale=sc, yscale=sc)
            ref = container.add_blockref(ent["block"], tuple(ent["at"]), dxfattribs=da)
            if ent.get("attribs"):
                ref.add_auto_attribs({k: str(v) for k, v in ent["attribs"].items()})
        else:
            raise ValueError(f"unknown entity type {t!r}")

    for bname, ents in (blocks or {}).items():
        blk = doc.blocks.new(name=bname)
        for ent in ents:
            if ent["type"].lower() == "attdef":
                blk.add_attdef(ent["tag"], tuple(ent.get("at", (0, 0))),
                               dxfattribs={"height": ent.get("height", 1.0), "layer": ent.get("layer", "0")})
            else:
                add(blk, ent)
    msp = doc.modelspace()
    for ent in entities:
        add(msp, ent)
    doc.saveas(str(path))
    return {"path": str(path), "entities": len(entities), "insunits": code}


def convert_length(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a drawing-unit number between length units (e.g. DXF mm -> model m)."""
    return L(Q_(value, length_unit(from_unit)), length_unit(to_unit), "value")
