"""3D clash detection: boxes (AABB / OBB), capsules and swept rectangular segments.

Method
- Every solid is a convex set  S = { c + M u : u in [-1, 1]^k }  (+)  ball(r):
  AABB / OBB: M = R diag(half-extents), r = 0;  capsule: M = (p1 - p0)/2 (k = 1), r = radius;
  swept rectangular segment (tray / duct / busway from p0 to p1, width w, height h): an OBB with
  its long axis along p0->p1, width horizontal, height in the vertical plane;
  "cylinder" pipes are modelled as the circumscribing square-section swept box (conservative,
  the same envelope an AABB-based checker sees for an axis-aligned pipe).
- Distance between two solids is a bound-constrained linear least-squares problem
  min || (c1 + M1 u) - (c2 + M2 v) ||  s.t. -1 <= u, v <= 1  (solved exactly by
  scipy.optimize.lsq_linear, BVLS), minus r1 + r2. Exact for every shape pair here.
- Overlap ("by how much do they interpenetrate") is measured the way tolerance-based clash
  checkers apply a tolerance: the largest e such that both solids shrunk by e/2 on every face
  (box half-extents - e/2, capsule radius - e/2) still touch. For two AABBs this is exactly the
  smallest per-axis overlap; for rotated boxes it is smaller than the depth along one axis (a
  corner retreats sqrt(2) times faster). Closed form for AABB pairs, bisection otherwise.
- A HARD clash is overlap > ``tolerance`` (default 2 mm: touching faces and sub-tolerance
  overlaps are not clashes). A CLEARANCE (soft) clash is a separation distance < the required
  clearance for that pair. "axis_gap" rules check the separation along at least one axis
  (max of the per-axis AABB gaps), as a "300 mm on at least one axis" rule requires.
- Broad phase: sort-and-sweep on inflated AABBs along x.

Coordinates are plain numbers in ``unit``; tolerance / clearance are length quantities.

ifc_mesh_clash() checks a WRITTEN IFC model on its tessellated solids with IfcOpenShell's own clash
tree, the way BIM clash gates do: its collision test has no tolerance at all, so faces that are
sunk into each other by even 0.1 mm clash, while exactly coincident faces do not.
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass

import numpy as np

from ..units import Q_
from ._common import L, length_unit


@dataclass
class Solid:
    """Convex solid: centre c (3,), generator matrix M (3,k) over u in [-1,1]^k, radius r.

    erode_cols: True for box generators (shrinking reduces half-extents), False for a capsule
    segment generator (shrinking reduces only r). Build with make_solid()."""
    c: np.ndarray
    M: np.ndarray
    r: float = 0.0
    erode_cols: bool = True
    id: str = ""
    group: str = ""
    kind: str = "box"

    def aabb(self):
        ext = np.abs(self.M).sum(axis=1) + self.r
        return self.c - ext, self.c + ext

    def is_aabb(self):
        if self.r or self.M.shape[1] != 3:
            return False
        nz = np.abs(self.M) > 1e-12 * max(1.0, float(np.abs(self.M).max()))
        return bool(np.all(nz.sum(axis=0) <= 1) and np.all(nz.sum(axis=1) <= 1))

    def eroded(self, e: float):
        """Shrink by e on every face; None if the solid vanishes."""
        if self.erode_cols:
            norms = np.linalg.norm(self.M, axis=0)
            if np.any(norms - e < -1e-12):
                return None
            scale = np.where(norms > 0, (norms - e) / np.where(norms > 0, norms, 1), 0.0)
            return Solid(self.c, self.M * scale, self.r, True, self.id, self.group, self.kind)
        if self.r - e < -1e-12:
            return None
        return Solid(self.c, self.M, max(self.r - e, 0.0), False, self.id, self.group, self.kind)


def _rot_z(yaw_deg):
    a = math.radians(yaw_deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def _frame_along(d):
    d = d / np.linalg.norm(d)
    up = np.array([0, 0, 1.0])
    side = np.cross(up, d)
    if np.linalg.norm(side) < 1e-9:  # vertical segment: width along x, "height" along y
        side = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        side = side - d * (side @ d)
    side /= np.linalg.norm(side)
    up2 = np.cross(d, side)
    return d, side, up2


def make_solid(el: dict) -> Solid:
    """Build a Solid from an element dict (coordinates in one consistent unit):

    {"shape":"box", "min":[x,y,z], "max":[x,y,z]}                   axis-aligned box
    {"shape":"obb", "center":[..], "half":[hx,hy,hz], "yaw":deg}    box rotated about z
    {"shape":"obb", "center":[..], "half":[..], "axes":[[3],[3],[3]]}  explicit orthonormal axes
    {"shape":"capsule", "p0":[..], "p1":[..], "radius":r}
    {"shape":"segment", "p0":[..], "p1":[..], "width":w, "height":h, "extend":e}
        swept rectangle (tray/duct/busway); extend lengthens both ends by e (default 0)
    {"shape":"cylinder", "p0":[..], "p1":[..], "diameter":d}   -> square swept box d x d
    {"shape":"point", "at":[..]}
    Optional on any: "pad": grow all faces by pad (e.g. pipe insulation thickness),
    "id", "group" (service / discipline name used by rules and same-group skipping)."""
    s = el.get("shape", "box").lower()
    pad = float(el.get("pad", 0.0))
    if s == "box":
        lo, hi = np.asarray(el["min"], float), np.asarray(el["max"], float)
        if np.any(hi < lo):
            raise ValueError(f"box {el.get('id')}: max < min")
        c, M, r, ec = (lo + hi) / 2, np.diag((hi - lo) / 2), 0.0, True
    elif s == "obb":
        c = np.asarray(el["center"], float)
        h = np.asarray(el["half"], float)
        R = np.asarray(el["axes"], float).T if "axes" in el else _rot_z(el.get("yaw", 0.0))
        M, r, ec = R @ np.diag(h), 0.0, True
    elif s == "capsule":
        p0, p1 = np.asarray(el["p0"], float), np.asarray(el["p1"], float)
        c, M, r, ec = (p0 + p1) / 2, ((p1 - p0) / 2).reshape(3, 1), float(el["radius"]), False
    elif s in ("segment", "cylinder"):
        p0, p1 = np.asarray(el["p0"], float), np.asarray(el["p1"], float)
        if s == "cylinder":
            w = h = float(el["diameter"])
        else:
            w, h = float(el["width"]), float(el["height"])
        ext = float(el.get("extend", 0.0))
        dvec = p1 - p0
        ln = np.linalg.norm(dvec)
        if ln < 1e-12:
            raise ValueError(f"segment {el.get('id')}: zero length")
        d, side, up = _frame_along(dvec)
        c = (p0 + p1) / 2
        M = np.column_stack([d * (ln / 2 + ext), side * w / 2, up * h / 2])
        r, ec = 0.0, True
    elif s == "point":
        c, M, r, ec = np.asarray(el["at"], float), np.zeros((3, 0)), 0.0, True
    else:
        raise ValueError(f"unknown shape {s!r}")
    sol = Solid(c, M, r, ec, str(el.get("id", "")), str(el.get("group", "")), s)
    if pad:
        if ec:
            norms = np.linalg.norm(sol.M, axis=0)
            sc = np.where(norms > 0, (norms + pad) / np.where(norms > 0, norms, 1), 0)
            sol.M = sol.M * sc
        else:
            sol.r += pad
    return sol


def _dist(a: Solid, b: Solid) -> float:
    """Euclidean separation (0 if touching or overlapping)."""
    if a.is_aabb() and b.is_aabb():
        alo, ahi = a.aabb()
        blo, bhi = b.aabb()
        gap = np.maximum(0, np.maximum(alo - bhi, blo - ahi))
        return float(np.linalg.norm(gap))
    A = np.hstack([a.M, -b.M])
    y = b.c - a.c
    if A.shape[1] == 0:
        core = float(np.linalg.norm(y))
    else:
        from scipy.optimize import lsq_linear
        res = lsq_linear(A, y, bounds=(-1.0, 1.0), method="bvls", tol=1e-12)
        core = float(np.linalg.norm(A @ res.x - y))
    return max(0.0, core - a.r - b.r)


def _overlap(a: Solid, b: Solid, tol_abs: float = 1e-9) -> float:
    """Tolerance-style interpenetration depth (0 if not overlapping)."""
    if a.is_aabb() and b.is_aabb():
        alo, ahi = a.aabb()
        blo, bhi = b.aabb()
        ov = np.minimum(ahi, bhi) - np.maximum(alo, blo)
        return float(max(0.0, ov.min()))
    scale = max(1.0, float(np.abs(np.hstack([a.M, b.M])).max(initial=0)), a.r, b.r)
    tol_abs = max(tol_abs, 1e-10 * scale)
    if _dist(a, b) > tol_abs:
        return 0.0

    def touch(e):
        ea, eb = a.eroded(e / 2), b.eroded(e / 2)
        return ea is not None and eb is not None and _dist(ea, eb) <= tol_abs

    lo, hi = 0.0, 2 * min(_size(a), _size(b))
    if touch(hi):
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if touch(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9 * max(1.0, hi):
            break
    return lo


def _size(s: Solid) -> float:
    """Largest erosion depth before the solid vanishes."""
    if s.erode_cols:
        n = np.linalg.norm(s.M, axis=0)
        return float(n.min()) if n.size else 0.0
    return s.r


def axis_gaps(a: dict, b: dict) -> list[float]:
    """Per-axis gaps [gx, gy, gz] between the AABBs of two elements (negative = overlap on that
    axis). Max of the three is the 'separation on at least one axis'."""
    alo, ahi = make_solid(a).aabb()
    blo, bhi = make_solid(b).aabb()
    return [float(v) for v in np.maximum(alo - bhi, blo - ahi)]


def solid_distance(a: dict, b: dict, unit: str) -> dict:
    """Separation and overlap of two elements (see make_solid for the element dicts).

    Returns {"distance": Q (0 if touching/overlapping), "overlap": Q (tolerance-style
    interpenetration depth), "axis_gaps": [Q,Q,Q]}."""
    u = length_unit(unit)
    sa, sb = make_solid(a), make_solid(b)
    return {"distance": Q_(_dist(sa, sb), u), "overlap": Q_(_overlap(sa, sb), u),
            "axis_gaps": [Q_(g, u) for g in axis_gaps(a, b)]}


def _gm(name, pat):
    if pat is None or pat == "*":
        return True
    pats = pat if isinstance(pat, (list, tuple)) else [pat]
    return any(fnmatch.fnmatchcase(name, p) for p in pats)


def clash_report(elements: list[dict], unit: str, tolerance="2 mm", clearance=0,
                 rules: list[dict] | None = None, skip_same_group: bool = False,
                 only_groups: list | None = None, max_results: int = 10000,
                 allow_self_overlap: bool = False) -> dict:
    """Clash detection over a list of elements (see make_solid for the element dicts).

    unit: coordinate unit of the element dicts ("mm", "m", "ft").
    tolerance: overlap allowed before a pair is a HARD clash (default 2 mm).
    clearance: default minimum separation for every pair (default 0 = no soft check).
    rules: per-pair requirements, matched on the elements' "group" with wildcards:
      {"a": "tray*", "b": "busway*", "clearance": "300 mm"}               Euclidean separation
      {"a": "tray*", "b": "busway*", "axis_gap": "300 mm"}                 separation on >= 1 axis
      {"a": "pipe*", "b": "pdu_zone*", "forbid": true}                     any contact (dist == 0 incl.
                                                                           touching) is a violation
      {"a": "x", "b": "y", "ignore": true}                                 skip the pair entirely
    skip_same_group: skip CLEARANCE checks within one group (e.g. the segments of one service);
      a same-group pair that OVERLAPS by more than ``tolerance`` is still reported, in "self"
      (and makes ok False unless allow_self_overlap): model clash gates count every overlapping pair
      of solids, including two segments of one run that overlap at a bend or tee. Build runs with
      polyline_to_segments(joints="butt") so consecutive segments touch instead of overlapping.
    only_groups: if given, only pairs with at least one element in these groups are checked
      (e.g. new services against the background model).
    Returns {"hard": [...], "clearance": [...], "pairs_checked": n, "ok": bool} with each item
    {"a","b","group_a","group_b","overlap"/"distance"/"required"} (quantities in ``unit``)."""
    u = length_unit(unit)
    tol = L(tolerance, u, "tolerance")
    clr = L(clearance, u, "clearance")
    rules = rules or []
    prepared = []
    for r in rules:
        q = dict(r)
        for k in ("clearance", "axis_gap"):
            if k in q:
                q[k] = L(q[k], u, f"rules.{k}")
        prepared.append(q)
    sols = []
    for i, el in enumerate(elements):
        s = make_solid(el)
        if not s.id:
            s.id = f"#{i}"
        sols.append(s)
    max_need = max([clr] + [q.get("clearance", 0) for q in prepared] + [q.get("axis_gap", 0) for q in prepared])
    boxes = []
    for s in sols:
        lo, hi = s.aabb()
        boxes.append((lo - max_need / 2, hi + max_need / 2))
    order = sorted(range(len(sols)), key=lambda i: boxes[i][0][0])
    active: list[int] = []
    hard, soft, selfov = [], [], []
    n = 0
    only = set(only_groups) if only_groups else None

    def rule_for(ga, gb):
        for q in prepared:
            if (_gm(ga, q.get("a")) and _gm(gb, q.get("b"))) or (_gm(gb, q.get("a")) and _gm(ga, q.get("b"))):
                return q
        return None

    for i in order:
        lo_i = boxes[i][0]
        active = [j for j in active if boxes[j][1][0] >= lo_i[0]]
        for j in active:
            a, b = sols[j], sols[i]
            same = bool(skip_same_group and a.group and a.group == b.group)
            if only is not None and a.group not in only and b.group not in only:
                continue
            blo, bhi = boxes[i]
            alo, ahi = boxes[j]
            if np.any(alo > bhi) or np.any(blo > ahi):
                continue
            if same:
                alo2, ahi2 = a.aabb()
                blo2, bhi2 = b.aabb()
                if np.all(np.minimum(ahi2, bhi2) - np.maximum(alo2, blo2) > tol):
                    ov = _overlap(a, b)
                    if ov > tol:
                        selfov.append({"a": a.id, "b": b.id, "group_a": a.group, "group_b": b.group,
                                       "overlap": Q_(ov, u)})
                continue
            q = rule_for(a.group, b.group)
            if q and q.get("ignore"):
                continue
            n += 1
            ov = _overlap(a, b)
            if ov > tol:
                hard.append({"a": a.id, "b": b.id, "group_a": a.group, "group_b": b.group,
                             "overlap": Q_(ov, u)})
                continue
            if q and q.get("forbid"):
                d = _dist(a, b)
                if d <= 0:
                    soft.append({"a": a.id, "b": b.id, "group_a": a.group, "group_b": b.group,
                                 "rule": "forbid", "distance": Q_(d, u), "required": Q_(0, u)})
                continue
            if q and "axis_gap" in q:
                ea = {"shape": "box", "min": a.aabb()[0], "max": a.aabb()[1]}
                eb = {"shape": "box", "min": b.aabb()[0], "max": b.aabb()[1]}
                g = max(axis_gaps(ea, eb))
                if g < q["axis_gap"] - 1e-9:
                    soft.append({"a": a.id, "b": b.id, "group_a": a.group, "group_b": b.group,
                                 "rule": "axis_gap", "distance": Q_(g, u), "required": Q_(q["axis_gap"], u)})
                continue
            need = q["clearance"] if q and "clearance" in q else clr
            if need > 0:
                d = _dist(a, b)
                if d < need - 1e-9:
                    soft.append({"a": a.id, "b": b.id, "group_a": a.group, "group_b": b.group,
                                 "rule": "clearance", "distance": Q_(d, u), "required": Q_(need, u)})
            if len(hard) + len(soft) >= max_results:
                break
        active.append(i)
    return {"hard": hard, "clearance": soft, "self": selfov, "pairs_checked": n,
            "ok": not hard and not soft and (allow_self_overlap or not selfov),
            "n_hard": len(hard), "n_clearance": len(soft), "n_self": len(selfov)}


def _half_along(el: dict, v) -> float:
    """Half-extent of a segment / cylinder element's cross-section along direction v."""
    p0, p1 = np.asarray(el["p0"], float), np.asarray(el["p1"], float)
    _, side, up = _frame_along(p1 - p0)
    if "diameter" in el:
        w = h = float(el["diameter"])
    else:
        w, h = float(el["width"]), float(el["height"])
    v = np.asarray(v, float)
    return abs(v @ side) * w / 2 + abs(v @ up) * h / 2


def polyline_to_segments(points: list, width: float, height: float, group: str = "",
                         id_prefix: str = "seg", shape: str = "segment", pad: float = 0.0,
                         joints: str = "butt", extend_ends: bool | None = None) -> list[dict]:
    """Turn a service centreline polyline [[x,y,z],...] into swept segment elements for
    clash_report (shape "segment" w x h, or "cylinder" with diameter = width).

    joints (how consecutive segments meet at a bend):
      "butt"    (default) the outgoing segment owns the corner: it starts half the incoming
                segment's cross-section back from the corner point, and the incoming segment stops
                on the outgoing one's side face. Consecutive segments TOUCH and never overlap, so a
                checker that counts every overlap > tolerance between ANY two solids -- including
                two segments of the same run, as model clash gates do -- finds no self-clash, and the
                corner is still closed (no gap). Straight continuations simply abut.
      "overlap" both segments run through the corner (each lengthened by half its cross-section):
                the corner overlaps by ~half the width -- a HARD clash under such a gate.
      "centre"  segments end exactly at the centreline points (corner notch overlaps too).
    p0 / p1 of each returned element ARE the solid's end faces: model the IFC segment with exactly
    these end points and cross-section. Each element also carries "axis_p0"/"axis_p1" (the
    centreline points it came from). A branch (tee) must likewise stop on the main's side face:
    end it half the main's cross-section short of the main's centreline.
    pad (e.g. insulation) grows the cross-section; butt joints are sized on the padded section, so
    the insulated envelopes touch at a bend and the bare bodies stand ``pad`` apart."""
    if extend_ends is not None:                     # backwards compatibility
        joints = "overlap" if extend_ends else "centre"
    if joints not in ("butt", "overlap", "centre"):
        raise ValueError("joints must be 'butt', 'overlap' or 'centre'")
    pts = [np.asarray(p, float) for p in points]
    out = []
    for k in range(len(pts) - 1):
        el = {"shape": shape, "p0": pts[k].tolist(), "p1": pts[k + 1].tolist(), "group": group,
              "id": f"{id_prefix}{k + 1}", "pad": pad,
              "axis_p0": pts[k].tolist(), "axis_p1": pts[k + 1].tolist()}
        if shape == "cylinder":
            el["diameter"] = width
        else:
            el["width"], el["height"] = width, height
        if np.linalg.norm(pts[k + 1] - pts[k]) < 1e-12:
            raise ValueError(f"polyline point {k + 1} repeats point {k}")
        out.append(el)
    if joints == "overlap" and shape != "capsule":
        for el in out:
            el["extend"] = width / 2 if shape == "cylinder" else max(width, height) / 2
        return out
    if joints == "centre" or shape == "capsule":
        return out
    padded = []
    for el in out:
        q = dict(el)
        if "diameter" in q:
            q["diameter"] = q["diameter"] + 2 * pad
        else:
            q["width"], q["height"] = q["width"] + 2 * pad, q["height"] + 2 * pad
        padded.append(q)
    starts = [np.asarray(e["p0"], float) for e in out]
    ends = [np.asarray(e["p1"], float) for e in out]
    for k in range(1, len(out)):
        P = pts[k]
        da = (pts[k] - pts[k - 1]) / np.linalg.norm(pts[k] - pts[k - 1])
        db = (pts[k + 1] - pts[k]) / np.linalg.norm(pts[k + 1] - pts[k])
        if abs(da @ db) > 1 - 1e-9:
            if da @ db < 0:
                raise ValueError(f"polyline reverses on itself at point {k}")
            continue                                  # straight continuation: faces abut at P
        if abs(da @ db) > 1e-9:
            raise ValueError(f"butt joints need perpendicular bends (point {k}); use joints='overlap'")
        a = _half_along(padded[k], da)                # outgoing's half-size along incoming dir
        b = _half_along(padded[k - 1], db)            # incoming's half-size along outgoing dir
        ends[k - 1] = P - da * a
        starts[k] = P - db * b
    for k, el in enumerate(out):
        v = ends[k] - starts[k]
        if v @ (pts[k + 1] - pts[k]) <= 1e-9:
            raise ValueError(f"segment {el['id']} is shorter than the bends' cross-sections")
        el["p0"], el["p1"] = starts[k].tolist(), ends[k].tolist()
        if pad:
            el["extend"] = -pad                       # pad grows the cross-section, not the length
    return out


def ifc_mesh_clash(path, tolerance="2 mm", ignore_classes=("IfcFeatureElement",),
                   max_results: int = 500) -> dict:
    """Solid clashes between every pair of elements of a written IFC model, on the real meshes.

    Runs both IfcOpenShell detectors that BIM clash gates use and unions them:
      "intersection"  protrusion deeper than ``tolerance``;
      "collision"     triangles of two solids cross AT ANY DEPTH (touching faces are allowed). This
                      one ignores the tolerance: a joint "sunk" 0.1 mm for contact is a clash.
    Segments must therefore end on EXACTLY the coordinate of the face they meet (same number, 0
    overlap); connectivity checks accept touching faces.
    Returns {"ok", "n", "clashes": [{"a","b","class_a","class_b","tests"}], "elements": n}.
    Needs ifcopenshell with the BVH clash tree (0.8.x)."""
    import ifcopenshell
    import ifcopenshell.geom as geom
    f = ifcopenshell.open(str(path))
    els = [e for e in f.by_type("IfcElement")
           if e.Representation is not None and not any(e.is_a(c) for c in ignore_classes)]
    if len(els) < 2:
        return {"ok": True, "n": 0, "clashes": [], "elements": len(els)}
    tree = geom.tree()
    it = geom.iterator(geom.settings(), f, 1, include=els)
    if not it.initialize():
        raise RuntimeError("no element of the model has geometry that can be tessellated")
    try:
        while True:
            tree.add_element(it.get())
            if not it.next():
                break
    except RuntimeError as e:
        raise RuntimeError(f"ifcopenshell {ifcopenshell.version} has no mesh clash tree ({e}); "
                           "run this in an environment with ifcopenshell 0.8.x") from e
    tol_m = float(L(tolerance, "m", "tolerance"))
    found: dict = {}
    for test, res in (("intersection", tree.clash_intersection_many(els, els, tolerance=tol_m, check_all=False)),
                      ("collision", tree.clash_collision_many(els, els, allow_touching=False))):
        for c in res:
            ga, gb = c.a.get_argument(0), c.b.get_argument(0)
            if ga == gb:
                continue
            d = found.setdefault(frozenset((ga, gb)), {
                "a": c.a.get_argument(2) or ga, "b": c.b.get_argument(2) or gb,
                "class_a": c.a.is_a(), "class_b": c.b.is_a(), "tests": []})
            if test not in d["tests"]:
                d["tests"].append(test)
    out = sorted(found.values(), key=lambda d: (d["a"], d["b"]))
    return {"ok": not out, "n": len(out), "clashes": out[:max_results], "elements": len(els)}
