"""Overhead-services coordination check (data halls, plant rooms, corridors): the code rules a
mechanical clash checker does not see.

Elements are axis-aligned boxes in one length unit with z measured from finished floor::

    {"id": "CT-1-01", "kind": "tray", "service": "cable_tray", "min": [x0, y0, z0], "max": [x1, y1, z1]}

kind: "tray" | "busway" | "pipe" (box INCLUDING insulation) | "duct" | "sprinkler" (z_min = deflector) |
"pdu" | "rack" | "crah" | "column" | "containment" | "support" | anything else (background).

Rules checked by :func:`overhead_check` (each can be switched off or re-valued):

- clear_height     underside of every overhead element above finished floor >= ``clear_height``
                   (elements entirely below finished floor are under-floor and exempt; equipment on the
                   floor -- racks, PDUs, CRAHs, columns, containment walls -- is exempt)
- stack_headroom   two pathways (tray / busway / pipe / duct) overlapping in plan and stacked: the gap
                   between the lower one's top and the upper one's underside >= ``stack_headroom``
                   (ANSI/TIA-569 access space, cited by TIA-942). 0 disables.
- sprinkler_clear  any element whose plan footprint is within ``sprinkler_radius`` of a head and whose
                   top is above (deflector - ``sprinkler_clearance``): violation (NFPA 13 clear space
                   below deflectors).
- obstruction      an obstruction whose top is within ``obstruction_band`` below a deflector must be
                   horizontally >= min(3 x its depth, cap) from the head (NFPA 13 "three times" rule).
- wide_obstruction an element wider than ``wide_width`` in plan with a head above it must have a head
                   beneath it (a sprinkler whose deflector is below the obstruction's underside and whose
                   plan point is inside its footprint).
- separation       tray vs busway (power vs telecom) separated by >= ``power_telecom_gap`` on at least
                   one axis.
- pdu_space        no pipe inside the dedicated space: PDU footprint extruded ``pdu_space`` above it.
- hard_clash       any two elements whose boxes overlap by more than ``clash_tolerance`` on every
                   axis (the model clash gate: "one solid overlapping another by > 2 mm")
- joint_overlap    the same, between two pathway elements of ONE service: segments that meet at a
                   bend or tee must touch, not overlap (each segment ends on the other's face) --
                   clash gates count these pairs too. Build runs with
                   plephys.geom.clash.polyline_to_segments(joints="butt").
- connectivity     each service's elements form one connected network (gaps <= ``joint_tolerance``) and
                   one element lies within ``entry_reach`` of that service's entry point.

:func:`ifc_overhead_elements` reads these element dicts back from a written IFC file (world
bounding boxes of the real geometry), so the check runs on the delivered model.

Returns {"ok", "violations": [{"rule", "id", "other", "detail"}], "by_rule": {rule: n}, "networks": ...}.
Every threshold is an input: take the values from the project documents.
"""

from __future__ import annotations

import numpy as np

from ._common import L, length_unit

__all__ = ["overhead_check", "ifc_overhead_elements"]

PATHWAYS = {"tray", "busway", "pipe", "duct"}
FLOOR_EQUIPMENT = {"pdu", "rack", "crah", "column", "containment", "wall", "floor", "door", "cabinet"}


def _box(e):
    lo = np.asarray(e["min"], float)
    hi = np.asarray(e["max"], float)
    return np.minimum(lo, hi), np.maximum(lo, hi)


def _plan_gap(a, b) -> float:
    """Largest plan-axis gap (0 if the footprints overlap or touch)."""
    (alo, ahi), (blo, bhi) = a, b
    gx = max(blo[0] - ahi[0], alo[0] - bhi[0], 0.0)
    gy = max(blo[1] - ahi[1], alo[1] - bhi[1], 0.0)
    return float(np.hypot(gx, gy))


def _plan_overlap(a, b, eps=1e-6) -> bool:
    (alo, ahi), (blo, bhi) = a, b
    return (min(ahi[0], bhi[0]) - max(alo[0], blo[0]) > eps and
            min(ahi[1], bhi[1]) - max(alo[1], blo[1]) > eps)


def _gap3(a, b) -> float:
    (alo, ahi), (blo, bhi) = a, b
    g = np.maximum(np.maximum(blo - ahi, alo - bhi), 0.0)
    return float(np.linalg.norm(g))


def _axis_gap(a, b) -> float:
    (alo, ahi), (blo, bhi) = a, b
    return float(np.max(np.maximum(blo - ahi, alo - bhi)))


def overhead_check(elements: list, unit: str = "mm", *, clear_height="2600 mm", stack_headroom="300 mm",
                   sprinkler_clearance="460 mm", sprinkler_radius="0 mm", obstruction_band="450 mm",
                   obstruction_factor: float = 3.0, obstruction_cap="610 mm", wide_width="1200 mm",
                   power_telecom_gap="300 mm", pdu_space="1800 mm", entries: dict | None = None,
                   entry_reach="2500 mm", joint_tolerance="2 mm", power_kinds=("busway",),
                   telecom_kinds=("tray",), clash_tolerance="2 mm", max_per_rule: int = 200) -> dict:
    """Check overhead services against clearance / access / sprinkler / separation / connectivity
    rules (see module docstring). entries: {service: [x, y] or [x, y, z]} service entry points.
    clash_tolerance: None disables hard_clash / joint_overlap. Pass EVERY modelled element (the
    background too: racks, columns, heads, containment, supports), read back from the written
    model where possible (plephys.geom.ifc.ifc_bboxes), not from the script's own lists."""
    u = length_unit(unit)
    H = L(clear_height, u, "clear_height")
    SH = L(stack_headroom, u, "stack_headroom")
    SC = L(sprinkler_clearance, u, "sprinkler_clearance")
    SR = L(sprinkler_radius, u, "sprinkler_radius")
    OB = L(obstruction_band, u, "obstruction_band")
    OC = L(obstruction_cap, u, "obstruction_cap")
    WW = L(wide_width, u, "wide_width")
    PT = L(power_telecom_gap, u, "power_telecom_gap")
    PS = L(pdu_space, u, "pdu_space")
    ER = L(entry_reach, u, "entry_reach")
    JT = L(joint_tolerance, u, "joint_tolerance")
    CT = None if clash_tolerance is None else L(clash_tolerance, u, "clash_tolerance")

    els = []
    for i, e in enumerate(elements):
        b = _box(e)
        els.append({"id": e.get("id") or f"#{i}", "kind": (e.get("kind") or "").lower(),
                    "service": e.get("service") or "", "box": b})
    out: list[dict] = []
    counts: dict[str, int] = {}

    def add(rule, a, other, detail):
        counts[rule] = counts.get(rule, 0) + 1
        if counts[rule] <= max_per_rule:
            out.append({"rule": rule, "id": a, "other": other, "detail": detail})

    heads = [e for e in els if e["kind"] == "sprinkler"]
    paths = [e for e in els if e["kind"] in PATHWAYS]
    overhead = [e for e in els if e["kind"] not in FLOOR_EQUIPMENT]

    # hard clashes (AABB overlap on every axis > tolerance), same-service joints reported apart
    if CT is not None and len(els) > 1:
        lo_all = np.array([e["box"][0] for e in els])
        hi_all = np.array([e["box"][1] for e in els])
        for i in range(len(els) - 1):
            ov = (np.minimum(hi_all[i], hi_all[i + 1:]) - np.maximum(lo_all[i], lo_all[i + 1:])).min(1)
            for j in np.nonzero(ov > CT + 1e-9)[0]:
                a, b = els[i], els[i + 1 + j]
                same = (a["kind"] in PATHWAYS and b["kind"] in PATHWAYS and a["service"]
                        and a["service"] == b["service"])
                add("joint_overlap" if same else "hard_clash", a["id"], b["id"],
                    f"overlap {ov[j]:.1f} {unit} > {CT:g}" + (" (same service: end one segment on the "
                                                               "other's face)" if same else ""))

    # clear height
    if H > 0:
        for e in overhead:
            lo, hi = e["box"]
            if hi[2] <= 1e-9:
                continue                       # under-floor
            if lo[2] < H - 1e-6:
                add("clear_height", e["id"], None, f"underside {lo[2]:.0f} < {H:.0f} {unit} above finished floor")

    # stacked pathways access headroom
    if SH > 0:
        for i, a in enumerate(paths):
            for b in paths[i + 1:]:
                if a["service"] and a["service"] == b["service"]:
                    continue
                if not _plan_overlap(a["box"], b["box"]):
                    continue
                lo_e, up_e = (a, b) if a["box"][0][2] <= b["box"][0][2] else (b, a)
                gap = up_e["box"][0][2] - lo_e["box"][1][2]
                if gap < SH - 1e-6:
                    add("stack_headroom", lo_e["id"], up_e["id"],
                        f"{gap:.0f} {unit} of access below {up_e['id']}, needs {SH:.0f}")

    # sprinklers: clear space below deflector, obstruction offset, wide obstructions
    for h in heads:
        hlo, hhi = h["box"]
        defl = hlo[2]
        hp = (hlo[:2] + hhi[:2]) / 2
        for e in els:
            if e is h or e["kind"] in ("sprinkler", "support") or e["kind"] in FLOOR_EQUIPMENT - {"containment"}:
                continue
            lo, hi = e["box"]
            if hi[2] > defl + 1e-6 and lo[2] >= defl:      # entirely above the deflector
                continue
            gx = max(lo[0] - hp[0], hp[0] - hi[0], 0.0)
            gy = max(lo[1] - hp[1], hp[1] - hi[1], 0.0)
            dplan = float(np.hypot(gx, gy))
            if dplan <= SR + 1e-6 and hi[2] > defl - SC + 1e-6 and lo[2] < defl:
                add("sprinkler_clearance", e["id"], h["id"],
                    f"top {hi[2]:.0f} within {SC:.0f} below deflector {defl:.0f}")
            elif hi[2] > defl - OB and lo[2] < defl and e["kind"] in PATHWAYS | {"containment"}:
                depth = min(hi[2], defl) - lo[2]
                need = min(obstruction_factor * depth, OC)
                if dplan < need - 1e-6:
                    add("sprinkler_obstruction", e["id"], h["id"],
                        f"{dplan:.0f} {unit} from head, needs {need:.0f} (x{obstruction_factor} of {depth:.0f} deep)")
    if WW > 0 and heads:
        for e in els:
            if e["kind"] not in PATHWAYS | {"containment"}:
                continue
            lo, hi = e["box"]
            if hi[2] <= 0:
                continue
            width = min(hi[0] - lo[0], hi[1] - lo[1])
            if width <= WW:
                continue
            beneath = [h for h in heads if lo[0] <= (h["box"][0][0] + h["box"][1][0]) / 2 <= hi[0]
                       and lo[1] <= (h["box"][0][1] + h["box"][1][1]) / 2 <= hi[1] and h["box"][0][2] < lo[2]]
            if not beneath:
                add("wide_obstruction", e["id"], None, f"{width:.0f} {unit} wide with no head beneath")

    # power / telecom separation
    if PT > 0:
        pw = [e for e in els if e["kind"] in power_kinds]
        tc = [e for e in els if e["kind"] in telecom_kinds]
        for a in pw:
            for b in tc:
                g = _axis_gap(a["box"], b["box"])
                if g < PT - 1e-6 and _gap3(a["box"], b["box"]) < PT * 2:
                    add("power_telecom_separation", a["id"], b["id"], f"{g:.0f} < {PT:.0f} {unit} on every axis")

    # PDU dedicated space
    if PS > 0:
        for p in (e for e in els if e["kind"] == "pdu"):
            plo, phi = p["box"]
            zone = (np.array([plo[0], plo[1], phi[2]]), np.array([phi[0], phi[1], phi[2] + PS]))
            for e in els:
                if e["kind"] != "pipe":
                    continue
                lo, hi = e["box"]
                if np.all(np.minimum(hi, zone[1]) - np.maximum(lo, zone[0]) > 1e-6):
                    add("pdu_dedicated_space", e["id"], p["id"], f"pipe inside {PS:.0f} {unit} above PDU")

    # connectivity per service + entry reach
    nets = {}
    services = sorted({e["service"] for e in paths if e["service"]})
    for s in services:
        segs = [e for e in paths if e["service"] == s]
        n = len(segs)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i in range(n):
            for j in range(i + 1, n):
                if _gap3(segs[i]["box"], segs[j]["box"]) <= JT + 1e-6:
                    parent[find(i)] = find(j)
        comps: dict[int, list[str]] = {}
        for i in range(n):
            comps.setdefault(find(i), []).append(segs[i]["id"])
        info = {"segments": n, "components": len(comps)}
        if len(comps) > 1:
            parts = sorted(comps.values(), key=len)
            add("connectivity", s, None, f"{len(comps)} separate networks; smallest: {parts[0][:5]}")
        if entries and s in entries:
            pt = np.asarray(entries[s], float)
            d = min(float(np.linalg.norm(np.maximum(np.maximum(e["box"][0][:len(pt)] - pt,
                                                                 pt - e["box"][1][:len(pt)]), 0)))
                    for e in segs)
            info["entry_distance"] = d
            if d > ER + 1e-6:
                add("entry", s, None, f"nearest segment {d:.0f} {unit} from the entry {list(pt)}, needs <= {ER:.0f}")
        nets[s] = info
    for s in (entries or {}):
        if s not in nets:
            add("entry", s, None, "no segments for this service")
    return {"ok": not out, "violations": out, "by_rule": counts, "networks": nets, "unit": unit}


IFC_KINDS = {
    "IfcCableCarrierSegment": "tray", "IfcCableSegment": "busway", "IfcPipeSegment": "pipe",
    "IfcDuctSegment": "duct", "IfcFireSuppressionTerminal": "sprinkler", "IfcFurniture": "rack",
    "IfcColumn": "column", "IfcUnitaryEquipment": "crah", "IfcElectricDistributionBoard": "pdu",
    "IfcDoor": "door", "IfcWall": "wall", "IfcCovering": "floor", "IfcSlab": "floor",
    "IfcElementAssembly": "support", "IfcCableCarrierFitting": "tray", "IfcCableFitting": "busway",
    "IfcPipeFitting": "pipe", "IfcDuctFitting": "duct",
}


def ifc_overhead_elements(src, kinds: dict | None = None, service=None, floor_z: float = 0.0,
                          exclude: list | None = None) -> list[dict]:
    """Element dicts for :func:`overhead_check` read from an IFC model (path or ifcopenshell file):
    world AABBs of the tessellated geometry in the model's length unit, z shifted by -floor_z.

    kind: from the IFC class (IFC_KINDS, overridable with ``kinds`` {class or ObjectType
    substring: kind}); IfcBuildingElementProxy / anything unmapped whose ObjectType or Name
    contains "contain" -> "containment", "support"/"hanger" -> "support", else the class name.
    service: callable(element dict with "name", "tag", "group") -> service id; default the Name
    with a trailing "-<number>" stripped (CT-1-03 -> CT-1), else the Tag."""
    import re
    from .ifc import _open, ifc_bboxes
    f = _open(src)
    km = dict(IFC_KINDS)
    km.update(kinds or {})
    out = []
    for b in ifc_bboxes(f, exclude=exclude or ["IfcOpeningElement", "IfcSpace", "IfcVirtualElement"]):
        el = f.by_guid(b["id"])
        otype = (getattr(el, "ObjectType", None) or "")
        name = b.get("name") or ""
        cls = b["group"]
        kind = None
        for k, v in (kinds or {}).items():
            if k not in IFC_KINDS and k.lower() in (otype + " " + name).lower():
                kind = v
        if kind is None:
            text = (otype + " " + name).lower()
            if "support" in text or "hanger" in text:
                kind = "support"
            elif cls in km:
                kind = km[cls]
            elif "contain" in text:
                kind = "containment"
            else:
                kind = cls
        tag = getattr(el, "Tag", None) or ""
        d = {"id": name or b["id"], "guid": b["id"], "kind": kind, "group": cls, "name": name, "tag": tag,
             "min": [b["min"][0], b["min"][1], b["min"][2] - floor_z],
             "max": [b["max"][0], b["max"][1], b["max"][2] - floor_z]}
        if service is not None:
            d["service"] = service(d)
        elif kind in PATHWAYS:
            d["service"] = re.sub(r"[-_ ]?\d+$", "", name) if name else tag
        out.append(d)
    return out
