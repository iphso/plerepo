"""IFC4 reading, scripted model building and validation with ifcopenshell (0.8.x / 0.9.x).

Reading
- ifc_summary: schema, units (project length unit and its scale to metres), class counts,
  spatial tree (site / building / storeys with elevations), spaces.
- ifc_elements: per element GlobalId, class, Name, ObjectType, PredefinedType, Tag, container,
  type, property sets and quantity sets (ifcopenshell.util.element.get_psets), placement origin.
- ifc_bboxes: world-coordinate axis-aligned bounding boxes from the tessellated geometry
  (ifcopenshell.geom iterator, use-world-coords) - directly usable by geom.clash.clash_report.

Writing (IfcModelBuilder)
- Entities are created directly with ``file.create_entity`` (stable across ifcopenshell
  versions): IfcProject -> IfcSite -> IfcBuilding -> IfcBuildingStorey aggregation, elements
  contained in storeys (IfcRelContainedInSpatialStructure), spaces aggregated under storeys,
  property sets via IfcRelDefinesByProperties, quantities via IfcElementQuantity.
- Units: project length unit "mm" (IfcSIUnit LENGTHUNIT MILLI METRE) or "m"; every coordinate
  you pass to the builder is in that unit. (If you instead use ifcopenshell.api
  geometry.edit_object_placement, its matrix translations are in SI metres by default
  (is_si=True) even in a millimetre project.)
- Geometry: Body / SweptSolid IfcExtrudedAreaSolid. Boxes use an IfcRectangleProfileDef centred
  on the footprint centre with the object placement rotated about that centre (so a facing
  rotation is a rotation about the footprint centre). Swept segments (tray, duct, pipe,
  busway) are extruded from p0 along the unit direction p0->p1 by |p1 - p0| with a rectangle
  (width horizontal, height in the vertical plane) or circle profile. All profile points are 2D.
- Element classes for services: IfcCableCarrierSegment (CABLETRAYSEGMENT), IfcCableSegment
  (BUSBARSEGMENT), IfcDuctSegment (RIGIDSEGMENT), IfcPipeSegment (RIGIDSEGMENT).

Validation: ifcopenshell.validate (schema types, cardinalities, inverse attributes and, with
express_rules=True, the EXPRESS WHERE rules and functions).
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


def _ifc():
    import ifcopenshell
    return ifcopenshell


def _open(src):
    if hasattr(src, "by_type"):
        return src
    return _ifc().open(str(src))


def _unit_scale(f):
    import ifcopenshell.util.unit as uu
    return float(uu.calculate_unit_scale(f))


def _length_unit_name(f):
    s = _unit_scale(f)
    for nm, v in (("mm", 1e-3), ("m", 1.0), ("cm", 1e-2), ("ft", 0.3048), ("in", 0.0254)):
        if abs(s - v) < 1e-12:
            return nm
    return f"{s} m"


def ifc_summary(src) -> dict:
    """Overview of an IFC file: schema, project, length unit (name and metres per unit),
    product counts per class, spatial structure (sites / buildings / storeys + elevations),
    and number of spaces. Use it first to learn what a model contains."""
    f = _open(src)
    import ifcopenshell.util.element as ue
    prods = Counter(e.is_a() for e in f.by_type("IfcProduct"))
    tree = []
    for site in f.by_type("IfcSite"):
        sd = {"name": site.Name, "buildings": []}
        for b in ue.get_decomposition(site):
            if b.is_a("IfcBuilding"):
                storeys = [{"name": s.Name, "elevation": s.Elevation, "elements": len(ue.get_contained(s))}
                           for s in ue.get_decomposition(b) if s.is_a("IfcBuildingStorey")]
                storeys.sort(key=lambda s: (s["elevation"] is None, s["elevation"] or 0))
                sd["buildings"].append({"name": b.Name, "storeys": storeys})
        tree.append(sd)
    proj = f.by_type("IfcProject")
    return {"schema": f.schema, "project": proj[0].Name if proj else None,
            "length_unit": _length_unit_name(f), "metres_per_unit": _unit_scale(f),
            "products": dict(sorted(prods.items())), "spatial": tree,
            "spaces": len(f.by_type("IfcSpace"))}


def _placement_origin(el):
    import ifcopenshell.util.placement as up
    if getattr(el, "ObjectPlacement", None) is None:
        return None
    try:
        m = up.get_local_placement(el.ObjectPlacement)
        return [float(v) for v in m[:3, 3]]
    except Exception:  # noqa: BLE001
        return None


def ifc_elements(src, ifc_class: str = "IfcElement", psets: bool = True, quantities: bool = True,
                 name: str | None = None, limit: int | None = None) -> list[dict]:
    """Elements of a class (subclasses included) with attributes, psets and quantities.

    ifc_class: e.g. "IfcWall", "IfcBeam", "IfcSpace", "IfcFurniture", "IfcProduct".
    name: keep only elements whose Name contains this text (case-insensitive).
    Each record: GlobalId, class, Name, ObjectType, PredefinedType (attribute as stored),
    type_effective (ObjectType when USERDEFINED, else the predefined type, falling back to the
    type object's), Tag, Description, container
    (storey / space name), type (type object name), origin (placement translation in project
    units), psets {pset: {prop: value}}, qtos {qto: {quantity: value}}."""
    f = _open(src)
    import ifcopenshell.util.element as ue
    out = []
    for el in f.by_type(ifc_class):
        if name and name.lower() not in (el.Name or "").lower():
            continue
        cont = ue.get_container(el) if el.is_a("IfcElement") else ue.get_aggregate(el)
        typ = ue.get_type(el)
        rec = {"GlobalId": el.GlobalId, "class": el.is_a(), "Name": el.Name,
               "ObjectType": getattr(el, "ObjectType", None),
               "PredefinedType": getattr(el, "PredefinedType", None),
               "type_effective": ue.get_predefined_type(el),
               "Tag": getattr(el, "Tag", None), "Description": el.Description,
               "LongName": getattr(el, "LongName", None),
               "container": cont.Name if cont else None, "type": typ.Name if typ else None,
               "origin": _placement_origin(el)}
        if psets:
            rec["psets"] = {k: {kk: vv for kk, vv in v.items() if kk != "id"}
                            for k, v in ue.get_psets(el, psets_only=True).items()}
        if quantities:
            rec["qtos"] = {k: {kk: vv for kk, vv in v.items() if kk != "id"}
                           for k, v in ue.get_psets(el, qtos_only=True).items()}
        out.append(rec)
        if limit and len(out) >= limit:
            break
    return out


def ifc_spaces(src, geometry: bool = True) -> list[dict]:
    """Spaces with Name / LongName, storey, psets, quantities and (geometry=True) world bounding
    box and plan area of the bounding box, in project units."""
    recs = ifc_elements(src, "IfcSpace")
    if geometry and recs:
        bb = {b["id"]: b for b in ifc_bboxes(src, ["IfcSpace"])}
        for r in recs:
            b = bb.get(r["GlobalId"])
            if b:
                r["bbox"] = [b["min"], b["max"]]
    return recs


def ifc_bboxes(src, classes: list | None = None, unit: str = "project", exclude: list | None = None,
               threads: int | None = None) -> list[dict]:
    """World axis-aligned bounding boxes of element geometry (tessellated with ifcopenshell.geom,
    use-world-coords), as clash_report element dicts:
    {"shape": "box", "min": [x,y,z], "max": [x,y,z], "id": GlobalId, "group": class, "name"}.

    classes: IFC classes to include (default all IfcElement + IfcSpace); exclude: classes to skip
    (default IfcOpeningElement). unit: "project" (model length unit) or "m".
    threads: tessellation threads (default: all CPUs; large authoring-tool exports take a while).
    For IfcBuilding / IfcSite solids pass classes=["IfcBuilding"]."""
    import ifcopenshell.geom
    f = _open(src)
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    scale = 1.0 if unit == "m" else 1.0 / _unit_scale(f)
    incl = []
    for c in (classes or ["IfcElement", "IfcSpace"]):
        incl += f.by_type(c)
    excl = set(exclude or ["IfcOpeningElement"])
    incl = [e for e in incl if e.is_a() not in excl and getattr(e, "Representation", None)]
    if not incl:
        return []
    import os
    it = ifcopenshell.geom.iterator(settings, f, num_threads=threads or os.cpu_count() or 1, include=incl)
    out = []
    if it.initialize():
        while True:
            shp = it.get()
            v = np.array(shp.geometry.verts, float).reshape(-1, 3) * scale
            if len(v):
                el = f.by_guid(shp.guid)
                out.append({"shape": "box", "min": v.min(0).tolist(), "max": v.max(0).tolist(),
                            "id": shp.guid, "group": el.is_a(), "name": el.Name})
            if not it.next():
                break
    return out


def validate_ifc(src, express_rules: bool = False) -> dict:
    """Validate an IFC file with ifcopenshell.validate (schema; plus EXPRESS WHERE rules when
    express_rules=True). Returns {"valid": bool, "issues": [{"level","message",...}], "n": n}."""
    import ifcopenshell.validate as iv
    f = _open(src)
    log = iv.json_logger()
    iv.validate(f, log, express_rules=express_rules)
    issues = []
    for st in log.statements:
        d = {k: (str(v) if not isinstance(v, (str, int, float, type(None))) else v) for k, v in st.items()}
        issues.append(d)
    errors = [i for i in issues if str(i.get("level", "error")).lower() in ("error", "critical")]
    return {"valid": not errors, "issues": issues, "n": len(issues)}


# ------------------------------------------------------------------------------- writing

_SEGMENT_DEFAULTS = {"IfcCableCarrierSegment": "CABLETRAYSEGMENT", "IfcCableSegment": "BUSBARSEGMENT",
                     "IfcDuctSegment": "RIGIDSEGMENT", "IfcPipeSegment": "RIGIDSEGMENT"}


class IfcModelBuilder:
    """Build a minimal valid IFC4 model by script.

    b = IfcModelBuilder("Hall", length_unit="mm", storeys=[("Level 0", 0.0)])
    b.add_box("IfcFurniture", "R01", x=1000, y=2000, z=0, dx=600, dy=1200, dz=2200, rotation=180,
              predefined_type="USERDEFINED", object_type="Rack", psets={"Pset_DCM_Rack": {...}})
    b.add_segment("IfcCableCarrierSegment", "TRAY-1", [0,0,3000], [5000,0,3000], width=300, height=100)
    b.add_segment("IfcPipeSegment", "CHW-1", p0, p1, diameter=150)
    b.add_space("HALL", [[0,0],[27000,0],[27000,21000],[0,21000]], z=0, height=4000)
    b.write("model.ifc"); b.validate(express_rules=True)

    All coordinates are world coordinates in ``length_unit``; storey placements sit at their
    elevations and element placements are expressed relative to their storey. Methods return
    the GlobalId of the created element; ``self.file`` is the ifcopenshell file for anything
    more specialised."""

    def __init__(self, project_name: str = "Project", length_unit: str = "mm", site_name: str = "Site",
                 building_name: str = "Building", storeys: list | None = None, schema: str = "IFC4",
                 deterministic_seed: str | None = None):
        import ifcopenshell
        import ifcopenshell.guid
        self._guid_new = ifcopenshell.guid.new
        self._seed = deterministic_seed
        self._n = 0
        self.unit = length_unit
        f = self.file = ifcopenshell.file(schema=schema)
        if length_unit == "mm":
            lu = f.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Prefix="MILLI", Name="METRE")
        elif length_unit == "m":
            lu = f.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Name="METRE")
        else:
            raise ValueError("length_unit must be 'mm' or 'm'")
        au = f.create_entity("IfcSIUnit", UnitType="AREAUNIT", Name="SQUARE_METRE")
        vu = f.create_entity("IfcSIUnit", UnitType="VOLUMEUNIT", Name="CUBIC_METRE")
        an = f.create_entity("IfcSIUnit", UnitType="PLANEANGLEUNIT", Name="RADIAN")
        units = f.create_entity("IfcUnitAssignment", Units=[lu, au, vu, an])
        self._origin = self._ax3([0.0, 0.0, 0.0])
        self.context = f.create_entity("IfcGeometricRepresentationContext", ContextIdentifier=None,
                                       ContextType="Model", CoordinateSpaceDimension=3,
                                       Precision=1e-5, WorldCoordinateSystem=self._origin,
                                       TrueNorth=f.create_entity("IfcDirection", DirectionRatios=[0.0, 1.0]))
        self.body = f.create_entity("IfcGeometricRepresentationSubContext", ContextIdentifier="Body",
                                    ContextType="Model", ParentContext=self.context, TargetView="MODEL_VIEW")
        self.project = f.create_entity("IfcProject", GlobalId=self._guid(), Name=project_name,
                                       RepresentationContexts=[self.context], UnitsInContext=units)
        self.site_placement = self._lp(None, [0, 0, 0])
        self.site = f.create_entity("IfcSite", GlobalId=self._guid(), Name=site_name,
                                    ObjectPlacement=self.site_placement, CompositionType="ELEMENT")
        self.building_placement = self._lp(self.site_placement, [0, 0, 0])
        self.building = f.create_entity("IfcBuilding", GlobalId=self._guid(), Name=building_name,
                                        ObjectPlacement=self.building_placement, CompositionType="ELEMENT")
        self._agg(self.project, [self.site])
        self._agg(self.site, [self.building])
        self.storeys = {}
        self._contained = {}
        self._spaces = {}
        for nm, elev in (storeys or [("Level 0", 0.0)]):
            self.add_storey(nm, elev)

    # -- primitives
    def _guid(self):
        if self._seed is None:
            return self._guid_new()
        import uuid
        import ifcopenshell.guid as g
        self._n += 1
        return g.compress(uuid.uuid5(uuid.NAMESPACE_URL, f"{self._seed}/{self._n}").hex)

    def _pt(self, p):
        return self.file.create_entity("IfcCartesianPoint", Coordinates=[float(v) for v in p])

    def _dir(self, d):
        return self.file.create_entity("IfcDirection", DirectionRatios=[float(v) for v in d])

    def _ax3(self, p, axis=None, ref=None):
        return self.file.create_entity("IfcAxis2Placement3D", Location=self._pt(p),
                                       Axis=self._dir(axis) if axis is not None else None,
                                       RefDirection=self._dir(ref) if ref is not None else None)

    def _lp(self, rel, p, axis=None, ref=None):
        return self.file.create_entity("IfcLocalPlacement", PlacementRelTo=rel,
                                       RelativePlacement=self._ax3(p, axis, ref))

    def _agg(self, parent, children):
        self.file.create_entity("IfcRelAggregates", GlobalId=self._guid(), RelatingObject=parent,
                                RelatedObjects=list(children))

    def _storey(self, storey):
        if storey is None:
            return next(iter(self.storeys.values()))
        return self.storeys[storey]

    def _contain(self, storey, el):
        self._contained.setdefault(storey.GlobalId, (storey, []))[1].append(el)

    def _shape(self, items, rep_type="SweptSolid"):
        rep = self.file.create_entity("IfcShapeRepresentation", ContextOfItems=self.body,
                                      RepresentationIdentifier="Body", RepresentationType=rep_type,
                                      Items=list(items))
        return self.file.create_entity("IfcProductDefinitionShape", Representations=[rep])

    def _make(self, ifc_class, name, placement, shape, predefined_type, object_type, tag=None,
              description=None):
        kw = dict(GlobalId=self._guid(), Name=name, ObjectPlacement=placement, Representation=shape)
        if object_type is not None:
            kw["ObjectType"] = object_type
        if description is not None:
            kw["Description"] = description
        if tag is not None and "Tag" in self._attr_names(ifc_class):
            kw["Tag"] = tag
        if predefined_type is not None:
            kw["PredefinedType"] = predefined_type
        elif object_type is not None and "PredefinedType" in self._attr_names(ifc_class):
            kw["PredefinedType"] = "USERDEFINED"
        return self.file.create_entity(ifc_class, **kw)

    def _attr_names(self, ifc_class):
        import ifcopenshell.ifcopenshell_wrapper as w
        decl = w.schema_by_name(self.file.schema).declaration_by_name(ifc_class)
        return [a.name() for a in decl.all_attributes()]

    # -- public API
    def add_storey(self, name: str, elevation: float) -> str:
        """Add a storey at ``elevation`` (model units); returns its GlobalId."""
        pl = self._lp(self.building_placement, [0, 0, float(elevation)])
        st = self.file.create_entity("IfcBuildingStorey", GlobalId=self._guid(), Name=name,
                                     ObjectPlacement=pl, CompositionType="ELEMENT", Elevation=float(elevation))
        self._agg(self.building, [st])
        self.storeys[name] = st
        return st.GlobalId

    def add_box(self, ifc_class: str, name: str, x: float, y: float, z: float, dx: float, dy: float,
                dz: float, rotation: float = 0.0, storey: str | None = None, predefined_type: str | None = None,
                object_type: str | None = None, psets: dict | None = None, tag: str | None = None,
                description: str | None = None) -> str:
        """Rectangular prism with footprint dx x dy centred at (x, y) BEFORE rotation, base at z,
        height dz; rotated by ``rotation`` degrees (CCW) about the footprint centre.
        (x, y) is the footprint centre (not a corner). Returns GlobalId."""
        st = self._storey(storey)
        a = math.radians(rotation)
        pl = self._lp(st.ObjectPlacement, [x, y, z - st.Elevation], [0, 0, 1], [math.cos(a), math.sin(a), 0])
        prof = self.file.create_entity("IfcRectangleProfileDef", ProfileType="AREA",
                                       Position=self.file.create_entity("IfcAxis2Placement2D", Location=self.file.create_entity("IfcCartesianPoint", Coordinates=[0.0, 0.0])),
                                       XDim=float(dx), YDim=float(dy))
        solid = self.file.create_entity("IfcExtrudedAreaSolid", SweptArea=prof, Position=self._ax3([0, 0, 0]),
                                        ExtrudedDirection=self._dir([0, 0, 1]), Depth=float(dz))
        el = self._make(ifc_class, name, pl, self._shape([solid]), predefined_type, object_type, tag, description)
        self._contain(st, el)
        if psets:
            for pn, props in psets.items():
                self.add_pset(el.GlobalId, pn, props)
        return el.GlobalId

    def add_extrusion(self, ifc_class: str, name: str, polygon: list, z: float, height: float,
                      storey: str | None = None, predefined_type: str | None = None,
                      object_type: str | None = None, psets: dict | None = None) -> str:
        """Prism from a plan polygon [[x,y],...] (world coords) extruded from z by height."""
        st = self._storey(storey)
        pl = self._lp(st.ObjectPlacement, [0, 0, z - st.Elevation])
        pts = [self.file.create_entity("IfcCartesianPoint", Coordinates=[float(p[0]), float(p[1])]) for p in polygon]
        pts.append(pts[0])
        curve = self.file.create_entity("IfcPolyline", Points=pts)
        prof = self.file.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA", OuterCurve=curve)
        solid = self.file.create_entity("IfcExtrudedAreaSolid", SweptArea=prof, Position=self._ax3([0, 0, 0]),
                                        ExtrudedDirection=self._dir([0, 0, 1]), Depth=float(height))
        el = self._make(ifc_class, name, pl, self._shape([solid]), predefined_type, object_type)
        self._contain(st, el)
        for pn, props in (psets or {}).items():
            self.add_pset(el.GlobalId, pn, props)
        return el.GlobalId

    def add_segment(self, ifc_class: str, name: str, p0: list, p1: list, width: float | None = None,
                    height: float | None = None, diameter: float | None = None, storey: str | None = None,
                    predefined_type: str | None = None, object_type: str | None = None,
                    psets: dict | None = None) -> str:
        """Straight swept segment from p0 to p1 (world coords): rectangle width x height
        (width horizontal, height vertical for horizontal runs) or circle of ``diameter``.
        ifc_class e.g. IfcCableCarrierSegment / IfcCableSegment / IfcDuctSegment /
        IfcPipeSegment (PredefinedType defaults to the usual value for each)."""
        st = self._storey(storey)
        a, b = np.array(p0, float), np.array(p1, float)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln <= 0:
            raise ValueError("zero-length segment")
        d /= ln
        up = np.array([0, 0, 1.0])
        xr = np.cross(up, d)
        if np.linalg.norm(xr) < 1e-9:
            xr = np.array([1.0, 0, 0])
        xr /= np.linalg.norm(xr)
        pl = self._lp(st.ObjectPlacement, [a[0], a[1], a[2] - st.Elevation], d.tolist(), xr.tolist())
        p2 = self.file.create_entity("IfcAxis2Placement2D", Location=self.file.create_entity("IfcCartesianPoint", Coordinates=[0.0, 0.0]))
        if diameter is not None:
            prof = self.file.create_entity("IfcCircleProfileDef", ProfileType="AREA", Position=p2,
                                           Radius=float(diameter) / 2)
        else:
            if width is None or height is None:
                raise ValueError("give width and height, or diameter")
            prof = self.file.create_entity("IfcRectangleProfileDef", ProfileType="AREA", Position=p2,
                                           XDim=float(width), YDim=float(height))
        solid = self.file.create_entity("IfcExtrudedAreaSolid", SweptArea=prof, Position=self._ax3([0, 0, 0]),
                                        ExtrudedDirection=self._dir([0, 0, 1]), Depth=ln)
        pt = predefined_type or _SEGMENT_DEFAULTS.get(ifc_class)
        el = self._make(ifc_class, name, pl, self._shape([solid]), pt, object_type)
        self._contain(st, el)
        for pn, props in (psets or {}).items():
            self.add_pset(el.GlobalId, pn, props)
        return el.GlobalId

    def add_space(self, name: str, polygon: list, z: float, height: float, long_name: str | None = None,
                  storey: str | None = None, psets: dict | None = None) -> str:
        """IfcSpace extruded from a plan polygon, aggregated under the storey."""
        st = self._storey(storey)
        pl = self._lp(st.ObjectPlacement, [0, 0, z - st.Elevation])
        pts = [self.file.create_entity("IfcCartesianPoint", Coordinates=[float(p[0]), float(p[1])]) for p in polygon]
        pts.append(pts[0])
        prof = self.file.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA",
                                       OuterCurve=self.file.create_entity("IfcPolyline", Points=pts))
        solid = self.file.create_entity("IfcExtrudedAreaSolid", SweptArea=prof, Position=self._ax3([0, 0, 0]),
                                        ExtrudedDirection=self._dir([0, 0, 1]), Depth=float(height))
        sp = self.file.create_entity("IfcSpace", GlobalId=self._guid(), Name=name, LongName=long_name,
                                     ObjectPlacement=pl, Representation=self._shape([solid]),
                                     CompositionType="ELEMENT", PredefinedType="INTERNAL")
        self._spaces.setdefault(st.GlobalId, (st, []))[1].append(sp)
        for pn, props in (psets or {}).items():
            self.add_pset(sp.GlobalId, pn, props)
        return sp.GlobalId

    def _value(self, v):
        f = self.file
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
            return f.create_entity(v[0], v[1])
        if isinstance(v, bool):
            return f.create_entity("IfcBoolean", v)
        if isinstance(v, int):
            return f.create_entity("IfcInteger", v)
        if isinstance(v, float):
            return f.create_entity("IfcReal", v)
        s = str(v)
        return f.create_entity("IfcLabel" if len(s) <= 255 else "IfcText", s)

    def add_pset(self, guid: str, pset_name: str, props: dict) -> None:
        """Attach a property set. Values: bool -> IfcBoolean, int -> IfcInteger, float ->
        IfcReal, str -> IfcLabel (IfcText if > 255 chars), or an explicit ("IfcLengthMeasure",
        1200.0) tuple for a specific measure type."""
        el = self.file.by_guid(guid)
        ps = [self.file.create_entity("IfcPropertySingleValue", Name=k, NominalValue=self._value(v))
              for k, v in props.items()]
        pset = self.file.create_entity("IfcPropertySet", GlobalId=self._guid(), Name=pset_name, HasProperties=ps)
        self.file.create_entity("IfcRelDefinesByProperties", GlobalId=self._guid(), RelatedObjects=[el],
                                RelatingPropertyDefinition=pset)

    def add_quantities(self, guid: str, qto_name: str, quantities: dict) -> None:
        """Attach an IfcElementQuantity. quantities: {"Length": ("length", 3000.0),
        "NetArea": ("area", 12.0), "NetVolume": ("volume", 1.5), "Count": ("count", 4)}."""
        el = self.file.by_guid(guid)
        kinds = {"length": ("IfcQuantityLength", "LengthValue"), "area": ("IfcQuantityArea", "AreaValue"),
                 "volume": ("IfcQuantityVolume", "VolumeValue"), "count": ("IfcQuantityCount", "CountValue"),
                 "weight": ("IfcQuantityWeight", "WeightValue")}
        qs = []
        for k, (kind, val) in quantities.items():
            cls, attr = kinds[kind]
            qs.append(self.file.create_entity(cls, Name=k, **{attr: val}))
        q = self.file.create_entity("IfcElementQuantity", GlobalId=self._guid(), Name=qto_name, Quantities=qs)
        self.file.create_entity("IfcRelDefinesByProperties", GlobalId=self._guid(), RelatedObjects=[el],
                                RelatingPropertyDefinition=q)

    def _flush(self):
        for sid, (st, els) in self._contained.items():
            self.file.create_entity("IfcRelContainedInSpatialStructure", GlobalId=self._guid(),
                                    RelatingStructure=st, RelatedElements=els)
        for sid, (st, sps) in self._spaces.items():
            self._agg(st, sps)
        self._contained, self._spaces = {}, {}

    def write(self, path: str) -> str:
        """Write the IFC file (spatial containment relationships are created here)."""
        self._flush()
        self.file.write(str(path))
        return str(path)

    def validate(self, express_rules: bool = False) -> dict:
        """validate_ifc on the model as built so far."""
        self._flush()
        return validate_ifc(self.file, express_rules=express_rules)
