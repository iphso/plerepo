"""Dependency-free IFC4 writer (ISO 10303-21 STEP physical file text) for environments without
ifcopenshell, plus a site-layout model writer (buildings as extruded footprints with storeys and
property sets, site-level property sets).

Method
- ISO 10303-21:2016 clear-text encoding: entity instances ``#n=IFCNAME(attr,...);``, ``$`` for
  unset, ``*`` for derived, enumerations ``.VALUE.``, strings in single quotes with ``'``
  doubled and ``\\`` doubled, characters outside printable ASCII as ``\\X2\\hhhh\\X0\\`` (UTF-16
  hex), reals always with a decimal point, typed values ``IFCLABEL('...')``.
- IFC GlobalId: 128-bit UUID compressed to 22 characters in IFC base-64
  (alphabet 0-9 A-Z a-z _ $; first character encodes 2 bits). Deterministic when a seed is given
  (uuid5), so re-running a script gives a byte-identical file.
- Site model geometry (metres, world coordinates): each building = IfcBuilding with a Body
  'SweptSolid' IfcExtrudedAreaSolid of an IfcArbitraryClosedProfileDef over a closed
  IfcPolyline of 2D points, extruded +Z from ``base`` by ``height`` (a negative base with
  height = -base gives a below-grade solid whose top is at z = 0); storeys as IfcBuildingStorey
  aggregated under the building.
"""

from __future__ import annotations

import json
import math
import uuid

_B64 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"


def ifc_guid(seed: str | None = None) -> str:
    """22-character IFC GlobalId (random, or deterministic uuid5 of ``seed``)."""
    u = uuid.uuid5(uuid.NAMESPACE_URL, seed) if seed is not None else uuid.uuid4()
    n = u.int
    chars = []
    for _ in range(22):
        chars.append(_B64[n % 64])
        n //= 64
    return "".join(reversed(chars))


class Enum(str):
    """STEP enumeration value, written .VALUE."""


class Typed:
    """Typed (select) value, e.g. Typed('IFCLABEL', 'x') -> IFCLABEL('x')."""

    def __init__(self, type_name: str, value):
        self.type_name, self.value = type_name.upper(), value


class Ref(str):
    """Reference to an instance, '#n'."""


DERIVED = object()


def step_string(s: str) -> str:
    """Encode a Python string as a STEP string literal."""
    out = []
    for ch in str(s):
        o = ord(ch)
        if ch == "'":
            out.append("''")
        elif ch == "\\":
            out.append("\\\\")
        elif 32 <= o < 127:
            out.append(ch)
        else:
            enc = ch.encode("utf-16-be").hex().upper()
            out.append(f"\\X2\\{enc}\\X0\\")
    return "'" + "".join(out) + "'"


def _real(x: float) -> str:
    if not math.isfinite(x):
        raise ValueError("non-finite real in STEP output")
    r = repr(float(x))
    if "e" in r or "E" in r:
        m, e = r.lower().split("e")
        if "." not in m:
            m += "."
        return f"{m}E{int(e)}"
    return r if "." in r else r + "."


def encode(v) -> str:
    """STEP encoding of an attribute value."""
    if v is None:
        return "$"
    if v is DERIVED:
        return "*"
    if isinstance(v, Ref):
        return str(v)
    if isinstance(v, Enum):
        return f".{v}."
    if isinstance(v, bool):
        return ".T." if v else ".F."
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _real(v)
    if isinstance(v, Typed):
        return f"{v.type_name}({encode(v.value)})"
    if isinstance(v, str):
        return step_string(v)
    if isinstance(v, (list, tuple)):
        return "(" + ",".join(encode(x) for x in v) + ")"
    raise TypeError(f"cannot STEP-encode {type(v).__name__}")


class StepWriter:
    """Minimal ISO 10303-21 writer: w.add("IFCCARTESIANPOINT", (0., 0., 0.)) -> Ref('#1').

    Attributes are passed positionally in schema order (see the IFC4 specification); use
    None for $, DERIVED for *, Enum("METRE") for .METRE., Typed("IFCLABEL", "x") for selects,
    Ref values returned by add() for references, floats for REAL (ints are written as
    INTEGER - pass 0.0 not 0 for a real)."""

    def __init__(self, schema: str = "IFC4", seed: str | None = None, description: str = "ViewDefinition [DesignTransferView]",
                 timestamp: str = "2026-01-01T00:00:00", author: str = "", organization: str = "",
                 originating_system: str = "plephys.geom.step_ifc"):
        self.schema = schema
        self.lines: list[str] = []
        self.seed = seed
        self._g = 0
        self.header = (description, timestamp, author, organization, originating_system)

    def guid(self) -> str:
        self._g += 1
        return ifc_guid(None if self.seed is None else f"{self.seed}/{self._g}")

    def add(self, name: str, *attrs) -> Ref:
        n = len(self.lines) + 1
        self.lines.append(f"#{n}={name.upper()}(" + ",".join(encode(a) for a in attrs) + ");")
        return Ref(f"#{n}")

    def text(self, filename: str = "model.ifc") -> str:
        desc, ts, au, org, sysname = self.header
        head = ["ISO-10303-21;", "HEADER;",
                f"FILE_DESCRIPTION(({step_string(desc)}),'2;1');",
                f"FILE_NAME({step_string(filename)},{step_string(ts)},({step_string(au)}),"
                f"({step_string(org)}),{step_string(sysname)},{step_string(sysname)},'');",
                f"FILE_SCHEMA(({step_string(self.schema)}));", "ENDSEC;", "DATA;"]
        return "\n".join(head + self.lines + ["ENDSEC;", "END-ISO-10303-21;", ""])

    def write(self, path: str) -> str:
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write(self.text(str(path).replace("\\", "/").split("/")[-1]))
        return str(path)


def _pvalue(v):
    if isinstance(v, Typed):
        return v
    if isinstance(v, bool):
        return Typed("IFCBOOLEAN", v)
    if isinstance(v, int):
        return Typed("IFCINTEGER", v)
    if isinstance(v, float):
        return Typed("IFCREAL", v)
    if isinstance(v, (dict, list)):
        v = json.dumps(v)
    s = str(v)
    return Typed("IFCLABEL" if len(s) <= 255 else "IFCTEXT", s)


def write_site_model_ifc(path: str, buildings: list, project_name: str = "Project",
                         site_name: str = "Site", site_psets: dict | None = None,
                         building_pset_name: str = "DCD_Layout", seed: str | None = "plephys",
                         length_unit: str = "m") -> dict:
    """Write an IFC4 site-layout model as raw STEP text (no ifcopenshell needed).

    buildings: [{"id": "DH1", "polygon": [[x,y],...] (world coords, unclosed ring),
      "height": 12.0, "base": 0.0, "storeys": [0.0, 4.5] (elevations; default [base]),
      "props": {"LayoutId": "DH1", "LayoutType": "data_hall", "Phase": 1, "GrossFloorAreaM2": 7200.0},
      "name": optional (default id), "pset": optional pset name override}]
      Footprints must be simple polygons; for below-grade works use base=-0.3, height=0.3.
    site_psets: {"DCD_Networks": {"json": {...} or "..."}} property sets on the IfcSite
      (dict / list values are JSON-encoded; strings > 255 chars become IfcText).
    seed: makes GlobalIds deterministic (None = random). length_unit: "m" or "mm".
    Property value typing: bool IfcBoolean, int IfcInteger, float IfcReal, str IfcLabel/IfcText,
    or step_ifc.Typed("IFCTEXT", ...) explicitly.
    Returns {"path", "entities": n, "buildings": n}."""
    w = StepWriter("IFC4", seed=seed)
    if length_unit == "m":
        lu = w.add("IFCSIUNIT", DERIVED, Enum("LENGTHUNIT"), None, Enum("METRE"))
    elif length_unit == "mm":
        lu = w.add("IFCSIUNIT", DERIVED, Enum("LENGTHUNIT"), Enum("MILLI"), Enum("METRE"))
    else:
        raise ValueError("length_unit must be 'm' or 'mm'")
    au = w.add("IFCSIUNIT", DERIVED, Enum("AREAUNIT"), None, Enum("SQUARE_METRE"))
    vu = w.add("IFCSIUNIT", DERIVED, Enum("VOLUMEUNIT"), None, Enum("CUBIC_METRE"))
    ua = w.add("IFCUNITASSIGNMENT", [lu, au, vu])

    def ax3(p=(0.0, 0.0, 0.0)):
        return w.add("IFCAXIS2PLACEMENT3D", w.add("IFCCARTESIANPOINT", [float(v) for v in p]),
                     w.add("IFCDIRECTION", [0.0, 0.0, 1.0]), w.add("IFCDIRECTION", [1.0, 0.0, 0.0]))

    ctx = w.add("IFCGEOMETRICREPRESENTATIONCONTEXT", None, "Model", 3, 1.0e-5, ax3(), None)
    body = w.add("IFCGEOMETRICREPRESENTATIONSUBCONTEXT", "Body", "Model", DERIVED, DERIVED, DERIVED,
                 DERIVED, ctx, None, Enum("MODEL_VIEW"), None)
    proj = w.add("IFCPROJECT", w.guid(), None, project_name, None, None, None, None, [ctx], ua)
    site_pl = w.add("IFCLOCALPLACEMENT", None, ax3())
    site = w.add("IFCSITE", w.guid(), None, site_name, None, None, site_pl, None, None,
                 Enum("ELEMENT"), None, None, None, None, None)
    w.add("IFCRELAGGREGATES", w.guid(), None, None, None, proj, [site])

    def pset(target, name, props):
        ps = [w.add("IFCPROPERTYSINGLEVALUE", k, None, _pvalue(v), None) for k, v in props.items()]
        p = w.add("IFCPROPERTYSET", w.guid(), None, name, None, ps)
        w.add("IFCRELDEFINESBYPROPERTIES", w.guid(), None, None, None, [target], p)

    blds = []
    for b in buildings:
        poly = [[float(x), float(y)] for x, y in b["polygon"]]
        if poly[0] == poly[-1]:
            poly = poly[:-1]
        area2 = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                    for i in range(len(poly)))
        if area2 < 0:
            poly = poly[::-1]  # counter-clockwise outer boundary
        pts = [w.add("IFCCARTESIANPOINT", p) for p in poly]
        curve = w.add("IFCPOLYLINE", pts + [pts[0]])
        prof = w.add("IFCARBITRARYCLOSEDPROFILEDEF", Enum("AREA"), None, curve)
        base = float(b.get("base", 0.0))
        h = float(b["height"])
        if h <= 0:
            raise ValueError(f"building {b.get('id')}: height must be > 0 (use a negative base for below-grade works)")
        solid = w.add("IFCEXTRUDEDAREASOLID", prof, ax3((0.0, 0.0, base)), w.add("IFCDIRECTION", [0.0, 0.0, 1.0]), h)
        rep = w.add("IFCSHAPEREPRESENTATION", body, "Body", "SweptSolid", [solid])
        pds = w.add("IFCPRODUCTDEFINITIONSHAPE", None, None, [rep])
        bpl = w.add("IFCLOCALPLACEMENT", site_pl, ax3())
        name = b.get("name", b.get("id"))
        bl = w.add("IFCBUILDING", w.guid(), None, name, None, None, bpl, pds, None, Enum("ELEMENT"),
                   None, None, None)
        blds.append(bl)
        storeys = b.get("storeys", [base if base >= 0 else 0.0])
        sts = []
        for k, elev in enumerate(storeys):
            spl = w.add("IFCLOCALPLACEMENT", bpl, ax3((0.0, 0.0, float(elev))))
            sts.append(w.add("IFCBUILDINGSTOREY", w.guid(), None, f"{name}_S{k + 1}", None, None, spl,
                             None, None, Enum("ELEMENT"), float(elev)))
        if sts:
            w.add("IFCRELAGGREGATES", w.guid(), None, None, None, bl, sts)
        if b.get("props"):
            pset(bl, b.get("pset", building_pset_name), b["props"])
    if blds:
        w.add("IFCRELAGGREGATES", w.guid(), None, None, None, site, blds)
    for name, props in (site_psets or {}).items():
        pset(site, name, props)
    w.write(path)
    return {"path": str(path), "entities": len(w.lines), "buildings": len(blds)}
