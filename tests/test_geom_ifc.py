"""IFC4: scripted model building, validation, reading back and geometry; raw STEP writer.

Hand checks: a 600 x 1200 x 2200 rack rotated 90 deg about its footprint centre (1000, 2000)
occupies x 400..1600, y 1700..2300; a 300 x 100 tray from (0,0,3000) to (5000,0,3000)
occupies x 0..5000, y -150..150, z 2950..3050; a DN150 pipe up the z axis has a 150 x 150 bbox.
"""

import math

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")

from plephys.geom import clash as gc  # noqa: E402
from plephys.geom import ifc as gi  # noqa: E402
from plephys.geom import step_ifc as sx  # noqa: E402


@pytest.fixture
def model(tmp_path):
    b = gi.IfcModelBuilder("Hall", length_unit="mm", storeys=[("Level 0", 0.0), ("Level 1", 4000.0)],
                           deterministic_seed="t")
    b.add_space("HALL", [[0, 0], [10000, 0], [10000, 8000], [0, 8000]], z=0, height=4000, long_name="Data Hall")
    rack = b.add_box("IfcFurniture", "R01", x=1000, y=2000, z=0, dx=600, dy=1200, dz=2200, rotation=90,
                     predefined_type="USERDEFINED", object_type="Rack",
                     psets={"Pset_DCM_Rack": {"Row": "A", "Position": 1, "PowerKW": 8.5, "Hot": True}})
    b.add_quantities(rack, "Qto_Custom", {"Height": ("length", 2200.0), "Count": ("count", 1)})
    b.add_box("IfcColumn", "C1", x=5000, y=4000, z=0, dx=400, dy=400, dz=4000, predefined_type="COLUMN")
    b.add_segment("IfcCableCarrierSegment", "TRAY-1", [0, 0, 3000], [5000, 0, 3000], width=300, height=100,
                  psets={"Pset_DCM_Service": {"Service": "telecom"}})
    b.add_segment("IfcPipeSegment", "CHW-R1", [8000, 6000, 0], [8000, 6000, 3500], diameter=150)
    b.add_segment("IfcCableSegment", "BUS-1", [0, 1000, 3300], [0, 7000, 3300], width=150, height=100)
    b.add_segment("IfcDuctSegment", "DUCT-1", [6000, 0, 5000], [6000, 3000, 5000], width=600, height=400,
                  storey="Level 1")
    b.add_extrusion("IfcSlab", "FLOOR", [[0, 0], [10000, 0], [10000, 8000], [0, 8000]], z=-600, height=50,
                    predefined_type="FLOOR")
    p = tmp_path / "m.ifc"
    b.write(p)
    return p


def test_valid_with_express_rules(model):
    r = gi.validate_ifc(str(model), express_rules=True)
    assert r["valid"], r["issues"][:5]


def test_summary_and_elements(model):
    s = gi.ifc_summary(str(model))
    assert s["schema"] == "IFC4" and s["length_unit"] == "mm" and s["metres_per_unit"] == pytest.approx(1e-3)
    assert s["products"]["IfcCableCarrierSegment"] == 1 and s["spaces"] == 1
    st = s["spatial"][0]["buildings"][0]["storeys"]
    assert [x["elevation"] for x in st] == [0.0, 4000.0] and st[0]["elements"] == 6
    els = {e["Name"]: e for e in gi.ifc_elements(str(model))}
    r = els["R01"]
    assert r["class"] == "IfcFurniture" and r["ObjectType"] == "Rack" and r["PredefinedType"] == "USERDEFINED"
    assert r["type_effective"] == "Rack"
    assert r["psets"]["Pset_DCM_Rack"] == {"Row": "A", "Position": 1, "PowerKW": 8.5, "Hot": True}
    assert r["qtos"]["Qto_Custom"]["Height"] == 2200.0 and r["container"] == "Level 0"
    assert els["TRAY-1"]["PredefinedType"] == "CABLETRAYSEGMENT"
    assert els["BUS-1"]["PredefinedType"] == "BUSBARSEGMENT"
    assert els["DUCT-1"]["container"] == "Level 1" and els["DUCT-1"]["origin"] == pytest.approx([6000, 0, 5000])
    sp = gi.ifc_spaces(str(model))
    assert sp[0]["LongName"] == "Data Hall" and sp[0]["bbox"][1] == pytest.approx([10000, 8000, 4000])


def test_world_bboxes_and_clash(model):
    bb = {b["name"]: b for b in gi.ifc_bboxes(str(model))}
    assert bb["R01"]["min"] == pytest.approx([400, 1700, 0], abs=1e-6)
    assert bb["R01"]["max"] == pytest.approx([1600, 2300, 2200], abs=1e-6)
    assert bb["TRAY-1"]["min"] == pytest.approx([0, -150, 2950]) and bb["TRAY-1"]["max"] == pytest.approx([5000, 150, 3050])
    cm = bb["CHW-R1"]
    assert cm["max"][0] - cm["min"][0] == pytest.approx(150, abs=0.5) and cm["max"][2] == pytest.approx(3500)
    assert bb["DUCT-1"]["min"] == pytest.approx([5700, 0, 4800]) and bb["DUCT-1"]["max"] == pytest.approx([6300, 3000, 5200])
    assert bb["FLOOR"]["min"][2] == pytest.approx(-600)
    in_m = {b["name"]: b for b in gi.ifc_bboxes(str(model), unit="m", classes=["IfcFurniture"])}
    assert in_m["R01"]["max"][2] == pytest.approx(2.2)
    # tray touches nothing; column clear of tray; feed the boxes to the clash checker
    rep = gc.clash_report([b for b in bb.values() if b["group"] != "IfcSpace"], "mm")
    assert rep["n_hard"] == 0


def test_rotation_about_footprint_centre(tmp_path):
    b = gi.IfcModelBuilder("t", length_unit="m")
    b.add_box("IfcFurniture", "X", x=1.0, y=2.0, z=0.0, dx=0.6, dy=1.2, dz=2.0, rotation=30)
    p = tmp_path / "r.ifc"
    b.write(p)
    v = gi.ifc_bboxes(str(p))[0]
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    hx = 0.3 * c + 0.6 * s
    hy = 0.3 * s + 0.6 * c
    assert v["min"][:2] == pytest.approx([1 - hx, 2 - hy]) and v["max"][:2] == pytest.approx([1 + hx, 2 + hy])


# ------------------------------------------------------------------ raw STEP writer

def test_step_encoding():
    assert sx.step_string("O'Neil \\ é") == "'O''Neil \\\\ \\X2\\00E9\\X0\\'"
    assert sx.encode(1.0) == "1.0" and sx.encode(1e-5) == "1.E-5" and sx.encode(3) == "3"
    assert sx.encode([sx.Enum("METRE"), None, sx.DERIVED, True]) == "(.METRE.,$,*,.T.)"
    assert sx.encode(sx.Typed("IfcLabel", "a")) == "IFCLABEL('a')"
    g = sx.ifc_guid("x")
    assert len(g) == 22 and g == sx.ifc_guid("x") and g[0] in "0123"
    assert ifcopenshell.guid.expand(g)  # decodes as a valid IFC guid


def test_site_model_writer_roundtrip(tmp_path):
    import json

    import ifcopenshell.geom
    import ifcopenshell.util.element as ue
    p = tmp_path / "site.ifc"
    nets = {"networks": [{"id": "rd1", "type": "road", "width_m": 6.0, "geom": [[0, 0], [0, 50]]}],
            "graph": {"nodes": ["DH1", "GATE"], "edges": [{"u": "GATE", "v": "DH1", "type": "vehicle_access", "via": "rd1"}]},
            "note": "O'Brien's frontage"}
    bl = [{"id": "DH1", "polygon": [[10, 10], [10, 35], [50, 35], [50, 10]], "height": 9.0, "storeys": [0.0, 4.5],
           "props": {"LayoutId": "DH1", "LayoutType": "data_hall", "Phase": 1, "GrossFloorAreaM2": 2000.0}},
          {"id": "RET1", "polygon": [[60, 30], [72, 30], [72, 42], [60, 42]], "base": -0.3, "height": 0.3,
           "props": {"LayoutId": "RET1", "LayoutType": "stormwater_retention", "Phase": 1}}]
    r = sx.write_site_model_ifc(str(p), bl, project_name="demo", site_psets={"DCD_Networks": {"json": nets}})
    assert r["buildings"] == 2
    txt = p.read_text()
    assert "FILE_SCHEMA(('IFC4'));" in txt and "IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)" in txt
    f = ifcopenshell.open(str(p))
    assert len(f.by_type("IfcProject")) == 1
    v = gi.validate_ifc(f, express_rules=True)
    assert v["valid"], v["issues"][:5]
    site = f.by_type("IfcSite")[0]
    js = ue.get_psets(site)["DCD_Networks"]["json"]
    assert json.loads(js) == nets
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    for b in f.by_type("IfcBuilding"):
        sh = ifcopenshell.geom.create_shape(s, b)
        import numpy as np
        vs = np.array(sh.geometry.verts).reshape(-1, 3)
        if b.Name == "DH1":
            assert vs.min(0).tolist() == pytest.approx([10, 10, 0]) and vs.max(0).tolist() == pytest.approx([50, 35, 9])
            assert sorted(x.Elevation for x in ue.get_decomposition(b)) == [0.0, 4.5]
            assert ue.get_psets(b)["DCD_Layout"]["GrossFloorAreaM2"] == 2000.0
        else:
            assert vs[:, 2].max() == pytest.approx(0.0) and vs[:, 2].min() == pytest.approx(-0.3)
    # deterministic output
    p2 = tmp_path / "site2.ifc"
    sx.write_site_model_ifc(str(p2), bl, project_name="demo", site_psets={"DCD_Networks": {"json": nets}})
    strip = lambda t: [ln for ln in t.splitlines() if not ln.startswith("FILE_NAME")]  # noqa: E731
    assert strip(p2.read_text()) == strip(txt)


def test_model_entities_are_citable_clauses(model):
    """A register row citing a model entity (its Name) or a property set resolves, and lengths
    verify in the model unit or in ft / m (the rack is 2200 mm = 7.218 ft high)."""
    from plephys.docs.clauses import index_document, verify_value
    from plephys.docs.inventory import inventory
    rec = [r for r in inventory(model.parent) if r.path.endswith("m.ifc")][0]
    ix = index_document(rec)
    lr = ix.lookup("R01")
    assert lr.found and "Pset_DCM_Rack.PowerKW = 8.5" in lr.text
    assert verify_value(lr.text, "8.5 kW").ok
    assert verify_value(lr.text, "7.218 ft").ok
    assert ix.lookup("Pset_DCM_Rack").found
    assert ix.lookup("TRAY-1").found and not ix.lookup("NOPE-9").found
