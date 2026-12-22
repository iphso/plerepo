"""ifc_mesh_clash on written models: touching faces pass, any sinking is a clash."""
import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")
np = pytest.importorskip("numpy")

from plephys.geom.clash import ifc_mesh_clash  # noqa: E402

pytestmark = pytest.mark.skipif(not ifcopenshell.version.startswith("0.8"),
                                reason="BVH clash tree needs ifcopenshell 0.8")


def model(path, boxes):
    f = ifcopenshell.file(schema="IFC4")
    ctx = f.createIfcGeometricRepresentationContext(None, "Model", 3, 1e-5, f.createIfcAxis2Placement3D(
        f.createIfcCartesianPoint((0.0, 0.0, 0.0))))
    f.createIfcProject(ifcopenshell.guid.new(), None, "p", None, None, None, None, [ctx],
                       f.createIfcUnitAssignment([f.createIfcSIUnit(None, "LENGTHUNIT", "MILLI", "METRE")]))
    for n, (lo, hi) in enumerate(boxes):
        dx, dy, dz = (h - l for l, h in zip(lo, hi))
        prof = f.createIfcRectangleProfileDef("AREA", None, f.createIfcAxis2Placement2D(
            f.createIfcCartesianPoint((dx / 2, dy / 2))), dx, dy)
        solid = f.createIfcExtrudedAreaSolid(prof, f.createIfcAxis2Placement3D(
            f.createIfcCartesianPoint(tuple(map(float, lo)))), f.createIfcDirection((0.0, 0.0, 1.0)), dz)
        rep = f.createIfcProductDefinitionShape(None, None, [f.createIfcShapeRepresentation(
            ctx, "Body", "SweptSolid", [solid])])
        pl = f.createIfcLocalPlacement(None, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, 0.0))))
        f.createIfcCableCarrierSegment(ifcopenshell.guid.new(), None, f"T-{n + 1}", None, None, pl, rep)
    f.write(str(path))
    return path


@pytest.mark.parametrize("sink,n", [(0.0, 0), (-5.0, 0), (0.1, 1), (10.0, 1)])
def test_butt_joint(tmp_path, sink, n):
    a = ((0.0, 0.0, 0.0), (1000.0 + sink, 600.0, 100.0))
    b = ((1000.0, -500.0, 0.0), (1600.0, 1500.0, 100.0))
    r = ifc_mesh_clash(model(tmp_path / "m.ifc", [a, b]))
    assert r["n"] == n and r["ok"] is (n == 0)
