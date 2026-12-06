"""DXF reading/writing on synthetic drawings generated at test time (ezdxf).

Hand checks:
- LINE 3-4-5 triangle legs: 3 + 4 + 5 = 12 units.
- semicircle bulge (b = 1) on a chord of 2: arc length = pi * 1 = 3.14159.
- ARC r = 2, 0..90 deg: pi = 3.14159; CIRCLE r = 1: 2 pi.
- room A 10x10 (area 100), room B 10x5 (area 50).
"""

import math

import pytest

ezdxf = pytest.importorskip("ezdxf")

from plephys.geom import dxf as gd  # noqa: E402
from plephys.units import mag  # noqa: E402


@pytest.fixture
def plan(tmp_path):
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 2  # feet
    msp = doc.modelspace()
    for lay in ("WALL", "ROOM", "ROOM-TAG", "DEV", "PIPE"):
        doc.layers.add(lay)
    # device block with attribute TYPE
    blk = doc.blocks.new("RECEP")
    blk.add_circle((0, 0), 0.25)
    blk.add_attdef("TYPE", (0.5, 0), dxfattribs={"height": 0.2})
    lt = doc.blocks.new("LIGHT")
    lt.add_lwpolyline([(-1, -1), (1, -1), (1, 1), (-1, 1)], close=True)
    # nested: a fixture group containing 2 LIGHTs at +-3 in x
    grp = doc.blocks.new("LGT-PAIR")
    grp.add_blockref("LIGHT", (-3, 0))
    grp.add_blockref("LIGHT", (3, 0))
    # rooms
    msp.add_lwpolyline([(0, 0), (10, 0), (10, 10), (0, 10)], close=True, dxfattribs={"layer": "ROOM"})
    msp.add_lwpolyline([(10, 0), (20, 0), (20, 5), (10, 5)], close=True, dxfattribs={"layer": "ROOM"})
    msp.add_text("OFFICE 101", dxfattribs={"layer": "ROOM-TAG", "height": 0.5}).set_placement((5, 5))
    msp.add_mtext("ELEC\\PRM 102", dxfattribs={"layer": "ROOM-TAG", "char_height": 0.5,
                                               "insert": (15, 2.5)})
    # devices
    for x, y, t in [(1, 1, "DUPLEX"), (2, 9, "DUPLEX"), (9, 9, "GFI"), (12, 1, "DUPLEX"), (25, 1, "GFI")]:
        r = msp.add_blockref("RECEP", (x, y), dxfattribs={"layer": "DEV"})
        r.add_auto_attribs({"TYPE": t})
    # group rotated 90 deg at (5, 5): lights land at (5, 2) and (5, 8)
    msp.add_blockref("LGT-PAIR", (5, 5), dxfattribs={"layer": "DEV", "rotation": 90})
    # linework
    msp.add_line((0, 0), (3, 0), dxfattribs={"layer": "WALL"})
    msp.add_line((3, 0), (3, 4), dxfattribs={"layer": "WALL"})
    msp.add_line((3, 4), (0, 0), dxfattribs={"layer": "WALL"})
    msp.add_lwpolyline([(0, 0, 1.0), (2, 0, 0)], format="xyb", dxfattribs={"layer": "PIPE"})
    msp.add_arc((0, 0), 2, 0, 90, dxfattribs={"layer": "PIPE"})
    msp.add_circle((50, 50), 1, dxfattribs={"layer": "PIPE"})
    # tags near devices for labelling
    msp.add_text("R1", dxfattribs={"layer": "TAG", "height": 0.2}).set_placement((1.4, 1.2))
    msp.add_text("R2", dxfattribs={"layer": "TAG", "height": 0.2}).set_placement((2.3, 9.4))
    p = tmp_path / "plan.dxf"
    doc.saveas(p)
    return p


def test_units_and_info(plan, tmp_path):
    assert gd.dxf_units(plan) == "foot"
    info = gd.dxf_info(plan)
    assert info["unit"] == "foot" and info["insunits"] == 2
    names = {b["name"]: b for b in info["blocks"]}
    assert names["RECEP"]["inserts_in_model"] == 5 and names["RECEP"]["attdefs"] == ["TYPE"]
    assert info["entities_by_layer"]["WALL"] == 3
    d = ezdxf.new()
    d.header["$INSUNITS"] = 0
    p = tmp_path / "u.dxf"
    d.saveas(p)
    with pytest.raises(ValueError, match="assume_unit"):
        gd.dxf_units(p)
    assert gd.dxf_units(p, assume_unit="mm") == "mm"


def test_inserts_nested_world_positions(plan):
    lights = gd.dxf_inserts(plan, block="LIGHT")
    pos = sorted((round(r["x"], 6), round(r["y"], 6)) for r in lights)
    assert pos == [(5.0, 2.0), (5.0, 8.0)]
    assert all(r["depth"] == 1 and r["parent"] == "LGT-PAIR" for r in lights)
    assert gd.dxf_inserts(plan, block="LIGHT", nested=False) == []
    gfi = gd.dxf_inserts(plan, block="REC*", attrib_filter={"TYPE": "GFI"})
    assert len(gfi) == 2


def test_count_blocks(plan):
    c = gd.dxf_count_blocks(plan, by="attrib:TYPE", block="RECEP")
    assert c["counts"] == {"DUPLEX": 3, "GFI": 2} and c["total"] == 5
    c2 = gd.dxf_count_blocks(plan)
    assert c2["counts"] == {"LGT-PAIR": 1, "LIGHT": 2, "RECEP": 5}


def test_lengths(plan):
    r = gd.dxf_lengths(plan)
    assert mag(r["by_layer"]["WALL"], "ft") == pytest.approx(12.0)
    assert mag(r["by_layer"]["PIPE"], "ft") == pytest.approx(math.pi + math.pi + 2 * math.pi)
    assert r["by_layer_type"]["PIPE"]["LWPOLYLINE"].to("ft").m == pytest.approx(math.pi)
    # lights inside blocks: 2 squares of perimeter 8
    rb = gd.dxf_lengths(plan, layer="0", include_blocks=True, types=["LWPOLYLINE"])
    assert mag(rb["total"], "ft") == pytest.approx(16.0)
    assert mag(rb["total"], "m") == pytest.approx(16 * 0.3048)


def test_texts_and_rooms(plan):
    t = gd.dxf_texts(plan, layer="ROOM-TAG")
    got = {x["text"]: (x["x"], x["y"]) for x in t}
    assert got["OFFICE 101"] == (5.0, 5.0)
    assert got["ELEC\nRM 102"] == (15.0, 2.5)
    attrs = gd.dxf_texts(plan, pattern="^GFI$")
    assert len(attrs) == 2 and attrs[0]["block"] == "RECEP"
    rooms = gd.dxf_rooms(plan, "ROOM", name_layer="ROOM-TAG")
    assert {r["name"]: mag(r["area"], "ft**2") for r in rooms} == {"OFFICE 101": 100.0, "ELEC\nRM 102": 50.0}


def test_takeoff_per_room(plan):
    to = gd.dxf_takeoff(plan, room_layer="ROOM", name_layer="ROOM-TAG", block=["RECEP", "LIGHT"])
    assert to["by_room"]["OFFICE 101"] == {"LIGHT": 2, "RECEP": 3}
    assert to["by_room"]["ELEC\nRM 102"] == {"RECEP": 1}
    assert to["by_room"]["(outside)"] == {"RECEP": 1}
    to2 = gd.dxf_takeoff(plan, room_layer="ROOM", name_layer="ROOM-TAG", block="RECEP", by="attrib:TYPE")
    assert to2["totals"] == {"DUPLEX": 3, "GFI": 2}
    assert to2["by_room"]["OFFICE 101"] == {"DUPLEX": 2, "GFI": 1}


def test_label_symbols(plan):
    sy = gd.dxf_inserts(plan, block="RECEP")
    tx = gd.dxf_texts(plan, layer="TAG")
    lab = gd.label_symbols(sy, tx, max_distance=1.0)
    by = {(s["x"], s["y"]): s["label"] for s in lab}
    assert by[(1.0, 1.0)] == "R1" and by[(2.0, 9.0)] == "R2" and by[(9.0, 9.0)] is None
    one = gd.label_symbols(sy, tx, one_to_one=True)
    assert sum(1 for s in one if s["label"]) == 2


def test_grid_bay():
    xg = {"1": 0, "2": 30, "3": 60}
    yg = {"A": 0, "B": 24, "C": 48}
    assert gd.grid_bay(45, 10, xg, yg) == "A-B/2-3"
    assert gd.grid_bay(30, 30, xg, yg) == "B-C/2"
    assert gd.grid_bay(-5, 60, xg, yg, fmt="{x}{y}") == "<1>C"


def test_write_then_read_roundtrip(tmp_path):
    p = tmp_path / "deck.dxf"
    ents = [{"type": "rect", "layer": "S-DECK-ZONE", "x0": 0, "y0": 0, "x1": 120, "y1": 180},
            {"type": "rect", "layer": "S-DECK-ZONE", "x0": 120, "y0": 0, "x1": 240, "y1": 180},
            {"type": "text", "layer": "S-DECK-TEXT", "text": "Z1", "at": [60, 90], "height": 3,
             "align": "MIDDLE_CENTER"},
            {"type": "line", "layer": "S-FRAMING", "start": [0, 6], "end": [240, 6]},
            {"type": "insert", "layer": "E-DEV", "block": "DEV", "at": [10, 10], "attribs": {"TAG": "X"}}]
    blocks = {"DEV": [{"type": "circle", "center": [0, 0], "radius": 0.5},
                      {"type": "attdef", "tag": "TAG", "at": [1, 0]}]}
    r = gd.write_dxf(p, ents, unit="ft", layers={"S-DECK-ZONE": {"color": 3}}, blocks=blocks)
    assert r["insunits"] == 2
    doc = ezdxf.readfile(p)
    assert doc.header["$MEASUREMENT"] == 0
    assert doc.layers.get("S-DECK-ZONE").dxf.color == 3
    pl = gd.dxf_polylines(p, layer="S-DECK-ZONE", closed_only=True)
    assert [mag(x["area"], "ft**2") for x in pl] == [21600.0, 21600.0]
    assert all(doc.modelspace().query("LWPOLYLINE")[i].closed for i in range(2))
    t = gd.dxf_texts(p, layer="S-DECK-TEXT")
    assert t[0]["text"] == "Z1" and (t[0]["x"], t[0]["y"]) == (60.0, 90.0)
    assert gd.dxf_inserts(p, block="DEV")[0]["attribs"] == {"TAG": "X"}
    pm = tmp_path / "m.dxf"
    gd.write_dxf(pm, [{"type": "line", "start": [0, 0], "end": [1000, 0], "layer": "A"}], unit="mm")
    assert mag(gd.dxf_lengths(pm)["total"], "m") == pytest.approx(1.0)
    assert ezdxf.readfile(pm).header["$MEASUREMENT"] == 1
