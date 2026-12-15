import pytest
from plephys.geom.overhead import overhead_check


def B(id, kind, lo, hi, service=""):
    return {"id": id, "kind": kind, "service": service, "min": lo, "max": hi}


def test_clean_layout_passes():
    els = [
        B("T1", "tray", [0, 0, 2700], [5000, 300, 2800], "tray"),
        B("T2", "tray", [5000, 0, 2700], [5300, 3000, 2800], "tray"),
        B("BW", "busway", [0, 1000, 2700], [4600, 1150, 2850], "bus"),
        B("SPK", "sprinkler", [2400, 2400, 3400], [2450, 2450, 3450]),
        B("PDU", "pdu", [8000, 0, 0], [9000, 800, 1900]),
        B("RACK", "rack", [0, 4000, 0], [600, 5200, 2000]),
    ]
    r = overhead_check(els, "mm", entries={"tray": [0, 100], "bus": [0, 1050]})
    assert r["ok"], r["violations"]
    assert r["networks"]["tray"]["components"] == 1


def test_each_rule_fires():
    els = [
        B("LOW", "tray", [0, 0, 2000], [1000, 300, 2100], "tray"),                 # clear height
        B("BOT", "busway", [2000, 0, 2700], [3000, 300, 2810], "bus"),
        B("TOP", "pipe", [2000, 0, 2918], [3000, 300, 3100], "chw"),               # 108 mm stack gap
        B("SPK", "sprinkler", [2500, 100, 3300], [2520, 120, 3350]),
        B("UNDER", "duct", [2400, 0, 2950], [2700, 300, 3000], "air"),             # within 460 below
        B("PDU", "pdu", [6000, 0, 0], [7000, 800, 1900]),
        B("PIPE", "pipe", [6200, 0, 3000], [6400, 800, 3200], "chw2"),             # in PDU space
        B("T2", "tray", [8000, 0, 2700], [9000, 300, 2800], "tray"),               # disconnected
        B("BW2", "busway", [8000, 400, 2700], [9000, 500, 2800], "bus2"),          # 100 mm from tray
    ]
    r = overhead_check(els, "mm", entries={"tray": [20000, 0]})
    rules = set(r["by_rule"])
    assert {"clear_height", "stack_headroom", "sprinkler_clearance", "pdu_dedicated_space",
            "connectivity", "entry", "power_telecom_separation"} <= rules, r["by_rule"]
    st = next(v for v in r["violations"] if v["rule"] == "stack_headroom")
    assert st["id"] == "BOT" and "108" in st["detail"]


def test_wide_obstruction_needs_head_beneath():
    els = [B("SPK", "sprinkler", [0, 0, 3400], [20, 20, 3450]),
           B("WIDE", "duct", [-1000, -1000, 2700], [1000, 1000, 2900], "air")]
    r = overhead_check(els, "mm", sprinkler_radius="0 mm")
    assert "wide_obstruction" in r["by_rule"]
    els.append(B("SPK2", "sprinkler", [0, 0, 2600], [20, 20, 2650]))
    r = overhead_check(els, "mm")
    assert "wide_obstruction" not in r["by_rule"]


def test_butt_joints_no_self_overlap_in_written_ifc(tmp_path):
    pytest.importorskip("ifcopenshell")
    from plephys.geom.clash import clash_report, polyline_to_segments
    from plephys.geom.ifc import IfcModelBuilder
    from plephys.geom.overhead import ifc_overhead_elements, overhead_check
    pts = [[0, 0, 2800], [5000, 0, 2800], [5000, 4000, 2800], [5000, 4000, 3200], [8000, 4000, 3200]]
    for joints, expect in (("butt", 0), ("overlap", 3)):
        segs = polyline_to_segments(pts, 300, 100, group="CT-1", joints=joints)
        rep = clash_report(segs, "mm", skip_same_group=True)
        assert rep["n_self"] == expect and rep["ok"] == (expect == 0)
        b = IfcModelBuilder(length_unit="mm", deterministic_seed="t")
        for k, s in enumerate(segs):
            p0, p1 = s["p0"], s["p1"]
            if joints == "overlap":            # what a modeller does: run through the corner
                import numpy as np
                d = np.subtract(p1, p0) / np.linalg.norm(np.subtract(p1, p0))
                p0, p1 = (np.array(p0) - d * s["extend"]).tolist(), (np.array(p1) + d * s["extend"]).tolist()
            b.add_segment("IfcCableCarrierSegment", f"CT-1-{k + 1:02d}", p0, p1, width=300, height=100)
        b.add_box("IfcColumn", "C1", 2000, 0, 0, 400, 400, 3000)     # tray runs through it
        path = b.write(str(tmp_path / f"{joints}.ifc"))
        els = ifc_overhead_elements(path)
        assert {e["service"] for e in els if e["kind"] == "tray"} == {"CT-1"}
        r = overhead_check(els, "mm", stack_headroom="0 mm", clear_height="2600 mm")
        assert r["by_rule"].get("joint_overlap", 0) == expect
        assert r["by_rule"]["hard_clash"] == 1                         # the column
        assert r["networks"]["CT-1"]["components"] == 1                 # butt joints stay connected


def test_butt_joints_pad_and_errors():
    from plephys.geom.clash import clash_report, polyline_to_segments
    segs = polyline_to_segments([[0, 0, 0], [3000, 0, 0], [3000, 2000, 0]], 114.3, 114.3, shape="cylinder",
                                pad=25.4, group="CHW")
    assert segs[0]["p1"][0] == pytest.approx(3000 - 114.3 / 2 - 25.4)
    assert segs[1]["p0"][1] == pytest.approx(-114.3 / 2 - 25.4)
    assert clash_report(segs, "mm")["n_hard"] == 0                      # insulated envelopes touch
    with pytest.raises(ValueError):
        polyline_to_segments([[0, 0, 0], [100, 0, 0], [100, 500, 0]], 300, 100)   # too short for the bend
