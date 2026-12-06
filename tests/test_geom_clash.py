"""Clash detection on synthetic solids with hand-computed separations / overlaps."""

import math

import numpy as np
import pytest

from plephys.geom import clash as gc
from plephys.units import UnitsError, mag


def box(lo, hi, **kw):
    return dict(shape="box", min=lo, max=hi, **kw)


def test_aabb_distance_and_overlap():
    a = box([0, 0, 0], [1, 1, 1])
    b = box([2, 2, 0], [3, 3, 1])
    r = gc.solid_distance(a, b, "m")
    assert mag(r["distance"], "m") == pytest.approx(math.sqrt(2))
    assert mag(r["overlap"], "m") == 0
    assert [mag(g, "m") for g in r["axis_gaps"]] == pytest.approx([1, 1, -1])
    c = box([0.7, 0.2, 0.5], [3, 3, 3])  # per-axis overlaps 0.3, 0.8, 0.5 -> 0.3
    assert mag(gc.solid_distance(a, c, "m")["overlap"], "m") == pytest.approx(0.3)


def test_obb_rotated_distance():
    # unit-half cube rotated 45 deg about z reaches x = sqrt(2)
    o = dict(shape="obb", center=[0, 0, 0], half=[1, 1, 1], yaw=45)
    b = box([2, -5, -1], [3, 5, 1])
    assert mag(gc.solid_distance(o, b, "m")["distance"], "m") == pytest.approx(2 - math.sqrt(2), abs=1e-7)
    # rotated corner into a box face at x=1.2. Erosion by e/2 moves the corner back by
    # (e/2)*sqrt2 and the face forward by e/2: touch when e/2*(1+sqrt2) = sqrt2-1.2
    b2 = box([1.2, -5, -5], [3, 5, 5])
    ov = mag(gc.solid_distance(o, b2, "m")["overlap"], "m")
    assert ov == pytest.approx(2 * (math.sqrt(2) - 1.2) / (1 + math.sqrt(2)), abs=1e-6)


def test_capsules_exact():
    a = dict(shape="capsule", p0=[0, 0, 0], p1=[10, 0, 0], radius=1)
    b = dict(shape="capsule", p0=[5, 3, -5], p1=[5, 3, 5], radius=1)
    assert mag(gc.solid_distance(a, b, "m")["distance"], "m") == pytest.approx(1.0, abs=1e-8)
    b2 = dict(b, p0=[5, 1.5, -5], p1=[5, 1.5, 5])
    assert mag(gc.solid_distance(a, b2, "m")["overlap"], "m") == pytest.approx(0.5, abs=1e-6)
    # skew segments: closest points at x=5 on a, z=0 on b; end-cap case beyond segment end
    b3 = dict(shape="capsule", p0=[13, 0, 4], p1=[20, 0, 4], radius=1)
    assert mag(gc.solid_distance(a, b3, "m")["distance"], "m") == pytest.approx(5 - 2, abs=1e-8)


def test_lsq_overlap_matches_closed_form_for_boxes():
    # tiny rotation forces the general (least-squares + bisection) path
    a = dict(shape="obb", center=[0, 0, 0], half=[2, 1, 1], yaw=1e-7)
    b = box([1.6, -3, -3], [5, 3, 3])
    assert mag(gc.solid_distance(a, b, "m")["overlap"], "m") == pytest.approx(0.4, abs=1e-5)


def test_segment_along_y_is_aabb_and_cylinder_envelope():
    s = dict(shape="segment", p0=[0, 0, 3], p1=[0, 10, 3], width=0.6, height=0.1)
    sol = gc.make_solid(s)
    assert sol.is_aabb()
    lo, hi = sol.aabb()
    assert lo.tolist() == pytest.approx([-0.3, 0, 2.95]) and hi.tolist() == pytest.approx([0.3, 10, 3.05])
    cyl = gc.make_solid(dict(shape="cylinder", p0=[0, 0, 0], p1=[5, 0, 0], diameter=0.2, pad=0.0254))
    lo, hi = cyl.aabb()
    assert hi[2] - lo[2] == pytest.approx(0.2 + 2 * 0.0254)
    vert = gc.make_solid(dict(shape="segment", p0=[1, 1, 0], p1=[1, 1, 3], width=0.4, height=0.2))
    lo, hi = vert.aabb()
    assert hi[2] - lo[2] == pytest.approx(3) and sorted([hi[0] - lo[0], hi[1] - lo[1]]) == pytest.approx([0.2, 0.4])


def test_clash_report_tolerance_rules_and_groups():
    mm = "mm"
    els = [
        box([0, 0, 0], [600, 600, 3000], id="COL1", group="column"),
        # tray touching the column face (0 overlap) and one overlapping by 1 mm: not hard
        dict(shape="segment", p0=[600, 300, 2800], p1=[5000, 300, 2800], width=300, height=100,
             id="T1", group="tray"),
        dict(shape="segment", p0=[-1000, 1000, 2800], p1=[-1, 1000, 2800], width=300, height=100,
             id="T0", group="tray"),
        # busway 200 mm above tray top-to-bottom in z only -> axis gap 200 < 300
        dict(shape="segment", p0=[700, 300, 3050], p1=[4000, 300, 3050], width=150, height=100,
             id="B1", group="busway"),
        # pipe through the column: hard clash
        dict(shape="cylinder", p0=[-500, 300, 1500], p1=[1500, 300, 1500], diameter=100, pad=25.4,
             id="P1", group="chw"),
        box([2000, -1000, 0], [3000, -400, 2000], id="PDU1-zone", group="pdu_zone"),
        dict(shape="cylinder", p0=[2500, -400, 1000], p1=[2500, -100, 1000], diameter=50, id="P2", group="chw"),
    ]
    rep = gc.clash_report(els, mm, tolerance="2 mm",
                          rules=[{"a": "tray", "b": "busway", "axis_gap": "300 mm"},
                                 {"a": "chw", "b": "pdu_zone", "forbid": True}],
                          skip_same_group=True)
    hard = {(h["a"], h["b"]) for h in rep["hard"]} | {(h["b"], h["a"]) for h in rep["hard"]}
    assert ("COL1", "P1") in hard and len(rep["hard"]) == 1
    assert mag(rep["hard"][0]["overlap"], "mm") == pytest.approx(100 + 2 * 25.4, abs=1e-6)  # insulated square envelope inside column
    soft = {s["rule"]: s for s in rep["clearance"]}
    assert mag(soft["axis_gap"]["distance"], "mm") == pytest.approx(3050 - 50 - 2850)
    assert "forbid" in soft  # P2 starts on the PDU zone face (touching counts)
    assert not rep["ok"]
    # 1 mm overlap is within the 2 mm tolerance, 3 mm is not
    a = box([0, 0, 0], [10, 10, 10], id="a")
    rep1 = gc.clash_report([a, box([9, 0, 0], [20, 10, 10], id="b")], mm)
    rep3 = gc.clash_report([a, box([7, 0, 0], [20, 10, 10], id="b")], mm)
    assert rep1["n_hard"] == 0 and rep3["n_hard"] == 1
    # default clearance (soft)
    rep_c = gc.clash_report([a, box([15, 0, 0], [20, 10, 10], id="b")], mm, clearance="10 mm")
    assert rep_c["n_clearance"] == 1 and mag(rep_c["clearance"][0]["distance"], "mm") == pytest.approx(5)
    with pytest.raises(UnitsError):
        gc.clash_report([a], mm, tolerance=2)


def test_polyline_segments_no_self_clash_and_sweep_scale():
    pts = [[0, 0, 3000], [5000, 0, 3000], [5000, 4000, 3000], [5000, 4000, 2500]]
    segs = gc.polyline_to_segments(pts, 300, 100, group="tray", id_prefix="T")
    assert len(segs) == 3
    rep = gc.clash_report(segs, "mm", skip_same_group=True)
    assert rep["ok"] and rep["pairs_checked"] == 0
    # many random boxes: sweep result equals brute force
    rng = np.random.default_rng(1)
    els = []
    for i in range(150):
        lo = rng.uniform(0, 100, 3)
        els.append(box(lo.tolist(), (lo + rng.uniform(1, 8, 3)).tolist(), id=f"b{i}"))
    rep = gc.clash_report(els, "m", tolerance="0.5 m")
    brute = 0
    for i in range(150):
        for j in range(i + 1, 150):
            lo = np.maximum(els[i]["min"], els[j]["min"])
            hi = np.minimum(els[i]["max"], els[j]["max"])
            if (hi - lo).min() > 0.5:
                brute += 1
    assert rep["n_hard"] == brute
