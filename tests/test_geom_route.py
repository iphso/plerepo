"""Orthogonal routing, trees and trunk-and-branch on synthetic layouts with hand-computed lengths."""

import time

import numpy as np
import pytest

from plephys.geom import route as gr
from plephys.units import UnitsError, mag


def test_detour_around_box_exact():
    r = gr.orthogonal_route([0, 0], [10, 0], [[4, -3, 6, 3]], "m")
    assert mag(r["length"], "m") == pytest.approx(16.0)  # 10 + 2 x 3
    rb = gr.orthogonal_route([0, 0], [10, 0], [[4, -3, 6, 3]], "m", bend_penalty="0.1 m")
    assert mag(rb["length"], "m") == pytest.approx(16.0) and rb["bends"] == 2  # up at x=0, down at x=10
    r2 = gr.orthogonal_route([0, 0], [10, 0], [[4, -3, 6, 3]], "m", inflate="0.5 m")
    assert mag(r2["length"], "m") == pytest.approx(17.0)
    # obstacle defined in mm, routing in m units with mm clearance
    r3 = gr.orthogonal_route([0, 0], [10, 0], [[4, -3, 6, 3]], "m", clearance="250 mm")
    assert mag(r3["length"], "m") == pytest.approx(16.5)
    # every segment is axis-aligned
    for a, b in r["segments"]:
        assert sum(abs(x - y) > 1e-12 for x, y in zip(a, b)) == 1


def test_bend_penalty_prefers_single_elbow():
    lines = [[2, 4, 6, 8], [2, 4, 6, 8]]
    r = gr.orthogonal_route([0, 0], [10, 10], [], "m", extra_lines=lines, bend_penalty="1 m")
    assert mag(r["length"], "m") == pytest.approx(20) and r["bends"] == 1


def test_levels_and_risers_3d():
    r = gr.orthogonal_route([0, 0, 0], [10, 0, 0], [], "m", levels=[3.0], bounds=[-1, -1, 0, 11, 1, 4])
    assert mag(r["length"], "m") == pytest.approx(16)  # 3 up + 10 + 3 down
    zs = {p[2] for p in r["points"]}
    assert zs == {0.0, 3.0}
    # a beam at the tier forces dropping below it: beam z 2.5..4 across y; level 2 also allowed
    beam = [4, -5, 2.5, 5, 5, 4]
    r2 = gr.orthogonal_route([0, 0, 3], [10, 0, 3], [beam], "m", levels=[2.0, 3.0],
                             bounds=[-1, -6, 0, 11, 6, 4], level_change_penalty="0.5 m")
    # options: drop to level 2 (1 down + 10 + 1 up = 12) vs around in plan (y +-5: 10 + 10 = 20)
    assert mag(r2["length"], "m") == pytest.approx(12)


def test_no_route_and_terminal_inside():
    walls = [[-1, 4, 11, 5], [-1, -5, 11, -4], [4, -6, 5, 6]]
    with pytest.raises(ValueError, match="no obstacle-free"):
        gr.orthogonal_route([0, 0], [10, 0], walls, "m", bounds=[-1, -5, 11, 5])
    with pytest.raises(ValueError, match="inside"):
        gr.orthogonal_route([4.5, 0], [10, 0], walls, "m")
    with pytest.raises(UnitsError):
        gr.orthogonal_route([0, 0], [1, 0], [], "m", clearance=0.3)
    with pytest.raises(UnitsError):
        gr.orthogonal_route([0, 0], [1, 0], [], "kg")


def test_route_tree_shares_runs():
    t = gr.route_tree([[0, 0], [10, 0], [10, 5]], [], "m")
    assert mag(t["length"], "m") == pytest.approx(15)
    # rows of drops behind an obstacle: tree length <= sum of separate routes
    obs = [[3, -1, 4, 9]]
    term = [[0, 4], [8, 0], [8, 4], [8, 8]]
    tr = gr.route_tree(term, obs, "m")
    sep = sum(mag(gr.orthogonal_route(term[0], p, obs, "m")["length"], "m") for p in term[1:])
    assert mag(tr["length"], "m") < sep
    # hand check: root (0,4) reaches (8,0) round y=-1 (5+8+1 = 14) [or (8,8) round y=9, also 14],
    # then a spine along x=8 picks up the other two (4 + 4) -> 22; separate routes 14+18+14 = 46
    assert mag(tr["length"], "m") == pytest.approx(22)
    assert set(tr["order"]) == {0, 1, 2, 3}


def test_mst_and_steiner():
    sq = [[0, 0], [1, 0], [0, 1], [1, 1]]
    assert mag(gr.minimum_spanning_tree(sq, "m")["length"], "m") == pytest.approx(3)
    cross = [[0, 1], [2, 1], [1, 0], [1, 2]]
    st = gr.rectilinear_steiner_tree(cross, "ft")
    assert mag(st["mst_length"], "ft") == pytest.approx(6)
    assert mag(st["length"], "ft") == pytest.approx(4) and st["steiner_points"] == [[1.0, 1.0]]
    segl = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in st["segments"])
    assert segl == pytest.approx(4)


def test_trunk_and_branch():
    rows = [{"id": f"R{i}", "start": [0, 3 * i], "end": [10, 3 * i]} for i in range(3)]
    tb = gr.trunk_and_branch(rows, "m", entry=[-5, 0], coverage=0.8)
    assert tb["trunk_at"] == 0
    assert mag(tb["length"], "m") == pytest.approx(6 + 3 * 8 + 5)
    assert tb["branches"]["R1"] == [[0, 3], [8, 3]]
    # no entry: the trunk sits anywhere along the rows; cost = 24 + span 6
    tb2 = gr.trunk_and_branch(rows, "m")
    assert mag(tb2["length"], "m") == pytest.approx(30) and 0 <= tb2["trunk_at"] <= 10
    # staggered rows along y
    rows_y = [{"id": "A", "start": [0, 0], "end": [0, 10]}, {"id": "B", "start": [4, 12], "end": [4, 22]}]
    tb3 = gr.trunk_and_branch(rows_y, "m", row_axis="y", coverage=1.0)
    # trunk at y in [10,12]: branches 10 + 10 + gap distance 2 total, trunk 4
    assert mag(tb3["length"], "m") == pytest.approx(10 + 10 + 2 + 4)


def test_lengths_and_split():
    segs = [[[0, 0, -0.5], [0, 0, 1.5]], [[0, 0, 1.5], [4, 0, 1.5]], [[4, 0, -0.6], [9, 0, -0.6]]]
    r = gr.segments_length(segs, "m", z_split="0 m")
    assert mag(r["length"], "m") == pytest.approx(11)
    assert mag(r["below"], "m") == pytest.approx(5.5) and mag(r["above"], "m") == pytest.approx(5.5)
    pl = gr.polyline_length([[0, 0, 0], [3, 0, 0], [3, 4, 0], [3, 4, 2]], "mm")
    assert mag(pl["length"], "mm") == 9 and mag(pl["z"], "mm") == 2


def test_plenum_scale_performance():
    rng = np.random.default_rng(0)
    obs = []
    for _ in range(250):
        x, y = rng.uniform(0, 27000), rng.uniform(0, 21000)
        z = rng.choice([0, 2700])
        obs.append([x, y, z, x + 600, y + 600, z + 400])
    t0 = time.time()
    r = gr.orthogonal_route([100, 100, 3200], [26900, 20900, 3200], obs, "mm", inflate=["150 mm", "150 mm", "50 mm"],
                            levels=[3000, 3200, 3400], bounds=[0, 0, 0, 27000, 21000, 3600],
                            bend_penalty="300 mm")
    assert time.time() - t0 < 20
    assert mag(r["length"], "mm") >= 26800 + 20800 - 1e-6
