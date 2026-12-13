"""Point-cloud tools on synthetic scans with known openings and a known registration."""

import math

import numpy as np
import pytest

from plephys.geom import scan
from plephys.units import mag


def _wall(rng, length=120.0, height=30.0, step=0.2, openings=()):
    s = np.arange(0, length, step)
    z = np.arange(0, height, step)
    S, Z = np.meshgrid(s, z, indexing="ij")
    S, Z = S.ravel(), Z.ravel()
    keep = np.ones(len(S), bool)
    for s0, s1, z0, z1 in openings:
        keep &= ~((S > s0) & (S < s1) & (Z > z0) & (Z < z1))
    S, Z = S[keep], Z[keep]
    # drop 20 % at random (sparse scan) and add 0.05 ft scatter normal to the wall
    m = rng.random(len(S)) > 0.2
    S, Z = S[m], Z[m]
    off = rng.normal(0, 0.05, len(S))
    return np.column_stack([S, off, Z])


def test_wall_openings_piers_and_spandrels():
    rng = np.random.default_rng(1)
    ops = [(20, 32, -1, 14), (60, 68, 8, 12), (90, 106, -1, 20)]
    P = _wall(rng, openings=ops)
    # interior clutter off the wall line must be ignored
    clutter = np.column_stack([rng.uniform(0, 120, 5000), rng.uniform(3, 50, 5000), rng.uniform(0, 30, 5000)])
    r = scan.wall_openings(np.vstack([P, clutter]), [0, 0], [120, 0], unit="ft", band="0.5 ft",
                           z_min="0 ft", z_max="29.8 ft")
    o = r["openings"]
    assert len(o) == 3
    for got, (s0, s1, z0, z1) in zip(o, ops):
        assert mag(got["s0"], "ft") == pytest.approx(s0, abs=0.5)
        assert mag(got["s1"], "ft") == pytest.approx(s1, abs=0.5)
        assert mag(got["z_top"], "ft") == pytest.approx(z1, abs=0.5)
    assert [x["full_height"] for x in o] == [True, False, True]
    piers = [(mag(p["s0"], "ft"), mag(p["s1"], "ft")) for p in r["piers"]]
    assert len(piers) == 4
    for (a, b), (ea, eb) in zip(piers, [(0, 20), (32, 60), (68, 90), (106, 120)]):
        assert a == pytest.approx(ea, abs=0.5) and b == pytest.approx(eb, abs=0.5)
    pos = sorted((mag(sp["s0"], "ft"), sp["position"]) for sp in r["spandrels"])
    assert len(pos) == 4  # above all three, below the window
    assert sum(p == "below" for _, p in pos) == 1


def test_narrow_gaps_are_not_openings():
    rng = np.random.default_rng(2)
    P = _wall(rng, openings=[(40, 40.6, -1, 31)])  # 0.6 ft panel joint / scan shadow
    r = scan.wall_openings(P, [0, 0], [120, 0], unit="ft", band="0.5 ft")
    assert r["openings"] == [] and len(r["piers"]) == 1


def test_fit_transform_recovers_rotation_and_shift():
    rng = np.random.default_rng(3)
    grid = np.array([[0, 0, 0], [240, 0, 0], [240, 180, 0], [0, 180, 0]], float)
    th = math.radians(17.3)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    # scanner = R^-1 (grid - t)
    t = np.array([512.4, -88.1])
    scanner = grid.copy()
    scanner[:, :2] = (R.T @ (grid[:, :2] - t).T).T + rng.normal(0, 0.01, (4, 2))
    scanner[:, 2] = grid[:, 2] - 101.25
    T = scan.fit_transform(scanner, grid, unit="ft")
    assert T["rotation_deg"] == pytest.approx(17.3, abs=0.02)
    assert mag(T["max"], "ft") < 0.05
    back = scan.apply_transform(scanner, T)
    assert np.allclose(back, grid, atol=0.05)


def test_ply_binary_and_ascii_roundtrip(tmp_path):
    pts = np.array([[1.0, 2.0, 3.0], [4.5, -5.0, 6.25], [7.0, 8.0, 9.0]], np.float32)
    inten = np.array([10, 200, 255], np.uint8)
    hdr = ("ply\nformat binary_little_endian 1.0\ncomment registered to SCANNER frame\n"
           "element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar intensity\nend_header\n").encode()
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1")])
    body = np.zeros(3, dt)
    body["x"], body["y"], body["z"], body["intensity"] = pts[:, 0], pts[:, 1], pts[:, 2], inten
    p = tmp_path / "b.ply"
    p.write_bytes(hdr + body.tobytes())
    info = scan.ply_info(str(p))
    assert info["elements"][0]["count"] == 3 and "SCANNER" in info["comments"][0]
    r = scan.read_ply(str(p))
    assert np.allclose(r["points"], pts) and r["fields"]["intensity"].tolist() == [10, 200, 255]
    a = tmp_path / "a.ply"
    a.write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty double x\nproperty double y\n"
                 "property double z\nend_header\n1 2 3\n4 5 6\n")
    assert scan.read_ply(str(a))["points"].tolist() == [[1, 2, 3], [4, 5, 6]]


def test_wall_lines_from_points():
    rng = np.random.default_rng(4)
    south = _wall(rng, length=100)
    east = _wall(rng, length=60)[:, [1, 0, 2]] + [100, 0, 0]
    r = scan.wall_lines_from_points(np.vstack([south, east]), unit="ft")
    ys = [mag(l["pos"], "ft") for l in r["y_lines"]]
    xs = [mag(l["pos"], "ft") for l in r["x_lines"]]
    assert any(abs(y) < 0.3 for y in ys) and any(abs(x - 100) < 0.3 for x in xs)
