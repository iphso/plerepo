"""2D site tools (shapely) and outdoor noise (ISO 9613-1/-2) with hand-checked numbers."""

import math

import pytest

pytest.importorskip("shapely")

from plephys.geom import noise as gn  # noqa: E402
from plephys.geom import site as gs  # noqa: E402
from plephys.units import UnitsError, mag  # noqa: E402

RECT = [[0, 0], [100, 0], [100, 50], [0, 50]]


def test_polygon_area_units():
    r = gs.polygon_area(RECT, "m")
    assert mag(r["area"], "m**2") == 5000 and mag(r["perimeter"], "m") == 300
    assert r["centroid"] == [50, 25]
    sq = [[0, 0], [660, 0], [660, 66], [0, 66]]  # 43560 sq survey ft = 1 acre exactly
    a = gs.polygon_area(sq, "survey_foot")
    # pint >= 0.26 may define the acre on the international foot (4 ppm smaller)
    assert mag(a["area_acre"], "acre") == pytest.approx(1.0, rel=1e-5)
    assert mag(a["area_m2"], "m**2") == pytest.approx(43560 * (1200 / 3937) ** 2)
    with pytest.raises(UnitsError):
        gs.polygon_area(sq, "acre")


def test_setbacks_uniform_and_per_edge():
    assert mag(gs.setback_polygon(RECT, "m", setback="10 m")["area"], "m**2") == pytest.approx(80 * 30)
    # south 10, east 0, north 5, west none
    r = gs.setback_polygon(RECT, "m", edge_setbacks=["10 m", 0, "5 m", None])
    assert mag(r["area"], "m**2") == pytest.approx(100 * 35)
    # 30 ft setback on a parcel in metres
    r2 = gs.setback_polygon(RECT, "m", setback="30 ft")
    assert mag(r2["area"], "m**2") == pytest.approx((100 - 2 * 9.144) * (50 - 2 * 9.144))


def test_buildable_with_wetland_buffer():
    parcel = [[0, 0], [100, 0], [100, 100], [0, 100]]
    wet = {"id": "WET1", "polygon": [[45, 45], [55, 45], [55, 55], [45, 55]], "buffer": "5 m"}
    r = gs.buildable_area(parcel, "m", exclusions=[wet])
    excl = 100 + 4 * 10 * 5 + math.pi * 25
    assert mag(r["excluded_area"], "m**2") == pytest.approx(excl, rel=1e-3)
    assert mag(r["area"], "m**2") == pytest.approx(10000 - excl, rel=1e-4)
    # a wetland strip splitting the parcel -> two pieces, largest first
    strip = {"polygon": [[0, 40], [100, 40], [100, 50], [0, 50]], "buffer": "5 m"}
    r2 = gs.buildable_area(parcel, "m", setback="5 m", exclusions=[strip])
    assert r2["pieces"] == 2
    assert mag(r2["area"], "m**2") == pytest.approx(90 * 30 + 90 * 40)
    assert gs.buildable_area(parcel, "m", setback="5 m", exclusions=[strip], keep_largest=True)["pieces"] == 1


def test_coverage_and_far():
    parcel = [[0, 0], [100, 0], [100, 100], [0, 100]]
    fps = [[[10, 10], [20, 10], [20, 20], [10, 20]], [[50, 50], [60, 50], [60, 60], [50, 60]]]
    r = gs.coverage_ratios(parcel, fps, "m", floors=[2, 1], impervious=[[[0, 0], [100, 0], [100, 6], [0, 6]]])
    assert r["coverage"] == pytest.approx(0.02) and r["far"] == pytest.approx(0.03)
    assert r["impervious_ratio"] == pytest.approx(0.08)


def test_distance_checks_and_nearest():
    feats = {"DH1": [[0, 0], [10, 0], [10, 10], [0, 10]], "R1": [40, 14], "ROAD": {"type": "line", "coords": [[0, -5], [50, -5]]}}
    r = gs.distance_checks(feats, [{"a": "DH1", "b": "R1", "min": "30 m"},
                                   {"a": "DH1", "b": "ROAD", "max": "4 m"}], "m")
    d0 = r["results"][0]
    assert mag(d0["distance"], "m") == pytest.approx(math.hypot(30, 4)) and d0["ok"]
    assert not r["results"][1]["ok"] and r["failures"] == 1
    db = gs.distance_between([[0, 0], [10, 0], [10, 10], [0, 10]], [13, 14], "m")
    assert mag(db["distance"], "m") == pytest.approx(5) and db["nearest_a"] == [10, 10]
    walls = [{"id": "W-STUD", "coords": [[0, 0], [10, 0]]}, {"id": "W-CMU", "coords": [[0, 3], [10, 3]]}]
    nf = gs.nearest_feature([5, 1.4], walls, "ft")
    assert nf["id"] == "W-STUD" and mag(nf["distance"], "ft") == pytest.approx(1.4)
    assert gs.nearest_feature([5, 1.6], walls, "ft")["id"] == "W-CMU"


def test_line_of_sight_and_place_rectangle():
    bldg = {"id": "B", "polygon": [[40, -5], [60, -5], [60, 5], [40, 5]], "height": 10}
    r = gs.line_of_sight([0, 0, 2], [100, 0, 1.5], [bldg], "m")
    assert r["blocked"] and r["blockers"] == ["B"]
    low = dict(bldg, height=1)
    r2 = gs.line_of_sight([0, 0, 2], [100, 0, 1.5], [low], "m")
    assert not r2["blocked"] and mag(r2["clearance"]["B"], "m") == pytest.approx(1.7 - 1)
    c = gs.place_rectangle(RECT, "40 m", "20 m", "m", target=[0, 0], step="5 m", angles=[0])
    assert c[0]["center"] == [20, 10]
    c2 = gs.place_rectangle(RECT, "40 m", "20 m", "m", target=[0, 0], step="5 m", angles=[0],
                            avoid=[[[0, 0], [30, 0], [30, 50], [0, 50]]])
    assert c2[0]["center"] == [50, 10]
    off = gs.offset_polyline([[0, 0], [10, 0]], "3 m", "m", side="left")
    assert off == [[0, 3], [10, 3]]


# ------------------------------------------------------------------------- noise

def test_iso9613_1_matches_iso9613_2_table2():
    t10 = [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117]
    t20 = [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6]
    a10 = list(gn.alpha_octaves("10 degC", 70).values())
    a20 = list(gn.alpha_octaves("20 degC", 70).values())
    for got, ref in zip(a10 + a20, t10 + t20):
        assert got == pytest.approx(ref, abs=0.051 + 0.003 * ref)
    with pytest.raises(UnitsError):
        gn.iso9613_1_alpha(1000, T=20)


def test_divergence_ground_barrier():
    assert gn.a_div("1 m") == pytest.approx(11.0)
    assert gn.a_div("328.084 ft") == pytest.approx(51.0, abs=1e-4)
    assert gn.a_atm("200 m", 3.66) == pytest.approx(0.732)
    assert gn.a_gr_simplified("200 m", hm="1.75 m") == pytest.approx(4.8 - (3.5 / 200) * 18.5)
    hard = gn.a_gr_general("200 m", "1 m", "1 m", 0, 0, 0)
    assert all(v["Agr"] == pytest.approx(-5.1) for v in hard.values())  # -1.5 -1.5 -3*0.7
    soft = gn.a_gr_general("200 m", "1.5 m", "1.5 m", 1, 1, 1)
    cp = 1.5 + 14 * math.exp(-0.46 * 2.25) * (1 - math.exp(-4))
    assert soft[500]["Agr"] == pytest.approx(2 * (-1.5 + cp)) and soft[500]["Am"] == 0
    assert gn.barrier_dz(500, "1 m") == pytest.approx(10 * math.log10(3 + 20 / 0.68))
    K = math.exp(-(1 / 2000) * math.sqrt(50 * 50 * 100 / 2))
    assert gn.barrier_dz(500, "1 m", "50 m", "50 m", "100 m") == pytest.approx(10 * math.log10(3 + 20 / 0.68 * K))
    assert gn.barrier_dz(8000, "10 m") == 20.0 and gn.barrier_dz(8000, "10 m", e="5 m") == 25.0
    assert gn.barrier_dz(500, "-0.2 m") == 0.0
    assert gn.maekawa_attenuation(1.0) == pytest.approx(13.10, abs=0.01)
    assert gn.maekawa_attenuation(0.0) == 5.0 and gn.maekawa_attenuation(-0.5) == 0.0


def test_barrier_geometry_and_iso_level():
    g = gn.barrier_geometry([0, 0, 1], [20, 0, 1], {"line": [[10, -5], [10, 5]], "height": 3}, "m")
    assert mag(g["z"], "m") == pytest.approx(2 * math.sqrt(104) - 20) and mag(g["e"], "m") == 0
    gb = gn.barrier_geometry([0, 0, 1], [20, 0, 1], {"polygon": [[8, -5], [12, -5], [12, 5], [8, 5]], "height": 3}, "m")
    assert mag(gb["e"], "m") == pytest.approx(4) and mag(gb["z"], "m") == pytest.approx(2 * math.sqrt(68) + 4 - 20)
    r = gn.iso9613_level({1000: 100.0}, [0, 0, 1], [200, 0, 1], "m")
    alpha = gn.alpha_octaves("10 degC", 70)[1000]
    expect = 100 - (20 * math.log10(200) + 11) - alpha * 0.2 + 5.1
    assert r["bands"][1000]["L"] == pytest.approx(expect) and r["LA"] == pytest.approx(expect)
    rb = gn.iso9613_level({1000: 100.0}, [0, 0, 1], [200, 0, 1], "m",
                          barriers=[{"line": [[100, -50], [100, 50]], "height": 6}])
    b = rb["bands"][1000]
    assert b["Abar"] == pytest.approx(b["Dz"] + 5.1) and rb["LA"] < r["LA"] - 10
    oct_ = gn.iso9613_level({f: 90.0 for f in gn.BANDS}, [0, 0, 2], [100, 0, 1.5], "m", Gs=1, Gm=1, Gr=1)
    assert oct_["LA"] == pytest.approx(gn.a_weighted_total({f: v["L"] for f, v in oct_["bands"].items()}))


def test_simple_model_and_receiver_sum():
    assert gn.sum_levels([60, 60]) == pytest.approx(63.0103, abs=1e-4)
    s = gn.simple_level(100, [0, 0, 2], [10, 0, 2], "m")
    assert s["L"] == pytest.approx(69.0)
    wall = {"id": "BERM", "polygon": [[4, -50], [6, -50], [6, 50], [4, 50]], "height": 5}
    sb = gn.simple_level(100, [0, 0, 2], [10, 0, 2], "m", blockers=[wall])
    assert sb["L"] == pytest.approx(59.0) and sb["blocked"]
    srcs = [{"id": "GEN", "Lw": 100, "polygon": [[-1, -1], [1, -1], [1, 1], [-1, 1]], "height": 0},
            {"id": "CHL", "Lw": 100, "at": [20, 0, 0]}]
    rec = [{"id": "R1", "at": [10, 0, 1.5]}]
    out = gn.receiver_levels(srcs, rec, "m", min_source_height="2 m")
    d = math.hypot(10, 0.5)
    each = 100 - 20 * math.log10(d) - 11
    assert out["receivers"]["R1"]["L"] == pytest.approx(each + 10 * math.log10(2))
    # the generator's own enclosure does not screen it; another building does
    blk = [{"id": "GEN", "polygon": [[-1, -1], [1, -1], [1, 1], [-1, 1]], "height": 6},
           {"id": "HALL", "polygon": [[14, -9], [16, -9], [16, 9], [14, 9]], "height": 12}]
    out2 = gn.receiver_levels(srcs, rec, "m", blockers=blk, min_source_height="2 m")
    c = out2["receivers"]["R1"]["contributions"]
    assert c["GEN"] == pytest.approx(each) and c["CHL"] == pytest.approx(each - 10)
