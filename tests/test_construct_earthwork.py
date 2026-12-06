"""Earthwork: state conversions, cross-section areas, volumes, mass haul and hauling productivity.

Sources: Peurifoy, Schexnayder & Shapira, Construction Planning, Equipment and Methods, Ch. 4
(swell / shrinkage definitions) and Ch. 9 (cycle time, production, loader-truck balance);
Ghilani & Wolf, Elementary Surveying, Ch. 26 (average end area, prismoidal formula,
mass diagram).  Two-method checks: prismoidal formula vs exact frustum volume; overhaul by
clipped area minus the freehaul rectangle vs direct integration of (loop width - FH) over the
volume, done by hand for the test diagram.
"""

import math

import pytest

from plephys.construct import earthwork as ew
from plephys.units import Q_, UnitsError

FT = lambda v: Q_(v, "ft")
CY = lambda v: Q_(v, "yd**3")


def test_factors_from_unit_weights():
    f = ew.earthwork_factors(Q_(3000, "lb/yd**3"), loose=Q_(2400, "lb/yd**3"), compacted=Q_(3333.33, "lb/yd**3"))
    assert f["swell"] == pytest.approx(0.25) and f["load_factor"] == pytest.approx(0.8)
    assert f["shrinkage"] == pytest.approx(0.10, abs=1e-5)


def test_convert_volume_round_trips():
    assert ew.convert_volume(CY(1000), "bank", "loose", swell=25).magnitude == pytest.approx(1250)
    assert ew.convert_volume(CY(1000), "bank", "compacted", shrinkage=0.10).magnitude == pytest.approx(900)
    # 900 cy compacted fill needs 1250 cy loose hauled
    assert ew.convert_volume(CY(900), "compacted", "loose", swell=0.25, shrinkage=0.10).magnitude == pytest.approx(1250)
    with pytest.raises(ValueError):
        ew.convert_volume(CY(10), "bank", "loose")
    with pytest.raises(UnitsError):
        ew.convert_volume(1000, "bank", "loose", swell=0.2)


def test_section_areas_crossing():
    g = [(FT(-20), FT(10)), (FT(20), FT(10))]
    d = [(FT(-20), FT(8)), (FT(20), FT(12))]
    r = ew.section_areas(g, d)
    assert r["cut"].magnitude == pytest.approx(20) and r["fill"].magnitude == pytest.approx(20)
    # trapezoidal cut: 20 ft base road 2 ft below flat ground with 2:1 slopes -> (20 + 28)/2 x 2 = 48
    road = [(FT(-14), FT(10)), (FT(-10), FT(8)), (FT(10), FT(8)), (FT(14), FT(10))]
    assert ew.section_areas([(FT(-30), FT(10)), (FT(30), FT(10))], road)["cut"].magnitude == pytest.approx(48)


def test_average_end_area_and_prismoidal():
    a = ew.average_end_area(["0+00", "1+00", "2+00"], Q_([100, 200, 0], "ft**2"), pyramid_ends=True)
    assert a["segments"].magnitude[0] == pytest.approx(15000 / 27)
    assert a["segments"].magnitude[1] == pytest.approx(200 * 100 / 3 / 27)
    # frustum of square sections 10 ft and 20 ft over 100 ft: prismoidal is exact
    pris = ew.prismoidal_volume(Q_(100, "ft**2"), Q_(225, "ft**2"), Q_(400, "ft**2"), FT(100))
    exact = 100 / 3 * (100 + 400 + math.sqrt(100 * 400)) / 27
    assert pris.magnitude == pytest.approx(exact)
    aea = ew.average_end_area([FT(0), FT(100)], Q_([100, 400], "ft**2"))["total"]
    assert aea.magnitude > pris.magnitude
    cp = ew.prismoidal_correction(FT(4), FT(8), FT(40), FT(56), FT(100))
    assert cp.magnitude == pytest.approx(100 * 4 * 16 / 324)


def test_mass_haul_balance_and_overhaul():
    st = [FT(0), FT(100), FT(200), FT(300), FT(400)]
    r = ew.mass_haul(st, CY([500, 300, 0, 0]), CY([0, 0, 400, 400]), volumes=True, freehaul=FT(100))
    assert list(r["ordinates"].magnitude) == [0, 500, 800, 400, 0]
    assert list(r["balance_points"].magnitude) == [0, 400]
    lp = r["loops"][0]
    assert lp["volume"].magnitude == 800 and lp["haul_yd3_sta"] == pytest.approx(1700)
    assert lp["average_haul"].magnitude == pytest.approx(212.5)
    # freehaul chord where loop width = 100 ft: 466.67 - 7H/12 = 100 -> H = 628.57
    H = (1400 / 3 - 100) * 12 / 7
    assert lp["overhaul_volume"].magnitude == pytest.approx(H, rel=1e-6)
    # direct integration of (width - FH) dV: 93750 + 4821.4 yd3-ft
    direct = (150000 - 0.225 * 500 ** 2) + ((1400 / 3 - 100) * (H - 500) - 7 / 24 * (H ** 2 - 500 ** 2))
    assert lp["overhaul_yd3_sta"] == pytest.approx(direct / 100, rel=1e-6)


def test_mass_haul_with_shrinkage_from_areas():
    st = [FT(0), FT(100), FT(200)]
    r = ew.mass_haul(st, Q_([0, 270, 0], "ft**2"), Q_([0, 0, 0], "ft**2"), shrinkage=0.1)
    assert r["ordinates"].magnitude[-1] == pytest.approx(1000)
    r2 = ew.mass_haul([FT(0), FT(100)], CY([0]), CY([900]), volumes=True, shrinkage=0.10)
    assert r2["ordinates"].magnitude[-1] == pytest.approx(-1000)
    r3 = ew.mass_haul([FT(0), FT(100), FT(200)], CY([500, 0]), CY([0, 600]), volumes=True)
    assert r3["balance_points"].magnitude[-1] == pytest.approx(100 + 100 * 500 / 600)


def test_truck_production_and_loader_match():
    c = ew.truck_cycle(Q_(4, "minute"), Q_(2, "mile"), Q_(20, "mph"), Q_(30, "mph"),
                       dump_time=Q_(1, "minute"), spot_time=Q_(1, "minute"))
    assert c["cycle"].magnitude == pytest.approx(16)
    p = ew.hauling_production(c["cycle"], CY(12), swell=0.25, payload_limit=Q_(30000, "lbf"),
                              loose_unit_weight=Q_(2400, "lbf/yd**3"), working_minutes_per_hour=Q_(50, "minute"))
    assert p["limited_by"] == "volume" and p["trips_per_hour"] == pytest.approx(3.125)
    assert p["production_loose"].magnitude == pytest.approx(37.5) and p["production_bank"].magnitude == pytest.approx(30)
    p2 = ew.hauling_production(c["cycle"], CY(14), payload_limit=Q_(30000, "lbf"), loose_unit_weight=Q_(2400, "lbf/yd**3"))
    assert p2["limited_by"] == "weight" and p2["load_per_trip_loose"].magnitude == pytest.approx(12.5)
    m = ew.loader_truck_match(CY(12), CY(3), Q_(0.5, "minute"), Q_(16, "minute"), fill_factor=0.9)
    assert m["passes"] == 5 and m["loading_time"].magnitude == pytest.approx(2.5)
    assert m["trucks_exact"] == pytest.approx(6.4) and m["trucks_round_up"] == 7
