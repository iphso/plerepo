"""Temporary structures: scaffolds (29 CFR 1926.451), shores and columns (AISC 360-16 E3, NDS 2018),
base plates (AISC 360 J8, Design Guide 1), cranes (load chart, outrigger reactions, 1926.1408
Table A), rigging, construction-period wind.

Sources:
- AISC Steel Construction Manual 15th ed. Table 4-1a / Design Example E.1A: W14x132, Fy = 50 ksi,
  Lc = 30 ft (ry = 3.76 in, Ag = 38.8 in^2): phi_c Pn = 893 kips, Pn/Omega_c = 594 kips.
- NDS 2018 Eq. 3.7-1 (CP) checked against the root of its quadratic c CP^2 - (1 + a) CP + a = 0;
  Eq. 3.3-6 (CL) likewise with c = 0.95.
- ASME B30.9 sling angle factors: 60 deg 1.155, 45 deg 1.414, 30 deg 2.000.
- 29 CFR 1926.1408 Table A; 1926.451(c)(1)(ii) tie rule traced by hand.
- Rigid-base outrigger reactions: closed form R = V/4 +/- V ex/(2a) +/- V ey/(2b) for four
  supports, and three-support statics after lift-off.
"""

import math

import numpy as np
import pytest

from plephys.construct import temporary as t
from plephys.units import Q_, UnitsError

FT = lambda v: Q_(v, "ft")


def test_aisc_e3_w14x132_manual_table_4_1a():
    r = t.aisc_column_e3(Q_(50, "ksi"), Q_(38.8, "inch**2"), Q_(3.76, "inch"), FT(30))
    assert r["Lc_over_r"] == pytest.approx(95.7, abs=0.05)
    assert r["Fe"].magnitude == pytest.approx(31.2, abs=0.05)
    assert r["phiPn"].to("kip").magnitude == pytest.approx(893, rel=0.003)
    assert r["Pn_over_omega"].to("kip").magnitude == pytest.approx(594, rel=0.003)
    assert r["equation"].startswith("E3-2")


def test_aisc_e3_elastic_branch_vs_euler():
    # slender pipe post: Lc/r > 4.71 sqrt(E/Fy) -> Fcr = 0.877 Fe ; Fe Ag equals the Euler load
    A, r_ = Q_(2.23, "inch**2"), Q_(0.787, "inch")
    res = t.aisc_column_e3(Q_(35, "ksi"), A, r_, FT(12))
    assert res["equation"].startswith("E3-3")
    eu = t.euler_buckling(Q_(29000, "ksi"), A * r_ ** 2, FT(12))
    assert res["Pn"].to("lbf").magnitude == pytest.approx(0.877 * eu["Pcr"].magnitude, rel=1e-9)


def _cp_root(a, c):
    roots = np.roots([c, -(1 + a), a])
    return float(min(r.real for r in roots if r.real > 0))


@pytest.mark.parametrize("a", [0.1, 0.3266, 1.0, 3.0])
def test_nds_cp_closed_form_equals_quadratic_root(a):
    for c in (0.8, 0.85, 0.9):
        assert t.nds_cp(a, c) == pytest.approx(_cp_root(a, c), rel=1e-10)


def test_nds_column_hand_calc():
    # 4x4 (3.5 x 3.5 in), Fc = 1350 psi, Emin = 580 ksi, le = 8 ft, CD = 1.25, CF = 1.15
    r = t.nds_column(Q_(1350, "psi"), Q_(580000, "psi"), Q_(3.5, "inch"), Q_(3.5, "inch"), le=FT(8),
                     CD=1.25, CF=1.15, P=Q_(6000, "lbf"))
    assert r["le_over_d"] == pytest.approx(96 / 3.5)
    assert r["FcE"].magnitude == pytest.approx(0.822 * 580000 / (96 / 3.5) ** 2)
    assert r["Fc_star"].magnitude == pytest.approx(1350 * 1.25 * 1.15)
    assert r["CP"] == pytest.approx(0.3007, abs=1e-4)
    assert r["P_allow"].magnitude == pytest.approx(r["Fc_prime"].magnitude * 12.25) and r["ok"]


def test_nds_beam_stability_and_effective_length():
    le = t.nds_effective_length(FT(10), Q_(11.25, "inch"), "uniform_simple")
    # lu/d = 10.7 >= 7 -> 1.63 lu + 3 d
    assert le.to("inch").magnitude == pytest.approx(1.63 * 120 + 3 * 11.25)
    r = t.nds_beam(Q_(900, "psi"), Q_(580000, "psi"), Q_(1.5, "inch"), Q_(11.25, "inch"), FT(20))
    assert r["RB"] == pytest.approx(math.sqrt(240 * 11.25 / 2.25)) and r["FbE"].magnitude == pytest.approx(580)
    a = 580 / 900
    roots = np.roots([0.95, -(1 + a), a])
    assert r["CL"] == pytest.approx(min(x.real for x in roots if x.real > 0), rel=1e-10)
    sh = t.nds_shear(Q_(180, "psi"), Q_(1.5, "inch"), Q_(11.25, "inch"), V=Q_(1500, "lbf"), CD=1.25)
    assert sh["V_allow"].magnitude == pytest.approx(2 / 3 * 225 * 1.5 * 11.25) and sh["ok"]
    br = t.nds_bearing_perp(Q_(625, "psi"), Q_(3.5 * 5.5, "inch**2"), lb=Q_(3.5, "inch"))
    assert br["Cb"] == pytest.approx((3.5 + 0.375) / 3.5)


def test_base_plate_dg1_hand_calc_and_j8():
    cb = t.concrete_bearing(Q_(4, "ksi"), Q_(528, "inch**2"), Q_(2500, "inch**2"))
    assert cb["sqrt_A2_A1"] == 2.0 and cb["phiPp"].magnitude == pytest.approx(0.65 * 0.85 * 4 * 528 * 2)
    r = t.base_plate_thickness(Q_(700, "kip"), Q_(22, "inch"), Q_(24, "inch"), Q_(14.4, "inch"), Q_(14.7, "inch"),
                               Q_(36, "ksi"), Q_(4, "ksi"), A2=Q_(2500, "inch**2"))
    assert r["m"].magnitude == pytest.approx(5.16) and r["n"].magnitude == pytest.approx(5.12)
    assert r["t_min"].magnitude == pytest.approx(5.16 * math.sqrt(2 * 700 / (0.9 * 36 * 22 * 24)))
    assert r["bearing_ok"]


def test_scaffold_capacity_and_planks():
    c = t.scaffold_capacity_check(Q_(6000, "lbf"), Q_(1000, "lbf"), self_weight=Q_(130, "lbf"))
    assert c["required_ultimate"].magnitude == 4130 and c["ok"]
    p = t.scaffold_planks(Q_(1000, "lbf"), Q_(1500, "lbf"), Q_(9.5, "inch"))
    assert (p["planks"], p["by_capacity"], p["by_width"]) == (3, 3, 2)
    assert p["platform_width"].magnitude == pytest.approx(28.5) and p["platform_capacity"].magnitude == 4500
    assert t.scaffold_bays(FT(30), FT(7)) == 5


def test_scaffold_ties_1926_451_c_1_ii():
    # 60 ft high, 5 ft base (> 3 ft -> 26 ft interval), horizontal members every 6.5 ft
    w = t.scaffold_tie_levels(FT(60), FT(5), FT(6.5))
    assert w["tie_levels_ft"] == [19.5, 45.5] and w["interval_ft"] == 26 and w["top_gap_ok"]
    # 3 ft base -> 20 ft interval, first tie at the member closest to 12 ft
    n = t.scaffold_tie_levels(FT(60), FT(3), FT(6.5))
    assert n["tie_levels_ft"] == [13.0, 32.5, 52.0]
    ne = t.scaffold_tie_levels(FT(60), FT(3), FT(6.5), rule="not_exceeding")
    assert all(b - a <= 20 for a, b in zip(ne["tie_levels_ft"], ne["tie_levels_ft"][1:]))
    assert t.scaffold_tie_levels(FT(18), FT(5), FT(6.5))["required"] is False
    cols = t.scaffold_tie_columns(FT(70))
    assert cols["columns"] == 4 and cols["spacing_ft"] == pytest.approx(70 / 3)
    assert t.scaffold_tie_columns(FT(30))["columns"] == 2


def test_scaffold_platform_rules():
    r = t.scaffold_platform_check(platform_height=FT(18), toprail_height=Q_(42, "inch"),
                                  front_edge_gap=Q_(16, "inch"), platform_width=Q_(19, "inch"))
    assert r["fall_protection_required"] and r["checks"]["toprail"] and not r["checks"]["front_edge"]
    assert not r["ok"]
    assert t.scaffold_platform_check(toprail_height=Q_(36, "inch"))["checks"]["toprail"] is False
    assert t.plank_end_check(Q_(8, "inch"), FT(10))["ok"] and not t.plank_end_check(Q_(14, "inch"), FT(10))["ok"]
    assert t.plank_end_check(Q_(14, "inch"), FT(12))["ok"]
    m = t.mudsill_bearing(Q_(3000, "lbf"), Q_(2000, "psf"), sill_area=Q_(2, "ft**2"), legs=2)
    assert m["pressure"].magnitude == pytest.approx(3000) and not m["ok"]


def test_crane_chart_and_lift():
    radii = [40, 60, 80, 100]
    caps = Q_([38000, 24000, 15500, 10200], "lbf")
    assert t.crane_chart_capacity(FT(70), radii, caps)["rated"].magnitude == pytest.approx(19750)
    with pytest.raises(ValueError):
        t.crane_chart_capacity(FT(120), radii, caps)
    chk = t.crane_lift_check(Q_(8746, "lbf"), FT(85), radii, caps, rigging=Q_(300, "lbf"), max_radius=FT(140))
    assert chk["rated"].magnitude == pytest.approx(15500 - 5300 / 4) and chk["ok"]
    d = t.plan_distance((FT(30), FT(118)), (FT(28.1), FT(39.46)))
    assert d.magnitude == pytest.approx(math.hypot(1.9, 78.54))


@pytest.mark.parametrize("kv,ft", [(0.48, 10), (34.5, 10), (50, 10), (115, 15), (230, 20), (345, 20), (500, 25),
                                   (765, 45)])
def test_power_line_table_a(kv, ft):
    assert t.power_line_min_clearance(Q_(kv, "kV"))["min_clearance"].magnitude == ft


def test_power_line_demarcation_option3():
    r = t.power_line_demarcation(FT(155), FT(90), Q_(34.5, "kV"), max_radius=FT(140))
    assert r["max_demarcated_radius"].magnitude == 145 and r["feasible"]
    assert r["within_trigger_at_max_radius"]   # 155 - 140 = 15 ft < 20 ft
    assert t.power_line_min_clearance(Q_(400, "kV"))["trigger_distance"].magnitude == 50


def test_outrigger_reactions_closed_form_and_liftoff():
    sup = [(FT(-10), FT(-8)), (FT(10), FT(-8)), (FT(10), FT(8)), (FT(-10), FT(8))]
    V, ex, ey, a, b = 100000, 2.0, 1.0, 20.0, 16.0
    r = t.outrigger_reactions([{"W": Q_(V, "lbf"), "x": FT(ex), "y": FT(ey)}], sup)
    expect = [V / 4 - V * ex / (2 * a) - V * ey / (2 * b), V / 4 + V * ex / (2 * a) - V * ey / (2 * b),
              V / 4 + V * ex / (2 * a) + V * ey / (2 * b), V / 4 - V * ex / (2 * a) + V * ey / (2 * b)]
    assert [x.magnitude for x in r["reactions"]] == pytest.approx(expect)
    # load far toward one corner: the opposite outrigger lifts off; 3-support statics
    r2 = t.outrigger_reactions([{"W": Q_(60, "kip"), "x": FT(0), "y": FT(0)},
                                {"W": Q_(40, "kip"), "x": FT(20), "y": FT(15)}], sup)
    R = [x.to("lbf").magnitude for x in r2["reactions"]]
    assert r2["lifted_off"] == [0] and R[0] == 0
    xs, ys = [-10, 10, 10, -10], [-8, -8, 8, 8]
    assert sum(R) == pytest.approx(100000)
    assert sum(Ri * x for Ri, x in zip(R, xs)) == pytest.approx(40000 * 20)
    assert sum(Ri * y for Ri, y in zip(R, ys)) == pytest.approx(40000 * 15)
    pad = t.outrigger_pad(r2["max"], FT(4), allowable=Q_(4000, "psf"))
    assert pad["pressure"].magnitude == pytest.approx(R[2] / 16)
    assert pad["min_square_side"].magnitude == pytest.approx(math.sqrt(R[2] / 4000))


def test_rigging():
    assert t.sling_angle_factor(60) == pytest.approx(1.155, abs=5e-4)
    assert t.sling_angle_factor(45) == pytest.approx(1.414, abs=5e-4)
    assert t.sling_angle_factor(30) == pytest.approx(2.000, abs=1e-9)
    s = t.sling_tension(Q_(10000, "lbf"), 2, height=FT(8), length=FT(10))
    assert s["tension"].magnitude == pytest.approx(5000 * 10 / 8)
    s4 = t.sling_tension(Q_(10000, "lbf"), 4, angle_deg=60, effective_legs=2)
    assert s4["tension"].magnitude == pytest.approx(5000 / math.sin(math.radians(60)))
    u = t.two_leg_unequal(Q_(10, "kip"), FT(4), FT(6), FT(8))
    assert (u["V1"].magnitude, u["V2"].magnitude) == pytest.approx((6000, 4000))
    assert u["T1"].magnitude == pytest.approx(6000 * math.sqrt(80) / 8) and u["T2"].magnitude == pytest.approx(5000)
    # horizontal components balance
    assert u["V1"].magnitude * 4 / 8 == pytest.approx(u["V2"].magnitude * 6 / 8)
    cg = t.cg_load_share(Q_(50, "kip"), FT(12), FT(18))
    assert cg["R1"].to("kip").magnitude == pytest.approx(30)


def test_construction_wind():
    # ASCE/SEI 37-14 6.2.1 construction-period factors (< 6 wk 0.75, 6 wk-1 yr 0.8, 1-2 yr 0.85,
    # 2-5 yr 0.9) as quoted by S.K. Ghosh Associates,
    # https://www.skghoshassociates.com/blog/wind-loads-on-temporary-structures/
    assert t.asce37_wind_factor(Q_(3, "year")) == 0.90
    assert t.asce37_wind_factor(Q_(4, "week")) == 0.75
    assert t.asce37_wind_factor(Q_(6, "week")) == 0.80
    assert t.asce37_wind_factor(Q_(18, "month")) == 0.85
    assert t.asce37_wind_factor(Q_(10, "year")) == 1.0
    w = t.temporary_wind_pressure(Q_(115, "mph"), factor=0.8, G=0.85, Cf=1.3, area=Q_(100, "ft**2"))
    q = 0.00256 * 0.85 * 92 ** 2
    assert w["qz"].magnitude == pytest.approx(q) and w["F"].magnitude == pytest.approx(q * 0.85 * 1.3 * 100)


def test_units_are_enforced():
    with pytest.raises(UnitsError):
        t.scaffold_planks(1000, Q_(1500, "lbf"), Q_(9.5, "inch"))
    with pytest.raises(UnitsError):
        t.power_line_min_clearance(34.5)


def test_scaffold_planks_self_weight_and_open_space():
    # 4 x 750 = 3000 lb exactly fits 2 x 1500 lb planks; adding 2 x 45 lb plank self-weight
    # (1926.451(a)(1): "its own weight and at least 4 times the maximum intended load") needs 3
    p = t.scaffold_planks(Q_(750, "lbf"), Q_(1500, "lbf"), Q_(9.5, "inch"), plank_weight=Q_(45, "lbf"))
    assert p["planks"] == 3 and p["capacity_ok"]
    assert t.scaffold_planks(Q_(750, "lbf"), Q_(1500, "lbf"), Q_(9.5, "inch"))["planks"] == 2
    # 36 in frame: 2 planks leave 17 in (> 9.5 in) -> 3 planks leave 7.5 in
    p = t.scaffold_planks(Q_(100, "lbf"), Q_(1500, "lbf"), Q_(9.5, "inch"), frame_width=Q_(36, "inch"),
                          max_open_space=Q_(9.5, "inch"))
    assert p["planks"] == 3 and abs(p["open_space"].m_as("inch") - 7.5) < 1e-9 and p["ok"]
    # 60 in frame, 5 planks leave 12.5 in -> 6 planks (3.0 in)
    p = t.scaffold_planks(Q_(100, "lbf"), Q_(1500, "lbf"), Q_(9.5, "inch"), frame_width=Q_(60, "inch"),
                          max_open_space=Q_(9.5, "inch"))
    assert p["planks"] == 6
    c = t.scaffold_open_space_check(Q_(36, "inch"), Q_(19, "inch"), max_open_space=Q_(9.5, "inch"))
    assert not c["ok"] and abs(c["open_space"].m_as("inch") - 17) < 1e-9
    assert not t.scaffold_open_space_check(Q_(36, "inch"), Q_(28.5, "inch"))["ok"]  # 7.5 in > 1 in
