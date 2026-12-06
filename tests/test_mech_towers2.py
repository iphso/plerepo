"""Two-speed / Merkel variable-speed (VFD) towers, fluid bypass, nominal-capacity UA, and ASTM C585
insulation sizes.

Sources: EnergyPlus CondenserLoopTowers.cc (calculateSingleSpeedTower / calculateTwoSpeedTower /
calculateMerkelVariableSpeedTower / SizeTower), Energy+.idd sizing-factor defaults, the
CoolingTower_MerkelVariableSpeed.idf test file curves; C585 OD table from two distributor charts.
"""

import math

import pytest
from scipy.optimize import brentq

from plephys.mech import eplus as ep
from plephys.mech import insulation as ins
from plephys.mech import piping
from plephys.mech import tower as tw
from plephys.units import Q_


def F(f):
    return (f - 32) / 1.8


ENV = dict(t_db=F(95), w_air=ep.psy_w_fn_tdb_twb_pb(F(95), F(78), 101325.0), t_wb=F(78),
           p_atm=101325.0)


@pytest.fixture(scope="module")
def merkel():
    return tw.MerkelVSTower.from_nominal_capacity(1.0e6)


# ---- nominal capacity rating ------------------------------------------------------------------

def test_nominal_flow_is_3_gpm_per_ton_and_ua_roundtrip():
    # 5.382e-8 m3/s per W of nominal capacity = 3 gpm per ton (the CTI 95/85/78 rating basis)
    gpm_per_ton = Q_(5.382e-8 * 3516.853, "m**3/s").to("gpm").magnitude
    assert gpm_per_ton == pytest.approx(3.0, rel=1e-3)
    r = tw.ua_from_nominal_capacity(1.0e6, 27.6316)
    # range from the heat balance: 1.25 Qnom / (rho V cp)
    assert r["range"] == pytest.approx(1.25e6 / (995.7 * 5.382e-8 * 1e6 * tw.CP_WATER), rel=1e-9)
    chk = tw.simple_tower_outlet_temp(t_water_in=35.0, m_water=995.7 * 5.382e-8 * 1e6,
                                      air_flow_m3s=27.6316, ua=r["UA_W_per_K"], t_db=35.0,
                                      w_air=ep.psy_w_fn_tdb_twb_pb(35.0, 25.6, 101325.0),
                                      t_wb=25.6, p_atm=101325.0)
    assert chk["Q_W"] == pytest.approx(1.25e6, rel=1e-6)
    # 95 F in, ~85 F out at 78 F wb: the nominal rating is the CTI standard point
    assert r["T_water_out"] == pytest.approx(F(85), abs=0.2)


# ---- two-speed tower ----------------------------------------------------------------------------

def _two_speed(merkel, **kw):
    d = tw.two_speed_autosize(ua_high=merkel.ua_design, air_high=merkel.design_air_flow,
                              fan_power_high=merkel.design_fan_power)
    return tw.two_speed_tower(t_in=35.0, m_water=merkel.design_m_water, **d, **ENV, **kw)


def test_two_speed_autosize_factors():
    d = tw.two_speed_autosize(ua_high=1000.0, air_high=10.0, fan_power_high=100.0)
    assert (d["ua_low"], d["air_low"], d["fan_power_low"], d["ua_free"], d["air_free"]) == \
        pytest.approx((600.0, 5.0, 16.0, 100.0, 1.0))


def test_two_speed_regimes_and_interpolation(merkel):
    r_hi = _two_speed(merkel, setpoint=20.0)  # unreachable: full high speed
    assert r_hi["speed_selected"] == 2 and r_hi["fan_cycling_ratio"] == 1.0
    assert r_hi["fan_power_W"] == pytest.approx(merkel.design_fan_power)
    t_free, t_low, t_high = r_hi["T_free"], r_hi["T_low"], r_hi["T_high"]
    assert t_high < t_low < t_free < 35.0
    # free convection meets a high setpoint: no fan, water floats below setpoint
    r0 = _two_speed(merkel, setpoint=t_free + 0.5)
    assert r0["speed_selected"] == 0 and r0["fan_power_W"] == 0 and r0["T_out"] == pytest.approx(t_free)
    # low speed: time fraction between free convection and low speed
    sp = 0.5 * (t_free + t_low)
    r1 = _two_speed(merkel, setpoint=sp)
    f = (sp - t_free) / (t_low - t_free)
    assert r1["speed_selected"] == 1 and r1["T_out"] == sp
    assert r1["fan_power_W"] == pytest.approx(f * 0.16 * merkel.design_fan_power)
    # high speed: time fraction between low and high, fan power blends P_low and P_high
    sp = t_low - 0.25 * (t_low - t_high)
    r2 = _two_speed(merkel, setpoint=sp)
    f = (sp - t_low) / (t_high - t_low)
    assert r2["fan_power_W"] == pytest.approx(f * merkel.design_fan_power
                                              + (1 - f) * 0.16 * merkel.design_fan_power)
    # heat balance
    assert r2["Q_W"] == pytest.approx(merkel.design_m_water * tw.CP_WATER * (35.0 - sp))
    # fan power is continuous at the regime boundaries
    a = _two_speed(merkel, setpoint=t_low + 1e-7)["fan_power_W"]
    b = _two_speed(merkel, setpoint=t_low - 1e-7)["fan_power_W"]
    assert a == pytest.approx(b, rel=1e-4)


def test_two_speed_high_speed_equals_simple_tower(merkel):
    r = _two_speed(merkel, setpoint=10.0)
    s = tw.simple_tower_outlet_temp(t_water_in=35.0, m_water=merkel.design_m_water,
                                    air_flow_m3s=merkel.design_air_flow, ua=merkel.ua_design, **ENV)
    assert r["T_out"] == pytest.approx(s["T_out"], abs=1e-9)


def test_two_speed_multicell_adds_cells(merkel):
    d = tw.two_speed_autosize(ua_high=merkel.ua_design, air_high=merkel.design_air_flow,
                              fan_power_high=merkel.design_fan_power)
    m = merkel.design_m_water
    # MinCell starts with the fewest cells (flow / max per-cell flow); an unmet setpoint adds cells
    r = tw.two_speed_tower(t_in=35.0, m_water=m, setpoint=10.0, n_cells=4, cell_ctrl="MinCell",
                           **d, **ENV)
    assert r["cells_on"] == 4
    assert r["fan_power_W"] == pytest.approx(merkel.design_fan_power)
    # all cells on with UA/N per cell and m/N per cell = the single-cell tower
    one = tw.two_speed_tower(t_in=35.0, m_water=m, setpoint=10.0, **d, **ENV)
    assert r["T_out"] == pytest.approx(one["T_out"], abs=1e-9)


# ---- fluid bypass -------------------------------------------------------------------------------

def test_single_speed_fluid_bypass_holds_setpoint(merkel):
    kw = dict(t_in=35.0, m_water=merkel.design_m_water, ua_high=merkel.ua_design,
              air_high=merkel.design_air_flow, fan_power_high=merkel.design_fan_power,
              ua_free=0.1 * merkel.ua_design, air_free=0.1 * merkel.design_air_flow, **ENV)
    sp = 31.0
    cyc = tw.single_speed_tower(setpoint=sp, **kw)
    byp = tw.single_speed_tower(setpoint=sp, capacity_control="FluidBypass", **kw)
    assert cyc["T_out"] == sp and 0 < cyc["fan_cycling_ratio"] < 1
    assert byp["fan_cycling_ratio"] == 1.0 and byp["fan_power_W"] == merkel.design_fan_power
    assert 0 < byp["bypass_fraction"] < 1
    # E+ stops when the bypass fraction changes by <= 0.01: setpoint held within that tolerance
    assert byp["T_out"] == pytest.approx(sp, abs=0.1)

    # second method: exact bypass fraction from a root solve of the mixing balance
    def mix(f):
        t = tw.simple_tower_outlet_temp(t_water_in=35.0, m_water=merkel.design_m_water * (1 - f),
                                        air_flow_m3s=merkel.design_air_flow, ua=merkel.ua_design,
                                        **ENV)["T_out"]
        return (1 - f) * t + f * 35.0 - sp
    f_exact = brentq(mix, 0.0, 0.99)
    assert byp["bypass_fraction"] == pytest.approx(f_exact, abs=0.01)


def test_fluid_bypass_edge_cases():
    out = tw.fluid_bypass(lambda m: 20.0, t_in=25.0, m_water=10.0, setpoint=26.0,
                          t_out_full_flow=20.0)
    assert out["bypass_fraction"] == 1.0 and out["T_out"] == 25.0
    # a tower outlet that is insensitive to flow: one step gives the exact mix
    out = tw.fluid_bypass(lambda m: 20.0, t_in=30.0, m_water=10.0, setpoint=25.0,
                          t_out_full_flow=20.0)
    assert out["bypass_fraction"] == pytest.approx(0.5) and out["T_out"] == pytest.approx(25.0)
    # setpoint below the tower outlet: no bypass
    out = tw.fluid_bypass(lambda m: 20.0, t_in=30.0, m_water=10.0, setpoint=18.0,
                          t_out_full_flow=20.0)
    assert out["bypass_fraction"] == 0.0


# ---- Merkel variable-speed (VFD) tower --------------------------------------------------------

MERKEL_CURVES_IDF = """
  Curve:Cubic, VS tower fan power mod func air flow ratio, 0.02, 0.0, 0.0, 0.98, 0.2, 1.0, 0.0, 1.0,
    Dimensionless, Dimensionless;
  Curve:Quadratic, VS tower UA mod func air flow ratio, 0.0, 1.3, -0.3, 0.2, 1.0, 0.0, 1.0,
    Dimensionless, Dimensionless;
  Curve:Linear, VS tower UA mod func wetbulb difference, 1.0, 0.0081, -10, 25.0, 0.85, 1.3,
    Dimensionless, Dimensionless;
  Curve:Quadratic, VS tower UA mod func water flow ratio, 0.1082, 1.667, -0.7713, 0.3, 1.0, 0.5,
    1.1, Dimensionless, Dimensionless;
"""


def test_merkel_curves_match_idf_reader():
    built = tw.merkel_example_curves()
    objs = {o.name: ep.Curve.from_idf(o) for o in ep.parse_idf(MERKEL_CURVES_IDF)}
    for c in built.values():
        o = objs[c.name]
        for x in (0.1, 0.2, 0.55, 1.0, 1.3, -12.0, 3.0, 30.0):
            assert c(x) == pytest.approx(o(x))
    assert built["fan_power_f_afr"](0.5) == pytest.approx(0.02 + 0.98 * 0.125)
    assert built["ua_f_wfrr"](1.0) == pytest.approx(1.0039)


def test_merkel_vs_control_regimes(merkel):
    m = merkel.design_m_water
    sim = lambda L: merkel.simulate(load_W=L, t_in=35.0, m_water=m, **ENV)  # noqa: E731
    r = sim(5e4)
    assert r["mode"] == "free_convection" and r["fan_power_W"] == 0
    r = sim(1.0e7)
    assert r["mode"] == "full_speed_load_not_met" and r["afr"] == 1.0
    assert r["fan_power_W"] == pytest.approx(merkel.design_fan_power)
    loads = [3e5, 6e5, 9e5, 1.2e6]
    prev = 0.0
    for L in loads:
        r = sim(L)
        assert r["mode"] == "modulating"
        assert r["Q_W"] == pytest.approx(L, rel=1e-5)
        assert r["fan_power_W"] > prev
        prev = r["fan_power_W"]
        # second method: brentq on the same UA-modified Merkel balance
        f_wb = merkel.ua_f_dtwb(25.56 - ENV["t_wb"])

        def q(a):
            ua = merkel.ua_design * f_wb * merkel.ua_f_afr(a) * merkel.ua_f_wfrr(1.0)
            t = tw.simple_tower_outlet_temp(t_water_in=35.0, m_water=m,
                                            air_flow_m3s=a * merkel.design_air_flow, ua=ua,
                                            **ENV)["T_out"]
            return m * tw.CP_WATER * (35.0 - t) - L
        a = brentq(q, merkel.min_afr, 1.0, xtol=1e-10)
        assert r["afr"] == pytest.approx(a, abs=1e-3)
        assert r["fan_power_W"] == pytest.approx(merkel.design_fan_power * (0.02 + 0.98 * a ** 3),
                                                 rel=1e-2)


def test_merkel_design_point_needs_full_air(merkel):
    # at the rating condition (35 C in, 25.6 C wb) the design load needs ~ full air flow; the
    # water-flow modifier is 1.0039 at WFRR = 1 so AFR comes out just below 1
    env = dict(t_db=35.0, w_air=ep.psy_w_fn_tdb_twb_pb(35.0, 25.6, 101325.0), t_wb=25.6,
               p_atm=101325.0)
    r = merkel.simulate(load_W=1.25e6, t_in=35.0, m_water=merkel.design_m_water, **env)
    assert 0.95 < r["afr"] <= 1.0


# ---- ASTM C585 --------------------------------------------------------------------------------

# Extol of Ohio decimal chart rows (independent transcription of the second source)
EXTOL_ROWS = {
    "1/2": [2.88, 4.00, 5.00, 6.62, 7.62, 8.62, 9.62],
    "1": [3.50, 4.50, 5.56, 6.62, 7.62, 8.62, 9.62],
    "1-1/4": [3.50, 5.00, 5.56, 6.62, 7.62, 8.62, 9.62],
    "2": [4.50, 5.56, 6.62, 7.62, 8.62, 9.62, 10.75],
    "4": [6.63, 7.62, 8.62, 9.62, 10.75, 11.75, 12.75],
    "6": [8.63, 9.62, 10.75, 11.75, 12.75, 14.00, 15.00],
    "10": [12.75, 14.00, 15.00, 16.00, 17.00, 18.00, 19.00],
    "14": [16.00, 17.00, 18.00, 19.00, 20.00, 21.00, 22.00],
    "22": [24.00, 25.00, 26.00, 27.00, 28.00, 29.00, 30.00],
}


@pytest.mark.parametrize("nps", list(EXTOL_ROWS))
def test_c585_matches_second_chart(nps):
    for t, od in zip(ins.C585_THICKNESSES, EXTOL_ROWS[nps]):
        r = ins.c585_insulation(nps, Q_(t, "inch"))
        assert r["insulation_OD"].to("inch").magnitude == pytest.approx(od, abs=0.011)
        assert not r["single_source"]


def test_c585_table_structure():
    # every OD is a nesting size (a standard pipe OD or a whole inch >= 14 in) and the wall
    # (OD - pipe OD)/2 stays within -1/8 .. +1/2 in of nominal
    ladder = {round(r["pipe_OD"], 3) for r in ins.c585_table().values()} | {5.563, 5.562}
    for kind in ("iron_pipe", "copper_tube"):
        for nps, row in ins.c585_table(kind).items():
            prev = 0
            for t, od in row["OD"].items():
                assert od > prev
                prev = od
                assert round(od, 3) in ladder or (od >= 14 and od == int(od)), (kind, nps, t, od)
                assert -0.126 <= (od - row["pipe_OD"]) / 2 - t <= 0.5, (kind, nps, t, od)


def test_c585_vs_smallest_ladder_rule_differs():
    # 'smallest standard pipe OD >= OD + 2t' (piping.insulated_od) is NOT C585: C585 lets the
    # actual wall fall slightly below nominal (NPS 3/4 x 1 in -> 2.875 in, wall 0.91 in)
    r = ins.c585_insulation("3/4", "1 inch")["insulation_OD"].magnitude
    n = piping.insulated_od(Q_(1.050, "inch"), Q_(1, "inch"))["nested"].to("inch").magnitude
    assert r == 2.875 and n == pytest.approx(3.5)


def test_c585_geometry_and_flags():
    r = ins.c585_insulation("2", "1.5 inch")
    assert r["insulation_OD"].magnitude == pytest.approx(5.5625)
    assert r["actual_thickness"].magnitude == pytest.approx((5.5625 - 2.375) / 2)
    r1, r2 = 2.375 / 2, 5.5625 / 2
    assert r["equivalent_thickness"].magnitude == pytest.approx(r2 * math.log(r2 / r1))
    assert ins.c585_insulation(24, "2 inch")["single_source"]
    c = ins.c585_insulation("3/4", "1 inch", kind="copper_tube")
    assert c["pipe_OD"].magnitude == 0.875 and c["single_source"]
    with pytest.raises(ValueError):
        ins.c585_insulation("1/2", "1.25 inch")
    with pytest.raises(ValueError):
        ins.c585_insulation("1/2", "3.5 inch", kind="copper_tube")
