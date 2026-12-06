"""Chiller / cooling-tower plant tools: IDF + curves, E+ psychrometrics, chiller EIR model,
variable-speed tower (YorkCalc / CoolTools), water usage, Merkel/e-NTU tower, water chemistry."""

import math
from pathlib import Path

import pytest
from CoolProp.HumidAirProp import HAPropsSI

from plephys.mech import chiller as ch
from plephys.mech import eplus as ep
from plephys.mech import tower as tw
from plephys.mech import water_chem as wc
from plephys.units import Q_

# A Chiller:Electric:EIR object and curves copied from the EnergyPlus Chillers.idf data set
# (public E+ dataset; formatting deliberately mixed to exercise the reader).
YORK_IDF = """
! comment line, with commas, that must be ignored
  Chiller:Electric:EIR,
    ElectricEIRChiller York YT 1758kW/6.28COP/Vanes,  !- Name
    1758300,                 !- Reference Capacity {W}
    6.28,                    !- Reference COP {W/W}
    6.67,                    !- Reference Leaving Chilled Water Temperature {C}
    29.44,                   !- Reference Entering Condenser Fluid Temperature {C}
    0.07571, 0.09464,        !- chw flow, cond flow (two fields on one line)
    ElectricEIRChiller York YT 1758kW/6.28COP/Vanes CAPFT,  !- Cooling Capacity Function of Temperature Curve Name
    ElectricEIRChiller York YT 1758kW/6.28COP/Vanes EIRFT,  !- Electric Input to Cooling Output Ratio Function of Temperature Curve Name
    ElectricEIRChiller York YT 1758kW/6.28COP/Vanes EIRFPLR,  !- Electric Input to Cooling Output Ratio Function of Part Load Ratio Curve Name
    0.20,                    !- Minimum Part Load Ratio
    1.06,                    !- Maximum Part Load Ratio
    1.0,                     !- Optimum Part Load Ratio
    0.20,                    !- Minimum Unloading Ratio
    Chilled Water Side Inlet Node,  !- Chilled Water Inlet Node Name
    Chilled Water Side Outlet Node,  !- Chilled Water Outlet Node Name
    Condenser Side Inlet Node,  !- Condenser Inlet Node Name
    Condenser Side Outlet Node,  !- Condenser Outlet Node Name
    WaterCooled,             !- Condenser Type
    ,                        !- Condenser Fan Power Ratio {W/W}
    1.0,                     !- Fraction of Compressor Electric Consumption Rejected by Condenser
    2.0,                     !- Leaving Chilled Water Lower Temperature Limit {C}
    ConstantFlow,            !- Chiller Flow Mode
    0.0;                     !- Design Heat Recovery Water Flow Rate {m3/s}

  Curve:Biquadratic,
    ElectricEIRChiller York YT 1758kW/6.28COP/Vanes CAPFT,  !- Name
    7.079149E-01,            !- Coefficient1 Constant
    -2.006276E-03,           !- Coefficient2 x
    -2.596043E-03,           !- Coefficient3 x**2
    3.005922E-02,            !- Coefficient4 y
    -1.056423E-03,           !- Coefficient5 y**2
    2.045705E-03,            !- Coefficient6 x*y
    4.44,                    !- Minimum Value of x
    8.89,                    !- Maximum Value of x
    15.56,                   !- Minimum Value of y
    35.00;                   !- Maximum Value of y
  Curve:Biquadratic, ElectricEIRChiller York YT 1758kW/6.28COP/Vanes EIRFT,
    5.605391E-01, -1.377994E-02, 6.569542E-05, 1.321951E-02, 2.686074E-04, -5.011451E-04,
    4.44, 8.89, 15.56, 35.00;
  Curve:Quadratic,
    ElectricEIRChiller York YT 1758kW/6.28COP/Vanes EIRFPLR,  !- Name
    1.861223E-01,            !- Coefficient1 Constant
    5.482049E-01,            !- Coefficient2 x
    2.647377E-01,            !- Coefficient3 x**2
    0.20,                    !- Minimum Value of x
    1.06;                    !- Maximum Value of x
"""

# CoolingTowerPerformance:YorkCalc 'YorkCalc Default Tower Model' (E+ PerfCurves.idf) with the
# data set's 26.6667 C maximum inlet wet bulb.
YORKCALC_IDF = """
  CoolingTowerPerformance:YorkCalc,
    YorkCalc Default Tower Model,  !- Name
    -34.4, 26.6667, 1.1111, 22.2222, 1.1111, 40.0, 0.75, 1.25, 8.0,
    -0.359741205, -0.055053608, 0.0023850432, 0.173926877, -0.0248473764, 0.00048430224,
    -0.005589849456, 0.0005770079712, -0.00001342427256, 2.84765801111111, -0.121765149,
    0.0014599242, 1.680428651, -0.0166920786, -0.0007190532, -0.025485194448,
    0.0000487491696, 0.00002719234152, -0.0653766255555556, -0.002278167, 0.0002500254,
    -0.0910565458, 0.00318176316, 0.000038621772, -0.0034285382352, 0.00000856589904,
    -0.000001516821552;
"""

F = lambda f: (f - 32) / 1.8  # noqa: E731
GPM = Q_(1, "gpm").to("m**3/s").m
CFM = Q_(1, "cfm").to("m**3/s").m
P_PHX = 97264.0  # Pa, ~ mean station pressure at 339 m


@pytest.fixture(scope="module")
def lib():
    return ep.IdfLibrary(ep.parse_idf(YORK_IDF + YORKCALC_IDF))


# ---- IDF + curves -------------------------------------------------------------------------------

def test_idf_reader_comments_multiline_and_labels(lib):
    o = lib.find("Chiller:Electric:EIR", "electriceirchiller york yt 1758kW/6.28COP/vanes")
    assert o.num(1) == 1758300 and o.num(2) == 6.28
    assert o.fields[5] == "0.07571" and o.fields[6] == "0.09464"   # two fields on one line
    assert o.fields[19] == ""                                       # blank field kept
    assert o.get("Reference COP") == "6.28"
    assert len(lib.of_class("Curve:Biquadratic")) == 2
    assert lib.search("EIRFT") == ["ElectricEIRChiller York YT 1758kW/6.28COP/Vanes EIRFT"]


def test_biquadratic_matches_hand_arithmetic_and_clamps_inputs(lib):
    c = lib.curve("ElectricEIRChiller York YT 1758kW/6.28COP/Vanes CAPFT")
    x, y = 6.67, 29.44
    hand = (0.7079149 - 2.006276e-3 * x - 2.596043e-3 * x * x + 3.005922e-2 * y
            - 1.056423e-3 * y * y + 2.045705e-3 * x * y)
    assert c(x, y) == pytest.approx(hand, rel=1e-12)
    assert c(x, y) == pytest.approx(0.95007, abs=1e-5)      # not 1.0: RefCap is a normaliser
    # inputs above max are evaluated AT the max (CurveManager clamps, never extrapolates)
    assert c(6.67, 40.0) == c(6.67, 35.0)
    assert c(2.0, 29.44) == c(4.44, 29.44)
    assert c.evaluate(6.67, 40.0)["clamped"] == [False, True]


def test_output_limits_and_other_curve_forms():
    txt = """
    Curve:Cubic, cub, 1, 2, 3, 4, 0, 1, 2.5, 6;
    Curve:Exponent, ex, 0.1, 0.9, 3.0, 0, 1.5;
    Curve:Bicubic, bc, 1,0.1,0.01,0.2,0.02,0.03,0.001,0.002,0.003,0.004, 0,10, 0,10;
    Curve:Quadratic, qd, 0.75, 0.25, 0.0, 0.0, 1.0;
    """
    L = ep.IdfLibrary(ep.parse_idf(txt))
    cub = L.curve("cub")
    assert cub(0.0) == 2.5            # raw 1.0 clamped up to min output 2.5
    assert cub(1.0) == 6.0            # raw 10 clamped down to max output 6
    assert cub(0.5) == pytest.approx(1 + 1 + 0.75 + 0.5)
    ex = L.curve("ex")
    assert ex(0.5) == pytest.approx(0.1 + 0.9 * 0.125)
    assert ex(3.0) == pytest.approx(0.1 + 0.9 * 1.5 ** 3)   # input clamped to 1.5
    bc = L.curve("bc")
    x, y = 2.0, 3.0
    hand = 1 + .1 * x + .01 * x * x + .2 * y + .02 * y * y + .03 * x * y + .001 * x ** 3 + .002 * y ** 3 \
        + .003 * x * x * y + .004 * x * y * y
    assert bc(x, y) == pytest.approx(hand)
    assert L.curve("qd")(0.4) == pytest.approx(0.85)


def test_solve_root_flags():
    x, flag = ep.solve_root(lambda v: v * v - 2.0, 0.0, 2.0, 1e-10)
    assert x == pytest.approx(math.sqrt(2), abs=1e-8) and flag > 0
    x, flag = ep.solve_root(lambda v: v * v + 1.0, 0.0, 2.0, 1e-6)
    assert flag == -2 and x == 0.0


# ---- E+ psychrometrics vs CoolProp (two methods) ------------------------------------------------

@pytest.mark.parametrize("t", [-20.0, -5.0, 0.5, 10.0, 25.0, 40.0, 60.0])
def test_psat_eplus_vs_coolprop(t):
    ref = HAPropsSI("P_w", "T", t + 273.15, "P", 101325, "R", 1.0)
    # CoolProp includes the enhancement factor f(p,T) ~ 1.004; E+ is the pure-water value
    assert ep.psy_psat_fn_temp(t) == pytest.approx(ref, rel=6e-3)


@pytest.mark.parametrize("tdb,twb,p", [(35.0, 24.0, 101325.0), (44.4, 21.0, P_PHX),
                                         (25.0, 18.0, 84000.0), (30.0, 30.0, P_PHX)])
def test_humidity_ratio_and_wet_bulb_vs_coolprop(tdb, twb, p):
    w = ep.psy_w_fn_tdb_twb_pb(tdb, twb, p)
    w_cp = HAPropsSI("W", "T", tdb + 273.15, "P", p, "B", twb + 273.15)
    assert w == pytest.approx(w_cp, rel=0.01)
    assert ep.psy_twb_fn_tdb_w_pb(tdb, w, p) == pytest.approx(twb, abs=0.1)


@pytest.mark.parametrize("t,p", [(20.0, 101325.0), (28.0, P_PHX), (32.0, 84000.0)])
def test_tsat_from_enthalpy_and_density(t, p):
    h = ep.psy_h_fn_tdb_rh_pb(t, 1.0, p)
    h_cp = HAPropsSI("H", "T", t + 273.15, "P", p, "R", 1.0)
    assert h == pytest.approx(h_cp - HAPropsSI("H", "T", 273.15, "P", p, "W", 0.0), rel=0.01)
    assert ep.psy_tsat_fn_h_pb(h, p) == pytest.approx(t, abs=0.05)
    w = ep.psy_w_fn_tdb_rh_pb(t, 0.5, p)
    # PsyRhoAirFnPbTdbW = Pb/(Rda T (1 + 1.6078 W)) is dry-air mass per moist volume = 1/v_da
    rho_cp = 1.0 / HAPropsSI("Vda", "T", t + 273.15, "P", p, "W", w)
    assert ep.psy_rho_air_fn_pb_tdb_w(p, t, w) == pytest.approx(rho_cp, rel=5e-3)


def test_tsat_fn_pb_boiling_point_and_water_density():
    assert ep.psy_tsat_fn_pb(101325.0) == pytest.approx(100.0, abs=0.05)
    # water density: Thiesen fit vs CoolProp IAPWS-95
    from CoolProp.CoolProp import PropsSI
    for t in (4.0, 20.0, 35.0):
        assert ep.rho_water_thiesen(t) == pytest.approx(PropsSI("D", "T", t + 273.15, "P", 101325, "Water"), abs=0.05)


def test_moist_air_eplus_wrapper():
    s = ep.moist_air_eplus(Q_(95, "degF"), Q_(P_PHX, "Pa"), T_wb=Q_(75, "degF"))
    assert s["T_wb"].to("degF").m == pytest.approx(75, abs=0.1)
    with pytest.raises(ValueError):
        ep.moist_air_eplus(Q_(95, "degF"), Q_(P_PHX, "Pa"))


# ---- chiller -------------------------------------------------------------------------------------

def _normalised_chiller():
    """York YT curves re-normalised so CAPFT = EIRFT = EIRFPLR(1) = 1 at the reference point."""
    txt = YORK_IDF
    L = ep.IdfLibrary(ep.parse_idf(txt))
    c = ch.ElectricEIRChiller.from_idf(L, "ElectricEIRChiller York YT 1758kW/6.28COP/Vanes")
    for cv in (c.capft, c.eirft):
        cv.coeff[0] += 1.0 - cv(c.ref_t_chw, c.ref_t_cond)
    c.eirfplr.coeff[0] += 1.0 - c.eirfplr(1.0)
    return c


def test_chiller_reference_point_returns_reference_capacity_and_cop():
    c = _normalised_chiller()
    r = c.calc(c.ref_cap, c.ref_t_chw, c.ref_t_cond)
    assert r["Q_avail_W"] == pytest.approx(c.ref_cap, rel=1e-12)
    assert r["COP"] == pytest.approx(c.ref_cop, rel=1e-12)
    assert c.reference_check()["COP"] == pytest.approx(6.28, rel=1e-12)


def test_chiller_dataset_capacity_is_refcap_times_capft(lib):
    c = ch.ElectricEIRChiller.from_idf(lib, "ElectricEIRChiller York YT 1758kW/6.28COP/Vanes")
    cap = c.available_capacity(Q_(44, "degF"), Q_(85, "degF"))
    assert cap.to("W").m == pytest.approx(1758300 * c.capft(F(44), F(85)), rel=1e-12)
    assert cap.to("ton_r").m < 500            # smaller than the 500 t reference figure
    # MaxPLR caps the load a running machine takes, not the available capacity
    r = c.calc(2.0 * c.ref_cap, F(44), F(85))
    assert r["Q_evap_W"] == pytest.approx(cap.to("W").m * 1.06)
    assert r["load_unmet_W"] > 0


def test_chiller_energy_balance_and_hand_power(lib):
    c = ch.ElectricEIRChiller.from_idf(lib, "ElectricEIRChiller York YT 1758kW/6.28COP/Vanes")
    tchw, tcw = F(44), F(80)
    load = 300 * 3516.853
    r = c.calc(load, tchw, tcw, cond_flow_m3s=1500 * GPM)
    avail = 1758300 * c.capft(tchw, tcw)
    plr = load / avail
    hand = avail / 6.28 * c.eirfplr(plr) * c.eirft(tchw, tcw)
    assert r["power_W"] == pytest.approx(hand, rel=1e-12)
    assert r["Q_cond_W"] == pytest.approx(r["Q_evap_W"] + r["power_W"], rel=1e-12)
    assert r["T_cond_out_C"] == pytest.approx(tcw + r["Q_cond_W"] / (1500 * GPM * 1000 * 4180))
    q = c.operate(Q_(300, "ton_r"), Q_(44, "degF"), Q_(80, "degF"), cond_flow=Q_(1500, "gpm"))
    assert q["power"].to("W").m == pytest.approx(hand, rel=1e-6)  # 1 ton = 3516.8528 W


def test_chiller_cycling_and_false_loading():
    c = _normalised_chiller()
    c.min_plr, c.min_unload = 0.15, 0.25
    avail = c.ref_cap
    r = c.calc(0.10 * avail, c.ref_t_chw, c.ref_t_cond)
    frac = 0.10 / 0.15
    assert r["cycling_ratio"] == pytest.approx(frac)
    assert r["PLR_for_EIR"] == 0.25
    assert r["Q_false_load_W"] == pytest.approx(avail * 0.25 * frac - 0.10 * avail)
    assert r["power_W"] == pytest.approx(avail / c.ref_cop * c.eirfplr(0.25) * frac)
    # heat balance including false load
    assert r["Q_cond_W"] == pytest.approx(r["Q_evap_W"] + r["power_W"] + r["Q_false_load_W"])


def test_staging_by_available_capacity(lib):
    c = ch.ElectricEIRChiller.from_idf(lib, "ElectricEIRChiller York YT 1758kW/6.28COP/Vanes")
    avail = c.available_capacity_W(F(44), F(85))
    s = ch.stage_by_available_capacity(1.5 * avail, c, 2, F(44), F(85))
    assert s["n_on"] == 2 and s["meets_load"]
    s1 = ch.stage_by_available_capacity(0.99 * avail, c, 2, F(44), F(85))
    assert s1["n_on"] == 1


# ---- variable speed tower --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def york(lib):
    return tw.VSTowerModel.from_idf(lib.of_class("CoolingTowerPerformance:YorkCalc")[0])


def test_yorkcalc_dataset_equals_source_builtin(york):
    b = tw.VSTowerModel.yorkcalc_builtin()
    assert york.coeff == b.coeff
    assert york.max_twb == 26.6667 and b.max_twb == 29.4444   # the data set narrows the WB range


def test_yorkcalc_reproduces_cti_rating_point(york):
    # CTI standard rating point 95/85/78 F (10 F range, 7 F approach) at nominal flow, full air:
    # the correlation returns 6.91 F - within 0.1 F of the published 7 F rating.
    a = york.approach(1.0, 1.0, F(78), 10 / 1.8) * 1.8
    assert a == pytest.approx(7.0, abs=0.1)
    # E+ default design (25.6 C WB, 5.5 K range, 3.9 K approach) calibrates to WFRR ~ 1.02
    r = york.calibrate_water_flow_ratio(25.6, 5.5, 3.9)
    assert york.approach(r, 1.0, 25.6, 5.5) == pytest.approx(3.9, abs=1e-3)
    assert 0.95 < r < 1.1


def test_cooltools_builtin_reference_point():
    ct = tw.VSTowerModel.cooltools_crossflow_builtin()
    # Benton et al. (2002) CoolTools model referenced to 25.6 C WB / 5.5 K range / 3.9 K approach
    assert ct.approach(1.0, 1.0, 25.6, 5.5) == pytest.approx(3.9, abs=0.1)
    # WFRR is capped for CoolTools, not for YorkCalc (checkModelBounds)
    assert ct.capped(20, 5, 4, 1.4)[3] == 1.25
    assert tw.VSTowerModel.yorkcalc_builtin().capped(20, 5, 4, 1.4)[3] == 1.4


def test_steady_state_two_routes_agree_and_wb_cap(york):
    # direct (T_out = Twb + Ta(Tr)) vs E+ range-balance root solve
    for twb, tr, w, afr in [(F(70), 5.0, 0.9, 1.0), (F(78), 6.0, 1.1, 0.8), (F(60), 4.0, 0.8, 0.5)]:
        s = york.steady_state_approach(w, afr, twb, tr)
        assert s["balance_check_T_out"] == pytest.approx(s["T_out"], abs=2e-3)
    s = york.steady_state_approach(1.0, 1.0, F(82), 5.5)       # WB above the object maximum
    assert s["twb_used"] == 26.6667
    assert s["approach_actual"] < s["approach_model"]          # evaluated AT the max, not beyond


def _tower(york, n=3):
    fan_cell = 27.6 * 745.7 / (0.936 * 0.97)
    return tw.VariableSpeedTower(york, n, 2100 * GPM, n * 900 * GPM, n * 117000 * CFM,
                                 n * fan_cell, min_afr=0.3, free_conv_frac=0.125)


def test_vs_tower_control_regimes(york):
    T = _tower(york)
    flow = 2100 * GPM
    twb = F(70)
    full = T.simulate(F(95), flow, twb, F(60), n_cells_on=3)
    assert full["mode"] == "full_speed" and full["fan_plr"] == 1.0
    assert full["fan_power_W"] == pytest.approx(T.design_fan_power)
    mod = T.simulate(F(95), flow, twb, F(82), n_cells_on=3)
    assert mod["mode"] == "modulating" and 0.3 < mod["afr"] < 1.0
    assert mod["T_out"] == pytest.approx(F(82))
    assert mod["fan_power_W"] == pytest.approx(T.design_fan_power * mod["afr"] ** 3)
    # the solved air flow really gives the setpoint approach (independent evaluation)
    assert york.approach(mod["wfrr"], mod["afr"], twb, F(95) - F(82)) == pytest.approx(F(82) - twb, abs=2e-4)
    cyc = T.simulate(F(86), flow, F(50), F(81), n_cells_on=3)
    assert cyc["mode"] == "cycling_min_speed" and 0 < cyc["fan_plr"] < 1
    assert cyc["T_out"] == pytest.approx(F(81))
    free = T.simulate(F(86), flow, F(40), F(85.9), n_cells_on=3)
    assert free["mode"] == "free_convection" and free["fan_power_W"] == 0 and free["afr"] == 0.125
    # fan power falls monotonically as the setpoint rises
    p = [T.simulate(F(95), flow, twb, F(s), n_cells_on=3)["fan_power_W"] for s in (78, 80, 82, 84, 86)]
    assert all(a >= b for a, b in zip(p, p[1:]))


def test_cell_staging_rules():
    assert tw.cells_on_dc02(1000, 3, 450) == 2
    assert tw.cells_on_dc02(1500, 3, 450) == 3
    assert tw.cells_on_dc02(300, 3, 450) == 1
    # E+ rounds UP flow/min-per-cell (MaxCell) -> 3 cells even though 1000/3 < 450
    assert tw.cells_on_eplus(1000, 2700, 3, min_frac=0.5) == 3


def test_water_usage_saturated_exit_vs_coolprop_and_balances():
    q, flow, tin, tout = 3.0e6, 2100 * GPM, F(95), F(85)
    tdb, twb, p = F(100), F(75), P_PHX
    w = ep.psy_w_fn_tdb_twb_pb(tdb, twb, p)
    kw = dict(q_rejected_W=q, flow_m3s=flow, t_in=tin, t_out=tout, afr=0.8, cells_on=3, n_cells=3,
              design_water_flow_m3s=flow, design_air_flow_m3s=3 * 117000 * CFM,
              drift_fraction=0.00002, concentration_ratio=4.0, t_db=tdb, w_air=w, t_wb=twb, p_atm=p)
    r = tw.water_usage(**kw)
    # independent: CoolProp saturated outlet at the same enthalpy rise
    h0 = HAPropsSI("H", "T", twb + 273.15, "P", p, "R", 1.0)
    h_out = h0 + q / r["m_air_kg_s"]
    w_out = HAPropsSI("W", "H", h_out, "P", p, "R", 1.0)
    evap_cp = r["m_air_kg_s"] * (w_out / (1 + w_out) - w / (1 + w)) / ep.rho_water_thiesen(
        (tdb + HAPropsSI("T", "H", h_out, "P", p, "R", 1.0) - 273.15) / 2)
    assert r["evaporation_m3s"] == pytest.approx(evap_cp, rel=0.02)
    assert r["drift_m3s"] == pytest.approx(flow * 0.00002 * 0.8)          # scales with AFR
    assert r["blowdown_m3s"] == pytest.approx(r["evaporation_m3s"] / 3 - r["drift_m3s"])
    assert r["makeup_m3s"] == pytest.approx(r["evaporation_m3s"] + r["drift_m3s"] + r["blowdown_m3s"])
    # rule of thumb 1 % per 10 F of range: same order (hot dry air evaporates more)
    lf = tw.water_usage(**{**kw, "mode": "loss_factor", "loss_factor_per_K": 1 / 550})
    assert lf["evaporation_m3s"] == pytest.approx(flow * (tin - tout) / 550)
    assert 0.8 < r["evaporation_m3s"] / lf["evaporation_m3s"] < 2.0
    # E+ quirk: concentration ratio <= 2 -> blowdown = evap - drift
    r2 = tw.water_usage(**{**kw, "concentration_ratio": 2.0})
    assert r2["blowdown_m3s"] == pytest.approx(r2["evaporation_m3s"] - r2["drift_m3s"])


def test_ufm_rule_of_thumb_example():
    # UFM 3-230-13 (2026) example 4-2: 315 L/s, 7.8 C drop -> E = 4.5 L/s
    assert 315 * 7.8 / 550 == pytest.approx(4.5, abs=0.05)
    b = tw.blowdown_for_cycles(Q_(600, "gpm"), Q_(0, "gpm"), 4)       # UFM example: 600/(4-1)
    assert b["blowdown"].to("gpm").m == pytest.approx(200)


def test_condenser_loop_heat_balance(lib, york):
    c = ch.ElectricEIRChiller.from_idf(lib, "ElectricEIRChiller York YT 1758kW/6.28COP/Vanes")
    T = _tower(york)
    flow = 2100 * GPM

    def qc(ts):
        return 2 * c.calc(400 * 3516.853, F(44), ts)["Q_cond_W"]

    r = tw.solve_condenser_loop(tower=T, chiller_qcond_W=qc, flow_m3s=flow, twb=F(72),
                                setpoint=F(80), n_cells_on=3)
    assert r["tower"]["Q_W"] == pytest.approx(r["Q_cond_W"], rel=1e-4)    # tower rejects Q_cond
    assert r["T_supply"] >= F(80) - 1e-9


# ---- Merkel / e-NTU tower ---------------------------------------------------------------------------

def test_simple_tower_ua_roundtrip_and_air_side_balance():
    env = dict(t_db=F(95), w_air=ep.psy_w_fn_tdb_twb_pb(F(95), F(78), 101325.0), t_wb=F(78),
               p_atm=101325.0)
    m_w = 900 * GPM * 997
    ua = tw.ua_for_outlet_temp(F(85), t_water_in=F(95), m_water=m_w, air_flow_m3s=117000 * CFM, **env)
    r = tw.simple_tower_outlet_temp(t_water_in=F(95), m_water=m_w, air_flow_m3s=117000 * CFM, ua=ua, **env)
    assert r["T_out"] == pytest.approx(F(85), abs=1e-5)
    # air-side check: enthalpy rise of saturated air at the outlet wet bulb carries the heat
    rho = ep.psy_rho_air_fn_pb_tdb_w(101325.0, F(95), env["w_air"])
    dh = ep.psy_h_fn_tdb_rh_pb(r["Twb_air_out"], 1, 101325.0) - ep.psy_h_fn_tdb_rh_pb(F(78), 1, 101325.0)
    assert 117000 * CFM * rho * dh == pytest.approx(r["Q_W"], rel=1e-3)
    # more UA -> colder water, bounded by the wet bulb
    r2 = tw.simple_tower_outlet_temp(t_water_in=F(95), m_water=m_w, air_flow_m3s=117000 * CFM, ua=50 * ua, **env)
    assert F(78) < r2["T_out"] < r["T_out"]


# ---- fans / motors ----------------------------------------------------------------------------------

def test_fan_helpers():
    assert tw.fan_affinity(speed_ratio=0.5)["power_ratio"] == 0.125
    table = [(0.0, 0.0), (0.5, 0.125), (0.8, 0.512), (1.0, 1.0)]
    f = tw.fan_power_ratio_from_table(table)
    assert f(0.8) == 0.512 and f(0.65) == pytest.approx((0.125 + 0.512) / 2)
    p = tw.motor_input_power(Q_(27.6, "hp"), 0.936, 0.97)
    assert p.to("kW").m == pytest.approx(27.6 * 0.7457 / (0.936 * 0.97), rel=1e-4)
    with pytest.raises(ValueError):
        tw.motor_input_power(Q_(27.6, "hp"), 93.6)
    assert tw.motor_load_check(Q_(27.6, "hp"), Q_(30, "hp"))["ok"]


# ---- water chemistry ---------------------------------------------------------------------------------

def test_ufm_appendix_a_worked_example():
    # UFM 3-230-13 App. A examples A-1/A-2: TDS 1000, Ca 500, TA 100 (as CaCO3), pH 8.2, 120 F
    r = wc.scaling_indices(tds=1000, t_f=120, ca_hardness_caco3=500, alkalinity_caco3=100, ph=8.2,
                           pheq_method="table")
    assert r["pHs"] == pytest.approx(6.77, abs=0.005)
    assert r["LSI"] == pytest.approx(1.43, abs=0.01)
    assert r["RSI"] == pytest.approx(5.34, abs=0.01)
    assert r["PSI"] == pytest.approx(6.07, abs=0.01)
    assert wc.ph_eq_table(100) == 7.47
    assert wc.factor_b_table(86) == pytest.approx(1.88)          # table's own example


def test_factor_closed_forms():
    assert wc.factor_a(1000) == pytest.approx(0.20)
    assert wc.factor_c(500) == pytest.approx(2.30, abs=0.005)
    assert wc.factor_d(100) == 2.0
    # Carrier closed-form B at 25 C (77 F) = 2.09 (Lenntech/Carrier LSI calculator value)
    assert wc.factor_b_closed_form(25.0) == pytest.approx(2.085, abs=0.003)
    # pHeq closed form with the Puckorius slope 1.465 tracks the table within 0.06 over 50-900 ppm
    for ta in (50, 100, 200, 400, 900):
        assert wc.ph_eq(ta, 1.465) == pytest.approx(wc.ph_eq_table(ta), abs=0.06)


def test_cycles_limits_ufm_example_5_3():
    # UFM 3-230-13 example 5-3: silica 14 ppm -> 150/14 = 10.7 cycles; CaCO3 (TA 60, Ca 100) 4.3
    assert wc.max_cycles_silica(14) == pytest.approx(10.7, abs=0.05)
    assert wc.max_cycles_rough_caco3(60, 100, k=110000) == pytest.approx(4.3, abs=0.05)


def test_psi_limited_cycles_and_floor():
    mk = {"tds": 1720, "calcium_hardness_caco3": 272.2, "alkalinity_caco3": 195, "silica": 16}
    r = wc.max_cycles_for_index(mk, index="PSI", limit=5.6, t_f=95, alkalinity_controlled=120,
                                pheq_slope=1.485)
    c = r["cycles"]
    w = wc.circulating(mk, c, alkalinity_controlled=120)
    psi = wc.scaling_indices(tds=w["tds"], t_f=95, ca_hardness_caco3=w["calcium_hardness_caco3"],
                             alkalinity_caco3=120, pheq_slope=1.485)["PSI"]
    assert psi == pytest.approx(5.6, abs=1e-6)
    c2 = wc.floor_to(c, 0.01)
    assert c2 <= c and c - c2 < 0.01


WQP_CSV = """ActivityStartDate,ActivityStartTime/Time,CharacteristicName,ResultSampleFractionText,ResultMeasureValue,ResultMeasure/MeasureUnitCode,USGSPCode,ResultAnalyticalMethod/MethodName,ActivityIdentifier,ResultStatusIdentifier,ResultDetectionConditionText
2021-04-05,15:30,Calcium,Dissolved,156,mg/l,00915,ICP,a1,Accepted,
2021-04-05,15:30,Alkalinity,Dissolved,193,mg/l CaCO3,29801,titr,a1,Accepted,
2021-04-05,15:30,Total dissolved solids,Dissolved,2140,mg/l,70300,ROE,a1,Accepted,
2021-04-05,15:30,Sulfate,Dissolved,289,mg/l,00945,IC,a1,Accepted,
2021-04-05,15:30,Silica,Dissolved,16.2,mg/l,00955,ICP,a1,Accepted,
2022-07-26,10:00,Calcium,Dissolved,109,mg/l,00915,ICP,a2,Accepted,
2022-07-26,10:00,Calcium,Recoverable,112,mg/l,00916,ICP,a2,Accepted,
2022-07-26,10:00,Hardness, Ca, Mg,,467,mg/l CaCO3,00900,calc,a2,Accepted,
2022-07-26,10:00,Alkalinity,Dissolved,195,mg/l CaCO3,39086,IPT,a2,Accepted,
2022-07-26,10:00,Total dissolved solids,Dissolved,2.34,tons/ac ft,70303,calc,a2,Accepted,
2022-07-26,10:00,Total dissolved solids,Dissolved,1610,mg/l,70301,calc,a2,Accepted,
2022-07-26,10:00,Total dissolved solids,Dissolved,1720,mg/l,70300,ROE,a2,Accepted,
2022-07-26,10:00,Sulfate,Dissolved,205,mg/l,00945,IC,a2,Accepted,
2022-07-26,10:00,Silica,Dissolved,16.0,mg/l,00955,ICP,a2,Accepted,
2022-07-26,10:00,Silica,Total,17.5,mg/l,00956,ICP,a2,Accepted,
2023-03-07,09:00,pH,Total,7.4,std units,00400,field,a3,Accepted,
2023-03-07,09:00,Specific conductance,Total,2580,uS/cm @25C,00095,field,a3,Accepted,
"""


def test_wqp_analysis_of_record(tmp_path):
    # the "Hardness, Ca, Mg" name contains commas -> must be quoted in real files; quote it here
    p = tmp_path / "wqp.csv"
    p.write_text(WQP_CSV.replace("Hardness, Ca, Mg", '"Hardness, Ca, Mg"'))
    res = wc.read_wqp_csv(p)
    d = wc.analysis_dates(res)
    assert d == {"2021-04-05": True, "2022-07-26": True, "2023-03-07": False}
    a = wc.analysis_of_record(res, ca_to_caco3=2.497)
    assert a["date"] == "2022-07-26" and a["superseded_complete_dates"] == ["2021-04-05"]
    assert a["tds"] == 1720                       # measured ROE, not computed, not tons/acre-ft
    assert a["calcium"] == 109                    # dissolved, not recoverable
    assert a["calcium_hardness_caco3"] == pytest.approx(109 * 2.497)
    assert a["silica"] == 16.0
