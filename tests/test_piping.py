import math

import fluids
import fluids.piping
import pytest

from plephys.mech import flush as fl
from plephys.mech import piping as pp
from plephys.mech import pumps as pu
from plephys.units import Q_

STEEL = Q_(0.00015, "ft")


# ---------------------------------------------------------------- pipe dimensions

def test_b36_10_published_ids():
    # ASME B36.10M Sch 40 inside diameters (Crane TP-410 B-16): 3" 3.068, 4" 4.026, 6" 6.065,
    # 8" 7.981, 12" 11.938; Sch 80 4" 3.826
    for nps, idn in [(3, 3.068), (4, 4.026), (6, 6.065), (8, 7.981), (12, 11.938), ("1-1/2", 1.610)]:
        assert pp.pipe_dims(nps, "40")["ID"].m == pytest.approx(idn, abs=0.0005)
    assert pp.pipe_dims(4, "80")["ID"].m == pytest.approx(3.826, abs=0.0005)
    # STD differs from Sch 40 at 12" (0.375 wall -> 12.000 ID), from fluids
    assert pp.pipe_dims(12, "STD")["ID"].m == pytest.approx(12.0, abs=0.01)
    # 4" sch 40: 0.6613 gal/ft (Crane B-16)
    assert pp.pipe_dims(4, "40")["volume_per_length"].m == pytest.approx(0.6613, rel=1e-3)


def test_embedded_steel_table_matches_fluids():
    for nps, (od, w40, w80) in pp._B36_10.items():
        for sch, w in (("40", w40), ("80", w80)):
            _, di, do, t = fluids.piping.nearest_pipe(NPS=nps, schedule=sch)
            # fluids carries B36.10M metric ODs (18" = 457 mm, 24" = 610 mm): 0.5 mm band
            assert do / 0.0254 == pytest.approx(od, abs=0.5 / 25.4)
            assert t / 0.0254 == pytest.approx(w, abs=0.1 / 25.4)


def test_copper_b88_published():
    # ASTM B88 / CDA Copper Tube Handbook Table 14.3: L 3" ID 2.945, L 2-1/2" 2.465,
    # K 2" 1.959, M 1" 1.055, L 4" 3.905
    assert pp.pipe_dims(3, "L", "copper")["ID"].m == pytest.approx(2.945, abs=1e-6)
    assert pp.pipe_dims(2.5, "L", "copper")["ID"].m == pytest.approx(2.465, abs=1e-6)
    assert pp.pipe_dims(2, "K", "copper")["ID"].m == pytest.approx(1.959, abs=1e-6)
    assert pp.pipe_dims("1", "M", "copper")["ID"].m == pytest.approx(1.055, abs=1e-6)
    assert pp.pipe_dims(4, "L", "copper")["ID"].m == pytest.approx(3.905, abs=1e-6)
    with pytest.raises(ValueError):
        pp.pipe_dims(0.25, "M", "copper")


def test_plastic_and_bad_schedule():
    # PVC Sch 40 (ASTM D1785) shares the steel OD/wall: 4" ID 4.026
    assert pp.pipe_dims(4, "40", "pvc")["ID"].m == pytest.approx(4.026, abs=0.002)
    assert pp.pipe_dims(2, "80", "cpvc")["OD"].m == pytest.approx(2.375, abs=0.002)
    with pytest.raises(ValueError):
        pp.pipe_dims(4, "K", "steel")


def test_insulated_od_c585_nesting():
    # M-101-style note: DN100 (114.3 mm) + 25 mm insulation -> jacket 168.3 mm (next C585 size)
    r = pp.insulated_od(Q_(114.3, "mm"), Q_(25.4, "mm"))
    assert r["simple"].m == pytest.approx(165.1, abs=0.05)
    assert r["nested"].m == pytest.approx(168.3, abs=0.05)


# ---------------------------------------------------------------- fluid and friction

def test_water_viscosity_published():
    # Cengel & Cimbala Table A-3: 20 C water nu = 1.002e-3/998.0 = 1.004e-6 m2/s
    assert pp.kinematic_viscosity(Q_(20, "degC")).m == pytest.approx(1.004e-6, rel=3e-3)
    # 68 F convention 1.08e-5 ft2/s used by DOE-style project specs
    assert pp.kinematic_viscosity(Q_(68, "degF")).to("ft**2/s").m == pytest.approx(1.08e-5, rel=5e-3)


def test_colebrook_vs_explicit_vs_fluids():
    for Re in (5e3, 2e4, 1e5, 1e6, 1e7):
        for eD in (1e-6, 1e-4, 1e-3, 1e-2):
            fc = pp.colebrook(Re, eD)
            assert fc == pytest.approx(fluids.friction.Colebrook(Re, eD), rel=1e-9)
            assert pp.swamee_jain(Re, eD) == pytest.approx(fc, rel=0.03)
            assert pp.haaland(Re, eD) == pytest.approx(fc, rel=0.03)
            assert pp.churchill(Re, eD) == pytest.approx(fc, rel=0.03)
    # Moody chart: Re 1e5, e/D 1e-4 -> f = 0.0185
    assert pp.colebrook(1e5, 1e-4) == pytest.approx(0.0185, abs=0.0002)
    assert pp.friction_factor(1500, 1e-3) == pytest.approx(64 / 1500)
    assert pp.churchill(1500, 1e-3) == pytest.approx(64 / 1500, rel=0.01)


def test_crane_fully_turbulent_f():
    # Crane TP-410 A-26: 4" Sch 40 commercial steel f_T = 0.017 (e = 0.0018 in, rounded table)
    assert pp.fully_turbulent_f(0.0018 / 4.026) == pytest.approx(0.017, rel=0.05)
    assert pp.K_from_LD(8, 0.017) == pytest.approx(0.136)   # gate valve L/D 8


def test_white_example_cast_iron_oil():
    # White, Fluid Mechanics 7e, Example 6.6: oil rho 900, nu 1e-5 m2/s, 0.2 m3/s, 500 m of
    # 200 mm cast iron (e = 0.26 mm): V = 6.37 m/s, Re = 127,000, f = 0.0227, hf = 117 m
    seg = pp.Segment("ci", Q_(200, "mm"), Q_(500, "m"), Q_(0.26, "mm"))
    r = pp.segment_loss(seg, Q_(0.2, "m**3/s"), pp.fluid(rho=Q_(900, "kg/m**3"), nu=Q_(1e-5, "m**2/s")))
    assert r["V"].to("m/s").m == pytest.approx(6.37, abs=0.01)
    assert r["Re"] == pytest.approx(127000, rel=0.005)
    assert r["f"] == pytest.approx(0.0227, abs=0.0002)
    assert r["h"].to("m").m == pytest.approx(117, rel=0.01)


def test_equivalent_length_and_legs():
    f = pp.fluid(rho=Q_(62.30, "lb/ft**3"), nu=Q_(1.08e-5, "ft**2/s"))
    seg = pp.Segment("4033", Q_(4.026, "in"), Q_(1200, "ft"), STEEL, legs=3, sum_LD=320)
    r = pp.segment_loss(seg, Q_(900, "gpm"), f)
    # hand: each leg 300 gpm; V = 300/(448.83 * 0.08840 ft2) = 7.561 ft/s
    A = math.pi / 4 * (4.026 / 12) ** 2
    V = 300 / 448.831 / A
    assert r["V"].m == pytest.approx(V, rel=1e-4)
    Re = V * (4.026 / 12) / 1.08e-5
    fD = pp.colebrook(Re, 0.00015 / (4.026 / 12))
    h = fD * (1200 + 320 * 4.026 / 12) / (4.026 / 12) * V**2 / (2 * 32.174)
    assert r["h"].m == pytest.approx(h, rel=1e-4)
    # same line via the general parallel solver on 3 identical legs
    assert pp.equal_legs_head(seg, Q_(900, "gpm"), f).m == pytest.approx(r["h"].m, rel=1e-6)


def test_parallel_split_balances_heads():
    f = pp.fluid(T=Q_(60, "degF"))
    a = pp.Segment("a", Q_(4.026, "in"), Q_(300, "ft"), STEEL)
    b = [pp.Segment("b1", Q_(3.068, "in"), Q_(150, "ft"), STEEL),
         pp.Segment("b2", Q_(6.065, "in"), Q_(100, "ft"), STEEL, K=2.0)]
    r = pp.parallel_split([a, b], Q_(600, "gpm"), f)
    assert sum(x.m for x in r["flows"]) == pytest.approx(600, rel=1e-8)
    ha = pp.segment_loss(a, r["flows"][0], f)["h"].m
    hb = pp.series_loss(b, r["flows"][1], f)["h"].m
    assert ha == pytest.approx(hb, rel=1e-6) and ha == pytest.approx(r["h"].m, rel=1e-6)


def test_hazen_williams_two_forms_and_vs_darcy():
    for d, qg in [(2.067, 60), (4.026, 250), (6.065, 600), (11.938, 2500)]:
        si = pp.head_to_pressure(pp.hazen_williams_head(Q_(qg, "gpm"), Q_(d, "in"), Q_(100, "ft"), 130))
        nfpa = pp.hazen_williams_psi(Q_(qg, "gpm"), Q_(d, "in"), Q_(100, "ft"), 130)
        assert nfpa.m == pytest.approx(si.m, rel=0.01)         # SI vs NFPA 13 constants
        r = pp.darcy_vs_hazen_williams(Q_(qg, "gpm"), Q_(d, "in"), Q_(100, "ft"), STEEL, 140)
        assert 0.9 < r["ratio"] < 1.1                            # new steel, C = 140


def test_scaled_component_dp():
    r = pp.scaled_dp(Q_(46, "ft"), Q_(610, "gpm"), Q_(650, "gpm"), Q_(58, "ft"))
    assert r["dp"].m == pytest.approx(46 * (650 / 610) ** 2)
    assert r["ok"] and r["margin"] == pytest.approx((58 - 46 * (650 / 610) ** 2) / 58)
    assert not pp.scaled_dp(Q_(46, "ft"), Q_(610, "gpm"), Q_(700, "gpm"), Q_(58, "ft"))["ok"]


# ---------------------------------------------------------------- pumps

FS600_PTS = ([0, 150, 300, 450, 600, 700], [182, 176, 163, 141, 106, 74])
FS600 = (Q_(FS600_PTS[0], "gpm"), Q_(FS600_PTS[1], "ft"))


def test_pump_curve_fit_and_limits():
    p = pu.PumpCurve(*FS600, fit="pchip")
    for qx, hx in zip(*FS600_PTS):
        assert p.head(Q_(qx, "gpm")).m == pytest.approx(hx)
    quad = pu.PumpCurve(*FS600)
    assert max(abs(quad.head(Q_(qx, "gpm")).m - hx) for qx, hx in zip(*FS600_PTS)) < 6   # LSQ fit residual
    with pytest.raises(ValueError):
        p.head(Q_(701, "gpm"))                                          # beyond the last point
    two = p.parallel(2)
    assert two.head(Q_(1000, "gpm")).m == pytest.approx(p.head(Q_(500, "gpm")).m)
    assert two.q_max.m == 1400
    assert p.series(2).head(Q_(300, "gpm")).m == pytest.approx(326)


def test_operating_point_numeric_vs_analytic():
    a, b, c = 180.0, 0.01, -2.0e-4          # H = a + bQ - ...
    pts = [0, 200, 400, 600, 800]
    p = pu.PumpCurve(Q_(pts, "gpm"), Q_([a + b * x + c * x * x for x in pts], "ft"))
    sysc = pu.SystemCurve(static=Q_(40, "ft"), k=Q_(1.5e-4, "ft/gpm**2"))
    num = pu.operating_point(p, sysc)
    ana = pu.operating_point_quadratic(a, b, c, 40.0, 1.5e-4)
    assert num["flow"].m == pytest.approx(ana, rel=1e-6)
    assert p.coeffs[0] == pytest.approx(a) and p.coeffs[2] == pytest.approx(c)
    # 2 in parallel: analytic with c/4, b/2
    num2 = pu.operating_point(p, sysc, n_units=2)
    assert num2["flow"].m == pytest.approx(pu.operating_point_quadratic(a, b / 2, c / 4, 40, 1.5e-4), rel=1e-6)


def test_affinity_operating_point_on_friction_only_system():
    # pure friction system H = k Q^2 passes through the origin: affinity parabola -> the duty
    # point scales exactly with speed (Q ~ N, H ~ N^2)
    p = pu.PumpCurve(*FS600, fit="cubic")
    sysc = pu.SystemCurve(k=Q_(2.5e-4, "ft/gpm**2"))
    op1 = pu.operating_point(p, sysc)
    op2 = pu.operating_point(p.affinity(speed_ratio=0.8), sysc)
    assert op2["flow"].m == pytest.approx(0.8 * op1["flow"].m, rel=1e-6)
    assert op2["head"].m == pytest.approx(0.64 * op1["head"].m, rel=1e-6)
    pt = pu.affinity_point(Q_(500, "gpm"), Q_(100, "ft"), Q_(20, "hp"), speed_ratio=0.9)
    assert pt["power"].m == pytest.approx(20 * 0.729)


def test_check_duty_parallel_skids_with_per_unit_hose():
    f = pp.fluid(rho=Q_(62.30, "lb/ft**3"), nu=Q_(1.08e-5, "ft**2/s"))
    main = [pp.Segment("m", Q_(6.065, "in"), Q_(1000, "ft"), STEEL, sum_LD=250)]
    hose = pp.Segment("hose", Q_(4.026, "in"), Q_(300, "ft"), Q_(0.0008, "ft"))
    sysc = pu.SystemCurve(static=Q_(20, "ft"), shared_segments=main, per_unit_segments=[hose],
                          per_unit_components=[pu.Component("strainer", Q_(11, "ft"), Q_(600, "gpm"))],
                          fl=f)
    p = pu.PumpCurve(*FS600, fit="pchip")
    Q = Q_(900, "gpm")
    one = pu.check_duty(p, sysc, Q, 1)
    assert not one["ok"] and one["H_available"] is None            # 900 gpm beyond 700 gpm
    two = pu.check_duty(p, sysc, Q, 2)
    hand = (20 + pp.segment_loss(main[0], Q, f)["h"].m + pp.segment_loss(hose, Q / 2, f)["h"].m
            + 11 * (450 / 600) ** 2)
    assert two["H_required"].m == pytest.approx(hand, rel=1e-9)
    assert two["H_available"].m == pytest.approx(141)              # catalogue point at 450 gpm
    assert two["margin"] == pytest.approx((141 - hand) / 141)
    assert pu.min_units_for_duty(p, sysc, Q)["n_units"] == 2


def test_power_and_npsh():
    # 1000 gpm, 100 ft, 75 %: BHP = 1000*100/(3960*0.75) = 33.67 hp
    bhp = pu.bhp_us(Q_(1000, "gpm"), Q_(100, "ft"), 0.75)
    assert bhp.m == pytest.approx(33.67, abs=0.01)
    si = pu.brake_power(Q_(1000, "gpm"), Q_(100, "ft"), 0.75, rho=Q_(999.0, "kg/m**3"))
    assert si.to("hp").m == pytest.approx(bhp.m, rel=0.003)
    assert pu.motor_input(Q_(30, "kW"), 0.93).m == pytest.approx(30 / 0.93)
    # open tank, 60 F, sea level, no lift/loss: (14.696 - 0.2563) psi -> ~33.3 ft (Karassik)
    n = pu.npsh_available(Q_(60, "degF"), Q_(0, "ft"), Q_(0, "ft"))
    assert n["P_vapor"].m == pytest.approx(0.2563, rel=0.01)
    assert n["NPSHa"].m == pytest.approx(33.3, abs=0.15)
    assert pu.npsh_margin(n["NPSHa"], Q_(20, "ft"), 1.3)["ok"]


# ---------------------------------------------------------------- flushing and dosing

def test_required_flush_flow_and_governing_segment():
    segs = [pp.Segment("main", Q_(6.065, "in"), Q_(990, "ft"), STEEL),
            pp.Segment("branch", Q_(2.465, "in"), Q_(1260, "ft"), Q_(5e-6, "ft"), legs=4)]
    r = fl.required_flush_flow(segs, Q_(4, "ft/s"))
    # hand: 4 ft/s * pi/4 (6.065/12)^2 ft2 * 448.83 gpm/cfs = 360.2 gpm
    assert r["flow"].m == pytest.approx(4 * math.pi / 4 * (6.065 / 12) ** 2 * 448.831, rel=1e-4)
    assert r["governing_segment"] == "main"
    assert r["segments"][1]["V"].m > 4
    v = fl.circuit_volumes(segs, [{"name": "BT", "holdup": Q_(500, "gal"), "bypassed": False},
                                  {"name": "HX", "holdup": Q_(200, "gal"), "bypassed": True}])
    pipe = (1.5007 * 990 + 4 * 0.2479 * 1260)   # gal/ft: 6" sch40 1.5007, 2.465" ID 0.2479
    assert v["pipe"].m == pytest.approx(pipe, rel=1e-3)
    assert v["flush"].m == pytest.approx(v["pipe"].m + 500) and v["system"].m == pytest.approx(v["pipe"].m + 700)
    assert fl.displacement_time(Q_(6000, "gal"), Q_(500, "gpm"), 2).m == pytest.approx(0.4)


def test_rinse_displacements_closed_form_vs_simulation():
    # n = ln((2600-450)/(500-450))/0.45 = 8.358 -> 9 whole displacements
    r = fl.displacements_required(2600, 450, 500, eta=0.45)
    assert r["n_exact"] == pytest.approx(math.log(2150 / 50) / 0.45) and r["n"] == 9
    assert r["C_n"] == pytest.approx(450 + 2150 * math.exp(-0.45 * 9))
    assert r["margin_concentration"] == pytest.approx((500 - r["C_n"]) / 500)
    for n, eta in [(1, 1.0), (3.5, 0.62), (9, 0.45)]:
        assert fl.simulate_dilution(2600, 450, n, eta) == pytest.approx(fl.conc_after(2600, 450, n, eta), rel=1e-9)
    with pytest.raises(ValueError):
        fl.displacements_required(2600, 450, 440, 0.45)          # below makeup: never reached
    assert fl.displacements_required(400, 450, 500)["n"] == 0             # already below limit
    # lower-limit target (washing UP towards a higher makeup value)
    lo = fl.displacements_required(6.0, 8.0, 7.5, eta=1.0, sense="lower")
    assert lo["n"] == math.ceil(math.log(2.0 / 0.5))
    assert fl.batch_dilution(100.0, 0.0, 0.1, 2) == pytest.approx(1.0)
    # pint quantities accepted
    rq = fl.displacements_required(Q_(2600, "uS/cm"), Q_(450, "uS/cm"), Q_(0.5, "mS/cm"), 0.62)
    assert rq["n"] == math.ceil(math.log(43) / 0.62)


def test_dosing_arithmetic():
    # spec convention: 1 ppm in 1,000 gal = 0.00834 lb
    assert fl.active_mass_for_ppm(1, Q_(1000, "gal")).m == pytest.approx(0.00834)
    d = fl.dose_to_ppm(50, Q_(10000, "gal"), 0.10, product_density=Q_(10.9, "lb/gal"))
    assert d["active_mass"].m == pytest.approx(4.17)
    assert d["mass"].m == pytest.approx(41.7) and d["volume"].m == pytest.approx(41.7 / 10.9)
    assert fl.packages(d["volume"], Q_(5, "gal"))["packages"] == 1
    assert fl.packages(Q_(10, "gal"), Q_(5, "gal"))["packages"] == 2
    inc = fl.dose_to_ppm(800, Q_(10000, "gal"), 0.68, ppm_existing=500)
    assert inc["delta_ppm"] == 300 and inc["active_mass"].m == pytest.approx(25.02)
    assert fl.volumetric_dose(Q_(1.5, "gal"), Q_(12000, "gal")).m == pytest.approx(18)
    assert fl.ppm_from_mass(Q_(0.00834, "lb"), Q_(1000, "gal")) == pytest.approx(1)
    # sodium nitrite as NO2: 46.005/68.995
    assert fl.as_species(Q_(100, "lb"), 68.995, 46.005).m == pytest.approx(66.68, abs=0.01)
    with pytest.raises(ValueError):
        fl.product_for_active(Q_(1, "lb"), 12)


def test_hydro_proration_margin():
    r = fl.hydro_test_pressure(Q_(85, "psi"), 1.5, Q_(125, "psi"),
                               {"pipe": Q_(300, "psi"), "hose": Q_(150, "psi")})
    assert r["P_test"].m == pytest.approx(127.5) and r["lowest_rated"] == "hose" and r["ok"]
    assert fl.hydro_test_pressure(Q_(70, "psi"), 1.5, Q_(125, "psi"))["governs"] == "minimum"
    assert fl.prorate_by_period(20, 30, 100) == pytest.approx({0: 40, 1: 60})
    assert fl.prorate_by_period(5, 29, 1, period_h=12) == pytest.approx({0: 7 / 24, 1: 0.5, 2: 5 / 24})
    assert fl.relative_margin(62000, 50000) == pytest.approx(12000 / 62000)
    assert fl.relative_margin(6.5, 7.0, "lower") == pytest.approx(0.5 / 6.5)
