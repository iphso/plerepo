"""Air side (mech.ducts) and loads / ventilation (mech.loads)."""

import math

import fluids
import pytest

from plephys import api
from plephys.mech import ducts as du
from plephys.mech import loads as lo
from plephys.units import Q_

RHO_IP = Q_(0.075, "lb/ft**3")
R_IP = "hr*ft**2*delta_degF/Btu"


# ---------------------------------------------------------------------------- ducts

def test_huebscher_matches_ashrae_table():
    # ASHRAE Fundamentals ch. 21 Table 2 (equivalent round of rectangular ducts): 12 x 24 -> 18.3,
    # 12 x 12 -> 13.1, 10 x 20 -> 15.2
    for a, b, de in [(24, 12, 18.3), (12, 12, 13.1), (20, 10, 15.2)]:
        assert du.equivalent_diameter_rect(Q_(a, "in"), Q_(b, "in")).to("in").m == pytest.approx(de, abs=0.05)


def test_flat_oval_reduces_to_round():
    # a = b: flat oval is a circle; ASHRAE eq. 26 gives De = 1.55 (pi/4)^0.625/pi^0.25 b = 1.001 b
    assert du.equivalent_diameter_flat_oval(Q_(12, "in"), Q_(12, "in")).m == pytest.approx(12.0, rel=0.002)
    s = du.duct_section(a=Q_(24, "in"), b=Q_(12, "in"), shape="flat_oval")
    A = math.pi * 144 / 4 + 12 * 12
    assert s["area"].to("in**2").m == pytest.approx(A)


def test_velocity_pressure_standard_air():
    # Pv = (V/4005)^2 in.wg for standard air
    assert du.velocity_pressure(Q_(4005, "ft/min"), RHO_IP).m == pytest.approx(1.0, rel=0.002)
    assert du.velocity_pressure(Q_(2000, "ft/min"), RHO_IP).m == pytest.approx((2000 / 4005) ** 2, rel=0.002)


def test_duct_friction_three_methods():
    r = du.duct_friction(Q_(1000, "cfm"), D=Q_(12, "in"))
    # independent Colebrook (fluids) on the same Re and e/D
    f_fl = fluids.friction.Colebrook(r["Re"], 0.09e-3 / 0.3048)
    assert r["f"] == pytest.approx(f_fl, rel=1e-6)
    # ASHRAE Altshul-Tsal explicit form within 3 %
    alt = du.duct_friction(Q_(1000, "cfm"), D=Q_(12, "in"), method="altshul")
    assert alt["friction_rate"].m == pytest.approx(r["friction_rate"].m, rel=0.03)
    # Wright (1945) friction-chart fit (older roughness basis) within 12 %
    assert r["friction_rate"].m == pytest.approx(du.friction_rate_wright(Q_(1000, "cfm"), Q_(12, "in")).m, rel=0.12)
    # standard air Re = 8.56 D V (ASHRAE ch. 21 eq. 19 IP): D in, V fpm
    assert r["Re"] == pytest.approx(8.56 * 12 * r["V"].to("ft/min").m, rel=0.01)


def test_equal_friction_sizing_and_round_trip():
    r = du.size_round_equal_friction(Q_(1000, "cfm"), Q_(0.1, "in_wc"),
                                     standard_sizes=[Q_(x, "in") for x in range(4, 41)])
    # ASHRAE friction chart: 1000 cfm at 0.1 in/100 ft -> about 13.5-14 in
    assert 13.3 < r["D"].to("in").m < 14.0 and r["D_selected"].m == 14
    back = du.duct_friction(Q_(1000, "cfm"), D=r["D"])
    assert back["friction_rate"].m == pytest.approx(0.1, rel=1e-6)
    assert r["friction_rate_selected"].m < 0.1


def test_velocity_sizing_and_rect_inverse():
    r = du.size_round_velocity(Q_(1000, "cfm"), Q_(1000, "ft/min"))
    assert r["D"].to("in").m == pytest.approx(math.sqrt(4 * 1.0 / math.pi) * 12, rel=1e-9)
    a = du.rect_for_equivalent(Q_(18.28, "in"), Q_(12, "in"), Q_(2, "in"))
    assert a["a"].to("in").m == pytest.approx(24.0, abs=0.05) and a["a_selected"].m == 24
    ab = du.rect_for_aspect(Q_(18.28, "in"), 2.0)
    assert ab["b"].m == pytest.approx(12.0, abs=0.02)


def test_rect_friction_bases_close():
    dh = du.duct_friction(Q_(2000, "cfm"), a=Q_(24, "in"), b=Q_(12, "in"))
    de = du.duct_friction(Q_(2000, "cfm"), a=Q_(24, "in"), b=Q_(12, "in"), basis="De")
    assert dh["friction_rate"].m == pytest.approx(de["friction_rate"].m, rel=0.03)


def test_static_regain_balances_each_section():
    secs = [{"flow": Q_(4000, "cfm"), "L": Q_(20, "ft")}, {"flow": Q_(3000, "cfm"), "L": Q_(20, "ft"), "C": 0.1},
            {"flow": Q_(2000, "cfm"), "L": Q_(20, "ft")}, {"flow": Q_(1000, "cfm"), "L": Q_(20, "ft")}]
    rows = du.static_regain_sizing(secs, Q_(24, "in"), R=0.75)
    for r in rows[1:]:
        assert abs(r["static_change"].m) < 1e-9
        assert r["regain"].m == pytest.approx(r["loss"].m, rel=1e-6)
    ds = [r["D"].m for r in rows]
    assert ds == sorted(ds, reverse=True)


def test_fan_laws_power_and_operating_point():
    f = du.fan_laws(Q_(10000, "cfm"), Q_(2, "in_wc"), Q_(5, "hp"), speed_ratio=0.8)
    assert f["flow"].m == pytest.approx(8000) and f["pressure"].m == pytest.approx(1.28)
    assert f["power"].m == pytest.approx(5 * 0.512)
    # air hp = cfm * in.wg / 6356
    assert du.fan_power(Q_(10000, "cfm"), Q_(3, "in_wc"))["air_power"].m == pytest.approx(30000 / 6356, rel=3e-3)  # 6356 uses 62.4 lb/ft3 water
    fan = du.FanCurve([Q_(x, "cfm") for x in (0, 2000, 4000, 6000, 8000)],
                      [Q_(x, "in_wc") for x in (3.0, 2.9, 2.6, 2.0, 1.0)])
    k = du.system_curve_k(Q_(5000, "cfm"), Q_(2, "in_wc"))
    op = fan.operating_point(k)
    assert fan.pressure(op["flow"]).m == pytest.approx(op["pressure"].m, rel=1e-6)
    op2 = fan.at_speed(0.9).operating_point(k)
    assert op2["flow"].m == pytest.approx(0.9 * op["flow"].m, rel=1e-6)   # pure k Q^2 system
    assert du.system_effect(1.0, Q_(4005, "ft/min"), RHO_IP).m == pytest.approx(1.0, rel=0.002)


def test_api_reaches_new_modules():
    r = api.call("mech.ducts.equivalent_diameter_rect", {"a": "24 in", "b": "12 in"})
    assert r["ok"]
    assert not api.call("mech.ducts.equivalent_diameter_rect", {"a": 24, "b": 12})["ok"]


# ---------------------------------------------------------------------------- 62.1

def test_vbz_voz_hand():
    r = lo.zone_outdoor_air(Q_(5, "cfm"), 5, Q_(0.06, "cfm/ft**2"), Q_(1000, "ft**2"), 0.8)
    assert r["Vbz"].m == pytest.approx(85) and r["Voz"].m == pytest.approx(106.25)
    si = lo.zone_outdoor_air(Q_(2.5, "L/s"), 5, Q_(0.3, "L/(s*m**2)"), Q_(1000, "ft**2"))
    assert si["Vbz"].m == pytest.approx(r["Vbz"].m, rel=0.02)


ZONES = [dict(name="office", Rp="5 cfm", Pz=10, Ra="0.06 cfm/ft**2", Az="2000 ft**2", Vpz="1500 cfm"),
         dict(name="conf", Rp="5 cfm", Pz=20, Ra="0.06 cfm/ft**2", Az="400 ft**2", Vpz="500 cfm", Ez=0.8)]


def test_multizone_appendix_a_hand():
    r = lo.multizone_outdoor_air(ZONES, Ps=25)
    D = 25 / 30
    vou = D * (50 + 100) + (120 + 24)
    assert r["Vou"].m == pytest.approx(vou)
    xs = vou / 2000
    zc = (124 / 0.8) / 500
    assert r["Ev"] == pytest.approx(1 + xs - zc) and r["critical_zone"] == "conf"
    assert r["Vot"].m == pytest.approx(vou / (1 + xs - zc))
    simp = lo.multizone_outdoor_air(ZONES, Ps=25, method="simplified")
    assert simp["Ev"] == 0.75 and simp["Vot"].m == pytest.approx(vou / 0.75)
    simp2 = lo.multizone_outdoor_air(ZONES, Ps=15, method="simplified")
    assert simp2["Ev"] == pytest.approx(0.88 * 0.5 + 0.22)
    tab = lo.multizone_outdoor_air(ZONES, Ps=25, method="table",
                                   ev_table=[(0.15, 1.0), (0.25, 0.9), (0.35, 0.8), (0.45, 0.7), (0.55, 0.6)])
    assert tab["Ev"] == 0.8


def test_appendix_a_secondary_recirculation_reduces_to_simple():
    z = [dict(ZONES[0], Ep=1.0), dict(ZONES[1], Ep=1.0)]
    a = lo.multizone_outdoor_air(z, Ps=25, Er=0.5)
    b = lo.multizone_outdoor_air(ZONES, Ps=25)
    assert a["Ev"] == pytest.approx(b["Ev"])
    # with Ep < 1 and Er > 0 use Fa, Fb, Fc
    z2 = [dict(ZONES[0], Ep=0.6), dict(ZONES[1], Ep=0.6)]
    c = lo.multizone_outdoor_air(z2, Ps=25, Er=0.75)
    ep, er, ez = 0.6, 0.75, 0.8
    Fa, Fb, Fc = ep + (1 - ep) * er, ep, 1 - (1 - ez) * (1 - er) * (1 - ep)
    zc = next(x for x in c["zones"] if x["name"] == "conf")
    assert zc["Evz"] == pytest.approx((Fa + c["Xs"] * Fb - zc["Zpz"] * ep * Fc) / Fa)


# ---------------------------------------------------------------------------- loads

def test_air_load_constants():
    assert lo.sensible_load(Q_(1000, "cfm"), Q_(20, "delta_degF")).m == pytest.approx(1.08 * 1000 * 20, rel=1e-3)
    assert lo.latent_load(Q_(1000, "cfm"), 0.002).m == pytest.approx(4840 * 1000 * 0.002, rel=1e-3)
    assert lo.total_load(Q_(1000, "cfm"), Q_(10, "Btu/lb")).m == pytest.approx(4.5 * 1000 * 10, rel=1e-3)
    q = lo.airflow_for_sensible(Q_(21600, "Btu/hr"), Q_(20, "delta_degF"))
    assert q.m == pytest.approx(1000, rel=1e-3)
    # SI: ASHRAE ch. 18 qs = 1.23 Q(L/s) dt
    si = lo.sensible_load(Q_(1000, "L/s"), Q_(10, "delta_degC"), Q_(1.2, "kg/m**3"), Q_(1.025, "kJ/(kg*K)"))
    assert si.to("W").m == pytest.approx(1.23 * 1000 * 10, rel=1e-3)


def test_u_value_methods():
    films = [Q_(0.68, R_IP), Q_(0.17, R_IP)]
    stud = films + [Q_(4.38, R_IP)]
    cav = films + [Q_(13, R_IP)]
    ser = lo.u_series(cav)
    assert ser["U"].m == pytest.approx(1 / 13.85, rel=1e-9)
    pp = lo.u_parallel_path([(0.25, stud), (0.75, cav)])
    assert pp["U"].m == pytest.approx(0.25 / 5.23 + 0.75 / 13.85, rel=1e-9)
    ip = lo.u_isothermal_planes([films[0], [(0.25, Q_(4.38, R_IP)), (0.75, Q_(13, R_IP))], films[1]])
    assert ip["R_total"].m == pytest.approx(0.85 + 1 / (0.25 / 4.38 + 0.75 / 13), rel=1e-9)
    # isothermal planes gives the higher U (lower R) than parallel path
    assert ip["U"].m > pp["U"].m
    aw = lo.area_weighted_u([(Q_(0.05, "Btu/(hr*ft**2*delta_degF)"), Q_(800, "ft**2")),
                             (Q_(0.45, "Btu/(hr*ft**2*delta_degF)"), Q_(200, "ft**2"))])
    assert aw["U_avg"].m == pytest.approx(0.13)
    assert lo.layer_r(Q_(1, "in"), Q_(0.25, "Btu*in/(hr*ft**2*delta_degF)")).m == pytest.approx(4.0)


def test_infiltration():
    assert lo.infiltration_ach(0.5, Q_(24000, "ft**3")).m == pytest.approx(200)
    q = lo.infiltration_lbl(Q_(100, "in**2"), Q_(40, "delta_degF"), Q_(15, "mph"), 0.0150, 0.0065)
    assert q.m == pytest.approx(100 * math.sqrt(0.015 * 40 + 0.0065 * 225))
    # SI form of the same model: Q[L/s] = A_L[cm2] sqrt(Cs_SI dt + Cw_SI U^2) with ASHRAE's SI Cs
    # for one storey 0.000145 (L/s)^2/(cm^4 K) <-> IP 0.0150 cfm^2/(in^4 F)
    cs_si = 0.0150 * 0.471947 ** 2 * 1.8 / 6.4516 ** 2
    assert cs_si == pytest.approx(0.000145, rel=0.01)


def test_cltd_and_glass():
    # (CLTD + LM) K + (78 - tR) + (tm - 85), tm = 95 - 20/2 = 85
    c = lo.cltd_corrected(Q_(30, "delta_degF"), Q_(75, "degF"), Q_(95, "degF"), Q_(20, "delta_degF"), K=0.83)
    assert c.m == pytest.approx(30 * 0.83 + 3)
    g = lo.glass_solar_load(Q_(100, "ft**2"), 0.5, Q_(200, "Btu/(hr*ft**2)"), 0.6)
    assert g.m == pytest.approx(6000)


def test_rts_identities():
    rts = [0.5, 0.2, 0.1, 0.05, 0.05] + [0.1 / 19] * 19
    const = lo.rts_cooling_load([Q_(1000, "W")] * 24, 0.6, rts)
    assert all(x.to("W").m == pytest.approx(1000) for x in const["cooling_load"])
    pulse = lo.rts_convert([Q_(1000, "W")] + [Q_(0, "W")] * 23, rts)
    assert [x.to("W").m for x in pulse[:3]] == pytest.approx([500, 200, 100])
    cts = lo.cts_conduction(Q_(0.5, "W/(m**2*K)"), Q_(10, "m**2"), [Q_(30, "degC")] * 24, Q_(24, "degC"),
                            [1 / 24] * 24)
    assert cts[5].to("W").m == pytest.approx(0.5 * 10 * 6)
    te = lo.sol_air_temperature(Q_(35, "degC"), Q_(800, "W/m**2"), 0.9, eps_dR_over=Q_(3.9, "delta_degC"))
    assert te.m == pytest.approx(35 + 0.9 * 800 / 17 - 3.9)


def test_degree_day_and_bin():
    r = lo.degree_day_energy(Q_(500, "Btu/(hr*delta_degF)"), Q_(5000, "delta_degF*day"), 0.8,
                             heating_value=Q_(1000, "Btu/ft**3"))
    assert r["energy"].m == pytest.approx(24 * 500 * 5000 / 0.8)
    assert r["fuel_volume"].m == pytest.approx(75000)
    tb = lo.balance_point(Q_(70, "degF"), Q_(5000, "Btu/hr"), Q_(500, "Btu/(hr*delta_degF)"))
    assert tb.m == pytest.approx(60)
    b = lo.bin_energy([(Q_(37, "degF"), Q_(500, "hr")), (Q_(62, "degF"), Q_(700, "hr"))],
                      Q_(500, "Btu/(hr*delta_degF)"), tb)
    assert b["energy"].m == pytest.approx(500 * 23 * 500)
