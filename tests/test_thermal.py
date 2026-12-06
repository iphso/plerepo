import math

import ht
import pytest

from plephys.mech import convection as cv
from plephys.mech import cooling_tower as ct
from plephys.mech import psychro as ps
from plephys.units import Q_


def test_psychro_matches_ashrae_chart():
    # ASHRAE chart, 25 C / 50 % RH, sea level: W ~ 0.00988, dew ~ 13.9 C, h ~ 50.3 kJ/kg
    s = ps.state(Q_(25, "degC"), rh=0.5)
    assert s["W"].m == pytest.approx(0.00988, rel=0.01)
    assert s["T_dp"].m == pytest.approx(13.9, abs=0.1)
    assert s["h"].m == pytest.approx(50.3, rel=0.01)


def test_psychro_two_methods_agree():
    for t, rh in [(10, 0.3), (25, 0.5), (35, 0.4), (40, 0.9)]:
        s = ps.state(Q_(t, "degC"), rh=rh)
        w2 = ps.humidity_ratio_ideal(Q_(t, "degC"), rh)
        assert s["W"].m == pytest.approx(w2.m, rel=0.01)
        assert s["h"].m == pytest.approx(ps.enthalpy_ideal(Q_(t, "degC"), s["W"]).m, rel=0.01)


def test_psychro_roundtrip_and_percent_guard():
    s = ps.state(Q_(35, "degC"), rh=0.4)
    s2 = ps.state(Q_(35, "degC"), T_wb=s["T_wb"])
    assert s2["rh"].m == pytest.approx(0.4, abs=1e-4)
    with pytest.raises(ValueError):
        ps.state(Q_(35, "degC"), rh=40)


def test_pressure_at_elevation():
    # ASHRAE table 1: 1500 m -> 84.556 kPa
    assert ps.pressure_at_elevation(Q_(1500, "m")).to("kPa").m == pytest.approx(84.556, rel=1e-3)


def test_coil_load_balance():
    s_in = ps.state(Q_(26.7, "degC"), T_wb=Q_(19.4, "degC"))
    s_out = ps.state(Q_(12.8, "degC"), rh=0.95)
    r = ps.coil_load(Q_(1, "m**3/s"), s_in, s_out)
    assert r["total"].m > r["sensible"].m > 0
    # latent ~ m * dW * hfg
    assert r["latent"].m == pytest.approx((r["m_da"] * (s_in["W"] - s_out["W"])).m * 2450, rel=0.05)


def test_cooling_tower_range_approach_and_water():
    r = ct.range_approach(Q_(95, "degF"), Q_(85, "degF"), Q_(78, "degF"))
    assert r["range"].to("delta_degF").m == pytest.approx(10)
    assert r["approach"].to("delta_degF").m == pytest.approx(7)
    w = ct.water_balance(Q_(1000, "gpm"), Q_(10, "delta_degF"), 4)
    assert w["evaporation"].m == pytest.approx(8.5)
    assert w["blowdown"].m == pytest.approx(8.5 / 3 - 0.5)
    assert w["makeup"].m == pytest.approx(8.5 + 8.5 / 3)


def test_merkel_number_behaviour():
    k1 = ct.merkel_number(Q_(35, "degC"), Q_(29, "degC"), Q_(24, "degC"), 1.0)
    k2 = ct.merkel_number(Q_(35, "degC"), Q_(27, "degC"), Q_(24, "degC"), 1.0)
    assert 0.5 < k1.m < 3          # typical design KaV/L range
    assert k2.m > k1.m             # closer approach needs more tower
    with pytest.raises(ValueError):
        ct.merkel_number(Q_(35, "degC"), Q_(25, "degC"), Q_(24, "degC"), 3.0)


def test_gnielinski_matches_ht_and_dittus_boelter():
    for Re, Pr in [(1e4, 0.7), (1e5, 0.7), (5e4, 5.0)]:
        f = cv.petukhov_f(Re)
        assert cv.nusselt_internal(Re, Pr) == pytest.approx(
            ht.conv_internal.turbulent_Gnielinski(Re=Re, Pr=Pr, fd=f), rel=1e-9)
        assert cv.nusselt_internal(Re, Pr) == pytest.approx(
            cv.nusselt_internal(Re, Pr, method="dittus_boelter"), rel=0.2)
    assert cv.nusselt_internal(1000, 0.7) == 3.66


def test_lmtd_and_ntu():
    assert cv.lmtd(Q_(20, "delta_degC"), Q_(10, "delta_degC")).m == pytest.approx(10 / math.log(2))
    assert cv.effectiveness_ntu(1.0, 1.0) == pytest.approx(0.5)
    assert cv.effectiveness_ntu(2.0, 0.0) == pytest.approx(1 - math.exp(-2))
