import math

import pytest

from plephys.elec import circuits as ec
from plephys.geo import settlement as gs
from plephys.mech import fire, hydronics as hy, lcc
from plephys.numerics.convergence import gci_three_grid
from plephys.struct import loads
from plephys.units import Q_, mag


# ---- hydronics ----
def test_water_props_20C():
    w = hy.water_props(Q_(20, "degC"))
    assert mag(w["rho"], "kg/m**3") == pytest.approx(998.2, abs=0.2)
    assert mag(w["mu"], "Pa*s") == pytest.approx(1.002e-3, rel=0.005)


def test_laminar_friction():
    f = hy.friction_factor(Q_(1000, ""), Q_(0, "mm"), Q_(1, "in"))
    assert f.magnitude == pytest.approx(0.064, rel=1e-6)


def test_hazen_williams_matches_us_customary_form():
    # US form: dp [psi per 100 ft] = 452 Q^1.85 / (C^1.85 d^4.87), Q gpm, d in
    Qg, C, d = 100.0, 120.0, 4.026
    us = 452 * Qg**1.85 / (C**1.85 * d**4.87)
    si = hy.hazen_williams_dp(Q_(Qg, "gpm"), Q_(d, "in"), Q_(100, "ft"), C)
    assert mag(si, "psi") == pytest.approx(us, rel=0.02)


def test_darcy_close_to_hazen_williams_for_new_steel():
    # New commercial steel: roughness 0.045 mm <-> Hazen-Williams C ~ 140 (C = 120 is aged pipe,
    # ~35 % more pressure drop). Two independent methods must agree when inputs are consistent.
    r = hy.pipe_dp(Q_(100, "gpm"), Q_(4.026, "in"), Q_(100, "ft"), Q_(15, "degC"))
    hw = hy.hazen_williams_dp(Q_(100, "gpm"), Q_(4.026, "in"), Q_(100, "ft"), 140)
    assert mag(r["dp"], "psi") == pytest.approx(mag(hw, "psi"), rel=0.05)
    aged = hy.hazen_williams_dp(Q_(100, "gpm"), Q_(4.026, "in"), Q_(100, "ft"), 120)
    assert mag(aged, "psi") > 1.25 * mag(r["dp"], "psi")
    assert 2 < mag(r["V"], "ft/s") < 3


def test_sensible_heat_500_rule():
    # 500 * gpm * dT(F) = Btu/h for water
    rho, cp = Q_(998, "kg/m**3"), Q_(4.18, "kJ/(kg*K)")
    qh = hy.sensible_heat(Q_(100, "gpm"), Q_(10, "delta_degF"), rho, cp)
    assert mag(qh, "Btu/hour") == pytest.approx(500 * 100 * 10, rel=0.01)


# ---- life-cycle cost ----
def test_pw_factors():
    assert mag(lcc.pv_single(Q_(1000, "USD"), 0.05, 10), "USD") == pytest.approx(613.91, abs=0.01)
    assert mag(lcc.pv_uniform(Q_(1000, "USD"), 0.05, 10), "USD") == pytest.approx(7721.73, abs=0.01)
    assert mag(lcc.pv_escalating(Q_(1000, "USD"), 0.05, 0.0, 10), "USD") == pytest.approx(7721.73, abs=0.01)
    assert mag(lcc.pv_escalating(Q_(1000, "USD"), 0.05, 0.05, 10), "USD") == pytest.approx(10000 / 1.05)


def test_escalating_matches_brute_force_sum():
    A1, i, e, n = 2500.0, 0.03, 0.021, 25
    brute = sum(A1 * (1 + e) ** (k - 1) / (1 + i) ** k for k in range(1, n + 1))
    assert mag(lcc.pv_escalating(Q_(A1, "USD"), i, e, n), "USD") == pytest.approx(brute, rel=1e-12)


def test_lcc_total():
    r = lcc.lcc(Q_(1e6, "USD"), 0.03, 25, annual=[("energy", Q_(1e5, "USD"), 0.02)],
                one_time=[("overhaul", Q_(2e5, "USD"), 12, 0.0)], salvage=Q_(5e4, "USD"))
    parts = sum(mag(v, "USD") for k, v in r.items() if k != "total")
    assert mag(r["total"], "USD") == pytest.approx(parts)


# ---- electrical ----
def test_three_phase_power_and_fault():
    assert mag(ec.power_3ph(Q_(480, "V"), Q_(100, "A"), 1.0), "kW") == pytest.approx(83.14, abs=0.01)
    assert mag(ec.transformer_fla(Q_(1000, "kVA"), Q_(480, "V")), "A") == pytest.approx(1202.8, abs=0.1)
    assert mag(ec.fault_current_infinite_bus(Q_(1000, "kVA"), Q_(480, "V"), 5.75), "kA") == pytest.approx(20.92, abs=0.01)


def test_voltage_drop():
    vd = ec.voltage_drop(Q_(100, "A"), Q_(200, "ft"), Q_(0.049, "ohm/kft"), Q_(0, "ohm/kft"), 1.0)
    assert mag(vd, "V") == pytest.approx(math.sqrt(3) * 100 * 0.2 * 0.049, rel=1e-9)
    vd1 = ec.voltage_drop(Q_(100, "A"), Q_(200, "ft"), Q_(0.049, "ohm/kft"), Q_(0, "ohm/kft"), 1.0, phases=1)
    assert mag(vd1, "V") == pytest.approx(2 * 100 * 0.2 * 0.049, rel=1e-9)


def test_copper_resistivity_ohm_cmil_per_ft():
    r = ec.resistance("copper", Q_(1000, "ft"), Q_(1, "kcmil"), T=Q_(20, "degC"))
    assert mag(r, "ohm") == pytest.approx(10.37, rel=0.005)


# ---- structural ----
def test_simple_span_diaphragm():
    r = loads.simple_span_diaphragm(Q_(200, "plf"), Q_(100, "ft"), Q_(50, "ft"))
    assert mag(r["V"], "kip") == pytest.approx(10)
    assert mag(r["v"], "plf") == pytest.approx(200)
    assert mag(r["M"], "kip*ft") == pytest.approx(250)
    assert mag(r["chord"], "kip") == pytest.approx(5)


def test_seismic_cs():
    r = loads.seismic_cs(1.0, 0.6, 6.5, 1.0, Q_(0.5, "s"), Q_(8, "s"))
    assert r["Cs"] == pytest.approx(1 / 6.5) and r["governs"] == "Eq 12.8-2"
    r = loads.seismic_cs(1.0, 0.6, 6.5, 1.0, Q_(2.0, "s"), Q_(8, "s"))
    assert r["Cs"] == pytest.approx(0.6 / (2 * 6.5)) and r["governs"] == "Eq 12.8-3"
    r = loads.seismic_cs(0.2, 0.05, 8, 1.0, Q_(3.0, "s"), Q_(8, "s"))
    assert r["Cs"] == pytest.approx(0.01) and "minimum" in r["governs"]


def test_diaphragm_fpx_bounds():
    r = loads.diaphragm_fpx(Q_(100, "kip"), Q_(1000, "kip"), Q_(500, "kip"), 1.0, 1.0)
    assert mag(r["Fpx"], "kip") == pytest.approx(100) and "min" in r["governs"]


def test_wind_qz_si_matches_us_constant():
    qz = loads.wind_qz(Q_(115, "mph"), 0.85)
    assert mag(qz, "psf") == pytest.approx(0.00256 * 0.85 * 0.85 * 115**2, rel=0.002)


# ---- geotechnical ----
def test_nc_consolidation():
    r = gs.consolidation(Q_(10, "ft"), 0.3, 0.05, 0.9, Q_(1000, "psf"), Q_(1000, "psf"))
    assert mag(r["S"], "inch") == pytest.approx(120 / 1.9 * 0.3 * math.log10(2), rel=1e-9)
    assert r["case"] == "NC"


def test_oc_crossing_less_than_nc():
    nc = gs.consolidation(Q_(10, "ft"), 0.3, 0.05, 0.9, Q_(1000, "psf"), Q_(1000, "psf"))
    oc = gs.consolidation(Q_(10, "ft"), 0.3, 0.05, 0.9, Q_(1000, "psf"), Q_(1000, "psf"), Q_(1500, "psf"))
    assert oc["case"] == "OC crossing sigma_p" and oc["S"] < nc["S"]


def test_time_factor():
    assert gs.time_factor(0.5) == pytest.approx(0.197, abs=0.001)
    assert gs.time_factor(0.9) == pytest.approx(0.848, abs=0.001)


# ---- numerics ----
def test_gci_exact_second_order():
    h = (1.0, 2.0, 4.0)
    r = gci_three_grid(h, [1 + 0.1 * x**2 for x in h])
    assert r["p"] == pytest.approx(2.0, rel=1e-8) and r["phi_ext"] == pytest.approx(1.0, rel=1e-10)
    assert r["converged"] == "monotonic" and r["asymptotic_ratio"] == pytest.approx(1.0, rel=1e-8)


def test_gci_celik_2008_example():
    # Celik et al. (2008) Table 1, column phi = 6.063 / 5.972 / 5.863, r21 = 1.5, r32 = 1.333
    r = gci_three_grid((1.0, 1.5, 2.0), (6.063, 5.972, 5.863))
    assert r["p"] == pytest.approx(1.53, abs=0.01)
    assert r["phi_ext"] == pytest.approx(6.1685, abs=0.001)
    assert r["gci_fine"] == pytest.approx(0.022, abs=0.0005)


# ---- fire ----
def test_fire_correlations():
    assert mag(fire.d_star(Q_(1000, "kW")), "m") == pytest.approx(0.959, abs=0.002)
    assert fire.mesh_resolution_index(Q_(1000, "kW"), Q_(0.1, "m"))["index"] == pytest.approx(9.59, abs=0.02)
    assert mag(fire.heskestad_flame_height(Q_(1000, "kW"), Q_(1, "m")), "m") == pytest.approx(2.704, abs=0.005)
    assert mag(fire.iso834(Q_(60, "min")), "degC") == pytest.approx(945.3, abs=0.2)
    dT = fire.heskestad_plume_dT(Q_(700, "kW"), Q_(6, "m"), Q_(1, "m"))
    # hand calc: coef = (293.15/(9.80665*1005^2*1.204^2))^(1/3) = 0.02497; z0 = 0.083*700^0.4 - 1.02
    coef = (293.15 / (9.80665 * 1005**2 * 1.204**2)) ** (1 / 3)
    z0 = 0.083 * 700**0.4 - 1.02
    assert mag(dT, "K") == pytest.approx(9.1 * coef * 700e3 ** (2 / 3) * (6 - z0) ** (-5 / 3), rel=1e-6)
    assert 50 < mag(dT, "K") < 400
