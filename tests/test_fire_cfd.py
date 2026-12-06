"""Fire plume physics, fire-test curves / criteria, CFD numerics, grid convergence and V&V 20.

Published values are cited at each test; where no published number is to hand, two independent
routes (closed form vs. simplified form, continuity between correlation regions, forward vs.
inverse) are compared.
"""

import math

import numpy as np
import pytest

from plephys import api
from plephys.fire import fire_tests as ft
from plephys.fire import plume as pl
from plephys.fire import smoke as sm
from plephys.mech import fire as legacy
from plephys.numerics import cfd, convergence as cv, openfoam as of, signals as sg
from plephys.numerics import validation as vv
from plephys.units import Q_, UnitsError, mag

# ============================================================== plume


def test_d_star_fds_default_and_site_ambient():
    # FDS User Guide example scale: 1 MW -> D* ~ 0.96 m with rho 1.204, cp 1.005, T 293 K
    assert mag(pl.d_star("1 MW"), "m") == pytest.approx(0.959, abs=0.002)
    # site form at the same ambient reproduces the default
    s = pl.d_star_site("1 MW", Q_(20, "degC"), p="101325 Pa")
    assert mag(s["rho"], "kg/m**3") == pytest.approx(1.204, abs=0.001)
    assert s["ratio_to_default_ambient"] == pytest.approx(1.0, abs=0.001)
    # rho T = pM/R: with a consistent density, temperature cancels ...
    hot, cold = pl.d_star_site("5 MW", Q_(45, "degC")), pl.d_star_site("5 MW", Q_(0, "degC"))
    assert mag(hot["D_star"], "m") == pytest.approx(mag(cold["D_star"], "m"), rel=1e-9)
    # ... and only pressure matters: D* ~ p^(-2/5); US Std Atm 1000 m = 89 875 Pa
    hi = pl.d_star_site("5 MW", Q_(20, "degC"), elevation="1000 m")
    assert mag(hi["p"], "Pa") == pytest.approx(89875, abs=5)
    assert hi["ratio_to_default_ambient"] == pytest.approx((101325 / 89875) ** 0.4, rel=2e-3)


def test_mesh_resolution_index_band():
    r = pl.mesh_resolution_index("1000 kW", "0.1 m", band=(4, 16))
    assert r["index"] == pytest.approx(9.59, abs=0.02) and r["meets_band"]
    assert not pl.mesh_resolution_index("1000 kW", "0.5 m", band=(5, 10))["meets_band"]
    # inverse helper
    dx = pl.cell_size_for_resolution(pl.d_star("1000 kW"), 10)
    assert pl.mesh_resolution_index("1000 kW", dx)["index"] == pytest.approx(10, rel=1e-9)
    # legacy import path still works and is the same function
    assert legacy.d_star is pl.d_star


def test_heskestad_simplified_forms():
    # SFPE Handbook: at standard ambient (T 293 K, rho 1.2, cp 1.0 kJ/kgK) the plume equations
    # reduce to dT = 25 Qc^(2/3)(z-z0)^(-5/3) and u = 1.03 Qc^(1/3)(z-z0)^(-1/3) (kW, m).
    amb = dict(rho="1.2 kg/m**3", cp="1.0 kJ/(kg*K)", T="293 K", g="9.81 m/s**2")
    Qc, z, D = 800.0, 8.0, 1.2
    z0 = 0.083 * Qc**0.4 - 1.02 * D
    dT = mag(pl.heskestad_plume_dT(Q_(Qc, "kW"), Q_(z, "m"), Q_(D, "m"), **amb), "K")
    u = mag(pl.heskestad_plume_velocity(Q_(Qc, "kW"), Q_(z, "m"), Q_(D, "m"), **amb), "m/s")
    assert dT == pytest.approx(25 * Qc ** (2 / 3) * (z - z0) ** (-5 / 3), rel=0.01)
    assert u == pytest.approx(1.03 * Qc ** (1 / 3) * (z - z0) ** (-1 / 3), rel=0.01)
    with pytest.raises(ValueError):
        pl.heskestad_plume_dT("800 kW", "-5 m", "1.2 m")


def test_flame_height_two_forms_agree():
    # dimensional 0.235 Q^0.4 - 1.02 D vs nondimensional 3.7 Q*^0.4 - 1.02 (Heskestad); the
    # 3.7 Q*^0.4 corresponds to 0.224 Q^0.4 at 20 degC (vs 0.235): the forms differ by ~5 % in
    # the Q^0.4 term, i.e. up to ~7 % in L for small L/D
    for Q, D in [(500, 0.7), (2000, 1.5), (10000, 3.0)]:
        a = mag(pl.heskestad_flame_height(Q_(Q, "kW"), Q_(D, "m")), "m")
        b = mag(pl.heskestad_flame_height_qstar(Q_(Q, "kW"), Q_(D, "m")), "m")
        assert a == pytest.approx(b, rel=0.08) and a > b
    assert mag(pl.heskestad_flame_height("1000 kW", "1 m"), "m") == pytest.approx(2.704, abs=0.005)


def test_mccaffrey_regions():
    # continuous flame: dT/T_inf = (6.8 / (0.9 sqrt(2 g)))^2 = 2.91 -> ~853 K at 293.15 K
    r = pl.mccaffrey_plume("100 kW", "0.1 m")
    assert r["region"] == "continuous flame"
    assert mag(r["dT"], "K") == pytest.approx(293.15 * (6.8 / (0.9 * math.sqrt(2 * 9.80665))) ** 2, rel=1e-9)
    assert 800 < mag(r["dT"], "K") < 900
    # region boundaries are (nearly) continuous in velocity: McCaffrey's fit, within 2 %
    Q = 400.0
    for x in (0.08, 0.20):
        z = x * Q**0.4
        below = pl.mccaffrey_plume(Q_(Q, "kW"), Q_(z * (1 - 1e-9), "m"))
        above = pl.mccaffrey_plume(Q_(Q, "kW"), Q_(z * (1 + 1e-9), "m"))
        assert below["region"] != above["region"]
        assert mag(below["velocity"], "m/s") == pytest.approx(mag(above["velocity"], "m/s"), rel=0.02)


def test_puffing_frequency_two_forms():
    # Cetegen & Ahmed (1993): f = 1.5 / sqrt(D); 1 m pool -> 1.5 Hz
    r = pl.puffing_frequency("1 m")
    assert mag(r["frequency"], "Hz") == pytest.approx(1.5) and mag(r["period"], "s") == pytest.approx(1 / 1.5)
    # Froude form 0.48 sqrt(g/D) (Xia et al. 2018) is the same law within 0.5 %
    for D in (0.1, 1.0, 4.0, 30.0):
        a = mag(pl.puffing_frequency(Q_(D, "m"))["frequency"], "Hz")
        b = mag(pl.puffing_frequency(Q_(D, "m"), method="froude")["frequency"], "Hz")
        assert a == pytest.approx(b, rel=0.005)
    # generic St-Fr with n = -1/2 reduces to C sqrt(g/D) independent of U0
    s1 = pl.puffing_frequency_strouhal_froude("2 m", "0.1 m/s", 0.48, -0.5)
    s2 = pl.puffing_frequency_strouhal_froude("2 m", "5 m/s", 0.48, -0.5)
    assert mag(s1["frequency"], "Hz") == pytest.approx(mag(s2["frequency"], "Hz"))
    assert mag(pl.equivalent_diameter("1 m**2"), "m") == pytest.approx(1.1284, abs=1e-4)


def test_heat_release():
    # Q = chi mdot dHc: 0.02 kg/s heptane (44.6 MJ/kg) at chi 0.9 -> 802.8 kW
    assert mag(pl.hrr_from_mass_loss_rate("0.02 kg/s", "44.6 MJ/kg", 0.9), "kW") == pytest.approx(802.8)
    t = Q_(np.arange(0, 61, 1.0), "s")
    m = Q_(5.0 - 0.01 * np.arange(0, 61, 1.0), "kg")          # constant 10 g/s
    r = pl.hrr_from_mass_record(t, m, "40 MJ/kg")
    assert np.allclose(r["hrr"].to("kW").magnitude, 400.0)
    assert mag(r["average_hrr"], "kW") == pytest.approx(400.0) and mag(r["energy"], "MJ") == pytest.approx(24.0)
    # Babrauskas: gasoline m''_inf 0.055, k beta 2.1, D = 2 m -> 0.055 (1 - e^-4.2) = 0.05417
    assert mag(pl.babrauskas_burning_rate("0.055 kg/(m**2*s)", "2.1 1/m", "2 m"), "kg/(m**2*s)") == \
        pytest.approx(0.055 * (1 - math.exp(-4.2)))
    # t-squared: by definition alpha t_g^2 = 1055 kW at t_g = 300 s (medium)
    assert mag(pl.t_squared_fire("300 s"), "kW") == pytest.approx(1055, rel=0.001)
    assert mag(pl.t_squared_fire("75 s", "ultrafast"), "kW") == pytest.approx(1055, rel=0.001)


def test_air_density():
    assert mag(pl.air_density(), "kg/m**3") == pytest.approx(1.204, abs=0.001)
    assert mag(pl.air_density("101325 Pa", Q_(0, "degC")), "kg/m**3") == pytest.approx(1.2922, abs=0.0005)


# ============================================================== smoke


def test_alpert_ceiling_jet():
    # Alpert: r/H <= 0.18 -> dT = 16.9 Q^(2/3)/H^(5/3): 1 MW, 5 m -> 115.6 K; U = 0.96 (Q/H)^(1/3)
    r = sm.alpert_ceiling_jet("1000 kW", "5 m", "0 m")
    assert mag(r["dT"], "K") == pytest.approx(16.9 * 1000 ** (2 / 3) / 5 ** (5 / 3)) == pytest.approx(115.6, abs=0.1)
    assert mag(r["velocity"], "m/s") == pytest.approx(5.614, abs=0.002)
    # the two regions meet at r/H = 0.18 (temperature) and 0.15 (velocity) within 1 %
    a = sm.alpert_ceiling_jet("1000 kW", "5 m", Q_(0.18 * 5 * (1 - 1e-9), "m"))["dT"]
    b = sm.alpert_ceiling_jet("1000 kW", "5 m", Q_(0.18 * 5 * (1 + 1e-9), "m"))["dT"]
    assert mag(a, "K") == pytest.approx(mag(b, "K"), rel=0.01)
    a = sm.alpert_ceiling_jet("1000 kW", "5 m", Q_(0.15 * 5 * (1 - 1e-9), "m"))["velocity"]
    b = sm.alpert_ceiling_jet("1000 kW", "5 m", Q_(0.15 * 5 * (1 + 1e-9), "m"))["velocity"]
    assert mag(a, "m/s") == pytest.approx(mag(b, "m/s"), rel=0.02)


def test_nfpa92_filling_forward_inverse_and_plume():
    r = sm.nfpa92_clear_height_steady("5000 kW", "10 m", "1000 m**2", "60 s")
    hand = 1.11 - 0.28 * math.log((60 * 5000 ** (1 / 3) / 10 ** (4 / 3)) / 10)
    assert r["z_over_H"] == pytest.approx(hand) and not r["notes"]
    t = sm.nfpa92_time_to_height_steady("5000 kW", "10 m", "1000 m**2", r["z"])["t"]
    assert mag(t, "s") == pytest.approx(60.0, rel=1e-9)
    assert sm.nfpa92_clear_height_steady("5000 kW", "10 m", "50 m**2", "600 s")["notes"]
    z2 = sm.nfpa92_clear_height_t2("300 s", "12 m", "1500 m**2", "200 s")
    hand2 = 0.91 * (200 / (300 ** 0.4 * 12 ** 0.8 * (1500 / 144) ** 0.6)) ** (-1.45)
    assert z2["z_over_H"] == pytest.approx(min(hand2, 1.0))
    # plume mass flow: the two NFPA 92 branches meet at z_l = 0.166 Qc^(2/5) within ~1.5 %
    Qc = 1000.0
    zl = 0.166 * Qc**0.4
    lo = sm.nfpa92_plume_mass_flow(Q_(Qc, "kW"), Q_(zl * (1 - 1e-9), "m"))["mass_flow"]
    hi = sm.nfpa92_plume_mass_flow(Q_(Qc, "kW"), Q_(zl * (1 + 1e-9), "m"))["mass_flow"]
    assert mag(lo, "kg/s") == pytest.approx(mag(hi, "kg/s"), rel=0.015)
    p = sm.nfpa92_plume_mass_flow("1400 kW", "10 m")
    m = 0.071 * 1400 ** (1 / 3) * 10 ** (5 / 3) + 0.0018 * 1400
    assert mag(p["mass_flow"], "kg/s") == pytest.approx(m)
    assert mag(p["T_plume"], "degC") == pytest.approx(20 + 1400 / m)
    v = sm.nfpa92_plugholing_limit("2 m", Q_(60, "degC"), Q_(20, "degC"))
    assert mag(v, "m**3/s") == pytest.approx(4.16 * 2 ** 2.5 * math.sqrt(40 / 293.15))
    assert mag(sm.nfpa92_min_inlet_separation("16 m**3/s"), "m") == pytest.approx(3.6)


# ============================================================== fire tests


def test_e119_curve_table_and_area():
    # E119 Sec. 5 control points
    for tmin, F in [(5, 1000), (10, 1300), (30, 1550), (60, 1700), (120, 1850), (240, 2000), (480, 2300)]:
        assert mag(ft.astm_e119(Q_(tmin, "min")), "degF") == pytest.approx(F, abs=1e-6)
    assert mag(ft.astm_e119("600 min"), "degF") == pytest.approx(2300)
    assert mag(ft.astm_e119("2.5 min"), "degF") == pytest.approx(534.0)  # linear interpolation
    # E119 Table X1.1 'area above 68 degF' (reproduced in the SFPE Reference Manual for the PE
    # exam, Ch. 2): 2330 at 5 min, 7740 at 10 min, 82 330 at 1 h, 369 890 at 3 h 40 min
    for tmin, A in [(5, 2330), (10, 7740), (60, 82330), (220, 369890)]:
        assert mag(ft.e119_area_above_68F(Q_(tmin, "min")), "delta_degF*min") == pytest.approx(A, abs=10)
    # independent closed form (Lie 1992) within 7 K from 30 min to 2 h
    for tmin in (30, 60, 90, 120):
        assert mag(ft.astm_e119(Q_(tmin, "min"), "lie"), "degC") == pytest.approx(
            mag(ft.astm_e119(Q_(tmin, "min")), "degC"), abs=7)
    assert ft.ul263("1 h") == ft.astm_e119("1 h")


def test_furnace_severity_check():
    t = Q_(np.arange(0, 61, 1.0), "min")
    T = Q_([mag(ft.astm_e119(Q_(x, "min")), "degF") for x in range(61)], "degF")
    r = ft.e119_furnace_severity(t, T)
    assert abs(r["deviation_pct"]) < 0.1 and r["within_tolerance"] and r["tolerance_pct"] == 10.0
    r2 = ft.e119_furnace_severity(t, Q_(T.magnitude * 0.85, "degF"))
    assert not r2["within_tolerance"]


def test_other_standard_curves():
    assert mag(ft.iso834("60 min"), "degC") == pytest.approx(945.3, abs=0.2)  # EN 1363-1 table
    assert mag(ft.iso834("30 min"), "degC") == pytest.approx(841.8, abs=0.2)
    assert mag(ft.en1991_hydrocarbon("60 min"), "degC") == pytest.approx(1100, abs=0.1)
    assert mag(ft.en1991_external("60 min"), "degC") == pytest.approx(680, abs=0.1)


def test_threshold_crossing_interpolates_not_first_sample():
    t = Q_(np.arange(0, 121, 5.0), "min")
    y = Q_(20 + 1.1 * np.arange(0, 121, 5.0), "degC")           # 1.1 K/min
    r = ft.threshold_crossing_time(t, y, Q_(100, "degC"))
    assert mag(r["t_cross"], "min") == pytest.approx(80 / 1.1)  # 72.73, not the 75 min sample
    assert mag(r["sample_time"], "min") == pytest.approx(75)
    assert not ft.threshold_crossing_time(t, y, Q_(500, "degC"))["crossed"]
    # plain floats work too; downward crossing
    r = ft.threshold_crossing_time(t, list(np.linspace(10, 0, t.size)), 2.5, direction="down")
    assert mag(r["t_cross"], "min") == pytest.approx(90)


def test_e119_unexposed_criteria_from_nine_tcs():
    tmin = np.arange(0, 181, 2.0)
    base = 21.0
    slopes = np.array([0.9, 0.95, 1.0, 1.0, 1.05, 1.1, 1.0, 0.95, 1.6])  # TC 9 runs hot
    P = base + np.outer(tmin, slopes)
    r = ft.e119_unexposed_criteria(Q_(tmin, "min"), T_points=Q_(P, "degC"))
    avg_rise = 250 * 5 / 9                                      # 138.9 K
    single = 1.3 * avg_rise                                     # 325 degF = 180.6 K
    assert mag(r["avg_limit_rise"], "K") == pytest.approx(avg_rise)
    assert mag(r["single_limit_rise"], "K") == pytest.approx(325 * 5 / 9)
    t_avg = avg_rise / slopes.mean()
    t_single = single / 1.6
    assert mag(r["t_average"], "min") == pytest.approx(t_avg)
    assert mag(r["t_single_point"], "min") == pytest.approx(t_single)
    assert r["governing"] == "single_point" and r["governing_tc_index"] == 8
    assert mag(r["criteria_separation"], "min") == pytest.approx(t_avg - t_single)
    assert mag(r["max_minus_mean_at_governing"], "K") == pytest.approx(t_single * (1.6 - slopes.mean()))
    # same result from average / max traces
    r2 = ft.e119_unexposed_criteria(Q_(tmin, "min"), T_avg=Q_(P.mean(1), "degC"),
                                    T_max=Q_(P.max(1), "degC"))
    assert mag(r2["t_governing"], "min") == pytest.approx(t_single)
    # limits are inputs; '250 degF' given as an absolute temperature is read as a rise
    r3 = ft.e119_unexposed_criteria(Q_(tmin, "min"), T_avg=Q_(P.mean(1), "degC"),
                                    avg_rise="250 degF", single_rise=Q_(400, "delta_degF"))
    assert mag(r3["t_average"], "min") == pytest.approx(t_avg)
    assert mag(r3["single_limit_rise"], "K") == pytest.approx(400 * 5 / 9)


def test_e119_steel_criteria_and_rating():
    tmin = np.arange(0, 241, 1.0)
    Tavg = Q_(20 + 4.0 * tmin, "degC")
    r = ft.e119_steel_criteria(Q_(tmin, "min"), T_avg=Tavg, T_max=Q_(20 + 4.6 * tmin, "degC"))
    assert mag(r["avg_limit"], "degF") == pytest.approx(1000)
    t_avg = (mag(Q_(1000, "degF"), "degC") - 20) / 4.0
    t_pt = (mag(Q_(1200, "degF"), "degC") - 20) / 4.6
    assert mag(r["t_average"], "min") == pytest.approx(t_avg)
    assert mag(r["t_single_point"], "min") == pytest.approx(t_pt)
    assert r["governing"] == ("average" if t_avg < t_pt else "single_point")
    rb = ft.e119_steel_criteria(Q_(tmin, "min"), T_avg=Tavg, member="unrestrained_beam")
    assert mag(rb["avg_limit"], "degF") == pytest.approx(1100)
    rr = ft.fire_resistance_rating("118 min")
    assert mag(rr["rating"], "min") == 90 and mag(rr["next_rating"], "min") == 120
    assert mag(ft.fire_resistance_rating("2 h")["rating"], "min") == 120


# ============================================================== CFD numerics


def test_courant_vn_and_time_steps():
    assert cfd.courant_number("10 m/s", "0.01 s", "0.2 m") == pytest.approx(0.5)
    assert cfd.courant_number(["1 m/s", "2 m/s", "3 m/s"], "0.01 s", ["0.1 m", "0.1 m", "0.2 m"]) == \
        pytest.approx(0.01 * (10 + 20 + 15))
    dt = cfd.max_time_step_cfl("12 m/s", "0.125 m", co_max=0.9)
    assert mag(dt, "s") == pytest.approx(0.9 * 0.125 / 12)
    assert cfd.courant_number("12 m/s", dt, "0.125 m") == pytest.approx(0.9)
    assert mag(cfd.courant_time_step("0.125 m", "12 m/s", 0.9), "s") == pytest.approx(mag(dt, "s"))
    vn = cfd.von_neumann_number("1e-5 m**2/s", "0.1 s", "0.01 m", ndim=3)
    assert vn == pytest.approx(1e-5 * 0.1 * 3 / 1e-4)
    dtd = cfd.max_time_step_diffusion("1e-5 m**2/s", "0.01 m", ndim=3)
    assert cfd.von_neumann_number("1e-5 m**2/s", dtd, "0.01 m", ndim=3) == pytest.approx(0.5)
    with pytest.raises(UnitsError, match="^dt"):
        cfd.courant_number("1 m/s", 0.1, "1 m")


def test_sampling_plan_and_wall_clock():
    s = cfd.sampling_plan("1.25 Hz", samples_per_period=16, n_cycles=20, t_startup="10 s")
    assert mag(s["max_write_interval"], "s") == pytest.approx(0.05)
    assert mag(s["min_end_time"], "s") == pytest.approx(26.0)
    assert mag(s["frequency_resolution"], "Hz") == pytest.approx(0.0625)
    w = cfd.wall_clock_projection("40 s", "0.002 s", wall_per_step="1.2 s", n_cases=3)
    assert w["steps"] == pytest.approx(20000) and w["wall_clock_hm"] == "6 h 40 min"
    assert w["total_hm"] == "20 h 00 min"
    w2 = cfd.wall_clock_projection("40 s", "0.002 s", cell_steps_per_core_second=1e4,
                                   cells=1e6, cores=100)
    assert mag(w2["wall_clock"], "s") == pytest.approx(20000 * 1e6 / 1e6)
    assert cfd.duration_hm(Q_(6 * 3600 + 41 * 60, "s")) == "6 h 41 min"


def test_dominant_frequency_fft_and_acf_agree():
    rng = np.random.default_rng(1)
    t = np.arange(0, 30, 0.02)
    y = 3 + 0.05 * t + np.sin(2 * np.pi * 0.87 * t) + 0.4 * rng.normal(size=t.size)
    r = sg.dominant_frequency(y, dt="0.02 s")
    assert mag(r["frequency_fft"], "Hz") == pytest.approx(0.87, rel=0.01)
    assert mag(r["period_acf"], "s") == pytest.approx(1 / 0.87, rel=0.02)
    assert r["fft_acf_agreement_pct"] < 2 and r["acf_peak"] > 0.5
    # non-uniform time stamps -> resampled
    keep = np.sort(rng.choice(t.size, size=t.size // 2, replace=False))
    r2 = sg.dominant_frequency(y[keep], t=Q_(t[keep], "s"))
    assert r2["resampled"] and mag(r2["frequency"], "Hz") == pytest.approx(0.87, rel=0.02)
    # per-sample basis (iterations)
    n = np.arange(2000)
    r3 = sg.dominant_frequency(np.cos(2 * np.pi * n / 115.0))
    assert r3["basis"] == "sample" and r3["period"] == pytest.approx(115, rel=0.01)


def _residuals(n=2000, period=115.0, tol_reach=False):
    it = np.arange(1, n + 1, dtype=float)
    decay = -0.0075 * it                                    # 1 decade per ~133 iterations
    floor = -3.3 + 0.12 * np.sin(2 * np.pi * it / period)
    lr = np.maximum(decay, floor) if not tol_reach else decay
    return it, 10 ** lr


def test_residual_history_limit_cycle_vs_converging():
    it, r = _residuals()
    a = sg.residual_history_analysis(r, iterations=it, tolerance=1e-5, window=800)
    assert a["status"] == "limit-cycle oscillation (plateau)"
    assert a["oscillation_period_iterations"] == pytest.approx(115, rel=0.03)
    assert a["orders_above_tolerance"] > 1.5
    assert 350 <= a["plateau_start_iteration"] <= 500    # decay hits the floor near it = 440
    it2, r2 = _residuals(n=600, tol_reach=True)
    assert sg.residual_history_analysis(r2, iterations=it2, tolerance=1e-6)["status"] == "converging"
    assert sg.residual_history_analysis(r2, iterations=it2, tolerance=1e-3)["status"] == "converged"
    flat = 1e-3 * (1 + 0.01 * np.random.default_rng(2).normal(size=400))
    assert sg.residual_history_analysis(flat, tolerance=1e-5)["status"] == "stalled (plateau)"


def test_steady_vs_unsteady():
    # 1 m pool: Cetegen-Ahmed 1.5 Hz; residual period 0.69 s -> 1.449 Hz, 3.4 % apart
    r = sg.steady_vs_unsteady(period_observed="0.69 s", D="1 m")
    assert r["difference_pct"] == pytest.approx(100 * abs(1 / 0.69 - 1.5) / 1.5)
    assert r["physical_match"] and "does not exist" in r["verdict"]
    r2 = sg.steady_vs_unsteady(f_observed="0.2 Hz", f_physical="1.5 Hz")
    assert not r2["physical_match"]
    c = sg.iterations_to_time(1150, "0.001 s")
    assert mag(c["period"], "s") == pytest.approx(1.15)


LOG = """Build  : v2312
Exec   : pimpleFoam -parallel
nProcs : 8

Starting time loop

Courant Number mean: 0.12 max: 0.81
deltaT = 0.002
Time = 0.002

PIMPLE: iteration 1
DILUPBiCGStab:  Solving for Ux, Initial residual = 1, Final residual = 1e-06, No Iterations 4
GAMG:  Solving for p, Initial residual = 1, Final residual = 0.001, No Iterations 12
GAMG:  Solving for p, Initial residual = 0.05, Final residual = 1e-07, No Iterations 20
time step continuity errors : sum local = 1.5e-08, global = 2e-10, cumulative = 2e-10
PIMPLE: iteration 2
DILUPBiCGStab:  Solving for Ux, Initial residual = 0.01, Final residual = 1e-08, No Iterations 3
ExecutionTime = 1.25 s  ClockTime = 2 s

Probes output at time = 0.002
    probe 0 : U = (0.1 0.2 3.5)   T = 900.5
Courant Number mean: 0.13 max: 0.92
deltaT = 0.0019
Time = 0.0039

DILUPBiCGStab:  Solving for Ux, Initial residual = 0.4, Final residual = 1e-06, No Iterations 4
GAMG:  Solving for p, Initial residual = 0.3, Final residual = 0.001, No Iterations 12
time step continuity errors : sum local = 1.1e-08, global = -1e-10, cumulative = 1e-10
ExecutionTime = 2.5 s  ClockTime = 3 s
Probes output at time = 0.0039
    probe 0 : U = (0.2 0.1 3.9)   T = 950.0

End
    Wall clock      : 1h 02m 05s
"""


def test_openfoam_log_parser():
    p = of.parse_openfoam_log(LOG)
    assert p["application"] == "pimpleFoam -parallel" and p["times"] == [0.002, 0.0039]
    ux = p["fields"]["Ux"]
    assert ux["initial"] == [1.0, 0.4] and len(ux["all_initial"]) == 3   # first per step kept
    assert p["fields"]["p"]["iterations"] == [12, 12] and p["fields"]["p"]["solver"] == "GAMG"
    assert p["courant"]["max"] == [0.81, 0.92] and p["summary"]["courant_max"] == 0.92
    assert p["summary"]["courant_mean_avg"] == pytest.approx(0.125)
    assert p["deltaT"]["value"] == [0.002, 0.0019]
    assert p["continuity"]["cumulative"] == [2e-10, 1e-10]
    assert mag(p["summary"]["clock_time"], "s") == 3
    assert p["probes"][0]["U"] == [[0.1, 0.2, 3.5], [0.2, 0.1, 3.9]] and p["probes"][0]["T"] == [900.5, 950.0]
    assert mag(p["summary"]["wall_clock_footer"], "s") == 3725


def test_openfoam_residual_report(tmp_path):
    it, r = _residuals()
    lines = ["Exec   : fireFoam"]
    for i, v in zip(it, r):
        lines += [f"Time = {int(i)}", f"smoothSolver:  Solving for Ux, Initial residual = {v:.6e}, "
                  f"Final residual = {v / 100:.3e}, No Iterations 2"]
    f = tmp_path / "log.fireFoam"
    f.write_text("\n".join(lines))
    rep = of.openfoam_residual_report(str(f), tolerance={"Ux": 1e-5}, window=800, pseudo_dt="0.01 s")
    ux = rep["fields"]["Ux"]
    assert ux["status"] == "limit-cycle oscillation (plateau)"
    assert mag(ux["oscillation_period"], "s") == pytest.approx(1.15, rel=0.03)


# ============================================================== grid convergence


@pytest.mark.parametrize("N,phi,p,ext,ea,eext,gci,cls", [
    # Celik et al. (2008) J. Fluids Eng. 130 078001, Table 1 (2-D grids, h ~ N^-1/2)
    ((18000, 8000, 4500), (6.063, 5.972, 5.863), 1.53, 6.1685, 0.015, 0.017, 0.022, "monotonic"),
    ((18000, 4500, 980), (10.7880, 10.7250, 10.6050), 0.75, 10.8801, 0.006, 0.009, 0.011, "monotonic"),
    ((18000, 4500, 980), (6.0042, 5.9624, 6.0909), 1.51, 6.0269, 0.007, 0.004, 0.005, "oscillatory"),
])
def test_celik_2008_table1(N, phi, p, ext, ea, eext, gci, cls):
    r = cv.gci_from_cell_counts(N, phi, dim=2)
    assert r["p"] == pytest.approx(p, abs=0.01)
    assert r["phi_ext"] == pytest.approx(ext, abs=0.001)
    assert r["ea21"] == pytest.approx(ea, abs=0.0006)
    assert r["eext21"] == pytest.approx(eext, abs=0.0006)
    assert r["gci_fine"] == pytest.approx(gci, abs=0.0006)
    assert r["converged"] == cls


def test_convergence_ratio_and_quantities():
    assert cv.convergence_ratio((6.063, 5.972, 5.863))["class"] == "monotonic convergence"
    assert cv.convergence_ratio((6.0042, 5.9624, 6.0909))["class"] == "oscillatory convergence"
    assert cv.convergence_ratio((1.0, 1.2, 1.3))["class"] == "monotonic divergence"
    assert cv.convergence_ratio((1.0, 1.3, 1.0))["class"] == "oscillatory divergence"
    # quantities in, quantities out; oscillatory -> Stern bound = half range
    r = cv.gci_three_grid(Q_([0.5, 0.7, 1.0], "m"), [Q_(1461, "K"), Q_(1487, "K"), Q_(1420, "K")])
    assert r["converged"] == "oscillatory" and r["convergence_class"] == "oscillatory convergence"
    assert mag(r["oscillation_bound"], "K") == pytest.approx(33.5)
    assert r["phi_ext"].units == Q_(1, "K").units and r["notes"]


def test_richardson_order_two_grid():
    h = (0.5, 1.0, 2.0)
    phi = [2 + 0.3 * x**2 for x in h]
    assert cv.observed_order(phi, 2.0) == pytest.approx(2.0)
    assert cv.richardson_extrapolation(phi[0], phi[1], 2.0, 2.0) == pytest.approx(2.0)
    g = cv.gci_two_grid(phi[0], phi[1], 2.0, 2.0)
    assert g["gci_fine"] == pytest.approx(3.0 * abs(phi[0] - phi[1]) / phi[0] / 3.0)
    assert math.isnan(cv.observed_order((1.0, 1.3, 1.0), 2.0))
    assert mag(cv.representative_cell_size(1e6, "1000 m**3"), "m") == pytest.approx(0.1)
    r = cv.gci_three_grid(h, phi, p_formal=2)
    assert r["p_over_p_formal"] == pytest.approx(1.0)


def test_gci_profile_average_order():
    h = (1.0, 2.0, 4.0)
    x = np.linspace(0, 1, 11)
    prof = [np.sin(x) + 1 + 0.01 * hh**2 for hh in h]
    r = cv.gci_profile(h, prof)
    assert r["p_ave"] == pytest.approx(2.0) and r["pct_oscillatory"] == 0
    assert r["gci_fine_abs"][0] == pytest.approx(1.25 * 0.03 / 3)


# ============================================================== V&V 20


def test_vv20_comparison():
    # E = S - D; u_val = sqrt(2^2 + 1^2 + 3^2) = 3.742 min; k = 2 -> U = 7.483 min
    r = vv.vv20_validation(Q_(110, "min"), Q_(118, "min"), u_num="2 min", u_input="1 min",
                           u_D="3 min", acceptance_rel=0.10)
    assert mag(r["E"], "min") == pytest.approx(-8) and r["E_pct_of_D"] == pytest.approx(-800 / 118)
    assert mag(r["u_val"], "min") == pytest.approx(math.sqrt(14))
    lo, hi = r["delta_model_interval"]
    assert mag(lo, "min") == pytest.approx(-8 - 2 * math.sqrt(14))
    assert mag(hi, "min") == pytest.approx(-8 + 2 * math.sqrt(14))
    assert r["error_exceeds_uncertainty"] and "under-predicts" in r["statement"]
    assert r["meets_acceptance"]
    s_lo, s_hi = r["S_range_meeting_acceptance"]
    assert mag(s_hi, "min") == pytest.approx(118 * 1.1) and mag(s_lo, "min") == pytest.approx(118 * 0.9)
    r2 = vv.vv20_validation(100.0, 102.0, u_num=1.0, u_D=1.5)
    assert not r2["error_exceeds_uncertainty"] and "includes zero" in r2["statement"]
    r3 = vv.vv20_validation(Q_(130, "min"), Q_(118, "min"), u_D="1 min", acceptance="5 min")
    assert not r3["meets_acceptance"] and mag(r3["margin_to_acceptance"], "min") == pytest.approx(-7)
    assert mag(vv.u_num_from_gci(0.023, Q_(100, "min")), "min") == pytest.approx(2.3 / 1.15)
    assert mag(vv.combine_uncertainties(Q_(3, "K"), Q_(4, "K")), "K") == pytest.approx(5)


# ============================================================== strictness / API


def _dummy(fn, target):
    import inspect
    sig = inspect.signature(fn.__wrapped__)
    kw = {}
    for p in sig.parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.name == target:
            kw[p.name] = 7.0
        elif p.default is p.empty:
            kw[p.name] = None
    return fn(**kw)


def test_dimensional_parameters_refuse_bare_numbers():
    n = 0
    for mod in (pl, sm, ft, cfd, sg):
        for name, fn in vars(mod).items():
            spec = getattr(fn, "__strict_units__", None)
            if name.startswith("_") or not spec or fn.__module__ != mod.__name__:
                continue
            for pname in spec:
                with pytest.raises(UnitsError, match=f"^{pname}"):
                    _dummy(fn, pname)
                n += 1
    assert n > 80


def test_api_exposes_new_tools():
    reg = api.registry()
    for name in ("fire.plume.d_star", "fire.plume.puffing_frequency", "fire.fire_tests.astm_e119",
                 "fire.fire_tests.e119_unexposed_criteria", "fire.smoke.alpert_ceiling_jet",
                 "numerics.openfoam.parse_openfoam_log", "numerics.signals.dominant_frequency",
                 "numerics.convergence.gci_three_grid", "numerics.validation.vv20_validation",
                 "numerics.cfd.courant_number"):
        assert name in reg, name
    assert not any(k.startswith("mech.fire.") for k in reg)   # re-exports not double-listed
    r = api.call("fire.plume.mesh_resolution_index", {"Q": "1 MW", "dx": "0.1 m", "band": [4, 16]})
    assert r["ok"] and r["result"]["meets_band"]
    r = api.call("fire.fire_tests.e119_unexposed_criteria",
                 {"t": {"value": [0, 10, 20], "unit": "min"},
                  "T_avg": {"value": [20, 120, 220], "unit": "degC"}})
    assert r["ok"] and r["result"]["t_average"]["value"] == pytest.approx(13.89, abs=0.01)
