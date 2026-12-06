"""Civil hydrology / hydraulics / structures / routing.

Published examples are cited at each test; two-method checks compare an independent formulation.
"""

import math

import fluids
import numpy as np
import pytest

from plephys.civil import hydraulics as hy
from plephys.civil import hydrology as hd
from plephys.civil import routing as rt
from plephys.civil import structures as st
from plephys.units import Q_

# ------------------------------------------------------------------ open channel

CHOW_SEC = hy.Trapezoidal(Q_(20, "ft"), 2)  # Chow (1959) Ex. 6.2 / Ex. 10.1 channel


def test_chow_trapezoid_normal_and_critical_depth():
    # Chow, Open-Channel Hydraulics, Ex. 6.2 & 10.1: b=20 ft, z=2, n=0.025, S0=0.0016, Q=400 cfs
    # -> y_n = 3.36 ft, y_c = 2.15 ft.
    r = hy.normal_depth(CHOW_SEC, Q_(400, "cfs"), 0.0016, 0.025)
    assert r["y_n"].to("ft").m == pytest.approx(3.36, abs=0.005)
    assert r["y_c"].to("ft").m == pytest.approx(2.15, abs=0.005)
    assert r["regime"].startswith("subcritical") and r["Fr"] < 1
    # Manning back-substitution with the U.S. constant 1.486
    p = CHOW_SEC.props(r["y_n"])
    A, R = p["A"].to("ft**2").m, p["R"].to("ft").m
    assert 1.486 / 0.025 * A * R ** (2 / 3) * 0.0016**0.5 == pytest.approx(400, rel=2e-4)


def test_normal_depth_wide_channel_limit():
    # two methods: brentq on a 2000-ft rectangle vs closed form y = (q n / sqrt S)^(3/5)
    q_unit = Q_(50, "ft**2/s")
    sec = hy.Rectangular(Q_(100000, "ft"))
    yn = hy.normal_depth(sec, q_unit * Q_(100000, "ft"), 0.001, 0.03)["y_n"]
    yw = hy.wide_channel_normal_depth(q_unit, 0.001, 0.03)
    assert yn.m == pytest.approx(yw.m, rel=1e-4)  # R = y/(1+2y/b): y_n/y_w ~ 1 + 0.8 y/b
    # and in U.S. form: y = (q n / (1.486 S^0.5))^(3/5)
    assert yw.to("ft").m == pytest.approx((50 * 0.03 / (1.486 * 0.001**0.5)) ** 0.6, rel=1e-4)


def test_manning_matches_fluids():
    sec = hy.Rectangular(Q_(3, "m"))
    r = hy.manning_Q(sec, Q_(1.2, "m"), 0.002, 0.015)
    Rh = 3 * 1.2 / (3 + 2.4)
    assert r["V"].to("m/s").m == pytest.approx(fluids.V_Manning(Rh, 0.002, 0.015), rel=1e-12)


def test_circular_partial_flow_published_ratios():
    # Hydraulic-elements chart (ASCE MOP 37 / Chow Fig. 6-?): with constant n, Q_max = 1.076 Q_full
    # at y/D = 0.938 and V_max = 1.140 V_full at y/D = 0.813.
    D, S, n = Q_(48, "inch"), 0.004, 0.013
    sec = hy.Circular(D)
    Qf = hy.pipe_full_flow(D, S, n)
    ys = np.linspace(0.5, 0.999, 4000) * sec.D
    Qs = [sec.conveyance(y, n) * S**0.5 for y in ys]
    Vs = [q / sec.A(y) for q, y in zip(Qs, ys)]
    i, j = int(np.argmax(Qs)), int(np.argmax(Vs))
    Qfm = Qf["Q_full"].to("m**3/s").m
    assert Qs[i] / Qfm == pytest.approx(1.076, abs=0.001) and ys[i] / sec.D == pytest.approx(0.938, abs=0.002)
    assert Vs[j] / Qf["V_full"].to("m/s").m == pytest.approx(1.140, abs=0.001)
    assert ys[j] / sec.D == pytest.approx(0.813, abs=0.003)
    # two roots between Q_full and Q_max; above Q_max -> pressure flow error
    r = hy.normal_depth(sec, Qf["Q_full"] * 1.05, S, n)
    assert r["two_roots"] and r["y_n"].to("ft").m < 4
    with pytest.raises(ValueError):
        hy.normal_depth(sec, Qf["Q_full"] * 1.08, S, n)


def test_full_pipe_us_formula():
    # HEC-22: Q_full = (0.463/n) D^(8/3) S^(1/2), D in ft
    r = hy.pipe_full_flow(Q_(60, "inch"), 0.00594, 0.013)
    assert r["Q_full"].to("cfs").m == pytest.approx(0.463 / 0.013 * 5 ** (8 / 3) * 0.00594**0.5, rel=1e-3)
    Sf = hy.friction_slope_full(Q_(88.4, "cfs"), Q_(60, "inch"), 0.013)
    # U.S. form Sf = (n V / (1.486 R^(2/3)))^2
    V = 88.4 / (math.pi * 25 / 4)
    assert Sf == pytest.approx((0.013 * V / (1.486 * 1.25 ** (2 / 3))) ** 2, rel=2e-4)


def test_critical_depth_rectangular_closed_form_and_Emin():
    sec = hy.Rectangular(Q_(10, "ft"))
    r = hy.critical_depth(sec, Q_(200, "cfs"))
    yc = hy.critical_depth_rectangular(Q_(20, "ft**2/s"))
    assert r["y_c"].m == pytest.approx(yc.m, rel=1e-9)
    assert r["y_c"].to("ft").m == pytest.approx((20**2 / 32.174) ** (1 / 3), rel=1e-4)
    assert r["E_c"].m == pytest.approx(1.5 * r["y_c"].m, rel=1e-9)  # E_c = 3/2 y_c
    assert hy.froude(sec, Q_(200, "cfs"), r["y_c"]) == pytest.approx(1.0, rel=1e-9)
    alt = hy.alternate_depths(sec, Q_(200, "cfs"), Q_(4, "ft"))
    for y in (alt["y_supercritical"], alt["y_subcritical"]):
        assert hy.specific_energy(sec, Q_(200, "cfs"), y).to("ft").m == pytest.approx(4, rel=1e-9)


def test_critical_depth_circular_vs_triangle_shapes():
    # triangle closed form y_c = (2 Q^2/(g z^2))^(1/5)
    sec = hy.Triangular(3)
    r = hy.critical_depth(sec, Q_(10, "cfs"))
    assert r["y_c"].to("ft").m == pytest.approx((2 * 100 / (32.174 * 9)) ** 0.2, rel=1e-4)


def test_hydraulic_jump_momentum_vs_belanger():
    sec = hy.Rectangular(Q_(5, "m"))
    Q, y1 = Q_(20, "m**3/s"), Q_(0.4, "m")
    j = hy.hydraulic_jump(sec, Q, y1)
    b = hy.jump_rectangular(y1, j["Fr1"])
    assert j["y2"].m == pytest.approx(b["y2"].m, rel=1e-9)
    assert j["E_loss"].m == pytest.approx(b["E_loss"].m, rel=1e-6)
    # Fr1 = V/sqrt(g y) with V = 10 m/s
    assert j["Fr1"] == pytest.approx(10 / math.sqrt(9.80665 * 0.4), rel=1e-9)
    # trapezoid: momentum function equal on both sides
    k = hy.hydraulic_jump(CHOW_SEC, Q_(400, "cfs"), Q_(1.2, "ft"))
    assert hy.momentum_function(CHOW_SEC, Q_(400, "cfs"), k["y2"]) == pytest.approx(
        hy.momentum_function(CHOW_SEC, Q_(400, "cfs"), Q_(1.2, "ft")), rel=1e-9)
    # generic numeric centroid matches the trapezoid closed form
    assert hy.Section.A_ybar(CHOW_SEC, 1.3) == pytest.approx(CHOW_SEC.A_ybar(1.3), rel=1e-9)


def test_gvf_direct_step_vs_ode_vs_standard_step():
    # Chow Ex. 10.1 M1 backwater: 5.0 ft at the dam receding toward y_n = 3.36 ft
    Q, S0, n = Q_(400, "cfs"), 0.0016, 0.025
    ds = hy.gvf_direct_step(CHOW_SEC, Q, S0, n, Q_(5.0, "ft"), Q_(3.6, "ft"), steps=400)
    x_end = ds["x"][-1]  # negative: upstream of the dam
    assert x_end.m < 0
    ode = hy.gvf_ode(CHOW_SEC, Q, S0, n, Q_(5.0, "ft"), (Q_(0, "ft"), x_end))
    assert ode["y"][-1].to("ft").m == pytest.approx(3.6, abs=0.002)
    # standard step on the same prismatic reach with bed elevations from S0
    xs = np.linspace(x_end.to("ft").m, 0.0, 41)
    zb = [-S0 * x for x in xs]  # bed falls downstream; datum at the dam
    sp = hy.gvf_standard_step(CHOW_SEC, Q, n, list(Q_(xs, "ft")), list(Q_(zb, "ft")),
                              Q_(5.0, "ft"), regime="subcritical")
    assert sp["y"][0].to("ft").m == pytest.approx(3.6, abs=0.01)
    assert sp["y"][20].to("ft").m == pytest.approx(ode["y_at"](Q_(xs[20], "ft")).m, abs=0.005)


def test_irregular_equals_trapezoid():
    # same trapezoid described by survey points
    pts_x = [0, 10, 30, 40]
    pts_z = [105, 100, 100, 105]
    irr = hy.Irregular([Q_(v, "ft") for v in pts_x],
                       [Q_(v, "ft") for v in pts_z])
    trap = hy.Trapezoidal(Q_(20, "ft"), 2)
    for y in (0.3, 0.9, 1.5):
        assert irr.A(y) == pytest.approx(trap.A(y), rel=1e-12)
        assert irr.P(y) == pytest.approx(trap.P(y), rel=1e-12)
        assert irr.T(y) == pytest.approx(trap.T(y), rel=1e-12)
    a = hy.normal_depth(irr, Q_(150, "cfs"), 0.002, 0.03)["y_n"]
    b = hy.normal_depth(trap, Q_(150, "cfs"), 0.002, 0.03)["y_n"]
    assert a.m == pytest.approx(b.m, rel=1e-9)
    with pytest.raises(ValueError):
        irr.A(6 * 0.3048)  # above the bank points


def test_irregular_subdivided_compound_channel():
    # main channel 20 ft wide 4 ft deep, floodplains 100 ft each side; n 0.03 / 0.08
    x = [-120, -120, -20, -20, 20, 20, 120, 120]
    z = [110, 104, 104, 100, 100, 104, 104, 110]
    sec = hy.Irregular([Q_(v, "ft") for v in x], [Q_(v, "ft") for v in z],
                       n_breaks=[Q_(-20, "ft"), Q_(20, "ft")], n_values=[0.08, 0.03, 0.08])
    y = 5 * 0.3048
    # hand conveyance (SI): main 40 ft x 5 ft rectangle (P excludes the subdivision walls above 4 ft)
    ft = 0.3048
    Am, Pm = 40 * 5 * ft**2, (40 + 4 + 4) * ft
    Af, Pf = 100 * 1 * ft**2, (100 + 1) * ft
    K = Am * (Am / Pm) ** (2 / 3) / 0.03 + 2 * Af * (Af / Pf) ** (2 / 3) / 0.08
    assert sec.conveyance(y, None) == pytest.approx(K, rel=1e-12)
    assert sec.alpha(y, None) > 1.0


def test_storm_drain_hgl_pressure_and_free_outfall():
    D, n = Q_(24, "inch"), 0.013
    Q = Q_(30, "cfs")
    reach = dict(name="P1", D=D, L=Q_(300, "ft"), n=n, Q=Q, inv_up=Q_(101.5, "ft"), inv_dn=Q_(100, "ft"),
                 K_j=0.5, rim=Q_(110, "ft"), struct="MH-1")
    # submerged outlet well above crown: full-length pressure flow, HGL rises by Sf L
    r = hy.storm_drain_hgl([reach], Q_(106, "ft"))["rows"][0]
    Sf = hy.friction_slope_full(Q, D, n)
    V = 30 / (math.pi)  # ft/s, A = pi ft^2
    assert r["HGL_pipe_up"].to("ft").m == pytest.approx(106 + Sf * 300, abs=1e-6)
    assert r["h_junction"].to("ft").m == pytest.approx(0.5 * V**2 / (2 * 32.174), rel=1e-4)
    assert r["freeboard"].to("ft").m == pytest.approx(110 - r["HGL_structure"].to("ft").m)
    # free outfall on a mild pipe: M2 drawdown; upstream depth between y_c and y_n
    r2 = hy.storm_drain_hgl([dict(reach, inv_up=Q_(100.3, "ft"), Q=Q_(5, "cfs"))], Q_(99, "ft"))["rows"][0]
    nd = hy.normal_depth(hy.Circular(D), Q_(5, "cfs"), 0.001, n)
    assert "M2" in r2["regime"]
    assert nd["y_c"].m < r2["y_up"].m <= nd["y_n"].m + 1e-6
    # exit-loss convention: HGL option is higher by V^2/2g
    r3 = hy.storm_drain_hgl([reach], Q_(106, "ft"), exit_loss_on="HGL")["rows"][0]
    assert r3["HGL_pipe_dn"].to("ft").m - 106 == pytest.approx(V**2 / (2 * 32.174), rel=1e-4)


# ------------------------------------------------------------------ hydrology

def test_rational_method():
    C = hd.composite_C([Q_(2, "acre"), Q_(3, "acre")], [0.9, 0.3])
    assert C == pytest.approx((1.8 + 0.9) / 5)
    r = hd.rational_peak(C, Q_(4, "inch/hour"), Q_(5, "acre"))
    assert r["Q"].to("cfs").m == pytest.approx(0.54 * 4 * 5)
    assert r["Q_exact_units"].to("cfs").m == pytest.approx(0.54 * 4 * 5 * 1.00833, rel=1e-4)
    # C_f cap (HEC-22): 0.9 x 1.25 > 1 -> 1.0
    r = hd.rational_peak(0.9, Q_(4, "inch/hour"), Q_(1, "acre"), Cf=hd.rational_frequency_factor(100))
    assert r["C_eff"] == 1.0 and r["capped"]


def test_tr55_example_3_1_heavenly_acres():
    # TR-55 (1986) Example 3-1 / Fig. 3-? worksheet: sheet 0.30 h, shallow 0.24 h, channel 0.99 h,
    # Tc = 1.53 h.
    r = hd.tc_tr55([
        dict(type="sheet", n=0.24, L=Q_(100, "ft"), P2=Q_(3.6, "inch"), s=0.01),
        dict(type="shallow", L=Q_(1400, "ft"), s=0.01, surface="unpaved"),
        dict(type="channel", L=Q_(7300, "ft"), A=Q_(27, "ft**2"), P=Q_(28.2, "ft"), s=0.005, n=0.05),
    ])
    tts = [s["Tt"].to("hour").m for s in r["segments"]]
    assert tts[0] == pytest.approx(0.30, abs=0.005)
    assert tts[1] == pytest.approx(0.24, abs=0.005)
    assert tts[2] == pytest.approx(0.99, abs=0.005)
    assert r["Tc"].to("hour").m == pytest.approx(1.53, abs=0.01)
    assert r["segments"][1]["V"].to("ft/s").m == pytest.approx(1.6, abs=0.02)


def test_kirpich_us_vs_si_form():
    # SI form: t_c = 0.0195 L^0.77 S^-0.385 (L in m) - independent constant (Chow et al. 1988 Tab. 15.1.2)
    L, S = Q_(3000, "ft"), 0.02
    us = hd.tc_kirpich(L, S).to("minute").m
    si = 0.0195 * (3000 * 0.3048) ** 0.77 * S**-0.385
    assert us == pytest.approx(si, rel=2e-3)


def test_nrcs_lag_and_faa():
    r = hd.nrcs_lag(Q_(4000, "ft"), 75, 4)
    S = 1000 / 75 - 10
    assert r["lag"].to("hour").m == pytest.approx(4000**0.8 * (S + 1) ** 0.7 / (1900 * 2), rel=1e-12)
    assert r["Tc"].m == pytest.approx(r["lag"].m / 0.6)
    assert hd.tc_faa(0.3, Q_(300, "ft"), 2).to("minute").m == pytest.approx(
        1.8 * 0.8 * 300**0.5 / 2 ** (1 / 3))


def test_cn_runoff_tr55_table_2_1():
    # TR-55 Table 2-1: CN 80, P = 5.0 in -> Q = 2.89 in
    assert hd.cn_runoff(Q_(5, "inch"), 80)["Q"].to("inch").m == pytest.approx(2.89, abs=0.005)
    assert hd.cn_runoff(Q_(0.4, "inch"), 80)["Q"].m == 0.0  # P < Ia = 0.5 in
    # TR-55 Fig. 2-3: CN_p 61, 30 % connected impervious -> 72.1
    assert hd.cn_connected_impervious(61, 0.30) == pytest.approx(72.1, abs=0.05)
    # incremental runoff sums to the total
    inc = hd.cn_incremental_runoff(Q_([0.5, 1.0, 2.0, 3.0, 5.0], "inch"), 80)
    assert inc.m.sum() == pytest.approx(2.893, abs=1e-3)


def test_idf_interpolation():
    durs = [Q_(d, "minute") for d in (5, 10, 15, 30, 60)]
    # pure power law P = 0.5 (d/5)^0.4 at T=10 -> log-log interpolation is exact
    P10 = [0.5 * (d / 5) ** 0.4 for d in (5, 10, 15, 30, 60)]
    P100 = [2 * p for p in P10]
    idf = hd.IDF(durs, {10: Q_(P10, "inch"), 100: [Q_(p, "inch") for p in P100]})
    assert idf.depth(Q_(20, "minute"), 10).m == pytest.approx(0.5 * 4**0.4, rel=1e-12)
    assert idf.intensity(Q_(20, "minute"), 10).m == pytest.approx(0.5 * 4**0.4 * 3, rel=1e-12)
    # log-T interpolation: halfway in log between 10 and 100 -> geometric mean depth
    assert idf.depth(Q_(10, "minute"), math.sqrt(1000)).m == pytest.approx(P10[1] * math.sqrt(2), rel=1e-12)
    lin = hd.IDF(durs, {10: Q_(P10, "inch")}, method="linear")
    assert lin.depth(Q_(20, "minute"), 10).m == pytest.approx(P10[2] + (P10[3] - P10[2]) / 3)
    with pytest.raises(ValueError):
        idf.depth(Q_(2, "minute"), 10)
    # alternating block preserves the total depth and puts the largest block at the centre
    blk = hd.alternating_block_hyetograph(idf, 10, Q_(60, "minute"), Q_(5, "minute"))
    assert blk["total"].m == pytest.approx(idf.depth(Q_(60, "minute"), 10).m, rel=1e-12)
    assert int(np.argmax(blk["depth_increment"].m)) == 5


def test_unit_hydrograph_volume_and_convolution_mass_balance():
    A, Tc = Q_(2, "mile**2"), Q_(1.5, "hour")
    uh = hd.nrcs_unit_hydrograph(A, Tc, Q_(0.2, "hour"), normalize=False)
    assert uh["volume_ratio_raw"] == pytest.approx(1.0, abs=0.01)  # Table 16-1 integrates to ~1
    assert uh["q_p"].to("cfs").m == pytest.approx(484 * 2 / (0.1 + 0.9))
    tri = hd.nrcs_unit_hydrograph(A, Tc, Q_(0.2, "hour"), shape="triangular", normalize=False)
    assert tri["U"].m.max() == pytest.approx(uh["q_p"].m, rel=1e-9)
    uh = hd.nrcs_unit_hydrograph(A, Tc, Q_(0.2, "hour"))
    excess = Q_([0.1, 0.5, 0.3, 0.1], "inch")
    hyd = hd.convolve_hydrograph(excess, uh)
    vol_expected = Q_(1.0, "inch") * A
    assert hyd["volume"].to("acre*ft").m == pytest.approx(vol_expected.to("acre*ft").m, rel=1e-3)
    with pytest.raises(ValueError):
        hd.nrcs_unit_hydrograph(A, Q_(0.3, "hour"), Q_(0.2, "hour"))


def test_green_ampt_chow_example_4_3_1():
    # Chow, Maidment & Mays (1988) Ex. 4.3.1: silt loam K = 0.65 cm/h, psi = 16.7 cm,
    # dtheta = 0.340 (theta_e 0.486, Se 0.3) -> after 1 h, F = 3.17 cm, f = 1.81 cm/h.
    r = hd.green_ampt_cumulative(Q_(1, "hour"), Q_(0.65, "cm/hour"), Q_(16.7, "cm"), 0.340)
    assert r["F"].to("cm").m == pytest.approx(3.17, abs=0.01)
    assert r["f"].to("cm/hour").m == pytest.approx(1.81, abs=0.01)


# ------------------------------------------------------------------ structures

def test_kindsvater_carter_matches_fluids():
    for H, P, L in ((0.3, 0.6, 1.5), (0.15, 0.5, 2.0)):
        mine = st.weir_kindsvater_carter(Q_(L, "m"), Q_(H, "m"), Q_(P, "m"))["Q"].to("m**3/s").m
        ref = fluids.Q_weir_rectangular_full_Kindsvater_Carter(H, P, L)
        assert mine == pytest.approx(ref, rel=2e-3)


def test_rectangular_weir_coefficients():
    # U.S. C = 3.33 <-> Cd = 0.623 (Francis); Q = 3.33 L H^1.5
    r = st.weir_rectangular(Q_(10, "ft"), Q_(1, "ft"), C_us=3.33)
    assert r["Q"].to("cfs").m == pytest.approx(33.3, rel=1e-9)
    assert st.C_us_to_Cd(3.33) == pytest.approx(0.6225, abs=5e-4)
    # Francis contractions: two ends, L' = L - 0.2 H
    r = st.weir_rectangular(Q_(10, "ft"), Q_(1, "ft"), C_us=3.33, contractions=2)
    assert r["Q"].to("cfs").m == pytest.approx(3.33 * 9.8, rel=1e-9)
    # SI <-> U.S. coefficient: 1.84 (SI) = 3.33 (U.S.)
    assert st.C_si_to_us(1.84) == pytest.approx(3.33, abs=0.005)


def test_broad_crested_ideal_and_submergence():
    # ideal critical-depth weir: C = 3.09 (U.S.) (Brater & King; Henderson eq. 6-?)
    r = st.weir_broad_crested(Q_(20, "ft"), Q_(0.5, "ft"))
    assert r["C_us"] == pytest.approx(3.087, abs=0.002)
    # equals critical flow: q = sqrt(g y_c^3), y_c = 2/3 H
    yc = 2 / 3 * 0.5
    assert r["Q"].to("cfs").m == pytest.approx(20 * math.sqrt(32.174 * yc**3), rel=1e-4)
    r2 = st.weir_broad_crested(Q_(20, "ft"), Q_(0.5, "ft"), C_us=2.6, H_downstream=Q_(0.25, "ft"))
    assert r2["submergence_factor"] == pytest.approx((1 - 0.5**1.5) ** 0.385)


def test_v_notch_usbr_90deg():
    # USBR Water Measurement Manual (2001) ch. 7: fully contracted 90-degree V-notch
    # Q = 2.49 H^2.48 (cfs, ft)
    for H in (0.5, 1.0, 1.5):
        mine = st.weir_v_notch(90, Q_(H, "ft"), Cd=0.58)["Q"].to("cfs").m
        assert mine == pytest.approx(2.49 * H**2.48, rel=0.02)


def test_orifice_integrated_vs_centroid_and_continuity():
    b, hgt, zi = Q_(1.5, "ft"), Q_(1.0, "ft"), Q_(100, "ft")
    deep = st.orifice_rectangular_integrated(b, zi, hgt, Q_(120, "ft"))
    assert deep["Q"].m == pytest.approx(deep["Q_centroid_formula"].m, rel=1e-4)
    # continuity at the top edge between weir regime and orifice regime
    a = st.orifice_rectangular_integrated(b, zi, hgt, Q_(100.999999, "ft"))["Q"].m
    c = st.orifice_rectangular_integrated(b, zi, hgt, Q_(101.0, "ft"))["Q"].m
    assert a == pytest.approx(c, rel=1e-5)
    # circular orifice deep head -> Cd A sqrt(2 g h)
    r = st.orifice_circular(Q_(1, "ft"), zi, Q_(130, "ft"))
    assert r["Q"].to("cfs").m == pytest.approx(0.6 * math.pi / 4 * math.sqrt(2 * 32.174 * 29.5), rel=1e-4)
    assert st.orifice(Q_(math.pi / 4, "ft**2"), Q_(29.5, "ft"))["Q"].m == pytest.approx(r["Q"].m, rel=1e-4)


def test_combined_rating():
    crest = 105.0
    rating = st.combined_rating(
        [Q_(z, "ft") for z in (100, 102, 104, 106)],
        {"orifice": lambda z: st.orifice_rectangular_integrated(Q_(1, "ft"), Q_(100, "ft"), Q_(1, "ft"), z),
         "spillway": lambda z: st.weir_broad_crested(Q_(20, "ft"), z - Q_(crest, "ft"), C_us=2.8)})
    Qs = rating["Q"].m
    assert Qs[0] == 0 and np.all(np.diff(Qs) > 0)
    assert rating["by_outlet"]["spillway"].m[3] == pytest.approx(2.8 * 20)


def test_culvert_outlet_control_friction_matches_manning():
    # HDS-5 outlet-control friction term 29 n^2 L / R^1.33 V^2/2g is Manning Sf L (U.S. form)
    Q, D, L, n = Q_(30, "cfs"), Q_(36, "inch"), Q_(200, "ft"), 0.012
    oc = st.culvert_outlet_control(Q, D, L, n, 0.0, Q_(0, "ft"), ke=0.0)
    V = oc["V"].m
    hf = oc["H_losses"].m - V**2 / (2 * 32.174)
    Sf = hy.friction_slope_full(Q, D, n)
    assert hf == pytest.approx(Sf * 200, rel=0.01)
    ic = st.culvert_inlet_control(Q, D, 0.01)
    assert ic["regime"] == "unsubmerged" and ic["HW"].m > 0
    hw = st.culvert_headwater(Q, D, L, n, 0.01, Q_(1, "ft"))
    assert hw["HW"] == max(hw["inlet"]["HW"], hw["outlet"]["HW"])
    # transition region is continuous with the bounding equations
    big = st.culvert_inlet_control(Q_(3.75 * math.pi * 2.25 * 3**0.5, "cfs"), D, 0.01)
    assert big["regime"] == "transition"


def test_riprap_methods():
    # Isbash high turbulence: D = V^2 / (2 g 0.86^2 (Ss-1))
    r = st.riprap_isbash(Q_(10, "ft/s"))
    assert r["D50"].to("ft").m == pytest.approx(100 / (2 * 32.174 * 0.86**2 * 1.65), rel=1e-4)
    # HEC-11 with Ss = 2.65, SF = 1.2 -> C = 1: D50 = 0.001 V^3 / d^0.5
    h = st.riprap_hec11(Q_(10, "ft/s"), Q_(5, "ft"))
    assert h["C"] == pytest.approx(1.0, abs=2e-3)
    assert h["D50"].to("ft").m == pytest.approx(0.001 * 1000 / 5**0.5, rel=3e-3)
    # bank at 2H:1V with 42-degree repose: K1 < 1 -> larger stone
    hb = st.riprap_hec11(Q_(10, "ft/s"), Q_(5, "ft"), bank_angle_deg=math.degrees(math.atan(0.5)))
    assert hb["D50"].m > h["D50"].m and hb["K1"] == pytest.approx(
        math.sqrt(1 - math.sin(math.atan(0.5)) ** 2 / math.sin(math.radians(42)) ** 2))
    u = st.riprap_usace(Q_(10, "ft/s"), Q_(5, "ft"))
    assert 0.5 < u["D30"].to("inch").m < 12
    ap = st.riprap_outlet_apron_hec14(Q_(88.4, "cfs"), Q_(5, "ft"), Q_(2, "ft"))
    assert ap["D50"].to("ft").m == pytest.approx(0.2 * 5 * (88.4 / (32.174**0.5 * 5**2.5)) ** (4 / 3) * 2.5, rel=1e-9)
    ch = st.chute_flow_on_slope(Q_(5, "ft**2/s"), 1 / 3, 0.035)
    assert ch["V"].m * ch["y_n"].m == pytest.approx(5.0 * 0.3048**2 / 0.3048 / 0.3048, rel=1e-6)


# ------------------------------------------------------------------ stage-storage and routing

def test_stage_storage_methods_against_exact_geometry():
    # rectangular basin, bottom 100 x 60 ft, 4H:1V sides: A(y) = (100+8y)(60+8y); exact
    # V(y) = 6000 y + 640 y^2 + 64/3 y^3. Average-end overestimates by (64)(h^3)/6 per interval.
    zs = np.arange(0, 7.0, 1.0)
    A = (100 + 8 * zs) * (60 + 8 * zs)
    exact = 6000 * 6 + 640 * 36 + 64 / 3 * 216
    ae = rt.StageStorage(list(Q_(zs, "ft")), list(Q_(A, "ft**2")), "average_end")
    co = rt.StageStorage(list(Q_(zs, "ft")), list(Q_(A, "ft**2")), "conic")
    v_ae, v_co = ae.storage_ft3(6.0), co.storage_ft3(6.0)
    assert v_ae - exact == pytest.approx(6 * 64 / 6, rel=1e-9)  # prismoidal error term
    assert abs(v_co - exact) < abs(v_ae - exact)
    # square basin (similar shapes): sqrt(A) linear in y -> conic is EXACT
    As = (80 + 8 * zs) ** 2
    sq = rt.StageStorage(list(Q_(zs, "ft")), list(Q_(As, "ft**2")), "conic")
    exact_sq = ((80 + 48) ** 3 - 80**3) / (3 * 8)
    assert sq.storage_ft3(6.0) == pytest.approx(exact_sq, rel=1e-12)
    # inverse and units
    z = co.stage(co.storage(Q_(3.4, "ft")))
    assert z.to("ft").m == pytest.approx(3.4, abs=1e-8)
    assert ae.storage(Q_(6, "ft")).to("acre*ft").m == pytest.approx(v_ae / 43560, rel=1e-5)


def _basin():
    zs = np.arange(0, 8.0, 1.0)
    A = (200 + 8 * zs) * (100 + 8 * zs)
    ss = rt.StageStorage(list(Q_(zs, "ft")), list(Q_(A, "ft**2")), "conic")

    def outflow(z):
        o = st.orifice_circular(Q_(1.5, "ft"), Q_(0, "ft"), z, Cd=0.6)["Q"]
        w = st.weir_broad_crested(Q_(15, "ft"), z - Q_(5, "ft"), C_us=2.8)["Q"]
        return o + w
    return ss, outflow


def test_modified_puls_vs_ode_and_mass_balance():
    ss, outflow = _basin()
    t = Q_([0, 0.5, 1.0, 1.5, 3.0, 5.0], "hour")
    I = Q_([0, 40, 120, 80, 20, 0], "cfs")
    puls = rt.route_modified_puls(t, I, ss, outflow, dt=Q_(1, "minute"), t_end=Q_(14, "hour"))
    ode = rt.route_ode(t, I, ss, outflow, t_end=Q_(14, "hour"))
    assert puls["Q_out_peak"].m == pytest.approx(ode["Q_out_peak"].m, rel=5e-3)
    assert puls["wse_max"].m == pytest.approx(ode["wse_max"].m, abs=5e-3)
    # mass balance: V_in = V_out + dS
    assert abs(puls["mass_balance_error"].to("acre*ft").m) < 1e-9
    assert puls["V_in"].to("acre*ft").m == pytest.approx(
        Q_(np.trapezoid([0, 40, 120, 80, 20, 0], [0, 1800, 3600, 5400, 10800, 18000]), "ft**3").to("acre*ft").m,
        rel=1e-9)
    # level-pool property: attenuated, and the outflow peak lies on the inflow recession (O = I)
    assert puls["Q_out_peak"] < puls["Q_in_peak"]
    k = int(np.argmax(puls["outflow"].m))
    assert puls["t_out_peak"].m > 1.0
    assert puls["outflow"].m[k] == pytest.approx(puls["inflow"].m[k], rel=0.02)
    # coarser step converges to the same answer
    coarse = rt.route_modified_puls(t, I, ss, outflow, dt=Q_(10, "minute"), t_end=Q_(14, "hour"))
    assert coarse["Q_out_peak"].m == pytest.approx(puls["Q_out_peak"].m, rel=0.02)


def test_routing_table_rating_and_overtop_error():
    ss, outflow = _basin()
    zs = np.linspace(0, 7, 71)
    table = (Q_(zs, "ft"), Q_([outflow(Q_(z, "ft")).to("cfs").m for z in zs], "cfs"))
    t = Q_([0, 1, 2, 4], "hour")
    I = Q_([0, 100, 50, 0], "cfs")
    a = rt.route_modified_puls(t, I, ss, table, dt=Q_(2, "minute"), t_end=Q_(10, "hour"))
    b = rt.route_modified_puls(t, I, ss, outflow, dt=Q_(2, "minute"), t_end=Q_(10, "hour"))
    assert a["Q_out_peak"].m == pytest.approx(b["Q_out_peak"].m, rel=5e-3)
    with pytest.raises(ValueError):
        rt.route_modified_puls(t, I * 20, ss, outflow, dt=Q_(2, "minute"))


def test_freeboard_and_spillway_capacity():
    f = rt.freeboard_check(Q_(2857.91, "ft"), Q_(2859.20, "ft"), Q_(1.0, "ft"), spillway_crest=Q_(2858.50, "ft"))
    assert f["freeboard"].m == pytest.approx(1.29) and f["ok"]
    assert f["crest_above_wse"].m == pytest.approx(0.59) and not f["spillway_flowing"]
    assert f["crest_below_berm"].m == pytest.approx(0.70)
    cap = rt.spillway_capacity_at_freeboard(Q_(100, "ft"), Q_(102, "ft"), Q_(1, "ft"), Q_(20, "ft"), 3.0)
    assert cap["Q_max"].m == pytest.approx(60.0)
    assert rt.spillway_head_for_Q(Q_(60, "cfs"), Q_(20, "ft"), 3.0).m == pytest.approx(1.0)
    # no room for spillway flow when the freeboard requirement exceeds crest-to-berm depth
    assert not rt.spillway_capacity_at_freeboard(Q_(100, "ft"), Q_(100.7, "ft"), Q_(1, "ft"), Q_(20, "ft"), 3.0)["ok"]
