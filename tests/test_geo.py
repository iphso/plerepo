"""Geotechnical tools: published-value checks and two-method agreement.

Sources cited per test:
- Das, Principles of Foundation Engineering (PFE), 7th ed. (Tables 3.1, 3.3, 5.x, 7.x; Ex. 3.1, 9.1)
- UFC 3-220-20 (DM7-2, 16 Jan 2025): Table 5-2 and Appendix B-3 worked example (Table B-15,
  drained Meyerhof / Brinch Hansen q_all,net equations of Sec. B-3.4)
- FHWA GEC 13 Eqs. 5-4, 5-5, 5-12, 5-13; NAVFAC DM7.2 Fig. 7-11; 29 CFR 1926 Subpart P App. B
"""

import math

import numpy as np
import pytest

from plephys.geo import bearing as gb
from plephys.geo import compaction as gc
from plephys.geo import excavation as ex
from plephys.geo import improvement as im
from plephys.geo import retention as rt
from plephys.geo import settlement as gs
from plephys.units import Q_, mag

FT = lambda v: Q_(v, "ft")
PSF = lambda v: Q_(v, "psf")
PCF = lambda v: Q_(v, "pcf_f")


# =============================================================================================
# bearing capacity
# =============================================================================================

@pytest.mark.parametrize("phi,Nc,Nq", [(20, 17.69, 7.44), (25, 25.13, 12.72), (30, 37.16, 22.46)])
def test_terzaghi_factors_das_table_3_1(phi, Nc, Nq):
    f = gb.bearing_factors(phi, "terzaghi")
    assert f["Nc"] == pytest.approx(Nc, abs=0.01) and f["Nq"] == pytest.approx(Nq, abs=0.01)


@pytest.mark.parametrize("phi,Nc,Nq,Ng", [(20, 14.83, 6.40, 5.39), (30, 30.14, 18.40, 22.40),
                                          (35, 46.12, 33.30, 48.03)])
def test_vesic_factors_das_table_3_3(phi, Nc, Nq, Ng):
    f = gb.bearing_factors(phi, "vesic")
    assert (f["Nc"], f["Nq"], f["Ngamma"]) == pytest.approx((Nc, Nq, Ng), abs=0.01)


@pytest.mark.parametrize("phi,terz,mey,han", [(20, 4.4, 2.9, 2.9), (30, 20, 16, 15), (35, 47, 37, 34),
                                              (40, 120, 94, 80)])
def test_ngamma_dm7_2_table_5_2(phi, terz, mey, han):
    # DM7-2 Table 5-2 (values rounded in the table)
    assert gb.bearing_factors(phi, "terzaghi")["Ngamma"] == pytest.approx(terz, rel=0.03)
    assert gb.bearing_factors(phi, "meyerhof")["Ngamma"] == pytest.approx(mey, rel=0.03)
    assert gb.bearing_factors(phi, "hansen")["Ngamma"] == pytest.approx(han, rel=0.03)
    # DM7-2 Table B-15 quotes the unrounded phi = 30 values
    if phi == 30:
        assert gb.bearing_factors(30, "meyerhof")["Ngamma"] == pytest.approx(15.67, abs=0.01)
        assert gb.bearing_factors(30, "hansen")["Ngamma"] == pytest.approx(15.07, abs=0.01)


@pytest.mark.parametrize("L", [6.0, 8.0, 11.0])
def test_dm7_2_appendix_b3_drained_example(L):
    # DM7-2 B-3.4, Footing 1: B = 6 ft, Df = 3 ft, gamma = 115 pcf, phi' = 30, c' = 0, FS = 2.5,
    # q_all,net = q_ult/FS - sigma_zD.  Meyerhof: 5108 (1 + 1.8/L) - 345 ; Hansen: 4642 + 3712/L
    kw = dict(L=FT(L), FS=2.5)
    m = gb.bearing_capacity(FT(6), FT(3), 0, 30, PCF(115), method="meyerhof", **kw)
    h = gb.bearing_capacity(FT(6), FT(3), 0, 30, PCF(115), method="hansen", **kw)
    assert mag(m["q_all_net"], "psf") == pytest.approx(5108 * (1 + 1.8 / L) - 345, rel=2e-3)
    assert mag(h["q_all_net"], "psf") == pytest.approx(4642 + 3712 / L, rel=2e-3)
    # the manual's correction factors
    assert m["depth"]["q"] == pytest.approx(1.087, abs=1e-3)
    assert h["depth"]["q"] == pytest.approx(1.144, abs=1e-3)


def test_das_example_3_1_terzaghi_square():
    # Das PFE 7th Ex. 3.1: 2 m x 2 m, Df = 1.5 m, c' = 20 kPa, phi' = 25, gamma = 16.5 kN/m3,
    # FS = 3 on the gross ultimate; Terzaghi Ngamma = 8.34 (Kumbhojkar). q_u = 1078.29 kPa,
    # allowable gross load = 1438 kN.
    r = gb.bearing_capacity(Q_(2, "m"), Q_(1.5, "m"), Q_(20, "kPa"), 25, Q_(16.5, "kN/m**3"),
                            L=Q_(2, "m"), method="terzaghi", Ngamma=8.34, FS=3)
    assert mag(r["q_ult"], "kPa") == pytest.approx(1078.29, rel=1e-3)
    assert mag(r["q_all_gross"] * Q_(4, "m**2"), "kN") == pytest.approx(1438, rel=1e-3)


def test_undrained_square_matches_skempton():
    # phi = 0, surface square footing: Hansen 5.14 (1 + 0.2) = 6.17 su; Vesic 5.14 + 1 = 6.14 su;
    # both within 1.5 % of Skempton's (1951) Nc = 6.2 for a square
    h = gb.bearing_capacity(FT(6), FT(0), PSF(1000), 0, PCF(120), L=FT(6), method="hansen")
    v = gb.bearing_capacity(FT(6), FT(0), PSF(1000), 0, PCF(120), L=FT(6), method="vesic")
    assert mag(h["q_ult"], "psf") == pytest.approx((2 + math.pi) * 1.2 * 1000, rel=1e-9)
    assert mag(v["q_ult"], "psf") == pytest.approx((2 + math.pi + 1) * 1000, rel=1e-9)
    for r in (h, v):
        assert mag(r["q_ult"], "psf") == pytest.approx(6200, rel=0.015)


def test_three_methods_within_expected_spread():
    r = gb.bearing_multi_method(FT(8), FT(4), PSF(200), 30, PCF(120), L=FT(8), FS=3,
                                methods=("meyerhof", "hansen", "vesic"))
    assert 1.0 < r["spread_ratio"] < 1.35
    assert r["governing"] == min(v["q_all_net"] for v in r["results"].values())


def test_groundwater_cases_continuous():
    kw = dict(L=FT(6), method="vesic", gamma_sat=PCF(125))
    dry = gb.bearing_capacity(FT(6), FT(4), 0, 32, PCF(118), **kw)
    at_base = gb.bearing_capacity(FT(6), FT(4), 0, 32, PCF(118), Dw=FT(4), **kw)
    just_below = gb.bearing_capacity(FT(6), FT(4), 0, 32, PCF(118), Dw=FT(4.0001), **kw)
    deep = gb.bearing_capacity(FT(6), FT(4), 0, 32, PCF(118), Dw=FT(10), **kw)
    assert deep["q_ult"].m == pytest.approx(dry["q_ult"].m)              # Dw = Df + B: no effect
    assert just_below["q_ult"].m == pytest.approx(at_base["q_ult"].m, rel=1e-4)
    assert mag(at_base["gamma_Ngamma"], "lbf/ft**3") == pytest.approx(125 - 62.4)
    surf = gb.bearing_capacity(FT(6), FT(4), 0, 32, PCF(118), Dw=FT(0), **kw)
    assert mag(surf["q_overburden"], "psf") == pytest.approx(4 * (125 - 62.4))


def test_eccentric_effective_width_and_dm72_net_is_conservative():
    r = gb.bearing_capacity(FT(8), FT(3), PSF(250), 26, PCF(118), L=FT(20), eB=FT(0.5), FS=3.5,
                            method="hansen")
    assert mag(r["B_eff"], "ft") == pytest.approx(7.0)
    assert r["q_all_net_dm7_2"] < r["q_all_net_das"]


def test_hansen_dm7_2_literal_variant_is_lower():
    a = gb.bearing_capacity(FT(6), FT(3), PSF(250), 26, PCF(118), L=FT(6), method="hansen")
    b = gb.bearing_capacity(FT(6), FT(3), PSF(250), 26, PCF(118), L=FT(6), method="hansen", variant="dm7_2")
    assert b["q_ult"] < a["q_ult"]


def test_inclined_load_reduces_capacity():
    v = gb.bearing_capacity(FT(6), FT(3), 0, 30, PCF(120), L=FT(10), method="vesic")
    i = gb.bearing_capacity(FT(6), FT(3), 0, 30, PCF(120), L=FT(10), method="vesic",
                            H=Q_(20, "kip"), V=Q_(200, "kip"))
    m = (2 + 0.6) / 1.6
    assert i["inclination"]["q"] == pytest.approx((1 - 0.1) ** m)
    assert i["q_ult"] < v["q_ult"]


def test_contact_pressure_closed_forms_vs_numeric():
    P = Q_(100, "kip")
    # trapezoid: e = 1 ft, B = 10 ft -> qmax = 1 (1 + 0.6), qmin = 0.4 ksf
    r = gb.contact_pressure(P, FT(10), FT(10), M_B=Q_(100, "kip*ft"))
    assert mag(r["q_max"], "ksf") == pytest.approx(1.6) and mag(r["q_min"], "ksf") == pytest.approx(0.4)
    # triangle: e = 2.5 ft > B/6: qmax = 2P / (3 L (B/2 - e)) = 2.667 ksf, contact 7.5 ft
    r = gb.contact_pressure(P, FT(10), FT(10), M_B=Q_(250, "kip*ft"))
    assert mag(r["q_max"], "ksf") == pytest.approx(2.6667, rel=1e-4)
    n = gb.contact_pressure_numeric(Q_(100e3, "lbf"), FT(10.0), FT(10.0), FT(2.5), FT(0.0), 201)
    assert mag(n["q_max"], "ksf") == pytest.approx(2.6667, rel=2e-3)
    # biaxial inside the kern: numeric equals P/A (1 + 6eB/B + 6eL/L)
    k = gb.contact_pressure(P, FT(10), FT(16), M_B=Q_(50, "kip*ft"), M_L=Q_(80, "kip*ft"))
    n = gb.contact_pressure_numeric(Q_(100e3, "lbf"), FT(10.0), FT(16.0), FT(0.5), FT(0.8), 201)
    assert k["in_kern"] and mag(k["q_max"], "ksf") == pytest.approx(mag(n["q_max"], "ksf"), rel=2e-3)


def test_stability_helpers():
    s = gb.sliding_check(Q_(708, "kip"), Q_(96, "kip"), FT(10), FT(24), phi_base=26,
                         P_passive=Q_(40, "kip"), passive_fraction=0.5, FS_required=1.5)
    assert s["delta_deg"] == pytest.approx(26 * 2 / 3)
    assert mag(s["R"], "kip") == pytest.approx(708 * math.tan(math.radians(26 * 2 / 3)) + 20)
    r = gb.resultant_location(Q_(1650, "kip"), Q_(880, "kip*ft"), FT(24))
    assert mag(r["e"], "ft") == pytest.approx(880 / 1650) and r["middle_third"]
    u = gb.uplift_check([Q_(100, "kip"), Q_(50, "kip")], Q_(60, "kip"), factor=0.6)
    assert u["FS"] == pytest.approx(1.5)


# =============================================================================================
# stress distribution and settlement
# =============================================================================================

@pytest.mark.parametrize("m,n,I", [(1, 1, 0.1752), (1, 2, 0.1999), (0.5, 0.5, 0.0840)])
def test_newmark_corner_das_table(m, n, I):
    assert gs.newmark_corner_factor(FT(m), FT(n), FT(1)) == pytest.approx(I, abs=1e-4)


@pytest.mark.parametrize("z,x,y", [(2, 0, 0), (6, 3, 4), (15, 12, -3)])
def test_boussinesq_closed_form_vs_integration(z, x, y):
    a = gs.stress_rectangle(PSF(1000), FT(10), FT(16), FT(z), FT(x), FT(y))
    b = gs.stress_rectangle_numeric(PSF(1000), FT(10), FT(16), FT(z), FT(x), FT(y))
    assert a.m == pytest.approx(b.m, rel=1e-6)


def test_two_to_one_converges_to_boussinesq_at_depth():
    # square B: at z = 2B the 2:1 average and the Boussinesq centre value agree within 5 %
    b = gs.stress_rectangle(PSF(1000), FT(10), FT(10), FT(20)).m
    t = gs.stress_rectangle(PSF(1000), FT(10), FT(10), FT(20), method="2:1").m
    assert t == pytest.approx(b, rel=0.05)
    # strip = very long rectangle; circle centre closed form (Das: z = a -> 0.6465)
    assert gs.stress_strip(PSF(1), FT(10), FT(5)).m == pytest.approx(
        gs.stress_rectangle(PSF(1), FT(10), FT(1e6), FT(5)).m, rel=1e-6)
    assert gs.stress_circle_center(PSF(1), FT(1), FT(1)).m == pytest.approx(0.6465, abs=1e-4)


def test_westergaard_corner_vs_point_integration():
    from scipy.integrate import dblquad
    zz = 4.0
    f = lambda y, x: gs.westergaard_point(Q_(1, "lbf"), FT(math.hypot(x, y)), FT(zz)).m
    num, _ = dblquad(f, 0, 6, 0, 9)
    assert gs.westergaard_corner_factor(FT(6), FT(9), FT(zz)) == pytest.approx(num, rel=1e-6)
    # Westergaard < Boussinesq under a loaded area at shallow depth
    assert gs.westergaard_corner_factor(FT(6), FT(9), FT(zz)) < gs.newmark_corner_factor(FT(6), FT(9), FT(zz))


def test_layered_elastic_2to1_analytic():
    # uniform Es, square: s = q B Z / ((B + Z) Es); rectangle: q B L ln[(B+Z)L/((L+Z)B)]/((L-B)Es)
    r = gs.layered_elastic_settlement(PSF(3000), FT(8), FT(8), Q_(200, "ksf"), min_depth=FT(40))
    Z = 40.0
    assert mag(r["depth"], "ft") == pytest.approx(40)
    assert mag(r["S"], "ft") == pytest.approx(3000 * 8 * Z / ((8 + Z) * 200e3), rel=1e-4)
    r = gs.layered_elastic_settlement(PSF(3000), FT(6), FT(24), Q_(200, "ksf"))
    Z = 24.0
    an = 3000 * 6 * 24 * math.log((6 + Z) * 24 / ((24 + Z) * 6)) / (18 * 200e3)
    assert mag(r["S"], "ft") == pytest.approx(an, rel=1e-4)
    # layered profile: stiffer lower layer reduces settlement
    lay = [(FT(0), FT(10), Q_(100, "ksf")), (FT(10), FT(100), Q_(1500, "ksf"))]
    r2 = gs.layered_elastic_settlement(PSF(3000), FT(8), FT(8), lay, min_depth=FT(40))
    r1 = gs.layered_elastic_settlement(PSF(3000), FT(8), FT(8), Q_(100, "ksf"), min_depth=FT(40))
    assert r2["S"] < r1["S"]


def test_schmertmann_uniform_modulus_analytic():
    B, dq, E = 8.0, 3000.0, 300e3
    s0, svp = 500.0, 1000.0
    r = gs.schmertmann(PSF(dq), FT(B), FT(B), Q_(E, "psf"), PSF(s0), PSF(svp), t="10 yr")
    Izp = 0.5 + 0.1 * math.sqrt(dq / svp)
    area = 0.5 * (0.1 + Izp) * 0.5 * B + 0.5 * Izp * 1.5 * B
    C1, C2 = 1 - 0.5 * s0 / dq, 1 + 0.2 * math.log10(100)
    assert r["C1"] == pytest.approx(C1) and r["C2"] == pytest.approx(C2)
    assert mag(r["S"], "ft") == pytest.approx(C1 * C2 * dq * area / E, rel=1e-3)
    # strip: influence to 4B, peak at B
    assert gs.schmertmann_iz(4.0, 10.0, 0.6) == 0 and gs.schmertmann_iz(1.0, 10.0, 0.6) == pytest.approx(0.6, abs=1e-3)


def test_time_factor_series_vs_approximation():
    # Das PGE Table 11.x: U = 50 % <-> Tv = 0.197 ; U = 90 % <-> Tv = 0.848
    assert gs.u_from_tv(0.197) == pytest.approx(0.50, abs=1e-3)
    assert gs.u_from_tv(0.848) == pytest.approx(0.90, abs=1e-3)
    for U in (0.1, 0.3, 0.6, 0.8, 0.95):
        # Das's two-branch approximation is within 1.5 % of the exact series
        assert gs.time_factor(U) == pytest.approx(gs.tv_from_u(U), rel=0.015)


def test_ramp_loading_limits():
    cv, H = Q_(1, "ft**2/day"), FT(10)
    assert gs.u_ramp(Q_(50, "day"), cv, H, Q_(1e-9, "day")) == pytest.approx(
        gs.degree_of_consolidation(Q_(50, "day"), cv, H), rel=1e-4)
    # Terzaghi's construction-period correction: U_ramp(t) ~ U_inst(t - tc/2) for t > tc
    ur = gs.u_ramp(Q_(150, "day"), cv, H, Q_(40, "day"))
    ui = gs.degree_of_consolidation(Q_(130, "day"), cv, H)
    assert ur == pytest.approx(ui, rel=0.02)


def test_consolidation_sublayers_single_equals_closed_form():
    one = gs.consolidation(FT(10), 0.3, 0.05, 0.9, PSF(1000), PSF(800), PSF(1400))
    sub = gs.consolidation_sublayers(
        [dict(H=FT(10), z_mid=FT(5), Cc=0.3, Cr=0.05, e0=0.9, sigma0=PSF(1000), sigma_p=PSF(1400))],
        lambda z: PSF(800))
    assert sub["S"].m == pytest.approx(one["S"].m)
    assert one["case"] == "OC crossing sigma_p" and one["OCR"] == pytest.approx(1.4)


def test_casagrande_sigma_p_bilinear_synthetic():
    sp, e_p, Cr, Cc = 2000.0, 0.90, 0.04, 0.30
    sig = [250, 500, 1000, 2000, 4000, 8000, 16000]
    e = [e_p + Cr * math.log10(sp / s) if s < sp else e_p - Cc * math.log10(s / sp) for s in sig]
    r = gs.casagrande_sigma_p([PSF(s) for s in sig], e)
    assert mag(r["sigma_p"], "psf") == pytest.approx(sp, rel=0.02)
    assert mag(r["sigma_p_bilinear"], "psf") == pytest.approx(sp, rel=0.02)
    assert r["Cc"] == pytest.approx(Cc, rel=1e-6)


def test_taylor_and_casagrande_cv_recover_theory():
    cv_true = 5e-4  # cm2/s
    Hdr = 1.27      # cm
    t_min = [0, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240, 480, 1440]
    d = [0.4 * gs.u_from_tv(cv_true * t * 60 / Hdr**2) for t in t_min]
    tay = gs.taylor_cv([Q_(t, "min") for t in t_min], d, Q_(Hdr, "cm"))
    cas = gs.casagrande_log_t_cv([Q_(t, "min") for t in t_min], d, Q_(Hdr, "cm"))
    assert mag(tay["cv"], "cm**2/s") == pytest.approx(cv_true, rel=0.05)
    assert mag(cas["cv"], "cm**2/s") == pytest.approx(cv_true, rel=0.10)


def test_asaoka_recovers_terzaghi_first_term():
    su, cv, H, dt = 2.0, 0.05, 9.0, 14.0
    t = np.arange(4, 30) * dt
    s = su * (1 - 8 / math.pi**2 * np.exp(-math.pi**2 * cv * t / (4 * H * H)))
    r = gs.asaoka([Q_(v, "day") for v in t], [Q_(v, "inch") for v in s], H_dr=FT(H))
    assert r["converging"] and mag(r["s_ult"], "inch") == pytest.approx(su, rel=1e-6)
    assert mag(r["cv"], "ft**2/day") == pytest.approx(cv, rel=1e-6)


def test_asaoka_flags_accelerating_record():
    t = np.arange(0, 15) * 14.0
    s = 0.002 * t**1.25           # settlement increments growing with time
    r = gs.asaoka([Q_(v, "day") for v in t], [Q_(v, "inch") for v in s])
    assert not r["converging"] and r["s_ult"] is None
    h = gs.hyperbolic_fit([Q_(v, "day") for v in t[1:]], [Q_(v, "inch") for v in s[1:]])
    assert not h["converging"]


def test_hyperbolic_and_curve_fit_recover():
    t = np.linspace(10, 400, 20)
    s = t / (20 + 0.8 * t)
    h = gs.hyperbolic_fit([Q_(v, "day") for v in t], [Q_(v, "inch") for v in s])
    assert mag(h["s_ult"], "inch") == pytest.approx(1 / 0.8, rel=1e-6)
    cv, H = 0.08, 9.0
    s = [1.5 * gs.u_from_tv(cv * v / H**2) for v in t]
    f = gs.fit_consolidation_curve([Q_(v, "day") for v in t], [Q_(v, "inch") for v in s], FT(H))
    assert mag(f["s_ult"], "inch") == pytest.approx(1.5, rel=1e-3)
    assert mag(f["cv"], "ft**2/day") == pytest.approx(cv, rel=1e-3)


def test_angular_distortion():
    r = gs.angular_distortion(Q_(0.9, "inch"), Q_(0.3, "inch"), FT(25))
    assert r["one_over"] == pytest.approx(500)


# =============================================================================================
# earth retention
# =============================================================================================

@pytest.mark.parametrize("phi", [20, 28, 30, 36, 42])
def test_rankine_equals_coulomb_without_friction_or_slope(phi):
    assert rt.coulomb_ka(phi) == pytest.approx(rt.rankine_ka(phi), rel=1e-12)
    assert rt.coulomb_kp(phi) == pytest.approx(rt.rankine_kp(phi), rel=1e-12)
    assert rt.rankine_ka(phi) == pytest.approx(math.tan(math.radians(45 - phi / 2)) ** 2)


def test_published_coefficients():
    assert rt.coulomb_ka(30, 20) == pytest.approx(0.2973, abs=1e-4)      # Das PFE Table 7.5
    assert rt.rankine_ka(30, 10) == pytest.approx(0.3495, abs=1e-4)      # Das PFE Table 7.2
    assert rt.k0(30) == pytest.approx(0.5) and rt.k0(30, 4) == pytest.approx(1.0)


def test_pressure_profile_resultants():
    H, g, phi = 20.0, 120.0, 30
    r = rt.pressure_profile([{"thickness": FT(H), "gamma": PCF(g), "phi": phi}])
    Ka = 1 / 3
    assert mag(r["P"], "lbf/ft") == pytest.approx(0.5 * Ka * g * H * H, rel=1e-6)
    assert mag(r["z_resultant"], "ft") == pytest.approx(2 * H / 3, rel=1e-4)
    # water table at 8 ft, gamma_sat 125: effective + hydrostatic
    r = rt.pressure_profile([{"thickness": FT(H), "gamma": PCF(g), "gamma_sat": PCF(125), "phi": phi}],
                            water_depth=FT(8), surcharge=PSF(250))
    gp = 125 - 62.4
    sv8 = 250 + g * 8
    P = (Ka * 250 * 8 + 0.5 * Ka * g * 64 + Ka * sv8 * 12 + 0.5 * Ka * gp * 144 + 0.5 * 62.4 * 144)
    assert mag(r["P"], "lbf/ft") == pytest.approx(P, rel=1e-6)


def test_cohesive_tension_cutoff():
    r = rt.pressure_profile([{"thickness": FT(10), "gamma": PCF(120), "phi": 0, "c": PSF(600)}])
    zc = 2 * 600 / 120  # tension-crack depth 2c/gamma = 10 ft -> no active thrust
    assert zc == 10 and mag(r["P"], "lbf/ft") == pytest.approx(0, abs=1e-6)


def test_strip_surcharge_force_vs_integral():
    from scipy.integrate import quad
    q0, a, b, H = 1000.0, 3.0, 6.0, 15.0
    num = quad(lambda z: rt.strip_surcharge_pressure(PSF(q0), FT(a), FT(b), FT(z)).m, 0, H)[0]
    assert mag(rt.strip_surcharge_force(PSF(q0), FT(a), FT(b), FT(H))["P"], "lbf/ft") == pytest.approx(num, rel=1e-6)


def test_line_load_resultants():
    from scipy.integrate import quad
    H, QL = 20.0, Q_(2000, "lbf/ft")
    for x in (4.0, 12.0):
        num = quad(lambda z: rt.line_load_pressure(QL, FT(x), FT(z), FT(H)).m, 0, H)[0]
        tab = mag(rt.line_load_force(QL, FT(x), FT(H))["P"], "lbf/ft")
        assert tab == pytest.approx(num, rel=0.03 if x / H <= 0.4 else 1e-6)


def test_apparent_pressure_envelopes():
    p = rt.peck_apparent_pressure(FT(30), PCF(120), "sand", phi=30)
    assert mag(p["p"], "psf") == pytest.approx(0.65 / 3 * 120 * 30)
    p = rt.peck_apparent_pressure(FT(30), PCF(120), "clay", su=PSF(500))   # N = 7.2 -> soft
    assert p["soil"] == "soft_clay" and mag(p["p"], "psf") == pytest.approx(120 * 30 * (1 - 4 / 7.2))
    f = rt.fhwa_trapezoid(Q_(20, "kip/ft"), FT(30), FT(6), FT(8))
    pts = f["points"]
    area = sum((z2 - z1) * (p1 + p2) / 2 for (z1, p1), (z2, p2) in zip(pts, pts[1:]))
    assert area == pytest.approx(20000)


def test_support_loads_hinge_and_tributary_balance():
    pts = [(FT(0), PSF(0)), (FT(4), PSF(800)), (FT(26), PSF(800)), (FT(30), PSF(0))]
    for m in ("hinge", "tributary"):
        r = rt.support_loads(pts, [FT(6), FT(14), FT(22)], FT(30), method=m)
        tot = sum(mag(v, "kip/ft") for v in r["loads"]) + mag(r["R_base"], "kip/ft")
        assert tot == pytest.approx(mag(r["P_total"], "kip/ft"), rel=1e-6)
    # single uniform span between two supports (no overhang loads): both methods give pL/2 each
    r1 = rt.support_loads([(FT(z), PSF(p)) for z, p in
                           [(0, 0), (1e-9, 0), (5, 0), (5 + 1e-9, 1000), (15, 1000), (20, 1000)]],
                          [FT(5), FT(15)], FT(20), method="hinge")
    assert mag(r1["loads"][0], "kip/ft") == pytest.approx(5.0, rel=1e-4)


def _das_91_sides():
    g, gs_ = Q_(15.9, "kN/m**3"), Q_(19.33, "kN/m**3")
    L1, L2 = mag(Q_(2, "m"), "ft"), mag(Q_(3, "m"), "ft")
    H = L1 + L2
    lay = [{"thickness": None, "gamma": g, "gamma_sat": gs_, "phi": 32}]
    w = 62.4
    ba = rt.rankine_side_fn(lay, water_depth=FT(L1), side="active")
    bp = rt.rankine_side_fn(lay, water_depth=FT(L1), side="passive")
    fp = rt.rankine_side_fn(lay, water_depth=FT(0), side="passive", z_offset=FT(H))
    fa = rt.rankine_side_fn(lay, water_depth=FT(0), side="active", z_offset=FT(H))
    # equal water levels both sides (Das): drop the balanced hydrostatic part
    sub_b = lambda f: (lambda z: f(z) - w * max(0.0, z - L1))
    sub_f = lambda f: (lambda z: f(z) - w * max(0.0, z - H))
    return g, gs_, L1, L2, H, sub_b(ba), sub_b(bp), sub_f(fp), sub_f(fa)


def test_cantilever_sheet_pile_das_example_9_1_and_numeric():
    g, gs_, L1, L2, H, ba, bp, fp, fa = _das_91_sides()
    d = rt.das_cantilever_sand(FT(L1), FT(L2), g, gs_, 32)
    # Das PFE 7th Ex. 9.1: L3 = 0.66 m, P = 58.33 kN/m, z_bar = 2.23 m
    assert mag(d["L3"], "m") == pytest.approx(0.66, abs=0.01)
    assert mag(d["P"], "kN/m") == pytest.approx(58.33, rel=0.005)
    assert mag(d["z_bar"], "m") == pytest.approx(2.23, abs=0.01)
    n = rt.cantilever_embedment(ba, fp, FT(H), bp, fa, breaks=[FT(L1)])
    # same pressure model; Das linearises the reversal zone -> D within 3 %, M_max exact
    assert mag(n["D"], "m") == pytest.approx(mag(d["D"], "m"), rel=0.03)
    assert mag(n["M_max"], "kN*m/m") == pytest.approx(mag(d["M_max"], "kN*m/m"), rel=2e-3)
    s = rt.cantilever_embedment(ba, fp, FT(H), method="simplified", breaks=[FT(L1)])
    assert 0.85 < s["D0"].m / n["D"].m < 1.0


def test_anchored_free_earth_closed_form_vs_numeric_root():
    L1, L2, l1 = Q_(3, "m"), Q_(6, "m"), Q_(1.5, "m")
    g, gs_ = Q_(16, "kN/m**3"), Q_(18.5, "kN/m**3")
    d = rt.das_anchored_sand(L1, L2, l1, g, gs_, 30)
    l1f, Hf = mag(L1, "ft"), mag(L1 + L2, "ft")
    lay = [{"thickness": None, "gamma": g, "gamma_sat": gs_, "phi": 30}]
    pb = rt.rankine_side_fn(lay, water_depth=FT(l1f), side="active")
    pf = rt.rankine_side_fn(lay, water_depth=FT(0), side="passive", z_offset=FT(Hf))
    n = rt.anchored_free_earth(lambda z: pb(z) - 62.4 * max(0, z - l1f),
                               lambda z: pf(z) - 62.4 * max(0, z - Hf), FT(Hf), l1, breaks=[FT(l1f)])
    assert mag(n["D"], "ft") == pytest.approx(mag(d["D"], "ft"), rel=1e-6)
    assert mag(n["T"], "lbf/ft") == pytest.approx(mag(d["F_anchor"], "lbf/ft"), rel=1e-6)


def test_tieback_geometry_and_tendon():
    r = rt.tieback_design(Q_(10, "kip/ft"), FT(8), 15, FT(30), FT(5), 30, tau_bond=Q_(25, "psi"),
                          d_hole=Q_(6, "inch"), FS_bond=2.0)
    DL = 80 / math.cos(math.radians(15))
    assert mag(r["DL"], "kip") == pytest.approx(DL)
    assert r["n_strands"] == math.ceil(max(DL / (0.6 * 58.59), 1.33 * DL / (0.8 * 58.59)))
    t = math.tan(math.radians(30))
    s = 25 * t / (math.cos(math.radians(15)) + t * math.sin(math.radians(15)))
    assert mag(r["unbonded_length"], "ft") == pytest.approx(max(s + 6, 15))
    assert mag(r["bond_length_calc"], "ft") == pytest.approx(2 * DL * 1000 / (math.pi * 0.5 * 25 * 144))


def test_basal_heave_two_methods_hand_calc():
    t = rt.basal_heave_terzaghi(FT(20), FT(40), PSF(800), PCF(115))
    B1 = 28.0
    assert t["FS"] == pytest.approx(5.7 * 800 * B1 / (115 * 20 * B1 - 800 * 20))
    b = rt.basal_heave_bjerrum_eide(FT(20), FT(40), PSF(800), PCF(115), L=FT(80))
    assert b["Nc"] == pytest.approx(5 * 1.1 * 1.1) and b["FS"] == pytest.approx(800 * 6.05 / 2300)
    assert 0.5 < t["FS"] / b["FS"] < 2.0


def test_hydraulic_uplift_and_required_drawdown():
    r = rt.hydraulic_uplift([(FT(6), PCF(120))], FT(738), FT(720), FS_required=1.2)
    assert r["FS"] == pytest.approx(720 / (62.4 * 18))
    assert not r["ok"]
    assert mag(r["head_allowable_elev"], "ft") == pytest.approx(720 + 720 / (62.4 * 1.2))


def test_dewatering_thiem_single_vs_superposition():
    k, R, rw = Q_(1e-4, "m/s"), FT(300), FT(0.5)
    Qc = rt.well_flow_confined(k, FT(20), FT(10), R, rw)
    s = rt.drawdown_multiwell(k, [(0, 0, Qc)], (rw, FT(0)), R, b=FT(20))
    assert mag(s, "ft") == pytest.approx(10, rel=1e-9)
    Qu = rt.well_flow_unconfined(k, FT(40), FT(30), R, rw)
    s = rt.drawdown_multiwell(k, [(0, 0, Qu)], (rw, FT(0)), R, H=FT(40))
    assert mag(s, "ft") == pytest.approx(10, rel=1e-9)
    assert mag(rt.sichardt_radius(Q_(5, "m"), Q_(1e-4, "m/s")), "m") == pytest.approx(150)
    assert mag(rt.drawdown_stress_increase(FT(20), FT(8), FT(14)), "psf") == pytest.approx(62.4 * 6)


# =============================================================================================
# compaction QA
# =============================================================================================

def test_zero_air_voids_and_saturation():
    z = gc.zav_dry_density(0.10, 2.65)
    assert mag(z, "lbf/ft**3") == pytest.approx(2.65 * 62.4 / 1.265)
    assert gc.saturation(z, 0.10, 2.65) == pytest.approx(1.0)
    assert mag(gc.dry_density(PCF(140.2), 9.2), "lbf/ft**3") == pytest.approx(128.39, abs=0.01)


def test_proctor_fit_exact_parabola_and_zav_flag():
    w = [6, 8, 10, 12, 14]
    g = [125 - 0.5 * (x - 10.5) ** 2 for x in w]
    r = gc.proctor_fit(w, [PCF(v) for v in g], Gs=2.70)
    assert mag(r["gamma_d_max"], "lbf/ft**3") == pytest.approx(125) and r["w_opt"] == pytest.approx(0.105)
    assert r["points_above_zav"] == []
    r = gc.proctor_fit(w, [PCF(v + 15) for v in g], Gs=2.65)
    assert r["points_above_zav"]        # 140 pcf at 14 % is above the ZAV line


def test_field_test_requires_both_density_and_moisture():
    t = gc.evaluate_test(PCF(123.0), 12.5, PCF(128.4), 9.2, min_pct=95, w_low=-1, w_high=2)
    assert t["density_ok"] and not t["moisture_ok"] and not t["pass"]
    t = gc.evaluate_test(PCF(124.8), 6.1, PCF(118.6), 12.1, min_pct=95, w_low=-1, w_high=2, Gs=2.68)
    assert t["percent_compaction"] == pytest.approx(105.23, abs=0.01)
    assert t["flags"] and not t["pass"]
    s = gc.evaluate_tests([{"id": "a", "gamma_d": PCF(123), "w": 9.0}, {"id": "b", "gamma_d": PCF(121), "w": 9.0}],
                          PCF(128.4), 9.2, min_pct=95, w_low=-1, w_high=2)
    assert s["n_pass"] == 1 and s["n_fail_density"] == 1


def test_test_frequency():
    r = gc.required_tests(area=Q_(18000, "ft**2"), area_per_test=Q_(5000, "ft**2"), n_lifts=6)
    assert r["per_lift"] == 4 and r["total_required"] == 24
    assert gc.lifts_required(FT(3), Q_(12, "inch")) == 3


def test_oversize_correction_d4718():
    r = gc.oversize_correction(PCF(120), 0.10, 20, 2.60)
    k = 2.6 * 62.4
    assert mag(r["gamma_d_max_corr"], "lbf/ft**3") == pytest.approx(100 * 120 * k / (120 * 20 + k * 80))
    assert r["w_opt_corr"] == pytest.approx(0.08)


def test_pwl_tends_to_normal_for_large_n():
    from scipy.stats import norm
    rng = np.random.default_rng(1)
    v = rng.normal(100, 2, 400)
    r = gc.lot_statistics(v, LSL=98)
    assert r["PWL"] == pytest.approx(100 * norm.cdf(r["Q_L"]), abs=0.5)


# =============================================================================================
# excavation (OSHA) and ground improvement
# =============================================================================================

def test_osha_table_b1():
    assert ex.osha_max_slope("A", FT(10))["H_per_V"] == 0.75
    assert ex.osha_max_slope("B", FT(10))["H_per_V"] == 1.0
    assert ex.osha_max_slope("C", FT(10))["angle_deg"] == pytest.approx(33.69, abs=0.01)
    assert ex.osha_max_slope("A", FT(10), short_term=True)["H_per_V"] == 0.5
    with pytest.raises(ValueError):
        ex.osha_max_slope("B", FT(22))
    assert not ex.osha_max_slope("C", FT(8))["benching_allowed"]


def test_pit_volume_prismoidal_vs_slices():
    r = ex.pit_volume(FT(10), FT(20), FT(8), 1.5)
    zs = np.linspace(0, 8, 20001)
    A = (10 + 3 * zs) * (20 + 3 * zs)
    num = np.trapezoid(A, zs) if hasattr(np, "trapezoid") else np.trapz(A, zs)
    assert mag(r["V"], "ft**3") == pytest.approx(num, rel=1e-6)
    assert r["V"].m == pytest.approx(r["closed_form"].m)
    t = ex.trench_section(FT(8), FT(3), 0.75, vertical_lower=FT(3.5))
    assert mag(t["area"], "ft**2") == pytest.approx(3 * 3.5 + (3 + 0.75 * 4.5) * 4.5)


def test_aggregate_pier_gec13():
    r = im.stress_split(PSF(4000), 0.30, 8)
    assert mag(r["sigma_column"], "psf") == pytest.approx(8 * 4000 / (1 + 7 * 0.3))
    assert mag(r["check_q"], "psf") == pytest.approx(4000)
    m = im.max_replacement_ratio(Q_(30, "inch"), FT(1), "triangular")
    assert m["Ra_max"] == pytest.approx(math.pi * 2.5**2 / (2 * math.sqrt(3) * 3.5**2))
    s = im.rap_settlement(PSF(4000), 0.30, 8, Q_(165, "lbf/inch**3"), Q_(0.2, "inch"))
    assert mag(s["s_uz"], "inch") == pytest.approx(8 * 4000 / 3.1 / 144 / 165)
    assert im.piers_for_ratio(0.3, Q_(30, "inch"), Q_(100, "ft**2")) == math.ceil(30 / (math.pi * 2.5**2 / 4))
