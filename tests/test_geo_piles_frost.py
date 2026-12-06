"""Frost depth, multiple-wedge sliding, log-spiral passive pressure, piles (axial, lateral, groups).

Validation is by closed-form reproduction of the published equations (TM 5-852-6 / UFC 3-130-01
modified Berggren and Kersten; EM 1110-2-2100 / EM 1110-2-2502 wedge method; FHWA-NHI-16-009 /
Das PFE pile equations; Broms 1964) and by an independent second method for each:
- modified Berggren vs a finite-difference enthalpy solution of the Neumann problem;
- multiple-wedge FS vs the Rankine closed form and the infinite-slope block;
- log-spiral Kp vs Rankine (delta = 0) and bracketed by Lancellotta (lower bound) and Coulomb;
- Broms closed forms vs direct statics of the assumed resistance distributions.
"""

import math

import numpy as np
import pytest
from scipy.optimize import brentq, fsolve

from plephys.geo import frost as fr
from plephys.geo import passive as pv
from plephys.geo import piles as pl
from plephys.geo import retention as rt
from plephys.geo import stability as st
from plephys.units import Q_, UnitsError, mag

FI = lambda v: Q_(v, "delta_degF*day")


# ================================ frost ==========================================================

def test_kersten_coarse_and_fine_hand_values():
    p = fr.soil_thermal_properties(Q_(120, "pcf_f"), 10, "coarse")
    ku = (0.7 * 1.0 + 0.4) * 10 ** 1.2 / 12
    kf = (0.076 * 10 ** 1.56 + 0.032 * 10 ** 1.752 * 10) / 12
    assert mag(p["ku"], fr.K_UNIT) == pytest.approx(ku, rel=1e-9)
    assert mag(p["kf"], fr.K_UNIT) == pytest.approx(kf, rel=1e-9)
    assert mag(p["L"], fr.L_UNIT) == pytest.approx(144 * 120 * 0.10)
    assert mag(p["Cu"], fr.C_UNIT) == pytest.approx(120 * 0.27)
    assert mag(p["Cf"], fr.C_UNIT) == pytest.approx(120 * 0.22)
    f = fr.soil_thermal_properties(Q_(100, "pcf_f"), 0.20, "fine")  # fraction accepted
    assert mag(f["ku"], fr.K_UNIT) == pytest.approx((0.9 * math.log10(20) - 0.2) * 10 / 12)


def test_lambda_limits_and_monotonic():
    assert fr.berggren_lambda(0.0, 1e-6) == pytest.approx(1.0, abs=1e-3)
    assert fr.berggren_lambda(0, 0.5) > fr.berggren_lambda(1, 0.5) > fr.berggren_lambda(2, 0.5)
    assert fr.berggren_lambda(0, 0.1) > fr.berggren_lambda(0, 1.0)


def test_stefan_single_layer():
    X = fr.stefan_depth(FI(1000), Q_(1.0, fr.K_UNIT), Q_(2000, fr.L_UNIT))
    assert mag(X, "ft") == pytest.approx(math.sqrt(48 * 1000 / 2000))


def test_modified_berggren_vs_enthalpy_fd():
    p = fr.soil_thermal_properties(Q_(120, "pcf_f"), 10, "coarse")
    r = fr.modified_berggren(FI(1500), 0.9, gamma_d=Q_(120, "pcf_f"), w=10, MAT=Q_(40, "degF"),
                             season_days=120)
    fd = fr.neumann_enthalpy_check(FI(1500), 120, Q_(40, "degF"), p["k_avg"], p["C_avg"],
                                   p["L"], n_factor=0.9)
    assert mag(r["X"], "ft") == pytest.approx(mag(fd["X"], "ft"), rel=0.02)
    assert r["lambda"] < 1


def test_multilayer_identical_layers_equals_single():
    kw = dict(gamma_d=Q_(115, "pcf_f"), w=12)
    one = fr.modified_berggren(FI(2000), 0.8, MAT=Q_(42, "degF"), season_days=130, **kw)
    two = fr.modified_berggren_multilayer(FI(2000), [dict(thickness=Q_(1.5, "ft"), **kw),
                                                     dict(thickness=Q_(3, "ft"), **kw),
                                                     dict(thickness=Q_(50, "ft"), **kw)],
                                          0.8, MAT=Q_(42, "degF"), season_days=130)
    assert mag(two["X"], "ft") == pytest.approx(mag(one["X"], "ft"), rel=1e-6)
    # given lambda
    g = fr.modified_berggren_multilayer(FI(2000), [dict(thickness=Q_(50, "ft"), **kw)], 0.8, lam=0.8)
    assert mag(g["X"], "ft") == pytest.approx(0.8 * mag(one["X_stefan"], "ft"), rel=1e-9)


def test_multilayer_two_materials_hand():
    # layer 1 fully frozen then layer 2 partial; lambda given = 1 (Stefan multilayer)
    k1, L1, d1, k2, L2 = 2.0, 1000.0, 2.0, 1.0, 3000.0
    nF = 1000.0
    lay = [dict(thickness=Q_(d1, "ft"), k=Q_(k1, fr.K_UNIT), L=Q_(L1, fr.L_UNIT)),
           dict(thickness=Q_(99, "ft"), k=Q_(k2, fr.K_UNIT), L=Q_(L2, fr.L_UNIT))]
    r = fr.modified_berggren_multilayer(FI(nF), lay, lam=1.0)
    x = mag(r["X"], "ft") - d1
    lhs = L1 * d1 * (d1 / (2 * k1)) + L2 * x * (d1 / k1 + x / (2 * k2))
    assert lhs / 24 == pytest.approx(nF, rel=1e-9)


def test_freezing_index_from_daily_temps():
    # 100 days at 22 degF inside a warm year -> F = 1000 degF-days, season 100 d
    t = [50.0] * 100 + [22.0] * 100 + [50.0] * 100
    r = fr.freezing_index(Q_(np.array(t), "degF"))
    assert mag(r["freezing_index"], "delta_degF*day") == pytest.approx(1000)
    assert r["season_days"] == 100
    d = fr.design_freezing_index([FI(v) for v in [500, 900, 1200, 800, 1100, 700]])
    assert mag(d["design_freezing_index"], "delta_degF*day") == pytest.approx((1200 + 1100 + 900) / 3)


def test_freezing_index_offset_trap_refused():
    with pytest.raises(UnitsError):
        fr.stefan_depth("1000 degF*day", Q_(1.0, fr.K_UNIT), Q_(2000, fr.L_UNIT))
    with pytest.raises(UnitsError):
        fr.stefan_depth(1000, Q_(1.0, fr.K_UNIT), Q_(2000, fr.L_UNIT))


# ================================ multiple-wedge sliding =========================================

def test_single_plane_horizontal_formula():
    r = st.single_plane_sliding_fs(Q_(100, "kip"), Q_(30, "kip"), U=Q_(20, "kip"), L=Q_(10, "ft"),
                                   c=Q_(200, "psf"), phi=30)
    assert r["FS"] == pytest.approx((80000 * math.tan(math.radians(30)) + 2000) / 30000, rel=1e-9)


@pytest.mark.parametrize("beta,phi,c", [(20, 30, 0.0), (25, 35, 0.0), (20, 30, 150.0)])
def test_block_on_inclined_plane(beta, phi, c):
    W, L = 10000.0, 20.0
    r = st.multi_wedge_fs([{"V": Q_(W, "lbf/ft"), "L": Q_(L, "ft"), "c": Q_(c, "psf"),
                            "phi": phi, "alpha": -beta}])
    b = math.radians(beta)
    exp = (W * math.cos(b) * math.tan(math.radians(phi)) + c * L) / (W * math.sin(b))
    assert r["FS"] == pytest.approx(exp, rel=1e-9)


def test_three_wedge_vs_rankine_closed_form():
    # wall on a sand base: driving wedge (height Ha), structure wedge, resisting wedge (height Hp)
    phi, g, Ha, Hp, Vs, B = 30.0, 120.0, 12.0, 4.0, 30000.0, 10.0

    def rankine_residual(F):
        pd = math.atan(math.tan(math.radians(phi)) / F)
        Ka = math.tan(math.pi / 4 - pd / 2) ** 2
        Kp = math.tan(math.pi / 4 + pd / 2) ** 2
        return Vs * math.tan(pd) + 0.5 * Kp * g * Hp ** 2 - 0.5 * Ka * g * Ha ** 2

    F_ref = brentq(rankine_residual, 0.2, 20)
    F = F_ref
    for _ in range(30):  # wedge angles depend on FS: iterate
        aa = st.critical_wedge_angle(phi, F, "driving")
        ap = st.critical_wedge_angle(phi, F, "resisting")
        w = [st.soil_wedge(Q_(Ha, "ft"), aa, Q_(g, "pcf_f"), phi=phi),
             {"V": Q_(Vs, "lbf/ft"), "L": Q_(B, "ft"), "phi": phi, "alpha": 0, "label": "wall"},
             st.soil_wedge(Q_(Hp, "ft"), ap, Q_(g, "pcf_f"), phi=phi)]
        F = st.multi_wedge_fs(w, FS_required=1.5)["FS"]
    assert F == pytest.approx(F_ref, rel=1e-6)
    r = st.multi_wedge_fs(w, FS_required=1.5)
    assert r["ok"] == (F >= 1.5)


# ================================ log-spiral Kp ==================================================

@pytest.mark.parametrize("phi", [25, 30, 35, 40])
def test_logspiral_delta0_is_rankine(phi):
    assert pv.logspiral_kp(phi, 0) == pytest.approx(rt.rankine_kp(phi), rel=2e-3)
    assert pv.lancellotta_kp(phi, 0)["Kp"] == pytest.approx(rt.rankine_kp(phi), rel=1e-9)


@pytest.mark.parametrize("phi,ratio", [(25, 0.5), (30, 2 / 3), (30, 1.0), (35, 0.5), (40, 2 / 3)])
def test_logspiral_bracketed(phi, ratio):
    d = phi * ratio
    ls = pv.logspiral_kp(phi, d)
    lan = pv.lancellotta_kp(phi, d)["Kp"]
    co = rt.coulomb_kp(phi, d)
    assert lan <= ls <= co
    # Coulomb unconservative by > 10 % once delta > phi/2 (motivation of log-spiral values)
    if ratio > 0.6:
        assert co > 1.1 * ls


def test_caquot_kerisel_reduction():
    assert pv.caquot_kerisel_kp(6.5, 0.746)["Kp"] == pytest.approx(4.849)


# ================================ piles: axial ===================================================

@pytest.mark.parametrize("psi,a", [(0.25, 1.0), (0.5, 0.5 / math.sqrt(0.5)), (1.0, 0.5),
                                   (4.0, 0.5 * 4 ** -0.25)])
def test_alpha_api(psi, a):
    assert pl.alpha_api(psi) == pytest.approx(a)


def test_alpha_layered_hand():
    # two clay layers, alpha given, toe Nc = 9 (Das PFE alpha method form)
    lay = [dict(thickness=Q_(20, "ft"), gamma=Q_(115, "pcf_f"), method="alpha", su=Q_(800, "psf"), alpha=0.9),
           dict(thickness=Q_(40, "ft"), gamma=Q_(120, "pcf_f"), method="alpha", su=Q_(1500, "psf"), alpha=0.7)]
    r = pl.pile_axial_capacity(lay, Q_(50, "ft"), Q_(4 * 14 / 12, "ft"), Q_((14 / 12) ** 2, "ft**2"),
                               toe={"method": "clay", "su": Q_(1500, "psf")}, FS=3)
    p = 4 * 14 / 12
    Qs = 0.9 * 800 * p * 20 + 0.7 * 1500 * p * 30
    Qp = 9 * 1500 * (14 / 12) ** 2
    assert mag(r["Qs"], "lbf") == pytest.approx(Qs, rel=1e-9)
    assert mag(r["Qp"], "lbf") == pytest.approx(Qp, rel=1e-9)
    assert mag(r["Qallow"], "lbf") == pytest.approx((Qs + Qp) / 3, rel=1e-9)


def test_beta_uniform_sand_with_water_hand():
    # sigma'v linear in each zone -> midpoint rule exact
    g, gs, zw, L, beta = 110.0, 125.0, 10.0, 40.0, 0.35
    lay = [dict(thickness=Q_(10, "ft"), gamma=Q_(g, "pcf_f"), method="beta", beta=beta),
           dict(thickness=Q_(60, "ft"), gamma=Q_(gs, "pcf_f"), method="beta", beta=beta)]
    r = pl.pile_axial_capacity(lay, Q_(L, "ft"), Q_(1, "ft"), Q_(0.1, "ft**2"), water_depth=Q_(zw, "ft"),
                               toe={"method": "beta_toe", "Nt": 30})
    sv10 = g * 10
    svL = sv10 + (gs - 62.4) * 30
    Qs = beta * (0.5 * sv10 * 10 + 0.5 * (sv10 + svL) * 30)
    assert mag(r["Qs"], "lbf") == pytest.approx(Qs, rel=1e-9)
    assert mag(r["sigma_v_toe"], "psf") == pytest.approx(svL)
    assert mag(r["Qp"], "lbf") == pytest.approx(30 * svL * 0.1)


def test_beta_coefficient_burland():
    b = pl.beta_coefficient(30, OCR=4)
    assert b["beta"] == pytest.approx(0.5 * 2 * math.tan(math.radians(30)))


def test_nordlund_side_and_toe_hand():
    fs = pl.nordlund_unit_side(Q_(1000, "psf"), 32, K_delta=1.5, C_F=0.9, delta_over_phi=0.8)
    assert mag(fs, "psf") == pytest.approx(1.5 * 0.9 * 1000 * math.sin(math.radians(25.6)))
    t = pl.toe_sand_nordlund(Q_(3000, "psf"), Q_(1, "ft**2"), alpha_t=0.7, Nq_prime=40,
                             q_limit=Q_(60, "ksf"))
    assert mag(t["Qp"], "kip") == pytest.approx(60.0) and t["limited_by_qL"]


def test_meyerhof_spt():
    t = pl.meyerhof_spt_toe(20, Q_(10, "ft"), Q_(1, "ft"), Q_(1, "ft**2"))
    assert mag(t["q_t"], "ksf") == pytest.approx(min(0.8 * 20 * 10, 160))
    assert mag(pl.meyerhof_spt_side(20), "tsf" if False else "ton_force/ft**2") == pytest.approx(0.4)
    assert mag(pl.meyerhof_spt_side(80), "ton_force/ft**2") == pytest.approx(1.0)


# ================================ piles: Broms lateral ===========================================

def test_broms_sand_free_short_vs_statics():
    D, L, g, phi, e = 1.0, 8.0, 115.0, 32.0, 2.0
    r = pl.broms_cohesionless(Q_(D, "ft"), Q_(L, "ft"), Q_(g, "pcf_f"), phi, Q_(1e9, "lbf*ft"),
                              e=Q_(e, "ft"))
    kp = math.tan(math.radians(45 + phi / 2)) ** 2
    # statics: pressure 3 Kp g z D over L, toe reaction F; moments about the toe
    Hu = (3 * kp * g * D * L ** 3 / 6) / (e + L)
    assert r["mode"] == "short"
    assert mag(r["Hu"], "lbf") == pytest.approx(Hu, rel=1e-9)


def test_broms_sand_long_free_and_fixed():
    D, g, phi, My = 1.0, 115.0, 32.0, 50000.0
    kp = math.tan(math.radians(45 + phi / 2)) ** 2
    r = pl.broms_cohesionless(Q_(D, "ft"), Q_(60, "ft"), Q_(g, "pcf_f"), phi, Q_(My, "lbf*ft"))
    H = mag(r["Hu"], "lbf")
    assert r["mode"] == "long"
    # max moment at zero shear: 1.5 Kp g D f^2 = H, M = H f - 0.5 Kp g D f^3 = My
    f = math.sqrt(H / (1.5 * kp * g * D))
    # exact coefficient (2/3) sqrt(2/3) = 0.5443; Broms rounds it to 0.54
    assert H * f - 0.5 * kp * g * D * f ** 3 == pytest.approx(My, rel=1e-2)
    rf = pl.broms_cohesionless(Q_(D, "ft"), Q_(60, "ft"), Q_(g, "pcf_f"), phi, Q_(My, "lbf*ft"),
                               head="fixed")
    assert mag(rf["Hu"], "lbf") > H


def test_broms_clay_free_short_vs_rigid_rotation_statics():
    D, L, cu, e = 1.5, 12.0, 1000.0, 1.0
    r = pl.broms_cohesive(Q_(D, "ft"), Q_(L, "ft"), Q_(cu, "psf"), Q_(1e9, "lbf*ft"), e=Q_(e, "ft"))
    k = 9 * cu * D

    def eqs(v):
        H, zr = v
        f1 = k * (zr - 1.5 * D) - k * (L - zr) - H
        m_fwd = k * (((zr + e) ** 2 - (1.5 * D + e) ** 2) / 2)
        m_back = k * (((L + e) ** 2 - (zr + e) ** 2) / 2)
        return [f1, m_fwd - m_back]

    H, zr = fsolve(eqs, [k, 0.7 * L])
    assert r["mode"] == "short"
    assert mag(r["Hu"], "lbf") == pytest.approx(H, rel=1e-6)


def test_broms_clay_fixed_modes():
    D, cu = 1.0, 800.0
    short = pl.broms_cohesive(Q_(D, "ft"), Q_(6, "ft"), Q_(cu, "psf"), Q_(1e9, "lbf*ft"), head="fixed")
    assert mag(short["Hu"], "lbf") == pytest.approx(9 * cu * D * (6 - 1.5 * D))
    lng = pl.broms_cohesive(Q_(D, "ft"), Q_(80, "ft"), Q_(cu, "psf"), Q_(40000, "lbf*ft"), head="fixed")
    H = mag(lng["Hu"], "lbf")
    f = H / (9 * cu * D)
    assert lng["mode"] == "long" and H * (1.5 * D + 0.5 * f) == pytest.approx(80000, rel=1e-6)


# ================================ groups =========================================================

def test_converse_labarre_hand():
    r = pl.converse_labarre(3, 4, Q_(16, "inch"), Q_(48, "inch"))
    th = math.degrees(math.atan(1 / 3))
    assert r["eta"] == pytest.approx(1 - th * (2 * 4 + 3 * 3) / (90 * 12))


def test_perimeter_efficiency_hand():
    r = pl.group_efficiency_perimeter(3, 4, Q_(1, "ft"), Q_(3, "ft"))
    assert r["eta"] == pytest.approx((2 * 5 * 3 + 4) / (math.pi * 12))


def test_block_clay_and_group_governs():
    b = pl.block_capacity_clay(Q_(14, "ft"), Q_(10, "ft"), Q_(40, "ft"), Q_(2000, "psf"),
                               [{"thickness": Q_(15, "ft"), "cu": Q_(1000, "psf")},
                                {"thickness": Q_(50, "ft"), "cu": Q_(1500, "psf")}])
    Nc = min(5 * (1 + 0.2 * 40 / 10) * (1 + 0.2 * 10 / 14), 9)
    exp = 14 * 10 * 2000 * Nc + 2 * 24 * (1000 * 15 + 1500 * 25)
    assert mag(b["Qg_block"], "lbf") == pytest.approx(exp)
    g = pl.group_capacity(12, Q_(150, "kip"), 1.0, b["Qg_block"])
    assert g["governs"] == ("block" if exp < 12 * 150000 else "individual")
