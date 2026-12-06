"""ACI 318-19 concrete / spread footing tools (plephys.struct.concrete).

Published worked examples used (cited at each test):
* [ACI-F1] ACI, "Footings Example 1 - Design of a square spread footing of a seven-story
  building", ACI 318 Reinforced Concrete Design Manual (SP-17) example, concrete.org
  /Portals/0/Files/PDF/318-Example-1_RF_R1.pdf (ACI 318-14 clauses).
* [SP-W15-2] StructurePoint, "Reinforced Concrete Spread Footing (Isolated Footing) Analysis and
  Design (ACI 318-14)", Sep 2018, structurepoint.org - hand solution of Wight, Reinforced Concrete
  Mechanics and Design 7th ed., Example 15-2.
* [DLUBAL] Dlubal knowledge base 002062, "Design of a square isolated footing according to ACI
  318-19 / IBC" (RFEM 6 output: one-way Vc by Table 22.5.5.1(c) with lambda_s = 1 per 13.2.6.2,
  two-way vc expressions).
The 318-14 examples check the parts ACI 318-19 did not change (two-way vc with lambda_s = 1,
flexure, As,min, development case 1 and general eq with psi_g = 1, bearing, ldc) and the one-way
2 sqrt(fc') bw d expression, which 318-19 keeps as Table 22.5.5.1(a).
"""

import math

import pytest

from plephys.struct import concrete as c
from plephys.units import Q_, UnitsError, mag

IN, PSI, KIP = "inch", "psi", "kip"


# ------------------------------------------------------------------ factors
def test_lambda_s_eq_22_5_5_1_3_and_si_form():
    assert c.lambda_s(Q_(25.5, IN)) == pytest.approx(math.sqrt(2 / 3.55))
    assert c.lambda_s(Q_(8, IN)) == 1.0 and c.lambda_s(Q_(10, IN)) == pytest.approx(1.0)
    # SI form sqrt(2 / (1 + 0.004 d[mm])) gives the same factor (0.004 is 1/254 rounded)
    assert c.lambda_s(Q_(510, "mm")) == pytest.approx(math.sqrt(2 / (1 + 0.004 * 510)), rel=0.006)
    with pytest.raises(UnitsError):
        c.lambda_s(25.5)


def test_beta1_and_phi_table_21_2_2():
    assert c.beta1(Q_(4000, PSI)) == 0.85 and c.beta1(Q_(5000, PSI)) == pytest.approx(0.80)
    assert c.beta1(Q_(9000, PSI)) == 0.65
    ety = 60 / 29000
    assert c.phi_flexure(ety + 0.003)["phi"] == 0.9  # 318-19 tension-controlled limit
    assert c.phi_flexure(0.004)["phi"] == pytest.approx(0.65 + 0.25 * (0.004 - ety) / 0.003)
    assert c.phi_flexure(0.001)["phi"] == 0.65
    assert c.phi_flexure(0.001, spiral=True)["phi"] == 0.75


# ------------------------------------------------------------------ ACI SP-17 Footings Example 1
def _aci_f1(**kw):
    args = dict(PD=Q_(541, KIP), PL=Q_(194, KIP), qa=Q_(4000, "psf"), c1=Q_(24, IN),
                fc=Q_(4000, PSI), h=Q_(30, IN), B=Q_(12, "ft"), L=Q_(12, "ft"), depth="min",
                Pu=Q_(960, KIP), one_way_method="a", fc_col=Q_(4000, PSI))
    args.update(kw)
    return c.design_spread_footing(**args)


def test_aci_f1_area_from_service_dead_load():
    # [ACI-F1] Step 3: D / qall,D = 541 / 4 = 135 ft^2 -> 12 ft x 12 ft (footing weight ignored)
    r = c.design_spread_footing(Q_(541, KIP), Q_(0, KIP), Q_(4000, "psf"), Q_(24, IN), Q_(4000, PSI),
                                gamma_c=Q_(0, "pcf_f"), h=Q_(30, IN), round_to=Q_(12, IN))
    assert mag(r["service"]["A_req"], "ft**2") == pytest.approx(135.25)
    assert mag(r["B"], "ft") == 12 and mag(r["L"], "ft") == 12


def test_aci_f1_shear_checks():
    r = _aci_f1()
    # Step 4: qu = 960 / 144 = 6.7 ksf (rounded in the source)
    assert mag(r["factored"]["qu"], "ksf") == pytest.approx(6.67, abs=0.01)
    # Step 5: d = 25.5 in, Vu = 231 kip, phi Vc = 0.75 (2) sqrt(4000) (144)(25.5) = 348 kip
    ld = r["long_direction"]
    assert mag(ld["d"], IN) == 25.5
    assert mag(ld["Vu_one_way"], KIP) == pytest.approx(231, rel=0.01)
    assert mag(ld["phiVc_one_way"], KIP) == pytest.approx(348, rel=0.003)
    # Step 6: bo = 198 in, vc = 4 sqrt(fc') = 253 psi governs, phi Vc = 958 kip, Vu = 851 kip
    tw = r["two_way"]
    assert mag(tw["bo"], IN) == 198
    assert mag(tw["phi_vc"], PSI) / 0.75 == pytest.approx(253, abs=0.5)
    assert tw["governs"] == "Table 22.6.5.2(a)"
    assert mag(tw["phiVc"], KIP) == pytest.approx(958, rel=0.002)
    assert mag(tw["Vu"], KIP) == pytest.approx(851, rel=0.01)


def test_aci_f1_two_way_expressions_direct():
    t = c.two_way_shear_vc(Q_(4000, PSI), Q_(24, IN), Q_(24, IN), Q_(25.5, IN), neglect_size_effect=True)
    # [ACI-F1] Step 6: (a) 253, (b) 379.5, (c) 452 psi
    assert mag(t["vc_a"], PSI) == pytest.approx(253, abs=0.5)
    assert mag(t["vc_b"], PSI) == pytest.approx(379.5, abs=0.5)
    assert mag(t["vc_c"], PSI) == pytest.approx(452, abs=1.0)
    # ACI 318-19 without the 13.2.6.2 exemption: every expression times lambda_s(25.5) = 0.751
    t19 = c.two_way_shear_vc(Q_(4000, PSI), Q_(24, IN), Q_(24, IN), Q_(25.5, IN))
    assert mag(t19["vc"], PSI) == pytest.approx(253 * math.sqrt(2 / 3.55), abs=0.5)


def test_aci_f1_flexure_and_min_steel():
    r = _aci_f1()
    ld = r["long_direction"]
    # Step 7: Mu = 6.7 (5)^2 (12) / 2 = 1005 ft-kip (with unrounded qu 6.667: 1000)
    assert mag(ld["Mu"], "kip*ft") == pytest.approx(1005, rel=0.006)
    # As = 8.91 in^2 in the source, whose stress block used 5 ksi instead of the stated
    # 4 ksi (a = 0.1 As); with 4 ksi and Mu = 1005 the same equation gives 8.95 in^2.
    fl = c.required_flexural_steel(Q_(1005, "kip*ft"), Q_(144, IN), Q_(25.5, IN), Q_(4000, PSI),
                                   Q_(60, "ksi"), h=Q_(30, IN))
    assert mag(fl["As_req"], "inch**2") == pytest.approx(8.95, abs=0.01)
    fl5 = c.required_flexural_steel(Q_(1005, "kip*ft"), Q_(144, IN), Q_(25.5, IN), Q_(5000, PSI),
                                    Q_(60, "ksi"))
    assert mag(fl5["As_req"], "inch**2") == pytest.approx(8.91, abs=0.01)
    # As,min = 0.0018 (144)(30) = 7.8 in^2
    assert mag(fl["As_min"], "inch**2") == pytest.approx(7.78, abs=0.01)
    assert fl["classification"] == "tension-controlled"


def test_aci_f1_bearing_and_dowel_development():
    # Step 8: A2/A1 = 36 -> sqrt capped at 2: phi Bn = 0.65 (2)(0.85)(4)(576) = 2546 kip
    b = c.bearing_strength(Q_(4000, PSI), Q_(576, "inch**2"), Q_(144.0**2, "inch**2"))
    assert b["sqrt_A2_A1"] == 2.0 and mag(b["phiBn"], KIP) == pytest.approx(2546, abs=1)
    t = _aci_f1()["transfer"]
    assert mag(t["As_dowel_min"], "inch**2") == pytest.approx(2.88)  # 0.005 Ag
    # ldc for No. 6 dowels: 0.02 fy db / sqrt(fc') = 14.3 in; 0.0003 fy db = 13.5 in
    ldc = c.development_length_compression(Q_(0.75, IN), Q_(60, "ksi"), Q_(4000, PSI))
    assert mag(ldc["ldc_a"], IN) == pytest.approx(14.2, abs=0.05)
    assert mag(ldc["ldc_b"], IN) == pytest.approx(13.5)
    assert mag(ldc["ldc"], IN) == pytest.approx(14.2, abs=0.05)


def test_aci_f1_development_general_equation():
    # Step 9: ld = 3/40 fy / sqrt(fc') / 2.5 db = 28.5 db for No. 8 ((cb + Ktr)/db capped at 2.5)
    r = c.development_length_tension(Q_(1.0, IN), Q_(60, "ksi"), Q_(4000, PSI), method="general",
                                     cb=Q_(3.5, IN))
    assert r["ld_over_db"] == pytest.approx(28.5, abs=0.05) and r["psi_s"] == 1.0
    # No. 6 and smaller get psi_s = 0.8 in the general equation
    r6 = c.development_length_tension(Q_(0.75, IN), Q_(60, "ksi"), Q_(4000, PSI), method="general",
                                      cb=Q_(3.5, IN))
    assert r6["ld_over_db"] == pytest.approx(28.46 * 0.8, abs=0.05)


# ------------------------------------------------------------------ Wight Ex 15-2 / StructurePoint
def _wight(**kw):
    # fill 6 in @ 120 pcf (60 psf) + slab 6 in @ 150 pcf (75 psf) + floor load 100 psf = 235 psf
    args = dict(PD=Q_(400, KIP), PL=Q_(270, KIP), qa=Q_(6000, "psf"), c1=Q_(18, IN),
                fc=Q_(3000, PSI), overburden=Q_(235, "psf"), h=Q_(32, IN), B=Q_(11.17, "ft"),
                L=Q_(11.17, "ft"), depth="average", one_way_method="a", fc_col=Q_(5000, PSI))
    args.update(kw)
    return c.design_spread_footing(**args)


def test_wight_15_2_service_sizing():
    r = _wight()
    # qn = 6000 - (32/12)150 - 235 = 5365 psf (source rounds to 5370); A = 670/5.37 = 125 ft^2
    assert mag(r["service"]["q_net_allow"], "psf") == pytest.approx(5370, abs=6)
    assert mag(r["service"]["A_req"], "ft**2") == pytest.approx(125, abs=0.2)
    # free sizing (1 in rounding) gives the next inch above sqrt(124.9) ft = 134.1 in
    free = c.design_spread_footing(Q_(400, KIP), Q_(270, KIP), Q_(6000, "psf"), Q_(18, IN),
                                   Q_(3000, PSI), overburden=Q_(235, "psf"), h=Q_(32, IN))
    assert mag(free["B"], IN) == 135 and free["service"]["bearing_ok"]


def test_wight_15_2_factored_shear_flexure():
    r = _wight()
    assert mag(r["factored"]["Pu"], KIP) == 912 and r["factored"]["combination"] == "1.2D + 1.6L"
    assert mag(r["factored"]["qu"], "ksf") == pytest.approx(7.31, abs=0.005)
    tw = r["two_way"]
    assert mag(tw["d"], IN) == 28 and mag(tw["bo"], IN) == 184
    assert mag(tw["Vu"], KIP) == pytest.approx(805, abs=1)
    assert mag(tw["vu"], PSI) == pytest.approx(156, abs=0.5)
    assert mag(tw["phi_vc"], PSI) == pytest.approx(164, abs=0.5)
    ld = r["long_direction"]
    assert mag(ld["Vu_one_way"], KIP) == pytest.approx(204, abs=0.5)
    assert mag(ld["phiVc_one_way"], KIP) == pytest.approx(308, abs=0.5)
    assert mag(ld["Mu"], "kip*ft") == pytest.approx(954, abs=0.5)
    assert mag(ld["As_req"], "inch**2") == pytest.approx(7.76, abs=0.01)
    assert mag(ld["As_min"], "inch**2") == pytest.approx(7.72, abs=0.01)
    assert ld["eps_t"] == pytest.approx(0.049, abs=0.001)
    # second method: phi Mn of the required steel equals Mu
    fs = c.flexural_strength(ld["As_req"], Q_(11.17 * 12, IN), Q_(28, IN), Q_(3000, PSI), Q_(60, "ksi"))
    assert mag(fs["phiMn"], "kip*ft") == pytest.approx(mag(ld["Mu"], "kip*ft"), rel=1e-6)
    assert mag(fs["a"], IN) == pytest.approx(1.36, abs=0.01)
    assert mag(fs["c"], IN) == pytest.approx(1.60, abs=0.01)


def test_wight_15_2_development_and_transfer():
    r = _wight()
    ld = r["long_direction"]
    # Table 25.4.2.3 case 1, No. 8: fy / (20 sqrt(3000)) db = 54.8 in; available 55 in
    assert mag(ld["ld"], IN) == pytest.approx(54.8, abs=0.05)
    assert mag(ld["ld_available"], IN) == pytest.approx(55.0, abs=0.05) and ld["development_ok"]
    t = r["transfer"]
    assert mag(t["phiBn_footing"], KIP) == pytest.approx(1070, rel=0.005)
    assert mag(t["phiBn_column"], KIP) == pytest.approx(895, abs=0.5)
    assert mag(t["As_dowel_strength"], "inch**2") == pytest.approx(0.44, abs=0.01)
    assert mag(t["As_dowel"], "inch**2") == pytest.approx(1.62)


def test_wight_footing_under_318_19_one_way_needs_more_depth():
    # Same footing with ACI 318-19 Table 22.5.5.1(c) (no stirrups, lambda_s neglected per
    # 13.2.6.2): rho_w = 7.9/(134 x 28) = 0.0021 -> vc = 8 rho^(1/3) sqrt(fc') = 56 psi
    r = _wight(one_way_method="c")
    ld = r["long_direction"]
    vc = 8 * ld["rho_w"] ** (1 / 3) * math.sqrt(3000)
    assert mag(ld["phiVc_one_way"], KIP) == pytest.approx(0.75 * vc * 134.04 * 28 / 1000, rel=1e-6)
    assert not ld["one_way_ok"] and not r["strength_ok"]
    # the thickness search finds the least passing h; one inch less fails
    best = c.design_spread_footing(Q_(400, KIP), Q_(270, KIP), Q_(6000, "psf"), Q_(18, IN),
                                   Q_(3000, PSI), overburden=Q_(235, "psf"))
    h = mag(best["h"], IN)
    assert best["strength_ok"] and h > 32
    thinner = c.design_spread_footing(Q_(400, KIP), Q_(270, KIP), Q_(6000, "psf"), Q_(18, IN),
                                      Q_(3000, PSI), overburden=Q_(235, "psf"), h=Q_(h - 1, IN))
    assert not thinner["strength_ok"]


# ------------------------------------------------------------------ ACI 318-19 Dlubal example
def test_dlubal_318_19_one_way_expression_c():
    # [DLUBAL] 6 ft footing, d = 18.881 in, fc' = 4000 psi, As = 3.16 in^2 -> rho_w = 0.23 %,
    # lambda_s = 1 (13.2.6.2): Vc = 91.093 kip
    rho = 3.16 / (72 * 18.881)
    r = c.one_way_shear_vc(Q_(4000, PSI), Q_(72, IN), Q_(18.881, IN), rho, neglect_size_effect=True)
    assert mag(r["Vc"], KIP) == pytest.approx(91.093, rel=5e-4)  # source rounds rho/inputs
    assert r["expression"] == "Table 22.5.5.1(c)"
    # without the exemption the size effect is 1.0 anyway below d = 10 in, < 1 above
    r2 = c.one_way_shear_vc(Q_(4000, PSI), Q_(72, IN), Q_(18.881, IN), rho)
    assert r2["lambda_s"] == pytest.approx(math.sqrt(2 / 2.8881))
    # 5 lambda sqrt(fc') cap (22.5.5.1.1)
    hi = c.one_way_shear_vc(Q_(4000, PSI), Q_(12, IN), Q_(8, IN), 0.5, neglect_size_effect=True)
    assert hi["capped_at_5_sqrt_fc"] and mag(hi["vc"], PSI) == pytest.approx(5 * math.sqrt(4000))


def test_dlubal_318_19_two_way_vc():
    # [DLUBAL] 12 in column: vc = min(36.429, 54.644, ...) ksf = 4 sqrt(fc') and 6 sqrt(fc')
    t = c.two_way_shear_vc(Q_(4000, PSI), Q_(12, IN), Q_(12, IN), Q_(18.881, IN), neglect_size_effect=True)
    assert mag(t["vc_a"], "ksf") == pytest.approx(36.429, abs=0.01)
    assert mag(t["vc_b"], "ksf") == pytest.approx(54.644, abs=0.01)


# ------------------------------------------------------------------ hand calcs / edge cases
def test_punching_perimeters_and_alpha_s():
    e = c.punching_perimeter(Q_(16, IN), Q_(20, IN), Q_(10, IN), "edge")
    assert mag(e["bo"], IN) == 2 * 21 + 30 and e["alpha_s"] == 30
    k = c.punching_perimeter(Q_(16, IN), Q_(20, IN), Q_(10, IN), "corner")
    assert mag(k["bo"], IN) == 21 + 25 and k["alpha_s"] == 20
    # rectangular column: beta = 3 makes (b) govern: (2 + 4/3) sqrt(fc') < 4 sqrt(fc')
    t = c.two_way_shear_vc(Q_(4000, PSI), Q_(12, IN), Q_(36, IN), Q_(8, IN), neglect_size_effect=True)
    assert t["governs"] == "Table 22.6.5.2(b)" and t["beta"] == 3
    # corner column, large d/bo: (c) with alpha_s = 20
    t = c.two_way_shear_vc(Q_(4000, PSI), Q_(12, IN), Q_(12, IN), Q_(8, IN), "corner", neglect_size_effect=True)
    assert mag(t["vc_c"], PSI) == pytest.approx((2 + 20 * 8 / 32) * math.sqrt(4000))


def test_development_simplified_cases_and_factors():
    base = dict(db=Q_(0.75, IN), fy=Q_(60, "ksi"), fc=Q_(4000, PSI), clear_cover=Q_(2, IN))
    c1 = c.development_length_tension(**base, clear_spacing=Q_(2, IN))
    assert c1["case1"] and mag(c1["ld"], IN) == pytest.approx(60000 / (25 * math.sqrt(4000)) * 0.75)
    oth = c.development_length_tension(**base, clear_spacing=Q_(1, IN))
    assert not oth["case1"]
    assert mag(oth["ld"], IN) == pytest.approx(3 / 50 * 60000 / math.sqrt(4000) * 0.75)
    top = c.development_length_tension(**base, clear_spacing=Q_(2, IN), top_bar=True, epoxy=True)
    assert top["psi_t"] * top["psi_e"] > 1.7  # product capped at 1.7
    assert mag(top["ld"], IN) == pytest.approx(mag(c1["ld"], IN) * 1.7)
    g80 = c.development_length_tension(Q_(0.75, IN), Q_(80, "ksi"), Q_(4000, PSI),
                                       clear_cover=Q_(2, IN), clear_spacing=Q_(2, IN))
    assert g80["psi_g"] == 1.15 and g80["needs_Ktr_check_25_4_2_2"]
    small = c.development_length_tension(Q_(0.375, IN), Q_(60, "ksi"), Q_(8000, PSI),
                                         clear_cover=Q_(2, IN), clear_spacing=Q_(3, IN))
    assert mag(small["ld"], IN) == 12.0  # 25.4.2.1 minimum


def test_min_steel_table_24_4_3_2():
    assert c.min_flexural_steel(Q_(12, IN), Q_(10, IN), Q_(40, "ksi"))["rho_min"] == 0.0020
    assert c.min_flexural_steel(Q_(12, IN), Q_(10, IN), Q_(80, "ksi"))["rho_min"] == pytest.approx(0.0014)
    r = c.min_flexural_steel(Q_(12, IN), Q_(40, IN))
    assert r["rho_min"] == 0.0018 and mag(r["s_max"], IN) == 18


def test_rectangular_footing_band_and_two_directions():
    r = c.design_spread_footing(Q_(200, KIP), Q_(100, KIP), Q_(4000, "psf"), Q_(16, IN), Q_(4000, PSI),
                                h=Q_(24, IN), B=Q_(8, "ft"))
    beta = mag(r["L"], "ft") / 8
    assert r["short_band"]["gamma_s"] == pytest.approx(2 / (beta + 1))
    # long bars sit lower: larger d
    assert mag(r["long_direction"]["d"], IN) - mag(r["short_direction"]["d"], IN) == pytest.approx(1.0)
    assert r["service"]["bearing_ok"]
    with pytest.raises(ValueError):
        c.design_spread_footing(Q_(200, KIP), Q_(100, KIP), Q_(4000, "psf"), Q_(16, IN),
                                Q_(4000, PSI), L=Q_(10, "ft"))
