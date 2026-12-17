"""Structural tools: ASCE 7 snow / wind / seismic, diaphragm analysis, walls, deck.

Published values used (cited at each test):
* ASCE 7-16 Table 26.10-1 (Kz) and Table 26.9-1 (Ke) tabulated values.
* DIAPH-MT verification example VE-1 (EOR-NDDC-A2-S01 Rev 2, sec. 9.8) - published FE result.
* DAP-2 Rev 1 Appendix A verification example VP-1 (jointed precast segment).
* EOR-DC-RD-01 Rev 2 worked values (pf, gamma, hb, qh, a, net C&C uplift) and LAT-2026-003
  Table 5 (Cs = SDS Ie / R = 0.1692).
* NORDECK B-36 Design Manual 2026 Tables 3-1 and 6-1 (deck allowable load, pull-over), which
  publish their basis.
Other tests are hand calculations written out from the code equations, or two-method checks.
"""

import math

import numpy as np
import pytest

from plephys.struct import asce7_seismic as se
from plephys.struct import asce7_snow as sn
from plephys.struct import asce7_wind as wi
from plephys.struct import deck as dk
from plephys.struct import diaphragm as di
from plephys.struct import loads
from plephys.struct import walls as wl
from plephys.units import Q_, mag

# ============================== snow ==========================================================


def test_flat_roof_snow_published_criteria_example():
    # EOR-DC-RD-01 Rev 2 cl. 5.1-5.3: pf = 0.7 x 0.90 x 1.00 x 1.10 x 63 = 43.66 psf,
    # gamma = 0.13 x 63 + 14 = 22.19 pcf, hb = 43.66 / 22.19 = 1.968 ft
    r = sn.flat_roof_snow(Q_(63, "psf"), 0.90, 1.0, 1.10, edition="7-16")
    assert mag(r["pf"], "psf") == pytest.approx(43.66, abs=0.005)
    assert mag(r["gamma"], "pcf_f") == pytest.approx(22.19, abs=0.005)
    assert mag(r["hb"], "ft") == pytest.approx(1.968, abs=0.001)


def test_snow_edition_differences():
    with pytest.raises(ValueError):
        sn.flat_roof_snow(Q_(40, "psf"), 1.0, 1.0, 1.1, edition="7-22")
    r22 = sn.flat_roof_snow(Q_(40, "psf"), 1.0, 1.0, edition="7-22")
    assert mag(r22["pf"], "psf") == pytest.approx(28.0)
    # minimum snow: 7-16 7.3.4 -> 20 Is for pg > 20; 7-22 -> pm,max (passed)
    assert mag(sn.minimum_snow(Q_(30, "psf"), 1.1)["pm"], "psf") == pytest.approx(22.0)
    assert mag(sn.minimum_snow(Q_(15, "psf"), 1.1)["pm"], "psf") == pytest.approx(16.5)
    assert mag(sn.minimum_snow(Q_(45, "psf"), edition="7-22", pm_max=Q_(35, "psf"))["pm"], "psf") == 35
    assert mag(sn.minimum_snow(Q_(20, "psf"), edition="7-22", pm_max=Q_(30, "psf"))["pm"], "psf") == 20
    assert not sn.minimum_snow(Q_(20, "psf"), slope_deg=20)["applies"]
    # rain-on-snow: 7-16 +5 psf (pg <= 20), 7-22 +8 psf (pg <= pm,max)
    assert mag(sn.rain_on_snow(Q_(15, "psf"), 1.0, Q_(100, "ft"))["surcharge"], "psf") == 5
    assert mag(sn.rain_on_snow(Q_(25, "psf"), 1.0, Q_(100, "ft"))["surcharge"], "psf") == 0
    assert mag(sn.rain_on_snow(Q_(25, "psf"), 1.0, Q_(100, "ft"), "7-22", Q_(30, "psf"))["surcharge"], "psf") == 8
    # slope 3 deg >= W/50 = 2 -> no rain-on-snow
    assert not sn.rain_on_snow(Q_(15, "psf"), 3.0, Q_(100, "ft"))["applies"]


def test_snow_density_cap_and_ce_table():
    assert mag(sn.snow_density(Q_(200, "psf")), "pcf_f") == 30.0
    assert sn.ce_table_7_16("C", "partially") == 1.0 and sn.ce_table_7_16("D", "fully") == 0.8


def test_sloped_roof_factor_fig_7_4_1():
    # warm roof, non-slippery: 1.0 to 30 deg, 0 at 70 deg; 40 deg -> 30/40
    assert sn.sloped_roof_factor(25, 1.0) == 1.0
    assert sn.sloped_roof_factor(40, 1.0) == pytest.approx(0.75)
    assert sn.sloped_roof_factor(40, 1.0, slippery=True) == pytest.approx(30 / 65)
    assert sn.sloped_roof_factor(45, 1.2) == 1.0
    assert sn.sloped_roof_factor(70, 1.1) == 0.0


def test_drift_height_7_16_hand_calc():
    # Fig 7.6-1: hd = 0.43 (100)^(1/3) (40+10)^(1/4) - 1.5
    hd = sn.drift_height(Q_(40, "psf"), Q_(100, "ft"))
    assert mag(hd, "ft") == pytest.approx(0.43 * 100 ** (1 / 3) * 50**0.25 - 1.5, rel=1e-12)
    # lu < 20 ft is taken as 20 ft
    assert sn.drift_height(Q_(40, "psf"), Q_(5, "ft")) == sn.drift_height(Q_(40, "psf"), Q_(20, "ft"))


def test_drift_height_7_22_form():
    g = sn.snow_density(Q_(30, "psf"))
    hd = sn.drift_height(Q_(30, "psf"), Q_(100, "ft"), "7-22", W2=0.45)
    exp = 1.5 * math.sqrt(30**0.74 * 100**0.70 * 0.45**1.7 / mag(g, "pcf_f"))
    assert mag(hd, "ft") == pytest.approx(exp, rel=1e-12)
    with pytest.raises(ValueError):
        sn.drift_height(Q_(30, "psf"), Q_(100, "ft"), "7-22")


def test_drift_shape_full_and_truncated():
    g = Q_(20, "pcf_f")
    full = sn.drift_shape(Q_(2, "ft"), Q_(3, "ft"), g)
    assert mag(full["pd"], "psf") == 40 and mag(full["w"], "ft") == 8 and not full["truncated"]
    tr = sn.drift_shape(Q_(4, "ft"), Q_(2, "ft"), g)
    # height hc, w = 4 hd^2/hc = 32 capped at 8 hc = 16
    assert mag(tr["pd"], "psf") == 40 and mag(tr["w"], "ft") == 16 and tr["truncated"]
    tr2 = sn.drift_shape(Q_(3, "ft"), Q_(2.5, "ft"), g)
    assert mag(tr2["w"], "ft") == pytest.approx(4 * 9 / 2.5)
    # area preserved when not capped: 0.5 * hd * 4hd == 0.5 * hc * w
    assert 0.5 * 3 * 12 == pytest.approx(0.5 * 2.5 * mag(tr2["w"], "ft"))
    assert mag(sn.drift_surcharge_at(Q_(4, "ft"), full["pd"], full["w"]), "psf") == pytest.approx(20)


def test_windward_drift_width_by_edition():
    pg, lu, hc = Q_(30, "psf"), Q_(100, "ft"), Q_(20, "ft")
    w16 = sn.windward_drift(pg, lu, hc)
    assert mag(w16["w"], "ft") == pytest.approx(4 * 0.75 * mag(w16["hd"], "ft"))
    w22 = sn.windward_drift(pg, lu, hc, "7-22", W2=0.45)
    assert mag(w22["w"], "ft") == pytest.approx(6 * mag(w22["hd"], "ft"))
    gov = sn.governing_drift(pg, Q_(150, "ft"), Q_(50, "ft"), hc)
    assert gov["governing"] == "leeward"


def test_unbalanced_and_sliding():
    r = sn.unbalanced_gable(Q_(30, "psf"), Q_(21, "psf"), Q_(16, "ft"), 4, Is=1.1,
                            simply_supported_prismatic=True)
    assert mag(r["leeward_uniform"], "psf") == pytest.approx(33.0)
    r = sn.unbalanced_gable(Q_(30, "psf"), Q_(21, "psf"), Q_(40, "ft"), 4)
    hd = mag(sn.drift_height(Q_(30, "psf"), Q_(40, "ft")), "ft")
    S = 3.0
    assert mag(r["surcharge"], "psf") == pytest.approx(hd * (0.13 * 30 + 14) / math.sqrt(S))
    assert mag(r["surcharge_width"], "ft") == pytest.approx(8 * math.sqrt(S) * hd / 3)
    assert mag(r["windward"], "psf") == pytest.approx(6.3)
    assert not sn.unbalanced_gable(Q_(30, "psf"), Q_(21, "psf"), Q_(40, "ft"), 8)["required"]
    s = sn.sliding_snow(Q_(25, "psf"), Q_(30, "ft"))
    assert mag(s["line_load"], "plf") == pytest.approx(300) and mag(s["p_sliding"], "psf") == pytest.approx(20)
    s = sn.sliding_snow(Q_(25, "psf"), Q_(30, "ft"), lower_roof_width=Q_(10, "ft"))
    assert mag(s["line_load"], "plf") == pytest.approx(200) and mag(s["p_sliding"], "psf") == pytest.approx(20)


def test_design_roof_snow_minimum_governs():
    r = sn.design_roof_snow(Q_(25, "psf"), 0.9, 1.0, 1.0, slope_deg=1.0, W=Q_(100, "ft"))
    assert mag(r["ps"], "psf") == pytest.approx(15.75)
    assert r["governs"] == "minimum pm" and mag(r["design"], "psf") == 20


# ============================== wind ==========================================================


@pytest.mark.parametrize("exp,z,tab", [
    ("C", 15, 0.85), ("C", 20, 0.90), ("C", 25, 0.94), ("C", 30, 0.98), ("C", 40, 1.04),
    ("C", 50, 1.09), ("C", 60, 1.14), ("C", 100, 1.26), ("B", 15, 0.57), ("B", 30, 0.70),
    ("B", 60, 0.85), ("D", 30, 1.16), ("D", 60, 1.31), ("C", 5, 0.85),
])
def test_kz_matches_asce7_16_table_26_10_1(exp, z, tab):
    assert wi.kz(Q_(z, "ft"), exp) == pytest.approx(tab, abs=0.006)
    # 7-22 coefficients (2.41, new alpha/zg) reproduce the C and D rows within ~0.02 (7-22
    # revised Kz; exposure B departs from the 7-16 row with height, e.g. 0.83 vs 0.85 at 60 ft)
    if exp != "B":
        assert wi.kz(Q_(z, "ft"), exp, "7-22") == pytest.approx(tab, abs=0.02)
    else:
        assert wi.kz(Q_(z, "ft"), exp, "7-22") == pytest.approx(tab, abs=0.025)


def test_kz_above_gradient_raises():
    with pytest.raises(ValueError):
        wi.kz(Q_(1000, "ft"), "C")


@pytest.mark.parametrize("zg,tab", [(0, 1.00), (1000, 0.96), (2000, 0.93), (3000, 0.90),
                                    (4000, 0.86), (5000, 0.83), (6000, 0.80)])
def test_ke_matches_table_26_9_1(zg, tab):
    assert wi.ke(Q_(zg, "ft")) == pytest.approx(tab, abs=0.006)


def test_velocity_pressure_editions_and_published_qh():
    # EOR-DC-RD-01 Rev 2 cl. 6.1: qh = 0.00256 x 1.04 x 1.0 x 0.85 x 1.0 x 115^2 = 29.93 psf
    r = wi.velocity_pressure(Q_(115, "mph"), 1.04, 1.0, 0.85, 1.0)
    assert mag(r["qz"], "psf") == pytest.approx(29.93, abs=0.005)
    r22 = wi.velocity_pressure(Q_(115, "mph"), 1.04, 1.0, 0.85, 1.0, edition="7-22")
    assert mag(r22["qz"], "psf") == pytest.approx(29.93 / 0.85, abs=0.01) and not r22["Kd_included"]
    # Kd applied exactly once either way in the C&C pressure
    p16 = wi.cc_pressure(r["qz"], -1.4, 0.18)["p"]
    p22 = wi.cc_pressure(r22["qz"], -1.4, 0.18, Kd=0.85, edition="7-22")["p"]
    assert mag(p16, "psf") == pytest.approx(mag(p22, "psf"), rel=1e-12)
    # legacy loads.wind_qz keeps working and now uses the 0.00256 constant
    assert mag(loads.wind_qz(Q_(115, "mph"), 1.04), "psf") == pytest.approx(29.93, abs=0.005)


def test_cc_net_uplift_published_table_6_2():
    # EOR-DC-RD-01 Rev 2 Table 6-2: qh (GCp - GCpi), GCpi = +0.18
    qh = Q_(29.93, "psf")
    for gcp, pub in [(-3.20, -101.2), (-2.30, -74.2), (-1.40, -47.3), (-0.90, -32.3)]:
        assert mag(wi.cc_pressure(qh, gcp, 0.18)["p"], "psf") == pytest.approx(pub, abs=0.05)
    assert wi.cc_pressure(Q_(10, "psf"), -1.0, 0.18)["minimum_governs"]


def test_zone_dimension_a_and_zone_lookup():
    # EOR-DC-RD-01 6.2.1: least dim 180 ft, h = 32 ft -> a = 12.8 ft
    a = wi.cc_zone_dimension_a(Q_(180, "ft"), Q_(32, "ft"))
    assert mag(a, "ft") == pytest.approx(12.8)
    assert mag(wi.cc_zone_dimension_a(Q_(40, "ft"), Q_(100, "ft")), "ft") == pytest.approx(4.0)
    assert mag(wi.cc_zone_dimension_a(Q_(20, "ft"), Q_(100, "ft")), "ft") == pytest.approx(3.0)
    args = dict(Lx=240, Ly=180, corner=12.8, edge=12.8, inner=25.6)
    assert wi.roof_cc_zone(5, 5, **args) == "3"
    assert wi.roof_cc_zone(100, 5, **args) == "2"
    assert wi.roof_cc_zone(100, 20, **args) == "1"
    assert wi.roof_cc_zone(100, 90, **args) == "1'"
    # 7-16 L-shaped corner (0.6h legs, 0.2h width), h = 30: (15, 5) in zone 3, (15, 15) not
    assert wi.roof_cc_zone(15, 5, 240, 180, corner=(18, 6), edge=18) == "3"
    assert wi.roof_cc_zone(15, 15, 240, 180, corner=(18, 6), edge=18) == "2"


def test_kzt_hand_calc_escarpment():
    # 2-D escarpment, exposure C, H = 60, Lh = 200 (H/Lh = 0.3), site 50 ft downwind, z = 30
    r = wi.kzt("escarpment", Q_(60, "ft"), Q_(200, "ft"), Q_(50, "ft"), Q_(30, "ft"), "C", upwind=False)
    K1 = 0.85 * 0.3
    K2 = 1 - 50 / (4.0 * 200)
    K3 = math.exp(-2.5 * 30 / 200)
    assert r["Kzt"] == pytest.approx((1 + K1 * K2 * K3) ** 2)
    # H/Lh > 0.5: Lh = 2H, H/Lh = 0.5
    r = wi.kzt("hill", Q_(100, "ft"), Q_(100, "ft"), Q_(0, "ft"), Q_(0, "ft"), "B")
    assert r["K1"] == pytest.approx(0.95 * 0.5) and mag(r["Lh_used"], "ft") == 200
    assert r["Kzt"] == pytest.approx((1 + 0.475) ** 2)


def test_wall_cp_and_directional_pressure():
    cp = wi.wall_cp(1.5)
    assert cp["leeward"] == pytest.approx(-0.4) and wi.wall_cp(5)["leeward"] == -0.2
    p = wi.directional_pressure(Q_(25, "psf"), 0.85, 0.8, Q_(25, "psf"), -0.18)
    assert mag(p, "psf") == pytest.approx(25 * 0.85 * 0.8 + 25 * 0.18)
    p22 = wi.directional_pressure(Q_(25, "psf"), 0.85, 0.8, Q_(25, "psf"), -0.18, Kd=0.85, edition="7-22")
    assert mag(p22, "psf") == pytest.approx(0.85 * mag(p, "psf"))
    assert mag(wi.parapet_mwfrs(Q_(30, "psf")), "psf") == 45


def test_roof_reaction_from_wall_lever_action_two_methods():
    # wall 0..28 ft to roof, parapet to 32 ft; uniform 20 psf over 0..32
    one = wi.roof_reaction_from_wall([(Q_(20, "psf"), Q_(0, "ft"), Q_(32, "ft"))], Q_(28, "ft"))
    # closed form: R_roof = p H^2 / (2 h) for a uniform load to height H on a span h
    assert mag(one["roof"], "plf") == pytest.approx(20 * 32**2 / 56)
    # many thin bands give the same answer (statics is linear)
    bands = [(Q_(20, "psf"), Q_(z, "ft"), Q_(z + 0.5, "ft")) for z in np.arange(0, 32, 0.5)]
    many = wi.roof_reaction_from_wall(bands, Q_(28, "ft"))
    assert mag(many["roof"], "plf") == pytest.approx(mag(one["roof"], "plf"), rel=1e-12)
    assert mag(one["roof"] + one["base"], "plf") == pytest.approx(640)
    # same lever-action form as the seismic wall tributary weight
    assert mag(se.wall_weight_to_roof(Q_(20, "psf"), Q_(28, "ft"), Q_(4, "ft")), "plf") == \
        pytest.approx(mag(one["roof"], "plf"))


def test_torsional_case():
    r = wi.torsional_case(Q_(100, "kip"), Q_(240, "ft"))
    assert mag(r["F"], "kip") == 75 and mag(r["MT"], "kip*ft") == pytest.approx(75 * 36)


# ============================== seismic =======================================================


def test_design_spectral_and_sdc():
    r = se.design_spectral("7-16", Ss=1.0, S1=0.4, Fa=1.2, Fv=1.9)
    assert r["SDS"] == pytest.approx(0.8) and r["SD1"] == pytest.approx(2 / 3 * 0.76)
    with pytest.raises(ValueError):
        se.design_spectral("7-22", Ss=1.0, S1=0.4, Fa=1.2, Fv=1.9)
    assert se.design_spectral("7-22", SDS=0.44, SD1=0.24)["SDS"] == 0.44
    # EOR-DC-RD-01 7.1: SDS 0.44, SD1 0.24, RC III -> SDC D (SD1 >= 0.20)
    assert se.seismic_design_category(0.44, 0.24, "III")["SDC"] == "D"
    assert se.seismic_design_category(0.30, 0.10, "II")["SDC"] == "B"
    assert se.seismic_design_category(0.30, 0.10, "IV")["SDC"] == "C"
    assert se.seismic_design_category(0.40, 0.10, "II")["SDC"] == "C"
    assert se.seismic_design_category(1.0, 0.6, "IV", S1=0.8)["SDC"] == "F"


def test_period_k_and_cu():
    assert mag(se.approximate_period(Q_(30, "ft"), "steel_mrf")["Ta"], "s") == pytest.approx(0.028 * 30**0.8)
    assert se.cu_coefficient(0.24) == pytest.approx(1.46)
    assert se.cu_coefficient(0.5) == 1.4 and se.cu_coefficient(0.05) == 1.7
    d = se.design_period(Q_(0.5, "s"), 0.3, T_computed=Q_(1.0, "s"))
    assert mag(d["T"], "s") == pytest.approx(0.7) and d["governs"] == "Cu Ta"
    assert se.k_exponent(Q_(0.3, "s")) == 1 and se.k_exponent(Q_(1.5, "s")) == 1.5 and se.k_exponent(Q_(3, "s")) == 2


def test_published_cs_lateral_report():
    # LAT-2026-003 sec. 5: Cs = SDS Ie / R = 0.44 x 1.25 / 3.25 = 0.1692
    r = se.base_shear(Q_(1000, "kip"), 0.44, 0.24, 3.25, 1.25, Q_(0.2, "s"), Q_(6, "s"))
    assert r["Cs"] == pytest.approx(0.1692, abs=5e-5) and mag(r["V"], "kip") == pytest.approx(169.2, abs=0.05)
    f = se.diaphragm_force([r["V"]], [Q_(1000, "kip")], 0, Q_(1000, "kip"), 0.44, 1.25)
    assert f["governs"] == "Eq 12.10-1" and mag(f["Fpx"], "kip") == pytest.approx(169.2, abs=0.05)


def test_vertical_distribution_hand_calc():
    w = [Q_(100, "kip")] * 3
    h = [Q_(10, "ft"), Q_(20, "ft"), Q_(30, "ft")]
    r = se.vertical_distribution(Q_(60, "kip"), w, h, Q_(0.4, "s"))
    assert np.allclose(r["Fx"].to("kip").m, [10, 20, 30])
    assert np.allclose(r["Vx"].to("kip").m, [60, 50, 30])
    r = se.vertical_distribution(Q_(60, "kip"), w, h, Q_(2.5, "s"))
    assert np.allclose(r["Cvx"], np.array([1, 4, 9]) / 14)
    # Fpx at the roof: F3/w3 x wpx = 60 x 9/14 = 38.6 kip, within 0.2..0.4 SDS Ie wpx = 20..40
    f = se.diaphragm_force(r["Fx"], w, 2, Q_(100, "kip"), 1.0, 1.0)
    assert mag(f["raw"], "kip") == pytest.approx(60 * 9 / 14) and f["governs"] == "Eq 12.10-1"
    # level 1: (sum F all) / (sum w all) x wpx = 60/300 x 100 = 20 kip = the 0.2 SDS Ie wpx floor
    f = se.diaphragm_force(r["Fx"], w, 0, Q_(100, "kip"), 1.5, 1.0)
    assert mag(f["Fpx"], "kip") == pytest.approx(30) and f["governs"] == "Eq 12.10-2 (min)"
    f = se.diaphragm_force(r["Fx"], w, 2, Q_(100, "kip"), 0.5, 1.0)
    assert mag(f["Fpx"], "kip") == pytest.approx(20) and f["governs"] == "Eq 12.10-3 (max)"


def test_alternative_diaphragm_force_single_storey():
    # N = 1: Gm1 = 1, Gm2 = 0, Cs2 = 0 -> Cpn = Omega0 Cs at the roof; Fpx = Cpn wpx / Rs
    r = se.diaphragm_force_alternative(Q_(1000, "kip"), 1.0, 1, 0.44, 0.24, 1.25, 0.1692, 2.0, 2.0)
    assert r["Cpn"] == pytest.approx(2 * 0.1692) and mag(r["Fpx"], "kip") == pytest.approx(169.2)
    # multi-storey: Gm1 = 1 + 0.5 (1 - 1/4) = 1.375, Gm2 = 0.9 (3/4)^2
    r = se.diaphragm_force_alternative(Q_(100, "kip"), 0.4, 4, 1.0, 0.6, 1.0, 0.125, 2.5, 1.5)
    assert r["Gamma_m1"] == pytest.approx(1.375) and r["Gamma_m2"] == pytest.approx(0.50625)
    assert r["Cs2"] == pytest.approx(min(0.85, 1.0, 0.6 / 0.09))
    assert r["Cpx"] == pytest.approx(0.4 + (r["Cpi"] - 0.4) * 0.5)


def test_torsion_ax_anchorage_and_misc():
    a = se.torsional_amplification(Q_(1.5, "inch"), Q_(1.0, "inch"))
    assert a["Ax"] == pytest.approx(1.5625) and a["irregularity"] == "1b"
    assert se.torsional_amplification(Q_(5, "inch"), Q_(1, "inch"))["Ax"] == 3.0
    t = se.accidental_torsion(Q_(100, "kip"), Q_(240, "ft"))
    assert mag(t["Mta"], "kip*ft") == pytest.approx(1200)
    an = se.wall_anchorage_force(Q_(1000, "lbf"), 1.0, 1.0, Lf=Q_(50, "ft"))
    assert an["ka"] == 1.5 and mag(an["Fp"], "lbf") == pytest.approx(600)
    an = se.wall_anchorage_force(Q_(1000, "lbf"), 0.2, 1.0, Lf=Q_(300, "ft"))
    assert an["ka"] == 2.0 and an["governs"].startswith("minimum") and mag(an["Fp"], "lbf") == pytest.approx(400)
    assert se.overstrength_effective(2.5, True) == 2.0 and se.overstrength_effective(2.0, True) == 2.0
    assert se.redundancy_factor("D")["rho"] == 1.3 and se.redundancy_factor("C")["rho"] == 1.0
    assert mag(se.allowable_story_drift(Q_(20, "ft"), "III")["Delta_a"], "inch") == pytest.approx(3.6)
    assert mag(se.collector_force(Q_(30, "kip"), 2.0, Q_(50, "kip"))["F"], "kip") == 50


def test_component_force_both_editions():
    # 7-16: 0.4 x 1.0 x 1.0 x 100 x (1 + 2) / (2.5 / 1.0) = 48 lb (within 30..160)
    r = se.component_force(Q_(100, "lbf"), 1.0, 1.0, Q_(30, "ft"), Q_(30, "ft"), ap=1.0, Rp=2.5)
    assert mag(r["Fp"], "lbf") == pytest.approx(48)
    # 7-22: Hf = 1 + 2.5 = 3.5 (Ta unknown, roof), Rmu = sqrt(1.1 x 8 / 3) = 1.7127
    r = se.component_force(Q_(100, "lbf"), 1.0, 1.0, Q_(30, "ft"), Q_(30, "ft"), "7-22", CAR=1.0, Rpo=2.0,
                           R=8, Ie=1.0, Omega0=3)
    Rmu = math.sqrt(8.8 / 3)
    assert r["Rmu"] == pytest.approx(Rmu)
    assert mag(r["Fp"], "lbf") == pytest.approx(0.4 * 100 * 3.5 / Rmu * 0.5)
    # Hf with Ta: a1 = min(1/Ta, 2.5), a2 = max(1 - (0.4/Ta)^2, 0)
    r = se.component_force(Q_(100, "lbf"), 1.0, 1.0, Q_(15, "ft"), Q_(30, "ft"), "7-22", CAR=1.0, Rpo=1.5,
                           Rmu=1.3, Ta=Q_(0.8, "s"))
    assert r["Hf"] == pytest.approx(1 + 1.25 * 0.5 + 0.75 * 0.5**10)


# ============================== diaphragm =====================================================


def _ve1_model():
    m = di.PlaneDiaphragm.uniform(100, 60, 5.0)
    m.set_membrane(Q_(2900, "kip/ft"), Q_(13920, "kip/ft"), Q_(30.0, "kip/inch"))
    EA = Q_(3.0, "inch**2") * Q_(29000, "ksi")
    for p0, p1 in [((0, 0), (100, 0)), ((0, 60), (100, 60)), ((0, 0), (0, 60)), ((100, 0), (100, 60))]:
        m.add_bar_line(p0, p1, EA, "chord")
    for x in (12.5, 37.5, 62.5, 87.5):
        m.add_spring(x, 0, "x", Q_(500, "kip/inch"), "S")
        m.add_spring(x, 60, "x", Q_(500, "kip/inch"), "N1")
    for y in (15, 45):
        m.add_spring(0, y, "y", Q_(500, "kip/inch"), "W")
        m.add_spring(100, y, "y", Q_(500, "kip/inch"), "E")
    m.add_line_load((0, 0), (100, 0), wy=Q_(0.5, "kip/ft"))
    m.add_line_load((0, 60), (100, 60), wy=Q_(-0.3, "kip/ft"))
    return m


def test_membrane_fe_reproduces_published_VE1():
    # EOR-NDDC-A2-S01 Rev 2 sec. 9.8, verification example VE-1 (published values)
    m = _ve1_model()
    r = m.solve()
    assert len(m.elem) == 240 and len(m.used_nodes()) == 273
    assert mag(r.applied_total()[1], "kip") == pytest.approx(20.00, abs=0.005)
    assert mag(r.reaction("W"), "kip") == pytest.approx(10.00, abs=0.005)
    assert mag(r.reaction("E"), "kip") == pytest.approx(10.00, abs=0.005)
    assert mag(r.max_shear(), "plf") == pytest.approx(185.2, abs=0.05)
    assert mag(r.max_bar_force("chord"), "kip") == pytest.approx(2.57, abs=0.005)
    assert mag(r.max_displacement("y"), "inch") == pytest.approx(0.1669, abs=0.00005)
    assert r.reg_fraction < 1e-4


def _shear_panel_beam(L, b, nx, ny, Gp, EA_chord, EA_int, w, x_springs=True):
    """Simply supported diaphragm spanning x (supports on x=0 and x=L), load w along +y on y=0."""
    m = di.PlaneDiaphragm(np.linspace(0, L, nx + 1), np.linspace(0, b, ny + 1))
    m.set_shear_panels(Gp)
    for y in m.ys:
        m.add_bar_line((0, y), (L, y), EA_chord if y in (0, b) else EA_int, "chord" if y in (0, b) else "int")
    for x in m.xs:
        m.add_bar_line((x, 0), (x, b), Q_(1e5, "kip"), "joist")
    for y in m.ys:
        m.add_spring(0, y, "y", Q_(1e7, "kip/inch"), "A")
        m.add_spring(L, y, "y", Q_(1e7, "kip/inch"), "B")
    if x_springs:
        m.add_spring(0, b / 2, "x", Q_(1e7, "kip/inch"), "X")
    m.add_line_load((0, 0), (L, 0), wy=w)
    return m


def test_shear_panel_fe_vs_simple_beam_closed_form():
    L, b = 200.0, 100.0
    w = Q_(0.3, "kip/ft")
    Gp = Q_(15, "kip/inch")
    A = Q_(4, "inch**2")
    EA = A * Q_(29000, "ksi")
    # interior bars nearly zero so the chords alone carry bending (SDI flexible assumption)
    m = _shear_panel_beam(L, b, 40, 10, Gp, EA, EA * 1e-4, w)
    r = m.solve()
    beam = di.flexible_beam(Q_(L, "ft"), Q_(b, "ft"), w)
    # panel column next to the support: the column-mean shear flow is V/d exactly (vertical
    # equilibrium of the section); away from the support the flow is uniform over the depth
    col0 = [r.shear_plf(0, j) for j in range(10)]
    assert abs(np.mean(col0)) == pytest.approx((0.3 * (L / 2) - 0.3 * 2.5) / b * 1000, rel=1e-4)
    V = 0.3 * (L / 2 - 52.5)
    for j in range(10):
        assert abs(r.shear_plf(10, j)) == pytest.approx(V / b * 1000, rel=5e-3)
    assert mag(beam["v_max"], "plf") == pytest.approx(300.0)
    # chord force at midspan = M / d
    assert mag(r.max_bar_force("chord"), "kip") == pytest.approx(mag(beam["chord_max"], "kip"), rel=2e-3)
    # midspan deflection: 5wL^4/384EI + wL^2/(8 b G')
    d = di.flexible_deflection(w, Q_(L, "ft"), Q_(b, "ft"), Gp, A_chord=A)
    ux, uy = r.displacement(L / 2, b / 2)
    assert mag(uy, "inch") == pytest.approx(mag(d["total"], "inch"), rel=0.01)
    assert r.reg_fraction < 1e-4
    # two flexible-beam implementations agree (loads.simple_span_diaphragm)
    s = loads.simple_span_diaphragm(Q_(300, "plf"), Q_(L, "ft"), Q_(b, "ft"))
    assert mag(s["v"], "plf") == pytest.approx(mag(beam["v_max"], "plf"))
    assert mag(s["chord"], "kip") == pytest.approx(mag(beam["chord_max"], "kip"), rel=1e-4)


def test_shear_panel_stringer_shear_flow_VQ_over_I():
    # with equal bars on every line, panel shear flow follows q = V Q / I of the idealised
    # stringers (classical stringer-panel theory) - the deck shear is NOT uniform over depth.
    # Engineering beam theory ignores shear lag, so the panels are made shear-stiff here.
    # (slender: L/b = 6; a deep L/b = 2 panel shows load-introduction effects instead)
    L, b, ny = 600.0, 100.0, 4
    EA = Q_(1e5, "kip")
    m = _shear_panel_beam(L, b, 120, ny, Q_(1e4, "kip/inch"), EA, EA, Q_(0.3, "kip/ft"))
    r = m.solve()
    ys = m.ys - b / 2
    I = np.sum(ys**2)
    V = 0.3 * (L / 2 - 152.5)  # panel column 30 (x = 150..155), away from the supports
    for j in range(ny):
        Qj = np.sum(ys[j + 1:])  # first moment of the bars above the cut (unit areas)
        assert abs(r.shear_plf(30, j)) == pytest.approx(V * Qj / I * 1000, rel=5e-3)


def test_mesh_convergence_of_deflection():
    L, b = 200.0, 100.0
    w, Gp, A = Q_(0.3, "kip/ft"), Q_(15, "kip/inch"), Q_(4, "inch**2")
    exact = mag(di.flexible_deflection(w, Q_(L, "ft"), Q_(b, "ft"), Gp, A_chord=A)["total"], "inch")
    hs, vals = [], []
    for nx in (10, 20, 40):
        m = _shear_panel_beam(L, b, nx, nx // 4, Gp, A * Q_(29000, "ksi"), Q_(1e-3, "kip"), w)
        r = m.solve()
        hs.append(L / nx)
        vals.append(mag(r.displacement(L / 2, b / 2)[1], "inch"))
    c = di.mesh_convergence(hs, vals, limit=0.002)
    assert c["converged"] and c["rel_change"][0] > c["rel_change"][1]
    assert all(abs(v - exact) / exact < 0.01 for v in vals)
    assert abs(vals[-1] - exact) / exact < 0.002


def test_fe_stiff_panels_match_rigid_distribution():
    # 120 x 60 box, walls of unequal stiffness -> torsion; very stiff deck ~ rigid diaphragm
    m = di.PlaneDiaphragm.uniform(120, 60, 10)
    m.set_shear_panels(Q_(30, "kip/inch"))
    for y in m.ys:
        m.add_bar_line((0, y), (120, y), Q_(1e9, "kip"), "bx")
    for x in m.xs:
        m.add_bar_line((x, 0), (x, 60), Q_(1e9, "kip"), "by")
    walls = [dict(name="W", k=Q_(40, "kip/inch"), x=0, y=30, dir="y"),
             dict(name="E", k=Q_(120, "kip/inch"), x=120, y=30, dir="y"),
             dict(name="S", k=Q_(60, "kip/inch"), x=60, y=0, dir="x"),
             dict(name="N", k=Q_(60, "kip/inch"), x=60, y=60, dir="x")]
    for wd in walls:
        m.add_spring(wd["x"], wd["y"], wd["dir"], wd["k"], wd["name"])
    m.add_total_area_load(Fy=Q_(100, "kip"))
    rig = di.rigid_distribution(walls, Fy=Q_(100, "kip"), x=60, y=30)
    r_stiff = m.solve(rigidity_scale=1e6)
    for n in "WESN":
        assert mag(r_stiff.reaction(n), "kip") == pytest.approx(mag(rig["forces"][n], "kip"), abs=0.05)
    # flexible-ish (as built) deck sends more to the soft wall than the rigid model
    r = m.solve()
    assert mag(r.reaction("W"), "kip") > mag(rig["forces"]["W"], "kip")
    # equilibrium
    assert mag(r.reaction("W") + r.reaction("E"), "kip") == pytest.approx(100, abs=1e-3)


def test_rigid_distribution_two_methods_and_torsion():
    walls = [dict(name="A", k=Q_(55, "kip/inch"), x=45, y=0, dir="x"),
             dict(name="B", k=Q_(18, "kip/inch"), x=75, y=180, dir="x"),
             dict(name="C", k=Q_(22, "kip/inch"), x=0, y=45, dir="y"),
             dict(name="D", k=Q_(68, "kip/inch"), x=240, y=90, dir="y")]
    ex = di.rigid_distribution(walls, Fy=Q_(100, "kip"), x=120 + 12, y=90)
    xr, yr = ex["CR"]
    assert xr == pytest.approx((22 * 0 + 68 * 240) / 90)
    fo = di.rigid_distribution_formula(walls, Q_(100, "kip"), "y", 120 + 12 - xr)
    for n in "ABCD":
        assert mag(ex["forces"][n], "kip") == pytest.approx(mag(fo["forces"][n], "kip"), abs=1e-9)
    assert mag(ex["forces"]["C"] + ex["forces"]["D"], "kip") == pytest.approx(100)
    # x-direction load with eccentricity
    ex = di.rigid_distribution(walls, Fx=Q_(50, "kip"), x=120, y=90 - 9)
    fo = di.rigid_distribution_formula(walls, Q_(50, "kip"), "x", 90 - 9 - yr)
    for n in "ABCD":
        assert mag(ex["forces"][n], "kip") == pytest.approx(mag(fo["forces"][n], "kip"), abs=1e-9)


def test_torsion_field_line_springs_and_station_shear():
    m = di.PlaneDiaphragm.uniform(100, 60, 10, holes=[(40, 20, 60, 40)])
    assert m.active.sum() == 60 - 4
    m.add_torsion(Q_(500, "kip*ft"))
    X = np.array([m.node_xy(n) for n in range(m.n_nodes)])
    xc, yc = m.area_centroid()
    assert m.F[:, 0].sum() == pytest.approx(0, abs=1e-12) and m.F[:, 1].sum() == pytest.approx(0, abs=1e-12)
    Mz = np.sum((X[:, 0] - xc) * m.F[:, 1] - (X[:, 1] - yc) * m.F[:, 0])
    assert Mz == pytest.approx(500)
    m.add_line_spring((0, 0), (0, 60), "y", Q_(600, "kip/inch"), "W")
    ks = [s[2] for s in m.springs if s[3] == "W"]
    assert sum(ks) == pytest.approx(600 * 12) and ks[0] == pytest.approx(ks[1] / 2)
    # 'touch' rule removes every cell overlapping the hole
    m2 = di.PlaneDiaphragm.uniform(100, 60, 10, holes=[(41, 21, 59, 39)], rule="touch")
    assert m2.active.sum() == 56
    m3 = di.PlaneDiaphragm.uniform(100, 60, 10, holes=[(41, 21, 59, 39)], rule="centre")
    assert m3.active.sum() == 56


def test_mechanism_detected_by_regularising_springs():
    m = di.PlaneDiaphragm.uniform(40, 20, 10)
    m.set_shear_panels(Q_(20, "kip/inch"))
    for y in m.ys:
        m.add_bar_line((0, y), (40, y), Q_(1e4, "kip"))
    for x in m.xs:
        m.add_bar_line((x, 0), (x, 20), Q_(1e4, "kip"))
    m.add_spring(0, 10, "y", Q_(100, "kip/inch"))
    m.add_spring(40, 10, "y", Q_(100, "kip/inch"))
    m.add_total_area_load(Fx=Q_(10, "kip"))  # nothing resists x
    assert m.solve().reg_fraction > 0.5


def test_station_shear_and_relative_deflection_ve1():
    r = _ve1_model().solve()
    v = r.station_shear((0, 0), (0, 60), 0.5)
    assert 0 < mag(v, "plf") <= mag(r.max_shear(), "plf")
    d = r.relative_deflection("y")
    assert 0 < mag(d, "inch") <= mag(r.max_displacement("y"), "inch") + 1e-12
    assert mag(r.max_bar_force_in(0, 0, 100, 0.1, "chord"), "kip") <= mag(r.max_bar_force("chord"), "kip")
    assert mag(r.max_bar_force_in(0, 0, 100, 60), "kip") == pytest.approx(mag(r.max_bar_force(), "kip"))
    zs = r.section_mean_shear(0, 0, 100, 60)
    assert mag(zs["v"], "plf") <= mag(r.max_shear(), "plf")


def test_flexible_beam_point_and_segment_loads():
    b = di.flexible_beam(Q_(100, "ft"), Q_(50, "ft"), points=[(25.0, Q_(40, "kip"))])
    assert mag(b["RA"], "kip") == pytest.approx(30) and mag(b["M_max"], "kip*ft") == pytest.approx(750, rel=1e-3)
    t = di.flexible_beam(Q_(100, "ft"), Q_(50, "ft"), segments=[(0, 100, Q_(0, "kip/ft"), Q_(1, "kip/ft"))])
    assert mag(t["RB"], "kip") == pytest.approx(100 / 3)
    # net depth at an opening raises the unit shear there
    o = di.flexible_beam(Q_(100, "ft"), lambda x: Q_(30 if x < 10 else 50, "ft"), w=Q_(1, "kip/ft"))
    assert mag(o["v_max"], "plf") == pytest.approx(50 / 30 * 1000)


def test_G_prime_series_parallel():
    s = di.series_G_prime([(Q_(10, "ft"), Q_(10, "kip/inch")), (Q_(10, "ft"), Q_(30, "kip/inch"))])
    assert mag(s, "kip/inch") == pytest.approx(15.0)
    p = di.parallel_G_prime([(Q_(10, "ft"), Q_(10, "kip/inch")), (Q_(10, "ft"), Q_(30, "kip/inch"))])
    assert mag(p, "kip/inch") == pytest.approx(20.0)


# ============================== walls =========================================================


def test_jointed_segment_published_VP1():
    # DAP-2 Rev 1 Appendix A VP-1: 4 x 10 ft panels, 8 in, h = 28 ft, f'c = 6000 psi,
    # I = 0.5 Ig, Av = 5/6 A, G = Ec / 2.4, joints 3 x 320 = 960 kip/in
    Ec = wl.ec_normal_weight(Q_(6000, "psi"))
    r = wl.jointed_segment([Q_(10, "ft")] * 4, Q_(28, "ft"), Q_(8, "inch"), Ec, G=Ec / 2.4,
                           joint_k=Q_(960, "kip/inch"), I_factor=0.5)
    assert mag(r["k_seg"], "kip/inch") == pytest.approx(1279.4, abs=0.05)
    assert r["joint_shear_per_kip"][0] == pytest.approx(0.2630, abs=5e-5)
    assert r["joint_shear_per_kip"][1] == pytest.approx(0.2527, abs=5e-5)
    assert mag(r["base_moment_per_kip"][0], "inch") == pytest.approx(88.91, abs=0.005)
    assert abs(r["axial_per_kip"][0]) == pytest.approx(0.2630, abs=5e-5)
    assert sum(r["panel_shear_per_kip"]) == pytest.approx(1.0)
    r0 = wl.jointed_segment([Q_(10, "ft")] * 4, Q_(28, "ft"), Q_(8, "inch"), Ec, G=Ec / 2.4, I_factor=0.5)
    assert mag(r0["k_seg"], "kip/inch") == pytest.approx(769.2, abs=0.05)
    # second method: isolated piers = 4 x cantilever pier stiffness
    p = wl.pier_stiffness(Q_(28, "ft"), Q_(10, "ft"), Q_(8, "inch"), Ec, G=Ec / 2.4, av_fraction=5 / 6,
                          I_factor=0.5)
    assert 4 * mag(p["k"], "kip/inch") == pytest.approx(mag(r0["k_seg"], "kip/inch"), rel=1e-12)


def test_pier_stiffness_forms():
    # k = 1/(h^3/(3 Ec I) + 1.2 h/(G A)) with G = 0.40 Ec (criteria form)
    E = Q_(4030, "ksi")
    p = wl.pier_stiffness(Q_(30, "ft"), Q_(20, "ft"), Q_(8, "inch"), E, G=0.4 * E)
    h, L, t = 360.0, 240.0, 8.0
    k = 1 / (h**3 / (3 * 4030 * t * L**3 / 12) + 1.2 * h / (0.4 * 4030 * t * L))
    assert mag(p["k"], "kip/inch") == pytest.approx(k)
    f = wl.pier_stiffness(Q_(30, "ft"), Q_(20, "ft"), Q_(8, "inch"), E, G=0.4 * E, fixity="fixed")
    assert f["k"] > p["k"]
    assert wl.pier_drift_ok(Q_(10, "kip"), p["k"], Q_(30, "ft"))["ok"]
    o = wl.panel_overturning(Q_(10, "kip"), Q_(30, "ft"), Q_(20, "kip"), Q_(10, "ft"))
    assert mag(o["T_required"], "kip") == pytest.approx((300 - 60) / 10)


# ============================== deck ==========================================================


@pytest.mark.parametrize("Sn,span,pub", [(0.192, 6.0, 106), (0.235, 5.5, 155), (0.319, 5.0, 255),
                                         (0.400, 7.0, 163), (0.192, 5.0, 153)])
def test_deck_allowable_load_reproduces_catalogue_table_3_1(Sn, span, pub):
    # NORDECK B-36 Manual Table 3-1 (3-span, Fy 40 ksi, Omega_b 1.67), basis cl. 3.1
    w = dk.allowable_uniform_load(Q_(Sn, "inch**3/ft"), Q_(40, "ksi"), Q_(span, "ft"), "triple")
    assert mag(w, "psf") == pytest.approx(pub, abs=0.6)


@pytest.mark.parametrize("t,pub", [(0.0295, 298), (0.0358, 362), (0.0474, 479), (0.0598, 604)])
def test_pullover_reproduces_catalogue_table_6_1(t, pub):
    P = dk.pullover_strength(Q_(0.216, "inch"), Q_(t, "inch"), Q_(55, "ksi"), coeff=0.85)
    assert mag(P, "lbf") == pytest.approx(pub, abs=0.6)


def test_three_span_deflection_coefficient_two_methods():
    # closed form end-span deflection with the interior support moment 0.1 wL^2 vs 0.0069
    x = np.linspace(0, 1, 20001)
    y = x * (1 - 2 * x**2 + x**3) / 24 - 0.1 * x * (1 - x**2) / 6
    assert y.max() == pytest.approx(0.0069, abs=5e-5)
    d = dk.deflection(Q_(50, "psf"), Q_(6, "ft"), Q_(29500, "ksi"), Q_(0.169, "inch**4/ft"))
    exp = 0.0069 * (50 / 12) * 72**4 / (29500e3 * 0.169)
    assert mag(d, "inch") == pytest.approx(exp, rel=1e-9)
    c = dk.deflection_check(Q_(50, "psf"), Q_(6, "ft"), Q_(29500, "ksi"), Q_(0.169, "inch**4/ft"))
    assert mag(c["limit"], "inch") == pytest.approx(0.3) and c["ok"]
    wd = dk.load_for_deflection(Q_(6, "ft"), Q_(29500, "ksi"), Q_(0.169, "inch**4/ft"))
    assert mag(dk.deflection(wd, Q_(6, "ft"), Q_(29500, "ksi"), Q_(0.169, "inch**4/ft")), "inch") == pytest.approx(0.3)


def test_uplift_reactions_sidelaps_and_tables():
    cap = dk.uplift_capacity(Q_(181, "lbf"), 4, Q_(6, "ft"))
    assert mag(cap, "psf") == pytest.approx(181 / 4.5)
    u = dk.uplift_check(Q_(-47.3, "psf"), Q_(181, "lbf"), 7, Q_(6, "ft"), dead_resisting=Q_(6.1, "psf"))
    assert mag(u["demand"], "psf") == pytest.approx(47.3 - 0.9 * 6.1) and u["ok"]
    R = dk.reactions(Q_(100, "psf"), Q_(6, "ft"))
    assert mag(R["end"], "plf") == pytest.approx(240) and mag(R["interior"], "plf") == pytest.approx(660)
    assert dk.min_sidelap_connectors(Q_(6, "ft")) == 1
    assert dk.min_sidelap_connectors(Q_(6, "ft"), Q_(24, "inch")) == 2
    assert mag(dk.diaphragm_design_strength(Q_(480, "plf"), phi=0.7), "plf") == pytest.approx(336)
    assert mag(dk.diaphragm_design_strength(Q_(980, "plf"), omega=2.35), "plf") == pytest.approx(417.02, abs=0.01)
    rows = [dict(gage=20, ns=2, Sn=480, G=12.0, cost=1), dict(gage=20, ns=3, Sn=614, G=16.2, cost=2)]
    assert dk.table_lookup(rows, gage=20, ns=3)["Sn"] == 614
    assert dk.interp_strict([2, 3], [480, 614], 2.5) == pytest.approx(547)
    with pytest.raises(ValueError):
        dk.interp_strict([2, 3], [480, 614], 4)
    assert dk.interp_bilinear_strict([0, 1], [0, 1], [[0, 1], [1, 2]], 0.5, 0.5) == pytest.approx(1.0)
    assert dk.select_cheapest(rows, lambda r: r["Sn"] * 0.7 >= 400)["ns"] == 3
    g = dk.gravity_check(Q_(60, "psf"), Q_(6, "ft"), Q_(0.192, "inch**3/ft"), Q_(40, "ksi"), Q_(29500, "ksi"),
                         Q_(0.169, "inch**4/ft"), R_end_allow=Q_(1180, "plf"))
    assert g["ok"] and g["bending_ratio"] == pytest.approx(60 / 106.44, rel=1e-3)


def test_relative_deflection_references():
    # frame lines of unequal stiffness at both ends, load in y: the roof translates and rotates in plan
    m = di.PlaneDiaphragm.uniform(100, 60, 5.0)
    m.set_membrane(Q_(2900, "kip/ft"), Q_(13920, "kip/ft"), Q_(10.0, "kip/inch"))
    EA = Q_(3.0, "inch**2") * Q_(29000, "ksi")
    for p0, p1 in [((0, 0), (100, 0)), ((0, 60), (100, 60))]:
        m.add_bar_line(p0, p1, EA, "chord")
    m.add_spring(50, 0, "x", Q_(500, "kip/inch"), "S")
    for y in (15, 45):
        m.add_spring(0, y, "y", Q_(50, "kip/inch"), "W")
        m.add_spring(100, y, "y", Q_(400, "kip/inch"), "E")
    m.add_total_area_load(Fy=Q_(40, "kip"))
    r = m.solve()
    el = r.support_displacements("y")
    assert set(el) == {"W", "E"} and el["W"][0] > el["E"][0] > 0
    line, mean, wtd = (mag(r.relative_deflection("y", reference=k), "inch") for k in ("line", "mean", "weighted"))
    assert 0 < line < mean < wtd      # the weighted reference keeps the rotation: an envelope
    assert mag(r.relative_deflection("y"), "inch") == pytest.approx(mean)
    with pytest.raises(ValueError):
        r.relative_deflection("y", reference="max")
