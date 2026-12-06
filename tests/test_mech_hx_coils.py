"""Heat exchangers (mech.heat_exchangers) and cooling-coil process lines (mech.coils)."""

import math

import ht
import pytest

from plephys.mech import coils as co
from plephys.mech import heat_exchangers as hx
from plephys.mech import psychro as ps
from plephys.units import Q_

CASES = [(0.25, 0.0), (0.5, 0.3), (1.0, 0.5), (2.0, 0.75), (4.0, 1.0), (6.0, 0.9)]
HT_NAMES = {"counterflow": "counterflow", "parallel": "parallel", "crossflow_unmixed": "crossflow",
            "crossflow_unmixed_approx": "crossflow approximate",
            "crossflow_cmax_mixed": "crossflow, mixed Cmax", "crossflow_cmin_mixed": "crossflow, mixed Cmin"}


@pytest.mark.parametrize("cfg", list(HT_NAMES))
def test_effectiveness_matches_ht_library_and_inverts(cfg):
    for ntu, cr in CASES:
        e = hx.effectiveness(ntu, cr, cfg)
        if cr > 0:
            assert e == pytest.approx(ht.effectiveness_from_NTU(ntu, cr, HT_NAMES[cfg]), rel=1e-6)
        else:
            assert e == pytest.approx(1 - math.exp(-ntu))
        if cfg != "parallel" or ntu < 4:
            assert hx.ntu_from_effectiveness(e, cr, cfg) == pytest.approx(ntu, rel=1e-6)


def test_shell_tube_multi_shell_matches_ht():
    for n in (1, 2, 3, 4):
        for ntu, cr in [(1.0, 0.5), (3.0, 0.8), (2.0, 0.999)]:
            e = hx.effectiveness(ntu, cr, "shell_tube", n)
            assert e == pytest.approx(ht.effectiveness_from_NTU(ntu, cr, "S&T", n_shell_tube=n), rel=1e-9)
            assert hx.ntu_from_effectiveness(e, cr, "shell_tube", n) == pytest.approx(ntu, rel=1e-6)
        # Cr = 1 limit (ht divides by zero there): N e1 / (1 + (N-1) e1), continuous with Cr -> 1
        assert hx.effectiveness(2.0, 1.0, "shell_tube", n) == pytest.approx(
            hx.effectiveness(2.0, 1 - 1e-7, "shell_tube", n), rel=1e-5)


def test_crossflow_both_mixed_limits():
    # Incropera Table 11.3 form; at Cr -> 0 must tend to 1 - exp(-NTU)
    assert hx.effectiveness(2.0, 1e-6, "crossflow_both_mixed") == pytest.approx(1 - math.exp(-2), rel=1e-4)
    assert hx.effectiveness(1.0, 1.0, "crossflow_both_mixed") < hx.effectiveness(1.0, 1.0, "crossflow_unmixed")


def test_bowman_F_chart_value_and_three_methods():
    # Bowman 1-2 exchanger, R = 1, P = 0.5: F = 0.802 (hand-evaluated closed form; TEMA chart ~0.80)
    assert hx.f_bowman_1_2(0.5, 1.0) == pytest.approx(0.8023, abs=1e-4)
    for temps, shells in [((100, 60, 30, 60), 1), ((100, 60, 30, 70), 2), ((150, 90, 20, 80), 1),
                          ((200, 120, 40, 140), 2)]:
        r = hx.f_correction(*(Q_(t, "degC") for t in temps), shells=shells)
        assert r["F"] == pytest.approx(r["F_bowman"], rel=1e-8)
        assert r["F"] == pytest.approx(ht.F_LMTD_Fakheri(*temps, shells=shells), rel=1e-8)
    # beyond the 1-shell limit -> error
    with pytest.raises(ValueError):
        hx.f_correction(Q_(100, "degC"), Q_(40, "degC"), Q_(30, "degC"), Q_(90, "degC"))


def test_incropera_example_11_1_concentric_tube():
    # Incropera & DeWitt 6e/7e Example 11.1: oil 0.1 kg/s cp 2131, 100 -> 60 C; water 0.2 kg/s
    # cp 4178 in at 30 C; Di = 25 mm, hi = 2250, ho = 38.8 W/m2K -> q = 8524 W, Tc,o = 40.2 C,
    # dTlm = 43.2 C, U = 38.1 W/m2K, L = 65.9 m.
    U = hx.overall_u(Q_(2250, "W/(m**2*K)"), Q_(38.8, "W/(m**2*K)"))["U_o"]
    assert U.m == pytest.approx(38.1, abs=0.05)
    Ch = hx.capacity_rate(Q_(0.1, "kg/s"), Q_(2131, "J/(kg*K)"))
    Cc = hx.capacity_rate(Q_(0.2, "kg/s"), Q_(4178, "J/(kg*K)"))
    s = hx.size_ua(Ch, Cc, Q_(100, "degC"), Q_(30, "degC"), T_hot_out=Q_(60, "degC"))
    assert s["q"].to("W").m == pytest.approx(8524, abs=1)
    assert s["T_cold_out"].m == pytest.approx(40.2, abs=0.05)
    assert s["LMTD"].m == pytest.approx(43.2, abs=0.05)
    assert s["UA"].m == pytest.approx(s["UA_lmtd"].m, rel=1e-8)       # eps-NTU == LMTD route
    L = s["UA"].m / (U.m * math.pi * 0.025)
    assert L == pytest.approx(65.9, abs=0.3)
    # rating with that UA returns the design outlet temperature
    r = hx.rate(s["UA"], Ch, Cc, Q_(100, "degC"), Q_(30, "degC"))
    assert r["T_hot_out"].m == pytest.approx(60.0, abs=1e-6)


def test_size_ua_shell_tube_lmtd_and_ntu_agree():
    Ch, Cc = Q_(5000, "W/K"), Q_(8000, "W/K")
    s = hx.size_ua(Ch, Cc, Q_(90, "degC"), Q_(20, "degC"), T_hot_out=Q_(45, "degC"), config="shell_tube")
    assert s["UA"].m == pytest.approx(s["UA_lmtd"].m, rel=1e-8)
    assert 0.75 < s["F"] < 1


def test_overall_u_tube_with_wall_and_fouling():
    # hand: Do/Di = 1.2; 1/Uo = 1.2(1/1000 + 0.0002) + 0.012 ln1.2/(2*50) + 0.0001 + 1/500
    r = hx.overall_u(Q_(1000, "W/(m**2*K)"), Q_(500, "W/(m**2*K)"), D_i=Q_(20, "mm"), D_o=Q_(24, "mm"),
                     k_wall=Q_(50, "W/(m*K)"), R_f_i=Q_(0.0002, "m**2*K/W"), R_f_o=Q_(0.0001, "m**2*K/W"))
    inv = 1.2 * (1e-3 + 2e-4) + 0.024 * math.log(1.2) / (2 * 50) + 1e-4 + 1 / 500
    assert r["U_o"].m == pytest.approx(1 / inv, rel=1e-10)
    assert r["U_i"].m == pytest.approx(1.2 / inv, rel=1e-10)
    f = hx.fouled_u(r["U_clean_o"], Q_(0.0002 * 1.2 + 0.0001, "m**2*K/W"))
    assert f["U_fouled"].m == pytest.approx(r["U_o"].m, rel=1e-10)


def test_plate_hx_geometry_and_martin():
    g = hx.plate_hx_channels(51, Q_(0.5, "m"), Q_(3, "mm"), Q_(0.6, "m**2"), m_dot_hot=Q_(10, "kg/s"))
    assert g["channels_hot"] == 25 and g["channels_cold"] == 25 and g["area"].m == pytest.approx(29.4)
    assert g["G_hot"].m == pytest.approx(10 / (25 * 0.5 * 0.003))
    h = hx.plate_channel_h(g["G_hot"], g["Dh"], Q_(0.0007, "Pa*s"), Q_(0.62, "W/(m*K)"), 4.5, 45)
    assert h["Nu"] == pytest.approx(ht.Nu_plate_Martin(h["Re"], 4.5, 45))


# ---------------------------------------------------------------------------- coils

def test_adp_bypass_roundtrip():
    se = ps.state(Q_(80, "degF"), T_wb=Q_(67, "degF"))
    for adp, bf in [(50, 0.1), (48, 0.05), (55, 0.2)]:
        sl = co.leaving_state(se, Q_(adp, "degF"), bf)
        r = co.adp_from_states(se, sl)
        # h/W mix linearly; dry bulb nearly so -> ADP recovered within 0.05 F
        assert r["T_adp"].to("degF").m == pytest.approx(adp, abs=0.05)
        assert r["BF_by_W"] == pytest.approx(bf, abs=0.005)
        assert r["state_adp"]["rh"].m == pytest.approx(1.0, abs=1e-6)


def test_bypass_factor_relations():
    assert co.bypass_factor(Q_(80, "degF"), Q_(55, "degF"), Q_(50, "degF")) == pytest.approx(5 / 30)
    assert co.bypass_factor_rows(0.5, 3) == pytest.approx(0.125)
    assert co.bypass_factor_ntu(2.0) == pytest.approx(math.exp(-2))


def test_adp_from_shr_reproduces_shr():
    room = ps.state(Q_(75, "degF"), rh=0.5)
    for shr in (0.65, 0.75, 0.9):
        r = co.adp_from_shr(room, shr)
        # a supply state on the line between ADP and room must give the same SHR
        s_sup = co.leaving_state(room, r["T_adp"], 0.3)
        assert co.sensible_heat_ratio(room, s_sup) == pytest.approx(shr, abs=0.01)


def test_mixing_mass_weighted():
    s1, s2 = ps.state(Q_(75, "degF"), rh=0.5), ps.state(Q_(95, "degF"), T_wb=Q_(78, "degF"))
    m = co.mix(Q_(8000, "cfm"), s1, Q_(2000, "cfm"), s2)
    x = m["mass_fraction_2"]
    assert 0.18 < x < 0.2
    assert m["W"].m == pytest.approx((1 - x) * s1["W"].m + x * s2["W"].m, rel=1e-9)
    assert m["T_db"].to("degF").m == pytest.approx(75 + 20 * x, abs=0.15)  # ~linear in t


def test_coil_process_loads_consistent():
    se = ps.state(Q_(80, "degF"), T_wb=Q_(67, "degF"))
    r = co.coil_process(Q_(10000, "cfm"), se, Q_(50, "degF"), 0.1)
    # 4.5 cfm dh check (standard-air shortcut, ~3 % from the exact mass flow)
    dh = (se["h"] - r["leaving"]["h"]).to("Btu/lb").m
    assert r["total"].to("Btu/hr").m == pytest.approx(4.5 * 10000 * dh, rel=0.04)
    assert 0 < r["SHR"] < 1
