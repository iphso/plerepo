"""Early-age concrete and formwork: maturity (ASTM C1074), strength gain (ACI 209R-92, fib MC2010),
formwork pressure (ACI 347R-14), shoring / reshoring loads (Grundy-Kabaila).

Sources:
- ASTM C1074-19 Eqs. 1-3 and Appendix X1 defaults (T0 = -10 degC, Q = 5000 K): a constant
  reference-temperature history must give te = t by both equivalent-age functions; the
  Arrhenius age-conversion factor at 30 degC with Q = 5000 K is 1.755 (two methods: closed form).
- ACI 209R-92 Eq. 2-1 / Table 2.2.1: 7-day ratio 7/(4 + 0.85 x 7) = 0.70 (moist-cured Type I).
- fib Model Code 2010 Eq. 5.1-51: beta_cc(7 d, s = 0.25) = exp(0.25 (1 - 2)) = 0.7788.
- ACI 347R-14 Eqs. 4.2.2.1a(a)/(b)/(c), US customary vs the independent SI Eqs. 4.2.2.1b(a)/(b)/(c)
  (the standard gives both; they agree to < 0.5 %); clause, equation and table numbers and the
  Table 4.2.2.1a(b) Cc values checked against the ACI excerpt
  https://www.concrete.org/Portals/0/Files/PDF/CEU-347R-14.pdf (pp. 7-9).
- Grundy & Kabaila (1963): two levels of shores, shores-only cycle -> maximum slab load 2.25 D;
  traced by hand stage by stage below.
"""

import math

import pytest

from plephys.construct import formwork as fw
from plephys.construct import maturity as mt
from plephys.units import Q_, UnitsError

C = lambda v: Q_(v, "degC")


def test_nurse_saul_and_equivalent_age_reference_temperature():
    T = Q_([20.0] * 168, "degC")
    assert mt.nurse_saul_maturity(T, interval=Q_(1, "hour"))["M_degC_h"] == pytest.approx(30 * 168)
    # at the reference temperature both equivalent-age functions return the real age
    assert mt.equivalent_age(T, interval=Q_(1, "hour"))["te_hours"] == pytest.approx(168)
    assert mt.equivalent_age_nurse_saul(T, interval=Q_(1, "hour"))["te_hours"] == pytest.approx(168)


def test_age_conversion_factor_30C():
    T = Q_([30.0] * 24, "degC")
    te = mt.equivalent_age(T, interval=Q_(1, "hour"))["te_hours"] / 24
    assert te == pytest.approx(math.exp(5000 * (1 / 293.15 - 1 / 303.15)), rel=1e-12)
    assert te == pytest.approx(1.755, abs=0.001)
    assert mt.equivalent_age_nurse_saul(T, interval=Q_(1, "hour"))["te_hours"] / 24 == pytest.approx(40 / 30)
    # degF input gives the same answer
    TF = Q_([86.0] * 24, "degF")
    assert mt.equivalent_age(TF, interval=Q_(1, "hour"))["te_hours"] / 24 == pytest.approx(te, rel=1e-9)


def test_nurse_saul_from_readings_and_datum_cutoff():
    r = mt.nurse_saul_maturity(Q_([10, 20, 30], "degC"), times=Q_([0, 12, 24], "hour"))
    # trapezoid: (15+10) x 12 + (25+10) x 12 = 720 degC h
    assert r["M_degC_h"] == pytest.approx(720) and r["M_degF_h"] == pytest.approx(1296)
    cold = mt.nurse_saul_maturity(Q_([-15, -12], "degC"), interval=Q_(6, "hour"))
    assert cold["M_degC_h"] == 0
    with pytest.raises(UnitsError):
        mt.nurse_saul_maturity([20, 20], interval=Q_(1, "hour"))


def test_strength_maturity_fits_recover_relationship():
    M = [500, 1000, 2000, 4000, 8000]
    S_log = [1000 + 600 * math.log(m / 500) for m in M]
    f = mt.fit_strength_maturity(M, Q_(S_log, "psi"), form="log")
    assert f["b_psi"] == pytest.approx(600) and f["r2"] == pytest.approx(1.0)
    assert mt.strength_from_maturity(f, 3000).magnitude == pytest.approx(1000 + 600 * math.log(6))
    assert mt.maturity_for_strength(f, Q_(2500, "psi")) == pytest.approx(500 * math.exp(1500 / 600))
    t = [12, 24, 72, 168, 672]
    S_h = [6000 * 0.02 * (x - 4) / (1 + 0.02 * (x - 4)) for x in t]
    h = mt.fit_strength_maturity(t, Q_(S_h, "psi"), form="hyperbolic")
    assert (h["Su_psi"], h["k"], h["t0"]) == pytest.approx((6000, 0.02, 4), rel=1e-4)
    assert mt.maturity_for_strength(h, Q_(3000, "psi")) == pytest.approx(54, rel=1e-4)


def test_aci209_and_mc2010():
    r = mt.aci209_strength(Q_(4000, "psi"), Q_(7, "day"))
    assert r["ratio"] == pytest.approx(7 / 9.95) and r["fc_t"].magnitude == pytest.approx(2814.07, abs=0.01)
    assert mt.aci209_strength(Q_(4000, "psi"), Q_(28, "day"))["ratio"] == pytest.approx(28 / 27.8)
    assert mt.aci209_strength(Q_(5000, "psi"), Q_(3, "day"), cement="III")["ratio"] == pytest.approx(3 / (2.3 + 2.76))
    # inverse
    assert mt.aci209_age_for_strength(Q_(4000, "psi"), Q_(2814.07035, "psi")).magnitude == pytest.approx(7, rel=1e-6)
    with pytest.raises(ValueError, match="never reached"):
        mt.aci209_age_for_strength(Q_(4000, "psi"), Q_(4800, "psi"))
    m = mt.mc2010_strength(Q_(4000, "psi"), Q_(7, "day"), "42.5N")
    assert m["beta_cc"] == pytest.approx(math.exp(-0.25)) and m["beta_cc"] == pytest.approx(0.7788, abs=1e-4)


def test_stripping_check_and_strike_day():
    r = mt.stripping_check(Q_(2800, "psi"), Q_(4000, "psi"), Q_(150, "psf"), Q_(200, "psf"))
    assert r["capacity_ratio"] == pytest.approx(math.sqrt(0.7)) and r["ok"]
    assert r["required_fc_t"].magnitude == pytest.approx(4000 * 0.75 ** 2)
    lin = mt.stripping_check(Q_(2800, "psi"), Q_(4000, "psi"), Q_(150, "psf"), Q_(200, "psf"), mode="linear",
                             min_ratio=0.75)
    assert not lin["ok"]
    assert mt.strike_day(20, 7, True) == {"strike_from": 27.0, "reshore_from": 27.0, "reshore_until": 48.0}
    assert mt.strike_day(20, 7, False)["strike_from"] == 48.0


# ---------------------------------------------------------------- ACI 347R-14

def test_formwork_pressure_us_equations():
    w1 = fw.formwork_pressure("wall", Q_(5, "ft/hour"), Q_(70, "degF"), Q_(12, "ft"))
    assert w1["Cmax"].magnitude == pytest.approx(150 + 9000 * 5 / 70)
    assert "4.2.2.1a(b)" in w1["equation"]
    w2 = fw.formwork_pressure("wall", Q_(10, "ft/hour"), Q_(70, "degF"), Q_(20, "ft"))
    assert w2["Cmax"].magnitude == pytest.approx(1170.0) and "4.2.2.1a(c)" in w2["equation"]
    # same R < 7 but taller than 14 ft -> Eq. 4.2.2.1a(c)
    w3 = fw.formwork_pressure("wall", Q_(5, "ft/hour"), Q_(70, "degF"), Q_(16, "ft"))
    assert w3["Cmax"].magnitude == pytest.approx(150 + 43400 / 70 + 2800 * 5 / 70)
    # column capped at hydrostatic
    c = fw.formwork_pressure("column", Q_(10, "ft/hour"), Q_(50, "degF"), Q_(12, "ft"), Cc=1.2)
    assert c["Cmax"].magnitude == pytest.approx(1800) and c["governed_by"] == "hydrostatic"
    # minimum 600 Cw governs a slow, warm pour
    lo = fw.formwork_pressure("wall", Q_(1, "ft/hour"), Q_(90, "degF"), Q_(10, "ft"))
    assert lo["Cmax"].magnitude == pytest.approx(600)
    assert fw.formwork_pressure("wall", Q_(16, "ft/hour"), Q_(70, "degF"), Q_(10, "ft"))["Cmax"].magnitude == 1500


@pytest.mark.parametrize("el,R,T,h", [("wall", 5, 70, 12), ("wall", 10, 70, 20), ("column", 4, 60, 12),
                                      ("wall", 12, 50, 18)])
def test_formwork_pressure_si_agrees(el, R, T, h):
    # 145 pcf = 2323 kg/m3: Cw = 1.0 in both columns of Table 4.2.2.1a(c) (150 pcf = 2403 kg/m3
    # falls just above the SI 2400 kg/m3 limit, so the SI table gives Cw = 1.036 there)
    us = fw.formwork_pressure(el, Q_(R, "ft/hour"), Q_(T, "degF"), Q_(h, "ft"), w=Q_(145, "lb/ft**3"))
    si = fw.formwork_pressure_si(el, Q_(R, "ft/hour").to("m/hour"), Q_(T, "degF").to("degC"), Q_(h, "ft").to("m"),
                                 w=Q_(145, "lb/ft**3").to("kg/m**3"))
    assert si["Cmax"].to("psf").magnitude == pytest.approx(us["Cmax"].magnitude, rel=0.005)


def test_cw_cc_tables():
    assert fw.cw_factor(Q_(145, "pcf")) == 1.0
    assert fw.cw_factor(Q_(120, "pcf")) == pytest.approx(0.5 * (1 + 120 / 145))
    assert fw.cw_factor(Q_(80, "pcf")) == 0.80
    assert fw.cw_factor(Q_(160, "pcf")) == pytest.approx(160 / 145)
    assert fw.cc_factor("I") == 1.0 and fw.cc_factor("III", retarder=True) == 1.2
    assert fw.cc_factor("I", fly_ash_pct=25) == 1.2 and fw.cc_factor("I", fly_ash_pct=25, retarder=True) == 1.4
    assert fw.cc_factor("I", slag_pct=75) == 1.4
    # ACI 347R-14 Table 4.2.2.1a(b): >= 70 % slag or >= 40 % fly ash -> 1.4 without, 1.5 with retarder
    assert fw.cc_factor("I", slag_pct=75, retarder=True) == 1.5
    assert fw.cc_factor("I", fly_ash_pct=40) == 1.4 and fw.cc_factor("I", slag_pct=70, retarder=True) == 1.5
    # SI Cw column of Table 4.2.2.1a(c)
    si = fw.formwork_pressure_si("wall", Q_(1, "m/hour"), Q_(30, "degC"), Q_(3, "m"), w=Q_(2000, "kg/m**3"))
    assert si["Cmax"].magnitude == pytest.approx(max(0.80, 0.5 * (1 + 2000 / 2320)) * 30)


def test_aci347r14_horizontal_load_4232():
    """ACI 347R-14 4.2.3.2 (CEU-347R-14 excerpt p. 9): elevated floor formwork horizontal load not
    less than 100 lb/linear ft of floor edge or 2 percent of total dead load, whichever is greater."""
    a = fw.formwork_lateral_load(dead_load=Q_(200, "kip"), edge_length=Q_(30, "ft"))
    assert a["H"].to("lbf").magnitude == pytest.approx(4000) and a["governs"] == "notional"
    b = fw.formwork_lateral_load(dead_load=Q_(100, "kip"), edge_length=Q_(30, "ft"))
    assert b["H"].to("lbf").magnitude == pytest.approx(3000) and b["governs"] == "edge_minimum"


def test_slab_design_load_and_lateral():
    d = fw.slab_form_design_load(Q_(8, "inch"), formwork=Q_(10, "psf"), live=Q_(50, "psf"))
    assert d["concrete"].magnitude == pytest.approx(100) and d["total"].magnitude == pytest.approx(160)
    lat = fw.formwork_lateral_load(dead_load=Q_(200, "kip"), edge_length=Q_(30, "ft"),
                                   wind_pressure=Q_(12, "psf"), exposed_area=Q_(100, "ft**2"))
    assert lat["governs"] == "notional" and lat["H"].magnitude == pytest.approx(4000)


def test_select_shore_grid_catalogue():
    posts = [{"post_type": "P9", "max_extension": "9 ft", "capacity": "11000 lbf", "cost": 3},
             {"post_type": "P13", "max_extension": "13 ft", "capacity": "8000 lbf", "cost": 4},
             {"post_type": "P16", "max_extension": "16 ft", "capacity": "6000 lbf", "cost": 5}]
    r = fw.select_shore_grid(Q_(400, "psf"), Q_(12, "ft"), posts, [3.0, 3.5, 4.0, 4.5], area=Q_(800, "ft**2"))
    b = r["best"]
    # P13 at 4 ft: 6400 lb <= 8000; 50 posts x 4 = 200 (P13 at 4.5 ft: 8100 lb > 8000)
    assert (b["post_type"], b["spacing_ft"], b["posts"], b["cost"]) == ("P13", 4.0, 50, 200)
    assert all(o["post_type"] != "P9" for o in r["feasible"])
    assert fw.shore_count(Q_(8, "ft"), Lx=Q_(30, "ft"), Ly=Q_(40, "ft"), method="grid") == 30
    assert fw.shore_count(Q_(8, "ft"), area=Q_(800, "ft**2")) == 13


def test_grundy_kabaila_two_levels_hand_trace():
    r = fw.shoring_cycle(n_shored=2, n_reshored=0, n_floors=8)
    h = r["history"]
    # stage 2: floor 2 cast on two levels of shores to the rigid ground
    assert h[1]["shores"] == {1: 2.0, 2: 1.0} and h[1]["slabs"] == {1: 0.0, 2: 0.0}
    # strip level 1: the two hardened slabs share the 2D released
    assert h[2]["slabs"] == {1: 1.0, 2: 1.0} and h[2]["shores"] == {2: 0.0}
    # cast floor 3: 1D shared by floors 1 and 2
    assert h[3]["slabs"] == {1: 1.5, 2: 1.5, 3: 0.0} and h[3]["shores"] == {2: 0.5, 3: 1.0}
    # strip level 2: +0.5 on floors 2-3, -0.5 back off floor 1
    assert h[4]["slabs"] == {1: 1.0, 2: 1.75, 3: 0.25}
    # cast floor 4: floor 2 reaches 2.25 D, the Grundy-Kabaila maximum for two shored levels
    assert h[5]["slabs"][2] == pytest.approx(2.25)
    assert r["max_slab_ratio"] == pytest.approx(2.25) and not r["warnings"]


def test_grundy_kabaila_more_levels_and_reshores():
    assert fw.shoring_cycle(1, 0, 8)["max_slab_ratio"] == pytest.approx(2.0)
    assert fw.shoring_cycle(3, 0, 12)["max_slab_ratio"] == pytest.approx(64 / 27)
    # one level shored + reshored levels: load shared by more slabs
    assert fw.shoring_cycle(1, 1, 10)["max_slab_ratio"] == pytest.approx(1.5)
    assert fw.shoring_cycle(1, 2, 10)["max_slab_ratio"] == pytest.approx(4 / 3)
    # equilibrium at every stage: slabs + ground reaction = total placed
    r = fw.shoring_cycle(2, 1, 6, construction_load=0.5)
    for st in r["history"]:
        placed = len(st["slabs"]) + (0.5 if st["op"]["op"] == "add" and st["op"]["load"] > 0 else 0)
        ground = st["shores"].get(1, 0.0)
        assert sum(st["slabs"].values()) + ground == pytest.approx(placed)


def test_shoring_sequence_stiffness_weighting():
    ops = [{"op": "cast", "floor": 1}, {"op": "cast", "floor": 2}, {"op": "remove", "level": 1},
           {"op": "cast", "floor": 3}]
    r = fw.shoring_sequence(ops, stiffness={1: 1.0, 2: 0.5})
    # strip level 1 (2D) shared 2:1 by floors 1 and 2
    assert r["history"][2]["slabs"][1] == pytest.approx(4 / 3)
    assert r["history"][2]["slabs"][2] == pytest.approx(2 / 3)


# Published Grundy-Kabaila maxima: Concrete Construction Engineering Handbook, 2nd ed. (Nawy, ed.,
# CRC 2008), Ch. 8 "Construction Loading in High-Rise Buildings", Table 8.1 (Grundy and Kabaila
# 1963: m = 2 -> 2.25, m = 3 -> 2.36, m = 4 -> 2.43, converged 2.00) and Table 8.2 (after Lasisi
# and Ng, Concrete Int. 1(2) 1979). Kajewski & Hampson (QUT eprint 4051) reproduce the classic
# three-level example as 2.37 (64/27 = 2.370 exactly with equal slab stiffness).
@pytest.mark.parametrize("m,r,slab,prop", [
    (2, 0, 2.25, 2.0), (3, 0, 2.36, 3.0), (4, 0, 2.43, None),
    (1, 1, 1.50, 1.0), (1, 2, 1.34, 1.0), (1, 3, 1.25, 1.0), (1, 4, 1.20, 1.0), (1, 5, 1.17, 1.0),
    (2, 1, 1.83, 2.0), (3, 1, 2.10, 3.0)])
def test_grundy_kabaila_published_maxima(m, r, slab, prop):
    res = fw.shoring_cycle(m, r, 24)
    assert res["max_slab_ratio"] == pytest.approx(slab, abs=0.015)
    if prop is not None:
        assert res["max_shore_ratio"] == pytest.approx(prop, abs=0.01)


@pytest.mark.parametrize("m", [2, 3])
def test_grundy_kabaila_converged_upper_floors(m):
    # Handbook Table 8.1 / 8.2: converged maximum slab ratio 2.00 for shores-only cycles
    h = fw.shoring_cycle(m, 0, 24)["history"]
    assert max(max(st["slabs"].values()) for st in h[-3 * 2:]) == pytest.approx(2.0, abs=0.01)
