"""Relay / fuse time-current characteristics and coordination.

References: IEEE C37.112-2018 Table 1 (A, B, p, tr); IEC 60255-151:2009 Table 1 (k, alpha).
Published check values: IEC standard inverse at 10x pickup, TMS 1 -> 2.97 s (the classic
"3-second curve", Alstom/GE NPAG ch. 9 Table 9.1 / Figure 9.4); C37.112 curves cross at
the definition t(M=5)... computed directly from the equation.
"""

import math

import pytest

from plephys.elec import protection as pr
from plephys.units import UnitsError


def test_iec_standard_inverse_3s_curve():
    r = pr.relay_time("1000 A", "100 A", 1.0, family="IEC", curve="SI")
    assert r["t"].to("s").magnitude == pytest.approx(2.971, abs=1e-3)
    r = pr.relay_time("2000 A", "100 A", 0.1, family="IEC", curve="SI")
    assert r["t"].to("s").magnitude == pytest.approx(0.14 * 0.1 / (20 ** 0.02 - 1), rel=1e-12)
    # IEC VI at 10x, TMS 1: 13.5/9 = 1.5 s ; EI: 80/99 = 0.808 s ; LTI 120/9 = 13.33 s
    assert pr.relay_time("10 A", "1 A", 1, "IEC", "VI")["t"].m == pytest.approx(1.5)
    assert pr.relay_time("10 A", "1 A", 1, "IEC", "EI")["t"].m == pytest.approx(80 / 99)
    assert pr.relay_time("10 A", "1 A", 1, "IEC", "LTI")["t"].m == pytest.approx(120 / 9)


def test_ieee_c37112_curves():
    # VI, TD 1, M = 5: 19.61/24 + 0.491
    assert pr.relay_time("500 A", "100 A", 1, "IEEE", "VI")["t"].m == pytest.approx(19.61 / 24 + 0.491)
    # EI, TD 2, M = 10: 2 (28.2/99 + 0.1217)
    assert pr.relay_time("10 A", "1 A", 2, "IEEE", "EI")["t"].m == pytest.approx(2 * (28.2 / 99 + 0.1217))
    mi = pr.relay_time("3 A", "1 A", 1, "IEEE", "MI")["t"].m
    assert mi == pytest.approx(0.0515 / (3 ** 0.02 - 1) + 0.114)
    assert not pr.relay_time("90 A", "100 A", 1)["trips"]
    rs = pr.relay_reset_time("50 A", "100 A", 1, "IEEE", "VI")
    assert rs.m == pytest.approx(21.6 / 0.75)


def test_inverse_functions_roundtrip():
    t = pr.relay_time("1234 A", "200 A", 3.3, "IEEE", "VI")["t"]
    I = pr.relay_current_for_time(t, "200 A", 3.3, "IEEE", "VI")
    assert I.m == pytest.approx(1234, rel=1e-9)
    td = pr.relay_td_for_time(t, "1234 A", "200 A", "IEEE", "VI")
    assert td == pytest.approx(3.3, rel=1e-12)


def test_instantaneous_element():
    r = pr.relay_time("5000 A", "100 A", 5, "IEEE", "VI", I_instantaneous="4000 A",
                      t_instantaneous="0.05 s")
    assert r["element"] == "50" and r["t"].m == pytest.approx(0.05)


FUSE = [("200 A", "300 s"), ("400 A", "10 s"), ("1000 A", "0.5 s"), ("3000 A", "0.01 s")]


def test_fuse_curve_loglog():
    # midpoint in log space between (400, 10) and (1000, 0.5)
    i = math.sqrt(400 * 1000)
    t = pr.curve_time(f"{i} A", FUSE)
    assert t.m == pytest.approx(math.sqrt(10 * 0.5), rel=1e-12)
    assert pr.curve_time("150 A", FUSE) is None
    assert pr.curve_time("5000 A", FUSE).m == pytest.approx(0.01)
    assert pr.curve_current(t, FUSE).m == pytest.approx(i, rel=1e-9)
    # dict form + I_scale (breaker curve in multiples of rating)
    t2 = pr.curve_time("800 A", {"I_A": [1, 2, 5, 15], "t_s": [300, 10, 0.5, 0.01]}, I_scale="200 A")
    assert t2.m == pytest.approx(pr.curve_time("800 A", FUSE).m, rel=1e-12)


def test_coordination_margin():
    down = {"type": "curve", "points": FUSE}
    up_good = {"type": "relay", "I_pickup": "300 A", "TD": 4, "family": "IEEE", "curve": "VI"}
    up_bad = {"type": "definite", "I_pickup": "350 A", "t": "0.3 s"}   # faster than the fuse
    g = pr.coordination_margin(down, up_good, "400 A", "3000 A", CTI="0.2 s")
    b = pr.coordination_margin(down, up_bad, "400 A", "3000 A", CTI="0.2 s")
    assert g["ok"] and not b["ok"]
    assert g["min_margin"].m >= 0.2 and b["min_margin"].m < 0


def test_conductor_withstand_icea():
    # (I/A)^2 t = 0.0297 log10((T2+234)/(T1+234)), 500 kcmil Cu, 75->250 degC, 1 s
    I = pr.conductor_short_circuit_withstand("500 kcmil", "1 s")
    expect = 500e3 * math.sqrt(0.0297 * math.log10(484 / 309))
    assert I.to("A").m == pytest.approx(expect, rel=1e-9)
    assert I.to("kA").m == pytest.approx(38.0, abs=0.2)
    # I^2 t constant
    I4 = pr.conductor_short_circuit_withstand("500 kcmil", "4 s")
    assert I4.m == pytest.approx(I.m / 2, rel=1e-12)


def test_units_required():
    with pytest.raises(UnitsError):
        pr.relay_time(1000, "100 A", 1)


def test_sel_curves_match_sel_manuals():
    """SEL-487E Instruction Manual (date code 20090626) Table 4.3 "US Operate and Reset Curve
    Equations" and Table 4.4 "IEC Operate and Reset Curve Equations"; SEL-751A Instruction Manual
    (20090501) Tables 4.13/4.14 (copies: https://docs.ips.us/docs/W1003551.pdf,
    https://docs.ips.us/docs/W1002253.pdf). U4 is printed differently in the two manuals."""
    pub = {  # (A, B, p, tr) as printed
        "U1": (0.0104, 0.0226, 0.02, 1.08), "U2": (5.95, 0.180, 2, 5.95),
        "U3": (3.88, 0.0963, 2, 3.88), "U4": (5.64, 0.02434, 2, 5.64),
        "U4_751A": (5.67, 0.0352, 2, 5.67), "U5": (0.00342, 0.00262, 0.02, 0.323),
        "C1": (0.14, 0, 0.02, 13.5), "C2": (13.5, 0, 1, 47.3), "C3": (80, 0, 2, 80),
        "C4": (120, 0, 1, 120), "C5": (0.05, 0, 0.04, 4.85),
    }
    for k, v in pub.items():
        assert pr.SEL_CURVES[k] == pytest.approx(v), k
    # U3, TD 5, M 4: 5 (0.0963 + 3.88/15)
    assert pr.relay_time("4 A", "1 A", 5, "SEL", "U3")["t"].m == pytest.approx(5 * (0.0963 + 3.88 / 15))
    # C5 at M 10, TD 0.5: 0.5 * 0.05/(10^0.04 - 1)
    assert pr.relay_time("10 A", "1 A", 0.5, "SEL", "C5")["t"].m == pytest.approx(
        0.025 / (10 ** 0.04 - 1))
    # reset: U2 M 0.5 TD 2 -> 2*5.95/0.75; C4 resets with (1 - M): TD 1, M 0.5 -> 240 s
    assert pr.relay_reset_time("0.5 A", "1 A", 2, "SEL", "U2").m == pytest.approx(2 * 5.95 / 0.75)
    assert pr.relay_reset_time("0.5 A", "1 A", 1, "SEL", "C4").m == pytest.approx(240.0)
