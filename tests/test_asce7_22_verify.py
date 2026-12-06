"""ASCE 7-22 items checked against published numbers (snow drift hd, windward drift, Kz, Kzt).

Sources (the ASCE 7-22 text itself was not available; these reproduce it):
* ASCE 7-22 Commentary C7.6.1 Example 1 (pg 30 psf, lu 30 ft, W2 0.55, 6:12 gable): hd = 2.46 ft,
  unbalanced surcharge 31.1 psf over 9.3 ft - values as encoded in the test suite of
  github.com/runtosolve/SnowDrifts.jl (test/runtests.jl).
* Prose Engineering, "ASCE 7-22 Snow Load Changes" (prose-eng.com/resources/asce-7-22-snow-load-
  changes): Baltimore roof step, pg 60, lu 80 ft, W2 0.45, gamma 21.8 pcf -> hd 3.44 ft,
  windward 2.58 ft; 7-16: pg 25, lu 80 -> hd 3.01 ft.
* ASCE Standards Exchange, "ASCE 7-22 is windward snow drift capped at hc" (windward width =
  eight times the windward drift height = 6 hd).
* ICC "Demystifying Loads: 2024 IBC and ASCE/SEI 7-22" Part 2 slides, ASCE 7-22 Table 26.10-1
  with the 7-22 revisions (iccsafe.org/wp-content/uploads/DemystifyingLoads_24IBC_ASCE7-22_
  EC-85122-Part2.pdf).
* ASCE 7-10 Fig 26.8-1 tabulated K1, K2, K3 (design.medeek.com/resources/documents/
  ASCE7-10_SEC26.8.pdf); same procedure in 7-16.
"""

import math

import pytest

from plephys.struct import asce7_snow as sn
from plephys.struct import asce7_wind as wi
from plephys.units import Q_, mag


def test_hd_7_22_commentary_example_1():
    g = sn.snow_density(Q_(30, "psf"))
    assert mag(g, "pcf_f") == pytest.approx(17.9)
    hd = mag(sn.drift_height(Q_(30, "psf"), Q_(30, "ft"), "7-22", W2=0.55), "ft")
    assert hd == pytest.approx(2.46, abs=0.01)
    # same example, unbalanced gable surcharge hd gamma / sqrt(S) over 8 sqrt(S) hd / 3, S = 2
    r = sn.unbalanced_gable(Q_(30, "psf"), Q_(21, "psf"), Q_(30, "ft"), 6.0, edition="7-22", W2=0.55)
    assert mag(r["surcharge"], "psf") == pytest.approx(31.1, abs=0.3)
    assert mag(r["surcharge_width"], "ft") == pytest.approx(9.3, abs=0.1)


def test_hd_7_22_and_7_16_prose_baltimore_step():
    hd22 = sn.drift_height(Q_(60, "psf"), Q_(80, "ft"), "7-22", W2=0.45, gamma=Q_(21.8, "pcf_f"))
    assert mag(hd22, "ft") == pytest.approx(3.44, abs=0.01)
    # independent evaluation of Eq 7.6-1 written out
    assert mag(hd22, "ft") == pytest.approx(1.5 * math.sqrt(60**0.74 * 80**0.7 * 0.45**1.7 / 21.8))
    ww = sn.windward_drift(Q_(60, "psf"), Q_(80, "ft"), Q_(3.80, "ft"), "7-22", W2=0.45,
                           gamma=Q_(21.8, "pcf_f"))
    assert mag(ww["h"], "ft") == pytest.approx(2.58, abs=0.01)
    assert mag(ww["w"], "ft") == pytest.approx(8 * 2.58, abs=0.1)  # 8 x windward height = 6 hd
    hd16 = sn.drift_height(Q_(25, "psf"), Q_(80, "ft"))
    assert mag(hd16, "ft") == pytest.approx(3.01, abs=0.01)


def test_windward_7_22_truncation_options():
    pg, lu, hc = Q_(60, "psf"), Q_(200, "ft"), Q_(1.5, "ft")
    capped = sn.windward_drift(pg, lu, hc, "7-22", W2=0.45)
    # hc x 8 hc right triangle (O'Rourke, Duntemann & Cocca, STRUCTURE Feb 2025)
    assert capped["truncated"] and mag(capped["h"], "ft") == pytest.approx(1.5)
    assert mag(capped["w"], "ft") == pytest.approx(12.0)
    lit = sn.windward_drift(pg, lu, hc, "7-22", W2=0.45, cap_at_hc=False)
    h = 0.75 * mag(lit["hd"], "ft")
    assert mag(lit["h"], "ft") == pytest.approx(h) and mag(lit["w"], "ft") == pytest.approx(8 * h)
    assert not lit["cap_at_hc"]


def test_hd_7_22_no_lu_floor():
    # Prose Engineering, citing ASCE 7-22 Commentary C7.7: Eq 7.6-1 "no longer needs the old
    # 20 ft minimum lu"; SnowDrifts.jl 7-22 branch likewise applies none.
    a = sn.drift_height(Q_(30, "psf"), Q_(10, "ft"), "7-22", W2=0.5)
    g = mag(sn.snow_density(Q_(30, "psf")), "pcf_f")
    assert mag(a, "ft") == pytest.approx(1.5 * math.sqrt(30**0.74 * 10**0.7 * 0.5**1.7 / g))
    b = sn.drift_height(Q_(30, "psf"), Q_(10, "ft"), "7-22", W2=0.5, lu_min=20)
    assert mag(b, "ft") > mag(a, "ft") > 0
    # 7-16 Fig 7.6-1 keeps its lu >= 20 ft rule by default
    assert sn.drift_height(Q_(30, "psf"), Q_(10, "ft")) == sn.drift_height(Q_(30, "psf"), Q_(20, "ft"))


# ASCE 7-22 Table 26.10-1 values (ICC slides, 7-22 column; D row unchanged from 7-16)
@pytest.mark.parametrize("exp,z,tab", [
    ("B", 15, 0.57), ("B", 40, 0.74), ("B", 50, 0.79), ("B", 60, 0.83),
    ("B", 100, 0.95), ("B", 200, 1.14), ("B", 500, 1.46), ("C", 15, 0.85), ("C", 50, 1.09),
    ("C", 140, 1.34), ("C", 200, 1.44), ("C", 500, 1.74), ("D", 15, 1.03),
])
def test_kz_matches_asce7_22_table_26_10_1(exp, z, tab):
    assert wi.kz(Q_(z, "ft"), exp, "7-22") == pytest.approx(tab, abs=0.006)


def test_kz_7_22_constants_and_d_row_close():
    t = wi.terrain_constants("B", "7-22")
    assert (t["alpha"], mag(t["zg"], "ft"), t["coef"]) == (7.5, 3280.0, 2.41)
    # Exposure D: the 7-22 table kept the 7-16 numbers; the 7-22 formula is within 0.015.
    # B at 30 ft: the table row was left at 0.70 although the formula gives 0.689.
    assert wi.kz(Q_(30, "ft"), "B", "7-22") == pytest.approx(0.70, abs=0.015)
    for z, tab in [(30, 1.16), (100, 1.43), (500, 1.89)]:
        assert wi.kz(Q_(z, "ft"), "D", "7-22") == pytest.approx(tab, abs=0.015)
    # chapter 28 exposure B footnote: 0.70 below 30 ft
    assert wi.kz(Q_(20, "ft"), "B", "7-22", z_min=Q_(30, "ft")) == pytest.approx(0.70, abs=0.015)


@pytest.mark.parametrize("shape,HLh,K1", [("ridge", 0.20, 0.29), ("escarpment", 0.20, 0.17),
                                          ("hill", 0.20, 0.21), ("ridge", 0.50, 0.72),
                                          ("escarpment", 0.40, 0.34), ("hill", 0.45, 0.47)])
def test_kzt_K1_table_fig_26_8_1(shape, HLh, K1):
    r = wi.kzt(shape, Q_(100 * HLh, "ft"), Q_(100, "ft"), Q_(0, "ft"), Q_(0, "ft"), "C")
    assert r["K1"] == pytest.approx(K1, abs=0.006)


@pytest.mark.parametrize("shape,xLh,K2", [("escarpment", 0.5, 0.88), ("escarpment", 2.0, 0.50),
                                          ("ridge", 0.5, 0.67), ("hill", 1.0, 0.33),
                                          ("hill", 2.0, 0.0)])
def test_kzt_K2_table_fig_26_8_1(shape, xLh, K2):
    # downwind of the crest (escarpment mu = 4); "all other cases" mu = 1.5
    r = wi.kzt(shape, Q_(30, "ft"), Q_(100, "ft"), Q_(100 * xLh, "ft"), Q_(0, "ft"), "C", upwind=False)
    assert r["K2"] == pytest.approx(K2, abs=0.006)


@pytest.mark.parametrize("shape,zLh,K3", [("ridge", 0.1, 0.74), ("escarpment", 0.1, 0.78),
                                          ("hill", 0.1, 0.67), ("ridge", 0.5, 0.22),
                                          ("escarpment", 0.6, 0.22), ("hill", 0.6, 0.09)])
def test_kzt_K3_table_fig_26_8_1(shape, zLh, K3):
    r = wi.kzt(shape, Q_(30, "ft"), Q_(100, "ft"), Q_(0, "ft"), Q_(100 * zLh, "ft"), "C")
    assert r["K3"] == pytest.approx(K3, abs=0.006)
