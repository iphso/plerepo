"""Fire correlations and V&V 20 numbers pinned to published worked output.

Sources:
* Klote, J.H., "Method of Predicting Smoke Movement in Atria with Application to Smoke
  Management", NIST IR 5516 (1994), Sec. 5.1-5.2 (NFPA 92B filling equations, constants 1.11 /
  0.28 and 0.91 / -1.45, t-squared range A/H^2 1.0-23) and the ASMET "Example Output (SI Units)":
  steady z: H 30 m, A 5000 m^2, Q 5000 kW, t 200 s -> z 17.4 m;  steady t: H 40, A 10000,
  Q 5000, z 8 m -> 1290 s;  t-squared z: H 30, A 8000, alpha 0.04689 kW/s^2, t 800 s -> 10.7 m;
  t-squared t: H 50, A 12000, alpha 0.04689, z 10 m -> 1237 s.
  https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir5516.pdf
* AtriumCalc v1.1 (Klote, ASHRAE; equations "the same as ... NFPA 92 section 5.5.1.1"),
  Appendix A sample output.  Routine 1 SI: Q 4000 kW, chi 0.7, z 12 m, To 30 C, 101300 Pa ->
  zl 3.97 m, m 67.98 kg/s, Ts 71.2 C, rho 1.025 kg/m^3, V 66.3 m^3/s.  Routine 4A SI: Ts 37.5 C,
  To 21 C, d 3.00 m, gamma 1 -> Vmax 15.35 m^3/s; Ve 10.93 m^3/s -> Smin 2.98 m.  Routine 4B SI:
  Ts 36.5, To 20, d 3.00 -> Vmax 15.38; Ve 8.74 -> Smin 2.66 m.
  https://www.ashrae.org/file%20library/technical%20resources/bookstore/supplemental%20files/atriumcalcreport-v-1-1a.pdf
* Evans & Stroup, NBSIR 85-3167 (1985), Alpert correlations "recast into metric form":
  dT = 16.9 Q^(2/3)/H^(5/3) (r/H <= 0.18), 5.38 (Q/r)^(2/3)/H (r/H > 0.18);
  U = 0.95 (Q/H)^(1/3) (r/H <= 0.15), 0.2 Q^(1/3) H^(1/2)/r^(5/6).
  https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nbsir85-3167.pdf
* ASTM E119-00 steel limits (columns / unloaded beams 1000 F avg, 1200 F point; floor-roof
  steel beams 1100 / 1300 F; reinforcing 1100 F; prestressing 800 F).
* NIST IR 8298 (Yeo 2020) Eq. 18, summarizing ASME V&V 20-2009: u = GCI / k, k = 2 (Gaussian
  about the fine grid) or 1.1-1.15 (shifted Gaussian).
"""

import math

import pytest

from plephys.fire import fire_tests as ft
from plephys.fire import smoke as sm
from plephys.numerics import validation as vv
from plephys.units import Q_, mag

ALPHA_FAST_NIST = 0.04689          # kW/s^2 (ASMET "fast"), t_g = sqrt(1055 / alpha) = 150 s
TG = math.sqrt(1055 / ALPHA_FAST_NIST)


def test_nist_ir5516_steady_filling_z():
    r = sm.nfpa92_clear_height_steady("5000 kW", "30 m", "5000 m**2", "200 s")
    assert mag(r["z"], "m") == pytest.approx(17.4, abs=0.05)
    assert not r["notes"]


def test_nist_ir5516_steady_filling_t():
    t = sm.nfpa92_time_to_height_steady("5000 kW", "40 m", "10000 m**2", "8 m")["t"]
    assert mag(t, "s") == pytest.approx(1290, abs=1)


def test_nist_ir5516_t2_filling_z_and_t():
    assert TG == pytest.approx(150, abs=0.01)
    r = sm.nfpa92_clear_height_t2(Q_(TG, "s"), "30 m", "8000 m**2", "800 s")
    assert mag(r["z"], "m") == pytest.approx(10.7, abs=0.05)
    # inverse example: H 50, A 12000, z 10 m published at 1237 s
    r2 = sm.nfpa92_clear_height_t2(Q_(TG, "s"), "50 m", "12000 m**2", "1237 s")
    assert mag(r2["z"], "m") == pytest.approx(10.0, abs=0.02)


def test_t2_validity_range_is_1_to_23():
    # A/H^2 = 20: inside the t-squared range (1.0-23), outside the steady range (0.9-14)
    r = sm.nfpa92_clear_height_t2(Q_(TG, "s"), "10 m", "2000 m**2", "300 s")
    assert not any("A/H^2" in n for n in r["notes"])
    s = sm.nfpa92_clear_height_steady("5000 kW", "10 m", "2000 m**2", "300 s")
    assert any("A/H^2" in n for n in s["notes"])
    r = sm.nfpa92_clear_height_t2(Q_(TG, "s"), "10 m", "95 m**2", "300 s")   # 0.95 < 1.0
    assert any("1-23" in n for n in r["notes"])


def test_atriumcalc_routine1_axisymmetric_plume_si():
    r = sm.nfpa92_plume_mass_flow(Q_(0.7 * 4000, "kW"), "12 m", T_amb="30 degC", p="101300 Pa")
    assert mag(r["z_flame_limit"], "m") == pytest.approx(3.97, abs=0.005)
    assert mag(r["mass_flow"], "kg/s") == pytest.approx(67.98, abs=0.01)
    assert mag(r["T_plume"], "degC") == pytest.approx(71.2, abs=0.05)
    assert mag(r["rho_plume"], "kg/m**3") == pytest.approx(1.025, abs=0.001)
    assert mag(r["volume_flow"], "m**3/s") == pytest.approx(66.3, abs=0.05)


@pytest.mark.parametrize("Ts,To,Vmax,Ve,Smin", [(37.5, 21.0, 15.35, 10.93, 2.98),
                                                 (36.5, 20.0, 15.38, 8.74, 2.66)])
def test_atriumcalc_routine4_plugholing_si(Ts, To, Vmax, Ve, Smin):
    v = sm.nfpa92_plugholing_limit("3 m", Q_(Ts, "degC"), Q_(To, "degC"), gamma=1.0)
    assert mag(v, "m**3/s") == pytest.approx(Vmax, abs=0.01)
    assert mag(sm.nfpa92_min_inlet_separation(Q_(Ve, "m**3/s")), "m") == pytest.approx(Smin, abs=0.005)


def test_alpert_constants_nbsir85_3167():
    Q, H = 1000.0, 5.0
    near = sm.alpert_ceiling_jet(Q_(Q, "kW"), Q_(H, "m"), "0.5 m")      # r/H = 0.10
    assert mag(near["dT"], "K") == pytest.approx(16.9 * Q ** (2 / 3) / H ** (5 / 3))
    far = sm.alpert_ceiling_jet(Q_(Q, "kW"), Q_(H, "m"), "4 m")         # r/H = 0.8
    assert mag(far["dT"], "K") == pytest.approx(5.38 * (Q / 4) ** (2 / 3) / H)
    # velocity: code uses 0.96 / 0.195; Evans & Stroup print 0.95 / 0.2 - same fit, rounding
    assert mag(near["velocity"], "m/s") == pytest.approx(0.95 * (Q / H) ** (1 / 3), rel=0.011)
    assert mag(far["velocity"], "m/s") == pytest.approx(0.2 * Q ** (1 / 3) * H ** 0.5 / 4 ** (5 / 6),
                                                        rel=0.026)


@pytest.mark.parametrize("member,avg,pt", [("column", 1000, 1200), ("protected_beam", 1000, 1200),
                                            ("unrestrained_beam", 1100, 1300),
                                            ("reinforcing_steel", 1100, None),
                                            ("prestressing_steel", 800, None)])
def test_e119_steel_limits_match_e119_text(member, avg, pt):
    assert ft.E119_STEEL_LIMITS[member] == (avg, pt)


def test_vv20_gci_coverage_factor_nist_ir8298():
    # GCI = 2.3 % of 100 min = 2.3 min (U95); u = GCI/k, k = 1.15 default, 2 for centred Gaussian
    assert mag(vv.u_num_from_gci(0.023, Q_(100, "min")), "min") == pytest.approx(2.0)
    assert mag(vv.u_num_from_gci(0.023, Q_(100, "min"), k_num=2), "min") == pytest.approx(1.15)
