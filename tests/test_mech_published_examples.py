"""Item-5 verification: mech results pinned to published worked examples.

Sources
- ASHRAE 62.1 VRP multiple-zone: D. Stanke, "Standard 62.1-2007: Dynamic Reset for Multiple-Zone
  Systems", ASHRAE Journal, March 2010, Tables 1-2 (8-zone single-path VAV office, design
  condition). https://www.trane.com/content/dam/Trane/Commercial/global/products-systems/
  education-training/industry-articles/Mar2010ASHRAE.pdf
- RTS / CTS / sol-air: ASHRAE online supplement to Principles of HVAC 9th ed., "Radiant Time Series
  (RTS) Method" (2021; mirrors ASHRAE Handbook - Fundamentals ch. 18 single-room example),
  Part 1 + Table 18 (lighting) and Part 2 + Tables 19-20 (spandrel wall).
  https://xp20.ashrae.org/SupplementalFiles/PHVAC9/Radiant_Time_Series_(RTS)_Method.pdf
- Siegert coefficients: 1. BImSchV (2010) Anlage 2 Nr. 3.4.1.
  https://www.gesetze-im-internet.de/bimschv_1_2010/BJNR003800010.html
"""

import pytest

from plephys.mech import loads as lo
from plephys.mech import steam as st
from plephys.units import Q_

# ---------------------------------------------------------------- ASHRAE 62.1 multi-zone (Stanke 2010)

# name, Pz-des, Az, Vdz-min (cfm); Rp = 5 cfm/p, Ra = 0.06 cfm/ft2, Ez = 1.0  (Table 1)
_STANKE = [("South Offices", 18, 2000, 475), ("West Offices", 20, 2000, 500),
           ("South Conference Room", 30, 3000, 825), ("East Offices", 20, 2000, 500),
           ("Southwest Interior Offices", 50, 10000, 1750),
           ("Northeast Interior Offices", 50, 10000, 1750),
           ("North Offices", 16, 2000, 400), ("North Conference Room", 20, 2000, 450)]
_VOZ = [210, 220, 330, 220, 850, 850, 200, 220]
_ZDZ = [0.442, 0.440, 0.400, 0.440, 0.486, 0.486, 0.500, 0.489]
_EVZ = [0.708, 0.710, 0.750, 0.710, 0.665, 0.665, 0.650, 0.661]


def test_62_1_multizone_stanke_2010_tables_1_2():
    zones = [{"name": n, "Rp": Q_(5, "cfm"), "Pz": p, "Ra": Q_(0.06, "cfm/ft**2"),
              "Az": Q_(a, "ft**2"), "Vpz": Q_(v, "cfm")} for n, p, a, v in _STANKE]
    # Ps = 164 people (peak system population); Vps = DF x sum Vdz-des = 0.70 x 26,600 = 18,600 cfm
    r = lo.multizone_outdoor_air(zones, Vps=Q_(18600, "cfm"), Ps=164)
    for z, voz, zdz, evz in zip(r["zones"], _VOZ, _ZDZ, _EVZ):
        assert z["Voz"].m == pytest.approx(voz, abs=0.5)
        assert z["Zpz"] == pytest.approx(zdz, abs=0.0006)
        assert z["Evz"] == pytest.approx(evz, abs=0.0015)   # printed Evz use rounded Xs = 0.150
    assert r["D"] == pytest.approx(0.732, abs=0.0005)
    assert r["Vou"].m == pytest.approx(2800, abs=5)
    assert r["Xs"] == pytest.approx(0.150, abs=0.001)    # 2,800/18,600 = 0.1505, printed 0.150
    assert r["Ev"] == pytest.approx(0.650, abs=0.0015)
    assert r["critical_zone"] == "North Offices"
    assert r["Vot"].m == pytest.approx(4300, rel=0.005)   # printed "4,300" (= 2,800/0.650)


# ---------------------------------------------------------------- RTS lighting (Part 1, Table 18)

# RTS nonsolar, medium weight, 50 % glass, carpet (zone type 8), as printed in the example
RTS_MED = [0.49, 0.17, 0.09, 0.05, 0.03, 0.02, 0.02] + [0.01] * 13 + [0.0] * 4
TABLE18_TOTAL = [26, 26, 24, 21, 19, 17, 281, 315, 332, 341, 345, 347, 349, 349, 352, 354, 356,
                 358, 94, 60, 43, 34, 30, 28]


def test_rts_lighting_ashrae_single_room_example():
    gains = [Q_(375 if 7 <= h <= 18 else 0, "Btu/hr") for h in range(1, 25)]
    r = lo.rts_cooling_load(gains, 0.57, RTS_MED)
    got = [x.to("Btu/hr").m for x in r["cooling_load"]]
    # Part 1 text: Qc,15 = 161.3, Qr,15 = 190.3, Q = 351.6 Btu/h at 3:00 PM (hour 15)
    assert r["convective"][14].to("Btu/hr").m == pytest.approx(161.3, abs=0.1)
    assert r["radiant"][14].to("Btu/hr").m == pytest.approx(190.3, abs=0.1)
    assert got[14] == pytest.approx(351.6, abs=0.15)
    for g, p in zip(got, TABLE18_TOTAL):
        assert g == pytest.approx(p, abs=1.0)


# ---------------------------------------------------------------- sol-air + CTS + RTS wall (Part 2)

# Table 20: outdoor temp F, sol-air temp F, heat gain (CTS total) Btu/h, total cooling load Btu/h
T20_SOLAIR = [73.8, 73.0, 72.4, 71.8, 71.4, 72.9, 77.8, 84.6, 91.2, 97.0, 101.8, 106.0, 122.0, 138.2,
              148.4, 150.5, 143.8, 127.2, 99.5, 81.5, 79.7, 77.9, 76.5, 75.0]
T20_GAIN = [1, -4, -8, -12, -14, -15, -7, 13, 41, 70, 97, 120, 150, 211, 278, 325, 337, 311, 238,
            134, 56, 28, 16, 8]
T20_LOAD = [16, 10, 5, 2, -1, -2, 3, 18, 40, 65, 88, 108, 134, 184, 241, 286, 305, 290, 237, 153,
            84, 51, 35, 24]
CTS_WALL1 = [0.18, 0.57, 0.20, 0.04, 0.01] + [0.0] * 19


def test_sol_air_ashrae_single_room_example():
    # Te = to + (alpha/ho) Et - eps dR/ho = 91.6 + 0.30 (189.3) - 0 = 148.39 F at 3:00 PM
    te = lo.sol_air_temperature(Q_(91.6, "degF"), Q_(189.3, "Btu/(hr*ft**2)"), 0.9,
                                h_o=Q_(3.0, "Btu/(hr*ft**2*delta_degF)"))
    assert te.to("degF").m == pytest.approx(148.39, abs=0.01)


def test_cts_rts_wall_ashrae_single_room_example():
    q = lo.cts_conduction(Q_(0.077, "Btu/(hr*ft**2*delta_degF)"), Q_(60, "ft**2"),
                          [Q_(t, "degF") for t in T20_SOLAIR], Q_(75, "degF"), CTS_WALL1)
    got = [x.to("Btu/hr").m for x in q]
    for g, p in zip(got, T20_GAIN):
        assert g == pytest.approx(p, abs=1.0)
    load = lo.rts_cooling_load(q, 0.46, RTS_MED)["cooling_load"]
    for g, p in zip(load, T20_LOAD):
        assert g.to("Btu/hr").m == pytest.approx(p, abs=1.5)


# ---------------------------------------------------------------- Siegert (1. BImSchV Anlage 2 3.4.1)

def test_siegert_coefficients_1_bimschv():
    assert st.SIEGERT["fuel_oil"] == (0.68, 0.007)       # Heizoel EL
    assert st.SIEGERT["natural_gas"] == (0.66, 0.009)    # Gase der oeffentlichen Gasversorgung
    assert st.SIEGERT["propane"] == (0.63, 0.008)        # Fluessiggas
    assert st.SIEGERT["coke_oven_gas"] == (0.60, 0.011)  # Kokereigas
    s = st.stack_loss_siegert(Q_(150, "degC"), Q_(20, "degC"), 4.0, fuel="fuel_oil")
    assert s["stack_loss_pct"] == pytest.approx(130 * (0.68 / 17 + 0.007))
