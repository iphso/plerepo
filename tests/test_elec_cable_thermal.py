"""Neher-McGrath underground ampacity.

Validation case: IEEE Std 399-1997 (Brown Book) clause 13.5, "Cable ampacity derating example -
3 x 5 duct bank application", Figure 13-4: 15 kV 3/C Cu cables (500 kcmil: Rdc 21.60 uohm/ft,
OD 2.590 in, insulation 1.430 thermal-ohm-ft, dielectric 0.056 W/ft, Yc 0.018; 350 kcmil:
30.80, 2.290, 1.564, 0.048, 0.009) in 5 in PVC (ID 5.040 in, wall 0.260 in), bank 27 x 42 in,
30 in to the top, soil RHO 120, concrete RHO 90, ambient 30 degC, 159 A / 133 A. The published
conductor temperatures (Figure 13-4(b)) are reproduced within 0.2 degC (PVC rho = 6.0 K*m/W
per IEC 60287-2-1, duct constants of 'fibre in concrete').
"""

import math

import pytest

from plephys.elec import cable_thermal as ct
from plephys.units import Q_, UnitsError

PUB = [66.8, 69.7, 70.9, 69.9, 66.6,
       69.7, 73.0, 74.3, 73.1, 69.3,
       69.3, 72.3, 73.5, 72.4, 69.0]


def _bank(scale=1.0):
    cols = [6, 13.5, 21, 28.5, 37]
    rows = [6, 13.5, 21]
    ducts = []
    for r in rows:
        for ci, c in enumerate(cols):
            big = ci < 2
            ducts.append(ct.DuctCable(
                x=Q_(c, "inch"), y=Q_(30 + r, "inch"), I=Q_((159 if big else 133) * scale, "A"),
                R_dc_ref=Q_(21.6 if big else 30.8, "microohm/ft"), T_ref=Q_(25, "degC"),
                R_ins=Q_(1.430 if big else 1.564, "K*ft/W"), D_cable=Q_(2.59 if big else 2.29, "inch"),
                D_duct_in=Q_(5.04, "inch"), D_duct_out=Q_(5.56, "inch"), Yc=0.018 if big else 0.009,
                W_d=Q_(0.056 if big else 0.048, "W/ft"), rho_duct=Q_(6.0, "K*m/W"), n=3))
    return ducts


BANK = dict(T_ambient="30 degC", rho_earth="120 cm*K/W", rho_concrete="90 cm*K/W",
            bank_width="42 inch", bank_height="27 inch", bank_depth_top="30 inch")


def test_ieee399_duct_bank_temperatures():
    res = ct.duct_bank_temperatures(_bank(), **BANK)
    got = [t.to("degC").magnitude for t in res["T"]]
    for g, p in zip(got, PUB):
        assert g == pytest.approx(p, abs=0.2)
    assert res["hottest"] == "duct8"      # row 2, column 3 (74.3 degC)


def test_ieee399_ampacity_inverse():
    """Ampacity at 75 degC with the published 159/133 A ratio comes back ~ the published load."""
    a = ct.duct_bank_ampacity(_bank(), T_max="74.3 degC", **BANK)
    assert a["scale"] == pytest.approx(1.0, abs=0.005)


def test_single_duct_matches_closed_form():
    """Independent method: Neher-McGrath Eq. 1 with R'ca assembled by hand vs the solver."""
    rdc25 = Q_(21.6, "microohm/ft")
    d = ct.DuctCable(x=Q_(0, "m"), y=Q_(1.0, "m"), I=Q_(1, "A"), R_dc_ref=rdc25,
                     R_ins=Q_(0.4, "K*m/W"), D_cable=Q_(60, "mm"), D_duct_out=Q_(140, "mm"),
                     D_duct_in=Q_(127, "mm"), R_sd=Q_(0.3, "K*m/W"), Yc=0.02, n=3)
    amp = ct.duct_bank_ampacity([d], T_max="90 degC", T_ambient="20 degC", rho_earth="0.9 K*m/W")
    I = amp["I"][0].to("A").magnitude
    rdc90 = ct.resistance_at_temperature(rdc25, "25 degC", "90 degC").to("ohm/m")
    rduct = ct.cylinder_resistance("6 K*m/W", "140 mm", "127 mm").magnitude
    re = ct.earth_resistance_with_load_factor("0.9 K*m/W", "1 m", "140 mm", LF=1.0).magnitude
    rca = 0.4 + 3 * (0.3 + rduct + re)            # n' = 3 conductors share the external path
    I_cf = ct.neher_mcgrath_ampacity("90 degC", "20 degC", rdc90, Q_(rca, "K*m/W"), Yc=0.02)
    assert I == pytest.approx(I_cf.m, rel=1e-6)


def test_earth_resistance_exact_vs_approx():
    ex = ct.earth_resistance("1 K*m/W", "1 m", "100 mm").m
    ap = ct.earth_resistance("1 K*m/W", "1 m", "100 mm", exact=False).m
    assert ex == pytest.approx(math.acosh(20) / (2 * math.pi))
    assert ap == pytest.approx(math.log(40) / (2 * math.pi))
    assert ap == pytest.approx(ex, rel=1e-3)


def test_equivalent_radius_square_and_load_factor():
    # square bank x = y: ln rb = 0.5 (4/pi - 1) ln 2 + ln(x/2)
    rb = ct.duct_bank_equivalent_radius("500 mm", "500 mm").m
    assert rb == pytest.approx(250 * math.exp(0.5 * (4 / math.pi - 1) * math.log(2)))
    r1 = ct.earth_resistance_with_load_factor("0.9 K*m/W", "900 mm", "150 mm", LF=1.0).m
    r75 = ct.earth_resistance_with_load_factor("0.9 K*m/W", "900 mm", "150 mm", LF=0.75).m
    assert r75 < r1


def test_mutual_heating_factor_symmetric_pair():
    F = ct.mutual_heating_factor([("0 m", "1 m"), ("0.3 m", "1 m")], 0)
    assert F == pytest.approx(math.hypot(0.3, 2.0) / 0.3)


def test_skin_effect_iec60287():
    # IEC 60287-1-1 2.1.2: xs^2 = 8 pi f 1e-7 / R', ys = xs^4/(192 + 0.8 xs^4)
    R = Q_(2.245e-5, "ohm/m")
    s = ct.skin_proximity(R, "50 Hz")
    xs4 = (8 * math.pi * 50e-7 / 2.245e-5) ** 2
    assert s["ys"] == pytest.approx(xs4 / (192 + 0.8 * xs4))
    ac = ct.ac_resistance("0.0176 ohm/km", "20 degC", "90 degC", f="50 Hz", d_c="37.7 mm",
                          s="80 mm")
    assert ac["Yc"] > ac["ys"] > 0
    assert ac["R_dc"].to("ohm/km").m == pytest.approx(0.0176 * (234.5 + 90) / 254.5)


def test_table_interpolation():
    tbl = {"axes": {"rho": [60, 90, 120], "LF": [50, 100]},
           "values": [[400, 350], [360, 310], [330, 280]]}
    assert ct.interpolate_table(tbl, rho=75, LF=75) == pytest.approx((375 + 335) / 2)
    flat = {"_axes": ["rho"], (60,): 400, (90,): 360}
    assert ct.interpolate_table(flat, rho=80) == pytest.approx(400 - 40 * 20 / 30)
    with pytest.raises(ValueError):
        ct.interpolate_table(tbl, rho=150, LF=75)


def test_temperature_correction_factor():
    f = ct.table_ampacity_correction("90 degC", "30 degC", "20 degC")
    assert f == pytest.approx(math.sqrt(60 / 70))


def test_units_strict():
    with pytest.raises(UnitsError):
        ct.earth_resistance(0.9, "1 m", "100 mm")


@pytest.mark.parametrize("r25,ratio", [(30.8, 1.009), (21.6, 1.018), (14.4, 1.039), (10.8, 1.067)])
def test_skin_effect_matches_okonite_table(r25, ratio):
    """Okonite Engineering Data for Copper and Aluminum Conductor Electrical Cables (EHB 2025),
    Table 1-5 'ac/dc resistance ratios ... 60 Hertz (65 degC)', column 1 standard copper
    conductor, skin effect only (https://www.okonite.com/media/catalog/product/files/EHB_2025.pdf):
    350 kcmil 1.009, 500 kcmil 1.018, 750 kcmil 1.039, 1000 kcmil 1.067. DC resistance at 25 degC
    for Class B Cu (ICEA): 0.0308, 0.0216, 0.0144, 0.0108 ohm/1000 ft."""
    ac = ct.ac_resistance(Q_(r25, "microohm/ft"), "25 degC", "65 degC", f="60 Hz")
    assert 1 + ac["ys"] == pytest.approx(ratio, abs=0.001)


def test_ieee399_yc_is_skin_effect_only():
    """IEEE Std 399-1997 clause 13.5 (Figure 13-4(a)) lists Yc = 0.018 (500 kcmil) and 0.009
    (350 kcmil) for 15 kV 3/C Cu cables: these are the skin-effect-only ac/dc ratios of the
    standard 60 Hz table (65 degC) - proximity effect is neglected. With the IEC 60287-1-1
    proximity term for a 3/C geometry (dc ~ 0.81 in, s = dc + 2 x 0.22 in insulation) Yc is
    two to three times as large (~0.04-0.05 depending on the assumed spacing)."""
    for r25, yc in ((21.6, 0.018), (30.8, 0.009)):
        ac = ct.ac_resistance(Q_(r25, "microohm/ft"), "25 degC", "65 degC")
        assert ac["ys"] == pytest.approx(yc, abs=0.0006)
    full = ct.ac_resistance(Q_(21.6, "microohm/ft"), "25 degC", "65 degC", d_c="0.813 inch",
                            s="1.253 inch")
    assert full["yp"] > 0.8 * full["ys"]
    shaped = ct.ac_resistance(Q_(21.6, "microohm/ft"), "25 degC", "65 degC", d_c="0.813 inch",
                              s="1.253 inch", shaped=True)
    assert shaped["yp"] == pytest.approx(full["yp"] * 2 / 3)     # IEC 60287-1-1 2.1.4.1.2
