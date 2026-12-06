"""IEEE 1584-2018 arc-flash model against the standard's Annex D worked examples.

Source: IEEE Std 1584-2018, Annex D.1 "Sample arc-flash incident energy calculation for a
medium-voltage system" (4.16 kV, VCB, 15 kA, G 104 mm, D 914.4 mm, 1143x762x508 mm, T 197/223 ms)
and Annex D.2 "... low-voltage system" (480 V, VCB, 45 kA, G 32 mm, D 609.6 mm,
610x610x254 mm, T 61.3/319 ms). Equation numbers D.x quoted per line (as transcribed in the
MIT-licensed `arcflash` package tests by Li-aung Yip, which reproduce the printed Annex values).
"""

import pytest

from plephys.elec import arc_flash as af
from plephys.units import Q_, UnitsError

D1 = dict(V_oc="4.16 kV", I_bf="15 kA", gap="104 mm", working_distance="914.4 mm",
          electrode_config="VCB", height="1143 mm", width="762 mm", depth="508 mm")
D2 = dict(V_oc="480 V", I_bf="45 kA", gap="32 mm", working_distance="609.6 mm",
          electrode_config="VCB", height="610 mm", width="610 mm", depth="254 mm")


def _m(x, u):
    return x.to(u).magnitude


def test_annex_d1_full_case():
    r = af.incident_energy(T_arc="197 ms", **D1)
    it = r.intermediate
    assert _m(it["I_arc_600"], "kA") == pytest.approx(11.117, abs=5e-4)    # D.9
    assert _m(it["I_arc_2700"], "kA") == pytest.approx(12.816, abs=5e-4)   # D.11
    assert _m(it["I_arc_14300"], "kA") == pytest.approx(14.116, abs=5e-4)  # D.13
    assert _m(r.I_arc, "kA") == pytest.approx(12.979, abs=5e-4)            # D.17
    cf = it["CF"]
    assert cf["width_1_in"] == pytest.approx(27.632, abs=5e-4)              # D.19
    assert cf["height_1_in"] == pytest.approx(45.0, abs=5e-4)               # D.20
    assert cf["EES_in"] == pytest.approx(36.316, abs=5e-4)                  # D.21
    assert r.CF == pytest.approx(1.284, abs=5e-4)                           # D.22
    assert _m(it["E_600"], "J/cm**2") == pytest.approx(8.652, abs=5e-4)     # D.24
    assert _m(it["E_2700"], "J/cm**2") == pytest.approx(11.977, abs=5e-4)   # D.26
    assert _m(it["E_14300"], "J/cm**2") == pytest.approx(13.367, abs=5e-4)  # D.28
    assert _m(r.E, "J/cm**2") == pytest.approx(12.152, abs=5e-4)            # D.32
    assert _m(it["AFB_600"], "mm") == pytest.approx(1285, abs=0.5)          # D.34
    assert _m(it["AFB_2700"], "mm") == pytest.approx(1591, abs=0.5)         # D.36
    assert _m(it["AFB_14300"], "mm") == pytest.approx(1707, abs=0.5)        # D.38
    assert _m(r.AFB, "mm") == pytest.approx(1606, abs=0.5)                  # D.42


def test_annex_d1_reduced_case():
    r = af.incident_energy(T_arc="223 ms", reduced=True, **D1)
    it = r.intermediate
    assert r.VarCf == pytest.approx(0.047, abs=5e-4)                        # D.43
    assert _m(it["I_arc_600"], "kA") == pytest.approx(10.856, abs=5e-4)     # D.45
    assert _m(it["I_arc_2700"], "kA") == pytest.approx(12.515, abs=5e-4)    # D.46
    assert _m(it["I_arc_14300"], "kA") == pytest.approx(13.786, abs=5e-4)   # D.47
    assert _m(r.I_arc, "kA") == pytest.approx(12.675, abs=5e-4)             # D.51
    assert _m(it["E_600"], "J/cm**2") == pytest.approx(8.980, abs=5e-4)     # D.54
    assert _m(it["E_2700"], "J/cm**2") == pytest.approx(13.018, abs=5e-4)   # D.56
    assert _m(it["E_14300"], "J/cm**2") == pytest.approx(15.602, abs=5e-4)  # D.58
    assert _m(r.E, "J/cm**2") == pytest.approx(13.343, abs=5e-4)            # D.62
    assert _m(r.AFB, "mm") == pytest.approx(1704, abs=0.5)                  # D.72


def test_annex_d2_low_voltage():
    full = af.incident_energy(T_arc="61.3 ms", **D2)
    red = af.incident_energy(T_arc="319 ms", reduced=True, **D2)
    assert _m(full.intermediate["I_arc_600"], "kA") == pytest.approx(32.449, abs=5e-4)  # D.82
    assert _m(full.I_arc, "kA") == pytest.approx(28.793, abs=5e-4)          # D.84
    cf = full.intermediate["CF"]
    assert cf["EES_in"] == pytest.approx(24.016, abs=5e-4)                  # D.88
    assert full.CF == pytest.approx(1.085, abs=5e-4)                        # D.89
    assert _m(full.E, "J/cm**2") == pytest.approx(11.585, abs=5e-4)         # D.91
    assert _m(full.AFB, "mm") == pytest.approx(1029, abs=0.5)               # D.95
    assert full.VarCf == pytest.approx(0.247, abs=5e-4)                     # D.96
    assert _m(red.I_arc, "kA") == pytest.approx(25.244, abs=5e-4)           # D.99
    assert _m(red.E, "J/cm**2") == pytest.approx(53.156, abs=5e-4)          # D.103
    assert _m(red.AFB, "mm") == pytest.approx(2669, abs=0.5)                # D.106


def test_study_picks_governing_case_and_ppe():
    s = af.arc_flash_study(T_arc_full="61.3 ms", T_arc_reduced="319 ms", **D2)
    assert s["governing"] == "reduced"
    assert _m(s["E_cal"], "cal/cm**2") == pytest.approx(53.156 / 4.184, rel=1e-4)
    assert s["ppe_category"]["category"] == "3"           # 12.70 cal/cm^2
    s1 = af.arc_flash_study(T_arc_full="197 ms", T_arc_reduced="223 ms", **D1)
    assert s1["governing"] == "reduced"
    assert s1["ppe_category"]["category"] == "1"          # 13.343 J = 3.19 cal <= 4


def test_boundary_is_where_energy_is_1p2_cal():
    """Independent check of the AFB: re-evaluate E at D = AFB (Eq. 7-10 vs Eq. 3-6)."""
    for case, T in ((D2, "61.3 ms"), (D2, "319 ms")):
        r = af.incident_energy(T_arc=T, reduced=(T == "319 ms"), **case)
        args = dict(case, working_distance=r.AFB)
        r2 = af.incident_energy(T_arc=T, reduced=(T == "319 ms"), **args)
        assert _m(r2.E, "cal/cm**2") == pytest.approx(1.2, rel=1e-3)


def test_energy_linear_in_time_and_distance_scaling():
    a = af.incident_energy(T_arc="100 ms", **D2)
    b = af.incident_energy(T_arc="200 ms", **D2)
    assert _m(b.E, "J/cm**2") == pytest.approx(2 * _m(a.E, "J/cm**2"), rel=1e-12)
    far = af.incident_energy(T_arc="100 ms", **dict(D2, working_distance="900 mm"))
    scaled = af.energy_at_distance(a.E, "609.6 mm", "900 mm")
    assert _m(scaled, "J/cm**2") == pytest.approx(_m(far.E, "J/cm**2"), rel=1e-10)


def test_open_air_cf_is_one_and_shallow_box():
    r = af.incident_energy("480 V", "20 kA", "32 mm", "457.2 mm", "50 ms", "VOA")
    assert r.CF == 1.0
    sh = af.enclosure_correction_factor("480 V", "VCB", "355.6 mm", "304.8 mm", "190.5 mm")
    assert sh["enclosure_type"] == "shallow"
    ty = af.enclosure_correction_factor("480 V", "VCB", "355.6 mm", "304.8 mm", "254 mm")
    assert ty["enclosure_type"] == "typical" and ty["EES_in"] == pytest.approx(20.0)


def test_range_and_units_enforced():
    with pytest.raises(ValueError):
        af.incident_energy(T_arc="100 ms", **dict(D2, I_bf="150 kA"))
    with pytest.raises(ValueError):
        af.incident_energy(T_arc="100 ms", **dict(D2, electrode_config="XYZ"))
    with pytest.raises(UnitsError):
        af.arcing_current(480, "45 kA", "32 mm")


def test_ppe_category_thresholds():
    assert af.ppe_category("1.0 cal/cm**2")["category"].startswith("below")
    assert af.ppe_category("4 cal/cm**2")["category"] == "1"
    assert af.ppe_category("8.1 cal/cm**2")["category"] == "3"
    assert af.ppe_category(Q_(39, "cal/cm**2"))["category"] == "4"
