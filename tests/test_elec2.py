import math
from datetime import datetime, timedelta

import pytest

from plephys.elec import ampacity as am
from plephys.elec import der
from plephys.elec import pulling as pl
from plephys.elec import short_circuit as sc
from plephys.units import Q_


def test_transformer_infinite_bus_matches_p2p():
    zt = sc.z_transformer(Q_(1500, "kVA"), Q_(480, "V"), 5.75)
    f = sc.fault_3ph(Q_(480, "V"), zt)
    assert f.I_sym.m == pytest.approx(31.38, rel=1e-3)          # FLA 1804 A * 100/5.75
    assert sc.p2p_transformer_secondary(Q_(1500, "kVA"), Q_(480, "V"), 5.75).m == pytest.approx(f.I_sym.m, rel=1e-9)


def test_finite_source_two_methods_agree():
    S, Vp, Vs, z = Q_(1500, "kVA"), Q_(13.8, "kV"), Q_(480, "V"), 5.75
    I_util = Q_(500e6 / (math.sqrt(3) * 13.8e3), "A")
    zu = sc.refer(sc.z_utility(Q_(500, "MVA"), Vp, xr=8), Vp, Vs)
    zt = sc.z_transformer(S, Vs, z, xr=8)   # same X/R -> arithmetic sum is exact
    ohm = sc.fault_3ph(Vs, zu, zt).I_sym
    p2p = sc.p2p_transformer_secondary(S, Vs, z, I_util, Vp)
    assert ohm.m == pytest.approx(p2p.m, rel=1e-6)


def test_cable_p2p_consistent_with_ohmic():
    zt = sc.z_transformer(Q_(1000, "kVA"), Q_(480, "V"), 5.0, xr=5)
    zc = sc.z_cable(Q_(0.0258e-3 * 5, "ohm/ft") / 5 * 5 / 5, Q_(0.0258e-3, "ohm/ft"), Q_(200, "ft"))
    # make the cable X/R match the transformer so magnitudes add exactly
    zc = complex(abs(zc) / math.sqrt(26), abs(zc) * 5 / math.sqrt(26))
    I0 = sc.fault_3ph(Q_(480, "V"), zt).I_sym
    I1 = sc.fault_3ph(Q_(480, "V"), zt, zc).I_sym
    C = 200 / abs(zc)          # Bussmann C = 1/(ohm per ft)
    assert sc.p2p_cable(I0, Q_(200, "ft"), C, Q_(480, "V")).m == pytest.approx(I1.m, rel=1e-9)
    assert I1 < I0


def test_peak_factor_limits():
    f = sc.fault_3ph(Q_(480, "V"), complex(0.001, 0.01))
    assert f.xr == pytest.approx(10)
    assert f.I_peak.m / f.I_sym.m == pytest.approx(math.sqrt(2) * (1.02 + 0.98 * math.exp(-0.3)))


def test_nec_ambient_and_bundling():
    assert am.ambient_correction(Q_(90, "degC"), Q_(40, "degC")) == pytest.approx(0.91, abs=0.005)   # NEC table 0.91
    assert am.ambient_correction(Q_(75, "degC"), Q_(40, "degC")) == pytest.approx(0.88, abs=0.005)   # NEC table 0.88
    assert am.bundling_factor(3) == 1.0 and am.bundling_factor(9) == 0.7 and am.bundling_factor(50) == 0.35
    r = am.corrected_ampacity(Q_(260, "A"), T_rating=Q_(90, "degC"), T_ambient=Q_(40, "degC"), n_ccc=6,
                              termination_ampacity=Q_(230, "A"))
    assert r["ampacity"].m == pytest.approx(260 * 0.9129 * 0.8, rel=1e-3) and r["governs"] == "derated"
    r = am.corrected_ampacity(Q_(260, "A"), T_rating=Q_(90, "degC"), T_ambient=Q_(30, "degC"), n_ccc=3,
                              termination_ampacity=Q_(230, "A"))
    assert r["ampacity"].m == 230 and r["governs"] == "termination"


def test_design_current_and_selection():
    assert am.design_current(continuous=Q_(100, "A"), noncontinuous=Q_(20, "A")).m == 145
    table = {"1/0": 150, "2/0": 175, "3/0": 200}
    assert am.select_size(Q_(145, "A"), table) == "1/0"
    assert am.select_size(Q_(390, "A"), table, sets=2) == "3/0"   # 2 x 175 = 350 < 390


def test_fill_and_egc():
    assert am.conduit_fill([Q_(0.39, "in**2")] * 3, Q_(3.0, "in**2"))["ok"]
    assert not am.conduit_fill([Q_(0.5, "in**2")] * 2, Q_(3.0, "in**2"))["ok"]
    assert am.egc_upsized_area(Q_(16510, "circular_mil"), Q_(105600, "circular_mil"),
                               Q_(211600, "circular_mil")).m == pytest.approx(16510 * 211600 / 105600)


def test_neher_mcgrath_roundtrip():
    Rca = am.earth_thermal_resistance(Q_(0.9, "K*m/W"), Q_(0.9, "m"), Q_(0.05, "m"))
    I = am.neher_mcgrath(Q_(90, "degC"), Q_(20, "degC"), Q_(0.1e-3, "ohm/m"), Rca)
    # heat generated I^2 R * Rca must equal the allowed temperature rise
    assert (I.m ** 2 * 0.1e-3 * Rca.m) == pytest.approx(70, rel=1e-9)
    # wetter (lower rho) soil carries more current
    Rca2 = am.earth_thermal_resistance(Q_(0.6, "K*m/W"), Q_(0.9, "m"), Q_(0.05, "m"))
    assert am.neher_mcgrath(Q_(90, "degC"), Q_(20, "degC"), Q_(0.1e-3, "ohm/m"), Rca2) > I


def test_pulling():
    assert pl.weight_correction(Q_(1, "in"), Q_(3, "in")) == pytest.approx(1 / math.sqrt(0.75))
    assert pl.bend(Q_(100, "lbf"), Q_(90, "degree"), 0.5).m == pytest.approx(100 * math.exp(math.pi / 4))
    assert pl.jam_ratio(Q_(2.9, "in"), Q_(1.0, "in"))["jam_risk"]
    secs = [("straight", Q_(100, "ft")), ("bend", Q_(90, "degree"), Q_(3, "ft")), ("straight", Q_(200, "ft"))]
    fwd = pl.pull(secs, Q_(3, "lbf/ft"), 0.35)
    rev = pl.pull(list(reversed(secs)), Q_(3, "lbf/ft"), 0.35)
    # the bend multiplies whatever tension precedes it: feed from the end nearest the bend
    assert rev[-1]["T"] > fwd[-1]["T"]
    assert pl.sidewall_pressure(Q_(600, "lbf"), Q_(3, "ft"), n=1).m == 200


def test_der_screens_and_gen_dip():
    p = der.penetration([Q_(500, "kW"), Q_(250, "kW")], Q_(6, "MW"))
    assert p["ratio"] == pytest.approx(0.125) and p["pass"]
    t0 = datetime(2026, 6, 1)
    times = [t0 + timedelta(minutes=15 * i) for i in range(96)]
    vals = [1000 - (i if 40 <= i <= 64 else 0) for i in range(96)]   # dip in daytime
    vals[8] = 100                                                   # night minimum must be ignored
    t, v = der.windowed_extreme(times, vals)
    assert v == 1000 - 64 and t.hour == 16
    assert der.fault_screen(Q_(10, "kA"), Q_(0.5, "kA"), Q_(12, "kA"))["ratio"] == pytest.approx(10.5 / 12)
    assert der.generator_step_dip(Q_(1000, "kVA"), Q_(1000, "kVA"), 0.2).m == pytest.approx(100 * 0.2 / 1.2)
