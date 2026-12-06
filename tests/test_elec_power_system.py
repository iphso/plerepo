"""Per-unit, transformer, motor starting, radial voltage drop, NEC 220 and Chapter 9 helpers.

Published checks:
- NEC (NFPA 70-2023) Informative Annex D, Example D1(a): one-family dwelling general lighting
  1500 ft^2 x 3 VA + 2 small-appliance (3000 VA) + laundry (1500 VA) = 9000 VA; 220.42 demand
  3000 @ 100 % + 6000 @ 35 % = 5100 VA.
- NEC Informative Annex C, Table C.1 (EMT): 1/2 in EMT holds 12 #14, 9 #12, 5 #10, 3 #8, 1 #6
  THHN (with Ch. 9 Table 4 area 0.304 in^2 and Table 5 THHN areas 0.0097/0.0133/0.0211/0.0366/
  0.0507 in^2 passed in as inputs).
Second methods: exact phasor regulation vs the C57/IEEE 141 approximation; impedance-method
motor dip vs the short-circuit-MVA formula and vs elec.der.generator_step_dip; radial VD vs
elec.circuits.voltage_drop.
"""

import math

import pytest

from plephys.elec import circuits, der
from plephys.elec import power_system as ps
from plephys.units import Q_, UnitsError


def test_per_unit_base_change():
    z = ps.change_base(0.06, "20 MVA", "13.8 kV", "100 MVA", "13.2 kV")
    assert z == pytest.approx(0.06 * (13.8 / 13.2) ** 2 * 5)
    b = ps.base_values("100 MVA", "13.8 kV")
    assert b["Z_base"].m == pytest.approx(13.8e3 ** 2 / 100e6)
    zo = ps.pu_to_ohms(complex(0.01, 0.05), "100 MVA", "13.8 kV")
    assert ps.ohms_to_pu(zo, "100 MVA", "13.8 kV") == pytest.approx(complex(0.01, 0.05))


def test_transformer_regulation_vs_exact_phasor():
    rx = ps.transformer_r_x(5.0990195, xr=5)
    assert rx["R_pct"] == pytest.approx(1.0, rel=1e-6) and rx["X_pct"] == pytest.approx(5.0, rel=1e-6)
    vr = ps.transformer_regulation(1.0, 5.0, 0.8)
    vs = abs(1 + complex(0.8, -0.6) * complex(0.01, 0.05))
    assert vr == pytest.approx(100 * (vs - 1), rel=2e-3)
    # load loss route: 1000 kVA, 10 kW load loss -> %R = 1
    assert ps.transformer_r_x(5.75, S="1000 kVA", P_load_loss="10 kW")["R_pct"] == pytest.approx(1.0)


def test_select_transformer():
    r = ps.select_transformer("1100 kVA", ["750 kVA", "1000 kVA", "1500 kVA", "2000 kVA"], growth=1.25)
    assert r["rating"].m == 1500


def test_motor_dip_impedance_vs_mva_and_generator():
    V = Q_(480, "V")
    S_lr = ps.locked_rotor_kva("100 hp", 6.29)        # code letter G upper value, passed in
    assert S_lr.m == pytest.approx(629)
    pf = 0.3
    # source impedance at the same angle as the motor -> both methods identical
    S_sc = Q_(10, "MVA")
    zs = abs(480 ** 2 / 10e6)
    Zsys = zs * complex(pf, math.sqrt(1 - pf * pf))
    imp = ps.motor_starting_dip(V, S_lr, Zsys, pf_start=pf)
    mva = ps.motor_starting_dip_mva(S_lr, S_sc)
    assert imp["dip_bus_pct"] == pytest.approx(mva, rel=1e-9)
    # generator: S_sc = S_gen / X'd  ->  der.generator_step_dip
    gen = der.generator_step_dip(Q_(629, "kVA"), Q_(1000, "kVA"), 0.2)
    assert ps.motor_starting_dip_mva(S_lr, Q_(1000 / 0.2, "kVA")) == pytest.approx(gen.to("percent").m)


def test_radial_voltage_drop_single_and_branch():
    R, X = Q_(0.0258e-3, "ohm/ft"), Q_(0.0410e-3, "ohm/ft")
    one = ps.radial_voltage_drop([dict(node="A", parent=None, length="300 ft", R=R, X=X,
                                       I_load="200 A", pf=0.85)], "480 V")
    ref = circuits.voltage_drop(Q_(200, "A"), Q_(300, "ft"), R, X, 0.85)
    assert one["nodes"]["A"]["vd_seg_V"] == pytest.approx(ref.m, rel=1e-12)
    tree = ps.radial_voltage_drop([
        dict(node="MDP", parent=None, length="100 ft", R=R, X=X, sets=2),
        dict(node="P1", parent="MDP", length="200 ft", R=R, X=X, I_load="150 A", pf=0.85),
        dict(node="P2", parent="MDP", length="50 ft", R=R, X=X, I_load="100 A", pf=0.85),
    ], "480 V")
    n = tree["nodes"]
    assert n["MDP"]["I_A"] == pytest.approx(250)
    seg_mdp = circuits.voltage_drop(Q_(250, "A"), Q_(100, "ft"), R / 2, X / 2, 0.85).m
    assert n["MDP"]["vd_seg_V"] == pytest.approx(seg_mdp)
    assert n["P1"]["vd_cum_V"] == pytest.approx(seg_mdp + circuits.voltage_drop(
        Q_(150, "A"), Q_(200, "ft"), R, X, 0.85).m)
    ph = ps.radial_voltage_drop([dict(node="A", parent=None, length="300 ft", R=R, X=X,
                                      I_load="200 A", pf=0.85)], "480 V", method="phasor")
    assert ph["nodes"]["A"]["vd_seg_V"] == pytest.approx(ref.m, rel=1e-9)


def test_max_length_for_vd():
    R, X = Q_(0.0258e-3, "ohm/ft"), Q_(0.0410e-3, "ohm/ft")
    L = ps.max_length_for_vd("200 A", "480 V", R, X, 0.85, vd_limit_pct=3)
    vd = circuits.voltage_drop(Q_(200, "A"), L, R, X, 0.85)
    assert vd.m == pytest.approx(0.03 * 480)


def test_nec_annex_d1a_general_lighting_demand():
    d = ps.tiered_demand("9000 VA", [("3000 VA", 1.0), ("117000 VA", 0.35), (None, 0.25)])
    assert d["demand"].to("VA").m == pytest.approx(5100)


def test_count_demand_and_service():
    kitchen = {1: 1.0, 3: 0.90, 4: 0.80, 5: 0.70, 6: 0.65}
    assert ps.count_demand_factor(4, kitchen) == 0.80
    assert ps.count_demand_factor(9, kitchen) == 0.65
    s = ps.service_load(continuous="100 kVA", noncontinuous="50 kVA", largest_motor="20 kVA",
                        heating="30 kVA", cooling="40 kVA")
    assert s["total"].m == pytest.approx(125 + 50 + 5 + 40)


def test_nec_annex_c_emt_half_inch():
    A = Q_(0.304, "in**2")
    for area, n in ((0.0097, 12), (0.0133, 9), (0.0211, 5), (0.0366, 3), (0.0507, 1)):
        assert ps.max_same_size_conductors(Q_(area, "in**2"), A)["n"] == n


def test_select_conduit():
    t4 = {"1/2": "0.304 in**2", "3/4": "0.533 in**2", "1": "0.864 in**2"}
    r = ps.select_conduit([Q_(0.0211, "in**2")] * 6, t4)   # 0.1266 > 0.40 x 0.304
    assert r["trade_size"] == "3/4"
    with pytest.raises(UnitsError):
        ps.select_conduit([0.02, 0.02, 0.02], t4)
