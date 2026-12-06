"""Grounding (IEEE 80), battery (IEEE 485/1115), generator sizing / step loading, power quality.

Published checks:
- IEEE Std 80-2013 Annex B, Example B.1 (70 m x 70 m square grid, no rods, 7 m spacing,
  h = 0.5 m, d = 0.01 m, rho = 400 ohm*m, rho_s = 2500 ohm*m, hs = 0.102 m, ts = 0.5 s,
  3I0 = 3180 A, Sf = 0.6, Df = 1): Cs = 0.74, Etouch70 = 838.2 V, Estep70 = 2686.6 V,
  Rg = 2.78 ohm, IG = 1908 A, GPR = 5304 V, n = 11, Km = 0.89, Ki = 2.272, Em = 1002.1 V,
  Ks = 0.406, Es = 548.9 V (B.2 values) / B.1 step.  Example B.2 (same grid + 20 rods of
  7.5 m on the perimeter, LR = 150 m): Rg = 2.75 ohm, LM = 1786.4 m, Km = 0.77, Em = 747.4 V,
  LS = 1282.5 m, Es = 548.9 V.  (Annex B text as reproduced in K. S. Bogha's IEEE 80-2013
  worksheet; Bogha's unrounded Cs = 0.743 gives 2696.1 / 840.5 V, also checked.)
- IEEE 80 Table 2 Kf = 7.00 (annealed soft-drawn copper, Ta = 40 degC): A_kcmil = I Kf sqrt(tc),
  second method for eq 37.  Table 10 Df = 1.052 at tf = 0.5 s, X/R = 20.
Second methods: Schwarz vs Sverak resistance; battery section worksheet vs a hand sum;
generator DP sequence vs brute force; kvar via S/Q triangle.
"""

import itertools
import math

import pytest

from plephys.elec import battery as bt
from plephys.elec import der
from plephys.elec import generator as gn
from plephys.elec import grounding as gr
from plephys.elec import power_quality as pq
from plephys.units import Q_, UnitsError

B1 = dict(rho="400 ohm*m", rho_s="2500 ohm*m", h_s="0.102 m", t_s="0.5 s", I_3I0="3180 A",
          L_c="1540 m", L_p="280 m", A="4900 m**2", D="7 m", h="0.5 m", d="0.01 m")


# ---------------------------------------------------------------- grounding

def test_ieee80_b1_tolerable():
    cs = gr.surface_layer_factor("400 ohm*m", "2500 ohm*m", "0.102 m")
    assert cs == pytest.approx(0.743, abs=1e-3)
    t = gr.tolerable_step_touch("2500 ohm*m", "0.5 s", round(cs, 2))
    assert t["E_touch70"].m == pytest.approx(838.2, abs=0.1)
    assert t["E_step70"].m == pytest.approx(2686.6, abs=0.1)
    t2 = gr.tolerable_step_touch("2500 ohm*m", "0.5 s", cs)  # Bogha, unrounded Cs
    assert t2["E_touch70"].m == pytest.approx(840.5, abs=0.2)
    assert t2["E_step70"].m == pytest.approx(2696.1, abs=0.3)
    # 50 kg uses k = 0.116
    assert t["E_touch50"].m == pytest.approx(838.169 * 0.116 / 0.157, rel=1e-6)


def test_ieee80_b1_grid():
    r = gr.ground_grid_design(**B1, Sf=0.6, round_Cs=2)
    assert r["Rg"].m == pytest.approx(2.78, abs=0.005)
    assert r["IG"].m == pytest.approx(1908)
    assert r["GPR"].m == pytest.approx(5304, rel=0.003)
    assert r["n"] == pytest.approx(11)
    assert r["Km"] == pytest.approx(0.89, abs=0.005)
    assert r["Ki"] == pytest.approx(2.272)
    assert r["Ks"] == pytest.approx(0.406, abs=5e-4)
    # with the Annex's rounded Km the published Em is reproduced exactly
    assert 400 * 0.89 * 2.272 * 1908 / 1540 == pytest.approx(1002.1, abs=0.1)
    assert r["Em"].m == pytest.approx(1002.1, rel=0.002)
    assert not r["touch_ok"] and not r["safe"]
    assert all(r["validity"].values())


def test_ieee80_b2_rods():
    r = gr.ground_grid_design(**B1, Sf=0.6, round_Cs=2, L_R="150 m", L_r="7.5 m")
    assert r["Rg"].m == pytest.approx(2.75, abs=0.005)
    assert r["LM"].m == pytest.approx(1786.4, abs=0.1)
    assert r["Kii"] == 1.0
    assert r["Km"] == pytest.approx(0.77, abs=0.005)
    assert r["Em"].m == pytest.approx(747.4, rel=0.005)
    assert r["LS"].m == pytest.approx(1282.5)
    assert r["Es"].m == pytest.approx(548.9, rel=0.002)
    assert r["touch_ok"] and r["step_ok"] and r["safe"]


def test_schwarz_vs_sverak():
    sv = gr.grid_resistance_sverak("400 ohm*m", "1540 m", "4900 m**2", "0.5 m").m
    sw = gr.grid_resistance_schwarz("400 ohm*m", "1540 m", "4900 m**2", "0.5 m", "0.01 m")
    assert sw["Rg"].m == pytest.approx(sv, rel=0.06)
    sr = gr.grid_resistance_schwarz("400 ohm*m", "1540 m", "4900 m**2", "0.5 m", "0.01 m",
                                    n_rods=20, L_r="7.5 m", b_rod="0.0064 m")
    assert sr["Rg"] < sw["Rg"] and sr["Rg"] < sr["R2"]


def test_decrement_and_conductor():
    assert gr.decrement_factor("0.5 s", 20) == pytest.approx(1.052, abs=1e-3)
    assert gr.decrement_factor("0.5 s", 0) == 1.0
    c = gr.conductor_size("10 kA", "1 s")
    assert c["A_kcmil"].m == pytest.approx(10 * 7.00, rel=0.005)  # Table 2 Kf
    g = gr.grid_current("3180 A", Sf=0.6, Df=1.052)
    assert g["IG"].m == pytest.approx(3180 * 0.6 * 1.052)


def test_geometric_n_shapes():
    rect = gr.geometric_n("2000 m", "300 m", "5000 m**2", shape="rectangular")
    assert rect["nb"] == pytest.approx(math.sqrt(300 / (4 * math.sqrt(5000))))
    lsh = gr.geometric_n("2000 m", "300 m", "5000 m**2", L_x="100 m", L_y="75 m", shape="L")
    assert lsh["nc"] == pytest.approx((7500 / 5000) ** (0.7 * 5000 / 7500))


def test_grounding_units_strict():
    with pytest.raises(UnitsError):
        gr.grid_resistance_sverak(400, "1540 m", "4900 m**2")


# ---------------------------------------------------------------- battery

def test_duty_cycle_worksheet_hand_sum():
    # 3-period profile: 250 A 1 min, 100 A 119 min, 150 A 1 min (IEEE 485 style)
    per = [("250 A", "1 min"), ("100 A", "119 min"), ("150 A", "1 min")]
    kt = {1: 0.015, 119: 2.25, 120: 2.27, 121: 2.29}
    r = bt.duty_cycle_sizing(per, kt, aging_factor=1.0)
    s1 = 250 * 0.015
    s2 = 250 * 2.27 + (100 - 250) * 2.25
    s3 = 250 * 2.29 + (100 - 250) * 2.27 + (150 - 100) * 0.015
    assert [s["F"] for s in r["sections"]] == pytest.approx([s1, s2, s3])
    assert r["governing_section"] == 3
    assert r["uncorrected"].m == pytest.approx(max(s1, s2, s3))


def test_lead_acid_corrections_and_selection():
    per = [("100 A", "60 min")]
    kt = {30: 0.9, 60: 1.4, 120: 2.3}
    r = bt.lead_acid_sizing(per, kt, temperature_factor=1.11, design_margin=1.10,
                            available_sizes=["100 A*h", "200 A*h", "300 A*h"])
    assert r["corrected"].m == pytest.approx(140 * 1.11 * 1.10 * 1.25)
    assert r["selected"].m == 300
    rr = bt.duty_cycle_sizing(per, kt, random_load=("20 A", "30 min"), aging_factor=1.0)
    assert rr["uncorrected"].m == pytest.approx(140 + 18)
    assert bt.lead_acid_temperature_factor("60 degF") == pytest.approx(1.11)
    assert bt.lead_acid_temperature_factor("25 degC") == pytest.approx(1.0, abs=0.002)


def test_rt_plates_and_nicad():
    r = bt.duty_cycle_sizing([("120 A", "120 min")], {120: 15.0}, kind="Rt", aging_factor=1.25)
    assert r["positive_plates"] == math.ceil(120 / 15 * 1.25)
    n = bt.nicad_sizing([("50 A", "60 min")], {60: 1.2}, temperature_factor=1.2,
                        design_margin=1.0)
    assert n["corrected"].m == pytest.approx(50 * 1.2 * 1.2 * 1.25)


def test_cells_charger_ups():
    c = bt.cell_count("140 V", "105 V", "2.33 V")
    assert c["n_cells"] == 60 and c["V_end_per_cell"].m == pytest.approx(1.75)
    assert bt.charger_size("200 A*h", "8 h", "10 A").m == pytest.approx(1.1 * 25 + 10)
    u = bt.ups_battery_sizing("100 kW", 240, "15 min",
                              {"A": {10: 300, 20: 200}, "B": {10: 700, 20: 500}},
                              inverter_efficiency=0.95)
    req = 100e3 / 0.95 / 240 * 1.25
    assert u["W_per_cell_required"].m == pytest.approx(req)
    assert u["selection"]["model"] == "B" and u["selection"]["strings"] == 1


def test_battery_table_range_guard():
    with pytest.raises(ValueError):
        bt.duty_cycle_sizing([("10 A", "600 min")], {1: 0.1, 60: 1.0})


# ---------------------------------------------------------------- generator

def test_dip_matches_der_and_inverse():
    d = gn.transient_dip("100 kVA", "500 kVA", 0.2)
    assert d.m == pytest.approx(der.generator_step_dip("100 kVA", "500 kVA", 0.2).m)
    s = gn.generator_kva_for_dip("100 kVA", 0.2, d.m)
    assert s.m == pytest.approx(500)
    d2 = gn.transient_dip("100 kVA", "187.5 kVA", 0.12, "50 kVA", running_in_denominator=True)
    assert d2.m == pytest.approx(100 * 0.12 * 100 / (187.5 + 0.12 * 150))
    s2 = gn.generator_kva_for_dip("100 kVA", 0.12, d2.m, "50 kVA", running_in_denominator=True)
    assert s2.m == pytest.approx(187.5)


def test_motor_starting_kva():
    r = gn.motor_starting_kva("50 hp", "G")
    assert r["S_LR"].m == pytest.approx(50 * 6.3)
    r2 = gn.motor_starting_kva(LRA="400 A", V="480 V", multiplier=0.42)
    assert r2["S_LR_full_voltage"].m == pytest.approx(math.sqrt(3) * 480 * 400 / 1000)
    assert r2["S_LR"].m == pytest.approx(0.42 * r2["S_LR_full_voltage"].m)


LOADS = [{"tag": "EM", "running_kva": "12 kVA", "starting_kva": None},
         {"tag": "AHU1", "running_kva": "20 kVA", "starting_kva": "110 kVA"},
         {"tag": "AHU2", "running_kva": "18 kVA", "starting_kva": "95 kVA"},
         {"tag": "P1", "running_kva": "8 kVA", "starting_kva": "45 kVA"},
         {"tag": "LTG", "running_kva": "25 kVA", "starting_kva": None},
         {"tag": "FAN", "running_kva": "6 kVA", "starting_kva": "35 kVA"}]


def _brute_min_steps(loads, g, x, lim, first):
    tags = [l["tag"] for l in loads]
    d = {l["tag"]: (Q_(l["running_kva"]).m, Q_(l["starting_kva"] or l["running_kva"]).m) for l in loads}
    for k in range(1, len(tags) + 1):
        for assign in itertools.product(range(k), repeat=len(tags)):
            if set(assign) != set(range(k)):
                continue
            steps = [[t for t, a in zip(tags, assign) if a == j] for j in range(k)]
            if not set(first) <= set(steps[0]):
                continue
            run, ok = 0.0, True
            for st in steps:
                s = sum(d[t][1] for t in st)
                if 100 * x * s / (g + x * (s + run)) > lim + 1e-9:
                    ok = False
                    break
                run += sum(d[t][0] for t in st)
            if ok:
                return k
    return None


def test_plan_step_loading_optimal():
    r = gn.plan_step_loading(LOADS, "187.5 kVA", 0.12, dip_limit_pct=10.0,
                             recovery=(0.6, 0.08), recovery_limit="5 s", first_step_tags=["EM"])
    assert r["feasible"] and r["exact"]
    assert r["n_steps"] == _brute_min_steps(LOADS, 187.5, 0.12, 10.0, ["EM"])
    assert "EM" in r["steps"][0]
    for row in r["evaluation"]["steps"]:
        assert row["voltage_dip_pct"] <= 10.0 + 1e-9
        assert row["recovery_s"].m == pytest.approx(0.6 + 0.08 * row["voltage_dip_pct"])


def test_step_load_check_flags():
    chk = gn.step_load_check([["AHU1", "EM"], ["AHU1"]], LOADS, "187.5 kVA", 0.12,
                             dip_limit_pct=10, P_gen="150 kW", gen_pf=0.8, first_step_tags=["EM"])
    assert not chk["ok"]
    assert any("exactly once" in p for p in chk["problems"])


def test_generator_sizing():
    loads = [{"tag": "M1", "running_kva": "60 kVA", "starting_kva": "350 kVA", "pf": 0.85},
             {"tag": "L", "running_kva": "40 kVA", "pf": 1.0}]
    r = gn.generator_sizing(loads, 0.15, 20.0, standard_kw=["100 kW", "150 kW", "200 kW", "250 kW"])
    kva_dip = 0.15 * 350 * 0.8 / 0.2
    assert r["kva_for_dip"].m == pytest.approx(kva_dip)
    assert r["governs"] == "motor starting dip"
    assert r["selected_kw"].m == 200


# ---------------------------------------------------------------- power quality

def test_pf_correction():
    r = pq.pf_correction_kvar("100 kW", 0.70, 0.95)
    assert r["Qc"].m == pytest.approx(69.15, abs=0.02)
    after = pq.pf_after_capacitor(r["S_before"], 0.70, r["Qc"])
    assert after["pf"] == pytest.approx(0.95)
    assert pq.capacitor_output("100 kVA", "460 V", "480 V").m == pytest.approx(100 * (460 / 480) ** 2)


def test_resonance():
    r = pq.resonant_harmonic("300 kVA", S_tx="1500 kVA", Z_tx_pu=0.0575)
    assert r["h_r"] == pytest.approx(math.sqrt(1500 / (300 * 0.0575)))
    assert r["h_r"] == pytest.approx(9.33, abs=0.01) and not r["resonance_risk"]
    r2 = pq.resonant_harmonic("600 kVA", S_sc="15 MVA")
    assert r2["h_r"] == pytest.approx(5.0) and 5 in r2["near_characteristic"]
    f = pq.detuned_filter(0.07, "480 V")
    assert f["h_tuned"] == pytest.approx(3.78, abs=0.01)
    assert f["V_capacitor"].m == pytest.approx(480 / 0.93)


def test_ieee519():
    v = pq.ieee519_voltage_check("480 V", {5: 4.0, 7: 3.0, 11: 1.5})
    assert v["THD_pct"] == pytest.approx(math.sqrt(16 + 9 + 2.25))
    assert v["individual_limit_pct"] == 5.0 and v["THD_limit_pct"] == 8.0 and v["ok"]
    c = pq.ieee519_current_check("30 kA", "1000 A", {5: "80 A", 7: "50 A", 11: "30 A", 2: "5 A"})
    assert c["ISC_over_IL"] == pytest.approx(30)
    assert c["TDD_limit_pct"] == 8.0
    assert c["TDD_pct"] == pytest.approx(math.sqrt(64 + 25 + 9 + 0.25))
    assert 5 in c["violations"]  # 8 % > 7 %
    assert 2 not in c["violations"]  # 0.5 % <= 0.25 x 7 %
    assert pq.thd({1: 100, 5: 3, 7: 4}) == pytest.approx(5.0)
