import glob
import os
from decimal import Decimal as D

import pytest

from plephys.econ import estimate as es
from plephys.econ import femp

NIST = glob.glob(os.path.expanduser(
    "~/Projects/ple-data/dataset/tasks/heat-rejection-life-cycle-cost/environment/filesystem/*/"
    "economics/NISTIR85-3273-40*.xlsx"))


# ---- FEMP factors -------------------------------------------------------------------------------

def test_upv_textbook():
    assert femp.upv(0.03, 25) == pytest.approx(17.4131, abs=1e-4)     # standard P/A table
    assert femp.spv(0.03, 10) == pytest.approx(0.744094, abs=1e-6)


def test_upv_star_matches_published_nonfuel_table():
    # NIST 2025 data release, 'Indices - Non-Energy' Table 3a (DOE d = 3 %), e = -5 %:
    assert femp.upv_star(0.03, -0.05, 1) == pytest.approx(0.9223300970873796, rel=1e-12)
    assert femp.upv_star(0.03, -0.05, 2) == pytest.approx(1.7730229050805941, rel=1e-12)
    # e = -1.5 %, n = 6
    assert femp.upv_star(0.03, -0.015, 6) == pytest.approx(5.146487430096144, rel=1e-12)


def test_upv_star_closed_form_equals_sum():
    d, e = 0.03, 0.017
    s = sum(((1 + e) / (1 + d)) ** t for t in range(1, 31))
    assert femp.upv_star(d, e, 30) == pytest.approx(s, rel=1e-12)
    assert femp.upv_star(0.03, 0.0, 20) == pytest.approx(femp.upv(0.03, 20), rel=1e-12)


def test_delayed_start_two_ways():
    d, n, k = 0.03, 20, 1
    direct = sum(1 / (1 + d) ** t for t in range(k + 1, k + n + 1))
    assert femp.delayed(femp.upv(d, k + n), femp.upv(d, k)) == pytest.approx(direct, rel=1e-12)
    assert femp.delayed(femp.upv(d, k + n), femp.upv(d, k)) == pytest.approx(
        femp.upv(d, n) * femp.spv(d, k), rel=1e-12)


def test_real_rate_restatement():
    assert femp.real_rate_from_nominal(0.045, 0.015) == pytest.approx(0.029557, abs=1e-6)
    assert femp.implied_inflation(0.045, 0.03) == pytest.approx(0.0145631, abs=1e-6)


def test_replacement_and_salvage():
    # 1-yr construction, 15-yr life, 26-yr study period -> replaced at year 16; at year 26 the
    # replacement has used 10 of 15 years -> salvage 1/3 of its cost
    assert femp.replacement_years(1, 15, 26) == [16]
    assert femp.straight_line_salvage(300.0, 15, 16, 26) == pytest.approx(100.0)
    assert femp.replacement_years(1, 25, 26) == []      # replacement at study end is not made


def test_analyse_and_compare():
    d = 0.03
    base = femp.Alternative("basic", 100_000,
                            [femp.Recurring("elec", 20_000, "escalating", e=0.01),
                             femp.Recurring("om", 2_000)],
                            [femp.Item("cells", 90_000, life=15)])
    alt = femp.Alternative("prop", 130_000,
                           [femp.Recurring("elec", 15_000, "escalating", e=0.01),
                            femp.Recurring("om", 2_000)],
                           [femp.Item("cells", 120_000, life=20)])
    a, b = femp.analyse(alt, d, 26, delay=1), femp.analyse(base, d, 26, delay=1)
    # hand check of the basic design's replacement and salvage
    assert b["replacement"] == pytest.approx(90_000 / 1.03 ** 16, rel=1e-12)
    assert b["salvage"] == pytest.approx(90_000 * (5 / 15) / 1.03 ** 26, rel=1e-12)
    assert a["replacement"] == pytest.approx(120_000 / 1.03 ** 21, rel=1e-12)
    assert a["salvage"] == pytest.approx(120_000 * (15 / 20) / 1.03 ** 26, rel=1e-12)
    c = femp.compare(a, b)
    assert c["net_savings"] == pytest.approx(b["lcc"] - a["lcc"])
    # SIR consistency: NS = PV(op savings) - PV(added investment)  (HB 135)
    assert c["operational_savings_pv"] - c["delta_investment_pv"] == pytest.approx(c["net_savings"])
    assert femp.airr(1.0, 0.03, 25) == pytest.approx(0.03)


@pytest.mark.skipif(not NIST, reason="NIST data release not present")
def test_nist_release_upv_table_equals_index_sum():
    sup = femp.NistSupplement(NIST[0])
    assert sup.rates()["DOE Real Discount Rate"] == pytest.approx(0.03)
    region, div = sup.division_of_state("AZ")
    assert div == "Mountain"
    idx = sup.price_index(div, "Commercial", "Electricity")
    for n in (1, 2, 10, 25, 40):
        tab = sup.upv_energy(div, "Commercial", "Electricity", n)
        assert femp.upv_star_from_index(0.03, idx, n) == pytest.approx(tab, rel=1e-9)
    with pytest.raises(ValueError):
        sup.upv_energy("West", "Commercial", "Electricity", 5)   # region is ambiguous


# ---- estimates ----------------------------------------------------------------------------------

def test_stationing():
    assert es.station("STA 8+69.58") == pytest.approx(869.58)
    assert es.length_between("STA 0+00.00", "8+69.58") == pytest.approx(869.58)
    assert es.length_between("15+56.09", "26+49.65") == pytest.approx(1093.56)
    assert es.fmt_station(1556.09) == "15+56.09"
    assert es.stations_in("S-5 to S-8, STA 8+69.58 to 15+56.09") == pytest.approx([869.58, 1556.09])


def test_pipe_run_rounding():
    r = [{"size": 36, "length": 300.2}, {"size": 36, "length": 569.38}, {"size": 48, "length": 686.51}]
    assert es.pipe_run_lengths(r) == {36: 870, 48: 687}


SCHED = """Item No. Description Unit Unit Price
2.04 36-inch RCP LF $172.00
2.06 48-inch RCP LF $258.00
2.30 Catch basin, Type A, standard curb inlet, depth £ 6 ft EA $4,850.00
2.35 Storm drain manhole, 48-inch dia., depth £ 8 ft EA $6,400.00
2.36 Storm drain manhole, 60-inch dia., depth £ 10 ft EA $8,750.00
2.45 Detention basin outlet structure, per plan LS Actual, ‡ $18,000
1.15 Dust control (SNHD Section 90 compliance), duration of construction LS Actual
Stormwater pollution prevention (BMP installation, maintenance, removal), 1.5% of items 1.01 –
"""


def test_schedule_parse_and_match():
    s = es.parse_schedule_text(SCHED)
    assert s["2.30"].price == D("4850.00") and s["2.30"].unit == "EA"
    assert s["2.45"].basis == "actual" and "18,000" in s["2.45"].note
    hits = es.match_schedule("Storm drain manhole, 60-inch dia., depth <= 10 ft", s, unit="EA")
    assert hits[0][1].item == "2.36"
    hits = es.match_schedule("48-inch RCP, Class III", s, unit="LF")
    assert hits[0][1].item == "2.06" and all(h[1].item != "2.04" for h in hits)


def test_estimate_reconciliation_and_bond_rounding():
    e = es.Estimate([
        es.Line("2.04", "36-inch RCP", D(870), "LF", D(172), "2"),
        es.Line("2.35", "SDMH 48", D(14), "EA", D(6400), "2"),
        es.Line("2.45", "Outlet structure", D(1), "LS", D(28000), "2"),
    ])
    s0 = e.subtotal("2")
    e.set("2.04", qty=871, source="C-6, STA 0+00 to 8+70.40, rounded up")
    e.add(es.Line("2.36", "SDMH 60", D(2), "EA", D(8750), "2"), source="C-9")
    rec = e.reconciliation()
    assert rec[0]["delta"] == D(172) and rec[1]["delta"] == D(17500)
    assert e.subtotal("2") - s0 == sum(r["delta"] for r in rec)
    assert es.round_to(D("5356123.45"), 1000, "up") == D(5357000)
    issues = e.check_against_schedule(es.parse_schedule_text(SCHED))
    assert {"item": "2.45", "issue": "actual (carried amount stands)", "note": "‡ $18,000"} in issues


def test_markup_chain():
    rows = es.markup_chain(1000, [("OH", 0.10, "running"), ("profit", 0.10, "running"),
                                  ("bond", 0.01, "base")])
    assert [r["amount"] for r in rows] == [D("100.00"), D("110.00"), D("10.00")]
    assert rows[-1]["total"] == D("1220.00")


def test_evaluate_workbook(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Estimate"
    ws.append(["Item", "Description", "Quantity", "Unit", "Unit Price", "Extended Cost"])
    ws.append(["2.04", "36-inch RCP", 870, "LF", 172, "=C2*E2"])
    ws.append(["2.06", "48-inch RCP", 687, "LF", 258, "=C3*E3"])
    ws.append(["Subtotal", None, None, None, None, "=SUM(F2:F3)"])
    ws.append(["Bond", None, None, None, None, "=CEILING(F4*1.1,1000)"])
    p = tmp_path / "e.xlsx"
    wb.save(p)
    v = es.evaluate_workbook(p)
    assert v["Estimate"]["F4"] == 870 * 172 + 687 * 258
    assert v["Estimate"]["F5"] == 1000 * -(-(870 * 172 + 687 * 258) * 1.1 // 1000)
    rows = list(es.table_rows(p, "Estimate", evaluated=v))
    assert rows[0]["Extended Cost"] == 870 * 172
