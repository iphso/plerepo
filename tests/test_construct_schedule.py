"""Construction scheduling: CPM, calendars, resource-constrained scheduling, levelling, 4D, EVM.

Checks are hand-worked networks (traced by the precedence-diagramming rules in O'Brien &
Plotnick, CPM in Construction Management, Ch. 7-12) cross-checked by a second, independent
method (path enumeration for the project duration and float; brute-force search for levelling
and resource feasibility).  Holidays: 5 U.S.C. 6103 and OPM's published 2026 holiday list.
EVM: PMI Practice Standard for EVM formulas on a worked status.
"""

import datetime as dt
import itertools

import pytest

from plephys import api
from plephys.construct import evm
from plephys.construct import schedule as s
from plephys.units import Q_, UnitsError

NET = [
    {"id": "A", "duration": 3},
    {"id": "B", "duration": 4, "predecessors": "A"},
    {"id": "C", "duration": 2, "predecessors": ["A SS+1"]},
    {"id": "D", "duration": 5, "predecessors": ["B", "C FF+2"]},
    {"id": "E", "duration": 1, "predecessors": ["C"]},
]


def test_cpm_mixed_relationships_hand_worked():
    r = s.cpm(NET)
    a = r["activities"]
    # forward: C starts 1 day after A starts (SS+1); D: max(EF_B=7, EF_C+2-5=0) -> 7
    assert (a["C"]["ES"], a["C"]["EF"]) == (1, 3)
    assert (a["D"]["ES"], a["D"]["EF"]) == (7, 12)
    # backward: LF_C = min(LF_D - 2 (FF), LS_E (FS)) = min(10, 11) = 10
    assert (a["C"]["LS"], a["C"]["LF"], a["C"]["TF"], a["C"]["FF"]) == (8, 10, 7, 0)
    assert (a["E"]["TF"], a["E"]["FF"]) == (8, 8)
    assert r["finish"] == 12 and r["critical_paths"] == [["A", "B", "D"]]


def _longest_paths(acts):
    """Second method for an FS-only network: enumerate every path, duration = longest path;
    TF_i = T - longest path through i."""
    preds = {a["id"]: s._pred_list(a.get("predecessors")) for a in acts}
    d = {a["id"]: a["duration"] for a in acts}
    succ = {k: [j for j in preds if any(p["id"] == k for p in preds[j])] for k in preds}

    def paths_from(k):
        if not succ[k]:
            return [[k]]
        return [[k] + p for j in succ[k] for p in paths_from(j)]

    allp = [p for k in preds if not preds[k] for p in paths_from(k)]
    T = max(sum(d[x] for x in p) for p in allp)
    tf = {k: T - max(sum(d[x] for x in p) for p in allp if k in p) for k in preds}
    return T, tf


def test_cpm_fs_network_agrees_with_path_enumeration():
    acts = [{"id": "A", "duration": 4}, {"id": "B", "duration": 6}, {"id": "C", "duration": 3, "predecessors": "A"},
            {"id": "D", "duration": 5, "predecessors": "A;B"}, {"id": "E", "duration": 2, "predecessors": "C,D"},
            {"id": "F", "duration": 7, "predecessors": ["B"]}, {"id": "G", "duration": 1, "predecessors": ["E", "F"]}]
    r = s.cpm(acts)
    T, tf = _longest_paths(acts)
    assert r["finish"] == T == 14
    for k, v in tf.items():
        assert r["activities"][k]["TF"] == v
    assert r["critical_paths"] == [["B", "D", "E", "G"], ["B", "F", "G"]]


def test_cpm_deadline_negative_float_and_sf():
    acts = [{"id": "A", "duration": 5}, {"id": "B", "duration": 3, "predecessors": [{"id": "A", "type": "SF", "lag": 6}]}]
    r = s.cpm(acts, deadline=6)
    a = r["activities"]
    # SF+6: F_B >= S_A + 6 -> ES_B = 3, EF_B = 6
    assert (a["B"]["ES"], a["B"]["EF"]) == (3, 6)
    assert r["finish"] == 6 and a["A"]["TF"] == 0
    r2 = s.cpm(acts, deadline=5)
    assert r2["min_total_float"] == -1 and r2["activities"]["B"]["critical"]


def test_predecessor_parsing_and_cycle():
    assert s.parse_predecessor("C-101") == {"id": "C-101", "type": "FS", "lag": 0.0}
    assert s.parse_predecessor("A:FF-1") == {"id": "A", "type": "FF", "lag": -1.0}
    assert s.parse_predecessor("A FS 3")["lag"] == 3.0
    with pytest.raises(ValueError, match="cycle"):
        s.cpm([{"id": "A", "duration": 1, "predecessors": "B"}, {"id": "B", "duration": 1, "predecessors": "A"}])
    # durations as time quantities
    assert s.cpm([{"id": "A", "duration": Q_(3, "day")}])["finish"] == 3


def test_check_schedule_finds_violations():
    r = s.check_schedule(NET, {"A": 0, "B": 2, "C": 1, "D": 7, "E": 3}, deadline=11)
    assert not r["ok"] and r["exceeds_deadline"]
    assert r["violations"] == [{"activity": "B", "predecessor": "A", "type": "FS", "lag": 0, "short_by": 1}]


def test_calendar_with_holiday():
    cal = s.WorkCalendar("2026-07-01", holidays=["2026-07-03"])
    assert cal.date_of(0) == dt.date(2026, 7, 1)          # Wednesday
    assert cal.date_of(2) == dt.date(2026, 7, 6)          # Fri 3 Jul (Independence Day observed) skipped
    assert cal.period_of("2026-07-04") == 2               # Saturday maps to next working day
    assert cal.finish_date(0, 5) == dt.date(2026, 7, 8)
    assert cal.workdays_between("2026-07-01", "2026-07-15") == 9
    assert s.add_workdays("2026-12-24", 1, holidays=["2026-12-25"]) == dt.date(2026, 12, 28)
    six = s.WorkCalendar("2026-07-01", workdays=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    assert six.date_of(3) == dt.date(2026, 7, 4)


def test_us_federal_holidays_2026_opm():
    h = s.us_federal_holidays(2026)
    for d in ["2026-01-01", "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
              "2026-10-12", "2026-11-11", "2026-11-26", "2026-12-25"]:
        assert dt.date.fromisoformat(d) in h
    assert len(h) == 11


RC = [{"id": "A", "duration": 2, "resources": {"crew": 2}},
      {"id": "B", "duration": 3, "resources": {"crew": 2}},
      {"id": "C", "duration": 2, "predecessors": "A", "resources": {"crew": 1}},
      {"id": "D", "duration": 1, "predecessors": "B;C", "resource_totals": {"crew": 3}}]


def _feasible(acts, starts, caps):
    chk = s.check_schedule(acts, starts)
    lim = s.check_resource_limits(acts, starts, caps)
    return chk["ok"] and lim["ok"]


def test_serial_sgs_feasible_and_optimal_on_small_net():
    r = s.resource_constrained_schedule(RC, {"crew": 3}, priority="LFT")
    assert _feasible(RC, r["starts"], {"crew": 3})
    # brute force optimum makespan over integer starts 0..8
    best = min(max(st[i] + a["duration"] for i, a in enumerate(RC))
               for st in itertools.product(range(9), repeat=4)
               if _feasible(RC, dict(zip("ABCD", st)), {"crew": 3}))
    assert r["makespan"] == best == 6   # A 0-2, B 2-5 // C 2-4, D 5-6
    # unlimited capacity reproduces CPM
    r2 = s.resource_constrained_schedule(RC, {"crew": 99})
    assert r2["makespan"] == r2["cpm_duration"] == 5
    for rule in ["LST", "MSLK", "SPT", "LPT", "MTS", "GRPW", "ORDER", "EST"]:
        rr = s.resource_constrained_schedule(RC, {"crew": 3}, priority=rule)
        assert _feasible(RC, rr["starts"], {"crew": 3})
    with pytest.raises(ValueError, match="capacity"):
        s.resource_constrained_schedule(RC, {"crew": 1})


def test_resource_profile_spans_yard_stock():
    acts = [{"id": "SH", "duration": 2}, {"id": "PO", "duration": 1, "predecessors": "SH"},
            {"id": "ST", "duration": 1, "predecessors": "PO FS+3"}]
    st = s.cpm(acts)["activities"]
    starts = {k: v["ES"] for k, v in st.items()}
    rp = s.resource_profile(acts, starts, spans=[{"resource": "soffit", "amount": 800, "from": "SH", "to": "ST"}])
    assert rp["profile"]["soffit"] == [800.0] * 7 and rp["peak"]["soffit"] == 800
    lim = s.check_resource_limits(acts, starts, {"soffit": 700},
                                  spans=[{"resource": "soffit", "amount": 800, "from": "SH", "to": "ST"}])
    assert not lim["ok"] and len(lim["exceedances"]) == 7


def test_burgess_levelling_matches_brute_force():
    acts = [{"id": "A", "duration": 4, "resources": {"w": 2}},
            {"id": "B", "duration": 2, "resources": {"w": 3}},
            {"id": "C", "duration": 2, "predecessors": "B", "resources": {"w": 2}},
            {"id": "D", "duration": 1, "resources": {"w": 4}}]
    r = s.level_resources(acts)
    assert r["finish"] == 4 and r["sum_of_squares_after"] <= r["sum_of_squares_before"]
    assert s.check_schedule(acts, r["starts"], deadline=4)["ok"]
    best = None
    for st in itertools.product(range(5), repeat=4):
        S = dict(zip("ABCD", st))
        if s.check_schedule(acts, S, deadline=4)["ok"]:
            v = s.resource_profile(acts, S, ["w"], horizon=4)["sum_of_squares"]["w"]
            best = v if best is None else min(best, v)
    assert r["sum_of_squares_after"] == best


def test_crew_duration_two_forms():
    a = s.crew_duration(Q_(809.8, "ft**2"), Q_(400, "ft**2/day"))
    assert a["duration"].magnitude == 3 and a["duration_exact"].magnitude == pytest.approx(2.0245)
    # unit-hour form: 0.02 h/sf x 1600 sf = 32 labour-h; 4-person crew, 8 h/day -> 1 day
    b = s.crew_duration(Q_(1600, "ft**2"), unit_hours=Q_(0.02, "hour/ft**2"), crew_size=4)
    assert b["labour_hours"].magnitude == pytest.approx(32) and b["duration"].magnitude == 1
    with pytest.raises(UnitsError):
        s.crew_duration(Q_(100, "ft**2"), Q_(10, "ft**2"))


def test_4d_status_and_conflicts():
    sch = s.cpm(NET)
    st = s.element_status(sch, {"col": "A", "slab": "D", "shore": {"install": "B", "remove": "D"}}, 9)
    assert st["status"] == {"col": "complete", "slab": "in_progress", "shore": "being_removed"}
    assert s.in_progress(sch, 3) == ["B", "E"]
    c = s.workspace_conflicts(sch, {"B": "Z1", "E": ["Z1", "Z2"], "D": "Z2"})
    assert c == [{"a": "B", "b": "E", "zones": ["Z1"], "from": 3, "to": 4}]
    assert s.group_spans(sch, {"lift": ["A", "B", "C"]}) == {"lift": {"start": 0, "finish": 7}}


def test_cpm_through_api_and_calendar_handle():
    r = api.call("construct.schedule.cpm", {"activities": NET})
    assert r["ok"] and r["result"]["finish"] == 12
    h = api.call("construct.schedule.WorkCalendar", {"start": "2026-07-01", "holidays": ["2026-07-03"]}, keep="$t_cal")
    assert h["ok"]
    assert api.call("$t_cal.date_of", {"period": 2})["result"] == "2026-07-06"


# ---------------------------------------------------------------- earned value

def test_earned_value_pmi_formulas():
    U = lambda v: Q_(v, "USD")
    r = evm.earned_value(BAC=U(100000), PV=U(50000), EV=U(40000), AC=U(45000), ETC=U(70000))
    assert r["SPI"] == pytest.approx(0.8) and r["CPI"] == pytest.approx(0.888889, rel=1e-5)
    assert r["SV"].magnitude == -10000 and r["CV"].magnitude == -5000
    assert r["EAC_cpi"].magnitude == pytest.approx(112500)
    assert r["EAC_budget_rate"].magnitude == pytest.approx(105000)
    assert r["EAC_cpi_spi"].magnitude == pytest.approx(45000 + 60000 / (0.8 * 0.888889), rel=1e-6)  # 129375
    assert r["EAC_bottom_up"].magnitude == 115000 and r["VAC_cpi"].magnitude == pytest.approx(-12500)
    assert r["TCPI_to_BAC"] == pytest.approx(60000 / 55000)
    assert evm.tcpi(U(100000), U(40000), U(45000), EAC=U(112500)) == pytest.approx(60000 / 67500)
    with pytest.raises(UnitsError):
        evm.earned_value(100000, 50000, 40000, 45000)


def test_planned_value_curve_and_earned_schedule():
    acts = [{"id": "A", "duration": 2, "budget": Q_(200, "USD"), "start": 0},
            {"id": "B", "duration": 4, "budget": Q_(400, "USD"), "start": 2}]
    pv = evm.planned_value_curve(acts)
    assert list(pv["cumulative"].magnitude) == [100, 200, 300, 400, 500, 600]
    ev = evm.earned_value_from_progress({"A": Q_(200, "USD"), "B": Q_(400, "USD")}, {"A": 100, "B": 25})
    assert ev.magnitude == 300
    es = evm.earned_schedule(pv["cumulative"], ev, actual_time=4)
    # EV 300 equals cumulative PV at end of period 3 -> ES = 3, SPI(t) = 0.75
    assert es["ES"] == pytest.approx(3.0) and es["SPI_t"] == pytest.approx(0.75)
    es2 = evm.earned_schedule(pv["cumulative"], Q_(350, "USD"), actual_time=4)
    assert es2["ES"] == pytest.approx(3.5)
