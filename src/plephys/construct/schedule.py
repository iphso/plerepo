"""Construction scheduling: CPM with FS/SS/FF/SF relationships and lags, working-day calendars,
resource-constrained scheduling (serial schedule generation scheme with priority rules),
resource levelling (Burgess minimum sum of squares), resource profiles and limit checks,
crew/productivity durations and 4D (activity -> element) status.

Time convention (the precedence-diagramming convention used by Primavera-style tools and most
texts that count from day 0):

* time is counted in WORKING-DAY periods from 0;
* an activity of duration d that starts at ES occupies periods ES, ES+1, ..., ES+d-1 and
  finishes at EF = ES + d ("the day after its last", i.e. the boundary at the end of its last
  day).  Texts that number the first day 1 report the same schedule as ES+1 / EF.
* relationships (Fondahl / PDM):  FS: S_j >= F_i + lag   SS: S_j >= S_i + lag
                                  FF: F_j >= F_i + lag   SF: F_j >= S_i + lag

Durations and lags are working-day counts (plain numbers); a pint time quantity ("3 day",
"2 week" = 14 calendar days, so prefer days) is converted to days.  Use ``WorkCalendar`` to turn
period indices into dates.  Resource amounts are in whatever unit the caller uses (crane hours
per day, workers, sf of soffit...): they are counts per period and stay plain numbers.

Activities are plain dicts so an agent can pass JSON::

    {"id": "B", "duration": 3, "predecessors": ["A", "C SS+2", {"id": "D", "type": "FF", "lag": 1}],
     "resources": {"crane_h": 1.5}}            # per working day while in progress
    # or "resource_totals": {"crane_h": 4.5}   # spread evenly over the duration

Predecessor strings: "A", "A FS", "A SS+2", "A:FF-1", "A FS 3"; a single string "A;B" or "A,B"
lists several.  ``not_before`` (period) imposes a start-no-earlier-than constraint.

References: Fondahl (1961) / O'Brien & Plotnick, *CPM in Construction Management*, 8th ed.,
Ch. 7-12 (forward / backward pass, precedence relationships, total and free float);
Kolisch (1996) "Serial and parallel resource-constrained project scheduling methods revisited",
EJOR 90:320-333 (serial SGS, priority rules LFT/LST/MTS/GRPW/MSLK/SPT); Burgess & Killebrew
(1962) "Variation in activity level on a CPM network", J. Ind. Eng. 13(2) (levelling by minimum
sum of squares).
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import math
import re
from collections import defaultdict
from typing import Any

import pint

from ..units import Q_, require

_REL = ("FS", "SS", "FF", "SF")
_EPS = 1e-9


# =============================================================================================
# parsing
# =============================================================================================

def _days(x, name="duration") -> float:
    if isinstance(x, pint.Quantity):
        return float(require(x, "day", name).to("day").magnitude)
    if isinstance(x, str):
        s = x.strip()
        try:
            return float(s)
        except ValueError:
            return float(require(s, "day", name).to("day").magnitude)
    return float(x)


def _num(v):
    return int(round(v)) if abs(v - round(v)) < 1e-9 else v


_PRED_TYPED = re.compile(r"^(?P<id>.+?)[\s:]+(?P<type>FS|SS|FF|SF)\s*(?P<lag>[-+]?\s*\d+(?:\.\d+)?)?\s*$",
                         re.IGNORECASE)
_PRED_LAG = re.compile(r"^(?P<id>\S+)\s+(?P<lag>[-+]\s*\d+(?:\.\d+)?)\s*$")


def parse_predecessor(p) -> dict:
    """One predecessor spec -> {"id", "type", "lag"}.  Accepts "A", "A FS", "A SS+2", "A:FF-1",
    "A FS 3", or a dict {"id", "type", "lag"} (type default FS, lag default 0)."""
    if isinstance(p, dict):
        pid = p.get("id", p.get("activity", p.get("pred")))
        typ = str(p.get("type", p.get("rel", "FS"))).upper()
        lag = _days(p.get("lag", 0), "lag")
    else:
        s = str(p).strip()
        m = _PRED_TYPED.match(s) or _PRED_LAG.match(s)
        if m:
            pid = m.group("id").strip()
            typ = (m.groupdict().get("type") or "FS").upper()
            lag = float(m.group("lag").replace(" ", "")) if m.group("lag") else 0.0
        elif s and not re.search(r"\s", s):
            pid, typ, lag = s, "FS", 0.0
        else:
            raise ValueError(f"cannot parse predecessor {p!r}")
    if typ not in _REL:
        raise ValueError(f"relationship type must be one of {_REL}, got {typ!r}")
    return {"id": str(pid), "type": typ, "lag": lag}


def _pred_list(raw) -> list[dict]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        parts = [x for x in re.split(r"[;,]", raw) if x.strip()]
        return [parse_predecessor(x) for x in parts]
    if isinstance(raw, dict):
        return [parse_predecessor(raw)]
    return [parse_predecessor(x) for x in raw]


def _normalize(activities) -> tuple[list[str], dict[str, dict]]:
    order, acts = [], {}
    for a in activities:
        aid = str(a.get("id", a.get("activity_id")))
        if aid in acts:
            raise ValueError(f"duplicate activity id {aid!r}")
        d = _days(a.get("duration", a.get("duration_days", 0)))
        if d < 0:
            raise ValueError(f"{aid}: negative duration")
        preds = _pred_list(a.get("predecessors", a.get("preds")))
        res = dict(a.get("resources") or {})
        for k, tot in (a.get("resource_totals") or {}).items():
            res[k] = res.get(k, 0.0) + (float(tot) / d if d > 0 else 0.0)
        acts[aid] = {"id": aid, "d": d, "preds": preds, "res": {k: float(v) for k, v in res.items()},
                     "not_before": _days(a["not_before"], "not_before") if a.get("not_before") is not None else None,
                     "raw": a}
        order.append(aid)
    for aid, a in acts.items():
        for p in a["preds"]:
            if p["id"] not in acts:
                raise ValueError(f"{aid}: unknown predecessor {p['id']!r}")
    return order, acts


def _successors(order, acts):
    succ = {k: [] for k in order}
    for j in order:
        for p in acts[j]["preds"]:
            succ[p["id"]].append({"id": j, "type": p["type"], "lag": p["lag"]})
    return succ


def _topo(order, acts) -> list[str]:
    indeg = {k: len(acts[k]["preds"]) for k in order}
    succ = _successors(order, acts)
    ready = [k for k in order if indeg[k] == 0]
    out = []
    while ready:
        k = ready.pop(0)
        out.append(k)
        for s in succ[k]:
            indeg[s["id"]] -= 1
            if indeg[s["id"]] == 0:
                ready.append(s["id"])
    if len(out) != len(order):
        cyc = [k for k in order if indeg[k] > 0]
        raise ValueError(f"precedence network has a cycle among {cyc[:10]}")
    return out


def _earliest_from(p, S, F, d_j) -> float:
    """Earliest start of j implied by one relationship given predecessor start S / finish F."""
    t, lag = p["type"], p["lag"]
    if t == "FS":
        return F + lag
    if t == "SS":
        return S + lag
    if t == "FF":
        return F + lag - d_j
    return S + lag - d_j  # SF


# =============================================================================================
# CPM
# =============================================================================================

def cpm(activities: list[dict], start: float = 0, deadline: float | None = None,
        max_paths: int = 20) -> dict:
    """Critical path method: forward and backward pass with FS/SS/FF/SF relationships and lags.

    Forward pass  ES_j = max(start, not_before_j, max over preds of the relationship bound)
                  FS: F_i+lag  SS: S_i+lag  FF: F_i+lag-d_j  SF: S_i+lag-d_j ;  EF = ES + d
    Backward pass LF_i = min(T, min over succs of)  FS: LS_j-lag  SS: LS_j-lag+d_i
                  FF: LF_j-lag  SF: LF_j-lag+d_i ;  LS = LF - d,  T = deadline or max EF
    Total float TF = LS - ES.  Free float FF_i = min over successors of the relationship slack
    (FS: ES_j-EF_i-lag, SS: ES_j-ES_i-lag, FF: EF_j-EF_i-lag, SF: EF_j-ES_i-lag), or T - EF_i
    for an activity with no successors.  Critical: TF equal to the minimum total float
    (0 when no deadline is imposed).

    Returns per-activity {ES, EF, LS, LF, TF, FF, critical}, project ``finish``, the critical
    activities in topological order and the driving critical paths (chains of critical
    activities linked by zero-slack relationships; at most ``max_paths``).
    Reference: O'Brien & Plotnick, CPM in Construction Management, Ch. 7-12.
    """
    order, acts = _normalize(activities)
    topo = _topo(order, acts)
    succ = _successors(order, acts)
    start = _days(start, "start")
    ES, EF = {}, {}
    for j in topo:
        a = acts[j]
        es = start if a["not_before"] is None else max(start, a["not_before"])
        for p in a["preds"]:
            es = max(es, _earliest_from(p, ES[p["id"]], EF[p["id"]], a["d"]))
        ES[j], EF[j] = es, es + a["d"]
    finish = max(EF.values()) if EF else start
    T = finish if deadline is None else _days(deadline, "deadline")
    LS, LF = {}, {}
    for i in reversed(topo):
        d = acts[i]["d"]
        lf = T
        for s in succ[i]:
            j, t, lag = s["id"], s["type"], s["lag"]
            if t == "FS":
                lf = min(lf, LS[j] - lag)
            elif t == "SS":
                lf = min(lf, LS[j] - lag + d)
            elif t == "FF":
                lf = min(lf, LF[j] - lag)
            else:
                lf = min(lf, LF[j] - lag + d)
        LF[i], LS[i] = lf, lf - d
    out, slack = {}, {}
    for i in order:
        ff = T - EF[i] if not succ[i] else math.inf
        for s in succ[i]:
            j, t, lag = s["id"], s["type"], s["lag"]
            r = {"FS": ES[j] - EF[i], "SS": ES[j] - ES[i], "FF": EF[j] - EF[i], "SF": EF[j] - ES[i]}[t] - lag
            slack[(i, j, t)] = r
            ff = min(ff, r)
        out[i] = {"ES": _num(ES[i]), "EF": _num(EF[i]), "LS": _num(LS[i]), "LF": _num(LF[i]),
                  "TF": _num(LS[i] - ES[i]), "FF": _num(ff), "duration": _num(acts[i]["d"])}
    tf_min = min((v["TF"] for v in out.values()), default=0)
    crit = {i for i in order if abs(out[i]["TF"] - tf_min) < _EPS}
    for i in order:
        out[i]["critical"] = i in crit
    # driving critical chains
    paths: list[list[str]] = []
    starts = [i for i in topo if i in crit and not any(
        p["id"] in crit and abs(slack[(p["id"], i, p["type"])]) < _EPS for p in acts[i]["preds"])]

    def walk(node, path):
        if len(paths) >= max_paths:
            return
        nxt = [s["id"] for s in succ[node] if s["id"] in crit and abs(slack[(node, s["id"], s["type"])]) < _EPS]
        if not nxt:
            paths.append(path)
            return
        for n in dict.fromkeys(nxt):
            walk(n, path + [n])

    for s0 in starts:
        walk(s0, [s0])
    return {"activities": out, "start": _num(start), "finish": _num(finish), "duration": _num(finish - start),
            "deadline": None if deadline is None else _num(T), "min_total_float": tf_min,
            "critical_activities": [i for i in topo if i in crit], "critical_paths": paths}


def check_schedule(activities: list[dict], starts: dict, deadline: float | None = None) -> dict:
    """Verify a given schedule (activity id -> start period) against every relationship (with
    its type and lag), not_before constraints and an optional deadline.  Finish = start +
    duration.  Returns the violations (each with the shortfall in periods) and the finish."""
    order, acts = _normalize(activities)
    S = {k: _days(starts[k], k) for k in order if k in starts}
    missing = [k for k in order if k not in S]
    F = {k: S[k] + acts[k]["d"] for k in S}
    viol = []
    for j in order:
        if j not in S:
            continue
        nb = acts[j]["not_before"]
        if nb is not None and S[j] < nb - _EPS:
            viol.append({"activity": j, "rule": "not_before", "short_by": _num(nb - S[j])})
        for p in acts[j]["preds"]:
            i = p["id"]
            if i not in S:
                continue
            need = _earliest_from(p, S[i], F[i], acts[j]["d"])
            if S[j] < need - _EPS:
                viol.append({"activity": j, "predecessor": i, "type": p["type"], "lag": _num(p["lag"]),
                             "short_by": _num(need - S[j])})
    fin = max(F.values()) if F else 0
    late = deadline is not None and fin > _days(deadline, "deadline") + _EPS
    return {"ok": not viol and not missing and not late, "violations": viol, "missing": missing,
            "finish": _num(fin), "exceeds_deadline": late,
            "finishes": {k: _num(v) for k, v in F.items()}}


# =============================================================================================
# resources
# =============================================================================================

def resource_profile(activities: list[dict], starts: dict, resources: list[str] | None = None,
                     spans: list[dict] | None = None, horizon: int | None = None) -> dict:
    """Per-period usage of each resource for a schedule (activity id -> start period).

    Activity demands come from each activity's ``resources`` (per period while in progress)
    or ``resource_totals`` (spread evenly over its duration).  ``spans`` adds demands that run
    from one activity's start (or finish) to another's finish (or start), e.g. shoring stock
    from the shoring start to the strike finish:
    {"resource": "soffit_sf", "amount": 800, "from": "Z1.SHOR", "to": "Z1.STRK",
     "from_edge": "start", "to_edge": "finish"}   (edges default start / finish; or give
    "from_day"/"to_day" directly).  A span occupies periods [from, to).
    Returns {resource: [usage per period]}, the peak and the peak period of each resource."""
    order, acts = _normalize(activities)
    S = {k: _days(v, k) for k, v in starts.items()}
    F = {k: S[k] + acts[k]["d"] for k in S if k in acts}
    intervals = []  # (resource, a, b, amount)
    for k in order:
        if k not in S:
            continue
        for r, amt in acts[k]["res"].items():
            intervals.append((r, S[k], F[k], amt))
    for sp in spans or []:
        def edge(key, default):
            day_key = key + "_day"
            if sp.get(day_key) is not None:
                return _days(sp[day_key], day_key)
            aid = str(sp[key])
            e = sp.get(key + "_edge", default)
            return S[aid] if e == "start" else F[aid]
        intervals.append((sp["resource"], edge("from", "start"), edge("to", "finish"), float(sp["amount"])))
    names = resources or sorted({iv[0] for iv in intervals})
    end = horizon if horizon is not None else int(math.ceil(max([iv[2] for iv in intervals] + [0])))
    prof = {r: [0.0] * end for r in names}
    for r, a, b, amt in intervals:
        if r not in prof:
            continue
        for t in range(int(math.floor(a)), int(math.ceil(b))):
            if 0 <= t < end:
                prof[r][t] += amt
    peaks = {r: (max(v) if v else 0.0) for r, v in prof.items()}
    return {"profile": prof, "peak": peaks,
            "peak_period": {r: (v.index(max(v)) if v else None) for r, v in prof.items()},
            "sum_of_squares": {r: sum(x * x for x in v) for r, v in prof.items()}}


def check_resource_limits(activities: list[dict], starts: dict, capacities: dict,
                          spans: list[dict] | None = None) -> dict:
    """Compare a schedule's per-period resource usage (``resource_profile``) with capacities
    {resource: limit}.  Returns the periods where any limit is exceeded and by how much."""
    rp = resource_profile(activities, starts, list(capacities), spans)
    over = []
    for r, cap in capacities.items():
        for t, u in enumerate(rp["profile"][r]):
            if u > float(cap) + 1e-9:
                over.append({"resource": r, "period": t, "usage": u, "limit": float(cap), "excess": u - float(cap)})
    return {"ok": not over, "exceedances": over, "peak": rp["peak"]}


_RULES = ("LFT", "LST", "MSLK", "EST", "EFT", "SPT", "LPT", "MTS", "GRPW", "ORDER")


def resource_constrained_schedule(activities: list[dict], capacities: dict, priority: str = "LFT",
                                  start: int = 0, capacity_profile: dict | None = None,
                                  max_periods: int = 100000) -> dict:
    """Resource-constrained schedule by the SERIAL schedule generation scheme (Kolisch 1996).

    At each step the eligible activity (every predecessor already scheduled) with the best
    priority is placed at the earliest period >= its precedence-feasible start at which every
    renewable resource stays within capacity for its whole duration (per-period demand from
    ``resources`` / ``resource_totals``).  Priority rules (computed from the unconstrained CPM):
    LFT  min latest finish (default)       LST  min latest start      MSLK min total float
    EST  min earliest start                EFT  min earliest finish   SPT  shortest duration
    LPT  longest duration                  MTS  most total successors
    GRPW greatest rank positional weight (d + sum of immediate successors' d)
    ORDER the input order.  Ties: earliest start, then input order.
    Durations must be whole periods.  ``capacities``: {resource: limit per period};
    ``capacity_profile``: optional {resource: [limit for period 0, 1, ...]} (beyond the list the
    constant capacity applies).
    Returns starts / finishes, makespan, the CPM duration (lower bound without resources), the
    delay versus the CPM early start of each activity and the resource profile.
    """
    rule = priority.upper()
    if rule not in _RULES:
        raise ValueError(f"priority must be one of {_RULES}")
    order, acts = _normalize(activities)
    for k in order:
        if abs(acts[k]["d"] - round(acts[k]["d"])) > 1e-9:
            raise ValueError(f"{k}: resource scheduling needs whole-period durations")
    base = cpm(activities, start=start)
    A = base["activities"]
    succ = _successors(order, acts)
    caps = {r: float(c) for r, c in capacities.items()}
    cprof = {r: [float(x) for x in v] for r, v in (capacity_profile or {}).items()}

    def cap_at(r, t):
        if r in cprof and t < len(cprof[r]):
            return cprof[r][t]
        return caps.get(r, math.inf)

    for k in order:
        for r, amt in acts[k]["res"].items():
            if amt > caps.get(r, math.inf) + 1e-9 and r not in cprof:
                raise ValueError(f"{k} needs {amt} of {r} per period but capacity is {caps.get(r)}")
    # total successors (transitive)
    memo: dict[str, set] = {}

    def allsucc(i):
        if i not in memo:
            s = set()
            for x in succ[i]:
                s.add(x["id"])
                s |= allsucc(x["id"])
            memo[i] = s
        return memo[i]

    idx = {k: n for n, k in enumerate(order)}

    def key(k):
        a, d = A[k], acts[k]["d"]
        v = {"LFT": a["LF"], "LST": a["LS"], "MSLK": a["TF"], "EST": a["ES"], "EFT": a["EF"], "SPT": d,
             "LPT": -d, "MTS": -len(allsucc(k)), "GRPW": -(d + sum(acts[x["id"]]["d"] for x in succ[k])),
             "ORDER": idx[k]}[rule]
        return (v, a["ES"], idx[k])

    usage: dict[str, defaultdict] = {r: defaultdict(float) for r in set(caps) | set(cprof) |
                                     {r for k in order for r in acts[k]["res"]}}
    S, F = {}, {}
    remaining = set(order)
    while remaining:
        elig = [k for k in remaining if all(p["id"] in S for p in acts[k]["preds"])]
        k = min(elig, key=key)
        a = acts[k]
        d = int(round(a["d"]))
        t = start if a["not_before"] is None else max(start, a["not_before"])
        for p in a["preds"]:
            t = max(t, _earliest_from(p, S[p["id"]], F[p["id"]], a["d"]))
        t = int(math.ceil(t - 1e-9))
        while True:
            ok = True
            for r, amt in a["res"].items():
                if amt <= 0:
                    continue
                for tt in range(t, t + d):
                    if usage[r][tt] + amt > cap_at(r, tt) + 1e-9:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                break
            t += 1
            if t > start + max_periods:
                raise RuntimeError(f"could not place {k} within {max_periods} periods")
        S[k], F[k] = t, t + d
        for r, amt in a["res"].items():
            for tt in range(t, t + d):
                usage[r][tt] += amt
        remaining.discard(k)
    mk = max(F.values()) if F else start
    rp = resource_profile(activities, S)
    return {"starts": S, "finishes": F, "makespan": mk, "cpm_duration": base["finish"],
            "delay": {k: S[k] - A[k]["ES"] for k in order}, "priority_rule": rule,
            "profile": rp["profile"], "peak": rp["peak"],
            "schedule_order": sorted(order, key=lambda k: (S[k], idx[k]))}


def level_resources(activities: list[dict], resources: list[str] | None = None,
                    weights: dict | None = None, deadline: float | None = None,
                    max_iterations: int = 20) -> dict:
    """Resource levelling within float by the Burgess minimum-sum-of-squares heuristic.

    Starting from the early-start schedule, activities are taken in descending order of their
    current start; each is moved to the start within its current window (bounded by the
    scheduled positions of its predecessors and successors and by the project finish, which is
    the CPM finish or ``deadline``) that minimises the weighted sum over resources of
    sum_t usage_t^2; ties keep the earliest such start.  Passes repeat until no activity moves.
    The project duration is not extended.  Returns starts, profile, sum of squares and peak
    before and after."""
    order, acts = _normalize(activities)
    base = cpm(activities, deadline=deadline)
    T = base["deadline"] if base["deadline"] is not None else base["finish"]
    succ = _successors(order, acts)
    S = {k: base["activities"][k]["ES"] for k in order}
    res = resources or sorted({r for k in order for r in acts[k]["res"]})
    w = {r: float((weights or {}).get(r, 1.0)) for r in res}
    horizon = int(math.ceil(T))

    def ssq(Sx):
        rp = resource_profile(activities, Sx, res, horizon=horizon)
        return sum(w[r] * rp["sum_of_squares"][r] for r in res), rp

    before, rp0 = ssq(S)
    for _ in range(max_iterations):
        moved = False
        for k in sorted(order, key=lambda x: (-S[x], order.index(x))):
            d = acts[k]["d"]
            lo = 0 if acts[k]["not_before"] is None else acts[k]["not_before"]
            for p in acts[k]["preds"]:
                lo = max(lo, _earliest_from(p, S[p["id"]], S[p["id"]] + acts[p["id"]]["d"], d))
            hi = T - d
            for s in succ[k]:
                j, t, lag = s["id"], s["type"], s["lag"]
                Sj, Fj = S[j], S[j] + acts[j]["d"]
                hi = min(hi, {"FS": Sj - lag - d, "SS": Sj - lag, "FF": Fj - lag - d, "SF": Fj - lag}[t])
            best, bval = S[k], None
            for cand in range(int(math.ceil(lo - 1e-9)), int(math.floor(hi + 1e-9)) + 1):
                trial = dict(S)
                trial[k] = cand
                v, _ = ssq(trial)
                if bval is None or v < bval - 1e-9:
                    best, bval = cand, v
            if best != S[k]:
                cur, _ = ssq(S)
                if bval < cur - 1e-9:
                    S[k] = best
                    moved = True
        if not moved:
            break
    after, rp1 = ssq(S)
    return {"starts": S, "finishes": {k: S[k] + acts[k]["d"] for k in order}, "finish": _num(T),
            "sum_of_squares_before": before, "sum_of_squares_after": after,
            "peak_before": rp0["peak"], "peak_after": rp1["peak"], "profile": rp1["profile"],
            "moved": {k: S[k] - base["activities"][k]["ES"] for k in order if S[k] != base["activities"][k]["ES"]}}


# =============================================================================================
# durations from quantities
# =============================================================================================

def crew_duration(quantity, production_rate=None, crews: float = 1.0, efficiency: float = 1.0,
                  unit_hours=None, crew_size: float | None = None, hours_per_day=Q_(8, "hour"),
                  round_up: bool = True) -> dict:
    """Activity duration from a quantity and a productivity.

    Production-rate form:  D = Q / (P x crews x efficiency), P = output per crew per day
                           (e.g. Q = 809.8 ft**2, P = 400 ft**2/day).
    Unit-hour form:        D = Q x UH / (crew_size x crews x hours_per_day x efficiency),
                           UH = labour-hours per unit (e.g. 0.05 hour/ft**2).
    Quantities may carry any unit (counts are dimensionless) as long as Q / P is a time, or
    Q x UH a time.  Returns the exact duration in days, the rounded-up whole working days
    (``round_up``) and labour-hours where computable."""
    Q = quantity if isinstance(quantity, pint.Quantity) else Q_(float(quantity), "dimensionless")
    hpd = require(hours_per_day, "hour", "hours_per_day")
    eff = float(efficiency)
    if eff <= 0 or crews <= 0:
        raise ValueError("efficiency and crews must be > 0")
    if production_rate is not None:
        P = production_rate if isinstance(production_rate, pint.Quantity) else Q_(production_rate)
        D = (Q / (P * crews * eff))
        D = require(D.to_reduced_units(), "day", "quantity / production_rate").to("day")
        lab = None
        if crew_size is not None:
            lab = (D.magnitude * crews * crew_size * hpd).to("hour")
    elif unit_hours is not None:
        if crew_size is None:
            raise ValueError("unit-hour form needs crew_size")
        UH = unit_hours if isinstance(unit_hours, pint.Quantity) else Q_(unit_hours)
        lab = require((Q * UH).to_reduced_units(), "hour", "quantity x unit_hours").to("hour")
        D = (lab / (crew_size * crews * hpd * eff)).to("hour/hour").magnitude * Q_(1, "day")
    else:
        raise ValueError("give production_rate or unit_hours (+ crew_size)")
    exact = float(D.to("day").magnitude)
    return {"duration_exact": Q_(exact, "day"),
            "duration": Q_(math.ceil(exact - 1e-9) if round_up else exact, "day"),
            "labour_hours": lab}


# =============================================================================================
# calendars
# =============================================================================================

def _date(x) -> _dt.date:
    if isinstance(x, _dt.datetime):
        return x.date()
    if isinstance(x, _dt.date):
        return x
    s = str(x).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            return _dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"cannot read date {x!r} (use YYYY-MM-DD)")


_WD = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


@dataclasses.dataclass
class WorkCalendar:
    """Working-day calendar: period index <-> date.

    ``start``: the project start date (period 0 is the first working day on or after it).
    ``workdays``: weekdays worked, as ints (Mon=0 .. Sun=6) or names ("Mon".."Sun");
    default Mon-Fri.  ``holidays``: non-working dates (ISO strings or dates).
    ``extra_workdays``: dates worked although their weekday is not (make-up Saturdays).

    Period k starts on date_of(k); an activity with start S and duration d works periods
    S .. S+d-1, so its last working day is date_of(S+d-1) (``finish_date``)."""
    start: Any
    workdays: list = dataclasses.field(default_factory=lambda: [0, 1, 2, 3, 4])
    holidays: list = dataclasses.field(default_factory=list)
    extra_workdays: list = dataclasses.field(default_factory=list)

    def __post_init__(self):
        self.start = _date(self.start)
        self.workdays = sorted({(_WD[str(w).lower()[:3]] if isinstance(w, str) else int(w)) for w in self.workdays})
        if not self.workdays:
            raise ValueError("a calendar needs at least one working weekday")
        self.holidays = sorted({_date(h) for h in self.holidays})
        self.extra_workdays = sorted({_date(h) for h in self.extra_workdays})
        self._hol = set(self.holidays)
        self._extra = set(self.extra_workdays)

    def is_workday(self, d) -> bool:
        """True if the date is a working day."""
        d = _date(d)
        if d in self._extra:
            return True
        return d.weekday() in self.workdays and d not in self._hol

    def next_workday(self, d, include: bool = True) -> _dt.date:
        """First working day on (include=True) or after the date."""
        d = _date(d)
        if not include:
            d += _dt.timedelta(days=1)
        while not self.is_workday(d):
            d += _dt.timedelta(days=1)
        return d

    def add_workdays(self, d, n: int) -> _dt.date:
        """The working day n working days after (n<0: before) working day d; n = 0 returns the
        first working day on or after d."""
        d = self.next_workday(d)
        step = 1 if n >= 0 else -1
        k = abs(int(n))
        while k:
            d += _dt.timedelta(days=step)
            if self.is_workday(d):
                k -= 1
        return d

    def date_of(self, period: int) -> _dt.date:
        """Date of working period ``period`` (period 0 = first working day on/after start)."""
        return self.add_workdays(self.start, int(period))

    def period_of(self, d) -> int:
        """Working-period index of a date (a non-working date maps to the next working day)."""
        target = self.next_workday(d)
        first = self.next_workday(self.start)
        if target < first:
            return -self.workdays_between(target, first)
        return self.workdays_between(first, target)

    def workdays_between(self, a, b) -> int:
        """Working days in [a, b) (b excluded)."""
        a, b = _date(a), _date(b)
        sgn = 1
        if b < a:
            a, b, sgn = b, a, -1
        n, d = 0, a
        while d < b:
            if self.is_workday(d):
                n += 1
            d += _dt.timedelta(days=1)
        return sgn * n

    def finish_date(self, start_period: int, duration: int) -> _dt.date:
        """Last working day of an activity starting at period ``start_period`` (duration >= 1;
        a zero-duration milestone returns its start date)."""
        return self.date_of(int(start_period) + max(int(duration), 1) - 1)

    def dates(self, schedule: dict) -> dict:
        """Map a CPM / resource result (or {id: {"ES","EF"}} / {id: start}) to calendar dates:
        {id: {"start", "finish"}} with finish the last working day."""
        acts = schedule.get("activities", schedule) if isinstance(schedule, dict) else schedule
        out = {}
        for k, v in acts.items():
            if isinstance(v, dict):
                s, f = v.get("ES", v.get("start")), v.get("EF", v.get("finish"))
            else:
                s, f = v, v
            out[k] = {"start": self.date_of(s), "finish": self.date_of(max(f - 1, s))}
        return out


def workdays_between(start, end, workdays: list | None = None, holidays: list | None = None) -> int:
    """Working days in [start, end) for a Mon-Fri (or given) week with holidays."""
    cal = WorkCalendar(start, workdays if workdays is not None else [0, 1, 2, 3, 4], holidays or [])
    return cal.workdays_between(start, end)


def add_workdays(date, n: int, workdays: list | None = None, holidays: list | None = None) -> _dt.date:
    """Date n working days after ``date`` (Mon-Fri or given week, holidays skipped)."""
    cal = WorkCalendar(date, workdays if workdays is not None else [0, 1, 2, 3, 4], holidays or [])
    return cal.add_workdays(date, n)


def us_federal_holidays(year: int, observed: bool = True) -> list[_dt.date]:
    """US federal holidays (5 U.S.C. 6103) for a year; with ``observed`` a Saturday holiday is
    observed the Friday before and a Sunday holiday the Monday after."""
    def nth(month, weekday, n):
        d = _dt.date(year, month, 1)
        d += _dt.timedelta(days=(weekday - d.weekday()) % 7)
        return d + _dt.timedelta(weeks=n - 1)

    def last(month, weekday):
        d = _dt.date(year + (month == 12), month % 12 + 1, 1) - _dt.timedelta(days=1)
        return d - _dt.timedelta(days=(d.weekday() - weekday) % 7)

    fixed = [_dt.date(year, 1, 1), _dt.date(year, 6, 19), _dt.date(year, 7, 4), _dt.date(year, 11, 11),
             _dt.date(year, 12, 25)]
    floating = [nth(1, 0, 3), nth(2, 0, 3), last(5, 0), nth(9, 0, 1), nth(10, 0, 2), nth(11, 3, 4)]
    out = []
    for d in fixed:
        if observed and d.weekday() == 5:
            d -= _dt.timedelta(days=1)
        elif observed and d.weekday() == 6:
            d += _dt.timedelta(days=1)
        out.append(d)
    return sorted(out + floating)


# =============================================================================================
# 4D sequencing
# =============================================================================================

def element_status(schedule: dict, element_map: dict, period: float) -> dict:
    """4D status of building / temporary elements at a period.

    ``schedule``: a cpm() result, a resource result ({"starts","finishes"}) or
    {activity: {"start", "finish"}}.  ``element_map``: {element: activity} or
    {element: {"install": activity, "remove": activity (temporary works, optional)}}.
    At period t an element is "not_started" (t < install start), "in_progress"
    (start <= t < finish), "complete" (installed, not yet removed), "being_removed" or
    "removed".  Returns {element: status} and the elements grouped by status."""
    S, F = _start_finish(schedule)
    t = float(period)
    out = {}
    for el, m in element_map.items():
        inst, rem = (m, None) if isinstance(m, str) else (m.get("install"), m.get("remove"))
        if inst not in S:
            raise ValueError(f"{el}: activity {inst!r} not in schedule")
        if t < S[inst]:
            st = "not_started"
        elif t < F[inst]:
            st = "in_progress"
        else:
            st = "complete"
            if rem is not None:
                if t >= F[rem]:
                    st = "removed"
                elif t >= S[rem]:
                    st = "being_removed"
        out[el] = st
    groups = defaultdict(list)
    for el, st in out.items():
        groups[st].append(el)
    return {"status": out, "by_status": dict(groups)}


def _start_finish(schedule):
    if "activities" in schedule:
        a = schedule["activities"]
        return ({k: v["ES"] for k, v in a.items()}, {k: v["EF"] for k, v in a.items()})
    if "starts" in schedule:
        return dict(schedule["starts"]), dict(schedule["finishes"])
    return ({k: v["start"] for k, v in schedule.items()}, {k: v["finish"] for k, v in schedule.items()})


def in_progress(schedule: dict, period: float) -> list[str]:
    """Activities in progress at period t (start <= t < finish)."""
    S, F = _start_finish(schedule)
    return [k for k in S if S[k] <= period < F[k]]


def workspace_conflicts(schedule: dict, workspace: dict) -> list[dict]:
    """Pairs of activities that overlap in time and claim the same workspace.

    ``workspace``: {activity: zone or [zones]}.  Two activities overlap when
    S_a < F_b and S_b < F_a.  Returns each conflict with the shared zones and overlap window."""
    S, F = _start_finish(schedule)
    zones = {k: ({v} if isinstance(v, str) else set(v)) for k, v in workspace.items()}
    ks = [k for k in zones if k in S]
    out = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            sh = zones[a] & zones[b]
            if sh and S[a] < F[b] and S[b] < F[a]:
                out.append({"a": a, "b": b, "zones": sorted(sh),
                            "from": max(S[a], S[b]), "to": min(F[a], F[b])})
    return out


def group_spans(schedule: dict, groups: dict) -> dict:
    """First start and last finish of each group of activities (e.g. a zone-lift):
    ``groups`` = {group: [activity ids]} -> {group: {"start", "finish"}}."""
    S, F = _start_finish(schedule)
    return {g: {"start": min(S[a] for a in ids), "finish": max(F[a] for a in ids)} for g, ids in groups.items()}
