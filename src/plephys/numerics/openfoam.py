"""OpenFOAM solver-log parsing (simpleFoam / pimpleFoam / buoyant*Foam / fireFoam / ... logs).

Extracts, per time step (``Time = ...``; for steady solvers this is the iteration count):
- linear-solver lines ``<solver>:  Solving for <field>, Initial residual = a, Final residual = b,
  No Iterations n`` -> per field: first initial residual of the step (the convergence measure),
  all initial / final residuals and iteration counts;
- ``Courant Number mean: a max: b`` (and ``Interface Courant Number``), ``deltaT = ...``;
- ``time step continuity errors : sum local = a, global = b, cumulative = c``;
- ``ExecutionTime = a s  ClockTime = b s``;
- function-object probe blocks ``Probes output at time = t`` / ``probe i : U = (x y z)  T = v``;
- header (Exec, Date, nProcs), ``Reached endTime``, ``SIMPLE solution converged``, FOAM FATAL
  errors, and SLURM-style ``Wall clock : 6h 41m 00s`` footers.
Gaps (excerpted logs) are fine: every series carries its own time stamps.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..units import Q_

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
RE_TIME = re.compile(rf"^Time = ({_NUM})s?\s*$")
RE_SOLVE = re.compile(rf"(\w+):\s+Solving for (\w+), Initial residual = ({_NUM}), "
                      rf"Final residual = ({_NUM}), No Iterations (\d+)")
RE_COURANT = re.compile(rf"^(Interface )?Courant Number mean: ({_NUM}) max: ({_NUM})")
RE_DT = re.compile(rf"^deltaT = ({_NUM})")
RE_CONT = re.compile(rf"time step continuity errors : sum local = ({_NUM}), global = ({_NUM}), "
                     rf"cumulative = ({_NUM})")
RE_EXEC = re.compile(rf"ExecutionTime = ({_NUM}) s\s+ClockTime = ({_NUM}) s")
RE_PROBE_T = re.compile(rf"Probes output at time = ({_NUM})")
RE_PROBE = re.compile(r"^\s*probe (\d+)\s*:\s*(.*)$")
RE_PROBE_FIELD = re.compile(rf"(\w+) = (\(({_NUM})\s+({_NUM})\s+({_NUM})\)|{_NUM})")
RE_HEADER = re.compile(r"^(Exec|Date|Time|Host|Case|nProcs|Build)\s*:\s*(.*)$")
RE_WALL = re.compile(r"Wall clock\s*:\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?")
RE_EVENT = re.compile(r"converged in \d+ iterations|reached endTime|FOAM FATAL|FOAM Warning|"
                      r"NOT_CONVERGED|loosening tolerance|Floating point exception \(core|"
                      r"maximum number of iterations exceeded", re.I)
RE_MINMAX = re.compile(rf"min/max\((\w+)\) = ({_NUM}), ({_NUM})")


def _read(src) -> str:
    s = str(src)
    if "\n" not in s and len(s) < 4096:
        p = Path(s).expanduser()
        if p.exists():
            return p.read_text(errors="replace")
    return s


def parse_openfoam_log(log):
    """Parse an OpenFOAM solver log (file path or the log text).

    Returns a dict:
      header, application, times (all ``Time =`` values), n_steps,
      fields: {field: {time, initial (first per step), final, iterations, solver,
               all_initial: [(time, value), ...]}},
      courant: {time, mean, max}, interface_courant, deltaT: {time, value},
      continuity: {time, sum_local, global, cumulative},
      execution_time / clock_time series (s), minmax: {field: {time, min, max}},
      probes: {index: {time, <field>: values (vectors as [x,y,z])}},
      events (convergence / endTime / fatal messages), wall_clock_footer,
      summary: final and minimum initial residual per field, max Courant, mean of Courant means,
               final time, total clock time.
    """
    text = _read(log)
    header, fields, events = {}, {}, []
    times = []
    cour = {"time": [], "mean": [], "max": []}
    icour = {"time": [], "mean": [], "max": []}
    dts = {"time": [], "value": []}
    cont = {"time": [], "sum_local": [], "global": [], "cumulative": []}
    exe = {"time": [], "execution": [], "clock": []}
    minmax, probes = {}, {}
    t = None
    seen = set()
    probe_t = None
    wall = None
    for raw in text.splitlines():
        line = raw.strip()
        m = RE_TIME.match(line)
        if m:
            t = float(m.group(1))
            times.append(t)
            seen = set()
            probe_t = None
            continue
        if t is None:
            hm = RE_HEADER.match(line)
            if hm and hm.group(1) not in header:
                header[hm.group(1)] = hm.group(2).strip()
        m = RE_SOLVE.search(line)
        if m:
            solver, fld, ri, rf, ni = m.groups()
            d = fields.setdefault(fld, {"time": [], "initial": [], "final": [], "iterations": [],
                                        "solver": solver, "all_initial": []})
            d["all_initial"].append((t, float(ri)))
            if fld not in seen:
                seen.add(fld)
                d["time"].append(t)
                d["initial"].append(float(ri))
                d["final"].append(float(rf))
                d["iterations"].append(int(ni))
            continue
        m = RE_COURANT.match(line)
        if m:
            tgt = icour if m.group(1) else cour
            tgt["time"].append(t)
            tgt["mean"].append(float(m.group(2)))
            tgt["max"].append(float(m.group(3)))
            continue
        m = RE_DT.match(line)
        if m:
            dts["time"].append(t)
            dts["value"].append(float(m.group(1)))
            continue
        m = RE_CONT.search(line)
        if m:
            cont["time"].append(t)
            for k, v in zip(("sum_local", "global", "cumulative"), m.groups()):
                cont[k].append(float(v))
            continue
        m = RE_EXEC.search(line)
        if m:
            exe["time"].append(t)
            exe["execution"].append(float(m.group(1)))
            exe["clock"].append(float(m.group(2)))
            continue
        m = RE_MINMAX.search(line)
        if m:
            d = minmax.setdefault(m.group(1), {"time": [], "min": [], "max": []})
            d["time"].append(t)
            d["min"].append(float(m.group(2)))
            d["max"].append(float(m.group(3)))
            continue
        m = RE_PROBE_T.search(line)
        if m:
            probe_t = float(m.group(1))
            continue
        m = RE_PROBE.match(raw)
        if m and probe_t is not None and "=" in m.group(2):
            d = probes.setdefault(int(m.group(1)), {"time": []})
            d["time"].append(probe_t)
            for fm in RE_PROBE_FIELD.finditer(m.group(2)):
                name = fm.group(1)
                val = [float(fm.group(3)), float(fm.group(4)), float(fm.group(5))] \
                    if fm.group(3) is not None else float(fm.group(2))
                d.setdefault(name, []).append(val)
            continue
        if RE_EVENT.search(line):
            events.append({"time": t, "text": line})
        m = RE_WALL.search(line)
        if m and any(m.groups()):
            h, mi, s = (int(x) if x else 0 for x in m.groups())
            wall = Q_(h * 3600 + mi * 60 + s, "s")

    summary = {"final_time": times[-1] if times else None, "n_steps": len(times)}
    summary["residuals"] = {
        f: {"final_initial": d["initial"][-1], "min_initial": min(d["initial"]),
            "first_initial": d["initial"][0]} for f, d in fields.items()}
    if cour["max"]:
        summary["courant_max"] = max(cour["max"])
        summary["courant_mean_avg"] = float(np.mean(cour["mean"]))
        summary["courant_mean_final"] = cour["mean"][-1]
    if dts["value"]:
        summary["deltaT_min"] = min(dts["value"])
        summary["deltaT_max"] = max(dts["value"])
        summary["deltaT_mean"] = float(np.mean(dts["value"]))
    if exe["clock"]:
        summary["clock_time"] = Q_(exe["clock"][-1], "s")
        summary["execution_time"] = Q_(exe["execution"][-1], "s")
    if cont["cumulative"]:
        summary["continuity_cumulative_final"] = cont["cumulative"][-1]
        summary["continuity_sum_local_max"] = max(cont["sum_local"])
    if wall is not None:
        summary["wall_clock_footer"] = wall
    return {"header": header, "application": header.get("Exec"), "times": times,
            "n_steps": len(times), "fields": fields, "courant": cour, "interface_courant": icour,
            "deltaT": dts, "continuity": cont, "execution": exe, "minmax": minmax,
            "probes": probes, "events": events, "summary": summary}


def openfoam_residual_report(log, fields=None, tolerance=None, window=None, pseudo_dt=None):
    """Parse a log and classify each field's residual history (numerics.signals.
    residual_history_analysis): converged / converging / stalled / limit-cycle / diverging,
    orders dropped, plateau start, oscillation period in iterations (and in seconds when the
    pseudo time step per iteration ``pseudo_dt`` is given). ``tolerance`` may be a float or a
    {field: tol} dict."""
    from ..units import mag
    from .signals import residual_history_analysis
    p = parse_openfoam_log(log)
    out = {}
    for f, d in p["fields"].items():
        if fields is not None and f not in fields:
            continue
        if len(d["initial"]) < 8:
            continue
        tol = tolerance.get(f) if isinstance(tolerance, dict) else tolerance
        r = residual_history_analysis(d["initial"], iterations=d["time"], tolerance=tol,
                                      window=window)
        if pseudo_dt is not None and r.get("oscillation_period_iterations"):
            T = r["oscillation_period_iterations"] * mag(pseudo_dt, "s")
            r["oscillation_period"] = Q_(T, "s")
            r["oscillation_frequency"] = Q_(1 / T, "Hz")
        out[f] = r
    return {"application": p["application"], "n_steps": p["n_steps"],
            "final_time": p["summary"]["final_time"], "fields": out, "events": p["events"],
            "summary": p["summary"]}
