"""Engine-generator sizing for motor loads, transient voltage dip and step-load sequencing.

References:
- NEC (NFPA 70) 430.7(B) Table 430.7(B): locked-rotor kVA/hp by code letter (default table below
  is the published code-letter ranges; pass the task's copy to override).
- Transient dip of a synchronous generator to a sudden kVA step, impedance-divider form used in
  the Caterpillar (LEBE/ "Generator Sizing") and Cummins (T-030 "Liquid-Cooled Generator Set
  Application Manual") guides and IEEE 446 (Orange Book) 3.11:
      dip = Xd S_step / (S_gen + Xd S_step)
  with Xd the subtransient (Xd'') or transient (Xd') reactance per unit on the generator kVA.
  Many project criteria add the load already carried in the denominator:
      dip = Xd S_step / (S_gen + Xd (S_step + k_run S_running))
  (``running_in_denominator`` / ``k_running``); the recovery time model t = a + b x dip is
  project data (e.g. a design-basis memorandum) and is an input.
- Generator size for a permitted dip (inverse of the above): S_gen >= Xd S_step (1 - dip)/dip.
- Reduced-voltage starting: locked-rotor kVA multipliers (autotransformer tap^2 plus magnetising,
  wye-delta 0.33, soft starter / VFD per the device) are inputs.

Units: powers (kW, kVA, hp), voltages, times carry units; reactances (pu), power factors, dip
fractions and multipliers are plain numbers.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, require, strict

# NEC Table 430.7(B) code letter -> (min, max) kVA/hp (V: 22.4 and up).  Cited default.
NEC_CODE_LETTER_KVA_PER_HP = {
    "A": (0.0, 3.15), "B": (3.15, 3.55), "C": (3.55, 4.0), "D": (4.0, 4.5), "E": (4.5, 5.0),
    "F": (5.0, 5.6), "G": (5.6, 6.3), "H": (6.3, 7.1), "J": (7.1, 8.0), "K": (8.0, 9.0),
    "L": (9.0, 10.0), "M": (10.0, 11.2), "N": (11.2, 12.5), "P": (12.5, 14.0), "R": (14.0, 16.0),
    "S": (16.0, 18.0), "T": (18.0, 20.0), "U": (20.0, 22.4), "V": (22.4, 22.4),
}


@strict(hp="hp", V="V", LRA="A")
def motor_starting_kva(hp=None, code_letter: str | None = None, *, LRA=None, V=None,
                       which: str = "max", multiplier: float = 1.0, table: dict | None = None,
                       phases: int = 3) -> dict:
    """Locked-rotor (starting) kVA of a motor.

    From the code letter: S_LR = hp x kVA/hp of NEC Table 430.7(B) (``which`` = 'max', 'min' or
    'mid' of the letter's range; generator guides use the upper bound for conservatism).
    From nameplate locked-rotor amperes: S_LR = sqrt(3) V LRA (3-phase) or V LRA (1-phase).
    ``multiplier``: reduced-voltage starter factor on the kVA drawn from the line (e.g. 0.42 for
    a 65 % autotransformer tap, 0.33 wye-delta); 1.0 across-the-line."""
    if LRA is not None:
        if V is None:
            raise ValueError("LRA needs V")
        s = (math.sqrt(3) if phases == 3 else 1.0) * mag(V, "V") * mag(LRA, "A") / 1000.0
        src = "LRA"
    else:
        if hp is None or code_letter is None:
            raise ValueError("give hp and code_letter, or LRA and V")
        tab = table or NEC_CODE_LETTER_KVA_PER_HP
        lo, hi = tab[code_letter.upper()]
        k = {"max": hi, "min": lo, "mid": 0.5 * (lo + hi)}[which]
        s = mag(hp, "hp") * k
        src = f"NEC 430.7(B) code {code_letter.upper()} ({which}) {k:g} kVA/hp"
    return {"S_LR": Q_(s * float(multiplier), "kVA"), "S_LR_full_voltage": Q_(s, "kVA"),
            "basis": src, "multiplier": multiplier}


@strict(S_step="kVA", S_gen="kVA", S_running="kVA")
def transient_dip(S_step, S_gen, Xd: float, S_running=Q_(0, "kVA"), k_running: float = 1.0,
                  running_in_denominator: bool = False) -> "Q_":
    """Transient voltage dip (%) for a load step on a generator (see module doc):

        dip = Xd S_step / (S_gen + Xd S_step)                              (classic)
        dip = Xd S_step / (S_gen + Xd (S_step + k_running S_running))      (running_in_denominator)

    Xd per unit on S_gen (subtransient Xd'' for the instantaneous dip, transient Xd' for the
    dip seen by the regulator).  Starting kVA at the starting pf; running kVA as scheduled."""
    x = float(Xd)
    s, g = mag(S_step, "kVA"), mag(S_gen, "kVA")
    run = mag(S_running, "kVA") * float(k_running) if running_in_denominator else 0.0
    return Q_(100.0 * x * s / (g + x * (s + run)), "percent")


@strict(S_step="kVA", S_running="kVA")
def generator_kva_for_dip(S_step, Xd: float, dip_max_pct: float, S_running=Q_(0, "kVA"),
                          running_in_denominator: bool = False) -> "Q_":
    """Smallest generator kVA keeping the step dip <= dip_max (inverse of ``transient_dip``):
    S_gen = Xd S_step (1 - d)/d  (classic), or Xd S_step/d - Xd (S_step + S_running)."""
    x, s, d = float(Xd), mag(S_step, "kVA"), float(dip_max_pct) / 100.0
    if running_in_denominator:
        g = x * s / d - x * (s + mag(S_running, "kVA"))
    else:
        g = x * s * (1 - d) / d
    return Q_(max(g, 0.0), "kVA")


def _load_kva(ld: dict) -> tuple[float, float, float]:
    run = mag(require(ld["running_kva"], "kVA", f"{ld.get('tag')}.running_kva"), "kVA")
    st = ld.get("starting_kva")
    start = run if st is None else mag(require(st, "kVA", f"{ld.get('tag')}.starting_kva"), "kVA")
    pf = float(ld.get("pf", 0.8))
    return run, start, pf


def step_load_check(steps: list, loads: list, S_gen, Xd: float, *, dip_limit_pct: float | None = None,
                    recovery: tuple | None = None, recovery_limit=None,
                    running_in_denominator: bool = True, k_running: float = 1.0,
                    P_gen=None, gen_pf: float | None = None, first_step_tags: list | None = None) -> dict:
    """Evaluate a step-load sequence on one generator.

    loads: [{"tag", "running_kva", "starting_kva" (None -> = running), "pf"?}, ...].
    steps: [[tag, ...], ...] in order.  For each step: summed starting kVA, running kVA carried
    before, dip (``transient_dip``), recovery t = a + b x dip(%) if ``recovery`` = (a_s, b_s)
    is given.  Checks: every load exactly once, no empty step, dip <= dip_limit, recovery <=
    recovery_limit, ``first_step_tags`` all in step 1, total running kW <= P_gen where running kW
    = sum running kVA x gen_pf (if gen_pf is given, as some design bases specify) else x each
    load's pf."""
    g = mag(require(S_gen, "kVA", "S_gen"), "kVA")
    by = {ld["tag"]: ld for ld in loads}
    seen = [t for st in steps for t in st]
    problems = []
    if sorted(seen) != sorted(by):
        missing = set(by) - set(seen)
        dup = {t for t in seen if seen.count(t) > 1}
        extra = set(seen) - set(by)
        problems.append(f"sequence must place every load exactly once (missing {sorted(missing)}, "
                        f"repeated {sorted(dup)}, unknown {sorted(extra)})")
    if any(len(st) == 0 for st in steps):
        problems.append("empty step")
    rec_lim = None if recovery_limit is None else mag(require(recovery_limit, "s", "recovery_limit"), "s")
    rows, running, running_kw = [], 0.0, 0.0
    for i, st in enumerate(steps, 1):
        s_start = sum(_load_kva(by[t])[1] for t in st if t in by)
        dip = mag(transient_dip(Q_(s_start, "kVA"), Q_(g, "kVA"), Xd, Q_(running, "kVA"),
                                k_running, running_in_denominator), "percent")
        row = {"step": i, "loads": list(st), "step_kva_start": Q_(s_start, "kVA"),
               "running_kva_before": Q_(running, "kVA"), "voltage_dip_pct": dip}
        if recovery is not None:
            row["recovery_s"] = Q_(float(recovery[0]) + float(recovery[1]) * dip, "s")
        if dip_limit_pct is not None and dip > float(dip_limit_pct) + 1e-9:
            problems.append(f"step {i} dip {dip:.2f} % > {dip_limit_pct} %")
        if rec_lim is not None and "recovery_s" in row and mag(row["recovery_s"], "s") > rec_lim + 1e-9:
            problems.append(f"step {i} recovery {mag(row['recovery_s'], 's'):.2f} s > {rec_lim} s")
        for t in st:
            if t in by:
                r, _, pf = _load_kva(by[t])
                running += r
                running_kw += r * (float(gen_pf) if gen_pf is not None else pf)
        rows.append(row)
    if first_step_tags:
        late = [t for t in first_step_tags if not steps or t not in steps[0]]
        if late:
            problems.append(f"loads required in step 1 placed later: {late}")
    if P_gen is not None and running_kw > mag(require(P_gen, "kW", "P_gen"), "kW") + 1e-9:
        problems.append(f"total running {running_kw:.1f} kW exceeds generator {mag(P_gen, 'kW'):g} kW")
    return {"steps": rows, "total_running_kva": Q_(running, "kVA"),
            "total_running_kw": Q_(running_kw, "kW"), "ok": not problems, "problems": problems}


def plan_step_loading(loads: list, S_gen, Xd: float, *, dip_limit_pct: float,
                      recovery: tuple | None = None, recovery_limit=None,
                      first_step_tags: list | None = None, running_in_denominator: bool = True,
                      k_running: float = 1.0, max_exact: int = 14) -> dict:
    """Fewest-steps load sequence meeting the dip / recovery limits.

    Exact dynamic programme over subsets of loads (the dip of a step depends only on the step's
    starting kVA and on WHICH loads are already running, so f(placed set) = min steps to finish
    is well defined): exact for up to ``max_exact`` loads; above that a greedy heuristic (largest
    starting kVA first, packing each step to the limit) is used and flagged.  ``first_step_tags``
    (e.g. emergency-system loads that must be restored in the first step) are forced into step 1.
    Recovery t = a + b x dip with ``recovery`` = (a, b); recovery_limit converts to a dip limit.
    Returns the sequence and its ``step_load_check`` evaluation."""
    g = mag(require(S_gen, "kVA", "S_gen"), "kVA")
    tags = [ld["tag"] for ld in loads]
    data = {ld["tag"]: _load_kva(ld) for ld in loads}
    lim = float(dip_limit_pct)
    if recovery is not None and recovery_limit is not None:
        rl = mag(require(recovery_limit, "s", "recovery_limit"), "s")
        lim = min(lim, (rl - float(recovery[0])) / float(recovery[1]))
    x = float(Xd)

    def dip(start, run):
        r = run * k_running if running_in_denominator else 0.0
        return 100 * x * start / (g + x * (start + r))

    first = set(first_step_tags or [])
    n = len(tags)
    idx = {t: i for i, t in enumerate(tags)}
    run_of = [data[t][0] for t in tags]
    st_of = [data[t][1] for t in tags]
    first_mask = sum(1 << idx[t] for t in first)
    full = (1 << n) - 1
    exact = n <= max_exact


    if exact:
        memo: dict[int, tuple] = {}
        run_sum = [0.0] * (full + 1)
        st_sum = [0.0] * (full + 1)
        for m in range(1, full + 1):
            low = (m & -m).bit_length() - 1
            run_sum[m] = run_sum[m & (m - 1)] + run_of[low]
            st_sum[m] = st_sum[m & (m - 1)] + st_of[low]

        def solve(placed: int):
            if placed == full:
                return (0, [])
            if placed in memo:
                return memo[placed]
            run = run_sum[placed]
            rem = full & ~placed
            best = (math.inf, None)
            sub = rem
            while sub:
                if (placed or (sub & first_mask) == first_mask) and dip(st_sum[sub], run) <= lim + 1e-9:
                    k, rest = solve(placed | sub)
                    if k + 1 < best[0]:
                        best = (k + 1, [sub] + rest)
                sub = (sub - 1) & rem
            memo[placed] = best
            return best

        k, masks = solve(0)
        if masks is None or k == math.inf:
            return {"feasible": False, "exact": True, "steps": None,
                    "reason": "some load (or the step-1 group) alone exceeds the dip limit"}
        steps = [[tags[i] for i in range(n) if m >> i & 1] for m in masks]
    else:
        remaining = sorted(tags, key=lambda t: -data[t][1])
        steps, run = [], 0.0
        cur = [t for t in remaining if t in first]
        remaining = [t for t in remaining if t not in first]
        while remaining or cur:
            s = sum(data[t][1] for t in cur)
            for t in list(remaining):
                if dip(s + data[t][1], run) <= lim + 1e-9:
                    cur.append(t)
                    s += data[t][1]
                    remaining.remove(t)
            if not cur:
                return {"feasible": False, "exact": False, "steps": None,
                        "reason": f"load {remaining[0]} alone exceeds the dip limit"}
            steps.append(cur)
            run += sum(data[t][0] for t in cur)
            cur = []
    chk = step_load_check(steps, loads, Q_(g, "kVA"), Xd, dip_limit_pct=dip_limit_pct,
                          recovery=recovery, recovery_limit=recovery_limit,
                          running_in_denominator=running_in_denominator, k_running=k_running,
                          first_step_tags=first_step_tags)
    return {"feasible": chk["ok"], "exact": exact, "n_steps": len(steps), "steps": steps,
            "evaluation": chk, "effective_dip_limit_pct": lim}


@strict(S_gen_kva="kVA", P_gen="kW")
def generator_sizing(loads: list, Xd: float, dip_max_pct: float, *, max_loading: float = 1.0,
                     standard_kw: list | None = None, gen_pf: float = 0.8,
                     S_gen_kva=None, P_gen=None) -> dict:
    """Size a generator for running load and the largest motor-start step (single-step
    simplification of the Caterpillar / Cummins sizing procedures):

    running kW = sum(running kVA x pf); running kVA = |sum of complex running kVA|;
    required kW >= running kW / max_loading; required kVA from running kVA, and
    S_gen >= Xd S_LR,max (1 - d)/d for the largest single starting kVA (classic dip formula, the
    started motor added last with the rest running is ignored, which is the guide simplification).
    loads: [{"tag", "running_kva", "starting_kva", "pf"}].  ``standard_kw`` picks the next
    rating (kVA = kW / gen_pf)."""
    run_kw = run_kvar = 0.0
    smax, tag_max = 0.0, None
    for ld in loads:
        r, s, pf = _load_kva(ld)
        run_kw += r * pf
        run_kvar += r * math.sqrt(max(0.0, 1 - pf * pf))
        if s > smax:
            smax, tag_max = s, ld.get("tag")
    run_kva = math.hypot(run_kw, run_kvar)
    kw_req = run_kw / float(max_loading)
    kva_dip = mag(generator_kva_for_dip(Q_(smax, "kVA"), Xd, dip_max_pct), "kVA")
    kva_req = max(run_kva / float(max_loading), kva_dip, kw_req / gen_pf)
    out = {"running_kw": Q_(run_kw, "kW"), "running_kva": Q_(run_kva, "kVA"),
           "running_pf": run_kw / run_kva if run_kva else None,
           "largest_start": {"tag": tag_max, "S_LR": Q_(smax, "kVA")},
           "kva_for_dip": Q_(kva_dip, "kVA"), "required_kw": Q_(max(kw_req, kva_req * gen_pf), "kW"),
           "required_kva": Q_(kva_req, "kVA"),
           "governs": "motor starting dip" if kva_dip >= max(run_kva, kw_req / gen_pf) else "running load"}
    if standard_kw:
        need = mag(out["required_kw"], "kW")
        pick = next((float(mag(require(k, "kW", "standard_kw"), "kW")) for k in
                     sorted(standard_kw, key=lambda k: mag(require(k, "kW", "standard_kw"), "kW"))
                     if mag(require(k, "kW", "standard_kw"), "kW") >= need - 1e-9), None)
        out["selected_kw"] = None if pick is None else Q_(pick, "kW")
    if S_gen_kva is not None:
        out["dip_on_given_set"] = transient_dip(Q_(smax, "kVA"), S_gen_kva, Xd)
    if P_gen is not None:
        out["running_ok_on_given_set"] = run_kw <= mag(P_gen, "kW") * float(max_loading) + 1e-9
    return out


