"""Protective-device time-current characteristics (TCC) and coordination checks.

Inverse-time overcurrent relays:
- IEEE C37.112-2018 (and -1996) standard inverse-time characteristic:
      t = TD * (A / (M^p - 1) + B)            pickup for M > 1
      t_reset = TD * tr / (1 - M^2)           for M < 1   (electromechanical-disk emulation)
  with M = I / I_pickup. Table 1 constants: Moderately inverse A=0.0515, B=0.1140, p=0.02,
  tr=4.85; Very inverse A=19.61, B=0.491, p=2, tr=21.6; Extremely inverse A=28.2, B=0.1217, p=2,
  tr=29.1.
- IEC 60255-151:2009 (formerly IEC 60255-3) characteristic:
      t = TMS * (k / (M^alpha - 1) + c)
  Standard inverse k=0.14, alpha=0.02; Very inverse 13.5, 1; Extremely inverse 80, 2;
  Long-time inverse 120, 1 (c = 0 for all four).
- SEL curves (``SEL_CURVES``): US U1-U5 and IEC C1-C5 operate/reset equations as printed in
  SEL instruction manuals (SEL-487E IM 20090626 Tables 4.3/4.4; SEL-751A IM 20090501 Tables
  4.13/4.14; SEL RTAC PowerSystemProtection library Tables 1/2). U4 differs by product: SEL-487E
  (and the IEEE C37.112 EI curve / 5) uses 0.02434 + 5.64/(M^2 - 1); SEL-751A and the RTAC
  library use 0.0352 + 5.67/(M^2 - 1) (key "U4_751A"); the SEL-351S manual notes its U4 differs
  from the SEL-351 family - confirm against the specific relay's manual. SEL C4 resets with
  tr/(1 - M) (not 1 - M^2). For C1-C5 the SEL TD is the IEC TMS. Any other curve: pass
  A, B, p yourself to ``relay_time``.

Fuses and breakers: published TCCs are curves, not equations. ``curve_time`` interpolates
digitized (current, time) points read from the manufacturer curve in log-log space (straight
lines on the TCC paper), which is how a curve read off a TCC sheet should be interpolated.

Coordination: ``coordination_margin`` checks the coordination time interval (CTI) between a
downstream and an upstream device at every current in a range (IEEE 242 (Buff Book) practice:
typically 0.2-0.4 s relay-relay; the CTI is an INPUT read from the owner's standard).

Units: currents and times carry units; TD/TMS, constants and multiples are plain numbers.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, strict

#: IEEE C37.112-2018 Table 1 (A, B, p, tr)
IEEE_CURVES = {
    "MI": (0.0515, 0.1140, 0.02, 4.85),   # moderately inverse
    "VI": (19.61, 0.491, 2.0, 21.6),      # very inverse
    "EI": (28.2, 0.1217, 2.0, 29.1),      # extremely inverse
}
#: IEC 60255-151 (k, alpha, c)
IEC_CURVES = {
    "SI": (0.14, 0.02, 0.0),    # standard (normal) inverse
    "VI": (13.5, 1.0, 0.0),     # very inverse
    "EI": (80.0, 2.0, 0.0),     # extremely inverse
    "LTI": (120.0, 1.0, 0.0),   # long-time inverse
}
#: SEL curves (A, B, p, tr): t = TD (B + A/(M^p - 1)), t_reset = TD tr/(1 - M^2) (C4: 1 - M).
#: Sources: SEL-487E Instruction Manual (date code 20090626) Table 4.3 "US Operate and Reset Curve
#: Equations" and Table 4.4 (IEC); SEL-751A Instruction Manual (20090501) Tables 4.13/4.14.
#: U1-U3, U5, C1-C5 are identical in both; U4 is product-dependent (see module docstring).
SEL_CURVES = {
    "U1": (0.0104, 0.0226, 0.02, 1.08),     # moderately inverse
    "U2": (5.95, 0.180, 2.0, 5.95),         # inverse
    "U3": (3.88, 0.0963, 2.0, 3.88),        # very inverse
    "U4": (5.64, 0.02434, 2.0, 5.64),       # extremely inverse (SEL-487E)
    "U4_751A": (5.67, 0.0352, 2.0, 5.67),   # extremely inverse (SEL-751A, RTAC library)
    "U5": (0.00342, 0.00262, 0.02, 0.323),  # short-time inverse
    "C1": (0.14, 0.0, 0.02, 13.5),          # standard inverse
    "C2": (13.5, 0.0, 1.0, 47.3),           # very inverse
    "C3": (80.0, 0.0, 2.0, 80.0),           # extremely inverse
    "C4": (120.0, 0.0, 1.0, 120.0),         # long-time inverse (reset tr/(1 - M))
    "C5": (0.05, 0.0, 0.04, 4.85),          # short-time inverse
}
#: reset-denominator exponent q in t_reset = TD tr/(1 - M^q) where it is not 2
_RESET_EXP = {("SEL", "C4"): 1}


def _curve(family: str, curve: str):
    fam = family.upper()
    c = curve.upper()
    tbl = {"IEEE": IEEE_CURVES, "C37.112": IEEE_CURVES, "IEC": IEC_CURVES, "SEL": SEL_CURVES}.get(fam)
    if tbl is None:
        raise ValueError(f"family {family!r}: use 'IEEE', 'IEC' or 'SEL', or pass A, B, p")
    if c not in tbl:
        raise ValueError(f"{fam} curve {curve!r}: choose from {sorted(tbl)}")
    if tbl is IEC_CURVES:
        k, a, cc = tbl[c]
        return k, cc, a, None
    return tbl[c]


@strict(I="A", I_pickup="A", t_definite_min="s", t_instantaneous="s", I_instantaneous="A")
def relay_time(I, I_pickup, TD, family="IEEE", curve="VI", A=None, B=None, p=None,
               t_definite_min=None, I_instantaneous=None, t_instantaneous=Q_(0.0, "s")) -> dict:
    """Operating time of an inverse-time overcurrent relay (51) with optional instantaneous (50).

    t = TD (A/(M^p - 1) + B), M = I/I_pickup (IEEE C37.112 Eq. 1; IEC 60255-151 is the same form
    with A=k, p=alpha, B=c and TD=TMS). Pass family="IEEE"|"IEC"|"SEL" and curve name, or A, B, p
    directly. Note the TD scale differs between families (IEEE/SEL TD ~0.5-15; IEC TMS ~0.05-1).
    t_definite_min: minimum response time floor (some relays). If I >= I_instantaneous, the
    instantaneous element time (t_instantaneous, default 0 s - add the breaker time yourself)
    governs when faster.
    Returns {"t", "M", "trips", "element"}; t is None when M <= 1 (no trip)."""
    if A is None or B is None or p is None:
        a, b, pp, _ = _curve(family, curve)
        A = a if A is None else A
        B = b if B is None else B
        p = pp if p is None else p
    i, ip = mag(I, "A"), mag(I_pickup, "A")
    M = i / ip
    t, elem = None, None
    if M > 1:
        t = float(TD) * (A / (M ** p - 1) + B)
        if t_definite_min is not None:
            t = max(t, mag(t_definite_min, "s"))
        elem = "51"
    if I_instantaneous is not None and i >= mag(I_instantaneous, "A"):
        ti = mag(t_instantaneous, "s")
        if t is None or ti < t:
            t, elem = ti, "50"
    return {"t": None if t is None else Q_(t, "s"), "M": M, "trips": t is not None,
            "element": elem}


@strict(I="A", I_pickup="A")
def relay_reset_time(I, I_pickup, TD, family="IEEE", curve="VI", tr=None) -> "Q_":
    """Electromechanical reset emulation, IEEE C37.112 Eq. 2: t_r = TD tr / (1 - M^2), M < 1
    (SEL C4: TD tr / (1 - M), SEL-487E/751A manuals)."""
    if tr is None:
        tr = _curve(family, curve)[3]
        if tr is None:
            raise ValueError("no reset constant for this family; pass tr")
    M = mag(I, "A") / mag(I_pickup, "A")
    if M >= 1:
        raise ValueError("reset time is defined for M < 1")
    q = _RESET_EXP.get((family.upper(), curve.upper()), 2)
    return Q_(float(TD) * tr / (1 - M ** q), "s")


@strict(t="s", I_pickup="A")
def relay_current_for_time(t, I_pickup, TD, family="IEEE", curve="VI", A=None, B=None,
                           p=None) -> "Q_":
    """Inverse of relay_time: current at which the inverse element operates in time t:
    M = (A/(t/TD - B) + 1)^(1/p). Raises if t <= TD*B (asymptote)."""
    if A is None or B is None or p is None:
        a, b, pp, _ = _curve(family, curve)
        A, B, p = (a if A is None else A), (b if B is None else B), (pp if p is None else p)
    x = mag(t, "s") / float(TD) - B
    if x <= 0:
        raise ValueError("time is at or below the curve's definite-time asymptote TD*B")
    M = (A / x + 1) ** (1 / p)
    return Q_(M * mag(I_pickup, "A"), "A")


@strict(t_target="s", I="A", I_pickup="A")
def relay_td_for_time(t_target, I, I_pickup, family="IEEE", curve="VI", A=None, B=None,
                      p=None) -> float:
    """Time dial / TMS giving operating time t_target at current I (linear in TD)."""
    r = relay_time(I, I_pickup, 1.0, family, curve, A, B, p)
    if not r["trips"]:
        raise ValueError("current is below pickup")
    return mag(t_target, "s") / r["t"].to("s").magnitude


@strict(I="A")
def curve_time(I, points, I_scale=None, clip=True) -> "Q_ | None":
    """Time from a digitized fuse/breaker TCC by log-log interpolation.

    points: [(current, time), ...] read from the manufacturer curve (quantities or "1000 A",
    "0.1 s" strings; bare numbers are read as A and s ONLY when given as a dict
    {"I_A": [...], "t_s": [...]}). Interpolation is linear in (log I, log t), i.e. straight
    between points on log-log TCC paper. I_scale: multiply the curve's currents (e.g. a breaker
    curve in multiples of rating: pass points in multiples and I_scale = rating).
    Below the first point returns None (no operation) when clip; above the last point returns the
    last time (clearing floor) when clip, else extrapolates."""
    xs, ys = _points(points)
    if I_scale is not None:
        xs = [x * mag(I_scale, "A") for x in xs]
    i = mag(I, "A")
    if i < xs[0]:
        return None if clip else Q_(_loglog(xs[0], ys[0], xs[1], ys[1], i), "s")
    if i >= xs[-1]:
        return Q_(ys[-1], "s") if clip else Q_(_loglog(xs[-2], ys[-2], xs[-1], ys[-1], i), "s")
    for k in range(len(xs) - 1):
        if xs[k] <= i <= xs[k + 1]:
            return Q_(_loglog(xs[k], ys[k], xs[k + 1], ys[k + 1], i), "s")
    return None


@strict(t="s")
def curve_current(t, points, I_scale=None) -> "Q_":
    """Inverse of curve_time: current at which a digitized TCC reaches time t (log-log)."""
    xs, ys = _points(points)
    if I_scale is not None:
        xs = [x * mag(I_scale, "A") for x in xs]
    tt = mag(t, "s")
    for k in range(len(xs) - 1):
        lo, hi = sorted((ys[k], ys[k + 1]))
        if lo <= tt <= hi and ys[k] != ys[k + 1]:
            f = (math.log(tt) - math.log(ys[k])) / (math.log(ys[k + 1]) - math.log(ys[k]))
            return Q_(math.exp(math.log(xs[k]) + f * (math.log(xs[k + 1]) - math.log(xs[k]))), "A")
    raise ValueError("time outside the digitized curve")


def _loglog(x0, y0, x1, y1, x):
    f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return math.exp(math.log(y0) + f * (math.log(y1) - math.log(y0)))


def _points(points):
    if isinstance(points, dict):
        xs, ys = [float(v) for v in points["I_A"]], [float(v) for v in points["t_s"]]
    else:
        xs, ys = [], []
        for n, (a, b) in enumerate(points):
            from ..units import require
            xs.append(mag(require(a, "A", f"points[{n}].I"), "A"))
            ys.append(mag(require(b, "s", f"points[{n}].t"), "s"))
    pts = sorted(zip(xs, ys))
    if len(pts) < 2:
        raise ValueError("need at least two TCC points")
    return [p[0] for p in pts], [p[1] for p in pts]


def _device_time(dev: dict, i_amps: float):
    """dev: {"type": "relay", "I_pickup", "TD", "family", "curve", ...} or
    {"type": "curve", "points": [...], "I_scale": ...} or {"type": "definite", "t", "I_pickup"}."""
    kind = dev.get("type", "relay")
    I = Q_(i_amps, "A")
    if kind == "relay":
        kw = {k: dev[k] for k in ("family", "curve", "A", "B", "p", "t_definite_min",
                                    "I_instantaneous", "t_instantaneous") if k in dev}
        r = relay_time(I, dev["I_pickup"], dev["TD"], **kw)
        return None if r["t"] is None else r["t"].to("s").magnitude
    if kind == "curve":
        t = curve_time(I, dev["points"], dev.get("I_scale"))
        return None if t is None else t.to("s").magnitude
    if kind == "definite":
        return mag(dev["t"], "s") if i_amps >= mag(dev["I_pickup"], "A") else None
    raise ValueError(f"device type {kind!r}")


@strict(I_min="A", I_max="A", CTI="s")
def coordination_margin(downstream: dict, upstream: dict, I_min, I_max, CTI=Q_(0.3, "s"),
                        n=60, ratio_downstream=1.0, ratio_upstream=1.0) -> dict:
    """Check the coordination time interval between two devices over a current range.

    downstream/upstream are device dicts (see below) evaluated at the SAME fault current referred
    to one voltage; for a device on the other side of a transformer pass ratio_* = the factor that
    converts the study current to that device's current (e.g. V_secondary/V_primary for a
    primary device; for a delta-wye phase-to-ground fault use the 0.577 shift yourself).
    Device dict forms:
      {"type": "relay", "I_pickup": "600 A", "TD": 2, "family": "IEEE", "curve": "VI",
       "I_instantaneous": ..., "t_instantaneous": ...}
      {"type": "curve", "points": [["100 A","100 s"], ...], "I_scale": None}
      {"type": "definite", "I_pickup": "...", "t": "0.3 s"}
    Evaluated at n log-spaced currents between I_min and I_max (typically the downstream device's
    pickup and the maximum through-fault). Margin = t_up - t_down where both operate.
    Returns {"ok", "min_margin", "I_at_min_margin", "rows": [...], "CTI"}."""
    lo, hi = mag(I_min, "A"), mag(I_max, "A")
    rows = []
    worst, worst_i = math.inf, None
    for k in range(n):
        i = lo * (hi / lo) ** (k / max(n - 1, 1))
        td = _device_time(downstream, i * ratio_downstream)
        tu = _device_time(upstream, i * ratio_upstream)
        m = None
        if td is not None and tu is not None:
            m = tu - td
            if m < worst:
                worst, worst_i = m, i
        elif td is not None and tu is None:
            m = math.inf
        rows.append({"I_A": i, "t_down_s": td, "t_up_s": tu, "margin_s": m})
    cti = mag(CTI, "s")
    ok = worst >= cti - 1e-9 and all(r["t_down_s"] is not None for r in rows
                                     if r["t_up_s"] is not None)
    return {"ok": ok, "min_margin": Q_(worst, "s") if worst_i is not None else None,
            "I_at_min_margin": Q_(worst_i, "A") if worst_i is not None else None,
            "CTI": Q_(cti, "s"), "rows": rows}


@strict(I_fault="A", t_clear="s")
def i2t(I_fault, t_clear) -> "Q_":
    """Let-through I^2 t = I^2 t (A^2 s), for comparison with a conductor/equipment withstand."""
    return (Q_(mag(I_fault, "A") ** 2 * mag(t_clear, "s"), "A**2*s"))


@strict(area="kcmil", t="s")
def conductor_short_circuit_withstand(area, t, material="cu", T1=Q_(75, "degC"),
                                      T2=Q_(250, "degC")) -> "Q_":
    """Conductor short-circuit withstand current, ICEA P-32-382 / IEEE 242:
    (I/A)^2 t = K log10((T2 + T0)/(T1 + T0)),  A in circular mils;
    copper K = 0.0297, T0 = 234; aluminum K = 0.0125, T0 = 228.
    T1 operating temperature, T2 maximum short-circuit temperature (250 degC thermoset,
    150 degC thermoplastic). Returns the symmetrical rms current for duration t."""
    from ..units import require
    T1 = require(T1, "degC", "T1")
    T2 = require(T2, "degC", "T2")
    K, T0 = (0.0297, 234.0) if material.lower().startswith("c") else (0.0125, 228.0)
    a_cmil = mag(area, "circular_mil")
    t1, t2 = mag(T1, "degC"), mag(T2, "degC")
    I = a_cmil * math.sqrt(K * math.log10((t2 + T0) / (t1 + T0)) / mag(t, "s"))
    return Q_(I, "A").to("kA")
