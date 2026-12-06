"""Power-system design helpers: per-unit conversions, transformer impedance / regulation /
sizing, motor-starting voltage dip, cumulative voltage drop on radial feeders, NEC Article 220
demand arithmetic and NEC Chapter 9 conduit fill.

Code tables are INPUTS (read them from the task's code of record): NEC 430.7(B) locked-rotor
kVA/hp by code letter, Article 220 demand-factor tiers, Chapter 9 Table 4 (conduit areas) and
Table 5 (conductor areas), standard transformer kVA ratings.

References:
- Per unit: IEEE 399 (Brown Book) ch. 4 / IEEE 141 (Red Book) ch. 4: Zbase = kV^2/MVA,
  Z_new = Z_old (kV_old/kV_new)^2 (MVA_new/MVA_old).
- Transformer regulation: IEEE C57.12.90 / IEEE 141 eq.: %VR = %R cos + %X sin +
  (%X cos - %R sin)^2 / 200.
- Motor starting dip, impedance method: IEEE 399 ch. 9, IEEE 141 ch. 3 (3.10), and the
  short-circuit-MVA approximation dV = S_LR/(S_LR + S_sc).
- Voltage drop: IEEE 141 ch. 3 approximate formula V = I (R cos + X sin) (NEC Ch. 9 Table 9 Note
  2 effective Z), with the exact phasor alternative.

Units: voltages, powers, currents, impedances, lengths carry units; %Z, X/R, pf, factors and
per-unit values are plain numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..units import Q_, mag, require, strict

SQ3 = math.sqrt(3)


# ---- per unit ---------------------------------------------------------------------------------

@strict(S_base="VA", V_base="V")
def base_values(S_base, V_base) -> dict:
    """Three-phase per-unit bases: Z_base = V_LL^2 / S_3ph, I_base = S/(sqrt3 V_LL)."""
    s, v = mag(S_base, "VA"), mag(V_base, "V")
    return {"Z_base": Q_(v * v / s, "ohm"), "I_base": Q_(s / (SQ3 * v), "A"),
            "S_base": Q_(s, "VA").to("MVA"), "V_base": Q_(v, "V").to("kV")}


@strict(S_old="VA", V_old="V", S_new="VA", V_new="V")
def change_base(z_pu, S_old, V_old, S_new, V_new):
    """Z_pu,new = Z_pu,old (V_old/V_new)^2 (S_new/S_old). Works for complex z_pu."""
    return z_pu * (mag(V_old, "V") / mag(V_new, "V")) ** 2 * (mag(S_new, "VA") / mag(S_old, "VA"))


@strict(S_base="VA", V_base="V")
def ohms_to_pu(Z_ohm, S_base, V_base):
    """Z [ohm, complex or float] -> per unit on the 3-phase bases."""
    return Z_ohm / (mag(V_base, "V") ** 2 / mag(S_base, "VA"))


@strict(S_base="VA", V_base="V")
def pu_to_ohms(z_pu, S_base, V_base):
    return z_pu * mag(V_base, "V") ** 2 / mag(S_base, "VA")


@strict(S_sc="VA", S_base="VA")
def source_pu(S_sc, S_base, xr=None) -> complex:
    """Utility source impedance in pu from short-circuit MVA: |z| = S_base / S_sc, split by X/R
    (xr=None -> purely reactive)."""
    z = mag(S_base, "VA") / mag(S_sc, "VA")
    if xr is None:
        return complex(0, z)
    r = z / math.sqrt(1 + xr * xr)
    return complex(r, r * xr)


# ---- transformers -----------------------------------------------------------------------------

@strict(S="VA", P_load_loss="W")
def transformer_r_x(z_pct, S=None, xr=None, P_load_loss=None) -> dict:
    """Split nameplate %Z into %R and %X, from X/R or from the full-load copper (load) loss
    (%R = 100 P_cu / S). Returns {"R_pct", "X_pct", "xr"}."""
    z = float(z_pct)
    if P_load_loss is not None:
        r = 100 * mag(P_load_loss, "W") / mag(S, "VA")
    elif xr is not None:
        r = z / math.sqrt(1 + xr * xr)
    else:
        raise ValueError("give xr or P_load_loss (with S)")
    x = math.sqrt(max(z * z - r * r, 0.0))
    return {"R_pct": r, "X_pct": x, "xr": x / r if r else math.inf}


def transformer_regulation(R_pct, X_pct, pf, load_fraction=1.0, lagging=True) -> float:
    """Percent voltage regulation at a load (fraction of rating) and power factor
    (IEEE C57 / IEEE 141): VR = a(R cos + X sin) + a^2 (X cos - R sin)^2 / 200, sin < 0 for
    leading pf."""
    c = float(pf)
    s = math.sqrt(1 - c * c) * (1 if lagging else -1)
    a = float(load_fraction)
    er, ex = a * float(R_pct), a * float(X_pct)
    return er * c + ex * s + (ex * c - er * s) ** 2 / 200


@strict(load="VA")
def select_transformer(load, standard_ratings: list, growth=1.0, max_loading=1.0) -> dict:
    """Smallest standard rating >= load * growth / max_loading. standard_ratings are the
    task's list of standard kVA sizes (quantities or "1500 kVA" strings)."""
    req = mag(load, "kVA") * float(growth) / float(max_loading)
    sizes = sorted(mag(require(s, "VA", "standard_ratings"), "kVA") for s in standard_ratings)
    for s in sizes:
        if s >= req - 1e-9:
            return {"rating": Q_(s, "kVA"), "required": Q_(req, "kVA"), "loading": mag(load, "kVA") / s}
    raise ValueError(f"required {req:.0f} kVA exceeds the largest standard rating")


@strict(S="VA", V_LL="V")
def transformer_impedance_ohms(S, V_LL, z_pct, xr) -> complex:
    """Transformer impedance in ohms referred to V_LL: (%Z/100) V^2/S split by X/R."""
    z = float(z_pct) / 100 * mag(V_LL, "V") ** 2 / mag(S, "VA")
    r = z / math.sqrt(1 + xr * xr)
    return complex(r, r * xr)


# ---- motor starting ---------------------------------------------------------------------------

@strict(P="hp")
def locked_rotor_kva(P, kva_per_hp) -> "Q_":
    """Locked-rotor kVA = hp x kVA/hp. kva_per_hp from NEC Table 430.7(B) for the code letter
    (the table is an INPUT; use the upper end of the letter's range for a conservative dip)."""
    return Q_(mag(P, "hp") * float(kva_per_hp), "kVA")


@strict(S_LR="VA", V="V")
def motor_starting_impedance(S_LR, V, pf_start=0.2) -> complex:
    """Locked-rotor impedance of the motor in ohms at V: |Z| = V^2 / S_LR at the starting power
    factor (typically 0.15-0.35)."""
    z = mag(V, "V") ** 2 / mag(S_LR, "VA")
    c = float(pf_start)
    return complex(z * c, z * math.sqrt(1 - c * c))


@strict(V_source="V", S_LR="VA")
def motor_starting_dip(V_source, S_LR, Z_system: complex, pf_start=0.2,
                       Z_feeder: complex = 0j, starter_tap=1.0) -> dict:
    """Motor-starting voltage by the impedance (voltage-divider) method, IEEE 399 ch. 9:
        V_bus   = V_source |Z_feeder + Z_m| / |Z_system + Z_feeder + Z_m|
        V_motor = V_source |Z_m| / |Z_system + Z_feeder + Z_m|
    Z_system: source + transformer impedance (ohms referred to V_source) up to the bus whose dip
    is wanted; Z_feeder: motor feeder impedance from that bus to the motor. Z_m from S_LR at
    rated voltage and pf_start. starter_tap: autotransformer tap (0.65, 0.8) - line kVA scales
    with tap^2 (motor impedance seen from the line scales 1/tap^2). Pre-start load current is
    neglected (conservative only when the load pf ~ starting pf; add it as a separate study).
    Returns {"V_bus", "V_motor", "dip_bus_pct", "dip_motor_pct", "I_start"}."""
    v = mag(V_source, "V")
    zm = motor_starting_impedance(S_LR, V_source, pf_start) / (starter_tap ** 2)
    ztot = Z_system + Z_feeder + zm
    i = v / SQ3 / abs(ztot)
    vb = v * abs(Z_feeder + zm) / abs(ztot)
    vm = v * abs(zm) / abs(ztot)
    return {"V_bus": Q_(vb, "V"), "V_motor": Q_(vm, "V"), "dip_bus_pct": 100 * (1 - vb / v),
            "dip_motor_pct": 100 * (1 - vm / v), "I_start": Q_(i, "A")}


@strict(S_LR="VA", S_sc="VA")
def motor_starting_dip_mva(S_LR, S_sc) -> float:
    """Short-circuit-MVA approximation (IEEE 141 3.10): dip % = 100 S_LR / (S_LR + S_sc),
    S_sc the bus short-circuit apparent power. Exact match to the impedance method when source and
    motor impedance angles are equal."""
    a, b = mag(S_LR, "VA"), mag(S_sc, "VA")
    return 100 * a / (a + b)


# ---- voltage drop along a radial feeder -------------------------------------------------------

@dataclass
class Segment:
    """One radial section from ``parent`` to ``node``. R and X per unit length (one conductor),
    length one-way, sets in parallel. Load at the node end: I (A) with pf, or S (VA) with pf.
    phases=3 (VD line-to-line = sqrt3 I Ze L) or 1 (2 I Ze L)."""
    node: str
    parent: str | None
    length: "Q_"
    R: "Q_"
    X: "Q_" = Q_(0.0, "ohm/ft")
    sets: int = 1
    I_load: "Q_" = None
    S_load: "Q_" = None
    pf: float = 0.9
    V_nominal: "Q_" = None


@strict(V_source="V")
def radial_voltage_drop(segments: list, V_source, phases=3, method="approx") -> dict:
    """Cumulative voltage drop at every node of a radial tree (feeder with branch points).

    Each segment's current is the sum of the loads downstream (load currents with their pf; an
    S_load is converted at V_source). method="approx": per-segment VD = k I (R cos + X sin) L
    with the segment's equivalent current/pf (IEEE 141 / NEC Ch. 9 Table 9 Note 2), k = sqrt3 for
    3-phase or 2 for 1-phase; method="phasor": complex sum of load currents and the projection of
    I Z onto the source voltage (exact for small angles). Drops add from the source to each node.
    Returns {"nodes": {node: {"vd_seg_V", "vd_seg_pct", "vd_cum_V", "vd_cum_pct", "I_A"}}}."""
    segs = []
    for s in segments:
        s = s if isinstance(s, Segment) else Segment(**s)
        s.length = require(s.length, "ft", "length")
        s.R = require(s.R, "ohm/ft", "R")
        s.X = require(s.X, "ohm/ft", "X")
        s.I_load = require(s.I_load, "A", "I_load")
        s.S_load = require(s.S_load, "VA", "S_load")
        segs.append(s)
    v = mag(V_source, "V")
    k = SQ3 if phases == 3 else 2.0
    by = {s.node: s for s in segs}
    children: dict = {}
    for s in segs:
        children.setdefault(s.parent, []).append(s.node)

    def load_phasor(s):
        if s.I_load is not None:
            i = mag(s.I_load, "A")
        elif s.S_load is not None:
            i = mag(s.S_load, "VA") / (SQ3 * v if phases == 3 else v)
        else:
            return 0j
        c = float(s.pf)
        return i * complex(c, -math.sqrt(max(1 - c * c, 0)))   # lagging

    memo = {}

    def downstream(n):
        if n in memo:
            return memo[n]
        tot = load_phasor(by[n]) + sum((downstream(c) for c in children.get(n, [])), 0j)
        memo[n] = tot
        return tot

    out = {}

    def walk(n, cum):
        s = by[n]
        I = downstream(n)
        L = mag(s.length, "ft")
        r = mag(s.R, "ohm/ft") * L / s.sets
        x = mag(s.X, "ohm/ft") * L / s.sets
        if method == "phasor":
            vd = k * (I * complex(r, x)).real
        else:
            imag = abs(I)
            c = I.real / imag if imag else 1.0
            sn = -I.imag / imag if imag else 0.0
            vd = k * imag * (r * c + x * sn)
        vnom = mag(s.V_nominal, "V") if s.V_nominal is not None else v
        tot = cum + vd
        out[n] = {"vd_seg_V": vd, "vd_seg_pct": 100 * vd / vnom, "vd_cum_V": tot,
                  "vd_cum_pct": 100 * tot / vnom, "I_A": abs(I)}
        for c in children.get(n, []):
            walk(c, tot)

    for root in children.get(None, []):
        walk(root, 0.0)
    return {"nodes": out}


@strict(I="A", V="V", R="ohm/ft", X="ohm/ft", vd_limit="V")
def max_length_for_vd(I, V, R, X, pf, vd_limit_pct=None, vd_limit=None, phases=3, sets=1) -> "Q_":
    """Longest one-way run keeping VD within a % (of V) or volt limit: L = VD / (k I Ze / sets)."""
    c = float(pf)
    ze = mag(R, "ohm/ft") * c + mag(X, "ohm/ft") * math.sqrt(1 - c * c)
    k = SQ3 if phases == 3 else 2.0
    lim = mag(vd_limit, "V") if vd_limit is not None else float(vd_limit_pct) / 100 * mag(V, "V")
    return Q_(lim / (k * mag(I, "A") * ze / sets), "ft")


# ---- NEC Article 220 arithmetic ---------------------------------------------------------------

@strict(load="VA")
def tiered_demand(load, tiers: list) -> dict:
    """Apply demand-factor tiers (NEC 220.42 / 220.84 style): tiers = [(portion, factor), ...]
    where portion is the size of each band ("3000 VA", "117000 VA", ...; None = remainder).
    E.g. 220.42 dwelling general lighting: [("3000 VA", 1.0), ("117000 VA", 0.35), (None, 0.25)]
    (read the edition's table). Returns {"demand", "bands": [...]}."""
    rem = mag(load, "VA")
    tot, bands = 0.0, []
    for portion, f in tiers:
        if rem <= 0:
            break
        size = rem if portion is None else min(rem, mag(require(portion, "VA", "portion"), "VA"))
        tot += size * float(f)
        bands.append({"VA": size, "factor": float(f), "demand_VA": size * float(f)})
        rem -= size
    if rem > 1e-9:
        raise ValueError("tiers do not cover the whole load; end with (None, factor)")
    return {"demand": Q_(tot, "VA").to("kVA"), "bands": bands}


def count_demand_factor(n: int, table: dict) -> float:
    """Demand factor by number of units (NEC 220.53/220.54/220.55/220.56 style tables passed in):
    table = {count_threshold: factor} meaning 'n >= threshold -> factor' (largest threshold not
    exceeding n wins), e.g. 220.56 kitchen: {1: 1.0, 3: 0.90, 4: 0.80, 5: 0.70, 6: 0.65}."""
    keys = sorted(int(k) for k in table)
    f = None
    for k in keys:
        if n >= k:
            f = float(table[k] if k in table else table[str(k)])
    if f is None:
        raise ValueError("n below the first table threshold")
    return f


@strict(continuous="VA", noncontinuous="VA", largest_motor="VA", heating="VA", cooling="VA")
def service_load(continuous=Q_(0, "VA"), noncontinuous=Q_(0, "VA"), largest_motor=Q_(0, "VA"),
                 heating=Q_(0, "VA"), cooling=Q_(0, "VA"), continuous_factor=1.25,
                 motor_factor=0.25) -> dict:
    """Common feeder/service roll-up: 125 % continuous + 100 % non-continuous (215.2/230.42),
    + 25 % of the largest motor (430.24 / 220.50), + the larger of non-coincident heating or cooling
    (220.60). Pass the already demand-factored values. Returns {"total", parts...}."""
    parts = {
        "continuous": mag(continuous, "VA") * continuous_factor,
        "noncontinuous": mag(noncontinuous, "VA"),
        "largest_motor_adder": mag(largest_motor, "VA") * motor_factor,
        "noncoincident": max(mag(heating, "VA"), mag(cooling, "VA")),
    }
    return {"total": Q_(sum(parts.values()), "VA").to("kVA"), **{k: Q_(v, "VA") for k, v in parts.items()}}


# ---- NEC Chapter 9 conduit fill ---------------------------------------------------------------

def _fill_limit(n: int, nipple: bool) -> float:
    if nipple:
        return 0.60  # Ch. 9 Note 4: nipples <= 24 in
    return 0.53 if n == 1 else 0.31 if n == 2 else 0.40   # Ch. 9 Table 1


@strict(conductor_area="in**2", conduit_area="in**2")
def max_same_size_conductors(conductor_area, conduit_area, nipple=False) -> dict:
    """Maximum number of identical conductors (Ch. 9 Table 5 area, Table 4 total area of the
    raceway, both INPUTS) - Ch. 9 Table 1 limits and Note 7 (when all conductors are the same size,
    a fractional result of 0.8 or larger may be rounded up). Returns {"n", "raw"}."""
    a, A = mag(conductor_area, "in**2"), mag(conduit_area, "in**2")
    if nipple:
        raw = 0.60 * A / a
        return {"n": math.floor(raw + 1e-12), "raw": raw}
    raw = 0.40 * A / a
    best = math.floor(raw + 1e-12)
    if raw - best >= 0.8 - 1e-12:
        best += 1          # Note 7 rounding
    if best < 3:
        best = 2 if 2 * a <= 0.31 * A + 1e-12 else (1 if a <= 0.53 * A + 1e-12 else 0)
    return {"n": best, "raw": raw}


@strict(conductor_areas="in**2")
def select_conduit(conductor_areas: list, table4: dict, nipple=False) -> dict:
    """Smallest raceway trade size whose Ch. 9 Table 4 total area (INPUT: {trade_size: area})
    keeps sum(conductor areas) within the Table 1 limit (53/31/40 %, 60 % for nipples).
    Returns {"trade_size", "fill_pct", "limit_pct"}."""
    total = sum(mag(a, "in**2") for a in conductor_areas)
    n = len(conductor_areas)
    lim = _fill_limit(n, nipple)
    items = sorted(((k, mag(require(v, "in**2", f"table4[{k}]"), "in**2")) for k, v in table4.items()),
                   key=lambda kv: kv[1])
    for size, area in items:
        if total <= lim * area + 1e-12:
            return {"trade_size": size, "fill_pct": 100 * total / area, "limit_pct": 100 * lim}
    raise ValueError("no raceway in table4 is large enough")
