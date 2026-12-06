"""Conductor ampacity adjustments and sizing rules.

Code tables (NEC 310.16, Ch. 9 Table 5, 250.122, 430.250) are NOT embedded: they are passed in,
read from the task's code-of-record so the edition is right. What is here is the arithmetic and
the rule logic around them.

References: NFPA 70 (2023) 310.14(B) Neher-McGrath, 310.15(B) ambient correction equation,
310.15(C)(1) adjustment for >3 current-carrying conductors, 110.14(C) terminations,
215.2/210.19 125 % continuous, 430.22 motors, Ch. 9 Table 1 fill limits.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, q


def ambient_correction(T_conductor_rating, T_ambient, T_table_ambient=30.0) -> float:
    """NEC 310.15(B) equation: sqrt((Tc - Ta) / (Tc - Ta_table)). Temps in degC."""
    tc, ta = float(T_conductor_rating), float(T_ambient)
    if ta >= tc:
        return 0.0
    return math.sqrt((tc - ta) / (tc - T_table_ambient))


# NEC 310.15(C)(1): number of current-carrying conductors -> percent of table value
_BUNDLE = [(3, 1.00), (6, 0.80), (9, 0.70), (20, 0.50), (30, 0.45), (40, 0.40)]


def bundling_factor(n_ccc: int) -> float:
    for nmax, f in _BUNDLE:
        if n_ccc <= nmax:
            return f
    return 0.35


def corrected_ampacity(table_ampacity, *, T_rating, T_ambient, n_ccc, T_table_ambient=30.0,
                       termination_ampacity=None) -> dict:
    """Apply ambient and bundling factors to the conductor-insulation-column ampacity; the
    result may not exceed the termination-temperature column (110.14(C))."""
    a = mag(table_ampacity, "A")
    fa = ambient_correction(T_rating, T_ambient, T_table_ambient)
    fb = bundling_factor(n_ccc)
    corr = a * fa * fb
    gov = "derated"
    if termination_ampacity is not None and mag(termination_ampacity, "A") < corr:
        corr, gov = mag(termination_ampacity, "A"), "termination"
    return {"ampacity": Q_(corr, "A"), "f_ambient": fa, "f_bundle": fb, "governs": gov}


def design_current(continuous=0, noncontinuous=0, largest_motor_fla=0, other_motor_fla=0) -> "Q_":
    """Minimum conductor ampacity: 125 % continuous + 100 % non-continuous (215.2(A)(1));
    motors: 125 % largest + 100 % others (430.24)."""
    a = lambda x: mag(x, "A") if hasattr(x, "units") else float(x)  # noqa: E731
    return Q_(1.25 * a(continuous) + a(noncontinuous) + 1.25 * a(largest_motor_fla)
              + a(other_motor_fla), "A")


def select_size(required, table: dict[str, float], sets=1, order=None) -> str:
    """Smallest size whose (per-set ampacity x sets) >= required. `table` maps size -> amps
    (already corrected). `order` is the size order smallest->largest (defaults to dict order)."""
    r = mag(required, "A")
    for s in (order or list(table)):
        if table[s] * sets >= r:
            return s
    raise ValueError(f"no size in table carries {r:.0f} A with {sets} set(s)")


def egc_upsized_area(egc_min_area, phase_min_area, phase_actual_area):
    """250.122(B): if phase conductors are upsized (e.g. for VD), increase the EGC area
    proportionally. Areas in circular mils / kcmil (same unit)."""
    return q(egc_min_area) * float((q(phase_actual_area) / q(phase_min_area)).to("").magnitude)


def conduit_fill(conductor_areas, conduit_internal_area) -> dict:
    """Ch. 9 Table 1: 53 % for one conductor, 31 % for two, 40 % for more than two."""
    n = len(conductor_areas)
    total = sum((q(a) for a in conductor_areas[1:]), q(conductor_areas[0]))
    limit = 0.53 if n == 1 else 0.31 if n == 2 else 0.40
    pct = float((total / q(conduit_internal_area)).to("").magnitude)
    return {"fill": pct, "limit": limit, "ok": pct <= limit, "n": n}


def neher_mcgrath(T_conductor, T_ambient, R_ac, R_ca, dT_dielectric=0.0) -> "Q_":
    """NEC 310.14(B)(2) / Neher-McGrath (1957):
    I = sqrt((Tc - (Ta + dTd)) / (R_dc (1 + Yc) R_ca)).
    R_ac = R_dc (1 + Yc) in ohm per unit length; R_ca = effective thermal resistance conductor ->
    ambient in K*m/W (same length unit)."""
    dT = mag(T_conductor, "degC") - mag(T_ambient, "degC") - float(dT_dielectric)
    if dT <= 0:
        return Q_(0.0, "A")
    return Q_(math.sqrt(dT / (mag(R_ac, "ohm/m") * mag(R_ca, "K*m/W"))), "A")


def earth_thermal_resistance(rho_soil, depth, D_outer) -> "Q_":
    """Single buried cable/duct, Kennelly: R = rho/(2 pi) * ln(u + sqrt(u^2-1)), u = 2L/D."""
    u = 2 * mag(depth, "m") / mag(D_outer, "m")
    return Q_(mag(rho_soil, "K*m/W") / (2 * math.pi) * math.log(u + math.sqrt(u * u - 1)), "K*m/W")
