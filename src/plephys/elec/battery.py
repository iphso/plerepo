"""Stationary battery sizing: IEEE 485 (vented lead-acid), IEEE 1115 (nickel-cadmium), UPS
constant-power sizing, cell count / end voltage and charger sizing.

Duty-cycle method (IEEE 485-2020 clause 6.3 and Annex worksheet; IEEE 1115-2014 clause 6.3 uses
the same Kt worksheet for Ni-Cd):

    F = max over sections S of  F_S = sum_{P=1..S} (A_P - A_{P-1}) Kt(T_P,S)

where the duty cycle is a list of periods with constant current A_P and duration M_P, section S
spans periods 1..S, and T_P,S is the time from the start of period P to the end of section S.
Kt (rated ampere-hours / amperes, i.e. hours) is the capacity-rating factor of the chosen cell
type to the chosen minimum cell voltage at the time T - it is MANUFACTURER DATA and must be
supplied (a table of minutes -> Kt, or a callable).  Negative (A_P - A_{P-1}) terms reduce F_S.
A random (non-coincident) load R is sized alone (Kt at its duration) and added to the most
severe section (IEEE 485 6.3.3).  Uncorrected size then

    cell size = F_max x Tf (temperature correction, Table 1 of IEEE 485: 1.11 at 60 degF /
                15.6 degC, 1.00 at 77 degF) x design margin (6.2.2, typ. 1.10-1.15)
                x aging factor (6.2.3: 1.25 lead-acid, end of life at 80 % capacity)

rounded up to the next available cell.  Kt tables are ampere-hours per ampere at a given
end-of-discharge voltage; alternatively manufacturer "Rt" data (amperes per positive plate)
give positive plates = sum (A_P - A_{P-1}) / Rt(T) - use ``duty_cycle_sizing(..., kind='Rt')``.

Units: currents (A), durations (min), capacities (A*h), voltages carry units; Kt / Rt values,
factors and cell counts are plain numbers.
"""

from __future__ import annotations

import bisect
import math

from ..units import Q_, mag, require, strict


def _interp_table(table, x: float) -> float:
    """Linear interpolation in a {x: y} table (or callable); no extrapolation."""
    if callable(table):
        return float(table(x))
    pts = sorted((float(k), float(v)) for k, v in table.items())
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if x < xs[0] - 1e-9 or x > xs[-1] + 1e-9:
        raise ValueError(f"time {x:g} min outside the factor table range {xs[0]:g}-{xs[-1]:g} min")
    i = bisect.bisect_left(xs, x)
    if i < len(xs) and abs(xs[i] - x) < 1e-9:
        return ys[i]
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def duty_cycle_sizing(periods: list, factor_table, *, random_load=None, kind: str = "Kt",
                      temperature_factor: float = 1.0, design_margin: float = 1.0,
                      aging_factor: float = 1.25, available_sizes: list | None = None) -> dict:
    """IEEE 485 / IEEE 1115 duty-cycle worksheet.

    periods: [(A_P, M_P), ...] in order - current (A) and duration (minutes or time units) of
      each constant-current period, e.g. [("300 A", "1 min"), ("100 A", "119 min")].
    factor_table: {minutes: Kt} (hours of capacity per ampere, rated A*h / A) - or with
      kind='Rt' {minutes: Rt} amperes per positive plate - or a callable(minutes).
    random_load: (A_R, M_R) added to the worst section (6.3.3).
    Returns each section's F_S with its terms, the governing section, the uncorrected size
    (A*h for Kt, positive plates for Rt), the corrected size = F x Tf x margin x aging, and the
    selected size if ``available_sizes`` (A*h, or plate counts) is given.
    """
    if kind not in ("Kt", "Rt"):
        raise ValueError("kind must be 'Kt' or 'Rt'")
    A = [mag(require(a, "A", f"periods[{i}].A"), "A") for i, (a, _) in enumerate(periods)]
    M = [mag(require(m, "min", f"periods[{i}].M"), "min") for i, (_, m) in enumerate(periods)]
    if not A:
        raise ValueError("duty cycle needs at least one period")
    sections = []
    for S in range(1, len(A) + 1):
        terms, F = [], 0.0
        for P in range(1, S + 1):
            dA = A[P - 1] - (A[P - 2] if P > 1 else 0.0)
            T = sum(M[P - 1:S])
            k = _interp_table(factor_table, T)
            f = dA * k if kind == "Kt" else dA / k
            terms.append({"period": P, "delta_A": Q_(dA, "A"), "T": Q_(T, "min"), kind: k,
                          "F": f})
            F += f
        sections.append({"section": S, "F": F, "terms": terms})
    worst = max(sections, key=lambda s: s["F"])
    F_random = 0.0
    if random_load is not None:
        ar = mag(require(random_load[0], "A", "random_load.A"), "A")
        mr = mag(require(random_load[1], "min", "random_load.M"), "min")
        k = _interp_table(factor_table, mr)
        F_random = ar * k if kind == "Kt" else ar / k
    F_unc = worst["F"] + F_random
    F_corr = F_unc * float(temperature_factor) * float(design_margin) * float(aging_factor)
    unit = "A*h" if kind == "Kt" else "dimensionless"
    out = {"sections": sections, "governing_section": worst["section"],
           "F_max_section": worst["F"], "F_random": F_random, "uncorrected": Q_(F_unc, unit),
           "corrected": Q_(F_corr, unit), "temperature_factor": temperature_factor,
           "design_margin": design_margin, "aging_factor": aging_factor}
    if kind == "Rt":
        out["positive_plates"] = math.ceil(F_corr - 1e-9)
    if available_sizes:
        vals = sorted((mag(require(s, "A*h", "available_sizes"), "A*h") if kind == "Kt"
                       else float(s)) for s in available_sizes)
        pick = next((v for v in vals if v >= F_corr - 1e-9), None)
        out["selected"] = None if pick is None else Q_(pick, unit)
    return out


def lead_acid_sizing(periods: list, kt_table, *, random_load=None, temperature_factor: float = 1.0,
                     design_margin: float = 1.10, aging_factor: float = 1.25,
                     available_sizes: list | None = None) -> dict:
    """Vented lead-acid battery to IEEE 485: ``duty_cycle_sizing`` with aging factor 1.25 (6.2.3,
    replacement at 80 % capacity) and a 1.10 design margin default (6.2.2).  temperature_factor
    from the manufacturer or IEEE 485 Table 1 at the lowest expected electrolyte temperature
    (1.00 at 25 degC / 77 degF; e.g. 1.11 at 15.6 degC / 60 degF)."""
    return duty_cycle_sizing(periods, kt_table, random_load=random_load, kind="Kt",
                             temperature_factor=temperature_factor, design_margin=design_margin,
                             aging_factor=aging_factor, available_sizes=available_sizes)


def nicad_sizing(periods: list, kt_table, *, random_load=None, temperature_factor: float = 1.0,
                 design_margin: float = 1.10, aging_factor: float = 1.25,
                 available_sizes: list | None = None) -> dict:
    """Nickel-cadmium battery to IEEE 1115: same Kt duty-cycle worksheet (clause 6), Kt from the
    Ni-Cd manufacturer's curves to the chosen end voltage (typically 1.00-1.14 V/cell);
    temperature derating factor from the manufacturer (Ni-Cd derates strongly below 25 degC;
    no Table 1 values apply), aging factor 1.25 typical (manufacturer may justify other)."""
    return duty_cycle_sizing(periods, kt_table, random_load=random_load, kind="Kt",
                             temperature_factor=temperature_factor, design_margin=design_margin,
                             aging_factor=aging_factor, available_sizes=available_sizes)


@strict(V_max="V", V_min="V", V_cell_charge="V")
def cell_count(V_max, V_min, V_cell_charge) -> dict:
    """Number of cells and minimum end-of-discharge voltage per cell (IEEE 485 6.1):
    n = floor(V_max_system / V_cell at equalize (or float) charge); end voltage per cell =
    V_min_system / n.  E.g. 125 V system, 140 V max, 2.33 V/cell equalize -> 60 cells;
    105 V min -> 1.75 V/cell."""
    vmax, vmin, vc = mag(V_max, "V"), mag(V_min, "V"), mag(V_cell_charge, "V")
    n = math.floor(vmax / vc + 1e-9)
    return {"n_cells": n, "V_end_per_cell": Q_(vmin / n, "V")}


def lead_acid_temperature_factor(T, table: dict | None = None) -> float:
    """Cell-size correction factor for electrolyte temperature (IEEE 485 Table 1, vented
    lead-acid, 1.215 specific gravity; keys in degF).  The default table is a cited stand-in
    transcribed from secondary sources (1.11 at 60 degF, 1.00 at 77 degF, 1.52 at 25 degF):
    pass the task's table to override.  Linear interpolation."""
    tf = mag(require(T, "degF", "T"), "degF")
    tab = table or {25: 1.520, 30: 1.430, 35: 1.350, 40: 1.300, 45: 1.250, 50: 1.190, 55: 1.150,
                    60: 1.110, 65: 1.080, 70: 1.040, 75: 1.010, 77: 1.000, 80: 0.990, 85: 0.980,
                    90: 0.970, 95: 0.960, 100: 0.950, 105: 0.940, 110: 0.930, 115: 0.920,
                    120: 0.910, 125: 0.900}
    return _interp_table(tab, tf)


@strict(C="A*h", t_recharge="h", L="A")
def charger_size(C, t_recharge, L=Q_(0, "A"), efficiency_factor: float = 1.1) -> "Q_":
    """Battery charger output current (IEEE 946-2020 eq / IEEE 485 informative):
    A = k C / H + Lc, with k = 1.1 (lead-acid; 1.4 Ni-Cd) the ampere-hour efficiency factor,
    C the A*h removed, H the recharge time (h), Lc the continuous load (A)."""
    return Q_(float(efficiency_factor) * mag(C, "A*h") / mag(t_recharge, "h") + mag(L, "A"), "A")


@strict(P_load="W", t_backup="min")
def ups_battery_sizing(P_load, n_cells: int, t_backup, watts_per_cell_table=None, *,
                       inverter_efficiency: float = 0.95, aging_factor: float = 1.25,
                       temperature_factor: float = 1.0, design_margin: float = 1.0,
                       strings_max: int = 8) -> dict:
    """UPS (constant-power) battery sizing by watts per cell (IEEE 485 constant-power
    variant / IEEE 1184 for UPS):

        W/cell required = P_load / (eta_inverter x n_cells) x aging x Tf x margin

    P_load: UPS output real power (kW = kVA x pf).  ``watts_per_cell_table``: manufacturer data
    {model: {minutes: W/cell to the end voltage}}; the smallest model (in table order) whose
    W/cell at t_backup (interpolated) meets the requirement with the fewest parallel strings
    (<= strings_max) is selected; without a table only the requirement is returned."""
    p = mag(P_load, "W")
    t = mag(t_backup, "min")
    w_batt = p / float(inverter_efficiency)
    w_cell = w_batt / int(n_cells) * float(aging_factor) * float(temperature_factor) * float(design_margin)
    out = {"P_battery": Q_(w_batt, "W").to("kW"), "W_per_cell_required": Q_(w_cell, "W")}
    if watts_per_cell_table:
        best = None
        for strings in range(1, int(strings_max) + 1):
            for model, tab in watts_per_cell_table.items():
                cap = _interp_table(tab, t)
                if cap * strings >= w_cell - 1e-9:
                    best = {"model": model, "strings": strings, "W_per_cell_available": Q_(cap, "W")}
                    break
            if best:
                break
        out["selection"] = best
    return out
