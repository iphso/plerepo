"""Federal (FEMP) life-cycle cost analysis: 10 CFR 436 Subpart A + NIST Handbook 135.

Conventions (HB 135 / Annual Supplement tables):
- constant-dollar analysis at the REAL discount rate d; end-of-year discounting;
- SPV(t)   = 1/(1+d)^t                                        (single amount at year t)
- UPV(n)   = sum_{t=1..n} 1/(1+d)^t                           (uniform, no escalation)
- UPV*(n)  = sum_{t=1..n} ((1+e)/(1+d))^t                     (constant escalation e)
- energy UPV*(n) = sum_{t=1..n} I[t-1] / (1+d)^t              (I = real price index, I[0]=1 at
  the base year; this reproduces the supplement's "UPV - DOE" table, tested)
- costs that start after the base date (planning/construction period of k years) are found by
  subtracting the factor for the delay from the factor for the whole study period
  (10 CFR 436.16(c), 436.17(b),(d)):  PV = A * (UPV*(k+n) - UPV*(k)).
- replacements and salvage are single amounts at the year they occur: PV = C * SPV(t).

Every rate is a fraction per year. Money in USD quantities or plain floats (returned as floats).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from ..units import q


def _f(x) -> float:
    if hasattr(x, "units"):
        x = q(x)
        return float(x.to("USD").magnitude) if x.check("[currency]") else float(x.to("").magnitude)
    return float(x)


def spv(d: float, t: float) -> float:
    return 1.0 / (1.0 + d) ** t


def upv(d: float, n: int) -> float:
    if d == 0:
        return float(n)
    return (1 - (1 + d) ** -n) / d


def upv_star(d: float, e: float, n: int) -> float:
    """Constant-escalation modified UPV (HB 135 eq.; supplement 'Table 3' non-fuel UPV*)."""
    r = (1 + e) / (1 + d)
    if abs(r - 1) < 1e-15:
        return float(n)
    return r * (1 - r ** n) / (1 - r)


def upv_star_from_index(d: float, index: Sequence[float], n: int) -> float:
    """Energy UPV* from a real price index I[0..] (I[0] = base year = 1): sum I[t-1]/(1+d)^t."""
    if n > len(index):
        raise ValueError(f"index has {len(index)} years, need {n}")
    return sum(index[t - 1] / (1 + d) ** t for t in range(1, n + 1))


def delayed(factor_whole: float, factor_delay: float) -> float:
    """10 CFR 436.16(c)/436.17(b): factor for costs that start after a delay."""
    return factor_whole - factor_delay


def real_rate_from_nominal(nominal: float, inflation: float) -> float:
    """Restate a nominal escalation/discount rate in constant dollars: (1+n)/(1+i) - 1."""
    return (1 + nominal) / (1 + inflation) - 1


def implied_inflation(nominal_discount: float, real_discount: float) -> float:
    return (1 + nominal_discount) / (1 + real_discount) - 1


# ---- study-period bookkeeping -------------------------------------------------------------------

def replacement_years(service_start: float, life: float, study_end: float) -> list[float]:
    """Years (from base date) at which an item placed in service at `service_start` is replaced
    within the study period (a replacement falling exactly at study end is NOT made)."""
    out, t = [], service_start + life
    while t < study_end - 1e-9:
        out.append(t)
        t += life
    return out


def straight_line_salvage(cost: float, life: float, last_install: float, study_end: float) -> float:
    """Residual value = cost * unexpired fraction of the life of the unit in service at study end."""
    used = study_end - last_install
    frac = max(0.0, 1 - used / life)
    return cost * frac


# ---- the analysis --------------------------------------------------------------------------------

@dataclass
class Recurring:
    """A recurring annual cost in base-date (constant) dollars.
    kind: 'energy' (use `index` or `factor_table`), 'escalating' (constant real rate `e`),
    'uniform' (e = 0)."""
    name: str
    annual: float
    kind: str = "uniform"
    e: float = 0.0
    index: Sequence[float] | None = None          # real price index, I[0] = base year
    factor_table: Sequence[float] | None = None    # printed UPV* table: factor_table[n-1] = UPV*(n)


@dataclass
class Item:
    """Equipment with a first cost, a service life and (optionally) its replacement cost."""
    name: str
    cost: float
    life: float | None = None          # None -> never replaced, no salvage
    replace_cost: float | None = None  # default = cost
    replaced: bool = True


@dataclass
class Alternative:
    name: str
    investment: float                         # lump sum at the base date
    recurring: list[Recurring] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)   # for replacement / salvage
    one_time: list[tuple[str, float, float]] = field(default_factory=list)  # (name, amount, year)


def _factor(r: Recurring, d: float, n: int) -> float:
    if n <= 0:
        return 0.0
    if r.kind == "energy":
        if r.factor_table is not None:
            if n > len(r.factor_table):
                raise ValueError(f"{r.name}: UPV* table ends at {len(r.factor_table)} years")
            return float(r.factor_table[n - 1])
        if r.index is None:
            raise ValueError(f"{r.name}: energy cost needs index or factor_table")
        return upv_star_from_index(d, r.index, n)
    if r.kind == "escalating":
        return upv_star(d, r.e, n)
    return upv(d, n)


def analyse(alt: Alternative, d: float, study_period: int, delay: int = 0) -> dict:
    """PV of every component. `study_period` is counted from the base date and includes the
    `delay` (planning/construction) years; recurring costs accrue from year delay+1."""
    N, k = int(study_period), int(delay)
    out: dict = {"name": alt.name, "investment": _f(alt.investment), "factors": {}}
    pv_rec = {}
    for r in alt.recurring:
        f = delayed(_factor(r, d, N), _factor(r, d, k))
        out["factors"][r.name] = f
        pv_rec[r.name] = _f(r.annual) * f
    out["recurring"] = pv_rec
    repl, salv, sched = 0.0, 0.0, []
    for it in alt.items:
        if it.life is None:
            continue
        rc = _f(it.replace_cost if it.replace_cost is not None else it.cost)
        years = replacement_years(k, it.life, N) if it.replaced else []
        for t in years:
            repl += rc * spv(d, t)
            sched.append((it.name, t, rc))
        last = years[-1] if years else k
        base = rc if years else _f(it.cost)
        sv = straight_line_salvage(base, it.life, last, N)
        salv += sv * spv(d, N)
    for name, amt, t in alt.one_time:
        repl += _f(amt) * spv(d, t)
        sched.append((name, t, _f(amt)))
    out.update(replacement=repl, salvage=salv, schedule=sched)
    out["lcc"] = out["investment"] + sum(pv_rec.values()) + repl - salv
    return out


def compare(alt: dict, base: dict) -> dict:
    """Net savings, SIR and AIRR of `alt` relative to the basic design `base` (10 CFR 436.20-22)."""
    ns = base["lcc"] - alt["lcc"]
    d_inv = alt["investment"] - base["investment"] + (alt["replacement"] - base["replacement"]) \
        - (alt["salvage"] - base["salvage"])
    d_ops = sum(base["recurring"].values()) - sum(alt["recurring"].values())
    sir = d_ops / d_inv if d_inv > 0 else math.inf
    return {"net_savings": ns, "delta_investment_pv": d_inv, "operational_savings_pv": d_ops,
            "SIR": sir}


def airr(sir: float, d: float, n: int) -> float:
    """Adjusted internal rate of return (HB 135): (1+d) * SIR^(1/N) - 1."""
    return (1 + d) * sir ** (1 / n) - 1


def study_period_mutually_exclusive(lives: Sequence[float], pc_period: float = 0,
                                    cap: float = 40) -> float:
    """Helper for the common rule 'longest-lived alternative, capped' — CHECK the regulation /
    project criteria actually adopted (10 CFR 436.14(d)); this only does the arithmetic."""
    return pc_period + min(max(lives), cap)


# ---- NIST supplement data-release reader --------------------------------------------------------

class NistSupplement:
    """Reader for the machine-readable NIST HB 135 Annual Supplement data release (xlsx).

    Sheets used (2025 release names; matched by prefix): 'Indices - Real', 'UPV - DOE',
    'UPV - OMB', 'Esc Rates', 'DiscountRateMemo', 'State by Census Division',
    'Indices - Non-Energy'.
    """

    def __init__(self, path):
        import openpyxl
        self.path = str(path)
        self._wb = openpyxl.load_workbook(self.path, read_only=True, data_only=True)
        self._cache: dict = {}

    def _sheet(self, prefix):
        for n in self._wb.sheetnames:
            if n.strip().lower().startswith(prefix.lower()):
                return n
        raise KeyError(f"no sheet starting with {prefix!r} in {self._wb.sheetnames}")

    def _rows(self, prefix):
        n = self._sheet(prefix)
        if n not in self._cache:
            self._cache[n] = list(self._wb[n].iter_rows(values_only=True))
        return self._cache[n]

    def rates(self) -> dict:
        out = {}
        for r in self._rows("DiscountRateMemo"):
            if r and isinstance(r[0], str) and isinstance(r[1], (int, float)):
                out[r[0].strip().rstrip(":")] = float(r[1])
        return out

    def division_of_state(self, state: str) -> tuple[str, str]:
        s = state.strip().lower()
        for r in self._rows("State by Census Division")[1:]:
            if r[0] and (str(r[0]).lower() == s or str(r[1]).lower() == s):
                return r[3], r[2]   # (region, division)
        raise KeyError(state)

    def _series(self, prefix, region_or_division, sector, fuel):
        rows = self._rows(prefix)
        hdr = rows[0]
        key = region_or_division.strip().lower()
        hits = [r for r in rows[1:] if r[4] and r[5]
                and key in (str(r[2]).lower(), str(r[3]).lower())
                and str(r[4]).lower() == sector.lower() and str(r[5]).lower() == fuel.lower()]
        if not hits:
            raise KeyError((prefix, region_or_division, sector, fuel))
        # a division name is unique; a region name matches several divisions -> require division
        if len(hits) > 1:
            exact = [r for r in hits if str(r[3]).lower() == key]
            if len(exact) != 1:
                raise ValueError(f"{region_or_division!r} is ambiguous; pass the census division")
            hits = exact
        r = hits[0]
        vals = [(h, v) for h, v in zip(hdr[6:], r[6:]) if v is not None and h is not None]
        return vals, r

    def price_index(self, division, sector, fuel) -> list[float]:
        vals, _ = self._series("Indices - Real", division, sector, fuel)
        return [float(v) for _, v in vals]

    def index_years(self, division, sector, fuel) -> list[int]:
        vals, _ = self._series("Indices - Real", division, sector, fuel)
        return [int(h) for h, _ in vals]

    def upv_energy(self, division, sector, fuel, n: int, table="DOE") -> float:
        vals, _ = self._series(f"UPV - {table}", division, sector, fuel)
        tab = {int(h): float(v) for h, v in vals}
        if n == 0:
            return 0.0
        return tab[n]

    def upv_energy_table(self, division, sector, fuel, table="DOE") -> list[float]:
        vals, _ = self._series(f"UPV - {table}", division, sector, fuel)
        return [float(v) for _, v in sorted(((int(h), v) for h, v in vals))]
