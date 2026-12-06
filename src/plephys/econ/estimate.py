"""Construction cost estimates: line items, unit-price schedules, takeoff helpers, reconciliation.

The agent's failure modes this module closes:
- reading an .xlsx estimate and seeing formulas ('=C7*E7') instead of numbers -> `evaluate_workbook`
  computes every formula (pycel) and `recalc` re-evaluates after edits;
- mis-parsing a published unit-price schedule (prices, 'Actual', caps/floors, footnote marks)
  -> `parse_schedule_text` returns structured items and keeps the raw line as evidence;
- arithmetic slips in extensions, subtotals, markup chains and rounding -> `Estimate` does it
  with Decimal and records every change in a reconciliation table.
- stationing arithmetic ('STA 8+69.58') -> `station`, `length_between`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from typing import Iterable

D = Decimal


def dec(x) -> Decimal:
    if isinstance(x, Decimal):
        return x
    if isinstance(x, str):
        x = x.replace("$", "").replace(",", "").strip()
    return D(str(x))


def round_to(x, step=1, mode="half_up") -> Decimal:
    """Round to a multiple of `step` ('half_up', 'up' = ceiling, 'down')."""
    x, step = dec(x), dec(step)
    k = x / step
    if mode == "up":
        k = k.to_integral_value(rounding=ROUND_CEILING)
    elif mode == "down":
        k = D(math.floor(k))
    else:
        k = k.to_integral_value(rounding=ROUND_HALF_UP)
    return k * step


# ---- stationing / takeoff -----------------------------------------------------------------------

_STA = re.compile(r"(?:STA\.?\s*)?(-?\d+)\s*\+\s*(\d{1,2}(?:\.\d+)?)", re.I)


def station(text) -> float:
    """'STA 8+69.58' -> 869.58 (feet, US 100-ft stations). Also accepts a number."""
    if isinstance(text, (int, float)):
        return float(text)
    m = _STA.search(str(text))
    if not m:
        raise ValueError(f"no station in {text!r}")
    whole, rest = int(m.group(1)), float(m.group(2))
    sign = -1 if whole < 0 or str(m.group(1)).startswith("-") else 1
    return sign * (abs(whole) * 100 + rest)


def fmt_station(x: float, decimals=2) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    return f"{sign}{int(x // 100)}+{x % 100:0{3 + decimals}.{decimals}f}"


def length_between(sta_a, sta_b) -> float:
    return abs(station(sta_b) - station(sta_a))


def stations_in(text: str) -> list[float]:
    return [station(m.group(0)) for m in _STA.finditer(text)]


def polyline_length(points) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def pipe_run_lengths(reaches: Iterable[dict], key="size", length="length", round_up=True) -> dict:
    """Total length per size from a reach schedule (list of dicts). Rounds each TOTAL up to the
    next whole foot when round_up (say which you did in the deliverable; some owners round each
    reach)."""
    tot: dict = {}
    for r in reaches:
        tot[r[key]] = tot.get(r[key], 0.0) + float(r[length])
    return {k: (math.ceil(v - 1e-9) if round_up else v) for k, v in tot.items()}


# ---- unit price schedule ------------------------------------------------------------------------

@dataclass
class ScheduleItem:
    item: str
    description: str
    unit: str
    price: Decimal | None          # None when the schedule says "Actual" (or similar)
    basis: str = "price"            # 'price' | 'actual' | 'percent'
    note: str = ""                  # anything after the price (caps, footnote marks, '‡ $18,000')
    raw: str = ""


_UNITS = r"(?:LF|SF|SY|CY|EA|LS|AC|VF|TON|TONS|HR|DAY|DAYS|MO|GAL|LB|FT|SQ|MSF|CF|UNIT|EACH|L\.S\.)"
_LINE = re.compile(
    rf"^\s*(?P<item>\d{{1,3}}\.\d{{1,3}}[A-Za-z]?)\s+(?P<desc>.+?)\s+(?P<unit>{_UNITS})\s+"
    rf"(?P<tail>(?:\$\s?[\d,]+(?:\.\d+)?|Actual|ACTUAL|Note|N/A|[\d.]+\s?%).*)$")


def parse_schedule_text(text: str) -> dict[str, ScheduleItem]:
    """Parse 'Item  Description  Unit  $Price' lines from extracted PDF text.

    Lines that wrap (description split over several lines) are reported in `unparsed` of
    `parse_schedule_report`; verify every item the estimate uses is present."""
    return parse_schedule_report(text)["items"]


def parse_schedule_report(text: str) -> dict:
    items, unparsed = {}, []
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            if re.match(r"^\s*\d{1,3}\.\d{1,3}\s", line):
                unparsed.append(line)
            continue
        tail = m.group("tail").strip()
        pm = re.match(r"\$\s?([\d,]+(?:\.\d+)?)(.*)$", tail)
        if pm:
            price, basis, note = dec(pm.group(1)), "price", pm.group(2).strip()
        elif tail.lower().startswith("actual"):
            price, basis, note = None, "actual", tail[6:].strip(" ,")
        elif "%" in tail:
            price, basis, note = dec(tail.split("%")[0]), "percent", tail
        else:
            price, basis, note = None, "other", tail
        it = ScheduleItem(m.group("item"), m.group("desc").strip(), m.group("unit").upper(),
                          price, basis, note, line)
        items[it.item] = it
    return {"items": items, "unparsed": unparsed}


def _norm(s: str) -> set[str]:
    s = s.lower().replace("≤", "<=").replace("£", "<=")
    return set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", s)) - {"the", "and", "of", "in", "a", "per",
                                                          "with", "complete", "place", "for"}


def match_schedule(description: str, schedule: dict[str, ScheduleItem], unit: str | None = None,
                   top=3) -> list[tuple[float, ScheduleItem]]:
    """Rank schedule items by token overlap with a description (Jaccard), unit must agree if given.
    Numbers (pipe size, depth, thickness) count as tokens, so 36-inch never matches 48-inch
    strongly. Always confirm the top hit; this is a finder, not an oracle."""
    a = _norm(description)
    scored = []
    for it in schedule.values():
        if unit and it.unit != unit.upper():
            continue
        b = _norm(it.description)
        if not a or not b:
            continue
        nums_a = {t for t in a if t[0].isdigit()}
        nums_b = {t for t in b if t[0].isdigit()}
        if nums_a and nums_b and not (nums_a & nums_b):
            continue
        scored.append((len(a & b) / len(a | b), it))
    scored.sort(key=lambda x: -x[0])
    return scored[:top]


# ---- estimate model -----------------------------------------------------------------------------

@dataclass
class Line:
    item: str
    description: str
    qty: Decimal
    unit: str
    price: Decimal
    section: str = ""
    source: str = ""          # where the qty / price came from (sheet, reach schedule, clause)
    flag: str = ""            # e.g. 'no schedule match - carried amount retained'
    fixed_amount: Decimal | None = None   # carried lump amount that stands regardless of qty*price

    @property
    def amount(self) -> Decimal:
        if self.fixed_amount is not None:
            return self.fixed_amount
        return round_to(self.qty * self.price, D("0.01"))


@dataclass
class Change:
    item: str
    field: str
    old: object
    new: object
    delta_amount: Decimal
    source: str
    note: str = ""


@dataclass
class Estimate:
    lines: list[Line] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)

    def get(self, item: str) -> Line:
        for ln in self.lines:
            if ln.item == item:
                return ln
        raise KeyError(item)

    def subtotal(self, section: str | None = None) -> Decimal:
        return sum((ln.amount for ln in self.lines if section is None or ln.section == section),
                   D(0))

    def set(self, item: str, *, qty=None, price=None, source="", note="") -> Change:
        ln = self.get(item)
        before = ln.amount
        old, new, fld = [], [], []
        if qty is not None and dec(qty) != ln.qty:
            fld.append("qty"); old.append(ln.qty); new.append(dec(qty)); ln.qty = dec(qty)
        if price is not None and dec(price) != ln.price:
            fld.append("price"); old.append(ln.price); new.append(dec(price)); ln.price = dec(price)
        if not fld:
            return None
        ch = Change(item, "+".join(fld), old if len(old) > 1 else old[0],
                    new if len(new) > 1 else new[0], ln.amount - before, source, note)
        self.changes.append(ch)
        return ch

    def add(self, line: Line, source="", note="added: shown on plans, missing from estimate"):
        self.lines.append(line)
        ch = Change(line.item, "new line", None, line.qty, line.amount, source or line.source, note)
        self.changes.append(ch)
        return ch

    def remove(self, item: str, source="", note=""):
        ln = self.get(item)
        self.lines.remove(ln)
        ch = Change(item, "removed", ln.qty, None, -ln.amount, source, note)
        self.changes.append(ch)
        return ch

    def reconciliation(self) -> list[dict]:
        return [{"item": c.item, "change": c.field, "was": c.old, "now": c.new,
                 "delta": c.delta_amount, "source": c.source, "note": c.note}
                for c in self.changes]

    def check_against_schedule(self, schedule: dict[str, ScheduleItem]) -> list[dict]:
        """Every line vs the published schedule: price / unit mismatches, missing items,
        'Actual' items (carried amount stands)."""
        out = []
        for ln in self.lines:
            s = schedule.get(ln.item)
            if s is None:
                out.append({"item": ln.item, "issue": "not in schedule"})
                continue
            if s.unit != ln.unit.upper():
                out.append({"item": ln.item, "issue": "unit", "estimate": ln.unit,
                            "schedule": s.unit})
            if s.basis == "price" and s.price != ln.price:
                out.append({"item": ln.item, "issue": "price", "estimate": ln.price,
                            "schedule": s.price})
            if s.basis == "actual":
                out.append({"item": ln.item, "issue": "actual (carried amount stands)",
                            "note": s.note})
        return out


def markup_chain(base, steps: list[tuple[str, float, str]]) -> list[dict]:
    """Apply markups in order. steps: (name, rate, on) where on = 'base' (percent of the original
    base) or 'running' (compounding on the running total). Returns rows with the running total."""
    base = dec(base)
    run, rows = base, []
    for name, rate, on in steps:
        amt = round_to((base if on == "base" else run) * dec(rate), D("0.01"))
        run += amt
        rows.append({"name": name, "rate": rate, "on": on, "amount": amt, "total": run})
    return rows


def escalate_to_midpoint(cost, annual_rate: float, years_to_midpoint: float) -> Decimal:
    """Escalate a current-dollar estimate to the midpoint of construction (compound)."""
    return round_to(dec(cost) * dec((1 + annual_rate) ** years_to_midpoint), D("0.01"))


# ---- workbooks with formulas --------------------------------------------------------------------

def evaluate_workbook(path, sheets: list[str] | None = None) -> dict:
    """Evaluate every formula cell. Returns {sheet: {cell: value}} for non-empty cells.
    Uses pycel (Excel semantics incl. ROUND, CEILING, SUM, VLOOKUP...). Cells pycel cannot
    evaluate are reported under '_errors'."""
    import openpyxl
    from pycel import ExcelCompiler

    wb = openpyxl.load_workbook(path, data_only=False)
    xl = ExcelCompiler(filename=str(path))
    out, errs = {}, []
    for ws in wb.worksheets:
        if sheets and ws.title not in sheets:
            continue
        vals = {}
        for row in ws.iter_rows():
            for c in row:
                if c.value is None:
                    continue
                if isinstance(c.value, str) and c.value.startswith("="):
                    try:
                        vals[c.coordinate] = xl.evaluate(f"'{ws.title}'!{c.coordinate}")
                    except Exception as e:  # noqa: BLE001
                        errs.append((ws.title, c.coordinate, c.value, repr(e)))
                else:
                    vals[c.coordinate] = c.value
        out[ws.title] = vals
    out["_errors"] = errs
    return out


def table_rows(path, sheet: str, header_contains=("Item", "Description"), evaluated=None):
    """Yield dict rows under every header row that contains all `header_contains` labels
    (handles estimates with many section tables). Values are evaluated if `evaluated` (from
    evaluate_workbook) is given."""
    import openpyxl
    from openpyxl.utils import get_column_letter

    ws = openpyxl.load_workbook(path, data_only=False)[sheet]
    ev = (evaluated or {}).get(sheet, {})
    hdr, section = None, ""
    for row in ws.iter_rows():
        cells = [c for c in row if c.value is not None]
        if not cells:
            continue
        texts = [str(c.value) for c in cells]
        if all(any(h.lower() == t.strip().lower() for t in texts) for h in header_contains):
            hdr = {c.column: str(c.value).strip() for c in cells}
            continue
        if len(cells) == 1 and isinstance(cells[0].value, str) and not cells[0].value.startswith("="):
            section = cells[0].value
            hdr = hdr if not section.upper().startswith("SECTION") else None
            continue
        if hdr:
            rec = {"_row": row[0].row, "_section": section}
            for col, name in hdr.items():
                coord = f"{get_column_letter(col)}{row[0].row}"
                v = ws[coord].value
                rec[name] = ev.get(coord, v)
            yield rec
