"""The calculation ledger: every number an agent uses lives here, with units and provenance.

An agent never does arithmetic in prose. It records inputs (with a source), assumptions (with
a reason), and calculations (as a formula over earlier symbols). The ledger:

- evaluates formulas with pint, so a dimensional error raises instead of silently propagating;
- checks a calculation's result against the unit the agent *expected* (catches wrong formulas);
- can recompute the whole graph with perturbed inputs (sensitivity / monotonicity checks);
- renders a calc-package table (markdown) and JSON, so deliverables are generated from the
  numbers that were actually computed.

Formulas are a restricted Python expression language: names of earlier entries, numbers,
quoted quantity literals via Q("6 ft"), + - * / **, comparisons, and whitelisted functions.
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pint

from .units import Q_, q, ureg


class LedgerError(ValueError):
    pass


def _dimless(x):
    x = q(x)
    if not x.dimensionless:
        raise LedgerError(f"function needs a dimensionless argument, got {x.units}")
    return float(x.to("dimensionless").magnitude)


def _wrap1(fn):
    return lambda x: fn(_dimless(x))


FUNCS: dict[str, Callable] = {
    "sqrt": lambda x: q(x) ** 0.5,
    "abs": lambda x: abs(q(x)),
    "min": lambda *a: min(q(v) for v in a),
    "max": lambda *a: max(q(v) for v in a),
    "log": _wrap1(math.log),
    "ln": _wrap1(math.log),
    "log10": _wrap1(math.log10),
    "exp": _wrap1(math.exp),
    "sin": lambda x: math.sin(float(q(x).to("radian").magnitude)),
    "cos": lambda x: math.cos(float(q(x).to("radian").magnitude)),
    "tan": lambda x: math.tan(float(q(x).to("radian").magnitude)),
    "atan": lambda x: Q_(math.atan(_dimless(x)), "radian"),
    "Q": lambda text: q(text),
    "pi": math.pi,
    "g0": Q_(9.80665, "m/s**2"),
}

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Compare,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.IfExp,
)


def _parse(expr: str) -> tuple[ast.Expression, set[str]]:
    tree = ast.parse(expr, mode="eval")
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise LedgerError(f"disallowed syntax in formula {expr!r}: {type(node).__name__}")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name) and node.func.id in FUNCS
        ):
            raise LedgerError(f"only whitelisted functions allowed: {sorted(FUNCS)}")
        if isinstance(node, ast.Name) and node.id not in FUNCS:
            names.add(node.id)
    return tree, names


@dataclass
class Entry:
    name: str
    kind: str  # input | assume | calc
    value: pint.Quantity
    display_unit: str | None = None
    formula: str | None = None
    deps: tuple[str, ...] = ()
    source: str | None = None  # file/page/cell for inputs; reason for assumptions
    ref: str | None = None  # code clause / textbook reference for calcs
    note: str | None = None
    warnings: list[str] = field(default_factory=list)

    def shown(self) -> pint.Quantity:
        v = self.value
        if self.display_unit:
            v = v.to(self.display_unit)
        return v


class Ledger:
    def __init__(self, title: str = ""):
        self.title = title
        self.entries: dict[str, Entry] = {}
        self.checks: list[dict[str, Any]] = []

    # ---- recording -------------------------------------------------------------------
    def _new(self, name: str):
        if not name.isidentifier():
            raise LedgerError(f"{name!r} is not a valid symbol name")
        if name in self.entries:
            raise LedgerError(f"{name!r} already defined; use a new symbol (e.g. {name}_2)")
        if name in FUNCS:
            raise LedgerError(f"{name!r} is reserved")

    def input(self, name, value, unit=None, *, source: str, show: str | None = None, note=None):
        """A value read from the project files. `source` is mandatory (file + page/sheet/cell)."""
        self._new(name)
        if not source:
            raise LedgerError("inputs need a source (file and location)")
        self.entries[name] = Entry(name, "input", q(value, unit), show, source=source, note=note)
        return self.entries[name].value

    def assume(self, name, value, unit=None, *, why: str, show: str | None = None):
        """A value the engineer chose. `why` is mandatory and appears in the calc package."""
        self._new(name)
        if not why:
            raise LedgerError("assumptions need a justification")
        self.entries[name] = Entry(name, "assume", q(value, unit), show, source=why)
        return self.entries[name].value

    def calc(self, name, formula: str, *, expect: str, ref: str | None = None,
             show: str | None = None, note=None):
        """Evaluate `formula` over earlier symbols. `expect` is the unit the result should have;
        a result with different dimensions raises (this is the main guard against wrong formulas
        and dropped conversions)."""
        self._new(name)
        tree, names = _parse(formula)
        missing = names - set(self.entries)
        if missing:
            raise LedgerError(f"undefined symbols in {formula!r}: {sorted(missing)}")
        value = self._eval(tree, {n: self.entries[n].value for n in names})
        value = self._conform(value, expect, formula)
        self.entries[name] = Entry(name, "calc", value, show or expect, formula, tuple(sorted(names)),
                                   ref=ref, note=note)
        return value

    def calc_fn(self, name, fn: Callable[..., Any], args: dict[str, str], *, expect: str,
                ref: str | None = None, show: str | None = None, label: str | None = None):
        """Record the result of a plephys function (e.g. a solver) applied to ledger symbols.
        `args` maps the function's keyword names to ledger symbols."""
        self._new(name)
        missing = set(args.values()) - set(self.entries)
        if missing:
            raise LedgerError(f"undefined symbols: {sorted(missing)}")
        value = fn(**{k: self.entries[v].value for k, v in args.items()})
        value = self._conform(value, expect, label or fn.__name__)
        formula = label or f"{fn.__module__.split('.')[-1]}.{fn.__name__}(" + ", ".join(
            f"{k}={v}" for k, v in args.items()) + ")"
        e = Entry(name, "calc", value, show or expect, formula, tuple(sorted(set(args.values()))), ref=ref)
        e._fn, e._args = fn, dict(args)  # type: ignore[attr-defined]
        self.entries[name] = e
        return value

    # ---- evaluation ------------------------------------------------------------------
    @staticmethod
    def _conform(value, expect: str, what: str) -> pint.Quantity:
        value = q(value)
        target = Q_(1, expect)
        if value.dimensionality != target.dimensionality:
            raise LedgerError(
                f"dimension mismatch in {what!r}: got {value.units} "
                f"[{value.dimensionality}], expected {expect} [{target.dimensionality}]"
            )
        return value.to(expect)

    @staticmethod
    def _eval(tree: ast.Expression, env: dict[str, pint.Quantity]):
        scope = {**FUNCS, **env}
        try:
            return eval(compile(tree, "<ledger>", "eval"), {"__builtins__": {}}, scope)
        except pint.DimensionalityError as exc:
            raise LedgerError(f"dimensional error: {exc}") from exc

    def recompute(self, overrides: dict[str, Any] | None = None) -> dict[str, pint.Quantity]:
        """Re-evaluate every calc in order with some inputs/assumptions replaced.
        Returns the new values; the ledger itself is not modified."""
        vals: dict[str, pint.Quantity] = {}
        overrides = overrides or {}
        for name, e in self.entries.items():
            if e.kind != "calc":
                vals[name] = q(overrides[name]) if name in overrides else e.value
                continue
            if hasattr(e, "_fn"):
                v = e._fn(**{k: vals[s] for k, s in e._args.items()})  # type: ignore[attr-defined]
            else:
                tree, names = _parse(e.formula)  # type: ignore[arg-type]
                v = self._eval(tree, {n: vals[n] for n in names})
            vals[name] = q(v).to(e.value.units)
        return vals

    def __getitem__(self, name: str) -> pint.Quantity:
        return self.entries[name].value

    # ---- checks ----------------------------------------------------------------------
    def _log(self, kind, ok, msg, hard=True):
        self.checks.append({"kind": kind, "ok": bool(ok), "hard": hard, "msg": msg})
        return bool(ok)

    def check_range(self, name: str, lo, hi, *, why: str, hard: bool = False) -> bool:
        """Plausibility: is `name` within [lo, hi]? Soft by default (a flag to re-derive)."""
        v = self[name]
        lo_q, hi_q = q(lo).to(v.units), q(hi).to(v.units)
        ok = lo_q <= v <= hi_q
        return self._log("range", ok, f"{name} = {v:~.4g} vs [{lo_q:~.4g}, {hi_q:~.4g}] ({why})", hard)

    def check_le(self, a: str, b: str, *, why: str, hard: bool = True) -> bool:
        """Code/design check: demand a <= capacity b."""
        va, vb = self[a], self[b].to(self[a].units)
        ratio = float((va / vb).to("dimensionless").magnitude)
        return self._log("limit", va <= vb, f"{a}/{b} = {ratio:.3f} ({why})", hard)

    def check_balance(self, ins: list[str], outs: list[str], *, rtol=1e-3, why: str) -> bool:
        """Conservation: sum(ins) == sum(outs) within rtol (mass, energy, force, current...)."""
        si = sum((self[n] for n in ins[1:]), self[ins[0]])
        so = sum((self[n] for n in outs[1:]), self[outs[0]]).to(si.units)
        err = abs(float(((si - so) / max(abs(si), abs(so))).to("dimensionless").magnitude))
        return self._log("balance", err <= rtol, f"in {si:~.5g} vs out {so:~.5g}, rel err {err:.2e} ({why})")

    def check_monotone(self, out: str, inp: str, sign: int, *, rel=0.01, why: str) -> bool:
        """Sensitivity: perturb `inp` by +rel and require `out` to move in direction `sign`."""
        base = self[out]
        bumped = self.recompute({inp: self[inp] * (1 + rel)})[out]
        d = float((bumped - base).to(base.units).magnitude)
        ok = d * sign > 0
        return self._log("monotone", ok, f"d{out}/d{inp} sign {'+' if d > 0 else '-' if d < 0 else '0'}, expected "
                         f"{'+' if sign > 0 else '-'} ({why})")

    def failed(self, hard_only=False):
        return [c for c in self.checks if not c["ok"] and (c["hard"] or not hard_only)]

    # ---- output ----------------------------------------------------------------------
    def to_markdown(self, sig=4) -> str:
        rows = ["| Symbol | Value | Basis | Source / reference |", "| --- | --- | --- | --- |"]
        for e in self.entries.values():
            v = e.shown()
            basis = {"input": "given", "assume": "assumed"}.get(e.kind, f"`{e.formula}`")
            src = e.source if e.kind != "calc" else (e.ref or "")
            rows.append(f"| {e.name} | {v.magnitude:.{sig}g} {v.units:~} | {basis} | {src} |")
        out = [f"### {self.title}" if self.title else "", *rows]
        if self.checks:
            out += ["", "| Check | Result | Detail |", "| --- | --- | --- |"]
            for c in self.checks:
                res = "PASS" if c["ok"] else ("FAIL" if c["hard"] else "WARN")
                out.append(f"| {c['kind']} | {res} | {c['msg']} |")
        return "\n".join(x for x in out if x is not None)

    def to_json(self) -> str:
        def ser(e: Entry):
            v = e.shown()
            mag = v.magnitude
            if isinstance(mag, np.ndarray):
                mag = mag.tolist()
            return {"name": e.name, "kind": e.kind, "value": mag, "unit": f"{v.units:~}",
                    "formula": e.formula, "deps": list(e.deps), "source": e.source, "ref": e.ref}
        return json.dumps({"title": self.title, "entries": [ser(e) for e in self.entries.values()],
                           "checks": self.checks}, indent=2, default=str)
