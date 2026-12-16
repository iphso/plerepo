"""Constraint graph: the requirements of a project as linked, checkable facts.

The corpus (:mod:`.currency`) already knows which documents govern. This module adds the layer
above it, one node per requirement, linked to

* the clause that sets it (checked when it is added: current document, real clause, value
  stated there, the same test the register grader applies);
* the items it applies to (equipment tags, members, zones, model entities);
* the checks that test the design against it, per item (pass / fail / margin);
* other requirements on the same *subject* that set a different value (a conflict, open until a
  ``governs`` decision names the winner);
* clauses consciously ruled out (``rule_out``), so the coverage list shrinks to what is really open.

``gaps()`` lists what still threatens a hard constraint: rows the grader would judge wrong,
unresolved conflicts, hard requirements with no check or with items never checked, failing or
thin-margin checks, and open normative clauses of project documents. ``register_rows()`` turns the
graph into the register (one row per clause first, breadth across documents, then the rest), so the
register and the checks come from one source.

Everything is saved to a JSON file after every change (``path=``), so the graph survives a lost
context: ``ConstraintGraph(corpus, path)`` reloads it.

Example::

    from plephys.docs import build_corpus
    from plephys.docs.graph import ConstraintGraph
    c = build_corpus("/filesystem/project")
    g = ConstraintGraph(c, "/tmp/work/constraints.json")
    g.require("wind.V", "Basic wind speed", "115 mph", "SDC-01 Rev 2", "3.1", kind="input")
    g.require("dia.shear", "Diaphragm shear capacity", "540 plf", "Deck catalogue", "Table 4",
              op="<=", applies_to=["D1", "D2"])
    g.check("dia.shear", 412.0, item="D1", note="ASD, zone 3")
    print(g.gaps())
    write_register(g.register_rows(), "register.xlsx", columns=[...])
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import clauses as _cl
from .currency import Corpus
from .register import RegisterRow, check_row, register_coverage

_OPS = ("<=", "<", ">=", ">", "=", "in", "")


@dataclass
class Requirement:
    id: str
    text: str                      # the requirement in one line
    value: object                  # the ONE governing value, as the clause states it
    document: str
    clause: str
    unit: str = ""
    subject: str = ""              # what it constrains ('wind.basic_speed'); same subject = comparable
    op: str = ""                   # how a check compares demand with the value: <= >= = in, '' = input
    kind: str = "limit"            # limit | input | rule (no number)
    hard: bool = True
    applies_to: list = field(default_factory=list)
    register: bool = True          # False: tracked and checked but not a register row
    note: str = ""
    verdict: str = ""              # check_row verdict when added: ok | warn | wrong | neutral
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    doc_label: str = ""            # the resolved, current document
    clause_labels: list = field(default_factory=list)

    def limit(self) -> float | None:
        if isinstance(self.value, (int, float)):
            return float(self.value)
        nums = _cl.parse_numbers(str(self.value), mask=False)
        return nums[0].value if nums else None


@dataclass
class Check:
    req: str
    demand: object
    item: str = ""
    passed: bool | None = None
    margin: float | None = None    # fraction of the limit left (0.05 = 5 % reserve); negative = fails
    limit: object = None
    note: str = ""


@dataclass
class Decision:                    # a conflict settled: winner governs loser
    winner: str
    loser: str
    why: str


@dataclass
class RuledOut:
    document: str
    clause: str
    why: str


def _subject_key(s: str) -> str:
    return re.sub(r"[\s_\-./]+", ".", (s or "").strip().lower()).strip(".")


def _evaluate(op: str, demand, limit) -> tuple[bool | None, float | None]:
    if op == "in":
        opts = limit if isinstance(limit, (list, tuple, set)) else re.split(r"\s*[,;/|]\s*|\s+or\s+", str(limit))
        norm = {str(o).strip().lower() for o in opts}
        return str(demand).strip().lower() in norm, None
    try:
        d, lim = float(demand), float(limit)
    except (TypeError, ValueError):
        if op == "=":
            return str(demand).strip().lower() == str(limit).strip().lower(), None
        return None, None
    scale = abs(lim) if lim else 1.0
    if op in ("<=", "<"):
        ok = d <= lim if op == "<=" else d < lim
        return ok, (lim - d) / scale
    if op in (">=", ">"):
        ok = d >= lim if op == ">=" else d > lim
        return ok, (d - lim) / scale
    if op == "=":
        return abs(d - lim) <= 1e-6 * max(1.0, scale), None
    return None, None


class ConstraintGraph:
    """Requirements, their clauses, items, checks, conflicts and rulings (see module doc)."""

    def __init__(self, corpus: Corpus, path: str | None = None, *, thin_margin: float = 0.02):
        self.corpus = corpus
        self.path = Path(path) if path else None
        self.thin_margin = thin_margin
        self.reqs: dict[str, Requirement] = {}
        self.checks: list[Check] = []
        self.decisions: list[Decision] = []
        self.ruled_out: list[RuledOut] = []
        if self.path and self.path.exists():
            self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self):
        d = json.loads(self.path.read_text())
        self.reqs = {r["id"]: Requirement(**r) for r in d.get("requirements", [])}
        self.checks = [Check(**c) for c in d.get("checks", [])]
        self.decisions = [Decision(**x) for x in d.get("decisions", [])]
        self.ruled_out = [RuledOut(**x) for x in d.get("ruled_out", [])]

    def save(self, path: str | None = None):
        p = Path(path) if path else self.path
        if not p:
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {"requirements": [asdict(r) for r in self.reqs.values()],
                "checks": [asdict(c) for c in self.checks],
                "decisions": [asdict(x) for x in self.decisions],
                "ruled_out": [asdict(x) for x in self.ruled_out]}
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, default=str))
        tmp.replace(p)
        return p

    # ------------------------------------------------------------------ building
    def require(self, id: str, text: str, value, document: str, clause: str, *, unit: str = "",
                subject: str = "", op: str = "", kind: str | None = None, hard: bool = True,
                applies_to=(), register: bool = True, note: str = "") -> Requirement:
        """Add (or replace) a requirement and check its citation at once. Returns it; its
        ``verdict`` / ``problems`` say whether a grader would accept the row (fix WRONG ones now:
        cite the clause that states the value, the current revision, one value)."""
        if op not in _OPS:
            raise ValueError(f"op must be one of {_OPS}")
        if kind is None:
            kind = "input" if not op and _cl.parse_numbers(str(value), mask=False) else \
                   ("rule" if not _cl.parse_numbers(str(value), mask=False) else "limit")
        r = Requirement(id, text, value, document, clause, unit=unit, subject=_subject_key(subject or ""),
                        op=op, kind=kind, hard=hard,
                        applies_to=[applies_to] if isinstance(applies_to, str) else list(applies_to),
                        register=register, note=note)
        rc = check_row(self.corpus, RegisterRow(document, clause, value, requirement=text, unit=unit, req_id=id))
        r.verdict, r.problems, r.warnings = rc.verdict, list(rc.problems), list(rc.warnings)
        r.doc_label, r.clause_labels = rc.doc_label, list(rc.clause_labels)
        self.reqs[id] = r
        self.save()
        return r

    def check(self, req: str, demand, *, item: str = "", limit=None, passed: bool | None = None,
              note: str = "") -> Check:
        """Record a design check of ``req`` (for one item). ``demand`` is your computed value in the
        requirement's unit; ``limit`` overrides the requirement's value (e.g. a limit you scaled for
        this item -- say how in ``note``); ``passed`` states the outcome of a check that is not a
        number (a rule: 'no open cut' -> passed=True once the route avoids it). Replaces an earlier
        check of the same req and item."""
        if req not in self.reqs:
            raise KeyError(f"unknown requirement {req!r}; add it with require() first")
        r = self.reqs[req]
        lim = limit if limit is not None else (r.value if r.op == "in" or r.kind == "rule" else r.limit())
        ok, margin = _evaluate(r.op or "=", demand, lim)
        if passed is not None:
            ok, margin = bool(passed), (margin if bool(passed) == ok else None)
        c = Check(req, demand, item, ok, margin, lim, note)
        self.checks = [x for x in self.checks if not (x.req == req and x.item == item)] + [c]
        self.save()
        return c

    def governs(self, winner: str, loser: str, why: str):
        """Settle a conflict: requirement ``winner`` governs ``loser`` (e.g. 'Amendment 2 revises
        criteria 3.4', 'AHJ letter is stricter', 'project criteria override the code minimum')."""
        for x in (winner, loser):
            if x not in self.reqs:
                raise KeyError(f"unknown requirement {x!r}")
        self.decisions = [d for d in self.decisions if {d.winner, d.loser} != {winner, loser}]
        self.decisions.append(Decision(winner, loser, why))
        self.save()

    def rule_out(self, document: str, clause: str, why: str):
        """Record that a normative clause does not apply (and why); coverage stops listing it."""
        self.ruled_out.append(RuledOut(document, clause, why))
        self.save()

    def remove(self, id: str):
        self.reqs.pop(id, None)
        self.checks = [c for c in self.checks if c.req != id]
        self.decisions = [d for d in self.decisions if id not in (d.winner, d.loser)]
        self.save()

    # ------------------------------------------------------------------ analysis
    def conflicts(self) -> list[tuple[Requirement, Requirement, str]]:
        """Pairs of requirements on one subject with different values and no decision between them.
        The third element suggests the stricter one for limits (the usual rule absent a project
        document that says otherwise)."""
        decided = {frozenset((d.winner, d.loser)) for d in self.decisions}
        losers = {d.loser for d in self.decisions}
        by_subj: dict[str, list[Requirement]] = {}
        for r in self.reqs.values():
            if r.subject and r.id not in losers:
                by_subj.setdefault(r.subject, []).append(r)
        out = []
        for rs in by_subj.values():
            for i, a in enumerate(rs):
                for b in rs[i + 1:]:
                    if frozenset((a.id, b.id)) in decided:
                        continue
                    la, lb = a.limit(), b.limit()
                    same = (la is not None and lb is not None and abs(la - lb) <= 1e-9 * max(1, abs(la))) \
                        or (la is None and lb is None and str(a.value).strip().lower() == str(b.value).strip().lower())
                    if same:
                        continue
                    hint = ""
                    if la is not None and lb is not None and a.op == b.op and a.op in ("<=", "<", ">=", ">"):
                        stricter = a if (la < lb) == (a.op in ("<=", "<")) else b
                        hint = f"stricter: {stricter.id} ({stricter.value})"
                    out.append((a, b, hint))
        return out

    def governing(self, subject: str) -> list[Requirement]:
        """Requirements on ``subject`` that no decision has overruled."""
        losers = {d.loser for d in self.decisions}
        k = _subject_key(subject)
        return [r for r in self.reqs.values() if r.subject == k and r.id not in losers]

    def coverage(self, **kw):
        """register_coverage over every registered requirement, minus the clauses ruled out."""
        rows = [self._row(r) for r in self.reqs.values()] + \
               [RegisterRow(x.document, x.clause) for x in self.ruled_out]
        return register_coverage(rows, self.corpus, **kw)

    def gaps(self, *, coverage: bool = True, cap_rows: int | None = None) -> "GapReport":
        """Everything that still threatens a hard constraint, most severe first."""
        g = GapReport()
        losers = {d.loser for d in self.decisions}
        for r in self.reqs.values():
            if r.verdict == "wrong":
                g.add("wrong", f"{r.id}: {r.document} {r.clause} = {r.value!s:.40}: " + "; ".join(r.problems))
        for a, b, hint in self.conflicts():
            g.add("conflict", f"{a.subject}: {a.id}={a.value} ({a.document} {a.clause}) vs {b.id}={b.value} "
                              f"({b.document} {b.clause})" + (f" -- {hint}" if hint else "")
                  + "; decide with governs(winner, loser, why)")
        by_req: dict[str, list[Check]] = {}
        for c in self.checks:
            by_req.setdefault(c.req, []).append(c)
        for c in self.checks:
            r = self.reqs.get(c.req)
            if not r or r.id in losers:
                continue
            tag = f"{c.req}{'[' + c.item + ']' if c.item else ''}"
            if c.passed is False:
                g.add("fails", f"{tag}: demand {c.demand} vs {r.op} {c.limit} {r.unit}".rstrip()
                      + (f" ({r.document} {r.clause})" if r.hard else " (soft)"))
            elif c.passed is None:
                g.add("unevaluated", f"{tag}: demand {c.demand!r} could not be compared with {c.limit!r} "
                                     f"(op {r.op or '='!r})")
            elif c.margin is not None and c.margin < self.thin_margin and r.hard:
                g.add("thin", f"{tag}: {c.margin:.1%} reserve ({c.demand} vs {c.limit}{' ' + r.unit if r.unit else ''})")
        for r in self.reqs.values():
            if r.id in losers or not r.hard or r.kind == "input":
                continue
            done = by_req.get(r.id, [])
            if not done:
                g.add("unchecked", f"{r.id}: {r.text[:70]} ({r.document} {r.clause}) has no check")
            elif r.applies_to:
                seen = {c.item for c in done}
                missing = [i for i in r.applies_to if i not in seen]
                if missing:
                    g.add("unchecked", f"{r.id}: no check for item(s) {', '.join(map(str, missing[:12]))}"
                          + (f" (+{len(missing) - 12})" if len(missing) > 12 else ""))
        for r in self.reqs.values():
            if r.id in losers and r.register:
                win = next(d for d in self.decisions if d.loser == r.id)
                g.add("note", f"{r.id} is overruled by {win.winner} ({win.why}); its row is left out of the register")
        rows = self.register_rows()
        if cap_rows and len(rows) > cap_rows:
            g.add("budget", f"{len(rows)} register rows > cap {cap_rows}: the last {len(rows) - cap_rows} are "
                            "not judged (set register=False on derived / duplicate rows)")
        if coverage:
            try:
                cov = self.coverage()
            except Exception as e:                       # coverage is advisory
                g.add("note", f"coverage not run: {e}")
            else:
                per: dict[str, int] = {}
                for o in cov:
                    per[o["document"]] = per.get(o["document"], 0) + 1
                for o in cov:
                    if per[o["document"]] <= 40:          # project documents; long standards are listed apart
                        g.add("open", f"{o['document']} {o['clause']}: {o['text'][:120]}")
                big = [f"{d} ({n})" for d, n in per.items() if n > 40]
                if big:
                    g.add("note", "long references with many open clauses (check with coverage(documents=[...])): "
                          + ", ".join(big[:8]))
        return g

    # ------------------------------------------------------------------ register
    def _row(self, r: Requirement) -> RegisterRow:
        return RegisterRow(r.document, r.clause, r.value, requirement=r.text, unit=r.unit,
                           applies_to=", ".join(map(str, r.applies_to)), req_id=r.id,
                           extra={"hard": "hard" if r.hard else "soft", "kind": r.kind})

    def register_rows(self, *, include_wrong: bool = False) -> list[RegisterRow]:
        """The register, top first: one requirement of every document (its first added), then the
        first requirement of every other clause in the order added, then requirements that re-cite
        a clause. Add requirements most-governing first: graders may read only the top ~50 rows.
        Overruled requirements, register=False ones and (unless include_wrong) rows judged wrong
        are left out."""
        losers = {d.loser for d in self.decisions}
        keep = [r for r in self.reqs.values() if r.register and r.id not in losers
                and (include_wrong or r.verdict != "wrong")]
        heads, firsts, rest = [], [], []
        docs, clauses = set(), set()
        for r in keep:
            doc = r.doc_label or r.document.strip().lower()
            k = (doc, _cl.key(_cl.normalise_citation(str(r.clause))))
            if doc not in docs:
                heads.append(r)
            elif k not in clauses:
                firsts.append(r)
            else:
                rest.append(r)
            docs.add(doc)
            clauses.add(k)
        return [self._row(r) for r in heads + firsts + rest]

    # ------------------------------------------------------------------ display
    def format(self, limit: int = 200) -> str:
        n_chk = len(self.checks)
        fails = sum(1 for c in self.checks if c.passed is False)
        out = [f"constraint graph: {len(self.reqs)} requirements "
               f"({sum(r.hard for r in self.reqs.values())} hard), {n_chk} checks ({fails} failing), "
               f"{len(self.decisions)} decisions, {len(self.ruled_out)} clauses ruled out"]
        for r in list(self.reqs.values())[:limit]:
            cs = [c for c in self.checks if c.req == r.id]
            st = "-" if not cs else ("FAIL" if any(c.passed is False for c in cs) else f"{len(cs)} ok")
            out.append(f"  {r.id:<16} {r.verdict.upper():7s} {('H' if r.hard else 'S')} {r.op or '':2s} "
                       f"{str(r.value)[:18]:18s} {r.document[:28]:28s} {str(r.clause)[:14]:14s} checks {st}")
        return "\n".join(out)

    __str__ = format


class GapReport(list):
    """gaps() result: (kind, message) pairs, most severe kinds first."""
    ORDER = ("wrong", "conflict", "fails", "unevaluated", "unchecked", "thin", "budget", "open", "note")
    HELP = {
        "wrong": "rows a grader would judge wrong (fix the citation / value; one wrong row costs precision)",
        "conflict": "documents disagree on a value; decide which governs",
        "fails": "the design violates a requirement",
        "unevaluated": "checks that could not be compared (units / types)",
        "unchecked": "hard requirements or items without a design check",
        "thin": "checks passing with almost no reserve (re-derive them)",
        "budget": "register row cap",
        "open": "normative clauses of project documents no requirement cites (register or rule_out)",
        "note": "notes",
    }

    def add(self, kind: str, msg: str):
        self.append((kind, msg))

    def n(self, kind: str) -> int:
        return sum(1 for k, _ in self if k == kind)

    def format(self, per_kind: int = 30) -> str:
        if not self:
            return "gaps: none -- every requirement cited correctly, decided, checked and passing"
        out = ["gaps: " + ", ".join(f"{k} {self.n(k)}" for k in self.ORDER if self.n(k))]
        for k in self.ORDER:
            items = [m for kk, m in self if kk == k]
            if not items:
                continue
            out.append(f"== {k.upper()} ({len(items)}): {self.HELP[k]}")
            out += [f"  {m}" for m in items[:per_kind]]
            if len(items) > per_kind:
                out.append(f"  ... {len(items) - per_kind} more")
        return "\n".join(out)

    __str__ = format
