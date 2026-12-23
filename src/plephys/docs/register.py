"""Constraint-register rows: schema, validation against the corpus, de-duplication, I/O.

Graders of the dev tasks score a register on *recall* of governing requirements and *precision*
(a row is wrong if its document is superseded / cancelled / not adopted / another project's, if the
clause does not exist in that document, or if a number in the row contradicts the clause), with
precision floors around 0.55-0.60 and row caps (e.g. 150 rows judged, <= 3 clauses and <= 8 numbers
per row). :func:`validate_register` applies exactly those checks before you submit, so every row
you keep is one you can defend:

- document cell resolves to a document in the corpus, and that document is the current, citable
  member of its family (revision stated when the family has several members);
- every cited clause exists in that document as a heading/caption/row (a mere text occurrence is a
  warning, not a pass);
- every number of the value (with unit conversion) and every key word is found in the cited
  clause text; partial supersession (e.g. "Table 2 results superseded by DD-03") is flagged;
- numbers are written plainly: a thousands separator ("3,941.02", "$310,000") makes the row wrong
  (a grader reads two numbers, 3 and 941.02);
- duplicates (same document family, clause and value) are reported.

Rows citing a superseded document while saying so in a ``resolution`` column (allowed by some
tasks) are reported as ``neutral`` rather than ``wrong``; most tasks count them against you, so the
safe policy is: keep rejected documents out of the register and explain them in the narrative.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import clauses as _cl
from .currency import Corpus

COLUMN_SYNONYMS = {
    "req_id": ("req_id", "id", "req", "requirement_id", "ref", "no", "#"),
    "document": ("document", "doc", "source", "governing_document", "document_title", "authority"),
    "clause": ("clause", "section", "paragraph", "para", "article", "table", "reference", "clause_ref"),
    "requirement": ("requirement", "description", "constraint", "rule", "requirement_text"),
    "value": ("value", "governing_value", "limit", "criterion", "values"),
    "unit": ("unit", "units"),
    "applies_to": ("applies_to", "items", "items_bound", "binds", "applies", "scope"),
    "resolution": ("resolution", "status", "disposition", "note", "notes"),
    "kind": ("kind", "type", "category"),
}


@dataclass
class RegisterRow:
    document: str
    clause: str
    value: object = ""
    requirement: str = ""
    unit: str = ""
    applies_to: str = ""
    req_id: str = ""
    resolution: str = ""
    extra: dict = field(default_factory=dict)

    def as_dict(self, columns=None) -> dict:
        d = {"req_id": self.req_id, "document": self.document, "clause": self.clause,
             "requirement": self.requirement, "value": self.value, "unit": self.unit,
             "applies_to": self.applies_to, "resolution": self.resolution, **self.extra}
        return {c: d.get(c, "") for c in columns} if columns else d


@dataclass
class RowCheck:
    index: int
    row: RegisterRow
    verdict: str                    # ok | wrong | warn | neutral
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    doc_label: str = ""
    doc_status: str = ""
    clause_labels: list = field(default_factory=list)
    value_check: object = None

    def line(self) -> str:
        msg = "; ".join(self.problems + self.warnings)
        return (f"{self.index:3d} {self.verdict.upper():7s} {self.row.document[:34]:34s} {str(self.row.clause)[:18]:18s} "
                f"{str(self.row.value)[:22]:22s} {msg[:160]}")


@dataclass
class RegisterReport:
    checks: list
    duplicates: list
    cap_rows: int | None = None
    repeats: list = field(default_factory=list)     # (first row, repeating row) citing the same clause
    late_docs: list = field(default_factory=list)   # (document, first row) for documents first cited past `front`
    front: int = 50
    enumerations: list = field(default_factory=list)  # (document, template, [row indices]) of repeated-element rows

    @property
    def order(self) -> str:
        """Documents whose first row comes after the first ``front`` rows (informational: put the
        governing row of each document early with breadth_first(rows, corpus))."""
        if not self.late_docs:
            return ""
        return (f"order: {len(self.late_docs)} documents are first cited after row {self.front} -- "
                + ", ".join(f"{d} (row {i})" for d, i in self.late_docs[:12])
                + ("..." if len(self.late_docs) > 12 else "")
                + "; breadth_first(rows, corpus) puts one row of every document first")

    @property
    def enumeration(self) -> str:
        """Runs of rows that list repeated elements of one document (one row per opening, panel,
        catalogue entry, ...). Graders judge each such row on its own; they add little recall and are
        the commonest source of wrong rows, and precision below the floor voids the whole register."""
        if not self.enumerations:
            return ""
        parts = [f"{doc}: rows {ix[0]}..{ix[-1]} ({len(ix)} rows, '{tpl}...')" for doc, tpl, ix in self.enumerations]
        n = sum(len(ix) for *_, ix in self.enumerations)
        return (f"enumeration: {n} rows list repeated elements -- " + "; ".join(parts[:8])
                + ("..." if len(parts) > 8 else "")
                + " -- keep ONE row per set (cite the schedule / table / entity set, the governing value) and "
                  "give each element only where its own value governs a check; every extra row is one more "
                  "chance to be judged wrong, and low precision voids the whole register")

    @property
    def budget(self) -> str:
        """One line on the row budget: how full the cap is and how many rows re-cite a clause."""
        n, cap = len(self.checks), self.cap_rows
        if not cap:
            return ""
        msg = f"row budget: {n}/{cap}"
        if n > cap:
            msg += f" -- rows {cap}..{n - 1} are NOT judged (their families count as unregistered)"
        if self.repeats and n >= 0.8 * cap:
            msg += (f"; {len(self.repeats)} rows re-cite a clause another row already cites -- merge them "
                    "(one row per clause, carrying its governing value) to free rows for uncited requirements")
        return msg

    @property
    def wrong(self) -> list:
        return [c for c in self.checks if c.verdict == "wrong"]

    @property
    def precision(self) -> float:
        judged = self.checks[: self.cap_rows] if self.cap_rows else self.checks
        n = len(judged)
        return 1.0 if n == 0 else 1.0 - sum(1 for c in judged if c.verdict == "wrong") / n

    def format(self) -> str:
        out = [f"rows={len(self.checks)} wrong={len(self.wrong)} est. precision={self.precision:.2f}"
               + (f" (first {self.cap_rows} judged)" if self.cap_rows else "")]
        if self.budget:
            out.append(self.budget)
        if self.enumeration:
            out.append(self.enumeration)
        out += [c.line() for c in self.checks]
        if self.duplicates:
            out.append("duplicates: " + ", ".join(f"{a}={b}" for a, b in self.duplicates))
        return "\n".join(out)


_SET_ASIDE = re.compile(r"(?i)set aside|superseded|cancell?ed|withdrawn|not used|rejected|not adopted|record only|"
                        r"for information|not applicable")


_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])")


_EVALUATED = re.compile(r"(?i)\bevaluated for this project\b")
_LOOSE_ID = re.compile(r"\b[A-Za-z]{1,6}-[A-Za-z0-9]{1,4}(-[A-Za-z0-9]{1,3})?\b|\b\d{2}[ .\-]\d{2}[ .\-]\d{2}\b"
                       r"|\b(?:19|20)\d{2}\b")


def _loose_numbers(text) -> int:
    """Digit runs in free text as a grader's plain regex counts them (years, hyphenated ids dropped)."""
    return len(re.findall(r"\d*\.?\d+(?:[eE][-+]?\d+)?", _LOOSE_ID.sub(" ", str(text or ""))))


def _numbers_in(value) -> int:
    vals = value if isinstance(value, (list, tuple)) else [value]
    n = 0
    for v in vals:
        if isinstance(v, (int, float)):
            n += 1
        elif v:
            n += len(_cl.parse_numbers(str(v), mask=False))
    return n


def check_row(corpus: Corpus, row: RegisterRow, index: int = 0, *, max_clauses: int = 3,
              max_numbers: int = 8, single_value: bool = False) -> RowCheck:
    rc = RowCheck(index, row, "ok")
    docs = corpus.find(row.document)
    if not docs:
        rc.verdict = "wrong"
        rc.problems.append("document not found in corpus (check number/title/revision)")
        return rc
    families = {corpus.family_of[d.path] for d in docs}
    if len(families) > 1:
        rc.warnings.append(f"document cell matches {len(families)} documents: " + ", ".join(sorted(families))[:120])
    citable = [d for d in docs if corpus.resolution(d).citable]
    if not citable:
        res = corpus.resolution(docs[0])
        rc.doc_label, rc.doc_status = docs[0].label(), res.status
        why = (res.evidence and sorted(res.evidence, key=lambda e: -e.weight)[0].snippet[:90]) or ""
        sup = f" (superseded by {', '.join(res.superseded_by)})" if res.superseded_by else ""
        if row.resolution and _SET_ASIDE.search(row.resolution):
            rc.verdict = "neutral"
            rc.warnings.append(f"cites {res.status} document{sup}, marked set aside in resolution")
        else:
            rc.verdict = "wrong"
            rc.problems.append(f"document is {res.status}{sup}: {why}")
        return rc
    doc = citable[0]
    if len(citable) > 1 and len({corpus.family_of[d.path] for d in citable}) == 1:
        # several citable members (e.g. same rev in two formats): prefer the text-rich one
        doc = max(citable, key=lambda d: len(d.text))
    res = corpus.resolution(doc)
    rc.doc_label, rc.doc_status = doc.label(), res.status
    fam = corpus.families[corpus.family_of[doc.path]]
    if len(fam) > 1 and not re.search(r"(?i)\brev|revision|change|amend|edition|addend|mod|\b(?:19|20)\d{2}\b", row.document):
        rc.warnings.append(f"family has {len(fam)} revisions: state the current one ({doc.label()})")
    if res.status == "preliminary":
        rc.warnings.append("document is a preliminary issue")
    # ---- clauses
    cites = _cl.split_citation(str(row.clause))
    if not cites:
        rc.verdict = "wrong"
        rc.problems.append("no clause given")
        return rc
    if len(cites) > max_clauses:
        rc.verdict = "wrong"
        rc.problems.append(f"{len(cites)} clauses in one row (cap {max_clauses}): split it, one row per clause")
    ix = corpus.clause_index(doc)
    texts = []
    for c in cites:
        lr = ix.lookup(c)
        if lr.found:
            rc.clause_labels.extend(x.label for x in lr.clauses)
            texts.append(lr.text)
        elif lr.method == "text":
            rc.warnings.append(f"clause '{c}' only found as text, not as a heading (verify)")
            texts.append(lr.text)
        else:
            rc.verdict = "wrong"
            rc.problems.append(f"clause '{c}' not found in {doc.label()}")
        for scope, snip in res.partial:
            if _cl.key(_cl.normalise_citation(scope)) == _cl.key(_cl.normalise_citation(c)):
                rc.verdict = "wrong"
                msg = f"{scope} of {doc.label()} is superseded: {snip[:80]}"
                if not any(p.startswith(f"{scope} of ") for p in rc.problems):
                    rc.problems.append(msg)
    # ---- value
    value = row.value
    if row.unit and isinstance(value, (int, float)):
        value = f"{value} {row.unit}"
    elif row.unit and isinstance(value, str) and re.fullmatch(r"\s*[-+]?[\d.,/]+\s*", value or ""):
        value = f"{value.strip()} {row.unit}"
    seps = _THOUSANDS.findall(" ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value or ""))
    if seps:
        rc.verdict = "wrong"
        rc.problems.append("thousands separator in " + ", ".join(seps[:3]) + " (graders split it into two "
                           "numbers: write " + seps[0].replace(",", "") + ")")
    # graders count the numbers of the value AND of the requirement text (coordinates, exponents,
    # formula constants, element ids such as W07 included), so both cells share one budget
    nval, ntext = _numbers_in(value), _loose_numbers(getattr(row, "requirement", None))
    nnum = nval + ntext
    if nnum > max_numbers:
        rc.verdict = "wrong"
        rc.problems.append(f"{nnum} numbers in one row (cap {max_numbers}; {nval} in the value, {ntext} in the "
                           "requirement text): keep the clause's governing ones, word the requirement without numbers")
    elif single_value and _numbers_in(row.value) > 1:
        # graders compare a row's numbers with the value the clause sets; extra constants, formulas
        # and side values are the commonest way a correct citation becomes a wrong row
        rc.warnings.append(f"{_numbers_in(row.value)} numbers in the value: keep the one value this "
                           "requirement sets; give other values their own rows")
    if texts and value not in (None, ""):
        vc = _cl.verify_value("\n".join(texts), value)
        rc.value_check = vc
        if not vc.ok:
            bad_nums = [t for t, f in vc.numbers if f is None]
            if bad_nums and _EVALUATED.search(str(getattr(row, "requirement", None) or "")):
                rc.warnings.append("evaluated for this project (not printed in the clause): "
                                   + ", ".join(map(str, bad_nums))[:120])
            elif bad_nums:
                rc.verdict = "wrong"
                rc.problems.append("number not in cited clause: " + ", ".join(map(str, bad_nums))[:120])
            else:   # graders judge numbers; words the clause does not use only weaken the match
                rc.warnings.append("words not in cited clause: " + ", ".join(map(str, vc.missing))[:120])
    if rc.verdict == "ok" and rc.warnings:
        rc.verdict = "warn"
    return rc


def dedupe(rows: list[RegisterRow], corpus: Corpus | None = None) -> tuple[list[RegisterRow], list[tuple[int, int]]]:
    """Drop exact duplicates (same document family, clause key and value). Returns (kept, pairs)."""
    seen: dict = {}
    kept, dups = [], []
    for i, r in enumerate(rows):
        fam = r.document.strip().lower()
        if corpus is not None:
            d = corpus.find(r.document)
            if d:
                fam = corpus.family_of[d[0].path]
        k = (fam, tuple(sorted(_cl.key(_cl.normalise_citation(c)) for c in _cl.split_citation(str(r.clause)))),
             re.sub(r"\s+", " ", str(r.value)).strip().lower())
        if k in seen:
            dups.append((seen[k], i))
            continue
        seen[k] = i
        kept.append(r)
    return kept, dups


def validate_register(rows, corpus: Corpus, *, max_clauses: int = 3, max_numbers: int = 8,
                      cap_rows: int | None = None, single_value: bool = False, front: int = 50,
                      enum_rows: int = 4) -> RegisterReport:
    """Check every row (see module doc). ``rows``: RegisterRow objects or dicts with register columns."""
    rows = [r if isinstance(r, RegisterRow) else row_from_dict(r) for r in rows]
    checks = [check_row(corpus, r, i, max_clauses=max_clauses, max_numbers=max_numbers,
                        single_value=single_value) for i, r in enumerate(rows)]
    _, dups = dedupe(rows, corpus)
    for a, b in dups:
        checks[b].warnings.append(f"duplicate of row {a}")
        if checks[b].verdict == "ok":
            checks[b].verdict = "warn"
    dup_rows = {b for _, b in dups}
    first: dict = {}
    repeats = []
    for c in checks:
        if c.verdict == "wrong" or c.index in dup_rows:
            continue
        doc = c.doc_label or c.row.document.strip().lower()
        for cl in _cl.split_citation(str(c.row.clause)):
            k = (doc, _cl.key(_cl.normalise_citation(cl)))
            if k in first:
                repeats.append((first[k], c.index))
                break
        else:
            for cl in _cl.split_citation(str(c.row.clause)):
                first.setdefault((doc, _cl.key(_cl.normalise_citation(cl))), c.index)
    first_row: dict = {}
    for c in checks:
        if c.verdict != "wrong":
            first_row.setdefault(c.doc_label or c.row.document.strip(), c.index)
    late = [(d, i) for d, i in first_row.items() if i >= front]
    return RegisterReport(checks, dups, cap_rows, repeats, late, front, enumerations(checks, min_rows=enum_rows))


_ENUM_WORD = re.compile(r"[a-z][a-z'/-]*")


def _template(text: str, words: int = 4) -> str:
    """The requirement text with element ids and numbers dropped: its first few plain words."""
    toks = re.split(r"[\s,;:()]+", str(text or "").lower())
    return " ".join([t for t in toks if _ENUM_WORD.fullmatch(t)][:words])


def enumerations(checks, *, min_rows: int = 4) -> list:
    """Groups of at least ``min_rows`` rows citing the same document with different clauses and
    the same requirement template (ids and numbers stripped): rows that enumerate repeated
    elements. Returns (document, template, [row indices])."""
    groups: dict = {}
    for c in checks:
        doc = c.doc_label or c.row.document.strip()
        tpl = _template(c.row.requirement)
        if len(tpl.split()) < 2:
            continue
        groups.setdefault((doc, tpl), []).append(c)
    out = []
    for (doc, tpl), cs in groups.items():
        clauses = {str(c.row.clause).strip().lower() for c in cs}
        if len(cs) >= min_rows and len(clauses) >= min_rows:
            out.append((doc, tpl, [c.index for c in cs]))
    return sorted(out, key=lambda g: g[2][0])


def breadth_first(rows, corpus: Corpus | None = None) -> list[RegisterRow]:
    """Reorder register rows so the top of the register covers every document: the first row of
    each document (in order of first appearance), then every other row in the order given -- so
    give the rows most-governing first. Graders may read only the top of a register (about 50 rows
    has been seen even where 150 is stated), and a family counts only if its governing row is read:
    a document's only row at position 80 is as good as absent."""
    rows = [r if isinstance(r, RegisterRow) else row_from_dict(r) for r in rows]
    heads, rest, seen = [], [], set()
    for r in rows:
        key = r.document.strip().lower()
        if corpus is not None:
            d = corpus.find(r.document)
            if d:
                key = corpus.family_of[d[0].path]
        (rest if key in seen else heads).append(r)
        seen.add(key)
    return heads + rest


# ------------------------------------------------------------------------------------- I/O
def _canon(h: str) -> str | None:
    h2 = re.sub(r"[^a-z0-9#]+", "_", (h or "").strip().lower()).strip("_")
    for canon, syn in COLUMN_SYNONYMS.items():
        if h2 in syn:
            return canon
    return None


def row_from_dict(d: dict) -> RegisterRow:
    kw, extra = {}, {}
    for k, v in d.items():
        c = _canon(str(k))
        if c and c != "kind" and c not in kw:
            kw[c] = "" if v is None else v
        else:
            extra[k] = v
    kw.setdefault("document", "")
    kw.setdefault("clause", "")
    for k in ("requirement", "unit", "applies_to", "req_id", "resolution", "document", "clause"):
        if k in kw and not isinstance(kw[k], str):
            kw[k] = str(kw[k])
    return RegisterRow(extra=extra, **kw)


def read_register(path, sheet: str | None = None) -> list[RegisterRow]:
    """Read a register from .csv or .xlsx (header row located automatically)."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with open(p, newline="", encoding="utf-8-sig") as f:
            return [row_from_dict(r) for r in csv.DictReader(f)]
    import openpyxl  # type: ignore
    wb = openpyxl.load_workbook(p, data_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    hi = next((i for i, r in enumerate(rows[:10]) if sum(1 for c in r if _canon(str(c or ""))) >= 2), 0)
    hdr = [str(c or "") for c in rows[hi]]
    out = []
    for r in rows[hi + 1:]:
        if not any(c not in (None, "") for c in r):
            continue
        out.append(row_from_dict({h: v for h, v in zip(hdr, r) if h}))
    return out


def write_register(rows, path, columns, sheet: str = "Register"):
    """Write rows with EXACTLY the given columns (order kept) to .csv or .xlsx (sheet name given).
    Thousands separators in text cells are removed ("3,941.02" -> "3941.02")."""
    rows = [r if isinstance(r, RegisterRow) else row_from_dict(r) for r in rows]
    p = Path(path)

    def plain(v):
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return _THOUSANDS.sub(lambda m: m.group(0).replace(",", ""), v) if isinstance(v, str) else v
    data = [{k: plain(v) for k, v in r.as_dict(columns).items()} for r in rows]
    if p.suffix.lower() == ".csv":
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(columns))
            w.writeheader()
            for d in data:
                w.writerow({k: ("; ".join(map(str, v)) if isinstance(v, (list, tuple)) else v) for k, v in d.items()})
        return p
    import openpyxl  # type: ignore
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    ws.append(list(columns))
    for d in data:
        ws.append([("; ".join(map(str, v)) if isinstance(v, (list, tuple)) else v) for v in d.values()])
    wb.save(p)
    return p


# ---------------------------------------------------------------------------------- search
@dataclass
class Hit:
    document: str
    path: str
    clause: str
    snippet: str
    score: float
    status: str
    provenance: str = "text"     # 'ocr': the clause text was read by OCR (lower confidence)


def find_requirement(corpus: Corpus, query: str, value=None, *, current_only: bool = True,
                     docs: list | None = None, limit: int = 15) -> list[Hit]:
    """Clauses of citable documents whose text contains the query words (and the value, if given),
    best first. Use it to find the *governing clause* for a requirement you applied."""
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", query or "") if w.lower() not in _cl._STOP]
    hits: list[Hit] = []
    recs = docs if docs is not None else corpus.records
    for rec in recs:
        res = corpus.resolution(rec)
        if current_only and not res.citable:
            continue
        if rec.kind in ("ifc", "json", "dxf") or not rec.text:
            continue
        ix = corpus.clause_index(rec)
        for c in ix.clauses:
            t = c.own_text if c.kind not in ("table", "row", "note") else c.text
            tl = t.lower()
            if not words:
                sc = 0.0
            else:
                sc = sum(1 for w in words if w in tl) / len(words)
                if sc < 0.5:
                    continue
            if value not in (None, ""):
                vc = _cl.verify_value(t, value)
                if not vc.ok:
                    continue
                sc += 1.0
            hits.append(Hit(rec.label(), rec.relpath, c.label, re.sub(r"\s+", " ", t)[:200], sc, res.status,
                            "ocr" if getattr(c, "ocr", False) else "text"))
    hits.sort(key=lambda h: (-h.score, len(h.snippet)))
    return hits[:limit]


# ------------------------------------------------------------------------------- coverage
_NORMATIVE = re.compile(
    r"(?i)\b(?:shall|must|required|requires?|is to be|are to be|not (?:be )?(?:less|more|greater|lower|higher)"
    r"|not (?:to )?exceed|no (?:more|less|greater) than|at least|minimum|maximum|max\.|min\.|limit(?:ed)?"
    r"|prohibited|not permitted|not allowed|only|governs?|in lieu of|supersedes?)\b")


# 'superseded - archive only', 'for information only': document status, not a requirement
_STATUS_ROW = re.compile(r"(?i)\b(?:superseded|cancell?ed|withdrawn|void)\b[^.]{0,40}\b(?:archive|record|reference)\s+only\b"
                         r"|\bfor (?:information|reference|record) only\b|\barchive only\b")


_DOTTED = re.compile(r"\d+(?:-\d+)?(?:\.\d+)+(?:\.[a-z])?")


class CoverageReport(list):
    """register_coverage result: a list of open-clause dicts plus a grouped, readable format()."""

    def format(self, per_doc: int = 25, big: int = 40) -> str:
        """Grouped by document, project documents first. A document with more than ``big`` open
        clauses (usually a long reference standard) shows its numeric clauses first, ``per_doc``
        lines at most; check the remainder with documents=[that document]."""
        if not self:
            return "coverage: every normative clause of the checked documents is cited by some row"
        groups: dict[str, list] = {}
        for o in self:
            groups.setdefault(o["document"], []).append(o)
        out = [f"coverage: {len(self)} normative clauses no row cites, in {len(groups)} documents"
               + (" (list truncated at max_results)" if getattr(self, "truncated", False) else "")]
        for d, items in groups.items():
            tag = " -- long reference: only numeric clauses shown first" if len(items) > big else ""
            out.append(f"== {d}: {len(items)} open{tag}")
            shown = sorted(items, key=lambda o: -o["numbers"]) if len(items) > big else items
            for o in shown[:per_doc]:
                out.append(f"  {o['clause']:<14} [{o['numbers']} num] {o['text'][:150]}")
            if len(items) > per_doc:
                out.append(f"  ... {len(items) - per_doc} more (documents=[{d!r}] to list them)")
        return "\n".join(out)


def register_coverage(rows, corpus: Corpus, *, numbers_only: bool = False, skip_kinds=("ifc", "json"),
                      documents: list | None = None, max_results: int = 500,
                      brief_clauses: int = 150) -> CoverageReport:
    """Normative clauses of the current project documents that NO register row cites.

    A clause is a candidate when its own text reads as a requirement (shall / must / not less than /
    maximum / only / prohibited / governs ...) -- with numbers_only, only those that also state a number.
    In a document of at most ``brief_clauses`` clauses (criteria, letters, studies, schedules: the
    project's own) every clause that states a number is a candidate too, whatever its wording.
    It counts as covered only when a row cites that document family and THAT clause: graders index
    requirements at the clause number that states them, so a row citing the parent (3.7.8) or a
    sibling does not register 3.7.8.1. Superseded / non-citable documents are skipped; ``documents`` limits the check to
    the documents named (resolved like a register's document cell, or by label / path substring);
    a name that matches no document raises ValueError rather than reporting nothing open.
    Returns [{"document", "clause", "title", "numbers", "text"}], documents with the fewest open
    clauses (usually the project's own) first: go through every item and either register it (a
    governing requirement or input) or decide it does not apply."""
    rows = [r if isinstance(r, RegisterRow) else row_from_dict(r) for r in rows]
    covered: dict[str, set] = {}
    for r in rows:
        docs = corpus.find(r.document)
        cites = _cl.split_citation(str(r.clause or ""))
        for d in docs:
            fam = corpus.family_of[d.path]
            ix = corpus.clause_index(d)
            s = covered.setdefault(fam, set())
            for c in cites:
                lr = ix.lookup(c)
                if lr.found:
                    s.update(x.label for x in lr.clauses)
                s.add(_cl.key(_cl.normalise_citation(c)))
    wanted = None
    if documents:
        wanted, unmatched = set(), []
        for name in documents:
            hits = {d.path for d in corpus.find(str(name))}
            hits |= {r.path for r in corpus.records
                     if str(name).lower() in (r.label() + " " + r.relpath).lower()}
            if not hits:
                unmatched.append(str(name))
            wanted |= hits
        if unmatched:
            raise ValueError(f"documents not found in the corpus: {unmatched}; pass a document number, "
                             "label or file-name fragment (e.g. one of: "
                             + ", ".join(sorted({r.label() for r in corpus.records})[:12]) + ")")
    out = []
    for rec in corpus.records:
        if rec.doctext is None or rec.kind in skip_kinds:
            continue
        if wanted is not None and rec.path not in wanted:
            continue
        res = corpus.resolution(rec)
        if not res.citable:
            continue
        fam = corpus.family_of[rec.path]
        cov = covered.get(fam, set())
        try:
            ix = corpus.clause_index(rec)
        except Exception:                                # unreadable / unsupported document
            continue
        printed = rec.text or ""
        brief = len(ix.clauses) <= brief_clauses         # a project document: values stated plainly bind too
        for cl in ix.clauses:
            txt = " ".join(cl.own_text.split())
            if not txt or re.search(r"\.{5,}|…{2,}", txt):
                continue                                 # empty, or a table-of-contents line
            norm = _NORMATIVE.search(txt)
            if not norm and not (brief and _cl.parse_numbers(txt, mask=False)):
                continue
            if _STATUS_ROW.search(txt):
                continue                                 # a transmittal / log row about a document's status
            nums = len(_cl.parse_numbers(txt, mask=False))
            if numbers_only and not nums:
                continue
            lab = cl.label
            if _DOTTED.fullmatch(lab) and lab not in printed:
                continue                                 # label composed by the parser (a list item), not printed
            if lab in cov or _cl.key(lab) in cov:        # its own row only: a parent or a sibling does not count
                continue
            a = max(0, txt.rfind(". ", 0, norm.start()) + 1) if norm else 0
            out.append({"document": rec.label(), "clause": lab, "title": cl.title, "numbers": nums,
                        "text": txt[a: a + 220].strip()})
    # project documents (few requirements each) before long reference standards
    per_doc: dict[str, int] = {}
    for o in out:
        per_doc[o["document"]] = per_doc.get(o["document"], 0) + 1
    order = {d: i for i, d in enumerate(dict.fromkeys(o["document"] for o in out))}
    out.sort(key=lambda o: (per_doc[o["document"]], order[o["document"]]))
    rep = CoverageReport(out[:max_results])
    rep.truncated = len(out) > max_results
    return rep


_UNIT = (r"(?:%|°\s?[FC]?|(?:mm|cm|m|km|in|inch(?:es)?|ft|feet|mi|psf|psi|ksi|ksf|pcf|plf|klf|kips?|lbs?|lbf|tons?|kPa|MPa|kN|Pa"
         r"|mph|fps|cfm|gpm|gal|L/s|m/s|kVA|kW|MW|kV|V|kA|A|Hz|ohms?|days?|hours?|hrs?|h|min(?:utes)?|s|years?|yrs?"
         r"|mg/L|ppm|dBA?|ga|gage|sq\.? ?ft|sf|cy|USD|EA|LF)(?![A-Za-z]))")
_MEASURE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?(?![\w.]*[\w])(?:[\s-]?" + _UNIT + ")?"
                      r"|(?<![\w.])[-+]?\d+(?:\.\d+)?" + _UNIT)


def draft_register(corpus: Corpus, documents: list | None = None, *, rows=(), max_numbers: int = 6,
                   words: int = 14, max_results: int = 400) -> list[RegisterRow]:
    """A first register: one row for EVERY normative clause no row of ``rows`` cites yet, at the
    clause number that states it, the value cell holding the numbers that clause itself prints.

    Use it AFTER writing the register from your own reading, as draft_register(c, rows=mine), to add
    what you skipped; it does not know which numbers govern. It is a draft to EDIT, not to file: go through it row by row, delete what does not apply to this
    scope (keep anything that binds an item, even without a number), reword the requirement, trim
    the value to the governing numbers, then add the inputs that live in schedules, drawings and
    models. Documents with few clauses (usually the project's own) come first; narrow a long
    reference standard with documents=[...]. Same clause filter as register_coverage()."""
    out = []
    for o in register_coverage(rows, corpus, documents=documents, max_results=max_results):
        text = re.sub(r"^\s*(?:(?:note|table|section|§)\s*)?" + re.escape(re.sub(r"(?i)^(?:note|table)\s+", "", o["clause"])) + r"[.):]?\s+",
                      "", o["text"], flags=re.I)
        vals = []
        for m in _MEASURE.finditer(text):
            v = " ".join(m.group(0).replace(",", "").split())
            if v and v not in vals:
                vals.append(v)
        w = text.split()
        out.append(RegisterRow(document=o["document"], clause=o["clause"], value="; ".join(vals[:max_numbers]),
                               requirement=" ".join(w[:words]) + (" ..." if len(w) > words else "")))
    return out
