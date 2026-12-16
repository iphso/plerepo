"""Split documents into numbered clauses, look a citation up, and check a cited value is in it.

Numbering systems recognised (all from the dev-task corpus):

=========================  =================================================================
UFC / DoD                  ``3-2.7.1``, ``1-3.1``, ``B-2.1`` (label alone on a line, title on the next)
decimal                    ``4.6 Raceway fill.``, ``1.3.1 Title``, ``2. Occupancy``, inline
                           ``4.1 Copper only. 4.2 Insulation: ...`` (accepted only as the next sibling)
CSI / UFGS spec            ``PART 1 GENERAL``, ``1.2 REFERENCES``, ``A.``, ``1.``, ``a.``, ``(1)``, ``(a)``
                           -> labels ``1.2.A.1``; a citation ``3.4(b)`` or ``3.4.B`` matches ``3.4.B``
CFR / eCFR                 ``§ 1926.451``, ``(a)``, ``(1)``, ``(i)``, ``(A)`` -> ``1926.451(a)(1)(i)``,
                           inline markers after a full stop; (i)/(v)/(x) roman-vs-letter resolved by context
captions                   ``Table 2-1``, ``Table 1 —``, ``Figure 5-10``, ``Table E-1``
notes / items              ``Note 3``, ``NOTE 3:``, ``General note 4``, xlsx ``Notes | 5 | text``,
                           ``ITEM 02-1``, ``APPENDIX A``, ``CHAPTER 3``
table rows                 first cell label-like (``C1``, ``4.2``, ``W01``) in docx/xlsx/markdown tables
=========================  =================================================================

A clause's ``text`` runs to the next clause that is not its descendant (so ``4.6`` includes
``4.6.1``); ``own_text`` stops at the next clause of any level. Table-of-contents lines (dot
leaders) are skipped.

Value checks (:func:`verify_value`) compare numbers after unit normalisation (pint via
:mod:`plephys.units` when available) with a tolerance set by the precision printed in the
document, so ``36 C`` matches a cited ``97 F`` and ``4,000 psf`` matches ``4 ksf``.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from fractions import Fraction

from . import ids as _ids

# ------------------------------------------------------------------------------- data model


@dataclass
class Clause:
    label: str
    kind: str            # decimal | ufc | part | cfr_section | outline | table | figure | note | appendix | item | row
    title: str
    start: int
    end: int             # end of own text
    depth: int
    page: int | None = None
    full_end: int = 0    # end including descendants
    _src: str = field(default="", repr=False)
    ocr: bool = False    # text read by OCR from a scanned page/image: lower confidence, check the image

    @property
    def own_text(self) -> str:
        return self._src[self.start:self.end]

    @property
    def text(self) -> str:
        return self._src[self.start:max(self.end, self.full_end)]

    def __repr__(self):
        return f"<Clause {self.label!r} {self.kind} p{self.page}: {self.title[:50]!r}>"


def key(label: str) -> str:
    """Comparison key: case-folded, '(x)' -> '.x', separators unified ('3.4(b)' == '3.4.B')."""
    s = (label or "").strip().lower()
    s = s.replace("§", "").replace("–", "-").replace("—", "-")
    s = re.sub(r"\(([^()]{1,6})\)", r".\1", s)
    s = re.sub(r"\s*\.\s*", ".", s)
    s = re.sub(r"\s+", " ", s).strip(" .:")
    s = re.sub(r"^(table|figure|note|appendix|chapter|item|annex|part)\s*\.?\s*", r"\1 ", s)
    return s.replace("..", ".")


# ------------------------------------------------------------------------------- patterns
_TOC = re.compile(r"\.{5,}|(?:\s\.){5,}|…{2,}")
_MD = re.compile(r"^#{1,6}\s*")
_PART = re.compile(r"^PART\s+(\d{1,2})\b[\s\-–—:]*(.*)$")
_SECTION = re.compile(r"^SECTION\s+(\d{2}\s\d{2}\s\d{2}(?:\.\d{2}\s\d{2})?)\b")
_CFR_SEC = re.compile(r"^§+\s*(\d{1,4}\.\d{1,4}[a-z]?(?:-\d+)?)\s*(.*)$")
_UFC = re.compile(r"^((?:[A-H]-)?\d{1,2}-\d{1,3}(?:\.\d{1,3}){0,5})\.?(?:\s+(.*))?$")
_DEC = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){1,5})\.?(?:\s+(.*))?$")
_INT = re.compile(r"^(\d{1,2})\.?\s+([A-Z][^\n]*)$")
_CAPTION = re.compile(r"^(Table|TABLE|Figure|FIGURE|Fig\.|Exhibit|EXHIBIT)\s+([A-Z]{0,2}-?\d+(?:[-.]\d+)*[a-z]?|[A-Z])\b[\s.:\-–—]*(.*)$")
_NOTE = re.compile(r"^(?:General\s+|GENERAL\s+|Keyed\s+|KEYED\s+|Sheet\s+)?(?:Note|NOTE|Notes|NOTES)\s*(?:No\.?\s*)?(\d{1,3}[A-Z]?)\b[.:)\s|-]*(.*)$")
_APPX = re.compile(r"^(APPENDIX|Appendix|CHAPTER|Chapter|ANNEX|Annex|ATTACHMENT|Attachment)\s+([A-Z0-9]{1,3}(?:[-.]\d+)?)\b[\s.:\-–—]*(.*)$")
_ITEM = re.compile(r"^(ITEM|Item)\s+(\d{1,3}(?:[-.]\d{1,3})*[A-Z]?)\b[\s.:\-–—]*(.*)$")
# outline markers: (type, regex)
_OUT = [
    ("U.", re.compile(r"^([A-Z])\.\s+(\S.*)$")),
    ("1.", re.compile(r"^(\d{1,2})\.\s+(\S.*)$")),
    ("a.", re.compile(r"^([a-z])\.\s+(\S.*)$")),
    ("(1)", re.compile(r"^\((\d{1,2})\)\s*(\S.*)?$")),
    ("(a)", re.compile(r"^\(([a-z]{1,2})\)\s*(\S.*)?$")),
    ("(A)", re.compile(r"^\(([A-Z])\)\s*(\S.*)?$")),
]
_ROMAN = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv",
          "xvi", "xvii", "xviii", "xix", "xx"}
_ROW_LABEL = re.compile(r"^(?:[A-Z]{1,4}-?)?\d{1,3}(?:[.-]\d{1,3}){0,4}[a-z]?$|^[A-Z]{1,3}\d{1,3}[A-Z]?$")
_UNIT_WORD = re.compile(r"^(?:ft|in|mm|m|cm|psf|psi|ksi|ksf|pcf|plf|kips?|lb|%|percent|kv|v|a|ka|kva|mva|kw|hp|"
                        r"gpm|mph|deg|°|days?|hours?|hr|min|s|sec|years?|ton|tons|gal|x|times|to|and|or|of)\b", re.I)


def _title_like(s: str) -> bool:
    """A heading title on the line after a bare label: words, not a value or a table cell."""
    s = (s or "").strip()
    words = re.findall(r"[A-Za-z]{2,}", s)
    return bool(s) and (s[:1].isupper() or s[:1] in "(\"'“") and not re.match(r"^[A-Z0-9\-]{1,6}$", s) \
        and (len(words) >= 2 or (len(words) == 1 and len(words[0]) >= 4 and s.rstrip().endswith(".")))


def _dec_parts(label: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", label)]


# ------------------------------------------------------------------------------- splitter
class ClauseIndex:
    """All clauses of one document text, with lookup by citation."""

    def __init__(self, text: str, pages: list[str] | None = None, tables: list | None = None, name: str = "",
                 entity_tables: tuple = ()):
        self.name = name
        self._entity_tables = set(entity_tables)   # indices of tables whose first cell is always a label
        self.src = text or ""
        self.clauses: list[Clause] = []
        self._page_starts = []
        if pages:
            off = 0
            for p in pages:
                self._page_starts.append(off)
                off += len(p) + 1
        self._split()
        if tables:
            self._add_table_rows(tables)
        self._finish()

    # -------------------------------------------------------------------- helpers
    def _page(self, pos: int) -> int | None:
        if not self._page_starts:
            return None
        return bisect.bisect_right(self._page_starts, pos)

    def _add(self, label, kind, title, start, depth):
        self.clauses.append(Clause(label, kind, (title or "").strip()[:160], start, start, depth,
                                   self._page(start), 0, self.src))

    # -------------------------------------------------------------------- main split
    def _split(self):
        src = self.src
        lines = src.split("\n")
        offs = []
        o = 0
        for ln in lines:
            offs.append(o)
            o += len(ln) + 1
        base_label, base_depth, base_kind = None, 0, ""
        stack: list[tuple[str, str]] = []        # (marker type, value)
        last_dec: list[int] | None = None
        cfr = False
        part = None
        for i, raw in enumerate(lines):
            line = raw.strip()
            if not line:
                continue
            lstart = offs[i] + (len(raw) - len(raw.lstrip()))
            md = _MD.match(line)
            if md:
                line = line[md.end():].strip().strip("*").strip()
            line_nb = re.sub(r"^\*\*([^*]+)\*\*", r"\1", line)
            nxt = ""
            for j in range(i + 1, min(i + 3, len(lines))):
                if lines[j].strip():
                    nxt = lines[j].strip()
                    break
            if " | " in line and not line.lower().startswith(("note", "notes")):
                continue  # table rows are handled from the parsed tables
            if _TOC.search(line) or (nxt and _TOC.search(nxt) and len(line) < 14):
                continue
            # SECTION / PART
            m = _SECTION.match(line_nb)
            if m:
                continue
            m = _PART.match(line_nb)
            if m and (not m.group(2) or m.group(2)[:1].isupper()):
                part = m.group(1)
                self._add(f"PART {part}", "part", m.group(2), lstart, 0)
                base_label, base_depth, base_kind, stack = f"PART {part}", 0, "part", []
                continue
            m = _CFR_SEC.match(line_nb)
            if m:
                cfr = True
                self._add(m.group(1), "cfr_section", m.group(2), lstart, 1)
                base_label, base_depth, base_kind, stack = m.group(1), 1, "cfr_section", []
                self._inline_cfr(line_nb, lstart, m, base_label, base_depth, stack)
                continue
            m = _CAPTION.match(line_nb)
            if m:
                lab = f"Table {m.group(2)}" if m.group(1).lower().startswith("t") else (
                    f"Figure {m.group(2)}" if m.group(1).lower().startswith("f") else f"{m.group(1).capitalize()} {m.group(2)}")
                self._add(lab, "table" if lab.startswith("Table") else "figure", m.group(3), lstart, 50)
                continue
            m = _NOTE.match(line_nb)
            if m:
                self._add(f"Note {m.group(1)}", "note", m.group(2), lstart, 50)
                continue
            m = _APPX.match(line_nb)
            if m and (m.group(1).isupper() or not m.group(3) or m.group(3)[:1].isupper()):
                self._add(f"{m.group(1).capitalize()} {m.group(2)}", "appendix", m.group(3), lstart, 0)
                base_label, base_depth, base_kind, stack = f"{m.group(1).capitalize()} {m.group(2)}", 0, "appendix", []
                continue
            m = _ITEM.match(line_nb)
            if m:
                self._add(f"Item {m.group(2)}", "item", m.group(3), lstart, 1)
                base_label, base_depth, base_kind, stack = f"Item {m.group(2)}", 1, "item", []
                continue
            # UFC 3-2.7.1
            m = _UFC.match(line_nb)
            if m and not re.match(r"^\d{4}-", line_nb):
                title = m.group(2) or (nxt if _title_like(nxt) else "")
                if title and (title[:1].isupper() or title[:1] in "(\"'“") and not _UNIT_WORD.match(title):
                    lab = m.group(1)
                    d = 1 + lab.count(".") + (1 if re.match(r"^[A-H]-", lab) else 0) + 1
                    self._add(lab, "ufc", title, lstart, d)
                    base_label, base_depth, base_kind, stack = lab, d, "ufc", []
                    continue
            # decimal 4.6 / 1.3.1
            m = _DEC.match(line_nb)
            if m and not cfr:
                title = m.group(2) or (nxt if _title_like(nxt) else "")
                lab = m.group(1)
                parts = _dec_parts(lab)
                if title and (title[:1].isupper() or title[:1] in "(\"'“*") and not _UNIT_WORD.match(title) \
                        and max(parts) < 200 and re.search(r"[A-Za-z]{3,}", title):
                    d = len(parts)
                    self._add(lab, "decimal", title, lstart, d)
                    base_label, base_depth, base_kind, stack = lab, d, "decimal", []
                    last_dec = parts
                    self._inline_decimal(line_nb, lstart, lab)
                    continue
            # outline markers
            handled = False
            for typ, rx in _OUT:
                mo = rx.match(line_nb)
                if not mo:
                    continue
                val = mo.group(1)
                if typ == "1." and not stack and base_kind == "decimal" and last_dec and len(last_dec) == 1 \
                        and int(val) == last_dec[0] + 1 and (mo.group(2) or "")[:1].isupper():
                    self._add(val, "decimal", mo.group(2), lstart, 1)   # '2. Method' after '1. Purpose'
                    base_label, base_depth, base_kind, stack = val, 1, "decimal", []
                    last_dec = [int(val)]
                    handled = True
                    break
                if typ == "1." and base_kind in ("", "part") and not stack:
                    # '2. Occupancy classification' at top level is a numbered section
                    if (mo.group(2) or "")[:1].isupper():
                        self._add(val, "decimal", mo.group(2), lstart, 1)
                        base_label, base_depth, base_kind, stack = val, 1, "decimal", []
                        last_dec = [int(val)]
                        handled = True
                    break
                if base_label is None:
                    break
                if typ in ("1.", "U.", "a.") and not (mo.group(2) or "")[:1].strip():
                    break
                typ = self._disambiguate(typ, val, stack)
                lab = self._push(stack, typ, val, base_label)
                self._add(lab, "outline", (mo.group(2) or "")[:160], lstart, base_depth + len(stack))
                if cfr or typ.startswith("("):
                    rest = mo.group(2) or ""
                    self._inline_paren(rest, lstart + line_nb.find(rest) if rest else lstart, base_label, base_depth, stack)
                handled = True
                break
            if handled:
                continue

    def _disambiguate(self, typ, val, stack):
        if typ == "(a)" and val in _ROMAN:
            types = [t for t, _ in stack]
            prev_letter = next((v for t, v in reversed(stack) if t == "(a)"), None)
            if prev_letter and len(val) == 1 and len(prev_letter) == 1 and ord(val) == ord(prev_letter) + 1 \
                    and (not types or types[-1] == "(a)" or "(i)" not in types):
                return "(a)"
            if "(i)" in types or len(val) > 1 or (types and types[-1] in ("(1)", "(i)")):
                return "(i)"
            if "(a)" in types and types[-1] != "(a)":
                return "(i)"
        return typ

    @staticmethod
    def _fmt(typ, val):
        return f"({val})" if typ.startswith("(") else f".{val}"

    def _push(self, stack, typ, val, base_label):
        types = [t for t, _ in stack]
        if typ in types:
            del stack[types.index(typ):]
        stack.append((typ, val))
        return base_label + "".join(self._fmt(t, v) for t, v in stack)

    def _inline_paren(self, rest, rstart, base_label, base_depth, stack):
        """'(a) Capacity. (1) Except as provided in paragraphs (a)(2) ...' -> (a), (a)(1)."""
        for mm in re.finditer(r"(?:(?<=\.\s)|(?<=\.\s\s)|(?<=:\s)|(?<=—\s))\(([a-z]{1,4}|\d{1,2}|[A-Z])\)\s+(?=[A-Z(])", rest):
            val = mm.group(1)
            typ = "(1)" if val.isdigit() else ("(A)" if val.isupper() else "(a)")
            typ = self._disambiguate(typ, val, stack)
            lab = self._push(stack, typ, val, base_label)
            self._add(lab, "outline", rest[mm.end():mm.end() + 80], rstart + mm.start(), base_depth + len(stack))

    def _inline_cfr(self, line, lstart, m, base_label, base_depth, stack):
        rest = m.group(2) or ""
        if rest:
            self._inline_paren(" " + rest if not rest.startswith("(") else ". " + rest,
                               lstart + m.start(2) - (1 if not rest.startswith("(") else 2), base_label, base_depth, stack)

    def _inline_decimal(self, line, lstart, lab):
        """'4.1 Copper conductors only. 4.2 Insulation: ...' -> 4.2 (only the expected next sibling/child)."""
        cur = _dec_parts(lab)
        pos = 0
        while True:
            sib = cur[:-1] + [cur[-1] + 1]
            child = cur + [1]
            found = None
            for cand in (sib, child):
                cl = ".".join(map(str, cand))
                mm = re.search(r"(?<=[.;:]\s)" + re.escape(cl) + r"\s+(?=[A-Z])", line[pos:])
                if mm and (found is None or mm.start() < found[1].start()):
                    found = (cand, mm)
            if not found:
                return
            cand, mm = found
            p = pos + mm.start()
            self._add(".".join(map(str, cand)), "decimal", line[pos + mm.end():pos + mm.end() + 80], lstart + p, len(cand))
            cur = cand
            pos = pos + mm.end()

    def _add_table_rows(self, tables):
        for ti, tb in enumerate(tables):
            for row in tb:
                cells = [c for c in row if c and c.strip()]
                if len(cells) < 2:
                    continue
                first = cells[0].strip().strip("*").strip()
                lab = None
                if ti in self._entity_tables:      # model entities: name / tag is the citable label
                    lab = first
                    body = " | ".join(cells[1:])
                elif re.fullmatch(r"(?i)notes?", first) and re.fullmatch(r"\d{1,3}[A-Z]?", cells[1].strip()):
                    lab = f"Note {cells[1].strip()}"
                    body = " | ".join(cells[2:])
                elif _ROW_LABEL.match(first) and len(first) <= 12:
                    lab = first
                    body = " | ".join(cells[1:])
                if not lab:
                    continue
                txt = " | ".join(cells)
                pos = self.src.find(txt[:60])
                if pos < 0:
                    pos = self.src.find(first)
                c = Clause(lab, "row" if not lab.startswith("Note") else "note", body[:160], max(pos, 0),
                           max(pos, 0), 60, self._page(max(pos, 0)), 0, self.src)
                c._row_text = txt
                self.clauses.append(c)

    def _finish(self):
        cl = [c for c in self.clauses if c.kind not in ("row",)]
        cl.sort(key=lambda c: c.start)
        n = len(cl)
        for i, c in enumerate(cl):
            c.end = cl[i + 1].start if i + 1 < n else len(self.src)
            if c.end <= c.start:
                c.end = min(len(self.src), c.start + 400)
            fe = len(self.src)
            for d in cl[i + 1:]:
                if d.kind in ("table", "figure", "note") and c.kind not in ("table", "figure", "note"):
                    continue
                if d.depth <= c.depth or d.kind in ("part", "appendix", "cfr_section") and c.kind != "part":
                    fe = d.start
                    break
            if c.kind in ("table", "figure", "note"):
                fe = c.end
            c.full_end = max(fe, c.end)
        rows = [c for c in self.clauses if c.kind == "row" or (c.kind == "note" and hasattr(c, "_row_text"))]
        for c in rows:
            t = getattr(c, "_row_text", "")
            c._src = t
            c.start, c.end, c.full_end = 0, len(t), len(t)
        self.clauses = cl + [c for c in rows if c not in cl]

    # -------------------------------------------------------------------- lookup
    def labels(self) -> list[str]:
        return [c.label for c in self.clauses]

    def lookup(self, citation: str) -> "LookupResult":
        return lookup(self, citation)


@dataclass
class LookupResult:
    citation: str
    found: bool
    clauses: list = field(default_factory=list)
    method: str = ""
    note: str = ""

    @property
    def text(self) -> str:
        return "\n".join(c.text for c in self.clauses)

    def __repr__(self):
        return f"<Lookup {self.citation!r} found={self.found} via {self.method}: {[c.label for c in self.clauses]}>"


_CITE_NOISE = re.compile(r"(?i)\b(?:sections?|sect\.|paragraphs?|paras?\.?|clauses?|articles?|art\.|subparagraphs?|"
                         r"subpara\.?|sub-?clauses?|requirements?|provisions?|line|of)\b|§+|¶")
_TYPE_WORD = re.compile(r"(?i)^(table|tables|figure|fig\.?|note|notes|general note|keyed note|appendix|chapter|item|annex|"
                        r"exhibit|part)\s*(?:no\.?\s*)?")


def split_citation(cite: str) -> list[str]:
    """'4.6; 4.7 and Table 2' -> ['4.6', '4.7', 'Table 2'] (commas inside '(a)(1)' kept)."""
    parts = re.split(r"\s*(?:;|,(?!\d{3})|\band\b|&|\+)\s*", cite or "")
    return [p.strip() for p in parts if p and p.strip()]


def normalise_citation(cite: str) -> str:
    c = (cite or "").strip().strip(".")
    # drop document ids in the clause cell ('UFC 3-501-01 3-2.7.1', 'Section 26 05 19 2.1.A')
    for r in _ids.find_standard_refs(c):
        c = c.replace(r.text, " ")
    c = re.sub(r"\b\d{2}\s\d{2}\s\d{2}(?:\.\d{2}\s\d{2})?\b", " ", c)
    m = _TYPE_WORD.match(c.strip())
    typ = ""
    if m:
        typ = m.group(1).lower().rstrip("s.")
        typ = {"fig": "figure", "general note": "note", "keyed note": "note"}.get(typ, typ)
        c = c.strip()[m.end():]
    c = _CITE_NOISE.sub(" ", c)
    c = re.sub(r"\s+", " ", c).strip(" .,:")
    # '2.9 h' / '3.4 b' -> '2.9.h'
    c = re.sub(r"^(\d+(?:\.\d+)+)\s+([a-zA-Z]|\d{1,2})$", r"\1.\2", c)
    return f"{typ} {c}".strip() if typ else c


def lookup(index: ClauseIndex, citation: str) -> LookupResult:
    """Find the clause(s) a citation names. Methods tried in order: exact label, normalised key,
    CFR/CSI suffix (citation '(a)(1)' inside a single-section document), caption number, and
    finally a literal text search (reported as method 'text', weaker evidence)."""
    norm = normalise_citation(citation)
    k = key(norm)
    by_key: dict[str, list[Clause]] = {}
    for c in index.clauses:
        by_key.setdefault(key(c.label), []).append(c)
    if k in by_key:
        cs = sorted(by_key[k], key=lambda c: -len(c.text))
        return LookupResult(citation, True, cs[:1] + [c for c in cs[1:] if c.kind != cs[0].kind][:1], "exact")
    # UFC-style '3-2.7.1' cited as '3.2.7.1'
    alt = {k.replace("-", "."), re.sub(r"^(\d+)\.(\d)", r"\1-\2", k), k.replace(" ", "")}
    for a in alt:
        if a in by_key:
            return LookupResult(citation, True, by_key[a][:1], "normalised")
    # suffix match: '(a)(1)' or 'a.1' inside '1926.451(a)(1)'; '2.1.A' inside 'PART 2'...
    suf = [c for c in index.clauses if key(c.label).endswith("." + k.lstrip(".")) or key(c.label).endswith(k)]
    if len(suf) == 1 and len(k) >= 2:
        return LookupResult(citation, True, suf, "suffix")
    if suf and len({key(c.label) for c in suf}) == 1:
        return LookupResult(citation, True, suf[:1], "suffix")
    # 'Table 2' vs caption 'Table 2-1'? no: only exact caption numbers; try 'Table II' etc. skipped
    # literal text search
    pats = [re.escape(norm)] if norm else []
    if re.fullmatch(r"[\d.\-()a-zA-Z ]+", norm or ""):
        pats.append(r"(?<![\w.])" + re.escape(norm.split()[-1]) + r"(?![\w])")
    for p in pats:
        mm = re.search(p, index.src, re.I)
        if mm:
            s = mm.start()
            c = Clause(norm, "text", index.src[s:s + 120], s, min(len(index.src), s + 1500), 99,
                       index._page(s), min(len(index.src), s + 1500), index.src)
            return LookupResult(citation, False, [c], "text",
                                "label not found as a clause heading; text occurrence only - verify by reading")
    return LookupResult(citation, False, [], "", "not found")


# ------------------------------------------------------------------------------- values
_NUM = re.compile(
    r"(?<![\w.])([-+±−]?\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?-\s?\d+/\d+|\s\d+/\d+|/\d+)?|[-+±−]?\.\d+)"
    r"(?![\w/])?")
_UNIT_ALIASES = [
    (r"%|percent|per\s?cent|pct", "percent"),
    (r"°\s?F|deg(?:rees?)?\.?\s?F(?:ahrenheit)?|ºF|F\b(?!\s*-?\s*days)", "degF"),
    (r"°\s?C|deg(?:rees?)?\.?\s?C(?:elsius)?|ºC|C\b", "degC"),
    (r"(?:degree|°)\s?F[\s-]*days?|°F·d", "delta_degF*day"),
    (r"psf|lb/ft2|lb/sq\.?\s?ft|pounds per square foot", "psf"),
    (r"kPa", "kPa"), (r"MPa", "MPa"), (r"kN/m2|kN/m²", "kN/m**2"), (r"kN/m\b", "kN/m"), (r"kN\b", "kN"),
    (r"ksf", "ksf"), (r"psi|lb/in2", "psi"), (r"ksi", "ksi"), (r"pcf|lb/ft3", "pcf"),
    (r"plf|lb/ft\b|lbs?/lf", "plf"), (r"klf|kips?/ft", "klf"),
    (r"kips?\b|k\b", "kip"), (r"lbf|lbs?\b|pounds?", "lbf"),
    (r"mph|miles per hour", "mph"), (r"ft/s|fps|feet per second", "ft/s"), (r"m/s", "m/s"),
    (r"inches|inch|in\.|in\b|\"|”", "inch"), (r"feet|foot|ft\.?|'|’", "ft"),
    (r"mm\b", "mm"), (r"cm\b", "cm"), (r"km\b", "km"), (r"m\b|meters?|metres?", "m"),
    (r"kcmil|MCM", "kcmil"), (r"kVA", "kVA"), (r"MVA", "MVA"), (r"VA\b", "VA"), (r"kV\b", "kV"),
    (r"V\b|volts?", "V"), (r"kA\b", "kA"), (r"A\b|amps?|amperes?", "A"), (r"MW\b", "MW"), (r"kW\b", "kW"),
    (r"W/ft2|W/sq\.?\s?ft|W/ft²", "W/ft**2"), (r"W\b|watts?", "W"), (r"hp|horsepower", "hp"),
    (r"gpm", "gpm"), (r"cfm", "cfm"), (r"ppm", "ppm"), (r"mg/L", "mg/L"), (r"ohms?|Ω", "ohm"),
    (r"years?|yrs?|yr", "year"), (r"days?", "day"), (r"hours?|hrs?|h\b", "hour"),
    (r"minutes?|mins?", "minute"), (r"seconds?|secs?|s\b", "second"),
    (r"tons?\b", "ton"), (r"gallons?|gal\b", "gallon"), (r"sq\.?\s?ft|ft2|ft²|sf\b", "ft**2"),
    (r"fc|foot-?candles?", "fc"), (r"lux|lx", "lux"), (r"dBA?", "dB"),
    (r"Btu/h|Btuh|BTUH", "Btu/hour"), (r"MBH", "MBH"),
]
_UNIT_RX = [(re.compile(r"^\s*(?:" + rx + r")", re.I if not any(c in rx for c in "AVWCF") else 0), u)
            for rx, u in _UNIT_ALIASES]
_PLAIN_UNIT = {"percent": 0.01, "ppm": 1e-6}


@dataclass
class Number:
    value: float
    unit: str | None
    text: str
    decimals: int
    start: int = 0


def _to_float(s: str) -> tuple[float, int]:
    s = s.replace("−", "-").replace("±", "").replace(" ", "").replace(",", "")
    mixed = re.fullmatch(r"([-+]?\d+)-(\d+)/(\d+)", s)
    if mixed:
        whole = int(mixed.group(1))
        return float(whole + Fraction(int(mixed.group(2)), int(mixed.group(3)))), 3
    if "/" in s:
        a, b = s.split("/", 1)
        if re.fullmatch(r"[-+]?\d+\d*", a) and b.isdigit() and int(b) != 0:
            # '1 1/2' arrives as '11/2' after space removal: handled by caller
            return float(Fraction(int(a), int(b))), 3
    dec = len(s.split(".", 1)[1]) if "." in s else 0
    return float(s), dec


_MASK = [
    re.compile(r"(?i)\b(?:table|figure|fig\.|note|notes|section|sections|article|chapter|appendix|paragraphs?|para\.?|"
               r"rev\.?|revision|change|amendment|item|sheet|part|subpart|ufc|ufgs|ufm|ufs|nfpa|astm|ieee|asce|aci|"
               r"aisc|cfr|ibc|en|iso|ansi|ul|em|tm|fema|nist|dm|class|type|zone|level|grid|case|step|phase)"
               r"(?:/sei)?\s*[A-Z]?\d[\w.\-()/]*"),
    re.compile(r"§+\s*[\d][\w.\-()]*"),
    re.compile(r"\b\d+(?:-\d+){2,}\b"),                 # 3-501-01
    re.compile(r"\b[A-H]?-?\d{1,2}-\d{1,3}(?:\.\d+)+\b"),   # 3-2.7.1, B-2.1
    re.compile(r"\b[A-Z][A-Za-z]{0,6}-\d[\w\-.]*"),        # E-601, T-1A, XHHW-2, UP-4410
    re.compile(r"(?m)^\s*\d{1,3}(?:\.\d{1,3})+(?=\s+[A-Z])"),   # clause labels at line start
    re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b"),   # dates
]


def mask_identifiers(text: str) -> str:
    """Blank out document numbers, clause labels, standard designations and dates so their digits
    are not mistaken for values ('UFC 3-501-01 paragraph 3-2.7' has no value in it)."""
    for rx in _MASK:
        text = rx.sub(lambda m: " " * len(m.group(0)), text)
    return text


def parse_numbers(text: str, mask: bool = True) -> list[Number]:
    """Numbers with their (normalised) unit, e.g. '4,000 psf', '97 F (36 C)', '1-1/2 in', '3 percent'.
    Identifiers (document numbers, clause labels, 'Table 2', dates) are masked first."""
    out = []
    raw_text = text or ""
    text = mask_identifiers(raw_text) if mask else raw_text
    for m in _NUM.finditer(text):
        raw = m.group(1)
        sraw = raw.strip()
        if re.fullmatch(r"[-+±−]?\s?", sraw):
            continue
        # '1 1/2' mixed number written with a space
        mm = re.fullmatch(r"(\d+)\s(\d+)/(\d+)", sraw)
        try:
            if mm:
                v, dec = float(int(mm.group(1)) + Fraction(int(mm.group(2)), int(mm.group(3)))), 3
            else:
                v, dec = _to_float(sraw)
        except (ValueError, ZeroDivisionError):
            continue
        if sraw.startswith(("-", "−")) and m.start() > 0 and text[m.start() - 1].isalnum():
            v = abs(v)   # 'E-601', '3-2.7' : a hyphen, not a minus sign
        tail = text[m.end():m.end() + 30]
        unit = None
        for rx, u in _UNIT_RX:
            um = rx.match(tail)
            if um:
                unit = u
                break
        out.append(Number(v, unit, raw_text[m.start():m.end() + (um.end() if unit else 0)].strip(), dec, m.start()))
    return out


def _convert(v: float, u_from: str, u_to: str) -> float | None:
    if u_from == u_to:
        return v
    try:
        from plephys.units import Q_  # lazy: the docs package must work without pint
        return float(Q_(v, u_from).to(u_to).magnitude)
    except Exception:
        return None


def numbers_match(a: Number, b: Number, rel_tol: float = 1e-9) -> bool:
    """True if a and b are the same quantity to the precision either of them is printed with.

    Same unit (or one side unit-less): equal within half a unit of the last printed digit.
    Different but convertible units: converted, then within half a unit of the last digit of the
    converted-to value (so 97 F matches 36 C, 36.1 C, but not 37 C)."""
    if a.unit and b.unit and a.unit != b.unit:
        conv = _convert(a.value, a.unit, b.unit)
        if conv is None:
            # percent vs fraction
            if {a.unit, b.unit} <= {"percent"}:
                return False
            return False
        tol = 0.5 * 10 ** (-b.decimals) + 1e-9
        back = _convert(b.value, b.unit, a.unit)
        tol_a = 0.5 * 10 ** (-a.decimals) + 1e-9
        return abs(conv - b.value) <= tol or (back is not None and abs(back - a.value) <= tol_a)
    va, vb = a.value, b.value
    if (a.unit == "percent") != (b.unit == "percent") and (a.unit is None or b.unit is None):
        # 3 % vs 0.03
        if a.unit == "percent" and abs(va / 100 - vb) <= 0.5 * 10 ** (-b.decimals):
            return True
        if b.unit == "percent" and abs(vb / 100 - va) <= 0.5 * 10 ** (-a.decimals):
            return True
    tol = 0.5 * 10 ** (-min(a.decimals, b.decimals)) if (a.decimals or b.decimals) else 0.0
    return abs(va - vb) <= max(tol * (1 + 1e-9), rel_tol * max(abs(va), abs(vb)))


@dataclass
class ValueCheck:
    ok: bool
    numbers: list = field(default_factory=list)     # (cited text, matched text in clause or None)
    words: list = field(default_factory=list)       # (cited word group, found bool)
    note: str = ""

    @property
    def missing(self) -> list:
        return [c for c, f in self.numbers if f is None] + [w for w, f in self.words if not f]


def _norm_words(s: str) -> str:
    s = s.lower().replace("–", "-").replace("—", "-")
    s = re.sub(r"[^a-z0-9.\-/%]+", " ", s)
    return f" {s.strip()} "


_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "for", "with", "at", "by", "on", "per", "as", "is",
         "be", "max", "min", "maximum", "minimum", "not", "less", "than", "more", "exceed", "least", "each",
         "shall", "must", "no", "all", "only", "value", "limit", "required", "requirement"}


_UNIT_WORD_FULL = re.compile(r"^(?:" + "|".join(a for a, _ in _UNIT_ALIASES) + r")$", re.I)


def verify_value(clause_text: str, value) -> ValueCheck:
    """Check that every number (with unit) and every key word of ``value`` is in ``clause_text``.

    ``value`` may be a number, a string like '3 %', '4,000 psf', '97 F', 'XHHW-2', 'Exposure C',
    '0.6W', '1-1/2 in', or a list of those. An identifier-like value found verbatim (whole tokens,
    case-insensitive) passes; otherwise each number must match a number in the clause after unit
    conversion and each remaining content word must occur in the clause."""
    vals = value if isinstance(value, (list, tuple)) else [value]
    nums_txt = parse_numbers(clause_text or "")
    hay = _norm_words(clause_text or "")
    res = ValueCheck(True)
    for v in vals:
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if isinstance(v, bool):
            v = str(v)
        if isinstance(v, (int, float)):
            sv = repr(float(v)) if isinstance(v, float) else str(v)
            sv = sv[:-2] if sv.endswith(".0") else sv
            cited = [Number(float(v), None, sv, len(sv.split(".", 1)[1]) if "." in sv else 0)]
            words = []
        else:
            sv = str(v).strip()
            parts = [x.strip() for x in re.split(r"\s*;\s*", sv) if x.strip()]
            if len(parts) > 1:                  # 'a; b; c': each part on its own
                sub = verify_value(clause_text, parts)
                res.numbers += sub.numbers
                res.words += sub.words
                continue
            if re.search(r"[A-Za-z]", sv) and _norm_words(sv).strip() and _norm_words(sv) in hay:
                res.words.append((sv, True))   # verbatim: 'XHHW-2', '0.6W', 'Exposure Category C'
                continue
            if len(sv) >= 3 and re.search(r"\d[-/:]\w|[A-Za-z]", sv) and re.search(
                    r"(?<![\w.\-/])" + re.escape(" ".join(sv.split())).replace(r"\ ", r"\s+") + r"(?![\w\-/]|\.\d)",
                    clause_text or "", re.I):
                res.words.append((sv, True))   # verbatim: dates '2026-09-15', ids 'C-101', '480Y/277'
                continue
            cited = parse_numbers(sv, mask=False)
            rest = sv
            for n in cited:
                rest = rest.replace(n.text, " ")
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-/]+", rest)
                     if w.lower() not in _STOP and not _UNIT_WORD_FULL.match(w)]
        for n in cited:
            hit = next((t for t in nums_txt if numbers_match(n, t)), None)
            res.numbers.append((n.text, hit.text if hit else None))
        for w in words:
            res.words.append((w, _norm_words(w) in hay))
    res.ok = all(f is not None for _, f in res.numbers) and all(f for _, f in res.words)
    if not res.numbers and not res.words:
        res.note = "no value given"
    return res


def index_document(rec) -> ClauseIndex:
    """ClauseIndex for an inventory DocRecord (uses its extracted text, pages and tables)."""
    dt = rec.doctext
    ix = ClauseIndex(dt.text if dt else "", dt.pages if dt else None, dt.tables if dt else None, rec.name,
                     entity_tables=tuple(dt.meta.get("entity_tables", ())) if dt else ())
    if dt is not None and dt.ocr_pages:
        for c in ix.clauses:
            c.ocr = c.page in dt.ocr_pages or (c.page is None and dt.provenance == "ocr")
    return ix
