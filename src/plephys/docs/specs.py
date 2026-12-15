"""Guide-specification editing: SpecsIntact ``.SEC`` reader, ``.docx`` writer/reader, issuability lint.

Project specification sections are tailored from guide specifications (UFGS and similar SpecsIntact
libraries).  Typical use::

    from plephys.docs import specs
    sec = specs.read_sec(".../26 51 00.SEC", agency="ARMY", units="ENG")   # notes dropped, tailoring applied
    paras = sec.paragraphs           # ['SECTION 26 51 00', 'INTERIOR LIGHTING', '05/20, CHG 2: 11/21',
                                     #  'PART 1   GENERAL', '1.1 REFERENCES', ..., '-- End of Section --']
    print(specs.brackets(paras)[:10])   # every unresolved [choice] / [_____] left to edit, with its paragraph
    ... edit paras (choose options, fill blanks, delete what the project does not use) ...
    specs.write_docx(paras, "output/specs/26_51_00.docx")
    print(specs.lint(specs.read_docx("output/specs/26_51_00.docx"),
                     manual={"01 33 00": "SUBMITTAL PROCEDURES", ...},   # sections in the project manual
                     banned=[r"\\bUFC\\s+\\d"], agency="ARMY").format())

``lint`` is literal: it reports what a program reading the paragraphs would see -- unresolved brackets and
blanks, leftover editor notes, a ``G`` submittal classification without the approving-authority code where the
agency uses one, ``Section nn nn nn`` cross-references that are not in the project manual or do not carry the
manual's exact title, citations the project forbids, and the section skeleton (``SECTION``/title/date,
``PART 1   GENERAL`` .. ``PART 3   EXECUTION``, numbered articles, ``-- End of Section --``).
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

__all__ = ["SpecSection", "LintIssue", "LintReport", "read_sec", "write_docx", "read_docx", "brackets", "references",
           "lint", "section_refs", "manual_from_secs", "renumber", "drop_optional"]

PART_NAMES = {1: "GENERAL", 2: "PRODUCTS", 3: "EXECUTION"}
LIST_MARKERS = ["{a}.", "({n})", "({a})", "{n}."]          # a.  (1)  (a)  1.
SECTION_NO = r"\d{2}\s\d{2}\s\d{2}(?:\.\d{2}(?:\s\d{2})?)?"
_SRF_RE = re.compile(r"\bSection\s+(" + SECTION_NO + r")\b\s*([A-Z0-9][A-Z0-9 ,&/\-\.']*[A-Z0-9])?")


@dataclass
class SpecSection:
    number: str
    title: str
    date: str
    paragraphs: list[str]
    source: str = ""
    agency: str = ""
    units: str = ""

    def text(self) -> str:
        return "\n".join(self.paragraphs)


# ------------------------------------------------------------------------------------------------ SEC reader
def _alpha(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(97 + r) + s
    return s


def _marker(depth: int, i: int) -> str:
    fmt = LIST_MARKERS[min(depth, len(LIST_MARKERS) - 1)]
    return fmt.format(a=_alpha(i), n=i + 1)


def _keep(el: ET.Element, agency: str, units: str) -> bool:
    tag = el.tag
    if tag in ("NTE", "HDR", "NPR", "AST", "MTA", "END"):
        return False
    if tag == "TAI":
        opts = [o.strip().upper() for o in (el.get("OPT") or "").split(",") if o.strip()]
        return not opts or not agency or agency.upper() in opts
    if tag == "MET":
        return units.upper() in ("MET", "SI", "METRIC", "BOTH", "")
    if tag == "ENG":
        return units.upper() in ("ENG", "IP", "ENGLISH", "BOTH", "")
    return True


def _inline(el: ET.Element, agency: str, units: str) -> str:
    """Flatten an element's text, applying tailoring and unit choices; tails are kept by the caller."""
    out = [el.text or ""]
    for ch in el:
        if _keep(ch, agency, units):
            if ch.tag == "BRK":
                out.append(" ")
            else:
                out.append(_inline(ch, agency, units))
        out.append(ch.tail or "")
    return "".join(out)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class _Walker:
    BLOCK = {"PRT", "SPT", "TXT", "LST", "ITM", "OLG", "OLI", "REF", "ORG", "RID", "RTL", "TAB", "WBK",
             "TDA", "ROW", "CEL", "DTA", "SCN", "STL", "DTE", "TTL", "TAI", "MET", "ENG"}

    def __init__(self, agency: str, units: str):
        self.agency, self.units = agency, units
        self.out: list[str] = []
        self.part = 0
        self.counters: list[int] = []      # article numbering under the current part
        self.spt_depth = 0
        self.list_depth = -1
        self.list_counts: list[int] = []
        self.pending = ""                  # inline text/brackets between blocks (e.g. '[' before an ITM)

    def emit(self, s: str):
        if re.fullmatch(r"[\[\]\s]+", self.pending):
            self.flush()               # brackets between blocks open/close an optional block: own paragraph
        s = _clean(self.pending + s)
        self.pending = ""
        s = re.sub(r"^PART (\d) +", r"PART \1   ", s)
        if s:
            self.out.append(s)

    def carry(self, s: str | None):
        if s and s.strip():
            self.pending += s.strip()

    def flush(self):
        if self.pending.strip():
            self.out.append(re.sub(r"\s+", "", self.pending) if re.fullmatch(r"[\[\]\s]+", self.pending)
                            else _clean(self.pending))
        self.pending = ""

    def walk(self, el: ET.Element):
        for ch in el:
            if not _keep(ch, self.agency, self.units):
                self.carry(ch.tail)
                continue
            self.block(ch)
            self.carry(ch.tail)

    def has_blocks(self, el: ET.Element) -> bool:
        return any(c.tag in ("SPT", "TXT", "LST", "ITM", "OLG", "OLI", "REF", "TAB", "PRT") for c in el)

    def block(self, el: ET.Element):
        t = el.tag
        if t == "SCN":
            self.emit(_inline(el, self.agency, self.units))
        elif t in ("STL", "DTE"):
            self.emit(_inline(el, self.agency, self.units))
        elif t == "PRT":
            self.flush()
            self.part += 1
            self.counters = []
            self.spt_depth = 0
            ttl = el.find("TTL")
            name = _clean(_inline(ttl, self.agency, self.units)) if ttl is not None else ""
            name = re.sub(r"^PART\s+\d+\s*", "", name) or PART_NAMES.get(self.part, "")
            self.emit(f"PART {self.part}   {name.upper()}")
            n0 = len(self.out)
            self.walk_children(el, skip_title=True)
            if len(self.out) == n0:
                self.emit("Not used.")
        elif t == "SPT":
            self.flush()
            depth = self.spt_depth
            self.counters = (self.counters + [0] * (depth + 1))[:depth + 1]
            self.counters[depth] += 1
            ttl = el.find("TTL")
            name = _clean(_inline(ttl, self.agency, self.units)) if ttl is not None else ""
            num = ".".join(str(x) for x in [self.part] + self.counters)
            self.emit(f"{num} {name.upper() if depth == 0 else name}")
            self.spt_depth += 1
            self.walk_children(el, skip_title=True)
            self.spt_depth -= 1
        elif t in ("TXT",):
            if self.has_blocks(el):
                self.emit(el.text or "")
                self.walk(el)
            else:
                self.emit(_inline(el, self.agency, self.units))
        elif t in ("LST", "OLG"):
            if t == "LST" and not self.has_blocks(el):
                self.emit(_inline(el, self.agency, self.units))
                return
            self.list_depth += 1
            self.list_counts.append(0)
            self.carry(el.text)
            self.walk(el)
            self.list_counts.pop()
            self.list_depth -= 1
        elif t in ("ITM", "OLI"):
            depth = max(self.list_depth, 0)
            if not self.list_counts:
                self.list_counts.append(0)
            if t == "ITM" and len(el) and el[0].tag == "SUB" and not (el.text or "").strip():
                self.emit(_inline(el, self.agency, self.units))     # submittal item: no list marker
                return
            i = self.list_counts[-1]
            self.list_counts[-1] += 1
            body = el.text or ""
            subs = [c for c in el if c.tag in ("LST", "OLG", "ITM", "OLI", "TXT")]
            if subs:
                self.emit(f"{_marker(depth, i)} " + _clean(self.pending + body))
                self.walk(el)
            else:
                pre = self.pending
                self.pending = ""
                self.emit(pre + f"{_marker(depth, i)} " + _inline(el, self.agency, self.units))
        elif t == "REF":
            for ch in el:
                if not _keep(ch, self.agency, self.units):
                    continue
                if ch.tag == "ORG":
                    self.emit(_inline(ch, self.agency, self.units))
                elif ch.tag == "RID":
                    rid = _clean(_inline(ch, self.agency, self.units))
                    nxt = _next_sibling(el, ch)
                    rtl = _clean(_inline(nxt, self.agency, self.units)) if nxt is not None and nxt.tag == "RTL" else ""
                    self.emit(f"{rid} {rtl}".strip())
        elif t in ("TAB", "WBK", "TDA", "ROW", "STS"):
            self.walk(el)
        elif t == "CEL":
            self.walk(el) if len(el) and el[0].tag != "DTA" else self.emit(_inline(el, self.agency, self.units))
        elif t == "DTA":
            self.emit(_inline(el, self.agency, self.units))
        elif t in ("TAI", "MET", "ENG"):
            if self.has_blocks(el):
                self.carry(el.text)
                self.walk(el)
            else:
                self.carry(_inline(el, self.agency, self.units))
        elif t == "BRK":
            pass
        elif t == "TTL":
            self.emit(_inline(el, self.agency, self.units))
        else:  # unknown inline element at block level: keep its text
            self.carry(_inline(el, self.agency, self.units))

    def walk_children(self, el: ET.Element, skip_title: bool):
        self.carry(el.text)
        for ch in el:
            if skip_title and ch.tag == "TTL":
                self.carry(ch.tail)
                continue
            if not _keep(ch, self.agency, self.units):
                self.carry(ch.tail)
                continue
            self.block(ch)
            self.carry(ch.tail)


def _next_sibling(parent: ET.Element, el: ET.Element):
    kids = list(parent)
    i = kids.index(el)
    return kids[i + 1] if i + 1 < len(kids) else None


def read_sec(path, agency: str = "", units: str = "ENG") -> SpecSection:
    """Read a SpecsIntact ``.SEC`` guide specification into numbered project-format paragraphs.

    Editor notes (``NTE``) and the header block are dropped; tailoring tags (``TAI OPT=...``) are kept only
    for ``agency`` (e.g. "ARMY", "NAVY", "AIR FORCE"; empty keeps every option); ``units`` keeps English
    ("ENG"), metric ("MET") or "BOTH" dual values.  Bracketed choices ``[a][b]`` and blanks ``[_____]`` are
    left in the text for you to resolve (see :func:`brackets`).  Articles are numbered ``1.1 TITLE`` and
    lower levels ``1.1.1 Title``; list items get ``a.`` / ``(1)`` / ``(a)`` / ``1.`` markers; the last
    paragraph is ``-- End of Section --``.
    """
    raw = Path(path).read_bytes()
    m = re.search(rb'encoding="([^"]+)"', raw[:200])
    enc = m.group(1).decode() if m else "windows-1252"
    txt = raw.decode(enc, errors="replace")
    txt = re.sub(r"<\?xml[^>]*\?>", "", txt, count=1)
    txt = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", "&amp;", txt)
    root = ET.fromstring(txt)
    w = _Walker(agency, units)
    w.walk(root)
    w.flush()
    paras = w.out
    if not paras or paras[-1] != "-- End of Section --":
        paras = [p for p in paras if not re.fullmatch(r"-+\s*End of Section\s*-+", p, re.I)]
        paras.append("-- End of Section --")
    number = title = date = ""
    for i, p in enumerate(paras[:6]):
        mm = re.match(r"SECTION\s+(" + SECTION_NO + ")", p)
        if mm:
            number = mm.group(1)
            title = paras[i + 1] if i + 1 < len(paras) else ""
            date = paras[i + 2] if i + 2 < len(paras) else ""
            break
    return SpecSection(number, title, date, paras, str(path), agency, units)


def manual_from_secs(folder) -> dict[str, str]:
    """{section number: title} for every ``.SEC`` in a folder (a starting point for the project manual)."""
    out = {}
    for f in sorted(Path(folder).glob("*.SEC")):
        head = f.read_bytes()[:20000].decode("windows-1252", errors="replace")
        n = re.search(r"<SCN>\s*SECTION\s+(" + SECTION_NO + r")\s*</SCN>", head)
        t = re.search(r"<STL>(.*?)</STL>", head, re.S)
        if n:
            out[n.group(1)] = _clean(re.sub(r"<[^>]+>", " ", t.group(1))) if t else ""
    return out


# ----------------------------------------------------------------------------------------------- docx I/O
_CT = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
       '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
       '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
       '<Default Extension="xml" ContentType="application/xml"/>'
       '<Override PartName="/word/document.xml" '
       'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
       '</Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
         '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Id="rId1" '
         'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
         'Target="word/document.xml"/></Relationships>')
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def write_docx(paragraphs, path) -> Path:
    """Write plain paragraphs (one string each, numbering as literal text) to a minimal valid ``.docx``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = []
    for p in paragraphs:
        p = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(p))
        body.append(f'<w:p><w:r><w:t xml:space="preserve">{escape(p)}</w:t></w:r></w:p>')
    doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="{_W}"><w:body>'
           + "".join(body) + '<w:sectPr/></w:body></w:document>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CT)
        z.writestr("_rels/.rels", _RELS)
        z.writestr("word/document.xml", doc)
    return path


def read_docx(path) -> list[str]:
    """Paragraph texts of a ``.docx`` as a literal reader sees them (table cells as paragraphs)."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    out = []
    for p in root.iter(f"{{{_W}}}p"):
        parts = []
        for node in p.iter():
            if node.tag == f"{{{_W}}}t":
                parts.append(node.text or "")
            elif node.tag == f"{{{_W}}}tab":
                parts.append("\t")
            elif node.tag in (f"{{{_W}}}br", f"{{{_W}}}cr"):
                parts.append(" ")
        out.append("".join(parts))
    return out


# --------------------------------------------------------------------------------------------------- lint
@dataclass
class LintIssue:
    kind: str
    paragraph: int
    text: str
    detail: str = ""
    hard: bool = True

    def line(self) -> str:
        return f"[{'HARD' if self.hard else 'soft'}] {self.kind} @{self.paragraph}: {self.detail} | {self.text[:140]}"


@dataclass
class LintReport:
    issues: list[LintIssue] = field(default_factory=list)
    refs: dict[str, list[int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(i.hard for i in self.issues)

    def by_kind(self) -> dict[str, int]:
        d: dict[str, int] = {}
        for i in self.issues:
            d[i.kind] = d.get(i.kind, 0) + 1
        return d

    def format(self, limit: int = 60) -> str:
        head = f"{'OK' if self.ok else 'NOT ISSUABLE'}: {len(self.issues)} issue(s) {self.by_kind()}"
        return "\n".join([head] + [i.line() for i in self.issues[:limit]]
                         + ([f"... {len(self.issues) - limit} more"] if len(self.issues) > limit else []))


_BRACKET = re.compile(r"\[[^\[\]]*\]")
_BLANK = re.compile(r"_{3,}")


def brackets(paragraphs) -> list[tuple[int, str, str]]:
    """Every unresolved ``[...]`` choice or ``___`` blank: (paragraph index, the bracket, the paragraph)."""
    out = []
    for i, p in enumerate(paragraphs):
        if re.fullmatch(r"\s*[\[\]]+\s*", p):
            out.append((i, p.strip(), "optional-block marker: keep the block (delete the marker) or delete both"))
            continue
        for m in _BRACKET.finditer(p):
            out.append((i, m.group(0), p))
        if _BLANK.search(p) and not _BRACKET.search(p):
            out.append((i, "_____", p))
        elif p.count("[") != p.count("]"):
            out.append((i, "unbalanced [ ]", p))
    return out


def drop_optional(paragraphs, keep) -> list[str]:
    """Resolve the stand-alone ``[`` ... ``]`` optional blocks :func:`read_sec` emits.

    keep(block_paragraphs) -> bool decides each block (e.g. ``lambda b: "BUSWAY" not in b[0]``); kept blocks
    lose their markers, dropped blocks are removed.  ``][`` closes one block and opens the next.  Nested
    blocks are decided innermost-first.  Run :func:`renumber` afterwards.
    """
    P = list(paragraphs)
    while True:
        opens = [i for i, p in enumerate(P) if p.strip() in ("[", "][")]
        found = False
        for o in reversed(opens):
            c = next((j for j in range(o + 1, len(P)) if P[j].strip() in ("]", "][", "[")), None)
            if c is None or P[c].strip() == "[":
                continue
            block = P[o + 1:c]
            closer = P[c].strip()
            opener = P[o].strip()
            mid = block if keep(block) else []
            P[o:c + 1] = ((["]"] if opener == "][" else []) + mid + (["["] if closer == "][" else []))
            P = _merge_markers(P)
            found = True
            break
        if not found:
            return [p for p in P if p.strip() not in ("[]", "][]")]


def _merge_markers(P: list[str]) -> list[str]:
    out: list[str] = []
    for p in P:
        if out and p.strip() == "[" and out[-1].strip() == "]":
            out[-1] = "]["
        else:
            out.append(p)
    return out


def renumber(paragraphs) -> list[str]:
    """Renumber articles (``1.1``, ``1.1.1`` ...) within each PART and list markers (a., (1), (a), 1.) in
    each run, after blocks have been deleted.  Marker styles are kept; only the counters change."""
    out: list[str] = []
    part, ctr = 0, []
    lists: dict[str, int] = {}
    for p in paragraphs:
        m = re.match(r"PART\s+(\d)\s+(.*)$", p)
        if m:
            part, ctr, lists = int(m.group(1)), [], {}
            out.append(p)
            continue
        m = re.match(r"(\d)((?:\.\d+)+)(\s+\S.*)$", p)
        if m and part:
            depth = m.group(2).count(".") - 1
            ctr = (ctr + [0] * (depth + 1))[:depth + 1]
            ctr[depth] += 1
            out.append(f"{part}." + ".".join(map(str, ctr)) + m.group(3))
            lists = {}
            continue
        m = re.match(r"(\(?)([a-z]{1,2}|\d{1,3})([.)])(\s+.*)$", p)
        if m and (m.group(1) == "(") == (m.group(3) == ")"):
            alpha = m.group(2).isalpha()
            style = f"{m.group(1)}{'a' if alpha else '1'}{m.group(3)}"
            n = lists.get(style, 0)
            # a new run starts when the marker restarts at a/1
            if m.group(2) in ("a", "1"):
                n = 0
            lists[style] = n + 1
            lab = _alpha(n) if alpha else str(n + 1)
            out.append(f"{m.group(1)}{lab}{m.group(3)}{m.group(4)}")
            continue
        out.append(p)
    return out


def section_refs(paragraphs) -> dict[str, list[tuple[int, str]]]:
    """``Section nn nn nn TITLE`` cross-references: {number: [(paragraph, title as written)]}."""
    out: dict[str, list[tuple[int, str]]] = {}
    for i, p in enumerate(paragraphs):
        if re.match(r"\s*SECTION\s+" + SECTION_NO + r"\s*$", p):
            continue
        for m in _SRF_RE.finditer(p):
            out.setdefault(m.group(1), []).append((i, (m.group(2) or "").strip()))
    return out


def _norm_title(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", s.upper()).strip()


_REF_ENTRY = re.compile(r"^([A-Z][A-Z0-9&]*(?:/[A-Z]+)?)\s+(\S.*?)\s+\((?:\d{4}|[A-Z][a-z]*\b)")
_ORGS = ("ANSI", "ASHRAE", "ASME", "ASTM", "AWS", "CSA", "EIA", "FM", "ICC", "ICEA", "IEC", "IEEE", "IES",
         "ISO", "NECA", "NEMA", "NETA", "NFPA", "TIA", "UL")


def _norm_ref(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().upper()


def references(paragraphs) -> dict:
    """The publications listed in the REFERENCES article and where each is cited in the text.

    Returns {"listed": {key: paragraph index}, "cited": {key: [indices]}, "not_cited": [keys listed but
    never cited elsewhere], "not_listed": [keys cited in the text whose publication is not listed]};
    a key is "ORG DESIGNATION" (e.g. "IEEE C57.13", "NEMA ST 20", "ASHRAE 90.1 - IP")."""
    P = [str(p) for p in paragraphs]
    start = next((i for i, p in enumerate(P) if re.match(r"\s*1\.\d+\s+REFERENCES\s*$", p)), None)
    listed: dict[str, int] = {}
    end = start
    if start is not None:
        for i in range(start + 1, len(P)):
            if re.match(r"\s*(?:\d\.\d+\s+[A-Z]|PART\s+\d)", P[i]):
                break
            end = i
            m = _REF_ENTRY.match(P[i].strip())
            if m:
                listed[_norm_ref(m.group(1) + " " + m.group(2))] = i
    body = [(i, p) for i, p in enumerate(P) if start is None or not (start <= i <= end)]
    orgs = sorted({k.split(" ")[0] for k in listed} | set(_ORGS), key=len, reverse=True)
    cited: dict[str, list[int]] = {}
    for k in listed:
        pat = re.compile(r"(?<![\w.])" + re.escape(k).replace(r"\ ", r"\s+") + r"(?![\w.]*\d)", re.I)
        cited[k] = [i for i, p in body if pat.search(p)]
    not_listed = []
    cite_pat = re.compile(r"\b(" + "|".join(map(re.escape, orgs)) + r")\s+((?:[A-Z]{1,4}\s)?[A-Z]{0,3}\d[\w.\-/]*[\w])"
                          r"(?!\s*(?:enclosure|rated|type)\b)")
    for i, p in body:
        for m in cite_pat.finditer(p):
            key = _norm_ref(m.group(1) + " " + m.group(2))
            if re.fullmatch(r"\S+ \d{1,2}[A-Z]?X?", key) and key.split(" ")[0] == "NEMA":
                continue                                    # NEMA enclosure types (NEMA 1, NEMA 3R, NEMA 4X)
            if not any(L == key or L.startswith((key + " ", key + "/", key + "-")) or key.startswith(L)
                       for L in listed):
                if key not in not_listed:
                    not_listed.append(key)
    return {"listed": listed, "cited": cited, "not_cited": [k for k, v in cited.items() if not v],
            "not_listed": not_listed}


def lint(paragraphs, *, manual: dict[str, str] | None = None, banned=(), agency: str = "",
         approver_codes=("AE", "DO", "AO", "RO", "PO"), require_skeleton: bool = True) -> LintReport:
    """Check a project section the way a literal reader would.

    paragraphs: list of strings (e.g. :func:`read_docx` output).  manual: {section number: exact title} of the
    project manual -- every ``Section nn nn nn`` reference must be in it and carry its exact title.  banned:
    regexes of citations the project forbids (e.g. ``r"\\bUFC\\s+\\d"``).  agency "ARMY": a ``G`` submittal
    classification must be followed by an approving-authority code (``G, AE``).
    Also reports (soft) publications listed in REFERENCES but cited nowhere in the text, and publications
    cited in the text but not listed (see :func:`references`).
    """
    rep = LintReport()
    P = [str(p) for p in paragraphs]
    add = rep.issues.append
    for i, br, p in brackets(P):
        add(LintIssue("unresolved", i, p, br))
    for i, p in enumerate(P):
        if re.match(r"\s*\**\s*NOTE:", p) or re.search(r"\*{5,}", p):
            add(LintIssue("editor-note", i, p, "editor's note left in the section"))
        for pat in banned or ():
            for m in re.finditer(pat, p):
                add(LintIssue("banned-citation", i, p, m.group(0)))
        if agency.upper() == "ARMY":
            for m in re.finditer(r"(?:;|^|\s)G\b(?!\s*,\s*(?:" + "|".join(approver_codes) + r")\b)", p):
                ctx = p[max(0, m.start() - 40): m.end() + 20]
                if re.search(r"\bSD-\d\d|;\s*G\b|\bG\s*(?:,|$)", ctx):
                    add(LintIssue("submittal-code", i, p, f"G without approver code: ...{ctx.strip()}...",
                                  hard=False))
    refs = section_refs(P)
    rep.refs = {k: [i for i, _ in v] for k, v in refs.items()}
    if manual is not None:
        man = {k.strip(): _norm_title(v) for k, v in manual.items()}
        for num, uses in refs.items():
            for i, title in uses:
                if num not in man:
                    add(LintIssue("xref-not-in-manual", i, P[i], f"Section {num}", hard=False))
                elif man[num] and not _norm_title(title).startswith(man[num]):
                    add(LintIssue("xref-title", i, P[i], f"Section {num} '{title}' vs '{manual[num]}'",
                                  hard=False))
    rr = references(P)
    for k in rr["not_cited"]:
        add(LintIssue("reference-not-cited", rr["listed"][k], P[rr["listed"][k]],
                      f"{k} is listed in REFERENCES but cited nowhere: cite it or delete the entry", hard=False))
    for k in rr["not_listed"]:
        i = next(i for i, p in enumerate(P) if re.search(re.escape(k.split(" ")[0]), p, re.I))
        add(LintIssue("reference-not-listed", i, P[i], f"{k} is cited but not listed in REFERENCES", hard=False))
    if require_skeleton:
        _skeleton(P, add)
    return rep


def _skeleton(P: list[str], add):
    nonempty = [(i, p.strip()) for i, p in enumerate(P) if p.strip()]
    if not nonempty:
        add(LintIssue("format", 0, "", "empty section"))
        return
    if not re.match(r"SECTION\s+" + SECTION_NO + r"$", nonempty[0][1]):
        add(LintIssue("format", nonempty[0][0], nonempty[0][1], "first paragraph must be 'SECTION nn nn nn'"))
    if nonempty[-1][1] != "-- End of Section --":
        add(LintIssue("format", nonempty[-1][0], nonempty[-1][1], "last paragraph must be '-- End of Section --'"))
    for n, name in PART_NAMES.items():
        if not any(re.match(rf"PART {n}\s+{name}$", p) for _, p in nonempty):
            add(LintIssue("format", 0, "", f"missing 'PART {n}   {name}'"))
    # article numbering: 1.1, 1.2 ... in order within each part, upper-case titles at article level
    last: dict[int, int] = {}
    for i, p in nonempty:
        m = re.match(r"(\d)\.(\d+)\s+(\S.*)$", p)
        if m and not re.match(r"\d\.\d+\.\d", p):
            part, art, title = int(m.group(1)), int(m.group(2)), m.group(3)
            if art != last.get(part, 0) + 1:
                add(LintIssue("format", i, p, f"article {part}.{art} follows {part}.{last.get(part, 0)}",
                              hard=False))
            last[part] = art
            if title != title.upper():
                add(LintIssue("format", i, p, "article title not upper-case", hard=False))
