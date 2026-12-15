"""Document currency: which revision of each document governs, and why.

Builds a supersession picture from explicit evidence and resolves each *family* (all revisions /
editions / changes of one document) to its governing member. Evidence, strongest first:

====================  ======  ==============================================================
source                weight  examples
====================  ======  ==============================================================
watermark             3.0     CANCELLED drawn across every page
transmittal / log     3.0     'Rev B | superseded', 'Withdrawn rev.' tables, adoption tables
                              ('UFC 3-230-13 ... | SUPERSEDED by UFM 3-230-13')
statement             2.5     'This revision supersedes Rev 2', 'Revision B is superseded',
                              'superseded by Revision C', 'Documents in 90_archive are superseded'
header / self         2.5     'E-601 Rev A (SUPERSEDED)', 'NOT THIS PROJECT', 'for information only'
filename              2.0     '_SUPERSEDED', '_CANCELLED', 'OTHER_SCOPE'
folder                1.5     '_superseded/', 'archive/', '_other_agencies/'
implied current list  1.5     a transmittal lists Rev C as current -> other revisions superseded
ordering              1.0     newer revision / change / amendment / date in the same family
'issued' rows         1.0     'ISSUED FOR DELEGATED DESIGN' (issue is not currency)
====================  ======  ==============================================================

Resolution per document: the heaviest negative status (cancelled, superseded, withdrawn, void,
other_project, other_agency, not_adopted, draft, info_only) against the heaviest positive
('current') evidence. Negative wins when heavier; positive wins when heavier; equal weight on
both sides with weight >= 2.5 is reported as a **conflict** (not citable until a human or the
task text decides). Families with members whose order cannot be established (mixed revision
schemes, no dates, no statements) are reported as **ambiguities**, never guessed.

Partial supersession ("SCB-01 Rev 1 remains current; its Table 2 results are superseded") is kept
as a *scope* on the otherwise current document, so a register row citing that table is flagged.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import ids as _ids
from .inventory import NEGATIVE, NOT_CITABLE, DocRecord, Evidence, inventory, severity
from .revision import NONE, Rev, compare, find_dates, parse_revision

# ----------------------------------------------------------------------- status text classes
_STATUS_RX = [
    ("cancelled", re.compile(r"\bcancell?ed\b|\brescinded\b", re.I)),
    ("superseded", re.compile(r"\bsuperseded\b|\bwithdrawn\b|\breplaced by\b|\bobsolete\b|"
                              r"\bvoid(?:ed)?\b|archive only|not in force|no longer (?:current|valid|in force)|"
                              r"do not use|must not be (?:used|designed to)", re.I)),
    ("other_project", re.compile(r"another (?:building|project|site)|other (?:building|project|scope)|"
                                 r"not (?:this|the) (?:project|building|site|scope|package)|"
                                 r"adjacent (?:parcel|site|building)|different (?:building|project)|not in this package",
                                 re.I)),
    ("other_agency", re.compile(r"other agenc|another agency", re.I)),
    ("not_adopted", re.compile(r"not adopted|non-adopted|is not adopted|not part of the contract", re.I)),
    ("info_only", re.compile(r"(?<!request )for information|information only|reference only|for reference|record only|"
                             r"for record|retained for|for contractor use|manufacturer data|background", re.I)),
    ("draft", re.compile(r"\bdraft\b", re.I)),
    ("preliminary", re.compile(r"\bpreliminary\b|issued for review|for comment|not for construction", re.I)),
    ("current", re.compile(r"\bcurrent\b|\bgoverns?\b|\bgoverning\b|\badopted\b|\bapplies\b|\bin force\b|"
                           r"issued for construction|\bfor construction\b|\bconformed\b|\bapproved\b|"
                           r"\bin effect\b|\bremains? current\b|\bcontrolling\b", re.I)),
    ("issued", re.compile(r"\bissued\b|\btransmitted\b|\bfinal\b", re.I)),
]


def classify_status_text(s: str) -> list[tuple[str, re.Match]]:
    """All status classes mentioned in a status/remarks string, in order of appearance."""
    hits = []
    for st, rx in _STATUS_RX:
        for m in rx.finditer(s or ""):
            hits.append((st, m))
    hits.sort(key=lambda h: h[1].start())
    return hits


_SCOPE_RX = re.compile(
    r"\b(Table|Tables|Section|Sections|Paragraph|Paragraphs|para\.?|Clause|Clauses|Figure|Fig\.|Note|Notes|"
    r"Appendix|Annex|Article|Item|Items|Sheet|Chapter)\s+([A-Z]?[\d][\w.\-()]*|[A-Z](?![a-z]))", re.I)


# ------------------------------------------------------------------------------- data classes
@dataclass
class Ref:
    """A reference to a document (or one revision of it) found in text."""
    doc: str | None            # id text, 'SELF', or None (bind to context)
    rev: Rev = NONE
    scope: str = ""
    title: str = ""
    path: str = ""
    start: int = 0
    date: object = None        # 'UFC 3-520-01, dated 06 October 2015' -> that edition's date
    parent: bool = False       # 'Annual Supplement to NIST HB 135': doc is the PARENT of the document meant

    def label(self) -> str:
        s = self.doc or "?"
        if self.rev.scheme != "none":
            s += f" {self.rev.label}"
        if self.scope:
            s += f" [{self.scope}]"
        return s


@dataclass
class Statement:
    subject: Ref
    status: str                 # negative class, 'current', or 'supersedes'
    obj: Ref | None = None      # for 'supersedes': the document superseded
    snippet: str = ""
    origin: str = ""            # path of the doc containing the statement
    weight: float = 2.5
    source: str = "statement"

    def __repr__(self):
        o = f" -> {self.obj.label()}" if self.obj else ""
        return f"<{self.subject.label()} {self.status}{o} w={self.weight} @{Path(self.origin).name}: {self.snippet[:80]!r}>"


@dataclass
class Resolution:
    record: DocRecord
    family: str
    status: str
    citable: bool
    evidence: list[Evidence] = field(default_factory=list)
    superseded_by: list[str] = field(default_factory=list)
    partial: list[tuple[str, str]] = field(default_factory=list)   # (scope, snippet)
    notes: list[str] = field(default_factory=list)

    def row(self) -> dict:
        r = self.record
        return {"path": r.relpath, "family": self.family, "doc": r.label(), "status": self.status,
                "citable": self.citable,
                "why": "; ".join(f"{e.status}<-{e.source}({e.weight}): {e.snippet[:70]}"
                                 for e in sorted(self.evidence, key=lambda e: -e.weight)[:3]),
                "superseded_by": ", ".join(self.superseded_by),
                "partial": "; ".join(f"{s}: {t[:60]}" for s, t in self.partial),
                "notes": "; ".join(self.notes)}


# ------------------------------------------------------------------------------- families
def _title_key_words(rec: DocRecord) -> list[str]:
    stem = Path(rec.path).stem
    if rec.doc_id:
        for form in {rec.doc_id, rec.doc_id.replace(" ", "_"), rec.doc_id.replace(" ", "")}:
            stem = re.sub(re.escape(form), " ", stem, flags=re.I)
    stem = re.sub(r"(?i)\b(?:section|spec)\b", " ", stem.replace("_", " "))
    words = _ids.title_words(stem)
    return [w for w in words if not re.fullmatch(r"\d{1,2}", w) or len(words) <= 2]


_HASHES: dict = {}


def same_bytes(a: DocRecord, b: DocRecord) -> bool:
    """Byte-identical files (the same document filed twice)."""
    import hashlib
    import os
    try:
        if os.path.getsize(a.path) != os.path.getsize(b.path):
            return False
        for r in (a, b):
            if r.path not in _HASHES:
                _HASHES[r.path] = hashlib.sha1(Path(r.path).read_bytes()).hexdigest()
        return _HASHES[a.path] == _HASHES[b.path]
    except OSError:
        return False


def _unrelated_copies(a: DocRecord, b: DocRecord) -> bool:
    """Two files with nothing that orders them (no revision, no status of their own, not both dated)
    are only one document's revisions if they look like it: same folder, same type and file names
    that differ in more than a number. 'drawings/README.txt' vs 'review/README.txt', 'Data_2022.csv'
    vs 'Data_2023.csv' and 'Psychrometrics.cc' vs '.hh' are different documents, not an unorderable
    revision pair."""
    if a.revision.scheme != "none" or b.revision.scheme != "none" or a.self_status or b.self_status:
        return False
    pa, pb = Path(a.path), Path(b.path)

    def nums(p):   # numbers in the name other than years / dates ('BP-2' vs 'BP-3')
        return [n for n in re.findall(r"\d+", p.stem) if not re.fullmatch(r"(?:19|20)\d{2}|\d{6,8}", n)]
    if nums(pa) != nums(pb):
        return True
    if a.kind in ("csv", "json") and b.kind in ("csv", "json") and pa.stem != pb.stem:
        return True   # 'Station_Data_2029.csv' / '_2030.csv': a data series, not editions
    if a.date and b.date:
        return False
    if pa.parent != pb.parent or pa.suffix.lower() != pb.suffix.lower():
        return True
    return re.findall(r"\d+", pa.stem) != re.findall(r"\d+", pb.stem)


def group_families(records: list[DocRecord]) -> dict[str, list[DocRecord]]:
    """Group revisions/editions of the same document. Same id AND compatible title words."""
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    words = [_title_key_words(r) for r in records]
    keys = [_ids.compact(r.doc_id) if r.doc_id else "" for r in records]
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            wi, wj = set(words[i]), set(words[j])
            if keys[i] and keys[i] == keys[j] and records[i].parent_ids and records[j].parent_ids and \
                    not {_ids.compact(p) for p in records[i].parent_ids} & {_ids.compact(p) for p in records[j].parent_ids}:
                same = False   # 'BP-2 / S-101' and 'BP-3 / S-101': one sheet number in two packages
            elif keys[i] and keys[i] == keys[j]:
                ri, rj = records[i], records[j]

                def _marked(r):
                    return r.revision.scheme != "none" or bool(r.self_status)
                if not wi or not wj:
                    # a bare 'TWP-09_rev_B_SUPERSEDED' joins its own document, not every file with the number
                    e, o = (ri, rj) if not wi else (rj, ri)
                    same = (not wi and not wj) or (_marked(e) and e.kind == o.kind)
                else:
                    same = wi <= wj or wj <= wi or _ids.jaccard(wi, wj) >= 0.5
                ri, rj = records[i], records[j]
                if same and ri.revision.scheme == "none" and rj.revision.scheme == "none" and \
                        not (wi <= wj or wj <= wi) and not ri.self_status and not rj.self_status:
                    same = False   # two different files that merely share a number (data sets, logs)
            elif not keys[i] and not keys[j]:
                same = bool(wi) and _ids.jaccard(wi, wj) >= 0.75
            else:
                same = False
            if same and _unrelated_copies(records[i], records[j]):
                same = False
            if not same and (keys[i] == keys[j]) and same_bytes(records[i], records[j]):
                same = True    # one document filed twice
            if same:
                parent[find(i)] = find(j)
    fams: dict[int, list[DocRecord]] = defaultdict(list)
    for i, r in enumerate(records):
        fams[find(i)].append(r)
    out = {}
    for members in fams.values():
        r0 = members[0]
        name = r0.doc_id or " ".join(_title_key_words(r0)) or r0.name
        if r0.doc_id and sum(1 for m in records if m.doc_id and
                             _ids.compact(m.doc_id) == _ids.compact(r0.doc_id)) > len(members):
            name = f"{r0.doc_id} {' '.join(_title_key_words(r0))}".strip()
        base, k = name, 2
        while name in out:
            name, k = f"{base} #{k}", k + 1
        out[name] = members
    return out


# ---------------------------------------------------------------------- statement extraction
_SUP_KW = re.compile(r"\b(supersedes?|superseding|replaces|reissues and cancels|cancels and (?:replaces|supersedes)|"
                     r"cancels|takes precedence over)\b", re.I)
_SUP_BY = re.compile(r"\b(?:superseded|replaced|cancell?ed|withdrawn)\s+(?:in its entirety\s+)?by\b", re.I)
_SELF_RX = re.compile(r"\b(?:this|the present)\s+(revision|document|addendum|edition|issue|version|letter|report|"
                      r"memo(?:randum)?|standard|drawing|sheet|schedule|criteria|study|manual|section|ufc|ufm|ufs|"
                      r"specification|procedure|transmittal|directive|amendment|"
                      r"modification|bulletin|notice)\b", re.I)
_REV_RX = re.compile(r"\b((?i:rev(?:ision)?)\.?\s*(?i:no\.?\s*)?(?:[A-Z]{1,2}\d{0,2}|\d{1,3}[A-Z]?)|"
                     r"(?i:change)\s+\d{1,2}|(?i:amendment)\s+(?i:no\.?\s*)?\d{1,4}|"
                     r"(?i:modification)\s+(?i:no\.?\s*)?\d{1,3}|"
                     r"(?i:addendum)\s+(?i:no\.?\s*)?\d{1,3}|(?:19|20)\d{2}\s+(?i:edition)|(?i:edition)\s+(?:19|20)\d{2}|"
                     r"(?:the\s+)?(?:19|20)\d{2}\s+(?i:edition|criteria|version))(?![A-Za-z0-9])")
_PRONOUN = re.compile(r"\b(it|them)\b(?!\s+(?:is|was|has))", re.I)


_HYPOTHETICAL = re.compile(r"\b(?:may|might|could|would|shall|will|should|can|if|unless|when|deemed|be|being)"
                           r"(?:\s+(?:not|also|hereafter|later|subsequently|thereby|automatically))?\s*$", re.I)
_BY_AGENT = re.compile(r"\bby\s+(?:the\s+)?$", re.I)


def _hypothetical(sent: str, at: int) -> bool:
    """'... as such may be superseded from time to time', 'being deemed withdrawn': a status that
    is conditional or in the future says nothing about the document now."""
    return bool(_HYPOTHETICAL.search(sent[max(0, at - 40):at]))


def _sentences(text: str) -> list[str]:
    out = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.split("\n")
        buf = []
        for ln in lines:
            if " | " in ln or ln.strip().startswith("|"):
                if buf:
                    out.append(" ".join(buf))
                    buf = []
                out.append(ln)
            else:
                buf.append(ln.strip())
        if buf:
            out.append(" ".join(buf))
    sents = []
    for para in out:
        if " | " in para:
            sents.append(para)
            continue
        sents.extend(s for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z0-9(\"'*])", para) if s.strip())
    return sents


def _refs_in(sent: str, known: set[str]) -> list[Ref]:
    refs: list[Ref] = []
    for r in _ids.find_refs(sent):
        refs.append(Ref(r.id, NONE, "", "", "", r.start, parent=_ids.is_parent_ref(sent, r.start)))
    for r in _ids.find_project_refs(sent, known):
        if not any(abs(x.start - r.start) < 2 for x in refs):
            refs.append(Ref(r.id, NONE, "", "", "", r.start, parent=_ids.is_parent_ref(sent, r.start)))
    for m in _SELF_RX.finditer(sent):
        refs.append(Ref("SELF", NONE, "", "", "", m.start()))
    refs.sort(key=lambda r: r.start)
    # attach revisions: a rev right after a doc id belongs to it; a lone rev is its own ref
    for m in _REV_RX.finditer(sent):
        rv = parse_revision(m.group(1))
        if rv.scheme == "none":
            continue
        prev = [r for r in refs if r.start < m.start()]
        if prev and prev[-1].rev.scheme == "none" and m.start() - prev[-1].start <= len(prev[-1].doc or "") + 14 \
                and prev[-1].doc != "SELF":
            prev[-1].rev = rv
        else:
            refs.append(Ref(None, rv, "", "", "", m.start()))
    for r in refs:
        if r.doc and r.doc != "SELF":
            tail = sent[r.start + len(r.doc):r.start + len(r.doc) + 60]
            md = re.match(r"[^;|]{0,25}?\b(?:dated|of|issued)\s+(.{6,25})", tail)
            if md:
                fd = find_dates(md.group(1))
                if fd:
                    r.date = fd[0].date
    for m in _SCOPE_RX.finditer(sent):
        prev = [r for r in refs if r.start < m.start()]
        scope = f"{m.group(1).capitalize().rstrip('s.')} {m.group(2)}"
        if prev and m.start() - prev[-1].start < 60:
            prev[-1].scope = prev[-1].scope or scope
    refs.sort(key=lambda r: r.start)
    # bind lone revisions: 'Rev A of M-PID-103' forward; else the nearest preceding doc id;
    # before any doc id: the only doc id of the sentence if there is exactly one, else SELF
    ids_in = [r for r in refs if r.doc not in (None, "SELF")]
    distinct = {_ids.compact(r.doc) for r in ids_in}
    ctx = None
    for r in refs:
        if r.doc is not None:
            ctx = r
            continue
        nxt = [x for x in ids_in if x.start > r.start]
        gap = sent[r.start:nxt[0].start] if nxt else ""
        if nxt and re.fullmatch(r"\S+(?:\s+\S+)?\s+of\s+(?:the\s+)?", gap):
            r.doc, r.parent = nxt[0].doc, nxt[0].parent
        elif ctx is not None:
            # 'Annual Supplement to NIST HB 135, 2024 edition | superseded by the 2025 edition':
            # the edition is one of the supplement, so it inherits the parent reading
            r.doc, r.parent = ctx.doc, ctx.parent
        elif len(distinct) == 1 and not any(x.doc == "SELF" for x in refs):
            r.doc, r.parent = ids_in[0].doc, ids_in[0].parent
        else:
            r.doc = "SELF"
    return refs


def _ck(doc_id: str) -> str:
    """Compact id for matching; 'Section 31 20 00' == '31 20 00' == 'Spec 312000'."""
    return _ids.compact(re.sub(r"(?i)^\s*(?:section|spec(?:ification)?|specs?)\s+(?=\d)", "", doc_id or ""))


def extract_statements(rec: DocRecord, known: set[str], max_chars: int = 80000) -> list[Statement]:
    text = rec.text[:max_chars]
    out: list[Statement] = []
    origin = rec.path
    head_zone = len(rec.doctext.first_page[:900]) if rec.doctext else 0
    pos = 0
    for sent in _sentences(text):
        here = text.find(sent[:40], pos)
        if here >= 0:
            pos = here
        if not re.search(r"supersed|replace|cancel|withdrawn|void|obsolete|archive|record only|reference only|"
                         r"for information|governs|current|adopted|not this|another building|other (?:project|scope)|"
                         r"rescind|in force", sent, re.I):
            continue
        refs = _refs_in(sent, known)
        if pos > 20000:
            refs = [r for r in refs if r.doc != "SELF"]   # 'this document' deep in a standard: about something else
        if not refs:
            continue
        snippet = sent.strip()[:220]
        is_row = " | " in sent
        if not is_row and len({r.doc for r in refs if r.doc not in (None, "SELF")}) >= 3 and len(sent) > 300:
            continue  # a table flattened into running text: rows cannot be told apart
        # ---- X supersedes Y
        handled = False
        sup_subjects: set = set()
        for m in _SUP_KW.finditer(sent):
            if re.match(r"superseded", m.group(0), re.I):
                continue
            before = [r for r in refs if r.start < m.start()]
            after = [r for r in refs if r.start > m.start()]
            subj = before[-1] if before else (Ref("SELF") if pos <= head_zone or _SELF_RX.search(sent) else None)
            if subj is not None and subj.doc == "SELF" and pos > 20000:
                subj = None
            if subj is not None:
                handled = True
                sup_subjects.add((subj.doc, subj.rev))
            if subj is None or not after:
                continue
            # "supersedes it" / "supersedes all previous revisions"
            objs = []
            stop = re.search(r"[;|]", sent[m.end():])
            lim = m.end() + stop.start() if stop else len(sent)
            for r in after:
                if r.start <= lim:
                    objs.append(r)
            for o in objs or after[:1]:
                out.append(Statement(subj, "supersedes", o, snippet, origin, 2.5))
            handled = True
        if re.search(r"supersedes all (?:previous|prior|earlier) (?:revisions|issues|editions)", sent, re.I):
            subj = [r for r in refs if r.start < sent.lower().find("supersedes")]
            out.append(Statement(subj[-1] if subj else Ref("SELF"), "supersedes",
                                 Ref("ALL_PREVIOUS"), snippet, origin, 2.5))
            handled = True
        for m in _SUP_BY.finditer(sent):
            if _hypothetical(sent, m.start()):
                handled = True
                continue
            before = [r for r in refs if r.start < m.start()]
            after = [r for r in refs if r.start > m.start()]
            subj = before[-1] if before else None
            if is_row and before:
                subj = before[0]
            if subj is not None and subj.doc == "SELF" and pos > 3000:
                continue
            if subj is None and re.search(r"(?i)\b(?:table|figure|fig\.|section|appendix|chapter|note|item|results?|values?|"
                                          r"data|tables?\s+\w+)\s*[\w.\-]*\s*(?:results?|values?|data)?\s*(?:are|is|were|was)?\s*$",
                                          sent[:m.start()]):
                continue   # 'Table 2 results superseded by DD-04': a part of some other document, not this one
            if subj is None:
                # '... SUPERSEDED BY REVISION C' with no subject: the document itself, but only in its
                # title block / first lines, and never 'superseded by this document'
                if pos <= head_zone and not (after and after[0].doc == "SELF"):
                    subj = Ref("SELF")
                else:
                    continue
            if after and after[0].doc == "SELF" and subj.doc == "SELF":
                continue
            if after:
                out.append(Statement(after[0], "supersedes", subj, snippet, origin, 2.5))
            st = "cancelled" if "cancel" in m.group(0).lower() else "superseded"
            out.append(Statement(subj, st, None, snippet, origin, 2.5))
            handled = True
        if re.search(r"(?:supersedes|replaces)\s+(?:it|them)\b", sent, re.I):
            out.append(Statement(Ref("SELF"), "superseded", None, snippet, origin, 2.5))
            handled = True
        # refs right after 'superseded by' are the superseding document, never a status subject
        superseders = {id(r) for m in _SUP_BY.finditer(sent) for r in refs if 0 <= r.start - m.end() <= 6}
        # 'Superseded on | 04/30/2025 by CEL-2025-Q2': whatever follows 'by' is the agent, not the subject
        superseders |= {id(r) for r in refs if r.doc not in (None, "SELF") and _BY_AGENT.search(sent[max(0, r.start - 12):r.start])}
        refs_status = [r for r in refs if id(r) not in superseders]
        # ---- status words about a referenced doc
        clauses = re.split(r";|(?<=\.)\s", sent) if not is_row else [sent]
        off = 0
        for cl in clauses:
            cstart = sent.find(cl, off)
            off = max(off, cstart)
            cend = cstart + len(cl)
            crefs = [r for r in refs_status if cstart <= r.start < cend]
            for st, m in classify_status_text(cl):
                if st in ("issued",):
                    continue
                if handled and st in ("superseded", "cancelled"):
                    continue
                if st in NEGATIVE and _hypothetical(cl, m.start()):
                    continue
                k = cstart + m.start()
                its = re.search(r"\bits\s+(?:\w+\s+){0,2}?(Table|Section|Paragraph|Clause|Figure|Note|Appendix|"
                                r"Annex|Article|Item|Sheet|Chapter)s?\s+([A-Z]?\d[\w.\-()]*|[A-Z])\b", cl)
                if its and st in NEGATIVE:
                    owners = [r for r in refs if r.start < cstart + its.start() and r.doc not in (None, "SELF")]
                    if owners:
                        o = owners[-1]
                        out.append(Statement(Ref(o.doc, o.rev, f"{its.group(1)} {its.group(2)}"), "partial_" + st,
                                             None, snippet, origin, 2.5))
                        break
                if is_row:
                    subj = crefs[0] if crefs and crefs[0].doc != "SELF" else None
                    if subj is not None and subj.rev.scheme == "none":
                        revs = [r for r in crefs[1:] if r.doc == subj.doc and r.rev.scheme != "none"]
                        if revs:
                            subj = Ref(subj.doc, revs[0].rev, subj.scope)
                else:
                    before = [r for r in crefs if r.start < k]
                    after = [r for r in crefs if r.start > k]
                    subj = before[-1] if before else (
                        after[0] if after and st != "current" and after[0].doc != "SELF" else None)
                    adj = [r for r in after if r.rev.scheme != "none" and r.start - (cstart + m.end()) <= 3]
                    if adj and st in NEGATIVE:
                        subj = adj[0]   # '... with its superseded revision B' 
                if subj is not None and (subj.doc, subj.rev) in sup_subjects:
                    continue  # 'This report supersedes ... adjacent parcel' is not a status of the report
                if subj is None or (subj.doc == "SELF" and pos > 3000):
                    continue  # 'this document' deep inside a standard is usually about something else
                if st == "current" and re.search(r"current (?:edition|revision|version) of\b", cl, re.I) \
                        and subj.rev.scheme == "none":
                    continue  # generic 'use the current edition of ...' says nothing about a member
                w = 2.5 if st != "current" else 2.0
                if subj.scope and st in NEGATIVE:
                    # partial: '... its Table 2 results ... are superseded'
                    out.append(Statement(subj, "partial_" + st, None, snippet, origin, w))
                    continue
                out.append(Statement(Ref(subj.doc, subj.rev, subj.scope), st, None, snippet, origin, w))
                break  # one status per clause
    # folder rules: 'Documents in 90_archive are superseded'
    for m in re.finditer(r"(?:documents|files|items|drawings|sheets)\s+(?:in|under)\s+(?:the\s+)?[`'\"]?([\w./-]+?)[`'\"]?"
                         r"(?:\s+(?:folder|directory))?\s+(?:are|is)\s+(superseded|cancell?ed|withdrawn|for information|"
                         r"for record|archived|for reference)", text, re.I):
        st = classify_status_text(m.group(2))[0][0]
        out.append(Statement(Ref("FOLDER", NONE, "", "", m.group(1).strip("/")), st, None,
                             m.group(0)[:200], origin, 2.5))
    return out


# --------------------------------------------------------------------------- transmittals
_DOC_HDR = re.compile(r"^(?:document|doc\.?|title|drawing|sheet|description|item|file|standard|reference|"
                      r"document\s*(?:no\.?|number|title|/ title)|dwg|deliverable)", re.I)
_REV_HDR = re.compile(r"rev|issue|edition|version|amend|change", re.I)
_STATUS_HDR = re.compile(r"status|remark|disposition|note|action|purpose|standing|use", re.I)
_DATE_HDR = re.compile(r"date|issued", re.I)


@dataclass
class TransmittalRow:
    origin: str
    doc_text: str
    rev: Rev
    date: object
    status_text: str
    status: str
    weight: float
    scope: str = ""
    row: list = field(default_factory=list)


def parse_status_tables(rec: DocRecord) -> list[TransmittalRow]:
    """Rows of transmittal / document-register / adoption tables found in a document."""
    out = []
    dt = rec.doctext
    if not dt:
        return out
    for tb in dt.tables:
        hi = None
        for i, row in enumerate(tb[:8]):
            cells = [c.strip().lower() for c in row]
            has_doc = any(_DOC_HDR.match(c) for c in cells if c)
            has_rev = any(_REV_HDR.search(c) for c in cells if c and not _DOC_HDR.match(c))
            has_st = any(_STATUS_HDR.search(c) for c in cells if c)
            if has_doc and (has_rev or has_st) and sum(1 for c in cells if c) >= 2:
                hi = i
                break
        if hi is None:
            continue
        hdr = [c.strip().lower() for c in tb[hi]]
        if any(re.search(r"\brfi\b|question|response|comment|submittal|reviewer|disposition|answer", c) for c in hdr):
            continue   # an RFI / submittal / comment log: its status column is about the RFI, not the document
        doc_cols = [i for i, c in enumerate(hdr) if c and _DOC_HDR.match(c)]
        rev_col = next((i for i, c in enumerate(hdr) if c and _REV_HDR.search(c) and i not in doc_cols), None)
        st_col = next((i for i, c in enumerate(hdr) if c and _STATUS_HDR.search(c) and i not in doc_cols), None)
        date_col = next((i for i, c in enumerate(hdr) if c and _DATE_HDR.search(c) and i not in doc_cols
                         and i not in (rev_col, st_col)), None)
        table_default = ""
        hdr_join = " ".join(hdr)
        if re.search(r"withdrawn|superseded", hdr_join):
            table_default = "superseded"
        elif re.search(r"current", hdr_join):
            table_default = "current"
        # a preceding caption ('2 Superseded revisions') is not in the table; look at row above
        for row in tb[hi + 1:]:
            cells = [c.strip() for c in row] + [""] * (len(hdr) - len(row))
            doc_txt = " ".join(cells[i] for i in doc_cols if i < len(cells) and cells[i])
            doc_txt = re.sub(r"^(?:Note|Item)\s+\d+\s+", "", doc_txt)
            if not doc_txt or _DOC_HDR.fullmatch(doc_txt.lower()):
                continue
            rev_txt = cells[rev_col] if rev_col is not None and rev_col < len(cells) else ""
            st_txt = cells[st_col] if st_col is not None and st_col < len(cells) else ""
            dte = cells[date_col] if date_col is not None and date_col < len(cells) else ""
            rv = parse_revision(rev_txt) if rev_txt else NONE
            if rv.scheme == "none" and rev_txt:
                rv = parse_revision("Rev " + rev_txt.split(",")[0]) if re.fullmatch(
                    r"[A-Z]{1,2}|\d{1,3}[A-Z]?", rev_txt.split(",")[0].strip()) else NONE
            if rv.scheme == "none":
                m = _REV_RX.search(doc_txt)
                if m:
                    rv = parse_revision(m.group(1))
            hits = classify_status_text(st_txt) if st_txt else []
            if not hits and table_default:
                status, weight = table_default, 3.0
            elif hits:
                kinds = [h[0] for h in hits]
                neg = [k for k in kinds if k in NEGATIVE]
                if "current" in kinds and neg and "supersed" in st_txt.lower() and \
                        _SCOPE_RX.search(st_txt):
                    status, weight = "current", 3.0
                elif neg:
                    status = sorted(neg, key=severity)[0]
                    weight = 3.0
                elif "current" in kinds:
                    status, weight = "current", 3.0
                elif table_default:
                    status, weight = table_default, 3.0
                else:
                    status, weight = "issued", 1.0
            else:
                status, weight = "issued", 0.5
            scope = ""
            if status == "current" and re.search(r"supersed", st_txt, re.I):
                ms = _SCOPE_RX.search(st_txt)
                scope = f"{ms.group(1).capitalize()} {ms.group(2)}" if ms else ""
            out.append(TransmittalRow(rec.path, doc_txt, rv, find_dates(dte)[0].date if find_dates(dte) else None,
                                      st_txt, status, weight, scope, cells))
    return out


# ------------------------------------------------------------------------------- corpus
class Corpus:
    """Inventory + supersession evidence + per-document resolution for one project folder."""

    def __init__(self, records: list[DocRecord], root: str = "", letters_before_numbers: bool = False):
        self.root = root
        self.records = records
        self.letters_before_numbers = letters_before_numbers
        self.families = group_families(records)
        self.family_of = {r.path: f for f, ms in self.families.items() for r in ms}
        self.known = {_ids.norm_id(r.doc_id) for r in records if r.doc_id} | \
                     {_ids.norm_id(a) for r in records for a in r.alt_ids}
        self.statements: list[Statement] = []
        self.rows: list[TransmittalRow] = []
        for r in records:
            if r.doctext is None or r.kind in ("ifc", "json") or r.name.lower() in ("task.md",):
                continue
            self.statements.extend(extract_statements(r, self.known))
            self.rows.extend(parse_status_tables(r))
        self.conflicts: list[str] = []
        self.ambiguities: list[str] = []
        self.resolutions: dict[str, Resolution] = {}
        self._clause_cache: dict = {}
        self._resolve()

    # ---------------------------------------------------------------- matching refs to records
    def match(self, doc: str | None, rev: Rev = NONE, origin: str | None = None, title: str = "",
              path: str = "") -> list[DocRecord]:
        """Records a reference points at (all family members if no revision is given)."""
        if path:
            hits = [r for r in self.records if r.relpath.endswith(path) or path.endswith(r.relpath)]
            if hits:
                return hits
        cands: list[DocRecord] = []
        if doc == "SELF" and origin:
            fam = self.family_of.get(origin)
            cands = list(self.families.get(fam, []))
            if rev.scheme == "none":
                return [r for r in cands if r.path == origin]
        elif doc:
            k = _ck(doc)
            cands = [r for r in self.records if r.doc_id and _ck(r.doc_id) == k]
            if not cands:
                cands = [r for r in self.records if any(_ids.compact(a) == k for a in r.alt_ids)]
            if not cands and re.search(r"\d$", doc.strip()):
                # a part named for a document of its sections: '29 CFR 1926' -> '29 CFR 1926.650'
                pre = re.sub(r"\s+", " ", doc.strip()).upper() + "."
                cands = [r for r in self.records if r.doc_id and
                         re.sub(r"\s+", " ", r.doc_id.strip()).upper().startswith(pre)]
            if not cands and len(k) >= 4:
                cands = [r for r in self.records if r.doc_id and _ids.compact(r.doc_id).startswith(k)
                         and len(_ids.compact(r.doc_id)) - len(k) <= 2 and not
                         re.match(r"[A-Z]", _ids.compact(r.doc_id)[len(k):] or "0")]
            if cands and title:
                tw = set(_ids.title_words(title)) - set(_ids.title_words(doc))
                if tw:
                    scored = [(len(tw & set(_title_key_words(r) + _ids.title_words(r.title))), r) for r in cands]
                    best = max(s for s, _ in scored)
                    if best > 0:
                        cands = [r for s, r in scored if s == best]
        if not cands and (title or doc):
            tw = set(_ids.title_words(title or doc or ""))
            if len(tw) >= 2:
                scored = []
                for r in self.records:
                    rw = set(_title_key_words(r)) | set(_ids.title_words(r.title))
                    if tw <= rw or _ids.jaccard(tw, rw) >= 0.6:
                        scored.append(r)
                cands = scored
        return self._by_rev(cands, rev)

    def match_children(self, parent: str, rev: Rev = NONE) -> list[DocRecord]:
        """Records that describe themselves as a companion of ``parent`` ('Annual Supplement to NIST
        Handbook 135', 'Commentary on ...'), filtered by the revision / edition asked for."""
        k = _ck(parent)
        cands = [r for r in self.records if any(_ck(p) == k for p in r.parent_ids)]
        return self._by_rev(cands, rev)

    @staticmethod
    def _by_rev(cands: list[DocRecord], rev: Rev) -> list[DocRecord]:
        if rev.scheme != "none":
            same = [r for r in cands if r.revision.scheme == rev.scheme and r.revision.key == rev.key]
            if not same and rev.scheme == "edition":
                yr = rev.key[0]
                same = [r for r in cands if r.revision.scheme == "none" and (
                    (r.date and r.date.year == yr) or (r.edition_date and r.edition_date.year == yr)
                    or str(yr) in Path(r.path).stem)]
            if not same and rev.scheme in ("alpha", "num"):
                same = [r for r in cands if r.revision.scheme in ("alpha", "num", "alnum") and
                        compare(r.revision, rev) == 0]
            return same
        return cands

    def match_statement(self, ref: "Ref", origin: str) -> list[DocRecord]:
        orec = next((r for r in self.records if r.path == origin), None)
        if orec is not None and ref.doc not in (None, "SELF") and ref.rev.scheme == "none" and orec.doc_id and \
                _ids.compact(ref.doc) == _ids.compact(orec.doc_id):
            return [orec]   # a document naming its own number without a revision talks about itself
        if ref.parent and ref.doc not in (None, "SELF"):
            return self.match_children(ref.doc, ref.rev)
        hits = self.match(ref.doc, ref.rev, origin)
        if ref.doc not in (None, "SELF"):
            hits = [r for r in hits if r.kind not in ("json", "csv") or
                    _ids.norm_id(r.doc_id or "") == _ids.norm_id(ref.doc)]
            # a published standard named in text is not a data file that carries its number
            if _ids.find_standard_refs(ref.doc):
                hits = [r for r in hits if r.id_kind == "standard" or r.kind in ("pdf", "docx", "xml", "text")]
        return hits

    def _row_targets(self, row: TransmittalRow) -> list[DocRecord]:
        txt = row.doc_text
        if re.search(r"[/\\]|\.\w{2,4}$", txt):
            hits = self.match(None, NONE, path=txt.strip())
            if hits:
                return hits
        refs = _ids.find_refs(txt)
        out = []
        parents = [r for r in refs[:3] if _ids.is_parent_ref(txt, r.start)]
        # a narrow PDF cell wraps mid-word ('Tentati\nve Map\nApprov\nal'): offer both readings
        title = txt.replace("\n", " ")
        if "\n" in txt:
            title += " " + re.sub(r"(?<=[a-z])\n(?=[a-z])", "", txt).replace("\n", " ")
        for r in refs[:3]:
            if r not in parents:
                out.extend(self.match(r.id, row.rev, title=title))
        if len(set(out)) > 1:
            # 'TM-22-500041 (approved 03/14/2022)': the dated issue, when one candidate carries that date
            dates = {d.date for d in find_dates(txt)} | ({row.date} if row.date else set())
            dated = [r for r in out if r.date in dates or (r.edition_date and r.edition_date in dates)]
            if dated:
                out = dated
        if refs and not out:
            # 'Annual Supplement to NIST Handbook 135, 2025 edition': the row names a companion
            for r in parents:
                out.extend(self.match_children(r.id, row.rev))
        if not refs:
            out = self.match(None, row.rev, title=txt)
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------------- resolution
    def _resolve(self):
        ev: dict[str, list[Evidence]] = defaultdict(list)
        sup_by: dict[str, set[str]] = defaultdict(set)
        partial: dict[str, list[tuple[str, str]]] = defaultdict(list)
        notes: dict[str, list[str]] = defaultdict(list)
        by_path = {r.path: r for r in self.records}
        for r in self.records:
            ev[r.path].extend(r.self_status)
        origin_negative = {r.path for r in self.records
                           if any(e.status in NEGATIVE and e.weight >= 2 for e in r.self_status)}

        def add(target: DocRecord, status, source, snippet, weight, origin):
            if origin in origin_negative and origin != target.path:
                weight = min(weight, 1.0)   # a superseded document's claims about others are weak
            ev[target.path].append(Evidence(status, source, snippet, weight, origin))

        # statements
        for s in self.statements:
            if s.subject.doc == "FOLDER":
                for r in self.records:
                    if f"/{s.subject.path}/" in f"/{r.relpath}" or r.relpath.startswith(s.subject.path + "/"):
                        add(r, s.status, "folder rule", s.snippet, s.weight, s.origin)
                continue
            if s.status == "supersedes":
                newer = self.match_statement(s.subject, s.origin)
                if s.obj.doc == "ALL_PREVIOUS":
                    fam = self.family_of.get(s.origin)
                    me = by_path[s.origin]
                    for r in self.families.get(fam, []):
                        c = compare(r.revision, me.revision, letters_before_numbers=self.letters_before_numbers)
                        if r.path != me.path and (c == -1 or (c is None and r.date and me.date and r.date < me.date)):
                            add(r, "superseded", "statement", s.snippet, 2.5, s.origin)
                            sup_by[r.path].add(me.label())
                    continue
                older = self.match_statement(s.obj, s.origin)
                if s.obj.doc == "SELF" and s.obj.rev.scheme == "none":
                    older = [by_path[s.origin]]
                if s.obj.scope and older:
                    for r in older:
                        partial[r.path].append((s.obj.scope, s.snippet))
                    continue
                newer_paths = {r.path for r in newer}
                origin_rec = by_path.get(s.origin)
                subj_id = origin_rec.doc_id if s.subject.doc == "SELF" and origin_rec else s.subject.doc
                obj_id = origin_rec.doc_id if s.obj.doc == "SELF" and origin_rec else s.obj.doc
                same_id = bool(subj_id and obj_id and _ids.compact(subj_id) == _ids.compact(obj_id))
                named = newer
                if not named and s.subject.rev.scheme != "none" and subj_id:
                    # 'Rev C supersedes Rev A' where the Rev C file's content says Rev D: name that file,
                    # not a 'Rev C' that is no record (the mismatch itself is flagged on the file)
                    named = [r for r in self.records if r.doc_id and _ck(r.doc_id) == _ck(subj_id)
                             and r.name_revision.scheme != "none" and compare(r.name_revision, s.subject.rev) == 0]
                sup_label = named[0].label() if named else (
                    f"{subj_id or '?'} {s.subject.rev.label if s.subject.rev.scheme != 'none' else ''}".strip())
                for r in older:
                    if r.path in newer_paths:
                        continue
                    if s.obj.date and r.date and abs((s.obj.date - r.date).days) > 31 and \
                            not (r.edition_date and abs((s.obj.date - r.edition_date).days) <= 31):
                        continue   # the statement names another (dated) edition, not this file
                    ref_new = newer[0] if newer else None
                    if same_id and s.obj.rev.scheme == "none":
                        # 'This UFC supersedes UFC 3-520-01 dated 2015' / 'Change 1 supersedes ...':
                        # only a member shown to be OLDER than the superseding issue is hit
                        if ref_new is not None:
                            c = compare(r.revision, ref_new.revision, letters_before_numbers=self.letters_before_numbers)
                            older_ok = c == -1 or (c is None and r.date and ref_new.date and r.date < ref_new.date)
                        else:
                            c = compare(r.revision, s.subject.rev, letters_before_numbers=self.letters_before_numbers)
                            older_ok = c == -1
                        if not older_ok:
                            continue
                    if ref_new is not None and r.date and ref_new.date and r.date > ref_new.date and \
                            self.family_of.get(r.path) == self.family_of.get(ref_new.path):
                        continue   # a document cannot supersede a later issue of itself
                    if ref_new is None and s.subject.rev.scheme != "none" and \
                            self.family_of.get(r.path) == self.family_of.get(s.origin) and \
                            compare(r.revision, s.subject.rev, letters_before_numbers=self.letters_before_numbers) in (0, 1):
                        continue
                    add(r, "superseded", "statement", s.snippet, s.weight, s.origin)
                    sup_by[r.path].add(sup_label)
                continue
            targets = self.match_statement(s.subject, s.origin)
            if s.status.startswith("partial_"):
                for r in targets:
                    partial[r.path].append((s.subject.scope, s.snippet))
                continue
            for r in targets:
                if s.status == "current" and s.subject.rev.scheme == "none" and len(self.families.get(
                        self.family_of.get(r.path), [])) > 1:
                    continue   # 'X governs' without a revision does not pick a member
                add(r, s.status, "statement", s.snippet, s.weight, s.origin)

        # transmittal / register / adoption rows
        current_listed: dict[str, list[tuple[DocRecord, TransmittalRow]]] = defaultdict(list)
        for row in self.rows:
            targets = self._row_targets(row)
            for r in targets:
                if row.rev.scheme == "none" and len(self.families.get(self.family_of.get(r.path), [])) > 1 \
                        and row.status in ("current", "issued"):
                    notes[r.path].append(f"listed without revision in {Path(row.origin).name}: {row.doc_text[:60]}")
                    continue
                add(r, row.status, "transmittal", f"{row.doc_text} | {row.rev.raw} | {row.status_text}"[:200],
                    row.weight, row.origin)
                if row.scope:
                    partial[r.path].append((row.scope, row.status_text))
                if row.status == "current" and row.rev.scheme != "none":
                    current_listed[self.family_of[r.path]].append((r, row))
        for fam, lst in current_listed.items():
            cur_paths = {r.path for r, _ in lst}
            for m in self.families[fam]:
                if m.path not in cur_paths:
                    add(m, "superseded", "implied by current list", f"{Path(lst[0][1].origin).name} lists "
                        f"{lst[0][0].label()} as current", 1.5, lst[0][1].origin)
                    sup_by[m.path].add(lst[0][0].label())

        # ordering within each family
        for fam, members in self.families.items():
            if len(members) < 2:
                continue
            self_neg = {m.path for m in members
                        if any(e.status in NEGATIVE and e.weight >= 2.0 for e in m.self_status)}
            for a in members:
                newer = []
                for b in members:
                    if a is b or b.path in self_neg:
                        continue   # a copy marked superseded / cancelled on itself supersedes nothing
                    c = compare(a.revision, b.revision, letters_before_numbers=self.letters_before_numbers)
                    if c == -1:
                        newer.append(b)
                    elif c is None and a.date and b.date and a.date < b.date and \
                            (a.revision.scheme == "none" or b.revision.scheme == "none" or
                             a.revision.scheme != b.revision.scheme):
                        newer.append(b)
                if newer:
                    add(a, "superseded", "ordering", "newer in family: " + ", ".join(n.label() for n in newer),
                        1.0, "")
                    sup_by[a.path].update(n.label() for n in newer)
            # ambiguity: members with neither comparable revisions nor dates
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    c = compare(a.revision, b.revision, letters_before_numbers=self.letters_before_numbers)
                    if same_bytes(a, b):
                        notes[a.path].append(f"identical copy: {b.relpath}")
                        notes[b.path].append(f"identical copy: {a.relpath}")
                        continue
                    if c is None and not (a.date and b.date and a.date != b.date) and a.kind == b.kind:
                        self.ambiguities.append(
                            f"[{fam}] cannot order {a.relpath} ({a.revision.label or 'no rev'}, {a.date}) vs "
                            f"{b.relpath} ({b.revision.label or 'no rev'}, {b.date}); relying on explicit statements only")
                    elif c == 0 and a.kind == b.kind and a.date == b.date and \
                            not ({a.path, b.path} & self_neg):   # a marked superseded print is no rival
                        self.ambiguities.append(f"[{fam}] same revision twice: {a.relpath} and {b.relpath}")

        # decide
        for r in self.records:
            evs = ev[r.path]
            fam = self.family_of[r.path]
            neg = [e for e in evs if e.status in NEGATIVE]
            pos = [e for e in evs if e.status in ("current", "issued")]
            prelim = [e for e in evs if e.status == "preliminary"]
            wneg = max((e.weight for e in neg), default=0.0)
            wpos = max((e.weight for e in pos), default=0.0)
            status = "current"
            if neg and wneg > wpos:
                top = [e for e in neg if e.weight == wneg]
                status = sorted((e.status for e in top), key=severity)[0]
            elif neg and wneg == wpos and wneg >= 2.5:
                status = "conflict"
                self.conflicts.append(
                    f"[{fam}] {r.relpath}: " + " VS ".join(
                        f"{e.status} ({e.source} @{Path(e.origin).name or '-'}: {e.snippet[:80]})"
                        for e in sorted([*[x for x in neg if x.weight == wneg], *[x for x in pos if x.weight == wpos]],
                                        key=lambda e: e.status)))
            elif neg and wpos > wneg and any(e.weight >= 2.0 and e.source not in ("ordering", "implied by current list")
                                             for e in neg):
                self.conflicts.append(
                    f"[{fam}] {r.relpath}: resolved CURRENT ({pos[0].source}: {pos[0].snippet[:80]}) over "
                    f"{neg[0].status} ({neg[0].source}: {neg[0].snippet[:80]}) - check")
            elif prelim and not pos:
                status = "preliminary"
            if status == "current" and not pos and len(self.families[fam]) > 1:
                others_cur = [m for m in self.families[fam] if m is not r and not same_bytes(m, r) and
                              not any(e.status in NEGATIVE and e.weight >= 1.0 for e in ev[m.path])]
                if others_cur:
                    status = "unknown"
                    if any(r.relpath in a and all(m.relpath in a for m in others_cur) for a in self.ambiguities):
                        others_cur = []
                if others_cur:
                    self.ambiguities.append(
                        f"[{fam}] more than one member could govern: {r.relpath} and "
                        + ", ".join(m.relpath for m in others_cur))
            if r.doctext is not None and r.doctext.ocr_pages:
                notes[r.path].append(f"text of pages {r.doctext.ocr_pages[:10]} read by OCR "
                                     f"({r.doctext.ocr.get('engine')}): lower confidence, check ids/revisions on the image")
            if r.flags and any(f.startswith("REVISION MISMATCH") for f in r.flags):
                notes[r.path].append("revision in file name and content disagree")
            sb = sorted(sup_by[r.path]) if status in NEGATIVE else []
            # 'E-601, E-601 Rev C': the bare number adds nothing to the revision that names it
            sb = [x for x in sb if not any(y != x and y.startswith(x + " ") for y in sb)]
            if r.label() in sb:
                # 'T-501 superseded by T-501': name the successor's file, the label cannot tell them apart
                succ = [m for m in self.families[fam] if m is not r and m.label() == r.label()
                        and not any(e.status in NEGATIVE and e.weight >= 2.0 for e in ev[m.path])]
                sb = sorted({x for x in sb if x != r.label()} | {f"{m.label()} ({m.name})" for m in succ}) \
                    if succ else sb
            res = Resolution(r, fam, status, status in ("current", "preliminary") , evs,
                             sb, partial[r.path], notes[r.path])
            if status == "preliminary":
                res.notes.append("preliminary issue: citable only if nothing later exists; check")
            self.resolutions[r.path] = res
        self.ambiguities = list(dict.fromkeys(self.ambiguities))

    # ---------------------------------------------------------------------------- queries
    def clause_index(self, rec):
        """Cached :class:`~plephys.docs.clauses.ClauseIndex` of a record."""
        from .clauses import index_document
        if rec.path not in self._clause_cache:
            self._clause_cache[rec.path] = index_document(rec)
        return self._clause_cache[rec.path]

    def resolution(self, rec_or_path) -> Resolution:
        p = rec_or_path.path if isinstance(rec_or_path, DocRecord) else str(rec_or_path)
        if p in self.resolutions:
            return self.resolutions[p]
        for r in self.records:
            if r.relpath == p or r.path.endswith(p):
                return self.resolutions[r.path]
        raise KeyError(p)

    def current(self, family: str | None = None) -> list[DocRecord]:
        fams = [family] if family else list(self.families)
        return [r for f in fams for r in self.families[f] if self.resolutions[r.path].citable]

    def find(self, text: str) -> list[DocRecord]:
        """Records named by a free-text document cell ('EOR-NDDC-A2-S01 Rev 2', 'UFC 3-301-01 Change 6',
        'OPR Building 4410 Rev B', a file name or a relative path)."""
        text = (text or "").strip()
        if not text:
            return []
        by_name = [r for r in self.records if r.name == text or r.relpath == text or r.relpath.endswith("/" + text)]
        if by_name:
            return by_name
        m = _REV_RX.search(text)
        rv = parse_revision(m.group(1)) if m else NONE
        refs = _ids.find_refs(text, None)
        refs += [x for x in _ids.find_project_refs(text, self.known) if all(abs(x.start - y.start) > 1 for y in refs)]
        refs += [x for x in _ids.find_csi_refs(text) if all(x.end <= y.start or x.start >= y.end for y in refs)]
        out: list[DocRecord] = []
        for r in refs:
            out.extend(self.match(r.id, rv, title=text))
            if out:
                break
        if not out:
            out = self.match(None, rv, title=text)
        if not out and refs:
            # an id the corpus does not know (e.g. a number printed only inside the file): match the title
            rest = text
            for r in sorted(refs, key=lambda x: -x.start):
                rest = rest[:r.start] + " " + rest[r.end:]
            if m:
                rest = rest.replace(m.group(0), " ")
            if len(_ids.title_words(rest)) >= 2:
                out = self.match(None, rv, title=rest)
        if not out and rv.scheme != "none":
            # the revision named is not in the corpus: return the family so the caller can see that
            for r in refs:
                fam = self.match(r.id, NONE, title=text)
                if fam:
                    return []
        return list(dict.fromkeys(out))

    def table(self) -> list[dict]:
        return [self.resolutions[r.path].row() for r in self.records]

    def report(self, only_families_with_issues: bool = False) -> str:
        lines = []
        for fam, members in sorted(self.families.items()):
            ress = [self.resolutions[m.path] for m in members]
            if only_families_with_issues and len(members) == 1 and ress[0].status == "current" and not ress[0].partial:
                continue
            lines.append(f"== {fam}")
            for res in sorted(ress, key=lambda x: (not x.citable, x.record.relpath)):
                e = sorted(res.evidence, key=lambda e: -e.weight)[:2]
                why = " | ".join(f"{x.status}<-{x.source}: {x.snippet[:70]}" for x in e)
                sb = f" superseded_by={','.join(res.superseded_by)}" if res.superseded_by else ""
                lines.append(f"   {'OK ' if res.citable else 'NO '} {res.status:13s} {res.record.relpath}{sb}")
                if why:
                    lines.append(f"        why: {why}")
                for sc, sn in res.partial:
                    lines.append(f"        PARTIAL: {sc} superseded/withdrawn: {sn[:100]}")
                for n in res.notes:
                    lines.append(f"        note: {n}")
        if self.conflicts:
            lines.append("== CONFLICTS (decide explicitly, cite the deciding document)")
            lines.extend("   " + c for c in self.conflicts)
        if self.ambiguities:
            lines.append("== AMBIGUITIES")
            lines.extend("   " + a for a in self.ambiguities)
        return "\n".join(lines)


def build_corpus(folder, skip: str | None = None, letters_before_numbers: bool = False) -> Corpus:
    """Inventory a folder and resolve document currency. ``skip``: regex of paths to leave out
    (e.g. bulk guide-spec libraries or raw data you do not need to cite)."""
    recs = inventory(folder, skip)
    return Corpus(recs, str(folder), letters_before_numbers)
