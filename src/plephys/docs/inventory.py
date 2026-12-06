"""Document inventory: walk a folder and identify every document.

For each file :func:`identify` reports doc id, title, revision, date, *self-declared* status,
issuer and project, each with the evidence snippet it was read from, plus flags (scanned pages,
watermarks, file-name vs content revision mismatch). Supersession *between* documents
(transmittals, "supersedes" statements, adoption tables) is resolved in :mod:`.currency`.

Self-status sources, strongest first: watermark on the pages; status words in the first lines
(title block / heading); "this revision/document ... is superseded/cancelled" sentences; file-name
tokens (``_SUPERSEDED``, ``_CANCELLED``, ``OTHER_SCOPE``, ``DRAFT``); folder names
(``_superseded/``, ``archive/``, ``_other_agencies/``, ``_reference*``).
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import ids as _ids
from .extract import OCR_MARK, DocText, extract
from .revision import NONE, Rev, find_dates, parse_revision

# status vocabulary, most severe first
STATUS_ORDER = ["cancelled", "superseded", "withdrawn", "void", "other_project", "other_agency",
                "not_adopted", "draft", "preliminary", "info_only", "conflict", "unknown", "current"]
NOT_CITABLE = {"cancelled", "superseded", "withdrawn", "void", "other_project", "other_agency",
               "not_adopted", "draft", "info_only", "conflict"}
NEGATIVE = NOT_CITABLE - {"conflict"}


def severity(status: str) -> int:
    return STATUS_ORDER.index(status) if status in STATUS_ORDER else len(STATUS_ORDER)


@dataclass
class Evidence:
    status: str
    source: str     # filename | folder | watermark | header | self-statement | transmittal | statement | ordering
    snippet: str
    weight: float
    origin: str = ""  # path of the document the evidence was read from

    def __repr__(self):
        o = f" @{Path(self.origin).name}" if self.origin else ""
        return f"<{self.status} via {self.source} w={self.weight}{o}: {self.snippet[:90]!r}>"


@dataclass(eq=False)
class DocRecord:
    path: str
    relpath: str
    kind: str
    doc_id: str | None = None
    id_kind: str = ""
    alt_ids: list[str] = field(default_factory=list)
    parent_ids: list[str] = field(default_factory=list)   # 'Annual Supplement to NIST Handbook 135' -> HB 135
    title: str = ""
    revision: Rev = NONE
    name_revision: Rev = NONE      # revision read from the file name (may disagree with the content)
    date: _dt.date | None = None
    edition_date: _dt.date | None = None
    issuer: str = ""
    project: str = ""
    self_status: list[Evidence] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    doctext: DocText | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def text(self) -> str:
        return self.doctext.text if self.doctext else ""

    @property
    def key(self) -> str:
        return _ids.norm_id(self.doc_id) if self.doc_id else ""

    def label(self) -> str:
        r = f" {self.revision.label}" if self.revision.scheme != "none" else ""
        if not self.doc_id and r and _ids.REV_IN_NAME.search(Path(self.name).stem):
            r = ""   # 'Schedule_RevD.xlsx' already says its revision
        return f"{self.doc_id or self.name}{r}"

    def row(self) -> dict:
        return {
            "path": self.relpath, "doc_id": self.doc_id or "", "title": self.title[:90],
            "revision": self.revision.label if self.revision.scheme != "none" else "",
            "date": self.date.isoformat() if self.date else "",
            "self_status": self.top_self_status(), "issuer": self.issuer[:60],
            "project": self.project[:60], "flags": "; ".join(self.flags),
        }

    def top_self_status(self) -> str:
        if not self.self_status:
            return ""
        return sorted(self.self_status, key=lambda e: (-e.weight, severity(e.status)))[0].status


# --------------------------------------------------------------------------- status patterns
_HDR_PATTERNS = [
    ("cancelled", re.compile(r"\bcancell?ed\b", re.I)),
    ("superseded", re.compile(r"\bsuperseded\b(?![\w ]{0,30}(?:number|no\.?)\s*:)", re.I)),
    ("withdrawn", re.compile(r"\bwithdrawn\b", re.I)),
    ("void", re.compile(r"\bvoid(?:ed)?\b", re.I)),
    ("other_project", re.compile(
        r"not (?:for |in )?(?:this|the) (?:project|site|building|scope|package|parcel)|other[ _-]scope|"
        r"another building|adjacent (?:parcel|site|building|property)|different (?:project|property|building|site)|"
        r"superseded project|for building \w+,? not building|not applicable to (?:this|the) (?:project|building|site)\b", re.I)),
    ("draft", re.compile(r"\bdraft\b(?! (?:our|the|a) )", re.I)),
    ("preliminary", re.compile(r"\bpreliminary\b|\bnot for construction\b|\bissued for (?:review|comment)\b", re.I)),
    ("info_only", re.compile(r"(?<!request )for information(?: only)?\b|\binformation only\b|reference only|record only|"
                             r"archive copy|do not use for design|must not be used", re.I)),
    ("current", re.compile(r"issued for construction|\bfor construction\b|\bconformed\b", re.I)),
]

_SELF_SUBJ = (r"\bthis (?:revision|document|addendum|edition|issue|version|letter|report|memo(?:randum)?|"
              r"standard|drawing|sheet|schedule|criteria|study|manual|section|ufc|ufm|method statement|"
              r"specification|procedure|record|copy|guide|plan|summary)\b")
_SELF_STATUS = re.compile(
    _SELF_SUBJ + r"[^.;]{0,80}?\b(?:is|has been|was|are|have been)\s+(?:hereby\s+|now\s+)?"
    r"(superseded|cancell?ed|withdrawn|void(?:ed)?|rescinded|obsolete|issued for information|for information only|"
    r"not in force|retained for record|for record only|not applicable)", re.I)

_STATUS_WORD_MAP = {
    "superseded": "superseded", "cancelled": "cancelled", "canceled": "cancelled", "withdrawn": "withdrawn",
    "void": "void", "voided": "void", "rescinded": "cancelled", "obsolete": "superseded",
    "issued for information": "info_only", "for information only": "info_only", "not in force": "superseded",
    "retained for record": "info_only", "for record only": "info_only", "not applicable": "other_project",
}

_NAME_STATUS = {
    "SUPERSEDED": "superseded", "CANCELLED": "cancelled", "CANCELED": "cancelled", "VOID": "void",
    "VOIDED": "void", "DRAFT": "draft", "OBSOLETE": "superseded", "WITHDRAWN": "withdrawn",
    "ARCHIVE": "info_only", "ARCHIVED": "info_only", "OLD": "superseded", "OTHERSCOPE": "other_project",
    "OTHERPROJECT": "other_project", "NOTFORCONSTRUCTION": "preliminary", "NFC": "preliminary",
    "PRELIM": "preliminary", "PRELIMINARY": "preliminary", "REFERENCEONLY": "info_only",
    "FORINFORMATION": "info_only", "INFOONLY": "info_only", "RECORDONLY": "info_only",
    "TEMPLATE": "info_only",
}

_FOLDER_STATUS = [
    (re.compile(r"supersed|obsolete|^_?old$|^void|withdrawn", re.I), "superseded"),
    (re.compile(r"cancel", re.I), "cancelled"),
    (re.compile(r"archive", re.I), "info_only"),
    (re.compile(r"other[_\s-]?agenc", re.I), "other_agency"),
    (re.compile(r"other[_\s-]?project|other[_\s-]?scope|adjacent", re.I), "other_project"),
    (re.compile(r"^_?reference.*(?:only|other)|for[_\s-]?info", re.I), "info_only"),
    (re.compile(r"^_?drafts?$", re.I), "draft"),
]

_WM_STATUS = {"CANCELLED": "cancelled", "CANCELED": "cancelled", "SUPERSEDED": "superseded",
              "VOID": "void", "DRAFT": "draft", "OBSOLETE": "superseded", "WITHDRAWN": "withdrawn",
              "PRELIMINARY": "preliminary", "NOT FOR CONSTRUCTION": "preliminary",
              "FOR INFORMATION ONLY": "info_only", "ARCHIVE": "info_only", "RESCINDED": "cancelled",
              "INACTIVE": "superseded", "SAMPLE": "info_only", "SPECIMEN": "info_only",
              "DO NOT USE": "superseded"}

_REV_TEXT = re.compile(
    r"(?<![A-Za-z])((?i:rev(?:ision)?|issue))\.?\s*[:#]?\s*(?i:no\.?\s*)?([A-Z]{1,2}\d{0,2}|\d{1,3}[A-Z]?)(?![A-Za-z0-9])")
_NOT_OWN_REV = re.compile(r"(?:supersed\w*|replac\w*|see|of|withdrawn|than|from|by|to|and|under|against|"
                          r"issued against|with|on|in|not on|added by|per|was|were|see also)\s*[:\-]?\s*$", re.I)
_CHANGE_TEXT = re.compile(r"\bChange\s+(\d{1,2})\s*,?\s*(\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{1,2},?\s+\d{4})?", re.I)
_AMD_TEXT = re.compile(r"\b(Amendment|Modification|Addendum)\s+(?:No\.?\s*|Number\s*)?(\d{1,4})\b", re.I)

_ORG = re.compile(
    r"([A-Z][\w&.,' -]{2,80}?(?:LLC|PLLC|L\.L\.C\.|Inc\.?|Corporation|Corp\.?|Company|Co\.|PC|P\.C\.|LLP|Ltd\.?|"
    r"Engineers|Associates|Group|Department[\w ,]*|Division|Directorate[\w ,]*|Agency|Authority|District|"
    r"Command|Office|Center|Centre|Corps of Engineers|Board|Commission|Services))\b")
_ISSUER_KEY = re.compile(r"(?m)(?:^|[·|]\s*)(?:From|FROM|Issued by|ISSUED BY|Prepared by|PREPARED BY|Author|Issuer)\s*[:\-]?\s*([^\n|·]{3,90})")
_PROJECT_KEY = re.compile(r"(?:^|\n|\s)(?:Project|Re|Subject|Job)\s*(?:No\.?|Number|name)?\s*[:\-]\s*([^\n|·]{3,100})", re.I)


def _head_lines(dt: DocText, n: int = 6) -> list[str]:
    """Title-block / heading lines. For spreadsheets only the title rows (<= 2 filled cells)."""
    if dt.kind in ("xlsx", "xls", "csv"):
        out = []
        for tb in dt.tables[:1]:
            for row in tb[:8]:
                cells = [c for c in row if c]
                if 0 < len(cells) <= 2:
                    out.append(" ".join(cells))
        return out[:n]
    if dt.kind in ("text", "eml"):
        # wrapped plain text / markdown: one heading line or paragraph per entry
        paras = []
        for block in re.split(r"\n\s*\n", dt.first_page[:6000]):
            ls = [x.strip() for x in block.splitlines() if x.strip()]
            if not ls:
                continue
            if ls[0].startswith("#") or len(ls) == 1:
                paras.extend(ls if all(x.startswith(("#", "*", "-", "|")) for x in ls) else [" ".join(ls)])
            else:
                paras.append(" ".join(ls))
        lines = paras
    else:
        lines = [ln.strip() for ln in dt.first_page.splitlines() if ln.strip() and ln.strip() != OCR_MARK]
    if dt.kind == "eml":
        lines = [ln for ln in lines if ln.lower().startswith("subject:")] + \
                [ln for ln in dt.text.split("\n\n", 1)[-1].splitlines() if ln.strip()][:n]
    return lines[:n]


def _header_text(dt: DocText, chars: int = 900) -> str:
    return dt.first_page[:chars]


def _name_status(path: Path, root: Path) -> list[Evidence]:
    ev = []
    for m in _ids.STATUS_IN_NAME.finditer(path.stem):
        key = re.sub(r"[\s_-]", "", m.group(1)).upper()
        st = _NAME_STATUS.get(key)
        if st:
            ev.append(Evidence(st, "filename", path.name, 2.0, str(path)))
    try:
        rel_parts = path.parent.relative_to(root).parts
    except ValueError:
        rel_parts = path.parent.parts[-3:]
    for part in rel_parts:
        for rx, st in _FOLDER_STATUS:
            if rx.search(part):
                ev.append(Evidence(st, "folder", part + "/", 1.5, str(path)))
                break
    return ev


_REVREF = re.compile(r"\b(?i:rev(?:ision)?|amendment|addendum|change)\.?\s*(?i:no\.?\s*)?([A-Z]{1,2}\d?|\d{1,4}[A-Z]?)\b")


def _other_subject_before(pre: str, own_id: str | None, own_rev: Rev) -> bool:
    """True if ``pre`` (text before a status word on one line) names a different doc or revision."""
    if re.search(r"supersed\w*\s*$|\bby\s*$", pre, re.I):
        return False
    if re.search(r"\bsupersedes\b|\breplaces\b", pre, re.I):
        return True   # 'This revision supersedes revision B, ... marked SUPERSEDED': about revision B
    own = _ids.norm_id(own_id) if own_id else ""
    for r in _ids.find_refs(pre):
        if own and _ids.norm_id(r.id) != own and not own.startswith(_ids.norm_id(r.id)):
            return True
    for m in _REVREF.finditer(pre):
        pre2 = pre[max(0, m.start() - 25):m.start()]
        if re.search(r"supersed\w*|replac\w*|by", pre2, re.I) and not re.search(r"supersedes", pre2, re.I):
            continue
        r = parse_revision(m.group(0))
        if r.scheme != "none" and (own_rev.scheme == "none" or (r.scheme, r.key) != (own_rev.scheme, own_rev.key)):
            return True
    return False


def _content_status(dt: DocText, own_id: str | None = None, own_rev: Rev = NONE) -> list[Evidence]:
    ev = []
    for w in dt.watermarks:
        st = _WM_STATUS.get(w)
        if st:
            ev.append(Evidence(st, "watermark", w, 3.0, dt.path))
    head = _head_lines(dt)
    for ln in head:
        for st, rx in _HDR_PATTERNS:
            mm = rx.search(ln)
            if mm and len(ln) > 170 and mm.group(0) != mm.group(0).upper():
                mm = None  # a body paragraph, not a title block / heading line
            if mm and st in ("superseded", "cancelled", "withdrawn", "void") and \
                    mm.group(0) != mm.group(0).upper() and len(ln) > 80 and not re.search(
                        r"superseded (?:by|in its entirety)|(?:is|has been|was) (?:superseded|cancell?ed|withdrawn)|"
                        r"[-(]\s*superseded", ln, re.I):
                mm = None  # 'Items marked superseded are in the archive' says nothing about this document
            if mm:
                if _other_subject_before(ln[:mm.start()], own_id, own_rev):
                    continue  # the line is about another document / revision
                # a header line that *says what this doc supersedes* is not a self-status
                if st == "superseded" and re.search(r"\bsupersedes\b", ln, re.I) and not \
                        re.search(r"superseded by|superseded\)|- superseded|\(superseded", ln, re.I):
                    continue
                ev.append(Evidence(st, "header", ln[:160], 2.5 if st != "current" else 1.0, dt.path))
    body = dt.first_page[:6000]
    if dt.kind not in ("xlsx", "xls"):
        body = dt.text[:15000]
    for m in _SELF_STATUS.finditer(body):
        st = _STATUS_WORD_MAP.get(m.group(1).lower())
        if st is None:
            w = m.group(1).lower()
            st = "cancelled" if w.startswith("cancel") else ("void" if w.startswith("void") else "superseded")
        s0 = max(0, m.start() - 20)
        ev.append(Evidence(st, "self-statement", body[s0:m.end() + 40].replace("\n", " "), 2.5, dt.path))
    return ev


def _find_own_revision(text: str, own_id: str | None = None, prefer: Rev = NONE) -> tuple[Rev, str]:
    """First revision mention that is this document's own (or ``prefer`` if it is among them)."""
    cands = _own_revision_candidates(text, own_id)
    for r, snip in cands:
        if prefer.scheme != "none" and (r.scheme, r.key) == (prefer.scheme, prefer.key):
            return r, snip
    return cands[0] if cands else (NONE, "")


def _own_revision_candidates(text: str, own_id: str | None = None) -> list[tuple[Rev, str]]:
    own = _ids.norm_id(own_id) if own_id else ""
    out = []
    for m in _REV_TEXT.finditer(text):
        pre = text[max(0, m.start() - 30):m.start()]
        if _NOT_OWN_REV.search(pre):
            continue
        refs = _ids.find_refs(text[max(0, m.start() - 40):m.start()])
        if refs and own and _ids.norm_id(refs[-1].id) != own:
            continue  # 'letter UP-4410 Rev 2' inside DD-03 is UP-4410's revision
        tok = m.group(2)
        if tok.upper() in {"NO", "OF", "BY"}:
            continue
        r = parse_revision(f"Rev {tok}")
        if r.scheme != "none":
            out.append((r, text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")))
    return out


def _revision_history(dt: DocText) -> tuple[Rev, str]:
    """Latest row of a revision-history table (columns like Rev | Date | Description)."""
    best, snip = NONE, ""
    for tb in dt.tables:
        if not tb:
            continue
        for hi, hdr in enumerate(tb[:6]):
            h = [c.lower() for c in hdr]
            if any(re.fullmatch(r"rev(?:ision)?\.?(?: no\.?)?|issue", c) for c in h) and \
                    any("date" in c for c in h) and any(re.search(r"descr|remark|purpose|reason|note", c) for c in h):
                ci = next(i for i, c in enumerate(h) if re.fullmatch(r"rev(?:ision)?\.?(?: no\.?)?|issue", c))
                for row in tb[hi + 1:]:
                    if ci < len(row) and row[ci]:
                        cell = re.sub(r"(?i)^\s*rev(?:ision)?\.?\s*", "", row[ci])   # 'Rev.4' in a Rev column
                        r = parse_revision(f"Rev {cell}")
                        if r.scheme != "none" and (best.scheme == "none" or
                                                   (best.scheme == r.scheme and r.key > best.key)):
                            best, snip = r, " | ".join(row)[:120]
                break
    return best, snip


def identify(path, root=None, dt: DocText | None = None) -> DocRecord:
    """Identify one document (id, title, revision, date, issuer, project, self-status)."""
    p = Path(path)
    root = Path(root) if root else p.parent
    dt = dt or extract(p)
    try:
        rel = str(p.relative_to(root))
    except ValueError:
        rel = p.name
    rec = DocRecord(str(p), rel, dt.kind, doctext=dt)
    if dt.error:
        rec.flags.append(f"extract error: {dt.error[:80]}")
    if dt.ocr_pages:
        conf = dt.ocr.get("mean_confidence")
        rec.flags.append(f"OCR text (lower confidence) on scanned pages {dt.ocr_pages[:20]} "
                         f"[{dt.ocr.get('engine')}, mean conf {conf}]")
    unread = [p for p in dt.scanned_pages if p not in dt.ocr_pages]
    if unread:
        rec.flags.append(f"scanned/no-text pages: {unread[:20]} (read by vision/OCR)")
    if dt.watermarks:
        rec.flags.append("watermark: " + ",".join(dt.watermarks))
    stem = p.stem
    spaced = stem.replace("_", " ")
    header = _header_text(dt)

    # ---- doc id
    std_name = _ids.find_standard_refs(spaced)
    std_name = [r for r in std_name if r.start <= 3]
    proj_name = []
    name_parents = []

    def _id_tok(tok):
        return bool((re.fullmatch(r"[A-Z][A-Z0-9]{0,7}(?:-[A-Z0-9]{1,8}){1,5}", tok) and
                     _ids._plausible_project_id(tok)) or re.fullmatch(r"[A-Z]{1,4}\d{5,}", tok))
    toks = _ids.name_tokens(stem)
    for k, tok in enumerate(toks):
        if re.fullmatch(r"(?i)rev\w{0,3}|superseded|cancell?ed", tok):
            break
        if _id_tok(tok):
            # '74213_BP-2_S-101': a run of numbers names project > package > sheet; the document is
            # the LAST of the run, the earlier ones are its containers
            run = [tok]
            for nxt in toks[k + 1:]:
                if not _id_tok(nxt):
                    break
                run.append(nxt)
            proj_name.append(run[-1])
            name_parents = run[:-1]
            break
    csi_name = _ids.find_csi_refs(spaced)
    csi_name = [r for r in csi_name if r.start <= 6]
    if not csi_name:
        m6 = re.match(r"^(?:Spec(?:ification)?|Section|Sec)?[\s_]*(\d{2})(\d{2})(\d{2})(?:[\s_]|$)", stem, re.I)
        if m6:
            csi_name = [_ids.DocRef(f"{m6.group(1)} {m6.group(2)} {m6.group(3)}", "csi")]
    if std_name:
        rec.doc_id, rec.id_kind = std_name[0].id, "standard"
        rec.issuer = std_name[0].issuer
        rec.evidence["doc_id"] = f"file name: {p.name}"
    elif proj_name:
        rec.doc_id, rec.id_kind = proj_name[0], "project"
        rec.evidence["doc_id"] = f"file name: {p.name}"
        rec.parent_ids.extend(name_parents)
    elif csi_name:
        rec.doc_id, rec.id_kind = "Section " + csi_name[0].id, "csi"
        rec.evidence["doc_id"] = f"file name: {p.name}"
    # header ids (title block): adopted only when the file name carries no id
    first2 = "\n".join(_head_lines(dt, 2)) if dt.kind not in ("xlsx", "xls", "csv", "eml", "text") or \
        p.suffix.lower() in (".md", ".txt") else ""
    head_refs = _ids.find_refs(first2)
    for r in head_refs[:4]:
        if _ids.is_parent_ref(first2, r.start):
            # 'Annual Supplement to NIST Handbook 135': a companion of that document, not the document
            if r.id not in rec.parent_ids and _ids.norm_id(r.id) != rec.key:
                rec.parent_ids.append(r.id)
            continue
        if rec.doc_id is None:
            rec.doc_id, rec.id_kind = r.id, r.kind
            rec.evidence["doc_id"] = "heading: " + first2[max(0, r.start - 30):r.end + 50].replace("\n", " ")
            if r.kind == "standard":
                rec.issuer = r.issuer
        elif _ids.norm_id(r.id) != rec.key and r.id not in rec.alt_ids:
            rec.alt_ids.append(r.id)
    if dt.kind == "xml" and dt.meta.get("citations"):
        cit = dt.meta["citations"][0]
        rec.alt_ids.append(cit)
        if rec.doc_id is None:
            rec.doc_id, rec.id_kind = cit, "standard"
    if rec.doc_id and rec.id_kind == "standard" and not rec.issuer:
        rs = _ids.find_standard_refs(rec.doc_id)
        rec.issuer = rs[0].issuer if rs else ""

    # ---- title
    t = ""
    mt = dt.meta.get("title") if isinstance(dt.meta, dict) else None
    if mt and isinstance(mt, str) and len(mt) > 5 and not re.match(r"(?i)microsoft|untitled|document\d*$", mt):
        t = mt
        rec.evidence["title"] = "metadata title"
    if not t:
        for ln in _head_lines(dt, 8):
            if dt.kind == "eml" and ln.lower().startswith("subject:"):
                t = ln.split(":", 1)[1].strip()
                break
            words = re.findall(r"[A-Za-z]{3,}", ln)
            if len(words) >= 2 and not re.match(r"(?i)^(page|approved for|distribution|from|to|date)\b", ln):
                t = ln.lstrip("#* ").strip()
                break
        if t:
            rec.evidence["title"] = "first heading line"
    if not t:
        t = " ".join(_ids.name_tokens(stem))
        rec.evidence["title"] = "file name"
    rec.title = re.sub(r"\s+", " ", t).strip()[:200]

    # ---- revision / change / amendment
    is_std = rec.id_kind == "standard"
    r_name = NONE
    m = _ids.REV_IN_NAME.search(stem)
    if m:
        r_name = parse_revision(f"Rev {m.group(1)}")
    else:
        for rx, word in ((_ids.AMD_IN_NAME, "Amendment"), (_ids.MOD_IN_NAME, "Modification"),
                         (_ids.ADD_IN_NAME, "Addendum")):
            mm = rx.search(stem)
            if mm:
                r_name = parse_revision(f"{word} {mm.group(1)}")
                break
        if r_name.scheme == "none" and is_std:
            mm = re.search(r"(?:19|20)\d{2}[\s_-]+(?:C|Change)[\s_]?(\d{1,2})(?=$|[\s_\-.])", stem, re.I) or \
                re.search(r"[\s_-]c(\d{1,2})$", stem, re.I)
            if mm:
                r_name = parse_revision(f"Change {mm.group(1)}")
    r_head, snip_head = NONE, ""
    mc = _CHANGE_TEXT.search(header)
    if mc and (is_std or "change" in header[:300].lower()):
        r_head, snip_head = parse_revision(f"Change {mc.group(1)}"), mc.group(0)
    if r_head.scheme == "none":
        ma = _AMD_TEXT.search(header)
        if ma and ma.start() < 400 and not re.search(r"(?i)(?:supersed|replac|to|of)\w*\s*$", header[max(0, ma.start() - 25):ma.start()]):
            r_head, snip_head = parse_revision(f"{ma.group(1)} {ma.group(2)}"), header[max(0, ma.start() - 20):ma.end() + 30]
    if r_head.scheme == "none":
        # drawings (dxf) carry the title block anywhere in the entity list: search all their text
        zone = header if dt.kind not in ("xlsx", "xls", "csv", "dxf") else (
            dt.text[:20000] if dt.kind == "dxf" else "\n".join(_head_lines(dt, 4)))
        r_head, snip_head = _find_own_revision(zone, rec.doc_id, prefer=r_name)
    r_hist, snip_hist = _revision_history(dt)
    if r_head.scheme != "none":
        rec.revision = r_head
        rec.evidence["revision"] = "content: " + snip_head.strip()
    elif r_hist.scheme != "none":
        rec.revision = r_hist
        rec.evidence["revision"] = "revision history table: " + snip_hist
    elif r_name.scheme != "none":
        rec.revision = r_name
        rec.evidence["revision"] = f"file name: {p.name}"
    rec.name_revision = r_name
    if r_name.scheme != "none" and rec.revision.scheme != "none" and \
            (r_name.scheme, r_name.key) != (rec.revision.scheme, rec.revision.key) and \
            "file name" not in rec.evidence.get("revision", ""):
        rec.flags.append(f"REVISION MISMATCH: file name says {r_name.label}, content says {rec.revision.label}")

    # ---- dates
    if dt.kind == "eml" and dt.meta.get("Date"):
        ds = find_dates(dt.meta["Date"])
        if ds:
            rec.date = ds[0].date
            rec.evidence["date"] = "email Date header"
    if rec.date is None:
        ds = find_dates(header)
        if ds:
            pick = ds[0]
            for d in ds:
                pre = header[max(0, d.start - 40):d.start].lower()
                if re.search(r"date|issued|revision|rev\b|change", pre) and not re.search(r"supersed|of \d", pre[-15:]):
                    pick = d
                    break
            # a doc that names an older edition ("supersedes Rev 0 of 3 May 2024") keeps the first date
            rec.date = pick.date
            rec.evidence["date"] = header[max(0, pick.start - 40):pick.start + len(pick.text)].replace("\n", " ")
            if is_std and len(ds) >= 2 and mc:
                rec.edition_date = ds[0].date
                cd = find_dates(mc.group(0))
                if cd:
                    rec.date = cd[0].date
                    rec.evidence["date"] = "change date: " + mc.group(0)
    if rec.date is None:
        ds = find_dates(stem.replace("_", " "))
        if ds:
            rec.date = ds[0].date
            rec.evidence["date"] = f"file name: {p.name}"

    # ---- issuer / project
    if not rec.issuer:
        m = _ISSUER_KEY.search(dt.first_page[:2500])
        if m:
            rec.issuer = m.group(1).strip()
            rec.evidence["issuer"] = m.group(0).strip()[:120]
        else:
            m = _ORG.search(dt.first_page[:1500])
            if m:
                rec.issuer = m.group(1).strip()
                rec.evidence["issuer"] = m.group(0).strip()[:120]
    m = _PROJECT_KEY.search(dt.first_page[:2500])
    if m:
        rec.project = m.group(1).strip()
        rec.evidence["project"] = m.group(0).strip()[:140]

    # ---- self status
    rec.self_status = _name_status(p, root) + _content_status(dt, rec.doc_id, rec.revision)
    return rec


SKIP_DIRS = {".git", "__pycache__", "output", ".ipynb_checkpoints", "node_modules"}


def walk(folder, skip: str | None = None):
    root = Path(folder)
    rx = re.compile(skip) if skip else None
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
        for fn in sorted(fns):
            fp = Path(dp) / fn
            if fn.startswith(".") or (rx and rx.search(str(fp))):
                continue
            yield fp


def inventory(folder, skip: str | None = None) -> list[DocRecord]:
    """Identify every document under ``folder`` (``skip`` = regex of paths to leave out)."""
    root = Path(folder)
    return [identify(fp, root) for fp in walk(root, skip)]


def format_table(records: list[DocRecord], cols=("path", "doc_id", "revision", "date", "self_status", "flags")) -> str:
    rows = [r.row() for r in records]
    w = {c: min(60, max([len(c)] + [len(str(x[c])) for x in rows])) for c in cols}
    out = ["  ".join(c.ljust(w[c]) for c in cols)]
    for x in rows:
        out.append("  ".join(str(x[c])[:w[c]].ljust(w[c]) for c in cols))
    return "\n".join(out)
