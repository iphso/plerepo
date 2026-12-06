"""Document identifiers: recognise and normalise document numbers in text and file names.

Two kinds:

- *Published standards / regulations* with a known prefix (UFC 3-520-01, UFGS 26 05 19.00 10,
  29 CFR 1926.451, ASCE/SEI 7-16, ACI 318-19, NFPA 70, NIST IR 85-3273-39, EM 1110-2-2502 ...).
  Normalised to a canonical spelling so 'UFC_3-520-01', 'UFC 3-520-01' and 'ufc_3_520_01' agree.
- *Project document numbers* (EOR-NDDC-A2-S01, T-204, DD-03, UP-4410, E-601, PW-LTR-019,
  GEO-2026-071, LC-BD-26-0774 ...): an upper-case prefix and dash-separated groups with at least
  one digit. Also CSI MasterFormat section numbers ('26 05 19', 'Section 31 20 00').
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# (regex, canonical formatter, issuer)
_STD = [
    (r"\bUFGS[\s_-]*(\d{2})[\s_]?(\d{2})[\s_]?(\d{2})(?:\.(\d{2})[\s_]?(\d{2}))?",
     lambda g: "UFGS " + f"{g[0]} {g[1]} {g[2]}" + (f".{g[3]} {g[4]}" if g[3] else ""), "DoD"),
    (r"\b(UFC|UFM|UFS|UFGS)[\s_-]*(\d)[\s_-](\d{3})[\s_-](\d{2})([A-Z]{0,2})\b",
     lambda g: f"{g[0].upper()} {g[1]}-{g[2]}-{g[3]}{g[4].upper()}", "DoD"),
    (r"\b(TM|EM|ETL|ER|EP)[\s_-]+(\d{1,4}-\d{1,4}-\d{1,4})\b", lambda g: f"{g[0]} {g[1]}", "USACE"),
    (r"\b(\d{1,2})[\s_]*CFR[\s_]*(?:Part[\s_]*)?(\d{1,4})(?:[._](\d{1,4}(?:-\d+)?))?",
     lambda g: f"{g[0]} CFR {g[1]}" + (f".{g[2]}" if g[2] else ""), "US Federal"),
    (r"\bNIST[\s_.-]*IR[\s_.-]*(\d{2}-\d{4}-\d{1,3})", lambda g: f"NIST IR {g[0]}", "NIST"),
    (r"\bNIST[\s_.-]*(?:Handbook|HB)[\s_.-]*(\d+)", lambda g: f"NIST Handbook {g[0]}", "NIST"),
    (r"\bASCE(?:/SEI)?[\s_-]*(\d{1,2})[\s_-](\d{2})\b", lambda g: f"ASCE/SEI {g[0]}-{g[1]}", "ASCE"),
    (r"\bACI[\s_-]*(\d{3}(?:\.\d)?R?)[\s_-](\d{2})\b", lambda g: f"ACI {g[0]}-{g[1]}", "ACI"),
    (r"\bAISC[\s_-]*(\d{3})[\s_-](\d{2})\b", lambda g: f"AISC {g[0]}-{g[1]}", "AISC"),
    (r"\bNFPA[\s_-]*(\d{1,4}[A-Z]?)\b", lambda g: f"NFPA {g[0]}", "NFPA"),
    (r"\bIEEE[\s_-]*(?:Std\.?\s*)?(\d{2,5}(?:\.\d+)?)\b", lambda g: f"IEEE {g[0]}", "IEEE"),
    (r"\bASTM[\s_-]*([A-G]\d{1,4}(?:/[A-G]\d{1,4}M?)?)\b", lambda g: f"ASTM {g[0]}", "ASTM"),
    (r"\bASHRAE[\s_-]*(?:Standard\s*)?(\d{1,3}(?:\.\d)?)(?:[\s_-]((?:19|20)\d{2}))?",
     lambda g: f"ASHRAE {g[0]}" + (f"-{g[1]}" if g[1] else ""), "ASHRAE"),
    (r"\b(\d{4})\s+(International\s+(?:Building|Mechanical|Plumbing|Fire|Energy\s+Conservation|Existing\s+Building)\s+Code)",
     lambda g: f"{g[1]} {g[0]}", "ICC"),
    (r"\bIBC[\s_-]*((?:19|20)\d{2})\b", lambda g: f"IBC {g[0]}", "ICC"),
    (r"\bFEMA[\s_-]*(P)?-?(\d{2,4})", lambda g: f"FEMA P-{g[1]}" if g[0] else f"FEMA {g[1]}", "FEMA"),
    (r"\bFHWA[\s_-]*(?:NHI[\s_-]*)?GEC[\s_-]*(\d+)", lambda g: f"FHWA GEC {g[0]}", "FHWA"),
    (r"\bDM[\s_-]*(\d{1,2}\.\d{1,2})\b", lambda g: f"DM {g[0]}", "NAVFAC"),
    (r"\bVA[\s_-]*PG[\s_-]*(\d{2}-\d{1,2})\b", lambda g: f"VA PG-{g[0]}", "VA"),
    (r"\b(?:GSA[\s_-]*)?PBS[\s_-]*P[\s_-]?100\b", lambda g: "GSA PBS-P100", "GSA"),
    (r"\bMIL-(STD|HDBK|DTL|PRF)-(\d+[A-Z]?)", lambda g: f"MIL-{g[0]}-{g[1]}", "DoD"),
    (r"\bDOE[\s_-]*HDBK[\s_-]*(\d{4}-\d{1,2}-\d{2})", lambda g: f"DOE-HDBK-{g[0]}", "DOE"),
]
_STD = [(re.compile(rx, re.I), fmt, iss) for rx, fmt, iss in _STD]

STANDARD_PREFIXES = ("UFC", "UFM", "UFS", "UFGS", "TM", "EM", "ETL", "CFR", "NIST", "ASCE", "ACI",
                     "AISC", "NFPA", "IEEE", "ASTM", "ASHRAE", "IBC", "FEMA", "FHWA", "DM", "VA",
                     "GSA", "MIL", "DOE", "International")

# project-style numbers: PREFIX-GROUP(-GROUP)* with at least one digit somewhere
_PROJ = re.compile(r"(?<![A-Za-z0-9/.])([A-Z][A-Z0-9]{0,7}(?:-[A-Z0-9]{1,8}){1,5})(?![A-Za-z0-9])")
_CSI = re.compile(r"(?<!\d)(\d{2})[ _](\d{2})[ _](\d{2})(?:\.(\d{2})[ _](\d{2}))?(?!\d)")
_CSI6 = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})(?!\d)")

# words that look like ids but are not documents
_NOT_IDS = re.compile(r"^(?:[A-Z]{1,3}-\d{1,2}(?:\.\d)?)$")  # e.g. 'K-13', 'XHHW-2' handled below
_NOT_ID_WORDS = {"XHHW-2", "THWN-2", "THHN", "USE-2", "RHW-2", "MV-90", "MV-105", "K-13", "COVID-19",
                 "W-2", "PVC-40", "SCH-40", "N-1", "SD-1"}


@dataclass(frozen=True)
class DocRef:
    id: str          # canonical id
    kind: str        # standard | project | csi
    issuer: str = ""
    start: int = -1
    end: int = -1
    text: str = ""


def norm_id(s: str) -> str:
    """Comparison key for an id: upper-case, separators unified."""
    s = (s or "").upper().replace("_", " ").replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s*-\s*", "-", s)
    return s


def compact(s: str) -> str:
    """Separator-free key: 'UFC-3-230-13', 'UFC 3-230-13' and 'ufc_3_230_13' all -> 'UFC323013'."""
    return re.sub(r"[\s\-_./]", "", (s or "").upper())


def find_standard_refs(text: str) -> list[DocRef]:
    out: list[DocRef] = []
    taken: list[tuple[int, int]] = []
    for rx, fmt, iss in _STD:
        for m in rx.finditer(text or ""):
            s, e = m.span()
            if any(not (e <= a or s >= b) for a, b in taken):
                continue
            g = tuple(x or "" for x in m.groups())
            try:
                cid = fmt(g)
            except Exception:
                continue
            out.append(DocRef(cid, "standard", iss, s, e, m.group(0)))
            taken.append((s, e))
    return sorted(out, key=lambda r: r.start)


def _plausible_project_id(tok: str) -> bool:
    if not re.search(r"\d", tok) or tok in _NOT_ID_WORDS:
        return False
    if re.fullmatch(r"\d", tok[0]):
        return False
    parts = tok.split("-")
    # 'A-1' style grid refs and 'K-13' ratings are weak; still allow sheet numbers like E-601
    if len(parts) == 2 and len(parts[0]) == 1 and re.fullmatch(r"\d{1,2}", parts[1]):
        return False
    if re.fullmatch(r"(?:19|20)\d{2}-\d{2}(?:-\d{2})?", tok):
        return False
    return True


def find_project_refs(text: str, known: set[str] | None = None) -> list[DocRef]:
    """Project-style document numbers. If ``known`` ids are given, only those (normalised) count."""
    out = []
    std_spans = [(r.start, r.end) for r in find_standard_refs(text)]
    for m in _PROJ.finditer(text or ""):
        tok = m.group(1).rstrip("-")
        s, e = m.span(1)
        if any(not (e <= a or s >= b) for a, b in std_spans):
            continue
        if known is not None:
            if norm_id(tok) not in known:
                continue
        elif not _plausible_project_id(tok):
            continue
        out.append(DocRef(tok, "project", "", s, e, tok))
    return out


def find_csi_refs(text: str) -> list[DocRef]:
    out = []
    for m in _CSI.finditer(text or ""):
        g = m.groups()
        cid = f"{g[0]} {g[1]} {g[2]}" + (f".{g[3]} {g[4]}" if g[3] else "")
        out.append(DocRef(cid, "csi", "", m.start(), m.end(), m.group(0)))
    return out


def find_refs(text: str, known: set[str] | None = None) -> list[DocRef]:
    """All document references in reading order (standards first on overlaps)."""
    refs = find_standard_refs(text)
    spans = [(r.start, r.end) for r in refs]
    for r in find_project_refs(text, known):
        if not any(not (r.end <= a or r.start >= b) for a, b in spans):
            refs.append(r)
            spans.append((r.start, r.end))
    return sorted(refs, key=lambda r: r.start)


# a reference that names the PARENT of the document being described, not the document itself:
# 'Annual Supplement to NIST Handbook 135', 'Commentary on ASCE/SEI 7-22', 'Errata to UFC 3-301-01'
_PARENT_CTX = re.compile(
    r"\b(?:supplement|supplementary\s+(?:data|tables?)|addendum|annex|appendix|errata|erratum|corrigendum|"
    r"commentary|companion|(?:user'?s?\s+|design\s+)?guide|data\s+tables?|interpretation)"
    r"\s+(?:to|for|of|on)\s+(?:the\s+)?$", re.I)


def is_parent_ref(text: str, start: int) -> bool:
    """True if the reference starting at ``start`` is introduced as the parent of another document
    ('Annual Supplement to NIST Handbook 135'): the text is about a companion of that document."""
    return bool(_PARENT_CTX.search((text or "")[max(0, start - 60):start]))


# ----------------------------------------------------------------------------- file-name parse
REV_IN_NAME = re.compile(
    r"(?:^|[\s_\-.(])(?:rev(?:ision)?)[\s_.\-]*([A-Z]{1,2}\d?|\d{1,3}[A-Z]?)(?=$|[\s_\-.)])", re.I)
CHANGE_IN_NAME = re.compile(r"(?:^|[\s_\-])(?:C|Change|Chg)[\s_]?(\d{1,2})(?=$|[\s_\-.])", re.I)
AMD_IN_NAME = re.compile(r"(?:^|[\s_\-])(?:Amd|Amendment|Amdt)[\s_.]?(?:No[\s_.]?)?(\d{1,4})(?=$|[\s_\-.])", re.I)
MOD_IN_NAME = re.compile(r"(?:^|[\s_\-])(?:Mod|Modification)[\s_.]?(\d{1,3})(?=$|[\s_\-.])", re.I)
ADD_IN_NAME = re.compile(r"(?:^|[\s_\-])(?:ADD|Addendum)[\s_.\-]?(?:No[\s_.]?)?(\d{1,3})(?=$|[\s_\-.])", re.I)
STATUS_IN_NAME = re.compile(
    r"(?:^|[\s_\-.(])(SUPERSEDED|CANCELL?ED|VOID|VOIDED|DRAFT|OBSOLETE|WITHDRAWN|ARCHIVED?|OLD|"
    r"OTHER[_\s-]?SCOPE|OTHER[_\s-]?PROJECT|NOT[_\s-]?FOR[_\s-]?CONSTRUCTION|NFC|PRELIM(?:INARY)?|"
    r"REFERENCE[_\s-]?ONLY|FOR[_\s-]?INFORMATION|INFO[_\s-]?ONLY|RECORD[_\s-]?ONLY|TEMPLATE|"
    r"APPROVED|IFC|FINAL)(?=$|[\s_\-.)])", re.I)


def name_tokens(stem: str) -> list[str]:
    return [t for t in re.split(r"[\s_]+", stem) if t]


def title_words(s: str) -> list[str]:
    """Lower-case content words of a title (revision/status/date tokens removed)."""
    s = REV_IN_NAME.sub(" ", s)
    s = STATUS_IN_NAME.sub(" ", s)
    s = AMD_IN_NAME.sub(" ", s)
    s = MOD_IN_NAME.sub(" ", s)
    words = re.findall(r"[a-z]+|\d+", s.lower().replace("_", " "))
    stop = {"the", "of", "and", "for", "a", "an", "to", "in", "on", "rev", "revision", "pdf", "docx",
            "xlsx", "superseded", "cancelled", "canceled", "draft", "final", "copy", "issued",
            "current", "c", "change", "edition", "excerpt", "extract"}
    return [w for w in words if w not in stop and not re.fullmatch(r"(?:19|20)\d{2}", w)]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
