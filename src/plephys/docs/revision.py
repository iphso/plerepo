"""Revision identifiers and dates: parse, normalise and order them.

Ordering rules (each documented because projects differ):

- numeric revisions: 0 < 1 < 2 < ... (``Rev 3``, ``Revision 03``, ``R3``);
- alphabetic revisions: A < B < ... < Z < AA < AB < ... (bijective base 26, as used on drawing
  revision blocks once Z is exhausted); I and O are *not* skipped silently - they are treated as
  ordinary letters;
- alphanumeric sub-revisions: ``3`` < ``3A`` < ``3B`` < ``4`` (``Rev 3A`` is a re-issue of 3);
- phase-prefixed revisions (UK/ISO 19650 style): every ``P`` (preliminary) < every ``T`` (tender)
  < every ``C`` (construction); within a phase by number (``P1`` < ``P2``, ``C01`` < ``C02``);
- standards: base edition date then Change number (``UFC 3-520-01 (2025) Change 1``), amendment
  number (``Amendment 0002``), modification number (``Mod 5``), addendum number, edition year;
- letters vs numbers in one family (``Rev C`` then ``Rev 0``) is a common US convention (letters
  for pre-construction issues, numbers from issued-for-construction) but is NOT universal:
  :func:`compare` returns ``None`` (incomparable) unless ``letters_before_numbers=True`` is passed;
  the caller must then use dates or explicit supersession statements.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass

_PHASE_RANK = {"P": 0, "T": 1, "C": 2}


def alpha_index(s: str) -> int:
    """Bijective base-26: A=1 .. Z=26, AA=27, AB=28 ..."""
    n = 0
    for ch in s.upper():
        n = n * 26 + (ord(ch) - 64)
    return n


@dataclass(frozen=True)
class Rev:
    raw: str
    scheme: str  # num | alpha | alnum | phase | change | amendment | modification | addendum | edition | none
    key: tuple

    def __str__(self) -> str:
        return self.raw

    @property
    def label(self) -> str:
        """Canonical label, e.g. 'Rev C', 'Rev 3', 'Change 1', 'Amendment 2'."""
        s, k = self.scheme, self.key
        if s == "num":
            return f"Rev {k[0]}"
        if s == "alpha":
            return f"Rev {k[1]}"
        if s == "alnum":
            return f"Rev {k[0]}{k[2]}"
        if s == "phase":
            return f"Rev {k[2]}{k[1]:02d}"
        if s in ("change", "amendment", "modification", "addendum"):
            return f"{s.capitalize()} {k[0]}"
        if s == "edition":
            return f"{k[0]} edition"
        return self.raw


NONE = Rev("", "none", ())

_REV_WORD = r"(?:rev(?:ision)?|issue|r)"


def parse_revision(s, *, context: str = "") -> Rev:
    """Parse a revision token or phrase into a :class:`Rev`.

    Accepts 'Rev C', 'RevB', 'REV_A', 'Rev.3', 'Revision 2', 'Rev 3A', 'P02', 'C1', 'Change 1',
    'C3' after a year for standards (``context='standard'``), 'Amendment 0002', 'Amd0002',
    'Mod 5', 'Modification Number 2', 'Addendum No. 02', '2025 edition', 'Rev 0', '-', ''.
    """
    if s is None:
        return NONE
    if isinstance(s, Rev):
        return s
    raw = str(s).strip()
    t = raw.replace("_", " ").strip()
    if not t or t in {"-", "--", "—", "n/a", "N/A", "none"}:
        return Rev(raw, "none", ())
    m = re.search(r"\bchange\s*(?:no\.?\s*)?(\d+)\b", t, re.I)
    if m:
        return Rev(raw, "change", (int(m.group(1)),))
    m = re.search(r"\b(?:amendment|amd|amdt)\.?\s*(?:no\.?\s*)?(\d+)\b", t, re.I)
    if m:
        return Rev(raw, "amendment", (int(m.group(1)),))
    m = re.search(r"\b(?:modification|mod)\.?\s*(?:number|no\.?)?\s*(\d+)\b", t, re.I)
    if m:
        return Rev(raw, "modification", (int(m.group(1)),))
    m = re.search(r"\baddendum\s*(?:no\.?\s*)?(\d+)\b", t, re.I)
    if m:
        return Rev(raw, "addendum", (int(m.group(1)),))
    m = re.search(r"\b((?:19|20)\d{2})\s*edition\b|\bedition\s*((?:19|20)\d{2})\b", t, re.I)
    if m:
        return Rev(raw, "edition", (int(m.group(1) or m.group(2)),))
    if context == "standard":
        m = re.search(r"(?:^|[\s(])c(\d{1,2})\b", t, re.I)
        if m:
            return Rev(raw, "change", (int(m.group(1)),))
    # strip a leading 'Rev' word
    m = re.match(rf"^\s*{_REV_WORD}\.?\s*[-:#]?\s*(.+)$", t, re.I)
    tok = (m.group(1) if m else t).strip().strip(".")
    tok = re.split(r"[\s,;(]", tok)[0] if tok else tok
    if re.fullmatch(r"\d+", tok):
        return Rev(raw, "num", (int(tok),))
    m2 = re.fullmatch(r"(\d+)([A-Za-z])", tok)
    if m2:
        return Rev(raw, "alnum", (int(m2.group(1)), alpha_index(m2.group(2)), m2.group(2).upper()))
    m2 = re.fullmatch(r"([PTCptc])(\d{1,3})", tok)
    if m2:
        ph = m2.group(1).upper()
        return Rev(raw, "phase", (_PHASE_RANK[ph], int(m2.group(2)), ph))
    if re.fullmatch(r"[A-Za-z]{1,2}", tok) and tok.lower() not in {"of", "to", "by", "in", "on"}:
        return Rev(raw, "alpha", (alpha_index(tok), tok.upper()))
    return Rev(raw, "none", ())


def compare(a, b, *, letters_before_numbers: bool = False) -> int | None:
    """-1 if a is older than b, 0 if equal, 1 if newer, None if the schemes are incomparable."""
    a, b = parse_revision(a), parse_revision(b)
    if a.scheme == "none" or b.scheme == "none":
        return None
    sa, sb = a.scheme, b.scheme
    if sa == sb:
        return (a.key > b.key) - (a.key < b.key)
    if {sa, sb} == {"num", "alnum"}:
        ka = (a.key[0], 0) if sa == "num" else (a.key[0], a.key[1])
        kb = (b.key[0], 0) if sb == "num" else (b.key[0], b.key[1])
        return (ka > kb) - (ka < kb)
    if letters_before_numbers and {sa, sb} <= {"alpha", "num", "alnum"}:
        ra = 0 if sa == "alpha" else 1
        rb = 0 if sb == "alpha" else 1
        if ra != rb:
            return (ra > rb) - (ra < rb)
    return None


def sort_key(r) -> tuple:
    """Total-order key for sorting within one scheme (incomparable schemes group separately)."""
    r = parse_revision(r)
    return (r.scheme, r.key)


# ------------------------------------------------------------------------------------- dates
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

DATE_PATTERNS = [
    (re.compile(r"\b((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})\s+" + _MON + r"\.?,?\s+((?:19|20)\d{2})\b", re.I), "dmy"),
    (re.compile(r"\b" + _MON + r"\.?\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b", re.I), "mdy"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})\b"), "us"),
    (re.compile(r"\b(\d{1,2})\.(\d{1,2})\.((?:19|20)\d{2})\b"), "eu"),
    (re.compile(r"\b((?:19|20)\d{2})(\d{2})(\d{2})(?=[_\-\s.]|$)"), "compact"),
    (re.compile(r"\b" + _MON + r"\.?,?\s+((?:19|20)\d{2})\b", re.I), "my"),
    (re.compile(r"\b((?:19|20)\d{2})-(\d{2})\b(?!-\d)"), "ym"),
]


@dataclass(frozen=True)
class FoundDate:
    date: _dt.date
    precision: str  # day | month
    text: str
    start: int


def _mk(y, m, d):
    try:
        return _dt.date(int(y), int(m), int(d))
    except ValueError:
        return None


def find_dates(text: str) -> list[FoundDate]:
    """All dates in text, in order of appearance (overlapping weaker matches dropped)."""
    out: list[FoundDate] = []
    taken: list[tuple[int, int]] = []
    for rx, kind in DATE_PATTERNS:
        for m in rx.finditer(text or ""):
            s, e = m.span()
            if any(not (e <= a or s >= b) for a, b in taken):
                continue
            g = m.groups()
            d, prec = None, "day"
            if kind == "ymd":
                d = _mk(g[0], g[1], g[2])
            elif kind == "dmy":
                d = _mk(g[2], _MONTHS[g[1][:3].lower()], g[0])
            elif kind == "mdy":
                d = _mk(g[2], _MONTHS[g[0][:3].lower()], g[1])
            elif kind == "us":
                d = _mk(g[2], g[0], g[1])
            elif kind == "eu":
                d = _mk(g[2], g[1], g[0])
            elif kind == "compact":
                d = _mk(g[0], g[1], g[2])
            elif kind == "my":
                d, prec = _mk(g[1], _MONTHS[g[0][:3].lower()], 1), "month"
            elif kind == "ym":
                if 1 <= int(g[1]) <= 12:
                    d, prec = _mk(g[0], g[1], 1), "month"
            if d:
                out.append(FoundDate(d, prec, m.group(0), s))
                taken.append((s, e))
    return sorted(out, key=lambda f: f.start)


def parse_date(s) -> _dt.date | None:
    if s is None:
        return None
    if isinstance(s, _dt.datetime):
        return s.date()
    if isinstance(s, _dt.date):
        return s
    f = find_dates(str(s))
    return f[0].date if f else None
