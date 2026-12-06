"""Text extraction for project document folders (pdf, docx, xlsx/xls, csv, eml/msg, txt/md, xml, dxf).

Every reader returns a :class:`DocText` with the plain text, the text of each page (or sheet),
every table as a list of rows of strings, and *flags* the agent must see before trusting the text:

- ``scanned_pages``: PDF pages with (almost) no extractable text but with images. Read those
  by vision / OCR; the inventory never guesses their content.
- ``watermarks``: status words stamped across pages (CANCELLED, SUPERSEDED, VOID, DRAFT, ...).
  Detected three ways: a stand-alone status line repeated on the pages, large-font spans, and
  large single-letter spans that are an anagram of the status word (a watermark "drawn letter by
  letter" whose letters come out of text extraction in scrambled order).

Optional libraries (pymupdf, pdfplumber, python-docx, openpyxl, xlrd, extract_msg) are imported
lazily; a missing one yields ``DocText.error`` rather than an exception so a folder walk never dies.
"""

from __future__ import annotations

import csv
import email
import email.policy
import html
import io
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# Status words that appear as watermarks / stamps.
WATERMARK_WORDS = (
    "CANCELLED", "CANCELED", "SUPERSEDED", "VOID", "DRAFT", "OBSOLETE", "WITHDRAWN",
    "PRELIMINARY", "NOT FOR CONSTRUCTION", "FOR INFORMATION ONLY", "ARCHIVE", "RESCINDED",
    "INACTIVE", "SAMPLE", "SPECIMEN", "DO NOT USE",
)

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".log", ".ies", ".idf", ".cc", ".hh", ".h",
                 ".py", ".yaml", ".yml", ".ini", ".cfg", ".toml"}


@dataclass
class DocText:
    path: str
    kind: str
    text: str = ""
    pages: list[str] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    scanned_pages: list[int] = field(default_factory=list)
    watermarks: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def first_page(self) -> str:
        return self.pages[0] if self.pages else self.text[:4000]


def _clean(s) -> str:
    if s is None:
        return ""
    s = str(s)
    return s.replace(" ", " ").replace("‑", "-").replace("‐", "-")


# ----------------------------------------------------------------------------------------- PDF
def _letters(s: str) -> str:
    return re.sub(r"[^A-Z]", "", s.upper())


def _watermark_hits(page_spans: list[list[tuple[str, float]]], page_texts: list[str]) -> list[str]:
    """Detect status watermarks from (span text, font size) per page and from page text lines."""
    found: Counter = Counter()
    n_pages = max(1, len(page_texts))
    words = [(w, _letters(w)) for w in WATERMARK_WORDS]
    for spans, text in zip(page_spans, page_texts):
        hits_this_page = set()
        # 1. stand-alone status lines
        for line in text.splitlines():
            if line.strip() != line.strip().upper():
                continue  # watermarks/stamps are upper case; a wrapped body word is not
            L = line.strip().upper().strip(".-*_ ")
            for w, wl in words:
                if L == w or _letters(L) == wl:
                    hits_this_page.add(w)
        # 2. large-font spans
        sizes = [sz for t, sz in spans for _ in range(min(len(t.strip()), 200))]   # char-weighted: body text dominates
        if sizes:
            med = statistics.median(sizes)
            big = [(t, sz) for t, sz in spans if t.strip() and sz >= max(20.0, 2.0 * med)]
            joined = _letters("".join(t for t, _ in big))
            for w, wl in words:
                if wl and (wl in joined or wl[::-1] in joined):
                    hits_this_page.add(w)
            # 3. letter-by-letter (anagram) watermark: single-glyph large spans
            singles = "".join(_letters(t) for t, sz in big if 1 <= len(_letters(t)) <= 3)
            if singles:
                cs = Counter(singles)
                for w, wl in words:
                    if len(wl) >= 4 and Counter(wl) == cs:
                        hits_this_page.add(w)
        for h in hits_this_page:
            found[h] += 1
    out = []
    for w, c in found.items():
        if c >= 1 and (c / n_pages >= 0.3 or n_pages <= 3):
            out.append(w)
    return sorted(out)


def read_pdf(path: Path, tables: bool | str = "auto", max_table_pages: int = 30,
             span_pages: int = 12) -> DocText:
    """``tables='auto'``: pdfplumber tables from every page of short PDFs (<= 12 pages) and from
    the first 3 pages of long ones (transmittal / register tables live there; long standards
    would cost seconds per page). ``tables=True`` forces ``max_table_pages``."""
    dt = DocText(str(path), "pdf")
    try:
        import pymupdf as fitz  # type: ignore
    except Exception:  # pragma: no cover - older pymupdf
        try:
            import fitz  # type: ignore
        except Exception:
            fitz = None
    page_spans: list[list[tuple[str, float]]] = []
    if fitz is not None:
        try:
            doc = fitz.open(str(path))
            dt.meta = {k: v for k, v in (doc.metadata or {}).items() if v}
            n = len(doc)
            sample = set(range(min(4, n))) | set(range(max(0, n - 2), n)) | \
                set(range(0, n, max(1, n // max(1, span_pages - 6))))
            for i, pg in enumerate(doc):
                t = _clean(pg.get_text())
                dt.pages.append(t)
                spans = []
                if i not in sample:
                    page_spans.append(None)
                    if len(t.strip()) < 25 and pg.get_images():
                        dt.scanned_pages.append(i + 1)
                    continue
                try:
                    for b in pg.get_text("dict")["blocks"]:
                        for ln in b.get("lines", []):
                            for sp in ln.get("spans", []):
                                spans.append((sp.get("text", ""), float(sp.get("size", 0))))
                except Exception:
                    pass
                page_spans.append(spans)
                if len(t.strip()) < 25 and pg.get_images():
                    dt.scanned_pages.append(i + 1)
        except Exception as e:  # corrupt pdf
            dt.error = f"pymupdf: {e}"
    if not dt.pages:
        try:
            import pdfplumber  # type: ignore
            with pdfplumber.open(str(path)) as pdf:
                for i, pg in enumerate(pdf.pages):
                    t = _clean(pg.extract_text() or "")
                    dt.pages.append(t)
                    page_spans.append([(c["text"], float(c.get("size", 0))) for c in pg.chars])
                    if len(t.strip()) < 25 and pg.images:
                        dt.scanned_pages.append(i + 1)
            dt.error = None
        except Exception as e:
            dt.error = (dt.error or "") + f" pdfplumber: {e}"
    if tables and dt.pages:
        npg = max_table_pages if tables is True else (len(dt.pages) if len(dt.pages) <= 12 else 3)
        try:
            import pdfplumber  # type: ignore
            with pdfplumber.open(str(path)) as pdf:
                for pg in pdf.pages[:npg]:
                    for tb in pg.extract_tables() or []:
                        rows = [[_clean(c).strip() for c in r] for r in tb if r]
                        if rows:
                            dt.tables.append(rows)
        except Exception:
            pass
    dt.text = "\n".join(dt.pages)
    keep = [i for i, sp in enumerate(page_spans) if sp is not None]
    dt.watermarks = _watermark_hits([page_spans[i] for i in keep], [dt.pages[i] for i in keep])
    return dt


# ---------------------------------------------------------------------------------------- DOCX
def read_docx(path: Path) -> DocText:
    dt = DocText(str(path), "docx")
    try:
        import docx  # type: ignore
        from docx.table import Table  # type: ignore
        from docx.text.paragraph import Paragraph  # type: ignore
    except Exception as e:
        return _read_docx_stdlib(path, dt, f"python-docx missing: {e}")
    try:
        d = docx.Document(str(path))
    except Exception as e:
        return _read_docx_stdlib(path, dt, str(e))
    lines: list[str] = []
    for sec in d.sections:
        for part in (sec.header, sec.first_page_header):
            try:
                for p in part.paragraphs:
                    if p.text.strip():
                        lines.append(_clean(p.text))
            except Exception:
                pass
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            lines.append(_clean(Paragraph(child, d).text))
        elif tag == "tbl":
            tb = Table(child, d)
            rows = []
            for r in tb.rows:
                cells = []
                prev = None
                for c in r.cells:  # merged cells repeat: keep one copy
                    if c._tc is prev:
                        continue
                    prev = c._tc
                    cells.append(_clean(c.text).strip())
                rows.append(cells)
            dt.tables.append(rows)
            lines.extend(" | ".join(r) for r in rows)
    for sec in d.sections:
        try:
            for p in sec.footer.paragraphs:
                if p.text.strip():
                    lines.append(_clean(p.text))
        except Exception:
            pass
    cp = d.core_properties
    dt.meta = {k: getattr(cp, k) for k in ("title", "subject", "author", "created", "modified",
                                            "keywords", "comments", "category")
               if getattr(cp, k, None)}
    dt.text = "\n".join(lines)
    dt.pages = [dt.text]
    dt.watermarks = _watermark_hits([[]], [dt.text[:3000]]) if dt.text else []
    return dt


def _read_docx_stdlib(path: Path, dt: DocText, why: str) -> DocText:
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf8", "replace")
        xml = re.sub(r"</w:p>", "\n", xml)
        xml = re.sub(r"</w:tc>", " | ", xml)
        dt.text = html.unescape(re.sub(r"<[^>]+>", "", xml))
        dt.pages = [dt.text]
        dt.meta["note"] = why
    except Exception as e:
        dt.error = f"{why}; {e}"
    return dt


# ---------------------------------------------------------------------------------------- XLSX
def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return _clean(v)


def read_xlsx(path: Path) -> DocText:
    dt = DocText(str(path), "xlsx")
    try:
        import openpyxl  # type: ignore
        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    except Exception as e:
        dt.error = f"openpyxl: {e}"
        return dt
    for ws in wb.worksheets:
        rows = []
        for r in ws.iter_rows(values_only=True):
            cells = [_cell(c).strip() for c in r]
            while cells and not cells[-1]:
                cells.pop()
            if any(cells):
                rows.append(cells)
        dt.tables.append(rows)
        dt.pages.append(f"[sheet {ws.title}]\n" + "\n".join(" | ".join(r) for r in rows))
        dt.meta.setdefault("sheets", []).append(ws.title)
    try:
        props = wb.properties
        for k in ("title", "subject", "creator", "created", "modified", "keywords"):
            v = getattr(props, k, None)
            if v:
                dt.meta[k] = v
    except Exception:
        pass
    dt.text = "\n".join(dt.pages)
    return dt


def read_xls(path: Path) -> DocText:
    dt = DocText(str(path), "xls")
    try:
        import xlrd  # type: ignore
        wb = xlrd.open_workbook(str(path))
    except Exception as e:
        dt.error = f"xlrd: {e}"
        return dt
    for sh in wb.sheets():
        rows = []
        for i in range(sh.nrows):
            cells = [_cell(c).strip() for c in sh.row_values(i)]
            while cells and not cells[-1]:
                cells.pop()
            if any(cells):
                rows.append(cells)
        dt.tables.append(rows)
        dt.pages.append(f"[sheet {sh.name}]\n" + "\n".join(" | ".join(r) for r in rows))
    dt.text = "\n".join(dt.pages)
    return dt


def read_csv(path: Path) -> DocText:
    dt = DocText(str(path), "csv")
    raw = path.read_text(errors="replace")
    try:
        rows = [[_clean(c).strip() for c in r] for r in csv.reader(io.StringIO(raw))]
    except Exception:
        rows = [line.split(",") for line in raw.splitlines()]
    dt.tables = [rows]
    dt.text = "\n".join(" | ".join(r) for r in rows)
    dt.pages = [dt.text]
    return dt


# ----------------------------------------------------------------------------------------- EML
def _html_to_text(s: str) -> str:
    s = re.sub(r"(?is)<(script|style).*?</\1>", "", s)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</li>|</h\d>", "\n", s)
    s = re.sub(r"(?i)</t[dh]>", " | ", s)
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def read_eml(path: Path) -> DocText:
    dt = DocText(str(path), "eml")
    try:
        msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
    except Exception as e:
        dt.error = str(e)
        return dt
    hdr = {k: str(msg.get(k, "")) for k in ("From", "To", "Cc", "Date", "Subject", "Message-ID",
                                             "In-Reply-To", "References")}
    atts = []
    body_parts = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        fn = part.get_filename()
        ctype = part.get_content_type()
        if fn:
            atts.append(fn)
            if ctype.startswith("text/"):
                try:
                    body_parts.append(f"[attachment {fn}]\n" + part.get_content())
                except Exception:
                    pass
            continue
        if ctype == "text/plain":
            body_parts.insert(0, part.get_content())
        elif ctype == "text/html" and not any(True for _ in body_parts):
            body_parts.append(_html_to_text(part.get_content()))
    for k in ("X-Attachment", "X-Attachments"):
        for v in msg.get_all(k, []) or []:
            atts.extend(a.strip() for a in str(v).split(",") if a.strip())
    hdr["attachments"] = atts
    dt.meta = hdr
    head = "\n".join(f"{k}: {v}" for k, v in hdr.items() if v and k != "attachments")
    if atts:
        head += "\nAttachments: " + ", ".join(atts)
    dt.text = head + "\n\n" + "\n".join(_clean(b) for b in body_parts)
    dt.pages = [dt.text]
    return dt


def read_msg(path: Path) -> DocText:
    dt = DocText(str(path), "msg")
    try:
        import extract_msg  # type: ignore
        m = extract_msg.Message(str(path))
        dt.meta = {"From": m.sender, "To": m.to, "Date": str(m.date), "Subject": m.subject,
                   "attachments": [a.longFilename or a.shortFilename for a in m.attachments]}
        dt.text = "\n".join(f"{k}: {v}" for k, v in dt.meta.items()) + "\n\n" + (m.body or "")
    except Exception as e:
        raw = path.read_bytes()
        # Outlook .msg stores bodies as UTF-16LE runs; pull printable runs of both encodings
        u16 = re.findall(rb"(?:[\x20-\x7e]\x00){6,}", raw)
        a8 = re.findall(rb"[\x20-\x7e\r\n\t]{6,}", raw)
        dt.text = "\n".join([b.decode("utf-16le", "ignore") for b in u16] +
                            [b.decode("latin1") for b in a8])
        dt.meta["note"] = f"extract_msg unavailable ({e}); raw string scrape"
    dt.pages = [dt.text]
    return dt


# ----------------------------------------------------------------------------------------- XML
_BLOCK_TAGS = r"(?:P|HEAD|HED|PSPACE|CITA|FP|NOTE|EXTRACT|GPOTABLE|ROW|ENT|TTITLE|SECTNO|SUBJECT|" \
              r"PRT|ART|PRA|SUB|TTL|NTE|TXT|LST|ITM|TAB|TR|TD|TH|div|p|li|h\d|tr|title)"


def read_xml(path: Path) -> DocText:
    dt = DocText(str(path), "xml")
    raw = path.read_text(errors="replace")
    is_ecfr = bool(re.search(r'<DIV\d+[^>]*TYPE="(?:SECTION|PART|SUBPART)"', raw))
    dt.meta["ecfr"] = is_ecfr
    if is_ecfr:
        dt.meta["citations"] = sorted(set(html.unescape(m) for m in
                                          re.findall(r'citation&quot;:&quot;([^&]+)&quot;', raw)))
        dt.meta["citations"] += sorted(set(re.findall(r'"citation":"([^"]+)"', html.unescape(raw))))
        m = re.search(r'hierarchy_metadata="([^"]+)"', raw)
        if m:
            dt.meta["hierarchy"] = html.unescape(html.unescape(m.group(1)))
    s = re.sub(r"(?is)<\?xml.*?\?>", "", raw)
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = re.sub(rf"(?i)</{_BLOCK_TAGS}>", "\n", s)
    s = re.sub(rf"(?i)<{_BLOCK_TAGS}(\s[^>]*)?>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    dt.text = s.strip()
    dt.pages = [dt.text]
    return dt


# ----------------------------------------------------------------------------------------- DXF
_MTEXT_CODES = [(re.compile(r"\\P"), "\n"), (re.compile(r"\\[ACcFfHhQqTtWw][^;]*;"), ""),
                (re.compile(r"\\[LlOoKk]"), ""), (re.compile(r"[{}]"), ""),
                (re.compile(r"%%[cC]"), "Ø"), (re.compile(r"%%[dD]"), "°"), (re.compile(r"%%[pP]"), "±")]


def read_dxf(path: Path) -> DocText:
    """Pull TEXT/MTEXT/ATTRIB strings out of an ASCII DXF without ezdxf (title blocks, notes)."""
    dt = DocText(str(path), "dxf")
    try:
        lines = path.read_text(errors="replace").splitlines()
    except Exception as e:
        dt.error = str(e)
        return dt
    texts: list[str] = []
    layers: Counter = Counter()
    ent = None
    buf: list[str] = []
    layer = ""
    for i in range(0, len(lines) - 1, 2):
        code = lines[i].strip()
        val = lines[i + 1]
        if code == "0":
            if ent in ("TEXT", "MTEXT", "ATTRIB", "ATTDEF") and buf:
                t = "".join(buf)
                for rx, rep in _MTEXT_CODES:
                    t = rx.sub(rep, t)
                texts.append(t.strip())
                layers[layer] += 1
            ent, buf, layer = val.strip(), [], ""
        elif code in ("1", "3") and ent in ("TEXT", "MTEXT", "ATTRIB", "ATTDEF"):
            buf.append(val)
        elif code == "8":
            layer = val.strip()
    dt.text = "\n".join(t for t in texts if t)
    dt.pages = [dt.text]
    dt.meta["text_layers"] = dict(layers)
    return dt


def read_ifc(path: Path) -> DocText:
    """IFC header and project identity only (geometry is out of scope here)."""
    dt = DocText(str(path), "ifc")
    head = []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(("FILE_DESCRIPTION", "FILE_NAME", "FILE_SCHEMA")) or "IFCPROJECT(" in line \
                    or "IFCBUILDING(" in line or "IFCSITE(" in line:
                head.append(line.strip())
            if len(head) > 12:
                break
    dt.text = "\n".join(head)
    dt.pages = [dt.text]
    return dt


def read_text(path: Path) -> DocText:
    dt = DocText(str(path), "text")
    raw = path.read_text(errors="replace")
    if path.suffix.lower() == ".json":
        dt.kind = "json"
        try:
            raw = json.dumps(json.loads(raw), indent=1)[:500000]
        except Exception:
            pass
    dt.text = _clean(raw)
    dt.pages = [dt.text]
    # markdown pipe tables
    rows, tables = [], []
    for line in dt.text.splitlines():
        if line.strip().startswith("|") and line.strip().endswith("|"):
            cells = [c.strip().strip("*").strip() for c in line.strip()[1:-1].split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
                continue
            rows.append(cells)
        elif rows:
            tables.append(rows)
            rows = []
    if rows:
        tables.append(rows)
    dt.tables = tables
    dt.watermarks = _watermark_hits([[]], [dt.text[:3000]])
    return dt


READERS = {
    ".pdf": read_pdf, ".docx": read_docx, ".docm": read_docx, ".xlsx": read_xlsx, ".xlsm": read_xlsx,
    ".xls": read_xls, ".csv": read_csv, ".tsv": read_csv, ".eml": read_eml, ".msg": read_msg,
    ".xml": read_xml, ".sec": read_xml, ".htm": read_xml, ".html": read_xml, ".dxf": read_dxf,
    ".ifc": read_ifc, ".json": read_text,
}


def extract(path, **kw) -> DocText:
    """Extract text/tables/flags from one file. Unknown binary types return an empty DocText."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in READERS:
        fn = READERS[suf]
        try:
            return fn(p, **kw) if fn is read_pdf else fn(p)
        except Exception as e:  # never kill a folder walk
            return DocText(str(p), suf.lstrip("."), error=f"{type(e).__name__}: {e}")
    if suf in TEXT_SUFFIXES or suf == "":
        try:
            return read_text(p)
        except Exception as e:
            return DocText(str(p), "text", error=str(e))
    return DocText(str(p), suf.lstrip(".") or "unknown", error="unsupported file type")
