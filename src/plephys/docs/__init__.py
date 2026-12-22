"""Document-currency and constraint-register tooling.

Typical use inside a task workspace::

    from plephys.docs import build_corpus, RegisterRow, validate_register, find_requirement
    corpus = build_corpus("/filesystem/<task>/project", skip=r"SpecsIntact|raw_data")
    print(corpus.report(only_families_with_issues=True))   # what governs, what is superseded, conflicts
    hits = find_requirement(corpus, "voltage drop feeders", "3 percent")   # governing clause
    rows = [RegisterRow("IES-26 Rev 4", "4.7", "2 %", requirement="emergency feeder VD")]
    print(validate_register(rows, corpus).format())      # every row: current doc, real clause, value in it

Command line: ``python -m plephys.docs inventory|currency|clauses|check|find ...`` (see ``--help``).

Modules: :mod:`.extract` (pdf/docx/xlsx/xls/csv/eml/msg/xml/dxf/ifc/text/image readers with scanned-page
and watermark flags; OCR of scanned pages and images, marked ``[OCR]`` / ``DocText.ocr_pages``, with the
``ocr`` extra), :mod:`.ids` (document-number recognition), :mod:`.revision` (revision
parsing/ordering, dates), :mod:`.inventory` (per-file identity + self-declared status),
:mod:`.currency` (supersession evidence and resolution), :mod:`.clauses` (clause splitting,
citation lookup, value verification), :mod:`.register` (row validation, de-duplication, I/O, search), :mod:`.specs` (guide-specification editing:
SpecsIntact ``.SEC`` reader with agency/unit tailoring, optional-block resolution, renumbering, stdlib ``.docx``
writer/reader, issuability lint of unresolved brackets/blanks, approver codes, cross-references, citations).
"""

from .clauses import ClauseIndex, Clause, LookupResult, index_document, lookup, parse_numbers, verify_value
from .currency import Corpus, Resolution, build_corpus, classify_status_text, group_families
from .extract import DocText, extract
from .graph import ConstraintGraph, GapReport, Requirement
from .inventory import DocRecord, Evidence, format_table, identify, inventory
from .register import (Hit, RegisterReport, RegisterRow, RowCheck, breadth_first, check_row, dedupe, draft_register, find_requirement,
                       read_register, register_coverage, validate_register, write_register)
from .revision import Rev, compare, find_dates, parse_date, parse_revision

__all__ = [
    "ClauseIndex", "Clause", "LookupResult", "index_document", "lookup", "parse_numbers", "verify_value",
    "ConstraintGraph", "GapReport", "Requirement", "Corpus", "Resolution", "build_corpus", "classify_status_text", "group_families", "DocText", "extract",
    "DocRecord", "Evidence", "format_table", "identify", "inventory", "Hit", "RegisterReport", "RegisterRow",
    "RowCheck", "breadth_first", "check_row", "dedupe", "draft_register", "find_requirement", "read_register", "register_coverage", "validate_register",
    "write_register", "Rev", "compare", "find_dates", "parse_date", "parse_revision",
]
