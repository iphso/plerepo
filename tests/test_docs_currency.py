"""Document currency, clause lookup and constraint-register validation on a synthetic corpus.

The corpus is generated at test time by tests/fixtures/docs_currency/make_fixtures.py (every file
invented; each reproduces a pattern seen in the dev-task inputs)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("docx")
pytest.importorskip("openpyxl")

from plephys.docs import (ClauseIndex, RegisterRow, build_corpus, compare, dedupe, extract, find_requirement,
                          identify, inventory, parse_revision, read_register, validate_register, verify_value,
                          write_register)
from plephys.docs.clauses import parse_numbers
from plephys.docs.currency import classify_status_text

_FIX = Path(__file__).parent / "fixtures" / "docs_currency" / "make_fixtures.py"


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("make_fixtures", _FIX)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build(tmp_path_factory.mktemp("docs") / "project")


@pytest.fixture(scope="module")
def corpus(root):
    return build_corpus(root)


def _res(corpus, relpath):
    rec = next(r for r in corpus.records if r.relpath == relpath)
    return corpus.resolution(rec)


# ------------------------------------------------------------------------------- revisions
@pytest.mark.parametrize("a,b,exp", [
    ("Rev A", "Rev B", -1), ("Z", "AA", -1), ("Rev 0", "Rev 1", -1), ("Rev 9", "Rev 10", -1),
    ("P3", "C1", -1), ("3", "3A", -1), ("Change 1", "Change 2", -1), ("Mod 2", "Mod 5", -1),
    ("Rev C", "Rev C", 0), ("Rev A", "Rev 0", None),
])
def test_revision_ordering(a, b, exp):
    assert compare(parse_revision(a), parse_revision(b)) == exp


def test_status_vocabulary():
    def st(t):
        return {s for s, _ in classify_status_text(t)}
    assert st("SUPERSEDED - archive only") == {"superseded"}
    assert st("another building, for information only") & {"other_project", "info_only"}
    assert "info_only" not in st("Request for Information 12")
    assert "superseded" not in st("This revision supersedes Rev 2")


# ------------------------------------------------------------------------------- inventory
def test_inventory_identity(root):
    recs = {r.relpath: r for r in inventory(root)}
    assert recs["30_structural/S-CRIT-01_Structural_Design_Criteria_Rev3.pdf"].doc_id == "S-CRIT-01"
    assert recs["30_structural/S-CRIT-01_Structural_Design_Criteria_Rev3.pdf"].revision.label == "Rev 3"
    assert recs["criteria/UFC_9-999-02_Example_Criteria_2024_C2.pdf"].revision.label == "Change 2"
    assert recs["specs/Spec_312000_Earth_Moving_Rev3.pdf"].revision.label == "Rev 3"
    assert recs["schedules/E-701_Panel_Schedule_RevC.xlsx"].revision.label == "Rev C"
    assert recs["drawings/M-201_Mechanical_Plan_RevB.dxf"].revision.label == "Rev B"
    assert recs["admin/WD_CA20260022_Mod5.txt"].revision.label == "Modification 5"
    assert recs["federal/29CFR1926.451_Scaffolds_eCFR_2026-09-09.xml"].doc_id == "29 CFR 1926.451"
    assert any("scanned" in f for f in recs["scans/Field_Report_scan.pdf"].flags)


def test_watermarks(root):
    assert "SUPERSEDED" in extract(root / "drawings/A-105_Roof_Plan_Rev4.pdf").watermarks
    # glyphs written in scrambled order are still recognised
    assert "CANCELLED" in extract(root / "criteria/UFC_9-999-01_Example_Criteria_2020_CANCELLED.pdf").watermarks
    assert not extract(root / "geotech/GEO-77_Geotechnical_Report_Rev0.pdf").watermarks


def test_eml_attachment_and_date(root):
    d = extract(root / "correspondence/RFI-012_Response.eml")
    assert "M-201_Mechanical_Plan_RevC.dxf" in d.text
    rec = identify(root / "correspondence/RFI-012_Response.eml", root)
    assert str(rec.date) .startswith("2026-07-09")


# ------------------------------------------------------------------------------- currency
@pytest.mark.parametrize("relpath,status", [
    ("30_structural/S-CRIT-01_Structural_Design_Criteria_Rev3.pdf", "current"),       # transmittal + statement
    ("90_archive/S-CRIT-01_Structural_Design_Criteria_Rev2_SUPERSEDED.pdf", "superseded"),
    ("criteria/UFC_9-999-02_Example_Criteria_2024_C2.pdf", "current"),
    ("owner/BOD_Basis_of_Design_RevB.docx", "current"),
    ("owner/_superseded/BOD_Basis_of_Design_RevA.docx", "superseded"),
    ("drawings/M-201_Mechanical_Plan_RevC.dxf", "current"),
    ("drawings/M-201_Mechanical_Plan_RevB.dxf", "superseded"),
    ("rules/TWP-04_temporary_works_procedure.md", "current"),
    ("rules/TWP-04_rev_B_SUPERSEDED.md", "superseded"),
    ("admin/WD_CA20260022_Mod5.txt", "current"),
    ("admin/WD_CA20260022_Mod2.txt", "superseded"),
    ("geotech/GEO-77_Geotechnical_Report_Rev0.pdf", "current"),                        # 'issued'
    ("00_admin/T-031_Document_Transmittal.pdf", "current"),                            # not hit by its own rows
    ("90_archive/LS-12_Lateral_Study_Building_6.pdf", "other_project"),
    ("geotech/Adjacent_Parcel_Report_Broadmoor_2023.pdf", "other_project"),
    ("method_statements/MS-09_facade_OTHER_SCOPE.md", "other_project"),
])
def test_resolution(corpus, relpath, status):
    assert _res(corpus, relpath).status == status


def test_cancelled_standard_not_citable(corpus):
    r = _res(corpus, "criteria/UFC_9-999-01_Example_Criteria_2020_CANCELLED.pdf")
    assert not r.citable and r.status in ("cancelled", "superseded")


def test_superseded_by_names_current(corpus):
    r = _res(corpus, "90_archive/S-CRIT-01_Structural_Design_Criteria_Rev2_SUPERSEDED.pdf")
    assert any("Rev 3" in s for s in r.superseded_by)
    assert [x.relpath for x in corpus.current("S-CRIT-01")] == [
        "30_structural/S-CRIT-01_Structural_Design_Criteria_Rev3.pdf"]


def test_partial_supersession(corpus):
    r = _res(corpus, "studies/CALC-05_Load_Basis_Rev1.pdf")
    assert r.status == "current"
    assert any("Table 2" in scope for scope, _ in r.partial)


def test_conflict_and_ambiguity_reported_not_guessed(corpus):
    assert _res(corpus, "drawings/A-105_Roof_Plan_Rev4.pdf").status == "conflict"
    assert any("A-105" in c for c in corpus.conflicts)
    assert {_res(corpus, f"drawings/C-301_Grading_Plan_Rev{x}.pdf").status for x in "0A"} == {"unknown"}
    assert any("C-301" in a for a in corpus.ambiguities)
    rep = corpus.report(only_families_with_issues=True)
    assert "CONFLICTS" in rep and "C-301" in rep


# ------------------------------------------------------------------------------- clauses
UFC_TEXT = """TABLE OF CONTENTS
3-2.7
Voltage Drop. ........................................ 24
3-2
DESIGN ANALYSIS.
3-2.7
Voltage Drop.
The following requirements apply.
3-2.7.1
Feeders.
Limit feeder voltage drop to 3 percent.
3-2.7.2
Branch Circuits.
Limit branch voltage drop to 5 percent total.
"""

SPEC_TEXT = """PART 3 EXECUTION
3.4 COMPACTION
A. Place fill in lifts not exceeding 8 in loose thickness.
B. Compact structural fill to 95 percent of maximum dry density.
1. Moisture within -2 to +3 percent of optimum.
C. One test per 2,500 sq ft per lift.
"""


def test_ufc_clauses_skip_toc():
    ix = ClauseIndex(UFC_TEXT)
    lr = ix.lookup("paragraph 3-2.7.1")
    assert lr.found and "3 percent" in lr.text and "5 percent" not in lr.text
    assert "3 percent" in ix.lookup("3-2.7").text and "5 percent" in ix.lookup("3-2.7").text   # parent spans children


def test_csi_outline_and_normalised_citations():
    ix = ClauseIndex(SPEC_TEXT)
    assert "95 percent" in ix.lookup("3.4.B").text
    assert ix.lookup("3.4(b)").found and ix.lookup("Section 31 20 00, 3.4.B").found
    assert "optimum" in ix.lookup("3.4.B.1").text
    assert "2,500" in ix.lookup("3.4.C").text
    assert not ix.lookup("3.9").found


def test_inline_decimal_and_table_row_labels():
    ix = ClauseIndex("4 Wind\n4.2 Exposure Category C. 4.3 Topographic factor Kzt = 1.12.\n"
                     "| | rule |\n|---|---|\n| **C1** | A device is counted once. |\n| **C2** | Strike at 7 days. |\n")
    assert "Kzt = 1.12" in ix.lookup("4.3").text and "Exposure" not in ix.lookup("4.3").text
    assert "7 days" in ix.lookup("C2").text


def test_cfr_paragraphs(root, corpus):
    rec = next(r for r in corpus.records if r.relpath.startswith("federal/"))
    ix = corpus.clause_index(rec)
    assert "1 inch" in ix.lookup("1926.451(b)(1)(i)").text
    assert "18 inches" in ix.lookup("(b)(2)").text
    assert ix.lookup("29 CFR 1926.451(a)(1)").found


def test_value_verification_units_and_identifiers():
    t = "Cooling design dry bulb 97 F (36 C). Bearing 3,000 psf. UFC 3-501-01 paragraph 3-2.7 governs: 3 percent."
    assert verify_value(t, "97 F").ok and verify_value(t, "36 C").ok
    assert verify_value(t, "3 ksf").ok and verify_value(t, "143.6 kPa").ok
    assert not verify_value(t, "99 F").ok and not verify_value(t, "4,000 psf").ok
    assert not verify_value(t, "501").ok        # digits of a document number are not values
    assert verify_value(t, "3 %").ok and verify_value(t, ["97 F", "3 percent"]).ok
    assert verify_value("feeders XHHW-2", "XHHW-2").ok
    d = "Study date 2026-09-15. Duration 15 months; midpoint 2027-08-18."
    assert verify_value(d, "2026-09-15").ok and verify_value(d, "2027-08-18; 15").ok
    assert not verify_value(d, "2026-09-16").ok and not verify_value(d, "2027-08-18; 16").ok
    assert [n.value for n in parse_numbers("1-1/2 in and 2,500 sq ft")][:2] == [1.5, 2500.0]


# ------------------------------------------------------------------------------- register
def test_register_validation(corpus):
    rows = [
        RegisterRow("S-CRIT-01 Rev 3", "4.1", "115 mph"),                       # ok
        RegisterRow("S-CRIT-01 Rev 2", "4.1", "105 mph"),                       # superseded
        RegisterRow("S-CRIT-01 Rev 3", "4.3", "Kzt = 1.12"),                    # ok (inline clause)
        RegisterRow("S-CRIT-01 Rev 3", "4.1", "120 mph"),                       # value not in clause
        RegisterRow("S-CRIT-01 Rev 3", "9.9", "115 mph"),                       # clause missing
        RegisterRow("Adjacent Parcel Report Broadmoor", "-", "5,500 psf"),      # other project
        RegisterRow("CALC-05 Rev 1", "Table 2", "15.6 kA"),                     # partially superseded
        RegisterRow("UFC 9-999-02", "3-2.7.1", "3 percent"),                    # ok
        RegisterRow("UFC 9-999-01", "3-2.7.1", "5 percent"),                    # cancelled
        RegisterRow("GEO-77 Rev 0", "6.1", "3 ksf"),                            # ok after unit conversion
        RegisterRow("Section 31 20 00 Rev 3", "3.4.B", "95 percent"),           # ok
        RegisterRow("XYZ-99", "1.1", "1"),                                      # unknown document
        RegisterRow("S-CRIT-01 Rev 3", "4.1", "115 mph"),                       # duplicate of row 0
        RegisterRow("S-CRIT-01 Rev 2", "4.1", "105 mph", resolution="superseded by Rev 3; set aside"),
    ]
    rep = validate_register(rows, corpus)
    v = [c.verdict for c in rep.checks]
    assert v[0] == "ok" and v[2] == "ok" and v[7] == "ok" and v[9] == "ok" and v[10] == "ok"
    for i in (1, 3, 4, 5, 6, 8, 11):
        assert v[i] == "wrong", (i, rep.checks[i].problems)
    assert v[12] == "warn" and (0, 12) in rep.duplicates
    assert v[13] == "neutral"
    assert "superseded" in rep.checks[1].problems[0]
    assert 0.4 < rep.precision < 0.6
    assert "est. precision" in rep.format()


def test_row_caps_warn(corpus):
    rc = validate_register([RegisterRow("S-CRIT-01 Rev 3", "4.1, 4.2, 4.3, 5.1", "")], corpus).checks[0]
    assert rc.verdict == "wrong" and any("clauses" in w for w in rc.problems)


def test_register_coverage_lists_uncited_requirements(corpus):
    from plephys.docs import register_coverage
    full = register_coverage([], corpus)
    assert full and all(set(x) >= {"document", "clause", "text"} for x in full)
    crit = [x for x in full if "S-CRIT-01" in x["document"]]
    assert crit and not any("Rev 2" in x["document"] for x in full)       # superseded revision skipped
    cited = register_coverage([RegisterRow("S-CRIT-01 Rev 3", c["clause"], "") for c in crit], corpus)
    assert not [x for x in cited if "S-CRIT-01" in x["document"]]
    assert all(x["numbers"] for x in register_coverage([], corpus, numbers_only=True))


def test_thousands_separator_is_wrong(corpus, tmp_path):
    rc = validate_register([RegisterRow("S-CRIT-01 Rev 3", "4.1", "1,150 mph")], corpus).checks[0]
    assert rc.verdict == "wrong" and any("thousands separator" in p for p in rc.problems)
    p = write_register([RegisterRow("S-CRIT-01 Rev 3", "4.1", "cap $310,000; 3,941.02 ft; 1,2")],
                       tmp_path / "r.csv", ["document", "clause", "value"])
    assert read_register(p)[0].value == "cap $310000; 3941.02 ft; 1,2"


def test_multi_number_value_warns(corpus):
    one = validate_register([RegisterRow("S-CRIT-01 Rev 3", "4.1", "115 mph")], corpus, single_value=True).checks[0]
    assert not any("numbers in the value" in w for w in one.warnings)
    many = validate_register([RegisterRow("S-CRIT-01 Rev 3", "4.1", "115 mph; 0.85; 3")], corpus, single_value=True).checks[0]
    assert any("3 numbers in the value" in w for w in many.warnings)
    off = validate_register([RegisterRow("S-CRIT-01 Rev 3", "4.1", "115 mph; 0.85")], corpus,
                            single_value=False).checks[0]
    assert not any("numbers in the value" in w for w in off.warnings)


def test_family_revision_warning(corpus):
    rc = validate_register([RegisterRow("S-CRIT-01", "4.1", "115 mph")], corpus).checks[0]
    assert rc.verdict == "warn" and any("Rev 3" in w for w in rc.warnings)


def test_register_io_and_dedupe(tmp_path, corpus):
    rows = [RegisterRow("S-CRIT-01 Rev 3", "4.1", "115 mph", req_id="R1"),
            RegisterRow("S-CRIT-01 Rev 3", "4.1", "115  MPH", req_id="R2")]
    kept, dups = dedupe(rows, corpus)
    assert len(kept) == 1 and dups == [(0, 1)]
    cols = ["req_id", "document", "clause", "value"]
    for ext in ("csv", "xlsx"):
        p = write_register(rows, tmp_path / f"reg.{ext}", cols)
        back = read_register(p)
        assert [r.req_id for r in back] == ["R1", "R2"] and back[0].clause == "4.1"


def test_find_requirement_only_current(corpus):
    hits = find_requirement(corpus, "basic wind speed", "115 mph")
    assert hits and hits[0].clause == "4.1" and "S-CRIT-01" in hits[0].document
    assert not find_requirement(corpus, "basic wind speed", "105 mph")        # only in the superseded rev
    assert not find_requirement(corpus, "allowable bearing pressure", "5,500 psf")   # other project


# ------------------------------------------------- companions ('Annual Supplement to <parent>')
def _companion_corpus(base: Path) -> Path:
    """A criteria memo that supersedes one annual supplement by the next (only named through its
    parent: 'Annual Supplement to NIST Handbook 135, 2031 edition'), and a UFC replaced by a UFM of
    the same number. Every number and title is invented."""
    import docx
    import openpyxl
    root = base / "companions"
    for d in ("criteria", "econ", "water"):
        (root / d).mkdir(parents=True, exist_ok=True)
    d = docx.Document()
    d.add_paragraph("DC-09 Design Criteria Memorandum, Revision 1")
    d.add_paragraph("Reference documents and their standing on this project:")
    t = d.add_table(rows=0, cols=3)
    for row in [("Document", "Edition", "Status"),
                ("UFM 9-999-07, Example Water Manual (12 March 2032)", "", "Adopted for the water balance."),
                ("UFC 9-999-07, Example Water Manual (2029)", "", "SUPERSEDED by UFM 9-999-07. Reference only."),
                ("Annual Supplement to NIST Handbook 135, 2031 edition - data tables (econ/)", "2031 edition",
                 "Adopted as the source of the discount factors."),
                ("NIST IR 85-3273-11, Annual Supplement to NIST Handbook 135, 2030 edition", "2030 edition",
                 "SUPERSEDED by the 2031 edition. None of its factors may be used.")]:
        for c, v in zip(t.add_row().cells, row):
            c.text = v
    d.save(root / "criteria/DC-09_Design_Criteria_Memorandum_Rev1.docx")
    (root / "econ/NIST_IR_85-3273-11_Annual_Supplement_2030.txt").write_text(
        "NIST IR 85-3273-11\n\nEnergy Price Indices and Discount Factors, Annual Supplement to NIST Handbook 135, "
        "2030 edition.\n\nTable Ba-1 discount factors ...\n")
    (root / "econ/README_2031_Annual_Supplement.txt").write_text(
        "README for Data Tables for 2031 Annual Supplement Release\n\n"
        "These data tables are associated with the 2031 release of the Annual Supplement to NIST Handbook 135 "
        "available at: https://doi.org/10.6028/NIST.IR.85-3273-12. See the ReadMe tab.\n")
    wb = openpyxl.Workbook()
    wb.active.append(["Year", "Factor"])
    wb.active.append([1, 0.97])
    wb.save(root / "econ/NISTIR85-3273-12 - tables.xlsx")
    (root / "water/UFC_9-999-07_Example_Water_Manual_2029.txt").write_text(
        "UFC 9-999-07\n\nExample Water Manual\n\n1-1 PURPOSE. Water treatment criteria.\n")
    (root / "water/UFM_9-999-07_Example_Water_Manual_2032.txt").write_text(
        "UFM 9-999-07\n\nExample Water Manual\n\n1-1 PURPOSE. Water treatment criteria.\n")
    return root


@pytest.fixture(scope="module")
def companions(tmp_path_factory):
    return build_corpus(_companion_corpus(tmp_path_factory.mktemp("docs2")))


def test_parent_reference_detection():
    from plephys.docs import ids
    t = "Annual Supplement to NIST Handbook 135, see doi:10.6028/NIST.IR.85-3273-12; Commentary on UFC 9-999-07"
    got = {r.id: ids.is_parent_ref(t, r.start) for r in ids.find_refs(t)}
    assert got == {"NIST Handbook 135": True, "NIST IR 85-3273-12": False, "UFC 9-999-07": True}
    assert not ids.is_parent_ref("Table 2 of UFC 9-999-07", 11)   # a part of the document, not a companion


def test_companion_identity_is_its_own_number(companions):
    recs = {Path(r.relpath).name: r for r in companions.records}
    readme = recs["README_2031_Annual_Supplement.txt"]
    assert readme.doc_id == "NIST IR 85-3273-12"          # the DOI, not the parent it supplements
    assert "NIST Handbook 135" in readme.parent_ids
    assert recs["NISTIR85-3273-12 - tables.xlsx"].doc_id == "NIST IR 85-3273-12"


def test_families_hold_one_document_number(companions):
    from plephys.docs import ids
    for fam, members in companions.families.items():
        keys = {ids.compact(m.doc_id or "") for m in members}
        assert len(keys) == 1, (fam, [m.relpath for m in members])
        if members[0].doc_id:
            assert fam.startswith(members[0].doc_id)


def test_successor_named_through_parent_is_the_companion(companions):
    old = _res(companions, "econ/NIST_IR_85-3273-11_Annual_Supplement_2030.txt")
    assert old.status == "superseded"
    assert old.superseded_by == ["NIST IR 85-3273-12"]
    assert "NIST Handbook 135" not in " ".join(old.superseded_by)
    ufc = _res(companions, "water/UFC_9-999-07_Example_Water_Manual_2029.txt")
    assert ufc.status == "superseded" and ufc.superseded_by == ["UFM 9-999-07"]
    assert ufc.family == "UFC 9-999-07"
    assert _res(companions, "water/UFM_9-999-07_Example_Water_Manual_2032.txt").citable
    assert _res(companions, "econ/README_2031_Annual_Supplement.txt").citable


# ------------------------------------------------------------------------- OCR of scans/images
def _ocr_ready():
    import sys
    return sys.modules["plephys.docs.extract"].ocr_engine()[1] is not None


_SCAN_LINES = ["QX-310 PUMP STATION CRITERIA REV B", "",
               "1.2 The design flow is 450 gpm at 85 ft total head.",
               "This sheet is superseded by QX-310 Revision C."]


def _render_png(lines, path=None, dpi=200):
    """A page of text rendered to a bitmap: no text layer, only pixels."""
    import pymupdf
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=400)
    for i, ln in enumerate(lines):
        pg.insert_text((50, 60 + 22 * i), ln, fontsize=13)
    pix = pg.get_pixmap(dpi=dpi)
    if path:
        pix.save(str(path))
    return pix.tobytes("png")


@pytest.mark.skipif(not _ocr_ready(), reason="no OCR engine (pip install plephys[ocr])")
def test_ocr_image_and_scanned_pdf(tmp_path):
    import pymupdf
    png = tmp_path / "QX-310_Pump_Station_Criteria_RevB.png"
    _render_png(_SCAN_LINES, png)
    dt = extract(png)
    assert dt.kind == "image" and dt.ocr_pages == [1] and dt.provenance == "ocr"
    assert dt.ocr["engine"] and dt.ocr["mean_confidence"] > 0.6
    assert dt.pages[0].startswith("[OCR]")
    flat = " ".join(dt.text.split())
    assert "450 gpm" in flat and "SUPERSEDED" in flat.upper()

    # a PDF whose only page is an image of the same text
    pdf = tmp_path / "QX-310_scan.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=400)
    pg.insert_image(pg.rect, stream=_render_png(_SCAN_LINES))
    doc.save(pdf)
    dt = extract(pdf)
    assert dt.scanned_pages == [1] and dt.ocr_pages == [1] and "450 gpm" in " ".join(dt.text.split())
    rec = identify(pdf)
    assert rec.doc_id == "QX-310"                           # read from the OCR'd title line
    assert any(f.startswith("OCR text (lower confidence)") for f in rec.flags)
    assert not any(f.startswith("scanned/no-text") for f in rec.flags)
    assert any(e.status == "superseded" for e in rec.self_status)
    ix = ClauseIndex(dt.text, dt.pages, dt.tables)
    from plephys.docs.clauses import index_document
    ix = index_document(rec)
    assert ix.clauses and all(c.ocr for c in ix.clauses)
    corpus = build_corpus(tmp_path)
    res = corpus.resolution(rec)
    assert any("OCR" in n for n in res.notes)


def test_ocr_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv("PLEPHYS_OCR", "0")
    png = tmp_path / "scan.png"
    _render_png(_SCAN_LINES[:1], png)
    dt = extract(png)
    assert dt.scanned_pages == [1] and not dt.ocr_pages and dt.provenance == "text" and not dt.text.strip()
    assert any(f.startswith("scanned/no-text") for f in identify(png).flags)


def test_ocr_respacing_of_capitals_lines():
    import sys
    respace = sys.modules["plephys.docs.extract"]._respace
    txt = "THISSHEETIS"                       # glyph boxes 10 px wide, 2 px apart, 14 px at word breaks
    gaps = [0, 2, 2, 2, 14, 2, 2, 2, 2, 14, 2]
    boxes, x = [], 0
    for g in gaps:
        x += g
        boxes.append([[x, 0], [x + 10, 0], [x + 10, 20], [x, 20]])
        x += 10
    assert respace(txt, boxes) == "THIS SHEET IS"
    assert respace("Has spaces already", boxes) == "Has spaces already"
    assert respace("QX-310PUMPSTATION", None) == "QX-310PUMPSTATION"   # no boxes: unchanged


# ---------------------------------------- hypothetical statuses, 'by <agent>' rows, renamed revisions
def _misc_corpus(base: Path) -> Path:
    root = base / "misc"
    files = {
        "lists/QL-2031-A_Qualified_List.txt":
            "QL-2031-A Qualified Products List\n\nEdition: QL-2031-A | SUPERSEDED\n\n"
            "Superseded on | 01/05/2031 by QL-2031-B\n\nModel | Rating\nX-1 | 50 kW\n",
        "lists/QL-2031-B_Qualified_List.txt":
            "QL-2031-B Qualified Products List\n\nEdition: QL-2031-B. This edition supersedes QL-2031-A.\n\n"
            "Model | Rating\nX-1 | 60 kW\n",
        "contracts/AGR-77_Agreement.txt":
            "AGR-77 Interconnection Agreement\n\nThe parties shall comply with (c) QL-2031-B - Qualified "
            "Products List, as such may be superseded from time to time.\n\nFailure to respond within 30 days "
            "shall result in application AP-5150 being deemed withdrawn.\n",
        "apps/AP-5150_Application.txt": "AP-5150 Interconnection Application\n\nApplicant: Example Solar.\n",
        "drawings/PL-70_Pump_Plan_RevA.txt": "PL-70 PUMP PLAN REV A\n\nPump P1 at grid 3.\n",
        "drawings/PL-70_Pump_Plan_RevC.txt": "PL-70 PUMP PLAN REV D\n\nPump P1 at grid 4.\n",
        "memos/MM-3_Drawing_Status.txt": "MM-3 Drawing Status Memo\n\nRev C supersedes Rev A of PL-70. Use Rev C.\n",
    }
    for rel, txt in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(txt)
    return root


@pytest.fixture(scope="module")
def misc(tmp_path_factory):
    return build_corpus(_misc_corpus(tmp_path_factory.mktemp("docs3")))


def test_conditional_status_is_not_a_status(misc):
    assert _res(misc, "lists/QL-2031-B_Qualified_List.txt").citable        # 'may be superseded from time to time'
    assert _res(misc, "apps/AP-5150_Application.txt").citable             # 'being deemed withdrawn'


def test_document_after_by_is_the_superseder_not_the_subject(misc):
    old = _res(misc, "lists/QL-2031-A_Qualified_List.txt")
    assert old.status == "superseded" and old.superseded_by == ["QL-2031-B"]
    assert _res(misc, "lists/QL-2031-B_Qualified_List.txt").status == "current"


def test_successor_named_by_its_file_when_content_revision_differs(misc):
    rec = next(r for r in misc.records if r.name == "PL-70_Pump_Plan_RevC.txt")
    if rec.revision.label != "Rev D":
        pytest.skip("content revision not read from this fixture")
    old = _res(misc, "drawings/PL-70_Pump_Plan_RevA.txt")
    assert old.status == "superseded" and old.superseded_by == ["PL-70 Rev D"]


# ------------------------------------------------------------- family grouping by file naming
def _sheets_corpus(base: Path) -> Path:
    root = base / "sheets"
    files = {
        "dwg/pk1/5150_PK-1_S-101.txt": "S-101 FOUNDATION PLAN\n\nPackage PK-1. Issued 2031-03-01.\n",
        "dwg/pk1/5150_PK-1_M-101.txt": "M-101 MECHANICAL PLAN\n\nPackage PK-1. Issued 2031-03-01.\n",
        "dwg/pk2/5150_PK-2_S-101.txt": "S-101 FOUNDATION PLAN\n\nPackage PK-2. Issued 2031-03-01.\n",
        "dwg/old/5150_PK-1_S-101_60pct_SUPERSEDED.txt": "S-101 FOUNDATION PLAN\n\nPackage PK-1. Issued 2031-05-01.\n",
        "dwg/README.txt": "Drawing folders\n\npk1 holds package PK-1.\n",
        "review/README.txt": "Review folder\n\nComments on package PK-1.\n",
        "review/checklist_PK-1.csv": "item,ok\n1,yes\n",
        "review/checklist_PK-2.csv": "item,ok\n1,yes\n",
        "climate/Station_Data_2029.csv": "date,t\n2029-01-01,3\n",
        "climate/Station_Data_2030.csv": "date,t\n2030-01-01,4\n",
        "ref/Canopy_Guidance.txt": "Canopy Guidance\n\nShade canopies shall be 3 m clear.\n",
        "ref/copy/Canopy_Guidance.txt": "Canopy Guidance\n\nShade canopies shall be 3 m clear.\n",
    }
    for rel, txt in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(txt)
    return root


@pytest.fixture(scope="module")
def sheets(tmp_path_factory):
    return build_corpus(_sheets_corpus(tmp_path_factory.mktemp("docs4")))


def test_sheet_number_is_last_of_a_number_run(sheets):
    rec = next(r for r in sheets.records if r.relpath == "dwg/pk1/5150_PK-1_M-101.txt")
    assert rec.doc_id == "M-101" and rec.parent_ids == ["PK-1"]
    # S-101 and M-101 of one package are different documents
    assert sheets.family_of[rec.path] != sheets.family_of[
        next(r for r in sheets.records if r.relpath == "dwg/pk1/5150_PK-1_S-101.txt").path]


def test_same_sheet_number_in_two_packages_is_two_documents(sheets):
    fam = lambda rel: sheets.family_of[next(r for r in sheets.records if r.relpath == rel).path]
    assert fam("dwg/pk1/5150_PK-1_S-101.txt") != fam("dwg/pk2/5150_PK-2_S-101.txt")
    assert fam("dwg/pk1/5150_PK-1_S-101.txt") == fam("dwg/old/5150_PK-1_S-101_60pct_SUPERSEDED.txt")
    assert _res(sheets, "dwg/pk2/5150_PK-2_S-101.txt").citable


def test_copy_marked_superseded_is_never_the_newer_member(sheets):
    # the superseded print carries a LATER date than the current sheet: ordering must not use it
    assert _res(sheets, "dwg/pk1/5150_PK-1_S-101.txt").citable
    old = _res(sheets, "dwg/old/5150_PK-1_S-101_60pct_SUPERSEDED.txt")
    assert old.status == "superseded"


def test_unmarked_lookalike_files_are_separate_documents(sheets):
    for rel in ("dwg/README.txt", "review/README.txt", "review/checklist_PK-1.csv", "review/checklist_PK-2.csv",
                "climate/Station_Data_2029.csv", "climate/Station_Data_2030.csv"):
        res = _res(sheets, rel)
        assert res.citable and len(sheets.families[res.family]) == 1, (rel, res.family)
    assert not any("cannot order" in a for a in sheets.ambiguities)


def test_identical_copies_are_one_document_both_citable(sheets):
    a, b = _res(sheets, "ref/Canopy_Guidance.txt"), _res(sheets, "ref/copy/Canopy_Guidance.txt")
    assert a.family == b.family and a.citable and b.citable
    assert any("identical copy" in n for n in a.notes)
    assert not any("Canopy" in x for x in sheets.ambiguities)


def test_revision_history_rows_written_rev_dot_n(tmp_path):
    import docx
    d = docx.Document()
    d.add_paragraph("SHEET NO. QS-101 Foundation Plan")
    t = d.add_table(rows=0, cols=3)
    for row in [("Rev.", "Date", "Description"), ("0", "08/22/2030", "Issued for permit"),
                ("3", "03/06/2031", "Coordination"), ("Rev.4", "05/29/2031", "Issued for construction")]:
        for c, v in zip(t.add_row().cells, row):
            c.text = v
    p = tmp_path / "QS-101_Foundation_Plan_Rev4.docx"
    d.save(p)
    rec = identify(p)
    assert rec.revision.label == "Rev 4" and not any("MISMATCH" in f for f in rec.flags)


def test_register_row_with_wrapped_cell_and_date_picks_the_dated_issue(tmp_path):
    import docx
    root = tmp_path / "rows"
    (root / "agency").mkdir(parents=True)
    d = docx.Document()
    d.add_paragraph("GP-7 Grading Permit Application")
    t = d.add_table(rows=0, cols=3)
    for row in [("Document", "Status", "Notes"),
                ("Tentati\nve Map\nApprov\nal XM-31-500777 (approved 03/14/2031)", "Current", "on file")]:
        for c, v in zip(t.add_row().cells, row):
            c.text = v
    d.save(root / "GP-7_Grading_Permit_Application.docx")
    (root / "agency/XM-31-500777_Conditions_of_Approval_03142031.txt").write_text(
        "Department of Planning\n\nCase XM-31-500777.\n\nApproved March 14, 2031.\n")
    (root / "agency/XM-31-500777_Team_Review_draft_conditions.txt").write_text(
        "XM-31-500777 Team Review\n\nDRAFT\n\nPrepared February 17, 2031.\n")
    c = build_corpus(root)
    draft = _res(c, "agency/XM-31-500777_Team_Review_draft_conditions.txt")
    assert draft.status == "draft" and not any(e.source == "transmittal" for e in draft.evidence)
    assert not c.conflicts


def test_register_budget_reports_cap_and_repeated_clauses(corpus):
    rows = [RegisterRow("S-CRIT-01 Rev 3", "4.1", "115 mph")] * 1 + \
           [RegisterRow("S-CRIT-01 Rev 3", "4.1", w) for w in ("wind", "speed", "basic", "design")]
    rep = validate_register(rows, corpus, cap_rows=4)
    assert "row budget: 5/4" in rep.budget and "NOT judged" in rep.budget
    assert len(rep.repeats) == 4 and "re-cite a clause" in rep.budget
    assert "row budget" in rep.format()
    assert validate_register(rows, corpus).budget == ""


def test_register_coverage_report_format_and_unknown_document(corpus):
    from plephys.docs import register_coverage
    cov = register_coverage([], corpus)
    assert cov and cov.format().startswith("coverage:")
    with pytest.raises(ValueError):
        register_coverage([], corpus, documents=["No Such Document 99"])


def test_coverage_needs_the_clause_itself_and_draft_covers_it(corpus):
    from plephys.docs.register import draft_register, register_coverage
    full = register_coverage([], corpus)
    deep = next(o for o in full if "." in o["clause"])
    parent = deep["clause"].rsplit(".", 1)[0]
    left = register_coverage([RegisterRow(deep["document"], parent, "")], corpus)
    assert any((o["document"], o["clause"]) == (deep["document"], deep["clause"]) for o in left)
    rows = draft_register(corpus)
    assert len(rows) == len(full) and all(r.clause for r in rows)
    assert not register_coverage(rows, corpus)
    assert not any("numbers in one row" in p for c in validate_register(rows, corpus).checks for p in c.problems)
