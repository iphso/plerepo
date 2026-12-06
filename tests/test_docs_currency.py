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
    assert rc.verdict == "warn" and any("clauses" in w for w in rc.warnings)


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
