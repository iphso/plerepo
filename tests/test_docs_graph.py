"""ConstraintGraph: requirements linked to clauses, checks, conflicts and rulings."""

from pathlib import Path

import pytest

from plephys.docs import build_corpus
from plephys.docs.graph import ConstraintGraph

CRIT = """PC-01 PROJECT DESIGN CRITERIA
Revision B

1 GENERAL
1.1 Basic wind speed shall be 115 mph.
1.2 Deflection of roof members shall not exceed L/240.
2 DECK
2.1 Diaphragm shear shall not exceed 540 plf.
2.2 Deck shall be fastened at every rib; sidelap fasteners shall not be omitted.
2.3 Minimum deck thickness shall be 20 gage.
"""
LETTER = """AL-02 AHJ LETTER
1 COMMENTS
1.1 The basic wind speed for this site shall be taken as 120 mph.
1.2 Roof access hatches are required at each roof area.
"""


@pytest.fixture()
def corpus(tmp_path):
    p = tmp_path / "project"
    p.mkdir()
    (p / "PC-01_Project_Criteria_RevB.txt").write_text(CRIT)
    (p / "AL-02_AHJ_Letter.txt").write_text(LETTER)
    return build_corpus(p)


def test_require_checks_citation_on_add(corpus):
    g = ConstraintGraph(corpus)
    assert g.require("S1", "Diaphragm shear", "540 plf", "PC-01", "2.1", op="<=").verdict == "ok"
    bad = g.require("S2", "Diaphragm shear", "560 plf", "PC-01", "2.1", op="<=")
    assert bad.verdict == "wrong" and "560" in bad.problems[0]
    assert g.require("R1", "Sidelap", "sidelap fasteners shall not be omitted", "PC-01", "2.2").kind == "rule"
    assert g.require("V", "Wind", "115 mph", "PC-01", "1.1").kind == "input"
    gaps = g.gaps(coverage=False)
    assert gaps.n("wrong") == 1
    assert "S2" not in [r.req_id for r in g.register_rows()]


def test_checks_items_margins_and_rules(corpus):
    g = ConstraintGraph(corpus, thin_margin=0.02)
    g.require("S1", "Diaphragm shear", "540 plf", "PC-01", "2.1", op="<=", applies_to=["D1", "D2", "D3"])
    g.require("R1", "Sidelap", "sidelap fasteners shall not be omitted", "PC-01", "2.2")
    assert g.check("S1", 412, item="D1").passed
    assert g.check("S1", 535, item="D2").margin < 0.02
    assert g.check("S1", 600, item="D3").passed is False
    gaps = g.gaps(coverage=False)
    assert gaps.n("fails") == 1 and gaps.n("thin") == 1
    assert any("R1" in m for k, m in gaps if k == "unchecked")
    g.check("S1", 500, item="D3")                       # re-check replaces the failing one
    g.check("R1", "fastened at every rib", passed=True)
    gaps = g.gaps(coverage=False)
    assert gaps.n("fails") == 0 and gaps.n("unchecked") == 0


def test_conflicts_need_a_decision(corpus):
    g = ConstraintGraph(corpus)
    g.require("V1", "Basic wind speed", "115 mph", "PC-01 Rev B", "1.1", subject="wind speed")
    g.require("V2", "Basic wind speed", "120 mph", "AL-02", "1.1", subject="wind_speed")
    assert len(g.conflicts()) == 1 and g.gaps(coverage=False).n("conflict") == 1
    g.governs("V2", "V1", "AHJ letter governs")
    assert not g.conflicts()
    assert [r.id for r in g.governing("wind speed")] == ["V2"]
    assert [r.req_id for r in g.register_rows()] == ["V2"]


def test_limits_conflict_hint_names_stricter(corpus):
    g = ConstraintGraph(corpus)
    g.require("A", "shear", "540 plf", "PC-01", "2.1", op="<=", subject="shear")
    g.require("B", "shear", "115 mph", "PC-01", "1.1", op="<=", subject="shear")   # nonsense pairing: just values
    (_, _, hint), = g.conflicts()
    assert "stricter: B" in hint


def test_coverage_rule_out_and_register_breadth_first(corpus):
    g = ConstraintGraph(corpus)
    g.require("S1", "Diaphragm shear", "540 plf", "PC-01", "2.1", op="<=")
    g.require("S1b", "Diaphragm shear again", "540 plf", "PC-01", "2.1", op="<=")
    g.require("H", "Roof hatches", "Roof access hatches are required", "AL-02", "1.2")
    g.require("D", "Deck gage", "20 gage", "PC-01", "2.3")
    assert [r.req_id for r in g.register_rows()] == ["S1", "H", "D", "S1b"]   # heads, other clauses, repeats
    open_ = [m for k, m in g.gaps() if k == "open"]
    assert any("1.2" in m and "PC-01" in m for m in open_)
    g.rule_out("PC-01", "1.2", "no roof members in scope")
    g.rule_out("PC-01", "1.1", "covered elsewhere")
    g.rule_out("AL-02", "1.1", "n/a")
    g.rule_out("PC-01", "2.2", "n/a")
    assert not [m for k, m in g.gaps() if k == "open"]


def test_graph_persists(corpus, tmp_path):
    path = tmp_path / "work" / "g.json"
    g = ConstraintGraph(corpus, str(path))
    g.require("S1", "Diaphragm shear", "540 plf", "PC-01", "2.1", op="<=")
    g.check("S1", 300, item="D1")
    g.rule_out("PC-01", "1.2", "n/a")
    g2 = ConstraintGraph(corpus, str(path))
    assert list(g2.reqs) == ["S1"] and g2.checks[0].passed and g2.ruled_out[0].clause == "1.2"
    assert "1 requirements" in g2.format()



def test_status_rows_are_not_requirements():
    from plephys.docs.register import _STATUS_ROW
    assert _STATUS_ROW.search("13 | A-101 Roof Plan | A | 2024-03-19 | superseded - archive only")
    assert _STATUS_ROW.search("PC-S01 Precast Panel Schedule 2024-11 for information only")
    assert not _STATUS_ROW.search("Drawings shall be issued only as PDF.")
    assert not _STATUS_ROW.search("Only Type 2 fasteners are permitted at sidelaps.")


def test_breadth_first_and_late_documents(corpus):
    from plephys.docs import RegisterRow, breadth_first, validate_register
    rows = [RegisterRow("PC-01", "1.1", "115 mph")] + [RegisterRow("PC-01", "2.1", "540 plf")] * 3 + \
           [RegisterRow("AL-02", "1.1", "120 mph")]
    rep = validate_register(rows, corpus, front=3)
    assert rep.late_docs and rep.late_docs[0][1] == 4 and "breadth_first" in rep.order
    assert not rep.enumeration
    ordered = breadth_first(rows, corpus)
    assert [r.document for r in ordered[:2]] == ["PC-01", "AL-02"]
    assert not validate_register(ordered, corpus, front=3).late_docs


def test_enumerated_rows_are_reported(corpus):
    from plephys.docs.register import RegisterRow, enumerations, validate_register
    rows = [RegisterRow(document="PC-01", clause=f"P{i}", requirement=f"Panel P{i} thickness {200 + i} mm",
                        value=f"{200 + i}") for i in range(5)]
    rows.append(RegisterRow(document="PC-01", clause="2.1", requirement="Deck span limit", value="6"))
    rep = validate_register(rows, corpus)
    assert [ix for *_, ix in rep.enumerations] == [[0, 1, 2, 3, 4]]
    assert "5 rows list repeated elements" in rep.enumeration and "enumeration" in rep.format()
    # rows citing the same clause are repeats, not an enumeration
    same = [RegisterRow(document="PC-01", clause="2.1", requirement=f"Panel P{i} thickness", value="1")
            for i in range(5)]
    assert not enumerations(validate_register(same, corpus).checks)
