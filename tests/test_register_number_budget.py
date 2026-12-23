"""Register rows: numbers are counted over value and requirement text; evaluated rows only warn."""
from plephys.docs import register as rg


def test_loose_numbers_counts_text_but_not_hyphenated_ids_or_years():
    assert rg._loose_numbers("lines S (y = 0), E (x = 240), N1 (y = 180)") == 4
    assert rg._loose_numbers("per S-201 dated 2026") == 0
    assert rg._loose_numbers(None) == 0


def test_evaluated_marker():
    assert rg._EVALUATED.search("Evaluated for this project: overstrength factor after note b")
    assert not rg._EVALUATED.search("overstrength factor")
