import pytest

from plephys.ledger import Ledger, LedgerError
from plephys.units import Q_, q


def test_mil_is_refused():
    with pytest.raises(ValueError):
        q(500, "mil")
    assert q(1, "kcmil").to("circular_mil").magnitude == pytest.approx(1000)


def test_custom_units():
    assert q(1, "ksf").to("kPa").magnitude == pytest.approx(47.880, rel=1e-4)
    assert q(1, "ton_r").to("Btu/hour").magnitude == pytest.approx(12000)
    assert q(1, "in_wc").to("Pa").magnitude == pytest.approx(249.09, rel=1e-4)
    with pytest.raises(Exception):
        q(1, "USD") + q(1, "kWh")  # money never adds to energy


def test_ledger_dimension_guard():
    L = Ledger()
    L.input("P", 50, "kip", source="S-101 note 3")
    L.input("B", 6, "ft", source="S-101")
    L.calc("qa", "P / B**2", expect="psf")
    assert L["qa"].magnitude == pytest.approx(50_000 / 36)
    with pytest.raises(LedgerError):  # wrong formula -> wrong dimensions -> refused
        L.calc("bad", "P / B", expect="psf")
    with pytest.raises(LedgerError):  # adding force to length
        L.calc("bad2", "P + B", expect="kip")
    with pytest.raises(LedgerError):  # log of a dimensional quantity
        L.calc("bad3", "log10(P)", expect="dimensionless")


def test_ledger_requires_provenance_and_blocks_code():
    L = Ledger()
    with pytest.raises(LedgerError):
        L.input("x", 1, "m", source="")
    L.input("x", 1, "m", source="drawing")
    with pytest.raises(LedgerError):
        L.calc("y", "__import__('os')", expect="m")
    with pytest.raises(LedgerError):
        L.calc("y", "x.magnitude", expect="m")


def test_ledger_checks_and_sensitivity():
    L = Ledger("balance")
    L.input("m_in", 10, "kg/s", source="P&ID")
    L.input("m_out1", 6, "kg/s", source="P&ID")
    L.input("m_out2", 4000, "g/s", source="P&ID")
    assert L.check_balance(["m_in"], ["m_out1", "m_out2"], why="mass")
    L.input("w", 200, "plf", source="calc")
    L.input("span", 100, "ft", source="S-201")
    L.calc("M", "w * span**2 / 8", expect="kip*ft")
    assert L.check_monotone("M", "w", +1, why="more load, more moment")
    assert L.check_monotone("M", "span", +1, why="longer span, more moment")
    L.input("Mcap", 200, "kip*ft", source="table")
    assert not L.check_le("M", "Mcap", why="flexure")
    assert len(L.failed(hard_only=True)) == 1
    md = L.to_markdown()
    assert "FAIL" in md and "w * span**2 / 8" in md
    assert '"name": "M"' in L.to_json()
