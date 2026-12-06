"""Units strictness sweep over plephys.construct: every parameter declared with @strict refuses a
bare number with an error naming it; and an ft/m (degF/degC, psf/kPa) swap gives the same answer."""

import inspect

import pytest

from plephys import api
from plephys.construct import earthwork, evm, formwork, maturity, schedule, temporary
from plephys.units import Q_, UnitsError

MODS = [earthwork, evm, formwork, maturity, schedule, temporary]


def _dummy_call(fn, target):
    sig = inspect.signature(fn)
    kw = {}
    for p in sig.parameters.values():
        if p.default is not inspect.Parameter.empty and p.name != target:
            continue
        kw[p.name] = 7.0 if p.name == target else None
    return fn(**kw)


def test_construct_strict_parameters_refuse_bare_numbers():
    n = 0
    for mod in MODS:
        for name, fn in vars(mod).items():
            spec = getattr(fn, "__strict_units__", None)
            if name.startswith("_") or not spec or getattr(fn, "__module__", "") != mod.__name__:
                continue
            for pname in spec:
                with pytest.raises(UnitsError, match=f"^{pname}"):
                    _dummy_call(fn, pname)
                n += 1
    assert n > 100


def test_construct_tools_registered_in_api():
    names = set(api.registry())
    for n in ["construct.schedule.cpm", "construct.schedule.resource_constrained_schedule",
              "construct.maturity.equivalent_age", "construct.formwork.formwork_pressure",
              "construct.formwork.shoring_sequence", "construct.temporary.scaffold_tie_levels",
              "construct.earthwork.mass_haul", "construct.evm.earned_value"]:
        assert n in names
    hits = [x["name"] for x in api.search("scaffold tie 4:1 height base", limit=10)]
    assert "construct.temporary.scaffold_tie_levels" in hits


def test_unit_invariance_si_vs_us():
    a = temporary.aisc_column_e3(Q_(50, "ksi"), Q_(38.8, "inch**2"), Q_(3.76, "inch"), Q_(30, "ft"))
    b = temporary.aisc_column_e3(Q_(50, "ksi").to("MPa"), Q_(38.8, "inch**2").to("cm**2"), Q_(3.76, "inch").to("mm"),
                                 Q_(30, "ft").to("m"))
    assert b["phiPn"].to("kip").magnitude == pytest.approx(a["phiPn"].magnitude)
    p1 = formwork.formwork_pressure("wall", Q_(5, "ft/hour"), Q_(70, "degF"), Q_(12, "ft"))
    p2 = formwork.formwork_pressure("wall", Q_(5, "ft/hour").to("m/hour"), Q_(70, "degF").to("degC"),
                                    Q_(12, "ft").to("m"), w=Q_(150, "pcf").to("kg/m**3"))
    assert p2["Cmax"].magnitude == pytest.approx(p1["Cmax"].magnitude)
    t1 = temporary.scaffold_tie_levels(Q_(60, "ft"), Q_(5, "ft"), Q_(6.5, "ft"))
    t2 = temporary.scaffold_tie_levels(Q_(60, "ft").to("m"), Q_(5, "ft").to("m"), Q_(6.5, "ft").to("m"))
    assert t2["tie_levels_ft"] == pytest.approx(t1["tie_levels_ft"])
    v1 = earthwork.average_end_area([Q_(0, "ft"), Q_(100, "ft")], Q_([100, 200], "ft**2"))["total"]
    v2 = earthwork.average_end_area([Q_(0, "m"), Q_(30.48, "m")], Q_([100, 200], "ft**2").to("m**2"))["total"]
    assert v2.magnitude == pytest.approx(v1.magnitude)
