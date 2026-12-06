"""Units strictness: a bare number for a dimensional input must raise (never be silently read in
some unit system), and the same physical input in ft or m must give the same physical answer."""

import inspect
import math

import pytest

from plephys import api
from plephys.civil import hydraulics as hy
from plephys.civil import hydrology as hd
from plephys.civil import routing as ro
from plephys.civil import structures as st
from plephys.elec import ampacity as am
from plephys.elec import circuits as ci
from plephys.elec import der
from plephys.elec import pulling as pl
from plephys.elec import short_circuit as sc
from plephys.geo import bearing as gb
from plephys.geo import compaction as gc
from plephys.geo import excavation as ex
from plephys.geo import improvement as im
from plephys.geo import retention as rt
from plephys.geo import settlement as gs
from plephys.mech import flush as fl
from plephys.mech import hydronics as hn
from plephys.mech import piping as pp
from plephys.mech import psychro as ps
from plephys.mech import pumps as pu
from plephys.units import Q_, UnitsError, mag, require, strict

STRICT_MODULES = [hy, hd, ro, st, gb, gc, ex, im, rt, gs, pp, pu, fl, hn, ps, am, ci, der, pl, sc]


def m(v):
    return Q_(v, "m")


def ft(v):
    return Q_(v, "ft")


# ---------------------------------------------------------------- the helper itself

def test_require_basics():
    assert require("6 ft", "m", "D") == Q_(6, "ft")
    assert require(Q_(2, "m"), "ft", "D") == Q_(2, "m")          # checked, not converted
    assert require(None, "ft", "D") is None
    assert require(0, "ft", "D") == Q_(0, "ft")                   # zero is zero in any unit
    assert require(("4 ft", 0), "ft", "pts") == (Q_(4, "ft"), Q_(0, "ft"))
    assert require(Q_(3, "pcf"), ("lbf/ft**3", "lb/ft**3"), "gamma") == Q_(3, "pcf")
    for bad, frag in [(6.0, "bare number"), ("6", "expected a length"), (Q_(6, "s"), "expected a length"),
                      ([Q_(1, "ft"), 2.0], r"D\[1\]")]:
        with pytest.raises(UnitsError, match=frag):
            require(bad, "ft", "D")
    with pytest.raises(UnitsError, match="temperature"):
        require(0, "degF", "T")                                    # 0 degF != 0 degC
    with pytest.raises(UnitsError, match="D: pass a length with units, e.g. '6 ft'"):
        require(2.5, "m", "D")
    assert isinstance(UnitsError("x"), ValueError)


def test_strict_decorator_keeps_signature_and_doc():
    @strict(D="ft")
    def f(D, n=1):
        """Doc."""
        return D * n

    assert str(inspect.signature(f)) == "(D, n=1)"
    assert f.__doc__ == "Doc." and f.__strict_units__ == {"D": "ft"}
    assert f("2 ft", 3) == Q_(6, "ft")                             # strings parsed
    with pytest.raises(UnitsError, match="^D:"):
        f(2)
    with pytest.raises(TypeError):
        strict(nope="ft")(lambda D: D)
    # api.describe sees through the wrapper
    d = api.describe("civil.hydraulics.normal_depth")
    assert [p["name"] for p in d["parameters"]] == ["section", "Q", "S", "n"]


def _dummy_call(fn, target):
    """Call fn with `target` = 7.0 and every other parameter None (strict checks run first)."""
    sig = inspect.signature(fn)
    kw = {}
    for p in sig.parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        kw[p.name] = 7.0 if p.name == target else None
    return fn(**kw)


def test_every_declared_dimensional_parameter_refuses_bare_numbers():
    n = 0
    for mod in STRICT_MODULES:
        for name, fn in vars(mod).items():
            spec = getattr(fn, "__strict_units__", None)
            if name.startswith("_") or not spec or getattr(fn, "__module__", "") != mod.__name__:
                continue
            for pname in spec:
                with pytest.raises(UnitsError, match=f"^{pname}"):
                    _dummy_call(fn, pname)
                n += 1
    assert n > 300  # the sweep really covers the public surface


def test_api_reports_the_parameter():
    r = api.call("civil.hydraulics.pipe_full_flow", {"D": 2, "S": 0.01, "n": 0.013})
    assert not r["ok"] and r["type"] == "UnitsError" and r["error"].startswith("D:")
    assert api.call("civil.hydraulics.pipe_full_flow", {"D": "2 ft", "S": 0.01, "n": 0.013})["ok"]


# ---------------------------------------------------------------- civil

def test_hydraulics_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^D:"):
        hy.pipe_full_flow(0.6, 0.01, 0.013)               # was silently read as metres
    with pytest.raises(UnitsError, match="^b:"):
        hy.Rectangular(3.0)
    with pytest.raises(UnitsError, match="^y:"):
        hy.manning_Q(hy.Rectangular(ft(10)), 2.0, 0.001, 0.013)
    with pytest.raises(UnitsError, match=r"reaches\[0\]\.D"):
        hy.storm_drain_hgl([{"D": 1.5, "L": ft(100), "n": 0.013, "Q": Q_(5, "cfs"),
                             "inv_up": ft(101), "inv_dn": ft(100)}], ft(99))
    a = hy.normal_depth(hy.Trapezoidal(ft(10), 2.0), Q_(300, "cfs"), 0.002, 0.03)
    b = hy.normal_depth(hy.Trapezoidal(m(3.048), 2.0), Q_(300, "cfs").to("m**3/s"), 0.002, 0.03)
    assert mag(a["y_n"], "ft") == pytest.approx(mag(b["y_n"], "ft"), rel=1e-9)
    j1 = hy.hydraulic_jump(hy.Rectangular(ft(10)), Q_(400, "cfs"), ft(1.2))
    j2 = hy.hydraulic_jump(hy.Rectangular(m(3.048)), Q_(400, "cfs"), m(1.2 * 0.3048))
    assert mag(j1["y2"], "ft") == pytest.approx(mag(j2["y2"], "ft"), rel=1e-9)


def test_hydrology_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^L:"):
        hd.tc_kirpich(1000, 0.02)
    with pytest.raises(UnitsError, match=r"durations\[0\]"):
        hd.IDF([5, 10], {10: Q_([0.5, 0.7], "inch")})       # bare minutes refused
    with pytest.raises(UnitsError, match=r"depths\[10\]"):
        hd.IDF(Q_([5, 10], "min"), {10: [0.5, 0.7]})        # bare inches refused
    with pytest.raises(ValueError, match="mix"):
        hd.composite_C([2.0, Q_(3, "acre")], [0.9, 0.3])
    assert hd.composite_C([2, 3], [0.9, 0.3]) == pytest.approx(hd.composite_C(
        [Q_(2, "acre"), Q_(3, "acre")], [0.9, 0.3]))        # same-unit weights: ratio only
    a = hd.tc_kirpich(ft(3000), 0.02)
    b = hd.tc_kirpich(m(3000 * 0.3048), 0.02)
    assert mag(a, "min") == pytest.approx(mag(b, "min"), rel=1e-12)
    a = hd.cn_runoff(Q_(5, "inch"), 80)["Q"]
    b = hd.cn_runoff(Q_(127, "mm"), 80)["Q"]
    assert mag(a, "inch") == pytest.approx(mag(b, "inch"), rel=1e-12)


def test_routing_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="elevations"):
        ro.StageStorage([100, 102], Q_([1000, 2000], "ft**2"))
    with pytest.raises(UnitsError, match="^L:"):
        ro.spillway_head_for_Q(Q_(50, "cfs"), 20, 3.0)
    a = ro.spillway_head_for_Q(Q_(50, "cfs"), ft(20), 3.0)
    b = ro.spillway_head_for_Q(Q_(50, "cfs").to("m**3/s"), m(20 * 0.3048), 3.0)
    assert mag(a, "ft") == pytest.approx(mag(b, "ft"), rel=1e-12)
    ss = ro.StageStorage(Q_([100, 104], "ft"), Q_([1000, 3000], "ft**2"))
    with pytest.raises(UnitsError, match="outflow"):
        ro.route_modified_puls(Q_([0, 3600], "s"), Q_([0, 10], "cfs"), ss, lambda z: 1.0)


def test_structures_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^H:"):
        st.weir_rectangular(ft(10), 1.5, C_us=3.33)
    with pytest.raises(UnitsError, match="^elevations"):
        st.combined_rating([100, 101], {})                  # bare elevations were read as ft
    with pytest.raises(ValueError, match="both"):
        st.villemonte_factor(ft(2), 1.0)
    a = st.weir_rectangular(ft(10), ft(1.5), C_us=3.33)["Q"]
    b = st.weir_rectangular(m(3.048), m(1.5 * 0.3048), C_us=3.33)["Q"]
    assert mag(a, "cfs") == pytest.approx(mag(b, "cfs"), rel=1e-12)


# ---------------------------------------------------------------- geo

PCF = Q_(120, "pcf_f")


def test_bearing_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^B:"):
        gb.bearing_capacity(5, ft(3), 0, 30, PCF)
    with pytest.raises(UnitsError, match="^eB:"):
        gb.bearing_capacity(ft(5), ft(3), 0, 30, PCF, eB=0.5)   # was silently ft
    with pytest.raises(UnitsError, match="^M_B:"):
        gb.contact_pressure(Q_(100, "kip"), ft(10), ft(10), M_B=100.0)
    a = gb.bearing_capacity(ft(5), ft(3), Q_(200, "psf"), 30, PCF, eB=ft(0.3))["q_ult"]
    b = gb.bearing_capacity(m(5 * 0.3048), m(3 * 0.3048), Q_(200, "psf").to("kPa"), 30,
                            PCF.to("kN/m**3"), eB=m(0.3 * 0.3048))["q_ult"]
    assert mag(a, "psf") == pytest.approx(mag(b, "psf"), rel=1e-9)


def test_retention_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^a:"):
        rt.equivalent_well_radius(10, 20)                   # was a silent dimensionless result
    with pytest.raises(UnitsError, match=r"layers\[0\]\.thickness"):
        rt.pressure_profile([{"thickness": 10, "gamma": PCF, "phi": 30}])
    with pytest.raises(UnitsError, match="^z_offset"):
        rt.rankine_side_fn([{"thickness": None, "gamma": PCF, "phi": 30}], z_offset=10.0)
    with pytest.raises(UnitsError, match="pressure"):
        rt.support_loads([(0, 0), (30, 800)], [ft(10)], ft(30))
    lay_ft = [{"thickness": ft(20), "gamma": PCF, "phi": 30}]
    lay_m = [{"thickness": m(20 * 0.3048), "gamma": PCF.to("kN/m**3"), "phi": 30}]
    a = rt.pressure_profile(lay_ft, water_depth=ft(8), surcharge=Q_(250, "psf"))["P"]
    b = rt.pressure_profile(lay_m, water_depth=m(8 * 0.3048), surcharge=Q_(250, "psf").to("kPa"))["P"]
    assert mag(a, "lbf/ft") == pytest.approx(mag(b, "lbf/ft"), rel=1e-6)


def test_settlement_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^H:"):
        gs.consolidation(10, 0.3, 0.05, 0.9, Q_(1000, "psf"), Q_(500, "psf"))
    with pytest.raises(UnitsError, match="^x:"):
        gs.stress_rectangle(Q_(1000, "psf"), ft(10), ft(10), ft(5), 2.0)
    with pytest.raises(UnitsError, match="^t:"):
        gs.degree_of_consolidation(30, Q_(0.1, "ft**2/day"), ft(5))
    with pytest.raises(UnitsError, match="Es_layers"):
        gs.layered_elastic_settlement(Q_(2000, "psf"), ft(5), ft(5), 200000.0)
    a = gs.consolidation(ft(10), 0.3, 0.05, 0.9, Q_(1000, "psf"), Q_(500, "psf"))["S"]
    b = gs.consolidation(m(3.048), 0.3, 0.05, 0.9, Q_(1000, "psf").to("kPa"), Q_(500, "psf").to("kPa"))["S"]
    assert mag(a, "inch") == pytest.approx(mag(b, "inch"), rel=1e-9)


def test_compaction_excavation_improvement_strict_and_invariant():
    with pytest.raises(UnitsError, match="^wet:"):
        gc.dry_density(130, 0.12)
    with pytest.raises(UnitsError, match="^depth:"):
        ex.trench_section(8, ft(3), 1.0)
    with pytest.raises(UnitsError, match="^d:"):
        im.replacement_ratio(2.5, spacing=ft(7))
    a = ex.trench_section(ft(8), ft(3), 1.0)["area"]
    b = ex.trench_section(m(8 * 0.3048), m(3 * 0.3048), 1.0)["area"]
    assert mag(a, "ft**2") == pytest.approx(mag(b, "ft**2"), rel=1e-12)
    assert gc.dry_density(Q_(130, "pcf_f"), 0.12).m == pytest.approx(
        gc.dry_density(Q_(130, "pcf_f").to("kN/m**3"), 0.12).m, rel=1e-12)


# ---------------------------------------------------------------- mech

def test_piping_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^D:"):
        hn.area(0.1)                                        # was a silent dimensionless number
    with pytest.raises(UnitsError, match="D"):
        pp.Segment("s", 6.065, ft(100))
    with pytest.raises(UnitsError, match="^dp_rated:"):
        pp.scaled_dp(46, Q_(610, "gpm"), Q_(650, "gpm"))
    fl_ = pp.fluid(rho=Q_(62.3, "lb/ft**3"), nu=Q_(1.08e-5, "ft**2/s"))
    a = pp.segment_loss(pp.Segment("a", Q_(6.065, "in"), ft(500)), Q_(600, "gpm"), fl_)["h"]
    b = pp.segment_loss(pp.Segment("b", Q_(6.065 * 25.4, "mm"), m(500 * 0.3048),
                                   Q_(0.00015 * 0.3048, "m")), Q_(600, "gpm").to("L/s"), fl_)["h"]
    assert mag(a, "ft") == pytest.approx(mag(b, "ft"), rel=1e-9)


def test_pumps_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="flows"):
        pu.PumpCurve([0, 300, 600], Q_([150, 130, 90], "ft"))
    p = pu.PumpCurve(Q_([0, 300, 600], "gpm"), Q_([150, 130, 90], "ft"))
    with pytest.raises(UnitsError, match="^flow:"):
        p.head(300)
    with pytest.raises(UnitsError, match="^k:"):
        pu.SystemCurve(k=1e-4)
    a = pu.operating_point(p, pu.SystemCurve(static=ft(40), k=Q_(1.5e-4, "ft/gpm**2")))["flow"]
    b = pu.operating_point(p, pu.SystemCurve(static=m(40 * 0.3048),
                                             k=Q_(1.5e-4, "ft/gpm**2").to("m/(L/s)**2")))["flow"]
    assert mag(a, "gpm") == pytest.approx(mag(b, "gpm"), rel=1e-9)


def test_flush_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^product_density:"):
        fl.product_for_active(Q_(10, "lb"), 0.1, product_density=10.9)
    with pytest.raises(UnitsError, match="^volume:"):
        fl.displacement_time(1000, Q_(100, "gpm"))
    with pytest.raises(UnitsError, match="mix"):
        fl.relative_margin(Q_(100, "psi"), 50)
    a = fl.gravity_drain_time(Q_(50, "ft**2"), Q_(0.1, "ft**2"), ft(8))
    b = fl.gravity_drain_time(Q_(50, "ft**2").to("m**2"), Q_(0.1, "ft**2").to("m**2"), m(8 * 0.3048))
    assert mag(a, "min") == pytest.approx(mag(b, "min"), rel=1e-12)


def test_psychro_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^T_db:"):
        ps.state(75, rh=0.5)                                # degF or degC? refused
    with pytest.raises(UnitsError, match="^z:"):
        ps.pressure_at_elevation(1000)
    a = ps.pressure_at_elevation(ft(5000))
    b = ps.pressure_at_elevation(m(5000 * 0.3048))
    assert mag(a, "Pa") == pytest.approx(mag(b, "Pa"), rel=1e-12)
    s1 = ps.state(Q_(75, "degF"), rh=0.5)
    s2 = ps.state(Q_((75 - 32) / 1.8, "degC"), rh=0.5)
    assert mag(s1["h"], "kJ/kg") == pytest.approx(mag(s2["h"], "kJ/kg"), rel=1e-9)


# ---------------------------------------------------------------- elec

def test_elec_strict_and_unit_invariant():
    with pytest.raises(UnitsError, match="^T_conductor_rating:"):
        am.ambient_correction(90, 40)                        # degC or degF? refused
    # the same temperatures in degF give the same factor
    assert am.ambient_correction(Q_(194, "degF"), Q_(104, "degF")) == pytest.approx(
        am.ambient_correction(Q_(90, "degC"), Q_(40, "degC")), rel=1e-12)
    with pytest.raises(UnitsError, match="^angle:"):
        pl.bend(Q_(100, "lbf"), 90, 0.5)                     # degrees or radians? refused
    with pytest.raises(UnitsError, match="^length_one_way:"):
        ci.voltage_drop(Q_(100, "A"), 200, Q_(0.05, "ohm/kft"), Q_(0.05, "ohm/kft"), 0.9)
    with pytest.raises(UnitsError, match="^der_total:"):
        der.min_load_screen(500, Q_(1, "MW"))
    with pytest.raises(UnitsError, match="^length:"):
        sc.z_cable(Q_(0.05, "ohm/kft"), Q_(0.04, "ohm/kft"), 100)
    a = ci.voltage_drop(Q_(100, "A"), ft(200), Q_(0.05, "ohm/kft"), Q_(0.05, "ohm/kft"), 0.9)
    b = ci.voltage_drop(Q_(100, "A"), m(200 * 0.3048), Q_(0.05, "ohm/kft"), Q_(0.05, "ohm/kft"), 0.9)
    assert mag(a, "V") == pytest.approx(mag(b, "V"), rel=1e-12)
    a = pl.straight(Q_(0, "lbf"), Q_(3, "lbf/ft"), ft(100), 0.35, incline=Q_(5, "degree"))
    b = pl.straight(Q_(0, "lbf"), Q_(3, "lbf/ft").to("N/m"), m(30.48), 0.35,
                    incline=Q_(math.radians(5), "radian"))
    assert mag(a, "lbf") == pytest.approx(mag(b, "lbf"), rel=1e-9)
