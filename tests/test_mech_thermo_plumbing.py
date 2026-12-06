"""Refrigeration cycles, steam/boilers/combustion, plumbing & fuel gas, thermal storage, and the
units-strictness sweep over every new mechanical module."""

import inspect
import math

import pytest
from CoolProp.CoolProp import PropsSI

from plephys.mech import coils, ducts, heat_exchangers, loads, plumbing, refrigeration, steam, storage
from plephys.units import Q_, UnitsError

rf, st, pl, sto = refrigeration, steam, plumbing, storage


# ---------------------------------------------------------------------------- refrigeration

def test_cengel_example_11_1_ideal_r134a_cycle():
    # Cengel & Boles, Thermodynamics 7e/8e Example 11-1: ideal VC cycle, R-134a, 0.14 -> 0.8 MPa,
    # 0.05 kg/s: Q_L = 7.18 kW, W_in = 1.81 kW, Q_H = 8.99 kW, COP_R = 3.97
    c = rf.vapor_compression_cycle("R134a", P_evap=Q_(0.14, "MPa"), P_cond=Q_(0.8, "MPa"), m_dot=Q_(0.05, "kg/s"))
    assert c["capacity"].m == pytest.approx(7.18, abs=0.03)
    assert c["compressor_power"].m == pytest.approx(1.81, abs=0.01)
    assert c["heat_rejection"].m == pytest.approx(8.99, abs=0.03)
    assert c["COP_cooling"] == pytest.approx(3.97, abs=0.02)
    assert c["states"][2]["T"].m == pytest.approx(31.31, abs=0.05)   # Tsat at 0.8 MPa
    assert c["COP_heating"] == pytest.approx(c["COP_cooling"] + 1, rel=1e-9)


def test_cycle_isentropic_efficiency_superheat_subcooling():
    base = rf.vapor_compression_cycle("R410A", T_evap=Q_(40, "degF"), T_cond=Q_(115, "degF"))
    real = rf.vapor_compression_cycle("R410A", T_evap=Q_(40, "degF"), T_cond=Q_(115, "degF"),
                                      superheat=Q_(10, "delta_degF"), subcooling=Q_(10, "delta_degF"),
                                      eta_isentropic=0.7, capacity=Q_(10, "ton_r"))
    assert real["COP_cooling"] < base["COP_cooling"] < base["COP_carnot"]
    s1 = real["states"][0]
    h2s = PropsSI("H", "P", real["states"][1]["P"].to("Pa").m, "S", s1["s"].to("J/(kg*K)").m, "R410A") / 1000
    assert real["w_comp"].m == pytest.approx((h2s - s1["h"].m) / 0.7, rel=1e-6)
    assert real["capacity"].to("ton_r").m == pytest.approx(10)
    assert real["kW_per_ton"].m == pytest.approx(3.517 / real["COP_cooling"], rel=1e-3)
    cc = rf.carnot_cop(Q_(0, "degC"), Q_(40, "degC"))
    assert cc["COP_cooling"] == pytest.approx(273.15 / 40)


def test_refrigerant_line_dT_matches_clausius_clapeyron():
    c = rf.vapor_compression_cycle("R410A", T_evap=Q_(40, "degF"), T_cond=Q_(115, "degF"))
    r = rf.refrigerant_line("R410A", "suction", Q_(40, "degF"), Q_(1.025, "in"), Q_(100, "ft"),
                            capacity=Q_(10, "ton_r"), cycle=c)
    T = Q_(40, "degF").to("K").m
    vg, vf = 1 / PropsSI("D", "T", T, "Q", 1, "R410A"), 1 / PropsSI("D", "T", T, "Q", 0, "R410A")
    hfg = PropsSI("H", "T", T, "Q", 1, "R410A") - PropsSI("H", "T", T, "Q", 0, "R410A")
    dT_cc = r["dp"].to("Pa").m * T * (vg - vf) / hfg
    assert r["dT_sat"].to("delta_degC").m == pytest.approx(dT_cc, rel=0.03)
    s = rf.liquid_line_static_loss("R410A", Q_(115, "degF"), Q_(20, "ft"))
    rho = PropsSI("D", "T", Q_(115, "degF").to("K").m, "Q", 0, "R410A")
    assert s["dp"].to("Pa").m == pytest.approx(rho * 9.80665 * 6.096, rel=1e-6)


# ---------------------------------------------------------------------------- steam / combustion

def test_steam_tables():
    s = st.saturation(Q_(101.325, "kPa"))
    assert s["h_fg"].m == pytest.approx(2256.4, abs=0.5)        # IAPWS / Keenan steam tables
    assert s["T_sat"].m == pytest.approx(99.97, abs=0.05)
    assert st.saturation(Q_(8, "bar"))["v_g"].m == pytest.approx(0.2404, abs=0.0005)


def test_flash_steam_10barg():
    # steam tables: hf(11.013 bar a) = 781.1, hf(1.013) = 419.0, hfg = 2257 -> 16.0 %
    r = st.flash_steam(Q_(10, "bar"), Q_(0, "bar"), gauge=True, m_condensate=Q_(1000, "kg/hr"))
    assert r["flash_fraction"] == pytest.approx((781.1 - 419.0) / 2257.0, abs=0.001)
    assert r["flash_steam"].to("kg/hr").m == pytest.approx(1000 * r["flash_fraction"])


def test_steam_pipe_velocity_sizing():
    # 5000 kg/h at 7 bar g, 25 m/s, v_g(8 bar a) = 0.2404 m3/kg -> D = sqrt(4 m v/(pi V)) = 130.4 mm
    d = st.steam_pipe_id_for_velocity(Q_(5000, "kg/hr"), Q_(7, "bar"), Q_(25, "m/s"), gauge=True)
    assert d.to("mm").m == pytest.approx(1000 * math.sqrt(4 * 5000 / 3600 * 0.2404 / (math.pi * 25)), rel=1e-3)
    p = st.steam_pipe(Q_(5000, "kg/hr"), Q_(7, "bar"), d, Q_(100, "m"), gauge=True)
    assert p["V"].to("m/s").m == pytest.approx(25, rel=1e-6)


def test_condensate_and_boiler():
    c = st.condensate_load(Q_(1000, "MBH"), Q_(0, "psi"), gauge=True)
    assert c["m_steam"].m == pytest.approx(1e6 / 970.3, rel=0.002)   # 970.3 Btu/lb at 212 F
    e = st.equivalent_evaporation(Q_(1000, "lb/hr"), Q_(0, "psi"), Q_(212, "degF"), gauge=True)
    assert e["factor"] == pytest.approx(1.0, abs=1e-4)
    assert st.boiler_horsepower(Q_(33475, "Btu/hr")).m == pytest.approx(1.0)
    assert st.boiler_efficiency(Q_(800, "MBH"), Q_(1000, "MBH")) == pytest.approx(0.8)
    fr = st.fuel_rate_volume(Q_(800, "MBH"), 0.8, Q_(1000, "Btu/ft**3"))
    assert fr["V_fuel"].m == pytest.approx(1000)


def test_combustion():
    assert st.excess_air_from_o2(3.0) == pytest.approx(3 / 17.9)
    m = st.stoichiometric_air(1, 4)            # methane: A/F = 17.2, CO2max = 11.7 % (textbook)
    assert m["air_fuel_mass"] == pytest.approx(17.2, abs=0.05)
    assert m["CO2_dry_pct"] == pytest.approx(11.7, abs=0.05)
    assert st.excess_air_from_co2(m["CO2_dry_pct"], 11.74) == pytest.approx(0.0, abs=0.01)
    ea = st.stoichiometric_air(1, 4, 0.2)
    # CO2 method: dry products grow by (EA * 9.52) of 10.52 mol -> EA_co2 = 0.2 * 9.52 / 8.52
    assert st.excess_air_from_co2(ea["CO2_dry_pct"], m["CO2_dry_pct"]) == pytest.approx(0.2 * 9.52 / 8.52, rel=1e-6)
    s = st.stack_loss_siegert(Q_(180, "degC"), Q_(20, "degC"), 3.0)
    assert s["stack_loss_pct"] == pytest.approx(160 * (0.66 / 18 + 0.009))


# ---------------------------------------------------------------------------- plumbing / gas

# IFGC (2021, as adopted in the NYC 2022 FGC) Table 402.4(2) (0.5 in. w.c. drop) and 402.4(3)
# (3.0 in. w.c.), Schedule 40, SG 0.60: (ID, length, cfh)
IFGC_LP = [(0.622, 10, 0.5, 172), (1.049, 10, 0.5, 678), (2.067, 10, 0.5, 4020),
           (0.622, 10, 3.0, 454), (1.049, 100, 3.0, 514), (4.026, 800, 3.0, 5680), (2.067, 200, 3.0, 2090)]


def test_ifgc_low_pressure_equation_reproduces_tables():
    for d, L, dh, cfh in IFGC_LP:
        q = pl.gas_flow_low_pressure(Q_(d, "in"), Q_(L, "ft"), Q_(dh, "in_wc"))
        assert q.m == pytest.approx(cfh, rel=0.012)


def test_gas_diameter_inverse_and_high_pressure():
    q = pl.gas_flow_low_pressure(Q_(1.049, "in"), Q_(60, "ft"), Q_(0.5, "in_wc"))
    r = pl.gas_pipe_diameter(q, Q_(60, "ft"), dH=Q_(0.5, "in_wc"),
                             candidates={"3/4": Q_(0.824, "in"), "1": Q_(1.049, "in")})
    assert r["D_min"].m == pytest.approx(1.049, rel=1e-9) and r["selected"] == "1"
    # HP equation at a small drop ~ LP equation (both Mueller forms): 1 in w.c. at 0.25 psig
    lp = pl.gas_flow_low_pressure(Q_(1.049, "in"), Q_(100, "ft"), Q_(1, "in_wc"))
    hp = pl.gas_flow_high_pressure(Q_(1.049, "in"), Q_(100, "ft"), Q_(0.25, "psi"), Q_(0.25 - 1 / 27.7, "psi"))
    assert hp.m == pytest.approx(lp.m, rel=0.03)
    # documented: Table 402.4(5) (2 psi, 1 psi drop) is lower than eq. 4-2 by 5-14 %
    t5 = pl.gas_flow_high_pressure(Q_(0.622, "in"), Q_(10, "ft"), Q_(2, "psi"), Q_(1, "psi"))
    assert 1.03 < t5.m / 1510 < 1.08
    pp = pl.gas_flow_low_pressure(Q_(1.049, "in"), Q_(10, "ft"), Q_(0.5, "in_wc"), fuel="propane")
    assert pp.m < 678
    assert pl.gas_demand(Q_(200000, "Btu/hr")).m == pytest.approx(200)


def test_water_demand_and_sizing():
    table = [(0, Q_(0, "gpm")), (10, Q_(8, "gpm")), (20, Q_(14, "gpm")), (40, Q_(22, "gpm"))]  # illustrative
    assert pl.demand_from_fixture_units(15, table).m == pytest.approx(11)
    a = pl.available_friction_rate(Q_(60, "psi"), Q_(30, "ft"), Q_(15, "psi"), Q_(200, "ft"),
                                   meter_loss=Q_(5, "psi"), fitting_allowance=0.5)
    assert a["available"].m == pytest.approx(60 - 12.99 - 15 - 5)
    assert a["rate_per_100ft"].m == pytest.approx(a["available"].m / 300 * 100)
    cands = {"3/4": Q_(0.785, "in"), "1": Q_(1.025, "in"), "1-1/4": Q_(1.265, "in"), "1-1/2": Q_(1.505, "in")}
    r = pl.size_water_pipe(Q_(30, "gpm"), cands, max_rate=Q_(5, "psi"), v_max=Q_(8, "ft/s"))
    sel = r["row"]
    assert sel["rate_per_100ft"].m <= 5 and sel["V"].m <= 8
    i = [x["name"] for x in r["rows"]].index(r["selected"])
    assert i == 0 or not r["rows"][i - 1]["ok"]
    assert pl.mixing_fraction(Q_(140, "degF"), Q_(50, "degF"), Q_(110, "degF")) == pytest.approx(2 / 3)


def test_storm_and_dhw():
    r = pl.roof_drain_flow(Q_(10000, "ft**2"), Q_(1, "in/hr"))
    assert r["flow"].m == pytest.approx(0.0104 * 10000, rel=0.002)   # IPC 1106: 0.0104 gpm/(ft2 in/h)
    assert pl.roof_drain_flow(Q_(1, "acre"), Q_(1, "in/hr"))["flow_cfs"].m == pytest.approx(1.008, rel=0.001)
    assert pl.roof_drain_flow(Q_(1000, "ft**2"), Q_(2, "in/hr"), wall_area=Q_(400, "ft**2"))[
        "contributing_area"].m == pytest.approx(1200)
    h = pl.pipe_heat_loss(Q_(1.125, "in"), Q_(1, "in"), Q_(0.035, "W/(m*K)"), Q_(140, "degF"), Q_(70, "degF"))
    r1, r2 = 1.125 * 0.0254 / 2, (1.125 / 2 + 1) * 0.0254
    R = math.log(r2 / r1) / (2 * math.pi * 0.035) + 1 / (2 * math.pi * r2 * 10)
    assert h["q_per_length"].to("W/m").m == pytest.approx((70 / 1.8) / R, rel=1e-6)
    assert pl.recirculation_flow(Q_(5000, "Btu/hr"), Q_(10, "delta_degF"),
                                 Q_(62.4, "lb/ft**3")).m == pytest.approx(5000 / (500 * 10), rel=0.002)
    assert pl.water_heater_recovery(Q_(100000, "Btu/hr"), 0.8, Q_(90, "delta_degF")).m == pytest.approx(
        80000 / (8.34 * 90), rel=0.002)


def test_expansion_tank():
    # ASHRAE water specific volume: 50 F 0.01602, 200 F 0.01663 ft3/lb -> v2/v1 = 1.0381
    r = pl.expansion_tank(Q_(1000, "gal"), Q_(50, "degF"), Q_(200, "degF"), Q_(12, "psi"), Q_(25, "psi"))
    assert r["v2_over_v1"] == pytest.approx(0.01663 / 0.01602, abs=0.0005)
    net = (r["v2_over_v1"] - 1) - 3 * 6.5e-6 * 150
    p1, p2 = 26.7, 39.7
    assert r["V_tank"].m == pytest.approx(1000 * net / (1 - p1 / p2), rel=1e-6)
    plain = pl.expansion_tank(Q_(1000, "gal"), Q_(50, "degF"), Q_(200, "degF"), Q_(12, "psi"), Q_(25, "psi"),
                              kind="plain")
    assert plain["V_tank"].m == pytest.approx(1000 * net / (14.7 / p1 - 14.7 / p2), rel=1e-6)
    # identity: plain == diaphragm when the fill pressure is atmospheric
    a = pl.expansion_tank(Q_(500, "gal"), Q_(60, "degF"), Q_(180, "degF"), Q_(0, "psi"), Q_(20, "psi"))
    b = pl.expansion_tank(Q_(500, "gal"), Q_(60, "degF"), Q_(180, "degF"), Q_(0, "psi"), Q_(20, "psi"), kind="plain")
    assert a["V_tank"].m == pytest.approx(b["V_tank"].m, rel=1e-9)


# ---------------------------------------------------------------------------- storage / VFD

def test_chw_storage_volume():
    r = sto.chw_storage_volume(Q_(10000, "ton_r*hr"), Q_(40, "degF"), Q_(56, "degF"), 1.0)
    # rule: 12000 Btu / (8.34 lb/gal * 16 F) = 89.9 gal per ton-h
    assert r["V_active"].m / 10000 == pytest.approx(12000 / (8.34 * 16), rel=0.01)
    r2 = sto.chw_storage_volume(Q_(10000, "ton_r*hr"), Q_(40, "degF"), Q_(56, "degF"), 0.9, 0.1, aspect_ratio=1)
    assert r2["V_total"].m == pytest.approx(r["V_active"].m / 0.9 / 0.9, rel=1e-6)
    assert r2["H"].m == pytest.approx(r2["D"].m)


def test_stratified_tank_conserves_energy_and_beats_mixed():
    H, V, Qf, hrs = 10.0, 500.0, 0.02, 4.0
    r = sto.stratified_discharge(Q_(H, "m"), Q_(V, "m**3"), Q_(Qf, "m**3/s"), Q_(6, "degC"), Q_(14, "degC"),
                                 Q_(hrs, "hr"), diffusivity=Q_(1e-6, "m**2/s"))
    turnover = Qf * hrs * 3600 / V
    # outlet still cold -> tank mean rose by span * turnover (finite-volume conservation)
    assert r["T_out"][-1].m == pytest.approx(6.0, abs=0.05)
    assert r["profile"].m.mean() == pytest.approx(6 + 8 * turnover, abs=0.05)
    assert r["T_out_mixed"][-1].m == pytest.approx(14 - 8 * math.exp(-turnover), rel=1e-9)
    d = sto.diffuser_inlet_numbers(Q_(2000, "gpm"), Q_(100, "ft"), Q_(1, "ft"), Q_(40, "degF"), Q_(56, "degF"))
    assert d["Fr"] > 0 and d["Re"] > 0


def test_vfd_energy():
    assert sto.vfd_power_fraction(0.5)["power_fraction"] == pytest.approx(0.125)
    assert sto.vfd_power_fraction(0.5, 0.3)["power_fraction"] == pytest.approx(0.5 * (0.3 + 0.7 * 0.25))
    c = [0.0013, 0.1470, 0.9506, -0.0998]   # 90.1 App. G VAV fan curve coefficients (input)
    assert sto.vfd_power_fraction(1.0, curve=c)["power_fraction"] == pytest.approx(0.9991)
    e = sto.vfd_annual_energy(Q_(50, "kW"), [(1.0, Q_(500, "hr")), (0.5, Q_(1000, "hr"))])
    assert e["energy_vfd"].m == pytest.approx(50 * 500 + 50 * 0.125 * 1000)
    assert e["energy_constant"].m == pytest.approx(50 * 1500)


# ---------------------------------------------------------------------------- strictness sweep

NEW = [heat_exchangers, coils, ducts, loads, refrigeration, steam, plumbing, storage]


def _dummy_call(fn, target):
    sig = inspect.signature(fn)
    kw = {p.name: (7.0 if p.name == target else None) for p in sig.parameters.values()
          if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    return fn(**kw)


def test_new_modules_refuse_bare_numbers():
    n = 0
    for mod in NEW:
        for name, fn in vars(mod).items():
            spec = getattr(fn, "__strict_units__", None)
            if name.startswith("_") or not spec or getattr(fn, "__module__", "") != mod.__name__:
                continue
            for pname in spec:
                with pytest.raises(UnitsError, match=f"^{pname}"):
                    _dummy_call(fn, pname)
                n += 1
    assert n > 150


def test_unit_invariance_examples():
    a = ducts.duct_friction(Q_(1000, "cfm"), D=Q_(12, "in"))["dp"].to("Pa").m
    b = ducts.duct_friction(Q_(1000, "cfm").to("m**3/s"), D=Q_(12, "in").to("m"))["dp"].to("Pa").m
    assert a == pytest.approx(b, rel=1e-9)
    c1 = refrigeration.vapor_compression_cycle("R134a", T_evap=Q_(0, "degC"), T_cond=Q_(40, "degC"))
    c2 = refrigeration.vapor_compression_cycle("R134a", T_evap=Q_(32, "degF"), T_cond=Q_(104, "degF"))
    assert c1["COP_cooling"] == pytest.approx(c2["COP_cooling"], rel=1e-9)
