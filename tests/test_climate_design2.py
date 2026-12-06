"""Annual design conditions from hourly arrays (climate.design.design_conditions_hourly):
constructed records with known percentiles, numpy percentiles as a second method, CoolProp for
humidity ratio / enthalpy."""

import numpy as np
import pytest
from CoolProp.HumidAirProp import HAPropsSI

from plephys.climate import design as cl
from plephys.mech import eplus as ep
from plephys.units import Q_


def _known_record():
    # 8760 hours, dry bulbs -20 .. 40 C on a 0.1 C grid (~14-15 identical hours per value)
    rng = np.random.default_rng(7)
    db = np.round(np.linspace(-20.0, 40.0, 8760), 1)
    rng.shuffle(db)
    dp = np.round(np.minimum(db - 5.0, 25.0), 1)  # deterministic function of db
    return db, dp


def test_known_percentiles_rank_method():
    db, dp = _known_record()
    d = cl.design_conditions_hourly(Q_(db, "degC"), dp=Q_(dp, "degC"), pressure=Q_(101325, "Pa"),
                                    method="rank")
    s = np.sort(db)[::-1]
    for p in (0.4, 1.0, 2.0):
        k = int(np.ceil(p / 100 * 8760))
        assert d[f"DB_{p}"].magnitude == pytest.approx(s[k - 1])
    # 99.6 % exceeded: 8725 of 8760 hours at or above it
    assert d["DB_99.6"].magnitude == pytest.approx(s[int(np.ceil(0.996 * 8760)) - 1])


@pytest.mark.parametrize("p", [0.4, 1.0, 2.0, 99.0, 99.6])
def test_vs_numpy_percentile(p):
    rng = np.random.default_rng(3)
    db = np.round(rng.normal(15, 10, 3 * 8760), 1)
    dp = np.round(db - rng.uniform(1, 10, db.size), 1)
    d = cl.design_conditions_hourly(Q_(db, "degC"), dp=Q_(dp, "degC"), pressure=Q_(101325, "Pa"),
                                    method="rank")
    v = d[f"DB_{p}"].magnitude
    lo = np.percentile(db, 100 - p, method="lower")
    hi = np.percentile(db, 100 - p, method="higher")
    assert lo - 1e-9 <= v <= hi + 1e-9
    di = cl.design_conditions_hourly(Q_(db, "degC"), dp=Q_(dp, "degC"),
                                     pressure=Q_(101325, "Pa"))  # interpolated (default)
    assert abs(di[f"DB_{p}"].magnitude - np.percentile(db, 100 - p)) <= 0.1


def test_coincident_means_and_moisture_values():
    db, dp = _known_record()
    P = 101325.0
    d = cl.design_conditions_hourly(Q_(db, "degC"), dp=Q_(dp, "degC"), pressure=Q_(P, "Pa"),
                                    method="rank")
    for p in (0.4, 1.0, 2.0):
        t = d[f"DB_{p}"].magnitude
        # MCWB: every hour at that DB has dp = min(t - 5, 25)
        w = ep.psy_w_fn_tdp_pb(min(t - 5.0, 25.0), P)
        assert d[f"MCWB_at_DB_{p}"].magnitude == pytest.approx(ep.psy_twb_fn_tdb_w_pb(t, w, P))
        assert d[f"n_coincident_DB_{p}"] >= 1
        # dehumidification: DP = 25 C (capped) at every percentile; HR by CoolProp
        assert d[f"DP_{p}"].magnitude == pytest.approx(25.0)
        hr_cp = HAPropsSI("W", "T", 303.15, "P", P, "D", 298.15)
        # CoolProp includes the enhancement factor (real gas): ~0.5 % above the ideal-gas form
        assert d[f"HR_at_DP_{p}"].magnitude == pytest.approx(hr_cp, rel=6e-3)
        pw = ep.psy_psat_fn_temp(25.0)
        assert d[f"HR_at_DP_{p}"].magnitude == pytest.approx(0.621945 * pw / (P - pw), rel=1e-4)
    # enthalpy design value consistent with db/dp at the extreme hours (moist air h, kJ/kg)
    i = int(np.argmax(db))
    h_max = HAPropsSI("H", "T", db[i] + 273.15, "P", P, "D", min(dp[i], db[i]) + 273.15) / 1000
    assert d["ENTH_0.4"].magnitude <= h_max * 1.01


def test_degF_input_and_wb_route():
    rng = np.random.default_rng(11)
    db = np.round(rng.normal(60, 18, 8760))
    wb = np.minimum(db, np.round(db * 0.7 + 10))
    d = cl.design_conditions_hourly(Q_(db, "degF"), wb=Q_(wb, "degF"),
                                    pressure=Q_(14.696, "psi"), method="rank")
    assert str(d["DB_0.4"].units) == "degree_Fahrenheit" and d["resolution"] == 1.0
    # wb given: WB design value is a rank value of the wb data itself
    s = np.sort(wb)[::-1]
    assert d["WB_1.0"].magnitude == pytest.approx(s[int(np.ceil(0.01 * 8760)) - 1])
    assert d["DB_0.4"] >= d["DB_1.0"] >= d["DB_2.0"] > d["DB_99.0"] >= d["DB_99.6"]
    assert d["HUM_DP_99.6"] <= d["HUM_DP_99.0"]


def test_bare_numbers_refused():
    with pytest.raises(ValueError):
        cl.design_conditions_hourly([1.0, 2.0], dp=[0.0, 1.0])
