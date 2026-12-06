"""Climate tools: LCD parsing with flags, wet bulb (E+ vs CoolProp), percentiles (sort vs
histogram), coincident means, bins summing to the target hours."""

import random
from datetime import datetime, timedelta

import pytest

from plephys import climate as cl
from plephys.climate import design as dz
from plephys.climate.lcd import Observation

HEADER = ("STATION,DATE,LATITUDE,LONGITUDE,ELEVATION,NAME,REPORT_TYPE,SOURCE,"
          "HourlyDryBulbTemperature,HourlyWetBulbTemperature,HourlyDewPointTemperature,"
          "HourlyRelativeHumidity,HourlyStationPressure,HourlySeaLevelPressure,HourlyWindSpeed,"
          "HourlyPrecipitation\n")
ROWS = [
    "1,2024-07-01T00:51:00,33.4,-112.0,339.2,PHX,FM-15,7,105,70,55,19,28.70,29.70,8,0.00",
    "1,2024-07-01T01:51:00,33.4,-112.0,339.2,PHX,FM-15,7,104s,,54s,19,28.71,29.71,7,T",
    "1,2024-07-01T02:10:00,33.4,-112.0,339.2,PHX,FM-16,7,103,69,M,,28.71,,6,",
    "1,2024-07-01T02:51:00,33.4,-112.0,339.2,PHX,FM-12,4,102,69,54,20,28.72,,5,",
    "1,2024-07-01T03:51:00,33.4,-112.0,339.2,PHX,FM-15,7,*,*,*,*,28.72,,5,",
    "1,2024-07-01T23:59:00,33.4,-112.0,339.2,PHX,SOD  ,6,,,,,,,,0.00",
    "1,2024-07-31T23:59:00,33.4,-112.0,339.2,PHX,SOM  ,6,,,,,,,,1.20",
]


@pytest.fixture
def lcd_file(tmp_path):
    p = tmp_path / "lcd.csv"
    p.write_text(HEADER + "\n".join(ROWS) + "\n")
    return p


def test_parse_value_flags():
    assert cl.parse_lcd_value("104s") == (104.0, "s")
    assert cl.parse_lcd_value("T") == (0.0, "T")
    assert cl.parse_lcd_value("M") == (None, "M")
    assert cl.parse_lcd_value("*") == (None, "*")
    assert cl.parse_lcd_value("  ") == (None, "blank")
    assert cl.parse_lcd_value("29.92") == (29.92, "")


def test_read_lcd_filters_report_types_and_flags(lcd_file):
    obs = cl.read_lcd_csv(lcd_file)
    assert [o.report_type for o in obs] == ["FM-15", "FM-15", "FM-16", "FM-15"]   # no SOD/SOM/FM-12
    assert obs[1].db == 104 and obs[1].flags["db"] == "s" and obs[1].wb is None
    assert obs[1].precip == 0.0 and obs[1].flags["precip"] == "T"
    assert obs[2].dp is None and obs[2].flags["dp"] == "M"
    assert obs[3].db is None and obs[3].flags["db"] == "*"
    no_s = cl.read_lcd_csv(lcd_file, keep_suspect=False)
    assert no_s[1].db is None and no_s[1].dp is None
    allrt = cl.read_lcd_csv(lcd_file, report_types=None)
    assert "FM-12" in {o.report_type for o in allrt} and all(o.db is not None for o in allrt)
    s = cl.summary(obs)
    assert s["report_types"] == {"FM-15": 3, "FM-16": 1}
    assert len(cl.one_per_hour(obs)) == 4


def test_wet_bulb_eplus_vs_coolprop_and_reported(lcd_file):
    obs = cl.read_lcd_csv(lcd_file)
    p = obs[0].p_stn * dz.INHG_TO_PA
    a = cl.wet_bulb_F(105, dp_F=55, p_pa=p, method="eplus")
    b = cl.wet_bulb_F(105, dp_F=55, p_pa=p, method="coolprop")
    assert a == pytest.approx(b, abs=0.15)
    # elevation lowers the wet bulb of the same DB/DP pair (vs sea level)
    assert cl.wet_bulb_F(105, dp_F=55, p_pa=101325.0) > a
    # RH route agrees with the dew point route
    rh = cl.wet_bulb_F(95, rh_pct=40, p_pa=p, method="eplus")
    assert rh == pytest.approx(cl.wet_bulb_F(95, rh_pct=40, p_pa=p, method="coolprop"), abs=0.15)
    info = cl.attach_wet_bulb(obs, source="reported_else_computed")
    assert info["reported_used"] == 2 and info["computed"] == 1 and info["missing"] == 1
    assert obs[0].twb_F == 70


def test_standard_pressure_at_elevation():
    # ASHRAE Fundamentals ch. 1 table 1: 300 m -> 97.773 kPa
    assert cl.std_pressure_pa(300) == pytest.approx(97773, abs=15)


def _synthetic(n=8760, seed=1):
    rnd = random.Random(seed)
    t0 = datetime(2023, 1, 1)
    obs = []
    for i in range(n):
        db = round(75 + 25 * rnd.uniform(-1, 1) + 8 * rnd.gauss(0, 1))
        wb = min(db, round(55 + 0.25 * (db - 75) + 6 * rnd.gauss(0, 1)))
        o = Observation("S", t0 + timedelta(hours=i), "FM-15", "7", db=float(db), dp=wb - 5.0)
        o.twb_F = float(wb)
        obs.append(o)
    return obs


@pytest.mark.parametrize("pct", [0.4, 1.0, 2.0, 99.0, 99.6])
def test_percentile_sort_vs_histogram(pct):
    obs = _synthetic()
    v = [o.db for o in obs]
    a = cl.percentile_exceeded(v, pct, method="rank")
    b = cl.percentile_exceeded(v, pct, method="histogram")
    assert a == b
    # definition: at least p % of values are >= the result, fewer than p % are > it
    n = len(v)
    assert sum(x >= a for x in v) >= pct / 100 * n
    assert sum(x > a for x in v) < pct / 100 * n
    c = cl.percentile_exceeded(v, pct, method="interpolated")
    assert abs(c - a) <= 0.5


def test_percentile_small_known_case():
    vals = list(range(1, 1001))           # 1..1000
    assert cl.percentile_exceeded(vals, 1.0) == 991      # 10 values (991..1000) >= it
    assert cl.percentile_exceeded(vals, 0.4) == 997
    assert cl.percentile_exceeded(vals, 99.6) == 5
    with pytest.raises(ValueError):
        cl.percentile_exceeded(vals, 0)


def test_design_conditions_and_coincident_means():
    obs = _synthetic()
    d = cl.design_conditions(obs)
    assert d["DB_0.4"] >= d["DB_1.0"] >= d["DB_2.0"] > d["DB_99.0"] >= d["DB_99.6"]
    sel = [o.twb_F for o in obs if o.db == d["DB_0.4"]]
    assert d["MCWB_at_DB_0.4"] == pytest.approx(sum(sel) / len(sel))
    sel = [o.db for o in obs if o.twb_F == d["WB_1.0"]]
    assert d["MCDB_at_WB_1.0"] == pytest.approx(sum(sel) / len(sel))


def test_multi_year_combination(tmp_path):
    rows2 = [r.replace("2024-", "2023-") for r in ROWS]
    p1, p2 = tmp_path / "a.csv", tmp_path / "b.csv"
    p1.write_text(HEADER + "\n".join(ROWS) + "\n")
    p2.write_text(HEADER + "\n".join(rows2) + "\n")
    obs = cl.read_lcd_files([p1, p2])
    assert len(obs) == 8 and obs[0].time.year == 2023 and obs[-1].time.year == 2024
    p3 = tmp_path / "c.csv"
    p3.write_text(HEADER + "\n".join(r.replace("1,2024", "2,2024", 1) for r in ROWS) + "\n")
    with pytest.raises(ValueError):
        cl.read_lcd_files([p1, p3])


def test_bins_hours_sum_and_midpoint_rules():
    obs = _synthetic(n=3 * 8760 + 17)
    bins = cl.bin_observations(obs, integer_hours=True)
    chk = cl.bins_check(bins)
    assert chk["sum_hours"] == pytest.approx(8760.0, abs=1e-9)
    assert chk["n_obs"] == len(obs)
    assert sum(b["hours_int"] for b in bins) == 8760
    for b in bins:
        assert b["wb_lo"] % 2 == 0 and b["db_lo"] % 5 == 0
        assert b["wb_lo"] <= b["mean_wb"] < b["wb_lo"] + 2
        assert b["db_lo"] <= b["mean_db"] < b["db_lo"] + 5
        assert b["db_mid"] == max(b["db_lo"] + 2.5, b["wb_lo"] + 1)
    # lower edge inclusive
    assert dz.bin_index(70.0, 2.0) == 35 and dz.bin_index(71.9, 2.0) == 35
    assert dz.bin_index(-1.0, 5.0) == -1
