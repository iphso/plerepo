"""NOAA NCEI Local Climatological Data (LCD) hourly CSV reader.

Conventions per the NCEI LCD dataset documentation (Special Indicator Appendix):
- ``s`` suffix = suspect value (the number is kept; the flag is recorded) - ``keep_suspect``
  controls whether suspect values are used (default True, as NCEI publishes them).
- ``T`` = trace (precipitation / snow) -> 0.0 with a trace flag.
- ``M`` = missing; blank = unreported -> None.
- ``*`` in an hourly element (no defined meaning there; for precipitation it means 'amount
  included in the following measurement') -> None.
- Daily (SOD) and monthly (SOM) summary rows share the file; they are NOT observations. Filter by
  REPORT_TYPE (stripped of the trailing blanks NCEI pads it with): FM-15 (METAR routine),
  FM-16 (SPECI special), FM-12 (SYNOP) etc.
Temperatures are whole deg F, station pressure inches of mercury, RH percent, times LST.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HOURLY_FIELDS = {
    "db": "HourlyDryBulbTemperature",
    "wb": "HourlyWetBulbTemperature",
    "dp": "HourlyDewPointTemperature",
    "rh": "HourlyRelativeHumidity",
    "p_stn": "HourlyStationPressure",
    "p_sl": "HourlySeaLevelPressure",
    "wind": "HourlyWindSpeed",
    "precip": "HourlyPrecipitation",
}


def parse_lcd_value(text: str | None) -> tuple[float | None, str]:
    """Parse one LCD cell -> (value or None, flag) with flag in {'', 's', 'T', 'M', '*', 'blank',
    'text'}."""
    if text is None:
        return None, "blank"
    t = text.strip()
    if t == "":
        return None, "blank"
    if t == "M":
        return None, "M"
    if t == "T":
        return 0.0, "T"
    if t == "*" or t.endswith("*"):
        return None, "*"
    flag = ""
    if t.endswith("s"):
        flag = "s"
        t = t[:-1].strip()
    try:
        return float(t), flag
    except ValueError:
        return None, "text"


@dataclass
class Observation:
    station: str
    time: datetime
    report_type: str
    source: str
    db: float | None = None  # deg F
    wb: float | None = None  # deg F (as reported)
    dp: float | None = None  # deg F
    rh: float | None = None  # percent
    p_stn: float | None = None  # inHg
    p_sl: float | None = None
    wind: float | None = None
    precip: float | None = None
    flags: dict = field(default_factory=dict)
    elevation_m: float | None = None


def read_lcd_csv(path, *, report_types=("FM-15", "FM-16"), keep_suspect: bool = True,
                 station: str | None = None) -> list[Observation]:
    """Read one LCD CSV and return hourly observations of the chosen report types.

    ``report_types=None`` returns every row that has a dry-bulb value (still excluding SOD/SOM).
    With ``keep_suspect=False`` a value flagged 's' is set to None (flag kept).
    """
    want = None if report_types is None else {r.strip().upper() for r in report_types}
    out: list[Observation] = []
    with open(Path(path), newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rt = (r.get("REPORT_TYPE") or "").strip().upper()
            if rt in ("SOD", "SOM"):
                continue
            if want is not None and rt not in want:
                continue
            stn = (r.get("STATION") or "").strip()
            if station is not None and stn != station:
                continue
            o = Observation(stn, datetime.fromisoformat(r["DATE"].strip()), rt,
                            (r.get("SOURCE") or "").strip())
            try:
                o.elevation_m = float(r.get("ELEVATION") or "nan")
            except ValueError:
                pass
            for key, col in HOURLY_FIELDS.items():
                v, flag = parse_lcd_value(r.get(col))
                if flag == "s" and not keep_suspect:
                    v = None
                if flag:
                    o.flags[key] = flag
                setattr(o, key, v)
            if want is None and o.db is None:
                continue
            out.append(o)
    return out


def read_lcd_files(paths, **kw) -> list[Observation]:
    """Several station-years (period of record) concatenated in time order. Pass ``station=`` to
    guard against mixing stations; files for other stations raise unless filtered."""
    obs: list[Observation] = []
    for p in paths:
        obs.extend(read_lcd_csv(p, **kw))
    stations = {o.station for o in obs}
    if len(stations) > 1 and kw.get("station") is None:
        raise ValueError(f"observations from several stations {sorted(stations)}; pass station=")
    obs.sort(key=lambda o: o.time)
    return obs


def one_per_hour(obs: list[Observation], prefer: str = "FM-15") -> list[Observation]:
    """Reduce to one observation per clock hour (the ``prefer`` report type, else the first)."""
    by: dict = {}
    for o in obs:
        k = o.time.replace(minute=0, second=0, microsecond=0)
        cur = by.get(k)
        if cur is None or (cur.report_type != prefer and o.report_type == prefer):
            by[k] = o
    return [by[k] for k in sorted(by)]


def summary(obs: list[Observation]) -> dict:
    """Counts of report types, missing and flagged values (for the calc package)."""
    from collections import Counter
    rt = Counter(o.report_type for o in obs)
    miss = {k: sum(1 for o in obs if getattr(o, k) is None) for k in HOURLY_FIELDS}
    flags = Counter((k, f) for o in obs for k, f in o.flags.items())
    years = sorted({o.time.year for o in obs})
    return {"n": len(obs), "report_types": dict(rt), "missing": miss,
            "flags": {f"{k}:{f}": n for (k, f), n in flags.items()}, "years": years}
