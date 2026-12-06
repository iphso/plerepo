"""Earthwork: bank / loose / compacted volume conversions, cut and fill areas of cross sections,
average-end-area and prismoidal volumes, mass haul diagram (balance points, haul, freehaul and
overhaul) and hauling-unit productivity.

Definitions (Peurifoy, Schexnayder & Shapira, *Construction Planning, Equipment, and Methods*,
Ch. 4 and 9; Ghilani & Wolf, *Elementary Surveying*, Ch. 26):
    swell        = (gamma_bank / gamma_loose) - 1        loose V = bank V (1 + swell)
    load factor  = gamma_loose / gamma_bank = 1 / (1 + swell)
    shrinkage    = 1 - gamma_bank / gamma_compacted      compacted V = bank V (1 - shrinkage)
    shrinkage factor = 1 - shrinkage
    average end area   V = L (A1 + A2) / 2              (pyramid end, A2 = 0: V = A1 L / 3)
    prismoidal         V = L (A1 + 4 Am + A2) / 6
    prismoidal correction for three-level sections  Cp = L (c1 - c2)(D1 - D2) / 12   (ft^3;
                        c centre heights, D widths between slope stakes; V_pris = V_aea - Cp)
Mass ordinate = cumulative (cut - fill adjusted to bank measure); balance points where it
crosses the balance line; the area of a loop between balance points is the haul
(volume x distance), average haul = area / loop volume.  Overhaul (beyond freehaul FH):
area between the balance line and the freehaul chord minus V_overhaul x FH.
"""

from __future__ import annotations

import math

import pint

from ..units import Q_, mag, require, strict

_STATES = ("bank", "loose", "compacted")


def _uw(x, name):
    return require(x, ("lbf/ft**3", "lb/ft**3"), name)


def earthwork_factors(bank, loose=None, compacted=None) -> dict:
    """Swell, load factor, shrinkage and shrinkage factor from unit weights (or densities) of
    the same material in bank, loose and compacted states (all with units, same dimension)."""
    b = _uw(bank, "bank")
    out = {}
    if loose is not None:
        l = _uw(loose, "loose")
        out["swell"] = float(b / l) - 1
        out["load_factor"] = float(l / b)
    if compacted is not None:
        c = _uw(compacted, "compacted")
        out["shrinkage"] = 1 - float(b / c)
        out["shrinkage_factor"] = float(b / c)
    return out


@strict(volume="yd**3")
def convert_volume(volume, from_state: str, to_state: str, swell: float | None = None,
                   shrinkage: float | None = None) -> pint.Quantity:
    """Convert an earthwork volume between "bank", "loose" and "compacted" measure.
    swell and shrinkage as fractions (0.25 = 25 %) or percent (> 1 read as percent).
    bank -> loose x (1 + swell); bank -> compacted x (1 - shrinkage)."""
    f, t = from_state.lower(), to_state.lower()
    if f not in _STATES or t not in _STATES:
        raise ValueError(f"states: {_STATES}")
    sw = None if swell is None else (swell / 100 if swell > 1 else swell)
    sh = None if shrinkage is None else (shrinkage / 100 if shrinkage > 1 else shrinkage)

    def to_bank(v, s):
        if s == "bank":
            return v
        if s == "loose":
            if sw is None:
                raise ValueError("loose measure needs swell")
            return v / (1 + sw)
        if sh is None:
            raise ValueError("compacted measure needs shrinkage")
        return v / (1 - sh)

    vb = to_bank(volume, f)
    if t == "bank":
        return vb
    if t == "loose":
        if sw is None:
            raise ValueError("loose measure needs swell")
        return vb * (1 + sw)
    if sh is None:
        raise ValueError("compacted measure needs shrinkage")
    return vb * (1 - sh)


def _sta(x) -> float:
    if isinstance(x, str) and "+" in x:
        from ..econ.estimate import station
        return float(station(x))
    return mag(require(x, "ft", "station"), "ft")


def section_areas(ground: list, design: list) -> dict:
    """Cut and fill areas of a cross section between an existing-ground line and a design
    (template) line, both polylines [(offset, elevation)] with length units, offsets ascending.
    Integrated exactly (piecewise linear, crossings located) over the overlapping offset range:
    cut = integral of max(ground - design, 0), fill = integral of max(design - ground, 0)."""
    def pl(p, name):
        return [(mag(require(a, "ft", name), "ft"), mag(require(b, "ft", name), "ft")) for a, b in p]
    G, D = pl(ground, "ground"), pl(design, "design")
    lo, hi = max(G[0][0], D[0][0]), min(G[-1][0], D[-1][0])
    if hi <= lo:
        raise ValueError("ground and design lines do not overlap")
    xs = sorted({x for x, _ in G + D if lo <= x <= hi} | {lo, hi})

    def at(P, x):
        for (x1, y1), (x2, y2) in zip(P, P[1:]):
            if x1 - 1e-12 <= x <= x2 + 1e-12:
                return y1 if x2 == x1 else y1 + (y2 - y1) * (x - x1) / (x2 - x1)
        raise ValueError("offset outside polyline")

    cut = fill = 0.0
    for a, b in zip(xs, xs[1:]):
        da, db = at(G, a) - at(D, a), at(G, b) - at(D, b)
        w = b - a
        if da >= 0 and db >= 0:
            cut += w * (da + db) / 2
        elif da <= 0 and db <= 0:
            fill += -w * (da + db) / 2
        else:
            xc = w * da / (da - db)
            if da > 0:
                cut += xc * da / 2
                fill += (w - xc) * (-db) / 2
            else:
                fill += xc * (-da) / 2
                cut += (w - xc) * db / 2
    return {"cut": Q_(cut, "ft**2"), "fill": Q_(fill, "ft**2")}


def average_end_area(stations: list, areas: list, pyramid_ends: bool = False) -> dict:
    """Volumes between consecutive sections by average end area, V = L (A1 + A2)/2; with
    ``pyramid_ends`` a segment whose one end area is zero is taken as a pyramid V = A L / 3.
    Stations as lengths or "12+50" strings; areas with units.  Returns segment volumes and the
    total in yd^3."""
    S = [_sta(s) for s in stations]
    A = [mag(require(a, "ft**2", "areas"), "ft**2") for a in areas]
    if len(S) != len(A):
        raise ValueError("stations and areas differ in length")
    seg = []
    for i in range(len(S) - 1):
        L = S[i + 1] - S[i]
        a1, a2 = A[i], A[i + 1]
        if pyramid_ends and (a1 == 0) != (a2 == 0):
            v = max(a1, a2) * L / 3
        else:
            v = L * (a1 + a2) / 2
        seg.append(v / 27.0)
    return {"segments": Q_(seg, "yd**3"), "total": Q_(sum(seg), "yd**3")}


@strict(A1="ft**2", Am="ft**2", A2="ft**2", L="ft")
def prismoidal_volume(A1, Am, A2, L) -> pint.Quantity:
    """Prismoidal formula V = L (A1 + 4 Am + A2) / 6, Am the area of the MID section (computed
    from averaged dimensions, not the average of the end areas)."""
    return (L * (A1 + 4 * Am + A2) / 6).to("yd**3")


@strict(c1="ft", c2="ft", D1="ft", D2="ft", L="ft")
def prismoidal_correction(c1, c2, D1, D2, L) -> pint.Quantity:
    """Prismoidal correction for three-level sections, Cp = L (c1 - c2)(D1 - D2) / 12
    (= L (c1 - c2)(D1 - D2)/324 yd^3 with feet); prismoidal volume = average-end-area - Cp."""
    return (L * (c1 - c2) * (D1 - D2) / 12).to("yd**3")


# ---- mass haul -----------------------------------------------------------------------------------

def mass_haul(stations: list, cut: list, fill: list, shrinkage: float = 0.0, fill_factor: float | None = None,
              volumes: bool = False, balance: float = 0.0, freehaul=None) -> dict:
    """Mass haul diagram.

    ``cut`` / ``fill``: end AREAS at each station (default) or, with ``volumes``, segment
    VOLUMES between consecutive stations (len = len(stations) - 1).  Fill is converted to bank
    measure by dividing by (1 - shrinkage), or multiplying by ``fill_factor`` when given
    (e.g. 1.15).  Cut is bank measure.  Mass ordinate at station i = cumulative (cut - adjusted
    fill) from the first station, in bank yd^3.
    Balance points: stations where the ordinate crosses the ``balance`` line (linear
    interpolation).  For each loop between successive balance points: volume (max departure from
    the balance line), haul (loop area, yd^3 x station of 100 ft), average haul distance
    = area / volume and, with ``freehaul`` (length), overhaul (yd^3 x station beyond the freehaul
    distance, measured on the freehaul chord) and the overhaul volume.
    A rising ordinate is net cut, a falling one net fill: loops above the balance line move
    material forward (up-station), loops below move it back (down-station)."""
    S = [_sta(s) for s in stations]
    n = len(S)
    ff = fill_factor if fill_factor is not None else 1.0 / (1.0 - (shrinkage / 100 if shrinkage > 1 else shrinkage))
    if volumes:
        cv = [mag(require(v, "yd**3", "cut"), "yd**3") for v in cut]
        fv = [mag(require(v, "yd**3", "fill"), "yd**3") for v in fill]
        if len(cv) != n - 1 or len(fv) != n - 1:
            raise ValueError("segment volumes need len(stations) - 1 entries")
    else:
        cv = list(average_end_area(stations, cut)["segments"].magnitude)
        fv = list(average_end_area(stations, fill)["segments"].magnitude)
    M = [0.0]
    for c, f in zip(cv, fv):
        M.append(M[-1] + c - f * ff)
    base = float(balance)
    bps = []
    for i in range(n - 1):
        a, b = M[i] - base, M[i + 1] - base
        if a == 0 and (i == 0 or (M[i - 1] - base) != 0):
            bps.append(S[i])
        if a * b < 0:
            bps.append(S[i] + (S[i + 1] - S[i]) * a / (a - b))
    if M[-1] - base == 0 and (not bps or bps[-1] != S[-1]):
        bps.append(S[-1])
    # piecewise-linear curve with balance crossings inserted
    pts = [(S[0], M[0] - base)]
    for i in range(n - 1):
        a, b = M[i] - base, M[i + 1] - base
        if a * b < 0:
            pts.append((S[i] + (S[i + 1] - S[i]) * a / (a - b), 0.0))
        pts.append((S[i + 1], b))
    loops = []
    edges = sorted(set(bps))
    for x0, x1 in zip(edges, edges[1:]):
        seg = [(x, y) for x, y in pts if x0 - 1e-9 <= x <= x1 + 1e-9]
        if len(seg) < 2:
            continue
        sign = 1 if max(seg, key=lambda p: abs(p[1]))[1] > 0 else -1
        f = [(x, abs(y)) for x, y in seg]
        V = max(y for _, y in f)
        if V <= 0:
            continue
        area = sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(f, f[1:]))
        loop = {"from": Q_(x0, "ft"), "to": Q_(x1, "ft"), "volume": Q_(V, "yd**3"),
                "direction": "forward (up-station)" if sign > 0 else "back (down-station)",
                "haul_yd3_sta": area / 100.0, "average_haul": Q_(area / V, "ft")}
        if freehaul is not None:
            FH = mag(require(freehaul, "ft", "freehaul"), "ft")
            loop.update(_overhaul(f, FH))
        loops.append(loop)
    return {"stations": Q_(S, "ft"), "ordinates": Q_(M, "yd**3"), "balance_points": Q_(bps, "ft"),
            "loops": loops, "fill_factor": ff, "segment_cut": Q_(cv, "yd**3"), "segment_fill": Q_(fv, "yd**3")}


def _clip_area(f, H):
    tot = 0.0
    for (x1, y1), (x2, y2) in zip(f, f[1:]):
        w = x2 - x1
        if y1 <= H and y2 <= H:
            tot += w * (y1 + y2) / 2
        elif y1 >= H and y2 >= H:
            tot += w * H
        else:
            xc = w * (H - y1) / (y2 - y1)
            if y1 < H:
                tot += xc * (y1 + H) / 2 + (w - xc) * H
            else:
                tot += xc * H + (w - xc) * (H + y2) / 2
    return tot


def _width(f, H):
    xs = []
    for (x1, y1), (x2, y2) in zip(f, f[1:]):
        if (y1 - H) * (y2 - H) <= 0 and y1 != y2:
            xs.append(x1 + (x2 - x1) * (H - y1) / (y2 - y1))
        elif y1 >= H and y2 >= H:
            xs += [x1, x2]
    return (max(xs) - min(xs)) if xs else 0.0


def _overhaul(f, FH):
    width0 = f[-1][0] - f[0][0]
    V = max(y for _, y in f)
    if width0 <= FH:
        return {"freehaul_chord_volume": Q_(0.0, "yd**3"), "overhaul_volume": Q_(0.0, "yd**3"),
                "overhaul_yd3_sta": 0.0}
    lo, hi = 0.0, V
    for _ in range(200):
        mid = (lo + hi) / 2
        if _width(f, mid) > FH:
            lo = mid
        else:
            hi = mid
    H = (lo + hi) / 2
    oh = _clip_area(f, H) - H * FH
    return {"overhaul_volume": Q_(H, "yd**3"), "freehaul_volume": Q_(V - H, "yd**3"),
            "overhaul_yd3_sta": oh / 100.0,
            "overhaul_average_distance": Q_(oh / H if H else 0.0, "ft")}


# ---- productivity --------------------------------------------------------------------------------

@strict(load_time="minute", dump_time="minute", spot_time="minute", haul_distance="ft",
        haul_speed="mph", return_speed="mph", return_distance="ft")
def truck_cycle(load_time, haul_distance, haul_speed, return_speed=None, dump_time=Q_(0, "minute"),
                spot_time=Q_(0, "minute"), return_distance=None) -> dict:
    """Hauling unit cycle time: load + haul (distance / speed) + dump + return + spot / delays.
    Speeds are average travel speeds (from rimpull / grade analysis or a document)."""
    ht = (haul_distance / haul_speed).to("minute")
    rd = return_distance if return_distance is not None else haul_distance
    rs = return_speed if return_speed is not None else haul_speed
    rt = (rd / rs).to("minute")
    cyc = (load_time + ht + dump_time + rt + spot_time).to("minute")
    return {"cycle": cyc, "haul_time": ht, "return_time": rt}


@strict(cycle="minute", capacity_loose="yd**3", payload_limit="lbf", loose_unit_weight="lbf/ft**3",
        working_minutes_per_hour="minute")
def hauling_production(cycle, capacity_loose, swell: float = 0.0, payload_limit=None, loose_unit_weight=None,
                       working_minutes_per_hour=Q_(60, "minute"), units: int = 1) -> dict:
    """Production of ``units`` hauling units: load per trip = heaped capacity (loose yd^3),
    limited by the rated payload when payload_limit and the loose unit weight are given;
    trips per hour = working minutes per hour / cycle; production (loose) = trips x load;
    bank = loose / (1 + swell)."""
    load = capacity_loose.to("yd**3")
    limited = "volume"
    if payload_limit is not None and loose_unit_weight is not None:
        wv = (payload_limit / loose_unit_weight).to("yd**3")
        if wv < load:
            load, limited = wv, "weight"
    trips = float(working_minutes_per_hour / cycle)
    sw = swell / 100 if swell > 1 else swell
    loose = load * trips * units
    return {"load_per_trip_loose": load, "limited_by": limited, "trips_per_hour": trips,
            "production_loose": (loose / Q_(1, "hour")).to("yd**3/hour"),
            "production_bank": (loose / (1 + sw) / Q_(1, "hour")).to("yd**3/hour")}


@strict(truck_capacity="yd**3", bucket="yd**3", loader_cycle="minute", truck_cycle="minute")
def loader_truck_match(truck_capacity, bucket, loader_cycle, truck_cycle, fill_factor: float = 1.0,
                       exchange_time=Q_(0, "minute")) -> dict:
    """Loader / truck balance: passes = ceil(truck capacity / (bucket x fill factor)) (whole
    passes; the truck carries passes x bucket x fill, capped at its capacity); loading time =
    passes x loader cycle (+ truck exchange); number of trucks to keep the loader busy
    N = truck cycle / loading time (round up to avoid loader idle, down to avoid truck queuing).
    ``truck_cycle`` must include the loading time."""
    exch = require(exchange_time, "minute", "exchange_time")
    eff_b = bucket * fill_factor
    passes = math.ceil(float(truck_capacity / eff_b) - 1e-9)
    lt = (passes * loader_cycle + exch).to("minute")
    n = float(truck_cycle / lt)
    return {"passes": passes, "load_per_truck": min(passes * eff_b, truck_capacity).to("yd**3"),
            "loading_time": lt, "trucks_exact": n, "trucks_round_up": math.ceil(n - 1e-9),
            "trucks_round_down": max(1, math.floor(n + 1e-9))}
