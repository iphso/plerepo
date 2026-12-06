"""Outdoor sound propagation: ISO 9613-2 (octave-band engineering method), ISO 9613-1
atmospheric absorption, Maekawa / Kurze-Anderson barrier attenuation, and a simple
spherical-spreading screening model with point-source energy summation.

Method (ISO 9613-2:1996 equation numbers)
- Receiver level per octave band (Eq. 3): L_fT = L_W + D_c - A, A = A_div + A_atm + A_gr + A_bar
  (+ A_misc, not modelled).
- A_div = 20 lg(d/d0) + 11 dB, d0 = 1 m (Eq. 7) - spherical spreading from a point source.
- A_atm = alpha d / 1000, alpha in dB/km (Eq. 8). alpha from ISO 9613-1:1993 Eq. (3)-(5) and
  Annex B (water-vapour molar concentration), or a user value / ISO 9613-2 Table 2.
- A_gr, general method (7.3.1, Table 3): A_s + A_r + A_m with ground factors G_s, G_m, G_r
  (0 hard, 1 porous) and the a'(h), b'(h), c'(h), d'(h) functions; q = 0 if d_p <= 30(h_s+h_r)
  else 1 - 30(h_s+h_r)/d_p. Alternative method for A-weighted levels (7.3.2, Eq. 10):
  A_gr = 4.8 - (2 h_m/d)(17 + 300/d) >= 0, h_m = mean path height above ground.
- A_bar (7.4, Eq. 12-18): D_z = 10 lg[3 + (C2/lambda) C3 z K_met], C2 = 20, C3 = 1 (single
  diffraction) or [1 + (5 lambda/e)^2]/[1/3 + (5 lambda/e)^2] (double, edge spacing e);
  K_met = exp[-(1/2000) sqrt(d_ss d_sr d/(2z))] for z > 0; D_z <= 20 dB single / 25 dB double;
  over-the-top A_bar = D_z - A_gr >= 0. Path difference z = d_ss + e + d_sr - d. When the line
  of sight clears the barrier (z <= 0) no screening is applied (the negative-z branch of
  Eq. 14 is not used).
- Maekawa (1968) chart via the Kurze & Anderson (1971) fit:
  Delta L = 5 + 20 lg[sqrt(2 pi N)/tanh(sqrt(2 pi N))], N = 2 z/lambda (Fresnel number).
- Energy sum: L = 10 lg sum 10^(L_i/10).
- A-weighting octave corrections (IEC 61672-1): 63 Hz -26.2 ... 8 kHz -1.1 dB.
- Simple screening model (site-planning briefs): L = L_W - 20 lg(d/1 m) - 11 - IL, with an
  insertion loss IL (e.g. 10 dB) when a structure or berm blocks the 3D line of sight.

Levels are plain floats in dB; lengths / heights are quantities or coordinates with ``unit``.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, strict
from ._common import L, length_unit

BANDS = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
A_WEIGHT = {63: -26.2, 125: -16.1, 250: -8.6, 500: -3.2, 1000: 0.0, 2000: 1.2, 4000: 1.0, 8000: -1.1}
C_SOUND = 340.0  # m/s, ISO 9613-2 7.4


def sum_levels(levels: list) -> float:
    """Energetic sum of sound levels in dB: 10 lg sum 10^(L/10)."""
    s = sum(10 ** (float(x) / 10.0) for x in levels if x is not None and x != -math.inf)
    return 10 * math.log10(s) if s > 0 else -math.inf


def a_weighted_total(band_levels: dict) -> float:
    """A-weighted overall level (dBA) from octave-band levels {63: dB, ..., 8000: dB}."""
    return sum_levels([L_ + A_WEIGHT[int(f)] for f, L_ in band_levels.items()])


@strict(T="degC", p="Pa")
def iso9613_1_alpha(f: float, T="20 degC", RH: float = 70.0, p="101.325 kPa") -> float:
    """Pure-tone atmospheric absorption coefficient alpha in dB/km (ISO 9613-1:1993 Eq. 3-5,
    Annex B). f: frequency in Hz (plain float); T temperature; RH relative humidity in %;
    p ambient pressure. For octave bands ISO 9613-2 Table 2 uses the nominal mid-band f."""
    Tk = T.to("kelvin").magnitude
    pa = p.to("kPa").magnitude
    pr, T0, T01 = 101.325, 293.15, 273.16
    C = -6.8346 * (T01 / Tk) ** 1.261 + 4.6151
    h = RH * 10 ** C / (pa / pr)
    frO = (pa / pr) * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = (pa / pr) * (Tk / T0) ** -0.5 * (9 + 280 * h * math.exp(-4.170 * ((Tk / T0) ** (-1 / 3) - 1)))
    a = 8.686 * f ** 2 * (1.84e-11 * (pa / pr) ** -1 * (Tk / T0) ** 0.5 + (Tk / T0) ** -2.5 * (
        0.01275 * math.exp(-2239.1 / Tk) / (frO + f ** 2 / frO)
        + 0.1068 * math.exp(-3352.0 / Tk) / (frN + f ** 2 / frN)))
    return a * 1000.0


def alpha_octaves(T="10 degC", RH: float = 70.0, p="101.325 kPa", exact_midband: bool = True) -> dict:
    """alpha (dB/km) for the eight octave bands 63 Hz - 8 kHz, keyed by nominal band.

    exact_midband: evaluate at the exact base-10 mid-band frequencies 1000 * 10^(3k/10)
    (63.1, 125.9, ..., 7943 Hz), which reproduces ISO 9613-2 Table 2; False uses the nominal
    frequencies (slightly higher alpha at 8 kHz)."""
    out = {}
    for k, f in zip(range(-4, 4), BANDS):
        fe = 1000 * 10 ** (3 * k / 10) if exact_midband else f
        out[f] = iso9613_1_alpha(fe, T, RH, p)
    return out


@strict(d="m")
def a_div(d) -> float:
    """Geometric divergence A_div = 20 lg(d/1 m) + 11 dB (ISO 9613-2 Eq. 7)."""
    return 20 * math.log10(mag(d, "m")) + 11.0


@strict(d="m")
def a_atm(d, alpha_db_per_km: float) -> float:
    """Atmospheric absorption A_atm = alpha d / 1000 (ISO 9613-2 Eq. 8), alpha in dB/km."""
    return alpha_db_per_km * mag(d, "m") / 1000.0


@strict(d="m", hs="m", hr="m", hm="m")
def a_gr_simplified(d, hs=None, hr=None, hm=None) -> float:
    """Ground attenuation, alternative A-weighted method (ISO 9613-2 Eq. 10):
    A_gr = 4.8 - (2 h_m/d)(17 + 300/d) >= 0; h_m = mean path height (default (hs+hr)/2)."""
    dm = mag(d, "m")
    if hm is None:
        if hs is None or hr is None:
            raise ValueError("give hm or both hs and hr")
        h = (mag(hs, "m") + mag(hr, "m")) / 2
    else:
        h = mag(hm, "m")
    return max(0.0, 4.8 - (2 * h / dm) * (17 + 300 / dm))


@strict(dp="m", hs="m", hr="m")
def a_gr_general(dp, hs, hr, Gs: float, Gm: float, Gr: float) -> dict:
    """Ground attenuation per octave band, general method (ISO 9613-2 7.3.1, Table 3).

    dp: source-receiver distance projected on the ground plane; hs, hr heights; G factors
    0 (hard) .. 1 (porous) for source, middle and receiver regions.
    Returns {band: {"As","Ar","Am","Agr"}}."""
    d = mag(dp, "m")
    h_s, h_r = mag(hs, "m"), mag(hr, "m")

    def fns(h):
        e1 = 1 - math.exp(-d / 50)
        a = 1.5 + 3.0 * math.exp(-0.12 * (h - 5) ** 2) * e1 + 5.7 * math.exp(-0.09 * h ** 2) * (1 - math.exp(-2.8e-6 * d ** 2))
        b = 1.5 + 8.6 * math.exp(-0.09 * h ** 2) * e1
        c = 1.5 + 14.0 * math.exp(-0.46 * h ** 2) * e1
        dd = 1.5 + 5.0 * math.exp(-0.9 * h ** 2) * e1
        return {125: a, 250: b, 500: c, 1000: dd}

    def edge(G, h):
        f = fns(h)
        out = {63: -1.5}
        for band in (125, 250, 500, 1000):
            out[band] = -1.5 + G * f[band]
        for band in (2000, 4000, 8000):
            out[band] = -1.5 * (1 - G)
        return out

    q = 0.0 if d <= 30 * (h_s + h_r) else 1 - 30 * (h_s + h_r) / d
    As, Ar = edge(Gs, h_s), edge(Gr, h_r)
    res = {}
    for band in BANDS:
        Am = -3 * q if band == 63 else -3 * q * (1 - Gm)
        res[band] = {"As": As[band], "Ar": Ar[band], "Am": Am, "Agr": As[band] + Ar[band] + Am}
    return res


def maekawa_attenuation(N: float) -> float:
    """Barrier attenuation (dB) from the Fresnel number N = 2 z / lambda, Maekawa's chart as
    fitted by Kurze & Anderson (1971): 5 + 20 lg[sqrt(2 pi N)/tanh(sqrt(2 pi N))] for N > 0;
    5 + 20 lg[sqrt(2 pi |N|)/tan(sqrt(2 pi |N|))] for -0.2 < N < 0 (shadow-edge region);
    0 for N <= -0.2. Usually capped at 20-24 dB in practice (not applied here)."""
    if N <= -0.2:
        return 0.0
    if abs(N) < 1e-12:
        return 5.0
    x = math.sqrt(2 * math.pi * abs(N))
    if N > 0:
        return 5 + 20 * math.log10(x / math.tanh(x))
    return max(0.0, 5 + 20 * math.log10(x / math.tan(x)))


@strict(z="m", dss="m", dsr="m", d="m", e="m")
def barrier_dz(f: float, z, dss=None, dsr=None, d=None, e=None, lateral: bool = False) -> float:
    """ISO 9613-2 barrier screening D_z (Eq. 14) for one octave band.

    f: band centre frequency (Hz); z: path difference; dss / dsr: source -> first edge and last
    edge -> receiver distances, d: direct distance (all three for K_met; omitted -> K_met = 1);
    e: distance between the two edges for double diffraction (thick barrier / building).
    lateral: diffraction round a vertical edge (K_met = 1). Capped at 20 dB (single) /
    25 dB (double). Returns 0 for z <= 0."""
    zm = mag(z, "m")
    if zm <= 0:
        return 0.0
    lam = C_SOUND / f
    if e is not None and mag(e, "m") > 0:
        em = mag(e, "m")
        C3 = (1 + (5 * lam / em) ** 2) / (1 / 3 + (5 * lam / em) ** 2)
        cap = 25.0
    else:
        C3, cap = 1.0, 20.0
    if lateral or dss is None or dsr is None or d is None:
        K = 1.0
    else:
        K = math.exp(-(1 / 2000) * math.sqrt(mag(dss, "m") * mag(dsr, "m") * mag(d, "m") / (2 * zm)))
    return min(cap, 10 * math.log10(3 + (20 / lam) * C3 * zm * K))


def barrier_geometry(source: list, receiver: list, barrier: dict, unit: str) -> dict | None:
    """Diffraction geometry over the top of a prismatic barrier / building between source and
    receiver ([x, y, z] in ``unit``; barrier {"polygon": [[x,y],...], "height": h}).

    Edge points are where the 2D path enters / leaves the footprint, at the barrier height.
    Returns {"z", "dss", "dsr", "d", "e"} (quantities; e = 0 for a thin wall given as a
    2-point polyline {"line": [[x,y],[x,y]], "height": h}) or None if the path misses it."""
    from shapely import geometry as g
    u = length_unit(unit)
    s, r = list(map(float, source)), list(map(float, receiver))
    path = g.LineString([s[:2], r[:2]])
    if "line" in barrier:
        geom = g.LineString(barrier["line"])
    else:
        geom = g.Polygon(barrier["polygon"])
    inter = path.intersection(geom)
    if inter.is_empty:
        return None
    pts = []
    for part in getattr(inter, "geoms", [inter]):
        pts += list(part.coords)
    d2 = path.length
    ts = sorted(math.dist(s[:2], p) / d2 for p in pts)
    h = float(barrier["height"])

    def at(t):
        return [s[0] + t * (r[0] - s[0]), s[1] + t * (r[1] - s[1]), h]

    e1, e2 = at(ts[0]), at(ts[-1])
    dss, e, dsr = math.dist(s, e1), math.dist(e1, e2), math.dist(e2, r)
    d = math.dist(s, r)
    return {"z": Q_(dss + e + dsr - d, u), "dss": Q_(dss, u), "dsr": Q_(dsr, u), "d": Q_(d, u),
            "e": Q_(e, u)}


def iso9613_level(Lw: dict, source: list, receiver: list, unit: str, Gs: float = 0.0,
                  Gm: float = 0.0, Gr: float = 0.0, alpha: dict | None = None, T="10 degC",
                  RH: float = 70.0, barriers: list | None = None, Dc: float = 0.0,
                  ground: str = "general") -> dict:
    """Octave-band receiver level from one point source by ISO 9613-2 (downwind, L_fT).

    Lw: sound power per octave band {63: dB, ..., 8000: dB} (missing bands ignored), or
      {"A": LwA} for an A-weighted single-number estimate at 500 Hz (ISO 9613-2 7.3.2 / 7.4 note).
    source, receiver: [x, y, z] in ``unit`` with z = height above flat ground.
    Gs/Gm/Gr: ground factors; alpha: {band: dB/km} (default ISO 9613-1 at T, RH).
    barriers: [{"polygon": [[x,y],...], "height": h} | {"line": [[x,y],[x,y]], "height": h}]; the
      most effective barrier (largest D_z) is used per band, as ISO 9613-2 7.4 for one screen.
    ground: "general" (Table 3) or "simplified" (Eq. 10, A-weighted).
    Returns {"bands": {f: {"Adiv","Aatm","Agr","Abar","L"}}, "LA": dBA total, "d": Q}."""
    u = length_unit(unit)
    s, r = list(map(float, source)), list(map(float, receiver))
    d = Q_(math.dist(s, r), u)
    dp = Q_(math.dist(s[:2], r[:2]), u)
    hs, hr = Q_(s[2], u), Q_(r[2], u)
    single = "A" in Lw
    bands = [500] if single else [int(f) for f in Lw]
    if alpha is None:
        alpha = alpha_octaves(T, RH)
    if ground == "general":
        gr = a_gr_general(dp if mag(dp, "m") > 0 else Q_(1e-6, "m"), hs, hr, Gs, Gm, Gr)
        agr = {f: gr[f]["Agr"] for f in bands}
    else:
        v = a_gr_simplified(d, hs=hs, hr=hr)
        agr = {f: v for f in bands}
    geos = [g for g in (barrier_geometry(s, r, b, u) for b in (barriers or [])) if g]
    out = {}
    for f in bands:
        lw = Lw["A"] if single else Lw[f]
        Ad, Aa = a_div(d), a_atm(d, alpha[f])
        dz = 0.0
        for gm in geos:
            dz = max(dz, barrier_dz(f, gm["z"], gm["dss"], gm["dsr"], gm["d"], gm["e"]))
        # ISO 9613-2 Eq. 12 (top-edge diffraction): A_bar = D_z - A_gr >= 0
        Abar = max(0.0, dz - agr[f]) if dz > 0 else 0.0
        A = Ad + Aa + agr[f] + Abar
        out[f] = {"Adiv": Ad, "Aatm": Aa, "Agr": agr[f], "Dz": dz, "Abar": Abar, "L": lw + Dc - A}
    LA = out[500]["L"] if single else a_weighted_total({f: v["L"] for f, v in out.items()})
    return {"bands": out, "LA": LA, "d": d}


def simple_level(Lw: float, source: list, receiver: list, unit: str, blockers: list | None = None,
                 insertion_loss: float = 10.0, distance: str = "3d") -> dict:
    """Screening-level estimate L = L_W - 20 lg(d/1 m) - 11 - IL (spherical spreading, no
    ground / air absorption), with IL applied when any blocker cuts the 3D line of sight.

    source, receiver: [x, y, z] in ``unit``; blockers: [{"id", "polygon", "height"}] prisms
    (buildings, berms); distance: "3d" (slant) or "2d" (plan).
    Returns {"L": dB, "d": Q, "blocked": bool, "blockers": [...]}."""
    from .site import line_of_sight
    u = length_unit(unit)
    s, r = list(map(float, source)), list(map(float, receiver))
    dd = math.dist(s, r) if distance == "3d" else math.dist(s[:2], r[:2])
    dm = Q_(dd, u).to("m").magnitude
    los = line_of_sight(s, r, blockers or [], u)
    il = insertion_loss if los["blocked"] else 0.0
    return {"L": Lw - 20 * math.log10(dm) - 11 - il, "d": Q_(dd, u), "blocked": los["blocked"],
            "blockers": los["blockers"]}


def receiver_levels(sources: list, receivers: list, unit: str, blockers: list | None = None,
                    insertion_loss: float = 10.0, method: str = "simple", min_source_height=None,
                    exclude_self: bool = True, **iso_kwargs) -> dict:
    """Energetic sum of all point sources at each receiver.

    sources: [{"id", "Lw": dB (simple) or {band: dB} (iso), "at": [x, y, z]}] - or
      {"id", "Lw", "polygon": footprint, "height": h}: the source is the footprint centroid at
      height max(h, min_source_height) (site-brief convention).
    receivers: [{"id", "at": [x, y, z]}]. blockers: prisms {"id","polygon","height"}; with
      exclude_self a source's own footprint (same id) does not screen it.
    method: "simple" (simple_level, IL on blocked line of sight) or "iso" (iso9613_level with
      blockers as barriers; extra keyword arguments go to iso9613_level).
    Returns {"receivers": {id: {"L": total, "contributions": {source_id: L}}}}."""
    from shapely.geometry import Polygon
    u = length_unit(unit)
    hmin = L(min_source_height, u, "min_source_height") if min_source_height is not None else None
    srcs = []
    for sdef in sources:
        if "at" in sdef:
            p = list(map(float, sdef["at"]))
            if hmin is not None and len(p) == 3:
                p[2] = max(p[2], hmin)
        else:
            c = Polygon(sdef["polygon"]).centroid
            h = float(sdef.get("height", 0.0))
            p = [c.x, c.y, max(h, hmin) if hmin is not None else h]
        srcs.append((sdef.get("id"), sdef["Lw"], p))
    out = {}
    for rdef in receivers:
        contrib = {}
        for sid, lw, p in srcs:
            bl = [b for b in (blockers or []) if not (exclude_self and b.get("id") == sid)]
            if method == "simple":
                contrib[sid] = simple_level(lw, p, rdef["at"], u, bl, insertion_loss)["L"]
            else:
                contrib[sid] = iso9613_level(lw, p, rdef["at"], u, barriers=bl, **iso_kwargs)["LA"]
        out[rdef.get("id")] = {"L": sum_levels(contrib.values()), "contributions": contrib}
    return {"receivers": out}
