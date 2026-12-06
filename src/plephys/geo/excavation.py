"""Excavation geometry and OSHA 29 CFR 1926 Subpart P (Excavations) checks.

Embedded regulatory data (federal regulation, stable since 1989):
- 1926.652(a)(1): protective system required for excavations 5 ft or deeper (unless entirely in
  stable rock); < 5 ft only if a competent person finds no indication of cave-in.
- 1926.652(b) / Appendix B Table B-1: maximum allowable slopes for excavations LESS THAN 20 FT
  deep: stable rock vertical (90 deg); Type A 3/4H:1V (53 deg); Type B 1H:1V (45 deg);
  Type C 1.5H:1V (34 deg). Type A short-term (open <= 24 h, depth <= 12 ft): 1/2H:1V (63 deg).
- Appendix B: excavations 20 ft or deeper (sloped) must be designed by a registered PE
  (1926.652(b)(4)); Type A "vertically sided lower portion" max 3.5 ft for trenches <= 8 ft deep
  (and <= 12 ft with 3/4:1 above) -- Fig. B-1.1; benching NOT permitted in Type C or in
  non-cohesive soils (Fig. B-1.1/B-1.2 notes); bench rules: max bench height 4 ft for the first
  bench in Type A/B cohesive soil (Fig. B-1.1/B-1.2).
- 1926.651(c)(2): ladder / means of egress in trenches 4 ft or deeper, max 25 ft lateral travel.
- 1926.651(j)(2): spoil / equipment kept at least 2 ft from the edge.
- 1926.651(g)(1): atmospheric testing where hazardous atmosphere could exist, deeper than 4 ft.

Units: depths, widths and lengths must carry units (bare numbers raise UnitsError; a bare 0 is
accepted). Slopes slope_h_per_v (H:V) are plain floats.
"""

from __future__ import annotations

import math

from ..units import Q_, q, strict
from ._common import ft

OSHA_SLOPES_H_PER_V = {"stable_rock": 0.0, "A": 0.75, "B": 1.0, "C": 1.5}
OSHA_SLOPE_DEG = {"stable_rock": 90.0, "A": 53.0, "B": 45.0, "C": 34.0}


@strict(depth="ft")
def osha_max_slope(soil_type, depth, short_term=False) -> dict:
    """Maximum allowable slope (H:V) for a sloped excavation per 1926 Subpart P App. B Table B-1.
    Raises for depth >= 20 ft (PE design required). short_term applies only to Type A, depth
    <= 12 ft, open <= 24 h (1/2H:1V)."""
    t = str(soil_type).upper() if soil_type != "stable_rock" else "stable_rock"
    if t not in OSHA_SLOPES_H_PER_V:
        raise ValueError("soil_type: stable_rock | A | B | C")
    d = ft(depth)
    if d >= 20:
        raise ValueError("depth >= 20 ft: App. B tables do not apply; PE-designed protective system "
                         "required (1926.652(b)(4))")
    m = OSHA_SLOPES_H_PER_V[t]
    note = "App. B Table B-1"
    if short_term:
        if t != "A" or d > 12:
            raise ValueError("short-term 1/2:1 applies only to Type A, depth <= 12 ft, open <= 24 h")
        m, note = 0.5, "App. B Table B-1 note 3 (short-term Type A)"
    return {"H_per_V": m, "angle_deg": 90.0 if m == 0 else math.degrees(math.atan(1 / m)),
            "protective_system_required": d >= 5, "ladder_required": d >= 4,
            "benching_allowed": t in ("A", "B"), "note": note}


@strict(depth="ft")
def osha_requirements(depth) -> dict:
    d = ft(depth)
    return {"protective_system_required": d >= 5,
            "egress_within_25ft_required": d >= 4,
            "atmosphere_testing_if_hazard_possible": d > 4,
            "pe_design_required": d >= 20,
            "spoil_setback": Q_(2, "ft")}


@strict(depth="ft", bottom_width="ft", vertical_lower="ft")
def trench_section(depth, bottom_width, slope_h_per_v, vertical_lower=0.0) -> dict:
    """Cross-section of a trench with both sides sloped at m H:1V above an optional vertical lower
    portion (e.g. OSHA Type A 3.5-ft vertical lower part). Area A = b h_v + (b + m h_s) h_s with
    h_s = H - h_v. Returns area per ft, top width."""
    H, b, m, hv = ft(depth), ft(bottom_width), float(slope_h_per_v), ft(vertical_lower)
    if hv > H:
        raise ValueError("vertical portion exceeds depth")
    hs = H - hv
    A = b * hv + (b + m * hs) * hs
    return {"area": Q_(A, "ft**2"), "top_width": Q_(b + 2 * m * hs, "ft")}


@strict(depth="ft", bottom_width="ft", length="ft", vertical_lower="ft")
def trench_volume(depth, bottom_width, length, slope_h_per_v, vertical_lower=0.0,
                  end_slopes=False) -> "Q_":
    """Trench volume. end_slopes=False: section area x length (vertical ends / continuous run).
    end_slopes=True: the ends are sloped as well (length = BOTTOM length) -> pit_volume."""
    if end_slopes:
        return pit_volume(bottom_width, length, depth, slope_h_per_v, vertical_lower)["V"]
    sec = trench_section(depth, bottom_width, slope_h_per_v, vertical_lower)
    return (sec["area"] * q(length)).to("yd**3")


@strict(B_base="ft", L_base="ft", depth="ft", vertical_bottom="ft")
def pit_volume(B_base, L_base, depth, slope_h_per_v, vertical_bottom=0.0) -> dict:
    """Volume of a rectangular pit with a B x L base, all four sides sloped at m H:1V above an
    optional vertical bottom portion, by the prismoidal formula
    V = h/6 (A_bot + 4 A_mid + A_top) (exact for uniformly sloped rectangular pits), plus the
    vertical part B L h_v. Returns V, top plan dimensions."""
    b, l, H, m, hv = ft(B_base), ft(L_base), ft(depth), float(slope_h_per_v), ft(vertical_bottom)
    hs = H - hv
    if hs < 0:
        raise ValueError("vertical portion exceeds depth")
    A0 = b * l
    Am = (b + m * hs) * (l + m * hs)
    A1 = (b + 2 * m * hs) * (l + 2 * m * hs)
    V = A0 * hv + hs / 6 * (A0 + 4 * Am + A1)
    return {"V": Q_(V, "ft**3").to("yd**3"), "top_B": Q_(b + 2 * m * hs, "ft"),
            "top_L": Q_(l + 2 * m * hs, "ft"), "closed_form": Q_(A0 * hv + A0 * hs + m * hs**2 * (b + l)
                                                                  + 4 / 3 * m * m * hs**3, "ft**3").to("yd**3")}


@strict(B="ft", L="ft", depth="ft", working_room="ft", vertical_max_depth="ft")
def footing_excavation(B, L, depth, working_room="1 ft", slope_h_per_v=1.5,
                       vertical_max_depth=0.0) -> dict:
    """Open-cut excavation for a footing: base (B + 2 wr) x (L + 2 wr); vertical sides when
    depth <= vertical_max_depth, otherwise every side sloped at m H:1V over the full depth
    (prismoidal volume). Returns volume and top plan dimensions."""
    wr = ft(working_room)
    b, l, H = ft(B) + 2 * wr, ft(L) + 2 * wr, ft(depth)
    if H <= ft(vertical_max_depth):
        return {"V": Q_(b * l * H, "ft**3").to("yd**3"), "sloped": False,
                "top_B": Q_(b, "ft"), "top_L": Q_(l, "ft")}
    r = pit_volume(Q_(b, "ft"), Q_(l, "ft"), Q_(H, "ft"), slope_h_per_v)
    r["sloped"] = True
    return r


@strict(depth="ft", bottom_width="ft", benches="ft")
def benched_section(depth, bottom_width, benches) -> dict:
    """Cross-section area of a symmetrical benched trench. benches: list of (rise, tread) from the
    bottom up (each side), both lengths with units. Width grows by 2*tread after each rise.
    Returns area and top width.
    Check bench rises against App. B (first bench max 4 ft in Type A/B cohesive soils)."""
    w = ft(bottom_width)
    A = 0.0
    used = 0.0
    for rise, tread in benches:
        r = ft(rise)
        A += w * r
        used += r
        w += 2 * ft(tread)
    if used > ft(depth) + 1e-9:
        raise ValueError("bench rises exceed depth")
    A += w * (ft(depth) - used)
    return {"area": Q_(A, "ft**2"), "top_width": Q_(w, "ft")}
