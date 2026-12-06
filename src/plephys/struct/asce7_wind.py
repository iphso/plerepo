"""ASCE 7 wind: velocity pressure (Kz, Kzt, Ke, Kd), MWFRS directional/envelope and C&C
pressures, roof zone helpers, parapets and roof-diaphragm line loads.

Edition differences handled (``edition="7-16"`` or ``"7-22"``):

* Kz power law (Table 26.10-1 note / 26.11-1):
    7-16  Kz = 2.01 (z/zg)^(2/alpha); alpha/zg = B 7.0/1200 ft, C 9.5/900 ft, D 11.5/700 ft
    7-22  Kz = 2.41 (z/zg)^(2/alpha); alpha/zg = B 7.5/3280 ft, C 9.8/2460 ft, D 11.5/1935 ft
  z is not taken less than 15 ft (both).  The two editions agree to ~1 % below 100 ft.
  Verified (7-22): constants match the 7-22 values reproduced by Rough Logic's 7-22 Kz tool,
  and the formula reproduces the ASCE 7-22 Table 26.10-1 revisions shown (old -> new) in ICC
  "Demystifying Loads: 2024 IBC and ASCE/SEI 7-22", Part 2 slides (Kz table, e.g. B 100 ft
  0.99 -> 0.95, B 500 ft 1.56 -> 1.46, C 500 ft 1.77 -> 1.74, D unchanged) to 0.01, and the
  SEAOG 2025 "ASCE 7-22 wind changes" summary (small B/C reduction, D unchanged, tall-structure
  Kz up to +20 %).  7-22 Table 26.10-1 keeps the footnote "use 0.70 in Chapter 28, Exposure B,
  when z < 30 ft" (pass z_min = 30 ft for that case).
* Directionality factor Kd:
    7-16  inside the velocity pressure: qz = 0.00256 Kz Kzt Kd Ke V^2   (Eq 26.10-1)
    7-22  outside it: qz = 0.00256 Kz Kzt Ke V^2 (Eq 26.10-1), and Kd multiplies the pressure
          equations, e.g. p = q Kd G Cp - qi Kd (GCpi) (Eq 27.3-1), p = qh Kd [(GCp)-(GCpi)].
  Using the 7-16 qz with a 7-22 pressure equation double-counts Kd; every function here takes
  ``edition`` so the factor is applied exactly once.
* Ke = exp(-0.0000362 zg) (zg ground elevation, ft) - Table 26.9-1 note, both editions.
* Kzt = (1 + K1 K2 K3)^2 (Eq 26.8-1) with Fig 26.8-1 parameters.  Verified against the
  ASCE 7-10/7-16 Fig 26.8-1 tabulated K1/K2/K3 (exposure C).  7-22 changed 26.8.1
  applicability (conditions 1 and 2, "isolated and unobstructed" and "protrudes above upwind
  terrain by 2x", removed: Kzt now applies even with upwind features of similar height) per
  the SEAOG 2025 and ICC 2024 7-22 change summaries; neither reports a change to the Eq 26.8-1
  form or the Fig 26.8-1 parameters, but those values are UNVERIFIED vs ASCE 7-22 text.
  Caution: FEMA "Highlights of Significant Changes to the Wind Load Provisions of ASCE 7-22"
  (Aug 2022) lists "Adjustments to the topographic multiplier, Kzt (Section 26.8)" without
  detail, and the ICC slide says only "updated"; a Dec 2026 search found no public source
  quoting the 7-22 Fig 26.8-1 table, so parameter changes cannot be ruled out - for 7-22 work
  check K1/(H/Lh), gamma and mu against the standard.

Pressure coefficient tables that change with edition (GCp roof zones, GCpf) are passed in by
the caller. Units: V mph (or any speed), heights ft, pressures psf.
"""

from __future__ import annotations

import math

import numpy as np

from ..units import Q_, mag, q

EDITIONS = ("7-16", "7-22")


def _ft(v) -> float:
    """Plan coordinate/length: a length quantity, or a plain number taken as feet."""
    return mag(v, "ft") if hasattr(v, "to") else float(v)


def _ed(edition: str) -> str:
    e = str(edition).replace("ASCE", "").replace(" ", "").lstrip("-")
    if e not in EDITIONS:
        raise ValueError(f"edition must be one of {EDITIONS}, got {edition!r}")
    return e


# (alpha, zg ft, coefficient) - ASCE 7-16 Table 26.11-1 and ASCE 7-22 Table 26.11-1
_TERRAIN = {
    "7-16": {"B": (7.0, 1200.0), "C": (9.5, 900.0), "D": (11.5, 700.0)},
    "7-22": {"B": (7.5, 3280.0), "C": (9.8, 2460.0), "D": (11.5, 1935.0)},
}
_KZ_COEF = {"7-16": 2.01, "7-22": 2.41}


def terrain_constants(exposure: str, edition="7-16") -> dict:
    """alpha and zg (Table 26.11-1) for the edition."""
    ed = _ed(edition)
    try:
        a, zg = _TERRAIN[ed][exposure.upper()]
    except KeyError as e:
        raise ValueError(f"exposure must be B, C or D, got {exposure!r}") from e
    return {"alpha": a, "zg": Q_(zg, "ft"), "coef": _KZ_COEF[ed]}


def kz(z, exposure: str, edition="7-16", z_min=None) -> float:
    """Velocity pressure exposure coefficient Kz (Table 26.10-1 note 1 formula).

    Kz = c (max(z, 15 ft)/zg)^(2/alpha), c = 2.01 (7-16) or 2.41 (7-22). z above zg raises.
    ``z_min`` overrides the 15 ft floor (a project criteria may state its own).
    """
    t = terrain_constants(exposure, edition)
    zf = mag(z, "ft")
    zg = mag(t["zg"], "ft")
    if zf > zg:
        raise ValueError(f"z = {zf} ft exceeds the gradient height zg = {zg} ft")
    zf = max(zf, 15.0 if z_min is None else mag(z_min, "ft"))
    return t["coef"] * (zf / zg) ** (2.0 / t["alpha"])


def ke(ground_elevation) -> float:
    """Ground elevation factor Ke = exp(-0.0000362 zg), zg in ft (ASCE 7-16/7-22 Table 26.9-1
    note 2).  Taking Ke = 1.0 is always permitted by the standard; project criteria may forbid it."""
    zg = mag(ground_elevation, "ft")
    if zg < -500 or zg > 20000:
        raise ValueError("ground elevation outside -500..20000 ft")
    return math.exp(-0.0000362 * zg)


# ASCE 7-16 / 7-22 Figure 26.8-1 topographic parameters.
_K1_COEF = {  # K1 / (H/Lh) by exposure B, C, D
    "ridge": {"B": 1.30, "C": 1.45, "D": 1.55},
    "escarpment": {"B": 0.75, "C": 0.85, "D": 0.95},
    "hill": {"B": 0.95, "C": 1.05, "D": 1.15},
}
_GAMMA = {"ridge": 3.0, "escarpment": 2.5, "hill": 4.0}
_MU = {"ridge": (1.5, 1.5), "escarpment": (2.5, 4.0), "hill": (1.5, 1.5)}  # (upwind, downwind)


def kzt(shape: str, H, Lh, x, z, exposure: str, upwind: bool | None = None) -> dict:
    """Topographic factor Kzt = (1 + K1 K2 K3)^2 (ASCE 7-16/7-22 Eq 26.8-1, Fig 26.8-1).

    shape: 'ridge' (2-D ridge), 'escarpment' (2-D escarpment), 'hill' (3-D axisymmetric hill).
    H hill height, Lh distance upwind of crest to where the ground is H/2 below the crest,
    x distance (upwind or downwind) from the crest to the site, z height above local ground.
    upwind: True if the site is upwind of the crest (x measured upwind); defaults to x<0 meaning
    upwind (signed x).  If H/Lh > 0.5 use H/Lh = 0.5 for K1 and Lh = 2H for K2, K3 (Fig note 2).
    K1 = coef (H/Lh); K2 = 1 - |x|/(mu Lh) >= 0; K3 = exp(-gamma z / Lh).
    This is the Fig 26.8-1 procedure of ASCE 7-05/7-10/7-16 (checked against the 7-10
    Fig 26.8-1 table).  ASCE 7-22: the published change summaries (SEAOG 2025, ICC 2024) report
    only the 26.8.1 applicability change (isolation / 2x-protrusion conditions removed); the
    Fig 26.8-1 parameters are UNVERIFIED vs ASCE 7-22 text (FEMA's 7-22 wind fact sheet
    lists unspecified "adjustments" to Kzt; see module docstring).
    ``applies`` reports the H/Lh >= 0.2 and H >= 15 ft (C/D) / 60 ft (B) conditions (present
    in both editions); the 7-16 isolation/unobstructed conditions are the caller's check and do
    not exist in 7-22.  Nothing is enforced.
    """
    if shape not in _K1_COEF:
        raise ValueError("shape must be 'ridge', 'escarpment' or 'hill'")
    Hf, L = mag(H, "ft"), mag(Lh, "ft")
    xs = mag(x, "ft")
    zf = mag(z, "ft")
    if Hf <= 0 or L <= 0 or zf < 0:
        raise ValueError("need H > 0, Lh > 0, z >= 0")
    ratio = Hf / L
    if ratio > 0.5:
        ratio, L = 0.5, 2 * Hf
    exp_ = exposure.upper()
    K1 = _K1_COEF[shape][exp_] * ratio
    if upwind is None:
        upwind = xs < 0
    mu = _MU[shape][0] if upwind else _MU[shape][1]
    K2 = max(0.0, 1.0 - abs(xs) / (mu * L))
    K3 = math.exp(-_GAMMA[shape] * zf / L)
    applies = (Hf / mag(Lh, "ft") >= 0.2) and (Hf >= (60.0 if exp_ == "B" else 15.0))
    return {"Kzt": (1 + K1 * K2 * K3) ** 2, "K1": K1, "K2": K2, "K3": K3, "mu": mu,
            "gamma": _GAMMA[shape], "Lh_used": Q_(L, "ft"), "applies": applies}


def velocity_pressure(V, Kz, Kzt=1.0, Kd=0.85, Ke=1.0, edition="7-16") -> dict:
    """Velocity pressure (psf).

    7-16 Eq 26.10-1: qz = 0.00256 Kz Kzt Kd Ke V^2 (V mph)
    7-22 Eq 26.10-1: qz = 0.00256 Kz Kzt Ke V^2      (Kd NOT included; apply it in the
                     pressure equation - pass the same Kd there)
    Returns qz and whether Kd was included.
    """
    ed = _ed(edition)
    v = mag(V, "mph")
    kd = float(Kd) if ed == "7-16" else 1.0
    qz = 0.00256 * float(Kz) * float(Kzt) * kd * float(Ke) * v * v
    return {"qz": Q_(qz, "psf"), "Kd_included": ed == "7-16", "edition": ed}


def gust_factor_rigid() -> float:
    """G = 0.85 for rigid buildings (n1 >= 1 Hz), ASCE 7-16/7-22 26.11.1."""
    return 0.85


def wall_cp(L_over_B: float) -> dict:
    """MWFRS wall external pressure coefficients, ASCE 7-16/7-22 Fig 27.3-1:
    windward +0.8, side -0.7, leeward -0.5 (L/B <= 1), -0.3 (L/B = 2), -0.2 (L/B >= 4), linear
    interpolation between. L = dimension parallel to wind, B = normal to wind."""
    r = float(L_over_B)
    if r <= 0:
        raise ValueError("L/B must be > 0")
    lee = float(np.interp(r, [1.0, 2.0, 4.0], [-0.5, -0.3, -0.2]))
    return {"windward": 0.8, "leeward": lee, "side": -0.7}


def directional_pressure(qz, G, Cp, qi, GCpi, Kd=0.85, edition="7-16") -> "Q_":
    """MWFRS directional procedure, enclosed/partially enclosed buildings.

    7-16 Eq 27.3-1: p = q G Cp - qi (GCpi)          (Kd already in q)
    7-22 Eq 27.3-1: p = q Kd G Cp - qi Kd (GCpi)
    Positive toward the surface. Pass GCpi with the sign being checked (+0.18 / -0.18).
    """
    ed = _ed(edition)
    kd = 1.0 if ed == "7-16" else float(Kd)
    return (kd * (q(qz) * float(G) * float(Cp) - q(qi) * float(GCpi))).to("psf")


def envelope_pressure(qh, GCpf, GCpi, Kd=0.85, edition="7-16") -> "Q_":
    """MWFRS envelope procedure (low-rise), 7-16 Eq 28.3-1 p = qh[(GCpf) - (GCpi)];
    7-22 Eq 28.3-1 p = qh Kd [(GCpf) - (GCpi)]. GCpf from Fig 28.3-1 for the load case/zone."""
    ed = _ed(edition)
    kd = 1.0 if ed == "7-16" else float(Kd)
    return (kd * q(qh) * (float(GCpf) - float(GCpi))).to("psf")


def cc_pressure(qh, GCp, GCpi, Kd=0.85, edition="7-16", qi=None, minimum=Q_(16, "psf")) -> dict:
    """Components and cladding net pressure, h <= 60 ft (7-16 Eq 30.3-1 p = qh[(GCp)-(GCpi)];
    7-22 Eq 30.3-1 p = qh Kd [(GCp)-(GCpi)]).  For the most severe uplift pass GCp < 0 and
    GCpi = +0.18 (internal pressure adds to uplift).  Also returns the 16 psf minimum check
    (30.2.2, both editions) applied to the magnitude."""
    ed = _ed(edition)
    kd = 1.0 if ed == "7-16" else float(Kd)
    qi_ = q(qi) if qi is not None else q(qh)
    p = kd * (q(qh) * float(GCp) - qi_ * float(GCpi))
    pm = mag(p, "psf")
    mn = mag(minimum, "psf")
    design = pm if abs(pm) >= mn else math.copysign(mn, pm if pm != 0 else 1.0)
    return {"p": p.to("psf"), "p_design": Q_(design, "psf"), "minimum_governs": abs(pm) < mn,
            "net_coefficient": float(GCp) - float(GCpi)}


def cc_zone_dimension_a(least_horizontal_dimension, h, *, frac_least=0.1, frac_h=0.4,
                        floor_frac=0.04, floor_abs=Q_(3, "ft")) -> "Q_":
    """C&C edge-zone dimension a (ASCE 7-16 Figs 30.3-1, 30.3-2A..; same in 7-10/7-22 for
    walls and many roof figures): a = min(0.1 x least dimension, 0.4 h) but not less than
    0.04 x least dimension nor 3 ft.  (7-16/7-22 low-slope ROOF zones of Fig 30.3-2A are set
    by h instead: 0.6h / 0.2h - use ``roof_cc_zone`` with those band widths.)"""
    L, hh = mag(least_horizontal_dimension, "ft"), mag(h, "ft")
    a = min(frac_least * L, frac_h * hh)
    a = max(a, floor_frac * L, mag(floor_abs, "ft"))
    return Q_(a, "ft")


def roof_cc_zone(x, y, Lx, Ly, corner, edge, inner=None, names=("3", "2", "1", "1'")) -> str:
    """Zone of a point on a rectangular roof [0,Lx] x [0,Ly] for nested-band zone schemes.

    corner: side of the corner square (zone ``names[0]``) - a point within ``corner`` of TWO
      edges.  For the 7-16 Fig 30.3-2A L-shaped corner (0.6h legs, 0.2h width) pass
      corner=(0.6h, 0.2h): a point is in zone 3 if within 0.6h of both edges and within 0.2h of
      at least one.
    edge: width of the perimeter band (zone ``names[1]``).
    inner: outer limit of the next band (zone ``names[2]``); beyond it ``names[3]``.  None means
      the interior is ``names[2]``.
    Coordinates/lengths: quantities or plain numbers in ft; returns the zone name.
    """
    xs, ys, lx, ly = _ft(x), _ft(y), _ft(Lx), _ft(Ly)
    if not (0 <= xs <= lx and 0 <= ys <= ly):
        raise ValueError("point outside the roof")
    dx, dy = min(xs, lx - xs), min(ys, ly - ys)
    if isinstance(corner, (tuple, list)):
        leg, width = _ft(corner[0]), _ft(corner[1])
        in_corner = dx <= leg and dy <= leg and min(dx, dy) <= width
    else:
        c = _ft(corner)
        in_corner = dx <= c and dy <= c
    if in_corner:
        return names[0]
    d = min(dx, dy)
    if d <= _ft(edge):
        return names[1]
    if inner is None or d <= _ft(inner):
        return names[2]
    return names[3]


def parapet_mwfrs(qp, windward=True, Kd=0.85, edition="7-16") -> "Q_":
    """MWFRS parapet pressure pp = qp (GCpn), GCpn = +1.5 windward, -1.0 leeward
    (7-16 Eq 27.3-3 / 28.3-2; 7-22 multiplies by Kd: pp = qp Kd (GCpn)). qp at top of parapet.
    Returned as the combined front+back net pressure on the parapet projected area."""
    ed = _ed(edition)
    kd = 1.0 if ed == "7-16" else float(Kd)
    return (kd * q(qp) * (1.5 if windward else -1.0)).to("psf")


def roof_reaction_from_wall(patches, h_roof) -> dict:
    """Roof-level line load from wall pressures, each wall strip spanning vertically as a simple
    beam from the base (z = 0) to the roof diaphragm (z = h), cantilevering above it.

    patches: iterable of (p, z0, z1): pressure (force/area, + toward the building) over the
      elevation band z0..z1.  Each band delivers R_roof = p (z1 - z0) zc / h to the roof and
      p (z1 - z0)(1 - zc/h) to the base (statics; a band above the roof gives R_roof > its own
      force and a negative base reaction - the parapet lever action).
    Returns line loads per unit length of wall.
    """
    h = mag(h_roof, "ft")
    if h <= 0:
        raise ValueError("roof height must be > 0")
    roof = base = total = 0.0
    for p, z0, z1 in patches:
        pp, a, b = mag(p, "psf"), mag(z0, "ft"), mag(z1, "ft")
        if b < a:
            raise ValueError("need z1 >= z0")
        F = pp * (b - a)
        zc = 0.5 * (a + b)
        roof += F * zc / h
        base += F * (1 - zc / h)
        total += F
    return {"roof": Q_(roof, "plf"), "base": Q_(base, "plf"), "total": Q_(total, "plf")}


def minimum_mwfrs_check(p_wall, p_roof=Q_(0, "psf")) -> dict:
    """ASCE 7-16 27.1.5 / 28.3.4 (7-22 same): MWFRS not less than 16 psf on the wall projected
    area and 8 psf on the roof projected area (a separate load case)."""
    return {"wall_ok": abs(mag(p_wall, "psf")) >= 16.0, "roof_ok": abs(mag(p_roof, "psf")) >= 8.0,
            "wall_min": Q_(16, "psf"), "roof_min": Q_(8, "psf")}


def torsional_case(F_total, B, factor=0.75, e_frac=0.15) -> dict:
    """MWFRS Case 2 (ASCE 7-16/7-22 Fig 27.3-8): 75 % of the Case 1 pressures with an
    eccentricity of 0.15 B (B = plan dimension normal to the wind): F2 = 0.75 F,
    MT = 0.75 F x 0.15 B."""
    F2 = float(factor) * q(F_total)
    return {"F": F2.to("kip"), "MT": (F2 * float(e_frac) * q(B)).to("kip*ft"),
            "e": (float(e_frac) * q(B)).to("ft")}
