"""Lighting calculations: IES LM-63 photometric files, point-by-point illuminance, light loss
factors, lumen (zonal-cavity) method.

IES LM-63 (1986, 1991, 1995, 2002, 2019) file structure handled by ``parse_ies``:
  header line ("IESNA:LM-63-1995", "IESNA:LM-63-2002", "IES:LM-63-2019", "IESNA91", or none
  for LM-63-1986); keyword lines "[KEY] value" (or free text in 1986 files);
  TILT=NONE | TILT=INCLUDE (then: lamp-to-luminaire geometry, number of tilt angles, the angles,
  the multiplying factors) | TILT=<filename> (external tilt file; loaded when found next to the
  .ies file or given via ``tilt_text``);
  then whitespace/comma separated numbers: #lamps, lumens/lamp (-1 = absolute photometry),
  candela multiplier, #vertical angles, #horizontal angles, photometric type (1 = C, 2 = B,
  3 = A), units type (1 = feet, 2 = metres), width, length, height, ballast factor,
  ballast-lamp photometric factor (1995) / future use (2002) / file generation type (2019),
  input watts, the vertical angles, the horizontal angles, and the candela values (for each
  horizontal angle all vertical angles).
Candela returned by the parser are multiplied by the candela multiplier, the ballast factor and
(LM-63-1995 only) the ballast-lamp photometric factor.

Angle conventions (luminaire local frame: x = H 0 deg, y = H 90 deg, z = up):
- Type C: V from nadir (-z) 0..180 deg, H azimuth from +x towards +y. Symmetry by the range of
  horizontal angles: {0} rotational; 0-90 quadrant; 0-180 bilateral about the 0-180 plane;
  90-270 bilateral about the 90-270 plane; 0-360 none.
- Type A and B (aim axis = local -z, lateral axis = +x, "up" = +y, i.e. an un-tilted
  floodlight aimed at nadir):
    Type B: polar axis is the lateral (horizontal trunnion) axis; V = rotation of the measuring
    plane about it, V = atan2(d.up, d.aim); H = lateral angle out of the vertical aim plane,
    H = asin(d.lateral).
    Type A: polar axis is the "up" axis; H = atan2(d.lateral, d.aim), V = asin(d.up).
  If only 0..90 (non-negative) angles are given, symmetry about 0 is assumed (|H|, |V|).
  Basis: IESNA LM-63-95 <photometric type> text (as quoted on the Radiance discourse, "IES file
  fun"): Type B "polar axis of the luminaire coincides with the minor axis (width)" i.e. is
  horizontal; Type A "polar axis coincides with the major axis" (vertical for the aimed frame
  used here); Lighting Analysts (AGi32) "Type B is a Type A coordinate system turned on its side
  (polar axis horizontal)", vertical angles -90 (nadir) .. +90 (zenith) along the equator, aim
  at (0, 0) - i.e. the CIE B-beta system (B-planes rotate about the horizontal axis). This module
  therefore takes V as the plane (longitude) angle and H as the latitude for Type B, and the
  reverse for Type A. Radiance ies2rad (source.cal srcB_vert/srcB_horiz) uses atan2 for both
  angles (an approximation) and the Rust 'eulumdat' crate swaps the roles; the sign of H (which
  side is +) is NOT fixed by LM-63 - UNVERIFIED, check the file's documentation when the
  lateral asymmetry matters.

Point illuminance (inverse-square cosine law, IES Lighting Handbook 10th ed. ch. 9):
    E = I(theta, psi) cos(incidence) / d^2
(horizontal: E = I cos^3(theta)/h^2). Lumen method: E = N n Phi CU LLF / A; cavity ratio
CR = 5 h (L + W)/(L W); effective cavity reflectance
rho_eff = rho A0 / (As - rho As + rho A0) (IES Handbook zonal-cavity method).

Units: distances, luminous flux (lm), intensity (cd) and illuminance (lx or footcandle =
lm/ft**2; pint has no 'footcandle', use 'lm/ft**2') with units; reflectances, factors and angles in degrees are plain numbers.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from ..units import Q_, mag, require, strict

@dataclass
class Photometry:
    """Parsed IES LM-63 photometric data. candela[h_index][v_index] (already multiplied by the
    candela multiplier and ballast factors)."""
    version: str
    keywords: dict
    tilt: str
    tilt_geometry: int | None
    tilt_angles: list
    tilt_factors: list
    n_lamps: int
    lumens_per_lamp: float
    multiplier: float
    photometric_type: int
    units_type: int
    width: float
    length: float
    height: float
    ballast_factor: float
    ballast_lamp_factor: float
    input_watts: float
    v_angles: list
    h_angles: list
    candela: list
    raw_candela: list = field(default_factory=list)

    @property
    def type_name(self) -> str:
        return {1: "C", 2: "B", 3: "A"}.get(self.photometric_type, "?")

    @property
    def absolute(self) -> bool:
        return self.lumens_per_lamp < 0

    @property
    def rated_lumens(self) -> float | None:
        return None if self.absolute else self.n_lamps * self.lumens_per_lamp

    def candela_at(self, v_deg: float, h_deg: float = 0.0) -> float:
        """Intensity (cd) at photometric angles (V, H) by bilinear interpolation with symmetry."""
        return _cd_lookup(self, float(v_deg), float(h_deg))


_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_ies(text_or_path: str, tilt_text: str | None = None) -> Photometry:
    """Parse an IES LM-63 file (path or file text). See module docstring for the format
    variants handled (all TILT forms; Type A/B/C; LM-63-1986/1991/1995/2002/2019)."""
    path = None
    if "\n" not in text_or_path and os.path.exists(text_or_path):
        path = text_or_path
        with open(path, encoding="latin-1") as fh:
            text = fh.read()
    else:
        text = text_or_path
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    version = "LM-63-1986"
    first = lines[0].strip()
    if first.upper().startswith(("IESNA", "IES:")):
        version = first
        i = 1
    keywords: dict = {}
    last = None
    while i < len(lines) and not lines[i].strip().upper().startswith("TILT"):
        ln = lines[i].strip()
        m = re.match(r"\[([^\]]+)\]\s*(.*)", ln)
        if m:
            k, v = m.group(1).strip().upper(), m.group(2).strip()
            if k == "MORE" and last:
                keywords[last] += "\n" + v
            else:
                keywords[k] = v if k not in keywords else keywords[k] + "\n" + v
                last = k
        elif ln:
            keywords.setdefault("_TEXT", "")
            keywords["_TEXT"] += ln + "\n"
        i += 1
    if i >= len(lines):
        raise ValueError("no TILT= line: not an IES LM-63 file")
    tilt = lines[i].split("=", 1)[1].strip()
    i += 1
    rest = " ".join(lines[i:]).replace(",", " ")
    nums = [float(x) for x in _NUM.findall(rest)]
    pos = 0
    tilt_geom, tilt_angles, tilt_factors = None, [], []

    def read_tilt(vals, p):
        g = int(vals[p]); n = int(vals[p + 1]); p += 2
        a = vals[p:p + n]; p += n
        f = vals[p:p + n]; p += n
        return g, a, f, p

    if tilt.upper() == "INCLUDE":
        tilt_geom, tilt_angles, tilt_factors, pos = read_tilt(nums, 0)
    elif tilt.upper() != "NONE":
        ttext = tilt_text
        if ttext is None and path is not None:
            cand = os.path.join(os.path.dirname(path), tilt)
            if os.path.exists(cand):
                with open(cand, encoding="latin-1") as fh:
                    ttext = fh.read()
        if ttext is not None:
            tn = [float(x) for x in _NUM.findall(ttext.replace(",", " "))]
            tilt_geom, tilt_angles, tilt_factors, _ = read_tilt(tn, 0)
    h = nums[pos:pos + 13]
    if len(h) < 13:
        raise ValueError("truncated IES header numbers")
    n_lamps, lm, mult = int(h[0]), h[1], h[2]
    nv, nh, ptype, utype = int(h[3]), int(h[4]), int(h[5]), int(h[6])
    width, length, height = h[7], h[8], h[9]
    bf, blf, watts = h[10], h[11], h[12]
    pos += 13
    va = nums[pos:pos + nv]; pos += nv
    ha = nums[pos:pos + nh]; pos += nh
    cd = nums[pos:pos + nv * nh]
    if len(cd) < nv * nh:
        raise ValueError(f"expected {nv * nh} candela values, found {len(cd)}")
    raw = [cd[k * nv:(k + 1) * nv] for k in range(nh)]
    # LM-63-1995 field 12 is the ballast-lamp photometric factor; later versions: future use /
    # file generation type, not a multiplier
    lamp_factor = blf if ("1995" in version or "91" in version) else 1.0
    scale = mult * bf * lamp_factor
    cand = [[c * scale for c in row] for row in raw]
    return Photometry(version, keywords, tilt, tilt_geom, tilt_angles, tilt_factors, n_lamps, lm,
                      mult, ptype, utype, width, length, height, bf, blf, watts, va, ha, cand, raw)


def _interp1(xs, x):
    """Index and weight for linear interpolation in sorted xs (clamped)."""
    if x <= xs[0]:
        return 0, 0, 0.0
    if x >= xs[-1]:
        n = len(xs) - 1
        return n, n, 0.0
    j = int(np.searchsorted(xs, x) - 1)
    t = (x - xs[j]) / (xs[j + 1] - xs[j])
    return j, j + 1, t


def _fold_h(p: Photometry, h: float) -> float:
    ha = p.h_angles
    if p.photometric_type == 1:
        h = h % 360.0
        lo, hi = ha[0], ha[-1]
        if len(ha) == 1:
            return ha[0]
        if lo == 0 and hi == 90:
            if h > 180:
                h = 360 - h
            if h > 90:
                h = 180 - h
        elif lo == 0 and hi == 180:
            if h > 180:
                h = 360 - h
        elif lo == 90 and hi == 270:
            if h < 90:
                h = 180 - h
            elif h > 270:
                h = 540 - h
        return h
    # Type A / B: symmetric about 0 when only non-negative angles are given
    if ha[0] >= 0 and h < 0:
        h = -h
    return h


def _cd_lookup(p: Photometry, v: float, h: float) -> float:
    va, ha = p.v_angles, p.h_angles
    h = _fold_h(p, h)
    if p.photometric_type != 1 and va[0] >= 0 and v < 0:
        v = -v
    if p.photometric_type == 1 and (v < va[0] or v > va[-1]):
        return 0.0
    if p.photometric_type != 1 and (v < va[0] or v > va[-1] or h < ha[0] or h > ha[-1]):
        return 0.0
    i0, i1, tv = _interp1(va, v)
    if len(ha) == 1:
        row = p.candela[0]
        return row[i0] * (1 - tv) + row[i1] * tv
    if p.photometric_type == 1 and ha[0] == 0 and ha[-1] == 360:
        h = h % 360
    j0, j1, th = _interp1(ha, h)
    c00, c01 = p.candela[j0][i0], p.candela[j0][i1]
    c10, c11 = p.candela[j1][i0], p.candela[j1][i1]
    a = c00 * (1 - tv) + c01 * tv
    b = c10 * (1 - tv) + c11 * tv
    return a * (1 - th) + b * th


def tilt_factor(p: Photometry, tilt_deg: float) -> float:
    """Lamp-output multiplying factor at a luminaire tilt (TILT=INCLUDE/file data), linear
    interpolation; 1.0 when the file has TILT=NONE."""
    if not p.tilt_angles:
        return 1.0
    i0, i1, t = _interp1(p.tilt_angles, float(tilt_deg))
    return p.tilt_factors[i0] * (1 - t) + p.tilt_factors[i1] * t


def _rot(orient_deg, tilt_deg, roll_deg=0.0):
    """Local->world rotation: roll about local y, then tilt about local x, then spin about z."""
    a, t, r = (math.radians(x) for x in (orient_deg, tilt_deg, roll_deg))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    Ry = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    return Rz @ Rx @ Ry


def direction_to_angles(p_or_type, d_local) -> tuple[float, float]:
    """Photometric (V, H) in degrees of a unit direction in the luminaire's local frame
    (see module docstring for the Type A/B/C conventions)."""
    t = p_or_type.photometric_type if isinstance(p_or_type, Photometry) else int(p_or_type)
    x, y, z = (float(c) for c in d_local)
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    if t == 1:
        v = math.degrees(math.acos(max(-1.0, min(1.0, -z))))
        h = math.degrees(math.atan2(y, x)) % 360.0
        return v, h
    aim, lat, up = -z, x, y
    if t == 2:
        return math.degrees(math.atan2(up, aim)), math.degrees(math.asin(max(-1, min(1, lat))))
    return math.degrees(math.asin(max(-1, min(1, up)))), math.degrees(math.atan2(lat, aim))


@strict(luminaire_xyz="m", point_xyz="m")
def point_illuminance(p: Photometry, luminaire_xyz, point_xyz, normal=(0, 0, 1),
                      orientation=0.0, tilt=0.0, roll=0.0, llf=1.0, lumens=None,
                      apply_tilt_factor=True) -> dict:
    """Illuminance at a point from one luminaire (inverse-square cosine law):
        E = I(V, H) cos(incidence) / d^2
    luminaire_xyz/point_xyz: [x, y, z] quantities (z up). normal: unit normal of the receiving
    surface ((0,0,1) horizontal upward; (1,0,0) vertical facing +x). orientation: rotation of the
    luminaire's H=0 axis about vertical (deg, from +x towards +y); tilt: rotation about the
    luminaire's local x axis (deg, right-hand rule: a positive tilt swings the nadir/aim axis
    (0,0,-1) towards local +y, aim = (0, sin t, -cos t)); roll: about local y. The world transform
    is Rz(orientation) Rx(tilt) Ry(roll) applied to local vectors. lumens: actual lamp lumens to rescale a relative
    photometry file (candela x lumens / rated lumens). llf: light loss factor.
    Returns {"E" (lux), "E_fc", "I_cd", "V", "H", "d"}."""
    L = np.array([mag(c, "m") for c in luminaire_xyz])
    P = np.array([mag(c, "m") for c in point_xyz])
    d = P - L
    dist = float(np.linalg.norm(d))
    u = d / dist
    R = _rot(orientation, tilt, roll)
    loc = R.T @ u
    v, h = direction_to_angles(p, loc)
    I = p.candela_at(v, h)
    if lumens is not None:
        if p.absolute:
            raise ValueError("absolute photometry: lumens scaling not applicable")
        I *= mag(require(lumens, "lm", "lumens"), "lm") / p.rated_lumens
    if apply_tilt_factor and p.tilt_angles:
        I *= tilt_factor(p, tilt)
    n = np.array([float(c) for c in normal], dtype=float)
    n /= np.linalg.norm(n)
    cosi = float(-u @ n)
    if cosi <= 0:
        E = 0.0
    else:
        E = I * cosi / dist ** 2 * llf
    return {"E": Q_(E, "lx"), "E_fc": Q_(E, "lx").to("lm/ft**2"), "I_cd": I, "V": v, "H": h,
            "d": Q_(dist, "m")}


@strict(mounting_height="m", horizontal_offset="m", I="cd")
def illuminance_from_intensity(I, mounting_height, horizontal_offset=Q_(0, "m"),
                               plane="horizontal") -> "Q_":
    """Closed-form point illuminance for a known intensity toward the point:
    horizontal E = I cos^3(theta)/h^2; vertical (plane facing the luminaire) E = I cos^2 sin / h^2,
    theta = atan(offset/h)."""
    h = mag(mounting_height, "m")
    th = math.atan2(mag(horizontal_offset, "m"), h)
    i = mag(I, "cd")
    if plane == "horizontal":
        e = i * math.cos(th) ** 3 / h ** 2
    elif plane == "vertical":
        e = i * math.cos(th) ** 2 * math.sin(th) / h ** 2
    else:
        raise ValueError("plane: 'horizontal' or 'vertical'")
    return Q_(e, "lx")


def total_lumens(p: Photometry, n_v=181, n_h=73) -> "Q_":
    """Luminaire flux by integrating the intensity distribution over the sphere,
    Phi = INT INT I(V,H) sin(V) dV dH (Type C; Type A/B integrated in their own coordinates with
    cos(latitude) weighting). Independent check of the file's lumens / efficiency."""
    if p.photometric_type == 1:
        vs = np.linspace(0, 180, n_v)
        hs = np.linspace(0, 360, n_h)
        tot = 0.0
        grid = np.array([[p.candela_at(v, h) for v in vs] for h in hs])
        integ_v = np.trapezoid(grid * np.sin(np.radians(vs))[None, :], np.radians(vs), axis=1)
        tot = np.trapezoid(integ_v, np.radians(hs))
        return Q_(float(tot), "lm")
    # Type B: V = plane rotation (longitude), H = latitude ; Type A: H longitude, V latitude
    lon = np.linspace(-180, 180, n_h)
    lat = np.linspace(-90, 90, n_v)
    if p.photometric_type == 2:
        grid = np.array([[p.candela_at(lo, la) for la in lat] for lo in lon])
    else:
        grid = np.array([[p.candela_at(la, lo) for la in lat] for lo in lon])
    integ = np.trapezoid(grid * np.cos(np.radians(lat))[None, :], np.radians(lat), axis=1)
    return Q_(float(np.trapezoid(integ, np.radians(lon))), "lm")


def light_loss_factor(**factors) -> dict:
    """Total light loss factor = product of the individual factors (IES: LLD lamp lumen
    depreciation, LDD luminaire dirt depreciation, RSDD room surface dirt depreciation, BF ballast
    factor, ambient temperature, voltage, tilt, burnouts, ...). Pass each by name, e.g.
    light_loss_factor(LLD=0.9, LDD=0.88, BF=1.0). Returns {"LLF", "factors"}."""
    llf = 1.0
    for v in factors.values():
        llf *= float(v)
    return {"LLF": llf, "factors": {k: float(v) for k, v in factors.items()}}


@strict(cavity_height="m", length="m", width="m")
def cavity_ratio(cavity_height, length, width) -> float:
    """Zonal-cavity ratio CR = 5 h (L + W) / (L W) (IES Lighting Handbook, rectangular room).
    RCR uses the room cavity height (work plane to luminaire), CCR the ceiling cavity, FCR the
    floor cavity."""
    h, L, W = mag(cavity_height, "m"), mag(length, "m"), mag(width, "m")
    return 5 * h * (L + W) / (L * W)


@strict(cavity_height="m", length="m", width="m")
def effective_cavity_reflectance(rho_base, rho_wall, cavity_height, length, width) -> float:
    """Effective reflectance of a ceiling or floor cavity (IES zonal-cavity method):
        rho_eff = rho A0 / (As - rho As + rho A0)
    with A0 = L W the cavity opening, As = base + walls of the cavity, rho the area-weighted mean
    reflectance of the cavity surfaces. Zero cavity height returns rho_base."""
    h, L, W = mag(cavity_height, "m"), mag(length, "m"), mag(width, "m")
    a0 = L * W
    aw = 2 * h * (L + W)
    As = a0 + aw
    rho = (float(rho_base) * a0 + float(rho_wall) * aw) / As
    return rho * a0 / (As - rho * As + rho * a0)


@strict(E_target="lx", area="m**2", lumens_per_lamp="lm")
def lumen_method_count(E_target, area, lumens_per_lamp, lamps_per_luminaire, CU, LLF) -> dict:
    """Lumen method: N = E A / (n Phi CU LLF). Returns {"N_exact", "N" (rounded up)}."""
    e, a = mag(E_target, "lx"), mag(area, "m**2")
    n = e * a / (lamps_per_luminaire * mag(lumens_per_lamp, "lm") * float(CU) * float(LLF))
    return {"N_exact": n, "N": math.ceil(n - 1e-9)}


@strict(area="m**2", lumens_per_lamp="lm")
def lumen_method_illuminance(N, area, lumens_per_lamp, lamps_per_luminaire, CU, LLF) -> "Q_":
    """Maintained average illuminance E = N n Phi CU LLF / A (lux; .to('lm/ft**2') for footcandles)."""
    return Q_(N * lamps_per_luminaire * mag(lumens_per_lamp, "lm") * float(CU) * float(LLF)
              / mag(area, "m**2"), "lx")


def cu_from_table(table: dict, RCR: float, rho_cc: float | None = None,
                  rho_w: float | None = None) -> float:
    """Interpolate a manufacturer's coefficient-of-utilization table (INPUT, from the luminaire's
    photometric report): table = {"axes": {"rho_cc": [...], "rho_w": [...], "RCR": [...]},
    "values": nested lists} (axes may be any subset/order). Linear in every axis (IES practice).
    Reflectances as fractions or percents - must match the table's axis values."""
    from .tables import interpolate_table
    coords = {"RCR": RCR}
    if rho_cc is not None:
        coords["rho_cc"] = rho_cc
    if rho_w is not None:
        coords["rho_w"] = rho_w
    return interpolate_table(table, **coords)
