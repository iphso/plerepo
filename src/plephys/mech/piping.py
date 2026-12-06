"""Pipe dimensions, friction, fittings and series/parallel pipe networks (incompressible liquid).

Builds on ``hydronics.py`` (water properties from CoolProp, simple Darcy / Hazen-Williams helpers);
this module adds what a hydraulic calc package needs on top of it:

- pipe schedule dimensions: steel ASME B36.10M Sch 40/80 (embedded, cross-checked against
  ``fluids.piping``), every other steel / stainless / PVC / CPVC schedule through ``fluids``, copper
  tube ASTM B88 Type K/L/M (embedded);
- insulated outside diameter (ASTM C585 nesting to the next standard pipe OD);
- Darcy friction factor by Colebrook-White solved iteratively (and Swamee-Jain, Churchill, Haaland
  as independent explicit forms); fully-turbulent f_T for Crane K = f_T L/D;
- Darcy-Weisbach head loss over straight length + fittings equivalent length (L/D) + K;
- `Segment` (a line of n equal parallel legs) and series / parallel network losses;
- Hazen-Williams in SI and NFPA 13 (psi/ft) forms as an independent check for cold water;
- component pressure drop scaled from a rated point dP_r (Q/Q_r)^2 with an allowable limit.

Conventions: heads are returned in ft of the flowing fluid, velocity in ft/s, flow in gpm
(pint quantities -- convert as needed). Dimensional INPUTS (diameters, lengths, roughness, flows,
velocities, pressures, temperatures, densities, viscosities) must carry units; a bare number is
refused (UnitsError). Re, e/D, f, K, L/D, C (Hazen-Williams) and leg counts are plain floats.
Gravity g = 9.80665 m/s^2 (32.174 ft/s^2).
References: DOE-HDBK-1012/3-92 Fluid Flow (Darcy, Moody/Colebrook, equivalent length);
Crane TP-410 (2009) ch. 2-3 (K = f_T L/D); White, Fluid Mechanics 7e sec. 6.6-6.9;
Colebrook (1939); Swamee & Jain (1976) J. Hydraul. Div. 102(5); Churchill (1977) Chem. Eng. 84(24);
Haaland (1983); NFPA 13 (2022) 28.2.2.1 Hazen-Williams.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import fluids
import fluids.piping
from scipy.optimize import brentq

from ..units import Q_, mag, q, require, strict
from . import hydronics

G = 9.80665  # m/s^2
IN = 0.0254  # m

# ---------------------------------------------------------------------------------------------
# Pipe dimensions
# ---------------------------------------------------------------------------------------------

# ASME B36.10M-2018 Table 1, carbon steel: NPS -> (OD in, Sch 40 wall in, Sch 80 wall in).
_B36_10 = {
    0.125: (0.405, 0.068, 0.095), 0.25: (0.540, 0.088, 0.119), 0.375: (0.675, 0.091, 0.126),
    0.5: (0.840, 0.109, 0.147), 0.75: (1.050, 0.113, 0.154), 1: (1.315, 0.133, 0.179),
    1.25: (1.660, 0.140, 0.191), 1.5: (1.900, 0.145, 0.200), 2: (2.375, 0.154, 0.218),
    2.5: (2.875, 0.203, 0.276), 3: (3.500, 0.216, 0.300), 3.5: (4.000, 0.226, 0.318),
    4: (4.500, 0.237, 0.337), 5: (5.563, 0.258, 0.375), 6: (6.625, 0.280, 0.432),
    8: (8.625, 0.322, 0.500), 10: (10.750, 0.365, 0.594), 12: (12.750, 0.406, 0.688),
    14: (14.000, 0.438, 0.750), 16: (16.000, 0.500, 0.844), 18: (18.000, 0.562, 0.938),
    20: (20.000, 0.594, 1.031), 24: (24.000, 0.688, 1.219),
}

# ASTM B88-20 Table 1 (seamless copper water tube): nominal -> (OD in, K wall, L wall, M wall).
# None = type not made in that size.
_B88 = {
    0.25: (0.375, 0.035, 0.030, None), 0.375: (0.500, 0.049, 0.035, 0.025),
    0.5: (0.625, 0.049, 0.040, 0.028), 0.625: (0.750, 0.049, 0.042, None),
    0.75: (0.875, 0.065, 0.045, 0.032), 1: (1.125, 0.065, 0.050, 0.035),
    1.25: (1.375, 0.065, 0.055, 0.042), 1.5: (1.625, 0.072, 0.060, 0.049),
    2: (2.125, 0.083, 0.070, 0.058), 2.5: (2.625, 0.095, 0.080, 0.065),
    3: (3.125, 0.109, 0.090, 0.072), 3.5: (3.625, 0.120, 0.100, 0.083),
    4: (4.125, 0.134, 0.110, 0.095), 5: (5.125, 0.160, 0.125, 0.109),
    6: (6.125, 0.192, 0.140, 0.122), 8: (8.125, 0.271, 0.200, 0.170),
    10: (10.125, 0.338, 0.250, 0.212), 12: (12.125, 0.405, 0.280, 0.254),
}

# friendly schedule names -> fluids.piping schedule keys (plastics)
_FLUIDS_ALIASES = {
    "PVC40": "40D1785", "PVC80": "80D1785", "PVC120": "120D1785",
    "CPVC40": "S40F441IPS", "CPVC80": "S80F441IPS",
    "ABS40": "40D1527", "ABS80": "80D1527",
}

# Typical absolute roughness (new pipe). Project specs often give their own -- pass those instead.
# Sources: Moody (1944); Crane TP-410 A-23; White Table 6.1.
ROUGHNESS = {
    "commercial steel": Q_(0.00015, "ft"), "carbon steel": Q_(0.00015, "ft"),
    "galvanized steel": Q_(0.0005, "ft"), "cast iron": Q_(0.00085, "ft"),
    "drawn tubing": Q_(0.000005, "ft"), "copper": Q_(0.000005, "ft"),
    "pvc": Q_(0.000005, "ft"), "concrete": Q_(0.004, "ft"),
}


def _nps_key(nps) -> float:
    if isinstance(nps, str):
        s = nps.strip().replace('"', "").replace("in", "").strip()
        if "-" in s or " " in s:
            whole, frac = s.replace("-", " ").split()
            a, b = frac.split("/")
            return float(whole) + float(a) / float(b)
        if "/" in s:
            a, b = s.split("/")
            return float(a) / float(b)
        return float(s)
    return float(nps)


def pipe_dims(nps, schedule="40", material="steel") -> dict:
    """Pipe / tube dimensions for a nominal size.

    material 'steel' (carbon steel, ASME B36.10M): schedule '40' or '80' from the embedded table;
      any other schedule ('10', '160', 'STD', 'XS', 'XXS', '5S', '10S', '40S', '80S', ...) is
      read from ``fluids.piping.nearest_pipe`` (B36.10M / B36.19M, mm data, <0.1 mm rounding).
    material 'copper' (ASTM B88 water tube): schedule 'K', 'L' or 'M'. Copper nominal size is
      NOT the OD: OD = nominal + 1/8 in.
    material 'pvc' / 'cpvc' / 'abs': schedule '40' or '80' (ASTM D1785 / F441 / D1527 via fluids).

    Returns OD, wall, ID, flow area, liquid volume per length, and the source.
    Raises ValueError for a size/schedule combination the standard does not list.
    """
    n = _nps_key(nps)
    mat = material.lower()
    sch = str(schedule).upper().replace("SCH", "").strip()
    if mat in ("copper", "cu"):
        if n not in _B88:
            raise ValueError(f"ASTM B88: no nominal size {n}")
        idx = {"K": 1, "L": 2, "M": 3}.get(sch)
        if idx is None:
            raise ValueError("copper tube type must be K, L or M")
        od, wall = _B88[n][0], _B88[n][idx]
        if wall is None:
            raise ValueError(f"ASTM B88 Type {sch} is not made in {n} in")
        src = f"ASTM B88 Type {sch}"
    elif mat == "steel" and sch in ("40", "80") and n in _B36_10:
        od, w40, w80 = _B36_10[n]
        wall = w40 if sch == "40" else w80
        src = f"ASME B36.10M Sch {sch}"
    else:
        key = sch
        if mat in ("pvc", "cpvc", "abs"):
            key = _FLUIDS_ALIASES.get(mat.upper() + sch)
            if key is None:
                raise ValueError(f"no {material} schedule {schedule}")
        try:
            nps_f, di, do, t = fluids.piping.nearest_pipe(NPS=n, schedule=key)
        except Exception as e:  # fluids raises plain Exception / ValueError
            raise ValueError(f"no {material} pipe NPS {n} schedule {schedule}: {e}") from e
        if abs(nps_f - n) > 1e-9:
            raise ValueError(f"NPS {n} not listed for schedule {schedule}")
        od, wall = do / IN, t / IN
        src = f"fluids.piping ({key})"
    di = od - 2 * wall
    A = math.pi / 4 * di**2
    return {
        "nps": n, "schedule": sch, "material": material, "OD": Q_(od, "in"), "wall": Q_(wall, "in"),
        "ID": Q_(di, "in"), "area": Q_(A, "in**2"),
        "volume_per_length": Q_(A, "in**2").to("gal/ft"), "source": src,
    }


def standard_pipe_ods() -> list:
    """Standard steel pipe ODs (in), ascending -- the C585 nesting ladder for NPS 1/2..24."""
    return sorted(v[0] for v in _B36_10.values())


@strict(pipe_OD="in", thickness="in", ladder="in")
def insulated_od(pipe_OD, thickness, ladder=None) -> dict:
    """Outside diameter over pipe insulation.

    simple = OD + 2 t (what the drawing note's 'thickness' literally gives).
    nested = smallest standard size >= simple: ASTM C585 rigid insulation is made so its OD
    equals a standard pipe OD (so it nests), and the jacket follows that OD. Example: NPS 4 (114.3
    mm) + 25 mm nominal -> 165.1 mm simple, 168.3 mm (NPS 6 OD) nested. Pass `ladder` (list of
    lengths) to use another table (e.g. the manufacturer's or the drawing's stated value).
    Use `nested` for clash envelopes unless the documents state the jacket OD.
    NOTE: this nesting rule is an approximation; the tabulated ASTM C585 jacket ODs differ for many
    sizes (e.g. NPS 3/4 + 1 in: 3.5 in here vs 2.875 in in C585). Prefer
    ``mech.insulation.c585_insulation`` when the documents call for C585 sizes.
    """
    od, t = mag(pipe_OD, "in"), mag(thickness, "in")
    simple = od + 2 * t
    lad = [mag(x, "in") for x in ladder] if ladder is not None else standard_pipe_ods()
    nested = next((x for x in sorted(lad) if x >= simple - 1e-6), None)
    if nested is None:
        raise ValueError("insulated OD beyond the ladder; pass a ladder")
    return {"simple": Q_(simple, "in").to("mm"), "nested": Q_(nested, "in").to("mm"),
            "actual_thickness": Q_((nested - od) / 2, "in").to("mm")}


# ---------------------------------------------------------------------------------------------
# Fluid
# ---------------------------------------------------------------------------------------------

@strict(T="degC", rho="kg/m**3", nu="m**2/s", mu="Pa*s")
def fluid(T=None, rho=None, nu=None, mu=None) -> dict:
    """Fluid properties dict {rho, mu, nu}. Give a project convention (rho + nu, or rho + mu)
    to use it; otherwise water at T from CoolProp (IAPWS-95) via hydronics.water_props."""
    if rho is not None and (nu is not None or mu is not None):
        rho = q(rho)
        nu = q(nu) if nu is not None else (q(mu) / rho)
        mu = q(mu) if mu is not None else nu * rho
        return {"rho": rho.to("kg/m**3"), "nu": nu.to("m**2/s"), "mu": mu.to("Pa*s")}
    if T is None:
        raise ValueError("give T, or rho with nu/mu")
    w = hydronics.water_props(T)
    rho = w["rho"] if rho is None else q(rho).to("kg/m**3")
    mu_ = w["mu"] if mu is None else q(mu).to("Pa*s")
    nu_ = (mu_ / rho).to("m**2/s") if nu is None else q(nu).to("m**2/s")
    return {"rho": rho, "mu": mu_, "nu": nu_}


@strict(T="degC")
def kinematic_viscosity(T) -> "Q_":
    """Water kinematic viscosity at T (CoolProp IAPWS)."""
    return fluid(T=T)["nu"]


# ---------------------------------------------------------------------------------------------
# Friction factor
# ---------------------------------------------------------------------------------------------

def colebrook(Re: float, eD: float, tol=1e-12, maxiter=100) -> float:
    """Darcy f from Colebrook-White, solved by fixed-point iteration on x = 1/sqrt(f):
        1/sqrt(f) = -2 log10( (e/D)/3.7 + 2.51/(Re sqrt(f)) )
    Valid turbulent (Re > ~4000); start from Swamee-Jain."""
    if Re <= 0:
        raise ValueError("Re must be > 0")
    x = 1 / math.sqrt(swamee_jain(Re, eD)) if Re > 2000 else 4.0
    for _ in range(maxiter):
        xn = -2 * math.log10(eD / 3.7 + 2.51 * x / Re)
        if abs(xn - x) < tol:
            return 1 / xn**2
        x = xn
    raise ValueError("Colebrook did not converge")


def swamee_jain(Re: float, eD: float) -> float:
    """Swamee-Jain (1976) explicit: f = 0.25 / [log10(e/3.7D + 5.74/Re^0.9)]^2.
    Stated range 1e-6 <= e/D <= 1e-2, 5000 <= Re <= 1e8; within ~1 % of Colebrook."""
    return 0.25 / math.log10(eD / 3.7 + 5.74 / Re**0.9) ** 2


def haaland(Re: float, eD: float) -> float:
    """Haaland (1983): 1/sqrt f = -1.8 log10[(e/D/3.7)^1.11 + 6.9/Re]; ~2 % of Colebrook."""
    return (-1.8 * math.log10((eD / 3.7) ** 1.11 + 6.9 / Re)) ** -2


def churchill(Re: float, eD: float) -> float:
    """Churchill (1977), all regimes (laminar, transition, turbulent) in one expression."""
    A = (2.457 * math.log(1 / ((7 / Re) ** 0.9 + 0.27 * eD))) ** 16
    B = (37530 / Re) ** 16
    return 8 * ((8 / Re) ** 12 + (A + B) ** -1.5) ** (1 / 12)


def fully_turbulent_f(eD: float) -> float:
    """f_T = [2 log10(3.7 D/e)]^-2 (Colebrook as Re -> inf); Crane uses f_T in K = f_T L/D."""
    return (2 * math.log10(3.7 / eD)) ** -2


_METHODS = {"colebrook": colebrook, "swamee_jain": swamee_jain, "haaland": haaland,
            "churchill": churchill}


def friction_factor(Re, eD, method="colebrook", laminar_Re=2000.0) -> float:
    """Darcy friction factor. Below `laminar_Re` returns 64/Re (DOE handbook / most project
    specs use 2000; fluids uses 2040). 'fluids' uses fluids.friction.Colebrook (exact,
    Lambert-W) for cross-checking. 'churchill' is used as-is in every regime.
    Between laminar_Re and 4000 the turbulent formula is applied (conservative) -- flag it."""
    Re, eD = float(q(Re).to("").magnitude), float(q(eD).to("").magnitude)
    if method == "churchill":
        return churchill(Re, eD)
    if Re < laminar_Re:
        return 64 / Re
    if method == "fluids":
        return float(fluids.friction.Colebrook(Re, eD))
    return _METHODS[method](Re, eD)


# ---------------------------------------------------------------------------------------------
# Head loss
# ---------------------------------------------------------------------------------------------

@strict(V="m/s")
def velocity_head(V) -> "Q_":
    return (q(V) ** 2 / (2 * Q_(G, "m/s**2"))).to("ft")


@strict(h="m", rho="kg/m**3")
def head_to_pressure(h, rho=Q_(998.2, "kg/m**3")) -> "Q_":
    return (q(rho) * Q_(G, "m/s**2") * q(h)).to("psi")


@strict(dp="Pa", rho="kg/m**3")
def pressure_to_head(dp, rho=Q_(998.2, "kg/m**3")) -> "Q_":
    return (q(dp) / (q(rho) * Q_(G, "m/s**2"))).to("ft")


def K_from_LD(LD, f_T) -> float:
    """Crane TP-410 eq. 2-10: K = f_T (L/D)."""
    return float(f_T) * float(LD)


def LD_from_K(K, f) -> float:
    return float(K) / float(f)


@dataclass
class Segment:
    """A line: `legs` identical parallel legs, each of inside diameter D and straight length L,
    sharing the line flow equally. sum_LD = fittings/valves equivalent-length ratio per leg;
    K = sum of loss coefficients per leg (entrance, exit, etc.); dz is not included (static head
    belongs to the system curve)."""
    name: str
    D: object
    L: object
    roughness: object = field(default_factory=lambda: Q_(0.00015, "ft"))
    legs: int = 1
    sum_LD: float = 0.0
    K: float = 0.0
    material: str = ""

    def __post_init__(self):
        self.D = require(self.D, "m", f"Segment {self.name!r} D", allow_none=False)
        self.L = require(self.L, "m", f"Segment {self.name!r} L", allow_none=False)
        self.roughness = require(self.roughness, "m", f"Segment {self.name!r} roughness",
                                 allow_none=False)

    @property
    def area(self):
        return (math.pi / 4 * q(self.D) ** 2).to("in**2")

    @property
    def volume(self):
        """Liquid volume of all legs (straight length; fittings ignored)."""
        return (self.area * q(self.L) * self.legs).to("gal")


@strict(flow="m**3/s")
def segment_loss(seg: Segment, flow, fl: dict, method="colebrook", laminar_Re=2000.0,
                 fittings_f="actual") -> dict:
    """Darcy-Weisbach loss of one line at total line flow `flow` (each leg carries flow/legs):
        h = f ((L + L_eq)/D) V^2/2g + K V^2/2g,   L_eq = sum_LD * D
    fittings_f='actual' uses the pipe f for the L/D term (DOE-HDBK-1012 / most project specs);
    'fully_turbulent' uses f_T (Crane TP-410 convention).
    Returns V, Re, f, L_eq and the head split (ft)."""
    D = mag(seg.D, "m")
    Qleg = mag(flow, "m**3/s") / seg.legs
    A = math.pi / 4 * D**2
    V = Qleg / A
    nu = mag(fl["nu"], "m**2/s")
    eD = mag(seg.roughness, "m") / D
    Re = V * D / nu
    if Re == 0:
        f = 0.0
        h_pipe = h_fit = h_K = 0.0
    else:
        f = friction_factor(Re, eD, method, laminar_Re)
        hv = V**2 / (2 * G)
        h_pipe = f * mag(seg.L, "m") / D * hv
        f_fit = f if fittings_f == "actual" else fully_turbulent_f(eD)
        h_fit = f_fit * seg.sum_LD * hv
        h_K = seg.K * hv
    h = h_pipe + h_fit + h_K
    return {
        "segment": seg.name, "Q_leg": Q_(Qleg, "m**3/s").to("gpm"), "V": Q_(V, "m/s").to("ft/s"),
        "Re": Re, "f": f, "eD": eD, "regime": "laminar" if Re < laminar_Re else
        ("transition" if Re < 4000 else "turbulent"),
        "L_eq": Q_(seg.sum_LD * D, "m").to("ft"), "h_pipe": Q_(h_pipe, "m").to("ft"),
        "h_fittings": Q_(h_fit, "m").to("ft"), "h_K": Q_(h_K, "m").to("ft"),
        "h": Q_(h, "m").to("ft"),
    }


@strict(flow="m**3/s")
def series_loss(segments, flow, fl: dict, **kw) -> dict:
    """Sum of segment losses with the same total flow through each (a series path)."""
    rows = [segment_loss(s, flow, fl, **kw) for s in segments]
    tot = sum((r["h"] for r in rows), Q_(0.0, "ft"))
    return {"h": tot, "segments": rows}


def _path_head(path, Qm3s, fl, kw):
    path = path if isinstance(path, (list, tuple)) else [path]
    return sum(mag(segment_loss(s, Q_(Qm3s, "m**3/s"), fl, **kw)["h"], "m") for s in path)


@strict(flow="m**3/s")
def parallel_split(paths, flow, fl: dict, **kw) -> dict:
    """Split `flow` between parallel paths (each a Segment or list of Segments in series) so
    that every path has the same head loss. Solved by nested root finding on the common head
    (exact, not Hardy-Cross approximate). Returns per-path flows and the common head."""
    Qt = mag(flow, "m**3/s")
    if Qt <= 0:
        raise ValueError("flow must be > 0")

    def q_for_h(path, h):
        if h <= 0:
            return 0.0
        hi = Qt
        while _path_head(path, hi, fl, kw) < h:
            hi *= 2
        return brentq(lambda x: _path_head(path, x, fl, kw) - h, 1e-12 * Qt, hi, xtol=1e-14)

    h_hi = max(_path_head(p, Qt, fl, kw) for p in paths)  # each path carrying all flow
    h = brentq(lambda h: sum(q_for_h(p, h) for p in paths) - Qt, 1e-12, h_hi * 1.0001,
               xtol=1e-12, rtol=1e-12)
    flows = [q_for_h(p, h) for p in paths]
    return {"h": Q_(h, "m").to("ft"), "flows": [Q_(x, "m**3/s").to("gpm") for x in flows]}


@strict(flow="m**3/s")
def equal_legs_head(seg: Segment, flow, fl: dict, **kw) -> "Q_":
    """Head of a Segment computed by parallel_split over its identical legs (check: equals
    segment_loss with flow/legs per leg)."""
    one = Segment(seg.name, seg.D, seg.L, seg.roughness, 1, seg.sum_LD, seg.K)
    return parallel_split([one] * seg.legs, flow, fl, **kw)["h"]


# ---------------------------------------------------------------------------------------------
# Hazen-Williams (cold water only) -- independent check on Darcy
# ---------------------------------------------------------------------------------------------

@strict(flow="m**3/s", D="m", L="m")
def hazen_williams_head(flow, D, L, C) -> "Q_":
    """SI form: h_f = 10.67 L Q^1.852 / (C^1.852 D^4.8704) [m, m^3/s, m]. Water ~4-25 degC,
    turbulent, D >= ~2 in. C ~ 150 copper/plastic, 130-140 new steel, 120 typical steel, 100 old."""
    return hydronics.hazen_williams_dp(flow, D, L, C).to("Pa") / (
        Q_(998, "kg/m**3") * Q_(G, "m/s**2"))


@strict(flow="m**3/s", D="m", L="m")
def hazen_williams_psi(flow, D, L, C) -> "Q_":
    """NFPA 13 28.2.2.1: p = 4.52 Q^1.85 / (C^1.85 d^4.87) psi per ft, Q gpm, d in (ID)."""
    Qg, d = mag(flow, "gpm"), mag(D, "in")
    return Q_(4.52 * Qg**1.85 / (float(C) ** 1.85 * d**4.87) * mag(L, "ft"), "psi")


@strict(flow="m**3/s", D="m", L="m", roughness="m", T="degC")
def darcy_vs_hazen_williams(flow, D, L, roughness, C, T=Q_(60, "degF")) -> dict:
    """Compare Darcy-Colebrook and Hazen-Williams for clean water; ratio = HW / Darcy.
    New clean steel (e = 0.00015 ft) at 5-7 ft/s, 2-12 in, 60 degF: C = 140 agrees within ~5 %;
    C = 120 (the usual design value) gives 25-40 % MORE loss -- that is HW's ageing allowance,
    not an error. Do not mix the two methods within one calculation."""
    fl = fluid(T=T)
    d = segment_loss(Segment("x", D, L, roughness), flow, fl)
    hw = hazen_williams_head(flow, D, L, C).to("ft")
    return {"darcy": d["h"], "hazen_williams": hw, "ratio": float(hw / d["h"]), "V": d["V"],
            "Re": d["Re"]}


# ---------------------------------------------------------------------------------------------
# Components and velocity limits
# ---------------------------------------------------------------------------------------------

@strict(dp_rated=("psi", "ft"), Q_rated="m**3/s", flow="m**3/s", dp_max=("psi", "ft"))
def scaled_dp(dp_rated, Q_rated, flow, dp_max=None) -> dict:
    """Component pressure drop scaled with the square of the flow ratio: dP = dP_r (Q/Q_r)^2.
    With dp_max, reports margin = (max - dP)/max and ok. dp_rated / dp_max: a pressure or a
    head (length); flows with units."""
    r = float((q(flow) / q(Q_rated)).to("").magnitude)
    dp = q(dp_rated) * r**2
    out = {"dp": dp, "flow_ratio": r}
    if dp_max is not None:
        lim = q(dp_max)
        out["margin"] = float(((lim - dp) / lim).to("").magnitude)
        out["ok"] = dp <= lim
    return out


@strict(flow="m**3/s", D="m")
def velocity(flow, D, legs=1) -> "Q_":
    return (q(flow) / legs / (math.pi / 4 * q(D) ** 2)).to("ft/s")


@strict(flow="m**3/s", v_min="m/s", v_max="m/s")
def velocity_check(segments, flow, v_min=None, v_max=None) -> list:
    """Velocity in each leg of each Segment at total flow; flags below v_min / above v_max.
    Typical limits (caller's spec governs): hydronic 2-10 ft/s, copper <= 5-8 ft/s (CDA),
    flushing >= 3-6 ft/s, erosion-corrosion concerns > 10 ft/s."""
    rows = []
    for s in segments:
        V = velocity(flow, s.D, s.legs)
        rows.append({"segment": s.name, "V": V,
                     "low": v_min is not None and V < q(v_min),
                     "high": v_max is not None and V > q(v_max)})
    return rows
