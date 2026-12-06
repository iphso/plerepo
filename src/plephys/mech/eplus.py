"""EnergyPlus reference-implementation helpers: IDF reader, performance curves, root solvers and
the psychrometric routines, transcribed from the EnergyPlus source so results match E+ itself.

Sources transcribed (EnergyPlus v24/25 source tree, files shipped with task libraries as
``EnergyPlus_src_*.cc/.hh``):

- ``CurveManager.cc``  ``Curve::value``: every input is clamped to [min, max] of its axis BEFORE
  evaluation, the result is clamped to the optional output limits (only when the field is given).
  Field order of each ``Curve:*`` object: name, coefficients, (min, max) per input axis, then
  optional min/max output.
- ``General.cc`` ``SolveRoot`` (regula falsi; returns flag -2 and X0 when f(X0)·f(X1) > 0) and
  ``Iterate`` (secant with a 10 % first perturbation), used by the psychrometric and tower routines.
- ``Psychrometrics.cc/.hh``: PsyPsatFnTemp (Hyland-Wexler / ASHRAE 2005 fits, ice below the
  triple point), PsyTsatFnPb (Iterate on Psat), PsyTwbFnTdbWPb (Iterate), PsyWFnTdbTwbPb,
  PsyWFnTdpPb, PsyWFnTdbRhPb, PsyHFnTdbW, PsyHFnTdbRhPb, PsyCpAirFnW, PsyRhoAirFnPbTdbW,
  PsyWFnTdbH, PsyTsatFnHPb (piecewise polynomial in H + secant correction when the pressure
  differs from 101 330 Pa by more than 1 %), PsyTdpFnWPb, RhoH2O.

Units: the ``psy_*`` and curve functions work in E+'s native SI floats (deg C, Pa, J/kg,
kg_w/kg_da) because they sit inside loops; pint-quantity wrappers are provided where an agent
would call them directly (:func:`moist_air_eplus`).

Not reproduced: E+'s psychrometric result caches (``EP_cache_*``) quantise the inputs to a
binary grid (a few parts in 1e7 for Psat) and, for PsyTsatFnHPb, return the value of the first
enthalpy that hit a cache slot - a history-dependent effect below 1e-3 K that no offline
calculation can reproduce. The raw (uncached) routines are implemented.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from ..units import Q_, mag

KELVIN = 273.15
TRIPLE_POINT_K = 273.16

# ================================================================================================
# IDF reader
# ================================================================================================


@dataclass
class IdfObject:
    """One IDF object: class name, field values (strings, name first) and the ``!-`` field labels."""

    cls: str
    fields: list[str]
    labels: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.fields[0] if self.fields else ""

    def num(self, i: int, default: float | None = None) -> float | None:
        """Numeric field i (0-based over all fields, name = 0). Blank -> default."""
        if i >= len(self.fields) or self.fields[i].strip() == "":
            return default
        return float(self.fields[i])

    def get(self, label: str, default=None):
        """Field by (case-insensitive, prefix-tolerant) ``!-`` label, e.g. 'Reference COP'."""
        key = label.strip().lower()
        for v, lab in zip(self.fields, self.labels):
            lab_clean = re.sub(r"\{.*?\}", "", lab).strip().lower()
            if lab_clean == key or lab_clean.startswith(key):
                return v
        return default


def parse_idf(text: str) -> list[IdfObject]:
    """Parse IDF text into objects.

    Handles ``!`` comments (anywhere on a line), ``!-`` field labels, objects spanning many
    lines and several fields per line, blank fields (``,,``) and Windows line ends. Field values
    are stripped strings. Commas inside comments are ignored.
    """
    objs: list[IdfObject] = []
    cur_vals: list[str] = []
    cur_labels: list[str] = []
    buf = ""
    for raw in text.splitlines():
        line = raw
        label = ""
        if "!" in line:
            line, comment = line.split("!", 1)
            if comment.startswith("-"):
                label = comment[1:].strip()
        buf_line = line
        # split this line into tokens separated by , or ;
        start = 0
        line_fields = []
        for j, ch in enumerate(buf_line):
            if ch in ",;":
                line_fields.append((buf + buf_line[start:j], ch))
                buf = ""
                start = j + 1
        rest = buf_line[start:]
        if rest.strip():
            buf += rest
        for k, (tok, term) in enumerate(line_fields):
            cur_vals.append(tok.strip())
            # the !- label on a line belongs to the last field terminated on that line
            cur_labels.append(label if k == len(line_fields) - 1 else "")
            if term == ";":
                if cur_vals and cur_vals[0]:
                    objs.append(IdfObject(cur_vals[0], cur_vals[1:], cur_labels[1:]))
                cur_vals, cur_labels = [], []
    return objs


class IdfLibrary:
    """Objects of one or more IDF files, indexed case-insensitively by class and name.

    ``lib.curve(name)`` returns a :class:`Curve`; ``lib.find(cls, name)`` an :class:`IdfObject`.
    """

    def __init__(self, objects: Iterable[IdfObject] = ()):
        self.objects: list[IdfObject] = []
        self._index: dict[tuple[str, str], IdfObject] = {}
        self.add(objects)

    def add(self, objects: Iterable[IdfObject]):
        for o in objects:
            self.objects.append(o)
            self._index[(o.cls.upper(), o.name.upper())] = o

    @classmethod
    def from_files(cls, *paths) -> "IdfLibrary":
        lib = cls()
        for p in paths:
            lib.add(parse_idf(Path(p).read_text(errors="replace")))
        return lib

    def of_class(self, cls_name: str) -> list[IdfObject]:
        c = cls_name.upper()
        return [o for o in self.objects if o.cls.upper() == c]

    def find(self, cls_name: str | None, name: str) -> IdfObject:
        n = name.strip().upper()
        if cls_name is not None:
            try:
                return self._index[(cls_name.upper(), n)]
            except KeyError:
                raise KeyError(f"{cls_name} '{name}' not found") from None
        hits = [o for (c, nm), o in self._index.items() if nm == n]
        if len(hits) != 1:
            raise KeyError(f"'{name}': {len(hits)} objects with that name")
        return hits[0]

    def curve(self, name: str) -> "Curve":
        n = name.strip().upper()
        hits = [o for (c, nm), o in self._index.items() if nm == n and c.startswith("CURVE:")]
        if not hits:
            raise KeyError(f"curve '{name}' not found")
        return Curve.from_idf(hits[0])

    def search(self, pattern: str, cls_name: str | None = None) -> list[str]:
        """Names matching a regex (case-insensitive), optionally within one class."""
        rx = re.compile(pattern, re.I)
        return [o.name for o in self.objects
                if (cls_name is None or o.cls.upper() == cls_name.upper()) and rx.search(o.name)]


# ================================================================================================
# Curves (CurveManager.cc)
# ================================================================================================

# number of coefficients and input dimensions per curve type (CurveManager GetCurveInputData)
_CURVE_SPEC = {
    "CURVE:LINEAR": (2, 1),
    "CURVE:QUADRATIC": (3, 1),
    "CURVE:CUBIC": (4, 1),
    "CURVE:QUARTIC": (5, 1),
    "CURVE:EXPONENT": (3, 1),
    "CURVE:EXPONENTIALSKEWNORMAL": (4, 1),
    "CURVE:SIGMOID": (5, 1),
    "CURVE:RECTANGULARHYPERBOLA1": (3, 1),
    "CURVE:RECTANGULARHYPERBOLA2": (3, 1),
    "CURVE:EXPONENTIALDECAY": (3, 1),
    "CURVE:DOUBLEEXPONENTIALDECAY": (5, 1),
    "CURVE:BIQUADRATIC": (6, 2),
    "CURVE:QUADRATICLINEAR": (6, 2),
    "CURVE:CUBICLINEAR": (6, 2),
    "CURVE:BICUBIC": (10, 2),
    "CURVE:FANPRESSURERISE": (4, 2),
    "CURVE:CHILLERPARTLOADWITHLIFT": (12, 3),
    "CURVE:TRIQUADRATIC": (27, 3),
    "CURVE:QUADLINEAR": (5, 4),
    "CURVE:QUINTLINEAR": (6, 5),
}


@dataclass
class Curve:
    """An EnergyPlus performance curve evaluated exactly as ``Curve::value`` does.

    ``limits`` is one (min, max) pair per input axis. ``out_min`` / ``out_max`` are None when the
    IDF field is blank (E+ then applies no output clamp). Call ``curve(x)`` / ``curve(x, y)``;
    ``curve.raw(...)`` evaluates without any clamping (for diagnostics only).
    """

    kind: str  # e.g. "Curve:Biquadratic"
    name: str
    coeff: list[float]
    limits: list[tuple[float, float]]
    out_min: float | None = None
    out_max: float | None = None

    @classmethod
    def from_idf(cls, obj: IdfObject) -> "Curve":
        k = obj.cls.upper()
        if k not in _CURVE_SPEC:
            raise ValueError(f"unsupported curve type {obj.cls}")
        nc, nd = _CURVE_SPEC[k]
        vals = obj.fields[1:]  # numeric fields start after the name
        nums: list[float | None] = []
        for v in vals:
            v = v.strip()
            if v == "":
                nums.append(None)
                continue
            try:
                nums.append(float(v))
            except ValueError:
                break  # the alpha unit-type fields follow the numerics
        coeff = [x if x is not None else 0.0 for x in nums[:nc]]
        if len(coeff) < nc:
            coeff += [0.0] * (nc - len(coeff))
        lims = []
        for d in range(nd):
            lo = nums[nc + 2 * d] if nc + 2 * d < len(nums) else None
            hi = nums[nc + 2 * d + 1] if nc + 2 * d + 1 < len(nums) else None
            if lo is None or hi is None:
                raise ValueError(f"{obj.cls} {obj.name}: input limits are required fields")
            if lo > hi:
                raise ValueError(f"{obj.cls} {obj.name}: min > max on axis {d}")
            lims.append((lo, hi))
        i_out = nc + 2 * nd
        out_min = nums[i_out] if i_out < len(nums) else None
        out_max = nums[i_out + 1] if i_out + 1 < len(nums) else None
        return cls(obj.cls, obj.name, coeff, lims, out_min, out_max)

    def clamp_inputs(self, *v: float) -> list[float]:
        if len(v) != len(self.limits):
            raise ValueError(f"{self.kind} takes {len(self.limits)} inputs, got {len(v)}")
        return [max(min(x, hi), lo) for x, (lo, hi) in zip(v, self.limits)]

    def raw(self, *v: float) -> float:
        c = self.coeff
        k = self.kind.upper()
        if k == "CURVE:LINEAR":
            return c[0] + v[0] * c[1]
        if k == "CURVE:QUADRATIC":
            x = v[0]
            return c[0] + x * (c[1] + x * c[2])
        if k == "CURVE:CUBIC":
            x = v[0]
            return c[0] + x * (c[1] + x * (c[2] + x * c[3]))
        if k == "CURVE:QUARTIC":
            x = v[0]
            return c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4])))
        if k == "CURVE:EXPONENT":
            return c[0] + c[1] * v[0] ** c[2]
        if k == "CURVE:EXPONENTIALSKEWNORMAL":
            x = v[0]
            z1 = (x - c[0]) / c[1]
            z2 = (c[3] * x * math.exp(c[2] * x) - c[0]) / c[1]
            z3 = -c[0] / c[1]
            s2 = 1.0 / math.sqrt(2.0)
            num = math.exp(-0.5 * z1 * z1) * (1.0 + math.copysign(1.0, z2) * math.erf(abs(z2) * s2))
            den = math.exp(-0.5 * z3 * z3) * (1.0 + math.copysign(1.0, z3) * math.erf(abs(z3) * s2))
            return num / den
        if k == "CURVE:SIGMOID":
            return c[0] + c[1] / (1.0 + math.exp((c[2] - v[0]) / c[3])) ** c[4]
        if k == "CURVE:RECTANGULARHYPERBOLA1":
            return c[0] * v[0] / (c[1] + v[0]) + c[2]
        if k == "CURVE:RECTANGULARHYPERBOLA2":
            return c[0] * v[0] / (c[1] + v[0]) + c[2] * v[0]
        if k == "CURVE:EXPONENTIALDECAY":
            return c[0] + c[1] * math.exp(c[2] * v[0])
        if k == "CURVE:DOUBLEEXPONENTIALDECAY":
            return c[0] + c[1] * math.exp(c[2] * v[0]) + c[3] * math.exp(c[4] * v[0])
        if k == "CURVE:BIQUADRATIC":
            x, y = v
            return c[0] + x * (c[1] + x * c[2]) + y * (c[3] + y * c[4]) + x * y * c[5]
        if k == "CURVE:QUADRATICLINEAR":
            x, y = v
            return (c[0] + x * (c[1] + x * c[2])) + (c[3] + x * (c[4] + x * c[5])) * y
        if k == "CURVE:CUBICLINEAR":
            x, y = v
            return (c[0] + x * (c[1] + x * (c[2] + x * c[3]))) + (c[4] + x * c[5]) * y
        if k == "CURVE:BICUBIC":
            x, y = v
            return (c[0] + x * c[1] + x * x * c[2] + y * c[3] + y * y * c[4] + x * y * c[5]
                    + x ** 3 * c[6] + y ** 3 * c[7] + x * x * y * c[8] + x * y * y * c[9])
        if k == "CURVE:FANPRESSURERISE":
            x, y = v
            return x * (c[0] * x + c[1] + c[2] * math.sqrt(y)) + c[3] * y
        if k == "CURVE:CHILLERPARTLOADWITHLIFT":
            x, y, z = v
            return (c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * y * y + c[5] * x * y
                    + c[6] * x ** 3 + c[7] * y ** 3 + c[8] * x * x * y + c[9] * x * y * y
                    + c[10] * x * x * y * y + c[11] * z * y ** 3)
        if k == "CURVE:TRIQUADRATIC":
            x, y, z = v
            xs, ys, zs = x * x, y * y, z * z
            return (c[0] + c[1] * xs + c[2] * x + c[3] * ys + c[4] * y + c[5] * zs + c[6] * z
                    + c[7] * xs * ys + c[8] * x * y + c[9] * x * ys + c[10] * xs * y
                    + c[11] * xs * zs + c[12] * x * z + c[13] * x * zs + c[14] * xs * z
                    + c[15] * ys * zs + c[16] * y * z + c[17] * y * zs + c[18] * ys * z
                    + c[19] * xs * ys * zs + c[20] * xs * ys * z + c[21] * xs * y * zs
                    + c[22] * x * ys * zs + c[23] * xs * y * z + c[24] * x * ys * z
                    + c[25] * x * y * zs + c[26] * x * y * z)
        if k == "CURVE:QUADLINEAR":
            return c[0] + sum(ci * vi for ci, vi in zip(c[1:], v))
        if k == "CURVE:QUINTLINEAR":
            return c[0] + sum(ci * vi for ci, vi in zip(c[1:], v))
        raise ValueError(f"unsupported curve type {self.kind}")

    def __call__(self, *v: float) -> float:
        k = self.kind.upper()
        x = self.clamp_inputs(*v)
        val = self.raw(*x)
        if k == "CURVE:FANPRESSURERISE":
            return val  # CurveManager returns before the output clamp for this type
        if self.out_min is not None:
            val = max(val, self.out_min)
        if self.out_max is not None:
            val = min(val, self.out_max)
        return val

    def evaluate(self, *v: float) -> dict:
        """Value plus which inputs were clamped (for calc-package citations)."""
        x = self.clamp_inputs(*v)
        return {"value": self(*v), "inputs": list(v), "inputs_used": x,
                "clamped": [a != b for a, b in zip(v, x)], "unclamped_value": self.raw(*v)}


# ================================================================================================
# Root finders (General.cc)
# ================================================================================================

def solve_root(f: Callable[[float], float], x0: float, x1: float, eps: float, max_ite: int = 500,
               method: str = "regula_falsi") -> tuple[float, int]:
    """General::SolveRoot. Returns (x, flag): flag = iterations (>0) on convergence (|f| < eps),
    -1 iteration limit, -2 when f(x0) and f(x1) have the same sign (x returned = x0).

    method 'regula_falsi' is E+'s default HVACSystemRootSolver; 'bisection' is offered for checks.
    """
    SMALL = 1.0e-10
    y0, y1 = f(x0), f(x1)
    if y0 * y1 > 0:
        return x0, -2
    xt = x0
    nite = 0
    conv = False
    stop = False
    while True:
        dy = y0 - y1
        if abs(dy) < SMALL:
            dy = SMALL
        if abs(x1 - x0) < SMALL:
            break
        xt = (x0 + x1) / 2.0 if method == "bisection" else (y0 * x1 - y1 * x0) / dy
        yt = f(xt)
        nite += 1
        if abs(yt) < eps:
            conv = True
        if nite > max_ite:
            stop = True
        if conv or stop:
            break
        if y0 < 0.0:
            if yt < 0.0:
                x0, y0 = xt, yt
            else:
                x1, y1 = xt, yt
        else:
            if yt < 0.0:
                x1, y1 = xt, yt
            else:
                x0, y0 = xt, yt
    if conv:
        return xt, nite
    if stop:
        return xt, -1
    return xt, nite


class _Iterate:
    """General::Iterate state machine (secant, first step +10 %). Tolerance on the change in X."""

    def __init__(self, tol: float):
        self.tol = tol
        self.x1 = 0.0
        self.y1 = 0.0

    def step(self, x0: float, y0: float, it: int) -> tuple[float, bool]:
        small = 1.0e-9
        if it != 1 and (abs(x0 - self.x1) < self.tol or y0 == 0.0):
            return x0, True
        if it == 1:
            res = x0 * 1.1 if abs(x0) > small else 0.1
        else:
            dy = y0 - self.y1
            if abs(dy) < small:
                dy = small
            res = (y0 * self.x1 - self.y1 * x0) / dy
        self.x1, self.y1 = x0, y0
        return res, False


# ================================================================================================
# Psychrometrics (Psychrometrics.cc / .hh) - SI floats
# ================================================================================================

def psy_psat_fn_temp(T: float) -> float:
    """Saturation pressure [Pa] over ice (T < 0.01 C) or liquid water, PsyPsatFnTemp (non-IF97)."""
    tk = T + KELVIN
    if tk < 173.15:
        return 0.001405102123874164
    if tk < TRIPLE_POINT_K:
        C1, C2, C3, C4, C5, C6, C7 = (-5674.5359, 6.3925247, -0.9677843e-2, 0.62215701e-6,
                                      0.20747825e-8, -0.9484024e-12, 4.1635019)
        return math.exp(C1 / tk + C2 + tk * (C3 + tk * (C4 + tk * (C5 + C6 * tk))) + C7 * math.log(tk))
    if tk <= 473.15:
        C8, C9, C10, C11, C12, C13 = (-5800.2206, 1.3914993, -0.048640239, 0.41764768e-4,
                                      -0.14452093e-7, 6.5459673)
        return math.exp(C8 / tk + C9 + tk * (C10 + tk * (C11 + tk * C12)) + C13 * math.log(tk))
    return 1555073.745636215


def psy_tsat_fn_pb(P: float) -> float:
    """Saturation temperature [C] at pressure P [Pa], PsyTsatFnPb (Iterate, start 100 C, tol 1e-4)."""
    if P >= 1555000.0:
        return 200.0
    if P <= 0.0017:
        return -100.0
    if 611.000 < P < 611.25:
        return 0.0
    t = 100.0
    it = _Iterate(0.0001)
    for i in range(1, 51):
        err = P - psy_psat_fn_temp(t)
        t, done = it.step(t, err, i)
        if done:
            break
    return t


def psy_w_fn_tdb_rh_pb(Tdb: float, RH: float, Pb: float) -> float:
    """Humidity ratio from dry bulb, RH (fraction) and pressure, PsyWFnTdbRhPb (floor 1e-5)."""
    pdew = RH * psy_psat_fn_temp(Tdb)
    w = pdew * 0.62198 / max(Pb - pdew, 1000.0)
    return 1.0e-5 if w < 1.0e-5 else w


def psy_w_fn_tdb_twb_pb(Tdb: float, Twb: float, Pb: float) -> float:
    """Humidity ratio from dry bulb, wet bulb, pressure, PsyWFnTdbTwbPb.

    W = ((2501 - 2.381 Twb) Ws* - (Tdb - Twb)) / (2501 + 1.805 Tdb - 4.186 Twb); Twb > Tdb is
    set to Tdb; a negative result is replaced by the W at 0.01 % RH.
    """
    twb = min(Twb, Tdb)
    pwet = psy_psat_fn_temp(twb)
    wet = 0.62198 * pwet / (Pb - pwet)
    w = ((2501.0 - 2.381 * twb) * wet - (Tdb - twb)) / (2501.0 + 1.805 * Tdb - 4.186 * twb)
    if w < 0.0:
        return psy_w_fn_tdb_rh_pb(Tdb, 0.0001, Pb)
    return w


def psy_w_fn_tdp_pb(Tdp: float, Pb: float) -> float:
    """Humidity ratio at dew point Tdp and pressure Pb, PsyWFnTdpPb."""
    pdew = psy_psat_fn_temp(Tdp)
    w = pdew * 0.62198 / (Pb - pdew)
    if w < 0.0:
        dT = 0.0
        p1 = pdew
        while p1 >= Pb:
            dT += 1.0
            p1 = psy_psat_fn_temp(Tdp - dT)
        return p1 * 0.62198 / (Pb - p1)
    return w


def psy_h_fn_tdb_w(Tdb: float, W: float) -> float:
    """Moist-air enthalpy [J/kg_da] = 1004.84 t + max(W,1e-5)(2.50094e6 + 1858.95 t), PsyHFnTdbW."""
    return 1.00484e3 * Tdb + max(W, 1.0e-5) * (2.50094e6 + 1.85895e3 * Tdb)


def psy_h_fn_tdb_rh_pb(Tdb: float, RH: float, Pb: float) -> float:
    """Enthalpy from dry bulb, RH and pressure, PsyHFnTdbRhPb."""
    return psy_h_fn_tdb_w(Tdb, max(psy_w_fn_tdb_rh_pb(Tdb, RH, Pb), 1.0e-5))


def psy_cp_air_fn_w(W: float) -> float:
    """Moist-air heat capacity [J/kg K], PsyCpAirFnW = 1004.84 + max(W,1e-5)*1858.95."""
    return 1.00484e3 + max(W, 1.0e-5) * 1.85895e3


def psy_rho_air_fn_pb_tdb_w(Pb: float, Tdb: float, W: float) -> float:
    """Moist-air density [kg/m3] = Pb / (287 (T+273.15)(1 + 1.6077687 max(W,1e-5))), PsyRhoAirFnPbTdbW."""
    return Pb / (287.0 * (Tdb + KELVIN) * (1.0 + 1.6077687 * max(W, 1.0e-5)))


def psy_w_fn_tdb_h(Tdb: float, H: float) -> float:
    """Humidity ratio from dry bulb and enthalpy, PsyWFnTdbH (negative -> 1e-5)."""
    w = (H - 1.00484e3 * Tdb) / (2.50094e6 + 1.85895e3 * Tdb)
    return 1.0e-5 if w < 0.0 else w


def psy_tdb_fn_h_w(H: float, W: float) -> float:
    """Dry bulb from enthalpy and humidity ratio, PsyTdbFnHW."""
    w = max(W, 1.0e-5)
    return (H - 2.50094e6 * w) / (1.00484e3 + 1.85895e3 * w)


def _F6(x, a0, a1, a2, a3, a4, a5):
    return a0 + x * (a1 + x * (a2 + x * (a3 + x * (a4 + x * a5))))


def _F7(x, a0, a1, a2, a3, a4, a5, a6):
    return (a0 + x * (a1 + x * (a2 + x * (a3 + x * (a4 + x * (a5 + x * a6)))))) / 1.0e10


_TSAT_H_CASES = [-4.24e4, -2.2138e4, -6.7012e2, 2.7297e4, 7.5222e4, 1.8379e5, 4.7577e5, 1.5445e6,
                 3.8353e6, 4.5866e7]


def psy_tsat_fn_h_pb(H: float, Pb: float) -> float:
    """Saturation temperature [C] for enthalpy H [J/kg] at Pb [Pa], PsyTsatFnHPb.

    Piecewise polynomial fit at 101 330 Pa; if |Pb - 101330|/101330 > 1 % a secant correction on
    PsyHFnTdbW(T, PsyWFnTdbTwbPb(T, T, Pb)) is run (rel. tol 1e-5, at most 31 steps, start 0.9 T).
    """
    HH = H + 1.78637e4
    Hloc = max(0.00001, H) if H >= 0.0 else min(-0.00001, H)
    beg, end = 0, 9
    while beg + 1 < end:
        mid = (beg + end) >> 1
        if HH > _TSAT_H_CASES[mid]:
            beg = mid
        else:
            end = mid
    case = beg + 1
    if case == 1:
        HH = max(HH, -4.24e4)
        T = _F6(HH, -19.44, 8.53675e-4, -5.12637e-9, -9.85546e-14, -1.00102e-18, -4.2705e-24)
    elif case == 2:
        T = _F6(HH, -1.94224e1, 8.5892e-4, -4.50709e-9, -6.19492e-14, 8.71734e-20, 8.73051e-24)
    elif case == 3:
        T = _F6(HH, -1.94224e1, 8.59061e-4, -4.4875e-9, -5.76696e-14, 7.72217e-19, 3.97894e-24)
    elif case == 4:
        T = _F6(HH, -2.01147e1, 9.04936e-4, -6.83305e-9, 2.3261e-14, 7.27237e-20, -6.31939e-25)
    elif case == 5:
        T = _F6(HH, -1.82124e1, 8.31683e-4, -6.16461e-9, 3.06411e-14, -8.60964e-20, 1.03003e-25)
    elif case == 6:
        T = _F6(HH, -1.29419, 3.88538e-4, -1.30237e-9, 2.78254e-15, -3.27225e-21, 1.60969e-27)
    elif case == 7:
        T = _F6(HH, 2.39214e1, 1.27519e-4, -1.52089e-10, 1.1043e-16, -4.33919e-23, 7.05296e-30)
    elif case == 8:
        T = _F6(HH, 4.88446e1, 3.85534e-5, -1.78805e-11, 4.87224e-18, -7.15283e-25, 4.36246e-32)
    else:
        HH = min(HH, 4.5866e7)
        T = _F7(HH, 7.60565e11, 5.80534e4, -7.36433e-3, 5.11531e-10, -1.93619e-17, 3.70511e-25,
                -2.77313e-33)
    if abs(Pb - 1.0133e5) / 1.0133e5 > 0.01:
        T1 = T
        H1 = psy_h_fn_tdb_w(T1, psy_w_fn_tdb_twb_pb(T1, T1, Pb))
        Y1 = H1 - Hloc
        if abs(Y1 / Hloc) <= 0.1e-4:
            T = T1
        else:
            T2 = T1 * 0.9
            n = 0
            while n <= 30:
                n += 1
                H2 = psy_h_fn_tdb_w(T2, psy_w_fn_tdb_twb_pb(T2, T2, Pb))
                Y2 = H2 - Hloc
                if abs(Y2 / Hloc) <= 0.1e-4 or Y2 == Y1:
                    T = T2
                    break
                TN = T2 - Y2 / (Y2 - Y1) * (T2 - T1)
                T1, T2, Y1 = T2, TN, Y2
    return T


def psy_twb_fn_tdb_w_pb(Tdb: float, W: float, Pb: float) -> float:
    """Wet bulb [C] from dry bulb, humidity ratio and pressure, PsyTwbFnTdbWPb.

    Iterates Wstar = 0.62198 Psat(Twb)/(P - Psat) and
    W = ((2501 - 2.326 Twb) W* - 1.006 (Tdb - Twb)) / (2501 + 1.86 Tdb - 4.186 Twb)  (Twb >= 0)
    W = ((2830 - 0.24 Twb) W* - 1.006 (Tdb - Twb)) / (2830 + 1.86 Tdb - 2.1 Twb)   (Twb < 0)
    with General::Iterate (tol 1e-4 C) starting at Twb = Tdb; result capped at Tdb.
    """
    w = 1.0e-5 if W < 0.0 else W
    tboil = psy_tsat_fn_pb(Pb)
    wbt = Tdb
    it = _Iterate(0.0001)
    for i in range(1, 101):
        if wbt >= tboil - 0.09:
            wbt = tboil - 0.1
        ps = psy_psat_fn_temp(wbt)
        ws = 0.62198 * ps / (Pb - ps)
        if wbt >= 0.0:
            new_w = ((2501.0 - 2.326 * wbt) * ws - 1.006 * (Tdb - wbt)) / (2501.0 + 1.86 * Tdb - 4.186 * wbt)
        else:
            new_w = ((2830.0 - 0.24 * wbt) * ws - 1.006 * (Tdb - wbt)) / (2830.0 + 1.86 * Tdb - 2.1 * wbt)
        wbt, done = it.step(wbt, w - new_w, i)
        if done:
            break
    return min(wbt, Tdb)


def psy_tdp_fn_w_pb(W: float, Pb: float) -> float:
    """Dew point [C] from humidity ratio and pressure, PsyTdpFnWPb."""
    w0 = max(W, 1.0e-5)
    return psy_tsat_fn_pb(Pb * w0 / (0.62198 + w0))


def rho_h2o_eplus(T: float) -> float:
    """Psychrometrics::RhoH2O [kg/m3] (cubic in t, C) - E+'s simple water density."""
    return 1000.1207 + 8.3215874e-04 * T - 4.929976e-03 * T ** 2 + 8.4791863e-06 * T ** 3


def rho_water_thiesen(T: float) -> float:
    """Liquid water density [kg/m3], Thiesen-Scheel-Diesselhorst form (as Tanaka et al. 2001 / the
    common 'Thiesen' fit, accurate to ~0.01 kg/m3 for 0-40 C):

        rho = 1000 [1 - (T + 288.9414) / (508929.2 (T + 68.12963)) (T - 3.9863)^2]
    """
    return 1000.0 * (1.0 - (T + 288.9414) / (508929.2 * (T + 68.12963)) * (T - 3.9863) ** 2)


# ---- pint-facing wrapper ----------------------------------------------------------------------

def moist_air_eplus(T_db, P, *, T_wb=None, T_dp=None, rh=None, W=None) -> dict:
    """Moist-air state with E+'s psychrometric routines (give exactly one of T_wb/T_dp/rh/W).

    Returns W, T_wb, T_dp, h (J/kg_da), rho (kg/m3 moist air per E+ PsyRhoAirFnPbTdbW).
    """
    given = [x is not None for x in (T_wb, T_dp, rh, W)]
    if sum(given) != 1:
        raise ValueError("give exactly one of T_wb, T_dp, rh, W")
    tdb = mag(T_db, "degC")
    p = mag(P, "Pa")
    if T_wb is not None:
        w = psy_w_fn_tdb_twb_pb(tdb, mag(T_wb, "degC"), p)
    elif T_dp is not None:
        w = psy_w_fn_tdp_pb(mag(T_dp, "degC"), p)
    elif rh is not None:
        r = float(Q_(rh).to("dimensionless").magnitude) if not isinstance(rh, (int, float)) else float(rh)
        if not 0 <= r <= 1:
            raise ValueError("rh must be a fraction 0..1")
        w = psy_w_fn_tdb_rh_pb(tdb, r, p)
    else:
        w = float(W.to("dimensionless").magnitude) if hasattr(W, "to") else float(W)
    twb = psy_twb_fn_tdb_w_pb(tdb, w, p)
    return {"W": Q_(w, "dimensionless"), "T_wb": Q_(twb, "degC"),
            "T_dp": Q_(psy_tdp_fn_w_pb(w, p), "degC"),
            "h": Q_(psy_h_fn_tdb_w(tdb, w), "J/kg"),
            "rho": Q_(psy_rho_air_fn_pb_tdb_w(p, tdb, w), "kg/m**3"),
            "P": Q_(p, "Pa")}
