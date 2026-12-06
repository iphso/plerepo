"""One shared unit registry with the engineering units pint lacks.

Every quantity in plephys is a pint Quantity from this registry. Mixing registries raises, so
always import ``ureg`` / ``Q_`` from here.

Traps this module closes:
- pint's ``mil`` is an ANGLE (milliradian). Use ``thou`` (0.001 in) for length and ``kcmil`` for
  conductor area. ``q()`` refuses the bare string "mil".
- pint has no psf/pcf/plf/ksf/inch of water. They are defined below.
"""

from __future__ import annotations

import functools as _functools
import inspect as _inspect
import numbers as _numbers
import re

import numpy as _np
import pint

ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
Q_ = ureg.Quantity

_DEFS = [
    # structural / geotechnical (US customary)
    "psf = pound_force / foot ** 2",
    "ksf = 1000 * psf",
    "pcf = pound / foot ** 3",  # mass density; multiply by g0 for unit weight
    "pcf_f = pound_force / foot ** 3",  # unit weight
    "plf = pound_force / foot",
    "klf = 1000 * plf",
    "kipf = kip / foot",
    # electrical
    "kcmil = 1000 * circular_mil = MCM",
    # HVAC / hydronics
    "inch_water = 249.0889 * pascal = in_wc = inWC",  # conventional (4 degC water column)
    "foot_water = 12 * inch_water = ft_wc",
    "gpm = gallon / minute",
    "cfm = foot ** 3 / minute",
    "MBH = 1000 * Btu / hour",
    "ton_r = refrigeration_ton",
    "cfs = foot ** 3 / second",  # hydrology: cubic feet per second
    # economics: money is its own dimension so it can never be added to energy
    "USD = [currency] = dollar = usd",
    "kUSD = 1000 * USD",
]
for _d in _DEFS:
    ureg.define(_d)

_FORBIDDEN = re.compile(r"(?<![a-zA-Z_])mils?(?![a-zA-Z_])")


def q(value, unit: str | None = None) -> pint.Quantity:
    """Build a quantity: q(6, "ft"), q("6 ft"), or pass a Quantity through.

    Refuses "mil"/"mils" because pint reads it as an angle.
    """
    if isinstance(value, pint.Quantity):
        return value if unit is None else value.to(unit)
    text = unit if unit is not None else (value if isinstance(value, str) else None)
    if text and _FORBIDDEN.search(text):
        raise ValueError(
            "'mil' is ambiguous (pint reads it as milliradian). Use 'thou' for 0.001 in, "
            "'circular_mil' or 'kcmil' for conductor area."
        )
    if unit is None:
        if isinstance(value, str):
            return Q_(value)
        return Q_(value, "dimensionless")
    return Q_(value, unit)


def same_dims(a, b) -> bool:
    return q(a).dimensionality == q(b).dimensionality


def mag(x, unit: str) -> float:
    """Magnitude of x in unit (raises on a dimension mismatch)."""
    return float(q(x).to(unit).magnitude)


# ---- strict dimensional inputs ------------------------------------------------------------------
#
# An agent that passes a bare number for a dimensional input gets a silently wrong answer if the
# function guesses the unit system. Public functions therefore declare the dimension of each
# dimensional parameter with ``@strict(...)`` (or call ``require`` directly) and bare numbers are
# refused with an error that names the parameter. Dimensionless inputs (ratios, coefficients,
# counts) stay plain floats and are simply not listed.

class UnitsError(ValueError):
    """A dimensional input was given without units, or with units of the wrong dimension."""


# reference unit -> (human dimension name, example) ; looked up by dimensionality
_DIM_HINTS = [
    ("ft", "length", "6 ft"),
    ("ft**2", "area", "12 ft**2"),
    ("ft**3", "volume", "100 ft**3"),
    ("ft/s", "velocity", "3 ft/s"),
    ("cfs", "volumetric flow rate", "50 cfs' or '200 gpm"),
    ("ft**2/s", "flow per unit width (or diffusivity)", "10 ft**2/s"),
    ("in/hr", "velocity / intensity", "2.5 in/hr"),
    ("s", "time", "15 min"),
    ("psi", "pressure or stress", "50 psi' or '2000 psf"),
    ("lbf", "force", "10 kip"),
    ("lbf/ft", "force per unit length", "500 plf"),
    ("lbf/ft**3", "unit weight", "120 pcf_f' or '18.9 kN/m**3"),
    ("lb/ft**3", "density", "62.4 pcf' or '1000 kg/m**3"),
    ("lb", "mass", "100 lb"),
    ("lbf*ft", "moment / energy", "50 kip*ft"),
    ("degF", "temperature", "68 degF' or '20 degC"),
    ("W", "power", "10 hp' or '7.5 kW"),
    ("V", "voltage", "480 V"),
    ("A", "current", "100 A"),
    ("ohm", "impedance / resistance", "0.05 ohm"),
    ("ohm/ft", "resistance per length", "0.05 ohm/kft"),
    ("V*A", "apparent power", "500 kVA"),
    ("Pa*s", "dynamic viscosity", "1 cP"),
    ("m**2/s", "kinematic viscosity / diffusivity", "1e-6 m**2/s"),
    ("1/ft", "inverse length", "0.1 1/ft"),
    ("radian", "angle", "30 degree' or '0.52 radian"),
]
_DIM_TABLE: dict | None = None


def _dim_hint(ref) -> tuple[str, str]:
    global _DIM_TABLE
    if _DIM_TABLE is None:
        _DIM_TABLE = {}
        for u, nm, ex in _DIM_HINTS:
            _DIM_TABLE.setdefault(ureg(u).dimensionality, (nm, ex))
    d = ureg(ref).dimensionality if isinstance(ref, str) else Q_(1, ref).dimensionality
    return _DIM_TABLE.get(d, (f"quantity with units of {ref}", f"1 {ref}"))


def _is_temperature(ref) -> bool:
    return Q_(1, ref).dimensionality == ureg("degF").dimensionality


def _bare(x) -> bool:
    return isinstance(x, (_numbers.Real, _np.number)) and not isinstance(x, bool)


def require(x, ref, name: str, *, allow_none: bool = True):
    """Return ``x`` as a pint Quantity whose dimension matches ``ref`` (a unit string such as
    "ft", or a tuple of alternatives), or raise UnitsError naming ``name``.

    - strings ("6 ft") are parsed; Quantities are checked (not converted);
    - a bare int/float, numpy array or string without units is refused, because its unit system
      is ambiguous. The single exception is a bare 0 for a non-temperature quantity: zero is zero
      in every unit system, and it is returned as Q_(0, ref);
    - lists/tuples are checked element by element (same container type returned);
    - None passes through when allow_none.
    """
    refs = ref if isinstance(ref, tuple) else (ref,)
    if x is None:
        if allow_none:
            return None
        raise UnitsError(f"{name}: required")
    if isinstance(x, (list, tuple)):
        return type(x)(require(v, ref, f"{name}[{i}]", allow_none=allow_none) for i, v in enumerate(x))
    dimname, example = _dim_hint(refs[0])
    if _bare(x):
        if x == 0 and not any(_is_temperature(r) for r in refs):
            return Q_(0, refs[0])
        raise UnitsError(f"{name}: pass a {dimname} with units, e.g. '{example}' "
                         f"(got the bare number {x!r}; its unit system is ambiguous)")
    if isinstance(x, _np.ndarray):
        raise UnitsError(f"{name}: pass a {dimname} with units, e.g. Q_(array, 'ft') "
                         "(got a bare array; its unit system is ambiguous)")
    if isinstance(x, str):
        try:
            x = q(x)
        except pint.errors.PintError as e:
            raise UnitsError(f"{name}: cannot parse {x!r} as a {dimname}: {e}") from None
    if not isinstance(x, pint.Quantity):
        raise UnitsError(f"{name}: expected a {dimname} with units, e.g. '{example}', got {x!r}")
    for r in refs:
        if x.dimensionality == Q_(1, r).dimensionality:
            return x
    got = "no units" if x.dimensionless else f"units {x.units:~}"
    raise UnitsError(f"{name}: expected a {dimname} (e.g. '{example}'), got {x} ({got})")


def require_mag(x, unit: str, name: str) -> float:
    """require() then the float magnitude in ``unit`` (None passes through)."""
    v = require(x, unit, name)
    return None if v is None else float(v.to(unit).magnitude)


def strict(**spec):
    """Decorator: each named parameter must carry units of the given dimension (see require).

        @strict(D="ft", Q="cfs")
        def f(D, Q, n): ...

    Only arguments the caller actually passes are checked (defaults are trusted). Strings are
    parsed and a bare 0 becomes Q_(0, ref) before the call; everything else is passed unchanged.
    The wrapped function keeps its signature and docstring (inspect / api.describe see through it)
    and the unchecked original stays reachable as ``f.__wrapped__``."""

    def deco(fn):
        sig = _inspect.signature(fn)
        missing = set(spec) - set(sig.parameters)
        if missing:
            raise TypeError(f"strict(): {fn.__name__} has no parameter(s) {sorted(missing)}")

        @_functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                ba = sig.bind(*args, **kwargs)
            except TypeError:
                return fn(*args, **kwargs)  # let Python raise its own signature error
            for pname, ref in spec.items():
                if pname in ba.arguments:
                    ba.arguments[pname] = require(ba.arguments[pname], ref, pname)
            return fn(*ba.args, **ba.kwargs)

        wrapper.__strict_units__ = dict(spec)
        return wrapper

    return deco
