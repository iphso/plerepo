"""Shared helpers for plephys.geom: coordinate-unit handling.

Coordinates (points, polygons, boxes) are passed as plain numbers together with an explicit
``unit`` string naming their length unit ("m", "mm", "ft", "survey_foot"), because a list of
coordinates cannot carry units element by element in JSON. Scalar lengths (clearances, widths,
buffers) are pint quantities checked with ``require``.
"""

from __future__ import annotations

from ..units import Q_, UnitsError, require, ureg

_LEN = ureg("m").dimensionality


def length_unit(unit) -> str:
    """Validate a length-unit string ("m", "mm", "ft", ...) and return it."""
    if not isinstance(unit, str) or not unit.strip():
        raise UnitsError(f"unit: name the coordinate length unit, e.g. 'm', 'mm' or 'ft' (got {unit!r})")
    try:
        d = Q_(1, unit).dimensionality
    except Exception as e:  # noqa: BLE001
        raise UnitsError(f"unit: cannot parse {unit!r} as a length unit: {e}") from None
    if d != _LEN:
        raise UnitsError(f"unit: {unit!r} is not a length unit")
    return unit


def L(x, unit: str, name: str) -> float:
    """A length quantity (or '3 ft' string) as a float in the coordinate unit ``unit``."""
    v = require(x, "m", name, allow_none=False)
    return float(v.to(unit).magnitude)


def Lopt(x, unit: str, name: str):
    return None if x is None else L(x, unit, name)
