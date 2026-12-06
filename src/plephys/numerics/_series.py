"""Private helpers: turn quantity time series into float arrays with strict units."""

from __future__ import annotations

import numpy as np
import pint

from ..units import Q_, UnitsError, q, require


def series(x, unit: str, name: str) -> np.ndarray:
    """Quantity array / list of quantities (or unit strings) -> float ndarray in ``unit``.
    Bare numbers / arrays raise UnitsError (unit system ambiguous)."""
    if x is None:
        return None
    if isinstance(x, pint.Quantity):
        require(x, unit, name)
        return np.asarray(x.to(unit).magnitude, dtype=float)
    if isinstance(x, (list, tuple)):
        if len(x) and all(isinstance(v, (list, tuple)) for v in x):  # 2-D list of quantities
            return np.array([series(v, unit, f"{name}[{i}]") for i, v in enumerate(x)])
        vals = require(list(x), unit, name, allow_none=False)
        return np.array([q(v).to(unit).magnitude for v in vals], dtype=float)
    require(x, unit, name)  # raises with a helpful message for bare arrays / numbers
    raise UnitsError(f"{name}: expected a quantity array")


def delta_K(x, name: str) -> float:
    """A temperature DIFFERENCE in kelvin. Accepts K, delta_degC, delta_degF; an absolute degC /
    degF value is read as a difference (250 degF limit-rise -> 250 delta_degF)."""
    x = require(x, "K", name, allow_none=False)
    u = str(x.units)
    if u in ("degree_Celsius", "degree_Fahrenheit"):
        x = Q_(x.magnitude, "delta_" + u)
    return float(x.to("K").magnitude)
