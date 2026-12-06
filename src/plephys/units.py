"""One shared unit registry with the engineering units pint lacks.

Every quantity in plephys is a pint Quantity from this registry. Mixing registries raises, so
always import ``ureg`` / ``Q_`` from here.

Traps this module closes:
- pint's ``mil`` is an ANGLE (milliradian). Use ``thou`` (0.001 in) for length and ``kcmil`` for
  conductor area. ``q()`` refuses the bare string "mil".
- pint has no psf/pcf/plf/ksf/inch of water. They are defined below.
"""

from __future__ import annotations

import re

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
