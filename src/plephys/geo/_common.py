"""Shared helpers for the geotechnical modules (internal).

Internal working units are US customary: ft, lbf, psf, pcf (lbf/ft^3). Every public function takes
pint quantities (any consistent unit) and returns pint quantities.
"""

from __future__ import annotations

import math

from ..units import Q_, q, require, ureg

GAMMA_W_PCF = 62.4  # unit weight of water used by US geotechnical practice (lbf/ft^3)


def _zero(x) -> bool:
    return isinstance(x, (int, float)) and x == 0


def ft(x) -> float:
    return 0.0 if _zero(x) else float(q(x).to("ft").magnitude)


def psf(x) -> float:
    """Stress in psf. A bare 0 is accepted (zero in any unit); other bare numbers raise."""
    return 0.0 if _zero(x) else float(q(x).to("psf").magnitude)


def lbf(x) -> float:
    return 0.0 if _zero(x) else float(q(x).to("lbf").magnitude)


def uw(x) -> float:
    """Unit weight in lbf/ft^3. Accepts force/volume (pcf_f, kN/m^3) or a mass density (pcf,
    kg/m^3), which is multiplied by standard gravity."""
    x = q(x)
    if x.dimensionality == ureg("lbf/ft**3").dimensionality:
        return float(x.to("lbf/ft**3").magnitude)
    if x.dimensionality == ureg("lb/ft**3").dimensionality:
        return float((x * ureg.gravity).to("lbf/ft**3").magnitude)
    raise ValueError(f"not a unit weight or density: {x}")


UW = ("lbf/ft**3", "lb/ft**3")  # unit weight, or a mass density (x g)
_LAYER_DIMS = {"thickness": "ft", "gamma": UW, "gamma_sat": UW, "c": "psf", "su": "psf",
               "E": "psf", "Es": "psf", "cv": "ft**2/s", "sigma_p": "psf"}


def check_layers(layers, name="layers"):
    """Validate the dimensional entries of a list of layer dicts (thickness, gamma, gamma_sat, c,
    ...) so a bare number fails with the layer and key named. Returns new dicts (strings parsed)."""
    out = []
    for i, L in enumerate(layers):
        out.append({k: require(v, _LAYER_DIMS[k], f"{name}[{i}].{k}") if k in _LAYER_DIMS else v
                    for k, v in L.items()})
    return out


def deg(x) -> float:
    """Angle in degrees. Bare numbers are taken as degrees (geotechnical convention)."""
    if isinstance(x, (int, float)):
        return float(x)
    x = q(x)
    if x.dimensionless and str(x.units) in ("dimensionless", ""):
        return float(x.magnitude)
    return float(x.to("degree").magnitude)


def rad(x) -> float:
    return math.radians(deg(x))


def P(v, unit):
    return Q_(v, unit)
