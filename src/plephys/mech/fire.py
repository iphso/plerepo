"""Fire-engineering correlations used to sanity-check fire models (FDS etc.).

- Characteristic fire diameter D* and the D*/dx mesh-resolution index (FDS User Guide; the
  U.S. NRC NUREG-1824 validation range is roughly D*/dx = 4 to 16, coarse to fine).
- Heskestad flame height and plume centreline temperature (SFPE Handbook, Ch. on fire plumes).
- ISO 834 standard fire curve.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, q

AMBIENT = {"rho": Q_(1.204, "kg/m**3"), "cp": Q_(1.005, "kJ/(kg*K)"), "T": Q_(293.15, "K"),
           "g": Q_(9.80665, "m/s**2")}


def d_star(Q, rho=AMBIENT["rho"], cp=AMBIENT["cp"], T=AMBIENT["T"], g=AMBIENT["g"]):
    """D* = (Q / (rho cp T sqrt(g)))^(2/5)."""
    x = (q(Q) / (q(rho) * q(cp) * q(T) * q(g) ** 0.5)).to("m**(5/2)")
    return Q_(x.magnitude ** 0.4, "m")


def mesh_resolution_index(Q, dx, **amb):
    """D*/dx. Returns the index and a coarse/medium/fine band (FDS guidance: 4 / 10 / 16)."""
    idx = float((d_star(Q, **amb) / q(dx)).to("dimensionless").magnitude)
    band = "below 4 (under-resolved)" if idx < 4 else "4-10 (coarse-moderate)" if idx < 10 else \
        "10-16 (fine)" if idx <= 16 else "above 16 (very fine)"
    return {"index": idx, "band": band}


def heskestad_flame_height(Q, D):
    """L = 0.235 Q^(2/5) - 1.02 D  (Q in kW, D in m -> L in m)."""
    return Q_(0.235 * mag(Q, "kW") ** 0.4 - 1.02 * mag(D, "m"), "m")


def heskestad_virtual_origin(Q, D):
    return Q_(0.083 * mag(Q, "kW") ** 0.4 - 1.02 * mag(D, "m"), "m")


def heskestad_plume_dT(Qc, z, D, rho=AMBIENT["rho"], cp=AMBIENT["cp"], T=AMBIENT["T"], g=AMBIENT["g"]):
    """Centreline excess temperature above the flame:
    dT0 = 9.1 (T / (g cp^2 rho^2))^(1/3) Qc^(2/3) (z - z0)^(-5/3). Valid above the flame tip."""
    z0 = mag(heskestad_virtual_origin(Qc, D), "m")
    # Evaluate in SI magnitudes: fractional exponents leave float residue in pint's dimensions.
    coef = (mag(T, "K") / (mag(g, "m/s**2") * mag(cp, "J/(kg*K)") ** 2 * mag(rho, "kg/m**3") ** 2)) ** (1 / 3)
    dz = mag(z, "m") - z0
    if dz <= 0:
        raise ValueError("z must be above the virtual origin")
    return Q_(9.1 * coef * mag(Qc, "W") ** (2 / 3) * dz ** (-5 / 3), "K")


def iso834(t):
    """ISO 834 standard fire: T = 20 + 345 log10(8 t + 1), t in minutes -> degC."""
    return Q_(20 + 345 * math.log10(8 * mag(t, "min") + 1), "degC")
