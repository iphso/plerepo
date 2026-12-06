"""Forced/natural convection correlations (ported from StoneLab wall_transfer, cross-checked
against the `ht` library).

- Internal flow: laminar Nu = 3.66 (const T) / 4.36 (const q); turbulent Gnielinski (1976),
  valid 3000 < Re < 5e6, 0.5 < Pr < 2000, with Petukhov friction factor.
- Dittus-Boelter as the independent second method (Re > 1e4, 0.6 < Pr < 160).
- LMTD and effectiveness-NTU for heat exchangers.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, q


def petukhov_f(Re: float) -> float:
    return (0.790 * math.log(Re) - 1.64) ** -2


def nusselt_internal(Re, Pr, *, method="gnielinski", heating=True, bc="T") -> float:
    Re, Pr = float(q(Re).to("").magnitude), float(q(Pr).to("").magnitude)
    if Re < 2300:
        return 3.66 if bc == "T" else 4.36
    if method == "gnielinski":
        if Re < 3000:
            raise ValueError("transitional flow (2300-3000): correlations unreliable; bracket it")
        f = petukhov_f(Re)
        return (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * math.sqrt(f / 8) * (Pr ** (2 / 3) - 1))
    if method == "dittus_boelter":
        return 0.023 * Re ** 0.8 * Pr ** (0.4 if heating else 0.3)
    raise ValueError(method)


def h_from_nu(Nu, k, D) -> "Q_":
    return (Nu * q(k) / q(D)).to("W/(m**2*K)")


def lmtd(dT1, dT2) -> "Q_":
    a, b = mag(dT1, "delta_degC"), mag(dT2, "delta_degC")
    if a <= 0 or b <= 0:
        raise ValueError("temperature cross: LMTD undefined")
    val = a if abs(a - b) < 1e-9 else (a - b) / math.log(a / b)
    return Q_(val, "delta_degC")


def effectiveness_ntu(NTU, Cr, arrangement="counterflow") -> float:
    n, c = float(NTU), float(Cr)
    if arrangement == "counterflow":
        if abs(c - 1) < 1e-9:
            return n / (1 + n)
        return (1 - math.exp(-n * (1 - c))) / (1 - c * math.exp(-n * (1 - c)))
    if arrangement == "parallel":
        return (1 - math.exp(-n * (1 + c))) / (1 + c)
    raise ValueError(arrangement)
