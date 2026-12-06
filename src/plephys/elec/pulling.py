"""Cable pulling: tension, sidewall bearing pressure, weight correction, jam ratio.

References: IEEE 1185-2019; AEIC CG5; Southwire Power Cable Manual ch. 5.
Conventions: w is the total weight per length of all cables in the pull; mu the coefficient of
friction (lubricated PVC ~0.35, steel ~0.35-0.5). Every length, force, weight and ANGLE must
carry units ("90 degree", "0.1 radian"): a bare angle could be degrees or radians and is
refused (UnitsError; a bare 0 is accepted). mu, Wc, n are plain floats; area_cmil is in circular
mils by name.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, require, strict


@strict(d_cable="in", D_conduit="in")
def weight_correction(d_cable, D_conduit, n=3, config="triangular") -> float:
    """Wc for 3 single conductors: triangular 1/sqrt(1-(d/(D-d))^2); cradled 1+4/3(d/(D-d))^2.
    n=1 -> 1.0."""
    if n == 1:
        return 1.0
    x = mag(d_cable, "in") / (mag(D_conduit, "in") - mag(d_cable, "in"))
    if config == "triangular":
        return 1 / math.sqrt(1 - x * x)
    if config == "cradled":
        return 1 + 4 / 3 * x * x
    raise ValueError(config)


@strict(D_conduit="in", d_cable="in")
def jam_ratio(D_conduit, d_cable, bend_factor=1.05) -> dict:
    """Jam risk for 3 cables when 2.8 <= 1.05 D/d <= 3.2 (IEEE 1185)."""
    r = bend_factor * mag(D_conduit, "in") / mag(d_cable, "in")
    return {"ratio": r, "jam_risk": 2.8 <= r <= 3.2}


@strict(T_in="lbf", w="lbf/ft", L="ft", incline="radian")
def straight(T_in, w, L, mu, Wc=1.0, incline=0.0) -> "Q_":
    """Straight section; incline (an angle) positive = pulling uphill."""
    inc = mag(incline, "radian") if hasattr(incline, "units") else 0.0  # default 0
    t = mag(T_in, "lbf") + mag(w, "lbf/ft") * mag(L, "ft") * (
        math.sin(inc) + mu * Wc * math.cos(inc))
    return Q_(max(t, 0.0), "lbf")


@strict(T_in="lbf", angle="radian")
def bend(T_in, angle, mu, Wc=1.0) -> "Q_":
    """Horizontal bend, capstan form: T_out = T_in e^(Wc mu theta) (weight term neglected)."""
    th = mag(angle, "radian")
    return Q_(mag(T_in, "lbf") * math.exp(Wc * mu * th), "lbf")


@strict(T_out="lbf", R_bend="ft")
def sidewall_pressure(T_out, R_bend, n=3, config="triangular", Wc=None) -> "Q_":
    """SWBP in lb/ft (IEEE 1185): single cable T/R; three triangular Wc T/(2R);
    three cradled (3Wc-2) T/(3R)."""
    t, r = mag(T_out, "lbf"), mag(R_bend, "ft")
    if n == 1:
        return Q_(t / r, "lbf/ft")
    if Wc is None:
        raise ValueError("pass Wc for multi-cable pulls")
    if config == "triangular":
        return Q_(Wc * t / (2 * r), "lbf/ft")
    return Q_((3 * Wc - 2) / 3 * t / r, "lbf/ft")


def max_tension_conductor(area_cmil, n_conductors, k=0.008) -> "Q_":
    """Pulling-eye limit on conductors: T = k * cmil * n; k = 0.008 lb/cmil for copper and
    hard aluminum, 0.006 for annealed aluminum. Use the manufacturer's value when given."""
    return Q_(k * float(area_cmil) * n_conductors, "lbf")


@strict(w="lbf/ft", T0="lbf")
def pull(sections, w, mu, Wc=1.0, T0=0.0) -> list[dict]:
    """Run a pull. sections: list of ("straight", L[, incline]) or ("bend", angle, R), every value
    with units (angles as "90 degree"); T0 the tension entering the first section.
    Returns cumulative tension and sidewall pressure per section (to check both directions,
    call again with the list reversed)."""
    T = T0 if hasattr(T0, "units") else Q_(0.0, "lbf")  # default 0
    out = []
    for s in sections:
        if s[0] == "straight":
            T = straight(T, w, s[1], mu, Wc, s[2] if len(s) > 2 else 0.0)
            out.append({"kind": "straight", "T": T})
        else:
            T = bend(T, s[1], mu, Wc)
            out.append({"kind": "bend", "T": T, "R": require(s[2], "ft", "bend R", allow_none=False)})
    return out
