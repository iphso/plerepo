"""Validation of a simulation against experiment: ASME V&V 20-2009 (R2016), "Standard for
Verification and Validation in Computational Fluid Dynamics and Heat Transfer".

- Comparison error E = S - D (simulation minus experimental value), V&V 20 Sec. 2:
  E = delta_model + delta_input + delta_num - delta_D.
- Validation standard uncertainty u_val = sqrt(u_num^2 + u_input^2 + u_D^2) (inputs assumed
  independent / uncorrelated).
- The model error lies in delta_model in [E - k u_val, E + k u_val]; k = 2 gives ~95 % coverage
  if the error distribution is ~Gaussian; k is an input (the project's procedure governs).
- Reporting language follows V&V 20: if |E| >> u_val, delta_model ~ E (the model
  error is resolved and its sign known); if |E| <= k u_val, the model error is within the
  'noise level' of the validation and cannot be distinguished from zero at that coverage. The
  result is a statement about delta_model at the validation point(s) only; it is NOT a pass/fail
  unless the project supplies an acceptance criterion (an input here).
- u_num from a GCI: V&V 20 treats the Fs = 1.25 GCI as an expanded (~95 %) uncertainty; the
  standard uncertainty u_num = U_GCI / k_num.  Coverage factor per V&V 20 as summarized by
  NIST IR 8298 (Yeo 2020, Eq. 18, citing ASME 2009): k = 2 for a Gaussian error distribution
  centred on the fine-grid solution, 1.1-1.15 for the "roughly shifted Gaussian" that the
  GCI implies.  Default 1.15 here (the upper end -> the smaller, less conservative u_num of the
  two shifted values; pass k_num=1.1 or 2 explicitly if the project's procedure says so).
  The V&V 20 text itself was not read.
"""

from __future__ import annotations

import math

import pint

from ..units import Q_, q


def _mag(x, u):
    if x is None:
        return 0.0
    if isinstance(x, (pint.Quantity, str)):
        return float(q(x).to(u).magnitude)
    if u is not None and x != 0:
        raise ValueError("S and D carry units: give the uncertainties with units too")
    return float(x)


def vv20_validation(S, D, u_num=None, u_input=None, u_D=None, k=2.0, acceptance=None,
                    acceptance_rel=None):
    """ASME V&V 20 validation comparison at one set-point.

    S simulation result, D experimental value (same dimension; quantities or floats); u_num,
    u_input, u_D standard uncertainties (numerical, input-parameter propagation, experimental).
    k coverage factor for the model-error interval (default 2). Optional project acceptance
    criterion on |E|: ``acceptance`` (absolute, e.g. '5 min') and/or ``acceptance_rel``
    (fraction of |D|, e.g. 0.10).
    Returns E, E as % of D, u_val, U_val = k u_val, the interval for delta_model, whether |E|
    exceeds U_val, acceptance result, the range of S that would have met the acceptance
    criterion, and V&V 20 reporting sentences.
    """
    unit = q(D).units if isinstance(D, (pint.Quantity, str)) else None
    s, d = _mag(S, unit), _mag(D, unit)
    un, ui, ud = (_mag(x, unit) for x in (u_num, u_input, u_D))
    E = s - d
    uval = math.sqrt(un**2 + ui**2 + ud**2)
    U = float(k) * uval
    lo, hi = E - U, E + U
    out = {"E": _u(E, unit), "E_pct_of_D": 100 * E / d if d else float("nan"),
           "u_val": _u(uval, unit), "U_val": _u(U, unit), "k": float(k),
           "delta_model_interval": (_u(lo, unit), _u(hi, unit)),
           "error_exceeds_uncertainty": abs(E) > U,
           "components": {"u_num": _u(un, unit), "u_input": _u(ui, unit), "u_D": _u(ud, unit)}}
    if uval > 0:
        out["E_over_u_val"] = E / uval
    sign = "over-predicts" if E > 0 else "under-predicts" if E < 0 else "matches"
    if abs(E) > U:
        stmt = (f"|E| = {abs(E):.4g} exceeds k u_val = {U:.4g} (k = {k:g}): the model error is "
                f"resolved; delta_model lies in [{lo:.4g}, {hi:.4g}] and the model {sign} the "
                "experiment at this validation point.")
    else:
        stmt = (f"|E| = {abs(E):.4g} is within k u_val = {U:.4g} (k = {k:g}): delta_model lies in "
                f"[{lo:.4g}, {hi:.4g}], which includes zero; the model error cannot be "
                "distinguished from the validation uncertainty (noise level) at this coverage.")
    out["statement"] = stmt + (f" Units: {unit:~}." if unit is not None else "")
    tol = []
    if acceptance is not None:
        tol.append(_mag(acceptance, unit))
    if acceptance_rel is not None:
        tol.append(float(acceptance_rel) * abs(d))
    if tol:
        a = min(tol)
        out["acceptance_abs"] = _u(a, unit)
        out["meets_acceptance"] = abs(E) <= a
        out["S_range_meeting_acceptance"] = (_u(d - a, unit), _u(d + a, unit))
        out["margin_to_acceptance"] = _u(a - abs(E), unit)
        out["acceptance_vs_uncertainty"] = (
            "acceptance band is narrower than U_val: the comparison cannot demonstrate "
            "acceptance with this uncertainty" if a < U else "acceptance band exceeds U_val")
    return out


def _u(x, unit):
    return x if unit is None else Q_(x, unit)


def u_num_from_gci(gci, phi=None, k_num=1.15):
    """Standard numerical uncertainty from a GCI: u_num = GCI_abs / k_num.
    gci: fractional GCI (with phi, the fine-grid value, to make it absolute) or an absolute GCI
    quantity. k_num = 1.15 default (V&V 20, Fs = 1.25, shifted-Gaussian: 1.1-1.15; Gaussian
    centred on the fine grid: 2 - NIST IR 8298 Eq. 18). Input."""
    if phi is not None:
        g = float(gci) * abs(q(phi)) if isinstance(phi, (pint.Quantity, str)) else float(gci) * abs(float(phi))
    else:
        g = gci
    return g / float(k_num)


def combine_uncertainties(*u):
    """Root-sum-square of independent standard uncertainties (quantities or floats)."""
    vals = [x for x in u if x is not None]
    if not vals:
        return 0.0
    if isinstance(vals[0], (pint.Quantity, str)):
        un = q(vals[0]).units
        return Q_(math.sqrt(sum(float(q(x).to(un).magnitude) ** 2 for x in vals)), un)
    return math.sqrt(sum(float(x) ** 2 for x in vals))
