"""Grid-convergence study: observed order, Richardson extrapolation and GCI.

Procedure of Celik et al. (2008), "Procedure for Estimation and Reporting of Uncertainty Due to
Discretization in CFD Applications", J. Fluids Eng. 130(7) -- the ASME V&V 20 / Roache method.
Grid 1 is the FINEST. Handles non-constant refinement ratios and flags oscillatory convergence.
"""

from __future__ import annotations

import math


def gci_three_grid(h, phi, Fs=1.25, tol=1e-10, max_iter=200):
    """h = (h1, h2, h3) representative cell sizes, fine -> coarse; phi = solutions on them.

    For 3-D grids h can be (cell volume)^(1/3) or (total volume / N)^(1/3).
    Returns observed order p, extrapolated value, relative errors, fine-grid GCI, and the
    asymptotic-range ratio (~1 means in the asymptotic range).
    """
    h1, h2, h3 = map(float, h)
    f1, f2, f3 = map(float, phi)
    if not (h1 < h2 < h3):
        raise ValueError("need h1 < h2 < h3 (grid 1 finest)")
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0:
        return {"p": float("nan"), "converged": "exact" if e21 == e32 == 0 else "indeterminate",
                "phi_ext": f1, "gci_fine": 0.0 if e21 == 0 else float("nan")}
    ratio = e32 / e21
    s = 1.0 if ratio > 0 else -1.0
    p = abs(math.log(abs(ratio))) / math.log(r21)
    for _ in range(max_iter):
        qp = math.log((r21**p - s) / (r32**p - s))
        p_new = abs(math.log(abs(ratio)) + qp) / math.log(r21)
        if abs(p_new - p) < tol:
            p = p_new
            break
        p = p_new
    phi_ext = (r21**p * f1 - f2) / (r21**p - 1)
    ea21 = abs((f1 - f2) / f1)
    eext21 = abs((phi_ext - f1) / phi_ext) if phi_ext != 0 else float("nan")
    gci21 = Fs * ea21 / (r21**p - 1)
    ea32 = abs((f2 - f3) / f2)
    gci32 = Fs * ea32 / (r32**p - 1)
    return {
        "p": p, "r21": r21, "r32": r32,
        "converged": "monotonic" if s > 0 else "oscillatory",
        "phi_ext": phi_ext, "ea21": ea21, "eext21": eext21,
        "gci_fine": gci21, "gci_medium": gci32,
        # |e32|/(r32^p - 1) vs r21^p |e21|/(r21^p - 1): equals 1 in the asymptotic range. Uses
        # absolute errors; the relative-error form GCI32/(r^p GCI21) is biased by phi1/phi2.
        "asymptotic_ratio": (abs(e32) / (r32**p - 1)) / (r21**p * abs(e21) / (r21**p - 1)),
    }
