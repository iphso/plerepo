"""Grid-convergence study: observed order, Richardson extrapolation and GCI.

Procedure of Celik, Ghia, Roache, Freitas, Coleman & Raad (2008), "Procedure for Estimation and
Reporting of Uncertainty Due to Discretization in CFD Applications", J. Fluids Eng. 130(7)
078001 -- the Roache (1994/1998) GCI as adopted by ASME V&V 20. Grid 1 is the FINEST.
- Step 1: h = (V_total / N)^(1/3) in 3-D, (A_total / N)^(1/2) in 2-D (eqs. 1-2).
- Step 3: p = |ln|e32/e21| + q(p)| / ln r21, q(p) = ln((r21^p - s)/(r32^p - s)),
  s = sign(e32/e21) (eqs. 3a-c), solved by fixed-point iteration; e32/e21 < 0 = oscillatory.
- Step 4: phi_ext21 = (r21^p phi1 - phi2)/(r21^p - 1) (eq. 4).
- Step 5: e_a21 = |(phi1 - phi2)/phi1|, e_ext21 = |(phi_ext - phi1)/phi_ext|,
  GCI_fine21 = 1.25 e_a21 / (r21^p - 1) (eqs. 5-7). Celik recommends r > 1.3.
Validated against Celik et al. (2008) Table 1, all three columns (monotonic, p < 1, oscillatory).
Convergence-ratio classification R = e21/e32 (Stern, Wilson, Coleman & Paterson 2001, J. Fluids
Eng. 123:793): 0<R<1 monotonic convergence, -1<R<0 oscillatory convergence, R>1 monotonic
divergence, R<-1 oscillatory divergence. For oscillatory convergence Stern et al. bound the
uncertainty by half the solution range, U = (S_max - S_min)/2, reported alongside the GCI.
Two-grid GCI (Roache 1998): formal order p and Fs = 3.0.
"""

from __future__ import annotations

import math

import numpy as np
import pint

from ..units import Q_, q


def _split(vals):
    """Return float magnitudes and the unit (or None) of a sequence that may hold quantities."""
    vals = list(vals)
    if any(isinstance(v, (pint.Quantity, str)) for v in vals):
        qs = [q(v) for v in vals]
        u = qs[0].units
        return [float(x.to(u).magnitude) for x in qs], u
    return [float(v) for v in vals], None


def _unit(x, u):
    return x if u is None or x is None or (isinstance(x, float) and math.isnan(x)) else Q_(x, u)


def representative_cell_size(N, total=None, dim=3):
    """Celik eq. 1/2: h = (total / N)^(1/dim); total = domain volume (3-D) or area (2-D).
    Without total, returns the relative size N^(-1/dim) (enough for refinement ratios)."""
    if total is None:
        return float(N) ** (-1.0 / dim)
    t = q(total)
    ref = "m**3" if dim == 3 else "m**2" if dim == 2 else "m"
    return Q_((t.to(ref).magnitude / float(N)) ** (1.0 / dim), "m")


def convergence_ratio(phi):
    """Stern et al. (2001) R = (phi2 - phi1)/(phi3 - phi2), grid 1 finest, and its class."""
    (f1, f2, f3), _ = _split(phi)
    e21, e32 = f2 - f1, f3 - f2
    if e32 == 0:
        return {"R": float("nan"), "class": "indeterminate (e32 = 0)"}
    R = e21 / e32
    cls = ("monotonic convergence" if 0 < R < 1 else "oscillatory convergence" if -1 < R < 0
           else "monotonic divergence" if R >= 1 else "oscillatory divergence" if R <= -1
           else "exact (e21 = 0)")
    return {"R": R, "class": cls}


def gci_three_grid(h, phi, Fs=1.25, tol=1e-10, max_iter=200, p_formal=None):
    """Celik et al. (2008) three-grid GCI. h = (h1, h2, h3) representative cell sizes, fine ->
    coarse (floats or length quantities); phi = solutions on them (floats or quantities).

    For 3-D grids h can be (cell volume)^(1/3) or (total volume / N)^(1/3); for a local field
    variable in a refined zone, use the LOCAL cell size. Returns observed order p, extrapolated
    value, relative errors, fine- and medium-grid GCI (fractions), convergence class (Celik sign
    test and Stern R), the Stern oscillatory bound U = (max - min)/2, and -- if p_formal is given
    -- p/p_formal as the asymptotic-range indicator.
    Note: 'asymptotic_ratio' (|e32|/(r32^p-1))/(r21^p|e21|/(r21^p-1)) is identically 1 for
    monotonic data once p is solved (kept for continuity); judge asymptotic range from p vs
    p_formal instead.
    """
    (h1, h2, h3), _ = _split(h)
    (f1, f2, f3), u = _split(phi)
    if not (h1 < h2 < h3):
        raise ValueError("need h1 < h2 < h3 (grid 1 finest)")
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    cr = convergence_ratio((f1, f2, f3))
    spread = 0.5 * (max(f1, f2, f3) - min(f1, f2, f3))
    if e21 == 0 or e32 == 0:
        return {"p": float("nan"), "converged": "exact" if e21 == e32 == 0 else "indeterminate",
                "phi_ext": _unit(f1, u), "gci_fine": 0.0 if e21 == 0 else float("nan"),
                "R": cr["R"], "convergence_class": cr["class"],
                "oscillation_bound": _unit(spread, u)}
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
    phi_ext32 = (r32**p * f2 - f3) / (r32**p - 1)
    ea21 = abs((f1 - f2) / f1)
    eext21 = abs((phi_ext - f1) / phi_ext) if phi_ext != 0 else float("nan")
    gci21 = Fs * ea21 / (r21**p - 1)
    ea32 = abs((f2 - f3) / f2)
    gci32 = Fs * ea32 / (r32**p - 1)
    out = {
        "p": p, "r21": r21, "r32": r32,
        "converged": "monotonic" if s > 0 else "oscillatory",
        "phi_ext": _unit(phi_ext, u), "phi_ext32": _unit(phi_ext32, u),
        "ea21": ea21, "eext21": eext21,
        "gci_fine": gci21, "gci_medium": gci32,
        "gci_fine_abs": _unit(gci21 * abs(f1), u),
        "asymptotic_ratio": (abs(e32) / (r32**p - 1)) / (r21**p * abs(e21) / (r21**p - 1)),
        "R": cr["R"], "convergence_class": cr["class"],
        "oscillation_bound": _unit(spread, u),
        "Fs": Fs,
    }
    notes = []
    if min(r21, r32) < 1.3:
        notes.append("refinement ratio below 1.3 (Celik et al. recommend r > 1.3)")
    if s < 0:
        notes.append("oscillatory convergence (e32/e21 < 0): report it; GCI is less reliable, "
                     "Stern et al. bound U = half the solution range is given as "
                     "'oscillation_bound'")
    if "divergence" in cr["class"]:
        notes.append("solutions diverge with refinement: no grid-converged estimate")
    if p_formal is not None:
        out["p_over_p_formal"] = p / float(p_formal)
        if not 0.5 <= p / float(p_formal) <= 2.0:
            notes.append("observed order far from formal order: grids likely not in the "
                         "asymptotic range")
    out["notes"] = notes
    return out


def gci_from_cell_counts(N, phi, dim=3, Fs=1.25, p_formal=None):
    """Three-grid GCI from total cell counts (N1 > N2 > N3, finest first) on the same domain:
    h_i proportional to N_i^(-1/dim) (Celik eq. 1/2). Reproduces Celik Table 1 with dim = 2."""
    hs = [representative_cell_size(n, dim=dim) for n in N]
    return gci_three_grid(hs, phi, Fs=Fs, p_formal=p_formal)


def richardson_extrapolation(phi_fine, phi_coarse, r, p):
    """phi_ext = phi1 + (phi1 - phi2)/(r^p - 1) (Richardson; Celik eq. 4). Quantities allowed."""
    (f1, f2), u = _split((phi_fine, phi_coarse))
    rp = float(r) ** float(p)
    return _unit(f1 + (f1 - f2) / (rp - 1), u)


def observed_order(phi, r):
    """Observed order for a CONSTANT refinement ratio r: p = ln((phi3 - phi2)/(phi2 - phi1))/ln r
    (grid 1 finest). Returns nan for oscillatory or non-convergent data."""
    (f1, f2, f3), _ = _split(phi)
    x = (f3 - f2) / (f2 - f1) if f2 != f1 else float("nan")
    return math.log(x) / math.log(float(r)) if x > 0 else float("nan")


def gci_two_grid(phi_fine, phi_coarse, r, p, Fs=3.0):
    """Two-grid GCI (Roache 1998): GCI = Fs |(phi1 - phi2)/phi1| / (r^p - 1) with the FORMAL order
    p and Fs = 3 (no observed order available). Returns fractional and absolute GCI."""
    (f1, f2), u = _split((phi_fine, phi_coarse))
    ea = abs((f1 - f2) / f1)
    g = float(Fs) * ea / (float(r) ** float(p) - 1)
    return {"gci_fine": g, "gci_fine_abs": _unit(g * abs(f1), u), "ea21": ea,
            "phi_ext": richardson_extrapolation(f1, f2, r, p), "Fs": Fs}


def gci_profile(h, phi_profiles, Fs=1.25):
    """Celik et al. (2008) error bars for a profile: local p at every point, the global average
    p_ave (used for every point's GCI), % of points with oscillatory convergence, and per-point
    fine-grid GCI (fraction and absolute). phi_profiles = (phi1[], phi2[], phi3[]) fine->coarse."""
    (h1, h2, h3), _ = _split(h)
    P = np.asarray(phi_profiles, float)
    if P.shape[0] != 3:
        raise ValueError("phi_profiles must be 3 x n_points")
    ps, osc = [], 0
    for j in range(P.shape[1]):
        r = gci_three_grid((h1, h2, h3), P[:, j], Fs=Fs)
        if r["converged"] == "oscillatory":
            osc += 1
        if not math.isnan(r["p"]):
            ps.append(r["p"])
    pave = float(np.mean(ps))
    r21 = h2 / h1
    f1, f2 = P[0], P[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ea = np.abs((f1 - f2) / f1)
    g = Fs * ea / (r21**pave - 1)
    return {"p_local": ps, "p_ave": pave, "pct_oscillatory": 100 * osc / P.shape[1],
            "gci_fine": g.tolist(), "gci_fine_abs": (g * np.abs(f1)).tolist()}
