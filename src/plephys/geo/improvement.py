"""Aggregate-column ground improvement (rammed aggregate piers / stone columns) under footings.

FHWA GEC 13 (FHWA-NHI-16-027, Ground Modification Methods Vol. I), Ch. 5:
- area replacement ratio a_s = R_a = A_column / A_tributary (Eq. 5-1); unit cell for a square grid
  of spacing s: A = s^2; triangular grid: A = (sqrt(3)/2) s^2.
- stress split (equal strain), stress concentration n = sigma_column / sigma_soil (Eq. 5-2):
  sigma_soil = q / [1 + (n - 1) a_s] (Eq. 5-4); sigma_column = n q / [1 + (n - 1) a_s] (Eq. 5-5).
- Rammed aggregate pier two-layer settlement (Sec. 4.2.3): s_tot = s_uz + s_lz (Eq. 5-11);
  top-of-pier stress q_g = q n_s / (n_s R_a - R_a + 1) (Eq. 5-12); s_uz = q_g / k_g (Eq. 5-13,
  k_g = pier stiffness modulus, force/length^3); lower zone by Eq. 5-14 (elastic, dq H / E) or
  Eq. 5-15 (consolidation) with the stress at depth from Boussinesq / Westergaard / 2:1.
The stress concentration ratio, stiffness modulus and limits (max top-of-pier stress, min/max
treatment depth, minimum clear spacing) are project inputs (GEC 13 gives n_s = 4-45 measured
under rigid footings; vendor test values for k_g).
Units: d, spacing, areas, stresses and k_g must carry units (bare numbers raise UnitsError);
R_a and n_s are plain floats.
"""

from __future__ import annotations

import math

from ..units import Q_, q, strict
from ._common import ft, psf


@strict(d="ft", spacing="ft", footing_area="ft**2")
def replacement_ratio(d, spacing=None, grid="square", n_piers=None, footing_area=None) -> dict:
    """R_a either from a regular grid (spacing, grid 'square'|'triangular') or from a count of
    piers under a footing area: R_a = n pi d^2/4 / A."""
    dd = ft(d)
    Ac = math.pi * dd * dd / 4
    if n_piers is not None:
        A = float(q(footing_area).to("ft**2").magnitude)
        return {"Ra": n_piers * Ac / A, "A_pier": Q_(Ac, "ft**2"), "A_trib": Q_(A / n_piers, "ft**2")}
    s = ft(spacing)
    A = s * s if grid == "square" else math.sqrt(3) / 2 * s * s
    return {"Ra": Ac / A, "A_pier": Q_(Ac, "ft**2"), "A_trib": Q_(A, "ft**2"), "grid": grid}


@strict(d="ft", min_clear="ft")
def max_replacement_ratio(d, min_clear, grid="triangular") -> dict:
    """Largest R_a a regular grid can reach with centre spacing s = d + clear:
    square pi d^2 / (4 s^2) ; triangular pi d^2 / (2 sqrt(3) s^2)."""
    dd = ft(d)
    s = dd + ft(min_clear)
    if grid == "square":
        Ra = math.pi * dd * dd / (4 * s * s)
    else:
        Ra = math.pi * dd * dd / (2 * math.sqrt(3) * s * s)
    return {"Ra_max": Ra, "spacing": Q_(s, "ft"), "grid": grid}


@strict(d="ft", footing_area="ft**2")
def piers_for_ratio(Ra_target, d, footing_area) -> int:
    """Whole number of piers to reach at least R_a under a footing area (round up)."""
    A = float(q(footing_area).to("ft**2").magnitude)
    Ac = math.pi * ft(d) ** 2 / 4
    return math.ceil(float(Ra_target) * A / Ac - 1e-9)


@strict(q_avg="psf")
def stress_split(q_avg, Ra, ns) -> dict:
    """GEC 13 Eqs. 5-4/5-5 (= Eq. 5-12 for the pier): sigma_soil = q/[1+(n-1)Ra],
    sigma_column = n q/[1+(n-1)Ra]. Equilibrium: q = Ra sigma_c + (1 - Ra) sigma_s."""
    qq, ra, n = psf(q_avg), float(Ra), float(ns)
    den = 1 + (n - 1) * ra
    return {"sigma_column": Q_(n * qq / den, "psf"), "sigma_soil": Q_(qq / den, "psf"),
            "check_q": Q_(ra * n * qq / den + (1 - ra) * qq / den, "psf")}


@strict(q_avg="psf", kg="lbf/ft**3", lower_zone_settlement="inch")
def rap_settlement(q_avg, Ra, ns, kg, lower_zone_settlement=None) -> dict:
    """Rammed aggregate pier upper-zone settlement s_uz = q_g / k_g (GEC 13 Eq. 5-12/5-13) plus an
    optional lower-zone settlement (compute it with settlement.layered_elastic_settlement or
    consolidation starting at the bottom of the treatment zone)."""
    sp = stress_split(q_avg, Ra, ns)
    qg = sp["sigma_column"]
    suz = (qg / q(kg)).to("inch")
    out = {"q_g": qg, "sigma_matrix": sp["sigma_soil"], "s_uz": suz}
    if lower_zone_settlement is not None:
        out["s_lz"] = q(lower_zone_settlement).to("inch")
        out["s_total"] = (suz + out["s_lz"]).to("inch")
    return out
