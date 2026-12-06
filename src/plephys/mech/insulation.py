"""Pipe insulation sizes per ASTM C585 (nesting / simplified dimensional system) and the
geometry that follows from them (jacket OD, actual thickness, equivalent thickness, surface).

ASTM C585 (Standard Practice for Inner and Outer Diameters of Thermal Insulation for Nominal
Sizes of Pipe and Tubing) is copyrighted and not reproduced here. The OUTER-diameter table below
(nominal insulation OD for a nominal wall thickness over each pipe / tube size) is transcribed
from two independent, publicly posted distributor charts that reproduce the C585 values:

- Extol of Ohio, "ASTM C585 Inner and Outer Dimensions" (decimal, iron pipe 1/2-22 in, wall 1-4
  in), extolohio.com/wp-content/uploads/2023/06/Extol-Documents-ASTM-C585InnerAndOuterDimensio.pdf
- Bradco Supply, "ASTM C-585 Diameter & Outer Insulation for Iron Pipe" and "... for Copper
  Tube" (fractions, iron pipe 1/2-24 in, wall 1-8 in; copper 3/8-6 in), bradco.supply (2024).

The two charts agree to the printed precision for every iron-pipe entry they share (NPS 1/2-22,
wall 1-4 in; checked when this table was built). NPS 23-24 and the copper-tube table come from
Bradco alone (``single_source`` flag). The ODs are themselves standard pipe ODs (2.875, 3.5,
4.0, 4.5, 5.0, 5.563, 6.625, ...) so one layer nests over another; for any size/thickness not
tabulated :func:`plephys.mech.piping.insulated_od` gives the 'smallest standard pipe OD >= OD +
2t' rule, which reproduces this table (see tests).

Inner diameters: C585 gives the insulation ID as the pipe OD plus a small fit allowance with
tolerances; those values are NOT tabulated here (no public second source). Actual thickness is
therefore computed with ID = pipe/tube OD unless the task's documents give the ID
(``insulation_id``). Manufacturer products differ slightly (e.g. Knauf Earthwool 1000 actual
ODs 2.82 / 3.45 in where C585 lists 2.88 / 3.50); use the product sheet when the task gives it.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, strict

# nominal wall thickness columns (in)
C585_THICKNESSES = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)

# iron pipe: NPS -> (pipe OD in [ASME B36.10], insulation OD for 1, 1.5, 2, 2.5, 3, 3.5, 4 in)
_IPS = {
    0.5: (0.840, [2.875, 4.0, 5.0, 6.625, 7.625, 8.625, 9.625]),
    0.75: (1.050, [2.875, 4.0, 5.0, 6.625, 7.625, 8.625, 9.625]),
    1.0: (1.315, [3.5, 4.5, 5.5625, 6.625, 7.625, 8.625, 9.625]),
    1.25: (1.660, [3.5, 5.0, 5.5625, 6.625, 7.625, 8.625, 9.625]),
    1.5: (1.900, [4.0, 5.0, 6.625, 7.625, 8.625, 9.625, 10.75]),
    2.0: (2.375, [4.5, 5.5625, 6.625, 7.625, 8.625, 9.625, 10.75]),
    2.5: (2.875, [5.0, 6.625, 7.625, 8.625, 9.625, 10.75, 11.75]),
    3.0: (3.500, [5.5625, 6.625, 7.625, 8.625, 9.625, 10.75, 11.75]),
    3.5: (4.000, [6.625, 7.625, 8.625, 9.625, 10.75, 11.75, 12.75]),
    4.0: (4.500, [6.625, 7.625, 8.625, 9.625, 10.75, 11.75, 12.75]),
    4.5: (5.000, [7.625, 8.625, 9.625, 10.75, 11.75, 12.75, 14.0]),
    5.0: (5.563, [7.625, 8.625, 9.625, 10.75, 11.75, 12.75, 14.0]),
    6.0: (6.625, [8.625, 9.625, 10.75, 11.75, 12.75, 14.0, 15.0]),
    7.0: (7.625, [9.625, 10.75, 11.75, 12.75, 14.0, 15.0, 16.0]),
    8.0: (8.625, [10.75, 11.75, 12.75, 14.0, 15.0, 16.0, 17.0]),
    9.0: (9.625, [11.75, 12.75, 14.0, 15.0, 16.0, 17.0, 18.0]),
    10.0: (10.750, [12.75, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]),
    11.0: (11.750, [14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]),
    12.0: (12.750, [15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0]),
}
for _n in range(14, 25):  # NPS >= 14: OD = NPS; insulation OD = NPS + 2 t (round inches)
    _IPS[float(_n)] = (float(_n), [_n + 2.0, _n + 3.0, _n + 4.0, _n + 5.0, _n + 6.0, _n + 7.0,
                                   _n + 8.0])
_IPS_SINGLE_SOURCE = {23.0, 24.0}

# copper tube (ASTM B88, OD = nominal + 1/8 in) -> insulation OD for 1..4 in (None = not listed)
_CTS = {
    0.375: (0.500, [2.375, 3.5, 4.5, 5.5625, 6.625, None, None]),
    0.5: (0.625, [2.875, 3.5, 4.5, 5.5625, 6.625, None, None]),
    0.75: (0.875, [2.875, 4.0, 5.0, 6.625, 7.625, 8.625, 9.625]),
    1.0: (1.125, [2.875, 4.0, 5.0, 6.625, 7.625, 8.625, 9.625]),
    1.25: (1.375, [3.5, 4.5, 5.5625, 6.625, 7.625, 8.625, 9.625]),
    1.5: (1.625, [3.5, 4.5, 5.5625, 6.625, 7.625, 8.625, 9.625]),
    2.0: (2.125, [4.0, 5.0, 6.625, 7.625, 8.625, 9.625, 10.75]),
    2.5: (2.625, [4.5, 5.5625, 6.625, 7.625, 8.625, 9.625, 10.75]),
    3.0: (3.125, [5.0, 6.625, 7.625, 8.625, 9.625, 10.75, 11.75]),
    # Bradco prints 5 5/8 for 3-1/2 in tube x 1 in; 5 9/16 (NPS 5 pipe OD, the nesting size used
    # everywhere else in both charts) is taken as intended - flagged in the result.
    3.5: (3.625, [5.5625, 6.625, 7.625, 8.625, 9.625, 10.75, 11.75]),
    4.0: (4.125, [6.625, 7.625, 8.625, 9.625, 10.75, 11.75, 12.75]),
    5.0: (5.125, [7.625, 8.625, 9.625, 10.75, 11.75, 12.75, 14.0]),
    6.0: (6.125, [8.625, 9.625, 10.75, 11.75, 12.75, 14.0, 15.0]),
}


def _nps(x) -> float:
    if isinstance(x, str):
        s = x.strip().replace('"', "").replace("in", "").strip()
        if "-" in s or " " in s:
            whole, frac = s.replace("-", " ").split()
            a, b = frac.split("/")
            return float(whole) + float(a) / float(b)
        if "/" in s:
            a, b = s.split("/")
            return float(a) / float(b)
        return float(s)
    return float(x)


@strict(thickness="inch", insulation_id="inch")
def c585_insulation(size, thickness, kind: str = "iron_pipe", insulation_id=None) -> dict:
    """ASTM C585 nominal insulation outer diameter for a pipe/tube size and nominal wall.

    size: nominal pipe size (NPS, '1-1/2', 1.5) for kind='iron_pipe', or nominal copper tube
    size for kind='copper_tube'; thickness: nominal wall (1, 1.5, ..., 4 in).
    Returns the nominal insulation OD (= jacket inner size), the pipe/tube OD, the actual wall
    t = (OD_ins - ID)/2 with ID = ``insulation_id`` or the pipe OD (C585 IDs include a small
    fit allowance that is not tabulated here), the ASHRAE equivalent thickness
    r2 ln(r2/r1) (r1 = ID/2, r2 = OD/2; ASHRAE Handbook Fundamentals ch. 4/23, the basis of the
    ASHRAE 90.1 pipe insulation tables) and the outer surface area per foot.
    Source and caveats: module docstring.
    """
    key = _nps(size)
    t = mag(thickness, "inch")
    if kind == "iron_pipe":
        table = _IPS
    elif kind == "copper_tube":
        table = _CTS
    else:
        raise ValueError("kind must be 'iron_pipe' or 'copper_tube'")
    if key not in table:
        raise ValueError(f"size {size!r} not tabulated for {kind}; tabulated: {sorted(table)}")
    match = [i for i, c in enumerate(C585_THICKNESSES) if abs(c - t) < 1e-6]
    if not match:
        raise ValueError(f"nominal thickness must be one of {C585_THICKNESSES} in")
    od_pipe, row = table[key]
    od = row[match[0]]
    if od is None:
        raise ValueError(f"{kind} {size} x {t} in is not listed in the source chart")
    di = od_pipe if insulation_id is None else mag(insulation_id, "inch")
    r1, r2 = di / 2.0, od / 2.0
    single = kind == "copper_tube" or key in _IPS_SINGLE_SOURCE
    return {"insulation_OD": Q_(od, "inch"), "pipe_OD": Q_(od_pipe, "inch"),
            "nominal_thickness": Q_(t, "inch"),
            "actual_thickness": Q_((od - di) / 2.0, "inch"),
            "equivalent_thickness": Q_(r2 * math.log(r2 / r1), "inch"),
            "outer_surface_per_ft": Q_(math.pi * od / 12.0, "ft**2/ft"),
            "ID_basis": "given" if insulation_id is not None else "pipe OD (C585 fit allowance ignored)",
            "single_source": single,
            "source": "ASTM C585 OD table via Extol of Ohio + Bradco Supply distributor charts"
                      + (" (Bradco only)" if single else "")}


def c585_table(kind: str = "iron_pipe") -> dict:
    """The whole transcribed OD table: {size: {'pipe_OD': in, 'OD': {thickness_in: in}}}."""
    table = _IPS if kind == "iron_pipe" else _CTS if kind == "copper_tube" else None
    if table is None:
        raise ValueError("kind must be 'iron_pipe' or 'copper_tube'")
    return {k: {"pipe_OD": v[0], "OD": {t: o for t, o in zip(C585_THICKNESSES, v[1]) if o is not None}}
            for k, v in table.items()}
