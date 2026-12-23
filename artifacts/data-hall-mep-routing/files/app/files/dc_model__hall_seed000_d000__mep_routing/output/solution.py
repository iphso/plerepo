"""DATA HALL 1 (MDC-2026-014, Meridian Data Center Phase 1) - coordinated MEP model, IFC4.

Rebuilds the hall from the seven-sheet drawing set (A-101, A-301, A-601, A-602, M-101, E-101,
F-101) and routes the three services (telecom cable tray CT-1, power busway BW-1, chilled water
CHW-1) from the west-wall entry marked on M-101 / E-101.  Every value read off the drawings is
baked in below as a literal (nothing is read at run time); comments cite the sheet / note.

Run:  python3 solution.py [out.ifc]      (default: model.ifc next to this script)
      python3 solution.py [out.ifc] --reconciliation   also writes reconciliation.json next to
                                                        this script (drawing-note log, optional)
Needs ifcopenshell 0.8.x and numpy only.  Deterministic (uuid5 GlobalIds, fixed header stamp).
Writes exactly one file (the IFC) unless --reconciliation is given.

Units: IfcSIUnit LENGTHUNIT MILLI METRE - every coordinate, profile and extrusion below is in mm
(IfcCartesianPoint values are in project units; only the ifcopenshell.api placement helpers
take metres, and they are not used here).  Profiles are 2D.  Placements of boxes sit at the
footprint centre, rotated about it for the facing (front = local +Y; NORTH = +Y per A-601
note 4, so north-facing = 0 deg, south-facing = 180 deg).  Spatial structure: IfcProject ->
IfcSite -> IfcBuilding -> IfcBuildingStorey (elevation 0 = finished floor); every element is
contained in the storey.  Header view definition: IFC4 ReferenceView_V1.2.

Routing concept:
* One service overhead, two stacked in the access-floor plenum.  The overhead zone between the
  2600 minimum clear height and the standoff plane +3114.6 (deflector +3574.6 - 460, A-602 /
  A-301 note 2) is 514.6 high, so two services that cross each other cannot share it (e.g. tray
  127 + 300 + busway 147 = 574 > 514.6).  All three enter at the same point and serve both ends
  of the hall, so any two of them cross unless one detours round the other's whole network.
  The plenum (-900 .. -55) takes two tiers.
* CT-1 telecom ladder tray 683 x 127 overhead: +2700 .. +2827 (100 over the clear height, 287.6
  under the standoff plane; nothing enters the standoff zone, F-101 note 5).
* BW-1 busway 128 x 147 in the plenum upper tier: -227 .. -80 (45 below the panel underside,
  A-301 note 3 asks 20 min); CHW-1 (OD 168.3 over insulation, M-101 note 4) in the lower tier
  -764.15 .. -595.85, i.e. water below power and 368.85 access space between them (>= 300;
  327.85 even when measured to the underside of the busway brackets).
  Every plenum line sits on a tile mid-line (300 + 600 k) between the access-floor pedestal lines.
  Tray and busway are 2780 apart vertically everywhere (E-101 note 6: 300 on at least one axis);
  no pipe is above the floor, so none is in a PDU dedicated space (E-101 note 7, M-101 note 5);
  no route element is in the 0 .. 2600 clear-height band or crosses the floor panel.
* Each service: N-S trunk in the west service strip (A-101 keyed note 2, x 0 .. 1800), E-W runs on
  the three hot-aisle centrelines y = 4500 / 9900 / 15300 (1500 from each of the two rows they
  serve) from the trunk to 10 past a cabinet edge, x 18010 / 18210 / 18410 (>= 85 % of every
  row alongside under the strictest reading - racks lying wholly alongside the run - gate 80 %);
  the y = 9900 run starts on the west wall at the entry (0, 9900) of M-101 / E-101.  The
  entries are plan points: A-301 note 7 "no plan shows an elevation", so each service starts
  on the wall at its own tier (no riser modelled).  CHW-1 adds branches towards the perimeter
  CRAHs (M-101 note 3): to CRAH-01, CRAH-02 and CRAH-03, continuing east towards CRAH-04; the
  branches end short of the units (every CRAH centre within 2374 of the pipe centreline in
  3D, gate 2500); the final unit connections and the in-row take-offs are not modelled.
  Every bend / tee is a butt joint: the branch ends exactly on the face of the run it meets
  (touching, never overlapping).  The CHW body is a 32-sided prism circumscribing the 168.3
  jacket OD with flats on the cardinal axes, so its extent is exactly +-84.15 and a branch end
  face lies exactly on the header's flat (an IfcCircleProfileDef is tessellated inside its
  circle and would leave a sub-millimetre gap at every pipe joint).
* BW-1 supports: 41 x 41 strut brackets under the busway, 600 long, spanning the pedestal bay
  between the two access-floor pedestals either side of the busway (pedestals on the tile
  corners, not modelled), at pedestal stations 1200 apart (E-101 note 4: 1500 max), also
  measured along the busway through every tee / bend.
"""
import json
import math
import os
import re
import sys
import uuid

import numpy as np
import ifcopenshell
import ifcopenshell.guid

HERE = os.path.dirname(os.path.abspath(__file__))
_ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT_PATH = _ARGS[0] if _ARGS else os.path.join(HERE, "model.ifc")
WRITE_RECONCILIATION = "--reconciliation" in sys.argv[1:]

# =============================================================================================
# 1. DATA READ OFF THE DRAWINGS (literals)
# =============================================================================================
ROOM_X, ROOM_Y = 27000.0, 21000.0          # A-101 overall dims 27000 x 21000 (internal faces)
TILE = 600.0                               # A-101 note 3 / A-602: 600 tile, origin SW corner
# vertical datums - A-602 GENERAL CONSTRUCTION DATA (governs, A-602 schedule note 2) / A-301
FFL = 0.0                                  # top of access-floor panel
SLAB_TOP = -900.0                          # top of structural slab
PANEL_T = 35.0                             # access-floor panel thickness
SOFFIT = 3600.0                            # ceiling slab soffit = column top (A-301 note 4)
DEFLECTOR = SOFFIT - 25.4                  # A-301 sec.1: deflector plane 25.4 below soffit (+3574.6)
STANDOFF = 460.0                           # keep clear below every deflector
CLEAR_H = 2600.0                           # minimum clear height (ANSI/TIA-942)
UNDERFLOOR_TOP = FFL - PANEL_T - 20.0      # A-301 note 3 / detail 2: tray top 20 below panel (-55)
IN_AISLE_DEFLECTOR = 1890.0                # A-301 detail 3: in-aisle head +1890

# cabinets - A-601 cabinet schedule + cabinet type schedule; row centrelines A-101 left dims
CAB_DEPTH, CAB_H = 1200.0, 2000.0
BAY_W = {"C1": 600.0, "N1": 800.0, "CU": 600.0, "SP": 600.0, "-600": 600.0, "-800": 800.0}
ROW_X0 = 1800.0                            # first tile D (A=0 -> D=3) x 600
CROSS_AISLE_EAST = 11400.0                 # A-101 note 5: east edge common to every row
ROWS = [  # row, centreline y, front faces, bay sequence west->east, first/last tile (check)
    ("A", 3000.0, "SOUTH", "4C1 CU 3C1 N1 3C1 CU CA 6C1 SP CU 5C1", "D05", "AF05"),
    ("B", 6000.0, "NORTH", "4C1 CU 5C1 2N1 CU CA 7C1 SP CU 5C1", "D10", "AG10"),
    ("C", 8400.0, "SOUTH", "3C1 CU 6C1 2-600 CU CA N1 4C1 CU SP C1 2-600 3C1", "D14", "AF14"),
    ("D", 11400.0, "NORTH", "4C1 CU 3C1 2N1 2C1 CU CA 7C1 SP CU 5C1", "D19", "AG19"),
    ("E", 13800.0, "SOUTH", "4C1 CU 5C1 N1 C1 CU CA 6C1 SP CU 5C1", "D23", "AF23"),
    ("F", 16800.0, "NORTH", "4C1 CU 5C1 2-600 CU CA 2N1 5C1 SP -600 CU 4C1", "D28", "AG28"),
]
ROW_QTY = {"A": 22, "B": 23, "C": 18, "D": 23, "E": 22, "F": 20}      # A-601 QTY column
CAB_KW, CAB_LOAD, CAB_RU = 8.0, 1363.0, 42

# CRAH schedule (A-601) + positions measured on M-101 / A-101 (8400 / 7800 / 8400 chain)
CRAH_PERIM = [("CRAH-01", 600.0), ("CRAH-02", 9000.0), ("CRAH-03", 16800.0), ("CRAH-04", 25200.0)]
CRAH_P_W, CRAH_P_D, CRAH_H = 1200.0, 900.0, 2000.0  # perimeter 1200 x 900, front NORTH, 900 to face
CRAH_IR_W, CRAH_IR_D = 600.0, 1200.0                # in-row: full cabinet bay

# PDU schedule (A-601) + x positions measured on E-101 (PDU-06 east face = 27000 - 4238)
PDUS = [("PDU-01", "A", 21000.0), ("PDU-02", "B", 21600.0), ("PDU-03", "C", 21200.0),
        ("PDU-04", "D", 21600.0), ("PDU-05", "E", 21000.0), ("PDU-06", "F", 22000.0)]
PDU_W, PDU_D, PDU_H = 762.0, 813.0, 1959.0
PDU_KVA, PDU_WORK, PDU_DEDICATED = 225.0, 900.0, 1800.0

# structural columns: grid A/B/C at 8400 c/c from the west wall, 1/2 at 8400 c/c from the south
# wall (A-101 structural grid dims); 600 x 600 (measured, = one bay / one tile); FF to soffit.
COL_X = {"A": 8400.0, "B": 16800.0, "C": 25200.0}
COL_Y = {"1": 8400.0, "2": 16800.0}
COL_SIZE = 600.0

# cold-aisle containment (A-602 schedule; ends measured on A-101 + detail 2/A-101)
CONTAINMENT = [("CAC-BC", "ROWS B / C", 6600.0, 7800.0), ("CAC-DE", "ROWS D / E", 12000.0, 13200.0)]
ROOF_W, ROOF_T, ROOF_UNDERSIDE, ROOF_OVERHANG = 1400.0, 55.5, 2000.0, 100.0
ROOF_PANELS_X = [(1800.0, 10200.0), (11400.0, 19800.0)]        # 2 panels per aisle (1200 clear CA)
DOOR_T, DOOR_H = 60.0, 2055.5
DOORS_X = [(1740.0, 1800.0), (10200.0, 10260.0), (11340.0, 11400.0), (19800.0, 19860.0)]

# sprinklers (F-101): 63 ceiling heads on 1500 + 3000 TYP both ways, two relocated clear of
# columns B2 / C2 (note 3); 16 in-aisle heads under the containment roofs (note 8, 3/A-301).
CEIL_X = [1500.0 + 3000.0 * i for i in range(9)]
CEIL_Y = [1500.0 + 3000.0 * j for j in range(7)]
HEAD_RELOCATED = {(16500.0, 16500.0): (16435.0, 16500.0), (25500.0, 16500.0): (25500.0, 16435.0)}
IN_AISLE_X = [2300.0 + k * 7400.0 / 3.0 for k in range(4)] + [11900.0 + k * 7400.0 / 3.0 for k in range(4)]
IN_AISLE_Y = [7200.0, 12600.0]
HEAD_D = 50.0

# services (A-602 pathway section schedule, E-101 notes 4-6, M-101 notes 3-5)
ENTRY = (0.0, 9900.0)                      # M-101 + E-101: entries on the west wall, 9900 from S wall
TRAY_W, TRAY_H = 683.0, 127.0              # CT-1 ladder, 683 W x 127 H outside (610 nominal)
BUS_W, BUS_H = 128.0, 147.0                # BW-1 busway 128 W x 147 H
PIPE_OD_BARE, INSUL = 114.3, 25.4          # CHW-1 DN100, insulate 25 min (task: 25.4)
PIPE_OD = 168.3                            # M-101 note 4: OD over insulation (ASTM C585 jacket)

# route geometry (design variables)
# Service allocation (one service overhead, two stacked in the plenum - see module docstring):
TRAY_ZC = 2700.0 + TRAY_H / 2              # CT-1 overhead: 2700 .. 2827 (100 over 2600, 287.6 under +3114.6)
BUS_ZC = -80.0 - BUS_H / 2                 # BW-1 plenum upper tier: -227 .. -80 (45 below panel underside)
PIPE_ZC = -680.0                           # CHW-1 plenum lower tier: -764.15 .. -595.85 (OD 168.3);
#                                            368.85 under the busway, 327.85 under the busway brackets'
#                                            underside (-268), 135.85 over the slab (-900)
AISLE_Y = {"AB": 4500.0, "CD": 9900.0, "EF": 15300.0}   # hot-aisle centrelines, 1500 from each row
# Access-floor pedestals stand on the 600 tile grid (A-301 note 6 / detail 2, not modelled): every
# plenum run, trunk and branch is laid on a tile mid-line (300 + 600 k), so the 128 busway and the
# 168.3 pipe pass between pedestal lines.  The hot-aisle centrelines are mid-lines already.
TILE_MID = lambda v: abs(((v - TILE / 2) / TILE) - round((v - TILE / 2) / TILE)) < 1e-9
# trunks N-S in the west service strip (A-101 keyed note 2: x 0 .. 1800, clear of cabinets,
# "carries the service trunks and their risers"): overhead tray with its east face on the strip
# edge x = 1800; plenum busway and CHW stacked on the mid-line x = 1500.
WEST_STRIP_X1 = ROW_X0
TRUNK_X = {"CT-1": WEST_STRIP_X1 - TRAY_W / 2, "BW-1": 1500.0, "CHW-1": 1500.0}
# east ends of the hot-aisle runs, 10 past a cabinet edge (18000 / 18200 / 18400: the last rack
# counted lies wholly alongside without depending on float round-off, and no rack centre is
# within 290 of an end): >= 85 % of every row it serves is alongside the run under the strictest
# reading (perpendicular offset <= 2500; counted on row extent, rack length, rack + in-row CRAH
# length, racks by centre and racks lying wholly alongside); the gate is 80 %.  Lowest: row F
# (EF run) 17 of 20 racks wholly alongside = 85.0 %.
RUN_END_PAST_EDGE = 10.0
RUN_END = {"AB": 18000.0 + RUN_END_PAST_EDGE, "CD": 18200.0 + RUN_END_PAST_EDGE,
           "EF": 18400.0 + RUN_END_PAST_EDGE}
# CHW to the perimeter CRAHs (M-101 note 3), branches on tile mid-lines, no south-wall gallery:
CHW_STUB_Y = 2100.0                        # CRAH-01 / CRAH-02 branch ends (1650 N of unit centres)
CHW_SOUTH_Y = 1500.0                       # CRAH-03 -> CRAH-04 run (plenum under the cold aisle of row A)
CHW_SOUTH_X1 = 24600.0                     # 1200 short of the CRAH-04 centre (x 25800)
CHW_STUB_X = {"CRAH-01": TRUNK_X["CHW-1"], "CRAH-02": 9900.0, "CRAH-03": 17100.0}
CHW_POLY_N = 32                            # sides of the circumscribing CHW body polygon
CRAH_REACH = 2500.0                        # task gate: CHW within 2500 of every CRAH
# busway supports (E-101 note 4: support at 1500 max, NFPA 70 art. 368): 41 x 41 strut brackets
# under the plenum busway, 600 long across it, ends on the two access-floor pedestals either side
# (pedestals on the tile corners 600 k, A-301 detail 2 / note 6, not modelled); stations on the
# pedestal grid 1200 apart, the 600-offset of the lattice chosen per segment (SUP_PHASE) so that
# brackets of runs meeting at a tee never share a pedestal and every support-to-support distance
# measured along the busway (also through a tee or bend) is <= 1200.
SUP_PITCH, SUP_MAX, SUP_STRUT, SUP_SPAN = 1200.0, 1500.0, 41.0, 600.0
SUP_PHASE = {"ENTRY FEEDER + RUN CD (ROWS C/D)": 0.0, "TRUNK SOUTH": 600.0, "TRUNK NORTH": 0.0,
             "RUN AB (ROWS A/B)": 600.0, "RUN EF (ROWS E/F)": 600.0}


# =============================================================================================
# 2. DERIVED BACKGROUND (racks, in-row CRAHs, PDUs ...)
# =============================================================================================
def col_letters(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def tile_of(x, y):
    """A-101 note 3 address of the tile a point (SW corner of an element) stands in."""
    return "%s%02d" % (col_letters(int(math.floor(x / TILE + 1e-9))), int(math.floor(y / TILE + 1e-9)) + 1)


def parse_sequence(seq):
    out = []
    for tok in seq.split():
        m = re.match(r"^(\d*)(C1|N1|CU|SP|CA|-600|-800)$", tok)
        assert m, tok
        out += [m.group(2)] * (int(m.group(1)) if m.group(1) else 1)
    return out


RACKS, CRAH_INROW, ROW_INFO = [], [], {}
for row, yc, facing, seq, t_first, t_last in ROWS:
    x = ROW_X0
    n_rack = n_cu = 0
    parts, part0 = [], ROW_X0
    for term in parse_sequence(seq):
        if term == "CA":
            parts.append((part0, x))
            x = CROSS_AISLE_EAST
            part0 = x
            continue
        w = BAY_W[term]
        if term in ("C1", "N1"):
            n_rack += 1
            RACKS.append({"tag": "RACK-%s%02d" % (row, n_rack), "row": row, "type": term, "x0": x,
                          "w": w, "yc": yc, "facing": facing})
        elif term == "CU":
            n_cu += 1
            CRAH_INROW.append({"tag": "CRAH-%s%02d" % (row, n_cu), "row": row, "x0": x, "w": w,
                               "yc": yc, "facing": facing})
        x += w
    parts.append((part0, x))
    ROW_INFO[row] = {"yc": yc, "facing": facing, "x0": ROW_X0, "x1": x, "parts": parts}
    rk = [r for r in RACKS if r["row"] == row]
    # consistency with the A-601 schedule (quantity, first / last tile = SW corner tile)
    assert len(rk) == ROW_QTY[row], (row, len(rk))
    assert tile_of(rk[0]["x0"], yc - CAB_DEPTH / 2) == t_first, (row, tile_of(rk[0]["x0"], yc - 600))
    assert tile_of(rk[-1]["x0"], yc - CAB_DEPTH / 2) == t_last, (row, tile_of(rk[-1]["x0"], yc - 600))
assert len(RACKS) == 128 and len(CRAH_INROW) == 18
assert sum(1 for r in RACKS if r["type"] == "N1") == 9
assert ROW_INFO["B"]["x1"] - ROW_INFO["B"]["x0"] == 18000.0          # A-601 detail 5: 18000 OVERALL
assert ROW_INFO["F"]["x1"] - ROW_INFO["F"]["x0"] == 18400.0          # A-101 bottom chain: 18400
assert max(ri["x1"] - ri["x0"] for ri in ROW_INFO.values()) == 18400.0

PDU_LIST = []
for tag, row, x0 in PDUS:
    ri = ROW_INFO[row]
    if ri["facing"] == "SOUTH":                 # A-101 note 8: front flush with the row front face
        y0 = ri["yc"] - CAB_DEPTH / 2
    else:
        y0 = ri["yc"] + CAB_DEPTH / 2 - PDU_D
    PDU_LIST.append({"tag": tag, "row": row, "x0": x0, "y0": y0, "facing": ri["facing"]})
assert [tile_of(p["x0"], p["y0"]) for p in PDU_LIST] == ["AJ05", "AK10", "AJ14", "AK19", "AJ23", "AK28"]
assert [tile_of(x0, 0.0) for _, x0 in CRAH_PERIM] == ["B01", "P01", "AC01", "AQ01"]

HEADS = []
n = 0
for y in CEIL_Y:
    for x in CEIL_X:
        n += 1
        px, py = HEAD_RELOCATED.get((x, y), (x, y))
        HEADS.append({"tag": "SPK-C%02d" % n, "x": px, "y": py, "z0": DEFLECTOR, "z1": SOFFIT,
                      "kind": "CEILING", "relocated": (px, py) != (x, y)})
n = 0
for y in IN_AISLE_Y:
    for x in IN_AISLE_X:
        n += 1
        HEADS.append({"tag": "SPK-IA%02d" % n, "x": x, "y": y, "z0": IN_AISLE_DEFLECTOR,
                      "z1": ROOF_UNDERSIDE, "kind": "IN-AISLE", "relocated": False})
assert len(HEADS) == 79


# =============================================================================================
# 3. ROUTES - explicit butt-jointed solids (each segment = one straight axis-aligned run)
# =============================================================================================
def build_routes():
    segs = []  # dicts: tag, svc, p0, p1 (solid end faces), sec ("rect", w, h) | ("circ", d), role

    def add(svc, p0, p1, sec, role):
        segs.append({"svc": svc, "p0": [float(v) for v in p0], "p1": [float(v) for v in p1],
                     "sec": sec, "role": role})

    run_end = RUN_END
    yab, ycd, yef = AISLE_Y["AB"], AISLE_Y["CD"], AISLE_Y["EF"]
    # The CD run starts on the west wall at the entry and is continuous; the trunk is split by it
    # (each piece ends on the CD run's side face).  The AB / EF runs start on the trunk's west face
    # line and own those corners (the trunk pieces end on their side faces).
    for svc, zc, w, h in (("BW-1", BUS_ZC, BUS_W, BUS_H), ("CT-1", TRAY_ZC, TRAY_W, TRAY_H),
                          ("CHW-1", PIPE_ZC, PIPE_OD, PIPE_OD)):
        a = w / 2.0
        xt = TRUNK_X[svc]
        sec = ("rect", w, h) if svc != "CHW-1" else ("circ", PIPE_OD)
        add(svc, (ENTRY[0], ycd, zc), (run_end["CD"], ycd, zc), sec, "ENTRY FEEDER + RUN CD (ROWS C/D)")
        add(svc, (xt, yab + a, zc), (xt, ycd - a, zc), sec, "TRUNK SOUTH")
        add(svc, (xt, ycd + a, zc), (xt, yef - a, zc), sec, "TRUNK NORTH")
        add(svc, (xt - a, yab, zc), (run_end["AB"], yab, zc), sec, "RUN AB (ROWS A/B)")
        add(svc, (xt - a, yef, zc), (run_end["EF"], yef, zc), sec, "RUN EF (ROWS E/F)")
    # --- chilled water: branches to the perimeter CRAHs (M-101 note 3) ----------------------
    r = PIPE_OD / 2.0
    zc, sec, svc = PIPE_ZC, ("circ", PIPE_OD), "CHW-1"
    add(svc, (CHW_STUB_X["CRAH-01"], yab - r, zc), (CHW_STUB_X["CRAH-01"], CHW_STUB_Y, zc), sec,
        "BRANCH TO CRAH-01")
    add(svc, (CHW_STUB_X["CRAH-02"], yab - r, zc), (CHW_STUB_X["CRAH-02"], CHW_STUB_Y, zc), sec,
        "BRANCH TO CRAH-02")
    add(svc, (CHW_STUB_X["CRAH-03"], yab - r, zc), (CHW_STUB_X["CRAH-03"], CHW_SOUTH_Y + r, zc), sec,
        "BRANCH TO CRAH-03")
    add(svc, (CHW_STUB_X["CRAH-03"] - r, CHW_SOUTH_Y, zc), (CHW_SOUTH_X1, CHW_SOUTH_Y, zc), sec,
        "RUN FROM CRAH-03 TO CRAH-04")
    count = {}
    for s in segs:
        count[s["svc"]] = count.get(s["svc"], 0) + 1
        s["tag"] = "%s-%02d" % (s["svc"], count[s["svc"]])
    return segs


SEGMENTS = build_routes()
for _s in SEGMENTS:     # plenum services on tile mid-lines (clear of the pedestal grid)
    if _s["svc"] in ("BW-1", "CHW-1"):
        _ax = int(np.argmax(np.abs(np.subtract(_s["p1"], _s["p0"]))))
        assert TILE_MID(_s["p0"][1 - _ax]), (_s["tag"], _s["p0"])
SERVICE_INFO = {
    "CT-1": {"cls": "IfcCableCarrierSegment", "ptype": "CABLETRAYSEGMENT", "otype": "CableTray",
             "service": "TELECOM", "desc": "CABLE TRAY, LADDER 683 x 127 (610 NOMINAL)",
             "zone": "OVERHEAD", "system": "DATA"},
    "BW-1": {"cls": "IfcCableSegment", "ptype": "BUSBARSEGMENT", "otype": "Busway",
             "service": "POWER", "desc": "BUSWAY 128 W x 147 H", "zone": "PLENUM (UNDER FLOOR)",
             "system": "ELECTRICAL"},
    "CHW-1": {"cls": "IfcPipeSegment", "ptype": "RIGIDSEGMENT", "otype": "ChilledWaterPipe",
              "service": "CHILLED WATER", "desc": "STEEL PIPE DN100, OD 114.3, INSULATED 25.4 MIN, "
              "OD OVER INSULATION 168.3", "zone": "PLENUM (UNDER FLOOR)", "system": "CHILLEDWATER"},
}


# =============================================================================================
# 4. IFC WRITER (direct entity creation, IFC4, mm)
# =============================================================================================
class Model:
    NS = uuid.UUID("6f1d2a8e-3c47-4b8e-9a51-0d3c2e7b9f10")

    def __init__(self):
        f = self.f = ifcopenshell.file(schema="IFC4")
        self.ids = set()
        lu = f.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Prefix="MILLI", Name="METRE")
        au = f.create_entity("IfcSIUnit", UnitType="AREAUNIT", Name="SQUARE_METRE")
        vu = f.create_entity("IfcSIUnit", UnitType="VOLUMEUNIT", Name="CUBIC_METRE")
        pu = f.create_entity("IfcSIUnit", UnitType="PLANEANGLEUNIT", Name="RADIAN")
        units = f.create_entity("IfcUnitAssignment", Units=[lu, au, vu, pu])
        self.ctx = f.create_entity("IfcGeometricRepresentationContext", ContextType="Model",
                                   CoordinateSpaceDimension=3, Precision=1.0e-5,
                                   WorldCoordinateSystem=self.ax3((0, 0, 0)),
                                   TrueNorth=f.create_entity("IfcDirection", DirectionRatios=[0.0, 1.0]))
        self.body = f.create_entity("IfcGeometricRepresentationSubContext", ContextIdentifier="Body",
                                    ContextType="Model", ParentContext=self.ctx, TargetView="MODEL_VIEW")
        self.project = f.create_entity("IfcProject", GlobalId=self.gid("project"), Name="MDC-2026-014",
                                       LongName="MERIDIAN DATA CENTER PHASE 1 - DATA HALL 1",
                                       Phase="ISSUED FOR CONSTRUCTION",
                                       RepresentationContexts=[self.ctx], UnitsInContext=units)
        self.site_pl = self.lp(None, (0, 0, 0))
        self.site = f.create_entity("IfcSite", GlobalId=self.gid("site"), Name="MERIDIAN DATA CENTER",
                                    ObjectPlacement=self.site_pl, CompositionType="ELEMENT")
        self.bldg_pl = self.lp(self.site_pl, (0, 0, 0))
        self.bldg = f.create_entity("IfcBuilding", GlobalId=self.gid("building"),
                                    Name="MERIDIAN DATA CENTER PHASE 1", ObjectPlacement=self.bldg_pl,
                                    CompositionType="ELEMENT")
        self.storey_pl = self.lp(self.bldg_pl, (0, 0, 0))
        self.storey = f.create_entity("IfcBuildingStorey", GlobalId=self.gid("storey"), Name="LEVEL 0",
                                      LongName="DATA HALL 1 (FINISHED FLOOR +0 = TOP OF ACCESS-FLOOR PANEL)",
                                      ObjectPlacement=self.storey_pl, CompositionType="ELEMENT",
                                      Elevation=0.0)
        self.rel_agg(self.project, [self.site], "project-site")
        self.rel_agg(self.site, [self.bldg], "site-building")
        self.rel_agg(self.bldg, [self.storey], "building-storey")
        self.elements = []
        self.groups = {}

    # ---- primitives
    def gid(self, key):
        g = ifcopenshell.guid.compress(uuid.uuid5(self.NS, key).hex)
        assert g not in self.ids, key
        self.ids.add(g)
        return g

    def pt(self, p):
        return self.f.create_entity("IfcCartesianPoint", Coordinates=[float(v) for v in p])

    def dirn(self, d):
        return self.f.create_entity("IfcDirection", DirectionRatios=[float(v) for v in d])

    def ax3(self, p, axis=None, ref=None):
        return self.f.create_entity("IfcAxis2Placement3D", Location=self.pt(p),
                                    Axis=self.dirn(axis) if axis is not None else None,
                                    RefDirection=self.dirn(ref) if ref is not None else None)

    def lp(self, rel, p, axis=None, ref=None):
        return self.f.create_entity("IfcLocalPlacement", PlacementRelTo=rel,
                                    RelativePlacement=self.ax3(p, axis, ref))

    def rel_agg(self, parent, kids, key):
        self.f.create_entity("IfcRelAggregates", GlobalId=self.gid("agg:" + key),
                             RelatingObject=parent, RelatedObjects=list(kids))

    def profile_rect(self, xdim, ydim):
        p2 = self.f.create_entity("IfcAxis2Placement2D", Location=self.pt((0.0, 0.0)))
        return self.f.create_entity("IfcRectangleProfileDef", ProfileType="AREA", Position=p2,
                                    XDim=float(xdim), YDim=float(ydim))

    def profile_circ(self, d):
        p2 = self.f.create_entity("IfcAxis2Placement2D", Location=self.pt((0.0, 0.0)))
        return self.f.create_entity("IfcCircleProfileDef", ProfileType="AREA", Position=p2,
                                    Radius=float(d) / 2.0)

    def profile_poly(self, d, n=CHW_POLY_N):
        """Closed IfcPolyline profile: regular n-gon CIRCUMSCRIBING the circle of diameter d, with
        flats centred on the local X / Y axes, so its extent is exactly +-d/2 along both axes
        (the flat vertices are written as (r, +-r tan(pi/n)) etc., no trigonometric round-off).
        A butt-jointed branch therefore ends exactly on the header's flat face."""
        assert n % 8 == 0
        r = float(d) / 2.0
        t = math.pi / n
        rr = r / math.cos(t)
        octant = [(rr * math.cos((2 * j + 1) * t), rr * math.sin((2 * j + 1) * t)) for j in range(n // 8)]
        octant[0] = (r, r * math.tan(t))                              # vertex at angle t
        quad = octant + [(y, x) for x, y in reversed(octant)]         # angles t .. pi/2 - t
        half = quad + [(-x, y) for x, y in reversed(quad)]            # angles t .. pi - t
        ring = half + [(-x, -y) for x, y in half]                     # angles t .. 2 pi - t (CCW)
        assert len(ring) == n
        assert max(abs(x) for x, _ in ring) == r and max(abs(y) for _, y in ring) == r
        pts = [self.pt(p) for p in ring]
        curve = self.f.create_entity("IfcPolyline", Points=pts + [pts[0]])
        return self.f.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA",
                                    ProfileName="OD %s OVER INSULATION, %d-GON CIRCUMSCRIBED" % (d, n),
                                    OuterCurve=curve)

    def shape(self, prof, depth):
        solid = self.f.create_entity("IfcExtrudedAreaSolid", SweptArea=prof, Position=self.ax3((0, 0, 0)),
                                     ExtrudedDirection=self.dirn((0, 0, 1)), Depth=float(depth))
        rep = self.f.create_entity("IfcShapeRepresentation", ContextOfItems=self.body,
                                   RepresentationIdentifier="Body", RepresentationType="SweptSolid",
                                   Items=[solid])
        return self.f.create_entity("IfcProductDefinitionShape", Representations=[rep])

    def element(self, cls, name, placement, shape, ptype=None, otype=None, tag=None, desc=None, **extra):
        kw = dict(GlobalId=self.gid("el:" + name), Name=name, ObjectPlacement=placement,
                  Representation=shape)
        if desc:
            kw["Description"] = desc
        if otype:
            kw["ObjectType"] = otype
        if tag:
            kw["Tag"] = tag
        if ptype:
            kw["PredefinedType"] = ptype
        kw.update(extra)
        el = self.f.create_entity(cls, **kw)
        self.elements.append(el)
        return el

    def value(self, v):
        if isinstance(v, bool):
            return self.f.create_entity("IfcBoolean", v)
        if isinstance(v, int):
            return self.f.create_entity("IfcInteger", v)
        if isinstance(v, float):
            return self.f.create_entity("IfcReal", v)
        if isinstance(v, tuple):
            return self.f.create_entity(v[0], v[1])
        s = str(v)
        return self.f.create_entity("IfcLabel" if len(s) <= 255 else "IfcText", s)

    def pset(self, el, name, props):
        ps = [self.f.create_entity("IfcPropertySingleValue", Name=k, NominalValue=self.value(v))
              for k, v in props.items()]
        p = self.f.create_entity("IfcPropertySet", GlobalId=self.gid("pset:%s:%s" % (el.Name, name)),
                                 Name=name, HasProperties=ps)
        self.f.create_entity("IfcRelDefinesByProperties", GlobalId=self.gid("rdp:%s:%s" % (el.Name, name)),
                             RelatedObjects=[el], RelatingPropertyDefinition=p)

    def qto(self, el, name, qs):
        items = []
        for k, (kind, v) in qs.items():
            cls, attr = {"length": ("IfcQuantityLength", "LengthValue"),
                         "area": ("IfcQuantityArea", "AreaValue"),
                         "volume": ("IfcQuantityVolume", "VolumeValue")}[kind]
            items.append(self.f.create_entity(cls, Name=k, **{attr: float(v)}))
        q = self.f.create_entity("IfcElementQuantity", GlobalId=self.gid("qto:%s:%s" % (el.Name, name)),
                                 Name=name, Quantities=items)
        self.f.create_entity("IfcRelDefinesByProperties", GlobalId=self.gid("rdq:%s:%s" % (el.Name, name)),
                             RelatedObjects=[el], RelatingPropertyDefinition=q)

    # ---- solids
    def box(self, cls, name, x0, y0, z0, dx, dy, dz, rot_deg=0.0, **kw):
        """Footprint [x0, x0+dx] x [y0, y0+dy]; placement at footprint centre, rotated about it."""
        a = math.radians(rot_deg)
        ref = (round(math.cos(a), 12), round(math.sin(a), 12), 0.0)
        pl = self.lp(self.storey_pl, (x0 + dx / 2.0, y0 + dy / 2.0, z0), (0, 0, 1), ref)
        # the profile is defined in the rotated frame: for 90/270 deg swap the plan dims
        if abs(math.sin(a)) > 0.5:
            dx, dy = dy, dx
        return self.element(cls, name, pl, self.shape(self.profile_rect(dx, dy), dz), **kw)

    def cylinder(self, cls, name, xc, yc, z0, d, h, **kw):
        pl = self.lp(self.storey_pl, (xc, yc, z0), (0, 0, 1), (1, 0, 0))
        return self.element(cls, name, pl, self.shape(self.profile_circ(d), h), **kw)

    def segment(self, cls, name, p0, p1, sec, **kw):
        a, b = np.array(p0, float), np.array(p1, float)
        d = b - a
        ln = float(np.linalg.norm(d))
        assert ln > 0
        d /= ln
        xr = np.cross([0.0, 0.0, 1.0], d)
        if np.linalg.norm(xr) < 1e-9:          # vertical run: width along x
            xr = np.array([1.0, 0.0, 0.0])
        xr /= np.linalg.norm(xr)
        pl = self.lp(self.storey_pl, a, [round(v, 12) for v in d], [round(v, 12) for v in xr])
        prof = self.profile_rect(sec[1], sec[2]) if sec[0] == "rect" else self.profile_poly(sec[1])
        return self.element(cls, name, pl, self.shape(prof, ln), **kw)

    # ---- finish
    def group(self, key, el):
        self.groups.setdefault(key, []).append(el)

    def finish(self, path):
        f = self.f
        f.create_entity("IfcRelContainedInSpatialStructure", GlobalId=self.gid("contained:storey"),
                        Name="DATA HALL 1 CONTENTS", RelatedElements=self.elements,
                        RelatingStructure=self.storey)
        for key, (sys_type, longname) in {"CT-1": ("DATA", "TELECOM CABLE TRAY CT-1"),
                                          "BW-1": ("ELECTRICAL", "POWER BUSWAY BW-1"),
                                          "CHW-1": ("CHILLEDWATER", "CHILLED WATER CHW-1"),
                                          "SPK": ("FIREPROTECTION", "WET-PIPE SPRINKLER HEADS")}.items():
            els = self.groups.get(key, [])
            if not els:
                continue
            s = f.create_entity("IfcDistributionSystem", GlobalId=self.gid("system:" + key), Name=key,
                                LongName=longname, PredefinedType=sys_type)
            f.create_entity("IfcRelAssignsToGroup", GlobalId=self.gid("assign:" + key),
                            RelatedObjects=els, RelatingGroup=s)
            f.create_entity("IfcRelServicesBuildings", GlobalId=self.gid("serves:" + key),
                            RelatingSystem=s, RelatedBuildings=[self.bldg])
        hdr = f.header
        hdr.file_name.name = os.path.basename(path)
        hdr.file_name.time_stamp = "2026-07-27T00:00:00"
        hdr.file_name.author = ("MEP coordinator",)
        hdr.file_name.organization = ("MDC-2026-014",)
        hdr.file_description.description = ("ViewDefinition [ReferenceView_V1.2]",)
        d = os.path.dirname(os.path.abspath(path))
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        f.write(path)


def facing_rot(facing):
    return {"NORTH": 0.0, "WEST": 90.0, "SOUTH": 180.0, "EAST": 270.0}[facing]


def build_model():
    m = Model()
    # ---- access floor (A-301 note 6: 35 panel, top at +0, room outline) -------------------
    fl = m.box("IfcCovering", "ACCESS-FLOOR", 0.0, 0.0, FFL - PANEL_T, ROOM_X, ROOM_Y, PANEL_T,
               ptype="FLOORING", otype="AccessFloor", tag="AF-1",
               desc="RAISED ACCESS FLOOR, 35 PANEL, 600 TILE, TOP AT +0")
    m.pset(fl, "Pset_DCM_AccessFloor", {"Tag": "AF-1", "PanelThickness": PANEL_T, "TileSize": TILE,
                                        "TopElevation": FFL, "PlenumDepth": FFL - SLAB_TOP - PANEL_T,
                                        "StructuralSlabTop": SLAB_TOP, "GridOrigin": "SW INTERNAL CORNER",
                                        "RoomLength": ROOM_X, "RoomWidth": ROOM_Y})
    # ---- structural columns ------------------------------------------------------------
    for gy in ("1", "2"):
        for gx in ("A", "B", "C"):
            nm = "COL-%s%s" % (gx, gy)
            x0, y0 = COL_X[gx] - COL_SIZE / 2, COL_Y[gy] - COL_SIZE / 2
            c = m.box("IfcColumn", nm, x0, y0, FFL, COL_SIZE, COL_SIZE, SOFFIT - FFL, ptype="COLUMN",
                      otype="Column", tag=gx + gy, desc="STRUCTURAL COLUMN, FF TO SOFFIT, HARD OBSTRUCTION")
            m.pset(c, "Pset_DCM_Column", {"Tag": nm, "Grid": gx + gy, "Width": COL_SIZE, "Depth": COL_SIZE,
                                          "BaseElevation": FFL, "TopElevation": SOFFIT,
                                          "CentreX": COL_X[gx], "CentreY": COL_Y[gy],
                                          "Tile": tile_of(x0, y0)})
    # ---- racks -----------------------------------------------------------------------
    for r in RACKS:
        y0 = r["yc"] - CAB_DEPTH / 2
        rot = facing_rot(r["facing"])
        desc = "SERVER CABINET, 600 WIDE" if r["type"] == "C1" else "DISTRIBUTOR CABINET, 800 WIDE"
        e = m.box("IfcFurniture", r["tag"], r["x0"], y0, FFL, r["w"], CAB_DEPTH, CAB_H, rot,
                  ptype="USERDEFINED", otype="Rack", tag=r["tag"], desc=desc)
        m.pset(e, "Pset_DCM_Rack", {"Tag": r["tag"], "Row": r["row"], "CabinetType": r["type"],
                                    "Tile": tile_of(r["x0"], y0), "Facing": r["facing"],
                                    "FrontDirection": "+Y" if r["facing"] == "NORTH" else "-Y",
                                    "RotationDeg": rot, "Width": r["w"], "Depth": CAB_DEPTH,
                                    "Height": CAB_H, "RU": CAB_RU, "kWPerCabinet": CAB_KW,
                                    "LoadKg": CAB_LOAD, "CentreX": r["x0"] + r["w"] / 2,
                                    "CentreY": r["yc"]})
    # ---- CRAH units ------------------------------------------------------------------
    for tag, x0 in CRAH_PERIM:
        e = m.box("IfcUnitaryEquipment", tag, x0, 0.0, FFL, CRAH_P_W, CRAH_P_D, CRAH_H, 0.0,
                  ptype="USERDEFINED", otype="CRAH", tag=tag, desc="PERIMETER CRAH, 100 kW, CHW DN100")
        m.pset(e, "Pset_DCM_CRAH", {"Tag": tag, "Placement": "PERIMETER", "Row": "",
                                    "Tile": tile_of(x0, 0.0), "Facing": "NORTH", "RotationDeg": 0.0,
                                    "Width": CRAH_P_W, "Depth": CRAH_P_D, "Height": CRAH_H,
                                    "CapacityKW": 100.0, "AirflowM3h": 20000.0,
                                    "Service": "CHILLED WATER, DN100"})
    for c in CRAH_INROW:
        y0 = c["yc"] - CRAH_IR_D / 2
        rot = facing_rot(c["facing"])
        e = m.box("IfcUnitaryEquipment", c["tag"], c["x0"], y0, FFL, CRAH_IR_W, CRAH_IR_D, CRAH_H, rot,
                  ptype="USERDEFINED", otype="CRAH", tag=c["tag"], desc="IN-ROW CRAH, 50 kW, CHW DN50")
        m.pset(e, "Pset_DCM_CRAH", {"Tag": c["tag"], "Placement": "IN ROW", "Row": c["row"],
                                    "Tile": tile_of(c["x0"], y0), "Facing": c["facing"], "RotationDeg": rot,
                                    "Width": CRAH_IR_W, "Depth": CRAH_IR_D, "Height": CRAH_H,
                                    "CapacityKW": 50.0, "AirflowM3h": 9000.0,
                                    "Service": "CHILLED WATER, DN50"})
    # ---- PDUs --------------------------------------------------------------------------
    for p in PDU_LIST:
        rot = facing_rot(p["facing"])
        e = m.box("IfcElectricDistributionBoard", p["tag"], p["x0"], p["y0"], FFL, PDU_W, PDU_D, PDU_H, rot,
                  ptype="USERDEFINED", otype="PDU", tag=p["tag"],
                  desc="POWER DISTRIBUTION UNIT 225 kVA, SERVES ROW %s" % p["row"])
        m.pset(e, "Pset_DCM_PDU", {"Tag": p["tag"], "ServesRow": p["row"], "Tile": tile_of(p["x0"], p["y0"]),
                                   "Facing": p["facing"], "RotationDeg": rot, "Width": PDU_W,
                                   "Depth": PDU_D, "Height": PDU_H, "RatingKVA": PDU_KVA,
                                   "WorkingSpaceFront": PDU_WORK, "DedicatedSpaceAbove": PDU_DEDICATED})
    # ---- containment -------------------------------------------------------------------
    for tag, contains, ya, yb in CONTAINMENT:
        ry0, ry1 = ya - ROOF_OVERHANG, yb + ROOF_OVERHANG
        assert abs((ry1 - ry0) - ROOF_W) < 1e-9
        common = {"Tag": tag, "Contains": contains, "AisleWidth": yb - ya, "RoofWidth": ROOF_W,
                  "RoofThickness": ROOF_T, "RoofUnderside": ROOF_UNDERSIDE, "RoofPanels": 2,
                  "EndDoors": 4, "DoorThickness": DOOR_T, "DoorHeight": DOOR_H}
        for i, (x0, x1) in enumerate(ROOF_PANELS_X, 1):
            nm = "%s-ROOF-%d" % (tag, i)
            e = m.box("IfcBuildingElementProxy", nm, x0, ry0, ROOF_UNDERSIDE, x1 - x0, ROOF_W, ROOF_T,
                      ptype="USERDEFINED", otype="Containment", tag=nm,
                      desc="COLD-AISLE CONTAINMENT ROOF PANEL (FIXED OBSTRUCTION > 1200 WIDE)")
            m.pset(e, "Pset_DCM_Containment", dict(common, Part="ROOF", Panel=i))
        for i, (x0, x1) in enumerate(DOORS_X, 1):
            nm = "%s-DOOR-%d" % (tag, i)
            e = m.box("IfcDoor", nm, x0, ry0, FFL, x1 - x0, ROOF_W, DOOR_H, ptype="DOOR",
                      otype="Containment", tag=nm, desc="COLD-AISLE CONTAINMENT END DOOR 60 x 2055.5",
                      OverallHeight=DOOR_H, OverallWidth=ROOF_W)
            m.pset(e, "Pset_DCM_Containment", dict(common, Part="DOOR", Door=i))
    # ---- sprinkler heads ---------------------------------------------------------------
    for h in HEADS:
        e = m.cylinder("IfcFireSuppressionTerminal", h["tag"], h["x"], h["y"], h["z0"], HEAD_D,
                       h["z1"] - h["z0"], ptype="SPRINKLER", otype="SprinklerHead", tag=h["tag"],
                       desc="PENDENT SPRINKLER, %s" % h["kind"])
        m.pset(e, "Pset_DCM_Sprinkler", {"Tag": h["tag"], "HeadType": h["kind"],
                                         "DeflectorElevation": h["z0"], "KeepClearBelow": STANDOFF,
                                         "Relocated": bool(h["relocated"]), "X": h["x"], "Y": h["y"]})
        m.group("SPK", e)
    # ---- routes ------------------------------------------------------------------------
    for s in SEGMENTS:
        si = SERVICE_INFO[s["svc"]]
        p0, p1 = np.array(s["p0"]), np.array(s["p1"])
        ln = float(np.linalg.norm(p1 - p0))
        if s["sec"][0] == "rect":
            w, h = s["sec"][1], s["sec"][2]
        else:
            w = h = s["sec"][1]
        zc = float(p0[2])
        e = m.segment(si["cls"], s["tag"], s["p0"], s["p1"], s["sec"], ptype=si["ptype"], otype=si["otype"],
                      tag=s["tag"], desc="%s - %s" % (si["desc"], s["role"]))
        props = {"Service": si["service"], "ServiceTag": s["svc"], "Role": s["role"],
                 "Zone": si["zone"], "Tier": "UNDER FLOOR" if zc < FFL else "OVERHEAD",
                 "ElevationCentreline": zc, "ElevationBottom": zc - h / 2, "ElevationTop": zc + h / 2,
                 "ElevationReference": "FINISHED FLOOR +0 (TOP OF ACCESS-FLOOR PANEL)",
                 "SectionWidth": w, "SectionHeight": h, "Length": ln,
                 "StartX": float(p0[0]), "StartY": float(p0[1]), "EndX": float(p1[0]), "EndY": float(p1[1])}
        if s["svc"] == "CHW-1":
            # M-101 note 4: the 168.3 OD over insulation "is what must be coordinated for clash";
            # the modelled body IS that envelope (insulation included - not to be added again).
            props.update({"NominalDiameter": "DN100", "OuterDiameterBare": PIPE_OD_BARE,
                          "OuterDiameterInsulated": PIPE_OD, "ModelledDiameter": PIPE_OD,
                          "BodyIncludesInsulation": True,
                          "ClashEnvelope": "MODELLED BODY = OD OVER INSULATION 168.3 (M-101 NOTE 4); "
                                           "INSULATION IS INCLUDED, DO NOT ADD IT AGAIN",
                          "BodyProfile": "%d-SIDED POLYGON CIRCUMSCRIBING OD 168.3, FLATS ON THE "
                                         "CARDINAL AXES (EXTENT EXACTLY 168.3)" % CHW_POLY_N})
        m.pset(e, "Pset_DCM_Service", props)
        m.qto(e, "Qto_DCM_Segment", {"Length": ("length", ln)})
        m.group(s["svc"], e)
    # ---- busway supports (E-101 note 4: support at 1500 max) -------------------------------
    for k, sp in enumerate(busway_supports(SEGMENTS), 1):
        nm = "SUP-BW-%03d" % k
        (pa, pb) = sp["ped"]
        e = m.box("IfcElementAssembly", nm, sp["x0"], sp["y0"], sp["z0"], sp["dx"], sp["dy"], SUP_STRUT,
                  ptype="USERDEFINED", otype="BuswaySupport Bracket", tag=nm,
                  desc="BUSWAY SUPPORT, 41 x 41 STRUT BRACKET 600 LONG UNDER THE BUSWAY, ENDS FIXED TO "
                       "THE ACCESS-FLOOR PEDESTALS AT (%.0f, %.0f) AND (%.0f, %.0f) (PEDESTALS ON THE "
                       "TILE CORNERS, NOT MODELLED)" % (pa[0], pa[1], pb[0], pb[1]))
        m.pset(e, "Pset_DCM_Support", {"Tag": nm, "SupportedSegment": sp["seg"], "Service": "BW-1",
                                       "MaxSpacing": SUP_MAX, "DesignSpacing": SUP_PITCH,
                                       "Station": sp["station"], "StrutSize": "41 x 41", "Span": SUP_SPAN,
                                       "FixedTo": "ACCESS-FLOOR PEDESTALS (%.0f, %.0f) AND (%.0f, %.0f)"
                                                  % (pa[0], pa[1], pb[0], pb[1]),
                                       "TopElevation": sp["z0"] + SUP_STRUT, "BottomElevation": sp["z0"]})
    return m


JUNCTION_SUPPORT = []      # filled by busway_supports: support distances at every tee / bend


def busway_supports(segs):
    """Busway brackets on the access-floor pedestal grid.  Along every BW-1 segment the stations
    are SUP_PHASE[role] + k * SUP_PITCH (multiples of 600: pedestal lines), the 41 strut lying
    wholly under the segment.  Each bracket sits against the busway underside and spans SUP_SPAN
    = 600 across it, centred on the busway mid-line (a tile mid-line), so its two ends land on
    the pedestals of the pedestal lines either side.  Asserted here: every gap between supports
    and from a support to a segment end <= SUP_PITCH (E-101 note 4: 1500 max); at every tee /
    bend the distance along the busway from the trunk leg's nearest support to the nearest
    support of the run it meets <= SUP_PITCH; no two brackets overlap."""
    out, stations = [], {}
    del JUNCTION_SUPPORT[:]
    bw = [s for s in segs if s["svc"] == "BW-1"]
    for s in bw:
        p0, p1 = np.array(s["p0"]), np.array(s["p1"])
        ax = int(np.argmax(np.abs(p1 - p0)))
        lo, hi = sorted((float(p0[ax]), float(p1[ax])))
        ph = SUP_PHASE[s["role"]]
        k0 = int(math.ceil((lo + SUP_STRUT / 2 - ph) / SUP_PITCH))
        k1 = int(math.floor((hi - SUP_STRUT / 2 - ph) / SUP_PITCH))
        pts = [ph + k * SUP_PITCH for k in range(k0, k1 + 1)]
        assert pts and all(v % TILE == 0 for v in pts), (s["tag"], pts)
        gaps = np.diff([lo] + pts + [hi])
        assert gaps.max() <= SUP_PITCH + 1e-9, (s["tag"], gaps)
        stations[s["tag"]] = (ax, pts, s)
        z0 = float(p0[2] - BUS_H / 2 - SUP_STRUT)
        c = float(p0[1 - ax])                      # busway mid-line (tile mid-line)
        for v in pts:
            if ax == 0:      # E-W run: bracket N-S between pedestals (v, c -+ 300)
                ped = ((v, c - SUP_SPAN / 2), (v, c + SUP_SPAN / 2))
                out.append({"x0": v - SUP_STRUT / 2, "dx": SUP_STRUT, "y0": c - SUP_SPAN / 2,
                            "dy": SUP_SPAN, "z0": z0, "seg": s["tag"], "station": v, "ped": ped})
            else:            # N-S run: bracket E-W between pedestals (c -+ 300, v)
                ped = ((c - SUP_SPAN / 2, v), (c + SUP_SPAN / 2, v))
                out.append({"x0": c - SUP_SPAN / 2, "dx": SUP_SPAN, "y0": v - SUP_STRUT / 2,
                            "dy": SUP_STRUT, "z0": z0, "seg": s["tag"], "station": v, "ped": ped})
            assert all(p[0] % TILE == 0 and p[1] % TILE == 0 for p in ped)   # tile corners
    # tees / bends: a trunk piece (N-S) ends on the side face of an E-W run at the trunk axis
    for tag, (ax, pts, s) in stations.items():
        if ax != 1:
            continue
        xt = s["p0"][0]
        for end in (s["p0"][1], s["p1"][1]):
            runs = [(p2, s2) for (a2, p2, s2) in stations.values()
                    if a2 == 0 and abs(abs(s2["p0"][1] - end) - BUS_W / 2) < 1e-6
                    and min(s2["p0"][0], s2["p1"][0]) <= xt <= max(s2["p0"][0], s2["p1"][0])]
            assert len(runs) == 1, (tag, end)
            run_pts, run_seg = runs[0]
            yrun = run_seg["p0"][1]
            d_trunk = min(abs(v - yrun) for v in pts)          # trunk support -> tee / bend centre
            d_run = min(abs(v - xt) for v in run_pts)          # tee / bend centre -> run support
            assert d_trunk + d_run <= SUP_PITCH + 1e-9, (tag, d_trunk, d_run)
            JUNCTION_SUPPORT.append({"trunk": tag, "run": run_seg["tag"], "x": xt, "y": yrun,
                                     "trunk_support": d_trunk, "run_support": d_run})
    for i in range(len(out)):                      # no two brackets overlap
        for j in range(i + 1, len(out)):
            a, b = out[i], out[j]
            ox = min(a["x0"] + a["dx"], b["x0"] + b["dx"]) - max(a["x0"], b["x0"])
            oy = min(a["y0"] + a["dy"], b["y0"] + b["dy"]) - max(a["y0"], b["y0"])
            assert ox <= 0 or oy <= 0, (a["seg"], a["station"], b["seg"], b["station"])
    return out


def reconciliation():
    """Drawing-note reconciliation log (optional side file): every note / schedule / dimension of
    the set that bears on this model, the value as printed on the sheet ("value"; "-" where the
    clause prints no number), how it was obtained ("basis": STATED = printed on the sheet, SCALED =
    measured off the drawing because no dimension is printed, NO NUMBER = rule without a
    number) and what the model does with it ("applied": derivations and design figures, computed
    from the same constants that build the model)."""
    def n(sheet, ref, text, value, applied, basis="STATED"):
        return {"sheet": sheet, "reference": ref, "text": text, "value": value, "basis": basis,
                "applied": applied}
    f1 = lambda v: ("%.2f" % v).rstrip("0").rstrip(".")
    sup = busway_supports(SEGMENTS)
    seg_len = {}
    for s in SEGMENTS:
        seg_len[s["svc"]] = seg_len.get(s["svc"], 0.0) + float(np.linalg.norm(np.subtract(s["p1"], s["p0"])))
    tray_lo, tray_hi = TRAY_ZC - TRAY_H / 2, TRAY_ZC + TRAY_H / 2
    bus_lo, bus_hi = BUS_ZC - BUS_H / 2, BUS_ZC + BUS_H / 2
    pipe_lo, pipe_hi = PIPE_ZC - PIPE_OD / 2, PIPE_ZC + PIPE_OD / 2
    brk_lo = bus_lo - SUP_STRUT
    zone_top = DEFLECTOR - STANDOFF
    infl = 25.4                                    # extra radial allowance for the double-count reading

    def seg_rect(s):                               # plan rectangle of a segment solid
        half = s["sec"][1] / 2.0
        (xa, ya), (xb, yb) = s["p0"][:2], s["p1"][:2]
        if abs(xb - xa) > abs(yb - ya):
            return (min(xa, xb), max(xa, xb), ya - half, ya + half)
        return (xa - half, xa + half, min(ya, yb), max(ya, yb))

    def rect_gap(a, b):
        dx = max(0.0, max(a[0], b[0]) - min(a[1], b[1]))
        dy = max(0.0, max(a[2], b[2]) - min(a[3], b[3]))
        return math.hypot(dx, dy)

    def d3_seg(p, s):
        a, b = np.array(s["p0"]), np.array(s["p1"])
        t = float(np.clip(np.dot(np.subtract(p, a), b - a) / np.dot(b - a, b - a), 0.0, 1.0))
        return float(np.linalg.norm(np.subtract(p, a + t * (b - a))))

    chw = [s for s in SEGMENTS if s["svc"] == "CHW-1"]
    bws = [s for s in SEGMENTS if s["svc"] == "BW-1"]
    crah_txt, worst3d = [], 0.0
    for tag, x0 in CRAH_PERIM:
        fp = (x0, x0 + CRAH_P_W, 0.0, CRAH_P_D)
        g = min(rect_gap(seg_rect(s), fp) for s in chw)
        d3 = min(d3_seg((x0 + CRAH_P_W / 2, CRAH_P_D / 2, CRAH_H / 2), s) for s in chw)
        worst3d = max(worst3d, d3)
        crah_txt.append("%s %s (3D centre %s)" % (tag, f1(g), f1(d3)))
    ir_plan, ir_gap, ir_d3 = 0.0, 1e18, 0.0     # in-row units vs the header of their own hot aisle
    for c in CRAH_INROW:
        fp = (c["x0"], c["x0"] + CRAH_IR_W, c["yc"] - CRAH_IR_D / 2, c["yc"] + CRAH_IR_D / 2)
        hdr = [s for s in chw if abs(s["p1"][0] - s["p0"][0]) > 0 and abs(s["p0"][1] - c["yc"]) <= 2500.0
               and min(s["p0"][0], s["p1"][0]) <= c["x0"] and c["x0"] + CRAH_IR_W <= max(s["p0"][0], s["p1"][0])]
        assert hdr, c["tag"]
        ir_plan = max(ir_plan, min(abs(s["p0"][1] - c["yc"]) for s in hdr))
        ir_gap = min(ir_gap, min(rect_gap(seg_rect(s), fp) for s in hdr))
        ir_d3 = max(ir_d3, min(d3_seg((c["x0"] + CRAH_IR_W / 2, c["yc"], CRAH_H / 2), s) for s in chw))
    worst3d = max(worst3d, ir_d3)
    pdu_txt = []
    for p in PDU_LIST:
        fp = (p["x0"], p["x0"] + PDU_W, p["y0"], p["y0"] + PDU_D)
        pdu_txt.append("%s %s" % (p["tag"], f1(min(rect_gap(seg_rect(s), fp) for s in bws))))
    js = JUNCTION_SUPPORT
    j_max = max(j["trunk_support"] + j["run_support"] for j in js)
    j_fit = max(j["run_support"] for j in js)
    sup_gap = 0.0
    for s in bws:
        ax = int(np.argmax(np.abs(np.subtract(s["p1"], s["p0"]))))
        lo, hi = sorted((s["p0"][ax], s["p1"][ax]))
        st = sorted(sp["station"] for sp in sup if sp["seg"] == s["tag"])
        sup_gap = max(sup_gap, float(np.diff([lo] + st + [hi]).max()))
    # row coverage, strictest reading: share of a row's racks lying wholly alongside a run of the
    # service that is parallel to the row and within 2500 of its centreline (min over services)
    cov = {}
    for row, info in ROW_INFO.items():
        rk = [r for r in RACKS if r["row"] == row]
        worst = 1.0
        for svc in ("CT-1", "BW-1", "CHW-1"):
            spans = [(min(s["p0"][0], s["p1"][0]), max(s["p0"][0], s["p1"][0])) for s in SEGMENTS
                     if s["svc"] == svc and abs(s["p1"][0] - s["p0"][0]) > 0
                     and abs(s["p0"][1] - info["yc"]) <= 2500.0]
            k = sum(1 for r in rk if any(a <= r["x0"] and r["x0"] + r["w"] <= b for a, b in spans))
            worst = min(worst, k / float(len(rk)))
        cov[row] = round(worst, 4)
    alt_heads = [(15900.0, 16500.0), (25500.0, 15900.0)]    # nearest clear tile outside the keep-out
    tray_rects = [seg_rect(s) for s in SEGMENTS if s["svc"] == "CT-1"]
    alt_gap = min(rect_gap(r, (x, x, y, y)) for r in tray_rects for x, y in alt_heads)
    drawn_gap = min(rect_gap(r, (h["x"], h["x"], h["y"], h["y"])) for r in tray_rects for h in HEADS
                    if h["relocated"])
    notes = [
        # ---------------- vertical datums (A-602 general construction data governs, A-602 schedule note 2)
        n("A-602", "General construction data: finished floor (A-301 note 1)", "top of the access-floor panel; "
          "all elevations in millimetres above finished floor", "+0",
          "storey elevation 0; access-floor covering top at 0; every elevation in the model is above it"),
        n("A-602", "General construction data: top of structural slab", "plenum below the finished floor",
          "-900", "plenum bottom; lowest route element (CHW-1 underside) at %s, %s above the slab"
          % (f1(pipe_lo), f1(pipe_lo - SLAB_TOP))),
        n("A-602", "General construction data: access floor panel / A-301 note 6", "35 panel, top at +0, follows "
          "the room outline; pedestals and plenum void not part of it", "35",
          "IfcCovering FLOORING -35 .. 0 over 27000 x 21000; pedestals not modelled (they stand on the tile "
          "corners); plenum services laid on tile mid-lines (300 + 600 k) between the pedestal lines"),
        n("A-602", "General construction data: ceiling slab soffit", "underside of structure", "+3600",
          "column tops; ceiling-head bodies end at +3600"),
        n("A-301", "Section 1 (deflector plane) / F-101 note 4", "sprinkler deflector plane 25.4 below the soffit, "
          "460 keep clear below; F-101 note 4: deflector elevation per section 1/A-301", "25.4 below soffit",
          "deflector +3574.6 = 3600 - 25.4 (detail 4/A-602 prints +3575, rounded); 63 ceiling heads modelled "
          "+3574.6 .. +3600; standoff plane +%s = 3574.6 - 460" % f1(zone_top)),
        n("A-602", "General construction data: minimum clear height", "ANSI/TIA-942, no obstruction below", "2600",
          "CT-1 underside +%s (%s margin); BW-1 and CHW-1 entirely below the floor" % (f1(tray_lo), f1(tray_lo - CLEAR_H))),
        n("A-602", "General construction data: sprinkler standoff / F-101 note 5", "460 clear below every "
          "deflector, nothing routed inside", "460",
          "standoff band +%s .. +3574.6 empty: CT-1 top +%s (%s margin); the in-aisle heads (+1890) have only the "
          "contained cold aisle below them" % (f1(zone_top), f1(tray_hi), f1(zone_top - tray_hi))),
        n("A-301", "Note 2", "the zone between the minimum clear height and the sprinkler standoff is the overhead "
          "space for cable tray, busway and chilled-water mains; tiers are the contractor's; nothing may enter "
          "the standoff zone under a head", "-",
          "overhead zone +2600 .. +%s = %s high: only CT-1 overhead; a second overhead service could not cross it "
          "(127 + 300 + 147 = 574 > %s)" % (f1(zone_top), f1(zone_top - CLEAR_H), f1(zone_top - CLEAR_H)), "NO NUMBER"),
        n("A-602", "Detail 4 (pathway zones - vertical budget)", "soffit +3600, deflector +3575, sprinkler "
          "standoff 460 (no pathway), overhead pathway zone 515, clear height 2600 (no obstruction), "
          "under-floor pathway zone 845, top of slab -900", "460 / 515 / 2600 / 845",
          "overhead zone +2600 .. +%s = %s (515 on the detail, rounded): CT-1 +%s .. +%s inside it; under-floor "
          "zone -900 .. -55 = 845: BW-1 %s .. %s and CHW-1 %s .. %s inside it"
          % (f1(zone_top), f1(zone_top - CLEAR_H), f1(tray_lo), f1(tray_hi), f1(bus_lo), f1(bus_hi),
             f1(pipe_lo), f1(pipe_hi))),
        n("A-301", "Note 3 / detail 2", "plenum also available for pathways; top of any under-floor tray 20 min "
          "below the underside of the floor panel (ANSI/TIA-942-B 8.6.2)", "20",
          "applied to every plenum service: BW-1 top %s (%s below the panel underside -35); CHW-1 top %s"
          % (f1(bus_hi), f1(-PANEL_T - bus_hi), f1(pipe_hi))),
        n("A-301", "Section 1 (dimensions)", "865 plenum, 900 access floor, 3600 FF to soffit - column height, "
          "2000 cabinet, 55.5 roof", "865 / 900 / 3600 / 2000 / 55.5",
          "plenum -900 .. -35 (865 = 900 - 35 panel); columns 0 .. 3600; cabinets / CRAHs 2000 high; "
          "containment roof 55.5 thick"),
        n("A-301", "Note 4 / M-101 note 7", "structural columns run from finished floor to soffit, hard obstructions "
          "at every elevation", "+0 to soffit",
          "6 IfcColumn at grid A/B/C x 1/2, z 0 .. 3600; no route element within their plan footprint at any "
          "elevation"),
        n("A-301", "Note 5", "section 1 is partial, through a contained cold aisle; build-up typical for the whole "
          "hall; quantities and plan positions on A-101 and A-601", "-",
          "vertical build-up applied hall-wide; plan data from A-101 / A-601", "NO NUMBER"),
        n("A-301", "Note 7", "this sheet carries every vertical dimension for the hall; no plan shows an elevation",
          "-", "every elevation taken from A-301 / A-602; the entry points of E-101 / M-101 are therefore plan "
          "points: each service starts at (0, 9900) at its own tier (no riser modelled)", "NO NUMBER"),
        n("A-301", "Detail 3 (containment at cabinet) / F-101 note 8", "containment roof 1400 wide, 55.5 thick, "
          "over the contained cold aisle; in-aisle heads under the roof", "1400 / 55.5 / +1890",
          "roofs 1400 x 55.5 at +2000 (A-602 schedule); 16 in-aisle heads, 4 under each roof panel, bodies "
          "+1890 .. +2000"),
        n("A-301", "Detail 4 (in-row CRAH elevation)", "in-row unit on the finished floor, 2000 high, 1200 deep",
          "2000 / 1200", "in-row CRAHs 600 x 1200 x 2000 on the floor (A-601 CRAH schedule)"),
        # ---------------- plan data
        n("A-101", "Overall dimensions", "room internal faces", "27000 x 21000", "room / access-floor extent"),
        n("A-101", "Note 1", "all dimensions in millimetres; do not scale from this drawing", "-",
          "dimensions used as printed; where a size or position is dimensioned on no sheet (column size; "
          "PDU-01..05 x within their scheduled tiles; in-aisle and relocated head positions on F-101) the drawn "
          "value was scaled - those rows are marked SCALED and are assumptions to be confirmed", "NO NUMBER"),
        n("A-101", "Note 2", "cabinet rows located to the row centreline (chain-dashed); width, depth, RU and "
          "quantity per schedule A-601", "-", "row centrelines from the left dimension chain; sizes and "
          "quantities from A-601", "NO NUMBER"),
        n("A-101", "Keyed note 1", "no slab this area; room outline as dimensioned", "-",
          "no tag 1 is placed inside the room on this plan; the room is the dimensioned 27000 x 21000 rectangle "
          "and the access floor and plenum services lie within it", "NO NUMBER"),
        n("A-101", "Keyed note 3", "PDU line; working space per NFPA 70 110.26(A)", "-",
          "PDUs at the east end of each row (x 21000 .. 22762); the 900 working space in front of each is kept "
          "clear (E-101 note 8)", "NO NUMBER"),
        n("A-101", "Note 3 / A-601 note 5", "600 tile grid, origin at the SW internal corner; a tile address is the "
          "tile of the element's SW corner, first column A", "600",
          "Tile property of every rack / CRAH / PDU / column; first and last tiles of every row and the PDU "
          "tiles asserted against the A-601 schedules"),
        n("A-101 / M-101", "Plan tile labels (south and west edges)", "column labels AA AF AK AP AU AZ BE BJ BO BT "
          "every 3000 from the west wall (AA at x 0), row labels 1 6 11 16 21 26", "AA .. BT",
          "conflict with the schedule addresses (A-601: rows D05 .. AG28, PDUs AJ05 .. AK28): those match the "
          "drawn positions only with A = first column (D = x 1800, the row west ends; AJ = x 21000, PDU-01); "
          "the plan labels are read as offset by 26 columns; A = first column governs (A-101 note 3)"),
        n("A-101", "Left dimension chain", "row centrelines from the south wall", "3000 3000 2400 3000 2400 "
          "3000 4200", "rows A..F at y 3000 / 6000 / 8400 / 11400 / 13800 / 16800"),
        n("A-101", "Note 4", "cold aisle 1200 clear, hot aisle 1800 clear", "1200 / 1800",
          "rows 1200 deep (A-601): B/C and D/E cold aisles 1200, A/B, C/D, E/F hot aisles 1800; runs on the "
          "hot-aisle centrelines y 4500 / 9900 / 15300"),
        n("A-101", "Note 5 / keyed note 5", "cross aisle per ANSI/BICSI 002 6.6.4.3 (runs capped at 16 m), east "
          "edge common to every row, door each side", "1200 clear; 16 m", "east edge x 11400 for all rows "
          "(longest continuous cabinet run 8800, row F 11400 .. 20200); containment doors either side of the "
          "break; no equipment in it (tray passes overhead, busway / CHW under the floor)"),
        n("A-101", "Notes 6 / 7, A-601 notes 3 / 6", "rows set out by accumulation from the west end; CU = "
          "in-row CRAH full bay; SP spare left empty; -600 omitted bay", "C1 600, N1 800, CU 600",
          "128 racks (119 C1 + 9 N1), 18 in-row CRAHs CRAH-<row><NN>; QTY / first / last tile asserted"),
        n("A-101", "Distributor bay label", "800 distributor bay", "800",
          "the 9 N1 distributor cabinets are 800 wide (A-601 cabinet type schedule)"),
        n("A-101", "Bottom dimension chain", "perimeter CRAH set-out; longest row extent; PDU line from the east "
          "wall; overall", "8400 7800 8400 / 18400 / 4238 / 27000",
          "CRAH-01..04 x0 600 / 9000 / 16800 / 25200 (tiles B01 P01 AC01 AQ01); row F extent x 1800 .. 20200 = "
          "18400 (asserted); PDU-06 east face 27000 - 4238 = 22762"),
        n("A-601", "Detail 5", "row B bay sequence, 23 cabinets and 3 in-row units, 18000 overall", "18000",
          "row B x 1800 .. 19800 = 18000 (asserted)"),
        n("A-101", "Note 8", "PDU front flush with the front face of the row it serves", "-",
          "PDU y from the row front face", "NO NUMBER"),
        n("E-101", "Plan: PDU positions", "PDUs drawn at the east end of each row; only PDU-06 is dimensioned "
          "(4238 from the east wall)", "PDU-01..05 x0 21000 / 21600 / 21200 / 21600 / 21000 (scaled)",
          "PDU footprints; their tiles AJ05 AK10 AJ14 AK19 AJ23 agree with the A-601 PDU schedule", "SCALED"),
        n("A-101", "Keyed note 2", "west service strip, keep clear of cabinets, carries the service trunks and "
          "their risers", "-", "strip x 0 .. 1800 (west wall to the row west ends at tile D); all three N-S "
          "trunks in it (CT-1 x %s .. 1800 overhead; BW-1 and CHW-1 stacked on x 1500 in the plenum); no riser "
          "needed (each service stays on one level)" % f1(TRUNK_X["CT-1"] - TRAY_W / 2), "NO NUMBER"),
        n("A-101", "Keyed note 4", "area reserved for future cabinet rows, do not model", "-",
          "nothing modelled there except the CHW branch under the floor towards CRAH-04", "NO NUMBER"),
        n("A-101", "Structural grid", "dimensions to column centrelines", "8400 8400 8400",
          "columns at x 8400 / 16800 / 25200, y 8400 / 16800"),
        n("A-101", "Column size", "columns drawn square; the size is dimensioned on no sheet", "600 x 600 (scaled)",
          "IfcColumn 600 x 600 (one tile); scaled despite note 1 because no sheet gives the size - assumption "
          "to be confirmed", "SCALED"),
        n("A-601", "Cabinet schedule", "QTY / depth / RU / height / front faces / kW / load",
          "22 23 18 23 22 20; 1200; 42; 2000; S N S N S N; 8.0; 1363", "Pset_DCM_Rack"),
        n("A-601", "Cabinet type schedule", "C1 600 x 1200 qty 119; N1 800 x 1200 qty 9", "119 / 9",
          "119 C1 + 9 N1 asserted"),
        n("A-602", "Detail 5 (enclosure types - plan)", "C1 600 wide x 1200 deep, N1 800 wide x 1200 deep; front "
          "rail at the heavy line", "600 x 1200 / 800 x 1200",
          "rack footprints; the front face is the heavy line of A-101 note 4 (Facing / RotationDeg)"),
        n("A-601", "Detail 4 (typical cabinet elevation)", "2000 overall, 42U = 1867 (1U = 44.45, EIA/ECA-310-E), "
          "600 wide", "2000 / 1867 = 42U / 600", "racks modelled 2000 high (Height), RU = 42, C1 600 wide"),
        n("A-101", "Detail 2 (contained aisle end)", "end door at each end of the contained aisle - size per "
          "schedule A-601", "-",
          "cross-reference discrepancy: A-601 carries no door schedule and its schedule note 8 puts containment on "
          "A-602; the door size is taken from the A-602 cold-aisle containment schedule (60 x 2055.5), the only "
          "schedule that gives it; doors at both ends of each roof panel", "NO NUMBER"),
        n("A-601", "Schedule note 1", "sizes and ratings only; the sheet does not locate equipment - plan positions "
          "on A-101, elevations on A-301", "-", "positions from A-101 (and the M-101 / E-101 / F-101 plans), "
          "elevations from A-301 / A-602", "NO NUMBER"),
        n("A-601", "Schedule note 2", "cabinet depth varies by row; the A-101 row centreline plus the scheduled "
          "depth gives the footprint", "1200",
          "every row is scheduled 1200 deep: footprints y = centreline -+ 600"),
        n("A-601", "Schedule note 4", "front faces = the direction the cabinet front points; north = +Y on A-101",
          "-", "NORTH = local +Y = rotation 0, SOUTH = 180, rotated about the footprint centre (Pset_DCM_Rack "
          "Facing / FrontDirection / RotationDeg)", "NO NUMBER"),
        n("A-601", "Schedule note 7", "cabinet load and kW per cabinet are design basis only", "8.0 / 1363",
          "carried as properties only (Pset_DCM_Rack kWPerCabinet / LoadKg)"),
        n("A-601", "Schedule note 8", "containment, pathway sections and the vertical datums are scheduled on A-602",
          "-", "all taken from A-602 (containment and pathway schedules, general construction data)", "NO NUMBER"),
        n("A-601", "CRAH schedule", "perimeter 1200 x 900, 100 kW, 20000 m3/h, DN100; in-row 600 x 1200, 50 kW, "
          "9000 m3/h, DN50; height 2000", "1200 x 900 / 600 x 1200 / 2000", "IfcUnitaryEquipment CRAH"),
        n("A-601", "PDU schedule", "762 x 813 x 1959, 225 kVA, tiles AJ05 AK10 AJ14 AK19 AJ23 AK28, 900 front",
          "762 x 813 x 1959", "IfcElectricDistributionBoard; tiles asserted"),
        n("A-602", "Cold-aisle containment schedule", "2 roof panels per aisle, roof 1400 wide x 55.5, underside "
          "2000, 4 end doors 60 x 2055.5", "1400 / 55.5 / 2000 / 60 x 2055.5", "CAC-BC and CAC-DE: roof panels "
          "x 1800..10200 and 11400..19800, doors at both ends of each panel"),
        n("A-602", "Schedule note 1", "the pathway section schedule gives section sizes and the zone each service "
          "may occupy; routing is the contractor's", "-", "section sizes and zones as scheduled (rows below)",
          "NO NUMBER"),
        n("A-602", "Schedule note 2", "general construction data fixes the vertical datums for the whole set; "
          "where a section and this schedule disagree, this schedule governs", "-",
          "datums from the general construction data; no disagreement found (the deflector is not in the "
          "schedule: +3574.6 from section 1, detail 4 +3575 rounded)", "NO NUMBER"),
        n("A-602", "Schedule note 3", "containment roof width is the aisle width plus the overhang onto the "
          "cabinet tops each side, not the aisle width", "-",
          "roof 1400 (schedule) = aisle 1200 + 2 x 100 overhang: roofs y 6500 .. 7900 and 11900 .. 13300",
          "NO NUMBER"),
        n("A-602", "Schedule note 4", "roof underside measured from finished floor; the roof is a fixed "
          "obstruction wider than 1200; see F-101 for the head line beneath it", "1200",
          "roof underside +2000; in-aisle heads beneath both roofs (F-101 note 8); no route element under or "
          "inside the containment"),
        n("A-602", "Schedule note 5", "containment supplied as a kit; panel count per aisle, not per row", "-",
          "2 roof panels and 4 end doors per aisle, 2 aisles", "NO NUMBER"),
        n("F-101", "Note 1", "63 ceiling heads and 16 in-aisle heads", "63 + 16", "79 IfcFireSuppressionTerminal"),
        n("F-101", "Plan: ceiling head grid", "pendent heads 3000 typical both ways, 1500 from the walls",
          "3000; 1500", "63 ceiling heads at x 1500 + 3000 i, y 1500 + 3000 j (two relocated, below)"),
        n("F-101", "Note 2 / E-101 note 2 / M-101 note 2", "cabinets screened for reference", "-",
          "cabinets modelled from A-101 / A-601", "NO NUMBER"),
        n("F-101", "Note 3", "wet-pipe system; a head interrupted by structure is relocated to the nearest clear "
          "tile, not omitted, so the grid is not perfectly regular", "-",
          "the two heads at columns B2 / C2 are relocated; see the next two rows for where", "NO NUMBER"),
        n("F-101", "Detail 2 (head at structure)", "1500 keep-out round the column; column keep-out - head "
          "relocated clear", "1500",
          "CONFLICT within F-101: the plan draws the relocated heads at the column corners, inside a 1500 "
          "keep-out centred on the column. Reading adopted: positions as drawn on the plan (the plan is the "
          "only document that locates the heads and the background is rebuilt as drawn); the alternative "
          "(nearest clear tile centre outside the keep-out, (15900, 16500) / (25500, 15900)) is not modelled. "
          "Route impact: none either way - nearest CT-1 edge %s in plan from the drawn heads, %s from the "
          "alternative positions, and the standoff zone below every deflector is empty. To be confirmed by "
          "the fire-protection designer." % (f1(drawn_gap), f1(alt_gap))),
        n("F-101", "Plan: relocated heads", "heads at columns B2 / C2 drawn at the column corners",
          "(16435, 16500) / (25500, 16435) (scaled)", "modelled as drawn, Relocated = TRUE", "SCALED"),
        n("F-101", "Plan: in-aisle heads", "4 heads under each containment roof panel", "x 2300 + k 7400/3 and "
          "11900 + k 7400/3, y 7200 / 12600 (scaled)", "16 in-aisle heads at the scaled positions", "SCALED"),
        n("F-101", "Note 6", "20.9 m2 per head maximum and 4600 maximum spacing (NFPA 13 table 10.2.4.2.1(a))",
          "20.9 / 4600", "background as drawn (3000 x 3000 = 9 m2); no route element changes it"),
        n("F-101", "Coverage check table", "ceiling heads 63; in-aisle heads 16 (NFPA 13 10.2.7.4.2); spacing X / "
          "Y 4600 max; area per head 20.9 m2 max; from wall 2300 max (NFPA 13)", "4600 / 20.9 / 2300",
          "met by the background as drawn: heads 3000 apart, 9 m2 each, 1500 from the walls (<= 2300); the "
          "table's THIS PLAN column (63 / 63 / 0.0 / 2300 for spacing X, spacing Y, area and from wall) does "
          "not describe this plan and is not used"),
        n("F-101", "Note 7", "no sprinklers below the access floor", "-", "none modelled", "NO NUMBER"),
        # ---------------- services
        n("A-602", "Pathway section schedule CT-1 / E-101 note 5", "telecom ladder tray 683 W x 127 H outside, "
          "610 nominal, overhead or plenum, 300 from power", "683 x 127", "CT-1 IfcCableCarrierSegment overhead "
          "+%s .. +%s, %.3f m" % (f1(tray_lo), f1(tray_hi), seg_len["CT-1"] / 1000)),
        n("A-602", "Pathway section schedule BW-1 / E-101 note 4", "busway 128 W x 147 H, overhead or plenum, "
          "support at 1500 maximum (NFPA 70 article 368)", "128 x 147; 1500",
          "BW-1 IfcCableSegment plenum upper tier %s .. %s, %.3f m; %d strut brackets (41 x 41, 600 long) on the "
          "pedestal grid at 1200 c/c, both ends on the access-floor pedestals either side; largest gap between "
          "supports / to a segment end %s; through every tee / bend the busway length between the nearest "
          "supports either side <= %s, every fitting within %s of a support"
          % (f1(bus_lo), f1(bus_hi), seg_len["BW-1"] / 1000, len(sup), f1(sup_gap), f1(j_max), f1(j_fit))),
        n("A-602", "Pathway section schedule CHW-1 / M-101 note 4", "main DN100 (NPS 4), bare OD 114.3, insulate "
          "25 min (ASHRAE 90.1 table 6.8.3-2), jacket to the next ASTM C585 size: OD over insulation 168.3, "
          "which is what must be coordinated for clash", "DN100 / 114.3 / 25 / 168.3",
          "CHW-1 IfcPipeSegment body = the 168.3 OD over insulation (it contains 114.3 + 2 x 25.4 = 165.1; "
          "32-sided prism circumscribing 168.3, flats on the axes); Pset_DCM_Service BodyIncludesInsulation = "
          "TRUE and no separate insulation thickness, so the insulation is not counted twice; plenum lower tier "
          "%s .. %s (water below power), %.3f m. Also checked with a further 25.4 added radially (219.1): "
          "access space to BW-1 %s >= 300, %s above the slab"
          % (f1(pipe_lo), f1(pipe_hi), seg_len["CHW-1"] / 1000, f1(bus_lo - pipe_hi - infl),
             f1(pipe_lo - infl - SLAB_TOP))),
        n("ANSI/TIA-569 (cited by TIA-942)", "Access space between stacked pathways", "300 between stacked "
          "pathways", "300", "BW-1 underside %s to CHW-1 top %s: %s; to the underside of the busway brackets %s: %s"
          % (f1(bus_lo), f1(pipe_hi), f1(bus_lo - pipe_hi), f1(brk_lo), f1(brk_lo - pipe_hi))),
        n("E-101", "Plan: busway / telecom entry", "BUSWAY FEED + TELECOM RISER ENTRY at the west wall, "
          "9900 from the south wall", "9900",
          "plan point (0, 9900) - no elevation is given on a plan (A-301 note 7); BW-1 and CT-1 start on the "
          "wall x = 0 at y = 9900 at their own tiers (BW-1 %s .. %s, CT-1 +%s .. +%s); the riser / feed at "
          "the wall is not modelled" % (f1(bus_lo), f1(bus_hi), f1(tray_lo), f1(tray_hi))),
        n("M-101", "Plan: chilled-water entry", "CHW SUPPLY + RETURN ENTRY, 2 x DN100, at the west wall, 9900 from "
          "the south wall", "2 x DN100; 9900",
          "plan point (0, 9900) (A-301 note 7); one CHW-1 network modelled from x = 0, y = 9900 at %s: supply "
          "and return share one route, the second (return) pipe is not modelled as a separate network"
          % f1(PIPE_ZC)),
        n("E-101", "Note 3", "busway enters the room as shown and shall serve every cabinet row", "-",
          "BW-1 runs alongside every cabinet row on the hot-aisle centrelines (>= 85 % of the racks of every "
          "row wholly alongside)", "NO NUMBER"),
        n("E-101", "One-line 3 (power one-line)", "service entry -> busway BW-1 128 x 147 -> PDU-01 .. PDU-06 "
          "225 kVA -> rows A .. F", "225 kVA",
          "NOT MODELLED: BW-1 does not reach the PDUs - its runs end at x %s / %s / %s and the PDUs stand at "
          "x 21000 .. 22762; plan gap from the busway to each PDU footprint %s; the busway-to-PDU feeds are an "
          "open item for the electrical contractor (no take-off or feeder is modelled)"
          % (f1(RUN_END["AB"]), f1(RUN_END["CD"]), f1(RUN_END["EF"]), ", ".join(pdu_txt))),
        n("E-101", "Note 6", "300 clear between telecom tray and busway on at least one axis (ANSI/TIA-942 7.3.1 "
          "table 2)", "300", "vertical gap %s everywhere (tray overhead, busway in the plenum)" % f1(tray_lo - bus_hi)),
        n("E-101", "Note 7 / M-101 note 5", "the 1800 above each PDU, over its full footprint, is dedicated "
          "electrical space (NFPA 70 110.26(E)); no piping in it", "1800", "no pipe above the floor anywhere"),
        n("E-101", "Note 8 / detail 2", "900 working space clear at every PDU front (NEC 110.26(A)), shown dashed",
          "900", "no route element above the floor below +%s; none over or in front of any PDU" % f1(tray_lo)),
        n("E-101", "Note 1 / M-101 note 1", "PDUs shown solid; CRAH units shown solid", "-",
          "modelled as solid equipment boxes", "NO NUMBER"),
        n("M-101", "Note 3", "chilled-water supply and return enter as shown and shall be piped to every CRAH unit "
          "- the perimeter gallery and the in-row units alike; run a header along every cabinet row to pick up "
          "its in-row units; routing otherwise the contractor's", "-",
          "header along every cabinet row (hot-aisle runs 1500 off each row centreline) and branches towards the "
          "perimeter units; the pipe is NOT taken into any unit: plan gap from the pipe to the perimeter units "
          "%s; every in-row unit lies wholly alongside its row header, %s from the unit centre in plan (%s "
          "from the unit face to the pipe surface); the unit connections and in-row take-offs are not "
          "modelled; every CRAH centre within %s of the pipe centreline in 3D (task gate %s)"
          % (", ".join(crah_txt), f1(ir_plan), f1(ir_gap), f1(worst3d), f1(CRAH_REACH)), "NO NUMBER"),
        n("M-101", "Detail 2 (in-row CRAH at row)", "914 service clearance in front of each in-row unit", "914",
          "kept clear: no route element above the floor below +%s; BW-1 and CHW-1 under the floor" % f1(tray_lo)),
        n("M-101", "Chilled-water consumers table", "rows A .. F: 3 units, 150 kW, DN50 branch each; perimeter: "
          "4 units, 400 kW, DN100", "DN50 / DN100",
          "branch sizes of the (not modelled) unit take-offs; 18 in-row + 4 perimeter CRAHs modelled; the "
          "header is the DN100 main of note 4"),
        n("M-101", "Note 6", "maintain the sprinkler standoff per F-101 and the clear height per section 1/A-301",
          "-", "see the A-602 standoff (460) and clear height (2600) rows", "NO NUMBER"),
        n("Task / contract", "Classes and property sets", "no class / property-set contract table is among the "
          "project files", "-",
          "classes used: IfcCovering FLOORING, IfcColumn, IfcFurniture USERDEFINED 'Rack', IfcUnitaryEquipment "
          "'CRAH', IfcElectricDistributionBoard 'PDU', IfcBuildingElementProxy 'Containment', IfcDoor, "
          "IfcFireSuppressionTerminal SPRINKLER, IfcCableCarrierSegment CABLETRAYSEGMENT, IfcCableSegment "
          "BUSBARSEGMENT, IfcPipeSegment RIGIDSEGMENT, IfcElementAssembly 'BuswaySupport'; property sets "
          "Pset_DCM_AccessFloor / Column / Rack / CRAH / PDU / Containment / Sprinkler / Service / Support, "
          "Qto_DCM_Segment", "NO NUMBER"),
    ]
    return {"project": "MDC-2026-014 DATA HALL 1",
            "units": "mm; elevations above finished floor (+0 = top of access-floor panel)",
            "route_length_m": {k: round(v / 1000.0, 3) for k, v in sorted(seg_len.items())},
            "route_length_total_m": round(sum(seg_len.values()) / 1000.0, 3),
            "row_coverage_racks_wholly_alongside_min_over_services": cov,
            "crah_reach_worst_3d_mm": round(worst3d, 1),
            "notes": notes}


if __name__ == "__main__":
    model = build_model()
    model.finish(OUT_PATH)
    if WRITE_RECONCILIATION:
        with open(os.path.join(HERE, "reconciliation.json"), "w") as fh:
            json.dump(reconciliation(), fh, indent=1)
