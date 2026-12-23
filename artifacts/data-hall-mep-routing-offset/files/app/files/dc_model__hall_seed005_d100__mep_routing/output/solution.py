#!/usr/bin/env python3
"""Data hall seed005_d100 -- hall rebuild + under-floor MEP routing (IFC4, millimetres).

Writes ONE IFC4 file to sys.argv[1] (default: model.ifc next to this script) as the last thing it
does; before that it writes reconciliation.json (drawing note -> how it was applied, conflicts,
RFIs, diagnostics) into the same folder as that IFC file.  Pure ifcopenshell + numpy, deterministic (uuid5 GlobalIds, fixed header time stamp),
no network, no drawing files read -- every value below was read off sheets A-101, A-301, A-601,
A-602, E-101, F-101 and M-101 and is baked in as a literal.

Datum: z = 0 is finished floor = top of the 35 mm access-floor panel (A-301 note 1, A-602 general
construction data).  Structural slab top -600, ceiling soffit +3050, ceiling-head deflectors 25.4
below the soffit (+3024.6), 460 standoff below every deflector, 2600 minimum clear height.
3024.6 - 460 = 2564.6 < 2600, so there is NO overhead pathway zone in this hall (A-602 detail 4):
all three services run in the access-floor plenum, tops at -65 (30 mm below the panel underside
at -35; A-301 note 3 / ANSI/TIA-942-B 8.6.2 require 20 minimum).  Different services never overlap
in plan (two pathways stacked in a 545 mm plenum cannot keep the 300 mm access space), the telecom
tray and the busway keep >= 300 mm in plan (E-101 note 6), BW-1 runs beneath every PDU (E-101
detail 3 one-line) and CHW-1 ends beneath every perimeter CRAH and passes every in-row CRAH.
"""
import json
import math
import os
import sys
import uuid

import numpy as np
import ifcopenshell
import ifcopenshell.guid

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "model.ifc")

# ----------------------------------------------------------------------------------------------
# 1. Drawing data (literals)
# ----------------------------------------------------------------------------------------------
TILE = 600.0                                  # A-101 note 3: 600 tile grid, origin SW internal corner
ROOM = [(0.0, 0.0), (27000.0, 0.0), (27000.0, 15600.0), (18600.0, 15600.0), (18600.0, 24000.0),
        (0.0, 24000.0)]                       # A-101 / E-101 / F-101 room outline (L-shaped)
Z_SLAB = -600.0                               # A-602: top of structural slab
Z_PANEL_UNDERSIDE = -35.0                     # 35 mm access-floor panel, top at +-0
Z_SOFFIT = 3050.0                             # ceiling slab soffit
DEFLECTOR_BELOW_SOFFIT = 25.4                 # A-301 section 1
Z_DEFLECTOR = Z_SOFFIT - DEFLECTOR_BELOW_SOFFIT   # 3024.6 (A-602 detail 4 rounds to +3025)
CLEAR_HEIGHT = 2600.0                         # ANSI/TIA-942, nothing below
STANDOFF = 460.0                              # clear below every deflector
UF_CLEAR_MIN = 20.0                           # A-301 note 3: tray top >= 20 below the panel underside
UF_TOP = Z_PANEL_UNDERSIDE - 30.0             # -65: every service top 30 below the panel (10 margin)

ENTRY = (0.0, 12470.0)                        # M-101 CHW S+R entry 2 x DN100; E-101 busway feed +
                                              # telecom riser entry -- west wall, 12470 from south wall

# structural grid (A-101 "dimensions to column centrelines" 7050 / 7200 / 7200 both ways)
GRID_X = {"A": 7050.0, "B": 14250.0, "C": 21450.0}
GRID_Y = {"1": 7050.0, "2": 14250.0, "3": 21450.0}
COLUMNS = [("A", "3"), ("B", "3"), ("A", "2"), ("B", "2"), ("C", "2"), ("A", "1"), ("B", "1"), ("C", "1")]
COL_SIZE = 600.0                              # column drawn one tile square on M/E/F-101

# cabinet types (A-601 cabinet type schedule): width, depth
CAB_TYPES = {"C2": (600.0, 1070.0, "SERVER CABINET, 600 WIDE, SHALLOW"),
             "C1": (600.0, 1200.0, "SERVER CABINET, 600 WIDE"),
             "N2": (800.0, 1070.0, "DISTRIBUTOR CABINET, 800 WIDE, SHALLOW"),
             "N1": (800.0, 1200.0, "DISTRIBUTOR CABINET, 800 WIDE")}
CAB_HEIGHT = 2000.0
CAB_RU = 42
CAB_KW = 8.0
CAB_LOAD = 1363.0

# A-601 cabinet schedule + A-101 row centrelines (left dimension chain 3000/2935/2465/2935)
ROWS = {
    "A": dict(y=3000.0, depth=1200.0, faces="SOUTH", qty=26, first="D05", last="AJ05",
              seq="4C1 CU 4C1 N1 4C1 CU CA 7C1 SP CU 6C1"),
    "B": dict(y=5935.0, depth=1070.0, faces="NORTH", qty=21, first="D10", last="AI10",
              seq="4C2 CU 3C2 2X600 2C2 2N2 CU CA 2C2 2X600 3C2 CU SP 5C2 2X600"),
    "C": dict(y=8400.0, depth=1200.0, faces="SOUTH", qty=20, first="D14", last="AH14",
              seq="4C1 CU 3C1 2X600 2C1 CU 2C1 CA N1 2X600 4C1 SP CU 4C1 2X600"),
    "D": dict(y=11335.0, depth=1070.0, faces="NORTH", qty=27, first="D19", last="AK19",
              seq="5C2 CU 3C2 2N2 3C2 CU CA 8C2 SP CU 6C2"),
}
ROW_X0 = 1800.0                               # first tile column D (Excel-style A=0): x 1800
CROSS_AISLE_EAST = 12600.0                    # A-101 note 5: east edge common to every row

# perimeter CRAH gallery (A-601 CRAH schedule tiles B01, P01, AC01, AQ01; 1200 x 900, face NORTH)
PERIM_CRAH = [("CRAH-01", "B01"), ("CRAH-02", "P01"), ("CRAH-03", "AC01"), ("CRAH-04", "AQ01")]
CRAH_H = 2000.0

# PDUs (A-601 PDU schedule: 762 x 813, 1959 high, 225 kVA; front flush with the row front, A-101
# note 8; x = 1800 east of the row's last cabinet, inside the scheduled tile)
PDUS = [("PDU-01", "A", "AN05", 23400.0), ("PDU-02", "B", "AM10", 22800.0),
        ("PDU-03", "C", "AL14", 22400.0), ("PDU-04", "D", "AO19", 24000.0)]
PDU_W, PDU_D, PDU_H = 762.0, 813.0, 1959.0
PDU_SPACE = 1800.0                            # E-101 note 7 dedicated electrical space above PDU

# cold-aisle containment CAC-BC (A-602 schedule + A-101 plan): roof 1530 wide (aisle + overhang
# onto the cabinet tops), 55.5 thick, underside +2000, 4 roof panels, 4 end doors 60 x 2055.5.
# Containment stops and restarts at the cross aisle with a door each side (A-101 plan note 5); the
# roof is interrupted by columns A/1 and B/1 standing in the aisle.  Door x is not dimensioned:
# door 1 just outside the row start (A-101 detail 2: door face on the cabinet end face), door 4 on
# row B's last cabinet, door 3 on the cross-aisle east edge 12600, door 2 on row B's west-part end
# 11200 -- the scaled mark (~11530) would leave 1040 against the written "1200 CLEAR" (RFI-01).
AISLE_S, AISLE_N = 6470.0, 7800.0             # row B front .. row C front
ROOF_S, ROOF_N = 6370.0, 7900.0               # 1530 wide
ROOF_UNDERSIDE, ROOF_T = 2000.0, 55.5
DOOR_T, DOOR_H = 60.0, 2055.5
DOOR_X = [1740.0, 11200.0, 12600.0, 21000.0]  # west face of each door
ROOF_PANELS = [(1800.0, 6750.0), (7350.0, 11200.0), (12660.0, 13950.0), (14550.0, 21000.0)]
CROSS_AISLE_CLEAR = 1200.0                    # A-101 plan callout "1200 CLEAR" (BICSI 002 6.6.4.3)
INAISLE_Y = 7135.0                            # aisle centreline
INAISLE_DEFLECTOR = 1890.0                    # A-301 detail 3: in-aisle head +1890 (110 below roof)
INAISLE_X = [2295.0, 4275.0, 6230.0, 7830.0, 10880.0, 13270.0, 15030.0, 16855.0, 18680.0, 20480.0]

# ceiling heads (F-101: 1250 from the walls, 2500 typical; relocated heads as drawn)
HEAD_ROWS = []
for _y in (1250.0, 3750.0, 6250.0, 8750.0, 11250.0):
    HEAD_ROWS += [(1250.0 + 2500.0 * i, _y) for i in range(11)]
HEAD_ROWS += [(x, 13750.0) for x in (1250.0, 3750.0, 6250.0, 8750.0, 11250.0, 13750.0, 16250.0, 21250.0)]
HEAD_ROWS += [(x, 14350.0) for x in (18750.0, 23750.0, 26250.0)]
for _y in (16250.0, 18750.0, 21250.0, 23750.0):
    HEAD_ROWS += [(x, _y) for x in (1250.0, 3750.0, 6250.0, 8750.0, 11250.0, 13750.0, 17350.0)]
HEAD_D = 60.0

# pathway sections (A-602 pathway section schedule; E-101 notes 4-5; M-101 note 4)
TRAY_W, TRAY_H = 683.0, 127.0                 # CT-1 ladder tray, 610 nominal
BUS_W, BUS_H = 128.0, 147.0                   # BW-1 busway
PIPE_OD_BARE, PIPE_INS_MIN = 114.3, 25.0      # CHW-1 DN100 steel, insulation 25 min
PIPE_OD = 168.3                               # jacket to next ASTM C585 size: clash envelope
PIPE_R = PIPE_OD / 2.0
BUS_SUPPORT_MAX = 1500.0                      # E-101 note 4 (NFPA 70 art. 368)
BUS_SUPPORT_PITCH = 1400.0
TRAY_Z = UF_TOP - TRAY_H / 2.0                # -128.5
BUS_Z = UF_TOP - BUS_H / 2.0                  # -138.5
PIPE_Z = UF_TOP - PIPE_R                      # -149.15
PEDESTAL = 600.0                              # A-301 detail 2: pedestals on the 600 tile grid (not modelled)
PIPE_PAIR_GAP = 50.0                          # S+R pair: clear gap assumed between the two jackets

# ----------------------------------------------------------------------------------------------
# 2. Routing (centrelines, butt joints: every segment ends exactly on the face it meets)
# ----------------------------------------------------------------------------------------------
# Planar nest -- no service crosses another (two pathways stacked in the 545 plenum cannot keep the
# 300 access space), each service one tree from the entry:
#   CT-1  comb: trunk on the west wall (A-101 keyed note 2 service strip), teeth east along the A/B
#         and C/D hot aisles, ending 386 short of the busway trunk.
#   BW-1  wraps the tray: lead-in on the entry point, riser in the west strip, C/D run, east trunk
#         beneath PDU-02 and PDU-03, A/B run, spurs beneath PDU-01 and PDU-04 (E-101 detail 3).
#   CHW-1 wraps the busway: lead-in north of the busway, riser in the west strip, C/D header, round
#         PDU-04 to the east trunk (ends beneath CRAH-04), round PDU-01 back to the A/B header;
#         branches end beneath CRAH-01 / -02 / -03 (M-101 note 3).
# Aisle stacks south to north: A/B aisle CHW 4000, BW 4316, CT 5051.5; C/D aisle CT 9346.5, BW 10084,
# CHW 10400.  Busway and CHW lie between pedestal lines (600 grid, >= 50 clear); the 683 tray cannot.
T_TRUNK_X = TRAY_W / 2.0                      # 341.5: x 0..683 against the west wall
T_Y_AB, T_Y_CD = 5051.5, 9346.5               # boxes 4710..5393 and 9005..9688
T_X_END = 22550.0                             # 386 clear of the busway trunk (x 22936)
T_TRUNK_TOP = 12050.0                         # 356 below the busway lead-in (12406)
B_LEAD_Y = 12470.0                            # lead-in centred on the entry point, box 12406..12534
B_RISER_X = 1080.0                            # box 1016..1144: 333 east of the tray trunk
B_Y_CD, B_Y_AB = 10084.0, 4316.0              # boxes 10020..10148 and 4252..4380 (332 / 330 from CT-1)
B_AB_WEST = 1800.0                            # A/B run starts at the row start
B_TRUNK_X = 23000.0                           # box 22936..23064: beneath PDU-02 and PDU-03
B_SPUR1_X, B_SPUR1_END = 23700.0, 2806.5      # beneath PDU-01 (23400..24162 x 2400..3213), ends at its centre
B_SPUR4_X, B_SPUR4_END = 24300.0, 11463.5     # beneath PDU-04 (24000..24762 x 11057..11870), ends at its centre
W_LEAD_Y = 12750.0                            # jacket 12665.85..12834.15
W_RISER_X = 1400.0                            # jacket 1315.85..1484.15
W_Y_CD, W_Y_AB = 10400.0, 4000.0              # C/D and A/B headers
W_JOG_CD_X, W_Y_NORTH = 23600.0, 12200.0      # round the north side of PDU-04
W_JOG_AB_X, W_Y_SOUTH = 23150.0, 2100.0       # round the south side of PDU-01
W_TRUNK_X = 25500.0                           # east trunk, ends beneath CRAH-04 (25200..26400)
W_BRANCH_X = [1000.0, 9900.0, 17700.0]        # CRAH-01 (L end of the A/B header), CRAH-02, CRAH-03
W_BRANCH_END = 450.0                          # centre line of the perimeter CRAHs (y 0..900)

hb, hp, ht = BUS_W / 2.0, PIPE_R, TRAY_W / 2.0
TR, BW, PI = ("rect", TRAY_W, TRAY_H), ("rect", BUS_W, BUS_H), ("circ", PIPE_OD)
SEGMENTS = [
    # service, name, p0, p1, section[, profile RefDirection = side another segment's end face touches]
    ("CT-1", "CT-1-001", (T_TRUNK_X, T_Y_AB + ht, TRAY_Z), (T_TRUNK_X, T_TRUNK_TOP, TRAY_Z), TR),
    ("CT-1", "CT-1-002", (0.0, T_Y_AB, TRAY_Z), (T_X_END, T_Y_AB, TRAY_Z), TR),
    ("CT-1", "CT-1-003", (TRAY_W, T_Y_CD, TRAY_Z), (T_X_END, T_Y_CD, TRAY_Z), TR),

    ("BW-1", "BW-1-001", (0.0, B_LEAD_Y, BUS_Z), (B_RISER_X - hb, B_LEAD_Y, BUS_Z), BW),
    ("BW-1", "BW-1-002", (B_RISER_X, B_Y_CD + hb, BUS_Z), (B_RISER_X, B_LEAD_Y + hb, BUS_Z), BW),
    ("BW-1", "BW-1-003", (B_RISER_X - hb, B_Y_CD, BUS_Z), (B_SPUR4_X + hb, B_Y_CD, BUS_Z), BW),
    ("BW-1", "BW-1-004", (B_SPUR4_X, B_Y_CD + hb, BUS_Z), (B_SPUR4_X, B_SPUR4_END, BUS_Z), BW),
    ("BW-1", "BW-1-005", (B_TRUNK_X, B_Y_AB + hb, BUS_Z), (B_TRUNK_X, B_Y_CD - hb, BUS_Z), BW),
    ("BW-1", "BW-1-006", (B_AB_WEST, B_Y_AB, BUS_Z), (B_SPUR1_X + hb, B_Y_AB, BUS_Z), BW),
    ("BW-1", "BW-1-007", (B_SPUR1_X, B_SPUR1_END, BUS_Z), (B_SPUR1_X, B_Y_AB - hb, BUS_Z), BW),

    ("CHW-1", "CHW-1-001", (0.0, W_LEAD_Y, PIPE_Z), (W_RISER_X - hp, W_LEAD_Y, PIPE_Z), PI),
    ("CHW-1", "CHW-1-002", (W_RISER_X, W_Y_CD + hp, PIPE_Z), (W_RISER_X, W_LEAD_Y + hp, PIPE_Z), PI, (-1.0, 0.0, 0.0)),
    ("CHW-1", "CHW-1-003", (W_RISER_X - hp, W_Y_CD, PIPE_Z), (W_JOG_CD_X + hp, W_Y_CD, PIPE_Z), PI, (0.0, 1.0, 0.0)),
    ("CHW-1", "CHW-1-004", (W_JOG_CD_X, W_Y_CD + hp, PIPE_Z), (W_JOG_CD_X, W_Y_NORTH - hp, PIPE_Z), PI),
    ("CHW-1", "CHW-1-005", (W_JOG_CD_X - hp, W_Y_NORTH, PIPE_Z), (W_TRUNK_X + hp, W_Y_NORTH, PIPE_Z), PI, (0.0, -1.0, 0.0)),
    ("CHW-1", "CHW-1-006", (W_TRUNK_X, W_BRANCH_END, PIPE_Z), (W_TRUNK_X, W_Y_NORTH - hp, PIPE_Z), PI, (-1.0, 0.0, 0.0)),
    ("CHW-1", "CHW-1-007", (W_JOG_AB_X - hp, W_Y_SOUTH, PIPE_Z), (W_TRUNK_X - hp, W_Y_SOUTH, PIPE_Z), PI, (0.0, 1.0, 0.0)),
    ("CHW-1", "CHW-1-008", (W_JOG_AB_X, W_Y_SOUTH + hp, PIPE_Z), (W_JOG_AB_X, W_Y_AB - hp, PIPE_Z), PI),
    ("CHW-1", "CHW-1-009", (W_BRANCH_X[0] + hp, W_Y_AB, PIPE_Z), (W_JOG_AB_X + hp, W_Y_AB, PIPE_Z), PI, (0.0, -1.0, 0.0)),
    ("CHW-1", "CHW-1-010", (W_BRANCH_X[0], W_BRANCH_END, PIPE_Z), (W_BRANCH_X[0], W_Y_AB + hp, PIPE_Z), PI, (1.0, 0.0, 0.0)),
    ("CHW-1", "CHW-1-011", (W_BRANCH_X[1], W_BRANCH_END, PIPE_Z), (W_BRANCH_X[1], W_Y_AB - hp, PIPE_Z), PI),
    ("CHW-1", "CHW-1-012", (W_BRANCH_X[2], W_BRANCH_END, PIPE_Z), (W_BRANCH_X[2], W_Y_AB - hp, PIPE_Z), PI),
]
SERVICE_INFO = {
    "CT-1": dict(cls="IfcCableCarrierSegment", ptype="CABLELADDERSEGMENT", service="TELECOM",
                 desc="CABLE TRAY, LADDER 683 W x 127 H OUTSIDE, 610 NOMINAL", system="DATA"),
    "BW-1": dict(cls="IfcCableSegment", ptype="BUSBARSEGMENT", service="POWER",
                 desc="BUSWAY 128 W x 147 H", system="ELECTRICAL"),
    "CHW-1": dict(cls="IfcPipeSegment", ptype="RIGIDSEGMENT", service="CHILLED WATER",
                  desc="STEEL PIPE DN100 OD 114.3, INSULATED, JACKET OD 168.3", system="CHILLEDWATER"),
}


# ----------------------------------------------------------------------------------------------
# 3. Derived hall layout
# ----------------------------------------------------------------------------------------------
def col_index(letters):
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def tile_of(addr):
    i = 0
    while addr[i].isalpha():
        i += 1
    return col_index(addr[:i]), int(addr[i:]) - 1


def tile_address(x, y):
    c = int(math.floor(x / TILE + 1e-9)) + 1
    s = ""
    while c > 0:
        c, r = divmod(c - 1, 26)
        s = chr(65 + r) + s
    return "%s%02d" % (s, int(math.floor(y / TILE + 1e-9)) + 1)


def expand(seq):
    out = []
    for term in seq.split():
        if term == "CA":
            out.append("CA")
            continue
        n, t = 1, term
        if t[0].isdigit():
            n, t = int(t[0]), t[1:]
        out += [t] * n
    return out


RACKS, INROW = [], []
for r, d in ROWS.items():
    x = ROW_X0
    nr = nc = 0
    y0, y1 = d["y"] - d["depth"] / 2.0, d["y"] + d["depth"] / 2.0
    for bay, t in enumerate(expand(d["seq"]), 1):
        if t == "CA":
            x = CROSS_AISLE_EAST
            continue
        w = 800.0 if t in ("N1", "N2") else 600.0
        if t in CAB_TYPES:
            nr += 1
            RACKS.append(dict(tag="RACK-%s%02d" % (r, nr), row=r, bay=bay, type=t, x0=x, x1=x + w, y0=y0, y1=y1,
                              faces=d["faces"]))
        elif t == "CU":
            nc += 1
            INROW.append(dict(tag="CRAH-%s%02d" % (r, nc), row=r, bay=bay, x0=x, x1=x + w, y0=y0, y1=y1,
                              faces=d["faces"]))
        x += w
    assert nr == d["qty"], (r, nr)
    assert tile_address(RACKS[-nr]["x0"], y0) == d["first"], (r, tile_address(RACKS[-nr]["x0"], y0))
    assert tile_address(RACKS[-1]["x0"], y0) == d["last"], (r, tile_address(RACKS[-1]["x0"], y0))

CRAHS = []
for tag, addr in PERIM_CRAH:
    cx, cy = tile_of(addr)
    CRAHS.append(dict(tag=tag, row=None, x0=cx * TILE, x1=cx * TILE + 1200.0, y0=cy * TILE, y1=cy * TILE + 900.0,
                      faces="NORTH", placement="PERIMETER", plan="1200 x 900", cap=100.0, air=20000.0,
                      branch="DN100", addr=addr))
for u in INROW:
    CRAHS.append(dict(tag=u["tag"], row=u["row"], x0=u["x0"], x1=u["x1"], y0=u["y0"], y1=u["y1"],
                      faces=u["faces"], placement="IN ROW " + u["row"],
                      plan="600 x %d" % round(u["y1"] - u["y0"]), cap=50.0, air=9000.0, branch="DN50",
                      addr=tile_address(u["x0"], u["y0"])))

PDU_LIST = []
for tag, row, addr, x0 in PDUS:
    d = ROWS[row]
    if d["faces"] == "SOUTH":
        y0 = d["y"] - d["depth"] / 2.0          # front (south face) flush with the row front
    else:
        y0 = d["y"] + d["depth"] / 2.0 - PDU_D  # front (north face) flush with the row front
    assert tile_address(x0, y0) == addr, (tag, tile_address(x0, y0))
    PDU_LIST.append(dict(tag=tag, row=row, addr=addr, x0=x0, x1=x0 + PDU_W, y0=y0, y1=y0 + PDU_D, faces=d["faces"]))

HEADS = [dict(tag="SPK-%03d" % (i + 1), x=x, y=y, defl=Z_DEFLECTOR, top=Z_SOFFIT, kind="CEILING",
              relocated=(y in (14350.0,) or x == 17350.0)) for i, (x, y) in enumerate(HEAD_ROWS)]
HEADS += [dict(tag="SPK-%03d" % (len(HEAD_ROWS) + i + 1), x=x, y=INAISLE_Y, defl=INAISLE_DEFLECTOR,
               top=ROOF_UNDERSIDE, kind="IN-AISLE", relocated=False) for i, x in enumerate(INAISLE_X)]
assert len(HEADS) == 104

# ----------------------------------------------------------------------------------------------
# 4. IFC writer
# ----------------------------------------------------------------------------------------------
NS = uuid.UUID("5d0c1b7e-9f3a-4c2e-8b61-3a7d9e2f4c15")
f = ifcopenshell.file(schema="IFC4")
f.header.file_name.name = "dc_model_hall_seed005_d100.ifc"
f.header.file_name.time_stamp = "2026-07-27T00:00:00"
f.header.file_name.author = ("",)
f.header.file_name.organization = ("",)
f.header.file_description.description = ("ViewDefinition [DesignTransferView]",)


def gid(key):
    return ifcopenshell.guid.compress(uuid.uuid5(NS, str(key)).hex)


O3 = f.createIfcCartesianPoint((0.0, 0.0, 0.0))
O2 = f.createIfcCartesianPoint((0.0, 0.0))
DZ = f.createIfcDirection((0.0, 0.0, 1.0))
DX = f.createIfcDirection((1.0, 0.0, 0.0))
WCS = f.createIfcAxis2Placement3D(O3, DZ, DX)
units = f.createIfcUnitAssignment([
    f.createIfcSIUnit(None, "LENGTHUNIT", "MILLI", "METRE"),
    f.createIfcSIUnit(None, "AREAUNIT", None, "SQUARE_METRE"),
    f.createIfcSIUnit(None, "VOLUMEUNIT", None, "CUBIC_METRE"),
    f.createIfcSIUnit(None, "PLANEANGLEUNIT", None, "RADIAN"),
    f.createIfcSIUnit(None, "MASSUNIT", "KILO", "GRAM"),
    f.createIfcSIUnit(None, "POWERUNIT", "KILO", "WATT")])
CTX = f.createIfcGeometricRepresentationContext(None, "Model", 3, 1.0e-5, WCS, f.createIfcDirection((0.0, 1.0)))
BODY = f.createIfcGeometricRepresentationSubContext("Body", "Model", None, None, None, None, CTX, None,
                                                    "MODEL_VIEW", None)
PROJECT = f.createIfcProject(gid("project"), None, "DC hall seed005_d100", "Data hall rebuild and under-floor MEP routing",
                             None, None, None, [CTX], units)
SITE_PL = f.createIfcLocalPlacement(None, WCS)
SITE = f.createIfcSite(gid("site"), None, "SITE", None, None, SITE_PL, None, None, "ELEMENT", None, None, None, None, None)
BLDG_PL = f.createIfcLocalPlacement(SITE_PL, WCS)
BLDG = f.createIfcBuilding(gid("building"), None, "DATA CENTER", None, None, BLDG_PL, None, None, "ELEMENT", None, None, None)
ST_PL = f.createIfcLocalPlacement(BLDG_PL, WCS)
STOREY = f.createIfcBuildingStorey(gid("storey"), None, "DATA HALL 1 LEVEL", "Finished floor = top of access-floor panel",
                                   None, ST_PL, None, None, "ELEMENT", 0.0)
f.createIfcRelAggregates(gid("agg-project"), None, None, None, PROJECT, [SITE])
f.createIfcRelAggregates(gid("agg-site"), None, None, None, SITE, [BLDG])
f.createIfcRelAggregates(gid("agg-building"), None, None, None, BLDG, [STOREY])

CONTAINED = []
PSET_RELS = {}


def pt3(x, y, z):
    return f.createIfcCartesianPoint((float(x), float(y), float(z)))


def placement(origin, axis=(0.0, 0.0, 1.0), ref=(1.0, 0.0, 0.0)):
    a = f.createIfcAxis2Placement3D(pt3(*origin), f.createIfcDirection(tuple(float(c) for c in axis)),
                                    f.createIfcDirection(tuple(float(c) for c in ref)))
    return f.createIfcLocalPlacement(ST_PL, a)


def shape(items, rtype="SweptSolid"):
    rep = f.createIfcShapeRepresentation(BODY, "Body", rtype, items)
    return f.createIfcProductDefinitionShape(None, None, [rep])


def rect_solid(xdim, ydim, depth, cx=0.0, cy=0.0, z0=0.0):
    prof = f.createIfcRectangleProfileDef("AREA", None, f.createIfcAxis2Placement2D(
        f.createIfcCartesianPoint((float(cx), float(cy))), None), float(xdim), float(ydim))
    pos = WCS if z0 == 0.0 else f.createIfcAxis2Placement3D(pt3(0.0, 0.0, z0), DZ, DX)
    return f.createIfcExtrudedAreaSolid(prof, pos, DZ, float(depth))


def circ_solid(r, depth):
    prof = f.createIfcCircleProfileDef("AREA", None, f.createIfcAxis2Placement2D(O2, None), float(r))
    return f.createIfcExtrudedAreaSolid(prof, WCS, DZ, float(depth))


def poly_solid(pts, z0, depth):
    p = [f.createIfcCartesianPoint((float(x), float(y))) for x, y in pts]
    prof = f.createIfcArbitraryClosedProfileDef("AREA", None, f.createIfcPolyline(p + [p[0]]))
    pos = f.createIfcAxis2Placement3D(pt3(0.0, 0.0, z0), DZ, DX)
    return f.createIfcExtrudedAreaSolid(prof, pos, DZ, float(depth))


def val(v):
    if isinstance(v, bool):
        return f.create_entity("IfcBoolean", v)
    if isinstance(v, int):
        return f.create_entity("IfcInteger", v)
    if isinstance(v, float):
        return f.create_entity("IfcReal", v)
    return f.create_entity("IfcLabel", str(v))


def add_pset(obj, name, props):
    ps = f.createIfcPropertySet(gid("pset:%s:%s" % (obj.GlobalId, name)), None, name, None,
                                [f.createIfcPropertySingleValue(k, None, val(v), None) for k, v in props.items()])
    f.createIfcRelDefinesByProperties(gid("rel:%s:%s" % (obj.GlobalId, name)), None, None, None, [obj], ps)
    return ps


def element(cls, key, name, pl, items, tag=None, psets=None, rtype="SweptSolid", **kw):
    e = f.create_entity(cls, GlobalId=gid(key), Name=name, ObjectPlacement=pl, Representation=shape(items, rtype),
                        **kw)
    if tag is not None and hasattr(e, "Tag"):
        e.Tag = tag
    CONTAINED.append(e)
    common = {"Tag": tag if tag is not None else name, "Category": CATEGORY.get(cls, cls)}
    for pn, props in (psets or {}).items():
        add_pset(e, pn, props)
        for k in ("Row", "Facing", "Service", "PathwayTag", "Zone", "TileAddress", "HeadType", "Part"):
            if k in props and props[k] is not None:
                common[k] = props[k]
    if cls == "IfcBuildingElementProxy":
        common["Category"] = "CONTAINMENT"
    add_pset(e, "Pset_DCM_Common", common)
    return e


CATEGORY = {"IfcFurniture": "RACK", "IfcUnitaryEquipment": "CRAH", "IfcElectricDistributionBoard": "PDU",
            "IfcColumn": "COLUMN", "IfcFireSuppressionTerminal": "SPRINKLER", "IfcDoor": "CONTAINMENT DOOR",
            "IfcCovering": "ACCESS FLOOR", "IfcCableCarrierSegment": "CABLE TRAY", "IfcCableSegment": "BUSWAY",
            "IfcPipeSegment": "CHILLED WATER PIPE", "IfcElementAssembly": "SUPPORT"}
ROT = {"SOUTH": 0.0, "NORTH": 180.0, "EAST": 90.0, "WEST": 270.0}


def facing_box(cls, key, name, x0, y0, x1, y1, h, faces, **kw):
    """Footprint box rotated about its footprint centre; 0 deg = front faces SOUTH (-Y, A-602 detail
    5 front rail at the bottom of the plan symbol), 180 deg = NORTH."""
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    a = math.radians(ROT[faces])
    ref = (round(math.cos(a), 12) + 0.0, round(math.sin(a), 12) + 0.0, 0.0)
    w, d = (x1 - x0, y1 - y0) if ROT[faces] in (0.0, 180.0) else (y1 - y0, x1 - x0)
    pl = placement((cx, cy, 0.0), (0.0, 0.0, 1.0), ref)
    return element(cls, key, name, pl, [rect_solid(w, d, h)], **kw)


def box(cls, key, name, x0, y0, z0, x1, y1, z1, **kw):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    pl = placement((cx, cy, z0))
    return element(cls, key, name, pl, [rect_solid(x1 - x0, y1 - y0, z1 - z0)], **kw)


# --- space + access floor --------------------------------------------------------------------
SPACE = f.createIfcSpace(gid("space-hall"), None, "DATA HALL 1", "Data hall (L-shaped room outline)", None,
                         f.createIfcLocalPlacement(ST_PL, WCS), shape([poly_solid(ROOM, 0.0, Z_SOFFIT)]),
                         "DATA HALL 1", "ELEMENT", "INTERNAL", 0.0)
f.createIfcRelAggregates(gid("agg-storey"), None, None, None, STOREY, [SPACE])
add_pset(SPACE, "Pset_DCM_Space", {"Tag": "DATA HALL 1", "FloorArea_m2": 27000.0 * 15600.0 / 1e6 + 18600.0 * 8400.0 / 1e6,
                                   "FinishedFloorElevation": 0.0, "SoffitElevation": Z_SOFFIT,
                                   "MinimumClearHeight": CLEAR_HEIGHT, "SprinklerStandoff": STANDOFF})
AF = element("IfcCovering", "access-floor", "ACCESS-FLOOR", f.createIfcLocalPlacement(ST_PL, WCS),
             [poly_solid(ROOM, Z_PANEL_UNDERSIDE, -Z_PANEL_UNDERSIDE)], tag="ACCESS-FLOOR",
             PredefinedType="FLOORING", ObjectType="AccessFloor",
             psets={"Pset_DCM_AccessFloor": {"Tag": "ACCESS-FLOOR", "PanelThickness": 35.0, "TopElevation": 0.0,
                                             "BottomElevation": Z_PANEL_UNDERSIDE, "TileGrid": TILE,
                                             "PlenumBottom": Z_SLAB, "PlenumHeight": -Z_SLAB + Z_PANEL_UNDERSIDE,
                                             "Origin": "SOUTH-WEST INTERNAL CORNER"}})

# --- columns ---------------------------------------------------------------------------------
for gx, gy in COLUMNS:
    x, y = GRID_X[gx], GRID_Y[gy]
    tag = "COL-%s%s" % (gx, gy)
    box("IfcColumn", tag, tag, x - COL_SIZE / 2, y - COL_SIZE / 2, 0.0, x + COL_SIZE / 2, y + COL_SIZE / 2, Z_SOFFIT,
        tag=tag, PredefinedType="COLUMN",
        psets={"Pset_DCM_Column": {"Tag": tag, "Grid": "%s/%s" % (gx, gy), "GridX": x, "GridY": y,
                                   "Width": COL_SIZE, "Depth": COL_SIZE, "BottomElevation": 0.0,
                                   "TopElevation": Z_SOFFIT, "Height": Z_SOFFIT}})

# --- racks -----------------------------------------------------------------------------------
for rk in RACKS:
    w, dpt, desc = CAB_TYPES[rk["type"]]
    facing_box("IfcFurniture", rk["tag"], rk["tag"], rk["x0"], rk["y0"], rk["x1"], rk["y1"], CAB_HEIGHT, rk["faces"],
               tag=rk["tag"], PredefinedType="USERDEFINED", ObjectType="Rack", Description=desc,
               psets={"Pset_DCM_Rack": {"Tag": rk["tag"], "Row": rk["row"], "BayIndex": rk["bay"],
                                        "CabinetType": rk["type"], "Width": w, "Depth": dpt, "Height": CAB_HEIGHT,
                                        "RU": CAB_RU, "FrontFaces": rk["faces"], "Facing": rk["faces"],
                                        "RotationDeg": ROT[rk["faces"]],
                                        "TileAddress": tile_address(rk["x0"], rk["y0"]),
                                        "OriginX": rk["x0"], "OriginY": rk["y0"],
                                        "CentreX": (rk["x0"] + rk["x1"]) / 2, "CentreY": (rk["y0"] + rk["y1"]) / 2,
                                        "kWPerCabinet": CAB_KW, "LoadKg": CAB_LOAD,
                                        "HeavyOutline": rk["type"] in ("N1", "N2")}})

# --- CRAHs -----------------------------------------------------------------------------------
for c in CRAHS:
    facing_box("IfcUnitaryEquipment", c["tag"], c["tag"], c["x0"], c["y0"], c["x1"], c["y1"], CRAH_H, c["faces"],
               tag=c["tag"], PredefinedType="AIRHANDLER", ObjectType="CRAH",
               psets={"Pset_DCM_CRAH": {"Tag": c["tag"], "Placement": c["placement"], "Row": c["row"] or "PERIMETER",
                                        "Plan": c["plan"], "Width": c["x1"] - c["x0"], "Depth": c["y1"] - c["y0"],
                                        "Height": CRAH_H, "CapacityKW": c["cap"], "AirflowM3h": c["air"],
                                        "FrontFaces": c["faces"], "Facing": c["faces"],
                                        "RotationDeg": ROT[c["faces"]], "TileAddress": c["addr"],
                                        "OriginX": c["x0"], "OriginY": c["y0"],
                                        "Service": "CHILLED WATER", "Branch": c["branch"]}})

# --- PDUs ------------------------------------------------------------------------------------
for p in PDU_LIST:
    facing_box("IfcElectricDistributionBoard", p["tag"], p["tag"], p["x0"], p["y0"], p["x1"], p["y1"], PDU_H,
               p["faces"], tag=p["tag"], PredefinedType="DISTRIBUTIONBOARD", ObjectType="PDU",
               psets={"Pset_DCM_PDU": {"Tag": p["tag"], "ServesRow": p["row"], "TileAddress": p["addr"],
                                       "Width": PDU_W, "Depth": PDU_D, "Height": PDU_H, "RatingKVA": 225.0,
                                       "FrontFaces": p["faces"], "Facing": p["faces"], "RotationDeg": ROT[p["faces"]],
                                       "OriginX": p["x0"], "OriginY": p["y0"], "WorkingSpaceFront": 900.0,
                                       "DedicatedSpaceAbove": PDU_SPACE}})

# --- containment -----------------------------------------------------------------------------
for i, (xa, xb) in enumerate(ROOF_PANELS, 1):
    tag = "CAC-BC-ROOF-%d" % i
    box("IfcBuildingElementProxy", tag, tag, xa, ROOF_S, ROOF_UNDERSIDE, xb, ROOF_N, ROOF_UNDERSIDE + ROOF_T,
        tag=tag, PredefinedType="USERDEFINED", ObjectType="ContainmentRoof",
        Description="Cold-aisle containment roof panel, rows B / C",
        psets={"Pset_DCM_Containment": {"Tag": tag, "Containment": "CAC-BC", "Contains": "ROWS B / C",
                                        "Part": "ROOF PANEL", "RoofWidth": ROOF_N - ROOF_S, "RoofThickness": ROOF_T,
                                        "RoofUnderside": ROOF_UNDERSIDE, "RoofTop": ROOF_UNDERSIDE + ROOF_T,
                                        "PanelIndex": i, "PanelCount": len(ROOF_PANELS),
                                        "StartX": xa, "EndX": xb}})
for i, xd in enumerate(DOOR_X, 1):
    tag = "CAC-BC-DOOR-%d" % i
    box("IfcDoor", tag, tag, xd, AISLE_S, 0.0, xd + DOOR_T, AISLE_N, DOOR_H, tag=tag,
        OverallHeight=DOOR_H, OverallWidth=AISLE_N - AISLE_S, PredefinedType="DOOR",
        psets={"Pset_DCM_Containment": {"Tag": tag, "Containment": "CAC-BC", "Contains": "ROWS B / C",
                                        "Part": "END DOOR", "DoorThickness": DOOR_T, "DoorHeight": DOOR_H,
                                        "DoorIndex": i, "DoorCount": len(DOOR_X), "X": xd}})

# --- sprinkler heads -------------------------------------------------------------------------
for h in HEADS:
    pl = placement((h["x"], h["y"], h["defl"]))
    element("IfcFireSuppressionTerminal", h["tag"], h["tag"], pl, [circ_solid(HEAD_D / 2.0, h["top"] - h["defl"])],
            tag=h["tag"], PredefinedType="SPRINKLER",
            psets={"Pset_DCM_Sprinkler": {"Tag": h["tag"], "HeadType": h["kind"], "Pendent": True,
                                          "DeflectorElevation": h["defl"], "HangsFrom": "CEILING SOFFIT" if h["kind"] == "CEILING" else "CONTAINMENT ROOF SOFFIT",
                                          "Relocated": h["relocated"], "X": h["x"], "Y": h["y"],
                                          "ClearBelowDeflector": STANDOFF}})


# --- services --------------------------------------------------------------------------------
def seg_solid(p0, p1, sec, ref=None):
    """Swept segment p0 -> p1.  Circle profiles are tessellated from the local X axis, so ref (local X)
    is pointed at the side another segment's end face touches: the tangent contact then lies on an
    exact mesh vertex line for any tessellation density (zero gap, zero overlap)."""
    v = np.subtract(p1, p0)
    L = float(np.linalg.norm(v))
    ax = v / L
    if ref is not None:
        pass
    elif abs(ax[2]) > 0.5:
        ref = (1.0, 0.0, 0.0)
    else:
        ref = (float(-ax[1]) + 0.0, float(ax[0]) + 0.0, 0.0)
    pl = placement(p0, tuple(float(c) + 0.0 for c in ax), ref)
    if sec[0] == "circ":
        return pl, circ_solid(sec[1] / 2.0, L), L
    return pl, rect_solid(sec[1], sec[2], L), L


SERVICE_ELEMS = {s: [] for s in SERVICE_INFO}
SEG_BOXES = []
for seg in SEGMENTS:
    svc, name, p0, p1, sec = seg[:5]
    info = SERVICE_INFO[svc]
    pl, solid, L = seg_solid(p0, p1, sec, seg[5] if len(seg) > 5 else None)
    if sec[0] == "circ":
        hw = hh = sec[1] / 2.0
        size = {"OuterDiameter": PIPE_OD, "NominalDiameter": "DN100", "BareOuterDiameter": PIPE_OD_BARE,
                "InsulationThicknessMin": PIPE_INS_MIN, "InsulationThickness": (PIPE_OD - PIPE_OD_BARE) / 2.0,
                "ClashEnvelope": "INSULATED JACKET OD 168.3"}
    else:
        hw, hh = sec[1] / 2.0, sec[2] / 2.0
        size = {"Width": sec[1], "Height": sec[2]}
    lo = np.minimum(p0, p1) - np.array([hw if p0[0] == p1[0] else 0.0, hw if p0[1] == p1[1] else 0.0, hh])
    hi = np.maximum(p0, p1) + np.array([hw if p0[0] == p1[0] else 0.0, hw if p0[1] == p1[1] else 0.0, hh])
    SEG_BOXES.append((svc, name, lo, hi, L))
    props = {"Tag": name, "Service": info["service"], "PathwayTag": svc, "Zone": "UNDERFLOOR",
             "Section": info["desc"], "Length": round(L, 3), "StartX": p0[0], "StartY": p0[1],
             "EndX": p1[0], "EndY": p1[1], "CentrelineElevation": p0[2], "TopElevation": float(hi[2]),
             "BottomElevation": float(lo[2]), "ElevationDatum": "FINISHED FLOOR +-0 (TOP OF ACCESS-FLOOR PANEL)"}
    props.update(size)
    e = element(info["cls"], name, name, pl, [solid], tag=name, PredefinedType=info["ptype"],
                psets={"Pset_DCM_Pathway": props})
    SERVICE_ELEMS[svc].append(e)

# busway supports: floor stands from the slab to the busway underside, <= 1400 c/c along every run
SUPPORTS = []
SUP = 100.0
for svc, name, lo, hi, L in SEG_BOXES:
    if svc != "BW-1":
        continue
    p = [s for s in SEGMENTS if s[1] == name][0]
    p0, p1 = np.array(p[2]), np.array(p[3])
    n = max(1, int(math.ceil((L - 2 * 150.0) / BUS_SUPPORT_PITCH)))
    if L < 400.0:
        ts = [0.5]
    else:
        ts = [(150.0 + k * (L - 300.0) / n) / L for k in range(n + 1)]
    for t in ts:
        c = p0 + t * (p1 - p0)
        SUPPORTS.append((name, float(c[0]), float(c[1])))
for i, (seg, x, y) in enumerate(SUPPORTS, 1):
    tag = "SUPPORT-BW1-%03d" % i
    box("IfcElementAssembly", tag, tag, x - SUP / 2, y - SUP / 2, Z_SLAB, x + SUP / 2, y + SUP / 2, BUS_Z - BUS_H / 2,
        tag=tag, PredefinedType="USERDEFINED", ObjectType="Support", Description="Busway BW-1 floor support (hanger equivalent)",
        psets={"Pset_DCM_Support": {"Tag": tag, "Supports": "BW-1", "Segment": seg, "Type": "FLOOR STAND (HANGER EQUIV.)",
                                    "MaxSpacing": BUS_SUPPORT_MAX, "DesignPitch": BUS_SUPPORT_PITCH,
                                    "BottomElevation": Z_SLAB, "TopElevation": BUS_Z - BUS_H / 2}})

# systems
for svc, info in SERVICE_INFO.items():
    sysm = f.createIfcDistributionSystem(gid("system:" + svc), None, svc, info["desc"], None, info["service"],
                                         info["system"])
    f.createIfcRelAssignsToGroup(gid("sysrel:" + svc), None, None, None, SERVICE_ELEMS[svc], None, sysm)
    f.createIfcRelServicesBuildings(gid("sysbld:" + svc), None, None, None, sysm, [BLDG])
f.createIfcRelContainedInSpatialStructure(gid("contained"), None, None, None, CONTAINED, STOREY)


# ----------------------------------------------------------------------------------------------
# 5. Diagnostics (computed from the element boxes above; they do not change the model)
# ----------------------------------------------------------------------------------------------
def axis_gap(a, b):
    return float(np.max(np.maximum(b[0] - a[1], a[0] - b[1])))


def plan_gap(alo, ahi, blo, bhi):
    """plan (x-y) distance between two axis-aligned boxes; 0 when they overlap in plan"""
    return float(np.hypot(max(blo[0] - ahi[0], alo[0] - bhi[0], 0.0), max(blo[1] - ahi[1], alo[1] - bhi[1], 0.0)))


def box_gap3(alo, ahi, blo, bhi):
    return float(np.sqrt(sum(max(blo[i] - ahi[i], alo[i] - bhi[i], 0.0) ** 2 for i in range(3))))


def plan_dist(px, py, lo, hi):
    return float(np.hypot(max(lo[0] - px, px - hi[0], 0.0), max(lo[1] - py, py - hi[1], 0.0)))


def fl(v, nd=1):
    """round DOWN to nd decimals (reported minima never overstate the result)"""
    k = 10.0 ** nd
    return math.floor(v * k + 1e-9) / k


tray = [(n, lo, hi) for s, n, lo, hi, L in SEG_BOXES if s == "CT-1"]
bus = [(n, lo, hi) for s, n, lo, hi, L in SEG_BOXES if s == "BW-1"]
pipe = [(n, lo, hi) for s, n, lo, hi, L in SEG_BOXES if s == "CHW-1"]
sep = min(axis_gap((a[1], a[2]), (b[1], b[2])) for a in tray for b in bus)
tops = max(hi[2] for s, n, lo, hi, L in SEG_BOXES)
lengths = {s: round(sum(L for s2, n, lo, hi, L in SEG_BOXES if s2 == s), 1) for s in SERVICE_INFO}
REACH = 2500.0                                # row coverage / CRAH reach distance

# PDUs: busway beneath each (E-101 detail 3), no CHW beneath or in the dedicated space (E-101 note 7)
PDU_DIAG = {}
for p in PDU_LIST:
    flo, fhi = np.array([p["x0"], p["y0"], 0.0]), np.array([p["x1"], p["y1"], PDU_H])
    slo, shi = np.array([p["x0"], p["y0"], PDU_H]), np.array([p["x1"], p["y1"], PDU_H + PDU_SPACE])
    gb = sorted((plan_gap(flo, fhi, lo, hi), n) for n, lo, hi in bus)
    PDU_DIAG[p["tag"]] = {
        "footprint": [p["x0"], p["y0"], p["x1"], p["y1"]],
        "busway_plan_gap_mm": round(gb[0][0], 1),
        "busway_segments_beneath": [n for d, n in gb if d == 0.0],
        "chw_plan_gap_mm": round(min(plan_gap(flo, fhi, lo, hi) for n, lo, hi in pipe), 2),
        "tray_plan_gap_mm": round(min(plan_gap(flo, fhi, lo, hi) for n, lo, hi in tray), 2),
        "dedicated_space": [PDU_H, PDU_H + PDU_SPACE],
        "dedicated_space_to_chw_3d_mm": round(min(box_gap3(slo, shi, lo, hi) for n, lo, hi in pipe), 1),
        "dedicated_space_to_any_service_3d_mm": round(min(box_gap3(slo, shi, lo, hi)
                                                          for s, n, lo, hi, L in SEG_BOXES), 1)}
pdu_bus_max = max(v["busway_plan_gap_mm"] for v in PDU_DIAG.values())
pdu_chw_min = min(v["chw_plan_gap_mm"] for v in PDU_DIAG.values())
pdu_tray_min = min(v["tray_plan_gap_mm"] for v in PDU_DIAG.values())
pdu_space_chw = min(v["dedicated_space_to_chw_3d_mm"] for v in PDU_DIAG.values())
pdu_space_any = min(v["dedicated_space_to_any_service_3d_mm"] for v in PDU_DIAG.values())

# row coverage: share of the row centreline whose plan distance to the service is <= REACH, sampled
# every 50 mm.  Row = first to last unit of the row (racks + in-row CRAHs); "to_pdu" extends the row
# to the east face of the PDU serving it.  "alongside" counts only stretches with a parallel run of
# that service beside the row within REACH (the stricter reading).
COVERAGE = {}
for r, d in ROWS.items():
    units = [q for q in RACKS + INROW if q["row"] == r]
    pdu = [q for q in PDU_LIST if q["row"] == r][0]
    rx0, rx1 = min(q["x0"] for q in units), max(q["x1"] for q in units)
    for svc in SERVICE_INFO:
        bx = [(lo, hi) for s2, n, lo, hi, L in SEG_BOXES if s2 == svc]
        res = {"row_x": [rx0, rx1], "row_x_to_pdu": [rx0, pdu["x1"]]}
        for key, xe in (("", rx1), ("_to_pdu", pdu["x1"])):
            xs = np.arange(rx0 + 25.0, xe, 50.0)
            near = sum(1 for x in xs if min(plan_dist(x, d["y"], lo, hi) for lo, hi in bx) <= REACH)
            along = sum(1 for x in xs if any(lo[0] <= x <= hi[0] and (hi[0] - lo[0]) > (hi[1] - lo[1]) and
                                             abs((lo[1] + hi[1]) / 2.0 - d["y"]) <= REACH for lo, hi in bx))
            res["plan" + key] = fl(near / len(xs), 3)
            res["alongside" + key] = fl(along / len(xs), 3)
        res["max_axis_offset_mm"] = round(min(abs((lo[1] + hi[1]) / 2.0 - d["y"]) for lo, hi in bx
                                              if (hi[0] - lo[0]) > (hi[1] - lo[1])), 1)
        COVERAGE["%s/%s" % (r, svc)] = res
cov_min = min(v["plan"] for v in COVERAGE.values())
cov_min_along = min(v["alongside"] for v in COVERAGE.values())
cov_min_along_pdu = min(v["alongside_to_pdu"] for v in COVERAGE.values())


def cov_svc(svc, key):
    return min(v[key] for k, v in COVERAGE.items() if k.endswith("/" + svc))


# CRAHs: centre to CHW-1 (plan), footprint to CHW-1 (plan, 0 = pipe beneath the unit)
CRAH_REACH = {c["tag"]: round(min(plan_dist((c["x0"] + c["x1"]) / 2.0, (c["y0"] + c["y1"]) / 2.0, lo, hi)
                                  for n, lo, hi in pipe), 1) for c in CRAHS}
CRAH_FOOT = {c["tag"]: round(min(plan_gap((c["x0"], c["y0"]), (c["x1"], c["y1"]), lo, hi) for n, lo, hi in pipe), 1)
             for c in CRAHS}
crah_max = max(CRAH_REACH.values())
inrow_max = max(v for k, v in CRAH_REACH.items() if k[5] in "ABCD")
perim_beneath = [k for k, v in CRAH_FOOT.items() if v == 0.0 and k[5] not in "ABCD"]

# busway supports
sup_pitch = {}
for seg_name, x, y in SUPPORTS:
    sup_pitch.setdefault(seg_name, []).append((x, y))
sup_max = max(max(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(v, v[1:])) for v in sup_pitch.values()
              if len(v) > 1)
col_gap = min(float(np.hypot(max(GRID_X[gx] - COL_SIZE / 2 - hi[0], lo[0] - GRID_X[gx] - COL_SIZE / 2, 0.0),
                             max(GRID_Y[gy] - COL_SIZE / 2 - hi[1], lo[1] - GRID_Y[gy] - COL_SIZE / 2, 0.0)))
              for gx, gy in COLUMNS for s2, n, lo, hi, L in SEG_BOXES)
entry_dist = {svc: round(min(plan_dist(ENTRY[0], ENTRY[1], lo, hi) for s2, n, lo, hi, L in SEG_BOXES if s2 == svc), 1)
              for svc in SERVICE_INFO}

# sprinkler heads: 3D clearance from each deflector to the nearest service, services beneath in plan
HEAD_DIAG = {}
for h in HEADS:
    pt = np.array([h["x"], h["y"], h["defl"]])
    HEAD_DIAG[h["tag"]] = {
        "kind": h["kind"], "deflector": h["defl"],
        "to_service_3d_mm": round(min(box_gap3(pt, pt, lo, hi) for s, n, lo, hi, L in SEG_BOXES), 1),
        "services_beneath_in_plan": [n for s, n, lo, hi, L in SEG_BOXES
                                     if lo[0] <= h["x"] <= hi[0] and lo[1] <= h["y"] <= hi[1]]}
head_min = {k: min(v["to_service_3d_mm"] for v in HEAD_DIAG.values() if v["kind"] == k) for k in ("CEILING", "IN-AISLE")}
heads_over = sum(1 for v in HEAD_DIAG.values() if v["services_beneath_in_plan"])
ROOF_HEADS = {"CAC-BC-ROOF-%d" % i: [h["tag"] for h in HEADS if h["kind"] == "IN-AISLE" and xa <= h["x"] <= xb]
              for i, (xa, xb) in enumerate(ROOF_PANELS, 1)}

# cross aisle (A-101 plan note 5, "1200 CLEAR"): clear width between row ends / between doors 2 and 3
CROSS = {}
for r in ROWS:
    west_end = max(q["x1"] for q in RACKS + INROW if q["row"] == r and q["x0"] < CROSS_AISLE_EAST)
    CROSS["row %s" % r] = CROSS_AISLE_EAST - west_end
CROSS["CAC-BC (door 2 east face to door 3 west face)"] = DOOR_X[2] - (DOOR_X[1] + DOOR_T)
cross_min = min(CROSS.values())

# pedestal grid (600, not modelled): clearance of busway / CHW boxes to the nearest pedestal line
# across the run; lines straddled by the 683 tray (RFI-03)
PED = {}
for s2, n, lo, hi, L in SEG_BOXES:
    axn = 1 if (hi[0] - lo[0]) > (hi[1] - lo[1]) else 0
    a0, a1 = float(lo[axn]), float(hi[axn])
    inside = [k * PEDESTAL for k in range(int(a0 // PEDESTAL), int(a1 // PEDESTAL) + 2) if a0 < k * PEDESTAL < a1]
    clear = min(a0 - math.floor(a0 / PEDESTAL) * PEDESTAL, math.ceil(a1 / PEDESTAL) * PEDESTAL - a1)
    PED[n] = {"lines_inside": inside, "clear_mm": None if inside else round(clear, 2)}
ped_min = min(v["clear_mm"] for k, v in PED.items() if not k.startswith("CT") and v["clear_mm"] is not None)
ped_hit = [k for k, v in PED.items() if not k.startswith("CT") and v["lines_inside"]]

# CHW supply + return pair: CHW-1 is single-line; check a parallel return line (same OD, 50 gap)
# fits beside every CHW-1 segment on at least one side, clear of the other services, columns and
# PDU footprints, inside the room
OBST = [(lo, hi) for s2, n, lo, hi, L in SEG_BOXES if s2 != "CHW-1"]
OBST += [(np.array([GRID_X[gx] - COL_SIZE / 2, GRID_Y[gy] - COL_SIZE / 2]),
          np.array([GRID_X[gx] + COL_SIZE / 2, GRID_Y[gy] + COL_SIZE / 2])) for gx, gy in COLUMNS]
OBST += [(np.array([q["x0"], q["y0"]]), np.array([q["x1"], q["y1"]])) for q in PDU_LIST]


def in_room(lo, hi):
    return lo[0] >= 0.0 and lo[1] >= 0.0 and ((hi[0] <= 27000.0 and hi[1] <= 15600.0) or
                                              (hi[0] <= 18600.0 and hi[1] <= 24000.0))


RETURN_SPACE = {}
for n, lo, hi in pipe:
    axn = 1 if (hi[0] - lo[0]) > (hi[1] - lo[1]) else 0
    ok = []
    for sgn, side in ((1.0, "NE"[1 - axn]), (-1.0, "SW"[1 - axn])):
        dlo, dhi = lo.copy(), hi.copy()
        dlo[axn] += sgn * (PIPE_OD + PIPE_PAIR_GAP)
        dhi[axn] += sgn * (PIPE_OD + PIPE_PAIR_GAP)
        if in_room(dlo, dhi) and all(plan_gap(dlo, dhi, a, b) > 0.0 for a, b in OBST):
            ok.append(side)
    RETURN_SPACE[n] = ok
return_ok = sum(1 for v in RETURN_SPACE.values() if v)

# M-101 detail 2: 914 service clearance in front of every in-row CRAH (plan); in-aisle heads inside
ZONE914 = {}
for c in CRAHS:
    if c["row"] is None:
        continue
    y0, y1 = (c["y1"], c["y1"] + 914.0) if c["faces"] == "NORTH" else (c["y0"] - 914.0, c["y0"])
    hs = [h["tag"] for h in HEADS if c["x0"] <= h["x"] <= c["x1"] and y0 <= h["y"] <= y1]
    ds = ["CAC-BC-DOOR-%d" % (i + 1) for i, xd in enumerate(DOOR_X)
          if xd < c["x1"] and xd + DOOR_T > c["x0"] and AISLE_S < y1 and AISLE_N > y0]
    if hs or ds:
        ZONE914[c["tag"]] = {"zone": [c["x0"], y0, c["x1"], y1], "heads": hs, "doors": ds}

DIAG = {
    "zone": "all services in the access-floor plenum (no overhead pathway zone: deflector 3024.6 - 460 = "
            "2564.6 < 2600 clear height)",
    "length_mm": lengths, "length_total_mm": round(sum(lengths.values()), 1),
    "length_underfloor_mm": round(sum(lengths.values()), 1), "length_overhead_mm": 0.0,
    "highest_service_top_mm": float(tops),
    "panel_underside_to_service_top_mm": round(Z_PANEL_UNDERSIDE - tops, 1),
    "panel_clearance_required_mm": UF_CLEAR_MIN,
    "ceiling_deflector_to_nearest_service_3d_min_mm": head_min["CEILING"],
    "inaisle_deflector_to_nearest_service_3d_min_mm": head_min["IN-AISLE"],
    "heads_with_a_service_beneath_in_plan": heads_over,
    "sprinkler_heads": HEAD_DIAG, "inaisle_heads_beneath_each_roof_panel": ROOF_HEADS,
    "tray_busway_min_separation_mm": round(sep, 1),
    "pdu": PDU_DIAG, "pdu_to_busway_plan_max_mm": pdu_bus_max,
    "pdu_footprint_to_chw_plan_min_mm": pdu_chw_min, "pdu_footprint_to_tray_plan_min_mm": pdu_tray_min,
    "pdu_dedicated_space_to_chw_mm": pdu_space_chw, "pdu_dedicated_space_to_any_service_mm": pdu_space_any,
    "busway_supports": len(SUPPORTS), "busway_support_pitch_mm": BUS_SUPPORT_PITCH,
    "busway_support_max_spacing_mm": round(sup_max, 1),
    "row_extent_definition": "row = first to last unit of the row (racks + in-row CRAHs, A-601 bay sequence); "
                             "*_to_pdu = row extended to the east face of the PDU serving it; sampled every 50 mm "
                             "on the row centreline",
    "row_coverage_within_2500": COVERAGE, "row_coverage_min_plan": cov_min,
    "row_coverage_min_alongside": cov_min_along, "row_coverage_min_alongside_to_pdu": cov_min_along_pdu,
    "crah_centre_to_chw_plan_mm": CRAH_REACH, "crah_centre_to_chw_plan_max_mm": crah_max,
    "crah_footprint_to_chw_plan_mm": CRAH_FOOT,
    "entry_point": list(ENTRY), "entry_to_service_plan_mm": entry_dist,
    "column_to_service_plan_min_mm": round(col_gap, 1),
    "cross_aisle_clear_mm": CROSS, "cross_aisle_clear_min_mm": cross_min,
    "pedestal_lines": PED, "pedestal_line_clear_min_busway_chw_mm": ped_min,
    "chw_return_line_space": RETURN_SPACE,
    "crah_914_service_zone_conflicts": ZONE914,
    "drops_terminations": "none modelled: every run ends under the floor beneath or beside its equipment; the "
                          "through-floor connections are not modelled (they would cut the access-floor solid)",
    "elevations": {"tray": [TRAY_Z - TRAY_H / 2, TRAY_Z + TRAY_H / 2], "busway": [BUS_Z - BUS_H / 2, BUS_Z + BUS_H / 2],
                   "chw_insulated": [PIPE_Z - PIPE_R, PIPE_Z + PIPE_R]},
}
add_pset(PROJECT, "Pset_DCM_Diagnostics", {
    "LengthTotal": DIAG["length_total_mm"], "LengthUnderfloor": DIAG["length_underfloor_mm"],
    "LengthOverhead": 0.0, "LengthTelecom": lengths["CT-1"], "LengthPower": lengths["BW-1"],
    "LengthChilledWater": lengths["CHW-1"], "TrayBuswaySeparationMin": DIAG["tray_busway_min_separation_mm"],
    "PanelUndersideToServiceTop": DIAG["panel_underside_to_service_top_mm"],
    "InAisleDeflectorToServiceMin": head_min["IN-AISLE"], "CeilingDeflectorToServiceMin": head_min["CEILING"],
    "PDUToBuswayPlanMax": pdu_bus_max, "PDUFootprintToCHWPlanMin": pdu_chw_min,
    "PDUSpaceToCHW": pdu_space_chw, "CRAHCentreToCHWMax": crah_max,
    "RowCoverageMinAlongside": cov_min_along, "CrossAisleClearMin": float(cross_min),
    "ElevationDatum": "FINISHED FLOOR +-0 = TOP OF ACCESS-FLOOR PANEL",
    "ServiceZone": "UNDERFLOOR PLENUM -600 .. %.0f" % tops})

# ----------------------------------------------------------------------------------------------
# 6. Reconciliation of drawing notes (register: requirement -> how it was applied, conflicts, RFIs)
# ----------------------------------------------------------------------------------------------
def _r(sheet, ref, values, text, applied):
    return dict(sheet=sheet, ref=ref, values=values, text=text, applied=applied)


def pct(v):
    return "%.1f %%" % fl(100.0 * v, 1)


_bus_pdu = "; ".join("%s %s" % (k, "+".join(v["busway_segments_beneath"]) or ("%.0f away" % v["busway_plan_gap_mm"]))
                     for k, v in PDU_DIAG.items())
_z914 = "; ".join("%s: %s" % (k, ", ".join(v["heads"] + v["doors"])) for k, v in ZONE914.items())
_inrow = ", ".join("%s %.0f" % (k, v) for k, v in CRAH_REACH.items() if k[5] in "ABCD")
RFIS = [
    dict(id="RFI-01", sheet="A-101", ref="cross-aisle callout '1200 CLEAR' / plan note 5",
         question="Door marks at the break scale ~11530 and ~12630 (about 1040 clear, cream band ~1010) against the "
                  "written 1200 CLEAR. Model places door 2 on row B's west-part end (11200..11260) and door 3 on the "
                  "common east edge (12600..12660), %.0f clear. Confirm door 2 position." % CROSS[
                      "CAC-BC (door 2 east face to door 3 west face)"]),
    dict(id="RFI-02", sheet="M-101", ref="note 3",
         question="'A header along every cabinet row': modelled as one CHW header per hot aisle shared by the two rows "
                  "facing it (A+B, C+D). The DN50 take-offs to the in-row CRAHs of rows B and C would have to cross "
                  "BW-1 and CT-1 in the 545 plenum; confirm take-off routing (or a third header in the B/C aisle)."),
    dict(id="RFI-03", sheet="A-301", ref="detail 2 / note 6 (pedestals)",
         question="The 683 wide CT-1 ladder (A-602 / E-101 note 5) is wider than the 600 pedestal grid and straddles "
                  "one pedestal line in every run (lines %s); confirm bridging / pedestal relocation under CT-1." %
                  ", ".join("%s: %s" % (k, "/".join("%.0f" % x for x in v["lines_inside"])) for k, v in PED.items()
                            if k.startswith("CT"))),
    dict(id="RFI-04", sheet="A-101", ref="plan note 3 / plan grid labels",
         question="Plan note 3 letters the tile columns 'A..' eastward from the SW corner and every A-601 address "
                  "fits that (D = row start x 1800, AQ01 = CRAH-04 x 25200), but the plan edge labels read AA at "
                  "x 0, AF, AK ... BT at 3000 spacing (26 columns shifted). Model uses A = x 0; correct the labels."),
    dict(id="RFI-05", sheet="M-101", ref="detail 2 (914 service clearance)",
         question="In-aisle heads (F-101 / A-101 positions) stand inside the 914 service clearance in front of in-row "
                  "CRAHs: %s. Confirm head relocation or accept." % _z914),
    dict(id="RFI-06", sheet="M-101", ref="entry 2 x DN100",
         question="CHW supply and return are represented by one single-line CHW-1 pipe at the insulated OD 168.3; a "
                  "parallel return line fits beside %d of %d CHW-1 segments. Confirm single-line representation is "
                  "acceptable for clash coordination." % (return_ok, len(RETURN_SPACE))),
]

REC = [
    # A-101 equipment plan
    _r("A-101", "plan note 1", [], "all dimensions in millimetres, do not scale",
       "model in mm; every dimensioned value used as written. Not dimensioned, read off the plans (1:150 / 1:400, "
       "about +-50): containment end-door x (A-101; door 2 then moved, see '1200 CLEAR'), roof-panel ends (follow the "
       "doors and the faces of columns A/1, B/1), in-aisle head x (A-101 / F-101), PDU x inside the scheduled tile "
       "(1800 east of the row's last unit, E-101 / A-101), column plan size 600 x 600 (drawn one tile square), "
       "relocated ceiling heads x 17350 / y 14350 (F-101), entry on the west wall face x 0 (E-101 / M-101 symbol)"),
    _r("A-101", "plan note 2", [], "rows located to the centreline; width/depth/RU/qty per A-601",
       "row footprint = centreline +- scheduled depth / 2"),
    _r("A-101", "plan note 3", [600], "600 tile grid, origin SW internal corner, columns lettered A.. eastward, rows "
       "numbered northward; address = tile of the SW corner",
       "x = 600 * column index (A=0 ... Z=25, AA=26), y = 600 * (row - 1); first/last cabinet of every row and every "
       "PDU asserted to stand in its scheduled tile. CONFLICT: the plan edge labels read AA at x 0 (AF 3000 ... BT "
       "27000), i.e. the note's lettering shifted by 26 columns; the note's own words and every A-601 address fit A = "
       "x 0 only, so A = x 0 is used and the labels are queried (RFI-04)"),
    _r("A-101", "plan note 4", [1200, 1800], "fronts face fronts across cold aisles, hot 1800 / cold 1200 clear",
       "aisles A/B 1800 hot, B/C 1330 cold (contained), C/D 1800 hot; fronts per A-601 FRONT FACES"),
    _r("A-101", "plan note 5", [16, 12600], "cross aisle per BICSI 002 6.6.4.3 (16 m cap), east edge common, containment "
       "stops and restarts with a door each side",
       "CA term ends at 12600 in every row (west parts end 11000/11200/10800/11200, clear %s); longest continuous "
       "cabinet run 9.6 m (row D east of the break); containment door 2 at %.0f..%.0f and door 3 at %.0f..%.0f"
       % ("/".join("%.0f" % CROSS["row %s" % r] for r in ROWS), DOOR_X[1], DOOR_X[1] + DOOR_T, DOOR_X[2],
          DOOR_X[2] + DOOR_T)),
    _r("A-101", "cross-aisle callout", [1200], "1200 CLEAR across the cross aisle",
       "clear width min %.0f (rows %s; CAC-BC between doors 2 and 3 %.0f). CONFLICT: the drawn door marks scale "
       "about 11530 / 12630 (1040 clear) and the cream band about 1010 against the written 1200; plan note 1 (do not "
       "scale) makes the written 1200 govern, so door 2 sits on row B's west-part end 11200 (as A-101 detail 2 puts a "
       "door just outside the cabinet end) and ROOF-2 stops at 11200 (RFI-01)"
       % (cross_min, "/".join("%.0f" % CROSS["row %s" % r] for r in ROWS),
          CROSS["CAC-BC (door 2 east face to door 3 west face)"])),
    _r("A-101", "detail 2", [], "contained aisle end: end door, size per schedule",
       "door 1 at 1740..1800 (face on the row start, as detailed and as the plan mark at about 1720), door 4 at "
       "21000..21060 on row B's last cabinet, roof panels between the inner door faces"),
    _r("A-101", "plan note 6", [800], "bays accumulated from the west end, 800 distributor cabinets, spare positions not "
       "in contract, omitted bays not re-spaced", "bay widths 600 / 800 accumulated from x 1800; '2-600' bays and SP left empty"),
    _r("A-101", "plan note 7", [], "in-row CRAH takes a full bay, faces the row, CHW consumer",
       "12 in-row CRAHs (CU bays) rotated with their row; CHW-1 header within %.0f of every in-row CRAH centre in plan "
       "(take-offs not modelled, M-101 note 3)" % inrow_max),
    _r("A-101", "plan note 8", [], "PDU front flush with the row front", "PDU-01/03 south face on y 2400/7800, PDU-02/04 north "
       "face on y 6470/11870"),
    _r("A-101", "dimension chain left", [3000, 2935, 2465, 2935, 12665, 24000], "row centrelines and hall depth",
       "rows A 3000, B 5935, C 8400, D 11335; hall 24000 deep"),
    _r("A-101", "structural grid", [7050, 7200, 7200], "column centrelines both ways",
       "columns at x 7050/14250/21450, y 7050/14250/21450 (8 drawn), 600 x 600, finished floor to soffit"),
    _r("A-101", "overall dimensions", [27000, 20400, 8400, 15600], "hall width, row D overall, notch",
       "L-shaped outline 27000 x 15600 + 18600 x 24000; row D 1800..22200 reproduces 20400"),
    _r("A-101", "gallery dimensions", [8400, 7800, 8400, 900], "perimeter CRAH spacing, 900 to CRAH face",
       "CRAH-01..04 at x 600/9000/16800/25200, 1200 x 900, y 0..900, facing north"),
    _r("A-101", "keyed note 2", [], "west service strip carries the service trunks and their risers",
       "CT-1 trunk (x 0..%.0f), BW-1 riser (x %.0f..%.0f), CHW-1 riser (x %.2f..%.2f) and both lead-ins from the "
       "entry lie in the strip west of the rows (x < %.0f); BW-1 and CHW-1 return round the east ends of the tray teeth "
       "because the plenum cannot stack services (no crossings)" % (TRAY_W, B_RISER_X - hb, B_RISER_X + hb,
                                                                   W_RISER_X - hp, W_RISER_X + hp, ROW_X0)),
    _r("A-101", "keyed note 3", [], "PDU line, working space NFPA 70 110.26(A)",
       "no equipment or pathway above floor in front of the PDUs (all routing under the floor)"),
    _r("A-101", "keyed note 4", [], "future rows area not in contract", "not modelled"),
    _r("A-101", "keyed note 5", [], "cross aisle: circulation and egress, keep clear of equipment",
       "nothing above floor in the cross aisle: door 2 east face %.0f and door 3 west face %.0f leave %.0f clear "
       "across CAC-BC; the row ends leave %s" % (DOOR_X[1] + DOOR_T, DOOR_X[2],
                                                CROSS["CAC-BC (door 2 east face to door 3 west face)"],
                                                "/".join("%.0f" % CROSS["row %s" % r] for r in ROWS))),
    # A-301 building section
    _r("A-301", "section 1", [3050, 25.4, 460, 2000, 55.5, 565, 600],
       "soffit +3050, deflector plane 25.4 below soffit, 460 keep clear, cabinet 2000, roof 55.5, plenum 565, slab -600",
       "deflector +3024.6; 3024.6 - 460 = 2564.6 < 2600 clear height -> no overhead pathway zone; services under floor"),
    _r("A-301", "note 1", [0], "elevations above finished floor, +-0 = top of access-floor panel", "datum z = 0 at panel top"),
    _r("A-301", "note 2", [], "overhead zone between clear height and standoff; nothing in the standoff under a head",
       "empty in this hall (see section 1); nearest service %.1f (3D) from any ceiling deflector and %.1f from any "
       "in-aisle deflector" % (head_min["CEILING"], head_min["IN-AISLE"])),
    _r("A-301", "note 3", [20], "top of any under-floor tray 20 minimum below the panel underside (TIA-942-B 8.6.2)",
       "every service top at %.0f = -35 - %.0f (tray, busway and insulated CHW alike): margin %.0f on the 20 minimum"
       % (tops, Z_PANEL_UNDERSIDE - tops, Z_PANEL_UNDERSIDE - tops - UF_CLEAR_MIN)),
    _r("A-301", "note 4", [0, 3050], "columns FF to soffit, hard obstructions at every elevation",
       "columns 0..3050; no service within %.0f mm of a column in plan" % col_gap),
    _r("A-301", "note 6", [35], "access floor = 35 panel following the room outline; pedestals and plenum void not part of it",
       "IfcCovering FLOORING -35..0, L-shaped; pedestals not modelled. Busway and CHW boxes keep >= %.0f from every "
       "pedestal line (600 grid) across the run; the 683 tray straddles one line per run (RFI-03)" % ped_min),
    _r("A-301", "detail 2", [565, 20], "plenum 565, 20 clear under panel, pedestals on the tile grid",
       "services between %.1f and %.0f (%.0f clear under the panel)" % (PIPE_Z - PIPE_R, tops, Z_PANEL_UNDERSIDE - tops)),
    _r("A-301", "detail 3", [1530, 55.5, 110, 1890], "roof 1530 wide 55.5 thick, in-aisle head +1890 (110 below roof)",
       "roof y 6370..7900 z 2000..2055.5; 10 in-aisle heads deflector +1890 hung from the roof soffit"),
    _r("A-301", "detail 4", [2000], "in-row CRAH 2000 high", "CRAH bodies 2000 high"),
    # A-601 schedules
    _r("A-601", "cabinet schedule", [26, 21, 20, 27, 1200, 1070, 42, 2000, 8.0, 1363],
       "qty, first/last tile, bay sequence, depth, RU, height, front faces, kW, load", "94 racks, counts asserted per row"),
    _r("A-601", "cabinet type schedule", [600, 1070, 1200, 800, 42, 44, 4, 2], "C2/C1/N2/N1 sizes and totals",
       "C1 600x1200, C2 600x1070, N1 800x1200, N2 800x1070 (44+44+4+2 = 94)"),
    _r("A-601", "CRAH schedule", [4, 6, 6, 1200, 900, 600, 1070, 1200, 2000, 100, 50, 20000, 9000],
       "perimeter and in-row CRAH sizes", "16 CRAHs (IfcUnitaryEquipment), sizes as scheduled"),
    _r("A-601", "PDU schedule", [762, 813, 1959, 225, 900], "PDU tiles AN05/AM10/AL14/AO19, size, rating, 900 front",
       "4 PDUs 762 x 813 x 1959 at x 23400/22800/22400/24000 (last unit + 1800, inside the scheduled tile)"),
    _r("A-601", "elevation 4/5", [44.45, 600, 2000, 1867, 42, 20400, 27], "typical cabinet, row D sequence",
       "row D 27 cabinets + 3 in-row units, 20400 overall"),
    _r("A-601", "schedule notes 1-8", [], "sizes only; depth + centreline = footprint; bay sequence rules; front faces "
       "(north = +Y); first/last tile; qty excludes omitted bays", "applied as stated"),
    # A-602 schedules
    _r("A-602", "general construction data", [0, -600, 35, 3050, 2600, 460], "vertical datums", "applied"),
    _r("A-602", "containment schedule", [4, 1530, 55.5, 2000, 4, 60, 2055.5], "CAC-BC roof panels/doors",
       "4 roof panels (split at the cross aisle and at columns A/1, B/1), 4 end doors 60 x 2055.5 x 1330 at x %s"
       % " / ".join("%.0f" % x for x in DOOR_X)),
    _r("A-602", "pathway section schedule", [683, 127, 128, 147, 114.3, 300, 1500, 25],
       "CT-1, BW-1, CHW-1 sections, zones, separation/support/insulation", "sections as scheduled, plenum zone used"),
    _r("A-602", "detail 4", [3050, 3025, 425, 2600, 545, 600], "vertical budget: no overhead pathway zone",
       "all pathways in the 545 under-floor zone"),
    _r("A-602", "schedule notes 1-5", [1200], "roof width = aisle + overhang; roof is an obstruction wider than 1200",
       "roof overhang 100 each side onto cabinet tops; in-aisle heads beneath every roof panel (%s)"
       % "; ".join("%s %s" % (k, "/".join(v)) for k, v in ROOF_HEADS.items())),
    # E-101
    _r("E-101", "note 3", [], "busway enters as shown and serves every cabinet row",
       "BW-1 from the entry point along the A/B and C/D aisles; rows within 2500 of BW-1: plan min %s, parallel run "
       "alongside min %s (row = first to last unit), min %s with each row extended to its PDU"
       % (pct(cov_svc("BW-1", "plan")), pct(cov_svc("BW-1", "alongside")), pct(cov_svc("BW-1", "alongside_to_pdu")))),
    _r("E-101", "note 4", [128, 147, 1500], "busway section, support 1500 max (NFPA 70 art. 368)",
       "BW-1 128 x 147; %d floor stands at <= 1400 c/c (max %.1f), 150 from the ends of every run"
       % (len(SUPPORTS), sup_max)),
    _r("E-101", "note 5", [683, 127, 610], "telecom tray section", "CT-1 683 x 127"),
    _r("E-101", "note 6", [300], "300 clear tray-busway on at least one axis (TIA-942 7.3.1 table 2)",
       "minimum %.1f in plan for every tray/busway pair (margin %.1f)" % (sep, sep - 300.0)),
    _r("E-101", "note 7", [1800], "1800 above each PDU over its full footprint is dedicated electrical space, no piping",
       "dedicated spaces (+1959 to +3759) empty: nearest CHW-1 %.1f (3D), nearest service of any kind %.1f; no CHW-1 "
       "beneath any PDU footprint either (min plan gap %.2f); CT-1 min %.2f" % (pdu_space_chw, pdu_space_any,
                                                                              pdu_chw_min, pdu_tray_min)),
    _r("E-101", "note 8", [900], "900 working space at every PDU front", "kept free (routing under floor)"),
    _r("E-101", "detail 3 power one-line", [128, 147, 225], "service entry -> BW-1 -> PDU-01..04 225 kVA -> rows A..D",
       "BW-1 runs beneath every PDU footprint (plan gap max %.0f): %s; tap-off through the floor not modelled"
       % (pdu_bus_max, _bus_pdu)),
    _r("E-101", "entry", [12470], "busway feed + telecom riser entry, west wall",
       "entry point (0, 12470): BW-1 lead-in BW-1-001 %.0f from it (centred on it), CT-1 trunk CT-1-001 ends %.0f "
       "from it (%.0f clear of the busway lead-in); one network each" % (entry_dist["BW-1"], entry_dist["CT-1"],
                                                                         B_LEAD_Y - hb - T_TRUNK_TOP)),
    # F-101
    _r("F-101", "plan dims", [1250, 2500], "head grid 1250 from walls, 2500 typical",
       "94 ceiling heads on the drawn grid incl. relocated heads (x 17350 above y 15600, y 14350 east of x 18600)"),
    _r("F-101", "note 1", [94, 10], "94 ceiling + 10 in-aisle heads", "104 IfcFireSuppressionTerminal SPRINKLER"),
    _r("F-101", "note 3/4/5", [460], "pendent heads, deflector per A-301, 460 clear below every deflector",
       "deflectors +3024.6 (ceiling) / +1890 (in aisle); no service within 460 of any deflector (nearest %.1f in 3D); "
       "services pass beneath %d head(s) in plan, all under the floor" % (min(head_min.values()), heads_over)),
    _r("F-101", "note 6", [20.9, 4600], "max area per head / spacing", "drawn layout: max spacing 3600, max area 9.0 m2"),
    _r("F-101", "note 7", [], "no sprinklers below the access floor", "none modelled below the floor"),
    _r("F-101", "note 8", [1200], "in-aisle heads under the containment roof (NFPA 13 10.2.7.4.2)",
       "every roof panel has an in-aisle head beneath it; no service run is wider than 1200 (widest CT-1 683)"),
    _r("F-101", "coverage check table", [94, 10, 1100, 600, 0.7, 2300, 4600, 20.9],
       "table values (spacing 1100 / 600, 0.7 m2) do not match the dimensioned 2500 grid",
       "dimensioned grid used; limits 4600 / 20.9 m2 checked on the drawn layout"),
    _r("F-101", "detail 2", [1500], "column keep-out, head relocated clear", "relocated heads modelled where drawn"),
    # M-101
    _r("M-101", "note 3", [], "CHW S+R enter as shown, piped to every CRAH (perimeter and in-row), a header along every "
       "cabinet row to pick up its in-row units",
       "perimeter units piped: branches CHW-1-010/011/012 end beneath CRAH-01/02/03 and the east trunk CHW-1-006 ends "
       "beneath CRAH-04 (CHW-1 beneath %d of 4 perimeter units). Headers: one per hot aisle, shared by the two rows "
       "facing it (CHW-1-009 along rows A and B, CHW-1-003 along rows C and D) -- the shared-header reading of 'a "
       "header along every cabinet row'. In-row units, plan distance unit centre to CHW-1: %s; the DN50 take-offs are "
       "not modelled (rows B and C take-offs would cross BW-1 and CT-1, RFI-02)" % (len(perim_beneath), _inrow)),
    _r("M-101", "note 4", [100, 4, 114.3, 25, 168.3], "DN100, bare OD 114.3, insulate 25 min, jacket OD 168.3 for clash",
       "CHW-1 solid modelled at OD 168.3 (insulated envelope)"),
    _r("M-101", "note 5", [], "no piping in the dedicated electrical space over a PDU (NFPA 70 110.26(E))",
       "none: nearest CHW-1 %.1f from a dedicated space, never beneath a PDU (min plan gap %.2f)"
       % (pdu_space_chw, pdu_chw_min)),
    _r("M-101", "note 6", [], "sprinkler standoff and clear height", "see A-301"),
    _r("M-101", "note 7", [], "columns run full height", "columns 0..3050"),
    _r("M-101", "CHW consumers table", [3, 150, 4, 400, 50, 100], "units per row, capacity, branch DN",
       "all 16 consumers within %.0f of CHW-1 (centre, plan); 4 perimeter units with CHW-1 beneath them" % crah_max),
    _r("M-101", "detail 2", [914], "in-row CRAH service clearance",
       "kept free of services (routing under floor). CONFLICT: drawn in-aisle heads stand inside the 914 zone in "
       "front of in-row units: %s (RFI-05)" % _z914),
    _r("M-101", "entry", [12470, 2, 100], "CHW S+R entry 2 x DN100, west wall",
       "entry point (0, 12470): CHW-1 lead-in CHW-1-001 %.0f from it, north of the busway lead-in; one network. "
       "S+R represented single-line by CHW-1 at the insulated OD; a parallel return line (same OD, 50 gap) fits beside "
       "%d of %d CHW-1 segments clear of the other services, columns and PDUs (RFI-06)"
       % (entry_dist["CHW-1"], return_ok, len(RETURN_SPACE))),
    # model-wide statements
    _r("MODEL", "drops / terminations", [], "connections of the routed services to their equipment (no sheet "
       "dimensions them)",
       "none modelled: BW-1 spurs / trunk end beneath the PDUs, CHW-1 branches / trunk end beneath the perimeter "
       "CRAHs, CT-1 teeth end past the last cabinets; the through-floor drops are not modelled"),
]
OUT_DIR = os.path.dirname(os.path.abspath(OUT_PATH))
if OUT_DIR and not os.path.isdir(OUT_DIR):
    os.makedirs(OUT_DIR, exist_ok=True)
try:
    with open(os.path.join(OUT_DIR, "reconciliation.json"), "w") as fh:
        json.dump({"hall": "seed005_d100", "ifc": os.path.basename(OUT_PATH), "notes": REC, "rfis": RFIS,
                   "diagnostics": DIAG}, fh, indent=1)
except OSError:
    pass

# ----------------------------------------------------------------------------------------------
# 7. Write the model (last action)
# ----------------------------------------------------------------------------------------------
f.write(OUT_PATH)
