"""Formwork and multistorey shoring: lateral pressure of fresh concrete (ACI 347R-14), slab
formwork design loads, shore-grid selection from a catalogue, and load distribution between
slabs, shores and reshores during construction (Grundy-Kabaila simplified method).

ACI 347R-14 Sec. 4.2.2.1 (inch-pound 4.2.2.1a, SI 4.2.2.1b; equation selection by Table
4.2.2.1a(a) / 4.2.2.1b).  Clause/equation/table numbers checked against the ACI excerpt
https://www.concrete.org/Portals/0/Files/PDF/CEU-347R-14.pdf (pp. 7-9):
* hydrostatic (always valid upper bound):  CCP = w h                         Eq. 4.2.2.1a(a)
* columns (no plan dimension > 6.5 ft), any rate:                            Eq. 4.2.2.1a(b)
      CCPmax = Cc Cw [150 + 9000 R / T]            psf  [Cc Cw (7.2 + 785 R/(T + 17.8)) kPa, 4.2.2.1b(b)]
  "with a minimum of 600Cw lb/ft2 [30Cw kPa], but in no case greater than wh"
* walls <= 14 ft tall with R < 7 ft/h:  Eq. 4.2.2.1a(b) (same as columns)
* walls > 14 ft tall with R < 7 ft/h, and all walls with 7 <= R <= 15 ft/h:  Eq. 4.2.2.1a(c)
      CCPmax = Cc Cw [150 + 43,400 / T + 2800 R / T]   [Cc Cw (7.2 + 1156/(T + 17.8) + 244 R/(T + 17.8)), 4.2.2.1b(c)]
  same minimum (600 Cw psf) and maximum (w h); walls with R > 15 ft/h, slump > 7 in, or
  internal vibration deeper than 4 ft: hydrostatic w h; SCC: full liquid head (4.2.2.2).
* Table 4.2.2.1a(c) unit weight coefficient Cw: w < 140 pcf: 0.5 (1 + w/145) but >= 0.80;
  140-150 pcf: 1.0; w > 150 pcf: w / 145  [SI: rho < 2240: 0.5 (1 + rho/2320) >= 0.80;
  2240-2400: 1.0; > 2400: rho/2320].
* Table 4.2.2.1a(b) chemistry coefficient Cc: Types I, II, III, no slag/fly ash: 1.0 (no
  retarder) / 1.2 (retarder); any type with < 70 % slag or < 40 % fly ash: 1.2 / 1.4; any type
  with >= 70 % slag or >= 40 % fly ash: 1.4 / 1.5.  ("Retarder" includes any admixture that
  delays setting: retarding water reducers, mid- and high-range water reducers.)

Grundy & Kabaila (1963), "Construction loads on slabs with shored formwork in multistory
buildings", ACI Journal 60(12); summarised in ACI 347.2R-17 Ch. 4: shores and reshores are
infinitely stiff relative to the slabs, the foundation is rigid, and a load increment applied
to a group of slabs tied together by shores is shared in proportion to slab flexural
stiffness (equal for slabs of equal stiffness; a just-placed slab has none).
"""

from __future__ import annotations

import math


from ..units import Q_, mag, require, strict

# ================================================================ ACI 347R-14 lateral pressure


@strict(w="lb/ft**3")
def cw_factor(w) -> float:
    """Unit weight coefficient Cw, ACI 347R-14 Table 4.2.2.1a(c) (w as density, e.g. 145 pcf):
    w < 140 pcf: 0.5 (1 + w/145) >= 0.80;  140 <= w <= 150: 1.0;  w > 150: w/145."""
    W = mag(w, "pcf")
    if W < 140 - 1e-6:
        return max(0.80, 0.5 * (1 + W / 145.0))
    if W <= 150 + 1e-6:
        return 1.0
    return W / 145.0


def cc_factor(cement: str = "I", retarder: bool = False, slag_pct: float = 0.0, fly_ash_pct: float = 0.0) -> float:
    """Chemistry coefficient Cc, ACI 347R-14 Table 4.2.2.1a(b).

    cement "I", "II", "III" (or "I/II") with no SCM: 1.0, or 1.2 with a retarder; any other
    type or a blend: 1.2 (1.4 with retarder); blends with >= 70 % slag or >= 40 % fly ash:
    1.4 (1.5 with retarder).  Set ``retarder`` for any set-retarding admixture
    (including water reducers that retard)."""
    if slag_pct >= 70 or fly_ash_pct >= 40:
        return 1.5 if retarder else 1.4
    plain = str(cement).upper().replace("TYPE", "").strip() in {"I", "II", "III", "I/II", "I-II"}
    if plain and slag_pct == 0 and fly_ash_pct == 0:
        return 1.2 if retarder else 1.0
    return 1.4 if retarder else 1.2


@strict(R="ft/hour", T="degF", h="ft", w="lb/ft**3")
def formwork_pressure(element: str, R, T, h, w=Q_(150, "pcf"), Cc: float = 1.0, Cw: float | None = None,
                      hydrostatic: bool = False, plan_dimension=None) -> dict:
    """Maximum lateral pressure of fresh concrete on vertical formwork, ACI 347R-14 4.2.2.1a.

    element "column" or "wall"; R rate of rise (ft/h), T concrete temperature at placement,
    h placement height (depth of fluid concrete), w concrete density (pcf, i.e. lb/ft**3 mass
    density), Cc chemistry coefficient (``cc_factor``), Cw from w unless given.  Set
    ``hydrostatic`` for SCC, slump > 7 in, or internal vibration deeper than 4 ft.  A "column"
    with a plan dimension > 6.5 ft is treated as a wall.
    Returns Cmax (governing pressure), the equation used, the hydrostatic pressure w h, the
    minimum 600 Cw and the head h_eff = Cmax / w at which the pressure envelope reaches Cmax."""
    Rr, TT, H, W = mag(R, "ft/hour"), mag(T, "degF"), mag(h, "ft"), mag(w, "pcf")
    cw = cw_factor(w) if Cw is None else float(Cw)
    hyd = W * H  # psf (pcf density x ft under standard gravity -> lbf/ft2 numerically)
    el = element.lower()
    if el == "column" and plan_dimension is not None and mag(require(plan_dimension, "ft", "plan_dimension"), "ft") > 6.5:
        el = "wall"
    if el not in ("column", "wall"):
        raise ValueError("element must be 'column' or 'wall'")
    if hydrostatic:
        p, eq = hyd, "hydrostatic w h"
    elif el == "column":
        p, eq = cw * Cc * (150 + 9000 * Rr / TT), "Eq. 4.2.2.1a(b) (column)"
    elif Rr > 15:
        p, eq = hyd, "hydrostatic (wall, R > 15 ft/h)"
    elif Rr < 7 and H <= 14:
        p, eq = cw * Cc * (150 + 9000 * Rr / TT), "Eq. 4.2.2.1a(b) (wall, R < 7 ft/h, h <= 14 ft)"
    else:
        p, eq = cw * Cc * (150 + 43400 / TT + 2800 * Rr / TT), "Eq. 4.2.2.1a(c) (wall)"
    pmin = 600 * cw
    if not eq.startswith("hydrostatic"):
        p = max(p, pmin)
    p = min(p, hyd)
    return {"Cmax": Q_(p, "psf"), "equation": eq, "hydrostatic": Q_(hyd, "psf"), "minimum": Q_(pmin, "psf"),
            "Cw": cw, "Cc": Cc, "governed_by": "hydrostatic" if abs(p - hyd) < 1e-9 else eq,
            "h_eff": Q_(p / W, "ft") if W else None}


@strict(R="m/hour", T="degC", h="m", w="kg/m**3")
def formwork_pressure_si(element: str, R, T, h, w=Q_(2400, "kg/m**3"), Cc: float = 1.0,
                         Cw: float | None = None, hydrostatic: bool = False) -> dict:
    """ACI 347R-14 4.2.2.1b (SI): column / wall (R < 2.1 m/h, h <= 4.2 m) Eq. 4.2.2.1b(b)
    Cmax = Cw Cc (7.2 + 785 R/(T + 17.8)) kPa; wall otherwise (R <= 4.5 m/h) Eq. 4.2.2.1b(c)
    Cmax = Cw Cc (7.2 + 1156/(T + 17.8) + 244 R/(T + 17.8)); min 30 Cw kPa, max rho g h.
    Cw from the SI column of Table 4.2.2.1a(c) (thresholds 2240 / 2400 kg/m3, 2320 kg/m3)."""
    Rr, TT, H = mag(R, "m/hour"), mag(T, "degC"), mag(h, "m")
    rho = mag(w, "kg/m**3")
    if Cw is not None:
        cw = float(Cw)
    elif rho < 2240 - 1e-6:
        cw = max(0.80, 0.5 * (1 + rho / 2320.0))
    elif rho <= 2400 + 1e-6:
        cw = 1.0
    else:
        cw = rho / 2320.0
    hyd = rho * 9.80665 * H / 1000.0
    el = element.lower()
    if hydrostatic:
        p, eq = hyd, "hydrostatic"
    elif el == "column" or (Rr < 2.1 and H <= 4.2):
        p, eq = cw * Cc * (7.2 + 785 * Rr / (TT + 17.8)), "column / wall low-rise form"
    elif Rr > 4.5:
        p, eq = hyd, "hydrostatic (wall, R > 4.5 m/h)"
    else:
        p, eq = cw * Cc * (7.2 + 1156 / (TT + 17.8) + 244 * Rr / (TT + 17.8)), "wall form"
    if not eq.startswith("hydrostatic"):
        p = max(p, 30 * cw)
    p = min(p, hyd)
    return {"Cmax": Q_(p, "kPa"), "equation": eq, "hydrostatic": Q_(hyd, "kPa")}


@strict(thickness="inch", unit_weight="lbf/ft**3", formwork="psf", live="psf", other="psf")
def slab_form_design_load(thickness, unit_weight=Q_(150, "pcf_f"), formwork=Q_(10, "psf"),
                          live=Q_(50, "psf"), other=Q_(0, "psf"), minimum_total=None) -> dict:
    """Vertical design load on slab formwork / shoring, ACI 347R-14 4.2.1:
    dead = concrete (unit weight x thickness) + formwork; construction live load 50 psf
    (75 psf where motorized carts are used); ``other`` for protective decks, stored material
    etc.  ACI 347R-14 sets a minimum combined dead + live of 100 psf (125 psf with motorized
    carts) -- pass ``minimum_total`` to apply it.  All values are inputs (task documents
    govern)."""
    dead = (unit_weight * thickness).to("psf") + formwork
    tot = dead + live + other
    if minimum_total is not None:
        tot = max(tot, require(minimum_total, "psf", "minimum_total").to("psf"))
    return {"concrete": (unit_weight * thickness).to("psf"), "dead": dead.to("psf"), "total": tot.to("psf")}


@strict(dead_load="lbf", edge_length="ft", wind_pressure="psf", exposed_area="ft**2", minimum_per_ft="lbf/ft")
def formwork_lateral_load(dead_load=None, fraction: float = 0.02, edge_length=None,
                          minimum_per_ft=Q_(100, "lbf/ft"), wind_pressure=None, exposed_area=None) -> dict:
    """Horizontal design load for slab formwork / shoring bracing: the greatest of
    ``fraction`` x total dead (vertical) load supported (ACI 347R-14 4.2.3.2, elevated floor
    formwork: 2 percent of total dead load), ``minimum_per_ft`` x slab edge length (4.2.3.2:
    100 lb/linear ft [1.5 kN/m] of floor edge), and wind pressure x exposed area (4.2.3.1:
    ASCE/SEI 7 with the ASCE/SEI 37 reduction, or the local code lateral wind pressure but not
    less than 15 psf).  Wall/column form bracing (4.2.3.3): 100 lb/linear ft of wall length or
    column width applied at the top (use edge_length = wall length).
    Pass only the terms the governing document uses (set minimum_per_ft=0 to drop it)."""
    cands = {}
    if dead_load is not None:
        cands["notional"] = (dead_load * float(fraction)).to("lbf")
    if edge_length is not None and minimum_per_ft is not None:
        cands["edge_minimum"] = (minimum_per_ft * edge_length).to("lbf")
    if wind_pressure is not None and exposed_area is not None:
        cands["wind"] = (wind_pressure * exposed_area).to("lbf")
    if not cands:
        raise ValueError("give dead_load, edge_length or wind_pressure + exposed_area")
    gov = max(cands, key=lambda k: cands[k].magnitude)
    return {"H": cands[gov], "governs": gov, "candidates": cands}


# ================================================================ shore grid selection

@strict(design_load="psf", required_extension="ft", area="ft**2")
def select_shore_grid(design_load, required_extension, posts: list[dict], spacings: list,
                      area=None, count: str = "area") -> dict:
    """Feasible (post type, square grid spacing) combinations for slab shoring, cheapest first.

    Design load per post P = design_load x s^2 (tributary area of a square grid s x s);
    feasible when P <= the post's rated (allowable) capacity and its maximum extension >=
    ``required_extension``.  ``posts``: [{"post_type"/"name", "max_extension" (length),
    "capacity" (force), "cost" (optional, per post)}]; values may be quantities or strings
    ("13 ft", "8000 lbf").  With ``area`` the post count is ceil(area / s^2) (count="area")
    and the option cost is count x unit cost.  Returns every feasible option and the cheapest
    (fewest posts when no costs are given)."""
    q = mag(design_load, "psf")
    ext = mag(required_extension, "ft")
    opts = []
    for p in posts:
        name = p.get("post_type", p.get("name"))
        mx = mag(require(p.get("max_extension"), "ft", f"{name}.max_extension", allow_none=False), "ft")
        cap = mag(require(p.get("capacity", p.get("rated_capacity")), "lbf", f"{name}.capacity",
                          allow_none=False), "lbf")
        cost = float(p.get("cost", p.get("cost_units", 0)) or 0)
        for s in spacings:
            sv = mag(require(s, "ft", "spacing"), "ft") if not isinstance(s, (int, float)) else float(s)
            P = q * sv * sv
            o = {"post_type": name, "spacing_ft": sv, "load_per_post": Q_(P, "lbf"), "capacity": Q_(cap, "lbf"),
                 "utilisation": P / cap, "extension_ok": mx >= ext - 1e-9, "capacity_ok": P <= cap + 1e-9}
            o["feasible"] = o["extension_ok"] and o["capacity_ok"]
            if area is not None:
                n = math.ceil(mag(area, "ft**2") / (sv * sv) - 1e-9)
                o["posts"] = n
                o["cost"] = n * cost
            opts.append(o)
    feas = [o for o in opts if o["feasible"]]
    keyf = (lambda o: (o.get("cost", 0), o.get("posts", 0), -o["spacing_ft"])) if area is not None \
        else (lambda o: (-o["spacing_ft"],))
    feas.sort(key=keyf)
    return {"feasible": feas, "best": feas[0] if feas else None, "all": opts}


@strict(Lx="ft", Ly="ft", spacing="ft", area="ft**2")
def shore_count(spacing, area=None, Lx=None, Ly=None, method: str = "area") -> int:
    """Number of shores / reshores on a square grid.  method="area": ceil(area / s^2);
    method="grid": (ceil(Lx/s) + 1) (ceil(Ly/s) + 1) posts at grid intersections including both
    edges; method="bays": ceil(Lx/s) ceil(Ly/s) (one post per bay)."""
    s = mag(spacing, "ft")
    if method == "area":
        return math.ceil(mag(area, "ft**2") / (s * s) - 1e-9)
    nx, ny = math.ceil(mag(Lx, "ft") / s - 1e-9), math.ceil(mag(Ly, "ft") / s - 1e-9)
    if method == "grid":
        return (nx + 1) * (ny + 1)
    if method == "bays":
        return nx * ny
    raise ValueError("method: 'area', 'grid' or 'bays'")


# ================================================================ Grundy-Kabaila

def shoring_sequence(operations: list[dict], stiffness: dict | None = None) -> dict:
    """Simplified (Grundy-Kabaila) analysis of loads in slabs, shores and reshores.

    Floors are numbered 1, 2, ... upward; level 0 is the rigid foundation.  Shore (or reshore)
    level k sits between floor k-1 and floor k.  Loads are in any consistent unit, usually as
    multiples of the slab self-weight D (plain numbers).  Operations, applied in order:

    {"op": "cast", "floor": k, "load": 1.0}        place floor k on shores at level k
                                                   (shores installed, slab weight applied; the
                                                   fresh slab has zero stiffness)
    {"op": "harden", "floor": k, "stiffness": 1}   slab k starts to act (default stiffness 1)
    {"op": "add", "floor": k, "load": x}           extra load (construction live, + or -)
    {"op": "remove", "level": k}                   strip shores / remove reshores at level k
    {"op": "reshore", "level": k}                  install snug reshores at level k (zero load)

    A load increment at floor f goes to the group of floors tied together by shore levels:
    if the group reaches the foundation it is carried there (rigid shores, rigid base);
    otherwise it is shared by the slabs of the group in proportion to their stiffness.
    Removing a shore level releases its force: downward on the group above, upward on the
    group below.  Slabs cast with "cast" harden automatically at the next operation unless
    ``auto_harden`` is set False in the op ({"op": "cast", ..., "auto_harden": false}).
    ``stiffness``: optional {floor: relative stiffness} applied on hardening.

    Shores cannot carry tension: a level whose force would become negative is released and
    treated as lifted off (it carries nothing until its "remove"); each case is reported in
    ``warnings``.

    Returns the history (after every operation: slab loads, shore-level forces) and the
    maximum load ratio of each slab and shore level; slab load = load the slab carries in
    flexure (its own weight + shore load from above - shore reaction from below)."""
    stiff = {int(k): float(v) for k, v in (stiffness or {}).items()}
    k_of: dict[int, float] = {}     # floor -> stiffness (0 fresh)
    slab: dict[int, float] = {}     # floor -> load carried by the slab
    shore: dict[int, float] = {}    # level -> compressive force (present levels only)
    pending: list[int] = []
    lifted: set[int] = set()
    history = []
    warnings = []

    def group(f):
        """Floors tied to floor f through present shore levels, and whether ground is reached."""
        g, ground = {f}, False
        x = f
        while x in shore:          # level x supports floor x from floor x-1
            if x - 1 == 0:
                ground = True
                break
            g.add(x - 1)
            x -= 1
        x = f
        while x + 1 in shore:
            g.add(x + 1)
            x += 1
        return sorted(g), ground

    def apply(f, P):
        """Apply load increment P (downward) at floor f."""
        if P == 0:
            return
        g, ground = group(f)
        if ground:
            # all to the foundation: shore levels from f down to 1 carry +P
            for lvl in range(1, f + 1):
                shore[lvl] += P
            return
        ks = {x: k_of.get(x, 0.0) for x in g}
        K = sum(ks.values())
        if K <= 0:
            raise ValueError(f"load at floor {f} has no stiff slab or foundation to go to")
        share = {x: P * ks[x] / K for x in g}
        for x in g:
            slab[x] = slab.get(x, 0.0) + share[x]
        # shore level between floor x and x+1 (level x+1) inside the group: increment =
        # load applied above x  -  load carried by slabs above x
        for x in g:
            if x + 1 in shore and x + 1 in g:
                above = [y for y in g if y > x]
                applied = P if f > x else 0.0
                shore[x + 1] += applied - sum(share[y] for y in above)

    def release(lvl):
        F = shore.pop(lvl)
        apply(lvl, F)                    # floor lvl loses support: +F downward on its group
        if lvl - 1 >= 1:
            apply(lvl - 1, -F)           # floor below loses the shore load

    for n, op in enumerate(operations):
        kind = op["op"].lower()
        if kind in ("remove", "reshore"):
            for f in pending:
                k_of[f] = stiff.get(f, 1.0)
            pending = []
        if kind == "cast":
            f = int(op["floor"])
            for f0 in pending:
                k_of[f0] = stiff.get(f0, 1.0)
            pending = []
            shore.setdefault(f, 0.0)
            k_of[f] = 0.0
            slab.setdefault(f, 0.0)
            apply(f, float(op.get("load", 1.0)))
            if op.get("auto_harden", True):
                pending.append(f)
        elif kind == "harden":
            f = int(op["floor"])
            k_of[f] = float(op.get("stiffness", stiff.get(f, 1.0)))
        elif kind == "add":
            apply(int(op["floor"]), float(op["load"]))
        elif kind == "reshore":
            shore[int(op["level"])] = 0.0
        elif kind == "remove":
            lvl = int(op["level"])
            if lvl in lifted:
                lifted.discard(lvl)
            else:
                if lvl not in shore:
                    raise ValueError(f"operation {n}: no shores at level {lvl}")
                release(lvl)
        else:
            raise ValueError(f"unknown op {op['op']!r}")
        # shores cannot carry tension: a level pulled into tension lifts off (released, inactive)
        for _ in range(100):
            neg = [lv for lv, v in shore.items() if v < -1e-9]
            if not neg:
                break
            lv = min(neg, key=lambda x: shore[x])
            warnings.append(f"after op {n} shore level {lv} would be in tension ({shore[lv]:.3f}); "
                            "treated as lifted off (carries no load until removed)")
            release(lv)
            lifted.add(lv)
        history.append({"op": op, "slabs": dict(sorted(slab.items())), "shores": dict(sorted(shore.items()))})
    max_slab: dict[int, float] = {}
    max_shore: dict[int, float] = {}
    for h in history:
        for f, v in h["slabs"].items():
            max_slab[f] = max(max_slab.get(f, -math.inf), v)
        for lv, v in h["shores"].items():
            max_shore[lv] = max(max_shore.get(lv, -math.inf), v)
    return {"history": history, "max_slab": max_slab, "max_shore": max_shore,
            "max_slab_ratio": max(max_slab.values()) if max_slab else 0.0,
            "max_shore_ratio": max(max_shore.values()) if max_shore else 0.0, "warnings": warnings}


def shoring_cycle(n_shored: int, n_reshored: int = 0, n_floors: int = 8, slab_load: float = 1.0,
                  construction_load: float = 0.0, stiffness: dict | None = None) -> dict:
    """Standard repetitive cycle analysed with ``shoring_sequence`` (ACI 347.2R-17 Ch. 4):
    ``n_shored`` levels of shores and ``n_reshored`` levels of reshores below them.
    Each cycle casts floor k on shores (plus ``construction_load`` while fresh, removed after);
    then, once n_shored shore levels are in place, the lowest shore level is stripped and (if
    n_reshored > 0) immediately reshored, and the lowest reshore level beyond n_reshored is
    removed.  With n_reshored = 0 this is Grundy-Kabaila's shores-only sequence.
    Checked against Concrete Construction Engineering Handbook 2nd ed. Ch. 8 Tables 8.1-8.2
    (Grundy-Kabaila 1963; Lasisi & Ng 1979): shores-only maxima 2.25 (2 levels), 2.37 (3; the
    handbook prints 2.36), 2.44 (4; printed 2.43), converged 2.00; 1+1..1+5, 2+1 and 3+1
    agree within 0.01.  For 2+2 and more reshores (and 3+2 and up) this sequence gives a
    constant 1.875 / 2.03 where Table 8.2 lists 1.75-1.55 / 1.97-1.77: the published values
    depend on Lasisi & Ng's stripping / reshore-removal order (not reproduced here) and here
    reshores lift off in tension (see ``warnings``) -- build the exact sequence with
    ``shoring_sequence`` when a task specifies it.
    Loads are multiples of the slab self weight when slab_load = 1.  Returns the
    ``shoring_sequence`` result plus the generated operations."""
    if n_shored < 1:
        raise ValueError("n_shored must be >= 1")
    ops = []
    shores, reshores = [], []
    for k in range(1, n_floors + 1):
        ops.append({"op": "cast", "floor": k, "load": slab_load})
        shores.append(k)
        if construction_load:
            ops.append({"op": "add", "floor": k, "load": construction_load})
            ops.append({"op": "add", "floor": k, "load": -construction_load})
        if len(shores) >= n_shored:
            lvl = shores.pop(0)
            ops.append({"op": "remove", "level": lvl})
            if n_reshored > 0:
                ops.append({"op": "reshore", "level": lvl})
                reshores.append(lvl)
        while len(reshores) > n_reshored:
            ops.append({"op": "remove", "level": reshores.pop(0)})
    res = shoring_sequence(ops, stiffness)
    res["operations"] = ops
    return res
