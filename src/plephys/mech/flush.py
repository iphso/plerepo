"""Flushing, cleaning, rinse/dilution, chemical dosing and hydrostatic-test helpers for piping
systems (pre-operational cleaning of hydronic / process-cooling-water circuits).

- `required_flush_flow`: smallest circuit flow giving at least v_min in every leg of every line;
  the governing segment is the one with the lowest velocity at that flow.
- `circuit_volumes`: pipework + component hold-up; FLUSH volume (bypassed components excluded)
  and SYSTEM volume (everything).
- Rinse / dilution, well-mixed displacement model:
      C_n = C_in + (C_0 - C_in) exp(-eta n)        (n = displaced volumes, eta = mixing eff.)
  `displacements_required` (whole n), `conc_after`, plus `simulate_dilution` (time-stepped CSTR,
  an independent numerical check) and `batch_dilution` (drain-and-refill passes, (1-f)^n).
- Dosing: ppm -> mass of active (default 8.34 lb/gal water), active -> product mass / volume,
  whole packages; volumetric application rates (gal per 1,000 gal); top-up increments.
- Times: displacement / fill / drain at a flow; gravity tank drain (Torricelli).
- Hydrostatic test pressure: max(factor x operating, minimum), capped by the lowest rating.
- `prorate_by_period`: split an activity's quantity over calendar days / shifts by hours.
- `relative_margin`: (limit - achieved)/limit for an upper limit, (achieved - limit)/limit lower.

References: UFC 3-230-13 (2023) closed-system pre-operational cleaning; ASHRAE Handbook HVAC
Applications ch. 50 (water treatment), BSRIA BG 29/2021 (pre-commission cleaning; flushing
velocities); Levenspiel, Chemical Reaction Engineering 3e ch. 5 (CSTR washout); ASME B31.9
937.3 / project spec for hydrostatic test.

Units: volumes, flows, velocities, areas, heads, pressures, masses and densities must carry units;
a bare number is refused (UnitsError). Plain floats: ppm, fractions, efficiencies, molecular
weights, counts, hours in *_h arguments. Concentration arithmetic (conc_after,
displacements_required, simulate_dilution, batch_dilution, relative_margin) is linear and
unit-preserving, so it accepts either quantities or bare numbers that share one unit; mixing a
quantity with a bare number raises.
"""

from __future__ import annotations

import math

from ..units import Q_, UnitsError, mag, q, require, strict
from .piping import Segment, velocity  # noqa: F401  (Segment re-exported)

LB_PER_GAL_WATER = 8.34  # conventional dosing basis: 1 ppm in 1,000 gal = 0.00834 lb
WATER_DOSING_DENSITY = Q_(LB_PER_GAL_WATER, "lb/gal")


def _same_kind(*xs):
    """Bare numbers are fine for unit-preserving arithmetic only if NONE of the inputs has units."""
    has = [hasattr(x, "units") for x in xs]
    if any(has) and not all(has):
        raise UnitsError("give every concentration/limit with units or every one as a bare number "
                         "in one common unit; not a mix")


# ---------------------------------------------------------------------------------------------
# Flushing flow and volumes
# ---------------------------------------------------------------------------------------------

def required_flush_flow(segments, v_min) -> dict:
    """Smallest total flow giving >= v_min in every leg of every Segment (each line carries the
    whole circuit flow, split equally between its legs). v_min: a velocity, or a dict
    {segment name: velocity} for per-line minima.

    Returns flow (gpm), the governing segment (lowest velocity at that flow, i.e. the one that
    sets the flow), and every segment's velocity at that flow."""
    req = []
    for s in segments:
        vm = (require(v_min[s.name], "ft/s", f"v_min[{s.name!r}]", allow_none=False)
              if isinstance(v_min, dict) else require(v_min, "ft/s", "v_min", allow_none=False))
        req.append((vm * s.area * s.legs).to("gpm"))
    i = max(range(len(segments)), key=lambda j: req[j].m)
    Qr = req[i]
    rows = [{"segment": s.name, "D": q(s.D).to("in"), "legs": s.legs,
             "V": velocity(Qr, s.D, s.legs), "flow_needed": r} for s, r in zip(segments, req)]
    ties = [s.name for s, r in zip(segments, req) if abs(r.m - Qr.m) <= 1e-9 * Qr.m]
    return {"flow": Qr, "governing_segment": segments[i].name, "tied_segments": ties, "governing_D": q(segments[i].D).to("in"),
            "V_governing": velocity(Qr, segments[i].D, segments[i].legs), "segments": rows}


def pipe_volume(segments) -> "Q_":
    """Liquid volume of the straight pipework of all legs (gal)."""
    return sum((s.volume for s in segments), Q_(0.0, "gal"))


def circuit_volumes(segments, components=()) -> dict:
    """components: iterable of dicts {name, holdup, bypassed(bool)}.
    FLUSH volume = pipework + hold-up of components NOT bypassed (what a displacement moves);
    SYSTEM volume = pipework + every component's hold-up (what chemicals are dosed on)."""
    components = [{**c, "holdup": require(c["holdup"], "gal", f"components[{i}].holdup",
                                          allow_none=False)} for i, c in enumerate(components)]
    vp = pipe_volume(segments)
    inpath = sum((q(c["holdup"]).to("gal") for c in components if not c.get("bypassed")),
                 Q_(0.0, "gal"))
    allc = sum((q(c["holdup"]).to("gal") for c in components), Q_(0.0, "gal"))
    return {"pipe": vp, "flush": vp + inpath, "system": vp + allc,
            "components_in_path": inpath, "components_all": allc}


@strict(volume="gal", flow="gpm")
def displacement_time(volume, flow, n=1) -> "Q_":
    """Time for n displacements of `volume` at `flow` (also fill time)."""
    return (q(volume) * n / q(flow)).to("hour")


@strict(tank_area="m**2", outlet_area="m**2", h0="m", h1="m")
def gravity_drain_time(tank_area, outlet_area, h0, h1=Q_(0, "ft"), Cd=0.61) -> "Q_":
    """Torricelli drain of a constant-section tank through an orifice from level h0 to h1:
    t = (A_t / (Cd A_o)) * sqrt(2/g) * (sqrt(h0) - sqrt(h1))."""
    g = 9.80665
    At, Ao = mag(tank_area, "m**2"), mag(outlet_area, "m**2")
    t = At / (Cd * Ao) * math.sqrt(2 / g) * (math.sqrt(mag(h0, "m")) - math.sqrt(mag(h1, "m")))
    return Q_(t, "s").to("min")


# ---------------------------------------------------------------------------------------------
# Rinse / dilution
# ---------------------------------------------------------------------------------------------

def conc_after(C0, C_in, n, eta=1.0):
    """Well-mixed displacement: C_n = C_in + (C0 - C_in) exp(-eta n). Works with pint or floats
    (both concentrations alike)."""
    _same_kind(C0, C_in)
    return C_in + (C0 - C_in) * math.exp(-float(eta) * float(n))


def displacements_required(C0, C_in, C_target, eta=1.0, whole=True, sense="upper") -> dict:
    """Number of displacements for the circuit to meet a limit on concentration/conductivity:
        n = ln((C0 - C_in)/(C_target - C_in)) / eta        (from C_n = C_in + (C0-C_in) e^{-eta n})
    sense='upper': C_target is an upper limit (C_n <= C_target, the usual rinse-down);
    sense='lower': C_target is a lower limit (C_n >= C_target).
    Already compliant -> n = 0. A limit the incoming water cannot reach (C_in on the wrong side of
    or equal to the limit) -> ValueError. Returns n (ceil if whole), n_exact, C_n and margins in
    both forms: displacements (n - n_exact)/n and concentration (limit-sense relative margin)."""
    _same_kind(C0, C_in, C_target)
    if hasattr(C0, "units"):
        u = str(q(C0).units)
        c0, ci, ct = mag(C0, u), mag(C_in, u), mag(C_target, u)
    else:
        c0, ci, ct = float(C0), float(C_in), float(C_target)
    up = sense == "upper"
    ok = (lambda c: c <= ct) if up else (lambda c: c >= ct)  # noqa: E731
    if ok(c0):
        return {"n": 0, "n_exact": 0.0, "C_n": c0, "margin_displacements": None,
                "margin_concentration": relative_margin(ct, c0, sense)}
    if not ok(ci) or ci == ct:
        raise ValueError("the incoming water does not meet the limit: it is never reached")
    n_exact = math.log((c0 - ci) / (ct - ci)) / float(eta)
    n = math.ceil(n_exact - 1e-12) if whole else n_exact
    cn = conc_after(c0, ci, n, eta)
    return {"n": n, "n_exact": n_exact, "C_n": cn,
            "margin_displacements": (n - n_exact) / n if n else None,
            "margin_concentration": relative_margin(ct, cn, sense)}


def simulate_dilution(C0, C_in, n_displacements, eta=1.0, steps_per_displacement=2000) -> float:
    """Time-stepped check of the displacement model: a CSTR of volume V fed at Q with incoming
    concentration C_in, with effective exchange eta: dC/dtau = -eta (C - C_in), tau = Q t / V.
    Integrated with classical RK4; converges to conc_after(). Bare concentrations (one unit)."""
    c, ci = float(C0), float(C_in)
    h = 1.0 / steps_per_displacement
    f = lambda x: -eta * (x - ci)  # noqa: E731
    for _ in range(int(round(n_displacements * steps_per_displacement))):
        k1 = f(c); k2 = f(c + h / 2 * k1); k3 = f(c + h / 2 * k2); k4 = f(c + h * k3)  # noqa: E702
        c += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return c


def batch_dilution(C0, C_in, retained_fraction, passes: int) -> float:
    """Drain-and-refill passes: each pass leaves `retained_fraction` of the old water (hold-up
    that does not drain) mixed with fresh: C_n = C_in + (C0 - C_in) r^n."""
    _same_kind(C0, C_in)
    return C_in + (C0 - C_in) * float(retained_fraction) ** int(passes)


@strict(V1="gal", V2="gal")
def blend(C1, V1, C2, V2):
    """Concentration after mixing two volumes (with units): (C1 V1 + C2 V2)/(V1 + V2)."""
    _same_kind(C1, C2)
    return (C1 * q(V1) + C2 * q(V2)) / (q(V1) + q(V2))


# ---------------------------------------------------------------------------------------------
# Dosing
# ---------------------------------------------------------------------------------------------

@strict(volume="gal", water_density="lb/gal")
def active_mass_for_ppm(ppm, volume, water_density=WATER_DOSING_DENSITY) -> "Q_":
    """Mass of active species for a residual of `ppm` (mg/L, by mass) in `volume` of water:
    m = ppm x 1e-6 x V x rho_w. Default rho_w = 8.34 lb/gal (dosing convention:
    1 ppm in 1,000 gal = 0.00834 lb)."""
    rho = mag(water_density, "lb/gal")
    return Q_(float(ppm) * 1e-6 * mag(volume, "gal") * rho, "lb")


@strict(active_mass="lb", product_density="lb/gal")
def product_for_active(active_mass, active_fraction, product_density=None) -> dict:
    """Product needed to deliver `active_mass` of active species.
    active_fraction: mass fraction of the active species in the product (0-1; pass 0.12 for 12 %).
    product_density (a density with units, e.g. "10.9 lb/gal") converts to a product volume
    for liquids; None for dry products.
    CAUTION: confirm what the 'active' content is expressed as (e.g. % as Mo vs as Na2MoO4,
    % as NO2 vs as NaNO2) -- convert with `as_species` first if the residual is stated
    as a different species."""
    if not 0 < float(active_fraction) <= 1:
        raise ValueError("active_fraction is a fraction 0-1 (12 % -> 0.12)")
    mass = q(active_mass).to("lb") / float(active_fraction)
    out = {"mass": mass}
    if product_density:
        rho = mag(product_density, "lb/gal")
        out["volume"] = Q_(mass.m / rho, "gal")
    return out


@strict(mass="lb")
def as_species(mass, mw_from, mw_to, atoms_ratio=1.0) -> "Q_":
    """Convert a mass expressed as one species to another (e.g. NaNO2 -> NO2: x 46.005/68.995)."""
    return q(mass) * float(mw_to) / float(mw_from) * float(atoms_ratio)


@strict(volume="gal", product_density="lb/gal", water_density="lb/gal")
def dose_to_ppm(ppm, volume, active_fraction, product_density=None, water_density=WATER_DOSING_DENSITY,
                ppm_existing=0.0) -> dict:
    """Product to raise `volume` from ppm_existing to ppm (increment dosing for top-ups)."""
    dppm = float(ppm) - float(ppm_existing)
    if dppm < 0:
        raise ValueError("target below existing residual: dilute, do not dose")
    act = active_mass_for_ppm(dppm, volume, water_density)
    return {"active_mass": act, "delta_ppm": dppm, **product_for_active(act, active_fraction,
                                                                        product_density)}


@strict(volume="gal")
def volumetric_dose(rate_per_1000, volume) -> "Q_":
    """Application rate in product units per 1,000 gal of basis volume (e.g. 1.5 gal/1000 gal).
    rate_per_1000 must carry its product unit (gal, lb, L, ...)."""
    r = q(rate_per_1000) if isinstance(rate_per_1000, str) else rate_per_1000
    if not hasattr(r, "units") or r.dimensionless:
        raise UnitsError("rate_per_1000: give the product amount with units, e.g. '1.5 gal' "
                         f"(per 1,000 gal), got {rate_per_1000!r}")
    return r * mag(volume, "gal") / 1000.0


def packages(quantity, package_size) -> dict:
    """Whole packages (round UP; tolerance 1e-9 so exact multiples are not bumped). quantity and
    package_size with units of the same dimension (e.g. gal and gal, lb and kg)."""
    for nm, v in (("quantity", quantity), ("package_size", package_size)):
        if not isinstance(v, str) and not hasattr(v, "units"):
            raise UnitsError(f"{nm}: give an amount with units, e.g. '5 gal', got {v!r}")
    n = math.ceil(float((q(quantity) / q(package_size)).to("").magnitude) - 1e-9)
    return {"packages": max(n, 0), "supplied": q(package_size) * max(n, 0)}


@strict(active_mass="lb", volume="gal", water_density="lb/gal")
def ppm_from_mass(active_mass, volume, water_density=WATER_DOSING_DENSITY) -> float:
    rho = mag(water_density, "lb/gal")
    return mag(active_mass, "lb") / (mag(volume, "gal") * rho) * 1e6


# ---------------------------------------------------------------------------------------------
# Hydrostatic test, scheduling and margins
# ---------------------------------------------------------------------------------------------

@strict(P_operating="psi", minimum="psi")
def hydro_test_pressure(P_operating, factor=1.5, minimum=None, ratings=None) -> dict:
    """Test pressure = max(factor x P_operating, minimum); must not exceed the lowest rating of
    any component in the circuit under test (ratings: dict name -> pressure, incl. temporary
    equipment). Returns test pressure, which rule set it, the lowest rating and ok."""
    if ratings:
        ratings = {k: require(v, "psi", f"ratings[{k!r}]", allow_none=False) for k, v in ratings.items()}
    pt = q(P_operating) * float(factor)
    gov = f"{factor} x operating"
    if minimum is not None and q(minimum) > pt:
        pt, gov = q(minimum), "minimum"
    out = {"P_test": pt.to("psi"), "governs": gov}
    if ratings:
        name, low = min(ratings.items(), key=lambda kv: q(kv[1]).to("psi").m)
        out.update(lowest_rating=q(low).to("psi"), lowest_rated=name, ok=bool(pt <= q(low)),
                   margin=float(((q(low) - pt) / q(low)).to("").m))
    return out


def prorate_by_period(start_h: float, finish_h: float, quantity=1.0, period_h=24.0,
                      origin_h=0.0) -> dict:
    """Split `quantity` of an activity running [start_h, finish_h) over periods
    [origin + k period, origin + (k+1) period) in proportion to hours. Returns {k: share}.
    Use period 24 for calendar days, 12 for shifts."""
    if finish_h < start_h:
        raise ValueError("finish before start")
    dur = finish_h - start_h
    out = {}
    if dur == 0:
        return out
    k = math.floor((start_h - origin_h) / period_h)
    while origin_h + k * period_h < finish_h:
        a = max(start_h, origin_h + k * period_h)
        b = min(finish_h, origin_h + (k + 1) * period_h)
        if b > a:
            out[k] = quantity * (b - a) / dur
        k += 1
    return out


def relative_margin(limit, achieved, sense="upper") -> float:
    """(limit - achieved)/limit for an upper limit; (achieved - limit)/limit for a lower limit.
    Both with units, or both bare numbers in one unit (a mix raises)."""
    _same_kind(limit, achieved)
    lim, ach = (float(q(x).m) if hasattr(x, "units") else float(x) for x in (limit, achieved))
    if hasattr(limit, "units") and hasattr(achieved, "units"):
        ach = mag(achieved, str(q(limit).units))
    return (lim - ach) / lim if sense == "upper" else (ach - lim) / lim

