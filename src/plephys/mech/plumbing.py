"""Plumbing and fuel gas: water-supply demand and sizing, gas pipe sizing equations, storm
drainage, domestic hot water, expansion tanks.

Code tables are INPUTS (fixture-unit values, the Hunter demand curve table, gas specific
gravity factors from the adopted code edition, rainfall intensity, velocity limits). Only the
equations are coded.

- Water demand from water-supply fixture units: linear interpolation of the Hunter curve table
  the project's code uses (IPC Appendix E Table E103.3(3) / UPC Table A 103.1 -- separate
  flush-tank and flush-valve columns; pass the column).
- Water pipe sizing (IPC Appendix E sec. E103.3 method): pressure available for friction =
  P_main - 0.433 psi/ft * elevation - P_fixture,min - meter & other losses; uniform friction
  rate = available / (developed length * (1 + fitting allowance)) * 100 ft; Hazen-Williams
  p = 4.52 Q^1.85 / (C^1.85 d^4.87) psi/ft (piping.hazen_williams_psi); velocity limit check.
- Fuel gas (IFGC sec. 402.4, as printed in the code -- solved for D):
    low pressure (< 1.5 psi):   D = Q^0.381 / [19.17 (dH/(Cr L))^0.206]               (eq. 4-1)
    high pressure (>= 1.5 psi): D = Q^0.381 / [18.93 ((P1^2 - P2^2) Y/(Cr L))^0.206]  (eq. 4-2)
    i.e. Q = (19.17 D)^(1/0.381) (dH/(Cr L))^(0.206/0.381) ~ 2325 D^2.625 (...)^0.541 (the
    NFPA 54 "2313 D^2.623" form agrees within 0.5 %). Q cfh at 60 F/30 inHg, D inside diameter
    in, dH in. w.c., P psia (gauge + 14.7), L ft; Cr, Y from IFGC Table 402.4 (natural gas
    Cr = 0.6094, Y = 0.9992; undiluted propane Cr = 1.2462, Y = 0.9910) -- overridable.
    Verified: eq. 4-1 reproduces IFGC Tables 402.4(2) (0.5 in. w.c.) and 402.4(3) (3 in. w.c.)
    within 1 % (the printed-D form runs ~0.6 % high). CAUTION: the 2-psi table 402.4(5) is NOT
    reproduced by eq. 4-2 (table is 5 % (1/2 in) to 13 % (1 in and up) lower) -- when the task
    says "use the tables", read the table.
- Storm drainage: Q = A i (roof area, rainfall intensity); IPC 1106.4 adds 50 % of vertical
  wall area draining to the roof. 1 in/h on 1 ft^2 = 0.0104 gpm.
- DHW recirculation: heat loss of insulated pipe q/L = (Tw - Ta) / (ln(r2/r1)/(2 pi k) +
  1/(2 pi r2 h_o)); recirc flow = sum q / (rho cp dT_allow) (ASPE Data Book vol. 2 ch. 6;
  ASHRAE Applications ch. 51 "Service Water Heating"). Water heater recovery = q eta /(rho cp dT).
- Expansion tanks (ASHRAE HVAC Systems & Equipment 2020 ch. 13 eq. 4-5 / ch. 51 Applications):
    closed (plain/compression): Vt = Vs [(v2/v1 - 1) - 3 alpha dt] / (Pa/P1 - Pa/P2)
    diaphragm/bladder:          Vt = Vs [(v2/v1 - 1) - 3 alpha dt] / (1 - P1/P2)
  v1, v2 specific volumes of water at the fill and maximum temperatures (CoolProp), alpha
  linear expansion of the piping (steel 6.5e-6 /F = 11.7e-6 /K, copper 9.5e-6 /F), pressures
  absolute.
"""

from __future__ import annotations

import math

from CoolProp.CoolProp import PropsSI

from ..units import Q_, mag, require, strict
from .piping import hazen_williams_psi

# ------------------------------------------------------------------------------------------------
# water supply
# ------------------------------------------------------------------------------------------------


def demand_from_fixture_units(wsfu: float, table: list) -> "Q_":
    """Probable peak demand (gpm) from total water-supply fixture units, by linear interpolation
    of the Hunter-curve table the adopted code gives (pairs [(wsfu, gpm-with-units), ...])."""
    pts = sorted((float(w), mag(require(g, "gpm", "table flow"), "gpm")) for w, g in table)
    x = float(wsfu)
    if x < pts[0][0] or x > pts[-1][0]:
        raise ValueError(f"{x} WSFU outside the table ({pts[0][0]}..{pts[-1][0]})")
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return Q_(y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0, "gpm")
    return Q_(pts[-1][1], "gpm")


@strict(P_main="psi", elevation="ft", P_fixture="psi", meter_loss="psi", other_losses="psi",
        developed_length="ft")
def available_friction_rate(P_main, elevation, P_fixture, developed_length, meter_loss=Q_(0, "psi"),
                            other_losses=Q_(0, "psi"), fitting_allowance: float = 0.0,
                            psi_per_ft_head: float = 0.433) -> dict:
    """IPC Appendix E E103.3 uniform friction loss: available = P_main - 0.433 * elevation
    - P_fixture - meter - other; rate per 100 ft = available / (L_dev (1 + allowance)) * 100.
    fitting_allowance e.g. 0.2-0.5 if the method/spec adds fittings as a % of length."""
    static = psi_per_ft_head * mag(elevation, "ft")
    avail = mag(P_main, "psi") - static - mag(P_fixture, "psi") - mag(meter_loss, "psi") - mag(other_losses, "psi")
    Leq = mag(developed_length, "ft") * (1 + float(fitting_allowance))
    if avail <= 0:
        raise ValueError(f"no pressure available for friction ({avail:.2f} psi)")
    return {"available": Q_(avail, "psi"), "static_loss": Q_(static, "psi"),
            "rate_per_100ft": Q_(avail / Leq * 100, "psi"), "equivalent_length": Q_(Leq, "ft")}


@strict(flow="gpm", max_rate="psi", v_max="ft/s", length="ft")
def size_water_pipe(flow, candidates: dict, max_rate=None, v_max=None, C: float = 150.0,
                    length=Q_(100, "ft")) -> dict:
    """Smallest candidate pipe that meets a friction rate (psi per 100 ft, Hazen-Williams with
    C) and/or a velocity limit. candidates: {name: inside diameter} (e.g. from
    piping.pipe_dims(...)['ID']). Returns the selection and a row per candidate."""
    rows = []
    for name, d in sorted(candidates.items(), key=lambda kv: mag(require(kv[1], "in", "ID"), "in")):
        D = require(d, "in", f"candidates[{name}]")
        rate = hazen_williams_psi(flow, D, Q_(100, "ft"), C)
        V = (flow / (math.pi / 4 * D ** 2)).to("ft/s")
        ok = (max_rate is None or rate <= max_rate) and (v_max is None or V <= v_max)
        rows.append({"name": name, "ID": D.to("in"), "rate_per_100ft": rate, "V": V, "ok": ok,
                     "loss": (rate * mag(length, "ft") / 100)})
    sel = next((r for r in rows if r["ok"]), None)
    if sel is None:
        raise ValueError("no candidate meets the limits")
    return {"selected": sel["name"], "row": sel, "rows": rows}


@strict(T_hot="degF", T_cold="degF", T_mix="degF")
def mixing_fraction(T_hot, T_cold, T_mix) -> float:
    """Hot-water fraction of a mixed stream: (Tm - Tc)/(Th - Tc)."""
    th, tc, tm = mag(T_hot, "degF"), mag(T_cold, "degF"), mag(T_mix, "degF")
    return (tm - tc) / (th - tc)


# ------------------------------------------------------------------------------------------------
# fuel gas
# ------------------------------------------------------------------------------------------------

GAS = {"natural_gas": {"Cr": 0.6094, "Y": 0.9992}, "propane": {"Cr": 1.2462, "Y": 0.9910}}


def _gas_consts(fuel, Cr, Y):
    g = GAS.get(fuel, {}) if fuel else {}
    cr = float(Cr) if Cr is not None else g.get("Cr")
    y = float(Y) if Y is not None else g.get("Y")
    if cr is None or y is None:
        raise ValueError("unknown fuel: give Cr and Y")
    return cr, y


@strict(D="in", L="ft", dH="in_wc")
def gas_flow_low_pressure(D, L, dH, fuel: str = "natural_gas", Cr: float | None = None) -> "Q_":
    """IFGC 402.4 eq. 4-1 (< 1.5 psi) inverted for capacity:
    Q = [19.17 D (dH/(Cr L))^0.206]^(1/0.381)  [cfh]; D = actual inside diameter (in)."""
    cr, _ = _gas_consts(fuel, Cr, 1.0)
    x = 19.17 * mag(D, "in") * (mag(dH, "in_wc") / (cr * mag(L, "ft"))) ** 0.206
    return Q_(x ** (1 / 0.381), "ft**3/hr")


@strict(D="in", L="ft", P1="psi", P2="psi", P_atm="psi")
def gas_flow_high_pressure(D, L, P1, P2, fuel: str = "natural_gas", Cr: float | None = None,
                           Y: float | None = None, gauge: bool = True,
                           P_atm=Q_(14.7, "psi")) -> "Q_":
    """IFGC 402.4 eq. 4-2 (>= 1.5 psi) inverted for capacity:
    Q = [18.93 D ((P1^2 - P2^2) Y/(Cr L))^0.206]^(1/0.381) [cfh]; P1, P2 absolute -- with
    gauge=True (default) 14.7 psi is added (IFGC: P = P_gauge + 14.7)."""
    cr, y = _gas_consts(fuel, Cr, Y)
    pa = mag(P_atm, "psi") if gauge else 0.0
    p1, p2 = mag(P1, "psi") + pa, mag(P2, "psi") + pa
    if p2 >= p1:
        raise ValueError("P2 must be below P1")
    x = 18.93 * mag(D, "in") * ((p1 * p1 - p2 * p2) * y / (cr * mag(L, "ft"))) ** 0.206
    return Q_(x ** (1 / 0.381), "ft**3/hr")


@strict(flow="ft**3/hr", L="ft", dH="in_wc", P1="psi", P2="psi")
def gas_pipe_diameter(flow, L, dH=None, P1=None, P2=None, fuel: str = "natural_gas",
                      Cr: float | None = None, Y: float | None = None, gauge: bool = True,
                      candidates: dict | None = None) -> dict:
    """Minimum inside diameter for a gas flow by IFGC eq. 4-1 (give dH) or eq. 4-2 (give P1, P2),
    exactly as printed (D = Q^0.381 / [...]); optionally the smallest of `candidates` {name: ID} that carries it."""
    Qc = mag(flow, "ft**3/hr")
    if dH is not None:
        cap1 = mag(gas_flow_low_pressure(Q_(1, "in"), L, dH, fuel, Cr), "ft**3/hr")
    elif P1 is not None and P2 is not None:
        cap1 = mag(gas_flow_high_pressure(Q_(1, "in"), L, P1, P2, fuel, Cr, Y, gauge), "ft**3/hr")
    else:
        raise ValueError("give dH (low pressure) or P1 and P2 (high pressure)")
    d = (Qc / cap1) ** 0.381  # Q ~ D^(1/0.381)
    out = {"D_min": Q_(d, "in")}
    if candidates:
        ok = [(mag(require(v, "in", k), "in"), k) for k, v in candidates.items()]
        sel = next((k for di, k in sorted(ok) if di >= d - 1e-12), None)
        if sel is None:
            raise ValueError("no candidate is large enough")
        out["selected"] = sel
        out["capacity_selected"] = Q_(cap1 * dict((k, di) for di, k in ok)[sel] ** (1 / 0.381), "ft**3/hr")
    return out


@strict(input_rating="Btu/hr", heating_value="Btu/ft**3")
def gas_demand(input_rating, heating_value=Q_(1000, "Btu/ft**3")) -> "Q_":
    """Gas flow = appliance input / heating value (IFGC 402.2; HV from the supplier)."""
    return (input_rating / heating_value).to("ft**3/hr")


# ------------------------------------------------------------------------------------------------
# storm drainage
# ------------------------------------------------------------------------------------------------

@strict(area="ft**2", intensity="in/hr", wall_area="ft**2")
def roof_drain_flow(area, intensity, wall_area=Q_(0, "ft**2"), wall_fraction: float = 0.5) -> dict:
    """Storm flow Q = (A + 0.5 A_wall) i (IPC 1106.4; C = 1 for roofs). Returns gpm and cfs."""
    A = area + float(wall_fraction) * wall_area
    Qv = (A * intensity).to("gpm")
    return {"flow": Qv, "flow_cfs": Qv.to("cfs"), "contributing_area": A.to("ft**2")}


# ------------------------------------------------------------------------------------------------
# domestic hot water
# ------------------------------------------------------------------------------------------------

@strict(D_pipe_od="m", insulation_thickness="m", k_insulation="W/(m*K)", T_water="degC",
        T_ambient="degC", h_outer="W/(m**2*K)", length="m")
def pipe_heat_loss(D_pipe_od, insulation_thickness, k_insulation, T_water, T_ambient,
                   h_outer=Q_(10, "W/(m**2*K)"), length=Q_(1, "ft")) -> dict:
    """Insulated pipe heat loss (radial conduction + outer film; inner film and pipe wall
    neglected): q/L = (Tw - Ta) / [ln(r2/r1)/(2 pi k) + 1/(2 pi r2 h_o)]. Returns q per ft and
    over `length`."""
    r1 = mag(D_pipe_od, "m") / 2
    r2 = r1 + mag(insulation_thickness, "m")
    k = mag(k_insulation, "W/(m*K)")
    R = (math.log(r2 / r1) / (2 * math.pi * k) if r2 > r1 else 0.0) + 1 / (2 * math.pi * r2 * mag(h_outer, "W/(m**2*K)"))
    qL = (mag(T_water, "degC") - mag(T_ambient, "degC")) / R
    return {"q_per_length": Q_(qL, "W/m").to("Btu/(hr*ft)"),
            "q": Q_(qL * mag(length, "m"), "W").to("Btu/hr"), "R_per_length": Q_(R, "m*K/W")}


@strict(heat_loss="Btu/hr", dT_allowed="delta_degF", rho="lb/ft**3", cp="Btu/(lb*delta_degF)")
def recirculation_flow(heat_loss, dT_allowed, rho=Q_(61.7, "lb/ft**3"),
                       cp=Q_(1.0, "Btu/(lb*delta_degF)")) -> "Q_":
    """Recirculation flow to hold the return within dT of supply: Q = q/(rho cp dT)
    (~ q / (500 dT) in gpm, Btu/h at 60 F; defaults use 140 F water 61.7 lb/ft^3 -> ~ q/(495 dT))."""
    return (heat_loss / (rho * cp * dT_allowed)).to("gpm")


@strict(input_rating="Btu/hr", dT="delta_degF", rho="lb/ft**3", cp="Btu/(lb*delta_degF)")
def water_heater_recovery(input_rating, efficiency: float, dT, rho=Q_(62.4, "lb/ft**3"),
                          cp=Q_(1.0, "Btu/(lb*delta_degF)")) -> "Q_":
    """Recovery rate = input eta / (rho cp dT) (gph; 8.33 lb/gal * 1 Btu/lb F at the defaults)."""
    return (input_rating * float(efficiency) / (rho * cp * dT)).to("gal/hr")


# ------------------------------------------------------------------------------------------------
# expansion tanks
# ------------------------------------------------------------------------------------------------

ALPHA = {"steel": Q_(11.7e-6, "1/delta_degC"), "copper": Q_(17.1e-6, "1/delta_degC"),
         "none": Q_(0, "1/delta_degC")}


@strict(V_system="gal", T_fill="degF", T_max="degF", P_fill="psi", P_max="psi", P_atm="psi")
def expansion_tank(V_system, T_fill, T_max, P_fill, P_max, kind: str = "diaphragm",
                   piping: str = "steel", alpha=None, gauge: bool = True,
                   P_atm=Q_(14.7, "psi")) -> dict:
    """Expansion tank volume (ASHRAE HVAC S&E ch. 13 eq. 4 plain / eq. 5 diaphragm).

    P_fill = pressure at the tank at fill (initial) condition, P_max = maximum at the tank
    (e.g. relief setting less margin, corrected to the tank elevation). gauge=True adds P_atm.
    Water specific volumes from CoolProp at the fill and maximum temperatures (liquid at 1 atm
    -- compressibility is negligible here). alpha: piping linear expansion (default by `piping`).
    Returns the tank volume, the net expansion volume and the acceptance volume (diaphragm)."""
    pa = mag(P_atm, "psi")
    p1 = mag(P_fill, "psi") + (pa if gauge else 0.0)
    p2 = mag(P_max, "psi") + (pa if gauge else 0.0)
    if p2 <= p1:
        raise ValueError("P_max must exceed P_fill")
    t1, t2 = mag(T_fill, "K"), mag(T_max, "K")
    pr = 101325.0 if t2 < 373.0 else PropsSI("P", "T", t2, "Q", 0, "Water") * 1.01
    v1 = 1 / PropsSI("D", "T", t1, "P", max(pr, 101325.0), "Water")
    v2 = 1 / PropsSI("D", "T", t2, "P", max(pr, 101325.0), "Water")
    a = mag(require(alpha, "1/delta_degC", "alpha"), "1/delta_degF") if alpha is not None \
        else mag(ALPHA[piping], "1/delta_degF")
    dt = mag(T_max, "degF") - mag(T_fill, "degF")
    Vs = mag(V_system, "gal")
    net = (v2 / v1 - 1) - 3 * a * dt
    if kind == "diaphragm":
        den = 1 - p1 / p2
    elif kind in ("plain", "closed", "compression"):
        den = pa / p1 - pa / p2
    else:
        raise ValueError("kind: 'diaphragm' or 'plain'")
    Vt = Vs * net / den
    return {"V_tank": Q_(Vt, "gal"), "expansion_volume": Q_(Vs * net, "gal"),
            "acceptance_factor": den, "v2_over_v1": v2 / v1, "net_expansion_fraction": net}
