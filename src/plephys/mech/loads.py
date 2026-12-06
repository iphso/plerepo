"""Building loads and ventilation: ASHRAE 62.1 Ventilation Rate Procedure, air-side load
equations, envelope U-factors, infiltration, CLTD and RTS cooling-load helpers, degree-day and
bin energy.

Code tables (62.1 Table 6.2.2.1 Rp/Ra, Table 6.2.2.2 Ez, the 2016 Ev table, CLTD/CLF/SHGF tables,
RTS/CTS factors, film resistances, Cs/Cw coefficients, degree-days, bins) are INPUTS: take them
from the task documents. Only the equations are coded here.

References
- ANSI/ASHRAE Standard 62.1-2019/2022 sec. 6.2: eq. 6.2.2.1 Vbz = Rp Pz + Ra Az; 6.2.2.3
  Voz = Vbz/Ez; 6.2.3 single zone Vot = Voz; 6.2.4 100 % OA Vot = sum Voz; 6.2.5 multiple
  zone recirculating: Vou = D sum(Rp Pz) + sum(Ra Az), D = Ps / sum Pz; simplified Ev
  (6.2.5.3.1): Ev = 0.88 D + 0.22 (D < 0.60), 0.75 (D >= 0.60); Normative Appendix A
  (A1.1-A1.2): Xs = Vou/Vps, Zpz = Voz/Vpz, Evz = 1 + Xs - Zpz (no secondary recirculation),
  general Evz = (Fa + Xs Fb - Zpz Ep Fc)/Fa, Fa = Ep + (1-Ep)Er, Fb = Ep,
  Fc = 1 - (1-Ez)(1-Er)(1-Ep); Ev = min(Evz); Vot = Vou/Ev. (62.1-2016 used the same algebra
  with Table 6.2.5.2 for Ev -- pass `ev_table`.)
- ASHRAE Fundamentals ch. 18 (load calc) eq. 9-11 / ch. 1: qs = rho Q cp dt, ql = rho Q h_fg dW,
  qt = rho Q dh; IP standard air: 1.08 cfm dt (cp 0.24), 4840 cfm dW, 4.5 cfm dh (ASHRAE ch. 18
  uses cp = 0.244 -> 1.10).
- ASHRAE Fundamentals ch. 27 (heat, air and moisture -- assemblies): series resistances,
  parallel-path and isothermal-planes methods; ASHRAE 90.1 Appendix A area-weighted U.
- ASHRAE Fundamentals ch. 16 eq. (LBL / basic model, IP): Q[cfm] = A_L[in^2] sqrt(Cs |dt| + Cw U^2),
  Cs in cfm^2/(in^4 F), Cw in cfm^2/(in^4 mph^2) -- coefficients from ch. 16 Tables (inputs).
- ASHRAE Fundamentals 1997 ch. 28 (CLTD/SCL/CLF): CLTDc = (CLTD + LM) K + (78 - tR) + (tm - 85),
  tm = to,design - DR/2 (F); glass q = A SC SHGF CLF.
- ASHRAE Fundamentals ch. 18 sec. "Radiant Time Series": sol-air te = to + alpha Et/ho - eps dR/ho;
  conduction q_theta = sum c_j U A (te,theta-j - trc) (CTS); radiant part converted with
  Q_theta = sum r_j q_r,theta-j (RTS); cooling load = convective + converted radiant.
- Degree-day method (ASHRAE Fundamentals 1985 ch. 28; McQuiston 6e ch. 9):
  E = 24 UA DD C_D / eta; bin method: E = sum hours_i UA (t_bal - t_i)+ / eff_i.
"""

from __future__ import annotations

import math

from ..units import Q_, mag, require, strict

# ------------------------------------------------------------------------------------------------
# ASHRAE 62.1 ventilation rate procedure
# ------------------------------------------------------------------------------------------------


@strict(Rp="cfm", Ra="cfm/ft**2", Az="ft**2")
def zone_outdoor_air(Rp, Pz: float, Ra, Az, Ez: float = 1.0) -> dict:
    """62.1 eq. 6.2.2.1 / 6.2.2.3: Vbz = Rp Pz + Ra Az (breathing zone), Voz = Vbz / Ez.
    Rp per person (e.g. '5 cfm' or '2.5 L/s'), Ra per floor area ('0.06 cfm/ft**2'), Pz people,
    Az zone floor area, Ez zone air-distribution effectiveness (Table 6.2.2.2 -- input)."""
    people = mag(Rp, "cfm") * float(Pz)
    area = mag(Ra, "cfm/ft**2") * mag(Az, "ft**2")
    vbz = people + area
    return {"Vbz": Q_(vbz, "cfm"), "Voz": Q_(vbz / float(Ez), "cfm"),
            "people_component": Q_(people, "cfm"), "area_component": Q_(area, "cfm")}


def multizone_outdoor_air(zones: list, Vps=None, Ps: float | None = None, method: str = "appendix_a",
                          ev_table: list | None = None, Er: float = 0.0) -> dict:
    """62.1 sec. 6.2.5 multiple-zone recirculating system outdoor-air intake Vot.

    zones: list of dicts {'Rp', 'Pz', 'Ra', 'Az', 'Ez' (default 1), 'Vpz' (zone primary/discharge
      airflow, needed for appendix_a and table), 'Ep' (primary-air fraction, default 1),
      optional 'name'}.
    Vps: system primary airflow (default = sum Vpz). Ps: system population (default sum Pz,
      i.e. D = 1 -- pass the actual diversity population).
    method: 'appendix_a' (62.1-2019+ Normative Appendix A, Evz = (Fa + Xs Fb - Zpz Ep Fc)/Fa),
      'simplified' (sec. 6.2.5.3.1, Ev = 0.88 D + 0.22 or 0.75), or 'table' (62.1-2016 Table
      6.2.5.2 style: ev_table = [(Zpz_max_limit, Ev), ...] ascending; above the last row -> error).
    Er: secondary-recirculation fraction (0 for single-duct VAV).
    Returns per-zone Vbz/Voz/Zpz/Evz, D, Vou, Xs, Ev, Vot and the critical zone.
    """
    out_z = []
    sumP = sum_RpPz = sum_RaAz = 0.0
    sum_vpz = 0.0
    for i, z in enumerate(zones):
        r = zone_outdoor_air(z["Rp"], z["Pz"], z["Ra"], z["Az"], z.get("Ez", 1.0))
        d = {"name": z.get("name", f"zone{i+1}"), **r}
        sumP += float(z["Pz"])
        sum_RpPz += mag(r["people_component"], "cfm")
        sum_RaAz += mag(r["area_component"], "cfm")
        if z.get("Vpz") is not None:
            vpz = mag(require(z["Vpz"], "cfm", f"zones[{i}].Vpz"), "cfm")
            d["Vpz"] = Q_(vpz, "cfm")
            d["Zpz"] = mag(r["Voz"], "cfm") / vpz
            sum_vpz += vpz
        out_z.append(d)
    Ps_ = sumP if Ps is None else float(Ps)
    D = Ps_ / sumP if sumP > 0 else 1.0
    vou = D * sum_RpPz + sum_RaAz
    res = {"zones": out_z, "D": D, "Vou": Q_(vou, "cfm")}
    if method == "simplified":
        ev = 0.88 * D + 0.22 if D < 0.60 else 0.75
        res.update({"Ev": ev, "Vot": Q_(vou / ev, "cfm"), "method": "62.1 6.2.5.3.1 simplified"})
        return res
    if any("Zpz" not in z for z in out_z):
        raise ValueError("every zone needs Vpz for the appendix_a / table methods")
    vps = sum_vpz if Vps is None else mag(require(Vps, "cfm", "Vps"), "cfm")
    xs = vou / vps
    res["Xs"] = xs
    res["Vps"] = Q_(vps, "cfm")
    if method == "appendix_a":
        er = float(Er)
        for z, zin in zip(out_z, zones):
            ep, ez = float(zin.get("Ep", 1.0)), float(zin.get("Ez", 1.0))
            Fa = ep + (1 - ep) * er
            Fb = ep
            Fc = 1 - (1 - ez) * (1 - er) * (1 - ep)
            z["Evz"] = (Fa + xs * Fb - z["Zpz"] * ep * Fc) / Fa
        crit = min(out_z, key=lambda z: z["Evz"])
        ev = crit["Evz"]
        res["method"] = "62.1 Appendix A"
    elif method == "table":
        if not ev_table:
            raise ValueError("method 'table' needs ev_table [(Zpz_limit, Ev), ...] from the code edition used")
        crit = max(out_z, key=lambda z: z["Zpz"])
        zmax = crit["Zpz"]
        ev = next((float(e) for lim, e in sorted(ev_table) if zmax <= float(lim) + 1e-12), None)
        if ev is None:
            raise ValueError(f"max Zpz = {zmax:.3f} beyond the Ev table: use Appendix A")
        res["method"] = "Ev table (input)"
    else:
        raise ValueError("method: 'appendix_a', 'simplified' or 'table'")
    if ev <= 0:
        raise ValueError(f"Ev = {ev:.3f} <= 0: primary airflow to the critical zone is too low")
    res.update({"Ev": ev, "Vot": Q_(vou / ev, "cfm"), "critical_zone": crit["name"],
                "Zpz_max": max(z["Zpz"] for z in out_z)})
    return res


def system_outdoor_air_100pct(zones: list) -> dict:
    """62.1 sec. 6.2.4: 100 % outdoor-air system Vot = sum Voz."""
    rs = [zone_outdoor_air(z["Rp"], z["Pz"], z["Ra"], z["Az"], z.get("Ez", 1.0)) for z in zones]
    return {"zones": rs, "Vot": Q_(sum(mag(r["Voz"], "cfm") for r in rs), "cfm")}


# ------------------------------------------------------------------------------------------------
# air-side load equations
# ------------------------------------------------------------------------------------------------

RHO_STD_IP = Q_(0.075, "lb/ft**3")
CP_AIR_IP = Q_(0.24, "Btu/(lb*delta_degF)")
HFG_IP = Q_(1076, "Btu/lb")


@strict(flow="cfm", dT="delta_degF", rho="lb/ft**3", cp="Btu/(lb*delta_degF)")
def sensible_load(flow, dT, rho=RHO_STD_IP, cp=CP_AIR_IP) -> "Q_":
    """qs = rho Q cp dt. Defaults (0.075 lb/ft^3, 0.24 Btu/lb F) give the classic 1.08 cfm dt;
    pass cp '0.244 Btu/(lb*delta_degF)' for ASHRAE ch. 18's 1.10."""
    return (rho * flow * cp * dT).to("Btu/hr")


@strict(flow="cfm", rho="lb/ft**3", h_fg="Btu/lb")
def latent_load(flow, dW: float, rho=RHO_STD_IP, h_fg=HFG_IP) -> "Q_":
    """ql = rho Q h_fg dW (dW in lb_w/lb_da): 4840 cfm dW at standard air (= 0.68 cfm dgr)."""
    return (rho * flow * h_fg * float(dW)).to("Btu/hr")


@strict(flow="cfm", dh="Btu/lb", rho="lb/ft**3")
def total_load(flow, dh, rho=RHO_STD_IP) -> "Q_":
    """qt = rho Q dh: 4.5 cfm dh at standard air."""
    return (rho * flow * dh).to("Btu/hr")


@strict(q_sensible="Btu/hr", dT="delta_degF", rho="lb/ft**3", cp="Btu/(lb*delta_degF)")
def airflow_for_sensible(q_sensible, dT, rho=RHO_STD_IP, cp=CP_AIR_IP) -> "Q_":
    """Supply airflow Q = qs / (rho cp dt)  (1.08 form by default)."""
    return (q_sensible / (rho * cp * dT)).to("cfm")


# ------------------------------------------------------------------------------------------------
# envelope
# ------------------------------------------------------------------------------------------------

@strict(thickness="m", k="W/(m*K)")
def layer_r(thickness, k) -> "Q_":
    """R = L/k of a homogeneous layer, returned in h ft^2 F/Btu."""
    return (thickness / k).to("hr*ft**2*delta_degF/Btu")


def _R(x, name):
    return mag(require(x, "m**2*K/W", name), "m**2*K/W")


def u_series(resistances: list) -> dict:
    """U = 1 / sum R for layers in series (films included as R values). Resistances with units,
    e.g. ['0.68 hr*ft**2*delta_degF/Btu', '13 hr*ft**2*delta_degF/Btu', ...]."""
    R = sum(_R(r, f"resistances[{i}]") for i, r in enumerate(resistances))
    return {"R_total": Q_(R, "m**2*K/W").to("hr*ft**2*delta_degF/Btu"),
            "U": Q_(1 / R, "W/(m**2*K)").to("Btu/(hr*ft**2*delta_degF)")}


def u_parallel_path(paths: list) -> dict:
    """Parallel-path method (ASHRAE Fund. ch. 27): U = sum f_i U_i with U_i = 1/sum R of path i.
    paths: [(area_fraction, [R, ...]), ...]; fractions must sum to 1."""
    fsum = sum(float(f) for f, _ in paths)
    if abs(fsum - 1) > 1e-6:
        raise ValueError(f"area fractions sum to {fsum}, not 1")
    U = 0.0
    us = []
    for j, (f, rs) in enumerate(paths):
        ui = 1 / sum(_R(r, f"paths[{j}][{i}]") for i, r in enumerate(rs))
        us.append(Q_(ui, "W/(m**2*K)").to("Btu/(hr*ft**2*delta_degF)"))
        U += float(f) * ui
    return {"U": Q_(U, "W/(m**2*K)").to("Btu/(hr*ft**2*delta_degF)"), "U_paths": us,
            "R_effective": Q_(1 / U, "m**2*K/W").to("hr*ft**2*delta_degF/Btu")}


def u_isothermal_planes(layers: list) -> dict:
    """Isothermal-planes method (ASHRAE Fund. ch. 27): each layer is either an R or a list of
    (area_fraction, R) parallel elements, combined as R_layer = 1 / sum(f/R); layers add in series."""
    R = 0.0
    for j, layer in enumerate(layers):
        if isinstance(layer, (list, tuple)) and layer and isinstance(layer[0], (list, tuple)):
            c = sum(float(f) / _R(r, f"layers[{j}]") for f, r in layer)
            R += 1 / c
        else:
            R += _R(layer, f"layers[{j}]")
    return {"R_total": Q_(R, "m**2*K/W").to("hr*ft**2*delta_degF/Btu"),
            "U": Q_(1 / R, "W/(m**2*K)").to("Btu/(hr*ft**2*delta_degF)")}


def area_weighted_u(items: list) -> dict:
    """Area-weighted average U = sum(U A) / sum(A) (ASHRAE 90.1 Appendix A / envelope trade-off).
    items: [(U, A), ...] with units. Returns U_avg, UA and total area."""
    UA = sum(mag(require(u, "W/(m**2*K)", "U"), "W/(m**2*K)") * mag(require(a, "m**2", "A"), "m**2")
             for u, a in items)
    A = sum(mag(require(a, "m**2", "A"), "m**2") for _, a in items)
    return {"U_avg": Q_(UA / A, "W/(m**2*K)").to("Btu/(hr*ft**2*delta_degF)"),
            "UA": Q_(UA, "W/K").to("Btu/(hr*delta_degF)"), "area": Q_(A, "m**2").to("ft**2")}


@strict(U="W/(m**2*K)", A="m**2", dT="delta_degC")
def conduction_load(U, A, dT) -> "Q_":
    """q = U A dt."""
    return (U * A * dT).to("Btu/hr")


# ------------------------------------------------------------------------------------------------
# infiltration
# ------------------------------------------------------------------------------------------------

@strict(volume="ft**3")
def infiltration_ach(ACH: float, volume) -> "Q_":
    """Air-change method: Q = ACH V / 60 (cfm)."""
    return (float(ACH) * volume / Q_(1, "hr")).to("cfm")


@strict(A_L="in**2", dT="delta_degF", wind="mph")
def infiltration_lbl(A_L, dT, wind, Cs: float, Cw: float) -> "Q_":
    """ASHRAE Fundamentals ch. 16 basic (LBL) model, IP: Q = A_L sqrt(Cs |dt| + Cw U^2) [cfm],
    A_L effective leakage area (in^2), Cs [cfm^2/(in^4 F)] and Cw [cfm^2/(in^4 mph^2)] from the
    ch. 16 tables (inputs). (SI form with A_L cm^2 gives L/s with Cs, Cw in SI -- equivalent.)"""
    return Q_(mag(A_L, "in**2") * math.sqrt(float(Cs) * abs(mag(dT, "delta_degF"))
                                            + float(Cw) * mag(wind, "mph") ** 2), "cfm")


# ------------------------------------------------------------------------------------------------
# CLTD / CLF (ASHRAE 1997 ch. 28) and RTS (ASHRAE ch. 18)
# ------------------------------------------------------------------------------------------------

@strict(CLTD="delta_degF", T_room="degF", T_outdoor_design="degF", daily_range="delta_degF",
        LM="delta_degF")
def cltd_corrected(CLTD, T_room, T_outdoor_design, daily_range, LM=Q_(0, "delta_degF"),
                   K: float = 1.0) -> "Q_":
    """CLTDc = (CLTD + LM) K + (78 - tR) + (tm - 85),  tm = to - DR/2  (ASHRAE 1997 Fund. ch. 28
    eq. for walls/roofs; LM latitude-month correction and K colour factor from the tables)."""
    tm = mag(T_outdoor_design, "degF") - mag(daily_range, "delta_degF") / 2
    v = (mag(CLTD, "delta_degF") + mag(LM, "delta_degF")) * float(K) + (78 - mag(T_room, "degF")) + (tm - 85)
    return Q_(v, "delta_degF")


@strict(A="ft**2", SHGF="Btu/(hr*ft**2)")
def glass_solar_load(A, SC: float, SHGF, CLF: float) -> "Q_":
    """q = A SC SHGF CLF (ASHRAE 1997 Fund. ch. 28)."""
    return (A * float(SC) * SHGF * float(CLF)).to("Btu/hr")


@strict(T_outdoor="degC", E_t="W/m**2", h_o="W/(m**2*K)", dR="W/m**2", eps_dR_over="delta_degC")
def sol_air_temperature(T_outdoor, E_t, alpha: float, h_o=Q_(17, "W/(m**2*K)"), eps_dR_over=None,
                        dR=Q_(0, "W/m**2"), eps: float = 1.0) -> "Q_":
    """te = to + alpha Et/ho - eps dR/ho (ASHRAE Fund. ch. 18 eq. 30). For horizontal surfaces
    ASHRAE uses eps dR/ho = 3.9 K (7 F); vertical 0. Pass dR accordingly (or eps_dR_over as a
    temperature difference to subtract directly)."""
    to = mag(T_outdoor, "degC")
    ho = mag(h_o, "W/(m**2*K)")
    corr = (mag(eps_dR_over, "delta_degC") if eps_dR_over is not None
            else float(eps) * mag(dR, "W/m**2") / ho)
    return Q_(to + float(alpha) * mag(E_t, "W/m**2") / ho - corr, "degC")


def _check24(seq, name):
    if len(seq) != 24:
        raise ValueError(f"{name}: need 24 hourly values")


def rts_convert(gains: list, factors: list) -> list:
    """Radiant time series / conduction time series convolution (ASHRAE ch. 18 eq. 34/36):
    out_theta = sum_{j=0..23} f_j in_{theta-j} (24-h periodic). gains: 24 values with units
    (power); factors: 24 fractions summing to ~1 (RTS r_j or CTS c_j -- table inputs)."""
    _check24(gains, "gains")
    _check24(factors, "factors")
    s = sum(float(f) for f in factors)
    if abs(s - 1) > 0.02:
        raise ValueError(f"factors sum to {s:.3f}, expected 1")
    g = [mag(require(x, "W", f"gains[{i}]"), "W") for i, x in enumerate(gains)]
    return [Q_(sum(float(factors[j]) * g[(t - j) % 24] for j in range(24)), "W").to("Btu/hr")
            for t in range(24)]


@strict(U="W/(m**2*K)", A="m**2", T_room="degC")
def cts_conduction(U, A, T_sol_air: list, T_room, cts: list) -> list:
    """Conduction heat gain by CTS (ASHRAE ch. 18 eq. 34): q_theta = sum c_j U A (te,theta-j - trc).
    T_sol_air: 24 hourly sol-air temperatures; cts: 24 CTS factors (input)."""
    _check24(T_sol_air, "T_sol_air")
    ua, tr = mag(U, "W/(m**2*K)") * mag(A, "m**2"), mag(T_room, "degC")
    qi = [Q_(ua * (mag(require(t, "degC", f"T_sol_air[{i}]"), "degC") - tr), "W")
          for i, t in enumerate(T_sol_air)]
    return rts_convert(qi, cts)


def rts_cooling_load(gains: list, radiant_fraction: float, rts: list) -> dict:
    """Hourly cooling load = convective part (1 - Fr) q + RTS-converted radiant part Fr q
    (ASHRAE ch. 18 RTS procedure; radiant fractions Table 14 -- input)."""
    fr = float(radiant_fraction)
    g = [mag(require(x, "W", f"gains[{i}]"), "W") for i, x in enumerate(gains)]
    rad = rts_convert([Q_(fr * x, "W") for x in g], rts)
    conv = [Q_((1 - fr) * x, "W").to("Btu/hr") for x in g]
    total = [c + r for c, r in zip(conv, rad)]
    peak = max(range(24), key=lambda i: total[i].magnitude)
    return {"cooling_load": total, "convective": conv, "radiant": rad, "peak_hour": peak,
            "peak": total[peak]}


# ------------------------------------------------------------------------------------------------
# energy: degree-day and bin
# ------------------------------------------------------------------------------------------------

@strict(T_indoor="degF", internal_gain="Btu/hr", UA="Btu/(hr*delta_degF)")
def balance_point(T_indoor, internal_gain, UA) -> "Q_":
    """Balance-point temperature t_bal = t_i - q_gain / UA."""
    return Q_(mag(T_indoor, "degF") - mag(internal_gain, "Btu/hr") / mag(UA, "Btu/(hr*delta_degF)"), "degF")


@strict(UA="Btu/(hr*delta_degF)", degree_days="delta_degF*day", heating_value="Btu/ft**3")
def degree_day_energy(UA, degree_days, efficiency: float = 1.0, C_D: float = 1.0,
                      heating_value=None) -> dict:
    """Degree-day method: E = 24 UA DD C_D / eta (C_D empirical correction, 1 if not given).
    degree_days with units, e.g. '4500 delta_degF*day'. Optional fuel quantity = E / HV
    (HV per volume, e.g. '1000 Btu/ft**3' natural gas)."""
    E = (UA * degree_days * float(C_D) / float(efficiency)).to("Btu")
    out = {"energy": E, "load": (UA * degree_days * float(C_D)).to("Btu")}
    if heating_value is not None:
        out["fuel_volume"] = (E / heating_value).to("ft**3")
    return out


@strict(UA="Btu/(hr*delta_degF)", T_balance="degF")
def bin_energy(bins: list, UA, T_balance, efficiency=1.0, mode: str = "heating") -> dict:
    """Bin method: for each (bin mid temperature, hours) the load is UA (t_bal - t) for heating
    (UA (t - t_bal) for cooling), zero when negative; energy input = load * hours / eff, with eff
    a constant or a list per bin (e.g. heat-pump COP by bin). Returns per-bin and total energy."""
    ua, tb = mag(UA, "Btu/(hr*delta_degF)"), mag(T_balance, "degF")
    effs = efficiency if isinstance(efficiency, (list, tuple)) else [efficiency] * len(bins)
    if len(effs) != len(bins):
        raise ValueError("efficiency list must match bins")
    rows, tot_load, tot_in = [], 0.0, 0.0
    for i, ((t, h), e) in enumerate(zip(bins, effs)):
        tt = mag(require(t, "degF", f"bins[{i}].T"), "degF")
        hh = mag(require(h, "hr", f"bins[{i}].hours"), "hr")
        dt = (tb - tt) if mode == "heating" else (tt - tb)
        load = max(dt, 0.0) * ua
        en = load * hh
        tot_load += en
        tot_in += en / float(e)
        rows.append({"T": Q_(tt, "degF"), "hours": Q_(hh, "hr"), "load": Q_(load, "Btu/hr"),
                     "energy": Q_(en, "Btu").to("Btu"), "input": Q_(en / float(e), "Btu").to("kWh")})
    return {"bins": rows, "energy": Q_(tot_load, "Btu").to("Btu"), "input": Q_(tot_in, "Btu").to("kWh")}
