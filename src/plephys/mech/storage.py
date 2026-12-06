"""Thermal energy storage and variable-speed energy.

- Stratified chilled-water storage volume (ASHRAE Applications ch. 51 "Thermal Storage";
  ASHRAE Design Guide for Cool Thermal Storage, Dorgan & Elleson 1993):
    V = E / (rho cp dT FOM), FOM (figure of merit, ~0.85-0.95 well-stratified) and a
    dead-volume allowance are inputs. Water properties from CoolProp at the mean temperature.
- Diffuser inlet numbers (ASHRAE Applications ch. 51): inlet Froude Fr = q / sqrt(g h^3 dRho/rho)
  (q flow per unit diffuser length, h inlet opening height) -- design Fr <= ~1-2; inlet Reynolds
  Re = q / nu -- design ~200-850 (input limits).
- Tank stratification: 1-D finite-volume plug-flow model with effective vertical diffusivity
  (upwind advection + conduction), compared against the fully mixed tank
  T_out(t) = T_in + (T0 - T_in) exp(-Q t / V). Thermocline thickness reported as the 10-90 %
  temperature band. A screening model, not CFD.
- Variable-speed pump/fan energy: system curve H = Hs + (Hd - Hs)(Q/Qd)^2 => hydraulic power
  fraction (Q/Qd)[s + (1 - s)(Q/Qd)^2] (s = static fraction of design head; s = 0 gives the
  cube law). Optional part-load curve coefficients (e.g. ASHRAE 90.1 Appendix G G3.1.3.15
  VAV fan curve -- an INPUT), and an hourly bin profile for annual kWh.
"""

from __future__ import annotations

import math

import numpy as np
from CoolProp.CoolProp import PropsSI

from ..units import Q_, mag, require, strict

G = 9.80665


def _water(T_k):
    return (PropsSI("D", "T", T_k, "P", 101325.0, "Water"), PropsSI("C", "T", T_k, "P", 101325.0, "Water"),
            PropsSI("V", "T", T_k, "P", 101325.0, "Water"))


@strict(capacity="J", T_supply="degC", T_return="degC")
def chw_storage_volume(capacity, T_supply, T_return, figure_of_merit: float = 0.9,
                       dead_volume_fraction: float = 0.0, aspect_ratio: float | None = None) -> dict:
    """Stratified chilled-water storage tank volume for a usable capacity (e.g. '10000 ton_r*hr'):
    V_active = E / (rho cp dT FOM), V_total = V_active / (1 - dead fraction). With aspect_ratio
    (H/D) also returns a cylinder's D and H."""
    t1, t2 = mag(T_supply, "K"), mag(T_return, "K")
    dT = abs(t2 - t1)
    rho, cp, _ = _water((t1 + t2) / 2)
    Va = mag(capacity, "J") / (rho * cp * dT * float(figure_of_merit))
    Vt = Va / (1 - float(dead_volume_fraction))
    out = {"V_active": Q_(Va, "m**3").to("gal"), "V_total": Q_(Vt, "m**3").to("gal"),
           "rho": Q_(rho, "kg/m**3"), "cp": Q_(cp, "J/(kg*K)"),
           "ton_hr_per_1000gal": (Q_(rho * cp * dT * float(figure_of_merit), "J/m**3")
                                  * Q_(1000, "gal")).to("ton_r*hr")}
    if aspect_ratio is not None:
        ar = float(aspect_ratio)
        D = (4 * Vt / (math.pi * ar)) ** (1 / 3)
        out.update({"D": Q_(D, "m").to("ft"), "H": Q_(ar * D, "m").to("ft")})
    return out


@strict(flow="m**3/s", diffuser_length="m", inlet_height="m", T_inlet="degC", T_tank="degC")
def diffuser_inlet_numbers(flow, diffuser_length, inlet_height, T_inlet, T_tank) -> dict:
    """Inlet Froude and Reynolds numbers of a linear diffuser (ASHRAE Applications ch. 51):
    q = Q / L_diffuser; Fr = q / sqrt(g h^3 (rho_in - rho_tank)/rho_in); Re = q / nu."""
    q = mag(flow, "m**3/s") / mag(diffuser_length, "m")
    h = mag(inlet_height, "m")
    ri, _, mui = _water(mag(T_inlet, "K"))
    rt, _, _ = _water(mag(T_tank, "K"))
    dr = abs(ri - rt) / ri
    Fr = q / math.sqrt(G * h ** 3 * dr) if dr > 0 else float("inf")
    return {"q_per_length": Q_(q, "m**2/s").to("gpm/ft"), "Fr": Fr, "Re": q / (mui / ri),
            "density_difference": Q_(abs(ri - rt), "kg/m**3")}


@strict(height="m", volume="m**3", flow="m**3/s", T_initial="degC", T_inlet="degC", duration="s",
        diffusivity="m**2/s")
def stratified_discharge(height, volume, flow, T_initial, T_inlet, duration, n_nodes: int = 100,
                         diffusivity=Q_(1.5e-7, "m**2/s"), n_out: int = 25) -> dict:
    """1-D plug-flow stratified tank: inlet at one end at T_inlet, uniform initial T_initial,
    upwind advection + effective vertical diffusion (default molecular water 1.5e-7 m^2/s;
    mixing at real diffusers is larger -- pass a calibrated value). Explicit FV, stable time step
    chosen automatically. Returns outlet temperature history, the fully mixed comparison, the
    thermocline (10-90 %) thickness at the end, and the extracted energy fractions."""
    H, V, Qv = mag(height, "m"), mag(volume, "m**3"), mag(flow, "m**3/s")
    A = V / H
    u = Qv / A
    n = int(n_nodes)
    dz = H / n
    a = mag(diffusivity, "m**2/s")
    dt = 0.4 * min(dz / u if u > 0 else 1e9, dz * dz / (2 * a) if a > 0 else 1e9)
    T0, Ti = mag(T_initial, "degC"), mag(T_inlet, "degC")
    tend = mag(duration, "s")
    T = np.full(n, T0)
    steps = int(math.ceil(tend / dt))
    dt = tend / steps
    rec_every = max(1, steps // int(n_out))
    times, outs = [], []
    for k in range(steps):
        Tup = np.concatenate(([Ti], T[:-1]))
        adv = -u * (T - Tup) / dz
        lap = np.zeros(n)
        if a > 0:
            Tpad = np.concatenate(([T[0]], T, [T[-1]]))  # adiabatic ends for diffusion
            lap = a * (Tpad[2:] - 2 * T + Tpad[:-2]) / (dz * dz)
        T = T + dt * (adv + lap)
        if (k + 1) % rec_every == 0 or k == steps - 1:
            times.append((k + 1) * dt)
            outs.append(T[-1])
    span = Ti - T0
    frac = (T - T0) / span if span else np.zeros(n)
    z = (np.arange(n) + 0.5) * dz
    try:
        z10 = float(np.interp(0.1, frac[::-1], z[::-1]))
        z90 = float(np.interp(0.9, frac[::-1], z[::-1]))
        thick = abs(z10 - z90)
    except Exception:  # noqa: BLE001
        thick = float("nan")
    mixed = [T0 + (Ti - T0) * (1 - math.exp(-Qv * t / V)) for t in times]
    return {"time": Q_(np.array(times), "s").to("hr"), "T_out": Q_(np.array(outs), "degC"),
            "T_out_mixed": Q_(np.array(mixed), "degC"), "profile": Q_(T, "degC"),
            "thermocline_thickness": Q_(thick, "m").to("ft"),
            "turnover_fraction": Qv * tend / V}


# ------------------------------------------------------------------------------------------------
# variable-speed energy
# ------------------------------------------------------------------------------------------------

def vfd_power_fraction(flow_fraction: float, static_fraction: float = 0.0,
                       curve: list | None = None, min_speed: float = 0.0) -> dict:
    """Part-load power fraction of a variable-speed pump/fan.

    Default (constant efficiency on the system curve): P/Pd = x [s + (1 - s) x^2], x = Q/Qd,
    s = static head / design head. With `curve` = [c0, c1, c2, c3] uses P/Pd = c0 + c1 x + c2 x^2
    + c3 x^3 (e.g. 90.1 App. G fan curve -- coefficients are inputs). Speed fraction on the
    affinity law with static head: N/Nd ~ sqrt(s + (1 - s) x^2) for a pump whose design point
    is the best-efficiency-like point (approximation); min_speed floors x for the default form.
    """
    x = max(float(flow_fraction), float(min_speed))
    s = float(static_fraction)
    if curve is not None:
        c = [float(v) for v in curve]
        p = sum(ci * x ** i for i, ci in enumerate(c))
    else:
        p = x * (s + (1 - s) * x * x)
    return {"power_fraction": p, "head_fraction": s + (1 - s) * x * x,
            "speed_fraction_approx": math.sqrt(s + (1 - s) * x * x) if s > 0 else x}


@strict(design_power="W")
def vfd_annual_energy(design_power, profile: list, static_fraction: float = 0.0,
                      curve: list | None = None, vfd_efficiency: float = 1.0,
                      constant_speed_fraction: float | None = None) -> dict:
    """Annual energy over a load profile [(flow_fraction, hours), ...] for a variable-speed
    drive vs constant speed. constant_speed_fraction: power fraction for a constant-speed
    machine (default 1.0, i.e. full design power all hours). Hours with units ('1200 hr')."""
    Pd = mag(design_power, "kW")
    e_vfd = e_cs = 0.0
    rows = []
    for i, (x, h) in enumerate(profile):
        hh = mag(require(h, "hr", f"profile[{i}].hours"), "hr")
        pf = vfd_power_fraction(x, static_fraction, curve)["power_fraction"] / float(vfd_efficiency)
        e = Pd * pf * hh
        e_vfd += e
        e_cs += Pd * (1.0 if constant_speed_fraction is None else float(constant_speed_fraction)) * hh
        rows.append({"flow_fraction": float(x), "hours": Q_(hh, "hr"), "power": Q_(Pd * pf, "kW"),
                     "energy": Q_(e, "kWh")})
    return {"rows": rows, "energy_vfd": Q_(e_vfd, "kWh"), "energy_constant": Q_(e_cs, "kWh"),
            "savings": Q_(e_cs - e_vfd, "kWh")}
