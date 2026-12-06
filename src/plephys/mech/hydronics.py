"""Pipe flow and hydronics: velocity, Reynolds, friction, pressure drop, pump power, water heat.

All functions take and return pint quantities (any compatible units); dimensional inputs given
as bare numbers raise UnitsError. Friction factor f, Re, K and efficiency are dimensionless.
Water properties come from CoolProp (IAPWS-95). Friction factor: Colebrook via `fluids`
(laminar 64/Re below 2040).
"""

from __future__ import annotations

import math

import fluids
from CoolProp.CoolProp import PropsSI

from ..units import Q_, mag, q, strict


@strict(T="degC", P="Pa")
def water_props(T, P=Q_(1, "atm")):
    """Liquid water at temperature T: density, dynamic viscosity, cp, conductivity."""
    Tk, Pa = mag(T, "K"), mag(P, "Pa")
    return {
        "rho": Q_(PropsSI("D", "T", Tk, "P", Pa, "Water"), "kg/m**3"),
        "mu": Q_(PropsSI("V", "T", Tk, "P", Pa, "Water"), "Pa*s"),
        "cp": Q_(PropsSI("C", "T", Tk, "P", Pa, "Water"), "J/(kg*K)"),
        "k": Q_(PropsSI("L", "T", Tk, "P", Pa, "Water"), "W/(m*K)"),
    }


@strict(D="m")
def area(D):
    return math.pi / 4 * q(D) ** 2


@strict(flow="m**3/s", D="m")
def velocity(flow, D):
    return (q(flow) / area(D)).to("m/s")


@strict(V="m/s", D="m")
def flow_for_velocity(V, D):
    """Volumetric flow that gives mean velocity V in a pipe of inside diameter D (e.g. flushing)."""
    return (q(V) * area(D)).to("m**3/s")


@strict(V="m/s", D="m", rho="kg/m**3", mu="Pa*s")
def reynolds(V, D, rho, mu):
    return (q(rho) * q(V) * q(D) / q(mu)).to("dimensionless")


@strict(roughness="m", D="m")
def friction_factor(Re, roughness, D):
    """Darcy friction factor (Colebrook; laminar 64/Re)."""
    re = float(q(Re).to("dimensionless").magnitude)
    eD = float((q(roughness) / q(D)).to("dimensionless").magnitude)
    return Q_(fluids.friction.friction_factor(Re=re, eD=eD), "dimensionless")


@strict(L="m", D="m", rho="kg/m**3", V="m/s")
def darcy_dp(f, L, D, rho, V):
    """Darcy-Weisbach pressure drop: f (L/D) rho V^2 / 2."""
    return (q(f) * q(L) / q(D) * q(rho) * q(V) ** 2 / 2).to("Pa")


@strict(flow="m**3/s", D="m", L="m", T="degC", roughness="m")
def pipe_dp(flow, D, L, T, roughness=Q_(0.045, "mm")):
    """Convenience: water pressure drop in a straight pipe. Returns dict with intermediates."""
    w = water_props(T)
    V = velocity(flow, D)
    Re = reynolds(V, D, w["rho"], w["mu"])
    f = friction_factor(Re, roughness, D)
    return {"V": V, "Re": Re, "f": f, "dp": darcy_dp(f, L, D, w["rho"], V), **w}


@strict(flow="m**3/s", D="m", L="m", rho="kg/m**3")
def hazen_williams_dp(flow, D, L, C, rho=Q_(998, "kg/m**3")):
    """Hazen-Williams (water, turbulent, ~4-25 degC). SI form: hf = 10.67 L Q^1.852 / (C^1.852 D^4.8704)."""
    Qs, Dm, Lm = mag(flow, "m**3/s"), mag(D, "m"), mag(L, "m")
    hf = 10.67 * Lm * Qs**1.852 / (float(C) ** 1.852 * Dm**4.8704)
    return (q(rho) * Q_(9.80665, "m/s**2") * Q_(hf, "m")).to("Pa")


@strict(rho="kg/m**3", V="m/s")
def minor_dp(K, rho, V):
    """Fitting loss: K rho V^2 / 2."""
    return (q(K) * q(rho) * q(V) ** 2 / 2).to("Pa")


@strict(flow="m**3/s", dp="Pa")
def pump_power(flow, dp, efficiency):
    """Shaft power = Q * dp / eta."""
    return (q(flow) * q(dp) / q(efficiency)).to("kW")


@strict(flow="m**3/s", dT="delta_degC", rho="kg/m**3", cp="J/(kg*K)")
def sensible_heat(flow, dT, rho, cp):
    """Heat carried by a liquid stream: rho Q cp dT."""
    return (q(rho) * q(flow) * q(cp) * q(dT)).to("kW")
