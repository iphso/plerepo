"""Power-circuit arithmetic: 3-phase power, voltage drop (R cos + X sin), conductor resistance,
transformer full-load and infinite-bus fault current.

Voltage-drop method: effective impedance Ze = R cos(theta) + X sin(theta) per unit length
(NEC Chapter 9 Table 9, Note 2 approach). Table R and X values are inputs: read them from the
project's code book or spec rather than from memory.
"""

from __future__ import annotations

import math

from ..units import Q_, q, strict

ALPHA_20C = {"copper": 0.00393, "aluminum": 0.00403}  # 1/K, resistance temperature coefficient
RHO_20C = {"copper": Q_(1.724e-8, "ohm*m"), "aluminum": Q_(2.826e-8, "ohm*m")}


@strict(V_LL="V", I="A")
def power_3ph(V_LL, I, pf):
    return (math.sqrt(3) * q(V_LL) * q(I) * q(pf)).to("kW")


@strict(P="W", V_LL="V")
def current_3ph(P, V_LL, pf):
    return (q(P) / (math.sqrt(3) * q(V_LL) * q(pf))).to("A")


@strict(P="W", V="V")
def current_1ph(P, V, pf):
    return (q(P) / (q(V) * q(pf))).to("A")


@strict(I="A", length_one_way="ft", R_per_len="ohm/ft", X_per_len="ohm/ft")
def voltage_drop(I, length_one_way, R_per_len, X_per_len, pf, phases=3):
    """Line voltage drop. phases=3: sqrt(3) I L Ze (line-to-line); phases=1: 2 I L Ze."""
    p = float(q(pf).to("dimensionless").magnitude)
    th = math.acos(p)
    Ze = q(R_per_len) * p + q(X_per_len) * math.sin(th)
    k = math.sqrt(3) if phases == 3 else 2.0
    return (k * q(I) * q(length_one_way) * Ze).to("V")


@strict(vd="V", V_nominal="V")
def vd_percent(vd, V_nominal):
    return (100 * q(vd) / q(V_nominal)).to("dimensionless")


@strict(length="ft", area="kcmil", T="degC")
def resistance(material, length, area, T=Q_(75, "degC")):
    """DC resistance of a conductor at temperature T (default 75 degC, the usual table basis)."""
    dT = q(T).to("degC").magnitude - 20.0
    rho = RHO_20C[material] * (1 + ALPHA_20C[material] * dT)
    return (rho * q(length) / q(area)).to("ohm")


@strict(S="V*A", V_LL="V")
def transformer_fla(S, V_LL):
    """Full-load secondary current of a 3-phase transformer."""
    return (q(S) / (math.sqrt(3) * q(V_LL))).to("A")


@strict(S="V*A", V_LL="V")
def fault_current_infinite_bus(S, V_LL, Z_percent):
    """Bolted 3-phase fault at the transformer secondary, infinite source: FLA * 100 / %Z."""
    return (transformer_fla(S, V_LL) * 100 / float(Z_percent)).to("kA")
