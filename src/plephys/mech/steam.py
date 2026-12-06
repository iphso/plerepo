"""Steam and condensate systems, boilers and combustion.

Water/steam properties from CoolProp (IAPWS-95). Pressures accept gauge values only through
the explicit `gauge=True` flag or units like 'psi' with gauge=True (pint has no psig) --
a bare 'psi' is ABSOLUTE.

- Saturation properties and flash steam (energy balance): x = (h_f,high - h_f,low) / h_fg,low
  (Spirax Sarco "Steam Engineering Tutorials" ch. 14; ASHRAE Systems ch. 11 "Steam Systems").
- Condensate load m = q / h_fg (+ subcooling), steam for a water heater / coil.
- Steam pipe: Darcy-Weisbach on the steam density at line pressure (state 'saturated' or a
  superheat temperature), velocity criterion; size for a velocity (ASHRAE Systems ch. 11
  recommends ~4000-6000 fpm for LP / up to 10000-15000 fpm HP -- the limit is an INPUT).
- Boiler: input-output efficiency, fuel rate, boiler horsepower (1 BHP = 33 475 Btu/h =
  34.5 lb/h evaporation from and at 212 F), equivalent evaporation factor (h_g - h_feed)/970.3.
- Combustion: excess air from flue O2 (dry): EA = O2/(20.9 - O2); from CO2:
  EA = CO2_max/CO2 - 1; stoichiometric air for CxHy (x + y/4) * 4.76 mol air/mol fuel; Siegert
  stack-loss formula qA = (t_flue - t_air)(A2/(21 - O2) + B) [%] with fuel coefficients
  (German 1. BImSchV 2010, Anlage 2 Nr. 3.4.1 -- formerly Anlage III of the 1988 ordinance --
  verified against the gesetze-im-internet.de text: Heizoel EL / vegetable oils A = 0.68,
  B = 0.007; gases of the public gas supply (natural gas) 0.66, 0.009; LPG and LPG-air 0.63, 0.008;
  coke-oven gas 0.60, 0.011)
  -- coefficients are overridable inputs; combustion efficiency = 100 - qA.
"""

from __future__ import annotations

import math

from CoolProp.CoolProp import PropsSI

from ..units import Q_, mag, strict
from .piping import colebrook

W = "Water"
P_ATM = Q_(101.325, "kPa")


def _pabs(P, gauge: bool) -> float:
    return mag(P, "Pa") + (mag(P_ATM, "Pa") if gauge else 0.0)


@strict(P="Pa")
def saturation(P, gauge: bool = False) -> dict:
    """Saturated water/steam at pressure P: T_sat, h_f, h_fg, h_g, v_f, v_g, s_f, s_g."""
    p = _pabs(P, gauge)
    g = lambda k, x: PropsSI(k, "P", p, "Q", x, W)  # noqa: E731
    hf, hg = g("H", 0), g("H", 1)
    return {"P_abs": Q_(p, "Pa").to("kPa"), "T_sat": Q_(g("T", 0), "K").to("degC"),
            "h_f": Q_(hf, "J/kg").to("kJ/kg"), "h_fg": Q_(hg - hf, "J/kg").to("kJ/kg"),
            "h_g": Q_(hg, "J/kg").to("kJ/kg"), "v_f": Q_(1 / g("D", 0), "m**3/kg"),
            "v_g": Q_(1 / g("D", 1), "m**3/kg"), "s_f": Q_(g("S", 0), "J/(kg*K)").to("kJ/(kg*K)"),
            "s_g": Q_(g("S", 1), "J/(kg*K)").to("kJ/(kg*K)")}


@strict(P_high="Pa", P_low="Pa", m_condensate="kg/s", T_condensate="degC")
def flash_steam(P_high, P_low, m_condensate=None, gauge: bool = False, T_condensate=None) -> dict:
    """Flash fraction when saturated (or subcooled, give T_condensate) condensate at P_high
    drops to P_low: x = (h_1 - h_f,low)/h_fg,low (0 if the liquid is below T_sat,low)."""
    p1, p2 = _pabs(P_high, gauge), _pabs(P_low, gauge)
    h1 = (PropsSI("H", "P", p1, "Q", 0, W) if T_condensate is None
          else PropsSI("H", "P", p1, "T", mag(T_condensate, "K"), W))
    hf2, hg2 = PropsSI("H", "P", p2, "Q", 0, W), PropsSI("H", "P", p2, "Q", 1, W)
    x = max(0.0, (h1 - hf2) / (hg2 - hf2))
    out = {"flash_fraction": x, "h_1": Q_(h1, "J/kg").to("kJ/kg"),
           "h_f_low": Q_(hf2, "J/kg").to("kJ/kg"), "h_fg_low": Q_(hg2 - hf2, "J/kg").to("kJ/kg")}
    if m_condensate is not None:
        out["flash_steam"] = (m_condensate * x).to("lb/hr")
        out["residual_condensate"] = (m_condensate * (1 - x)).to("lb/hr")
    return out


@strict(q="W", P="Pa", T_condensate="degC")
def condensate_load(q, P, gauge: bool = False, T_condensate=None, dryness: float = 1.0) -> dict:
    """Steam (= condensate) rate to deliver heat q from steam of dryness x at P, condensing and
    optionally subcooling to T_condensate: m = q / (x h_fg + (h_f - h_out))."""
    p = _pabs(P, gauge)
    hf, hg = PropsSI("H", "P", p, "Q", 0, W), PropsSI("H", "P", p, "Q", 1, W)
    h_in = hf + float(dryness) * (hg - hf)
    h_out = hf if T_condensate is None else PropsSI("H", "P", p, "T", mag(T_condensate, "K"), W)
    m = mag(q, "W") / (h_in - h_out)
    return {"m_steam": Q_(m, "kg/s").to("lb/hr"), "dh": Q_(h_in - h_out, "J/kg").to("kJ/kg")}


def _steam_rho_mu(p, T):
    if T is None:
        return PropsSI("D", "P", p, "Q", 1, W), PropsSI("V", "P", p, "Q", 1, W)
    t = mag(T, "K")
    return PropsSI("D", "P", p, "T", t, W), PropsSI("V", "P", p, "T", t, W)


@strict(m_dot="kg/s", P="Pa", D="m", L="m", T="degC", roughness="m")
def steam_pipe(m_dot, P, D, L, gauge: bool = False, T=None, roughness=Q_(0.046, "mm")) -> dict:
    """Velocity and Darcy-Weisbach pressure drop of steam in a pipe (density at the inlet
    pressure -- for drops > ~10 % of P split the run). Saturated vapour unless T (superheat) is
    given. Returns V, Re, f, dp and dp per 100 ft."""
    p = _pabs(P, gauge)
    rho, mu = _steam_rho_mu(p, T)
    d = mag(D, "m")
    V = mag(m_dot, "kg/s") / (rho * math.pi * d * d / 4)
    Re = rho * V * d / mu
    f = colebrook(Re, mag(roughness, "m") / d)
    Lm = mag(L, "m")
    dp = f * Lm / d * rho * V * V / 2
    return {"V": Q_(V, "m/s").to("ft/min"), "rho": Q_(rho, "kg/m**3"), "Re": Re, "f": f,
            "dp": Q_(dp, "Pa").to("psi"), "dp_per_100ft": Q_(dp / Lm * 30.48, "Pa").to("psi"),
            "dp_fraction_of_P": dp / p}


@strict(m_dot="kg/s", P="Pa", V_max="m/s", T="degC")
def steam_pipe_id_for_velocity(m_dot, P, V_max, gauge: bool = False, T=None) -> "Q_":
    """Minimum ID for a steam velocity limit: D = sqrt(4 m v / (pi V))."""
    rho, _ = _steam_rho_mu(_pabs(P, gauge), T)
    return Q_(math.sqrt(4 * mag(m_dot, "kg/s") / (rho * math.pi * mag(V_max, "m/s"))), "m").to("in")


# ------------------------------------------------------------------------------------------------
# boilers and combustion
# ------------------------------------------------------------------------------------------------

BHP = Q_(33475, "Btu/hr")


@strict(output="W", fuel_input="W")
def boiler_efficiency(output, fuel_input) -> float:
    """Input-output (gross thermal) efficiency = output / fuel input (ASME PTC 4 direct method)."""
    return mag(output, "W") / mag(fuel_input, "W")


@strict(output="W", heating_value="J/kg")
def fuel_rate(output, efficiency: float, heating_value) -> dict:
    """Fuel mass (or volume, if HV per volume -- then use fuel_rate_volume) for an output:
    m_fuel = output / (eta HV)."""
    m = mag(output, "W") / (float(efficiency) * mag(heating_value, "J/kg"))
    return {"m_fuel": Q_(m, "kg/s").to("lb/hr"), "input": Q_(mag(output, "W") / float(efficiency), "W").to("MBH")}


@strict(output="W", heating_value="J/m**3")
def fuel_rate_volume(output, efficiency: float, heating_value) -> dict:
    """Fuel volume rate for an output: V = output / (eta HV), HV per volume (e.g. '1030 Btu/ft**3')."""
    v = mag(output, "W") / (float(efficiency) * mag(heating_value, "J/m**3"))
    return {"V_fuel": Q_(v, "m**3/s").to("ft**3/hr"),
            "input": Q_(mag(output, "W") / float(efficiency), "W").to("MBH")}


@strict(output="W")
def boiler_horsepower(output) -> "Q_":
    """Boiler horsepower = output / 33 475 Btu/h (ABMA)."""
    return Q_(mag(output, "Btu/hr") / BHP.magnitude, "dimensionless")


@strict(m_steam="kg/s", P="Pa", T_feed="degC", T_steam="degC")
def equivalent_evaporation(m_steam, P, T_feed, gauge: bool = False, T_steam=None) -> dict:
    """Equivalent evaporation 'from and at 212 F' = m (h_steam - h_feed) / h_fg(212 F)
    and boiler output (h_fg at 212 F = 970.3 Btu/lb)."""
    p = _pabs(P, gauge)
    hs = PropsSI("H", "P", p, "Q", 1, W) if T_steam is None else PropsSI("H", "P", p, "T", mag(T_steam, "K"), W)
    hfw = PropsSI("H", "T", mag(T_feed, "K"), "Q", 0, W)  # feedwater ~ saturated liquid at T_feed
    hfg212 = PropsSI("H", "P", 101325.0, "Q", 1, W) - PropsSI("H", "P", 101325.0, "Q", 0, W)
    md = mag(m_steam, "kg/s")
    out_w = md * (hs - hfw)
    return {"output": Q_(out_w, "W").to("MBH"), "factor": (hs - hfw) / hfg212,
            "equivalent_evaporation": Q_(md * (hs - hfw) / hfg212, "kg/s").to("lb/hr"),
            "boiler_hp": out_w / BHP.to("W").magnitude}


def excess_air_from_o2(O2_dry_percent: float, O2_air: float = 20.9) -> float:
    """Excess air fraction from dry flue-gas O2 (vol %): EA = O2/(20.9 - O2) (complete
    combustion, nitrogen-free fuel approximation)."""
    o = float(O2_dry_percent)
    return o / (float(O2_air) - o)


def excess_air_from_co2(CO2_dry_percent: float, CO2_max_percent: float) -> float:
    """EA = CO2_max/CO2 - 1 (CO2_max = stoichiometric dry CO2, e.g. ~11.7 % natural gas,
    ~15.4 % No. 2 oil -- an input)."""
    return float(CO2_max_percent) / float(CO2_dry_percent) - 1


def stoichiometric_air(C: float, H: float, excess_air: float = 0.0) -> dict:
    """Air for CxHy: (x + y/4) mol O2 and 4.76 (x + y/4) mol air per mol fuel; with excess
    air EA, actual = (1 + EA) stoich. Returns mol and mass ratios (air M = 28.97, C 12.011,
    H 1.008), and dry flue O2 / CO2 (vol %) for complete combustion."""
    x, y, ea = float(C), float(H), float(excess_air)
    o2 = x + y / 4
    air_mol = 4.76 * o2 * (1 + ea)
    m_fuel = 12.011 * x + 1.008 * y
    # dry products: CO2 x, N2 3.76 o2 (1+ea), O2 ea*o2
    dry = x + 3.76 * o2 * (1 + ea) + ea * o2
    return {"air_mol_per_mol": air_mol, "air_fuel_mass": air_mol * 28.97 / m_fuel,
            "CO2_dry_pct": 100 * x / dry, "O2_dry_pct": 100 * ea * o2 / dry,
            "H2O_mol_per_mol": y / 2}


#: 1. BImSchV (2010) Anlage 2 Nr. 3.4.1 (A, B) per fuel.
SIEGERT = {"natural_gas": (0.66, 0.009), "fuel_oil": (0.68, 0.007), "propane": (0.63, 0.008),
           "coke_oven_gas": (0.60, 0.011)}


@strict(T_flue="degC", T_air="degC")
def stack_loss_siegert(T_flue, T_air, O2_dry_percent: float, fuel: str = "natural_gas",
                       A2: float | None = None, B: float | None = None) -> dict:
    """Siegert flue-gas (sensible) loss qA = (t_flue - t_air) [A2/(21 - O2) + B]  [% of input],
    temperatures in deg C. Default coefficients per fuel from SIEGERT (1. BImSchV Anlage 2 Nr. 3.4.1)
    -- override with A2/B. Combustion efficiency = 100 - qA (%).
    Ignores latent/unburnt losses (net-CV basis)."""
    a2, b = SIEGERT[fuel] if (A2 is None or B is None) else (A2, B)
    qa = (mag(T_flue, "degC") - mag(T_air, "degC")) * (a2 / (21 - float(O2_dry_percent)) + b)
    return {"stack_loss_pct": qa, "combustion_efficiency_pct": 100 - qa}
