"""Electric chiller performance exactly as EnergyPlus ``Chiller:Electric:EIR`` computes it
(ChillerElectricEIR.cc, ``ElectricEIRChillerSpecs::calculate``), plus the condenser-leaving-
temperature ``Chiller:Electric:ReformulatedEIR`` form and plant staging helpers.

Chiller:Electric:EIR, steady state, water cooled, constant evaporator flow, leaving chilled
water held at setpoint (the normal plant case):

    CAPFT  = CapFT(T_chw,lvg, T_cond,in)            (curve inputs clamped, CAPFT < 0 -> 0)
    Q_avail = RefCap * CAPFT
    PLR    = min(|load| / Q_avail, MaxPLR);  Q_evap = min(|load|, Q_avail * MaxPLR)
    FRAC   = min(1, PLR / MinPLR) when PLR < MinPLR   (compressor cycling below MinPLR)
    PLR_e  = max(PLR, MinUnloadRatio)                 (false loading / hot-gas bypass region)
    Q_false = Q_avail * PLR_e * FRAC - Q_evap          (zeroed below 1 W, E+ SmallLoad)
    EIRFT  = EIRFT(T_chw,lvg, T_cond,in);  EIRFPLR = EIRFPLR(PLR_e)   (negatives -> 0)
    P      = Q_avail / RefCOP * EIRFPLR * EIRFT * FRAC
    Q_cond = P * f_comp_to_cond + Q_evap + Q_false
    T_cond,out = T_cond,in + Q_cond / (m_cond cp)

Notes that change answers:
- RefCap is the data set's *Reference Capacity*, a normalising constant; CAPFT at the reference
  temperatures is often not 1.0 (0.95-1.20 in the E+ Chillers.idf data set). The capacity at a
  rating point is RefCap * CAPFT(point) - never RefCap itself.
- MaxPLR caps the load a *running* machine accepts; it is not part of available capacity.
- Temperatures inside are deg C, powers W (E+ native); pint wrappers convert.

The heat balance Q_cond = Q_evap + P + Q_false holds exactly when f_comp_to_cond = 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..units import Q_, mag
from .eplus import Curve, IdfLibrary

CP_WATER_EPLUS = 4180.0  # J/kg K, Psychrometrics::CPCW
SMALL_LOAD = 1.0  # W, HVAC::SmallLoad


@dataclass
class ElectricEIRChiller:
    name: str
    ref_cap: float  # W
    ref_cop: float
    ref_t_chw: float  # C leaving chilled water
    ref_t_cond: float  # C entering condenser
    ref_chw_flow: float | None  # m3/s
    ref_cond_flow: float | None  # m3/s
    capft: Curve
    eirft: Curve
    eirfplr: Curve
    min_plr: float
    max_plr: float
    opt_plr: float
    min_unload: float
    comp_to_cond: float = 1.0

    @classmethod
    def from_idf(cls, lib: IdfLibrary, name: str) -> "ElectricEIRChiller":
        """Build from a ``Chiller:Electric:EIR`` object and its three curves in an IdfLibrary.

        Field order (E+ IDD): Name, RefCap, RefCOP, RefLvgCHW, RefEntCond, RefCHWFlow,
        RefCondFlow, CapFT, EIRFT, EIRFPLR, MinPLR, MaxPLR, OptPLR, MinUnloadRatio, nodes...,
        CondenserType, CondFanPowerRatio, FracCompPowerRejectedByCond, ...
        """
        o = lib.find("Chiller:Electric:EIR", name)
        f = o.fields

        def num(i, default=None):
            v = f[i].strip() if i < len(f) else ""
            if v == "" or v.lower() == "autosize":
                return default
            return float(v)

        frac = num(20, 1.0)
        return cls(o.name, num(1), num(2), num(3, 6.67), num(4, 29.4), num(5), num(6),
                   lib.curve(f[7]), lib.curve(f[8]), lib.curve(f[9]),
                   num(10, 0.1), num(11, 1.0), num(12, 1.0), num(13, num(10, 0.1)), frac)

    # ---- core (SI floats) ---------------------------------------------------------------------

    def available_capacity_W(self, t_chw: float, t_cond_in: float) -> float:
        capft = self.capft(t_chw, t_cond_in)
        return self.ref_cap * max(capft, 0.0)

    def calc(self, load_W: float, t_chw: float, t_cond_in: float, cond_flow_m3s: float | None = None,
             rho: float = 1000.0, cp: float = CP_WATER_EPLUS) -> dict:
        """One machine at one operating point (SI floats). See module docstring for equations."""
        capft_raw = self.capft(t_chw, t_cond_in)
        capft = max(capft_raw, 0.0)
        avail = self.ref_cap * capft
        load = abs(load_W)
        plr = max(0.0, min(load / avail, self.max_plr)) if avail > 0 else 0.0
        q_evap = min(load, avail * self.max_plr) if avail > 0 else 0.0
        if avail > 0:
            plr = max(0.0, min(q_evap / avail, self.max_plr))
        frac = min(1.0, plr / self.min_plr) if plr < self.min_plr else 1.0
        plr_eir = max(plr, self.min_unload) if avail > 0 else 0.0
        q_false = avail * plr_eir * frac - q_evap
        if q_false < SMALL_LOAD:
            q_false = 0.0
        eirft = max(self.eirft(t_chw, t_cond_in), 0.0)
        eirfplr = max(self.eirfplr(plr_eir), 0.0)
        power = (avail / self.ref_cop) * eirfplr * eirft * frac
        q_cond = power * self.comp_to_cond + q_evap + q_false
        out = {"CAPFT": capft, "CAPFT_raw": capft_raw, "Q_avail_W": avail, "PLR": plr,
               "PLR_for_EIR": plr_eir, "cycling_ratio": frac, "Q_evap_W": q_evap,
               "Q_false_load_W": q_false, "EIRFT": eirft, "EIRFPLR": eirfplr, "power_W": power,
               "Q_cond_W": q_cond, "COP": q_evap / power if power > 0 else float("nan"),
               "load_unmet_W": load - q_evap,
               "clamped_inputs": {"CAPFT": self.capft.evaluate(t_chw, t_cond_in)["clamped"],
                                  "EIRFPLR": self.eirfplr.evaluate(plr_eir)["clamped"]}}
        if cond_flow_m3s:
            out["T_cond_out_C"] = t_cond_in + q_cond / (cond_flow_m3s * rho * cp)
        return out

    def reference_check(self) -> dict:
        """Capacity and COP the curves give at the object's own reference temperatures, PLR = 1.

        For a normalised data set CAPFT = EIRFT = EIRFPLR(1) = 1 and this returns RefCap and
        RefCOP exactly; the ratios show how far a given data set departs from that.
        """
        capft = self.capft(self.ref_t_chw, self.ref_t_cond)
        eirft = self.eirft(self.ref_t_chw, self.ref_t_cond)
        eirfplr = self.eirfplr(1.0)
        return {"CAPFT_ref": capft, "EIRFT_ref": eirft, "EIRFPLR_1": eirfplr,
                "capacity_W": self.ref_cap * capft,
                "COP": self.ref_cop / (eirft * eirfplr) if eirft * eirfplr > 0 else float("nan")}

    # ---- pint wrappers ------------------------------------------------------------------------

    def available_capacity(self, T_chw, T_cond_in) -> "Q_":
        """Capacity the data set makes available at (leaving CHW, entering CW): RefCap * CAPFT."""
        return Q_(self.available_capacity_W(mag(T_chw, "degC"), mag(T_cond_in, "degC")), "W").to("ton_r")

    def operate(self, load, T_chw, T_cond_in, cond_flow=None, cp=Q_(CP_WATER_EPLUS, "J/(kg*K)"),
                rho=Q_(1000.0, "kg/m**3")) -> dict:
        """Pint-quantity version of :meth:`calc` (load in tons/kW/W, temperatures any scale)."""
        flow = mag(cond_flow, "m**3/s") if cond_flow is not None else None
        r = self.calc(mag(load, "W"), mag(T_chw, "degC"), mag(T_cond_in, "degC"), flow,
                      mag(rho, "kg/m**3"), mag(cp, "J/(kg*K)"))
        res = {k: v for k, v in r.items() if not k.endswith("_W") and k != "T_cond_out_C"}
        for k in ("Q_avail_W", "Q_evap_W", "Q_false_load_W", "Q_cond_W", "load_unmet_W"):
            res[k[:-2]] = Q_(r[k], "W").to("ton_r")
        res["power"] = Q_(r["power_W"], "W").to("kW")
        if "T_cond_out_C" in r:
            res["T_cond_out"] = Q_(r["T_cond_out_C"], "degC").to("degF")
        return res


@dataclass
class ReformulatedEIRChiller:
    """``Chiller:Electric:ReformulatedEIR`` with the LeavingCondenserWaterTemperature PLR curve type.

    Curves are functions of LEAVING condenser temperature: CAPFT(T_chw, T_cond,out),
    EIRFT(T_chw, T_cond,out), EIRFPLR(T_cond,out, PLR) (bicubic). T_cond,out depends on the
    power, so the operating point is a fixed point, solved here by direct substitution (the
    E+ routine iterates the same balance). Implemented from the E+ Engineering Reference
    ('Electric Chiller Model Based on Condenser Leaving Temperature'); the .cc source of this
    model is not in the shipped library, so it is NOT verified line-by-line like the EIR model.
    Cycling/false-loading treatment mirrors the EIR model.
    """

    name: str
    ref_cap: float
    ref_cop: float
    ref_t_chw: float
    ref_t_cond_out: float
    ref_chw_flow: float | None
    ref_cond_flow: float | None
    capft: Curve
    eirft: Curve
    eirfplr: Curve
    min_plr: float
    max_plr: float
    opt_plr: float
    min_unload: float
    comp_to_cond: float = 1.0

    @classmethod
    def from_idf(cls, lib: IdfLibrary, name: str) -> "ReformulatedEIRChiller":
        o = lib.find("Chiller:Electric:ReformulatedEIR", name)
        f = o.fields

        def num(i, default=None):
            v = f[i].strip() if i < len(f) else ""
            if v == "" or v.lower() == "autosize":
                return default
            return float(v)

        if f[9].strip() and f[9].strip().lower() != "leavingcondenserwatertemperature":
            raise ValueError(f"{name}: EIRFPLR curve type {f[9]} not supported (only "
                             "LeavingCondenserWaterTemperature)")
        return cls(o.name, num(1), num(2), num(3), num(4), num(5), num(6), lib.curve(f[7]),
                   lib.curve(f[8]), lib.curve(f[10]), num(11, 0.1), num(12, 1.0), num(13, 1.0),
                   num(14, num(11, 0.1)), num(19, 1.0))

    def calc(self, load_W: float, t_chw: float, t_cond_in: float, cond_flow_m3s: float,
             rho: float = 1000.0, cp: float = CP_WATER_EPLUS, tol: float = 1e-6) -> dict:
        mcp = cond_flow_m3s * rho * cp
        t_out = t_cond_in + abs(load_W) * 1.2 / mcp
        for _ in range(200):
            capft = max(self.capft(t_chw, t_out), 0.0)
            avail = self.ref_cap * capft
            q_evap = min(abs(load_W), avail * self.max_plr)
            plr = q_evap / avail if avail > 0 else 0.0
            frac = min(1.0, plr / self.min_plr) if plr < self.min_plr else 1.0
            plr_e = max(plr, self.min_unload)
            q_false = max(avail * plr_e * frac - q_evap, 0.0)
            q_false = q_false if q_false >= SMALL_LOAD else 0.0
            eirft = max(self.eirft(t_chw, t_out), 0.0)
            eirfplr = max(self.eirfplr(t_out, plr_e), 0.0)
            power = avail / self.ref_cop * eirft * eirfplr * frac
            q_cond = power * self.comp_to_cond + q_evap + q_false
            t_new = t_cond_in + q_cond / mcp
            if abs(t_new - t_out) < tol:
                t_out = t_new
                break
            t_out = t_new
        else:
            raise RuntimeError("reformulated EIR condenser balance did not converge")
        return {"CAPFT": capft, "Q_avail_W": avail, "PLR": plr, "PLR_for_EIR": plr_e,
                "cycling_ratio": frac, "Q_evap_W": q_evap, "Q_false_load_W": q_false,
                "EIRFT": eirft, "EIRFPLR": eirfplr, "power_W": power, "Q_cond_W": q_cond,
                "T_cond_out_C": t_out, "COP": q_evap / power if power > 0 else float("nan")}


# ---- plant helpers -----------------------------------------------------------------------------

def stage_by_available_capacity(load_W: float, chiller: ElectricEIRChiller, n_installed: int,
                                t_chw: float, t_cond_in: float) -> dict:
    """Smallest number of identical machines whose AVAILABLE capacity (RefCap * CAPFT at the
    operating temperatures, MaxPLR not applied) meets the load; load split equally.

    Raises ValueError when all installed machines together cannot meet it (reports shortfall
    instead via 'unmet_W' if you call with ``n_installed`` large enough to see it).
    """
    avail = chiller.available_capacity_W(t_chw, t_cond_in)
    if avail <= 0:
        raise ValueError("CAPFT <= 0 at this operating point")
    n = max(1, math.ceil(abs(load_W) / avail - 1e-12))
    on = min(n, n_installed)
    each = abs(load_W) / on
    r = chiller.calc(each, t_chw, t_cond_in)
    return {"n_on": on, "load_per_machine_W": each, "available_per_machine_W": avail,
            "meets_load": n <= n_installed, "plr": r["PLR"], "per_machine": r,
            "power_total_W": r["power_W"] * on, "Q_cond_total_W": r["Q_cond_W"] * on,
            "unmet_W": r["load_unmet_W"] * on}
