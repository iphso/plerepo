"""Cooling tower performance exactly as EnergyPlus CondenserLoopTowers.cc computes it.

Variable-speed towers (``CoolingTower:VariableSpeed``) - empirical approach models
----------------------------------------------------------------------------------
``calculateVariableSpeedApproach``: approach = f(WFRR, AFR, Twb, Tr) with
- YorkCalc (27 coefficients; FlowFactor = WFRR / AFR; Twb, Tr in C) - counter-flow;
- CoolTools (35 coefficients; uses PctAirFlow = AFR**3 as its air variable) - cross-flow.
Both return the approach in K. Built-in coefficient sets and limits are copied from the source
(``GetTowerInput``); user-defined sets come from ``CoolingTowerPerformance:YorkCalc/CoolTools``
IDF objects (field order: min/max inlet WB, min/max range, min/max approach, min/max WFRR,
[max L/G for YorkCalc], coefficients).

``checkModelBounds`` caps Twb, Tr and Ta to the object limits. The water flow rate ratio is capped
ONLY for CoolTools models; for YorkCalc the source passes the uncapped ratio to the correlation
and instead warns when L/G = WFRR/AFR > MaxLiquidToGasRatio. :func:`VSTowerModel.validity`
reports every limit regardless so a design can be screened against them.

``calculateVariableTowerOutletTemp``: at a fixed AFR, find the range Tr in [0.001,
max(MaxRange, 22.2222)] with Twb_capped + Ta(Tr) + Tr = T_in (SolveRoot, |res| < 1e-4); outlet
= T_in - min(Tr, MaxRange); if no sign change (SolFla -2) outlet = T_in - MaxRange.

``calculateVariableSpeedTower`` control sequence (per cell, cells modulating together):
1. outlet at AFR = 1 (``T_on``). If T_on > setpoint: fans full speed, FanCyclingRatio = 1,
   fan power = P_fan,design * NumCellOn/NumCell; (E+ adds a cell if flow allows and repeats).
2. if T_on < setpoint: free convection T_off = T_in - FCfrac (T_in - T_on), AFR = FCfrac, fan off.
   If T_off > setpoint: outlet at minimum AFR (T_min). If T_min < setpoint the fan CYCLES at
   minimum speed: ratio = (T_off - SP)/(T_off - T_min), fan power = P(AFRmin)*ratio, outlet = SP,
   AFR reported = ratio*AFRmin + (1-ratio)*FCfrac. Otherwise AFR is solved in [AFRmin, 1] so
   that Ta_setpoint = Approach(WFRR, AFR, Twb_capped, Tr_setpoint) (Tr, Ta from the setpoint,
   uncapped), fan power = P_design * curve(AFR) (or AFR**3 without a curve) * on/total, and the
   outlet is reported as Twb + Ta = setpoint.
3. heat rejected Q = m_w cp (T_in - T_out).

``calculateWaterUsage`` (both evaporation modes, drift, blowdown) is in :func:`water_usage`.

Single/two-speed towers (Merkel / effectiveness-NTU with UA): :func:`simple_tower_outlet_temp`
transcribes ``calculateSimpleTowerOutletTemp`` (counter-flow e-NTU on an equivalent air-side
capacity; Cp_airside = dh_sat/dTwb iterated on the outlet wet bulb).
:func:`single_speed_tower` (FanCycling or FluidBypass capacity control, :func:`fluid_bypass`),
:func:`two_speed_tower` (``calculateTwoSpeedTower``: free convection / low / high regimes with
linear time-interpolation, multi-cell), :func:`two_speed_autosize` (IDD sizing factors),
:func:`ua_from_nominal_capacity` (NominalCapacity input method) and :class:`MerkelVSTower`
(``CoolingTower:VariableSpeed:Merkel``: VFD fan, UA modifier curves, load-based AFR solve).
Source: EnergyPlus develop branch src/EnergyPlus/CondenserLoopTowers.cc and Energy+.idd
(fetched 2026-12); Engineering Reference 'Cooling Towers and Evaporative Fluid Coolers'.

All core routines take E+ native SI floats (C, m3/s, W, Pa); pint wrappers convert.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from ..units import Q_, mag, q
from . import eplus as ep
from .eplus import Curve, IdfObject, solve_root

ACC = 0.0001
MAX_ITE = 500
VS_TOWER_MAX_RANGE = 22.2222
CP_WATER = 4180.0

YORKCALC_BUILTIN = [
    -0.359741205, -0.055053608, 0.0023850432, 0.173926877, -0.0248473764, 0.00048430224,
    -0.005589849456, 0.0005770079712, -0.00001342427256, 2.84765801111111, -0.121765149,
    0.0014599242, 1.680428651, -0.0166920786, -0.0007190532, -0.025485194448, 0.0000487491696,
    0.00002719234152, -0.0653766255555556, -0.002278167, 0.0002500254, -0.0910565458,
    0.00318176316, 0.000038621772, -0.0034285382352, 0.00000856589904, -0.000001516821552]

COOLTOOLS_XF_BUILTIN = [
    0.52049709836241, -10.617046395344, 10.7292974722538, -2.74988377158227, 4.73629943913743,
    -8.25759700874711, 1.57640938114136, 6.51119643791324, 1.50433525206692, -3.2888529287801,
    0.0257786145353773, 0.182464289315254, -0.0818947291400898, -0.215010003996285,
    0.0186741309635284, 0.0536824177590012, -0.00270968955115031, 0.00112277498589279,
    -0.00127758497497718, 0.0000760420796601607, 1.43600088336017, -0.5198695909109,
    0.117339576910507, 1.50492810819924, -0.135898905926974, -0.152577581866506,
    -0.0533843828114562, 0.00493294869565511, -0.00796260394174197, 0.000222619828621544,
    -0.0543952001568055, 0.00474266879161693, -0.0185854671815598, 0.00115667701293848,
    0.000807370664460284]


@dataclass
class VSTowerModel:
    """Empirical approach model of a variable speed tower (YorkCalc or CoolTools form)."""

    kind: str  # "YorkCalc" or "CoolTools"
    name: str
    coeff: list[float]
    min_twb: float
    max_twb: float
    min_range: float
    max_range: float
    min_approach: float
    max_approach: float
    min_wfrr: float
    max_wfrr: float
    max_lg: float | None = None  # YorkCalc only

    @classmethod
    def yorkcalc_builtin(cls) -> "VSTowerModel":
        """``Tower Model Type = YorkCalc`` (limits from GetTowerInput: Twb -34.4..29.4444 C)."""
        return cls("YorkCalc", "YorkCalc (built-in)", list(YORKCALC_BUILTIN), -34.4, 29.4444,
                   1.1111, 22.2222, 1.1111, 40.0, 0.75, 1.25, 8.0)

    @classmethod
    def cooltools_crossflow_builtin(cls) -> "VSTowerModel":
        return cls("CoolTools", "CoolTools CrossFlow (built-in)", list(COOLTOOLS_XF_BUILTIN), -1.0,
                   26.6667, 1.1111, 11.1111, 1.1111, 11.1111, 0.75, 1.25, None)

    @classmethod
    def from_idf(cls, obj: IdfObject) -> "VSTowerModel":
        """From a CoolingTowerPerformance:YorkCalc (36 numerics) or :CoolTools (43) object."""
        nums = [float(v) for v in obj.fields[1:] if v.strip() != ""]
        k = obj.cls.upper()
        if k == "COOLINGTOWERPERFORMANCE:YORKCALC":
            if len(nums) != 36:
                raise ValueError("CoolingTowerPerformance:YorkCalc must have 36 numeric fields")
            return cls("YorkCalc", obj.name, nums[9:], *nums[:9])
        if k == "COOLINGTOWERPERFORMANCE:COOLTOOLS":
            if len(nums) != 43:
                raise ValueError("CoolingTowerPerformance:CoolTools must have 43 numeric fields")
            return cls("CoolTools", obj.name, nums[8:], *nums[:8], None)
        raise ValueError(f"not a tower performance object: {obj.cls}")

    def approach(self, wfrr: float, afr: float, twb: float, tr: float) -> float:
        """calculateVariableSpeedApproach [K] - no clamping inside (callers cap per E+)."""
        c = self.coeff
        if self.kind == "YorkCalc":
            ff = wfrr / afr
            return (c[0] + c[1] * twb + c[2] * twb * twb + c[3] * tr + c[4] * twb * tr
                    + c[5] * twb * twb * tr + c[6] * tr * tr + c[7] * twb * tr * tr
                    + c[8] * twb * twb * tr * tr + c[9] * ff + c[10] * twb * ff
                    + c[11] * twb * twb * ff + c[12] * tr * ff + c[13] * twb * tr * ff
                    + c[14] * twb * twb * tr * ff + c[15] * tr * tr * ff + c[16] * twb * tr * tr * ff
                    + c[17] * twb * twb * tr * tr * ff + c[18] * ff * ff + c[19] * twb * ff * ff
                    + c[20] * twb * twb * ff * ff + c[21] * tr * ff * ff + c[22] * twb * tr * ff * ff
                    + c[23] * twb * twb * tr * ff * ff + c[24] * tr * tr * ff * ff
                    + c[25] * twb * tr * tr * ff * ff + c[26] * twb * twb * tr * tr * ff * ff)
        pa = afr ** 3
        pw = wfrr
        return (c[0] + c[1] * pa + c[2] * pa * pa + c[3] * pa ** 3 + c[4] * pw + c[5] * pa * pw
                + c[6] * pa * pa * pw + c[7] * pw * pw + c[8] * pa * pw * pw + c[9] * pw ** 3
                + c[10] * twb + c[11] * pa * twb + c[12] * pa * pa * twb + c[13] * pw * twb
                + c[14] * pa * pw * twb + c[15] * pw * pw * twb + c[16] * twb * twb
                + c[17] * pa * twb * twb + c[18] * pw * twb * twb + c[19] * twb ** 3 + c[20] * tr
                + c[21] * pa * tr + c[22] * pa * pa * tr + c[23] * pw * tr + c[24] * pa * pw * tr
                + c[25] * pw * pw * tr + c[26] * twb * tr + c[27] * pa * twb * tr
                + c[28] * pw * twb * tr + c[29] * twb * twb * tr + c[30] * tr * tr
                + c[31] * pa * tr * tr + c[32] * pw * tr * tr + c[33] * twb * tr * tr + c[34] * tr ** 3)

    def capped(self, twb: float, tr: float, ta: float, wfrr: float) -> tuple[float, float, float, float]:
        """checkModelBounds: (TwbCapped, TrCapped, TaCapped, WFRRCapped). WFRR is capped only for
        CoolTools-form models."""
        twb_c = min(max(twb, self.min_twb), self.max_twb)
        tr_c = min(max(tr, self.min_range), self.max_range)
        ta_c = min(max(ta, self.min_approach), self.max_approach)
        if self.kind == "YorkCalc":
            w_c = wfrr
        else:
            w_c = min(max(wfrr, self.min_wfrr), self.max_wfrr)
        return twb_c, tr_c, ta_c, w_c

    def validity(self, *, wfrr: float | None = None, tr: float | None = None,
                 ta: float | None = None, twb: float | None = None, afr: float | None = None) -> dict:
        """Which object limits an operating point violates (no clamping). L/G = WFRR/AFR is checked
        against MaxLiquidToGasRatio for YorkCalc (E+ only warns when AFR > AFRmin)."""
        out = {}
        if wfrr is not None:
            out["wfrr_ok"] = self.min_wfrr <= wfrr <= self.max_wfrr
        if tr is not None:
            out["range_ok"] = self.min_range <= tr <= self.max_range
        if ta is not None:
            out["approach_ok"] = self.min_approach <= ta <= self.max_approach
        if twb is not None:
            out["twb_ok"] = self.min_twb <= twb <= self.max_twb
        if self.max_lg is not None and wfrr is not None and afr:
            out["lg"] = wfrr / afr
            out["lg_ok"] = wfrr / afr <= self.max_lg
        out["all_ok"] = all(v for k, v in out.items() if k.endswith("_ok"))
        return out

    # ---- derived solves ------------------------------------------------------------------------

    def outlet_temp(self, t_in: float, wfrr: float, afr: float, twb: float) -> dict:
        """calculateVariableTowerOutletTemp: range balance at fixed AFR (inputs already capped)."""
        f = lambda trng: (twb + self.approach(wfrr, afr, twb, trng) + trng) - t_in  # noqa: E731
        tr, flag = solve_root(f, 0.001, max(self.max_range, VS_TOWER_MAX_RANGE), ACC, MAX_ITE)
        if flag == -2:
            return {"T_out": t_in - self.max_range, "range": self.max_range, "flag": flag}
        return {"T_out": t_in - min(tr, self.max_range), "range": tr, "flag": flag}

    def calibrate_water_flow_ratio(self, design_twb: float, design_range: float,
                                   design_approach: float) -> float:
        """SizeTower calibration: the WFRR at AFR = 1 that gives the design approach at the design
        wet bulb and range. E+ then sets CalibratedWaterFlowRate = DesignWaterFlow / WFRR.

        Search from 0.5 in steps of (MaxWFRR - MinWFRR)/10 for a bracket, then SolveRoot.
        Raises ValueError when E+ would issue its 'calibration failed' fatal error.
        """
        step = (self.max_wfrr - self.min_wfrr) / 10.0
        wmax = 0.5
        ta = 0.0
        ok = True
        lim = self.max_wfrr * 4.0
        while ta < design_approach and wmax <= lim:
            w = wmax
            ta = self.approach(w, 1.0, design_twb, design_range)
            if ta < design_approach:
                wmax += step
            if (wmax == 0.5 and ta > design_approach) or wmax >= lim:
                ok = False
                break
        if not ok:
            raise ValueError("tower model calibration failed (design approach not bracketed)")
        f = lambda r: design_approach - self.approach(r, 1.0, design_twb, design_range)  # noqa: E731
        r, flag = solve_root(f, 0.5, wmax, ACC, MAX_ITE)
        if flag < 0:
            raise ValueError("tower model calibration failed (SolveRoot)")
        return r

    def steady_state_approach(self, wfrr: float, afr: float, twb: float, tr: float) -> dict:
        """Outlet for a KNOWN heat load (range Tr) at a given AFR, the way the E+ routine resolves
        it: Twb is capped to the object limits; T_out = Twb_capped + Ta(WFRR, AFR, Twb_capped,
        Tr), so the approach relative to the actual wet bulb is T_out - Twb."""
        twb_c, _, _, w_c = self.capped(twb, tr, 0.0, wfrr)
        ta = self.approach(w_c, afr, twb_c, tr)
        t_out = twb_c + ta
        t_in = t_out + tr
        # confirm by the E+ range-balance route (same answer when the balance root is unique)
        chk = self.outlet_temp(t_in, w_c, afr, twb_c)
        return {"T_out": t_out, "T_in": t_in, "approach_model": ta, "approach_actual": t_out - twb,
                "twb_used": twb_c, "wfrr_used": w_c, "balance_check_T_out": chk["T_out"],
                "validity": self.validity(wfrr=wfrr, tr=tr, ta=ta, twb=twb, afr=afr)}


def cells_on_dc02(flow: float, n_cells: int, per_cell_min: float) -> int:
    """Distribute to every cell unless the per-cell flow would drop below ``per_cell_min``; then
    isolate cells one at a time until flow/n >= min (at least 1 cell)."""
    n = n_cells
    while n > 1 and flow / n < per_cell_min:
        n -= 1
    return n


def cells_on_eplus(flow: float, design_flow: float, n_cells: int, min_frac: float = 0.33,
                   max_frac: float = 2.5, cell_ctrl: str = "MaxCell") -> int:
    """E+ initial cell count: per-cell min/max = DesignFlow*frac/NumCell; NumCellMin =
    min(int(flow/max + 0.9999), N), NumCellMax = min(int(flow/min + 0.9999), N) (each >= 1)."""
    pmin = design_flow * min_frac / n_cells
    pmax = design_flow * max_frac / n_cells
    nmin = max(1, min(int(flow / pmax + 0.9999), n_cells))
    nmax = max(1, min(int(flow / pmin + 0.9999), n_cells))
    return nmin if cell_ctrl.lower() == "mincell" else nmax


@dataclass
class VariableSpeedTower:
    """A multi-cell ``CoolingTower:VariableSpeed`` (whole-tower design values, SI).

    ``reference_flow`` is the flow at which WFRR = 1 for the WHOLE tower (E+'s
    CalibratedWaterFlowRate; a vendor 'nominal flow' when the model is referenced to it).
    ``design_fan_power`` is the electric input at design air flow, whole tower.
    ``fan_curve`` maps AFR -> fan power ratio (an E+ Curve or any callable); None = AFR**3.
    """

    model: VSTowerModel
    n_cells: int
    design_water_flow: float  # m3/s, whole tower (drift basis, E+ cell staging basis)
    reference_flow: float  # m3/s, whole tower (WFRR = 1)
    design_air_flow: float  # m3/s, whole tower
    design_fan_power: float  # W electric, whole tower at AFR = 1
    min_afr: float = 0.2
    free_conv_frac: float = 0.125
    fan_curve: Callable[[float], float] | None = None
    min_frac_flow: float = 0.33
    max_frac_flow: float = 2.5
    cell_ctrl: str = "MaxCell"

    def __post_init__(self):
        if not 0.2 <= self.min_afr <= 0.5:
            raise ValueError("E+ requires Minimum Air Flow Rate Ratio in 0.2..0.5")
        if not 0.0 <= self.free_conv_frac <= 0.2:
            raise ValueError("E+ requires Fraction of Tower Capacity in Free Convection in 0..0.2")

    def fan_power_ratio(self, afr: float) -> float:
        if self.fan_curve is None:
            return afr ** 3
        return max(0.0, self.fan_curve(afr))

    def simulate(self, t_in: float, flow: float, twb: float, setpoint: float, *,
                 n_cells_on: int | None = None, allow_cell_increment: bool | None = None,
                 cp: float = CP_WATER, rho: float = 1000.0) -> dict:
        """One time step of calculateVariableSpeedTower (SI floats).

        t_in: entering water [C]; flow: total water flow [m3/s]; twb: outdoor wet bulb [C];
        setpoint: leaving water setpoint [C]. ``n_cells_on`` overrides E+'s staging (then no cell
        is added on a missed setpoint unless ``allow_cell_increment`` is True).
        """
        N = self.n_cells
        if n_cells_on is None:
            on = cells_on_eplus(flow, self.design_water_flow, N, self.min_frac_flow,
                                self.max_frac_flow, self.cell_ctrl)
            incr = True if allow_cell_increment is None else allow_cell_increment
        else:
            on = int(n_cells_on)
            incr = bool(allow_cell_increment)
        per_cell_min = self.design_water_flow * self.min_frac_flow / N
        tr = t_in - setpoint
        ta = setpoint - twb
        m = self.model
        while True:
            per_cell = flow / on
            wfrr = per_cell / (self.reference_flow / N)
            twb_c, tr_c, ta_c, w_c = m.capped(twb, tr, ta, wfrr)
            t_on = m.outlet_temp(t_in, w_c, 1.0, twb_c)["T_out"]
            if t_on > setpoint and incr and on < N and flow / (on + 1) > per_cell_min:
                on += 1
                continue
            break
        P = self.design_fan_power
        res = {"cells_on": on, "wfrr": wfrr, "wfrr_used": w_c, "twb_used": twb_c, "T_out_full": t_on}
        if t_on >= setpoint:
            mode, afr, fplr, t_out = "full_speed", 1.0, 1.0, t_on
            fan = P * on / N
        else:
            t_off = t_in - self.free_conv_frac * (t_in - t_on)
            if t_off <= setpoint:
                mode, afr, fplr, t_out, fan = "free_convection", self.free_conv_frac, 0.0, t_off, 0.0
            else:
                t_min = m.outlet_temp(t_in, w_c, self.min_afr, twb_c)["T_out"]
                if t_min < setpoint:
                    ratio = (t_off - setpoint) / (t_off - t_min)
                    fan = P * self.fan_power_ratio(self.min_afr) * on / N * ratio
                    afr = ratio * self.min_afr + (1 - ratio) * self.free_conv_frac
                    mode, fplr, t_out = "cycling_min_speed", ratio, setpoint
                else:
                    f = lambda a: ta - m.approach(w_c, a, twb_c, tr)  # noqa: E731
                    afr, flag = solve_root(f, self.min_afr, 1.0, ACC, MAX_ITE)
                    res["afr_solve_flag"] = flag
                    fan = P * self.fan_power_ratio(afr) * on / N
                    mode, fplr, t_out = "modulating", 1.0, twb + ta
        res.update({"mode": mode, "afr": afr, "fan_plr": fplr, "T_out": t_out, "fan_power_W": fan,
                    "Q_W": flow * rho * cp * (t_in - t_out), "range": t_in - t_out,
                    "approach": t_out - twb,
                    "validity": m.validity(wfrr=wfrr, tr=tr, ta=t_out - twb, twb=twb, afr=afr)})
        if m.kind == "YorkCalc" and afr > self.min_afr:
            res["lg"] = w_c / afr
            res["lg_warning"] = m.max_lg is not None and w_c / afr > m.max_lg
        return res

    def operate(self, T_in, flow, T_wb, T_setpoint, **kw) -> dict:
        """Pint wrapper for :meth:`simulate`; returns quantities for temperatures, power, heat."""
        r = self.simulate(mag(T_in, "degC"), mag(flow, "m**3/s"), mag(T_wb, "degC"),
                          mag(T_setpoint, "degC"), **kw)
        out = dict(r)
        out["T_out"] = Q_(r["T_out"], "degC").to("degF")
        out["T_out_full"] = Q_(r["T_out_full"], "degC").to("degF")
        out["fan_power"] = Q_(r["fan_power_W"], "W").to("kW")
        out["Q"] = Q_(r["Q_W"], "W").to("ton_r")
        out["range"] = Q_(r["range"], "delta_degC").to("delta_degF")
        out["approach"] = Q_(r["approach"], "delta_degC").to("delta_degF")
        return out


# ================================================================================================
# Water usage (calculateWaterUsage)
# ================================================================================================

def water_usage(*, q_rejected_W: float, flow_m3s: float, t_in: float, t_out: float, afr: float,
                cells_on: int, n_cells: int, design_water_flow_m3s: float,
                design_air_flow_m3s: float, drift_fraction: float, concentration_ratio: float,
                t_db: float, w_air: float, t_wb: float, p_atm: float,
                mode: str = "saturated_exit", loss_factor_per_K: float | None = None,
                rho_water: Callable[[float], float] = ep.rho_water_thiesen) -> dict:
    """Evaporation, drift, blowdown and makeup [m3/s] as calculateWaterUsage does.

    mode 'saturated_exit' (E+ MoistTheory):
        m_air = AFR * V_air,design * rho_air(P, Tdb, W) * on/N
        h_in = PsyHFnTdbRhPb(Twb, 1.0, P);  h_out = h_in + Q / m_air
        T_sat = PsyTsatFnHPb(h_out, P);      W_out = PsyWFnTdbH(T_sat, h_out)
        evap = m_air (W_out/(1+W_out) - W/(1+W)) / rho_w(max((Tdb + T_sat)/2, 4))
    mode 'loss_factor': evap = factor [1/K] * (T_in - T_out) * V_circ  (rule of thumb; e.g.
        UFM 3-230-13 sec. 5-2.1.3: 1 % of circulation per 5.5 C (10 F) -> 1/550 per C).
        E+'s UserFactor path is the same product with the mass flow converted at the mean
        water temperature.
    drift = V_design * on/N * drift_fraction * AFR      (drift scales with air flow ratio)
    blowdown (concentration ratio C) = evap/(C - 1) - drift if C > 2, else evap - drift; >= 0
    makeup = evap + drift + blowdown
    ``rho_water`` defaults to the Thiesen fit (E+ reads water density from its fluid tables;
    pass ``eplus.rho_h2o_eplus`` or a constant to change it).
    """
    if mode == "saturated_exit":
        rho_air = ep.psy_rho_air_fn_pb_tdb_w(p_atm, t_db, w_air)
        m_air = afr * design_air_flow_m3s * rho_air * cells_on / n_cells
        h_in = ep.psy_h_fn_tdb_rh_pb(t_wb, 1.0, p_atm)
        if m_air > 0:
            h_out = h_in + q_rejected_W / m_air
            t_sat = ep.psy_tsat_fn_h_pb(h_out, p_atm)
            w_out = ep.psy_w_fn_tdb_h(t_sat, h_out)
            rho = rho_water(max((t_db + t_sat) / 2.0, 4.0))
            evap = max(m_air * (w_out / (1 + w_out) - w_air / (1 + w_air)) / rho, 0.0)
            extra = {"m_air_kg_s": m_air, "h_in": h_in, "h_out": h_out, "T_sat_out": t_sat,
                     "W_out": w_out, "rho_water": rho, "rho_air": rho_air}
        else:
            evap, extra = 0.0, {"m_air_kg_s": 0.0}
    elif mode == "loss_factor":
        if loss_factor_per_K is None:
            raise ValueError("loss_factor mode needs loss_factor_per_K (fraction of flow per K)")
        evap = max(loss_factor_per_K * (t_in - t_out) * flow_m3s, 0.0)
        extra = {}
    else:
        raise ValueError("mode must be 'saturated_exit' or 'loss_factor'")
    drift = design_water_flow_m3s * cells_on / n_cells * drift_fraction * afr
    if concentration_ratio > 2.0:
        blow = evap / (concentration_ratio - 1) - drift
    else:
        blow = evap - drift
    blow = max(blow, 0.0)
    return {"evaporation_m3s": evap, "drift_m3s": drift, "blowdown_m3s": blow,
            "makeup_m3s": evap + drift + blow, **extra}


def blowdown_for_cycles(evap, drift, cycles) -> dict:
    """Textbook balance (UFM 3-230-13 eq. 5-4 / ASHRAE S&E ch. 40): total bleed B_total =
    E/(C-1) includes drift, so controlled blowdown = E/(C-1) - D (>= 0). No E+ C<=2 quirk."""
    c = float(q(cycles).to("dimensionless").magnitude)
    if c <= 1:
        raise ValueError("cycles of concentration must exceed 1")
    e, d = q(evap), q(drift)
    b = e / (c - 1) - d
    if b.magnitude < 0:
        b = b * 0
    return {"blowdown": b, "makeup": e + d + b, "total_bleed": e / (c - 1)}


# ================================================================================================
# Merkel / e-NTU towers (single and two speed)
# ================================================================================================

def simple_tower_outlet_temp(*, t_water_in: float, m_water: float, air_flow_m3s: float, ua: float,
                             t_db: float, w_air: float, t_wb: float, p_atm: float,
                             cp_water: float = CP_WATER) -> dict:
    """calculateSimpleTowerOutletTemp (SI floats, one cell or whole tower consistently).

    Equivalent air capacity: Cp_airside = (h_sat(Twb,out) - h_sat(Twb,in)) / (Twb,out - Twb,in),
    UA_actual = UA * Cp_airside / Cp_air(W); counter-flow e-NTU (e = NTU/(1+NTU) when
    Cmin/Cmax > 0.995); Q = e Cmin (T_w,in - Twb,in); iterate on Twb,out from Twb,in + 6 C.
    """
    if ua == 0.0 or m_water <= 0.0:
        return {"T_out": t_water_in, "Q_W": 0.0, "iterations": 0}
    rho_air = ep.psy_rho_air_fn_pb_tdb_w(p_atm, t_db, w_air)
    m_air = air_flow_m3s * rho_air
    cp_air = ep.psy_cp_air_fn_w(w_air)
    h_in = ep.psy_h_fn_tdb_rh_pb(t_wb, 1.0, p_atm)
    twb_out = t_wb + 6.0
    mcp_w = m_water * cp_water
    it = 0
    err, dtwb = 1.0, 1.0
    q_act = 0.0
    while err > 0.00001 and it <= 50 and dtwb > 0.001:
        it += 1
        h_out = ep.psy_h_fn_tdb_rh_pb(twb_out, 1.0, p_atm)
        cp_side = (h_out - h_in) / (twb_out - t_wb)
        c_air = m_air * cp_side
        cmin, cmax = min(c_air, mcp_w), max(c_air, mcp_w)
        cr = cmin / cmax
        ntu = ua * cp_side / cp_air / cmin
        if cr <= 0.995:
            ex = ntu * (1.0 - cr)
            eff = ntu / (1.0 + ntu) if ex >= 700.0 else (1.0 - math.exp(-ex)) / (1.0 - cr * math.exp(-ex))
        else:
            eff = ntu / (1.0 + ntu)
        q_act = eff * cmin * (t_water_in - t_wb)
        last = twb_out
        twb_out = t_wb + q_act / c_air
        dtwb = abs(twb_out - t_wb)
        err = abs((twb_out - last) / (last + ep.KELVIN))
    t_out = t_water_in - q_act / mcp_w if q_act >= 0.0 else t_water_in
    return {"T_out": t_out, "Q_W": max(q_act, 0.0), "Twb_air_out": twb_out, "iterations": it}


def ua_for_outlet_temp(target_t_out: float, **kw) -> float:
    """UA [W/K] that makes :func:`simple_tower_outlet_temp` return ``target_t_out`` (sizing from a
    rated point, as E+ SizeTower does for the UA)."""
    def f(ua):
        return simple_tower_outlet_temp(ua=ua, **kw)["T_out"] - target_t_out
    lo, hi = 1.0, 1.0e3
    while f(hi) > 0:
        hi *= 2
        if hi > 1e12:
            raise ValueError("target outlet not reachable (below the entering wet bulb?)")
    from scipy.optimize import brentq
    return brentq(f, lo, hi, xtol=1e-6, rtol=1e-10)


OWT_LOWER_LIMIT = 0.0  # E+ calculateSingleSpeedTower: lowest tower exit temperature under bypass [C]


def fluid_bypass(outlet_temp: Callable[[float], float], *, t_in: float, m_water: float,
                 setpoint: float, t_out_full_flow: float, lower_limit: float = OWT_LOWER_LIMIT,
                 threshold: float = 0.01, max_iter: int = 100) -> dict:
    """Tower fluid bypass to hold a leaving-water setpoint, iterated exactly as E+
    ``calculateSingleSpeedTower`` does (CapacityControl = FluidBypass).

    A fraction f of the entering water bypasses the tower and mixes with the tower outlet:
        T_mix = (1 - f) T_tower(m (1 - f)) + f T_in.
    Start f = (SP - T_out)/(T_in - T_out) from the full-flow outlet; re-run the tower at the
    reduced flow and update f = (SP - T_tower)/(T_in - T_tower) until |df| <= ``threshold``
    (0.01) or 100 iterations; if the tower outlet would drop below ``lower_limit`` (0 C, freeze
    protection) f is linearly interpolated to that limit. T_in <= SP or |T_in - T_out| <= 0.01:
    full bypass (f = 1). f outside [0, 1] at the start: no bypass.

    ``outlet_temp(m_through)`` returns the tower outlet [C] for the water mass flow that passes
    through the tower (same air flow / UA as the regime the tower is in). E+ only offers this
    for CoolingTower:SingleSpeed; for any other tower (variable speed, two speed, a three-way
    condenser-water valve in a real plant) the same mixing balance applies but the iteration
    is this module's, not E+'s.
    """
    if t_in <= setpoint:
        return {"bypass_fraction": 1.0, "T_out": t_in, "T_tower_out": t_in, "fan_off": True,
                "iterations": 0}
    if abs(t_in - t_out_full_flow) <= 0.01:
        return {"bypass_fraction": 1.0, "T_out": t_in, "T_tower_out": t_in, "fan_off": True,
                "iterations": 0}
    bf = (setpoint - t_out_full_flow) / (t_in - t_out_full_flow)
    if bf > 1.0 or bf < 0.0:
        return {"bypass_fraction": 0.0, "T_out": t_out_full_flow, "T_tower_out": t_out_full_flow,
                "fan_off": False, "iterations": 0}
    bf_prev, t_prev = bf, t_out_full_flow
    bf2, t_tw, it = bf, t_out_full_flow, 0
    while it < max_iter:
        it += 1
        t_tw = outlet_temp(m_water * (1.0 - bf))
        if abs(t_tw - lower_limit) <= 0.01:
            bf2 = bf
            break
        if t_tw < lower_limit:
            bf2 = bf_prev - (bf_prev - bf) * (t_prev - lower_limit) / (t_prev - t_tw)
            t_tw = outlet_temp(m_water * (1.0 - bf2))
            if t_tw < lower_limit:
                bf2, t_tw = bf_prev, t_prev
            break
        bf2 = (setpoint - t_tw) / (t_in - t_tw)
        if abs(bf2 - bf) <= threshold:
            break
        bf_prev, t_prev, bf = bf, t_tw, bf2
    return {"bypass_fraction": bf2, "T_out": (1.0 - bf2) * t_tw + bf2 * t_in,
            "T_tower_out": t_tw, "fan_off": False, "iterations": it}


def single_speed_tower(*, t_in: float, m_water: float, setpoint: float, ua_high: float,
                       air_high: float, fan_power_high: float, ua_free: float = 0.0,
                       air_free: float = 0.0, t_db: float, w_air: float, t_wb: float,
                       p_atm: float, cp_water: float = CP_WATER,
                       capacity_control: str = "FanCycling") -> dict:
    """calculateSingleSpeedTower, one cell (no cell staging), SI floats.

    Free convection first (UA_free, air_free); if T_off > SP the fan runs (UA_high, air_high):
    - FanCycling: T_on <= SP -> run-time fraction = (SP - T_off)/(T_on - T_off), fan power =
      fraction x P_high, outlet = SP; T_on > SP -> full fan, outlet T_on.
    - FluidBypass (E+ CapacityControl = FluidBypass): fan runs the whole step at full speed and
      water bypasses the tower to hold SP (see :func:`fluid_bypass`); also when free
      convection alone over-cools (T_off < SP) the bypass is applied with the fan off. If the
      fan-on outlet is <= 0 C (OWTLowerLimit) E+ falls back to fan cycling.
    Fan cycling ratio, fan power, Q = m cp (T_in - T_out) and the bypass fraction are returned.
    """
    if capacity_control not in ("FanCycling", "FluidBypass"):
        raise ValueError("capacity_control must be 'FanCycling' or 'FluidBypass'")
    env = dict(t_db=t_db, w_air=w_air, t_wb=t_wb, p_atm=p_atm, cp_water=cp_water)
    ua, air = ua_free, air_free
    t_off = simple_tower_outlet_temp(t_water_in=t_in, m_water=m_water, air_flow_m3s=air_free,
                                     ua=ua_free, **env)["T_out"]
    bypass = False
    if t_off <= setpoint:
        t_out, frac, fan = t_off, 0.0, 0.0
        if capacity_control == "FluidBypass" and t_off < setpoint and t_off > OWT_LOWER_LIMIT:
            bypass = True
    else:
        ua, air = ua_high, air_high
        t_on = simple_tower_outlet_temp(t_water_in=t_in, m_water=m_water, air_flow_m3s=air_high,
                                        ua=ua_high, **env)["T_out"]
        if t_on <= setpoint:
            if capacity_control == "FanCycling" or t_on <= OWT_LOWER_LIMIT:
                frac = (setpoint - t_off) / (t_on - t_off)
                t_out, fan = setpoint, frac * fan_power_high
            else:
                t_out, frac, fan, bypass = t_on, 1.0, fan_power_high, True
        else:
            t_out, frac, fan = t_on, 1.0, fan_power_high
    bf = 0.0
    if bypass:
        def through(m):
            return simple_tower_outlet_temp(t_water_in=t_in, m_water=m, air_flow_m3s=air, ua=ua,
                                            **env)["T_out"]
        bp = fluid_bypass(through, t_in=t_in, m_water=m_water, setpoint=setpoint,
                          t_out_full_flow=t_out)
        bf, t_out = bp["bypass_fraction"], bp["T_out"]
        if bp["fan_off"]:
            fan = 0.0
    return {"T_out": t_out, "fan_cycling_ratio": frac, "fan_power_W": fan, "bypass_fraction": bf,
            "Q_W": m_water * cp_water * (t_in - t_out)}


# ---- CoolingTower:TwoSpeed ---------------------------------------------------------------------

TWO_SPEED_SIZING = {  # Energy+.idd CoolingTower:TwoSpeed default sizing factors
    "low_air_flow": 0.5, "low_fan_power": 0.16, "low_ua": 0.6, "free_air_flow": 0.1,
    "free_ua": 0.1, "low_nominal_capacity": 0.5, "free_nominal_capacity": 0.1}


def two_speed_autosize(*, ua_high: float, air_high: float, fan_power_high: float,
                       factors: dict | None = None) -> dict:
    """Low-speed and free-convection parameters from the high-speed ones using the E+
    CoolingTower:TwoSpeed sizing factors (IDD defaults: low air 0.5, low fan power 0.16, low UA
    0.6, free-convection air 0.1 and UA 0.1 of the high-speed values). ``factors`` overrides."""
    f = dict(TWO_SPEED_SIZING, **(factors or {}))
    return {"ua_high": ua_high, "air_high": air_high, "fan_power_high": fan_power_high,
            "ua_low": f["low_ua"] * ua_high, "air_low": f["low_air_flow"] * air_high,
            "fan_power_low": f["low_fan_power"] * fan_power_high,
            "ua_free": f["free_ua"] * ua_high, "air_free": f["free_air_flow"] * air_high}


def two_speed_tower(*, t_in: float, m_water: float, setpoint: float, ua_high: float,
                    air_high: float, fan_power_high: float, ua_low: float, air_low: float,
                    fan_power_low: float, ua_free: float = 0.0, air_free: float = 0.0,
                    t_db: float, w_air: float, t_wb: float, p_atm: float,
                    cp_water: float = CP_WATER, n_cells: int = 1,
                    design_m_water: float | None = None, min_frac_flow: float = 0.33,
                    max_frac_flow: float = 2.5, cell_ctrl: str = "MaxCell") -> dict:
    """calculateTwoSpeedTower (E+ CoolingTower:TwoSpeed), SI floats, whole-tower inputs.

    Three steady regimes (Engineering Reference, 'Two-Speed Cooling Tower'), part load being a
    linear interpolation in time between adjacent regimes (cyclic losses neglected):
      1. free convection (UA_free, air_free, fan off): T_off <= SP -> outlet T_off (may float
         below SP), no fan power;
      2. low speed: T_low <= SP -> fraction f = (SP - T_off)/(T_low - T_off),
         fan = f P_low, outlet = SP;
      3. high speed: T_high <= SP -> f = (SP - T_low)/(T_high - T_low),
         fan = f P_high + (1 - f) P_low, outlet = SP; else outlet T_high, fan P_high
         (and E+ adds a cell when flow/(on+1) >= the per-cell minimum, then repeats).
    Multi-cell (E+ as written): cells on from :func:`cells_on_eplus`; water per cell =
    m/on; UA and air per cell = whole-tower value / n_cells (NOT / on); fan power scaled by
    on/n_cells. ``design_m_water`` (kg/s) is the staging basis (default = m_water).
    E+ offers no fluid bypass for this object (use :func:`fluid_bypass` for a plant valve).
    """
    env = dict(t_db=t_db, w_air=w_air, t_wb=t_wb, p_atm=p_atm, cp_water=cp_water)
    N = int(n_cells)
    dm = m_water if design_m_water is None else design_m_water
    on = cells_on_eplus(m_water, dm, N, min_frac_flow, max_frac_flow, cell_ctrl)
    per_cell_min = dm * min_frac_flow / N

    def tout(ua, air, mcell):
        return simple_tower_outlet_temp(t_water_in=t_in, m_water=mcell, air_flow_m3s=air / N,
                                        ua=ua / N, **env)["T_out"]

    while True:
        mc = m_water / on
        t_off = tout(ua_free, air_free, mc)
        t_low = t_high = None
        air, speed, frac, fan, t_out = air_free, 0, 0.0, 0.0, t_off
        if t_off > setpoint:
            p_low = fan_power_low * on / N
            t_low = tout(ua_low, air_low, mc)
            air = air_low
            if t_low <= setpoint:
                frac = (setpoint - t_off) / (t_low - t_off)
                fan, t_out, speed = frac * p_low, setpoint, 1
            else:
                p_high = fan_power_high * on / N
                t_high = tout(ua_high, air_high, mc)
                air = air_high
                if t_high <= setpoint and ua_high > 0.0:
                    frac = (setpoint - t_low) / (t_high - t_low)
                    fan = frac * p_high + (1.0 - frac) * p_low
                    t_out, speed = setpoint, 2
                else:
                    t_out, fan, speed, frac = t_high, p_high, 2, 1.0
                    if on < N and m_water / (on + 1) >= per_cell_min:
                        on += 1
                        continue
        break
    return {"T_out": t_out, "speed_selected": speed, "fan_cycling_ratio": frac,
            "fan_power_W": fan, "cells_on": on, "T_free": t_off, "T_low": t_low,
            "T_high": t_high, "air_flow_ratio": air / air_high if air_high else 0.0,
            "Q_W": m_water * cp_water * (t_in - t_out)}


# ---- E+ nominal-capacity rating -----------------------------------------------------------------

NOMINAL_RATING = {  # E+ SizeTower, PerformanceInputMethod = NominalCapacity (CTI-like 95/85/78 F)
    "T_water_in": 35.0, "T_db": 35.0, "T_wb": 25.6, "flow_per_W": 5.382e-8,
    "heat_rejection_ratio": 1.25}


def ua_from_nominal_capacity(nominal_capacity_W: float, air_flow_m3s: float, *,
                             heat_rejection_ratio: float = 1.25,
                             design_flow_m3s: float | None = None, rho: float = 995.7,
                             cp_water: float = CP_WATER, p_atm: float = 101325.0) -> dict:
    """UA of a Merkel/e-NTU tower from its E+ 'nominal capacity' (SizeTower, NominalCapacity).

    Design heat rejection = nominal capacity x 1.25 (compressor heat allowance, user ratio);
    water flow = 5.382e-8 m3/s per W of nominal capacity (3 gpm/ton) unless given; entering water
    35 C, air 35 C DB / 25.6 C WB at standard pressure; UA solved so the tower rejects the design
    load at ``air_flow_m3s``. rho, cp: E+ evaluates them at 29.44 C (85 F); defaults here are
    water at 29.44 C (995.7 kg/m3) and E+'s cp constant of this module.
    Use the same routine with the free-convection air flow and capacity fraction (0.1) for the
    free-convection UA.
    """
    q = nominal_capacity_W * heat_rejection_ratio
    v = design_flow_m3s if design_flow_m3s is not None else NOMINAL_RATING["flow_per_W"] * nominal_capacity_W
    m = rho * v
    t_in = NOMINAL_RATING["T_water_in"]
    t_out = t_in - q / (m * cp_water)
    w = ep.psy_w_fn_tdb_twb_pb(NOMINAL_RATING["T_db"], NOMINAL_RATING["T_wb"], p_atm)
    ua = ua_for_outlet_temp(t_out, t_water_in=t_in, m_water=m, air_flow_m3s=air_flow_m3s,
                            t_db=NOMINAL_RATING["T_db"], w_air=w, t_wb=NOMINAL_RATING["T_wb"],
                            p_atm=p_atm, cp_water=cp_water)
    return {"UA_W_per_K": ua, "design_heat_rejection_W": q, "design_water_flow_m3s": v,
            "T_water_out": t_out, "range": t_in - t_out, "approach": t_out - NOMINAL_RATING["T_wb"]}


# ---- CoolingTower:VariableSpeed:Merkel (VFD fan, UA curves) ------------------------------------

def merkel_example_curves() -> dict:
    """The curves of the E+ test file CoolingTower_MerkelVariableSpeed.idf (also the IDD
    example): fan power ratio f(AFR) cubic 0.02 + 0.98 AFR^3 (AFR 0.2..1); UA f(AFR) quadratic
    1.3 AFR - 0.3 AFR^2; UA f(Twb,design - Twb) linear 1 + 0.0081 dT (out 0.85..1.3, dT
    -10..25); UA f(WFRR) quadratic 0.1082 + 1.667 x - 0.7713 x^2 (x 0.3..1, out 0.5..1.1)."""
    return {
        "fan_power_f_afr": Curve("Curve:Cubic", "VS tower fan power mod func air flow ratio",
                                 [0.02, 0.0, 0.0, 0.98], [(0.2, 1.0)], 0.0, 1.0),
        "ua_f_afr": Curve("Curve:Quadratic", "VS tower UA mod func air flow ratio",
                          [0.0, 1.3, -0.3], [(0.2, 1.0)], 0.0, 1.0),
        "ua_f_dtwb": Curve("Curve:Linear", "VS tower UA mod func wetbulb difference",
                           [1.0, 0.0081], [(-10.0, 25.0)], 0.85, 1.3),
        "ua_f_wfrr": Curve("Curve:Quadratic", "VS tower UA mod func water flow ratio",
                           [0.1082, 1.667, -0.7713], [(0.3, 1.0)], 0.5, 1.1),
    }


@dataclass
class MerkelVSTower:
    """``CoolingTower:VariableSpeed:Merkel``: a VFD tower modelled by Merkel e-NTU with UA
    modified by air flow ratio, wet-bulb difference and water flow ratio (whole-tower SI values).

    UA_adj = UA_design f_wb(25.56 - Twb) f_afr(AFR) f_wfrr(m_cell / m_design,cell);
    fan power = P_design f_fan(AFR) on/N. Load-based control (calculateMerkelVariableSpeedTower):
    free convection meets the load -> fan off; full speed cannot meet it -> AFR = 1 (cells are
    added first if possible); minimum speed (AFR_min) already exceeds it -> AFR_min (the tower
    over-cools; E+ has no cycling below minimum); otherwise AFR solved in [AFR_min, 1] so that
    Q(AFR) = load. Pass curves from :func:`merkel_example_curves` or IDF ``Curve`` objects.
    """

    ua_design: float  # W/K whole tower at design air flow
    design_air_flow: float  # m3/s
    design_fan_power: float  # W
    design_m_water: float  # kg/s
    fan_power_f_afr: Callable[[float], float]
    ua_f_afr: Callable[[float], float]
    ua_f_dtwb: Callable[[float], float]
    ua_f_wfrr: Callable[[float], float]
    min_afr: float = 0.2
    ua_free: float = 0.0
    air_free: float = 0.0
    n_cells: int = 1
    min_frac_flow: float = 0.33
    max_frac_flow: float = 2.5
    cell_ctrl: str = "MaxCell"
    design_wet_bulb: float = 25.56  # constant in the E+ source

    def simulate(self, *, load_W: float, t_in: float, m_water: float, t_db: float, w_air: float,
                 t_wb: float, p_atm: float = 101325.0, cp_water: float = CP_WATER) -> dict:
        env = dict(t_db=t_db, w_air=w_air, t_wb=t_wb, p_atm=p_atm, cp_water=cp_water)
        N = self.n_cells
        on = cells_on_eplus(m_water, self.design_m_water, N, self.min_frac_flow,
                            self.max_frac_flow, self.cell_ctrl)
        per_cell_min = self.design_m_water * self.min_frac_flow / N
        load = abs(load_W)
        if load <= 0 or m_water <= 0:
            return {"T_out": t_in, "afr": 0.0, "fan_power_W": 0.0, "Q_W": 0.0, "cells_on": on,
                    "mode": "off"}

        def tout(ua, air, mc):
            return simple_tower_outlet_temp(t_water_in=t_in, m_water=mc, air_flow_m3s=air, ua=ua,
                                            **env)["T_out"]

        mc = m_water / on
        t_off = tout(self.ua_free / N, self.air_free / N, mc)
        q_free = m_water * cp_water * (t_in - t_off)
        if load <= q_free:
            return {"T_out": t_off, "afr": 0.0, "fan_power_W": 0.0, "Q_W": q_free,
                    "cells_on": on, "mode": "free_convection"}
        ua_c = self.ua_design / N
        f_wb = self.ua_f_dtwb(self.design_wet_bulb - t_wb)
        dm_cell = self.design_m_water / N

        def q_at(afr, on_):
            mc_ = m_water / on_
            ua_adj = ua_c * f_wb * self.ua_f_afr(afr) * self.ua_f_wfrr(mc_ / dm_cell)
            t = tout(ua_adj, afr * self.design_air_flow / N, mc_)
            return m_water * cp_water * (t_in - t), t

        q_full, t_full = q_at(1.0, on)
        if q_full <= load:
            while (q_full + 1.0 < load and on < N and m_water / (on + 1) >= per_cell_min):
                on += 1
                q_full, t_full = q_at(1.0, on)
            if q_full <= load:
                return {"T_out": t_full, "afr": 1.0, "Q_W": q_full, "cells_on": on,
                        "fan_power_W": self.design_fan_power * self.fan_power_f_afr(1.0) * on / N,
                        "mode": "full_speed_load_not_met"}
        q_min, t_min = q_at(self.min_afr, on)
        if load <= q_min:
            return {"T_out": t_min, "afr": self.min_afr, "Q_W": q_min, "cells_on": on,
                    "fan_power_W": self.design_fan_power * self.fan_power_f_afr(self.min_afr) * on / N,
                    "mode": "min_speed_overcools"}
        tol = max(1e-3, 1e-7 * load)
        afr, flag = solve_root(lambda a: load - q_at(a, on)[0], self.min_afr, 1.0, tol, 500)
        if flag == -2:
            afr = (load - q_min) / (q_full - q_min)
        qq, tt = q_at(afr, on)
        return {"T_out": tt, "afr": afr, "Q_W": qq, "cells_on": on,
                "fan_power_W": self.design_fan_power * self.fan_power_f_afr(afr) * on / N,
                "mode": "modulating", "solve_flag": flag}

    @classmethod
    def from_nominal_capacity(cls, nominal_capacity_W: float, *, curves: dict | None = None,
                              flow_per_W: float = 5.382e-8, air_per_W: float = 2.76316e-5,
                              fan_power_per_W: float = 0.0105, free_conv_capacity_frac: float = 0.1,
                              free_conv_air_frac: float = 0.1, heat_rejection_ratio: float = 1.25,
                              rho: float = 995.7, **kw) -> "MerkelVSTower":
        """Autosize as the E+ NominalCapacity method does: water 5.382e-8 m3/s/W, air
        2.76316e-5 m3/s/W, fan 0.0105 W/W (IDD defaults), UA from :func:`ua_from_nominal_capacity`
        at design air flow; free convection: air 0.1 x design, UA for 0.1 x the capacity."""
        cv = curves or merkel_example_curves()
        air = air_per_W * nominal_capacity_W
        v = flow_per_W * nominal_capacity_W
        hi = ua_from_nominal_capacity(nominal_capacity_W, air, heat_rejection_ratio=heat_rejection_ratio,
                                      design_flow_m3s=v, rho=rho)
        fr = ua_from_nominal_capacity(free_conv_capacity_frac * nominal_capacity_W,
                                      free_conv_air_frac * air, heat_rejection_ratio=heat_rejection_ratio,
                                      design_flow_m3s=v, rho=rho)
        return cls(ua_design=hi["UA_W_per_K"], design_air_flow=air,
                   design_fan_power=fan_power_per_W * nominal_capacity_W, design_m_water=rho * v,
                   ua_free=fr["UA_W_per_K"], air_free=free_conv_air_frac * air, **cv, **kw)


# ================================================================================================
# Fans and motors
# ================================================================================================

def fan_affinity(*, speed_ratio: float) -> dict:
    """Fan laws at constant density and diameter: Q ~ N, dp ~ N^2, P ~ N^3 (ratios to design)."""
    n = float(speed_ratio)
    return {"flow_ratio": n, "pressure_ratio": n * n, "power_ratio": n ** 3}


def fan_power_ratio_from_table(points: list[tuple[float, float]]) -> Callable[[float], float]:
    """Piecewise-linear fan power ratio vs air flow ratio from a vendor table (clamped ends)."""
    pts = sorted(points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    def f(x: float) -> float:
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        for i in range(1, len(xs)):
            if x <= xs[i]:
                t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
                return ys[i - 1] + t * (ys[i] - ys[i - 1])
        return ys[-1]

    return f


def motor_input_power(shaft_power, motor_efficiency, drive_efficiency=1.0) -> "Q_":
    """Electric input = shaft power / (eta_motor * eta_drive). Efficiencies as fractions
    (93.6 % -> 0.936); values > 1 are rejected (percent passed by mistake)."""
    em, ed = float(motor_efficiency), float(drive_efficiency)
    if not (0 < em <= 1 and 0 < ed <= 1):
        raise ValueError("efficiencies must be fractions in (0, 1]")
    return (q(shaft_power) / (em * ed)).to("kW")


def motor_load_check(shaft_power, nameplate) -> dict:
    """Fan shaft power vs motor nameplate (service factor NOT used as capacity)."""
    s, n = q(shaft_power).to("hp"), q(nameplate).to("hp")
    return {"load_fraction": float((s / n).magnitude), "ok": bool(s <= n), "margin": (n - s)}


# ================================================================================================
# Condenser loop steady state (chiller + tower + setpoint)
# ================================================================================================

def solve_condenser_loop(*, tower: VariableSpeedTower, chiller_qcond_W: Callable[[float], float],
                         flow_m3s: float, twb: float, setpoint: float, cp: float = CP_WATER,
                         rho: float = 1000.0, n_cells_on: int | None = None,
                         tol: float = 1e-6, max_iter: int = 200) -> dict:
    """Steady condenser loop: supply T_s -> chillers reject Q_cond(T_s) -> return
    T_r = T_s + Q/(m cp) -> tower(T_r) -> T_s. The tower's leaving water (or the setpoint, where a
    bypass/fan control holds it) closes the loop. Solved by damped fixed-point iteration.

    ``chiller_qcond_W(T_supply_C)`` must return total condenser heat [W] at that entering
    condenser water temperature (e.g. sum over running machines of ElectricEIRChiller.calc).
    """
    mcp = flow_m3s * rho * cp
    ts = setpoint
    r = None
    for i in range(max_iter):
        qc = chiller_qcond_W(ts)
        tr = ts + qc / mcp
        r = tower.simulate(tr, flow_m3s, twb, setpoint, n_cells_on=n_cells_on, cp=cp, rho=rho)
        ts_new = max(r["T_out"], setpoint)
        if abs(ts_new - ts) < tol:
            ts = ts_new
            break
        ts = 0.5 * ts + 0.5 * ts_new
    else:
        raise RuntimeError("condenser loop did not converge")
    qc = chiller_qcond_W(ts)
    return {"T_supply": ts, "T_return": ts + qc / mcp, "Q_cond_W": qc, "tower": r,
            "iterations": i + 1}
