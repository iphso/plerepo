"""Detention / reservoir: stage-storage from contour areas, level-pool (modified Puls, storage-
indication) routing, an independent ODE routing check, and freeboard / spillway checks.

Stage-storage methods (exact within each contour interval for the stated area variation):
  * 'average_end' : dV = h (A1 + A2)/2            <=> area varies LINEARLY with stage
  * 'conic'       : dV = h/3 (A1 + A2 + sqrt(A1 A2)) <=> sqrt(area) varies linearly (frustum)
  (HEC-HMS / TR-55 ch. 6; Chow, Maidment & Mays 1988 sec. 8.2; HEC-22 sec. 10.?.)
Between contours the same law is used, so S(z) is continuous and dS/dz = A(z) exactly.

Modified Puls (storage indication), Chow, Maidment & Mays (1988) eq. 8.2.3:
    2 S_{j+1}/dt + O_{j+1} = (I_j + I_{j+1}) + (2 S_j/dt - O_j)
solved here for the stage at each step by root-finding on the continuous S(z) and O(z)
(no interpolation in a tabulated 2S/dt+O curve), so it conserves mass exactly under trapezoidal
integration of I and O.

Units: outputs in elevations ft, areas ft^2, storage ac-ft, flows cfs. Every dimensional input
(elevation, area, time, flow, length) must carry units; bare numbers are refused (UnitsError).
A rating callable must return a discharge quantity (or a dict with one under 'Q').
Weir coefficients C_us (ft^0.5/s convention) are plain floats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ..units import Q_, mag, require, strict

FT3_PER_ACFT = 43560.0  # nominal; conversions below go through pint (U.S. survey acre, +4 ppm)


def _acft(ft3):
    return Q_(ft3, "ft**3").to("acre*ft")


def _v(x, unit, name="value"):
    """Magnitude in `unit`; dimensional inputs must carry units (no silent unit guess)."""
    return mag(require(x, unit, name, allow_none=False), unit)


def _arr(x, unit, name="values"):
    if hasattr(x, "units"):
        return np.atleast_1d(np.asarray(require(x, unit, name).to(unit).magnitude, float))
    return np.array([mag(v, unit) for v in require(list(x), unit, name, allow_none=False)], float)


@dataclass
class StageStorage:
    """Stage-storage relationship from contour (elevation, area) pairs.

    elevations: increasing stages (ft or quantities); areas: water-surface area at each stage
    (ft^2, acres or quantities). method: 'average_end' or 'conic'."""

    elevations: list
    areas: list
    method: str = "average_end"

    def __post_init__(self):
        self.z = _arr(self.elevations, "ft", "elevations")
        self.a = _arr(self.areas, "ft**2", "areas")
        if len(self.z) < 2 or len(self.z) != len(self.a) or np.any(np.diff(self.z) <= 0):
            raise ValueError("need >= 2 increasing elevations with matching areas")
        if np.any(self.a < 0):
            raise ValueError("areas must be non-negative")
        if self.method not in ("average_end", "conic"):
            raise ValueError("method must be 'average_end' or 'conic'")
        inc = [self._dv(i, self.z[i + 1]) for i in range(len(self.z) - 1)]
        self.cum = np.concatenate([[0.0], np.cumsum(inc)])  # ft^3

    def _dv(self, i, z):
        """Volume from contour i up to stage z (z within [z_i, z_{i+1}])."""
        h = z - self.z[i]
        a1 = self.area_ft2(z)
        a0 = self.a[i]
        if self.method == "average_end":
            return h * (a0 + a1) / 2
        return h / 3 * (a0 + a1 + math.sqrt(a0 * a1))

    def _seg(self, z):
        if z < self.z[0] - 1e-9 or z > self.z[-1] + 1e-9:
            raise ValueError(f"stage {z:.3f} ft outside the stage-storage table "
                             f"{self.z[0]:.3f}-{self.z[-1]:.3f} ft")
        return int(min(max(np.searchsorted(self.z, z, side="right") - 1, 0), len(self.z) - 2))

    def area_ft2(self, z) -> float:
        i = self._seg(z)
        f = (z - self.z[i]) / (self.z[i + 1] - self.z[i])
        if self.method == "average_end":
            return self.a[i] + f * (self.a[i + 1] - self.a[i])
        r = math.sqrt(self.a[i]) + f * (math.sqrt(self.a[i + 1]) - math.sqrt(self.a[i]))
        return r * r

    def storage_ft3(self, z) -> float:
        i = self._seg(z)
        return float(self.cum[i] + self._dv(i, z))

    def storage(self, z) -> "Q_":
        """Cumulative storage above the lowest contour at stage z (ac-ft)."""
        return _acft(self.storage_ft3(_v(z, "ft", "z")))

    def stage(self, S) -> "Q_":
        """Inverse: stage holding storage S."""
        s = _v(S, "ft**3", "S")
        if s < 0 or s > self.cum[-1] * (1 + 1e-12):
            raise ValueError("storage outside the table range")
        z = brentq(lambda z: self.storage_ft3(z) - s, self.z[0], self.z[-1], xtol=1e-10)
        return Q_(z, "ft")

    def table(self) -> dict:
        inc = np.diff(self.cum)
        return {"elevation": Q_(self.z, "ft"), "area": Q_(self.a, "ft**2"),
                "incremental": _acft(np.concatenate([[0.0], inc])),
                "cumulative": _acft(self.cum), "method": self.method}


def _outflow_fn(outflow):
    """Accept a callable (z quantity -> Q quantity or dict with 'Q') or (elevs, Qs) table
    (linear interpolation, zero below the first stage). Returns float ft -> float cfs."""
    if callable(outflow):
        def f(z):
            r = outflow(Q_(z, "ft"))
            r = r["Q"] if isinstance(r, dict) else r
            return mag(require(r, "cfs", "outflow(z) result", allow_none=False), "cfs")
        return f
    ze, Qe = _arr(outflow[0], "ft", "outflow[0] (stages)"), _arr(outflow[1], "cfs", "outflow[1] (flows)")

    def g(z):
        if z > ze[-1] + 1e-9:
            raise ValueError(f"stage {z:.3f} ft above the rating table ({ze[-1]:.3f} ft)")
        return float(np.interp(z, ze, Qe, left=0.0))
    return g


def _resample(t, I, dt, t_end):
    tt, II = _arr(t, "s", "t"), _arr(I, "cfs", "inflow")
    h = _v(dt, "s", "dt") if dt is not None else float(np.min(np.diff(tt)))
    te = _v(t_end, "s", "t_end") if t_end is not None else tt[-1]
    n = int(math.floor((te - tt[0]) / h + 1e-9))
    tg = tt[0] + h * np.arange(n + 1)
    return tg, np.interp(tg, tt, II, right=0.0), h


def route_modified_puls(t, inflow, stage_storage: StageStorage, outflow, z0=None, dt=None, t_end=None) -> dict:
    """Level-pool routing by the storage-indication (modified Puls) method.

    t, inflow: inflow hydrograph (times and flows; resampled linearly to dt, zero after its end).
    outflow: callable z -> Q or (elevations, flows) rating table.  z0: initial WSE (default:
    lowest contour, empty basin).  t_end: route beyond the inflow (to drain the basin).
    Returns time series, peak outflow, max WSE / storage and the mass balance
    (inflow volume - outflow volume - storage change; ~0 by construction)."""
    tg, I, h = _resample(t, inflow, dt, t_end)
    O_of = _outflow_fn(outflow)
    ss = stage_storage
    z = ss.z[0] if z0 is None else _v(z0, "ft", "z0")
    S = ss.storage_ft3(z)
    zs, Ss, Os = [z], [S], [O_of(z)]
    zmax_tab = ss.z[-1]
    for j in range(len(tg) - 1):
        rhs = I[j] + I[j + 1] + 2 * Ss[-1] / h - Os[-1]
        f = lambda zz: 2 * ss.storage_ft3(zz) / h + O_of(zz) - rhs  # noqa: E731
        if f(zmax_tab) < 0:
            raise ValueError(f"basin exceeds the top of the stage-storage/rating table "
                             f"({zmax_tab:.2f} ft) at t = {tg[j + 1] / 3600:.3f} h: add the overtopping "
                             f"weir to the rating and extend the table")
        lo = ss.z[0]
        z_new = lo if f(lo) >= 0 else brentq(f, lo, zmax_tab, xtol=1e-10)
        zs.append(z_new)
        Ss.append(ss.storage_ft3(z_new))
        Os.append(O_of(z_new))
    Os_a, Ss_a, zs_a = np.array(Os), np.array(Ss), np.array(zs)
    vin = np.trapezoid(I, tg)
    vout = np.trapezoid(Os_a, tg)
    dS = Ss_a[-1] - Ss_a[0]
    ip, iz = int(np.argmax(Os_a)), int(np.argmax(zs_a))
    return {"t": Q_(tg / 3600, "hour"), "inflow": Q_(I, "cfs"), "outflow": Q_(Os_a, "cfs"),
            "wse": Q_(zs_a, "ft"), "storage": _acft(Ss_a),
            "Q_out_peak": Q_(Os_a[ip], "cfs"), "t_out_peak": Q_(tg[ip] / 3600, "hour"),
            "Q_in_peak": Q_(I.max(), "cfs"), "wse_max": Q_(zs_a[iz], "ft"),
            "storage_max": _acft(Ss_a[iz]),
            "V_in": _acft(vin), "V_out": _acft(vout),
            "dS": _acft(dS),
            "mass_balance_error": _acft((vin - vout - dS)), "dt": Q_(h, "s")}


def route_ode(t, inflow, stage_storage: StageStorage, outflow, z0=None, t_end=None, rtol=1e-9) -> dict:
    """Independent check: integrate the continuity equation dS/dt = I(t) - O(z(S)) with an
    adaptive RK (LSODA) using piecewise-linear I(t). Same stage-storage and rating."""
    tt, II = _arr(t, "s", "t"), _arr(inflow, "cfs", "inflow")
    te = _v(t_end, "s", "t_end") if t_end is not None else tt[-1]
    O_of = _outflow_fn(outflow)
    ss = stage_storage
    zmin, smax = ss.z[0], ss.cum[-1]

    def z_of_S(S):
        if S <= 0:
            return zmin
        if S >= smax:
            raise ValueError("storage exceeds the table")
        return brentq(lambda z: ss.storage_ft3(z) - S, zmin, ss.z[-1], xtol=1e-11)

    def rhs(tc, y):
        return [float(np.interp(tc, tt, II, right=0.0)) - O_of(z_of_S(y[0]))]

    S0 = ss.storage_ft3(zmin if z0 is None else _v(z0, "ft", "z0"))
    teval = np.linspace(tt[0], te, 2001)
    sol = solve_ivp(rhs, (tt[0], te), [S0], method="LSODA", rtol=rtol, atol=1e-6, t_eval=teval,
                    max_step=float(np.min(np.diff(tt))) / 4)
    if not sol.success:
        raise ValueError(sol.message)
    Sv = sol.y[0]
    zv = np.array([z_of_S(s) for s in Sv])
    Ov = np.array([O_of(z) for z in zv])
    i = int(np.argmax(Ov))
    return {"t": Q_(sol.t / 3600, "hour"), "outflow": Q_(Ov, "cfs"), "wse": Q_(zv, "ft"),
            "Q_out_peak": Q_(Ov[i], "cfs"), "wse_max": Q_(zv.max(), "ft"),
            "storage_max": _acft(Sv.max())}


@strict(wse_max="ft", top_of_berm="ft", required_freeboard="ft", spillway_crest="ft")
def freeboard_check(wse_max, top_of_berm, required_freeboard, spillway_crest=None) -> dict:
    """Freeboard = top of berm/dam - max water surface; compare to the required value.
    If a spillway crest is given, report the head on it (wse - crest; > 0 means the emergency
    spillway is flowing) and the crest-to-berm depth available for spillway flow."""
    w, t, r = _v(wse_max, "ft"), _v(top_of_berm, "ft"), _v(required_freeboard, "ft")
    out = {"freeboard": Q_(t - w, "ft"), "required": Q_(r, "ft"), "ok": t - w >= r - 1e-9,
           "margin": Q_(t - w - r, "ft")}
    if spillway_crest is not None:
        c = _v(spillway_crest, "ft")
        out.update(head_on_spillway=Q_(max(w - c, 0.0), "ft"), spillway_flowing=w > c,
                   crest_below_berm=Q_(t - c, "ft"), crest_above_wse=Q_(c - w, "ft"))
    return out


@strict(crest="ft", top_of_berm="ft", required_freeboard="ft", L="ft")
def spillway_capacity_at_freeboard(crest, top_of_berm, required_freeboard, L, C_us) -> dict:
    """Largest spillway discharge that keeps the required freeboard: head H = top - freeboard -
    crest, Q = C L H^1.5 (broad-crested / weir form, C in U.S. units). Also the head needed for a
    target Q can be obtained with spillway_head_for_Q."""
    H = _v(top_of_berm, "ft") - _v(required_freeboard, "ft") - _v(crest, "ft")
    if H <= 0:
        return {"H_available": Q_(H, "ft"), "Q_max": Q_(0.0, "cfs"), "ok": False}
    return {"H_available": Q_(H, "ft"), "Q_max": Q_(float(C_us) * _v(L, "ft") * H**1.5, "cfs"), "ok": True}


@strict(Q="cfs", L="ft")
def spillway_head_for_Q(Q, L, C_us) -> "Q_":
    """Head on a weir crest for discharge Q: H = (Q / (C L))^(2/3) (U.S. units)."""
    return Q_((_v(Q, "cfs") / (float(C_us) * _v(L, "ft"))) ** (2 / 3), "ft")
