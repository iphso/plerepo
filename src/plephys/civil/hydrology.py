"""Surface-water hydrology: rational method, time of concentration, IDF / depth-duration tables,
NRCS curve-number runoff, NRCS (SCS) unit hydrograph, design hyetographs, Green-Ampt infiltration.

Rainfall tables (NOAA Atlas 14, county criteria manuals) and coefficient tables (runoff C by land
use, CN by soil group) vary by jurisdiction and edition: they are PASSED IN by the caller from the
task's documents. Embedded only: the NRCS dimensionless unit hydrograph (NEH 630 ch. 16 Table
16-1, a stable published table) and the TR-55 velocity / sheet-flow constants.

Units: U.S. customary outputs (cfs, in, hr, ac). Dimensional inputs (lengths, depths, areas,
durations, intensities, discharges) MUST be pint quantities or strings with units ("2 ac",
"15 min"); bare numbers are refused (UnitsError) because their unit system is ambiguous.
Plain floats: runoff C, CN, Manning n, slopes (ft/ft, or *_percent), return periods (years),
fractions, PRF. Exception: area weights in composite_C / composite_CN may all be bare numbers in
one common unit (only their ratios matter).

References
- Rational method: ASCE MOP 77 / WEF FD-20 (1992) ch. 5; FHWA HEC-22 sec. 3.2 (Q = C_f C i A;
  C_f = 1.0 / 1.1 / 1.2 / 1.25 for <=10, 25, 50, 100-yr; C C_f <= 1).
- NRCS TR-55 (1986) ch. 2 (CN runoff eqs. 2-1..2-4), ch. 3 (Tc: eqs. 3-3 sheet flow, 3-1 and
  App. F shallow concentrated, 3-4 channel); NEH 630 ch. 15 (lag method eq. 15-4) and ch. 16
  (unit hydrograph, q_p = 484 A Q / T_p, T_p = D/2 + L).
- Kirpich, Z.P. (1940) Civil Eng. 10(6): t_c = 0.0078 L^0.77 S^-0.385 (min, L in ft).
- FAA (AC 150/5320-5D) overland: t_c = 1.8 (1.1 - C) L^0.5 / S^(1/3) (min, L ft, S percent).
- Kinematic wave overland (Ragan & Duru 1972): t_c = 0.94 L^0.6 n^0.6 / (i^0.4 S^0.3) (min).
- Chow, Maidment & Mays (1988) *Applied Hydrology* sec. 4.3 (Green-Ampt), 14.4 (alternating block).
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ..units import Q_, mag, require, require_mag, strict

ACRE_IN_PER_HR_CFS = 43560 / 12 / 3600  # 1 ac-in/hr = 1.00833 cfs


def _v(x, unit):
    """Magnitude in `unit`; dimensional inputs must be pint quantities (no silent unit guess)."""
    if not hasattr(x, "units"):
        raise TypeError(f"pass a pint quantity (expected units compatible with {unit!r}), got {x!r}")
    return mag(x, unit)


def _weights(xs, unit, name):
    """Area weights: all quantities (any area unit) or all bare numbers in one common unit (only
    the ratios matter, so that is unambiguous). Mixing the two raises."""
    xs = list(xs)
    has = [hasattr(x, "units") or isinstance(x, str) for x in xs]
    if any(has) and not all(has):
        raise ValueError(f"{name}: give every area with units or every area as a bare number "
                         "in one common unit; not a mix")
    if all(has) and xs:
        return [mag(x, unit) for x in require(xs, unit, name)]
    return [float(x) for x in xs]


# ---------------------------------------------------------------------------------------------
# Rational method
# ---------------------------------------------------------------------------------------------

def composite_C(areas, Cs) -> float:  # noqa: N802
    """Area-weighted runoff coefficient sum(C_i A_i)/sum(A_i)."""
    a = _weights(areas, "acre", "areas")
    if len(a) != len(Cs) or sum(a) <= 0:
        raise ValueError("areas and Cs must have equal length and positive total area")
    return sum(ai * float(c) for ai, c in zip(a, Cs)) / sum(a)


def rational_frequency_factor(return_period_yr: float) -> float:
    """Antecedent-precipitation factor C_f (ASCE MOP 77 / HEC-22 Table 3-1): 1.0 for <= 10-yr,
    1.1 for 25-yr, 1.2 for 50-yr, 1.25 for 100-yr. Use the local manual's value if it differs."""
    T = float(return_period_yr)
    if T <= 10:
        return 1.0
    for t, f in ((25, 1.1), (50, 1.2), (100, 1.25)):
        if T <= t:
            return f
    raise ValueError("C_f tabulated only up to 100-yr")


@strict(i="inch/hour", A="acre")
def rational_peak(C, i, A, Cf=1.0, exact_units=False) -> dict:
    """Rational peak Q = C_f C i A. Conventional U.S. practice takes 1 ac-in/hr = 1 cfs
    (exact factor 1.008); set exact_units=True for the true conversion. C_f C is capped at 1.0.
    i in intensity units (in/hr), A in area units (ac). Valid for small urban basins
    (typically < 200 ac; check the local manual's limit)."""
    CC = min(float(C) * float(Cf), 1.0)
    ii, aa = _v(i, "inch/hour"), _v(A, "acre")
    k = ACRE_IN_PER_HR_CFS if exact_units else 1.0
    return {"Q": Q_(CC * ii * aa * k, "cfs"), "C_eff": CC, "capped": float(C) * float(Cf) > 1.0,
            "Q_exact_units": Q_(CC * ii * aa * ACRE_IN_PER_HR_CFS, "cfs")}


@strict(Q_peak="cfs", Tc="minute", storm_duration="minute", dt="minute")
def modified_rational_hydrograph(Q_peak, Tc, storm_duration=None, dt=None) -> dict:
    """Modified rational (trapezoidal) hydrograph: rise over Tc, plateau to storm duration d,
    fall over Tc (d = Tc gives the triangular rational hydrograph, base 2 Tc). Volume = Q (d)."""
    Qp, tc = _v(Q_peak, "cfs"), _v(Tc, "minute")
    d = _v(storm_duration, "minute") if storm_duration is not None else tc
    if d < tc:
        raise ValueError("storm duration shorter than Tc: peak would be C i A * d/Tc; not handled")
    step = _v(dt, "minute") if dt is not None else tc / 20
    t = np.arange(0, d + tc + step / 2, step)
    Qt = np.interp(t, [0, tc, d, d + tc], [0, Qp, Qp, 0])
    return {"t": Q_(t, "minute"), "Q": Q_(Qt, "cfs"), "volume": Q_(Qp * d * 60, "ft**3").to("acre*ft")}


# ---------------------------------------------------------------------------------------------
# Time of concentration
# ---------------------------------------------------------------------------------------------

@strict(L="ft")
def tc_kirpich(L, S) -> "Q_":
    """Kirpich (1940): t_c = 0.0078 L^0.77 S^-0.385 minutes, L = flow length (ft), S = average
    slope (ft/ft). Developed for small rural Tennessee basins (1-112 ac, 3-10 % slope);
    multiply by 0.4 (concrete/asphalt overland) or 0.2 (concrete channels) per common practice."""
    Lf, s = _v(L, "ft"), float(S)
    if s <= 0 or Lf <= 0:
        raise ValueError("L and S must be positive")
    return Q_(0.0078 * Lf**0.77 * s**-0.385, "minute")


@strict(L="ft")
def tc_faa(C, L, S_percent) -> "Q_":
    """FAA overland flow: t_c = 1.8 (1.1 - C) L^0.5 / S^(1/3) minutes, L ft, S in PERCENT."""
    return Q_(1.8 * (1.1 - float(C)) * _v(L, "ft") ** 0.5 / float(S_percent) ** (1 / 3), "minute")


@strict(L="ft", i="inch/hour")
def tc_kinematic_wave(L, n, S, i) -> "Q_":
    """Kinematic-wave overland flow (Ragan & Duru 1972): t_c = 0.94 L^0.6 n^0.6 / (i^0.4 S^0.3)
    minutes, L ft, i in/hr, S ft/ft. i depends on t_c: iterate with tc_kinematic_wave_iterate."""
    return Q_(0.94 * _v(L, "ft") ** 0.6 * float(n) ** 0.6 / (_v(i, "inch/hour") ** 0.4 * float(S) ** 0.3),
              "minute")


@strict(L="ft")
def tc_kinematic_wave_iterate(L, n, S, idf: "IDF", return_period, tol_min=1e-6) -> dict:
    """Solve t_c = KW(i(t_c)) with i from the IDF table (fixed point via brentq)."""
    def f(t):
        i = idf.intensity(Q_(t, "minute"), return_period)
        return tc_kinematic_wave(L, n, S, i).m - t
    lo, hi = idf.d_min, idf.d_max
    if f(lo) < 0:
        raise ValueError("t_c below the shortest tabulated duration")
    if f(hi) > 0:
        raise ValueError("t_c beyond the longest tabulated duration")
    t = brentq(f, lo, hi, xtol=tol_min)
    return {"Tc": Q_(t, "minute"), "i": idf.intensity(Q_(t, "minute"), return_period)}


@strict(L="ft", P2="inch")
def tt_sheet_flow(n, L, P2, s) -> "Q_":
    """TR-55 eq. 3-3 sheet flow: T_t = 0.007 (n L)^0.8 / (P2^0.5 s^0.4) hours; n = sheet-flow
    Manning n (TR-55 Table 3-1), L ft (<= 100 ft per TR-55 2nd ed.; up to 300 ft in some manuals),
    P2 = 2-yr 24-hr rainfall in inches, s land slope ft/ft."""
    Lf = _v(L, "ft")
    if Lf > 300:
        raise ValueError("sheet flow length > 300 ft is outside every published TR-55 limit")
    return Q_(0.007 * (float(n) * Lf) ** 0.8 / (_v(P2, "inch") ** 0.5 * float(s) ** 0.4), "hour")


@strict(L="ft")
def tt_shallow_concentrated(L, s, surface="unpaved") -> dict:
    """TR-55 Fig. 3-1 / App. F: V = 16.1345 s^0.5 (unpaved), 20.3282 s^0.5 (paved) ft/s;
    T_t = L / (3600 V) hr."""
    k = {"unpaved": 16.1345, "paved": 20.3282}[surface]
    V = k * float(s) ** 0.5
    return {"V": Q_(V, "ft/s"), "Tt": Q_(_v(L, "ft") / V / 3600, "hour")}


@strict(L="ft", A="ft**2", P="ft")
def tt_channel(L, A, P, s, n) -> dict:
    """TR-55 eq. 3-4 open-channel travel time: V = 1.49 r^(2/3) s^(1/2) / n (bankfull r = A/P)."""
    r = _v(A, "ft**2") / _v(P, "ft")
    V = 1.49 * r ** (2 / 3) * float(s) ** 0.5 / float(n)
    return {"V": Q_(V, "ft/s"), "Tt": Q_(_v(L, "ft") / V / 3600, "hour")}


def tc_tr55(segments: list[dict]) -> dict:
    """TR-55 segmental Tc = sum of travel times. Each segment dict has 'type' in
    {'sheet','shallow','channel'} and the arguments of the matching tt_* function."""
    out, total = [], 0.0
    for sgm in segments:
        kw = {k: v for k, v in sgm.items() if k != "type"}
        typ = sgm["type"]
        if typ == "sheet":
            tt = tt_sheet_flow(**kw)
            out.append({"type": typ, "Tt": tt})
        else:
            r = (tt_shallow_concentrated if typ == "shallow" else tt_channel)(**kw)
            tt = r["Tt"]
            out.append({"type": typ, **r})
        total += tt.to("hour").m
    return {"Tc": Q_(total, "hour"), "segments": out}


@strict(l="ft")
def nrcs_lag(l, CN, Y_percent) -> dict:  # noqa: E741
    """NEH 630 ch. 15 eq. 15-4: L = l^0.8 (S+1)^0.7 / (1900 Y^0.5) hours, l = hydraulic length
    (ft), S = 1000/CN - 10, Y = average watershed slope (percent). T_c = L / 0.6.
    Calibrated for 1-2000 ac basins; CN 50-95."""
    lf, cn, y = _v(l, "ft"), float(CN), float(Y_percent)
    if not 50 <= cn <= 95:
        raise ValueError("lag equation calibrated for CN 50-95")
    S = 1000 / cn - 10
    lag = lf**0.8 * (S + 1) ** 0.7 / (1900 * y**0.5)
    return {"lag": Q_(lag, "hour"), "Tc": Q_(lag / 0.6, "hour")}


# ---------------------------------------------------------------------------------------------
# IDF / depth-duration-frequency tables
# ---------------------------------------------------------------------------------------------

@dataclass
class IDF:
    """Precipitation frequency table (NOAA Atlas 14 PDS style, or a county depth-duration table).

    durations: list of time quantities; depths: {return_period_years: [depth per duration]} as
    length quantities (e.g. Q_([0.5, 0.7], "inch") or ["0.5 in", ...]); bare numbers are refused.
    Pass intensities instead with ``kind='intensity'`` (e.g. in/hr).
    Interpolation:
      * 'loglog' (default): log depth vs log duration - the standard practice for DDF tables
        (NOAA Atlas 14 vol. 1-11 sec. 4.8; HEC-HMS frequency storm),
      * 'linear': linear depth vs duration (some county manuals),
    and between return periods on log(T) - log(depth). No extrapolation (ValueError)."""

    durations: list
    depths: dict
    kind: str = "depth"
    method: str = "loglog"

    def __post_init__(self):
        self._d = np.array([mag(d, "minute") for d in _seq(self.durations, "minute", "durations")],
                           float)
        if np.any(np.diff(self._d) <= 0):
            raise ValueError("durations must increase")
        self._P = {}
        for T, vals in self.depths.items():
            if len(vals) != len(self._d):
                raise ValueError(f"T={T}: {len(vals)} values for {len(self._d)} durations")
            if self.kind == "intensity":
                arr = np.array([mag(v, "inch/hour") for v in _seq(vals, "inch/hour", f"depths[{T}]")])
                arr = arr * self._d / 60
            else:
                arr = np.array([mag(v, "inch") for v in _seq(vals, "inch", f"depths[{T}]")], float)
            self._P[float(T)] = arr
        self.d_min, self.d_max = float(self._d[0]), float(self._d[-1])
        self._T = sorted(self._P)

    def _depth_T(self, d, T):
        P = self._P[T]
        if d < self.d_min * (1 - 1e-12) or d > self.d_max * (1 + 1e-12):
            raise ValueError(f"duration {d} min outside table {self.d_min}-{self.d_max} min")
        j = min(max(bisect.bisect_left(self._d, d), 1), len(self._d) - 1)
        d0, d1, p0, p1 = self._d[j - 1], self._d[j], P[j - 1], P[j]
        if self.method == "linear":
            return p0 + (p1 - p0) * (d - d0) / (d1 - d0)
        return math.exp(math.log(p0) + (math.log(p1) - math.log(p0)) * (math.log(d) - math.log(d0))
                        / (math.log(d1) - math.log(d0)))

    def depth(self, duration, return_period) -> "Q_":
        d, T = require_mag(duration, "minute", "duration"), float(return_period)
        if T in self._P:
            return Q_(self._depth_T(d, T), "inch")
        if T < self._T[0] or T > self._T[-1]:
            raise ValueError(f"return period {T} outside table {self._T[0]}-{self._T[-1]}")
        j = bisect.bisect_left(self._T, T)
        T0, T1 = self._T[j - 1], self._T[j]
        p0, p1 = self._depth_T(d, T0), self._depth_T(d, T1)
        f = (math.log(T) - math.log(T0)) / (math.log(T1) - math.log(T0))
        return Q_(math.exp(math.log(p0) + f * (math.log(p1) - math.log(p0))), "inch")

    def intensity(self, duration, return_period) -> "Q_":
        d = require_mag(duration, "minute", "duration")
        return Q_(self.depth(duration, return_period).m / (d / 60), "inch/hour")


@strict(duration="minute", dt="minute")
def alternating_block_hyetograph(idf: IDF, return_period, duration, dt) -> dict:
    """Alternating-block design storm (Chow, Maidment & Mays 1988 sec. 14.4.1): incremental
    depths from the DDF curve at dt, 2dt, ..., arranged with the largest block at the centre and
    the rest alternating right/left. Total equals the table depth for the full duration."""
    D, h = _v(duration, "minute"), _v(dt, "minute")
    n = int(round(D / h))
    if abs(n * h - D) > 1e-9 * D:
        raise ValueError("duration must be a multiple of dt")
    cum = np.array([idf.depth(Q_(k * h, "minute"), return_period).m for k in range(1, n + 1)])
    inc = np.diff(np.concatenate([[0.0], cum]))
    order = np.argsort(-inc, kind="stable")
    blocks = np.zeros(n)
    centre = (n - 1) // 2
    for rank, k in enumerate(order):
        off = (rank + 1) // 2
        pos = centre + off if rank % 2 == 1 else centre - off
        if rank == 0:
            pos = centre
        pos = min(max(pos, 0), n - 1)
        while blocks[pos] != 0:  # edge overflow: fill the next free slot
            pos = (pos + 1) % n
        blocks[pos] = inc[k]
    t = np.arange(1, n + 1) * h
    return {"t_end": Q_(t, "minute"), "depth_increment": Q_(blocks, "inch"),
            "cumulative": Q_(np.cumsum(blocks), "inch"), "total": Q_(blocks.sum(), "inch")}


# ---------------------------------------------------------------------------------------------
# NRCS curve number
# ---------------------------------------------------------------------------------------------

def _seq(xs, unit, name):
    """A sequence of quantities: a pint array quantity or a list of scalars (each with units)."""
    if hasattr(xs, "units"):
        return list(np.atleast_1d(require(xs, unit, name)))
    return require(list(xs), unit, name)


def composite_CN(areas, CNs) -> float:  # noqa: N802
    """Area-weighted CN (TR-55 Worksheet 2). Note: weighting runoff depths per sub-area is more
    exact for widely differing CNs (TR-55 ch. 2 'Limitations')."""
    a = _weights(areas, "acre", "areas")
    return sum(ai * float(c) for ai, c in zip(a, CNs)) / sum(a)


def cn_connected_impervious(CN_pervious, impervious_fraction, CN_impervious=98.0) -> float:
    """TR-55 Fig. 2-3 equation: CN_c = CN_p + P_imp (98 - CN_p) for connected impervious area."""
    p = float(impervious_fraction)
    return float(CN_pervious) + p * (float(CN_impervious) - float(CN_pervious))


@strict(P="inch")
def cn_runoff(P, CN, Ia_ratio=0.2) -> dict:
    """NRCS runoff depth (TR-55 eqs. 2-1..2-4): S = 1000/CN - 10 (in), Ia = lambda S,
    Q = (P - Ia)^2 / (P - Ia + S) for P > Ia, else 0. lambda = 0.2 is the TR-55 standard
    (0.05 per Hawkins et al. 2002 requires the CN to be converted: S_0.05 = 1.33 S_0.2^1.15)."""
    Pin, cn = _v(P, "inch"), float(CN)
    if not 0 < cn <= 100:
        raise ValueError("CN must be in (0, 100]")
    S = 1000 / cn - 10
    if Ia_ratio != 0.2:
        S = 1.33 * S**1.15 if abs(Ia_ratio - 0.05) < 1e-12 else S
    Ia = float(Ia_ratio) * S
    Qd = (Pin - Ia) ** 2 / (Pin - Ia + S) if Pin > Ia else 0.0
    return {"Q": Q_(Qd, "inch"), "S": Q_(S, "inch"), "Ia": Q_(Ia, "inch"),
            "Ia_over_P": Ia / Pin if Pin > 0 else math.inf}


def cn_incremental_runoff(cum_P, CN, Ia_ratio=0.2) -> "Q_":
    """Incremental excess per time step from a cumulative-rainfall series (TR-20 / HEC-HMS SCS
    loss): Q(P_t) differenced."""
    Ps = [mag(p, "inch") for p in _seq(cum_P, "inch", "cum_P")]
    Qc = np.array([cn_runoff(Q_(p, "inch"), CN, Ia_ratio)["Q"].m for p in Ps])
    return Q_(np.diff(np.concatenate([[0.0], Qc])), "inch")


# ---------------------------------------------------------------------------------------------
# NRCS unit hydrograph
# ---------------------------------------------------------------------------------------------

# NEH 630 ch. 16 Table 16-1, NRCS dimensionless curvilinear unit hydrograph (PRF 484).
_DUH_T = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8,
          1.9, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0]
_DUH_Q = [0.000, 0.030, 0.100, 0.190, 0.310, 0.470, 0.660, 0.820, 0.930, 0.990, 1.000, 0.990, 0.930,
          0.860, 0.780, 0.680, 0.560, 0.460, 0.390, 0.330, 0.280, 0.207, 0.147, 0.107, 0.077, 0.055,
          0.040, 0.029, 0.021, 0.015, 0.011, 0.005, 0.000]


@strict(A="mile**2", Tc="hour", dt="hour")
def nrcs_unit_hydrograph(A, Tc, dt, PRF=484.0, shape="curvilinear", normalize=True) -> dict:
    """NRCS unit hydrograph for 1 inch of runoff (NEH 630 ch. 16):
    lag L = 0.6 Tc, T_p = dt/2 + L, q_p = PRF A Q / T_p (cfs; A mi^2, Q = 1 in, T_p hr);
    dt should be <= 0.29 T_p (NEH 630 eq. 16-?: D ~ 0.133 Tc).
    shape 'curvilinear' (Table 16-1) or 'triangular' (T_b = 2.67 T_p for PRF 484).
    normalize=True rescales the sampled ordinates so the UH volume is exactly 1 inch over A
    (the tabulated curve integrates to ~1.00 within table rounding)."""
    Ami = _v(A, "mile**2")
    tc, h = _v(Tc, "hour"), _v(dt, "hour")
    Tp = h / 2 + 0.6 * tc
    if h > 0.29 * Tp * 1.0001:
        raise ValueError(f"dt = {h:.4g} h too coarse; NEH 630 limits dt <= 0.29 T_p = {0.29 * Tp:.4g} h")
    qp = float(PRF) * Ami / Tp
    if shape == "triangular":
        Tb = Tp * (1 + 1.67 * 484.0 / float(PRF))
        t = np.arange(0, Tb + h, h)
        u = np.interp(t, [0, Tp, Tb], [0, qp, 0])
    else:
        t = np.arange(0, 5 * Tp + h, h)
        u = qp * np.interp(t / Tp, _DUH_T, _DUH_Q)
    vol_target = Ami * 5280**2 / 12  # ft^3 of 1 in over A
    vol = np.trapezoid(u, dx=h * 3600)
    if normalize:
        u = u * vol_target / vol
    return {"t": Q_(t, "hour"), "U": Q_(u, "cfs"), "q_p": Q_(qp, "cfs"), "T_p": Q_(Tp, "hour"),
            "volume_ratio_raw": vol / vol_target}


def convolve_hydrograph(excess_increments, uh: dict, baseflow=0.0) -> dict:
    """Discrete convolution Q_n = sum P_m U_{n-m+1} of incremental excess (depths per dt, on the
    UH's dt, with units) with a 1-inch unit hydrograph (Chow, Maidment & Mays sec. 7.2).
    baseflow: a discharge with units (bare 0 allowed)."""
    P = np.array([mag(p, "inch") for p in _seq(excess_increments, "inch", "excess_increments")])
    base = require_mag(baseflow, "cfs", "baseflow")
    U = uh["U"].to("cfs").m
    h = float(uh["t"][1].to("hour").m - uh["t"][0].to("hour").m)
    Qn = np.convolve(P, U) + base
    t = np.arange(len(Qn)) * h
    ip = int(np.argmax(Qn))
    return {"t": Q_(t, "hour"), "Q": Q_(Qn, "cfs"), "Q_peak": Q_(Qn[ip], "cfs"), "t_peak": Q_(t[ip], "hour"),
            "volume": Q_(np.trapezoid(Qn - base, dx=h * 3600), "ft**3").to("acre*ft")}


def hydrograph_volume(t, Qt) -> "Q_":
    """Trapezoidal integral of a hydrograph."""
    tt = np.array([mag(x, "s") for x in _seq(t, "s", "t")])
    qq = np.array([mag(x, "ft**3/s") for x in _seq(Qt, "ft**3/s", "Qt")])
    return Q_(np.trapezoid(qq, tt), "ft**3").to("acre*ft")


# ---------------------------------------------------------------------------------------------
# Green-Ampt
# ---------------------------------------------------------------------------------------------

@strict(t="hour", K="cm/hour", psi="cm")
def green_ampt_cumulative(t, K, psi, dtheta) -> dict:
    """Cumulative infiltration under ponded conditions from t = 0 (Chow et al. 1988 eq. 4.3.6):
    F - psi dtheta ln(1 + F/(psi dtheta)) = K t; f = K (psi dtheta / F + 1).
    K = saturated hydraulic conductivity, psi = wetting-front suction head, dtheta = moisture
    deficit (theta_s - theta_i). Inputs as pint quantities."""
    tt, Kc, ps = _v(t, "hour"), _v(K, "cm/hour"), _v(psi, "cm")
    pd = ps * float(dtheta)
    if tt <= 0:
        return {"F": Q_(0.0, "cm"), "f": Q_(math.inf, "cm/hour")}
    F = brentq(lambda F: F - pd * math.log1p(F / pd) - Kc * tt, 1e-12, Kc * tt + 10 * pd + 10, xtol=1e-12)
    return {"F": Q_(F, "cm"), "f": Q_(Kc * (pd / F + 1), "cm/hour")}
