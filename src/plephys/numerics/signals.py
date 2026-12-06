"""Time-series diagnostics for CFD runs: dominant frequency / period, residual-history analysis
(convergence, plateau, limit-cycle oscillation) and steady-vs-unsteady diagnosis.

Methods:
- Dominant frequency by FFT (linear detrend, Hann window, zero padding, parabolic interpolation of
  the spectral peak) and, independently, by the autocorrelation function (first maximum after the
  first zero crossing, parabolically interpolated). Agreement of the two is reported.
- Non-uniform samples (e.g. a log excerpt with gaps) are resampled linearly onto a uniform grid
  at the median spacing before analysis.
- A signal with no time base is analysed per SAMPLE: frequency in cycles per sample (per outer
  iteration for a steady solver) and period in samples. Multiply by a pseudo time step to get
  seconds.
- Steady vs unsteady: a residual that stops falling and oscillates at the frequency of a known
  physical instability (pool-fire puffing f = 1.5/sqrt(D), vortex shedding, ...) is the physics
  refusing a steady fixed point; the remedy is a transient (URANS/LES) solve, not more
  under-relaxation.
"""

from __future__ import annotations

import math

import numpy as np
import pint

from ..units import Q_, mag, strict
from ._series import series


def _uniform(tt, yy):
    d = np.diff(tt)
    if np.any(d <= 0):
        raise ValueError("time / iteration values must be strictly increasing")
    dt = float(np.median(d))
    if np.allclose(d, dt, rtol=1e-6, atol=0):
        return yy, dt, False
    grid = np.arange(tt[0], tt[-1] + 0.5 * dt, dt)
    return np.interp(grid, tt, yy), dt, True


def _parabolic(y, i):
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        if den != 0:
            return i + 0.5 * (a - c) / den
    return float(i)


def _fft_peak(y, dt, fmin, fmax, pad):
    n = y.size
    w = np.hanning(n)
    nfft = 1 << int(math.ceil(math.log2(n * pad)))
    spec = np.abs(np.fft.rfft(y * w, nfft))
    freqs = np.fft.rfftfreq(nfft, dt)
    ok = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(ok):
        return None, 0.0
    idx = np.nonzero(ok)[0]
    i = int(idx[np.argmax(spec[idx])])
    fi = _parabolic(np.log(spec + 1e-300), i)
    f = fi * freqs[1]
    strength = float(spec[i] / (np.median(spec[idx]) + 1e-300))
    return float(f), strength


def _acf_peak(y, dt):
    n = y.size
    y = y - y.mean()
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    F = np.fft.rfft(y, nfft)
    ac = np.fft.irfft(F * np.conj(F), nfft)[:n]
    if ac[0] <= 0:
        return None, 0.0
    ac = ac / ac[0]
    neg = np.nonzero(ac < 0)[0]
    if neg.size == 0:
        return None, 0.0
    j0 = int(neg[0])
    lim = max(j0 + 2, int(0.75 * n))
    seg = ac[j0:lim]
    if seg.size < 3:
        return None, 0.0
    k = int(np.argmax(seg)) + j0
    if ac[k] <= 0:
        return None, float(ac[k])
    lag = _parabolic(ac, k)
    return float(lag * dt), float(ac[k])


def _prep(y, t, dt, log):
    if isinstance(y, pint.Quantity):
        yy = np.asarray(y.magnitude, float)
    else:
        yy = np.asarray(y, float)
    if log:
        if np.any(yy <= 0):
            raise ValueError("log=True needs positive values (residuals)")
        yy = np.log10(yy)
    if t is not None:
        if isinstance(t, pint.Quantity) or (isinstance(t, (list, tuple)) and t and
                                            isinstance(t[0], (pint.Quantity, str))):
            tt, unit = series(t, "s", "t"), "s"
        else:
            tt, unit = np.asarray(t, float), "sample"  # iteration numbers
        if tt.shape != yy.shape:
            raise ValueError("t and y must have the same length")
        yy, step, resampled = _uniform(tt, yy)
        return yy, step, unit, resampled
    if dt is not None:
        return yy, mag(dt, "s"), "s", False
    return yy, 1.0, "sample", False


@strict(dt="s")
def dominant_frequency(y, dt=None, t=None, log=False, detrend="linear", fmin=None, fmax=None,
                       pad=8):
    """Dominant oscillation frequency and period of a sampled signal, by FFT and by
    autocorrelation (two independent estimates).

    y: values (floats or a quantity array). Time base: ``t`` (time quantity array, or plain
    iteration numbers), or uniform ``dt`` (quantity), or neither (per-sample). log=True analyses
    log10(y) (use for residual histories). detrend: "linear", "mean" or "none". fmin defaults to
    1.5 cycles per record (rejects trend leakage); fmax to Nyquist.
    Returns frequency/period from each method, their agreement (%), spectral peak strength
    (peak / median amplitude) and autocorrelation peak (periodicity strength, 1 = perfectly
    periodic), the units basis ("s" or "sample") and whether resampling was needed.
    """
    yy, step, unit, resampled = _prep(y, t, dt, log)
    n = yy.size
    if n < 16:
        raise ValueError("need at least 16 samples")
    x = np.arange(n, dtype=float)
    if detrend == "linear":
        yy = yy - np.polyval(np.polyfit(x, yy, 1), x)
    elif detrend == "mean":
        yy = yy - yy.mean()
    T = n * step
    lo = 1.5 / T if fmin is None else (mag(fmin, "Hz") if unit == "s" else float(fmin))
    hi = 0.5 / step if fmax is None else (mag(fmax, "Hz") if unit == "s" else float(fmax))
    f_fft, strength = _fft_peak(yy, step, lo, hi, pad)
    p_acf, rho = _acf_peak(yy, step)
    fu, pu = ("Hz", "s") if unit == "s" else ("1/sample", "sample")

    def fq(v):
        return None if v is None else (Q_(v, "Hz") if unit == "s" else v)

    def pq(v):
        return None if v is None else (Q_(v, "s") if unit == "s" else v)

    out = {"basis": unit, "n_samples": n, "sample_step": pq(step), "record_length": pq(T),
           "resampled": resampled,
           "frequency_fft": fq(f_fft), "period_fft": pq(None if not f_fft else 1 / f_fft),
           "spectral_peak_strength": strength,
           "period_acf": pq(p_acf), "frequency_acf": fq(None if not p_acf else 1 / p_acf),
           "acf_peak": rho, "units": {"frequency": fu, "period": pu}}
    if f_fft and p_acf:
        out["fft_acf_agreement_pct"] = 100 * abs(1 / f_fft - p_acf) / p_acf
    best = f_fft if f_fft else (1 / p_acf if p_acf else None)
    out["frequency"], out["period"] = fq(best), pq(None if not best else 1 / best)
    return out


def residual_history_analysis(residuals, iterations=None, tolerance=None, window=None,
                              plateau_decades=0.25):
    """Classify a solver residual history (initial residuals per iteration / time step).

    residuals: positive floats. iterations: matching iteration numbers or times (default
    0..N-1); gaps are allowed. tolerance: convergence target (e.g. 1e-5). window: trailing
    window (in iterations) for the plateau / oscillation tests, default max(50, 20 % of span).
    A plateau is declared when the least-squares trend over the window falls by less than
    ``plateau_decades`` orders of magnitude while the residual is still above tolerance. An
    oscillation is declared when the de-trended log10 residual in the window has an
    autocorrelation peak > 0.3 (its period is reported, in iterations).
    Status: converged / converging / stalled (plateau) / limit-cycle oscillation (plateau) /
    diverging. Also reports orders of magnitude dropped and the iteration where the plateau begins.
    """
    r = np.asarray(residuals, float)
    if r.size < 8 or np.any(r <= 0):
        raise ValueError("need >= 8 positive residual values")
    it = np.arange(r.size, dtype=float) if iterations is None else np.asarray(iterations, float)
    lr = np.log10(r)
    span = it[-1] - it[0]
    W = max(50.0, 0.2 * span) if window is None else float(window)
    m = it >= it[-1] - W
    if m.sum() < 6:
        m = np.zeros_like(m, bool)
        m[-6:] = True
    slope, icpt = np.polyfit(it[m], lr[m], 1)
    drop_in_window = -slope * (it[m][-1] - it[m][0])
    res = lr[m] - (slope * it[m] + icpt)
    band = (float(10 ** lr[m].min()), float(10 ** lr[m].max()))
    out = {"initial": float(r[0]), "final": float(r[-1]), "min": float(r.min()),
           "orders_dropped": float(lr[0] - lr[-1]), "max_orders_dropped": float(lr[0] - lr.min()),
           "window": W, "trend_decades_per_1000": float(-slope * 1000),
           "window_band": band}
    osc = None
    if m.sum() >= 16:
        try:
            osc = dominant_frequency(res, t=list(it[m]), detrend="mean")
        except ValueError:
            osc = None
    oscillating = bool(osc and osc["acf_peak"] > 0.3 and osc["period"])
    out["oscillating"] = oscillating
    if oscillating:
        out["oscillation_period_iterations"] = osc["period_acf"] or osc["period"]
        out["oscillation_period_fft_iterations"] = osc["period_fft"]
        out["oscillation_amplitude_decades"] = float(res.max() - res.min())
    converged = tolerance is not None and r[-1] <= float(tolerance)
    if converged:
        status = "converged"
    elif drop_in_window < -plateau_decades:
        status = "diverging"
    elif drop_in_window < plateau_decades:
        status = "limit-cycle oscillation (plateau)" if oscillating else "stalled (plateau)"
    else:
        status = "converging"
    out["status"] = status
    if tolerance is not None:
        out["tolerance"] = float(tolerance)
        out["orders_above_tolerance"] = float(lr[-1] - math.log10(float(tolerance)))
    if "plateau" in status:
        # earliest iteration after which the residual stays inside the window's band (widened
        # by half the plateau allowance)
        ceil = math.log10(band[1]) + plateau_decades / 2
        above = np.nonzero(lr > ceil)[0]
        start = int(above[-1] + 1) if above.size else 0
        out["plateau_start_iteration"] = float(it[min(start, it.size - 1)])
    return out


@strict(f_observed="Hz", period_observed="s", D="m", f_physical="Hz")
def steady_vs_unsteady(f_observed=None, period_observed=None, D=None, f_physical=None,
                       tolerance_pct=10.0, method="cetegen_ahmed"):
    """Is a stalled 'steady' solve really a physically unsteady flow?

    Observed: the dominant frequency (or period) of the residual / probe oscillation, in physical
    time (convert an iteration period with the solver's pseudo time step first).
    Physical reference: ``f_physical`` or the pool-fire puffing frequency from source diameter D
    (fire.plume.puffing_frequency, Cetegen & Ahmed f = 1.5/sqrt(D)).
    % difference = |f_obs - f_phys| / f_phys x 100 (period difference reported too).
    Within ``tolerance_pct`` -> the oscillation is the physical instability: no steady solution
    exists; run transient (LES/URANS) with time-step and averaging set from the period.
    """
    if f_observed is None and period_observed is None:
        raise ValueError("give f_observed or period_observed")
    fo = mag(f_observed, "Hz") if f_observed is not None else 1 / mag(period_observed, "s")
    if f_physical is None:
        if D is None:
            raise ValueError("give f_physical or source diameter D")
        from ..fire.plume import puffing_frequency
        fp = mag(puffing_frequency(D, method=method)["frequency"], "Hz")
    else:
        fp = mag(f_physical, "Hz")
    pct = 100 * abs(fo - fp) / fp
    ppct = 100 * abs(1 / fo - 1 / fp) / (1 / fp)
    match = pct <= float(tolerance_pct)
    verdict = ("observed oscillation matches the physical instability frequency: the flow is "
               "inherently unsteady, a steady (fixed-point) solution does not exist; switch to a "
               "transient solve and average over many periods" if match else
               "observed oscillation does not match the physical frequency within tolerance: "
               "likely numerical (relaxation / coupling / mesh); investigate before concluding")
    return {"f_observed": Q_(fo, "Hz"), "period_observed": Q_(1 / fo, "s"),
            "f_physical": Q_(fp, "Hz"), "period_physical": Q_(1 / fp, "s"),
            "difference_pct": pct, "period_difference_pct": ppct,
            "tolerance_pct": float(tolerance_pct), "physical_match": match, "verdict": verdict}


@strict(pseudo_dt="s")
def iterations_to_time(period_iterations, pseudo_dt):
    """Convert an oscillation period in solver iterations to time: T = N_iter x pseudo_dt
    (pseudo_dt = the time increment per iteration that the solver / probe object reports)."""
    T = float(period_iterations) * mag(pseudo_dt, "s")
    return {"period": Q_(T, "s"), "frequency": Q_(1 / T, "Hz")}
