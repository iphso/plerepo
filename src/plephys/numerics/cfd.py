"""CFD time-step and run-planning numerics.

- Courant (CFL) number Co = dt sum_i |u_i| / dx_i (Courant, Friedrichs & Lewy 1928; the OpenFOAM
  cell Courant number is 0.5 dt sum_faces |phi_f| / V, which equals this on a uniform hex mesh).
  Explicit schemes need Co <= 1; LES practice (FDS default 0.8-1.0, OpenFOAM maxCo 0.5-0.9).
- von Neumann (diffusion) number VN = alpha dt sum_i 1/dx_i^2; explicit FTCS diffusion is stable
  for VN <= 1/2 (Fourier/von Neumann analysis; FDS User Guide uses the same VN <= 0.5 bound with
  alpha = max(nu, D, k/(rho cp))).
- Sampling plan for a periodic flow: write interval <= period / samples_per_period (Nyquist needs
  > 2; >= 10-20 for a clean spectrum), averaging window = n_cycles x period after start-up, and the
  frequency resolution of an FFT = 1 / window.
- Wall-clock projection = (simulated time / dt) x wall time per step, or from a measured rate.
"""

from __future__ import annotations

from ..units import Q_, mag, q, strict


def _list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


@strict(velocity="m/s", dt="s", dx="m")
def courant_number(velocity, dt, dx):
    """Co = dt sum_i |u_i| / dx_i. velocity and dx: a quantity each (1-D / speed and cell size) or
    lists of components and spacings (same length, or one dx for all components). dt time."""
    us, dxs = _list(velocity), _list(dx)
    if len(dxs) == 1:
        dxs = dxs * len(us)
    if len(dxs) != len(us):
        raise ValueError("dx must be one value or one per velocity component")
    return mag(dt, "s") * sum(abs(mag(u, "m/s")) / mag(d, "m") for u, d in zip(us, dxs))


@strict(velocity="m/s", dx="m")
def max_time_step_cfl(velocity, dx, co_max=1.0):
    """Largest dt with Co <= co_max: dt = co_max / sum_i(|u_i| / dx_i)."""
    co1 = courant_number(velocity, Q_(1, "s"), dx)
    return Q_(float(co_max) / co1, "s")


@strict(alpha="m**2/s", dt="s", dx="m")
def von_neumann_number(alpha, dt, dx, ndim=None):
    """VN = alpha dt sum_i 1/dx_i^2 (dx a length or list of lengths; with a single dx and ndim
    given, the sum is ndim/dx^2). Explicit diffusion is stable for VN <= 0.5."""
    dxs = _list(dx)
    if len(dxs) == 1 and ndim:
        dxs = dxs * int(ndim)
    s = sum(1 / mag(d, "m") ** 2 for d in dxs)
    return mag(alpha, "m**2/s") * mag(dt, "s") * s


@strict(alpha="m**2/s", dx="m")
def max_time_step_diffusion(alpha, dx, ndim=None, vn_max=0.5):
    """Largest explicit diffusion time step: dt = vn_max / (alpha sum_i 1/dx_i^2)."""
    vn1 = von_neumann_number(alpha, Q_(1, "s"), dx, ndim)
    return Q_(float(vn_max) / vn1, "s")


@strict(frequency="Hz", t_startup="s")
def sampling_plan(frequency, samples_per_period=20, n_cycles=10, t_startup=Q_(0, "s")):
    """Write/sampling interval and run length to resolve a periodic flow of frequency f.

    write interval <= 1 / (f x samples_per_period); minimum end time = t_startup +
    n_cycles / f; FFT frequency resolution = f / n_cycles. Nyquist limit 1/(2 f) reported for
    reference. The number of samples per period and cycles are project choices (inputs)."""
    f = mag(frequency, "Hz")
    P = 1 / f
    t0 = mag(t_startup, "s")
    return {"period": Q_(P, "s"), "max_write_interval": Q_(P / samples_per_period, "s"),
            "nyquist_interval": Q_(P / 2, "s"),
            "averaging_window": Q_(n_cycles * P, "s"),
            "min_end_time": Q_(t0 + n_cycles * P, "s"),
            "frequency_resolution": Q_(f / n_cycles, "Hz")}


def _hm(seconds):
    h = int(seconds // 3600)
    m = int(round((seconds - 3600 * h) / 60))
    if m == 60:
        h, m = h + 1, 0
    return f"{h} h {m:02d} min"


@strict(end_time="s", dt="s", wall_per_step="s", t_start="s")
def wall_clock_projection(end_time, dt, wall_per_step=None, cell_steps_per_core_second=None,
                          cells=None, cores=None, t_start=Q_(0, "s"), n_cases=1):
    """Projected solver wall clock: steps = (end_time - t_start)/dt;
    wall = steps x wall_per_step, or steps x cells / (cell_steps_per_core_second x cores).
    Returns steps, wall clock per case and for n_cases, also as an 'h min' string."""
    steps = (mag(end_time, "s") - mag(t_start, "s")) / mag(dt, "s")
    if wall_per_step is not None:
        w = steps * mag(wall_per_step, "s")
    elif None not in (cell_steps_per_core_second, cells, cores):
        w = steps * float(cells) / (float(cell_steps_per_core_second) * float(cores))
    else:
        raise ValueError("give wall_per_step, or cell_steps_per_core_second + cells + cores")
    return {"steps": steps, "wall_clock": Q_(w, "s").to("hour"), "wall_clock_hm": _hm(w),
            "total_wall_clock": Q_(w * n_cases, "s").to("hour"), "total_hm": _hm(w * n_cases)}


@strict(dx="m", velocity="m/s")
def courant_time_step(dx, velocity, co=1.0):
    """dt = Co dx / |u| (single direction)."""
    return Q_(float(co) * mag(dx, "m") / abs(mag(velocity, "m/s")), "s")


@strict(L="m", U="m/s")
def flow_through_time(L, U):
    """Domain flow-through time L/U (start-up transients typically need 1-3 flow-throughs)."""
    return (q(L) / q(U)).to("s")


def duration_hm(t):
    """Format a time quantity as 'H h MM min' (rounded to the nearest minute)."""
    return _hm(mag(t, "s"))

