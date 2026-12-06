"""Fire plume physics: length scales, flame height, plume centreline correlations, puffing.

Sources (equation numbers refer to the SFPE Handbook of Fire Protection Engineering, 5th ed.,
Ch. 13 "Fire Plumes, Flame Height, and Air Entrainment" (Heskestad) unless noted):
- D* = (Q / (rho_inf cp T_inf sqrt(g)))^(2/5): FDS User Guide (NIST SP 1019), "Mesh resolution";
  the plume resolution index D*/dx is the number of cells spanning D*. FDS / NUREG-1824
  validation used D*/dx = 4 (coarse), 10 (moderate), 16 (fine). Firm standards often set their
  own band; pass it as ``band``.
- Heskestad flame height L = 0.235 Q^(2/5) - 1.02 D (Q kW, D m) and nondimensional
  L/D = 3.7 Q*^(2/5) - 1.02.
- Heskestad plume: virtual origin z0 = 0.083 Q^(2/5) - 1.02 D;
  dT0 = 9.1 (T_inf / (g cp^2 rho^2))^(1/3) Qc^(2/3) (z - z0)^(-5/3);
  u0 = 3.4 (g / (cp T_inf rho))^(1/3) Qc^(1/3) (z - z0)^(-1/3)   (valid above the mean flame
  height; at standard ambient these reduce to dT0 = 25 Qc^(2/3)(z-z0)^(-5/3) and
  u0 = 1.03 Qc^(1/3) (z-z0)^(-1/3), Qc in kW).
- McCaffrey (1979) NBSIR 79-1910 three-region centreline correlation.
- Thomas (1963) flame height for wood cribs/pools: L/D = 42 (m'' / (rho_inf sqrt(g D)))^0.61.
- Puffing: Cetegen & Ahmed (1993) Combust. Flame 93:157, f = 1.5 D^(-1/2) (Hz, D m), D = 0.03 to
  ~50 m. Equivalent Strouhal-Froude form f = C sqrt(g/D) with C = 0.48 (Xia et al. 2018,
  arXiv:1803.10400; Byram & Nelson (1970) scaling; Pagni (1990) Appl. Mech. Rev. reviewed the
  same D^(-1/2) law). Period = 1/f.
- Babrauskas pool burning rate m'' = m''_inf (1 - exp(-k beta D)) (SFPE Handbook Ch. 26).
"""

from __future__ import annotations

import math

import numpy as np

from ..units import Q_, mag, q, strict

AMBIENT = {"rho": Q_(1.204, "kg/m**3"), "cp": Q_(1.005, "kJ/(kg*K)"), "T": Q_(293.15, "K"),
           "g": Q_(9.80665, "m/s**2")}

R_UNIVERSAL = 8.314462618  # J/(mol K)
M_AIR = 0.0289647          # kg/mol, dry air (ICAO / US Standard Atmosphere 1976)
P_STD = 101325.0           # Pa


# ---------------------------------------------------------------- ambient
@strict(p="Pa", T="K")
def air_density(p=Q_(101325, "Pa"), T=Q_(293.15, "K"), M=Q_(28.9647, "g/mol")):
    """Ideal-gas air density rho = p M / (R T).

    p absolute pressure, T absolute (or degC/degF, converted) temperature, M molar mass (dry air
    28.9647 g/mol). Humidity lowers rho by < 1 % below 40 degC and is ignored; for moist air pass
    the mixture molar mass. Example: 101325 Pa, 20 degC -> 1.204 kg/m^3.
    """
    rho = mag(p, "Pa") * mag(M, "kg/mol") / (R_UNIVERSAL * mag(T, "K"))
    return Q_(rho, "kg/m**3")


@strict(z="m")
def standard_atmosphere_pressure(z):
    """ICAO / US Standard Atmosphere 1976 pressure at geopotential altitude z (troposphere,
    z < 11 km): p = 101325 (1 - 2.25577e-5 z)^5.25588 Pa (z in m). 1000 m -> 89 875 Pa."""
    zm = mag(z, "m")
    if not -500 <= zm <= 11000:
        raise ValueError("troposphere formula valid for -500 m <= z <= 11 000 m")
    return Q_(P_STD * (1 - 2.25577e-5 * zm) ** 5.25588, "Pa")


# ---------------------------------------------------------------- length scales / resolution
@strict(Q="W", rho="kg/m**3", cp="J/(kg*K)", T="K", g="m/s**2")
def d_star(Q, rho=AMBIENT["rho"], cp=AMBIENT["cp"], T=AMBIENT["T"], g=AMBIENT["g"]):
    """Characteristic fire diameter D* = (Q / (rho_inf cp T_inf sqrt(g)))^(2/5)  (FDS User Guide).

    Q total heat release rate; ambient defaults 1.204 kg/m^3, 1.005 kJ/(kg K), 293.15 K, g0.
    Note rho_inf T_inf = p M / R for an ideal gas, so with a CONSISTENT density D* depends on
    ambient pressure (site elevation), not on temperature; using sea-level 1.204 kg/m^3 with a hot
    site temperature double-counts. 1 MW -> 0.959 m (default ambient).
    """
    x = mag(Q, "W") / (mag(rho, "kg/m**3") * mag(cp, "J/(kg*K)") * mag(T, "K")
                       * mag(g, "m/s**2") ** 0.5)
    return Q_(x ** 0.4, "m")


@strict(Q="W", T="K", p="Pa", elevation="m", cp="J/(kg*K)")
def d_star_site(Q, T, p=None, elevation=None, cp=AMBIENT["cp"]):
    """D* with the ambient density computed from site conditions (rho = p M / R T).

    Give p (absolute) or elevation (standard atmosphere); neither -> 101 325 Pa. Returns D*, the
    density used and the ratio to D* at the FDS default ambient (1.204 kg/m^3, 293.15 K).
    D* scales as p^(-2/5) when rho is consistent with T; temperature cancels.
    """
    if p is None:
        p = standard_atmosphere_pressure(elevation) if elevation is not None else Q_(P_STD, "Pa")
    rho = air_density(p, T)
    ds = d_star(Q, rho=rho, cp=cp, T=T)
    ds0 = d_star(Q)
    return {"D_star": ds, "rho": rho, "p": q(p).to("Pa"), "T": q(T).to("K"),
            "ratio_to_default_ambient": float(ds / ds0)}


@strict(Q="W", dx="m")
def mesh_resolution_index(Q, dx, band=None, **amb):
    """Plume resolution index D*/dx (FDS User Guide; NUREG-1824 validation used 4 / 10 / 16).

    dx must be the cell size IN THE PLUME REGION (inside any refinement zone), not the background
    cell size. ``band=(lo, hi)`` checks a project/firm acceptance band and reports ``meets_band``.
    Extra keyword arguments (rho, cp, T, g) are passed to d_star.
    Returns index, a coarse/moderate/fine label on the FDS scale and D*.
    """
    ds = d_star(Q, **amb)
    idx = float((ds / q(dx)).to("dimensionless").magnitude)
    label = "below 4 (under-resolved)" if idx < 4 else "4-10 (coarse-moderate)" if idx < 10 else \
        "10-16 (fine)" if idx <= 16 else "above 16 (very fine)"
    out = {"index": idx, "band": label, "D_star": ds, "dx": q(dx)}
    if band is not None:
        lo, hi = map(float, band)
        out["required_band"] = (lo, hi)
        out["meets_band"] = lo <= idx <= hi
    return out


@strict(D_star="m")
def cell_size_for_resolution(D_star, index):
    """dx = D*/index: the cell size that gives a target plume resolution index."""
    return (q(D_star) / float(index)).to("m")


@strict(Q="W", D="m", rho="kg/m**3", cp="J/(kg*K)", T="K", g="m/s**2")
def q_star(Q, D, rho=AMBIENT["rho"], cp=AMBIENT["cp"], T=AMBIENT["T"], g=AMBIENT["g"]):
    """Froude-modelled source heat release Q* = Q / (rho cp T sqrt(g D) D^2) = (D*/D)^(5/2)."""
    return (mag(d_star(Q, rho, cp, T, g), "m") / mag(D, "m")) ** 2.5


# ---------------------------------------------------------------- flame height
@strict(Q="W", D="m")
def heskestad_flame_height(Q, D):
    """Mean flame height L = 0.235 Q^(2/5) - 1.02 D (Q kW, D m; Heskestad, SFPE Handbook).
    Valid for pool/area fires with Q* roughly 0.12 to 12000; 1 MW, 1 m -> 2.70 m."""
    return Q_(0.235 * mag(Q, "kW") ** 0.4 - 1.02 * mag(D, "m"), "m")


@strict(Q="W", D="m", rho="kg/m**3", cp="J/(kg*K)", T="K", g="m/s**2")
def heskestad_flame_height_qstar(Q, D, rho=AMBIENT["rho"], cp=AMBIENT["cp"], T=AMBIENT["T"],
                                 g=AMBIENT["g"]):
    """Nondimensional Heskestad flame height L/D = 3.7 Q*^(2/5) - 1.02 (ambient-aware form).
    At 20 degC sea-level ambient 3.7 Q*^(2/5) D = 0.224 Q^(2/5), ~5 % below the 0.235 of the
    dimensional form (which embeds typical-fuel stoichiometry); use either, state which."""
    Qs = q_star(Q, D, rho, cp, T, g)
    return Q_(mag(D, "m") * (3.7 * Qs ** 0.4 - 1.02), "m")


@strict(m_flux="kg/(m**2*s)", D="m", rho="kg/m**3", g="m/s**2")
def thomas_flame_height(m_flux, D, rho=AMBIENT["rho"], g=AMBIENT["g"]):
    """Thomas (1963): L/D = 42 (m'' / (rho_inf sqrt(g D)))^0.61, m'' fuel mass flux."""
    Dm = mag(D, "m")
    x = mag(m_flux, "kg/(m**2*s)") / (mag(rho, "kg/m**3") * math.sqrt(mag(g, "m/s**2") * Dm))
    return Q_(42 * Dm * x ** 0.61, "m")


# ---------------------------------------------------------------- plume centreline
@strict(Q="W", D="m")
def heskestad_virtual_origin(Q, D):
    """Virtual origin z0 = 0.083 Q^(2/5) - 1.02 D (Q total HRR in kW, D m)."""
    return Q_(0.083 * mag(Q, "kW") ** 0.4 - 1.02 * mag(D, "m"), "m")


def _hesk_dz(Qc, z, D, Q):
    z0 = mag(heskestad_virtual_origin(Q if Q is not None else Qc, D), "m")
    dz = mag(z, "m") - z0
    if dz <= 0:
        raise ValueError("z must be above the virtual origin")
    return dz, z0


@strict(Qc="W", z="m", D="m", rho="kg/m**3", cp="J/(kg*K)", T="K", g="m/s**2", Q="W")
def heskestad_plume_dT(Qc, z, D, rho=AMBIENT["rho"], cp=AMBIENT["cp"], T=AMBIENT["T"],
                       g=AMBIENT["g"], Q=None):
    """Centreline excess temperature above the flame:
    dT0 = 9.1 (T / (g cp^2 rho^2))^(1/3) Qc^(2/3) (z - z0)^(-5/3)   (Heskestad, SFPE Handbook).

    Qc convective HRR; the virtual origin uses the total HRR Q when given (else Qc). Valid above
    the mean flame height (dT0 below ~500 K). Reduces to 25 Qc^(2/3)(z-z0)^(-5/3) (kW, m).
    """
    dz, _ = _hesk_dz(Qc, z, D, Q)
    # Evaluate in SI magnitudes: fractional exponents leave float residue in pint's dimensions.
    coef = (mag(T, "K") / (mag(g, "m/s**2") * mag(cp, "J/(kg*K)") ** 2 * mag(rho, "kg/m**3") ** 2)) ** (1 / 3)
    return Q_(9.1 * coef * mag(Qc, "W") ** (2 / 3) * dz ** (-5 / 3), "K")


@strict(Qc="W", z="m", D="m", rho="kg/m**3", cp="J/(kg*K)", T="K", g="m/s**2", Q="W")
def heskestad_plume_velocity(Qc, z, D, rho=AMBIENT["rho"], cp=AMBIENT["cp"], T=AMBIENT["T"],
                             g=AMBIENT["g"], Q=None):
    """Centreline velocity above the flame:
    u0 = 3.4 (g / (cp T rho))^(1/3) Qc^(1/3) (z - z0)^(-1/3)   (Heskestad, SFPE Handbook);
    = 1.03 Qc^(1/3) (z - z0)^(-1/3) with Qc in kW at standard ambient. Valid above the flame."""
    dz, _ = _hesk_dz(Qc, z, D, Q)
    coef = (mag(g, "m/s**2") / (mag(cp, "J/(kg*K)") * mag(T, "K") * mag(rho, "kg/m**3"))) ** (1 / 3)
    return Q_(3.4 * coef * mag(Qc, "W") ** (1 / 3) * dz ** (-1 / 3), "m/s")


@strict(Q="W", z="m", T="K", g="m/s**2")
def mccaffrey_plume(Q, z, T=AMBIENT["T"], g=AMBIENT["g"]):
    """McCaffrey (1979, NBSIR 79-1910) centreline temperature rise and velocity, three regions.

    With x = z / Q^(2/5) (m/kW^(2/5)):
      continuous flame  x < 0.08        kappa = 6.8 m^(1/2)/s,         eta = 1/2
      intermittent      0.08 <= x < 0.2 kappa = 1.9 m/(s kW^(1/5)),    eta = 0
      plume             x >= 0.2        kappa = 1.1 m^(4/3)/(s kW^(1/3)), eta = -1/3
      u0 = kappa x^eta Q^(1/5);  dT0 / T_inf = (kappa / (0.9 sqrt(2 g)))^2 x^(2 eta - 1).
    Q total HRR (kW basis). Continuous-region dT0 is ~ 850 K at 20 degC ambient.
    """
    Qk = mag(Q, "kW")
    x = mag(z, "m") / Qk ** 0.4
    if x <= 0:
        raise ValueError("z must be > 0")
    if x < 0.08:
        region, kappa, eta = "continuous flame", 6.8, 0.5
    elif x < 0.20:
        region, kappa, eta = "intermittent flame", 1.9, 0.0
    else:
        region, kappa, eta = "buoyant plume", 1.1, -1 / 3
    u = kappa * x ** eta * Qk ** 0.2
    dT = mag(T, "K") * (kappa / (0.9 * math.sqrt(2 * mag(g, "m/s**2")))) ** 2 * x ** (2 * eta - 1)
    return {"region": region, "z_over_Q25": x, "dT": Q_(dT, "K"),
            "T": Q_(mag(T, "K") + dT, "K"), "velocity": Q_(u, "m/s")}


# ---------------------------------------------------------------- puffing
@strict(D="m", g="m/s**2")
def puffing_frequency(D, method="cetegen_ahmed", g=AMBIENT["g"], C=None):
    """Pool-fire puffing (flicker) frequency and period.

    method:
      "cetegen_ahmed" : f = 1.5 D^(-1/2)  (Hz, D in m)  Cetegen & Ahmed (1993) Combust. Flame
                        93:157; data D = 0.03-50 m. Same law reviewed by Pagni (1990).
      "froude"        : f = C sqrt(g/D), C = 0.48 default (Xia et al. 2018; = 1.50/sqrt(D) at g0).
    D is the source (pool / burner) diameter or equivalent diameter sqrt(4A/pi).
    Returns f (Hz), period (s) and the method. 1 m pool -> 1.50 Hz, 0.67 s.
    """
    Dm = mag(D, "m")
    if Dm <= 0:
        raise ValueError("D must be > 0")
    if method == "cetegen_ahmed":
        f = (1.5 if C is None else float(C)) / math.sqrt(Dm)
    elif method == "froude":
        f = (0.48 if C is None else float(C)) * math.sqrt(mag(g, "m/s**2") / Dm)
    else:
        raise ValueError("method must be 'cetegen_ahmed' or 'froude'")
    return {"frequency": Q_(f, "Hz"), "period": Q_(1 / f, "s"), "method": method}


@strict(D="m", U0="m/s", g="m/s**2")
def puffing_frequency_strouhal_froude(D, U0, C, n, g=AMBIENT["g"]):
    """Generic Strouhal-Froude correlation St = C Fr^n with St = f D / U0, Fr = U0^2 / (g D).

    f = C Fr^n U0 / D. Pool fires follow n = -1/2 (then U0 cancels and f = C sqrt(g/D));
    jet flames have been fit with other exponents (Hamins et al. 1992 report St ~ Fr^-0.57).
    C and n must come from the cited source; no defaults are assumed.
    """
    Dm, U = mag(D, "m"), mag(U0, "m/s")
    Fr = U * U / (mag(g, "m/s**2") * Dm)
    St = float(C) * Fr ** float(n)
    f = St * U / Dm
    return {"frequency": Q_(f, "Hz"), "period": Q_(1 / f, "s"), "St": St, "Fr": Fr}


@strict(A="m**2")
def equivalent_diameter(A):
    """Equivalent circular diameter D = sqrt(4 A / pi) of a non-circular fire source."""
    return Q_(math.sqrt(4 * mag(A, "m**2") / math.pi), "m")


# ---------------------------------------------------------------- heat release
@strict(mdot="kg/s", dHc="J/kg")
def hrr_from_mass_loss_rate(mdot, dHc, chi=1.0):
    """Q = chi mdot dHc  (chi combustion efficiency, dHc heat of combustion)."""
    return Q_(float(chi) * mag(mdot, "kg/s") * mag(dHc, "J/kg"), "W").to("kW")


@strict(t="s", m="kg", dHc="J/kg")
def hrr_from_mass_record(t, m, dHc, chi=1.0):
    """HRR history from a load-cell fuel-mass record: Q(t) = -chi dHc dm/dt (central differences,
    numpy.gradient). t and m are quantity arrays of equal length. Also returns the average HRR
    over the record = chi dHc (m0 - m_end) / (t_end - t0) and total energy released."""
    tt = np.asarray(q(t).to("s").magnitude, float)
    mm = np.asarray(q(m).to("kg").magnitude, float)
    if tt.shape != mm.shape or tt.size < 2:
        raise ValueError("t and m need the same length >= 2")
    dh = float(chi) * mag(dHc, "J/kg")
    Qs = -dh * np.gradient(mm, tt)
    E = dh * (mm[0] - mm[-1])
    return {"hrr": Q_(Qs / 1e3, "kW"), "average_hrr": Q_(E / (tt[-1] - tt[0]) / 1e3, "kW"),
            "energy": Q_(E / 1e6, "MJ")}


@strict(m_inf="kg/(m**2*s)", kbeta="1/m", D="m")
def babrauskas_burning_rate(m_inf, kbeta, D):
    """Pool burning flux m'' = m''_inf (1 - exp(-k beta D)) (Babrauskas, SFPE Handbook); valid for
    D > 0.2 m (radiation-dominated). Gasoline: m''_inf = 0.055 kg/m^2 s, k beta = 2.1 1/m."""
    return Q_(mag(m_inf, "kg/(m**2*s)") * (1 - math.exp(-mag(kbeta, "1/m") * mag(D, "m"))),
              "kg/(m**2*s)")


T_SQUARED_ALPHA = {"slow": 0.002931, "medium": 0.01172, "fast": 0.04689, "ultrafast": 0.1876}


@strict(t="s", alpha="kW/s**2", t0="s")
def t_squared_fire(t, growth="medium", alpha=None, t0=Q_(0, "s")):
    """Q = alpha (t - t0)^2. growth: slow / medium / fast / ultrafast = time to 1055 kW of 600 /
    300 / 150 / 75 s (NFPA 92, NFPA 72 Annex B): alpha = 0.002931 / 0.01172 / 0.04689 /
    0.1876 kW/s^2. Pass alpha to override."""
    a = mag(alpha, "kW/s**2") if alpha is not None else T_SQUARED_ALPHA[growth]
    dt = max(mag(t, "s") - mag(t0, "s"), 0.0)
    return Q_(a * dt * dt, "kW")
