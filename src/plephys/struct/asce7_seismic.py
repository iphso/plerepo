"""ASCE 7 seismic: design spectral values, SDC, ELF base shear and vertical distribution,
diaphragm forces (12.10.1.1 and the 12.10.3 alternative), redundancy, overstrength,
accidental torsion and Ax, wall anchorage and nonstructural component forces.

``edition="7-16"`` or ``"7-22"``. Differences handled here:

* Spectral values: 7-16 SDS = 2/3 Fa Ss, SD1 = 2/3 Fv S1 (Eqs 11.4-1..4) with Fa/Fv passed in
  (Tables 11.4-1/2 vary by edition and site class).  7-22 SDS/SD1 come from the multi-period
  spectrum (USGS web service) - pass SDS and SD1 directly.
* Component force Fp: 7-16 Eq 13.3-1 (ap, Rp, 1+2z/h); 7-22 Eq 13.3-1 (Hf, Rmu, CAR, Rpo).
* Everything else here (Cs and its limits, Ta, k, Cvx, Fpx bounds, Ax, ka) is the same.

Coefficients R, Omega0, Cd, Fa, Fv, Rs, CAR, Rpo come from the edition's tables and are
passed in.  Stable tables embedded: Cu (Table 12.8-1), Ct/x (Table 12.8-2), SDC thresholds
(Tables 11.6-1/2), allowable drift factors (Table 12.12-1) - unchanged 7-10 through 7-22.
Forces are strength level (E); ASD uses 0.7E.
"""

from __future__ import annotations

import math

import numpy as np

from ..units import Q_, mag, q
from .loads import seismic_cs as _seismic_cs

EDITIONS = ("7-16", "7-22")


def _arr(x, unit):
    """Sequence of quantities or a quantity array -> float ndarray in unit."""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        return np.atleast_1d(np.asarray(x.to(unit).magnitude, float))
    return np.array([mag(v, unit) for v in x], float)


def _ed(edition: str) -> str:
    e = str(edition).replace("ASCE", "").replace(" ", "").lstrip("-")
    if e not in EDITIONS:
        raise ValueError(f"edition must be one of {EDITIONS}, got {edition!r}")
    return e


def design_spectral(edition="7-16", *, Ss=None, S1=None, Fa=None, Fv=None, SDS=None, SD1=None) -> dict:
    """Design spectral response accelerations.

    7-16: SMS = Fa Ss, SM1 = Fv S1 (Eqs 11.4-1/2); SDS = 2/3 SMS, SD1 = 2/3 SM1 (11.4-3/4).
      Fa, Fv from Tables 11.4-1/2 for the site class (passed in; note 11.4.8 exceptions).
    7-22: SDS, SD1 are taken from the multi-period design spectrum (11.4.5 / USGS service);
      pass them directly.  Either edition accepts SDS/SD1 directly (overrides).
    """
    ed = _ed(edition)
    if SDS is not None and SD1 is not None:
        return {"SDS": float(SDS), "SD1": float(SD1), "source": "given", "edition": ed}
    if ed == "7-22":
        raise ValueError("ASCE 7-22: pass SDS and SD1 from the multi-period spectrum (USGS)")
    if None in (Ss, S1, Fa, Fv):
        raise ValueError("ASCE 7-16: need Ss, S1, Fa, Fv")
    SMS, SM1 = float(Fa) * float(Ss), float(Fv) * float(S1)
    return {"SMS": SMS, "SM1": SM1, "SDS": 2 * SMS / 3, "SD1": 2 * SM1 / 3, "source": "Fa/Fv",
            "edition": ed}


def seismic_design_category(SDS, SD1, risk_category: str, S1=None) -> dict:
    """SDC from ASCE 7-16/7-22 Tables 11.6-1 and 11.6-2 (more severe governs); S1 >= 0.75
    gives E (RC I-III) or F (RC IV) (11.6)."""
    rc = str(risk_category).upper()
    if rc not in ("I", "II", "III", "IV"):
        raise ValueError("risk category I, II, III or IV")
    iv = rc == "IV"

    def by(v, lims):
        if v < lims[0]:
            return "A"
        if v < lims[1]:
            return "B" if not iv else "C"
        if v < lims[2]:
            return "C" if not iv else "D"
        return "D"

    a = by(float(SDS), (0.167, 0.33, 0.50))
    b = by(float(SD1), (0.067, 0.133, 0.20))
    sdc = max(a, b)
    if S1 is not None and float(S1) >= 0.75:
        sdc = "F" if iv else "E"
    return {"SDC": sdc, "from_SDS": a, "from_SD1": b}


# Table 12.8-2 (Ct in ft units, x)
_CT = {
    "steel_mrf": (0.028, 0.8),
    "concrete_mrf": (0.016, 0.9),
    "steel_ebf": (0.03, 0.75),
    "steel_brbf": (0.03, 0.75),
    "all_other": (0.02, 0.75),
}


def approximate_period(hn, system="all_other") -> dict:
    """Ta = Ct hn^x (ASCE 7-16/7-22 Eq 12.8-7, Table 12.8-2), hn in ft.
    system: steel_mrf, concrete_mrf, steel_ebf, steel_brbf, all_other."""
    if system not in _CT:
        raise ValueError(f"system must be one of {list(_CT)}")
    ct, x = _CT[system]
    return {"Ta": Q_(ct * mag(hn, "ft") ** x, "s"), "Ct": ct, "x": x}


def approximate_period_shear_wall(hn, Cw) -> "Q_":
    """Ta = 0.0019 hn / sqrt(Cw) for masonry or concrete shear wall structures (Eq 12.8-9),
    Cw from Eq 12.8-10 (computed by the caller)."""
    return Q_(0.0019 * mag(hn, "ft") / math.sqrt(float(Cw)), "s")


def cu_coefficient(SD1) -> float:
    """Cu, Table 12.8-1: SD1 >= 0.4: 1.4; 0.3: 1.4; 0.2: 1.5; 0.15: 1.6; <= 0.1: 1.7 (linear
    interpolation between, as the table note permits)."""
    return float(np.interp(float(SD1), [0.1, 0.15, 0.2, 0.3, 0.4], [1.7, 1.6, 1.5, 1.4, 1.4]))


def design_period(Ta, SD1, T_computed=None) -> dict:
    """Period used for Cs (12.8.2): T = min(T_computed, Cu Ta) if a computed period is given,
    else Ta."""
    cap = cu_coefficient(SD1) * mag(Ta, "s")
    if T_computed is None:
        return {"T": Q_(mag(Ta, "s"), "s"), "CuTa": Q_(cap, "s"), "governs": "Ta"}
    t = mag(T_computed, "s")
    return {"T": Q_(min(t, cap), "s"), "CuTa": Q_(cap, "s"),
            "governs": "computed" if t <= cap else "Cu Ta"}


def seismic_response_coefficient(SDS, SD1, R, Ie, T, TL, S1=0.0) -> dict:
    """Cs, ASCE 7-16/7-22 12.8.1.1, Eqs 12.8-2..6 (see loads.seismic_cs)."""
    return _seismic_cs(SDS, SD1, R, Ie, T, TL, S1)


def base_shear(W, SDS, SD1, R, Ie, T, TL, S1=0.0) -> dict:
    """V = Cs W (Eq 12.8-1) with the Cs limits."""
    c = seismic_response_coefficient(SDS, SD1, R, Ie, T, TL, S1)
    c["V"] = (c["Cs"] * q(W)).to("kip")
    return c


def k_exponent(T) -> float:
    """Distribution exponent k (12.8.3): 1 for T <= 0.5 s, 2 for T >= 2.5 s, linear between."""
    t = mag(T, "s")
    return float(np.interp(t, [0.5, 2.5], [1.0, 2.0]))


def vertical_distribution(V, weights, heights, T) -> dict:
    """Fx = Cvx V, Cvx = wx hx^k / sum(wi hi^k) (Eqs 12.8-11/12). weights and heights are
    sequences (quantities), bottom to top.  Also returns storey shears Vx (12.8.4) top-down."""
    k = k_exponent(T)
    w = _arr(weights, "kip")
    h = _arr(heights, "ft")
    if len(w) != len(h) or len(w) == 0:
        raise ValueError("weights and heights must be the same non-zero length")
    wh = w * h**k
    cvx = wh / wh.sum()
    Vk = mag(V, "kip")
    Fx = cvx * Vk
    Vx = np.cumsum(Fx[::-1])[::-1]
    return {"k": k, "Cvx": cvx, "Fx": Q_(Fx, "kip"), "Vx": Q_(Vx, "kip")}


def diaphragm_force(Fi, wi, level, wpx, SDS, Ie, transfer=Q_(0, "kip")) -> dict:
    """Diaphragm design force Fpx (ASCE 7-16/7-22 12.10.1.1, Eqs 12.10-1..3) at storey index
    ``level`` (0 = lowest) from the ELF level forces Fi and weights wi (bottom to top):

        Fpx = (sum_{i>=x} Fi / sum_{i>=x} wi) wpx,  0.2 SDS Ie wpx <= Fpx <= 0.4 SDS Ie wpx

    plus any transfer force from offsets (added after the bounds, 12.10.1.1).
    For a single storey Fpx = Cs wpx before the bounds.
    """
    F = _arr(Fi, "kip")
    W = _arr(wi, "kip")
    sF, sW = float(F[level:].sum()), float(W[level:].sum())
    w = mag(wpx, "kip")
    raw = sF / sW * w
    lo, hi = 0.2 * float(SDS) * float(Ie) * w, 0.4 * float(SDS) * float(Ie) * w
    val = min(max(raw, lo), hi)
    gov = "Eq 12.10-1" if lo <= raw <= hi else ("Eq 12.10-2 (min)" if raw < lo else "Eq 12.10-3 (max)")
    return {"Fpx": Q_(val + mag(transfer, "kip"), "kip"), "raw": Q_(raw, "kip"), "min": Q_(lo, "kip"),
            "max": Q_(hi, "kip"), "governs": gov, "coefficient": val / w}


def diaphragm_force_alternative(wpx, z_over_hn, N, SDS, SD1, Ie, Cs, Omega0, Rs, zs=1.0,
                                T=None) -> dict:
    """Alternative diaphragm design force, ASCE 7-16/7-22 12.10.3.2 (Eqs 12.10-4..14):

        Fpx = Cpx wpx / Rs >= 0.2 SDS Ie wpx
        Cp0 = 0.4 SDS Ie                         (at grade)
        Cpi = max(Cp0, 0.9 Gm1 Omega0 Cs)          (at 0.8 hn)
        Cpn = sqrt((Gm1 Omega0 Cs)^2 + (Gm2 Cs2)^2) >= Cpi   (at hn)
        Gm1 = 1 + 0.5 zs (1 - 1/N),  Gm2 = 0.9 zs (1 - 1/N)^2
        Cs2 = min((0.15 N + 0.25) Ie SDS, Ie SDS, Ie SD1 / (0.03 (N-1)) [N >= 2]); 0 for N = 1
    Cpx: linear Cp0 -> Cpi over 0..0.8 hn, Cpi -> Cpn over 0.8 hn..hn.
    zs: 0.3 BRBF, 0.7 moment frames, 0.85 dual/combination (MRF + other), 1.0 all others.
    Rs from Table 12.10-1 (passed in).  Omega0 the SFRS overstrength; Cs the 12.8.1.1 (or 12.9.1)
    coefficient as the standard defines it for this clause.  T unused (kept for record).
    """
    Nn = int(N)
    if Nn < 1:
        raise ValueError("N >= 1")
    zr = float(z_over_hn)
    if not 0 <= zr <= 1:
        raise ValueError("z/hn must be in [0, 1]")
    Ie, SDS, SD1, Cs, O = float(Ie), float(SDS), float(SD1), float(Cs), float(Omega0)
    g1 = 1 + 0.5 * zs * (1 - 1 / Nn)
    g2 = 0.9 * zs * (1 - 1 / Nn) ** 2
    if Nn == 1:
        cs2 = 0.0
    else:
        cs2 = min((0.15 * Nn + 0.25) * Ie * SDS, Ie * SDS, Ie * SD1 / (0.03 * (Nn - 1)))
    cp0 = 0.4 * SDS * Ie
    cpi = max(cp0, 0.9 * g1 * O * Cs)
    cpn = max(math.sqrt((g1 * O * Cs) ** 2 + (g2 * cs2) ** 2), cpi)
    if zr <= 0.8:
        cpx = cp0 + (cpi - cp0) * zr / 0.8
    else:
        cpx = cpi + (cpn - cpi) * (zr - 0.8) / 0.2
    w = mag(wpx, "kip")
    raw = cpx * w / float(Rs)
    lo = 0.2 * SDS * Ie * w
    return {"Fpx": Q_(max(raw, lo), "kip"), "Cpx": cpx, "Cp0": cp0, "Cpi": cpi, "Cpn": cpn,
            "Gamma_m1": g1, "Gamma_m2": g2, "Cs2": cs2,
            "governs": "Cpx wpx / Rs" if raw >= lo else "minimum 0.2 SDS Ie wpx"}


def redundancy_factor(SDC: str, meets_12_3_4_2: bool = False, *, all_cases_1_0: bool = False) -> dict:
    """rho (12.3.4): 1.0 for SDC B and C; for D-F 1.3 unless 12.3.4.2 conditions are met (or
    a 12.3.4.1 case applies - e.g. diaphragm forces Fpx, drift, nonstructural, collectors with
    Omega0 all use rho = 1.0: pass all_cases_1_0=True)."""
    s = SDC.upper()
    if s in ("A", "B", "C") or all_cases_1_0 or meets_12_3_4_2:
        return {"rho": 1.0, "basis": "12.3.4.1" if s in "ABC" or all_cases_1_0 else "12.3.4.2"}
    return {"rho": 1.3, "basis": "12.3.4.2 not satisfied"}


def overstrength_effective(Omega0, flexible_diaphragm: bool) -> float:
    """Table 12.2-1 footnote (7-16 note g, 7-22 note b): where Omega0 >= 2.5 it may be reduced
    by 0.5 for structures with flexible diaphragms."""
    o = float(Omega0)
    return o - 0.5 if (flexible_diaphragm and o >= 2.5) else o


def accidental_torsion(F, L_perp, e_frac=0.05, Ax=1.0) -> dict:
    """Accidental torsional moment Mta = F x (Ax x 0.05 L_perp) (12.8.4.2, amplified per
    12.8.4.3 where Ax > 1).  L_perp: plan dimension perpendicular to the force."""
    e = float(e_frac) * float(Ax) * q(L_perp)
    return {"e": e.to("ft"), "Mta": (q(F) * e).to("kip*ft")}


def torsional_amplification(delta_max, delta_avg) -> dict:
    """Ax = (delta_max / (1.2 delta_avg))^2, 1.0 <= Ax <= 3.0 (Eq 12.8-14). Also reports torsional
    irregularity type 1a (delta_max > 1.2 avg) / 1b (> 1.4 avg) of Table 12.3-1."""
    dm, da = mag(delta_max, "inch"), mag(delta_avg, "inch")
    if da <= 0:
        raise ValueError("average displacement must be > 0")
    raw = (dm / (1.2 * da)) ** 2
    r = dm / da
    return {"Ax": min(max(raw, 1.0), 3.0), "raw": raw, "ratio": r,
            "irregularity": "1b" if r > 1.4 else ("1a" if r > 1.2 else None)}


def allowable_story_drift(hsx, risk_category: str, structure="other") -> dict:
    """Allowable storey drift Delta_a, ASCE 7-16/7-22 Table 12.12-1 (factor x hsx):
    'other' (all other structures): 0.020 / 0.020 / 0.015 / 0.010 for RC I / II / III / IV;
    'low_rise_accommodating' (non-masonry, <= 4 storeys, interior walls etc. designed for
    drift): 0.025 / 0.025 / 0.020 / 0.015; 'masonry_cantilever_shear_wall' 0.010;
    'other_masonry_shear_wall' 0.007."""
    rc = str(risk_category).upper()
    tbl = {
        "other": {"I": 0.020, "II": 0.020, "III": 0.015, "IV": 0.010},
        "low_rise_accommodating": {"I": 0.025, "II": 0.025, "III": 0.020, "IV": 0.015},
        "masonry_cantilever_shear_wall": {"I": 0.010, "II": 0.010, "III": 0.010, "IV": 0.010},
        "other_masonry_shear_wall": {"I": 0.007, "II": 0.007, "III": 0.007, "IV": 0.007},
    }
    if structure not in tbl or rc not in tbl[structure]:
        raise ValueError(f"structure one of {list(tbl)}, RC I..IV")
    f = tbl[structure][rc]
    return {"Delta_a": (f * q(hsx)).to("inch"), "factor": f}


def design_story_drift(delta_xe, Cd, Ie) -> "Q_":
    """delta_x = Cd delta_xe / Ie (Eq 12.8-15)."""
    return (float(Cd) * q(delta_xe) / float(Ie)).to("inch")


def wall_anchorage_force(Wp, SDS, Ie, Lf=None, flexible=True) -> dict:
    """Anchorage of structural walls to flexible diaphragms, 12.11.2.1 (7-16 Eq 12.11-1;
    7-22 same): Fp = 0.4 SDS ka Ie Wp >= 0.2 ka Ie Wp, ka = 1.0 + Lf/100 <= 2.0 (Lf ft; ka = 1
    for rigid diaphragms).  Wp: weight of the wall tributary to the anchor."""
    if flexible:
        if Lf is None:
            raise ValueError("flexible diaphragm needs Lf (span between vertical elements)")
        ka = min(1.0 + mag(Lf, "ft") / 100.0, 2.0)
    else:
        ka = 1.0
    w = q(Wp)
    fp = 0.4 * float(SDS) * ka * float(Ie) * w
    mn = 0.2 * ka * float(Ie) * w
    gov = "0.4 SDS ka Ie Wp" if mag(fp, "lbf") >= mag(mn, "lbf") else "minimum 0.2 ka Ie Wp"
    return {"Fp": (fp if gov.startswith("0.4") else mn).to(w.units), "ka": ka, "governs": gov}


def wall_out_of_plane_force(Ww, SDS, Ie) -> "Q_":
    """Structural wall out-of-plane force, 12.11.1: Fp = 0.4 SDS Ie Ww >= 0.1 Ww."""
    w = q(Ww)
    return max(0.4 * float(SDS) * float(Ie) * w, 0.1 * w)


def wall_weight_to_roof(wall_weight_per_area, h_roof, h_parapet=Q_(0, "ft")) -> "Q_":
    """Weight of a wall (per unit length) tributary to the roof diaphragm for a wall spanning
    from the foundation (pin) to the roof (pin) and cantilevering above it to the parapet top:
    W_roof = w (h + hp)^2 / (2 h)  (moments about the base; FEMA P-2192-V1 7.6.1 Step 1 form).
    Without a parapet this is the usual half-height w h / 2."""
    w = mag(wall_weight_per_area, "psf")
    h, hp = mag(h_roof, "ft"), mag(h_parapet, "ft")
    if h <= 0:
        raise ValueError("h_roof must be > 0")
    return Q_(w * (h + hp) ** 2 / (2 * h), "plf")


def component_force(Wp, SDS, Ip, z, h, edition="7-16", *, ap=None, Rp=None, CAR=None, Rpo=None,
                    R=None, Ie=None, Omega0=None, Ta=None, Rmu=None, Hf=None) -> dict:
    """Horizontal seismic design force on a nonstructural component.

    7-16 Eqs 13.3-1..3:  Fp = 0.4 ap SDS Wp (1 + 2 z/h) / (Rp/Ip),
                         0.3 SDS Ip Wp <= Fp <= 1.6 SDS Ip Wp.
    7-22 Eqs 13.3-1..3:  Fp = 0.4 SDS Ip Wp (Hf / Rmu) (CAR / Rpo), same bounds, with
        Hf = 1 + a1 (z/h) + a2 (z/h)^10, a1 = 1/Ta <= 2.5, a2 = 1 - (0.4/Ta)^2 >= 0
             (Hf = 1 + 2.5 z/h when Ta is unknown; Eq 13.3-4/5)
        Rmu = sqrt(1.1 R / (Ie Omega0)) >= 1.3 (Eq 13.3-6); Rmu = 1.0 at or below grade - pass it.
    z <= h; z = height of attachment above the base.
    """
    ed = _ed(edition)
    zr = mag(z, "ft") / mag(h, "ft")
    if not 0 <= zr <= 1.0 + 1e-9:
        raise ValueError("need 0 <= z <= h")
    w = q(Wp)
    SDS, Ip = float(SDS), float(Ip)
    out = {"edition": ed, "z_over_h": zr}
    if ed == "7-16":
        if ap is None or Rp is None:
            raise ValueError("7-16 needs ap and Rp")
        raw = 0.4 * float(ap) * SDS * w * (1 + 2 * zr) / (float(Rp) / Ip)
    else:
        if CAR is None or Rpo is None:
            raise ValueError("7-22 needs CAR and Rpo (Tables 13.5-1 / 13.6-1)")
        if Hf is None:
            if Ta is None:
                Hf = 1 + 2.5 * zr
            else:
                t = mag(Ta, "s")
                a1 = min(1 / t, 2.5)
                a2 = max(1 - (0.4 / t) ** 2, 0.0)
                Hf = 1 + a1 * zr + a2 * zr**10
        if Rmu is None:
            if None in (R, Ie, Omega0):
                raise ValueError("7-22 needs Rmu or (R, Ie, Omega0)")
            Rmu = max(math.sqrt(1.1 * float(R) / (float(Ie) * float(Omega0))), 1.3)
        out.update({"Hf": float(Hf), "Rmu": float(Rmu)})
        raw = 0.4 * SDS * Ip * w * (float(Hf) / float(Rmu)) * (float(CAR) / float(Rpo))
    lo, hi = 0.3 * SDS * Ip * w, 1.6 * SDS * Ip * w
    val = min(max(raw, lo), hi)
    out.update({"Fp": val.to(w.units), "raw": raw.to(w.units), "min": lo.to(w.units), "max": hi.to(w.units),
                "governs": "equation" if lo <= raw <= hi else ("minimum" if raw < lo else "maximum")})
    return out


def collector_force(F, Omega0, F_max_deliverable=None) -> dict:
    """Collector design force with overstrength (12.10.2.1): Omega0 x F, need not exceed the
    force the diaphragm can deliver (passed in when known)."""
    amp = float(Omega0) * q(F)
    if F_max_deliverable is not None and mag(amp, "kip") > mag(F_max_deliverable, "kip"):
        return {"F": q(F_max_deliverable).to("kip"), "governs": "max deliverable"}
    return {"F": amp.to("kip"), "governs": "Omega0 x F"}
