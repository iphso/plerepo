"""Arc-flash incident energy by the IEEE 1584-2018 empirical model, and NFPA 70E PPE mapping.

Model (IEEE Std 1584-2018, clause 4):
1. Intermediate average arcing currents at 600 V, 2700 V and 14 300 V (Eq. 1, Table 1)
       Iarc_Voc = 10^(k1 + k2 lg Ibf + k3 lg G) * (k4 Ibf^6 + k5 Ibf^5 + ... + k9 Ibf + k10)
   Ibf bolted fault current [kA], G gap [mm].
2. Final arcing current: interpolation (Eq. 16-18) for 600 V < Voc <= 15 kV; for
   Voc <= 600 V, Eq. 25:  Iarc = 1 / sqrt((0.6/Voc)^2 [1/Iarc_600^2 - (0.6^2 - Voc^2)/(0.6^2 Ibf^2)]).
3. Arcing-current variation factor VarCf (Eq. 2 + Table 2) and the reduced arcing current
   Iarc_min = Iarc (1 - 0.5 VarCf). The energy is evaluated for both the full and the reduced
   current, each with its own clearing time from the TCC; the larger governs.
4. Enclosure-size correction factor CF (clause 4.8, Eq. 11-15, Tables 6 and 7) from the equivalent
   enclosure size EES = (Height_1 + Width_1)/2; CF = 1 for open air (VOA, HOA).
5. Intermediate incident energies (Eq. 3/4/5; Eq. 6 for Voc <= 600 V, Tables 3-5)
       E = 12.552/50 T 10^(k1 + k2 lg G + k3 Iarc/(k4 Ibf^7 + ... + k10 Ibf) + k11 lg Ibf
                          + k12 lg D + k13 lg Iarc + lg(1/CF))      [J/cm^2], T in ms, D in mm
   interpolated in voltage like the current (Eq. 19-21).
6. Arc-flash boundary (Eq. 7-10, interpolated by Eq. 22-24): the distance at which E equals
   1.2 cal/cm^2 = 5.0 J/cm^2. Implemented by inverting E(D) (E ~ D^k12), which is algebraically
   identical to Eq. 7-10 (the 20 in those equations is 5.0208 * 50/12.552).

Range of model (clause 4.2): 208 V - 15 kV three-phase; Ibf 500 A - 106 kA (208-600 V) or
200 A - 65 kA (601 V - 15 kV); gap 6.35-76.2 mm (<= 600 V) or 19.05-254 mm (> 600 V);
working distance >= 305 mm; enclosure width/height up to 1244.6 mm, opening >= 4 G.
Out-of-range inputs raise ValueError unless check_range=False.

Coefficient tables cross-checked against the MIT-licensed `arcflash` package
(https://github.com/LiaungYip/arcflash, Copyright (c) Liaung Yip), which transcribes them from the
standard; the Annex D.1/D.2 worked examples are reproduced in the tests.

The coefficient tables are the model itself (not a code table that varies by project) and are
transcribed from IEEE 1584-2018 Tables 1-5 and 7; Table 8/10 typical gaps, distances and
enclosure sizes are offered as ``TYPICAL_EQUIPMENT`` (override with the study's values).
Validated against the IEEE 1584-2018 Annex D.1 (4.16 kV) and D.2 (480 V) worked examples.

Units: voltage, current, length and time inputs must carry units (bare numbers raise).
Energies are returned in J/cm^2 and cal/cm^2; distances in mm and in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..units import Q_, mag, strict

ELECTRODE_CONFIGS = ("VCB", "VCBB", "HCB", "VOA", "HOA")

# Table 1: Eq. 1 coefficients k1..k10 at Voc = 0.6, 2.7, 14.3 kV
_T1 = {
    ("VCB", 0.6): (-0.04287, 1.035, -0.083, 0, 0, -4.783e-09, 1.962e-06, -0.000229, 0.003141, 1.092),
    ("VCB", 2.7): (0.0065, 1.001, -0.024, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729),
    ("VCB", 14.3): (0.005795, 1.015, -0.011, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729),
    ("VCBB", 0.6): (-0.017432, 0.98, -0.05, 0, 0, -5.767e-09, 2.524e-06, -0.00034, 0.01187, 1.013),
    ("VCBB", 2.7): (0.002823, 0.995, -0.0125, 0, -9.204e-11, 2.901e-08, -3.262e-06, 0.0001569, -0.004003, 0.9825),
    ("VCBB", 14.3): (0.014827, 1.01, -0.01, 0, -9.204e-11, 2.901e-08, -3.262e-06, 0.0001569, -0.004003, 0.9825),
    ("HCB", 0.6): (0.054922, 0.988, -0.11, 0, 0, -5.382e-09, 2.316e-06, -0.000302, 0.0091, 0.9725),
    ("HCB", 2.7): (0.001011, 1.003, -0.0249, 0, 0, 4.859e-10, -1.814e-07, -9.128e-06, -0.0007, 0.9881),
    ("HCB", 14.3): (0.008693, 0.999, -0.02, 0, -5.043e-11, 2.233e-08, -3.046e-06, 0.000116, -0.001145, 0.9839),
    ("VOA", 0.6): (0.043785, 1.04, -0.18, 0, 0, -4.783e-09, 1.962e-06, -0.000229, 0.003141, 1.092),
    ("VOA", 2.7): (-0.02395, 1.006, -0.0188, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729),
    ("VOA", 14.3): (0.005371, 1.0102, -0.029, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729),
    ("HOA", 0.6): (0.111147, 1.008, -0.24, 0, 0, -3.895e-09, 1.641e-06, -0.000197, 0.002615, 1.1),
    ("HOA", 2.7): (0.000435, 1.006, -0.038, 0, 0, 7.859e-10, -1.914e-07, -9.128e-06, -0.0007, 0.9981),
    ("HOA", 14.3): (0.000904, 0.999, -0.02, 0, 0, 7.859e-10, -1.914e-07, -9.128e-06, -0.0007, 0.9981),
}

# Table 2: VarCf = k1 Voc^6 + ... + k6 Voc + k7 (Voc in kV)
_T2 = {
    "VCB": (0, -1.4269e-06, 8.3137e-05, -0.0019382, 0.022366, -0.12645, 0.30226),
    "VCBB": (1.138e-06, -6.0287e-05, 0.0012758, -0.013778, 0.080217, -0.24066, 0.33524),
    "HCB": (0, -3.097e-06, 0.00016405, -0.0033609, 0.033308, -0.16182, 0.34627),
    "VOA": (9.5606e-07, -5.1543e-05, 0.0011161, -0.01242, 0.075125, -0.23584, 0.33696),
    "HOA": (0, -3.1555e-06, 0.0001682, -0.0034607, 0.034124, -0.1599, 0.34629),
}

# Tables 3, 4, 5: incident-energy coefficients k1..k13 at 600, 2700, 14 300 V
_TE = {
    0.6: {
        "VCB": (0.753364, 0.566, 1.752636, 0, 0, -4.783e-09, 1.962e-06, -0.000229, 0.003141, 1.092, 0, -1.598, 0.957),
        "VCBB": (3.068459, 0.26, -0.098107, 0, 0, -5.767e-09, 2.524e-06, -0.00034, 0.01187, 1.013, -0.06, -1.809, 1.19),
        "HCB": (4.073745, 0.344, -0.370259, 0, 0, -5.382e-09, 2.316e-06, -0.000302, 0.0091, 0.9725, 0, -2.03, 1.036),
        "VOA": (0.679294, 0.746, 1.222636, 0, 0, -4.783e-09, 1.962e-06, -0.000229, 0.003141, 1.092, 0, -1.598, 0.997),
        "HOA": (3.470417, 0.465, -0.261863, 0, 0, -3.895e-09, 1.641e-06, -0.000197, 0.002615, 1.1, 0, -1.99, 1.04),
    },
    2.7: {
        "VCB": (2.40021, 0.165, 0.354202, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729, 0, -1.569, 0.9778),
        "VCBB": (3.870592, 0.185, -0.736618, 0, -9.204e-11, 2.901e-08, -3.262e-06, 0.0001569, -0.004003, 0.9825, 0, -1.742, 1.09),
        "HCB": (3.486391, 0.177, -0.193101, 0, 0, 4.859e-10, -1.814e-07, -9.128e-06, -0.0007, 0.9881, 0.027, -1.723, 1.055),
        "VOA": (3.880724, 0.105, -1.906033, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729, 0, -1.515, 1.115),
        "HOA": (3.616266, 0.149, -0.761561, 0, 0, 7.859e-10, -1.914e-07, -9.128e-06, -0.0007, 0.9981, 0, -1.639, 1.078),
    },
    14.3: {
        "VCB": (3.825917, 0.11, -0.999749, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729, 0, -1.568, 0.99),
        "VCBB": (3.644309, 0.215, -0.585522, 0, -9.204e-11, 2.901e-08, -3.262e-06, 0.0001569, -0.004003, 0.9825, 0, -1.677, 1.06),
        "HCB": (3.044516, 0.125, 0.245106, 0, -5.043e-11, 2.233e-08, -3.046e-06, 0.000116, -0.001145, 0.9839, 0, -1.655, 1.084),
        "VOA": (3.405454, 0.12, -0.93245, -1.557e-12, 4.556e-10, -4.186e-08, 8.346e-07, 5.482e-05, -0.003191, 0.9729, 0, -1.534, 0.979),
        "HOA": (2.04049, 0.177, 1.005092, 0, 0, 7.859e-10, -1.914e-07, -9.128e-06, -0.0007, 0.9981, -0.05, -1.633, 1.151),
    },
}

# Table 7: CF = b1 EES^2 + b2 EES + b3 (typical) ; 1/(...) for shallow
_T7 = {
    ("typical", "VCB"): (-0.000302, 0.03441, 0.4325),
    ("typical", "VCBB"): (-0.0002976, 0.032, 0.479),
    ("typical", "HCB"): (-0.0001923, 0.01935, 0.6899),
    ("shallow", "VCB"): (0.002222, -0.02556, 0.6222),
    ("shallow", "VCBB"): (-0.002778, 0.1194, -0.2778),
    ("shallow", "HCB"): (-0.0005556, 0.03722, 0.4778),
}

# Eq. 11/12 constants (A, B) by electrode configuration
_AB = {"VCB": (4, 20), "VCBB": (10, 24), "HCB": (10, 22)}

#: IEEE 1584-2018 Table 8 (typical gap, enclosure H x W x D in mm) and Table 10 (typical working
#: distance, mm). Offered as defaults only; use the study's actual equipment data when given.
TYPICAL_EQUIPMENT = {
    "15kV switchgear": dict(gap_mm=152, height_mm=1143, width_mm=762, depth_mm=762, D_mm=914.4, EC="VCB"),
    "15kV MCC": dict(gap_mm=152, height_mm=914.4, width_mm=914.4, depth_mm=914.4, D_mm=914.4, EC="VCB"),
    "5kV switchgear": dict(gap_mm=104, height_mm=914.4, width_mm=914.4, depth_mm=914.4, D_mm=914.4, EC="VCB"),
    "5kV switchgear (large)": dict(gap_mm=104, height_mm=1143, width_mm=762, depth_mm=762, D_mm=914.4, EC="VCB"),
    "5kV MCC": dict(gap_mm=104, height_mm=660.4, width_mm=660.4, depth_mm=660.4, D_mm=914.4, EC="VCB"),
    "LV switchgear": dict(gap_mm=32, height_mm=508, width_mm=508, depth_mm=508, D_mm=609.6, EC="VCB"),
    "LV MCC / panelboard (shallow)": dict(gap_mm=25, height_mm=355.6, width_mm=304.8, depth_mm=190.5, D_mm=457.2, EC="VCB"),
    "LV MCC / panelboard (deep)": dict(gap_mm=25, height_mm=355.6, width_mm=304.8, depth_mm=254, D_mm=457.2, EC="VCB"),
    "cable junction box (shallow)": dict(gap_mm=13, height_mm=355.6, width_mm=304.8, depth_mm=190.5, D_mm=457.2, EC="VCB"),
    "cable junction box (deep)": dict(gap_mm=13, height_mm=355.6, width_mm=304.8, depth_mm=254, D_mm=457.2, EC="VCB"),
}

_MM_TO_IN = 0.03937  # the truncated factor printed in IEEE 1584-2018 Table 6 (Annex D uses it)
_E_AFB_J = 5.0208    # 1.2 cal/cm^2 in J/cm^2 (clause 4.7 uses 5.0 J/cm^2 ~ 1.2 cal/cm^2)
_J_PER_CAL = 4.184


def _poly(coeffs, x):
    s = 0.0
    for c in coeffs:
        s = s * x + c
    return s


def _ec(ec: str) -> str:
    e = str(ec).upper().strip()
    if e not in ELECTRODE_CONFIGS:
        raise ValueError(f"electrode configuration {ec!r}: use one of {ELECTRODE_CONFIGS}")
    return e


def _interp_v(voc_kv: float, x600: float, x2700: float, x14300: float) -> float:
    """IEEE 1584-2018 Eq. 16-18 (current), 19-21 (energy), 22-24 (boundary)."""
    x1 = (x2700 - x600) / 2.1 * (voc_kv - 2.7) + x2700
    x2 = (x14300 - x2700) / 11.6 * (voc_kv - 14.3) + x14300
    x3 = x1 * (2.7 - voc_kv) / 2.1 + x2 * (voc_kv - 0.6) / 2.1
    return x3 if voc_kv <= 2.7 else x2


def _iarc_int(ec, v_ref, ibf_ka, g_mm):
    k = _T1[(ec, v_ref)]
    return 10 ** (k[0] + k[1] * math.log10(ibf_ka) + k[2] * math.log10(g_mm)) * _poly(k[3:], ibf_ka)


def _e_int(ec, v_ref, t_ms, g_mm, iarc_num, ibf, iarc_log, d_mm, cf):
    k = _TE[v_ref][ec]
    den = _poly(k[3:10], ibf) * ibf  # k4 Ibf^7 + ... + k10 Ibf
    expo = (k[0] + k[1] * math.log10(g_mm) + k[2] * iarc_num / den + k[10] * math.log10(ibf)
            + k[11] * math.log10(d_mm) + k[12] * math.log10(iarc_log) + math.log10(1 / cf))
    return 12.552 / 50 * t_ms * 10 ** expo


def _afb_from_e(e_j, d_mm, k12):
    # E = F D^k12  ->  D_B = (5.0208/F)^(1/k12)
    return (_E_AFB_J / (e_j / d_mm ** k12)) ** (1 / k12)


@strict(V_oc="V")
def variation_factor(V_oc, electrode_config) -> float:
    """Arcing-current variation correction factor VarCf, IEEE 1584-2018 Eq. 2 with Table 2
    (polynomial in Voc [kV]). Reduced arcing current Iarc_min = Iarc (1 - 0.5 VarCf)."""
    return _poly(_T2[_ec(electrode_config)], mag(V_oc, "kV"))


@strict(V_oc="V", height="mm", width="mm", depth="mm")
def enclosure_correction_factor(V_oc, electrode_config, height, width, depth) -> dict:
    """Enclosure size correction factor CF, IEEE 1584-2018 clause 4.8 (Table 6 rules, Eq. 11-15,
    Table 7).

    - Open-air configurations (VOA, HOA): CF = 1.
    - "Shallow" enclosure: Voc < 600 V and H < 508 mm and W < 508 mm and depth <= 203.2 mm;
      otherwise "typical".
    - Width_1/Height_1 per Table 6 (dims < 508 mm -> 20 in for typical, actual for shallow;
      508-660.4 mm -> actual; 660.4-1244.6 mm -> Eq. 11/12 (VCB height: actual); > 1244.6 mm ->
      Eq. 11/12 at 1244.6 mm (VCB height: 49 in)). Eq. 11/12:
      dim_1 = (660.4 + (dim - 660.4) (Voc + A)/B) / 25.4 [in], (A, B) = VCB (4, 20),
      VCBB (10, 24), HCB (10, 22).
    - EES = (Height_1 + Width_1)/2 [in] (Eq. 13); typical CF = b1 EES^2 + b2 EES + b3 (Eq. 14),
      shallow CF = 1/(b1 EES^2 + b2 EES + b3) (Eq. 15).
    The mm->in factor 0.03937 printed in Table 6 is used so Annex D is reproduced exactly.
    Returns {"CF", "enclosure_type", "width_1_in", "height_1_in", "EES_in"}."""
    ec = _ec(electrode_config)
    if ec in ("VOA", "HOA"):
        return {"CF": 1.0, "enclosure_type": "open air", "width_1_in": None, "height_1_in": None,
                "EES_in": None}
    v = mag(V_oc, "kV")
    h, w, d = mag(height, "mm"), mag(width, "mm"), mag(depth, "mm")
    etype = "shallow" if (v < 0.6 and h < 508 and w < 508 and d <= 203.2) else "typical"
    A, B = _AB[ec]

    def eq11(dim):
        return (660.4 + (dim - 660.4) * (v + A) / B) / 25.4

    def dim1(x, is_height):
        if x < 508:
            return 20.0 if etype == "typical" else _MM_TO_IN * x
        if x <= 660.4:
            return _MM_TO_IN * x
        if x <= 1244.6:
            return _MM_TO_IN * x if (is_height and ec == "VCB") else eq11(x)
        return 49.0 if (is_height and ec == "VCB") else eq11(1244.6)

    w1, h1 = dim1(w, False), dim1(h, True)
    ees = (w1 + h1) / 2
    b = _T7[(etype, ec)]
    x = b[0] * ees ** 2 + b[1] * ees + b[2]
    cf = x if etype == "typical" else 1 / x
    return {"CF": cf, "enclosure_type": etype, "width_1_in": w1, "height_1_in": h1, "EES_in": ees}


def _check_range(v_kv, ibf_ka, g_mm, d_mm, w_mm, h_mm):
    errs = []
    if not 0.208 <= v_kv <= 15.0:
        errs.append(f"Voc {v_kv * 1000:.0f} V outside 208 V - 15 kV")
    if v_kv <= 0.6:
        if not 0.5 <= ibf_ka <= 106:
            errs.append(f"Ibf {ibf_ka:.3f} kA outside 0.5-106 kA (<= 600 V)")
        if not 6.35 <= g_mm <= 76.2:
            errs.append(f"gap {g_mm} mm outside 6.35-76.2 mm (<= 600 V)")
    else:
        if not 0.2 <= ibf_ka <= 65:
            errs.append(f"Ibf {ibf_ka:.3f} kA outside 0.2-65 kA (> 600 V)")
        if not 19.05 <= g_mm <= 254:
            errs.append(f"gap {g_mm} mm outside 19.05-254 mm (> 600 V)")
    if d_mm < 305:
        errs.append(f"working distance {d_mm} mm < 305 mm")
    if w_mm is not None and w_mm < 4 * g_mm:
        errs.append("enclosure width < 4 x gap")
    if errs:
        raise ValueError("outside the IEEE 1584-2018 model range (clause 4.2): " + "; ".join(errs)
                         + " (pass check_range=False to override)")


@strict(V_oc="V", I_bf="A", gap="mm")
def arcing_current(V_oc, I_bf, gap, electrode_config="VCB", reduced=False, check_range=True) -> dict:
    """IEEE 1584-2018 final average rms arcing current (Eq. 1 with Table 1, then Eq. 16-18 for
    600 V < Voc <= 15 kV or Eq. 25 for Voc <= 600 V). reduced=True applies the variation factor:
    Iarc_min = Iarc (1 - 0.5 VarCf) (Eq. 2), applied to each intermediate value for > 600 V and to
    the final value for <= 600 V (as in Annex D).

    Returns {"I_arc", "I_arc_600", "I_arc_2700", "I_arc_14300" (None for LV), "VarCf", "reduced"}.
    I_arc_600 returned for LV is the FULL intermediate value (Eq. 6 uses it even in the reduced
    case)."""
    ec = _ec(electrode_config)
    v, ibf, g = mag(V_oc, "kV"), mag(I_bf, "kA"), mag(gap, "mm")
    if check_range:
        _check_range(v, ibf, g, 305, None, None)
    var = variation_factor(V_oc, ec)
    fac = (1 - 0.5 * var) if reduced else 1.0
    i600 = _iarc_int(ec, 0.6, ibf, g)
    if v <= 0.6:
        x = (0.6 / v) ** 2 * (1 / i600 ** 2 - (0.6 ** 2 - v ** 2) / (0.6 ** 2 * ibf ** 2))
        ia = 1 / math.sqrt(x) * fac
        return {"I_arc": Q_(ia, "kA"), "I_arc_600": Q_(i600, "kA"), "I_arc_2700": None,
                "I_arc_14300": None, "VarCf": var, "reduced": reduced}
    i2700 = _iarc_int(ec, 2.7, ibf, g) * fac
    i14300 = _iarc_int(ec, 14.3, ibf, g) * fac
    i600 *= fac
    ia = _interp_v(v, i600, i2700, i14300)
    return {"I_arc": Q_(ia, "kA"), "I_arc_600": Q_(i600, "kA"), "I_arc_2700": Q_(i2700, "kA"),
            "I_arc_14300": Q_(i14300, "kA"), "VarCf": var, "reduced": reduced}


@dataclass
class ArcFlashResult:
    """One IEEE 1584-2018 case (full or reduced arcing current)."""
    case: str
    I_arc: "Q_"
    T_arc: "Q_"
    E: "Q_"                 # J/cm^2
    E_cal: "Q_"             # cal/cm^2
    AFB: "Q_"               # mm
    CF: float
    VarCf: float
    intermediate: dict = field(default_factory=dict)


@strict(V_oc="V", I_bf="A", gap="mm", working_distance="mm", T_arc="s", height="mm", width="mm",
        depth="mm")
def incident_energy(V_oc, I_bf, gap, working_distance, T_arc, electrode_config="VCB",
                    height=None, width=None, depth=None, reduced=False,
                    check_range=True) -> ArcFlashResult:
    """IEEE 1584-2018 incident energy E (Eq. 3-6, Tables 3-5, interpolated by Eq. 19-21) and
    arc-flash boundary (Eq. 7-10, 22-24) for ONE case. T_arc is the arc duration (protective
    device clearing time read from the TCC at the arcing current of this case; IEEE 1584-2018
    6.9.1 notes 2 s as a reasonable maximum where egress is possible - cap it yourself).

    Enclosure height/width/depth are required for box configurations (VCB, VCBB, HCB) and ignored
    for VOA/HOA. reduced=True evaluates the Iarc_min case (variation factor).
    Returns ArcFlashResult with E in J/cm^2 and cal/cm^2, AFB in mm and the intermediate values."""
    ec = _ec(electrode_config)
    v, ibf, g = mag(V_oc, "kV"), mag(I_bf, "kA"), mag(gap, "mm")
    dmm, tms = mag(working_distance, "mm"), mag(T_arc, "ms")
    if ec in ("VOA", "HOA"):
        cfd = {"CF": 1.0}
        wmm = None
    else:
        if height is None or width is None or depth is None:
            raise ValueError(f"{ec}: enclosure height, width and depth are required")
        cfd = enclosure_correction_factor(V_oc, ec, height, width, depth)
        wmm = mag(width, "mm")
    if check_range:
        _check_range(v, ibf, g, dmm, wmm, None)
    cf = cfd["CF"]
    ia = arcing_current(V_oc, I_bf, gap, ec, reduced=reduced, check_range=False)
    inter = {"CF": cfd, **{k: ia[k] for k in ("I_arc_600", "I_arc_2700", "I_arc_14300")}}
    if v <= 0.6:
        iarc = ia["I_arc"].to("kA").magnitude
        i600 = ia["I_arc_600"].to("kA").magnitude
        e = _e_int(ec, 0.6, tms, g, i600, ibf, iarc, dmm, cf)
        afb = _afb_from_e(e, dmm, _TE[0.6][ec][11])
    else:
        es, afbs = {}, {}
        for vr, key in ((0.6, "I_arc_600"), (2.7, "I_arc_2700"), (14.3, "I_arc_14300")):
            ii = ia[key].to("kA").magnitude
            es[vr] = _e_int(ec, vr, tms, g, ii, ibf, ii, dmm, cf)
            afbs[vr] = _afb_from_e(es[vr], dmm, _TE[vr][ec][11])
        e = _interp_v(v, es[0.6], es[2.7], es[14.3])
        afb = _interp_v(v, afbs[0.6], afbs[2.7], afbs[14.3])
        inter.update({"E_600": Q_(es[0.6], "J/cm**2"), "E_2700": Q_(es[2.7], "J/cm**2"),
                      "E_14300": Q_(es[14.3], "J/cm**2"), "AFB_600": Q_(afbs[0.6], "mm"),
                      "AFB_2700": Q_(afbs[2.7], "mm"), "AFB_14300": Q_(afbs[14.3], "mm")})
    return ArcFlashResult("reduced" if reduced else "full", ia["I_arc"], Q_(tms, "ms"),
                          Q_(e, "J/cm**2"), Q_(e / _J_PER_CAL, "cal/cm**2"), Q_(afb, "mm"),
                          cf, ia["VarCf"], inter)


@strict(V_oc="V", I_bf="A", gap="mm", working_distance="mm", T_arc_full="s", T_arc_reduced="s",
        height="mm", width="mm", depth="mm")
def arc_flash_study(V_oc, I_bf, gap, working_distance, T_arc_full, T_arc_reduced,
                    electrode_config="VCB", height=None, width=None, depth=None,
                    check_range=True) -> dict:
    """Both IEEE 1584-2018 cases at one bus: the full arcing current with its clearing time
    T_arc_full, and the reduced arcing current (variation factor) with its own clearing time
    T_arc_reduced (read from the upstream device TCC at each arcing current: use
    ``arcing_current`` first, then ``protection.trip_time``). The governing case is the larger
    incident energy (clause 4.9/Annex D). Returns {"full", "reduced", "governing", "E_cal",
    "AFB", "ppe_category"}."""
    full = incident_energy(V_oc, I_bf, gap, working_distance, T_arc_full, electrode_config,
                           height, width, depth, False, check_range)
    red = incident_energy(V_oc, I_bf, gap, working_distance, T_arc_reduced, electrode_config,
                          height, width, depth, True, check_range)
    gov = full if full.E >= red.E else red
    return {"full": full, "reduced": red, "governing": gov.case, "E": gov.E, "E_cal": gov.E_cal,
            "AFB": gov.AFB, "AFB_in": gov.AFB.to("inch"),
            "ppe_category": ppe_category(gov.E_cal)}


@strict(E="J/cm**2")
def ppe_category(E, thresholds=None) -> dict:
    """Map incident energy to an NFPA 70E arc-flash PPE category by arc rating.

    Default thresholds are the minimum arc ratings of NFPA 70E (2018/2021/2024) Table
    130.7(C)(15)(c): Cat 1 = 4, Cat 2 = 8, Cat 3 = 25, Cat 4 = 40 cal/cm^2. E < 1.2 cal/cm^2 is
    below the arc-flash boundary threshold (category 0 / no arc-rated PPE required by 130.7(C)(15)
    - verify the edition). Above 40 cal/cm^2 no PPE category applies ("exceeds Cat 4" - de-energize).
    NOTE: NFPA 70E does not permit mixing the incident-energy method with the PPE category
    method; this mapping is the common labeling convention (minimum arc rating >= E). Pass
    ``thresholds`` as [(limit_cal, label), ...] to use the owner's table.
    Returns {"category", "E_cal", "min_arc_rating_cal"}."""
    e = mag(E, "cal/cm**2")
    tbl = thresholds or [(1.2, "below 1.2 cal/cm^2 (no arc-rated PPE required)"), (4, "1"),
                         (8, "2"), (25, "3"), (40, "4")]
    for lim, lab in tbl:
        if e <= lim:
            return {"category": lab, "E_cal": e, "min_arc_rating_cal": lim}
    return {"category": "exceeds Category 4 (> 40 cal/cm^2): no PPE category; de-energize",
            "E_cal": e, "min_arc_rating_cal": None}


@strict(E_at_D="J/cm**2", D="mm", D_new="mm")
def energy_at_distance(E_at_D, D, D_new, V_oc=None, electrode_config="VCB") -> "Q_":
    """Scale an LV (<= 600 V) IEEE 1584-2018 incident energy to another working distance:
    E is proportional to D^k12 (k12 = distance exponent of Table 3, e.g. -1.598 for VCB).
    For > 600 V the exponent differs per intermediate voltage, so rerun incident_energy instead."""
    if V_oc is not None and mag(V_oc, "V") > 600:
        raise ValueError("energy_at_distance is exact only for Voc <= 600 V; rerun incident_energy")
    k12 = _TE[0.6][_ec(electrode_config)][11]
    return (E_at_D * (mag(D_new, "mm") / mag(D, "mm")) ** k12).to("J/cm**2")
