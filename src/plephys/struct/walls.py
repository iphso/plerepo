"""In-plane stiffness of shear-wall piers and jointed precast wall segments (springs for a
diaphragm model).

* ``pier_stiffness`` - single pier, cantilever (fixed base, free top) or fixed-fixed, flexure
  plus shear:  cantilever  k = 1 / (h^3/(3 E I) + h/(G Av))
               fixed-fixed k = 1 / (h^3/(12 E I) + h/(G Av))
  with Av = A / form_factor (form factor 1.2 for a rectangle, i.e. k = 1/(h^3/3EI + 1.2h/GA))
  or Av = av_fraction A (5/6 A is the same thing).  Reference: e.g. Paulay & Priestley (1992)
  sec. 5.3; Drysdale/Hamid "Masonry Structures" pier rigidity; ACI 318 / TMS 402 commentary.
* ``ec_normal_weight`` - Ec = 57,000 sqrt(f'c) psi (ACI 318-19 19.2.2.1(b)).
* ``jointed_segment`` - a run of precast panels, each a cantilever with top DOFs (u, v, theta),
  tied to a common top displacement by the roof chord and coupled by vertical shear
  connectors at the panel joints (slip = (v_i + theta_i L_i/2) - (v_i+1 - theta_i+1 L_i+1/2)).
  Condensing on the common u gives k_seg; the unit-force state gives joint shears, panel base
  moments and axial forces.  This is the panel-joint model of e.g. a project diaphragm
  analysis protocol (DAP-2 Stage A type); with no connectors it reduces to the sum of the
  pier stiffnesses (independent check, tested).
"""

from __future__ import annotations

import math

import numpy as np

from ..units import Q_, mag, q


def ec_normal_weight(fc) -> "Q_":
    """Ec = 57,000 sqrt(f'c [psi]) psi, normal-weight concrete (ACI 318-19 19.2.2.1(b))."""
    return Q_(57000.0 * math.sqrt(mag(fc, "psi")), "psi").to("ksi")


def pier_stiffness(h, L, t, E, G=None, fixity="cantilever", form_factor=1.2, av_fraction=None,
                   I_factor=1.0) -> dict:
    """In-plane lateral stiffness of a rectangular pier of height h, length L, thickness t.

    G defaults to E / (2 (1 + 0.2)) = 0.4167 E.  Shear area Av = A / form_factor, or
    av_fraction x A if given.  I = I_factor t L^3 / 12 (I_factor e.g. 0.5 for cracked walls).
    Returns k and the flexural / shear flexibilities.
    """
    hh, LL, tt = mag(h, "inch"), mag(L, "inch"), mag(t, "inch")
    Ek = mag(E, "ksi")
    Gk = mag(G, "ksi") if G is not None else Ek / 2.4
    if min(hh, LL, tt) <= 0:
        raise ValueError("h, L, t must be > 0")
    I = float(I_factor) * tt * LL**3 / 12
    A = tt * LL
    Av = A * float(av_fraction) if av_fraction is not None else A / float(form_factor)
    c = {"cantilever": 3.0, "fixed": 12.0}.get(fixity)
    if c is None:
        raise ValueError("fixity must be 'cantilever' or 'fixed'")
    ff = hh**3 / (c * Ek * I)
    fs = hh / (Gk * Av)
    return {"k": Q_(1 / (ff + fs), "kip/inch"), "flexure": Q_(ff, "inch/kip"), "shear": Q_(fs, "inch/kip"),
            "I": Q_(I, "inch**4"), "Av": Q_(Av, "inch**2")}


def jointed_segment(lengths, h, t, E, G=None, joint_k=Q_(0, "kip/inch"), I_factor=1.0,
                    av_fraction=5 / 6, solid_fraction=None) -> dict:
    """Lateral stiffness and internal forces of a segment of precast panels side by side.

    lengths: panel lengths (left to right); h cantilever height to the diaphragm; t thickness.
    Each panel: fuu = h^3/(3 E I) + h/(G Av), fu-theta = h^2/(2 E I), ftheta-theta = h/(E I),
    kvv = E A / h (gross A), I = I_factor t L^3/12, Av = av_fraction t L.
    joint_k: vertical shear-spring stiffness of each joint (number of connectors x connector
    stiffness) - scalar for all joints or a list of len(lengths) - 1.
    solid_fraction: optional per-panel factor on the flexural and shear rigidities (spandrel
    openings not reaching the foundation).
    Returns k_seg, and per unit segment force: joint shears, panel shears P, base moments
    (P h + top moment) and axial forces.
    """
    Ls = [mag(x, "inch") for x in lengths]
    n = len(Ls)
    if n == 0:
        raise ValueError("need at least one panel")
    hh, tt, Ek = mag(h, "inch"), mag(t, "inch"), mag(E, "ksi")
    Gk = mag(G, "ksi") if G is not None else Ek / 2.4
    if isinstance(joint_k, (list, tuple)):
        kj = [mag(k, "kip/inch") for k in joint_k]
        if len(kj) != n - 1:
            raise ValueError("joint_k list must have len(lengths) - 1 entries")
    else:
        kj = [mag(joint_k, "kip/inch")] * (n - 1)
    sf = [1.0] * n if solid_fraction is None else [float(s) for s in solid_fraction]
    N = 1 + 2 * n
    K = np.zeros((N, N))
    Kps, kvvs = [], []
    for i, L in enumerate(Ls):
        EI = Ek * float(I_factor) * tt * L**3 / 12 * sf[i]
        GAv = Gk * float(av_fraction) * tt * L * sf[i]
        fuu = hh**3 / (3 * EI) + hh / GAv
        fut = hh**2 / (2 * EI)
        ftt = hh / EI
        Kp = np.linalg.inv(np.array([[fuu, -fut], [-fut, ftt]]))
        kvv = Ek * tt * L / hh
        d = [0, 1 + n + i]
        K[np.ix_(d, d)] += Kp
        K[1 + i, 1 + i] += kvv
        Kps.append(Kp)
        kvvs.append(kvv)
    for j in range(n - 1):
        a = np.zeros(N)
        a[1 + j], a[1 + n + j] = 1.0, Ls[j] / 2
        a[2 + j], a[2 + n + j] = -1.0, Ls[j + 1] / 2
        K += kj[j] * np.outer(a, a)
    F = np.zeros(N)
    F[0] = 1.0
    U = np.linalg.solve(K, F)
    joints = []
    for j in range(n - 1):
        s = U[1 + j] + U[1 + n + j] * Ls[j] / 2 - (U[2 + j] - U[2 + n + j] * Ls[j + 1] / 2)
        joints.append(abs(kj[j] * s))
    P, Mb, Ax = [], [], []
    for i in range(n):
        Pi, Mi = Kps[i] @ np.array([U[0], U[1 + n + i]])
        P.append(Pi)
        Mb.append(abs(Pi * hh + Mi))
        Ax.append(kvvs[i] * U[1 + i])
    return {"k_seg": Q_(1 / U[0], "kip/inch"), "joint_shear_per_kip": joints, "panel_shear_per_kip": P,
            "base_moment_per_kip": Q_(np.array(Mb), "inch"), "axial_per_kip": Ax}


def pier_drift_ok(V, k, h, limit_ratio=400.0) -> dict:
    """Pier top drift V/k against h / limit_ratio (e.g. h/400)."""
    d = (q(V) / q(k)).to("inch")
    lim = (q(h) / float(limit_ratio)).to("inch")
    return {"drift": d, "limit": lim, "ok": d <= lim}


def panel_overturning(V, h, W_panel, L, dead_factor=0.6, tiedown_capacity=None) -> dict:
    """Rigid-panel overturning about the toe: OTM = V h, resisting 0.6 W L/2 (ASD 0.6D + 0.6W
    or 0.6D + 0.7E as the caller's factors).  If insufficient, the tie-down force required at
    lever arm L is (OTM - resisting)/L, compared with tiedown_capacity if given."""
    otm = (q(V) * q(h)).to("kip*ft")
    rm = (float(dead_factor) * q(W_panel) * q(L) / 2).to("kip*ft")
    need = max(mag(otm - rm, "kip*ft"), 0.0) / mag(L, "ft")
    out = {"OTM": otm, "resisting": rm, "stable": otm <= rm, "T_required": Q_(need, "kip")}
    if tiedown_capacity is not None:
        out["tiedown_ok"] = need <= mag(tiedown_capacity, "kip")
    return out
