"""Eccentric / combined / strap footings (plephys.struct.footings), pile caps
(plephys.struct.pile_cap) and the ACI 318-19 25.4.2.2 Ktr rule.

Published worked examples:
* [SP-CF] StructurePoint, "Reinforced Concrete Column Combined Footing Analysis and Design"
  (ACI 318-14; hand solution after Wight, Reinforced Concrete Mechanics and Design, 7th ed.):
  exterior column 24 x 16 in (D 200, L 150 kip), interior 24 x 24 in (D 300, L 225 kip),
  centres 20 ft apart, exterior column face at the property line, footing 25 ft 4 in x 8 ft,
  fc' 3000 psi. Table 1 (h 36 in, d 32.5 in): exterior b1 32.25, b2 56.5, cAB 8.6 in,
  Jc 620,710 in^4, gamma_v 0.335, Mu 579 kip-ft, vu 192 psi; interior Jc 4,231,103 in^4,
  gamma_v 0.4, vu 80.2 psi; phi vc 164.3 psi. Table 2 (h 40 in): Mu- 2,100 kip-ft, As 13.4 in^2.
* [SP-PC] StructurePoint, "Pile Supported Foundation (Pile Cap) Analysis and Design"
  (ACI 318-14, Sep 2018; after Fanella, Reinforced Concrete Structures 2nd ed., Ex 10.13):
  8 piles 12 in, cap 8.5 x 7.75 ft, column 22 in, d 26 in, h 33 in, fc' 4000 psi,
  Pu 910 kip, R 114 kip/pile. The pile layout was recovered from the stated moment arms:
  rows y = +/-31.5 in at x = 0, +/-36 in, and two piles at (+/-18, 0).
  Results: two-way Vu 684 / phiVc 947 kip; one-way E/W Vu 96 / 229 kip and N/S 15 / 252 kip
  (the example rounds the interpolated pile shares to 48 and 5 kip); corner pile phiVc
  295 kip; Mux 584.3 and Muy 541.5 kip-ft; As 5.08 and 4.71 in^2; As,min 6.06 and 5.52 in^2.
The other checks are closed-form statics and a second, independent method (brute-force grid
integration of the pressure field and textbook formulas).
"""

import math

import numpy as np
import pytest

from plephys.struct import concrete as c
from plephys.struct import footings as f
from plephys.struct import pile_cap as pc
from plephys.units import Q_, UnitsError, mag

IN, FT, KIP = "inch", "ft", "kip"


def I(v):  # noqa: E743
    return Q_(v, IN)


# ------------------------------------------------------------------ soil pressure
def test_pressure_within_kern_matches_textbook_formula():
    P, B, L = Q_(200, KIP), Q_(6, FT), Q_(8, FT)
    r = f.footing_pressure(P, B, L, My=Q_(150, "kip*ft"), Mx=Q_(50, "kip*ft"))
    ex, ey = 0.75, 0.25
    q0 = 200000 / 48
    assert r["case"] == "trapezoidal" and r["within_kern"]
    assert mag(r["qmax"], "psf") == pytest.approx(q0 * (1 + 6 * ex / 8 + 6 * ey / 6))
    assert mag(r["qmin"], "psf") == pytest.approx(q0 * (1 - 6 * ex / 8 - 6 * ey / 6))
    assert r["contact_fraction"] == pytest.approx(1.0)
    # Meyerhof effective area
    assert mag(r["L_eff"], FT) == pytest.approx(8 - 1.5) and mag(r["B_eff"], FT) == pytest.approx(5.5)


def test_pressure_uniform_and_kern_edge_triangular():
    r = f.footing_pressure(Q_(100, KIP), Q_(5, FT), Q_(5, FT))
    assert r["case"] == "uniform" and mag(r["qmax"], "psf") == pytest.approx(4000)
    t = f.footing_pressure(Q_(100, KIP), Q_(5, FT), Q_(6, FT), ex=Q_(1, FT))
    assert t["case"] == "triangular" and mag(t["qmin"], "psf") == pytest.approx(0, abs=1e-6)
    assert mag(t["qmax"], "psf") == pytest.approx(2 * 100000 / 30)


@pytest.mark.parametrize("e", [1.5, 2.0, 2.6])
def test_one_way_partial_contact_matches_closed_form(e):
    P, B, L = Q_(120, KIP), Q_(5, FT), Q_(8, FT)
    num = f.footing_pressure(P, B, L, ex=Q_(e, FT))
    cf = f.footing_pressure_one_way(P, B, L, Q_(e, FT))
    assert num["case"] == "partial contact (one-way)" and not cf["full_contact"]
    assert mag(num["qmax"], "psf") == pytest.approx(mag(cf["qmax"], "psf"), rel=1e-7)
    assert mag(num["contact_length"], FT) == pytest.approx(3 * (4 - e))
    assert mag(num["contact_area"], "ft**2") == pytest.approx(5 * 3 * (4 - e), rel=1e-7)


def test_biaxial_corner_triangle_closed_form():
    # contact is a triangle at one corner: legs x0 = 4(L/2-ex), y0 = 4(B/2-ey), qmax = 6P/(x0 y0)
    P, B, L, ex, ey = 100000.0, 6.0, 8.0, 3.0, 2.2
    r = f.footing_pressure(Q_(P, "lbf"), Q_(B, FT), Q_(L, FT), ex=Q_(ex, FT), ey=Q_(ey, FT))
    x0, y0 = 4 * (L / 2 - ex), 4 * (B / 2 - ey)
    assert x0 <= L and y0 <= B
    assert r["case"] == "partial contact (biaxial)"
    assert mag(r["qmax"], "psf") == pytest.approx(6 * P / (x0 * y0), rel=1e-7)
    assert mag(r["contact_area"], "ft**2") == pytest.approx(x0 * y0 / 2, rel=1e-7)


def test_biaxial_partial_contact_equilibrium_by_grid_integration():
    # second method: integrate the returned pressure plane (clipped at 0) on a fine grid
    P, B, L = 100000.0, 6.0, 8.0
    r = f.footing_pressure(Q_(P, "lbf"), Q_(B, FT), Q_(L, FT), My=Q_(200, "kip*ft"),
                           Mx=Q_(100, "kip*ft"))
    pl = r["plane_psf"]
    n = 1200
    xs = (np.arange(n) + 0.5) / n * L - L / 2
    ys = (np.arange(n) + 0.5) / n * B - B / 2
    X, Y = np.meshgrid(xs, ys)
    q = np.maximum(0, pl["q0"] + pl["dq_dx_per_ft"] * X + pl["dq_dy_per_ft"] * Y)
    dA = (L / n) * (B / n)
    assert q.sum() * dA == pytest.approx(P, rel=1e-4)
    assert (q * X).sum() * dA == pytest.approx(200000, rel=1e-4)
    assert (q * Y).sum() * dA == pytest.approx(100000, rel=1e-4)
    assert 0 < r["contact_fraction"] < 1


def test_pressure_units_and_overturning():
    with pytest.raises(UnitsError):
        f.footing_pressure(100, Q_(5, FT), Q_(5, FT))
    with pytest.raises(ValueError):
        f.footing_pressure(Q_(100, KIP), Q_(5, FT), Q_(5, FT), ex=Q_(2.5, FT))


# ------------------------------------------------------------------ stability
def test_footing_stability_hand_calc():
    # 10 ft long wall footing strip: N = 60 kip, H = 15 kip at 8 ft height -> Mot = 120 kip-ft
    r = f.footing_stability(Q_(60, KIP), Q_(15, KIP), Q_(4, FT), Q_(10, FT), mu=0.45,
                            M_overturning=Q_(120, "kip*ft"), passive=Q_(5, KIP))
    assert r["FS_sliding"] == pytest.approx((0.45 * 60 + 5) / 15)
    assert r["FS_overturning"] == pytest.approx(300 / 120)
    assert mag(r["resultant_from_toe"], FT) == pytest.approx((300 - 120) / 60)
    assert mag(r["e"], FT) == pytest.approx(2.0) and not r["in_middle_third"]
    u = f.footing_stability(Q_(60, KIP), Q_(0, KIP), Q_(4, FT), Q_(10, FT), mu=0.45,
                            uplift=Q_(30, KIP))
    assert u["FS_uplift"] == pytest.approx(2.0)


# ------------------------------------------------------------------ eccentric footing strength
def test_concentric_forces_match_spread_footing_statics():
    # 10 x 10 ft, 24 in column, Pu 800 kip, d 20 in
    r = f.eccentric_footing_forces(Q_(800, KIP), Q_(10, FT), Q_(10, FT), I(24), I(24), I(20))
    qu = 800 / 100  # ksf
    cant = (10 - 2) / 2
    assert mag(r["Mu_L_direction"], "kip*ft") == pytest.approx(qu * 10 * cant**2 / 2)
    assert mag(r["Vu_one_way_L"], KIP) == pytest.approx(qu * 10 * (cant - 20 / 12))
    assert mag(r["two_way"]["Vu"], KIP) == pytest.approx(800 - qu * (44 / 12) ** 2)
    assert mag(r["two_way"]["Msc_about_y"], "kip*ft") == pytest.approx(0, abs=1e-9)


def test_uniaxial_moment_face_moment_by_trapezoid_integration():
    # Pu 600 kip, Muy 300 kip-ft on 8 (B) x 12 (L) ft: q(x) = 6.25 (1 + 12 e x / L^2) ksf, e 0.5
    Pu, Muy, B, L, c1 = 600.0, 300.0, 8.0, 12.0, 2.0
    r = f.eccentric_footing_forces(Q_(Pu, KIP), Q_(B, FT), Q_(L, FT), Q_(c1, FT), Q_(c1, FT),
                                   I(24), Muy=Q_(Muy, "kip*ft"))
    q0, e = Pu / (B * L), Muy / Pu

    def q(x):
        return q0 * (1 + 12 * e * x / L**2)
    xs = np.linspace(c1 / 2, L / 2, 20001)
    M = np.trapezoid(q(xs) * (xs - c1 / 2), xs) * B
    assert mag(r["faces"]["+L"]["Mu"], "kip*ft") == pytest.approx(M, rel=1e-6)
    assert r["faces"]["+L"]["Mu"] > r["faces"]["-L"]["Mu"]
    # unbalanced moment = applied moment minus the soil moment inside the critical section
    hx, hy = (c1 + 2) / 2, (c1 + 2) / 2
    inside = np.trapezoid(q(np.linspace(-hx, hx, 20001)) * np.linspace(-hx, hx, 20001),
                          np.linspace(-hx, hx, 20001)) * 2 * hy
    assert mag(r["two_way"]["Msc_about_y"], "kip*ft") == pytest.approx(Muy - inside, rel=1e-6)


def test_check_eccentric_footing_runs_and_moment_raises_punching():
    kw = dict(P_service=Q_(450, KIP), Pu=Q_(620, KIP), B=Q_(9, FT), L=Q_(11, FT), h=I(30),
              c1=I(20), c2=I(20), fc=Q_(4000, "psi"), qa=Q_(6000, "psf"))
    a = f.check_eccentric_footing(**kw)
    b = f.check_eccentric_footing(**kw, My_service=Q_(300, "kip*ft"), Muy=Q_(420, "kip*ft"))
    assert b["two_way"]["vu"] > a["two_way"]["vu"]
    assert b["service_pressure"]["qmax"] > a["service_pressure"]["qmax"]
    assert b["L_bars"]["Mu"] > a["L_bars"]["Mu"]


# ------------------------------------------------------------------ moment transfer section
def test_moment_transfer_section_sp_cf_table1():
    e = f.punching_moment_transfer_section(I(16), I(24), I(32.5), "edge")
    assert mag(e["b1"], IN) == pytest.approx(32.25) and mag(e["b2"], IN) == pytest.approx(56.5)
    assert mag(e["cAB"], IN) == pytest.approx(8.6, abs=0.01)
    assert mag(e["Jc"], "inch**4") == pytest.approx(620710, rel=1e-5)
    assert e["gamma_v"] == pytest.approx(0.335, abs=5e-4)
    i = f.punching_moment_transfer_section(I(24), I(24), I(32.5), "interior")
    assert mag(i["Jc"], "inch**4") == pytest.approx(4231103, rel=1e-6)
    assert i["gamma_v"] == pytest.approx(0.4)


# ------------------------------------------------------------------ combined footing [SP-CF]
def _spcf(h):
    return f.check_combined_footing(Q_(480, KIP), Q_(720, KIP), Q_(8 / 12, FT), Q_(20 + 8 / 12, FT),
                                    Q_(25 + 4 / 12, FT), Q_(8, FT), I(h), I(16), I(24),
                                    Q_(3000, "psi"), c1t=I(24), c2t=I(24))


def test_combined_footing_size_sp_cf():
    r = f.combined_footing_size(Q_(350, KIP), Q_(525, KIP), Q_(20, FT), Q_(4318, "psf"),
                                Q_(8 / 12, FT))
    assert mag(r["L"], FT) == pytest.approx(25 + 4 / 12)  # 25 ft 4 in [SP-CF]
    assert mag(r["resultant_from_col1"], FT) == pytest.approx(12.0)
    assert mag(r["B"], FT) * mag(r["L"], FT) * 4318 == pytest.approx(875000)


def test_combined_footing_punching_with_moment_transfer_sp_cf():
    r = _spcf(36)
    ext, inter = r["columns"]
    assert mag(r["d"], IN) == pytest.approx(32.5)
    assert ext["location"] == "edge" and inter["location"] == "interior"
    assert mag(ext["Msc"], "kip*ft") == pytest.approx(579, rel=0.002)
    assert mag(ext["vu"], "psi") == pytest.approx(192, rel=0.003)
    assert mag(inter["vu"], "psi") == pytest.approx(80.2, rel=0.002)
    assert mag(ext["phi_vc"], "psi") == pytest.approx(164.3, rel=1e-3)
    assert not ext["two_way_ok"] and inter["two_way_ok"]  # [SP-CF]: 36 in fails at exterior


def test_combined_footing_negative_moment_and_steel_sp_cf():
    r = _spcf(40)
    assert mag(r["d"], IN) == pytest.approx(36.5)
    # statics gives 2,112 kip-ft; [SP-CF] reports 2,100 (reference / hand), 2,132 (spMats)
    assert mag(r["forces"]["M_neg_max"], "kip*ft") == pytest.approx(-2100, rel=0.01)
    assert mag(r["top_steel"]["As_req"], "inch**2") == pytest.approx(13.4, rel=0.01)
    assert mag(r["top_steel"]["As_min"], "inch**2") == pytest.approx(6.91, rel=0.002)
    assert all(col["two_way_ok"] for col in r["columns"])


def test_combined_footing_statics_closure_and_nonuniform_pressure():
    # resultant off centre -> linear soil line load; ends of the diagram must close to zero
    r = f.combined_footing_forces(Q_(400, KIP), Q_(600, KIP), Q_(1, FT), Q_(19, FT), Q_(24, FT),
                                  I(18), I(18), I(20))
    V, M = r["diagram"]["V"].to(KIP).magnitude, r["diagram"]["M"].to("kip*ft").magnitude
    assert V[-1] == pytest.approx(0, abs=1e-6) and M[-1] == pytest.approx(0, abs=1e-6)
    assert mag(r["w1"], "kip/ft**2") != 0
    assert mag(r["M_neg_max"], "kip*ft") == pytest.approx(M.min(), rel=1e-3)


def test_trapezoidal_combined_footing_centroid():
    r = f.combined_footing_size(Q_(500, KIP), Q_(300, KIP), Q_(16, FT), Q_(4000, "psf"),
                                Q_(1, FT), L=Q_(20, FT))
    B1, B2, L = mag(r["B1"], FT), mag(r["B2"], FT), 20.0
    assert (B1 + B2) / 2 * L == pytest.approx(200)
    xbar = L * (B1 + 2 * B2) / (3 * (B1 + B2))
    assert xbar == pytest.approx(1 + 300 * 16 / 800)
    assert B1 > B2 > 0


# ------------------------------------------------------------------ strap footing
def test_strap_footing_statics():
    P1, P2, S, q, L1, a = 300.0, 500.0, 18.0, 4000.0, 7.0, 0.75
    r = f.strap_footing(Q_(P1, KIP), Q_(P2, KIP), Q_(S, FT), Q_(q, "psf"), Q_(L1, FT), Q_(a, FT))
    e = L1 / 2 - a
    R1 = P1 * S / (S - e)
    assert mag(r["R1"], KIP) == pytest.approx(R1)
    assert mag(r["R1"], KIP) + mag(r["R2"], KIP) == pytest.approx(P1 + P2)
    # moment about the interior column vanishes: R1 (S - e) = P1 S
    assert mag(r["R1"], KIP) * (S - e) == pytest.approx(P1 * S)
    assert mag(r["B1"], FT) * L1 * q / 1000 == pytest.approx(R1)
    # max strap moment at zero shear x0 = P1 L1 / R1
    x0 = P1 * L1 / R1
    assert mag(r["strap_M_max"], "kip*ft") == pytest.approx(-P1 * (x0 / 2 - a))


# ------------------------------------------------------------------ pile caps
def _sp_piles():
    return [(I(x), I(y)) for x in (-36, 0, 36) for y in (-31.5, 31.5)] + [(I(-18), I(0)), (I(18), I(0))]


def test_pile_reactions_symmetric_formula_and_equilibrium():
    piles = [(I(x), I(y)) for x in (-30, 30) for y in (-30, 30)] + [(I(0), I(0))]
    r = pc.pile_reactions(Q_(400, KIP), piles, Mx=Q_(100, "kip*ft"), My=Q_(50, "kip*ft"))
    R = r["R"].to(KIP).magnitude
    # P/n +/- My x / sum x^2 +/- Mx y / sum y^2
    for (x, y), Ri in zip(piles, R):
        xv, yv = mag(x, IN), mag(y, IN)
        assert Ri == pytest.approx(80 + 600 * xv / 3600 + 1200 * yv / 3600)
    # asymmetric group: equilibrium only
    pa = [(I(0), I(0)), (I(48), I(0)), (I(0), I(36)), (I(60), I(40))]
    ra = pc.pile_reactions(Q_(300, KIP), pa, Mx=Q_(20, "kip*ft"), My=Q_(-40, "kip*ft"))["R"]
    Ra = ra.to(KIP).magnitude
    xs = np.array([0, 48, 0, 60.0])
    ys = np.array([0, 0, 36, 40.0])
    assert Ra.sum() == pytest.approx(300)
    assert (Ra * xs).sum() == pytest.approx(-480)
    assert (Ra * ys).sum() == pytest.approx(240)


def test_pile_shear_fraction_13_4_2_5():
    assert pc.pile_shear_fraction(I(6), I(12)) == 1.0
    assert pc.pile_shear_fraction(I(-6), I(12)) == 0.0
    assert pc.pile_shear_fraction(I(-5.5), I(12)) == pytest.approx(0.5 / 12)
    assert pc.pile_shear_fraction(I(-1), I(12)) == pytest.approx(5 / 12)


def test_pile_cap_sp_pc_fanella_10_13():
    r = pc.check_pile_cap(Q_(910, KIP), _sp_piles(), I(22), I(22), I(102), I(93), I(26), I(12),
                          Q_(4000, "psi"), h=I(33), reactions=[Q_(114, KIP)] * 8,
                          neglect_size_effect=True)
    tw = r["two_way_column"]
    assert mag(tw["Vu"], KIP) == pytest.approx(684)
    assert mag(tw["phiVc"], KIP) == pytest.approx(947, rel=1e-3)
    assert mag(r["one_way"]["+x"]["Vu"], KIP) == pytest.approx(2 * 114 * 5 / 12)  # 96 rounded
    assert mag(r["one_way"]["+x"]["phiVc"], KIP) == pytest.approx(229, rel=2e-3)
    assert mag(r["one_way"]["+y"]["Vu"], KIP) == pytest.approx(3 * 114 * 0.5 / 12)  # 15 rounded
    assert mag(r["one_way"]["+y"]["phiVc"], KIP) == pytest.approx(252, rel=2e-3)
    corner = [p for p in r["two_way_piles"] if p["kind"] == "corner"][0]
    assert mag(corner["phiVc"], KIP) == pytest.approx(295, rel=2e-3)
    fl = r["flexure"]
    assert mag(fl["+y"]["Mu"], "kip*ft") == pytest.approx(584.3, rel=1e-3)
    assert mag(fl["+x"]["Mu"], "kip*ft") == pytest.approx(541.5, rel=1e-3)
    assert mag(fl["+y"]["As_req"], "inch**2") == pytest.approx(5.08, rel=3e-3)
    assert mag(fl["+x"]["As_req"], "inch**2") == pytest.approx(4.71, rel=3e-3)
    assert mag(fl["+y"]["As_min"], "inch**2") == pytest.approx(6.06, rel=2e-3)
    assert mag(fl["+x"]["As_min"], "inch**2") == pytest.approx(5.52, rel=2e-3)
    assert r["ok"]


def test_pile_cap_d_21_counts_inner_piles_partially():
    # [SP-PC]: with d = 21 in the two inner piles are 3.5 in inside -> partial share counts
    r = pc.check_pile_cap(Q_(910, KIP), _sp_piles(), I(22), I(22), I(102), I(93), I(21), I(12),
                          Q_(4000, "psi"), reactions=[Q_(114, KIP)] * 8, neglect_size_effect=True)
    assert mag(r["two_way_column"]["Vu"], KIP) == pytest.approx(684 + 2 * 114 * 2.5 / 12)


def test_pile_cap_stm_tie_equals_beam_analogy():
    piles = [(I(x), I(y)) for x in (-30, 30) for y in (-30, 30)]
    z = 30.0
    s = pc.pile_cap_stm(Q_(800, KIP), piles, I(20), I(20), I(z), I(16), Q_(5000, "psi"))
    # second method: moment about the column quarter point over z
    assert mag(s["Tx"], KIP) == pytest.approx(2 * 200 * (30 - 5) / z)
    th = math.degrees(math.atan2(z, math.hypot(25, 25)))
    assert s["struts"][0]["theta_deg"] == pytest.approx(th)
    assert mag(s["struts"][0]["F"], KIP) == pytest.approx(200 / math.sin(math.radians(th)))
    assert mag(s["As_tie_x"], "inch**2") == pytest.approx(mag(s["Tx"], "lbf") / (0.75 * 60000))


# ------------------------------------------------------------------ Ktr (25.4.2.2, Eq 25.4.2.4b)
def test_ktr_and_25_4_2_2():
    k = c.ktr(Q_(2 * 0.11, "inch**2"), I(6), 4)  # two legs of No. 3 at 6 in, 4 bars
    assert mag(k, IN) == pytest.approx(40 * 0.22 / 24)
    r = c.ktr_requirement_25_4_2_2(I(1.0), Q_(80, "ksi"), I(5), k)
    assert r["applies"] and mag(r["Ktr_required"], IN) == 0.5 and not r["ok"]
    assert c.ktr_requirement_25_4_2_2(I(1.0), Q_(60, "ksi"), I(5))["ok"]
    assert not c.ktr_requirement_25_4_2_2(I(1.0), Q_(80, "ksi"), I(6))["applies"]
    ld = c.development_length_tension(I(1.0), Q_(80, "ksi"), Q_(5000, "psi"), method="general",
                                      cb=I(2.5), Ktr=Q_(0.6, IN), center_spacing=I(5))
    assert ld["Ktr_25_4_2_2"]["ok"] and not ld["needs_Ktr_check_25_4_2_2"]
