"""IES LM-63 parsing, point-by-point illuminance, lumen method.

Synthetic photometric files exercise every TILT form and photometric type. Independent checks:
- the flux integrated from a Lambertian distribution I = I0 cos(V) equals pi I0 (analytic);
- point illuminance from the parsed file equals the closed-form inverse-square-cosine law
  E = I cos^3(theta)/h^2 (IES Lighting Handbook, point method);
- lumen method E = N n Phi CU LLF / A inverts lumen_method_count.
"""

import math

import pytest

from plephys.elec import lighting as lt
from plephys.units import Q_, UnitsError

V = list(range(0, 181, 5))


def _lambert(i0=1000.0, header="IESNA:LM-63-2002", tilt="TILT=NONE", extra="", lumens=3141.6,
             mult=1.0, bf=1.0, blf=1.0):
    cd = [i0 * math.cos(math.radians(v)) if v <= 90 else 0.0 for v in V]
    lines = [header] if header else []
    lines += ["[TEST] synthetic", "[MANUFAC] none", tilt]
    if extra:
        lines.append(extra)
    lines.append(f"1 {lumens} {mult} {len(V)} 1 1 2 0.3 0.3 0.0")
    lines.append(f"{bf} {blf} 30")
    lines.append(" ".join(str(v) for v in V))
    lines.append("0")
    # wrap candela over several lines, comma separated, to test free format
    for k in range(0, len(cd), 8):
        lines.append(", ".join(f"{c:.4f}" for c in cd[k:k + 8]))
    return "\n".join(lines) + "\n"


def test_parse_basic_and_flux_integral():
    p = lt.parse_ies(_lambert())
    assert p.type_name == "C" and p.n_lamps == 1 and p.units_type == 2
    assert p.candela_at(0) == pytest.approx(1000)
    assert p.candela_at(60, 123) == pytest.approx(500, rel=2e-3)   # linear interp of cos
    assert lt.total_lumens(p).m == pytest.approx(math.pi * 1000, rel=2e-3)


def test_tilt_include_and_lm63_1995_factors():
    txt = _lambert(header="IESNA:LM-63-1995", tilt="TILT=INCLUDE",
                   extra="1\n3\n0 45 90\n1.0 0.9 0.8", mult=2.0, bf=0.95, blf=0.9)
    p = lt.parse_ies(txt)
    assert p.tilt_geometry == 1 and p.tilt_angles == [0, 45, 90]
    assert lt.tilt_factor(p, 22.5) == pytest.approx(0.95)
    assert p.candela_at(0) == pytest.approx(1000 * 2 * 0.95 * 0.9)
    # 2002: field 12 is "future use", not applied
    p2 = lt.parse_ies(_lambert(mult=2.0, bf=0.95, blf=0.9))
    assert p2.candela_at(0) == pytest.approx(1000 * 2 * 0.95)


def test_tilt_file_reference_and_1986_no_header(tmp_path):
    (tmp_path / "lamp.tlt").write_text("2\n2\n0 90\n1.0 0.5\n")
    f = tmp_path / "x.ies"
    f.write_text(_lambert(header=None, tilt="TILT=lamp.tlt"))
    p = lt.parse_ies(str(f))
    assert p.version == "LM-63-1986" and p.tilt_factors == [1.0, 0.5]
    assert lt.tilt_factor(p, 45) == pytest.approx(0.75)


def _quadrant():
    v = [0, 30, 60, 90]
    h = [0, 45, 90]
    rows = [[100, 80, 40, 0], [200, 160, 80, 0], [300, 240, 120, 0]]
    body = "IESNA:LM-63-2002\nTILT=NONE\n"
    body += f"1 -1 1 {len(v)} {len(h)} 1 1 1 4 0\n1 1 50\n"
    body += " ".join(map(str, v)) + "\n" + " ".join(map(str, h)) + "\n"
    body += "\n".join(" ".join(map(str, r)) for r in rows) + "\n"
    return lt.parse_ies(body)


def test_quadrant_symmetry_and_absolute():
    p = _quadrant()
    assert p.absolute and p.rated_lumens is None
    assert p.candela_at(30, 135) == pytest.approx(160)
    assert p.candela_at(30, 270) == pytest.approx(240)
    assert p.candela_at(30, 315) == pytest.approx(160)
    assert p.candela_at(30, 22.5) == pytest.approx(120)


def test_point_illuminance_vs_closed_form():
    p = lt.parse_ies(_lambert())
    # luminaire at 3 m, point 4 m away horizontally: d = 5, theta = 53.13, I = 600 cd
    r = lt.point_illuminance(p, ["0 m", "0 m", "3 m"], ["4 m", "0 m", "0 m"])
    assert r["V"] == pytest.approx(math.degrees(math.atan2(4, 3)))
    i = p.candela_at(r["V"])
    cf = lt.illuminance_from_intensity(Q_(i, "cd"), "3 m", "4 m")
    assert r["E"].m == pytest.approx(cf.m, rel=1e-12)
    assert r["E"].m == pytest.approx(600 * 0.6 / 25, rel=2e-3)
    # vertical plane facing the luminaire (normal -x)
    rv = lt.point_illuminance(p, ["0 m", "0 m", "3 m"], ["4 m", "0 m", "0 m"], normal=(-1, 0, 0))
    cv = lt.illuminance_from_intensity(Q_(i, "cd"), "3 m", "4 m", plane="vertical")
    assert rv["E"].m == pytest.approx(cv.m, rel=1e-12)
    # relative photometry rescaled to actual lumens, and LLF
    r2 = lt.point_illuminance(p, ["0 m", "0 m", "3 m"], ["0 m", "0 m", "0 m"],
                              lumens="6283.2 lm", llf=0.8)
    assert r2["E"].m == pytest.approx(2 * 1000 / 9 * 0.8, rel=1e-6)


def test_type_b_angles():
    assert lt.direction_to_angles(2, (0, 0, -1)) == pytest.approx((0.0, 0.0))
    v, h = lt.direction_to_angles(2, (0, math.sin(0.3), -math.cos(0.3)))
    assert v == pytest.approx(math.degrees(0.3)) and h == pytest.approx(0, abs=1e-12)
    v, h = lt.direction_to_angles(2, (math.sin(0.2), 0, -math.cos(0.2)))
    assert h == pytest.approx(math.degrees(0.2)) and v == pytest.approx(0, abs=1e-12)
    v, h = lt.direction_to_angles(3, (math.sin(0.2), 0, -math.cos(0.2)))
    assert h == pytest.approx(math.degrees(0.2))


def test_type_b_file_symmetric_lookup():
    body = "IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 3 3 2 1 1 1 1\n1 1 100\n"
    body += "0 45 90\n0 45 90\n"
    body += "1000 500 0\n800 400 0\n0 0 0\n"
    p = lt.parse_ies(body)
    assert p.type_name == "B"
    assert p.candela_at(-45, -45) == pytest.approx(400)
    assert p.candela_at(22.5, 0) == pytest.approx(750)


def test_cavity_and_lumen_method():
    assert lt.cavity_ratio("7.5 ft", "40 ft", "20 ft") == pytest.approx(5 * 7.5 * 60 / 800)
    assert lt.effective_cavity_reflectance(0.8, 0.5, "0 m", "10 m", "10 m") == pytest.approx(0.8)
    e = lt.effective_cavity_reflectance(0.8, 0.5, "1 m", "10 m", "10 m")
    assert 0.5 < e < 0.8
    n = lt.lumen_method_count("500 lx", "200 m**2", "3000 lm", 2, 0.6, 0.8)
    assert n["N"] == math.ceil(n["N_exact"])
    E = lt.lumen_method_illuminance(n["N_exact"], "200 m**2", "3000 lm", 2, 0.6, 0.8)
    assert E.m == pytest.approx(500)
    assert lt.light_loss_factor(LLD=0.9, LDD=0.9, BF=0.95)["LLF"] == pytest.approx(0.7695)


def test_cu_table():
    tbl = {"axes": {"rho_cc": [0.8, 0.7], "RCR": [1, 2, 3]},
           "values": [[0.9, 0.8, 0.7], [0.85, 0.75, 0.65]]}
    assert lt.cu_from_table(tbl, 2.5, rho_cc=0.8) == pytest.approx(0.75)
    assert lt.cu_from_table(tbl, 2.0, rho_cc=0.75) == pytest.approx(0.775)


def test_units():
    with pytest.raises(UnitsError):
        lt.cavity_ratio(7.5, "40 ft", "20 ft")


def test_tables_1d_helpers():
    from plephys.elec import tables
    assert tables.interp_linear([0, 10, 20], [0, 100, 150], 15) == pytest.approx(125)
    assert tables.interp_loglog([1, 100], [100, 1], 10) == pytest.approx(10)
    with pytest.raises(ValueError):
        tables.interp_linear([0, 10], [0, 1], 11)
    assert tables.interp_linear([0, 10], [0, 1], 11, extrapolate=True) == pytest.approx(1.1)


def test_type_a_b_pole_and_equator_conventions():
    """IESNA LM-63-95 <photometric type>: Type B polar axis = luminaire minor axis (horizontal);
    Type A polar axis = major axis; Lighting Analysts (AGi32): Type B = Type A turned on its side,
    V from -90 (nadir) to +90 (zenith) along the equator, aim at (0, 0) (CIE B-beta system).
    So for Type B the poles (H = +-90) are on the lateral axis and V is the plane angle; for
    Type A the poles (V = +-90) are on the up axis and H is the plane angle."""
    up, lat, aim = (0, 1, 0), (1, 0, 0), (0, 0, -1)
    assert lt.direction_to_angles(2, up) == pytest.approx((90.0, 0.0))       # B: zenith on equator
    assert lt.direction_to_angles(2, lat)[1] == pytest.approx(90.0)          # B: pole
    assert lt.direction_to_angles(3, up)[0] == pytest.approx(90.0)           # A: pole
    assert lt.direction_to_angles(3, lat) == pytest.approx((0.0, 90.0))      # A: equator
    assert lt.direction_to_angles(2, aim) == pytest.approx((0.0, 0.0))
    # Type B: constant H is a cone about the lateral axis; constant V a plane through it
    a, b = math.radians(30), math.radians(40)
    d = (math.sin(a), math.cos(a) * math.sin(b), -math.cos(a) * math.cos(b))
    v, h = lt.direction_to_angles(2, d)
    assert (v, h) == pytest.approx((40.0, 30.0))
    v, h = lt.direction_to_angles(3, (d[1], d[0], d[2]))    # same point, Type A roles swapped
    assert (v, h) == pytest.approx((30.0, 40.0))
