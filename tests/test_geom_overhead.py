from plephys.geom.overhead import overhead_check


def B(id, kind, lo, hi, service=""):
    return {"id": id, "kind": kind, "service": service, "min": lo, "max": hi}


def test_clean_layout_passes():
    els = [
        B("T1", "tray", [0, 0, 2700], [5000, 300, 2800], "tray"),
        B("T2", "tray", [5000, 0, 2700], [5300, 3000, 2800], "tray"),
        B("BW", "busway", [0, 1000, 2700], [4600, 1150, 2850], "bus"),
        B("SPK", "sprinkler", [2400, 2400, 3400], [2450, 2450, 3450]),
        B("PDU", "pdu", [8000, 0, 0], [9000, 800, 1900]),
        B("RACK", "rack", [0, 4000, 0], [600, 5200, 2000]),
    ]
    r = overhead_check(els, "mm", entries={"tray": [0, 100], "bus": [0, 1050]})
    assert r["ok"], r["violations"]
    assert r["networks"]["tray"]["components"] == 1


def test_each_rule_fires():
    els = [
        B("LOW", "tray", [0, 0, 2000], [1000, 300, 2100], "tray"),                 # clear height
        B("BOT", "busway", [2000, 0, 2700], [3000, 300, 2810], "bus"),
        B("TOP", "pipe", [2000, 0, 2918], [3000, 300, 3100], "chw"),               # 108 mm stack gap
        B("SPK", "sprinkler", [2500, 100, 3300], [2520, 120, 3350]),
        B("UNDER", "duct", [2400, 0, 2950], [2700, 300, 3000], "air"),             # within 460 below
        B("PDU", "pdu", [6000, 0, 0], [7000, 800, 1900]),
        B("PIPE", "pipe", [6200, 0, 3000], [6400, 800, 3200], "chw2"),             # in PDU space
        B("T2", "tray", [8000, 0, 2700], [9000, 300, 2800], "tray"),               # disconnected
        B("BW2", "busway", [8000, 400, 2700], [9000, 500, 2800], "bus2"),          # 100 mm from tray
    ]
    r = overhead_check(els, "mm", entries={"tray": [20000, 0]})
    rules = set(r["by_rule"])
    assert {"clear_height", "stack_headroom", "sprinkler_clearance", "pdu_dedicated_space",
            "connectivity", "entry", "power_telecom_separation"} <= rules, r["by_rule"]
    st = next(v for v in r["violations"] if v["rule"] == "stack_headroom")
    assert st["id"] == "BOT" and "108" in st["detail"]


def test_wide_obstruction_needs_head_beneath():
    els = [B("SPK", "sprinkler", [0, 0, 3400], [20, 20, 3450]),
           B("WIDE", "duct", [-1000, -1000, 2700], [1000, 1000, 2900], "air")]
    r = overhead_check(els, "mm", sprinkler_radius="0 mm")
    assert "wide_obstruction" in r["by_rule"]
    els.append(B("SPK2", "sprinkler", [0, 0, 2600], [20, 20, 2650]))
    r = overhead_check(els, "mm")
    assert "wide_obstruction" not in r["by_rule"]
