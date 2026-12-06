from plephys import api


def test_quantity_coercion_and_call():
    r = api.call("elec.short_circuit.p2p_transformer_secondary",
                 {"S": "1500 kVA", "V": "480 V", "z_pct": 5.75})
    assert r["ok"] and r["result"]["unit"] == "kA"
    assert abs(r["result"]["value"] - 31.378) < 1e-3


def test_strings_without_numbers_stay_strings():
    assert api.from_json("triangular") == "triangular"
    assert api.from_json("STA 8+69.58") == "STA 8+69.58"
    assert api.from_json("25 degC").magnitude == 25


def test_complex_roundtrip_through_json():
    z = api.call("elec.short_circuit.z_transformer", {"S": "1500 kVA", "V": "480 V", "z_pct": 5.75})
    f = api.call("elec.short_circuit.fault_3ph", ["480 V", z["result"]])
    assert f["ok"] and abs(f["result"]["xr"] - 6.0) < 1e-9


def test_dataclass_construction_and_handles():
    r = api.call("econ.estimate.Estimate", {"lines": [
        {"item": "2.04", "description": "36 RCP", "qty": 870, "unit": "LF", "price": 172,
         "section": "2"}]}, keep="$t_est")
    assert r["handle"] == "$t_est"
    assert api.call("$t_est.set", {"item": "2.04", "qty": 871})["result"]["delta_amount"] == "172"
    assert api.call("$t_est.subtotal")["result"] == "149812"


def test_errors_are_returned_not_raised():
    r = api.call("elec.short_circuit.fault_3ph", {"bogus": 1})
    assert not r["ok"] and r["type"] == "TypeError"
    assert not api.call("no.such.tool")["ok"]


def test_search_finds_relevant_tool():
    names = [x["name"] for x in api.search("upv energy escalation discount")]
    assert any(n.startswith("econ.femp") for n in names[:5])
