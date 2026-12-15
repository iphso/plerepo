from plephys.docs import specs

SEC = """<?xml version="1.0" encoding="windows-1252"?><SEC><HDR><HL4>GUIDE</HL4></HDR>
<SCN>SECTION 26 99 00</SCN><BRK/><STL>TEST LIGHTING</STL><BRK/><DTE>05/20</DTE><BRK/>
<NTE><NPR>NOTE: editor note to drop.</NPR></NTE>
<PRT><TTL>PART 1   GENERAL</TTL><BRK/>
<SPT><TTL>REFERENCES</TTL><BRK/>
<REF><ORG>IES</ORG><BRK/><RID>IES LM-79</RID><RTL>(2019) Photometry</RTL></REF></SPT>
<SPT><TTL>SUBMITTALS</TTL><BRK/>
<TXT>Submit in accordance with Section <SRF>01 33 00</SRF> SUBMITTAL PROCEDURES:</TXT>
<LST><SUB>SD-03 Product Data</SUB></LST>
<ITM><SUB>Luminaires</SUB>; <SUB>G<TAI OPT="ARMY">, [_____]</TAI></SUB></ITM>
</SPT>
[<SPT><TTL>BUSWAY</TTL><BRK/><TXT>Provide busway.</TXT></SPT>
]<SPT><TTL>WARRANTY</TTL><BRK/>
<TXT>Warranty of [5][10] years<TAI OPT="NAVY"> navy only</TAI>, length<MET> 2.5 m</MET><ENG> 8 ft</ENG>.</TXT>
<SPT><TTL>Sub Item</TTL><BRK/><TXT>Text.</TXT>
<OLG><OLI>First.</OLI><OLI>Second.</OLI></OLG></SPT></SPT></PRT>
<PRT><TTL>PART 2   PRODUCTS</TTL><BRK/></PRT>
<PRT><TTL>PART 3   EXECUTION</TTL><BRK/><SPT><TTL>INSTALLATION</TTL><TXT>Install.</TXT></SPT></PRT>
<END>-- End of Section --</END></SEC>"""


def _sec(tmp_path):
    f = tmp_path / "26 99 00.SEC"
    f.write_bytes(SEC.encode("cp1252"))
    return f


def test_read_sec_structure_and_tailoring(tmp_path):
    s = specs.read_sec(_sec(tmp_path), agency="ARMY", units="ENG")
    P = s.paragraphs
    assert (s.number, s.title, s.date) == ("26 99 00", "TEST LIGHTING", "05/20")
    assert P[3] == "PART 1   GENERAL" and P[4] == "1.1 REFERENCES"
    assert "IES LM-79 (2019) Photometry" in P
    assert "Luminaires; G, [_____]" in P
    assert not any("editor note" in p or "GUIDE" in p for p in P)
    assert "[" in P and "1.3 BUSWAY" in P and "]" in P
    w = next(p for p in P if p.startswith("Warranty"))
    assert "navy only" not in w and "8 ft" in w and "2.5 m" not in w
    assert "1.4.1 Sub Item" in P and "a. First." in P and "b. Second." in P
    assert P[P.index("PART 2   PRODUCTS") + 1] == "Not used."
    assert P[-1] == "-- End of Section --"
    navy = specs.read_sec(_sec(tmp_path), agency="NAVY").paragraphs
    assert "Luminaires; G" in navy and any("navy only" in p for p in navy)


def test_drop_optional_renumber_and_lint(tmp_path):
    P = specs.read_sec(_sec(tmp_path), agency="ARMY").paragraphs
    rep = specs.lint(P, manual={"01 33 00": "SUBMITTAL PROCEDURES"}, agency="ARMY")
    kinds = rep.by_kind()
    assert not rep.ok and kinds["unresolved"] >= 4          # [_____], [5], [10], block markers
    P = specs.drop_optional(P, keep=lambda b: "BUSWAY" not in b[0])
    P = specs.renumber(P)
    assert "1.3 WARRANTY" in P and "1.3.1 Sub Item" in P and not any("BUSWAY" in p for p in P)
    P = [p.replace("G, [_____]", "G, AE").replace("[5][10]", "5") for p in P]
    rep = specs.lint(P, manual={"01 33 00": "SUBMITTAL PROCEDURES"}, banned=[r"\bUFC\s+\d"], agency="ARMY")
    assert rep.ok, rep.format()
    bad = specs.lint(P + ["See Section 26 05 00 COMMON WORK", "per UFC 3-520-01"],
                     manual={"01 33 00": "SUBMITTAL PROCEDURES"}, banned=[r"\bUFC\s+\d"], agency="ARMY")
    assert {"xref-not-in-manual", "banned-citation"} <= set(bad.by_kind())
    assert any(i.kind == "format" and "End of Section" in i.detail for i in bad.issues)


def test_docx_roundtrip(tmp_path):
    paras = ["SECTION 26 99 00", "A & B <c>", "-- End of Section --"]
    f = specs.write_docx(paras, tmp_path / "x" / "s.docx")
    assert specs.read_docx(f) == paras


def test_submittal_code_flag():
    rep = specs.lint(["Luminaires; G", "Drivers; G, AE", "Layout; G, AE; S"], agency="ARMY",
                     require_skeleton=False)
    assert [i.paragraph for i in rep.issues if i.kind == "submittal-code"] == [0]


def test_references_listed_vs_cited():
    from plephys.docs.specs import lint, references
    P = ["SECTION 26 32 15", "PART 1   GENERAL", "1.1 REFERENCES", "The publications listed below form a part.",
         "INSTITUTE OF ELECTRICAL AND ELECTRONICS ENGINEERS (IEEE)",
         "IEEE C57.13 (2016) Standard Requirements for Instrument Transformers",
         "IEEE C37.90 (2005; R 2011) Standard for Relays",
         "NATIONAL ELECTRICAL MANUFACTURERS ASSOCIATION (NEMA)", "NEMA ST 20 (2014) Dry-Type Transformers",
         "1.2 SUBMITTALS", "Relays to IEEE C37.90; transformers to NEMA ST 20 in NEMA 3R enclosures.",
         "Install per NFPA 70 Article 700."]
    r = references(P)
    assert set(r["listed"]) == {"IEEE C57.13", "IEEE C37.90", "NEMA ST 20"}
    assert r["not_cited"] == ["IEEE C57.13"] and r["not_listed"] == ["NFPA 70"]
    kinds = lint(P, require_skeleton=False).by_kind()
    assert "reference-not-cited" in kinds and "reference-not-listed" in kinds
