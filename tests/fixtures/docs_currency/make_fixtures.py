"""Generate the synthetic 'Larkspur Building 7' document corpus used by tests/test_docs_currency.py.

Every file is invented; each one reproduces a document-currency pattern seen in the dev-task inputs:
transmittal tables (current / superseded / another building / partial 'Table 2 results
superseded'), folder rules ('Documents in 90_archive are superseded'), title-block revision
headers, 'supersedes Revision 2' statements, large-font and letter-by-letter watermarks, cancelled
standards with 'This UFC supersedes ...' front matter and UFC 3-2.7.1-style clauses, docx basis of
design with a superseded revision in _superseded/, xlsx schedule notes and revision history, DXF
title blocks, an e-mail RFI response naming the governing revision, eCFR XML, markdown procedures
with a superseded revision, a CSI spec section, wage-determination modifications, a scanned PDF,
a transmittal-vs-watermark conflict and an unorderable revision pair.

Run:  python tests/fixtures/docs_currency/make_fixtures.py   (writes ./project next to this file)
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import docx
import openpyxl
import pymupdf

ROOT = Path(__file__).parent / "project"
FONT = 9


def _pdf_page(doc, lines, start_y=50, size=FONT, x=50):
    page = doc.new_page(width=612, height=792)
    y = start_y
    for ln in lines:
        if isinstance(ln, tuple) and ln[0] == "TABLE":
            y = _table(page, ln[1], y)
            continue
        page.insert_text((x, y), ln, fontsize=size, fontname="helv")
        y += size + 5
    return page


def _table(page, rows, y, x0=50, widths=None):
    ncol = len(rows[0])
    widths = widths or [512 / ncol] * ncol
    h = 16
    for r, row in enumerate(rows):
        x = x0
        for c, cell in enumerate(row):
            page.draw_rect(pymupdf.Rect(x, y, x + widths[c], y + h), color=(0, 0, 0), width=0.5)
            page.insert_text((x + 2, y + 11), str(cell), fontsize=7, fontname="helv")
            x += widths[c]
        y += h
    return y + 10


def _watermark(page, word, letter_by_letter=False, seed=1):
    if not letter_by_letter:
        page.insert_text((120, 450), word, fontsize=72, fontname="helv", color=(0.8, 0.8, 0.8), rotate=0)
        return
    rnd = random.Random(seed)
    letters = list(enumerate(word))
    rnd.shuffle(letters)   # glyphs written in scrambled order, as a 'drawn letter by letter' stamp extracts
    for i, ch in letters:
        page.insert_text((100 + 45 * i, 500 - 30 * i), ch, fontsize=60, fontname="helv", color=(0.85, 0.85, 0.85))


def pdf(path, pages, watermark=None, letter_by_letter=False):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for i, lines in enumerate(pages):
        pg = _pdf_page(doc, lines)
        if watermark:
            _watermark(pg, watermark, letter_by_letter, seed=i)
    doc.save(path)


def write_docx(path, paragraphs, table=None):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if table:
        t = d.add_table(rows=0, cols=len(table[0]))
        for row in table:
            cells = t.add_row().cells
            for c, v in zip(cells, row):
                c.text = v
    d.save(path)


def write_xlsx(path, sheets):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    wb.save(path)


def write_text(path, text):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def dxf(path, texts):
    body = ["0", "SECTION", "2", "ENTITIES"]
    for i, t in enumerate(texts):
        body += ["0", "MTEXT" if i % 2 else "TEXT", "8", "TITLE", "10", str(10 * i), "20", "0", "1", t]
    body += ["0", "ENDSEC", "0", "EOF"]
    write_text(path, "\n".join(body) + "\n")


def build(root=None):
    """Write the corpus under ``root`` (default: ./project next to this file); returns the root."""
    global ROOT
    if root is not None:
        ROOT = Path(root)
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True)

    # ---------------------------------------------------------------- transmittal (pdf table)
    pdf("00_admin/T-031_Document_Transmittal.pdf", [[
        "T-031 Document Transmittal",
        "Larkspur Campus, Building 7 - to the delegated engineer - 20 August 2026",
        "The documents below are issued for the lateral package. Items marked superseded must not be designed to.",
        ("TABLE", [
            ["Document", "Revision", "Date", "Status"],
            ["S-CRIT-01 Structural Design Criteria", "Rev 3", "2026-08-14", "current"],
            ["S-CRIT-01 Structural Design Criteria", "Rev 2", "2025-05-03", "superseded - archive only"],
            ["M-201 Mechanical Plan", "Rev C", "2026-06-05", "current"],
            ["A-105 Roof Plan", "Rev 4", "2026-06-05", "current"],
            ["GEO-77 Geotechnical Report", "Rev 0", "2026-03-27", "issued"],
            ["LS-12 Lateral Study (Building 6)", "-", "2023-09-14", "another building, for information only"],
            ["CALC-05 Load Basis", "Rev 1", "2026-04-20", "current method; Table 2 results superseded by DD-04"],
        ]),
        "Documents in 90_archive are superseded and are transmitted for record only.",
    ]])

    # ---------------------------------------------------------------- design criteria rev 3 / rev 2
    pdf("30_structural/S-CRIT-01_Structural_Design_Criteria_Rev3.pdf", [[
        "S-CRIT-01 Structural Design Criteria Rev 3",
        "Larkspur Campus, Building 7 - Revision 3, 14 August 2026 - supersedes Revision 2 of 3 May 2025",
        "1 Scope",
        "1.1 This criteria governs the lateral design of Building 7.",
        "4 Wind parameters",
        "4.1 Basic wind speed V = 115 mph (3-second gust), Risk Category III.",
        "4.2 Exposure Category C. 4.3 Topographic factor Kzt = 1.12 over the whole footprint.",
        "4.4 Ground elevation factor Ke from the site elevation; not taken as 1.0.",
        "5 Serviceability",
        "5.1 Diaphragm deflection must not exceed L/240 nor 2.5 in.",
        "5.2 Panel concrete f'c = 5,000 psi; unit weight 150 pcf.",
        "Table 2-1 Deflection limits",
        "Roof members supporting ceilings L/240; drift limit 0.020 hsx.",
    ]])
    pdf("90_archive/S-CRIT-01_Structural_Design_Criteria_Rev2_SUPERSEDED.pdf", [[
        "S-CRIT-01 Structural Design Criteria Rev 2 (SUPERSEDED)",
        "Revision 2, 3 May 2025 - SUPERSEDED BY REVISION 3 OF 14 AUGUST 2026 - retained for record only",
        "4.1 Basic wind speed V = 105 mph, Risk Category II.",
        "4.3 Topographic factor Kzt = 1.00.",
    ]], watermark="SUPERSEDED")

    # ---------------------------------------------------------------- standards: cancelled + current
    pdf("criteria/UFC_9-999-01_Example_Criteria_2020_CANCELLED.pdf", [
        ["UFC 9-999-01", "06 October 2020", "UNIFIED FACILITIES CRITERIA (UFC)", "EXAMPLE ELECTRICAL CRITERIA"],
        ["UFC 9-999-01", "06 October 2020", "3-2.7", "Voltage Drop.", "3-2.7.1", "Feeders.",
         "Limit feeder voltage drop to 5 percent."],
    ], watermark="CANCELLED", letter_by_letter=True)
    pdf("criteria/UFC_9-999-02_Example_Criteria_2024_C2.pdf", [
        ["UFC 9-999-02", "16 January 2024", "Change 2, 21 January 2026", "UNIFIED FACILITIES CRITERIA (UFC)",
         "EXAMPLE ELECTRICAL CRITERIA",
         "Record of Changes (changes are indicated by \\1\\ ... /1/)",
         "This UFC supersedes UFC 9-999-01, dated 06 October 2020."],
        ["UFC 9-999-02", "16 January 2024", "Change 2, 21 January 2026",
         "TABLE OF CONTENTS",
         "3-2.7", "Voltage Drop. ....................................................... 24",
         "3-2.7.1", "Feeders. ............................................................ 24"],
        ["UFC 9-999-02", "16 January 2024", "Change 2, 21 January 2026",
         "3-2", "DESIGN ANALYSIS.",
         "3-2.7", "Voltage Drop.",
         "The following voltage drop requirements apply to systems of 1000 V or less.",
         "3-2.7.1", "Feeders.",
         "Limit feeder voltage drop to 3 percent of nominal voltage.",
         "3-2.7.2", "Branch Circuits.",
         "Limit branch circuit voltage drop to 3 percent; 5 percent total.",
         "Table 3-1 Minimum interrupting ratings",
         "480 V equipment 14 kA; 208 V equipment 10 kA."],
    ])

    # ---------------------------------------------------------------- owner BOD docx rev B / rev A
    write_docx("owner/BOD_Basis_of_Design_RevB.docx", [
        "Basis of Design - Larkspur Building 7 (Rev. B)",
        "This revision supersedes Revision A of this basis of design in its entirety. Revision A is retained for record only.",
        "1. Project",
        "Building 7 is a single-storey data hall.",
        "2. Concrete",
        "A. Minimum specified compressive strength 4,500 psi for foundations.",
        "B. Maximum water-cementitious materials ratio 0.45.",
        "1. Exposure class F1 for exterior slabs.",
        "3. Dimensioning",
        "Footing dimensions to the nearest 3 in; bearing depth not to exceed 15 ft.",
    ])
    write_docx("owner/_superseded/BOD_Basis_of_Design_RevA.docx", [
        "Basis of Design - Larkspur Building 7 (Rev. A) - SUPERSEDED",
        "SUPERSEDED BY REVISION B. RETAINED FOR RECORD ONLY. DO NOT USE FOR DESIGN.",
        "2. Concrete",
        "A. Minimum specified compressive strength 4,000 psi for foundations.",
    ])

    # ---------------------------------------------------------------- other project / info only
    pdf("geotech/Adjacent_Parcel_Report_Broadmoor_2023.pdf", [[
        "ADJACENT PARCEL SUBSURFACE REPORT - BROADMOOR (INFORMATION ONLY)",
        "Not the project site | issued 2023-09-06",
        "Recommended net allowable bearing pressure for that project: 5,500 psf.",
    ]])
    pdf("geotech/GEO-77_Geotechnical_Report_Rev0.pdf", [[
        "GEO-77 Geotechnical Report Rev 0",
        "Larkspur Campus, Building 7 - 27 March 2026",
        "6 Recommendations",
        "6.1 Net allowable bearing pressure 3,000 psf on engineered fill.",
        "6.2 Compact structural fill to 95 percent of maximum dry density (ASTM D1557).",
    ]])
    pdf("90_archive/LS-12_Lateral_Study_Building_6.pdf", [[
        "LS-12 Lateral Study - Building 6 (2023)",
        "for information only - THIS STUDY IS FOR BUILDING 6, NOT BUILDING 7",
        "Peak diaphragm unit shear 302 plf (ASD).",
    ]])

    # ---------------------------------------------------------------- drawings (dxf title blocks)
    dxf("drawings/M-201_Mechanical_Plan_RevC.dxf", [
        "M-201 MECHANICAL PLAN", "LARKSPUR BUILDING 7", "REV C  2026-06-05  ISSUED FOR CONSTRUCTION",
        "NOTE 1: UNIT RTU-3 WAS ADDED BY REVISION B AND IS NOT ON REVISION A.",
        "NOTE 2: OUTDOOR AIR INTAKES 10 FT MIN FROM EXHAUST."])
    dxf("drawings/M-201_Mechanical_Plan_RevB.dxf", [
        "M-201 MECHANICAL PLAN", "REV B  2026-03-06",
        "*** THIS SHEET IS SUPERSEDED BY M-201 REVISION C. DO NOT USE. ***",
        "NOTE 2: OUTDOOR AIR INTAKES 8 FT MIN FROM EXHAUST."])
    # conflict: transmittal says current, the sheet carries a SUPERSEDED watermark
    pdf("drawings/A-105_Roof_Plan_Rev4.pdf", [[
        "A-105 Roof Plan Rev 4", "Larkspur Building 7 - 5 June 2026", "Note 3 Screen wall height 8 ft."]],
        watermark="SUPERSEDED")
    # ambiguity: Rev A and Rev 0, no dates, no statements
    pdf("drawings/C-301_Grading_Plan_RevA.pdf", [["C-301 Grading Plan Rev A", "Finished floor El. 750.0"]])
    pdf("drawings/C-301_Grading_Plan_Rev0.pdf", [["C-301 Grading Plan Rev 0", "Finished floor El. 750.5"]])

    # ---------------------------------------------------------------- schedule xlsx with notes + history
    write_xlsx("schedules/E-701_Panel_Schedule_RevC.xlsx", {
        "Schedule": [
            ["E-701 PANEL SCHEDULE - LARKSPUR BUILDING 7"],
            ["Document E-701   Revision C   Date 2026-08-05"],
            ["Panel", "Voltage", "Main (A)", "SCCR (kA)"],
            ["LP-1", "208Y/120", 225, 22],
            ["HP-1", "480Y/277", 400, 35],
            ["Notes", 1, "This schedule is Revision C and supersedes Revision B issued 2026-03-06."],
            ["Notes", 2, "Panelboards are bolt-on, copper bus, 22 kA minimum at 208 V."],
        ],
        "Revisions": [
            ["Rev", "Date", "Description"],
            ["A", "2025-11-12", "Preliminary for design review"],
            ["B", "2026-03-06", "Issued for permit"],
            ["C", "2026-08-05", "Issued for construction"],
        ],
    })

    # ---------------------------------------------------------------- RFI response e-mail
    write_text("correspondence/RFI-012_Response.eml", (
        "Message-ID: <rfi012@larkspur.example>\n"
        "Date: Thu, 09 Jul 2026 16:12:00 -0700\n"
        "From: EOR <eor@larkspur.example>\n"
        "To: Contractor <gc@larkspur.example>\n"
        "Subject: RFI-012 response - roof equipment zone\n"
        "MIME-Version: 1.0\n"
        "Content-Type: text/plain; charset=\"utf-8\"\n"
        "X-Attachment: M-201_Mechanical_Plan_RevC.dxf\n\n"
        "Revision C of M-201 governs the roof; Revision B is superseded and its equipment zone must not be used.\n"
    ))

    # ---------------------------------------------------------------- eCFR xml
    write_text("federal/29CFR1926.451_Scaffolds_eCFR_2026-09-09.xml", (
        '<?xml version="1.0"?>\n'
        '<DIV8 N="1926.451" TYPE="SECTION" hierarchy_metadata="{&quot;citation&quot;:&quot;29 CFR 1926.451&quot;}">\n'
        "<HEAD>&#xA7; 1926.451 General requirements.</HEAD>\n"
        "<P>(a) <I>Capacity.</I> (1) Except as provided in paragraphs (a)(2) and (g) of this section, each scaffold "
        "shall be capable of supporting its own weight and at least 4 times the maximum intended load.</P>\n"
        "<P>(2) Direct connections to roofs and floors shall be capable of supporting at least 4 times the load.</P>\n"
        "<P>(b) <I>Scaffold platform construction.</I></P>\n"
        "<P>(1) Each platform shall be fully planked as follows:</P>\n"
        "<P>(i) Each platform unit shall be installed so that the space between units is no more than 1 inch wide.</P>\n"
        "<P>(ii) Where the employer demonstrates that a wider space is necessary, the platform shall be planked as fully as possible.</P>\n"
        "<P>(2) Each scaffold platform shall be at least 18 inches wide.</P>\n"
        "<P>(c) <I>Criteria for supported scaffolds.</I></P>\n"
        "<P>(d) Suspension scaffolds.</P>\n"
        "<P>(e) Access.</P>\n<P>(f) Use.</P>\n<P>(g) Fall protection.</P>\n<P>(h) Falling object protection.</P>\n"
        "<P>(i) Ladders and stairways as described in paragraph (e) shall be kept clear.</P>\n"
        "</DIV8>\n"))

    # ---------------------------------------------------------------- markdown procedure + superseded rev
    write_text("rules/TWP-04_temporary_works_procedure.md", (
        "# TWP-04 — Temporary works procedure, revision C\n\n"
        "**Issued.** This revision supersedes revision B, which is retained in the\n"
        "document set marked SUPERSEDED and is not in force.\n\n"
        "## 4. Scaffolds\n\n"
        "4.1 Each scaffold component carries at least 4 times the maximum intended load.\n\n"
        "4.2 Platforms are at least 18 in wide.\n\n"
        "| | convention | source |\n|---|---|---|\n"
        "| **C1** | A device is counted once, wherever it is shown. | This procedure. |\n"
        "| **C2** | Shores are struck no earlier than 7 days after the pour. | 29 CFR 1926.703 |\n"))
    write_text("rules/TWP-04_rev_B_SUPERSEDED.md", (
        "# TWP-04 — Temporary works procedure, revision B — **SUPERSEDED**\n\n"
        "**SUPERSEDED by revision C. Not in force.**\n\n"
        "4.2 Platforms are at least 12 in wide.\n"))
    write_text("method_statements/MS-09_facade_OTHER_SCOPE.md", (
        "# MS-09 — Facade replacement — **NOT IN THIS PACKAGE**\n\n"
        "**This method statement is issued for information only and forms no part of the frame package.**\n"))

    # ---------------------------------------------------------------- partial supersession
    pdf("studies/CALC-05_Load_Basis_Rev1.pdf", [[
        "CALC-05 Rev 1", "CALC-05 Load Basis - Larkspur Building 7 (Rev 1)",
        "1. Purpose", "Establish the method used to determine the bus fault duty.",
        "2. Method", "Per-unit impedance method, three-phase bolted fault.",
        "Table 2 - Preliminary results (35 % design)",
        "MSB 480 V 15.6 kA", "Results must be recalculated whenever the utility data changes."]])
    write_docx("contract/DD-04_Design_Directive.docx", [
        "Design Directive DD-04 - Service Transformer",
        "From: Owner Technical Lead. Date: 28 July 2026.",
        "1. The utility has upsized the service transformer to 1000 kVA.",
        "2. The method of CALC-05 Rev 1 remains current; its Table 2 results were computed with the old data and are superseded.",
    ])

    # ---------------------------------------------------------------- CSI spec section
    pdf("specs/Spec_312000_Earth_Moving_Rev3.pdf", [[
        "SECTION 31 20 00", "EARTH MOVING", "Larkspur Building 7",
        "Revision: Rev.3  |  Issue Date: 03/06/2026  |  Supersedes: Rev.2 (issued 11/14/2025)",
        "PART 1    GENERAL",
        "1.1   SUMMARY",
        "A.   Section Includes:",
        "1.   Excavation and subgrade preparation.",
        "2.   Placement and compaction of structural fill.",
        "1.2   REFERENCES",
        "A.   ASTM D1557 - Modified Proctor. Governing laboratory reference.",
        "PART 3    EXECUTION",
        "3.4   COMPACTION",
        "A.   Place fill in lifts not exceeding 8 in loose thickness.",
        "B.   Compact structural fill to 95 percent of maximum dry density per ASTM D1557.",
        "1.   Moisture within -2 to +3 percent of optimum.",
        "C.   Test at a frequency of one test per 2,500 sq ft per lift.",
    ]])

    # ---------------------------------------------------------------- wage determination modifications
    write_text("admin/WD_CA20260022_Mod2.txt", (
        "General Decision Number: CA20260022 01/30/2026\n\nSuperseded General Decision Number: CA20250022\n\n"
        "Modification Number     Publication Date\n          0              01/02/2026\n"
        "          2              01/30/2026\n\nELEC0011-001  Electrician  $62.10\n"))
    write_text("admin/WD_CA20260022_Mod5.txt", (
        "General Decision Number: CA20260022 08/06/2026\n\n"
        "Modification Number     Publication Date\n          2              01/30/2026\n"
        "          5              08/06/2026\n\nELEC0011-001  Electrician  $64.85\n"))

    # ---------------------------------------------------------------- scanned pdf (image only)
    p = ROOT / "scans/Field_Report_scan.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40), 0)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 550, 400), pixmap=pix)
    doc.save(p)
    return ROOT


if __name__ == "__main__":
    build()
    print("wrote", ROOT)
