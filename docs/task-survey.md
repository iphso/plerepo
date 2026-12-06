# Dev-task survey (from instruction.md + input file lists only; tests/ and solution/ not read)

Dataset: `~/Projects/ple-data/dataset/tasks/` (29 tasks). Domains in dev: E 9, C 9, M 7, S 4.
Hidden set: S 6, C 9, E 18, M 23 — so weight electrical and mechanical.

## Two environment styles
- **Blind / zip world** (`environment/filesystem` + `extract_world.py`): deliverable is
  `output/submission.zip` with strict CSV/XLSX/JSON/DXF/IFC schemas. Task image ships numpy, scipy,
  openpyxl, ezdxf, ifcopenshell, CoolProp, shapely, python-docx, reportlab, pdfplumber, pymupdf,
  pycel (no pint/fluids/ht — so either vendor plephys deps or run plephys harness-side).
- **Memo + apps** (`files/`, MCP apps: OpenProject, case tracking, Wiki.js, Nextcloud): one DOCX,
  graded by LLM rubric.

## Biggest cross-cutting levers (non-physics)
1. **Constraint register** in 11 tasks: document + exact clause + value; superseded/cancelled/
   other-agency documents are penalised; precision floors ~0.55–0.60 and row caps. Needs a
   document-currency resolver (transmittals, revisions, supersession) and a clause-existence check.
2. **Strict output schemas** (exact file/sheet/column names; a literal TBD/NaN can zero a package).
   Write the zip early, rewrite after changes.
3. Readers: PDF (~25, some scanned), XLSX (~25), DXF (8; plan units ft), IFC (5), PNG drawings
   by vision (3), eml, eCFR XML, OpenFOAM logs, IES LM-63, USGS JSON.
4. Writers: DOCX (15, often on a template), XLSX with named sheets (10; one needs live formulas),
   DXF with given layers (5), IFC (3).
5. US customary almost everywhere; date arithmetic in ~12 tasks.

## Physics capabilities, priority order
1. Cost roll-up engine (quantities × unit price, loaded labour, markup chains, escalation, bonds).
2. NEC conductor sizing: 310.16 lookup + ambient/bundling correction, 75 °C terminations, 125 %
   continuous / motor rules, EGC 250.122 upsizing, conduit fill, parallel sets, cumulative VD.
3. Finite-source short-circuit cascade (point-to-point; utility → transformer → cable → bus;
   motor and inverter contribution; % of interrupting rating).
4. Underground/MV ampacity (Neher-McGrath, NEC 310.14(B)); tabulated MV interpolation.
5. Cable pulling (tension through bends, sidewall pressure, jam ratio, fill).
6. ASCE 7 loads beyond current: snow + drift, Kz/Kzt/Ke, GCp zones, site coefficients, Fp
   anchorage, torsion/ρ/Ω0 (7-16 vs 7-22).
7. 2D diaphragm stiffness solver (shear panels G', chords, wall springs, mesh convergence).
8. Shallow foundations: bearing capacity (shape/depth/incl., B'), Schmertmann, OC/NC split,
   sliding/overturning, ACI 318 footing shear/flexure, exposure → w/cm.
9. Earth retention (Ka/Kp, surcharge, embedment, tiebacks, heave/uplift, drawdown settlement).
10. Stormwater (rational method, Manning, weir/orifice, HGL, stage-storage, routing, riprap).
11. Psychrometrics + climate design percentiles from hourly data.  [psychro done; percentiles todo]
12. Cooling tower/chiller performance (EnergyPlus curves, tower model, fan affinity, water
    balance, LSI). [water balance + Merkel done]
13. Pump × system curve operating point; pipe schedule ID tables; flush/dilution passes; dosing.
14. FEMP LCC (UPV*, NIST escalation indices, 10 CFR 436).
15. Lighting point-by-point from LM-63.
16. Generator step-load voltage dip.
17. Fire/CFD helpers (puffing frequency, Courant, ambient ρ, threshold crossing, E119 criteria,
    ASME V&V 20).
18. DER interconnection screens (penetration, AMI windowed min load, fault-contribution margin).
19. Geotech QA (compaction %, moisture window, test frequency, settlement back-fit).
20. Temporary works (shore loads, OSHA scaffold, concrete strength gain, resource CPM).
21. Geometry (noise propagation + barrier, setbacks, MST/network length, AABB clash/clearance).
22. OSHA excavation (soil type → slope/box, trench volumes).

## Open quality items (tool review)
- Units strictness audit: civil/hydraulics.py `_m` treats bare floats as SI (internal helpers rely on
  it). Make public entry points reject bare floats for dimensional inputs (agent may pass feet).
- mech/piping.py insulated OD uses steel pipe ODs as a stand-in for ASTM C585 jacket sizes.
- ASCE 7-22 items implemented from secondary sources, need a check against the standard text:
  drift hd equation, windward drift truncation, Kz constants (2.41, zg 3280/2460/1935 ft), Kzt (7-16 form).
- FE diaphragm: nearest-node ties resolve to the even grid index (matches the VE-1 verification example).
- Geotech gaps: frost depth from freezing index; EM 1110-2-2502 sliding; log-spiral Kp; Terzaghi Ngamma
  table (passed in); RC footing design (ACI 318 shear/flexure) not built anywhere yet.
- Plant/water: UFM 3-230-13 Eqs 5-5..5-7 constants garbled in PDF (inputs; k~110000 reproduces 4.3);
  pHeq slope source-dependent (input); ReformulatedEIR chiller not checked vs E+ source; two-speed
  towers and bypass not built.
- Docs currency (heat-rejection run): UFC 3-230-13 (2023) is listed under the NIST IR 85-3273-39
  family heading in the CLI report, and NIST IR -39 says superseded_by "NIST Handbook 135" instead of
  the 2025 data release. Statuses are right; family grouping / successor naming need a fix.
  Not handled: OCR, cell-level clauses in long tables, values written in words.

### Status after round 2 (2026-12-05)
- Done: units strictness (civil/geo/mech/elec reject bare dimensional numbers; `units.require`/`@strict`);
  ASCE 7-22 drift/Kz checked vs published examples (no formula changes; Kzt params and lu>=20 ft floor
  still UNVERIFIED vs 7-22 text; windward `cap_at_hc` option); ACI 318-19 spread footing
  (`struct.concrete`); docs-currency parent-ref/successor fixes + 7 sweep-found grouping fixes; OCR
  fallback (rapidocr, `ocr` extra; drops spaces in all-caps lines).
- Open: footings with moment/eccentricity, pile caps, Ktr rule for fy>=80 ksi; geo angles still accept
  bare degrees; compaction moisture now rejects bare 0.6-2.0 as ambiguous.

### Status after round 3 (2026-12-06) — 840 tests
Still unverified / known gaps:
- Grundy-Kabaila with >=2 reshore levels disagrees with CCE Handbook Table 8.2 (code 1.875 vs 1.55-1.75).
- ASCE 7-22 Kzt parameters; static-regain duct example; Alpert ceiling-jet velocity constants (~2.5% spread).
- IEEE 80 Annex B.2 values and Schwarz k1/k2 recalled, not read from the standard; IEEE 485, IEEE 519 limits,
  NEC code-letter table, Kersten/EM 1110-2-2100 FS defaults are overridable defaults from memory.
- Geo frost/piles/passive/wedges: no published worked example yet (Das, FHWA, UFC 3-130).
- Towers: EnergyPlus two-speed/Merkel transcribed, not run against EnergyPlus output.
- ifcopenshell code not run against the container's 0.8.4.
- piping.insulated_od (nesting rule) differs from tabulated C585; use mech.insulation.c585_insulation.
