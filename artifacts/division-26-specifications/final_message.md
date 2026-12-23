I worked through all 16 audit findings and rebuilt the package from the final scripts. The written `submission.zip` passes every check:
- **Spec lint:** all six sections show 0 issues.
- **Register:** 150 rows, 0 WRONG.
- **Independent checker:** a fresh script that reads only the zip and the source data sheets re-derives every feeder, short-circuit, step-load and photometric number, with 0 mismatches.

**Output:** `/filesystem/final_batch4__electrical_task8_electrical_specs__blind/output/submission.zip` (6 DOCX sections plus `design_basis.xlsx`).

## (a) Findings about limits on continuous results
- **#10, cumulative voltage drop:** I added a CumulativeVD sheet covering 20 paths, normal and generator. The design passes under both the per-feeder and the cumulative reading; the tightest path is MSB + HM1 at 2.814 % against 3 %. No design change was needed.
- **#11, transformer secondary conductors not protected by the panel mains:** I upsized the conductors instead of lowering the mains, because lower mains would break the 15 % spare-capacity rule. LP1A is now 2 × 3/0 and LC1 and LE1 are 1/0.
  - The same check caught two more gaps: HE1 is now 4/0, and the T-E1 primary is protected at 60 A.
  - LE1 now needs 2 in conduit instead of the modelled 1.25 in, recorded as a finding against the model.
  - New findings F-22 to F-24 record these.
- **#15, step load:** no change. Three steps are the minimum feasible, because putting all ATS-E loads in one step gives a 16.94 % dip, over the 15 % limit.
- **My own margin sweep:** Break Rooms 160 and 260 and Mechanical Room 120 cleared the illuminance acceptance by only about 1 %. I added one luminaire in each, which leaves at least 2 % margin everywhere; building LPD rises to 0.2626 W/ft².

## (b) Findings about facts and readings
I accepted these after re-reading the sources:
- **#1:** 26 32 15 choices, blanks and specifier guidance are all resolved.
- **#2:** the O&M and Army facility-data paragraphs are in all five equipment sections.
- **#3:** the UFC 3-520-01 requirements are now in the specs:
  - 15 % spare capacity and empty space, 54 poles, lock-on red breakers;
  - "Fire Protection/Life safety Equipment" labels;
  - 5 % phase balance, steel barriers, and the neutral-to-ground surge rating at LC1.

  Findings F-10 and F-11 are corrected to match.
- **#4 and #5:** the transformer efficiency values (10 CFR 431) and the surge protector rows are fixed in the Register.
- **#6:** the Register now carries every feeder load, routed length and raceway, plus the conductor, raceway, load, reflectance and photometric data. It stays within 150 rows by merging related rows (up to 3 clauses each) and is ordered so each document's governing row comes first, then the hard limits.
- **#7:** reviewer codes follow the strict SOW Table 2 reading in all six sections.
- **#8, #9 and #12:** aluminum enclosure only; liquidtight flexible conduit for vibrating equipment, and no IMC; the gas-engine, Division 23 and 2/3-pitch/VPI text is deleted.
- **#13:** units and formatting fixed.
- **#16:** the Sections-sheet descriptions are corrected.

Where I kept my answer, with the source:
- **#14, fuses:** I kept Class R fused switches. UFC 3-520-01 3-2.8 says "Use fused switches that utilize Class R fuseholders and fuses" and lists "a. Fused disconnect" where fault current exceeds 10 kAIC, which applies at several 480 V buses (10.4 to 17 kA).
- **#13, °C ratings:** transformer and generator temperature-rise ratings stay in °C, as product ratings; the inch-pound UFGS masters and UFC 3-520-01 3-1.1 state them that way.
- **#16, fault-current label:** it stays reviewer code RO, because a label is not a report, calculation or drawing.

Other things I found and fixed:
- **FAR rows:** FAR 11.002(a)(1)(ii) and 36.202 were missing from the Register; the first is the over-specification rule the grading names.
- **26 32 15 crankcase paragraph:** it had no text, because the master puts it inside a note.
- **Master duplicates and leftovers:** duplicate master paragraphs and a sentence about parallel operation (this project has one set) are removed.
- **Cross-references:** two references are corrected to match their exact paragraph headings.

## Margins, tightest item per hard limit

| Limit | Tightest item | Value vs limit | Margin |
|---|---|---|---|
| Voltage drop per feeder | GEN-ATSL | 1.447 % ≤ 2 % | 27.6 % |
| Cumulative voltage drop | HM1 (normal) | 2.814 % ≤ 3 % | 6.2 % |
| Raceway fill | GEN-ATSE | 34.05 % ≤ 40 % | 14.9 % |
| Short-circuit rating | MSB | 17.07 kA ≤ 18 kA | 5.2 % |
| Step voltage dip / recovery | step 3 | 10.252 % ≤ 15 %; 1.42 s ≤ 3 s | 31.7 % / 52.7 % |
| Generator running load | GEN-1 | 115.2 kW ≤ 150 kW | 23.2 % |
| Average illuminance | corridors 110/210 | 9.27 ≥ 9 fc | 3.0 % |
| Uniformity | Break Rooms 160/260 | 4.30 ≤ 4.4 | 2.3 % |
| Building LPD | whole building | 0.2626 ≤ 0.285 W/ft² (383 luminaires, 10,084 W) | 7.9 % |

The only results at exactly 0 % margin are discrete ratings, which comply when met exactly: on 15 feeders the protecting device equals the CDS-7 column 6 maximum for that conductor, and H2A's 150 A ampacity equals its 150 A design load. Going a size up there would be over-provision.

The independent checker is saved as `/tmp/work/scripts/final_check.py`.