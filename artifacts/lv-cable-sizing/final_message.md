I've worked through all 10 findings and regenerated the package. The final installed cost is **USD 150,257.38**, down from USD 150,888.04. My checker reports 0 failures, and a separate re-check script reads only the zip and project files and gets the same total as the cost ledger. The zip holds exactly the five required files.

**Findings and what I did**

| # | Finding | Decision |
|---|---|---|
| 1 | Terminal-reduction route not searched | **Agreed and adopted.** B-17 is now #4 CU with a 10 ft #6 section at CMP-1, which lets F-05 drop to 3 × 500 kcmil AL. I did not take your full USD 147,243.58 package: its F-10 (2 × 500 kcmil AL) clears the duct-bank ampacity by only 0.75 %, and 0.19 % under the least favourable reading. I re-ran the optimisation requiring every limit to be at least 1 % clear under every reading. The cheapest design that passes moves F-10 to 2 × 350 kcmil CU, which clears by at least 2.83 %. |
| 2 | B-08 grounding conductor #4 won't fit the KEF-1 terminal | **Agreed.** It stays #4, because #6 is 0.66 cmil short of the proportional increase. It is reduced to #6 for the last 10 ft at KEF-1, and the schedule shows this. B-07 and B-17 keep #8: the spec (26 05 19 para 1.3) makes the Cascadia engineering data, including its dimensional data, the data of record. |
| 3–5 | Register gaps, wrong sources, duplicates, citations | **Agreed.** The register was rebuilt with 328 rows. It now has every circuit's own input values (load, device, power factor, motor currents, terminal limits, riser lengths, duct positions). Design results were taken out of value cells, the duplicates were removed, E-601 is cited at its current revision, and UFC 3-501-01 3-2.7.4.4.1 was added. |
| 6 | F-05 grounding-conductor basis not stated | **Stated.** The NFPA 70 250.122(B) minimum-ampacity reference governs as the more restrictive reading, giving 4/0 CU. |
| 7 | Size-standardisation count | **Stated.** I count copper and aluminium of one size separately, including reduced sections. The design uses five under either count. |
| 8 | Thin margins | **F-10 redesigned.** Values that meet a published table value exactly (B-15, F-07, F-11) are kept, since going a size up would be over-provision. The calc book front sheet now has the margin table and the duct-bank sensitivity table. |
| 9 | Fire pump showed only the locked-rotor case | **Agreed.** F-03 now shows the governing running case: 96 A, 1.409 % against a 5 % limit. Locked rotor is 2.784 % against 15 %. FP-1's 96 A and 543 A are in the register. |
| 10 | SE-1 voltage-drop load | **1600 A reading kept.** The owner's standard (EDS-26 2.3) says "Either reading is accepted on this project; state on the schedule which was used". E-621 note 3 states it. Under the 2000 A reading several branch circuits would go over 5 % total (for example B-06 at about 5.2 %), so this design relies on that clause. |

**Margins (smallest per check type)**

| Check | Smallest margin | Where |
|---|---|---|
| Duct-bank ampacity, worst reading | 1.48 % | SE-1 |
| Total voltage drop | 1.59 % | B-06 (4.921 %) |
| Feeder voltage drop | 5.06 % | F-05 at DP-3 |
| Branch-circuit own drop | 30.2 % | — |
| Fire pump | 72 % | F-03 |
| Raceway / tray fill | ≥ 24.7 % | — |

- **At or near 0 %, by design:** B-15 (65 A against 65 A) and F-07 (1.07 %) meet published table values exactly, so they comply as published.
- **One item outside my control:** MSB-1 spare capacity (1.15 × 1732 A = 1991.8 A against its 2000 A bus) clears by only 0.41 %. The bus rating comes from the equipment schedule and no conductor choice changes it, so I left it and recorded it in the design basis and the register. Counted as spare/rating instead, MSB-1 has 13.4 %, below the 15 %.

**Final selections**
- **SE-1:** 5 × 600 kcmil CU in ducts D1, D3, D4, D8, D9.
- **F-10:** 2 × 350 kcmil CU in D5, D10; D2, D6 and D7 left empty.
- **F-05:** 3 × 500 kcmil AL in E1–E3, grounding conductor 4/0 CU.
- **F-02 and F-06:** 2 × 300 kcmil AL each.
- **Large sizes:** five distinct sizes above #1 (limit five).

**Register check:** the plephys validator reports 0.98 precision. The only 5 rows it marks wrong are the "NFPA 70 (2023)" rows, which it can't match because the code isn't in the project files; the task rules treat those rows as neutral.

**Assumptions**
- The splice or reducing kits for the two reductions are not priced; neither price list has a unit price for them.
- The six alternative duct-bank calculation readings are my own set.

Files are in `/filesystem/electrical__lv_cable_sizing__blind/output/`:
- submission.zip