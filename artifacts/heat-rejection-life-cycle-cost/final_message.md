All ten findings are dealt with: nine are fixed in the design or the documents, and on the weather-data treatment I kept the documented method. The package is regenerated in `output/submission.zip`, and my full checker re-read the zip and reports no problems. One real risk remains: the ANNEX water allocation is met by only 0.16 %, and the documents leave no design that does better on that without losing too much net savings.

**How each finding was handled**
1. **ANNEX net savings too low:** adopted. Reset is now floor 78.8 °F, offset 11.3 °F, cycles of concentration (COC) 4.00, giving net savings of $269,103. That is 0.55 % below the best design I found ($270,594).
2. **LAB COC:** adopted, 3.87.
3. **Dropping observations with no wet bulb:** your figure checks out. ANNEX would use 12,675 kgal/yr against its 12,600 allocation. I kept my method anyway, because DC-02 5.1 counts every FM-15/16 observation and 5.3 says "bin each observation". DC-02 5.5 sets the mean station pressure, and none of the 877 observations whose wet bulb I computed reports its own pressure. I searched ANNEX under both readings and no design passes both:
   - The best design that stays inside the allocation with those observations dropped is 2.76 % below the best net savings.
   - Under my method the most allocation margin available within 1 % of the best is 0.29 %.
   
   The design basis now records this.
4. **CUP COC:** 4.14. The wording now says the allowable is "rounded down to two decimals".
5. **Motor efficiency row:** now 91.7 % (20 hp, 6-pole, enclosed, 10 CFR 431.25 Table 5).
6. **Missing 10 CFR 436 clauses:** added 436.14(d)(2)(i), (f), (g), (b) and 436.18(e).
7. **Water quality inputs:** added rows for TDS 1720 mg/L and silica 16.0 mg/L (WT-01 paragraph 2).
8. **Duplicate drawing-note rows:** removed. The register is exactly 150 rows.
9. **CONFLICT 2 line:** now reads `ADOPTED UFM 3-230-13 (5 February 2026) 1-2 | SET ASIDE UFC 3-230-13 (1 March 2023)`.
10. **Roof area margin:** switched to the union of the clearance zones. CUP 0.3022 and ANNEX 0.3120 match your figures. LAB recomputes to 0.2244, not 0.147: the three grown frames cover 60 × 44 = 2,640 ft² of a 3,404 ft² zone. LAB's governing constraint does not change.

The drawing title blocks now show Revision 1 with these changes. In this last pass I also added a design-basis note on why the design flows sit exactly at the tower model's minimum flow ratio of 0.75: one percent more flow cuts net savings by 1.8–2.0 %.

**Final results**

| Plant | Design | Net savings | Governing constraint (margin) | Peak kW / spare | Makeup / allocation (kgal/yr) |
|---|---|---|---|---|---|
| CUP | 4 × CTX-0600-S, 1800 gpm, 65.0 / 11.5 °F, COC 4.14 | $246,167 | electrical capacity (0.0245) | 515.07 / 528 | 9,448.7 / 10,300 |
| ANNEX | 4 × CTX-0600-S, 1800 gpm, 78.8 / 11.3 °F, COC 4.00 | $269,103 | water allocation (0.0016) | 570.02 / 590 | 12,579.6 / 12,600 |
| LAB | 3 × CTX-0900-H, 2025 gpm, 58.0 / 8.5 °F, COC 3.87 | $304,890 | electrical capacity (0.0125) | 633.12 / 641.14 | 16,848.0 / 17,400 |

**Hard-limit margins (printed for every plant)**
- Everything not listed below clears its limit by at least 1.25 %. Tower capability margins are 10.7 % (CUP), 12.4 % (ANNEX) and 7.9 % (LAB).
- **ANNEX water allocation, 0.16 % (about 20 kgal):** this is the risk above. It passes only if an independent recalculation agrees with mine to within 0.16 %.
- **Limits that sit exactly on a value the rule or a catalogue fixes:**
  - **COC:** each is the allowable rounded down to two decimals. The design return-water temperature could run 0.11 °F (CUP, ANNEX) or 0.20 °F (LAB) warmer before the 0.01 tolerance is used up.
  - **Flow ratio 0.75:** this is inside the limit under DC-02 6.6 ("at or above"), DC-02 6.8 and the EnergyPlus source, which flags only values below the minimum.
  - **Drift 0.002 %:** equal to the DE-2 eliminator's certified rate.
  - **Motor efficiency 91.7 %:** equal to the Table 5 value.

**Register check:** the validator flags 4 of the 150 rows: 10 CFR 436.14(d)(2)(i), (f), (g) and 436.17(d). These are false flags. I read the CFR text and all four clauses exist; the tool files them under the section named in the page header (436.15 or 436.18).