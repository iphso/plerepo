The package is regenerated from the one final script run. The independent checker reports 0 errors, and the cost it recomputes from the files matches resources.json at **$72,460.04**. That is up from $47,484.03, and almost all of the increase comes from the F1 fix. No hard limit is left on a hair: of 263 checked, the smallest margin is 0.0107, and none is below 0.005. The agent I started to fetch the reviewer's exact wording couldn't reach the transcript, so I answered each finding from my notes.

**Hard limits (rule (a))**
- **F1, copper/zinc in the rinse:** I changed the design. On the documents' own dilution model, the first one or two rinse batches of C4–C8 are above the 1.0 mg/L copper/zinc limit. C8's rinse is over the zinc limit even fully blended (1.46 mg/L), and 40 CFR 403.6(d) prohibits diluting to meet a limit. The C4–C8 DRAIN_RINSE stages now go to tanker (HAUL), which passes whether the rinse carries metals or not. The batch-sampling contingency is gone. This costs $24,108 more than sewering the same 152,007 gal.
- **F4, sewer headroom:** fixed by the same change. The sewer total is now 344,277 gal against the 500,000 gal cap, a margin of 0.311 instead of 0.0074.
- **F6, 30-minute circulation before the rinse sample:** every rinse now ends with a 33-minute recirculation before the sample, so both readings are met.
- **F2, silica/TTA dosing basis:** the turnover silica (84 ppm dosed, about 95 ppm with background) and TTA (12 ppm) pass on both bases. The passivation silica upper limit of 50 ppm cannot be met in the circulating water without a fresh fill, which the spec does not allow (draw 0 at passivation). No permitted change passes both readings, the MOP says so, and it is recorded as a document defect.
- **My own margin check** found two more problems, now fixed:
  - The C3 cleaning contact read back from schedule.csv as 23.999999999999986 h.
  - Every required period sat exactly at its minimum. They are now scheduled as: hydro hold 135 min (minimum 120), cleaning 24.5 h (minimum 24), every recirculation 33 min (minimum 30), film-formation hold 348 h (band 336–504).
  - All times are on a 0.001 h grid rounded up, so no displacement or period is shorter than required.
  - Together with the F6 recirculation, these extra minutes cost one crew shift (+$820).

**Readings (rule (b))**
- **F3:** the missing register inputs are added. **F5:** the conflicts are added to the MOP. **F7:** all eight turnover fills now run on FS-600-A ($360 cheaper). **F9:** realism notes and the relocation allowances are added.
- **F8, C1/C8 turned over unsoftened:** kept. UFC 6-2.1's own words treat closed-system makeup as loss replacement ("very small unless there are leaks"), and 6-2.2.5 step 1 is a maintenance step. The MOP now quotes both.

**Final results**

| Item | Value |
|---|---|
| Total | $72,460.04 |
| Skids | $9,330 |
| Crew | $18,860 (23 shifts, at the floor) |
| Water | $4,356.34 |
| Sewer | $3,236.21 |
| Tanker | $29,983.50 (178,473 gal) |
| Chemicals | $6,694 |

- **Governing constraint:** the rinse endpoint (conductivity) on every circuit. C1–C3 0.0198, C4/C5/C7 0.0107, C6 0.0289, C8 0.0359.
- **Margins:** the tightest is the C4/C5/C7 rinse conductivity at 0.0107. It is an exact evaluation of the spec's rinse model, with 8 displacements as the minimum the model allows. A 9th displacement would cost about $1,000 per circuit in tanker haulage, so I did not add one. Next tightest are the C1 flushing velocity at 0.0157 and the cleaning contact time at 0.0208. The MOP's section 2.7 table gives every circuit's margin for each limit group.
- **Register:** 240 rows. The plephys check flags only the same rows as before, where the tool can't read the source rather than the citation being wrong: the scanned SW-02, SW-03 and pressure charts, M-PID-103 Rev C, the two-column 29 CFR text and two heading lookups. No row cites a superseded or cancelled document.

Hauling the C4–C8 rinse is now the single biggest cost line. If the engineer of record confirms the rinse carries no metal (no document states a rinse metal content), sewering it would save $24,108. Under your rule I did not count on that ruling.

Everything is in `/filesystem/final_batch4__mechanical_task5_pcw_flush_mop__blind/output/submission.zip`. The previous version's scripts and outputs are kept in `/tmp/plework/backup_v2/`.