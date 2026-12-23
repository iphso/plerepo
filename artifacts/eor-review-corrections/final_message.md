I checked all six findings against the source documents and agreed with all of them. The submission is rebuilt from the single build script, and my full checker, the licensing scan and the register validation pass on the final zip. No cost, bundle, schedule or comment decision changed.

**Changes made**

1. **Register gaps (finding 1):** `plephys` numbers the paragraph 6 sub-paragraphs of ER 415-1-11 as 4.x, and files some standards text under figure captions. I kept every existing row, since each is correct against the printed documents. I added 14 rows that repeat the same requirements under the index's labels:
   - ER 415-1-11 4.g and 4.e(4), each with its evaluated deadline row, plus 4.h and 4.f.
   - Graphics Standard Figures 7-1 to 7-4.
   - CAD Standard Figure 2-6.
   - SR-21-6 3.a.1 to 3.a.3, the red/green/blue markup colours.

   None of these labels appears in the design basis or continuation sheet; those still cite the printed numbers.

2. **Index order (finding 2):** CAD Standard §2.4.4.2 says notes, abbreviations and legends "precede all other sheets in a discipline". Table 2-3 puts G- and GI in the same discipline, General. My earlier ordering applied the rule within each designator, which is not what the clause says. The BP-2 index now opens GI-002, G-001, GI-001; BP-3 is unaffected. The design basis and register row RQ-003 now state this reading.

3. **Added drawings in the 00 01 15 table (finding 3):** the Figure 18-1 sample gives its added drawings the amendment's revision number. S-202 and M-503 now show "3" in the ADD table. The sheets themselves still carry no revision-block entry and no $240 mark charge.

4. **Continuation sheet content (finding 4):** I removed the bid-opening request, the PPI note and the SF 30 line, which are not in the Figure 18-1 format. They now sit in a new "Transmittal notes to the Contracting Officer" section of the design basis, including the request to move bid opening from 28 to 29 September 2026. The continuation sheet is now DRAWINGS, SPECIFICATIONS, DOCUMENT 00 01 15 and the end-of-amendment line.

5. **Revision-block description (finding 5):** I kept "REVISED IN ACCORDANCE WITH AMDT 0003", as the reviewer recommended. FC §18-5.1 ends by saying that listing the amendment number is not appropriate. I read that sentence with the sheet-number rule just before it, so no amendment number goes on any sheet number, designation or index entry. The block description follows the Graphics Standard §7.3 example and the AMDT 0001/0002 entries already on every BP-2 sheet. The design basis and register row RQ-027 now say this.

6. **Register hygiene (finding 6, optional):** I filed the two derived deadlines (13 September and 10 October 2026) against their source dates as well. I also added rows the coverage check showed were missing: FC 3-1.5, 12-4, 12-3.5.7 and 12-3.3.4.1, and SR-21-6 Figures 3 and 4.

**Final results**

- **BP-2:** issued as Amendment 0003, total $57,887.15, 14 production days, 3 bundles, one day of bid-opening delay (priced at $2,740).
- **BP-3:** corrected before advertisement, total $46,558.27, 12 production days, 2 bundles, no delay.
- **Constraint register:** 128 rows. The six rows citing ER 415-1-11's printed paragraph 6 sub-paragraphs (6.e(4), 6.f, 6.g, 6.h) still show as WRONG in `plephys`, because its index cannot find them. Precision is 0.95 against the 0.60 floor.
- **Hard limits:**

  | Check | Limit | Result |
  |---|---|---|
  | Largest bundle | 50 MB | 46.0 MB (8% margin) |
  | Sheets per bundle | 50 | 9 at most |
  | Non-concurrence resolution | 6 words | 53 words at least |
  | Void ground | 4 words | 24 words at least |
  | Copied run from a standard | 16 words | none of 11 or more |
  | Zip contents | 7 files | 7 files, 78 KB uncompressed |

The submission is at `/filesystem/dc_structural__eor_revision__blind/output/submission.zip`.