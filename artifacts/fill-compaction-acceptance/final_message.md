I've revised the acceptance record and regenerated it at `/filesystem/Thelbridge_Materials_Acceptance_Fill_Compaction_2026-0708.docx`. It is now 15 pages, dated 07/15/2026, and the determination is still **REJECTED**. I checked each of the 11 findings against the documents. All 11 led to changes, but I adopted only part of finding 1. The full checker re-run passes with no failures; the only two quotes it can't match in the sources are expected (a column header split in the PDF's text, and my own proposed register wording). Nothing was sent externally.

**(a) Continuous limits**
- **F1 (numeric limits, test-by-test evaluation): partly right.**
  - **Adopted:**
    - Table 2 has a "Ground for rejection" column.
    - The moisture criterion for Lift 6 as a whole is now **NOT MET**.
    - Table 1 lists both lab references on file with their values and status.
    - The record now says explicitly why the tests are not worked against either one.
  - **Not adopted:** stating numeric limits, or computing each test's result against VMT-25-0918-P04. The documents' own words don't support it:
    - Article 1.4.C requires the values to be "determined by ASTM D1557 Method C on the material actually placed at that location".
    - VMT-25-0918-P04 §7 limits itself to "Package A structural fill placed from the Larchwood Pit source".
    - The Contractor's log puts the source at the stockpile north of Block C, and says "no off-site delivery tickets apply to this work".
    - RFI 079 allowed reuse of that stockpile only "subject to gradation retest; see letter TPM-25-079", and neither the letter nor the retest is on file.
- **F5 (Lift 6 test frequency): right.** The count is now MET (4 tests against 3 required), but coverage of the finished lift is INCONCLUSIVE: the tests ran 0715 to 1130 while placement went on until 1700.

**(b) Facts or readings**
- **F2:** A new finding 4.4 covers Register Item 012, Submittals 31-PR-A and 31-BR-A, and RFI 014. These establish the 128.4 pcf report only for the Larchwood Pit borrow, and all of them predate RFI 079 on the stockpile.
- **F3:**
  - The wording on the missing D1557 test is corrected. It now says no D1557 test is shown to correspond to the stockpile and none is on file in the Submittal Register to 07/13/2026.
  - Lifts 1 to 5 are no longer ordered removed outright. Each must instead be (a) accepted on test reports that meet set conditions, (b) removed and re-placed, or (c) handled by an alternative the EOR accepts in writing.
- **F4:** The test strip is now INCONCLUSIVE, and "APPLIES" is replaced by "NOT MET – Lift 6 non-conforming".
- **F6:** Table 3 gains rows for 1.3.D (MET), 1.4.A (lab MET; Contractor notification INCONCLUSIVE), 3.2.A and 3.2.C (both INCONCLUSIVE). The gradation table that Article 2.1.B refers to but Rev.3 doesn't print is referred to the EOR as Table 4 item 14. I also split 3.4.C.3 (no averaging, MET) from 3.4.D (no density-only acceptance, NOT MET).
- **Other calls changed to INCONCLUSIVE:** Articles 1.5.A.2, 2.1.A, 3.7.A.2 and the existence of a corresponding D1557 (1.3.E, 1.4.C, 2.1.D). The missing input is the identification of the stockpile.
- **F7:** The schedule's "at minimum" is now quoted. The Level-3 point now rests on physical scope:
  - S-310 Note 1: the slab "bears on concrete beams and columns".
  - The pre-pour inspection sheet: the slab cage was inspected on falsework.
  - The register names Items 052 and 053 as the hold-point items.
- **F8:** The RFI 065 log line is to be annotated rather than corrected. It was answered under Rev.1 (text not on file), and Rev.3 governs.
- **F9:** The record is dated 07/15/2026, the register's anchor date; no document in the file is dated later.
- **F10:** Distribution now follows Minutes item 26.4.3 and the routing through A. Vance in the reviewer-assignments note.
- **F11:** The page-count field and the document statistics now match the 15-page render.

While checking these, I also found that RFI 065 was answered by K. Tarbray and RFI 014 by R. Nimkar, so Table 4 now assigns the annotations to them. Lift 6 also fails the first condition of Article 3.7.C ("Any lift not meeting Article 3.4.B"), which strengthens the non-conformance call.

**Final key results**
- **Tests:** FD-14 to FD-17 are rejected, and Lift 6 is non-conforming under Article 3.7.C.
- **Basis:** Article 3.4.B. At each location, dry density must be at least 95% of the D1557 Method C maximum, and moisture within −1 to +2 points of optimum, both for the material actually placed. The numbers are withheld until the stockpile is identified.
  - The 2024 D698 curve (118.6 pcf, 12.1%) is excluded by Article 1.2.A.1.
  - VMT-25-0918-P04 (128.4 pcf, 9.2%) applies only if the stockpile is shown to be Larchwood Pit material; otherwise a new D1557 test is needed.
- **Moisture:** the dry and wet readings are 3.7 points apart, wider than the 3.0-point window, so at least two of the four locations fail whatever optimum is eventually set.
- **Frequency:** 11400 ÷ 5000 = 2.28, so 3 tests per lift and 18 in all. No test records are on file for Lifts 1 to 5.
- **Item 054:** reported to the Owner as NOT CLEARED. It holds all work on the fill but does not by itself hold the Level-3 pour, whose release is A. Vance's decision.
- **Requirements tracking:** my internal tracker now holds 58 requirements and 97 checks. Every clause of Section 31 20 00 is either covered or ruled out, with no wrong or conflicting rows.