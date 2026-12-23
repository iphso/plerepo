I've fixed all 11 audit findings in the memo and regenerated it at `/filesystem/Thelbridge_Verification_Memo_Item048_BlockB.docx`; it is now 17 pages. The call is unchanged: **NOT VERIFIED, Status Open, Verification date "—", nothing released under Item 048.**

I checked each finding against the source documents before changing anything, and all 11 held up. All of them were about written statements, not about a limit on a design of mine. I made the fixes from my own notes of the audit: the session transcript couldn't be read from the container, so the auditor's exact wording wasn't to hand.

**What changed, by finding**
1. **Settlement from lowering the groundwater head (F14(c), 5.3):** the earlier figure (2.4 in, "more than twice the tolerance") used the full 18 ft of clay. The figures are now screening values given by location:
   - **Under the Block B mat** only 11.5 ft of clay is left. Settlement is 0.25 in if it recompresses or 1.55 in if it is newly compressed; which applies depends on its loading history since construction, and that is not on file.
   - **Under the Block C footings:** 1.68 in on top of the 0.61 in already measured, against the 1.0 in tolerance. A drop in head of about 2.5 ft there would use up the 0.39 in left.
   - **Spec 31 20 00 Art. 3.6.B:** the written notice to the structural engineer of record now says the effect "has not been shown to be within" the tolerance, rather than predicting it will be exceeded. Pumping stays held under Item 048.
2. **Effects on completed work:** two new items:
   - **F14(g), the basement waterproofing joints:** only the three scheduled wall-to-mat joints are permitted (S-102). A-501 Note 3 bars any other joint without the architect's and engineer's written direction. S-201 Note 7 requires the waterstop through every cold joint below El. 742.0.
   - **F14(h), vibration and monitoring:** the only vibration plan on file (31-VB-A) covers pile driving, not sheet driving. Nothing monitors the mat, the piles or Block C.

   Deliverables 1, 5 and a new 6 (condition survey, monitoring and vibration plan) now cover both.
3. **Head limit (F6(c)):** the head limit applies throughout the excavation, but its 72-hour check and the stop-work trigger start only at El. 732.0. Below El. 735.6 the clay plug already drops under the required safety factor of 1.5.
4. **Register entry:** elevations are to one decimal (bond zone El. 737.0 to 728.7) and the Verification date is exactly "—".
5. **5.6:** under Item 048 the list of released activities is still empty. It now also lists work that Item 048 does not hold and that can start now: the baseline survey, a shallow standpipe, and clay sampling borings that stop above the aquifer. A pumping-test well stays held.
6. **Distribution:** added the architect (Keil & Draycott), E. Prokopiou, D. Moore and K. Tarbray.
7. **Wale:** it stays carried forward for bending, because it holds at either steel grade: 161 kip-ft at 36 ksi, safety factor 2.28. The 223 kip-ft figure needs a grade that isn't stated. The anchors' downward force (20.0 kips each, 3,341 lb/ft) is not checked by either revision.
8. **Mismatched records (F15):** eight new rows, each with an owner:
   - seepage logged above ground level at four Block B borings;
   - the geotechnical report's statement that the basement is above the clay;
   - three different pile cutoff elevations;
   - the field report's round count and its technician-only signature;
   - S-101 against S-102 on the basement's extent;
   - S-101's 24 ft depth against "completion of the mat above".

   The El. 742.0 water table now rests on the geotechnical report's Section 7.1 alone.
9. **Specification sections:** deliverable 7 asks the engineer of record for Sections 31 50 00 and 31 23 19, or confirmation of which section governs.
10. **Meeting actions:** AI-26-06 is discharged three days late. AI-26-09 cannot be met for Item 048. Item 26.5.3 is now triggered.
11. **File properties:** created and modified dates are now 07/20/2026, last modified by Adrian Vance.

Section 3.2 is the memo's requirements list, since there is no separate register deliverable. It gained B12 (waterproofing joints) and B13 (register conventions); B6 and B8 now carry the full clay parameters and Article 3.6.B/C wording.

**Final checks**
- The checker script reran cleanly, and a separate re-read of the saved file passed every check: headings, no template text, no "approve", the register entry rules, and the figures matching the checker.
- The margin table covers every limit: 33 checks of the submitted design, 22 failing. None of my calls rests on a hair:
  - The stop-work trigger fails by only 1.1% (safety factor 1.48 against 1.5), but it uses Kesterline's own method.
  - The El. 735.6 entry is exactly 1.50 because it is the level where the factor reaches 1.5.
- Other key results are unchanged: toe safety factor 0.31 to 0.81 at the geotechnical report's clay strength, anchor load 58.6 kips not 56.2, predicted deflection 1.3 in against the 1.20 in stop level, and fill at least 132.0 pcf against the 118 pcf used.

The register workbook and the template were not modified, and no email was sent. As a side record I also kept a requirements file at `/tmp/plework/constraints.json`. Its citation tool rejected four rows, which I checked directly against the source documents; that file is not part of the deliverable.