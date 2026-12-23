I checked all ten findings against the record text, and all ten were right. I fixed each one and regenerated the letter and work package #47 from one script, `/tmp/plework/build_all.py`. It reads the four schedules, the permit, the agreement summary and the commissioning checklist, re-derives every figure, builds the letter and the WP text, then re-opens both. All 125 checks pass. There is no register deliverable in this task, so the new requirements went into the letter, the WP and the checker.

**Answer to Halbray:** no. On the record at 07/14/2025 we cannot energize on 07/29/2025. The backfeed can go ahead on that date only if the section 3 actions are done and on file with us before then.

**What changed in the letter**
- **Opening (9):** now a plain "Our answer: no", followed by the conditions under which the date could still hold.
- **Obstacles:**
  - The Township's final approval under the permit is still the first obstacle.
  - There are now five code nonconformances, A to E.
  - Items C, D and E are in equipment the backfeed energizes. Items A and B are energized only if the 30 A AUX-1 breaker is closed, but all five are permitted work, so they stand in the way either way (4).
- **New item E (1):** E-201 gives the CSB-1 label "the date of the calculation". NEC 110.16(B)(4) requires "the date the label was applied".
- **Item C fix (2):** the replacement cable needs insulation rated at least the 800 V circuit voltage, for example 2 kV RHW-2. The other option is to show the installed cable is also listed as RHW-2 at 2 kV. THWN-2 and XHHW-2 are gone from both the letter and the WP.
- **Item D fixes (3):** either document a 100%-rated main (1,660 A against 2,000 A, no protection change) or fit a 2,500 A main or an adjustable trip set at 2,075 A or more. A replacement main must be reviewed by Distribution Protection Engineering (DPE) before energization (DPS-07 §4.3, §5.1(c)).
- **New items F to I**, which the record neither proves wrong nor shows compliant, so the reissued schedules must cover them:
  - F: the arc-energy-reduction method and test record for the main (NEC 240.87) (3).
  - G: which busbar method governs, and the "multiple sources" warning label (7). I extended this to the four skid combiner panels (ACP-1 to ACP-4), which are in the same position; the reviewer had raised it for CSB-1 only.
  - H: short-circuit rating and arc-flash labels for the tracker controllers (6).
  - I: E-202 says "one per tracker block" but locates them at "rows 1 to 8" (5).
- **Section 3** now has seven actions, including the DPE review if the main is replaced. **Section 4** now lists the queue position (8).
- **File metadata (10):** cleaned; it is dated 07/14/2025 and shows the real page and word counts.
- The letter is now 5 pages. I switched the items from a five-column table to one block per item for readability.

WP #47 was updated in place, not recreated: items 1 to 10 plus the five separate reviews, with the same numbers as the letter. It is the only Halbray WP in the project.

**Margins of every hard limit (re-run)**

| Item / check | Value vs limit | Margin |
|---|---|---|
| NG-XT-225 / NG-XT-125 breakers ≥ 125% of output | 225 ≥ 203 A / 125 ≥ 112.8 A | +10.8% / +10.9% |
| 4/0 and 1 AWG conductors ≥ 125% of output | 230 ≥ 203 A / 130 ≥ 112.8 A | +13.3% / +15.3% |
| ACP bus, AD fuses, C-1 to C-4 breakers ≥ 125% of skid output | 600 ≥ 518.8 A | +15.7% |
| C feeders: ampacity ≥ 125% / ≥ breaker | 620 ≥ 518.8 A / 620 ≥ 600 A | +19.5% / +3.3% (table values) |
| ACP and CSB-1 buses, sum-of-ratings method | 575 ≤ 600 A / 2,430 ≤ 2,500 A | +4.3% / +2.9% (sums of ratings) |
| T-1 primary fuse ≤ 300% / main ≤ 125% secondary | 150 ≤ 328 A / 2,000 ≤ 2,255 A | +118.7% / +12.8% |
| Fault ratings (with inverter contribution) | 65 ≥ 31.4 (33.9) kA | +107% (+92%) |
| Main fix 1 (100% rated) / fix 2 (2,500 A) | 2,000 ≥ 1,660 A / 2,500 ≥ 2,075 A | +20.5% / +20.5% |
| Fix 2 within the 2,500 A bus and transformer limit | 2,500 = 2,500 A | exact standard rating |
| Main fix 3 setting window | 2,075 to 2,255 A | +8.7% |
| Item C fix, 2 kV insulation | 2,000 ≥ 800 V | +150% |
| Grounding conductors per Table 250.122; 30 A on 10 AWG | sizes as required | exact table sizes |

Four checks fail on purpose, and the checker confirms each: the as-built 2,000 A main (−3.6%, item D), the 125% busbar method at CSB-1 (−38.7%) and at the ACPs (−46.4%), which therefore cannot govern, and 600 V insulation (−25%), which is why it is excluded. No hard limit is close: the three margins under 5% are sums of breaker ratings or code-table values, so they don't depend on how the method is applied.

**Assumptions**
- The NEC 2023 text and its tables (310.16, 250.122, 240.6) aren't in the project files. I cited them from the code as adopted by the Township.
- The ACP busbar takes the 600 A AD fuses as its protective device.

Files are in `/filesystem`:
- Halbray_Backfeed_Reply.docx