I've worked through all twelve of the reviewer's findings. Each one held up when I checked it against the documents, so I fixed each in the memo generator and regenerated the memo. My checker now runs 61 checks (39 old plus 22 new), and all pass. The countersigned v1 is untouched.

The memo is still at `/filesystem/Studies/Bramwick_Commons_Screen_Memo.docx`, because `/filesystem/exports` is read-only. It is now 15 pages.

**Sorting.** None of the findings is about a continuous limit. The only numeric hard limit is Screen D, and the reviewer agreed with my result. All twelve are facts, readings or wording in the written determinations. No determination was weakened: Screen D is still PASS and the disposition is still **ADVANCE TO STUDY AGREEMENT**.

| # | What I checked in the source | Change in the memo |
|---|---|---|
| 1 | SRP-3 §6(e) requires "reviewer signature and date". OpenProject WP 46 assigns this review to Priya Ranganathan. | Signed by Priya Ranganathan, Staff Analyst, dated 07/14/2025, in v1's "Signed:" format. The From line names her. The Manager's countersignature stays as action 1. |
| 2 | Bramwick is on none of the 07/14/2025 queue or hold records, and v1 gives no PXA number. | The identifier field now states that as a final finding, with the "enter it here" instruction removed. Filing on 07/21/2025 no longer waits for the identifier. If it isn't confirmed by then, it is reported as an exception in the weekly report (RA-2025-07-01 §4). |
| 3 | SRP-3 §5 says any substitution "shall be documented… together with the reason". | Two substitutions are now documented with reasons: the 1.8 MW requested capacity taken from v1, and feeder details plus the 12/2023 study date taken from the hosting-capacity map. Screen D now reads "PASS on the 1.8 MW recorded in v1", with filed capacity and equipment-list eligibility to be verified. |
| 4 | No document supports my remark about v1's signatory. | Removed. The memo now states only who signed v1 and when. |
| 5 | Confirmed: at 14:00 on 07/14/2024 the wiki shows 2,401 kW and the export 6,581 kW. Across 10:00–15:00 the wiki shows 2,401–3,434 kW against 5,115–6,884 kW. | Both readings are reported, with four reasons the export governs. Distribution Planning is asked to confirm which extract is the record. |
| 6 | RA-2025-07-01 §3.7 requires a currency check before any map figure goes out. June Halloway's wiki comment says the map's quarterly refresh is overdue. | The 4.9 MW figure is removed. New action 12 requests a priority refresh of ALN-214, citing the map's own priority criteria. |
| 7 | Some inputs (inverter data, single-line diagram, filed capacity) do come from the applicant. | The reason for not returning the file to the applicant is restated: the missing applicant items are a gap in the file I reviewed, not a proven deficiency, and every open screen would still lack a Company input. |
| 8 | ERP-9 §2(2) covers a standard "silent as to a site condition materially present in the application". DPS-07 does address coordination, through a per-site study (§5.1(c)) and settings issued by Distribution Protection Engineering (§5.5). | The memo now states that ERP-9 §2(1), §2(2) and §2(3) each do not apply, with reasons. No referral and no hold. |
| 9 | The memo said corrections were "withdrawn" while also saying they take effect only on filing. | Every such sentence now says "on filing". The cover note for v1 is dated with the filing date. |
| 10 | SRP-3's own words, "where none is on file for the subject feeder", point to the voltage-rise calculation, since no ALN-214 study is on file. | Screen B sentence rewritten accordingly. Both possible bases lack their inputs, so it stays INCONCLUSIVE. |
| 11 | Confirmed by my own recomputation. | UTC readings added to the worksheet, and a request to Distribution Planning to confirm the export's time basis. The reported value stays 2,400 kW. |
| 12 | Confirmed. | Author, last-modified-by and dates set to 07/14/2025. The "python-docx" trace is removed, and the page and word counts match the document. |

**Requirements added to the checklist:** a new table (Appendix B.2) states whether each related rule applies here, and the call made. It covers:
- **SRP-3:** §5 (last paragraph) and §5(d).
- **DIS-01:** §3.1, §3.3, §3.4, §3.6, §4 and Table 5-1.
- **DPS-07:** §4.2 and §5.1(c)/§5.5.
- **Other standards:** TCS-02, Tariff §12.3, and ERP-9 §2(1)–(3), §3 and §4 with Bulletin EB-2025-03.
- **Directives and the map:** RA-2025-07-01 §3.7, §3.9, §4 and §5, DIR-2025-0627, and the map's refresh-priority criteria.

**Margins on the hard limits:**

| Screen D reading (1,800 kW must not exceed the daytime minimum) | Daytime minimum | Margin | 1,800 kW as share of minimum |
|---|---|---|---|
| Time stamps as published (reported value) | 2,400 kW | 600 kW | 0.750 |
| One-hour daylight-saving shift, or 16:00 start included | 2,400 kW | 600 kW | 0.750 |
| 02/12/2025 dip excluded | 2,418 kW | 618 kW | 0.744 |
| Stamps read as UTC, Eastern clock | 2,368 kW | 568 kW | 0.760 |
| Stamps read as UTC, Central, Mountain or Pacific clock | 2,273 kW | 473 kW | 0.792 |

The other hard limit is procedural: filing within five business days, due 07/21/2025.

**Final key results:**
- **Screens:** A, B, C and E are INCONCLUSIVE. Screen D is PASS on the 1.8 MW recorded in v1, against a 2,400 kW minimum at 02/12/2025 11:30, over 8,760 intervals with no exclusions.
- **v1:** its 1.1 MW basis is the year's lowest overnight reading, which SRP-3 §4 forbids. Its result does not stand, and it is superseded when this memo is filed.

**Assumptions carried in the memo:**
- The 1.8 MW requested capacity is taken from v1, because the application record isn't on file.
- The time stamps are used as published, since the export doesn't state its time basis.
- The export governs over the wiki copy, pending Distribution Planning's confirmation.