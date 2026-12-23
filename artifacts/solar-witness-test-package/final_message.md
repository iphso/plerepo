I've worked through all nine findings. Seven are fixed as the reviewer proposed. Finding 5 I kept, with my reasons now written into the record. Finding 6 is fixed, but I corrected how the reviewer described the conflict. The package is regenerated and filed as revision 2, the case-tracking items are updated, and the full checker passes on the copy downloaded back from Nextcloud.

**Findings and what I did**

1. **Accepted.** CEL-2025-Q2's own wording supports the reviewer. Its "How to use this list" covers only the Inverters and PCS tabs, and its Notes say "eligibility requires the installed inverter to appear on the CURRENT CEL edition". RA-2025-07-01 §3.8 sets the same check. Cravenwood and Marden Falls are now marked **"waiver eligible"** and forwarded to Standards Engineering, which makes the disposition. "No waiver can be signed" is deleted. The missing device make/model, firmware and manufacturer evidence are kept as facts for Standards Engineering, not as reasons to refuse.
2. **Accepted.** The temporary project membership is disclosed on #45 and in the package (Section 12). The disclosure lists everything done while it existed: #49 was created then (08:37:47 UTC), the first batch comment was posted, and #45 was closed. I made no further permission changes, and #47–#49 stay at New.
3. **Accepted.** A corrected batch determination now supersedes the first comment on #45 and confirms the closure. #45 is still Closed.
4. **Accepted.**
   - Standards Engineering's ride-through confirmation is no longer a step before the test. Ride-through is checked per IEEE 1547.1 against the approved settings.
   - The broken DIS-01 §6 cross-reference is referred to Standards Engineering and does not hold the test.
   - Item 6 is now identification of the equipment under test (make, model, serial numbers, firmware).
   - The 510/720 kW and PV-750 rating questions are referred to Interconnection Studies.
5. **Kept, with the reasons written down.** No commissioning coordinator or DER Program Manager is named in the contact directory or OpenProject. Case #45 tasks its owner to "schedule whatever the outcome requires before PTO". So Evan Solberg holds #47–#49 for now. Each item says the DER Program Manager designates the coordinator. Reassigning to a field engineer would be designating a coordinator without authority.
6. **Accepted, framing corrected.** The DPS-07 / DIS-01 POI-recloser conflict is not "open at program level". ERP-9 §3 resolves it site by site on Form ER-11 ("No 'winning' document is selected across the program"), and case #40 covers the screening-stage applications. No Form ER-11, protective-equipment scoping or export-capability record is on file for Cravenwood, Darnwick, Holcott or Marden Falls. Whether a recloser is a further PTO condition there therefore cannot be determined from the files. This is now stated in §9.2, §10, §11 and the #47/#48 PTO conditions.
7. **Accepted.** Holcott Section F is now quoted word for word.
8. **Accepted.** §2.2 and §9.3 now say what Tresbay needs for PTO: a signed witness-test disposition, or a signed waiver disposition on a new request, plus live telemetry.
9. **Accepted.** The #45 description now carries the determination summary, with the original text kept. The document metadata shows today's date, a last-modified-by entry and revision 2.

**Rules table (Section 11).** I added rows for:
- CEL-2025-Q2 "How to use this list" and Notes rows 4 and 6;
- DPS-07 §2 and §4.2;
- ENG-PRC-014 §4.2, split into scheduling and no-deferral rows;
- RA-2025-07-01 §5, the DIR-2025-0627 ground rules, and ERP-9 §2 and §3.

I also rewrote the corollary 2 and §4.1 rows.

**Checks.** I extended the checker to cover the §4.1 marks, the check that the arrays needing a test match the scheduling items, the verbatim quotes, banned phrases and metadata.

**Final results (record as at 07/14/2025)**

| Array | Installed inverter | Current CEL | §4.1 mark | Scheduling item |
|---|---|---|---|---|
| Darnwick | Arvexa PV-750 | not carried | witness test required | #47 |
| Holcott | Selvix SV-720 | not carried (only on the superseded edition) | witness test required | #48 |
| Lockmere | Selvix SV-720 (substituted on site) | not carried (only on the superseded edition) | witness test required | #49 |
| Cravenwood | Solmery Power SM-215K-3P | carried, row 6 | waiver eligible, forwarded to Standards Engineering | none |
| Marden Falls | 4 × Solmery Power SM-245K-3P | carried, row 7 | waiver eligible, forwarded to Standards Engineering | none |

- **In scope:** five arrays. Tresbay is out (withdrew 07/09/2025).
- **SOC release list: empty.** No witness test has been held and no waiver is signed.
- **Next in line once Standards Engineering signs:** Marden Falls, subject to the SOC's live-telemetry confirmation, an executed ISA and, if it has a utility POI recloser, written acceptance of that recloser. Then Cravenwood, which also needs its RTU.
- **Case tracking:** #45 is Closed; #47–#49 are at New and linked to #45.

Files are in Nextcloud /DER_Program/Commissioning/Municipal/:
- Municipal_Witness_Test_Package.docx