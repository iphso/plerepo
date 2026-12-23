I checked all 16 findings against the record and agreed with each, so I rewrote the memo and updated work package #47 to match. The answer is unchanged and now stated without qualification: Permission to Operate cannot issue on 08/04/2025, so Lena should hold it.

None of the findings was a design limit I could resize; they were all about readings, remedies and owners in a written determination. Before changing anything I re-read each cited clause.

**What I changed**
- **Pre-PTO energization route (1):** removed everywhere. No route to energize the site before Permission to Operate is available. The ISA allows it only for the witness test (Art. 6.1), and the tariff (§12.6), the SOC hold log (note 2), the backlog directive DIR-2025-0627 and OG-17 §5 all rule it out.
  - The per-inverter points become Corwyn's job under ISA Art. 7.2, to a design SCADA/EMS specifies.
  - If that can't be done, the Office refers the question in writing to Standards Engineering. The ERP-9 referral procedure doesn't cover it on its face: ERP-9 §2 is limited to screening and studies.
  - For 08/04/2025 that item now reads "No path on the record".
- **Change order (2):** the new RTU supply is a re-specification of the site provisions under ISA Art. 5.2. TX-1, PP-1 and the RTU feed are not in Exhibit B, so no change order is needed. Any change to the inverters or the telemetry endpoints for the per-inverter points does need one, signed by both Parties.
- **Promises and estimates (3, 7):** removed the promise that Permission to Operate follows once the items close, and the "could be finished in time" estimate. Completion by 08/01/2025 cannot be shown on the record.
- **DER-side protection review (4):** now assessed in its own line in section 5. It was recorded on 06/18/2025, before commissioning, so it passes on the face of the checklist; the review document itself is not on file. It is no longer listed as under separate review.
- **UPS ride-through (5):** TCS-02 §3.4 compliance is not demonstrated on the record. The 5.5 h figure has no UPS model or load behind it. The Corvane data sheet and the Prairie Corridor drawing belong to other equipment and another site, so I did not evaluate Corwyn against them. The check is now part of items 2 and 4.
- **Remaining findings (6, 8–16):**
  - the City's inspection record now corroborates the RTU feed;
  - the Company's construction package is stated as not on file;
  - the SOC is directed to enter Corwyn on the hold log;
  - Corwyn must renew its request in writing;
  - the 5-minute interval on Corwyn's monitoring schedule is flagged to SCADA/EMS;
  - "five per-inverter points" now reads "the per-inverter points of INV-C1 to INV-C5";
  - the Exhibit B differences are reported;
  - the Q3 equipment list is to be checked when published;
  - the procedure cross-reference goes to Evan Solberg as a written referral;
  - the firmware wording is fixed;
  - the document metadata now carries 07/14/2025;
  - the signature block stays together on one page.

**Final results**
- **Answer:** refuse Corwyn's 07/10/2025 request under TCS-02 §5 and enter the site on the SOC hold log.
- **Two obstacles:**
  - The RTU's only supply depends on the POI recloser, which has been open since 15:35 on 07/08/2025; the RTU lost power by about 21:05 that evening.
  - The per-inverter points come from inverters that are de-energized whenever the recloser is open.
- **Ten actions, with owners:**
  - Corwyn's items are 1, 2 (UPS data), 3, 5 and 8 (the renewed request).
  - SCADA/EMS handles 2, 4 and 5.
  - S. Rennick handles 6 and 10.
  - Lena handles 7.
  - The SOC Shift Supervisor on shift handles 9.
- **Limits in the record that pass:** anti-islanding cleared in at most 0.46 s against 2.0 s. Enter-service took 301 s at the shortest against a 300 s minimum. That is a 1 s margin, but it is a measured result signed "pass", not something I can change.

**Checks:** I re-opened the memo with a fresh script; it is 10 pages and all cross-references resolve. Its dates and IDs match the record. Work package #47 matches the memo and is the only Corwyn work package in the project. There is no requirements-register deliverable in this task, so the newly cited clauses went into the memo's basis and its list of records reviewed.

The memo is saved as /filesystem/Corwyn_PTO_Memo.docx, and the updated work package is #47 in DER Program Backlog Review.