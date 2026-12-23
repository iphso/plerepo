I've reissued the note at `/filesystem/CFDME-2025-041_resolution_note_revA.docx`. It is now 2 pages (about 2,060 words, down from 3 pages and 2,888), and the reopen check, the page render and a from-scratch rerun of the calculations all pass. I checked each of the nine findings against the source records and accepted all of them; finding 5 only in part.

**What changed:**
1. **Case ambient:** the reviewer was right and I was wrong. `Case/system_archive/OAS_case_setup_from_DWA.txt` §3 gives 26500 Pa, 223 K and 0.4 kg/m³, copied unchanged from the Dry Wash Aerospace high-altitude case, on a steady RANS setup. The note now reports all three ambient states on file and says none is shown to be the one the study LES ran at.
   - On that record's ambient, D* is 6.49 m and D*/dx is 51.9 (13.0 on the background cell).
   - Step (b) now asks for the LES's own pressure and temperature, and step (a) states D* at whatever ambient that confirms.
2. **Headline index:** your question asks what the site's conditions "would" do, so the headline is now the report's own D*: 30.1 (29.9 with its arithmetic corrected). The site figure of 31.0 moved to the ambient section, and the "governing" label is gone.
3. **Turbulence model:** Modeling Standard rev 4 §5 allows only dynamic Smagorinsky or WALE. The 84 % counts only if the record shows one of those, plus a converged time-average.
4. **Pope criterion:** I changed the call itself. As filed, the Pope check is inconclusive, so neither criterion is demonstrated on file.
5. **End use:** both readings are now set out with their records. The disclaimers in SOW §7 and §10, rev B §4.2 and Ironwood §5.2 don't contradict my life-safety reading, so I kept it. Marguerite's decision is now two steps: classify the end use, then rule on accepting one criterion. I corrected the escalation clause: it applies only where a physical constraint prevents meeting a criterion, and no record states one.
6. **Probe location:** the "No" is now qualified as resting on the record's own description, with the probe coordinates to be confirmed in step (b). The plume tilts in this wind regime (Froude number 0.92–2.21).
7. **Budget trace:** the note cites budget row 7 ($2100, "us-west-2 fine-grid runs") and points the retrieval there.
8. **Format:** the note has proper Title and Heading styles and To/From/Date/Subject lines.
9. **Wording:**
   - Rev B §6 does state the background cell size.
   - The averaging window is 27.7 periods of 1.155 s.
   - Ten cycles is "typical", not a minimum.

**Final results:**

| Question | Answer |
|---|---|
| Index | 30.1 on 3.76 m ÷ 0.125 m (29.9 corrected); the 5–10 band is not met. |
| Acceptance basis | No criterion is demonstrated as filed; Marguerite's decision is needed (end use, then single criterion). |
| 84 % in the indexed region? | No, on the record's own description. |
| Ambient | 20 °C sea-level air. At the site (92634 Pa) D* is 3.88 m and the index 31.0. The band is missed on every ambient on file (29.9 to 51.9). |
| Can item 4 close? | No. It needs all three steps (a), (b), (c); if she requires both criteria, the plume zone must be re-meshed to 0.39–0.78 m and re-run. |

**Assumptions and limits:**
- The site pressure is the standard atmosphere at the wind-load memo's "about 750 m", because the met record has no pressure.
- The probe's position inside the refinement zone is inferred, since the zone's dimensions aren't on file.
- There is still no named author: the mailbox is empty and your name isn't on file, so please add your name before it goes to her.
- You didn't ask for a requirements register, so I added the newly cited clauses to my internal citation check only.