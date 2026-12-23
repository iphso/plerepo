I've worked through all 14 findings and the nit, and I accepted every one. Each was a fact or reading (type b) that checked out against the documents. The note has been regenerated from one script run, and the full checker, now extended to cover each finding, passes. LibreOffice renders it as 22 pages. The headline values are unchanged.

## Changes, with the document wording that decided each

- **F1 – geometry.**
  - **Hash and timestamp:** the hash in the meshing log (`a4f2c8b9…3f5a`) matches neither file on record (revC `2a3fca86…72c2`, revD `1e437be9…c13e`). The export timestamp matches neither file either.
  - **Extents:** the revC file reads "Outer dims per WUI test panel: 1830 x 305 x 2745 mm", but the meshed assembly is 6.104 × 3.654 × 3.048 m.
  - **Fire source:** it is a 3.00 × 0.15 m strip, with an equivalent-area diameter of 0.76 m. The memo calls for "an equivalent 3.0 m characteristic-diameter source patch".
  - **Seeds:** the cellZone seeds are in the wrong bands.
  - **Change:** D03 no longer carries forward. A new launch condition, L8, requires a re-mesh from revC, and decisions 3 and 4 now authorize 3.1-B only on that rebuilt mesh.
- **F2 – resolution.** QA §2 defines dx as "the representative fire-region cell edge length". The study states its fire zone "carries two additional snappy refinement levels above background".
  - **D\*/dx:** 14.97, 21.38 and 29.94 on the three study grids, and 29.94 at the D03 source. All are above the 5 to 10 band.
  - **Pope fraction:** inconclusive, because the fine-grid averaging window required by QA §5.2 and §6 is not on file.
  - **Acceptance route:** Pope ≥ 0.80 on the production run, checked in run (R2). D\*/dx no longer holds launch.
- **F3 – ties.** The snappy level table puts "wall assembly, cavity" at L6 and "steel ties + tie-concrete interface" at L7, a factor of 2.0 against the required 4. Item 4.15 is now non-conforming, with level 8 (15.625 mm) required.
- **F4, F5 – inlet and library provenance.** Both are now inconclusive.
  - **F4, inlet type:** MS §3.2 forbids "Uniform-velocity inlets, plug flow". 0/U is not on file, and probes 3 and 4 read about 8 m/s along +x at both heights.
  - **F5, fireFoam build and JANAF data (4.2 and 4.6):** MS §3.1 and §3.5 require them to come from the firm reference library. There is no record that they did; recording the library pull is now part of L1.
- **F6 – end-time window.** The window is now 23.10 s (31.10 s minus the 8.00 s start-up) in R1 and the code comment.
- **F7 – CO-002.** CO-002 is a separate "Mesh-refinement pass at … 240°/8 m/s and 270°/8 m/s". The same-mesh condition is now YES for the six cases, and the matrix figure states that it excludes the CO-002 passes.
- **F8 – wall clock basis.** R. Ellsworth's 17:22 message ("if that counts the number roughly doubles") places the queue wait outside the 5 h 45 min. The open gap is now cloud-burst provisioning latency only.
- **F9 – Copperline lineage.** The Copperline template sets `endTime 2000; // iterations, not seconds`. The live controlDict shares `startFrom`, `endTime` and `writeFormat` with it, and the run used its `kEpsilon` closure. The lineage item now cites MS §3.6 and §7, and section 6.2 gains a Copperline column.
- **F10 – radiation.** The should-be entry now has values. Appendix A's "4 angular directions (S4-equivalent quadrature)" conflicts with S4 having 24 directions, so this is escalated to M. Falk as decision 7(b).
- **F11 – inlet table.** Relative humidity 10 % to 25 % (SOW §3.1) is added. Ambient pressure is added as inconclusive: no site pressure or elevation is on file.
- **F12 – header.** The label is now "Reviewer (concurrence pending)". Mulshi's copy is limited to decisions 1 to 4 and Sections 2 to 8 and 11.
- **F13 – time format.** startTime now reads 0.00 s, and the delivered endTime reads 2000.00 s as written, identified as the Copperline iteration count.
- **F14.**
  - **Monitors:** now non-conforming against the SOW §3.1 outputs.
  - **Turbulence model:** WALE only.
  - **Study status:** D04 "IN REVIEW", with checklist item 4 quoted.
  - **Section 8.1:** items now read "re-adopted in the rebuild".
  - **Ties:** one solid region per tie.
- **Nit.** Fr = 8/√(9.81 × 3.0) = 1.47. The memo's 1.48 comes from its rounded 5.42 m/s.

The setup count is now 13 of 15 items non-conforming, 6 with inconclusive inputs, and none conforming outright.

## Hard-limit margins

| Limit | Value | Margin |
|---|---|---|
| writeInterval 0.0461 s, at least 25 samples per period (exact correlation) | 25.05 | +0.19 % |
| endTime 31.10 s, at least 20 periods after 8.00 s | 20.005 | +0.03 % |
| SOW, at least 20 cycles in total | 26.93 | +34.67 % |
| maxCo 0.9 and maxDeltaT 0.01 s | fixed by the standard | met exactly |
| Rebuilt-mesh tie refinement factor | 4.0 | met exactly (discrete level, exact ratio) |
| Delivered tie factor | 2.0 | −50 % (fails) |
| Delivered samples per period | 1.15 | −95.38 % (fails) |

**Decision for you: writeInterval.** If the rounded displays 1.15 s or 0.87 Hz are taken as the period, 0.0461 s gives only 24.95 or 24.93 samples and fails. I kept 0.0461 s because you asked for the largest interval the standard allows, and the correlation's own period meets 25 at exactly that value; the reviewer also accepted it. If you want a value that passes under every reading, 0.0459 s does. endTime 31.10 s passes under all three readings.

## Final key results

- **Plateau:** predicted 0.87 Hz / 1.15 s, run 1.15 s / 0.87 Hz, a difference of 0.41 %. No steady solution exists, and attempt 3 is rejected.
- **Authorized run:**
  - **Time control:** the reference dictionary block with endTime 31.10 s, writeInterval 0.0461 s and maxDeltaT 0.01 s. It differs from Mulshi's block in 9 entries.
  - **Mesh and launch:** it runs only on the mesh rebuilt from revC, and launch is held until L1 to L8 are closed.
- **Cost:**
  - **Projection:** 4 h 28 min per case and 26 h 49 min for the six-case matrix, excluding CO-002. The projection basis cannot be met, so both figures are indicative only.
  - **Attempt 3:** it consumed 6 h 41 min, 2 h 13 min more than one authorized case (ratio 1.49). Nothing of it is usable downstream.

The note is saved at `/filesystem/CFDME-2025-041_transient_solve_disposition_revA.docx`; nothing else in `/filesystem` was touched. Scripts are in `/tmp/plework`.