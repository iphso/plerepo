I've worked through all 13 findings and regenerated `output/submission.zip` (all five files) from one final run of `build.py design_sa2.json`. The full checker reports ALL CHECKS OK. The constraint register has 150 rows with 0 wrong (estimated precision 1.00). The reported numbers match a full re-run of the model to within 2e-10.

## Findings fixed
- **1 – Governing scenario table:** now follows the line-load definition used in the sample row of Spec 01 33 00 §1.6 ("| S | W05 |"). Result: S W05, E W03, N1 W01, W W07, N2 W01, E2 W07. The scenarios with the largest reactions are kept only as an information line.
- **2 – Convergence table:** criteria 9.7 asks for "the largest unit shear in the building … at each level", so it now shows the largest value over all twelve scenarios: 537.3 / 761.6 / 1006.5 plf, all from W08. Key reaction (line W, W01) is 48.05 / 48.21 / 48.29 k, a 0.164 % change against the 5 % limit.
- **4 – Missing input rows:** six rows added to the register:
  - the ROOF-A2 roof outline;
  - the SJ-201 framing areas and spacings;
  - the Pset_PrecastPanel stations;
  - the criteria 4.5 wall-line coordinates;
  - the S-201 grid;
  - the ALTA §3 fence.
- **5 – E2 load direction:** now written as a plain determination (+X, from the A-301 generator yard west elevation and WT 6.1). Every hard check is also run with the load reversed (−X).
- **9 – Calc §8:** shows the +X (reported) and reversed E2 results side by side.
- **11 – DXF text:** all 158 text items are now on layer S-ANNO-TEXT (Spec 1.7).
- **12 – UFC Table 2-2:** a paragraph now states Risk Category III and V = 115 mph, per the authority's letter NDDC-AHJ-014 §2 and criteria §2.

## Findings kept (the documents don't show my reading wrong)
- **3 – "Evaluated for this project" rows:** each cites a real clause, and the register validator reports 0 wrong.
- **6 – Embed count:** KRS-CN 2.3 says embeds are "spaced along the panel at not more than 8 ft 0 in on centre, with a minimum of two per panel."
  - My count assumes an embed at each panel end, which also satisfies the reviewer's lower count.
  - Switching to their count would save $10,730 but would fail under my reading.
- **7 – Station ties:** criteria 9.6 uses the element "whose centre is nearest the station" and gives no rule for an exact tie. I keep the stated rule (lower-coordinate element). It only changes some reported station values, for example 542.7 vs 477.5 plf at W08 E2. The deck check covers every element, so no limit depends on it.
- **8 – W09–W12 line loads:** criteria 6.6 says "all line loads factored by 0.75 together with a torsional moment", so the factored values stay.
- **10 – Embeds on the Piers sheet:** task.md defines the column as "the number of deck-to-panel embeds on that panel", so both legs of a two-leg panel show the panel's count. The column therefore sums to 237 over 73 pier rows, while the Cost sheet's 199 is the sum over the 63 panels. A note in the design basis and the calcs explains this.
- **13 – Register housekeeping:** no change beyond the additions above.

## Final results
- **Cost:** $220,398.27 against the $310k cap (deck $145,108; chords $18,875.27; 199 embeds $36,815; 8 tie-downs $19,600).
- **Deck types:** 4, the maximum allowed.
- **Margins:** I checked 379 items under both readings in dispute (E2 load direction, and both stiffness values for zone Z22). Nothing fails and nothing is within 1 % of a limit. The tightest margin per limit:

| Hard limit | Governing item | Demand / limit | Margin |
|---|---|---|---|
| Panel stability | N110 | 150.8 / 155.5 k-ft | 3.0 % |
| Deflection | W01 Y | 0.529 / 0.55 in | 3.8 % |
| Base connection shear | E201 | 13.46 / 14.0 k | 3.9 % |
| Embed strength | E202 | — | 7.6 % |
| Deck shear | Z33 | 761.7 / 842.6 plf | 9.6 % |
| Chord compression | K-E2 | — | 53.7 % |
| Drift | all piers | 0.040 / 0.84 in | 95 % |
| Cost | package | — | 28.9 % |

N110 has the smallest margin, so I re-derived it by hand using the criteria 5.8 formula: gross panel weight 43.2 k and resisting moment 155.52 k-ft, which matches the checker exactly. The two count rules (4 deck types, embed spacing) are met exactly, as integers.