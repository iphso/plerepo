I've worked through all twelve findings and rebuilt every deliverable from one final script run. The full checker re-reads `output/submission.zip` and reports 0 errors, and the six files in the zip are identical to the loose ones.

Two things remain open:
- **Band D north column (Z-D-N):** the 30 in column at X4 / A runs at 128.6% of the crane's capacity measured at the column's own position, and no permitted change fixes it. It is open item RFI-01, and its column-setting release is held.
- **Shore post load:** the 4.0 ft grid zones keep only 0.6% margin, which I treated as an exception (explained below).

I also found and fixed a register problem the reviewer did not raise.

## (a) Limits on continuous results

| # | Verdict | What I changed | Result |
|---|---|---|---|
| F1 shore/reshore counts | Right | Posts laid out as a grid on each zone's drawn rectangle: shores = ceil(Lx/s) × ceil(Ly/s), 50 to 108 posts; reshores = ceil(Lx/8) × ceil(Ly/8), 15 to 24 posts. Temporary works cost rose by 1773 units. | Post load: TWP-09 6.1 formula 5961.6 / 6000 lb (0.994); on the grid as actually laid out, 5792.8 lb (0.965). Reshore centres at most 7.86 / 8 ft. |
| F2 crane demarcation | Right | Every zone demarcated at 140 ft. | Farthest work point 118.1 ft (15.7% margin); 140 is inside the 145 ft bound (3.4%). |
| F7 crane capacity at the columns | Right | Each standing position is now checked at every column. Z-D-S moved to the west position: 0.784 at its column, 0.868 at the zone centroid. Every column pick is now 41.7 to 103.4 ft out, inside the 40 to 140 ft chart. | Z-D-N: no permitted change passes. From the centre position the column is 98.4 ft out, where the chart gives 10631 lb against a 13674 lb pick (1.286). The west and east positions are farther out (114.4 and 124.6 ft from the drawing coordinates; the reviewer's 104.9 and 102.9 ft don't match them). The design is kept on the brief's centroid reading (0.848), with RFI-01 raised and the column release held for L2, L3 and L4. |
| F8 shared site limits | Margin part right | The scheduler now works to lower caps: yard 3546 sf, crane 9.9 h, laydown 15 units, and at least one clear day between stair-core shoring periods. | Yard 3546.0 sf (was 3596.55; now 1.5% margin). Crane 9.765 h (2.3%). Scaffold face 103.8 ft (13.5%). Laydown 15/16. Stair cores 1/1, still 1 under the one-day-longer reading. |
| F11 cross-brace capacity | Right | The method note now says 4000 lb per braced bay is the capacity TWP-09 6.2 adopts. | Maximum 0.938 (6.2% margin). |
| F12 scaffold sill bearing | Right | Basis restated as one 2x12 pad, 11.25 × 24 in, under each leg. | 288 to 822 psf against 2000 psf (0.411). |

**Shore post load exception.** On the 4.0 ft grid zones the post load keeps only 0.6% margin. I kept it under your exception for discrete sizes:
- The load is the exact TWP-09 6.1 load on a catalogue spacing, with no rounding.
- The next spacing, 3.5 ft, needs 264 more posts (about 1320 units).
- It passes on both readings.

**Yard headroom.** The reviewer suggested about 100 sf. I ran that option; it costs about 1% of the price-based score, so I used 54 sf (1.5%), which already clears your 1% rule.

## (b) Facts or readings

- **F3 designer:** right. No person or licence appears in the issued set. The handover says "You are the construction engineer and the method package is yours." The designer sentence and the JSON field now give the role only.
- **F4 register values:** right for two rows. They now carry what their documents print: clear heights 14.576 and 14.586 ft (zone work schedule), and the 155.0 ft line distance (crane standing positions). I kept the design-load rows (387.6, 372.6, 397.6 psf) as rows labelled "Evaluated for this project", because clause 6.1 only gives the formula. Their inputs are also registered.
- **F5 missing inputs:** right, all nine groups added, including the 30 in columns with their IFC entities #751 and #295940, and the grid lines.
- **F6 missing clauses:** right, every clause listed is now registered.
- **F9 one crane, three stands:** kept. TWP-09 8.1 says "There is one tower crane" and nothing restricts it to one standing position. The assumption is stated in the note.
- **F10 avoidable cost:** these are choices; temporary bracing, the 0.95 brace cap and the front guardrails are kept.
- **F8 "inclusive day" reading:** kept the documented reading. TWP-09 3.2 defines "`finish_day` the day after its last", and 8.3 charges the yard "to the day it is struck". Striking takes one day, and that day is already charged. The inclusive reading adds the day after the shoring is back in the yard (yard 4676.7 sf, face 124.8 ft).

## Register problem I found

The register validator only judges the first 150 rows. My 198-row register left 48 rows unread, including 1926.1408(a)(1)(i), (b)(3) and (b)(4). I restructured it to 145 rows:
- Rows citing the same clause are merged into one row per clause.
- Procedural CFR paragraphs are grouped, at most three clauses per row.
- Every document's first row is in the top 26.

The validator now flags only known parse faults, which the reviewer confirmed (the whole of 1926.451, TWP 4.5/4.6, and three other paragraphs).

## Final key results

- Completion on day 195 of 250.
- Sum of zone-lift finish days 3954.
- Temporary works 25883 units; total price 41699 units.
- Every site-wide limit clears by at least 1.5%.

## Margin (%) of every hard design limit on every zone-lift (margin = 1 − demand/limit)

Column headings:
- **post / ext:** post load and post extension against the SP-16 rating.
- **rs ctr:** reshore centres against 8 ft.
- **plat / width / open:** platform load, platform width and open space between planks.
- **leg / bear:** scaffold leg and sill bearing.
- **brace:** lateral demand against cross-bracing.
- **crane cen / crane col:** crane capacity at the zone centroid and at each column.
- **work/dem:** farthest work point against the demarcated radius.
- **dem/145:** demarcated radius against the 145 ft bound.

| zone-lift | post | ext | rs ctr | plat | width | open | leg | bear | brace | crane cen | crane col | work/dem | dem/145 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L2-Z-A-N | 20.9 | 13.6 | 14.8 | 8.1 | 36.8 | 21.1 | 63.9 | 82.3 | 21.5 | 45.7 | 48.8 | 25.9 | 3.4 |
| L2-Z-A-S | 20.9 | 13.6 | 1.8 | 8.1 | 36.8 | 21.1 | 63.9 | 82.3 | 24.7 | 43.9 | 22.3 | 29.5 | 3.4 |
| L2-Z-B-N | 20.9 | 13.6 | 6.2 | 8.1 | 36.8 | 21.1 | 63.9 | 82.3 | 20.7 | 41.7 | 17.9 | 21.0 | 3.4 |
| L2-Z-B-S | 20.9 | 13.6 | 1.8 | 8.1 | 36.8 | 21.1 | 63.9 | 82.3 | 23.9 | 64.4 | 48.8 | 40.3 | 3.4 |
| L2-Z-C-N | 20.9 | 13.6 | 12.5 | 8.1 | 36.8 | 21.1 | 63.9 | 82.3 | 16.8 | 42.7 | 10.9 | 23.4 | 3.4 |
| L2-Z-C-S | 20.9 | 13.6 | 1.8 | 8.1 | 36.8 | 21.1 | 63.9 | 82.3 | 20.1 | 62.3 | 63.3 | 40.9 | 3.4 |
| L2-Z-D-N | 0.6 | 13.6 | 12.5 | 30.3 | 36.8 | 21.1 | 72.2 | 85.6 | 20.0 | 15.2 | −28.5 (RFI-01) | 25.9 | 3.4 |
| L2-Z-D-S | 0.6 | 13.6 | 1.8 | 30.3 | 36.8 | 21.1 | 72.2 | 85.6 | 23.2 | 13.2 | 21.6 | 29.4 | 3.4 |
| L2-Z-E-N | 18.8 | 13.6 | 12.5 | 19.2 | 68.4 | 68.4 | 62.3 | 69.5 | 14.6 | 41.9 | 17.1 | 21.4 | 3.4 |
| L2-Z-E-S | 18.8 | 13.6 | 1.8 | 19.2 | 68.4 | 68.4 | 62.3 | 69.5 | 18.0 | 64.0 | 47.7 | 42.4 | 3.4 |
| L2-Z-F-N | 18.8 | 13.6 | 12.5 | 19.2 | 68.4 | 68.4 | 62.3 | 69.5 | 14.6 | 32.2 | 9.6 | 15.7 | 3.4 |
| L2-Z-F-S | 18.8 | 13.6 | 1.8 | 19.2 | 68.4 | 68.4 | 62.3 | 69.5 | 18.0 | 65.5 | 61.9 | 43.3 | 3.4 |
| L2-Z-G-N | 18.8 | 13.6 | 14.8 | 19.2 | 68.4 | 68.4 | 62.3 | 69.5 | 34.9 | 45.7 | 16.5 | 24.1 | 3.4 |
| L2-Z-G-S | 18.8 | 13.6 | 1.8 | 19.2 | 68.4 | 68.4 | 62.3 | 69.5 | 6.2 | 48.6 | 49.6 | 30.5 | 3.4 |
| L3-Z-A-N | 0.6 | 13.5 | 14.8 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 24.6 | 45.7 | 48.8 | 25.9 | 3.4 |
| L3-Z-A-S | 0.6 | 13.5 | 1.8 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 27.6 | 43.9 | 22.2 | 29.5 | 3.4 |
| L3-Z-B-N | 0.6 | 13.5 | 6.2 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 23.8 | 41.7 | 17.9 | 21.0 | 3.4 |
| L3-Z-B-S | 0.6 | 13.5 | 1.8 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 26.9 | 64.4 | 48.8 | 40.3 | 3.4 |
| L3-Z-C-N | 0.6 | 13.5 | 12.5 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 20.0 | 42.6 | 10.9 | 23.4 | 3.4 |
| L3-Z-C-S | 0.6 | 13.5 | 1.8 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 23.2 | 62.3 | 63.2 | 40.9 | 3.4 |
| L3-Z-D-N | 0.6 | 13.5 | 12.5 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 20.0 | 15.1 | −28.6 (RFI-01) | 25.9 | 3.4 |
| L3-Z-D-S | 0.6 | 13.5 | 1.8 | 30.3 | 36.8 | 21.1 | 69.5 | 81.2 | 23.2 | 13.1 | 21.6 | 29.4 | 3.4 |
| L3-Z-E-N | 18.8 | 13.5 | 12.5 | 19.2 | 68.4 | 68.4 | 59.7 | 62.4 | 14.6 | 41.8 | 17.0 | 21.4 | 3.4 |
| L3-Z-E-S | 18.8 | 13.5 | 1.8 | 19.2 | 68.4 | 68.4 | 59.7 | 62.4 | 18.0 | 64.0 | 47.7 | 42.4 | 3.4 |
| L3-Z-F-N | 18.8 | 13.5 | 12.5 | 19.2 | 68.4 | 68.4 | 59.7 | 62.4 | 14.6 | 32.2 | 9.6 | 15.7 | 3.4 |
| L3-Z-F-S | 18.8 | 13.5 | 1.8 | 19.2 | 68.4 | 68.4 | 59.7 | 62.4 | 18.0 | 65.5 | 61.9 | 43.3 | 3.4 |
| L3-Z-G-N | 18.8 | 13.5 | 14.8 | 19.2 | 68.4 | 68.4 | 59.7 | 62.4 | 34.9 | 45.7 | 16.5 | 24.1 | 3.4 |
| L3-Z-G-S | 18.8 | 13.5 | 1.8 | 19.2 | 68.4 | 68.4 | 59.7 | 62.4 | 6.2 | 48.6 | 49.5 | 30.5 | 3.4 |
| L4-Z-A-N | 0.6 | 13.6 | 14.8 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 24.6 | 45.7 | 48.8 | 25.9 | 3.4 |
| L4-Z-A-S | 0.6 | 13.6 | 1.8 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 27.6 | 43.9 | 22.3 | 29.5 | 3.4 |
| L4-Z-B-N | 0.6 | 13.6 | 6.2 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 23.8 | 41.7 | 17.9 | 21.0 | 3.4 |
| L4-Z-B-S | 0.6 | 13.6 | 1.8 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 26.9 | 64.4 | 48.8 | 40.3 | 3.4 |
| L4-Z-C-N | 0.6 | 13.6 | 12.5 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 20.0 | 42.7 | 10.9 | 23.4 | 3.4 |
| L4-Z-C-S | 0.6 | 13.6 | 1.8 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 23.2 | 62.3 | 63.3 | 40.9 | 3.4 |
| L4-Z-D-N | 0.6 | 13.6 | 12.5 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 20.0 | 15.2 | −28.5 (RFI-01) | 25.9 | 3.4 |
| L4-Z-D-S | 0.6 | 13.6 | 1.8 | 30.3 | 36.8 | 21.1 | 67.9 | 78.6 | 23.2 | 13.2 | 21.6 | 29.4 | 3.4 |
| L4-Z-E-N | 18.8 | 13.6 | 12.5 | 19.2 | 68.4 | 68.4 | 58.3 | 58.9 | 14.6 | 41.9 | 17.1 | 21.4 | 3.4 |
| L4-Z-E-S | 18.8 | 13.6 | 1.8 | 19.2 | 68.4 | 68.4 | 58.3 | 58.9 | 18.0 | 64.0 | 47.7 | 42.4 | 3.4 |
| L4-Z-F-N | 18.8 | 13.6 | 12.5 | 19.2 | 68.4 | 68.4 | 58.3 | 58.9 | 14.6 | 32.2 | 9.6 | 15.7 | 3.4 |
| L4-Z-F-S | 18.8 | 13.6 | 1.8 | 19.2 | 68.4 | 68.4 | 58.3 | 58.9 | 18.0 | 65.5 | 61.9 | 43.3 | 3.4 |
| L4-Z-G-N | 18.8 | 13.6 | 14.8 | 19.2 | 68.4 | 68.4 | 58.3 | 58.9 | 34.9 | 45.7 | 16.5 | 24.1 | 3.4 |
| L4-Z-G-S | 18.8 | 13.6 | 1.8 | 19.2 | 68.4 | 68.4 | 58.3 | 58.9 | 6.2 | 48.6 | 49.6 | 30.5 | 3.4 |

The same table is in method note §6. Limits met exactly by rule on every zone-lift: strike at the early-strike age, reshores removed at pour finish + 28 days, one zone-lift per zone at a time, and the tie levels. Fixed-geometry margins on every zone-lift: toprail at 42 in (38 to 45 in allowed) and front edge 12 in from the work (14 in allowed).

The only other file change is in the container: the checker now writes its per-zone-lift results to `/tmp/plework/runs/margins_checker.json`. I couldn't save a memory note on how you want findings handled, because file writing outside the container is disabled in this session.