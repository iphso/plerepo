I've made the one design change the findings support: two road sections that no requirement needed are gone. The submission is now v5. It passes all 361 of my checks with 0 failures, and the checking engineer's own scripts pass it too, apart from one row discussed below.

**The four findings:**

1. **Unneeded road – accepted, with one change.** I confirmed it against the brief. DH_P2's nearest corner is 15.56 m from the existing road junction, inside the 18 m access limit, so the phase 2 road `RD_P2_DH2` served nothing. I deleted it.
   - I also shortened the plant road, ending it at (274, 227) rather than the engineer's (265, 227). That keeps the generator yard 13.0 m from the road (5 m to spare) rather than 15.81 m (2.2 m to spare), for 2.7 cost units. Only feasibility is scored, so I chose the margin.
   - Cable routing is unchanged, as the engineer recommended.

2. **Berm screening figure – they're right; my last summary overstated it.** The model is unaffected. My "≥ 1.96 m" came from a coarse 230-point sample. The checker now samples about 4,000 points of the generator yard per neighbour and phase, and reports two measures: where the sight line enters a screen (stricter) and its deepest point under it. Correct figures:
   - **Berm alone:** the sight line passes at least 1.91 m below the berm top at entry (1.94 m at the deepest point).
   - **Toward R2, all screens credited:** at least 1.93 m (1.96 m deepest).
   - **Toward R1:** the data halls give at least 5.70 m.
   - No sample point is visible from either neighbour in either phase.

3. **`IFCLABEL` vs `IfcText` – kept as is.** The worked example writes `IFCPROPERTYSINGLEVALUE('LayoutId',$,IFCLABEL('EX_DH1'),$)`, and the engineer also advised no change.

4. **Noise depends on screening – no change.** The brief says screening "may be credited". The plephys tool places each noise source at "the footprint centroid at height max(h, min_source_height) (site-brief convention)". On that basis R2 is at 37.07 dB(A), 5.28 dB under the limit. The substation blocks the cooling plant's line to R2 with 5.7 m to spare. The 42.00 dB figure is a what-if with that screening removed, not a reading the documents support. The checker now prints these what-if rows.

**The one remaining failing row:** the engineer's own scripts flag the retention basin under clause A.5 (floor-to-floor 3.2–5.5 m), because it has one storey and zero height. The clause reads "For multi-storey uses …", and the worked example models its basin the same way, so I kept it. The engineer had already listed this as needing no change.

**Margins:** the checker now prints the margin of all 171 hard numeric limits in both phases. The only ones under 5% are:
- **Footprint minimums:** DH_P2 4,550 vs 4,500 m² (+1.1%), DH_P1 4,560 m² (+1.3%), GEN 520 vs 500 m² (+4.0%). These are exact rectangle areas, so no other method could compute them smaller.
- **Berm floor-to-floor:** 5.4 vs 5.5 m. This only applies under the broad reading of A.5 described above.

Everything else has at least 9.4% to spare.

**Register:** this task has no separate register file; the model is the only deliverable. I added the engineer's extra checks to the checker instead: a line-based "no other curb cut" test (3.3), the far-corner reading of the cable-length rule (6.2), the two-measure screening test, the noise what-ifs, data-hall counts per phase, and phase tags matching the program.

**Final results (v5):**

| Check | Phase 1 | Phase 2 / total | Limit |
|---|---|---|---|
| Cost (cable + 0.3 × road) | 262.05 (was 269.85) | 420.55 (was 440.35) | 314 / 473 |
| Noise at R1 / R2, dB(A) | 36.04 / 36.83 | 36.36 / 37.07 | ≤ 42.35 |
| Distance to access road | DH_P1, SUB and CTP 5.5 m; GEN 13.0 m | DH_P2 15.56 m | ≤ 18 m |
| Generator yard to occupied buildings | ≥ 31 m | ≥ 31 m | ≥ 28 m |
| Building coverage | 7.79 % | 12.86 % | ≤ 15.1 % |
| Stormwater retention | 2,400 m² (1,091 m² needed) | 2,400 m² (1,628 m² needed) | ≥ 11.8 % of roofs + roads |

Cable totals 323.35 m and road 324 m.

Files are in `/app/files/frontier__DCBim__p6_002`:
- `submission/model.ifc` (md5 `29b37eab…`)

Supporting files are in `/tmp/plework`:
- `design.py`, the script that generates the model
- `check.py`, the checker
- `check_final.txt`, its output on the submission, with the margin table
- `model_v4.ifc`, the previous version kept as a fallback