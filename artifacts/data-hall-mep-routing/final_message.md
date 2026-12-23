I checked all 11 findings against the drawings and all of them hold. Nine needed design or log changes; F8 (my summary was wrong) and F11 (no contract table on file) needed corrections only. I regenerated `output/solution.py`, `output/model.ifc` and `output/reconciliation.json` from one final run and re-ran the full checker on the written model: 228 item × limit checks, 0 failures.

**What changed, by finding**

1. **CHW joints (F1):** confirmed. The old model fell apart into 6 separate CHW networks when joints were tested at 0 mm. The pipe body is now a 32-sided polygon wrapped around the 168.3 OD, flats on the axes, so each branch end sits exactly on the header's face. It is now one network at 0 mm, by both box and mesh contact, with 0 clashes.
2. **Entries (F2):** confirmed by A-301 note 7: "NO PLAN SHOWS AN ELEVATION". The entries are logged as plan points; each service starts at (0, 9900) at its own level. CT-1 stays overhead. Stacking all three services at the shared entry would need 127 + 147 + 168.3 + 2 × 300 = 1042.3 mm, and the under-floor zone is 845.
3. **Insulation (F3):** the 27.0 thickness was derived, not specified, so it is removed. The pipe now carries `BodyIncludesInsulation = TRUE` and a note not to add insulation again. The design passes both readings: as modelled, and with a further 25.4 added (access space 343.45 against 300, 110.45 clear of the slab).
4. **Length (F4):** run ends moved from 18600/18600/19000 to 18010/18210/18410. While checking this I found that ends exactly on a cabinet edge made the "racks wholly alongside" count depend on rounding noise (one service read exactly 0.800 from the IFC), so each end sits 10 mm past the edge. CHW branch ends were also trimmed (to y 2100; CRAH-04 run to x 24600).
   - Rejected: tray at y 4900/14900 (fails the 3D reading, 2592 > 2500); branch ends at y 2300 (0.8 % margin); an 82.6 % coverage option (about 3.6 m shorter, but too thin a margin).
5. **CRAH/PDU connections (F5):** confirmed. The two log rows now say plainly that the pipe stops short of the CRAHs (gaps 1200 / 1200 / 515.85 / 791.27) and the busway does not reach the PDUs (gaps 2864–3793). Unit connections and PDU feeds are not modelled and are logged as open items.
6. **Relocated heads (F6):** F-101 conflicts with itself: note 3 and the "1500 KEEP-OUT" detail versus the heads drawn at the column corners. I kept the drawn positions, because the background must be modelled as drawn. The routes are unaffected either way (858.5 mm in plan from the tray).
7. **Missing log rows (F7):** every item the reviewer listed is added. Scaled values are marked, and derived figures moved from "value" to "applied". The re-read found more:
   - A-101 note 1 says "DO NOT SCALE"; its four scaled values are now flagged as assumptions to confirm.
   - A-101 detail 2 points to a door schedule on A-601 that doesn't exist; the door size comes from A-602.
   - The plan's tile labels start at AA, while the schedules count from A; A governs.
   - The log grew from 43 to 81 rows (51 stated values, 26 rules with no number, 4 scaled).
8. **My earlier summary (F8):** correct. Row C was 16/18 = 88.9 %. I no longer claim every note is logged; I re-read every note block, schedule and detail on the seven sheets.
9. **Busway brackets (F9):** brackets are now 600 long, both ends on access-floor pedestals, 1200 apart (51 in total). I also lowered the pipe 30 mm (centre −680), so the 300 access space holds even when measured to the bracket underside (327.85).
10. **File header (F10):** now `ViewDefinition [ReferenceView_V1.2]`.
11. **Contract table (F11):** none is on file; a log row lists the classes and property sets used.

**Final results (from the written IFC)**
- **Length:** 201.441 m (was 207.051): CT-1 61.830, BW-1 62.302, CHW-1 77.309.
- **Gates:**
  - schema validation: 0 issues;
  - mesh clashes: 0;
  - one network per service at 0 mm, each reaching its entry;
  - background: 0 differences;
  - output is byte-identical between runs; runtime 0.6 s.
- **Row coverage (strictest reading):** A 0.909, B 0.870, C 0.889, D 0.870, E 0.909, F 0.850.
- **Worst margin per hard limit:**

| Limit | Margin |
|---|---|
| CRAH reach (CRAH-01/02) | 2373.8 vs 2500 (5.0 %) |
| Row coverage (row F) | 0.85 vs 0.80 (6.2 %) |
| Clear height | 100 (3.8 %) |
| Standoff below deflectors | 287.6 |
| Under-floor busway top | 25 (vs 20 required) |
| Stacked access space | 68.85 to the busway, 27.85 to the brackets |
| Busway support spacing | 300 (20 %) |
| Tray–busway separation | 2480 |
| Pipe body size | 3.2 over 165.1 (discrete 168.3 size set by M-101) |
| Columns (plan gap) | 858.5 |

- **One flag to know about:** the generic `overhead_check` still reports the 16 in-aisle sprinkler heads at +1890 for clear height. They are drawn there (under the containment roofs) and are not route elements; this is unchanged from before.

The full per-item margin table is in `/tmp/work/margins_final.txt` (working folder, not a deliverable).