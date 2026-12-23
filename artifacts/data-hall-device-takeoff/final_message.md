I worked through all seven audit findings and regenerated every deliverable from the final scripts. `submission.zip` now has R5 = 28, R6 = 3 and a basket of USD 17869.73 (was 17986.78). Both checkers pass on the written files.

## What changed, by finding

| # | Call | Basis and change |
|---|---|---|
| 1 R5 | **Accepted.** R5 32 → 28 | E-231 general sheet note 1 says "COUNT THE DEVICES IN THESE AREAS FROM THIS SHEET". E-201 note 5 says the cross-referenced strip is drawn without devices, but four R5 are drawn there and none is on E-231. They also sit inside the ADD-02 cloud. All 28 R5 now come from keyed note <2> and are DRY-STUD. Basis section 6a gives the full chain. |
| 2 R6 | **Accepted.** R6 4 → 3 | ADD-02 says "DELETE the duplex receptacles shown at that location". The legend describes R1, R5 and R6 all as "RECEPTACLE, DUPLEX". All 9 duplex receptacles in the cloud are deleted (R1 ×4, R5 ×4, R6 ×1). The two added R2 stay where they were. |
| 3 Register | **Accepted.** Rebuilt as 113 rows | 23 rows at the manual's own E-xx clauses, plus rows at every governing clause of the source documents. The validator reports 0 wrong rows (precision 1.00). Every normative clause of the project's text documents is cited except PART headings. I kept image-only drawings and Section 28 31 76 out of the document column: the validator marks those rows wrong. The geometry and census inputs from those sheets are recorded in the E-06 and E-11 rows and in the basis. |
| 4 DAMP listing | **Accepted (wording).** Assemblies unchanged | The false sentence "No item was used outside its listing" is replaced. The basis now says the DRY-listed boxes, rings, covers and pull boxes in DAMP pairs are a listing deviation: no catalogue box is listed DAMP or WET, and a substitution request is needed. |
| 5 RATED-2HR ring | **Accepted (design change)** | The clause says "the box of the DRY-STUD assembly, PLUS a listed intumescent firestop pad on the box". The IG row says "the DRY-STUD assembly", and A-102 never calls P3 a stud partition. My old quote was wrong, so I removed 15 rings. |
| 6 R2 | **Accepted (wording).** Assembly kept | The deviation is now stated: the catalogue has no quadraplex device and no two-device ring (its ring is "ONE DEVICE"). The R2 stays one box + one ring + two DEV-DUP-20 and needs a substitution request. No quantity changes. |
| 7 F5 | **Accepted (wording).** F5 stays 30 | New text explains why E-211 note 3 ("SHOWN ON THIS SHEET ONLY") does not exclude the five gallery F5 on E-232/E-233. |

## Key results

- **Required changes:** BOX-4SQ-15 176, DEV-GFCI-20 39, DEV-DUP-20 67, RING-1G-58 78.
- **Purchases:** ring purchase drops 125 → 100. Purchased value is USD 21138.80 (information only, not the basket).
- **Price bands:** all unchanged.

## Hard-limit margins

| Check | Result |
|---|---|
| E-18 / E-19 purchases | every item at least 1.05 × required, in whole cartons |
| Tightest purchase | CVR-4SQ-BLANK, 40 bought for 39.90 needed. That is the exact round-up to the next carton the Owner's requirements set, so I did not pad it. |
| E-20 bands | every price is the band of the item's own required quantity |
| E-14 P3 back-to-back | closest opposite-face pair 1.231 m (+0.931 m over 300 mm); door appliances 0.627 m (+0.327 m) |
| E-14 pads | 29 pads for 29 rated boxes |
| E-13 GFCI devices | 39 for 39 |
| E-11 nearest wall | smallest margin 0.16 m |

One reading does sit on a hair: the E-201 P1 pull box is only about 4 mm inside the apron-1 DAMP hatch. Outside the hatch it would be exactly equidistant from two walls of different construction, so only the DAMP rule can decide it. The basis states this, and the reviewer's own measurement agrees.

All edits are in `/tmp/work`: `build.py`, `docs.py`, the new `register_rows.py` and the new full checker `verify2.py`.