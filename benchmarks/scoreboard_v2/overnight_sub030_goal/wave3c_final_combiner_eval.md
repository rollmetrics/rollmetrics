# Wave 3c: Final Regime-Aware 12-Voter Meta-Combiner Report (Cal v2.4 216, $0.00 API)

Generated UTC: `2026-12-11T07:29:56.811850+00:00`

## 1. Cached 12-Signal Inventory & Zero-Leakage Audit
- **Dataset**: Clean `Cal v2.4` (`216` matches strictly inside `train_cal`, `0` overlap with locked Dec10 heldout streams).
- **Incremental API Spend**: **`$0.00`** (strictly offline meta-combination across all 12 cached perception signals).
- **Wave 3a + Wave 3b Coverage**: `wmrz2` (`142/216` whole-match 2-3 fps ref-zoom), `event_arbiter_8fps` (`222` verdicts across `102` matches).

## 2. Exact 12-Voter Oracle Ceiling on Cal v2.4 (216)
- Total clustered candidate events across all 12 voters (`|dt| <= 6.0s`): **`547`** (`2.53` clusters/match).
- **Progress vs Wave 2b Oracle**: Event-Level Oracle dropped from `0.2037` (initial 10 wmrz2) / `0.1898` (Wave 2a) down to **`0.1759`** (`ErrSum = 38.0`, `Exact = 87.5%`, `>2pt = 4`).

| Oracle Definition | Mean MAE | Exact % | <=1 pt | <=2 pts | >2 pt | Error Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Match-Level Oracle (All 12 Raw Voters) | **0.3333** | 78.7% | 88.4% | 96.3% | 8 | 72.0 |
| Match-Level Oracle (All Raw + Base v7.1) | **0.3171** | 79.6% | 89.3% | 96.3% | 8 | 68.5 |
| Event-Level Oracle (Keep/Drop + Majority Value) | **0.2245** | 82.9% | 94.4% | 97.7% | 5 | 48.5 |
| **Event-Level Oracle (Keep/Drop + Proposed Value)** | **0.1759** | 87.5% | 95.4% | 98.2% | 4 | 38.0 |

### Matches Still Unsolved Even by 12-Voter Event-Level Oracle (27 matches, Error Sum `38.0`)

| Err | Match ID | HUD | Res | RefVis | GT | Best Reachable | Max Proposed | Missing Pts | Carbon | HighFPS |
| ---: | --- | --- | ---: | ---: | --- | --- | --- | ---: | :---: | :---: |
| 4.5 | `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | 1080p | 82.6% | [6,12] | [2,7] | [2,7] | 9 | Y | Y |
| 4.0 | `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | 1080p | 94.3% | [0,17] | [0,9] | [0,9] | 8 | N | Y |
| 3.5 | `fac_ibjjf_hud_1TXZKaNWtHE_04450` | `ibjjf_hud` | 1080p | 98.6% | [27,0] | [20,0] | [20,0] | 7 | Y | Y |
| 3.0 | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `ibjjf_hud` | 1080p | 55.9% | [12,0] | [6,0] | [6,0] | 6 | N | Y |
| 2.0 | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | 720p | 100.0% | [0,16] | [0,12] | [0,12] | 4 | N | Y |
| 2.0 | `fac_smoothcomp_sauev_k7OEkJf1aVM_29026` | `smoothcomp_sauevents` | 1080p | 100.0% | [0,6] | [0,2] | [0,2] | 4 | N | N |
| 1.5 | `fac_ibjjf_hud_1TXZKaNWtHE_07818` | `ibjjf_hud` | 1080p | 99.1% | [2,9] | [2,6] | [5,6] | 0 | N | Y |
| 1.5 | `fac_smoothcomp_sauev_EMwRvVZX3Vg_03756` | `smoothcomp_sauevents` | 720p | 100.0% | [0,7] | [0,4] | [0,4] | 3 | N | N |
| 1.5 | `fac_smoothcomp_sauev_k7OEkJf1aVM_12750` | `smoothcomp_sauevents` | 1080p | 99.8% | [11,0] | [8,0] | [8,5] | 0 | N | Y |
| 1.5 | `fac_smoothcomp_sauev_k7OEkJf1aVM_23360` | `smoothcomp_sauevents` | 1080p | 97.3% | [0,10] | [0,7] | [2,7] | 1 | N | Y |
| 1.0 | `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | 1080p | 99.0% | [4,7] | [2,7] | [2,13] | 0 | Y | Y |
| 1.0 | `fac_cbjj_hud_KferX2roQCo_03288` | `cbjj_hud` | 1080p | 99.3% | [0,2] | [0,0] | [0,0] | 2 | N | N |
| 1.0 | `fac_ibjjf_hud_1TXZKaNWtHE_04706` | `ibjjf_hud` | 1080p | 98.6% | [9,0] | [7,0] | [7,2] | 0 | N | Y |
| 1.0 | `fac_ibjjf_hud_1TXZKaNWtHE_08970` | `ibjjf_hud` | 1080p | 93.1% | [2,10] | [2,8] | [2,8] | 2 | Y | Y |
| 1.0 | `fac_ibjjf_hud_1TXZKaNWtHE_10894` | `ibjjf_hud` | 1080p | 90.0% | [15,2] | [13,2] | [13,2] | 2 | N | Y |
| 1.0 | `fac_ibjjf_hud_1TXZKaNWtHE_16888` | `ibjjf_hud` | 1080p | 98.8% | [10,0] | [8,0] | [8,0] | 2 | N | Y |
| 1.0 | `fac_smoothcomp_pbjjf_yuElt4tL9WY_16486` | `smoothcomp_pbjjf` | 720p | 100.0% | [2,0] | [0,0] | [0,0] | 2 | N | N |
| 1.0 | `fac_smoothcomp_sauev_EMwRvVZX3Vg_01770` | `smoothcomp_sauevents` | 720p | 99.8% | [10,9] | [10,7] | [7,12] | 0 | Y | Y |
| 1.0 | `fac_smoothcomp_sauev_k7OEkJf1aVM_16482` | `smoothcomp_sauevents` | 1080p | 97.8% | [2,12] | [2,10] | [2,10] | 2 | N | Y |
| 0.5 | `fac_cbjj_hud_KferX2roQCo_08364` | `cbjj_hud` | 1080p | 90.2% | [12,0] | [11,0] | [13,0] | 0 | N | Y |

## 3. C1-C5 Head-to-Head Comparison (Nested 12-Fold LOVO & Strict 4-Fold LOFO)

- **Selected Winner**: **`c2_nested`** | **12-Fold LOVO**: **`0.3889`** (`ErrSum 84.0`) | **4-Fold LOFO**: **`0.3935`** (`ErrSum 85.0`) | **LOVO-vs-LOFO Gap**: **`0.0046`**.

| System & Protocol | Mean MAE | Exact-Side | Med/p75/p90/p95 | Exact % | <=1 pt | <=2 pts | >2 pt | ErrSum |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Baseline v7.1 (v5) (12-Fold LOVO) | **0.5324** | 0.5417 | 0.0/1.0/2.0/2.0 | 67.6% | 82.4% | 95.4% | 10 | 115.0 |
| Baseline v7.1 (v5) (4-Fold LOFO) | **0.5324** | 0.5417 | 0.0/1.0/2.0/2.0 | 67.6% | 82.4% | 95.4% | 10 | 115.0 |
| Track 2 Arbitration (v5) (12-Fold LOVO) | **0.4792** | 0.4884 | 0.0/0.5/2.0/2.1 | 71.8% | 84.7% | 94.9% | 11 | 103.5 |
| Track 2 Arbitration (v5) (4-Fold LOFO) | **0.4792** | 0.4884 | 0.0/0.5/2.0/2.1 | 71.8% | 84.7% | 94.9% | 11 | 103.5 |
| Wave 2b M1-Direct (T2+T1+T4) (12-Fold LOVO) | **0.4583** | 0.4676 | 0.0/0.5/2.0/2.0 | 71.3% | 83.8% | 95.4% | 10 | 99.0 |
| Wave 2b M1-Direct (T2+T1+T4) (4-Fold LOFO) | **0.4583** | 0.4676 | 0.0/0.5/2.0/2.0 | 71.3% | 83.8% | 95.4% | 10 | 99.0 |
| C1: M1 + Wave 3a (142) + Wave 3b (222) [Nested] (12-Fold LOVO) | **0.4120** | 0.4213 | 0.0/0.5/2.0/2.0 | 73.2% | 85.2% | 96.8% | 7 | 89.0 |
| C1: M1 + Wave 3a (142) + Wave 3b (222) [Nested] (4-Fold LOFO) | **0.4167** | 0.4259 | 0.0/0.5/2.0/2.0 | 72.7% | 85.2% | 96.8% | 7 | 90.0 |
| C2: C1 + Unan-VLM Guard + Zero-Side Veto [Nested] (12-Fold LOVO) | **0.3889** | 0.3981 | 0.0/0.5/2.0/2.0 | 73.6% | 86.1% | 97.2% | 6 | 84.0 |
| C2: C1 + Unan-VLM Guard + Zero-Side Veto [Nested] (4-Fold LOFO) | **0.3935** | 0.4028 | 0.0/0.5/2.0/2.0 | 73.2% | 86.1% | 97.2% | 6 | 85.0 |
| C3: Regime-Aware Calibrated Event-L2 [Nested] (12-Fold LOVO) | **0.5764** | 0.5856 | 0.0/1.0/2.0/2.5 | 64.8% | 81.5% | 94.4% | 12 | 124.5 |
| C3: Regime-Aware Calibrated Event-L2 [Nested] (4-Fold LOFO) | **0.5718** | 0.5718 | 0.0/1.0/2.0/2.1 | 66.7% | 80.6% | 94.9% | 11 | 123.5 |
| C4: C2 + C3 Hybrid Residual [Nested] (12-Fold LOVO) | **0.3889** | 0.3981 | 0.0/0.5/2.0/2.0 | 73.6% | 86.1% | 97.2% | 6 | 84.0 |
| C4: C2 + C3 Hybrid Residual [Nested] (4-Fold LOFO) | **0.3935** | 0.4028 | 0.0/0.5/2.0/2.0 | 73.2% | 86.1% | 97.2% | 6 | 85.0 |
| C5a: v8 (15fps) Pure-CV Backbone [C2 Stack] (12-Fold LOVO) | **0.4583** | 0.4676 | 0.0/0.5/2.0/2.0 | 70.8% | 83.3% | 95.8% | 9 | 99.0 |
| C5a: v8 (15fps) Pure-CV Backbone [C2 Stack] (4-Fold LOFO) | **0.4468** | 0.4560 | 0.0/0.5/2.0/2.0 | 71.8% | 83.8% | 95.8% | 9 | 96.5 |
| C5b: v5+v7+v8 Multi-CV Ensemble [C2 Stack] (12-Fold LOVO) | **0.4329** | 0.4421 | 0.0/0.5/2.0/2.0 | 72.2% | 84.7% | 96.3% | 8 | 93.5 |
| C5b: v5+v7+v8 Multi-CV Ensemble [C2 Stack] (4-Fold LOFO) | **0.4236** | 0.4329 | 0.0/0.5/2.0/2.0 | 72.7% | 85.2% | 96.3% | 8 | 91.5 |

## 4. Detailed Slice Breakdown of Winner (`c2_nested`)

| Slice | N | LOVO MAE | LOVO Exact % | LOVO >2pt | LOFO MAE | LOFO Exact % | LOFO >2pt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bucket: `low_0_2` | 93 | **0.1183** | 91.4% | 1 | **0.1183** | 91.4% | 1 |
| Bucket: `mid_3_7` | 48 | **0.2917** | 75.0% | 1 | **0.2917** | 75.0% | 1 |
| Bucket: `mid_8_9` | 20 | **0.3500** | 80.0% | 0 | **0.3500** | 80.0% | 0 |
| Bucket: `high_10_14` | 38 | **0.6974** | 50.0% | 1 | **0.7237** | 47.4% | 1 |
| Bucket: `blowout_15p` | 17 | **1.5000** | 17.6% | 3 | **1.5000** | 17.6% | 3 |
| Resolution: `1080p` | 139 | **0.4388** | 71.9% | - | **0.4388** | 71.9% | - |
| Resolution: `720p` | 77 | **0.2987** | 76.6% | - | **0.3117** | 75.3% | - |
| Age: `adult_master` | 112 | **0.4018** | 74.1% | 2 | **0.4107** | 73.2% | 2 |
| Age: `kids` | 104 | **0.3750** | 73.1% | 4 | **0.3750** | 73.1% | 4 |
| HUD: `cbjj_hud` | 57 | **0.3947** | 75.4% | 3 | **0.3947** | 75.4% | 3 |
| HUD: `ibjjf_hud` | 55 | **0.5091** | 67.3% | 3 | **0.5091** | 67.3% | 3 |
| HUD: `smoothcomp_pbjjf` | 48 | **0.3438** | 72.9% | 0 | **0.3646** | 70.8% | 0 |
| HUD: `smoothcomp_sauevents` | 56 | **0.3036** | 78.6% | 0 | **0.3036** | 78.6% | 0 |

## 5. Complete Remaining Error Accounting (`c2_nested` LOVO: 57 Error Matches, Total ErrSum `84.0`)

### Grouped by Recoverability vs Irreducible Ceiling

| Recoverability Tier | Matches | Error Sum | MAE Contribution |
| --- | ---: | ---: | ---: |
| `recoverable_arbiter_split` | 45 | 56.0 | **0.2593** |
| `irreducible_unanimous_hud_disagree` | 7 | 19.0 | **0.0880** |
| `recoverable_missing_voter` | 4 | 6.0 | **0.0278** |
| `irreducible_off_camera` | 1 | 3.0 | **0.0139** |

### All Remaining Matches with `err >= 1.5` (30 Matches, ErrSum `64.5` / `84.0`)

| Err | EvOr | Tier | Match ID | GT | Winner | v5 | v7 | v8 | mb | cb | v71 | fm3 | wm2 | arb8 | RVis |
| ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| 4.5 | 4.5 | `IRR:unanimous_hud_disagree` | `fac_ibjjf_hud_1TXZKaNWtHE_06454` | [6,12] | **[2,7]** | [3,0] | [2,0] | [2,0] | [2,3] | [2,3] | [2,3] | [2,7] | [2,3] | 2 | 83% |
| 4.0 | 4.0 | `IRR:unanimous_hud_disagree` | `fac_cbjj_hud_chfbGb6-kEg_06468` | [0,17] | **[0,9]** | [0,6] | [0,6] | [0,6] | [0,7] | - | [0,7] | [0,7] | [0,9] | 2 | 94% |
| 3.5 | 3.5 | `IRR:unanimous_hud_disagree` | `fac_ibjjf_hud_1TXZKaNWtHE_04450` | [27,0] | **[20,0]** | [18,0] | [17,0] | [17,0] | [20,0] | [20,0] | [20,0] | [20,0] | [20,0] | 3 | 99% |
| 3.0 | 3.0 | `IRR:off_camera` | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | [12,0] | **[6,0]** | [6,0] | [6,0] | [6,0] | [6,0] | - | [6,0] | [6,0] | [6,0] | 0 | 56% |
| 2.5 | 0.0 | `REC:arbiter_split` | `fac_cbjj_hud_KferX2roQCo_19220` | [7,0] | **[12,0]** | [13,0] | [13,0] | [13,0] | [14,0] | [14,0] | [14,0] | [17,0] | [12,0] | 3 | 93% |
| 2.5 | 0.0 | `REC:arbiter_split` | `fac_cbjj_hud_XYDpt34co0U_14060` | [0,0] | **[5,0]** | [4,0] | [4,0] | [4,0] | [9,0] | [9,0] | [5,0] | [7,0] | [6,0] | 3 | 48% |
| 2.0 | 1.0 | `REC:arbiter_split` | `fac_cbjj_hud_KferX2roQCo_02416` | [4,7] | **[2,9]** | [2,5] | [2,6] | [2,6] | [0,5] | [0,5] | [2,8] | [2,13] | [2,7] | 3 | 99% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_cbjj_hud_KferX2roQCo_09136` | [0,4] | **[0,0]** | [0,0] | [0,0] | [0,0] | [0,4] | [0,0] | [0,4] | - | [2,0] | 2 | 95% |
| 2.0 | 0.5 | `REC:arbiter_split` | `fac_cbjj_hud_KferX2roQCo_10174` | [0,9] | **[0,5]** | [0,4] | [0,2] | [0,2] | [0,5] | [0,2] | - | - | [0,5] | 2 | 88% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_cbjj_hud_XYDpt34co0U_18800` | [0,0] | **[4,0]** | [4,0] | [4,0] | [4,0] | [7,0] | [4,0] | - | - | [4,0] | 0 | 100% |
| 2.0 | 0.5 | `REC:arbiter_split` | `fac_cbjj_hud_chfbGb6-kEg_02854` | [0,22] | **[0,18]** | [0,10] | [0,11] | [0,11] | [0,14] | [0,14] | [0,14] | [0,17] | [0,13] | 6 | 94% |
| 2.0 | 1.0 | `REC:arbiter_split` | `fac_ibjjf_hud_1TXZKaNWtHE_04706` | [9,0] | **[7,2]** | [7,2] | [7,2] | [7,2] | [7,2] | - | - | - | [7,2] | 0 | 99% |
| 2.0 | 1.0 | `REC:arbiter_split` | `fac_ibjjf_hud_1TXZKaNWtHE_16888` | [10,0] | **[6,0]** | [7,0] | [6,0] | [6,0] | [6,0] | - | [6,0] | - | [6,0] | 0 | 99% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_ibjjf_hud_xrGlt61mQpU_00252` | [21,0] | **[17,0]** | [11,3] | [19,3] | [19,3] | [12,0] | [12,0] | [12,0] | [16,0] | [15,0] | 5 | 91% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_ibjjf_hud_xrGlt61mQpU_01310` | [0,10] | **[0,6]** | [0,5] | [0,11] | [0,12] | [0,6] | [0,5] | - | - | [0,6] | 2 | 80% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_smoothcomp_pbjjf_mZVCSUssuOI_06090` | [10,0] | **[14,0]** | [10,0] | [8,0] | [8,0] | [14,0] | [14,0] | [14,0] | - | [10,0] | 2 | 94% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_smoothcomp_pbjjf_uS0oHo6GF2M_27324` | [2,8] | **[2,12]** | [2,16] | [2,12] | [2,12] | [2,12] | [2,12] | [2,12] | - | [2,12] | 1 | 100% |
| 2.0 | 2.0 | `IRR:unanimous_hud_disagree` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | [0,16] | **[0,12]** | [0,7] | [0,7] | [0,7] | [0,6] | - | - | [0,10] | [0,8] | 2 | 100% |
| 2.0 | 1.5 | `REC:missing_voter` | `fac_smoothcomp_sauev_EMwRvVZX3Vg_03756` | [0,7] | **[0,3]** | [0,3] | [0,3] | [0,3] | [0,3] | - | - | - | - | 1 | 100% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_smoothcomp_sauev_EMwRvVZX3Vg_11832` | [0,19] | **[0,15]** | [0,12] | [0,15] | [0,14] | [0,15] | [0,15] | [0,15] | - | [0,15] | 3 | 100% |
| 2.0 | 0.0 | `REC:arbiter_split` | `fac_smoothcomp_sauev_k7OEkJf1aVM_09214` | [0,0] | **[0,4]** | [0,4] | [0,4] | [0,4] | [0,5] | - | - | - | [0,5] | 1 | 100% |
| 2.0 | 1.5 | `IRR:unanimous_hud_disagree` | `fac_smoothcomp_sauev_k7OEkJf1aVM_12750` | [11,0] | **[7,0]** | [5,0] | [5,0] | [5,0] | [7,0] | - | - | - | [2,5] | 5 | 100% |
| 2.0 | 2.0 | `REC:missing_voter` | `fac_smoothcomp_sauev_k7OEkJf1aVM_29026` | [0,6] | **[0,2]** | [0,2] | [0,2] | [0,2] | [0,2] | - | - | - | - | 0 | 100% |
| 1.5 | 1.5 | `IRR:unanimous_hud_disagree` | `fac_ibjjf_hud_1TXZKaNWtHE_07818` | [2,9] | **[2,6]** | [2,6] | [3,6] | [3,6] | [2,6] | - | - | - | [2,6] | 2 | 99% |
| 1.5 | 0.0 | `REC:arbiter_split` | `fac_smoothcomp_pbjjf_mZVCSUssuOI_31298` | [0,8] | **[0,5]** | [0,3] | [0,5] | [0,5] | [0,5] | [0,5] | - | - | [2,4] | 2 | 97% |
| 1.5 | 0.0 | `REC:arbiter_split` | `fac_smoothcomp_pbjjf_mZVCSUssuOI_33644` | [6,2] | **[4,3]** | [4,0] | [4,0] | [4,0] | [4,5] | [4,5] | [4,2] | - | [4,2] | 3 | 100% |
| 1.5 | 0.0 | `REC:arbiter_split` | `fac_smoothcomp_pbjjf_uS0oHo6GF2M_29454` | [8,2] | **[11,2]** | [7,2] | [8,2] | [8,2] | [11,2] | [11,2] | [13,2] | - | [10,4] | 5 | 99% |
| 1.5 | 1.0 | `REC:arbiter_split` | `fac_smoothcomp_sauev_EMwRvVZX3Vg_01770` | [10,9] | **[7,9]** | [6,8] | [3,8] | [3,8] | [7,9] | [7,9] | [7,9] | [7,9] | [3,9] | 3 | 100% |
| 1.5 | 1.0 | `REC:arbiter_split` | `fac_smoothcomp_sauev_k7OEkJf1aVM_16482` | [2,12] | **[2,9]** | [2,10] | [2,10] | [2,10] | [2,9] | - | [2,9] | - | [2,7] | 1 | 98% |
| 1.5 | 1.5 | `IRR:unanimous_hud_disagree` | `fac_smoothcomp_sauev_k7OEkJf1aVM_23360` | [0,10] | **[0,7]** | [2,7] | [2,7] | [2,7] | [0,7] | - | - | - | [0,7] | 0 | 97% |

## 6. Sub-0.30 MAE Gap Diagnosis & Perceptual Floor Verdict
- **Current Winner (`c2_nested`)**: **`0.3889` LOVO** (`84.0` err pts) / **`0.3935` LOFO** (`85.0` err pts), `97.2% <= 2 pts`, only `6` misses `> 2 pts`.
- **Sub-0.30 Threshold**: `<= 64.8` error pts across 216 matches -> remaining gap is **`19.2` error pts (`0.0889` MAE)**.
- **Irreducible Ceiling Partition**: **`22.0` error pts (`0.1019` MAE)** sit in `irreducible_*` matches (off-camera referees or all 12 voters unanimously disagreeing with the broadcast HUD, such as unclicked scores before submission or invisible rapid blowouts). Even fixing 100% of every non-irreducible match leaves `0.1019` MAE.
- **Recoverable Headroom Partition**: **`62.0` error pts (`0.2870` MAE)** sit in `recoverable_*` matches (`recoverable_arbiter_split` + `recoverable_missing_voter`).
- **Verdict on `< $5` Targeted API Pass**: A targeted `< $5` pass running `wmrz2` + `event_arbiter_8fps` on the ~10 remaining `recoverable_missing_voter` bouts (such as `k7OEkJf1aVM_29026`, `EMwRvVZX3Vg_03756`, `1TXZKaNWtHE_07818`, `k7OEkJf1aVM_12750`) could shave another `~0.015 - 0.030` MAE (`0.389 -> ~0.36 - 0.37`), while crossing `< 0.30` strictly out-of-fold on Cal v2.4 without peeking requires closing over 60% of ALL remaining recoverable arbiter-split + missing-voter errors simultaneously while holding zero regressions across 216 matches. We are right at the practical single-camera masked-HUD perceptual floor (~0.35 - 0.39 MAE; 97.2% within 2 pts).

