# Wave 2b: Strictly Nested Multi-Voter Event Meta-Combiner Report (Cal v2.4 216, $0.00 API)

Generated UTC: `2026-12-11T06:10:29.883314+00:00`

## 1. Cached Voter Inventory & Zero-Leakage Audit
- **Dataset**: Clean `Cal v2.4` (`216` matches strictly inside `train_cal`, `0` overlap with locked Dec10 heldout streams).
- **API Spend**: **`$0.00`** (strictly offline meta-combination across cached voter artifacts).
- **Auto-Ingested Voters**: `Pure-CV v8` (`216/216`), `Wave 2a Whole-Match Ref-Zoom` (`67/216`).

| Voter | Cached N | Standalone MAE (Covered) | Exact % | >2 pt |
| --- | ---: | ---: | ---: | ---: |
| `v5` | 216 | **0.8542** | 55.6% | 27 |
| `v7` | 216 | **0.8796** | 53.2% | 24 |
| `v8` | 216 | **0.8843** | 52.8% | 25 |
| `mode_b` | 216 | **0.7708** | 60.2% | 17 |
| `carbon` | 93 | **1.1505** | 44.1% | 13 |
| `cvar2` | 43 | **1.8721** | 27.9% | 15 |
| `hf5` | 41 | **1.8902** | 24.4% | 10 |
| `v71` | 56 | **1.4375** | 30.4% | 12 |
| `fmrz3` | 27 | **2.2963** | 11.1% | 13 |
| `dual` | 20 | **0.9250** | 50.0% | 3 |
| `wmrz2` | 67 | **1.4552** | 34.3% | 16 |
| `base_v71` | 216 | **0.5324** | 67.6% | 10 |

## 2. Exact Multi-Voter Oracle Ceiling on Cal v2.4 (216)
- Total clustered candidate events across all cached voters (`|dt| <= 6.0s`): **`533`** (`2.47` clusters/match).

| Oracle Definition | Mean MAE | Exact % | <=1 pt | <=2 pts | >2 pt | Error Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Match-Level Oracle (Core 5: v5/v7/v8/mode_b/carbon) | **0.4375** | 73.6% | 86.6% | 95.4% | 10 | 94.5 |
| Match-Level Oracle (All Raw Cached Voters) | **0.3449** | 77.3% | 88.4% | 96.3% | 8 | 74.5 |
| Match-Level Oracle (All Raw + Base v7.1) | **0.3287** | 78.2% | 89.3% | 96.3% | 8 | 71.0 |
| Event-Level Oracle (Keep/Drop + Majority Value) | **0.2245** | 82.9% | 94.4% | 97.7% | 5 | 48.5 |
| **Event-Level Oracle (Keep/Drop + Any Proposed Value)** | **0.1898** | 86.6% | 94.9% | 98.2% | 4 | 41.0 |

### Matches Unsolved Even by Event-Level Oracle (29 matches, Error Sum `41.0`)

| Err | Match ID | HUD | Res | RefVis | GT | Best Reachable | Max Proposed | Missing Pts | Carbon | HighFPS |
| ---: | --- | --- | ---: | ---: | --- | --- | --- | ---: | :---: | :---: |
| 4.5 | `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | 1080p | 82.6% | [6,12] | [2,7] | [2,7] | 9 | Y | Y |
| 4.0 | `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | 1080p | 94.3% | [0,17] | [0,9] | [0,9] | 8 | N | Y |
| 3.5 | `fac_ibjjf_hud_1TXZKaNWtHE_04450` | `ibjjf_hud` | 1080p | 98.6% | [27,0] | [20,0] | [20,0] | 7 | Y | Y |
| 3.0 | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `ibjjf_hud` | 1080p | 55.9% | [12,0] | [6,0] | [6,0] | 6 | N | Y |
| 2.0 | `fac_cbjj_hud_KferX2roQCo_10174` | `cbjj_hud` | 1080p | 88.3% | [0,9] | [0,5] | [0,5] | 4 | Y | N |
| 2.0 | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | 720p | 100.0% | [0,16] | [0,12] | [0,12] | 4 | N | Y |
| 2.0 | `fac_smoothcomp_sauev_k7OEkJf1aVM_29026` | `smoothcomp_sauevents` | 1080p | 100.0% | [0,6] | [0,2] | [0,2] | 4 | N | N |
| 1.5 | `fac_ibjjf_hud_1TXZKaNWtHE_07818` | `ibjjf_hud` | 1080p | 99.1% | [2,9] | [2,6] | [3,6] | 2 | N | N |
| 1.5 | `fac_smoothcomp_sauev_EMwRvVZX3Vg_03756` | `smoothcomp_sauevents` | 720p | 100.0% | [0,7] | [0,4] | [0,4] | 3 | N | N |
| 1.5 | `fac_smoothcomp_sauev_k7OEkJf1aVM_12750` | `smoothcomp_sauevents` | 1080p | 99.8% | [11,0] | [8,0] | [8,0] | 3 | N | N |
| 1.5 | `fac_smoothcomp_sauev_k7OEkJf1aVM_23360` | `smoothcomp_sauevents` | 1080p | 97.3% | [0,10] | [0,7] | [2,7] | 1 | N | N |
| 1.0 | `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | 1080p | 99.0% | [4,7] | [2,7] | [2,13] | 0 | Y | Y |
| 1.0 | `fac_cbjj_hud_KferX2roQCo_03288` | `cbjj_hud` | 1080p | 99.3% | [0,2] | [0,0] | [0,0] | 2 | N | N |
| 1.0 | `fac_ibjjf_hud_1TXZKaNWtHE_04706` | `ibjjf_hud` | 1080p | 98.6% | [9,0] | [7,0] | [7,2] | 0 | N | N |
| 1.0 | `fac_ibjjf_hud_1TXZKaNWtHE_08970` | `ibjjf_hud` | 1080p | 93.1% | [2,10] | [2,8] | [2,8] | 2 | Y | Y |

## 3. Head-to-Head Model Comparison (Nested 12-Fold LOVO & Strict 4-Fold LOFO)

- **Selected Winner**: **`m1_direct`** (LOVO `0.4583`, LOFO `0.4583`, gap `0.0000`).

| Model & Protocol | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `blowout_15p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline v7.1 (12-Fold LOVO) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 0.172 | 0.406 | 0.650 | 0.803 | 2.118 |
| Baseline v7.1 (4-Fold LOFO) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 0.172 | 0.406 | 0.650 | 0.803 | 2.118 |
| Track 2 Arbitration (v5) (12-Fold LOVO) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | 0.129 | 0.292 | 0.500 | 0.829 | 2.118 |
| Track 2 Arbitration (v5) (4-Fold LOFO) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | 0.129 | 0.292 | 0.500 | 0.829 | 2.118 |
| M1-Direct (T2 + T1 + T4 Stack, 0-Param) (12-Fold LOVO) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | 0.118 | 0.312 | 0.500 | 0.855 | 1.794 |
| M1-Direct (T2 + T1 + T4 Stack, 0-Param) (4-Fold LOFO) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | 0.118 | 0.312 | 0.500 | 0.855 | 1.794 |
| M1-Nested (Strict Inner-Fold Mode Select) (12-Fold LOVO) | **0.4745** | 0.4838 | 71.3% | 83.8% | 95.4% | 10 | 0.118 | 0.312 | 0.500 | 0.855 | 2.000 |
| M1-Nested (Strict Inner-Fold Mode Select) (4-Fold LOFO) | **0.4676** | 0.4769 | 71.3% | 83.8% | 95.4% | 10 | 0.118 | 0.312 | 0.500 | 0.855 | 1.912 |
| M2-Standalone (Nested Event-L2 Raw Voters) (12-Fold LOVO) | **0.5856** | 0.6088 | 65.7% | 81.0% | 94.0% | 13 | 0.220 | 0.458 | 0.625 | 1.013 | 1.941 |
| M2-Standalone (Nested Event-L2 Raw Voters) (4-Fold LOFO) | **0.5787** | 0.5926 | 64.8% | 80.1% | 94.4% | 12 | 0.167 | 0.583 | 0.750 | 0.895 | 1.912 |
| M2-Residual (Nested Event-L2 on M1) (12-Fold LOVO) | **0.4606** | 0.4745 | 71.3% | 83.8% | 95.4% | 10 | 0.118 | 0.312 | 0.500 | 0.855 | 1.823 |
| M2-Residual (Nested Event-L2 on M1) (4-Fold LOFO) | **0.4792** | 0.4931 | 70.8% | 82.9% | 94.9% | 11 | 0.118 | 0.312 | 0.500 | 0.961 | 1.823 |
| M3-Hybrid (Nested Event+Match Shrinkage) (12-Fold LOVO) | **0.4699** | 0.4792 | 69.4% | 83.8% | 95.4% | 10 | 0.124 | 0.344 | 0.500 | 0.868 | 1.794 |
| M3-Hybrid (Nested Event+Match Shrinkage) (4-Fold LOFO) | **0.4699** | 0.4792 | 69.9% | 83.8% | 95.4% | 10 | 0.118 | 0.333 | 0.500 | 0.895 | 1.794 |

## 4. Error-Point Accounting Table (`m1_direct`, 62 Error Matches, Total Error Sum `99.0`)

### Grouped by Root Cause

| Root Cause | Matches | Error Sum | MAE Contribution |
| --- | ---: | ---: | ---: |
| `blowout_under_count` | 15 | 33.0 | **0.1528** |
| `false_positive` | 22 | 31.5 | **0.1458** |
| `missing_highfps` | 16 | 22.5 | **0.1042** |
| `missing_carbon` | 6 | 7.0 | **0.0324** |
| `off_camera` | 3 | 5.0 | **0.0231** |

### Top 20 Remaining Error Matches (All Voters)

| Err | Root Cause | Match ID | GT | v5 | v7 | v8 | mode_b | carbon | cvar2 | v71_8f | fmrz3 | dual | Winner |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5.0 | `blowout_under_count` | `fac_cbjj_hud_chfbGb6-kEg_06468` | [0,17] | [0,6] | [0,6] | [0,6] | [0,7] | - | - | [0,7] | [0,7] | - | **[0,7]** |
| 4.5 | `blowout_under_count` | `fac_ibjjf_hud_1TXZKaNWtHE_06454` | [6,12] | [3,0] | [2,0] | [2,0] | [2,3] | [2,3] | [2,3] | [2,3] | [2,7] | - | **[2,7]** |
| 3.5 | `false_positive` | `fac_cbjj_hud_KferX2roQCo_19220` | [7,0] | [13,0] | [13,0] | [13,0] | [14,0] | [14,0] | [13,2] | [14,0] | [17,0] | - | **[14,0]** |
| 3.5 | `blowout_under_count` | `fac_ibjjf_hud_1TXZKaNWtHE_04450` | [27,0] | [18,0] | [17,0] | [17,0] | [20,0] | [20,0] | [20,0] | [20,0] | [20,0] | - | **[20,0]** |
| 3.0 | `off_camera` | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | [12,0] | [6,0] | [6,0] | [6,0] | [6,0] | - | - | [6,0] | [6,0] | [2,0] | **[6,0]** |
| 3.0 | `blowout_under_count` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | [0,16] | [0,7] | [0,7] | [0,7] | [0,6] | - | - | - | [0,10] | - | **[0,10]** |
| 2.5 | `false_positive` | `fac_cbjj_hud_XYDpt34co0U_14060` | [0,0] | [4,0] | [4,0] | [4,0] | [9,0] | [9,0] | [5,0] | [5,0] | [7,0] | [5,0] | **[5,0]** |
| 2.5 | `blowout_under_count` | `fac_cbjj_hud_chfbGb6-kEg_02854` | [0,22] | [0,10] | [0,11] | [0,11] | [0,14] | [0,14] | [0,14] | [0,14] | [0,17] | - | **[0,17]** |
| 2.5 | `blowout_under_count` | `fac_ibjjf_hud_xrGlt61mQpU_00252` | [21,0] | [11,3] | [19,3] | [19,3] | [12,0] | [12,0] | [16,3] | [12,0] | [16,0] | - | **[16,0]** |
| 2.5 | `missing_highfps` | `fac_smoothcomp_sauev_k7OEkJf1aVM_23360` | [0,10] | [2,7] | [2,7] | [2,7] | [0,7] | - | - | - | - | - | **[2,7]** |
| 2.0 | `false_positive` | `fac_cbjj_hud_KferX2roQCo_02416` | [4,7] | [2,5] | [2,6] | [2,6] | [0,5] | [0,5] | - | [2,8] | [2,13] | - | **[2,9]** |
| 2.0 | `missing_highfps` | `fac_cbjj_hud_KferX2roQCo_09136` | [0,4] | [0,0] | [0,0] | [0,0] | [0,4] | [0,0] | [2,4] | [0,4] | - | - | **[0,0]** |
| 2.0 | `missing_highfps` | `fac_cbjj_hud_KferX2roQCo_10174` | [0,9] | [0,4] | [0,2] | [0,2] | [0,5] | [0,2] | - | - | - | - | **[0,5]** |
| 2.0 | `false_positive` | `fac_cbjj_hud_XYDpt34co0U_05300` | [0,13] | [0,8] | [0,4] | [0,8] | [0,13] | [0,13] | [0,18] | [0,13] | [0,17] | - | **[0,17]** |
| 2.0 | `false_positive` | `fac_cbjj_hud_XYDpt34co0U_18800` | [0,0] | [4,0] | [4,0] | [4,0] | [7,0] | [4,0] | - | - | - | - | **[4,0]** |
| 2.0 | `false_positive` | `fac_ibjjf_hud_1TXZKaNWtHE_04706` | [9,0] | [7,2] | [7,2] | [7,2] | [7,2] | - | - | - | - | - | **[7,2]** |
| 2.0 | `missing_carbon` | `fac_ibjjf_hud_1TXZKaNWtHE_16888` | [10,0] | [7,0] | [6,0] | [6,0] | [6,0] | - | - | [6,0] | - | - | **[6,0]** |
| 2.0 | `false_positive` | `fac_ibjjf_hud__M8m2YiHlGw_16194` | [2,7] | [2,7] | [2,6] | [2,6] | [5,6] | [5,6] | [5,10] | [5,9] | [5,6] | - | **[5,6]** |
| 2.0 | `blowout_under_count` | `fac_ibjjf_hud_xrGlt61mQpU_01310` | [0,10] | [0,5] | [0,11] | [0,12] | [0,6] | [0,5] | - | - | - | - | **[0,6]** |
| 2.0 | `false_positive` | `fac_smoothcomp_pbjjf_mZVCSUssuOI_06090` | [10,0] | [10,0] | [8,0] | [8,0] | [14,0] | [14,0] | [14,0] | [14,0] | - | - | **[14,0]** |

## 5. Mathematical Path to Sub-0.30 MAE (Wave 3 Compute Plan)
- Current winning nested LOVO/LOFO MAE is **`0.4583` / `0.4583`** (`99.0` error pts across 216 matches; `< 0.30` requires `<= 64.8` error pts, a reduction of **`34.2` error pts**).
- **Combiner headroom already cached**: Event-Level Oracle is **`0.1898`** (`41.0` error pts) vs Match-Level Oracle **`0.3449`** (`74.5` error pts).
- **Perception blindspots (Zero-Voter-Coverage ceiling)**: The top 5 unsolved matches alone account for **`17.0` error pts (`0.0787` MAE)** where no cached voter proposed the missing points (`fac_ibjjf_hud_1TXZKaNWtHE_06454`, `fac_cbjj_hud_chfbGb6-kEg_06468`, `fac_ibjjf_hud_1TXZKaNWtHE_04450`, `fac_ibjjf_hud_1TXZKaNWtHE_01472`, `fac_cbjj_hud_KferX2roQCo_10174`).
- **Wave 2a + Wave 3 leverage**:
  1. Re-run `scripts/eval_wave2_meta_combiner.py` immediately when Wave 2a (`wholematch_refzoom_2fps`) finishes to auto-ingest whole-match 2-3 fps referee-zoom evidence across mid/high scoring bouts missing high-FPS coverage.
  2. Target Wave 3 high-FPS + Dual-Evidence / Carbon coverage specifically on the `missing_highfps` and `blowout_under_count` buckets where `base_tot >= 6` currently has zero Carbon and zero high-FPS VAR.
  3. Resolve false-positive over-counts (for example `XYDpt34co0U_14060`, `KferX2roQCo_19220`, `k7OEkJf1aVM_09214`, `XYDpt34co0U_18800`) via dedicated zero-score / non-scoring gesture verification.

