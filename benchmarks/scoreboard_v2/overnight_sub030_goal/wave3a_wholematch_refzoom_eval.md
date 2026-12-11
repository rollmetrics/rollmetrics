# Wave 2a: Whole-Match 2-3fps Composite Referee-Zoom VAR (Cal v2.4 216)

Generated UTC: `2026-12-11T07:17:46.007527+00:00`

## Architecture, Zero-Leakage & Spend Audit
- **Architecture**: Single continuous `1280x512` Composite Split-Screen Referee-Zoom MP4 per match (Left `512x512` 2.5x EMA referee upper-body zoom; Right `768x512` full masked mat) at `3 fps` (`< 300s`) / `2 fps` (`>= 300s`), `resolution="medium"`, `thinking_level="high"` (initial 10 Stage A pilot) and `"medium"` (remaining 5 Stage A + 52 Stage B + 5 Carbon probe, eliminating `status=incomplete`), `max_output_tokens=16384` on `gemini-4-neon` (plus 5-match `gemini-4-carbon` blowout probe). Zero chunk seams, zero cross-chunk amnesia.
- **Cached Matches**: `142` Neon (`67` Wave 2a + `75` Wave 3a; `91` @ 3fps, `51` @ 2fps) + `5` Carbon blowout pilot.
- **Exact Cumulative Spend (`pricing.py`)**: **$20.1962** (Wave 2a Neon `$10.9322` + Carbon `$0.8708`; **Wave 3a Incremental `$8.3932`**, mean `$0.1119`/match; conservative `$36.1346`).
- **Zero-Leakage & Cleanup**: Strictly `Cal v2.4 (216)` (`train_cal` only, ZERO Dec10 `heldout` access), 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:` blocks.

## Stage A Pilot: 15 Matches (10 Big Misses + 5 Worst Track-1 Cross-Chunk Overcounts)

| Group | Match ID | Dur (fps) | GT | Base v7.1 | mode_b | Track 1 45s (Raw / Clean) | **WM 2-3fps Raw** | **WM SG** | Err Base -> T1 Clean -> **WM Raw** | Cost (T1 -> WM) |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |
| BigMiss | `fac_ibjjf_hud_1TXZKaNWtHE_06454` | 266s (3f) | [6, 12] | [2, 3] | [2, 3] | [2, 7] / [2, 7] | **[2, 3]** | [2, 3] | 6.5 -> 4.5 -> **6.5** | $0.46 -> **$0.218** |
| BigMiss | `fac_ibjjf_hud_xrGlt61mQpU_00252` | 614s (2f) | [21, 0] | [16, 3] | [12, 0] | [16, 0] / [16, 0] | **[15, 0]** | [15, 0] | 4.0 -> 2.5 -> **3.0** | $0.84 -> **$0.307** |
| BigMiss | `fac_cbjj_hud_chfbGb6-kEg_06468` | 420s (2f) | [0, 17] | [0, 7] | [0, 7] | [0, 7] / [0, 7] | **[0, 9]** | [0, 9] | 5.0 -> 5.0 -> **4.0** | $0.44 -> **$0.236** |
| BigMiss | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | 204s (3f) | [0, 16] | [0, 6] | [0, 6] | [0, 10] / [0, 10] | **[0, 8]** | [0, 8] | 5.0 -> 3.0 -> **4.0** | $0.44 -> **$0.230** |
| BigMiss | `fac_cbjj_hud_chfbGb6-kEg_02854` | 486s (2f) | [0, 22] | [0, 14] | [0, 14] | [0, 17] / [0, 17] | **[0, 13]** | [0, 13] | 4.0 -> 2.5 -> **4.5** | $0.45 -> **$0.221** |
| BigMiss | `fac_ibjjf_hud_1TXZKaNWtHE_04450` | 228s (3f) | [27, 0] | [20, 0] | [20, 0] | [20, 0] / [20, 0] | **[20, 0]** | [20, 0] | 3.5 -> 3.5 -> **3.5** | $0.33 -> **$0.151** |
| BigMiss | `fac_cbjj_hud_KferX2roQCo_02416` | 454s (2f) | [4, 7] | [0, 5] | [0, 5] | [2, 13] / [2, 13] | **[2, 7]** | [2, 7] | 3.0 -> 4.0 -> **1.0** | $0.64 -> **$0.207** |
| BigMiss | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | 326s (2f) | [12, 0] | [6, 0] | [6, 0] | [6, 0] / [6, 0] | **[6, 0]** | [6, 0] | 3.0 -> 3.0 -> **3.0** | $0.25 -> **$0.128** |
| BigMiss | `fac_cbjj_hud_KferX2roQCo_19220` | 514s (2f) | [7, 0] | [12, 0] | [14, 0] | [17, 0] / [17, 0] | **[12, 0]** | [12, 0] | 2.5 -> 5.0 -> **2.5** | $0.77 -> **$0.191** |
| BigMiss | `fac_cbjj_hud_XYDpt34co0U_14060` | 182s (3f) | [0, 0] | [5, 0] | [9, 0] | [7, 0] / [7, 0] | **[6, 0]** | [6, 0] | 2.5 -> 3.5 -> **3.0** | $0.63 -> **$0.116** |
| T1-Over | `fac_cbjj_hud_KferX2roQCo_17340` | 662s (2f) | [5, 0] | [4, 0] | [7, 0] | [11, 7] / [11, 0] | **[7, 0]** | [7, 0] | 0.5 -> 3.0 -> **1.0** | $0.93 -> **$0.299** |
| T1-Over | `fac_cbjj_hud_KferX2roQCo_13766` | 556s (2f) | [0, 3] | [0, 4] | [0, 7] | [0, 9] / [0, 9] | **[0, 7]** | [0, 7] | 0.5 -> 3.0 -> **2.0** | $0.53 -> **$0.243** |
| T1-Over | `fac_cbjj_hud_XYDpt34co0U_00788` | 262s (3f) | [14, 0] | [14, 0] | [18, 0] | [18, 0] / [18, 0] | **[14, 0]** | [14, 0] | 0.0 -> 2.0 -> **0.0** | $0.33 -> **$0.183** |
| T1-Over | `fac_cbjj_hud_XYDpt34co0U_05300` | 194s (3f) | [0, 13] | [0, 13] | [0, 13] | [0, 17] / [0, 17] | **[0, 13]** | [0, 13] | 0.0 -> 2.0 -> **0.0** | $0.33 -> **$0.220** |
| T1-Over | `fac_smoothcomp_pbjjf_yuElt4tL9WY_10800` | 220s (3f) | [18, 0] | [18, 0] | [15, 0] | [21, 0] / [21, 0] | **[18, 0]** | [18, 0] | 0.0 -> 1.5 -> **0.0** | $0.38 -> **$0.148** |

- **All 15 Pilot Matches (N=15)**: Base v7.1 `2.667` | mode_b `3.267` | Track 1 45s Raw `3.433` / Clean `3.200` (`$7.75`) -> **WM 2-3fps Raw `2.533`** / **WM SG `2.533`** (`$3.099`)
- **10 Big Misses (N=10)**: Base v7.1 `3.900` | mode_b `4.250` | Track 1 45s Raw `3.650` / Clean `3.650` (`$5.24`) -> **WM 2-3fps Raw `3.500`** / **WM SG `3.500`** (`$2.004`)
- **5 Track-1 Overcount Regressions (N=5)**: Base v7.1 `0.200` | mode_b `1.300` | Track 1 45s Raw `3.000` / Clean `2.300` (`$2.50`) -> **WM 2-3fps Raw `0.600`** / **WM SG `0.600`** (`$1.094`)

## Gemini 4 Carbon Whole-Match Ref-Zoom Blowout Probe (5 Matches)

| Match ID | GT | Base v7.1 | WM Neon | **WM Carbon** | Neon+Carbon Mean | Err Neon -> **Carbon** | Carbon Cost |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `fac_ibjjf_hud_1TXZKaNWtHE_06454` | [6, 12] | [2, 3] | [2, 3] | **[2, 0]** | [2, 2] | 6.5 -> **8.0** | $0.1231 |
| `fac_cbjj_hud_chfbGb6-kEg_06468` | [0, 17] | [0, 7] | [0, 9] | **[0, 9]** | [0, 9] | 4.0 -> **4.0** | $0.2137 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | [0, 16] | [0, 6] | [0, 8] | **[0, 6]** | [0, 7] | 4.0 -> **5.0** | $0.1759 |
| `fac_cbjj_hud_chfbGb6-kEg_02854` | [0, 22] | [0, 14] | [0, 13] | **[0, 13]** | [0, 13] | 4.5 -> **4.5** | $0.2197 |
| `fac_ibjjf_hud_1TXZKaNWtHE_04450` | [27, 0] | [20, 0] | [20, 0] | **[16, 0]** | [18, 0] | 3.5 -> **5.5** | $0.1384 |

## Full 216-Match Nested OOF Head-to-Head Summary (Cal v2.4 216)

| Base Stack & System | Esc % (N) | Mean MAE | Exact-Side | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1-Direct v5 (0.4583) | Baseline (0% WM) | 0.0% (0) | **0.4583** | 0.4676 | 2.00 | 71.3% | 83.8% | 95.4% | 10 | **1.794** | 0.855 | 0.344 |
| **M1-Direct v5 (0.4583) | + WM 2-3fps (LOVO 12-Fold 100%)** | 65.7% (142) | **0.4352** | 0.4444 | 2.00 | 72.7% | 84.3% | 95.4% | 10 | **1.735** | 0.763 | 0.325 |
| **M1-Direct v5 (0.4583) | + WM 2-3fps (LOFO 4-Fold 45%)** | 46.3% (100) | **0.4329** | 0.4421 | 2.00 | 73.2% | 84.3% | 95.4% | 10 | **1.735** | 0.763 | 0.325 |
| Track 2 v5 (0.4792) | Baseline (0% WM) | 0.0% (0) | **0.4792** | 0.4884 | 2.12 | 71.8% | 84.7% | 94.9% | 11 | **2.118** | 0.829 | 0.351 |
| **Track 2 v5 (0.4792) | + WM 2-3fps (LOVO 12-Fold 100%)** | 65.7% (142) | **0.4352** | 0.4444 | 2.00 | 73.2% | 85.7% | 95.4% | 10 | **1.912** | 0.684 | 0.318 |
| **Track 2 v5 (0.4792) | + WM 2-3fps (LOFO 4-Fold 45%)** | 46.3% (100) | **0.4398** | 0.4491 | 2.00 | 73.6% | 85.7% | 95.4% | 10 | **2.000** | 0.684 | 0.318 |
| Base v7.1 v5 (0.5324) | Baseline (0% WM) | 0.0% (0) | **0.5324** | 0.5417 | 2.00 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | 0.403 |
| **Base v7.1 v5 (0.5324) | + WM 2-3fps (LOVO 12-Fold 100%)** | 65.7% (142) | **0.4606** | 0.4699 | 2.00 | 70.8% | 84.7% | 95.8% | 9 | **1.912** | 0.658 | 0.344 |
| **Base v7.1 v5 (0.5324) | + WM 2-3fps (LOFO 4-Fold 100%)** | 65.7% (142) | **0.4606** | 0.4699 | 2.00 | 70.8% | 84.7% | 95.8% | 9 | **1.912** | 0.658 | 0.344 |
| Track 2 v7 (0.5116) | Baseline (0% WM) | 0.0% (0) | **0.5116** | 0.5208 | 2.50 | 68.5% | 84.3% | 94.4% | 12 | **2.176** | 0.882 | 0.390 |
| **Track 2 v7 (0.5116) | + WM 2-3fps (LOVO 12-Fold 100%)** | 65.7% (142) | **0.4722** | 0.4815 | 2.12 | 69.9% | 84.7% | 94.9% | 11 | **1.941** | 0.776 | 0.351 |
| **Track 2 v7 (0.5116) | + WM 2-3fps (LOFO 4-Fold 45%)** | 46.3% (100) | **0.4769** | 0.4861 | 2.12 | 70.4% | 84.7% | 94.9% | 11 | **2.029** | 0.776 | 0.351 |
| Base v7.1 v7 (0.5440) | Baseline (0% WM) | 0.0% (0) | **0.5440** | 0.5532 | 2.12 | 66.2% | 82.4% | 94.9% | 11 | **2.176** | 0.908 | 0.422 |
| **Base v7.1 v7 (0.5440) | + WM 2-3fps (LOVO 12-Fold 100%)** | 65.7% (142) | **0.4769** | 0.4861 | 2.00 | 69.4% | 84.3% | 95.4% | 10 | **1.941** | 0.803 | 0.357 |
| **Base v7.1 v7 (0.5440) | + WM 2-3fps (LOFO 4-Fold 100%)** | 65.7% (142) | **0.4769** | 0.4861 | 2.00 | 69.4% | 84.3% | 95.4% | 10 | **1.941** | 0.803 | 0.357 |

## Detailed Nested CV & Diagnostic Modes: M1-Direct v5 (0.4583)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **1.794** | 0.855 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **1.794** | 0.855 | `noop_keep_base` |
| 15% | 34 (15.7%) | **0.4491** | 0.4583 | 71.8% | 84.3% | 95.4% | 10 | **1.794** | 0.816 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 20% | 45 (20.8%) | **0.4491** | 0.4583 | 71.8% | 84.3% | 95.4% | 10 | **1.794** | 0.816 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 25% | 56 (25.9%) | **0.4444** | 0.4537 | 72.2% | 84.3% | 95.4% | 10 | **1.794** | 0.789 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 30% | 65 (30.1%) | **0.4444** | 0.4537 | 72.2% | 84.3% | 95.4% | 10 | **1.794** | 0.789 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 35% | 75 (34.7%) | **0.4398** | 0.4491 | 72.7% | 84.3% | 95.4% | 10 | **1.794** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 45% | 98 (45.4%) | **0.4375** | 0.4468 | 73.2% | 84.3% | 95.4% | 10 | **1.794** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 100% | 142 (65.7%) | **0.4352** | 0.4444 | 72.7% | 84.3% | 95.4% | 10 | **1.735** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **1.794** | 0.855 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **1.794** | 0.855 | `noop_keep_base` |
| 15% | 35 (16.2%) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **1.794** | 0.855 | `noop_keep_base, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 20% | 44 (20.4%) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **1.794** | 0.855 | `noop_keep_base, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 25% | 54 (25.0%) | **0.4444** | 0.4537 | 72.2% | 84.3% | 95.4% | 10 | **1.794** | 0.789 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 30% | 67 (31.0%) | **0.4398** | 0.4491 | 72.7% | 84.3% | 95.4% | 10 | **1.794** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 35% | 76 (35.2%) | **0.4398** | 0.4491 | 72.7% | 84.3% | 95.4% | 10 | **1.794** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 45% | 100 (46.3%) | **0.4329** | 0.4421 | 73.2% | 84.3% | 95.4% | 10 | **1.735** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 100% | 142 (65.7%) | **0.4352** | 0.4444 | 72.7% | 84.3% | 95.4% | 10 | **1.735** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |

### All-216 Diagnostic Per-Mode Comparison (M1-Direct v5 (0.4583), 142 Cached)

| Mode | All-216 MAE | Cached-Only MAE | Exact % | >2 pt | `15+` MAE | `10-14` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.4583** | 0.6479 | 71.3% | 10 | **1.794** | 0.855 |
| `wm_direct_raw` | **0.6667** | 0.9648 | 64.8% | 19 | **2.824** | 1.040 |
| `wm_direct_sg` | **0.6759** | 0.9789 | 64.8% | 20 | **2.941** | 1.040 |
| `wm_ref_confirmed_only` | **0.6782** | 0.9824 | 64.8% | 19 | **2.971** | 1.040 |
| `wm_zero_side_veto` | **0.4583** | 0.6479 | 71.3% | 10 | **1.794** | 0.855 |
| `wm_refzoom_upgrade_only` | **0.4352** | 0.6127 | 72.7% | 10 | **1.735** | 0.763 |
| `wm_refzoom_upgrade_plus_veto` | **0.4352** | 0.6127 | 72.7% | 10 | **1.735** | 0.763 |
| `wm_refzoom_upgrade_veto_plus_cv_agree` | **0.4282** | 0.6021 | 73.2% | 10 | **1.735** | 0.763 |
| `wm_median_base_wm_carbon_or_neon` | **0.5671** | 0.8134 | 67.1% | 12 | **2.324** | 0.961 |
| `wm_corrob_cv_or_ref95_sg` | **0.4676** | 0.6620 | 71.8% | 12 | **1.794** | 0.855 |
| `wm_cluster_vote_fusion` | **0.6921** | 1.0035 | 63.4% | 19 | **2.706** | 1.040 |

### Improved vs Regressed (M1-Direct v5 (0.4583), Best Nested LOVO)
- **Improved**: `6` | **Regressed**: `1`

| Direction | Match ID | Broadcast | GT | Base | **WM+Stack** | Err Base -> New |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_04298` | `ibjjf_hud` | [0, 14] | [0, 11] | **[0, 14]** | 1.5 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | [0, 17] | [0, 7] | **[0, 9]** | 5.0 -> **4.0** |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_11522` | `cbjj_hud` | [0, 11] | [0, 9] | **[0, 11]** | 1.0 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_21750` | `smoothcomp_pbjjf` | [0, 11] | [0, 9] | **[0, 11]** | 1.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud__M8m2YiHlGw_16194` | `ibjjf_hud` | [2, 7] | [5, 6] | **[5, 7]** | 2.0 -> **1.5** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_16980` | `smoothcomp_pbjjf` | [0, 7] | [0, 6] | **[0, 7]** | 0.5 -> **0.0** |
| REGRESSED | `fac_ibjjf_hud__M8m2YiHlGw_18442` | `ibjjf_hud` | [0, 5] | [0, 5] | [0, 6] | 0.0 -> 0.5 |

## Detailed Nested CV & Diagnostic Modes: Track 2 v5 (0.4792)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **2.118** | 0.829 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **2.118** | 0.829 | `noop_keep_base, wm_zero_side_veto` |
| 15% | 34 (15.7%) | **0.4630** | 0.4722 | 72.2% | 85.2% | 94.9% | 11 | **2.029** | 0.789 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 20% | 45 (20.8%) | **0.4630** | 0.4722 | 72.2% | 85.2% | 94.9% | 11 | **2.029** | 0.789 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 25% | 56 (25.9%) | **0.4583** | 0.4676 | 72.7% | 85.2% | 94.9% | 11 | **2.029** | 0.763 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 30% | 65 (30.1%) | **0.4491** | 0.4583 | 72.7% | 85.7% | 95.4% | 10 | **2.029** | 0.711 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 35% | 75 (34.7%) | **0.4444** | 0.4537 | 73.2% | 85.7% | 95.4% | 10 | **2.029** | 0.684 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 45% | 98 (45.4%) | **0.4421** | 0.4514 | 73.6% | 85.7% | 95.4% | 10 | **2.029** | 0.684 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 100% | 142 (65.7%) | **0.4352** | 0.4444 | 73.2% | 85.7% | 95.4% | 10 | **1.912** | 0.684 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **2.118** | 0.829 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **2.118** | 0.829 | `noop_keep_base, wm_zero_side_veto` |
| 15% | 35 (16.2%) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **2.118** | 0.829 | `noop_keep_base, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 20% | 44 (20.4%) | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **2.118** | 0.829 | `noop_keep_base, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 25% | 54 (25.0%) | **0.4653** | 0.4745 | 72.7% | 85.2% | 94.9% | 11 | **2.118** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 30% | 67 (31.0%) | **0.4514** | 0.4606 | 73.2% | 85.7% | 95.4% | 10 | **2.118** | 0.684 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 35% | 76 (35.2%) | **0.4514** | 0.4606 | 73.2% | 85.7% | 95.4% | 10 | **2.118** | 0.684 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 45% | 100 (46.3%) | **0.4398** | 0.4491 | 73.6% | 85.7% | 95.4% | 10 | **2.000** | 0.684 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 100% | 142 (65.7%) | **0.4421** | 0.4514 | 73.2% | 85.7% | 95.4% | 10 | **2.000** | 0.684 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |

### All-216 Diagnostic Per-Mode Comparison (Track 2 v5 (0.4792), 142 Cached)

| Mode | All-216 MAE | Cached-Only MAE | Exact % | >2 pt | `15+` MAE | `10-14` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.4792** | 0.6796 | 71.8% | 11 | **2.118** | 0.829 |
| `wm_direct_raw` | **0.6667** | 0.9648 | 64.8% | 19 | **2.824** | 1.040 |
| `wm_direct_sg` | **0.6759** | 0.9789 | 64.8% | 20 | **2.941** | 1.040 |
| `wm_ref_confirmed_only` | **0.6782** | 0.9824 | 64.8% | 19 | **2.971** | 1.040 |
| `wm_zero_side_veto` | **0.4722** | 0.6690 | 71.8% | 11 | **2.029** | 0.829 |
| `wm_refzoom_upgrade_only` | **0.4421** | 0.6232 | 73.2% | 10 | **2.000** | 0.684 |
| `wm_refzoom_upgrade_plus_veto` | **0.4352** | 0.6127 | 73.2% | 10 | **1.912** | 0.684 |
| `wm_refzoom_upgrade_veto_plus_cv_agree` | **0.4282** | 0.6021 | 73.6% | 10 | **1.912** | 0.684 |
| `wm_median_base_wm_carbon_or_neon` | **0.5764** | 0.8275 | 67.1% | 13 | **2.382** | 1.013 |
| `wm_corrob_cv_or_ref95_sg` | **0.4676** | 0.6620 | 72.2% | 12 | **1.971** | 0.776 |
| `wm_cluster_vote_fusion` | **0.6921** | 1.0035 | 63.4% | 19 | **2.706** | 1.040 |

### Improved vs Regressed (Track 2 v5 (0.4792), Best Nested LOVO)
- **Improved**: `9` | **Regressed**: `1`

| Direction | Match ID | Broadcast | GT | Base | **WM+Stack** | Err Base -> New |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | [4, 7] | [0, 5] | **[2, 7]** | 3.0 -> **1.0** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [16, 3] | **[16, 0]** | 4.0 -> **2.5** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_04298` | `ibjjf_hud` | [0, 14] | [0, 11] | **[0, 14]** | 1.5 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | [0, 17] | [0, 7] | **[0, 9]** | 5.0 -> **4.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | [0, 16] | [0, 6] | **[0, 8]** | 5.0 -> **4.0** |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_11522` | `cbjj_hud` | [0, 11] | [0, 9] | **[0, 11]** | 1.0 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_21750` | `smoothcomp_pbjjf` | [0, 11] | [0, 9] | **[0, 11]** | 1.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud__M8m2YiHlGw_16194` | `ibjjf_hud` | [2, 7] | [5, 6] | **[5, 7]** | 2.0 -> **1.5** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_16980` | `smoothcomp_pbjjf` | [0, 7] | [0, 6] | **[0, 7]** | 0.5 -> **0.0** |
| REGRESSED | `fac_ibjjf_hud__M8m2YiHlGw_18442` | `ibjjf_hud` | [0, 5] | [0, 5] | [0, 6] | 0.0 -> 0.5 |

## Detailed Nested CV & Diagnostic Modes: Base v7.1 v5 (0.5324)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | `noop_keep_base, wm_zero_side_veto` |
| 15% | 34 (15.7%) | **0.5162** | 0.5255 | 68.1% | 82.9% | 95.4% | 10 | **2.029** | 0.763 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 20% | 45 (20.8%) | **0.5069** | 0.5162 | 68.5% | 83.3% | 95.4% | 10 | **2.029** | 0.763 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 25% | 56 (25.9%) | **0.5023** | 0.5116 | 69.0% | 83.3% | 95.4% | 10 | **2.029** | 0.737 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 30% | 65 (30.1%) | **0.4931** | 0.5023 | 69.0% | 83.8% | 95.8% | 9 | **2.029** | 0.684 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 35% | 75 (34.7%) | **0.4884** | 0.4977 | 69.4% | 83.8% | 95.8% | 9 | **2.029** | 0.658 | `wm_refzoom_upgrade_plus_veto, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 45% | 98 (45.4%) | **0.4722** | 0.4815 | 70.8% | 84.7% | 95.8% | 9 | **2.029** | 0.658 | `wm_refzoom_upgrade_veto_plus_cv_agree` |
| 100% | 142 (65.7%) | **0.4606** | 0.4699 | 70.8% | 84.7% | 95.8% | 9 | **1.912** | 0.658 | `wm_refzoom_upgrade_veto_plus_cv_agree` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | `noop_keep_base, wm_zero_side_veto` |
| 15% | 35 (16.2%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | `noop_keep_base, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 20% | 44 (20.4%) | **0.5139** | 0.5231 | 68.5% | 83.3% | 95.4% | 10 | **2.118** | 0.763 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 25% | 54 (25.0%) | **0.5093** | 0.5185 | 69.0% | 83.3% | 95.4% | 10 | **2.118** | 0.737 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 30% | 67 (31.0%) | **0.4954** | 0.5046 | 69.4% | 83.8% | 95.8% | 9 | **2.118** | 0.658 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 35% | 76 (35.2%) | **0.4954** | 0.5046 | 69.4% | 83.8% | 95.8% | 9 | **2.118** | 0.658 | `wm_refzoom_upgrade_only, wm_refzoom_upgrade_veto_plus_cv_agree` |
| 45% | 100 (46.3%) | **0.4630** | 0.4722 | 70.8% | 84.7% | 95.8% | 9 | **1.912** | 0.658 | `wm_refzoom_upgrade_veto_plus_cv_agree` |
| 100% | 142 (65.7%) | **0.4606** | 0.4699 | 70.8% | 84.7% | 95.8% | 9 | **1.912** | 0.658 | `wm_refzoom_upgrade_veto_plus_cv_agree` |

### All-216 Diagnostic Per-Mode Comparison (Base v7.1 v5 (0.5324), 142 Cached)

| Mode | All-216 MAE | Cached-Only MAE | Exact % | >2 pt | `15+` MAE | `10-14` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.5324** | 0.7606 | 67.6% | 10 | **2.118** | 0.803 |
| `wm_direct_raw` | **0.6667** | 0.9648 | 64.8% | 19 | **2.824** | 1.040 |
| `wm_direct_sg` | **0.6759** | 0.9789 | 64.8% | 20 | **2.941** | 1.040 |
| `wm_ref_confirmed_only` | **0.6782** | 0.9824 | 64.8% | 19 | **2.971** | 1.040 |
| `wm_zero_side_veto` | **0.5255** | 0.7500 | 67.6% | 10 | **2.029** | 0.803 |
| `wm_refzoom_upgrade_only` | **0.4815** | 0.6831 | 69.9% | 9 | **2.000** | 0.658 |
| `wm_refzoom_upgrade_plus_veto` | **0.4745** | 0.6725 | 69.9% | 9 | **1.912** | 0.658 |
| `wm_refzoom_upgrade_veto_plus_cv_agree` | **0.4606** | 0.6514 | 70.8% | 9 | **1.912** | 0.658 |
| `wm_median_base_wm_carbon_or_neon` | **0.5972** | 0.8592 | 65.7% | 13 | **2.382** | 1.013 |
| `wm_corrob_cv_or_ref95_sg` | **0.5023** | 0.7148 | 69.4% | 11 | **1.971** | 0.750 |
| `wm_cluster_vote_fusion` | **0.6921** | 1.0035 | 63.4% | 19 | **2.706** | 1.040 |

### Improved vs Regressed (Base v7.1 v5 (0.5324), Best Nested LOVO)
- **Improved**: `12` | **Regressed**: `1`

| Direction | Match ID | Broadcast | GT | Base | **WM+Stack** | Err Base -> New |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | [4, 7] | [0, 5] | **[2, 7]** | 3.0 -> **1.0** |
| IMPROVED | `fac_ibjjf_hud__M8m2YiHlGw_16194` | `ibjjf_hud` | [2, 7] | [5, 6] | **[2, 7]** | 2.0 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_uS0oHo6GF2M_20742` | `smoothcomp_pbjjf` | [0, 9] | [0, 5] | **[0, 9]** | 2.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [16, 3] | **[16, 0]** | 4.0 -> **2.5** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_02900` | `cbjj_hud` | [0, 2] | [0, 5] | **[0, 2]** | 1.5 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_04298` | `ibjjf_hud` | [0, 14] | [0, 11] | **[0, 14]** | 1.5 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | [0, 17] | [0, 7] | **[0, 9]** | 5.0 -> **4.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | [0, 16] | [0, 6] | **[0, 8]** | 5.0 -> **4.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_08748` | `cbjj_hud` | [0, 2] | [0, 0] | **[0, 2]** | 1.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_11522` | `cbjj_hud` | [0, 11] | [0, 9] | **[0, 11]** | 1.0 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_21750` | `smoothcomp_pbjjf` | [0, 11] | [0, 9] | **[0, 11]** | 1.0 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_16980` | `smoothcomp_pbjjf` | [0, 7] | [0, 6] | **[0, 7]** | 0.5 -> **0.0** |
| REGRESSED | `fac_ibjjf_hud__M8m2YiHlGw_18442` | `ibjjf_hud` | [0, 5] | [0, 5] | [0, 6] | 0.0 -> 0.5 |
