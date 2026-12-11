# Dec10 v7.1 Intelligent Adaptive Sampling VAR Benchmark (Cal v2.4 216)

Generated UTC: `2026-12-11T01:17:51.999694+00:00`

## API Verification, Incremental Spend & Zero-Leakage Audit
- **8 fps API Verification**: `processing={"fps": 8.0, "content_layers": ["frames"]}` + `resolution="medium"` + `thinking_level="high"` on `gemini-4-neon` verified live on `SEQ03RpW5_I_19216` (`64` frames across `8.0s`, `6,191` input tokens = `96.7` tok/frame, `5,098` output / `4,766` thought tokens, `46.8s` latency, `$0.0603` pricing table).
- **Matches in v7.1 cache**: `50` (`41` incremental API calls: `25` at `8 fps`, `16` at `5 fps`, `9` zero-cost cache reuses).
- **Total Incremental Spend (incl. $0.0603 8fps probe)**: **$5.3372** (`pricing.py` table, hard cap `$5.00`) / **$8.6839** conservative.
- **Mean incremental cost per API call**: `$0.1287` (`pricing.py`), mean latency `191.9s`.
- **Zero-leakage guarantee**: Strictly `Cal v2.4 (216)` (`train_cal` only, zero Dec10 `heldout` access), 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:`, raw cache kept out of git.

## Head-to-Head Summary Table (All 216 Clean Cal v2.4 Matches)

| Backbone & System | Esc % (N) | Mean MAE | Exact-Side | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v5 Pure-CV Backbone (100% T2) | Prior T5 5fps (6w) | 19.0% (41) | **0.5440** | 0.5532 | 2.00 | 66.7% | 81.9% | 95.4% | 10 | **2.235** | 0.816 | 0.429 |
| **v5 Pure-CV Backbone (100% T2) | v7.1 Adaptive (LOVO 23%)** | 23.6% (51) | **0.5324** | 0.5417 | 2.00 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | 0.403 |
| **v5 Pure-CV Backbone (100% T2) | v7.1 Adaptive (LOFO 20%)** | 20.4% (44) | **0.5324** | 0.5417 | 2.00 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | 0.403 |
| v7 Pure-CV Backbone (100% T2) | Prior T5 5fps (6w) | 19.0% (41) | **0.5324** | 0.5417 | 2.12 | 66.2% | 83.3% | 94.9% | 11 | **2.176** | 0.842 | 0.383 |
| **v7 Pure-CV Backbone (100% T2) | v7.1 Adaptive (LOVO 25%)** | 22.7% (49) | **0.5347** | 0.5440 | 2.12 | 66.7% | 82.9% | 94.9% | 11 | **2.176** | 0.855 | 0.396 |
| **v7 Pure-CV Backbone (100% T2) | v7.1 Adaptive (LOFO 25%)** | 22.7% (49) | **0.5370** | 0.5463 | 2.12 | 66.2% | 82.9% | 94.9% | 11 | **2.176** | 0.868 | 0.396 |
| v7 Pure-CV Backbone (75% L1 Gate) | Prior T5 5fps (6w) | 19.0% (41) | **0.5440** | 0.5532 | 2.50 | 65.7% | 82.9% | 94.4% | 12 | **2.176** | 0.842 | 0.416 |
| **v7 Pure-CV Backbone (75% L1 Gate) | v7.1 Adaptive (LOVO 25%)** | 22.7% (49) | **0.5463** | 0.5556 | 2.50 | 66.2% | 82.4% | 94.4% | 12 | **2.176** | 0.855 | 0.429 |
| **v7 Pure-CV Backbone (75% L1 Gate) | v7.1 Adaptive (LOFO 25%)** | 22.2% (48) | **0.5486** | 0.5579 | 2.50 | 65.7% | 82.4% | 94.4% | 12 | **2.176** | 0.868 | 0.429 |

## Detailed Nested CV: v5 Backbone (100% T2)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.816 | 0.448 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.816 | 0.448 | `adaptive_uncapped_combo_union, noop_keep_base` |
| 15% | 33 (15.3%) | **0.5417** | 0.5509 | 66.7% | 81.9% | 95.4% | 10 | 2.00 | **2.118** | 0.816 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |
| 20% | 44 (20.4%) | **0.5394** | 0.5486 | 67.1% | 81.9% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |
| 23% | 51 (23.6%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |
| 25% | 52 (24.1%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.816 | 0.448 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.816 | 0.448 | `adaptive_uncapped_combo_union, noop_keep_base` |
| 15% | 35 (16.2%) | **0.5417** | 0.5509 | 66.7% | 81.9% | 95.4% | 10 | 2.00 | **2.118** | 0.816 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |
| 20% | 44 (20.4%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |
| 23% | 50 (23.1%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |
| 25% | 53 (24.5%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `adaptive_uncapped_combo_union, adaptive_uncapped_or_new_blowout_union` |

### Improved vs Regressed (v5 Backbone (100% T2), Best Nested LOVO vs Prior T5)
- **Improved**: `2` | **Regressed**: `0`

| Direction | Match ID | Broadcast | Res | GT | Prior T5 | **v7.1** | Err Prior -> v7.1 |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| IMPROVED | `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674` | `smoothcomp_pbjjf` | 720p | [4, 20] | [4, 16] | **[4, 20]** | 2.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_20772` | `cbjj_hud` | 1080p | [10, 0] | [9, 0] | **[10, 0]** | 0.5 -> **0.0** |

## Detailed Nested CV: v7 Backbone (100% T2)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5648** | 0.5741 | 64.8% | 81.5% | 94.4% | 12 | 2.50 | **2.265** | 0.947 | 0.455 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5532** | 0.5625 | 64.8% | 81.9% | 95.4% | 10 | 2.00 | **2.176** | 0.895 | 0.422 | `adaptive_direct_uncapped_blowout, adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 15% | 32 (14.8%) | **0.5532** | 0.5625 | 65.3% | 81.9% | 94.9% | 11 | 2.12 | **2.176** | 0.921 | 0.422 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 20% | 40 (18.5%) | **0.5532** | 0.5625 | 65.3% | 81.9% | 94.9% | 11 | 2.12 | **2.176** | 0.921 | 0.422 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 23% | 46 (21.3%) | **0.5440** | 0.5532 | 66.2% | 82.4% | 94.9% | 11 | 2.12 | **2.176** | 0.908 | 0.422 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 25% | 49 (22.7%) | **0.5347** | 0.5440 | 66.7% | 82.9% | 94.9% | 11 | 2.12 | **2.176** | 0.855 | 0.396 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5648** | 0.5741 | 64.8% | 81.5% | 94.4% | 12 | 2.50 | **2.265** | 0.947 | 0.455 | `noop_keep_base` |
| 10% | 21 (9.7%) | **0.5532** | 0.5625 | 65.3% | 81.9% | 94.9% | 11 | 2.12 | **2.176** | 0.921 | 0.422 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 15% | 34 (15.7%) | **0.5532** | 0.5625 | 65.3% | 81.9% | 94.9% | 11 | 2.12 | **2.176** | 0.921 | 0.422 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 20% | 42 (19.4%) | **0.5463** | 0.5556 | 65.7% | 82.4% | 94.9% | 11 | 2.12 | **2.176** | 0.921 | 0.422 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 23% | 47 (21.8%) | **0.5463** | 0.5556 | 65.7% | 82.4% | 94.9% | 11 | 2.12 | **2.176** | 0.921 | 0.422 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 25% | 49 (22.7%) | **0.5370** | 0.5463 | 66.2% | 82.9% | 94.9% | 11 | 2.12 | **2.176** | 0.868 | 0.396 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |

### Improved vs Regressed (v7 Backbone (100% T2), Best Nested LOVO vs Prior T5)
- **Improved**: `1` | **Regressed**: `1`

| Direction | Match ID | Broadcast | Res | GT | Prior T5 | **v7.1** | Err Prior -> v7.1 |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_20772` | `cbjj_hud` | 1080p | [10, 0] | [9, 0] | **[10, 0]** | 0.5 -> **0.0** |
| REGRESSED | `fac_smoothcomp_pbjjf_mZVCSUssuOI_06090` | `smoothcomp_pbjjf` | 720p | [10, 0] | [12, 0] | [14, 0] | 1.0 -> 2.0 |

## Detailed Nested CV: v7 Backbone (75% L1 Gate)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5764** | 0.5856 | 64.3% | 81.0% | 94.0% | 13 | 2.50 | **2.265** | 0.947 | 0.487 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5648** | 0.5741 | 64.3% | 81.5% | 94.9% | 11 | 2.12 | **2.176** | 0.895 | 0.455 | `adaptive_direct_uncapped_blowout, adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 15% | 32 (14.8%) | **0.5648** | 0.5741 | 64.8% | 81.5% | 94.4% | 12 | 2.50 | **2.176** | 0.921 | 0.455 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 20% | 40 (18.5%) | **0.5648** | 0.5741 | 64.8% | 81.5% | 94.4% | 12 | 2.50 | **2.176** | 0.921 | 0.455 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 23% | 46 (21.3%) | **0.5556** | 0.5648 | 65.7% | 81.9% | 94.4% | 12 | 2.50 | **2.176** | 0.908 | 0.455 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 25% | 49 (22.7%) | **0.5463** | 0.5556 | 66.2% | 82.4% | 94.4% | 12 | 2.50 | **2.176** | 0.855 | 0.429 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5764** | 0.5856 | 64.3% | 81.0% | 94.0% | 13 | 2.50 | **2.265** | 0.947 | 0.487 | `noop_keep_base` |
| 10% | 21 (9.7%) | **0.5648** | 0.5741 | 64.8% | 81.5% | 94.4% | 12 | 2.50 | **2.176** | 0.921 | 0.455 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 15% | 34 (15.7%) | **0.5648** | 0.5741 | 64.8% | 81.5% | 94.4% | 12 | 2.50 | **2.176** | 0.921 | 0.455 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 20% | 42 (19.4%) | **0.5579** | 0.5671 | 65.3% | 81.9% | 94.4% | 12 | 2.50 | **2.176** | 0.921 | 0.455 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 23% | 47 (21.8%) | **0.5579** | 0.5671 | 65.3% | 81.9% | 94.4% | 12 | 2.50 | **2.176** | 0.921 | 0.455 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |
| 25% | 48 (22.2%) | **0.5486** | 0.5579 | 65.7% | 82.4% | 94.4% | 12 | 2.50 | **2.176** | 0.868 | 0.429 | `adaptive_uncapped_or_new_blowout_union, highfps_dual_var_combo_rescue` |

### Improved vs Regressed (v7 Backbone (75% L1 Gate), Best Nested LOVO vs Prior T5)
- **Improved**: `1` | **Regressed**: `1`

| Direction | Match ID | Broadcast | Res | GT | Prior T5 | **v7.1** | Err Prior -> v7.1 |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_20772` | `cbjj_hud` | 1080p | [10, 0] | [9, 0] | **[10, 0]** | 0.5 -> **0.0** |
| REGRESSED | `fac_smoothcomp_pbjjf_mZVCSUssuOI_06090` | `smoothcomp_pbjjf` | 720p | [10, 0] | [12, 0] | [14, 0] | 1.0 -> 2.0 |
