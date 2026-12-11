# Track 1: Full-Match 3-4fps Composite Referee-Zoom Chunked VAR (Cal v2.4 216)

Generated UTC: `2026-12-11T04:13:46.688433+00:00`

## Architecture, Safety & Spend Audit
- **Architecture**: Overlapping `45s` chunks (`stride=40s`, `5s` overlap = `100%` match coverage) rendered in `1280x512` Composite Split-Screen Referee-Zoom (Left `512x512` smooth EMA upward-biased referee zoom with center-zoom fallback when `ref_vis == 0`; Right `768x512` full masked mat) at `3 fps` (`4 fps` when chunk has `>= 2` CV raises or prolonged `>= 5s` raise) with `resolution="medium"` and `thinking_level="high"` on `gemini-4-neon`.
- **Cached Matches**: `27` matches (`233` total chunks, `58` at `4 fps`, `14` flex / `219` standard).
- **Exact Cumulative Spend (`pricing.py`)**: **$13.7836** across `27` completed matches (**$13.9781** incl. `$0.1945` from `5` partial chunks stopped cleanly at the `$13.75` circuit breaker, strictly `<= $14.00` cap; conservative: `$23.1565`), mean `$0.5105`/match, `$0.0592`/chunk.
- **Zero-Leakage & Cleanup**: Strictly `Cal v2.4 (216)` (`train_cal` only, ZERO Dec10 `heldout` access), 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:` blocks.

## Stage 1a Pilot: 10 Remaining > 2 pt Big Misses (Before -> After)

| Match ID | Broadcast | Dur | Chunks | GT | Base v7.1 | **FM Raw** | **FM Clean Seam** | **FM Corrob+Veto** | Err Base -> Corrob+Veto | Cost (USD) |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | ---: |
| `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | 266s | 7 (0@4f) | [6, 12] | [2, 3] | **[2, 7]** | **[2, 7]** | [2, 3] | 6.5 -> **6.5** | $0.4619 |
| `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | 614s | 15 (2@4f) | [21, 0] | [16, 3] | **[16, 0]** | **[16, 0]** | [16, 0] | 4.0 -> **2.5** | $0.8434 |
| `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | 420s | 11 (3@4f) | [0, 17] | [0, 7] | **[0, 7]** | **[0, 7]** | [0, 7] | 5.0 -> **5.0** | $0.4433 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | 204s | 5 (1@4f) | [0, 16] | [0, 6] | **[0, 10]** | **[0, 10]** | [0, 10] | 5.0 -> **3.0** | $0.4417 |
| `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | 486s | 12 (2@4f) | [0, 22] | [0, 14] | **[0, 17]** | **[0, 17]** | [0, 14] | 4.0 -> **4.0** | $0.4461 |
| `fac_ibjjf_hud_1TXZKaNWtHE_04450` | `ibjjf_hud` | 228s | 6 (3@4f) | [27, 0] | [20, 0] | **[20, 0]** | **[20, 0]** | [20, 0] | 3.5 -> **3.5** | $0.3260 |
| `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | 454s | 11 (3@4f) | [4, 7] | [0, 5] | **[2, 13]** | **[2, 13]** | [2, 9] | 3.0 -> **2.0** | $0.6374 |
| `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `ibjjf_hud` | 326s | 8 (1@4f) | [12, 0] | [6, 0] | **[6, 0]** | **[6, 0]** | [6, 0] | 3.0 -> **3.0** | $0.2517 |
| `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | 514s | 13 (1@4f) | [7, 0] | [12, 0] | **[17, 0]** | **[17, 0]** | [12, 0] | 2.5 -> **2.5** | $0.7664 |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | 182s | 5 (2@4f) | [0, 0] | [5, 0] | **[7, 0]** | **[7, 0]** | [5, 0] | 2.5 -> **2.5** | $0.6263 |

- **Pilot 10 Error Sum**: Base v7.1 `39.0` (MAE `3.900`) -> FM Raw **`36.5`** (MAE `3.650`), FM Clean Seam **`36.5`** (MAE `3.650`), FM Corrob+Veto **`34.5`** (MAE `3.450`) | Pilot 10 Cost: **`$5.2443`**.

## Full 216-Match Nested OOF Head-to-Head Summary

| Backbone & System | Esc % (N) | Mean MAE | Exact-Side | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v5 Backbone (Base v7.1) | Baseline (0% FM) | 0.0% (0) | **0.5324** | 0.5417 | 2.00 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | 0.403 |
| **v5 Backbone (Base v7.1) | + FullMatch 3-4fps (LOVO 12-Fold 10%)** | 10.2% (22) | **0.5324** | 0.5417 | 2.00 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | 0.403 |
| **v5 Backbone (Base v7.1) | + FullMatch 3-4fps (LOFO 4-Fold 10%)** | 9.7% (21) | **0.5324** | 0.5417 | 2.00 | 67.6% | 82.4% | 95.4% | 10 | **2.118** | 0.803 | 0.403 |
| v7 Backbone (Base v7.1) | Baseline (0% FM) | 0.0% (0) | **0.5440** | 0.5532 | 2.12 | 66.2% | 82.4% | 94.9% | 11 | **2.176** | 0.908 | 0.422 |
| **v7 Backbone (Base v7.1) | + FullMatch 3-4fps (LOVO 12-Fold 30%)** | 12.0% (26) | **0.5347** | 0.5440 | 2.00 | 66.2% | 81.9% | 95.4% | 10 | **2.059** | 0.882 | 0.435 |
| **v7 Backbone (Base v7.1) | + FullMatch 3-4fps (LOFO 4-Fold 25%)** | 12.0% (26) | **0.5347** | 0.5440 | 2.00 | 66.2% | 81.9% | 95.4% | 10 | **2.059** | 0.882 | 0.435 |

## Detailed Nested CV: v5 Backbone

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `fm_zero_side_veto, noop_keep_base` |
| 15% | 23 (10.6%) | **0.5394** | 0.5486 | 67.1% | 81.9% | 95.4% | 10 | 2.00 | **2.206** | 0.803 | 0.422 | `fm_combo_cv_corrob_capped_veto, fm_zero_side_veto, noop_keep_base` |
| 20% | 24 (11.1%) | **0.5394** | 0.5486 | 67.1% | 81.9% | 95.4% | 10 | 2.00 | **2.206** | 0.803 | 0.422 | `fm_combo_cv_corrob_capped_veto, fm_zero_side_veto, noop_keep_base` |
| 25% | 26 (12.0%) | **0.5486** | 0.5579 | 66.7% | 81.5% | 95.4% | 10 | 2.00 | **2.206** | 0.855 | 0.422 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_corrob_capped_veto, fm_zero_side_veto, noop_keep_base` |
| 30% | 26 (12.0%) | **0.5486** | 0.5579 | 66.7% | 81.5% | 95.4% | 10 | 2.00 | **2.206** | 0.855 | 0.422 | `fm_blowout_corrob_or_occluded_veto, fm_zero_side_veto, noop_keep_base` |
| 35% | 26 (12.0%) | **0.5486** | 0.5579 | 66.7% | 81.5% | 95.4% | 10 | 2.00 | **2.206** | 0.855 | 0.422 | `fm_blowout_corrob_or_occluded_veto, fm_zero_side_veto, noop_keep_base` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `noop_keep_base` |
| 10% | 21 (9.7%) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | 2.00 | **2.118** | 0.803 | 0.403 | `fm_zero_side_veto, noop_keep_base` |
| 15% | 23 (10.6%) | **0.5394** | 0.5486 | 67.1% | 81.9% | 95.4% | 10 | 2.00 | **2.206** | 0.803 | 0.422 | `fm_combo_cv_corrob_capped_veto, fm_zero_side_veto, noop_keep_base` |
| 20% | 24 (11.1%) | **0.5394** | 0.5486 | 67.1% | 81.9% | 95.4% | 10 | 2.00 | **2.206** | 0.803 | 0.422 | `fm_combo_cv_corrob_capped_veto, fm_zero_side_veto, noop_keep_base` |
| 25% | 26 (12.0%) | **0.5417** | 0.5509 | 66.7% | 81.5% | 95.8% | 9 | 2.00 | **2.118** | 0.829 | 0.422 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_corrob_capped_veto, fm_zero_side_veto, noop_keep_base` |
| 30% | 26 (12.0%) | **0.5417** | 0.5509 | 66.7% | 81.5% | 95.8% | 9 | 2.00 | **2.118** | 0.829 | 0.422 | `fm_blowout_corrob_or_occluded_veto, fm_zero_side_veto, noop_keep_base` |
| 35% | 26 (12.0%) | **0.5417** | 0.5509 | 66.7% | 81.5% | 95.8% | 9 | 2.00 | **2.118** | 0.829 | 0.422 | `fm_blowout_corrob_or_occluded_veto, fm_zero_side_veto, noop_keep_base` |

### All-216 Diagnostic Per-Mode Comparison (v5 Backbone, All 27 Cached Matches)

| Mode | Mean MAE | Exact-Side | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.5324** | 0.5417 | 10 | **2.118** | 0.803 | 0.403 |
| `fm_direct_raw` | **0.6134** | 0.6227 | 14 | **2.059** | 0.974 | 0.455 |
| `fm_direct_clean_seam` | **0.5972** | 0.6065 | 13 | **2.147** | 0.934 | 0.474 |
| `fm_direct_sg` | **0.6019** | 0.6111 | 13 | **2.206** | 0.934 | 0.474 |
| `fm_zero_side_veto` | **0.5255** | 0.5347 | 10 | **2.029** | 0.803 | 0.403 |
| `fm_combo_cv_corrob_capped` | **0.5255** | 0.5347 | 9 | **2.088** | 0.776 | 0.396 |
| `fm_combo_cv_corrob_capped_veto` | **0.5185** | 0.5278 | 9 | **2.000** | 0.776 | 0.396 |
| `fm_combo_cv_or_partner_capped_veto` | **0.5255** | 0.5347 | 9 | **1.912** | 0.829 | 0.396 |
| `fm_blowout_corrob_or_occluded_veto` | **0.5162** | 0.5255 | 9 | **1.794** | 0.829 | 0.396 |
| `fm_layer2a_sg` | **0.6134** | 0.6227 | 13 | **2.412** | 0.934 | 0.493 |
| `fm_union_with_base_90` | **0.5671** | 0.5764 | 10 | **2.059** | 0.882 | 0.403 |
| `fm_consensus_median_base_fm_neon` | **0.5856** | 0.5949 | 11 | **2.441** | 0.855 | 0.480 |

### Improved vs Regressed (v5 Backbone, Best Nested LOVO vs Base v7.1)
- **Improved**: `0` | **Regressed**: `0`

## Detailed Nested CV: v7 Backbone

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5440** | 0.5532 | 66.2% | 82.4% | 94.9% | 11 | 2.12 | **2.176** | 0.908 | 0.422 | `noop_keep_base` |
| 10% | 22 (10.2%) | **0.5532** | 0.5625 | 66.2% | 81.9% | 94.9% | 11 | 2.12 | **2.235** | 0.908 | 0.435 | `fm_combo_cv_or_partner_capped_veto, fm_zero_side_veto, noop_keep_base` |
| 15% | 23 (10.6%) | **0.5417** | 0.5509 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.147** | 0.882 | 0.435 | `fm_combo_cv_or_partner_capped_veto, fm_zero_side_veto` |
| 20% | 24 (11.1%) | **0.5417** | 0.5509 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.147** | 0.882 | 0.435 | `fm_combo_cv_or_partner_capped_veto, fm_zero_side_veto` |
| 25% | 26 (12.0%) | **0.5417** | 0.5509 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.147** | 0.882 | 0.435 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_or_partner_capped_veto, fm_zero_side_veto` |
| 30% | 26 (12.0%) | **0.5347** | 0.5440 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.059** | 0.882 | 0.435 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_or_partner_capped_veto` |
| 35% | 26 (12.0%) | **0.5347** | 0.5440 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.059** | 0.882 | 0.435 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_or_partner_capped_veto` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | **0.5440** | 0.5532 | 66.2% | 82.4% | 94.9% | 11 | 2.12 | **2.176** | 0.908 | 0.422 | `noop_keep_base` |
| 10% | 21 (9.7%) | **0.5417** | 0.5509 | 66.2% | 81.9% | 94.9% | 11 | 2.12 | **2.147** | 0.908 | 0.435 | `fm_combo_cv_or_partner_capped_veto, fm_zero_side_veto` |
| 15% | 23 (10.6%) | **0.5417** | 0.5509 | 66.2% | 81.9% | 94.9% | 11 | 2.12 | **2.147** | 0.908 | 0.435 | `fm_combo_cv_or_partner_capped_veto, fm_zero_side_veto` |
| 20% | 24 (11.1%) | **0.5417** | 0.5509 | 66.2% | 81.9% | 94.9% | 11 | 2.12 | **2.147** | 0.908 | 0.435 | `fm_combo_cv_or_partner_capped_veto, fm_zero_side_veto` |
| 25% | 26 (12.0%) | **0.5347** | 0.5440 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.059** | 0.882 | 0.435 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_or_partner_capped_veto` |
| 30% | 26 (12.0%) | **0.5347** | 0.5440 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.059** | 0.882 | 0.435 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_or_partner_capped_veto` |
| 35% | 26 (12.0%) | **0.5347** | 0.5440 | 66.2% | 81.9% | 95.4% | 10 | 2.00 | **2.059** | 0.882 | 0.435 | `fm_blowout_corrob_or_occluded_veto, fm_combo_cv_or_partner_capped_veto` |

### All-216 Diagnostic Per-Mode Comparison (v7 Backbone, All 27 Cached Matches)

| Mode | Mean MAE | Exact-Side | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.5440** | 0.5532 | 11 | **2.176** | 0.908 | 0.422 |
| `fm_direct_raw` | **0.6157** | 0.6250 | 15 | **2.059** | 1.053 | 0.461 |
| `fm_direct_clean_seam` | **0.5995** | 0.6088 | 14 | **2.147** | 1.013 | 0.480 |
| `fm_direct_sg` | **0.6042** | 0.6134 | 14 | **2.206** | 1.013 | 0.480 |
| `fm_zero_side_veto` | **0.5370** | 0.5463 | 11 | **2.088** | 0.908 | 0.422 |
| `fm_combo_cv_corrob_capped` | **0.5347** | 0.5440 | 10 | **2.118** | 0.882 | 0.409 |
| `fm_combo_cv_corrob_capped_veto` | **0.5278** | 0.5370 | 10 | **2.029** | 0.882 | 0.409 |
| `fm_combo_cv_or_partner_capped_veto` | **0.5255** | 0.5347 | 10 | **1.941** | 0.882 | 0.409 |
| `fm_blowout_corrob_or_occluded_veto` | **0.5162** | 0.5255 | 10 | **1.823** | 0.882 | 0.409 |
| `fm_layer2a_sg` | **0.6042** | 0.6134 | 13 | **2.265** | 1.013 | 0.487 |
| `fm_union_with_base_90` | **0.5741** | 0.5833 | 11 | **2.118** | 0.961 | 0.422 |
| `fm_consensus_median_base_fm_neon` | **0.5949** | 0.6042 | 12 | **2.471** | 0.961 | 0.493 |

### Improved vs Regressed (v7 Backbone, Best Nested LOVO vs Base v7.1)
- **Improved**: `3` | **Regressed**: `2`

| Direction | Match ID | Broadcast | Res | GT | Base v7.1 | **FM+Stack** | Err Base -> New |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | 1080p | [0, 22] | [0, 14] | **[0, 17]** | 4.0 -> **2.5** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | 1080p | [21, 0] | [16, 3] | **[16, 0]** | 4.0 -> **2.5** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | 1080p | [4, 7] | [0, 5] | **[2, 9]** | 3.0 -> **2.0** |
| REGRESSED | `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | 1080p | [7, 0] | [12, 0] | [14, 0] | 2.5 -> 3.5 |
| REGRESSED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_10800` | `smoothcomp_pbjjf` | 720p | [18, 0] | [17, 0] | [21, 0] | 0.5 -> 1.5 |
