# RollMetrics CV (v4 + fx2) + Gemini 4 Neon Agentic Video Hybrid Benchmark (v2.4 Clean 216)

Generated UTC: `2026-12-09T04:35:54.105970+00:00`

## Safety & Evaluation Guarantees
- **Zero Scoreboard Leakage**: 100% of uploaded videos come strictly from verified `gcs_masked_uri` (`masked_v2.mp4` or `masked.mp4`, `leakage_check_passed == True`) with audio stripped (`-an`) prior to Gemini Files upload.
- **Zero Heldout Access**: Strictly `split == "calibration"` (`v2.4` Gold `216` single-camera clean matches). Heldout split was never read.
- **Dual Tariff Cost Reporting**: Cost columns show `pricing.py` tariff (`$1.50/$10.00` per 1M input/output tokens) followed in parentheses by conservative `gemini_cloud.py` tariff (`$3.00/$15.00` per 1M tokens). The `$25.00` hard budget circuit breaker enforced the conservative ceiling.
- **Zero Disk / Remote File Bloat**: All temporary MP4s and Gemini Files API uploads were deleted in `finally:` blocks.

## Stage 1: 36-Match Stratified Calibration Pilot (9 per Broadcast Family)

| Mode | N | Mean MAE (Best) | Mean MAE (Exact Side) | Median | p75 | p90 | p95 | Exact (0.0) | <=1 pt | <=2 pts | Side Cons. | Mean Lat. | Mean $/Match (Cons.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mode A: Pure CV v4 ($0) | 36 | **0.972** | 0.972 | 0.00 | 1.00 | 2.50 | 3.25 | 55.6% | 77.8% | 86.1% | 100.0% | 0.5s | $0.0000 ($0.0000) |
| Mode B: Full-Match CV+Neon Agentic (`cv_student_veto`) | 36 | **0.722** | 0.722 | 0.00 | 1.00 | 1.75 | 2.25 | 69.4% | 77.8% | 94.4% | 100.0% | 90.1s | $0.0648 ($0.0992) |
|   - fusion `neon_raw` | 36 | **0.833** | 0.833 | 0.00 | 1.50 | 2.00 | 2.25 | 58.3% | 66.7% | 94.4% | 100.0% | 90.1s | $0.0648 ($0.0992) |
|   - fusion `ref_confirmed` | 36 | **0.750** | 0.750 | 0.00 | 1.50 | 2.00 | 2.25 | 63.9% | 69.4% | 94.4% | 100.0% | 90.1s | $0.0648 ($0.0992) |
|   - fusion `arm_enforced` | 36 | **0.833** | 0.833 | 0.00 | 1.50 | 2.00 | 2.25 | 58.3% | 66.7% | 94.4% | 100.0% | 90.1s | $0.0648 ($0.0992) |
|   - fusion `neon_verified` | 36 | **0.833** | 0.833 | 0.00 | 1.50 | 2.00 | 2.25 | 58.3% | 66.7% | 94.4% | 100.0% | 90.1s | $0.0648 ($0.0992) |
|   - fusion `prob_fusion` | 36 | **0.903** | 0.903 | 0.00 | 1.50 | 2.00 | 2.25 | 52.8% | 63.9% | 94.4% | 100.0% | 90.1s | $0.0648 ($0.0992) |
| Mode C: Targeted CV-Triggered Neon Clips (`cv_student_veto`) | 36 | **0.833** | 0.833 | 0.00 | 1.00 | 2.00 | 2.62 | 58.3% | 77.8% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `neon_raw` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `ref_confirmed` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `arm_enforced` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `neon_verified` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `prob_fusion` | 36 | **0.875** | 0.875 | 0.00 | 1.12 | 2.00 | 2.62 | 55.6% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |

### Per-Broadcast Breakdown (`mode_b_full_neon` / `cv_student_veto` vs Pure CV v4)

| Broadcast Family | N | CV v4 MAE | Hybrid MAE | CV Exact % | Hybrid Exact % | Hybrid <=1 pt | Hybrid <=2 pts | Hybrid p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 9 | 0.111 | **0.000** | 88.9% | **100.0%** | 100.0% | 100.0% | 0.00 |
| `ibjjf_hud` | 9 | 0.944 | **0.611** | 33.3% | **66.7%** | 77.8% | 88.9% | 1.80 |
| `smoothcomp_pbjjf` | 9 | 1.389 | **1.500** | 55.6% | **55.6%** | 77.8% | 88.9% | 3.20 |
| `smoothcomp_sauevents` | 9 | 1.444 | **0.778** | 44.4% | **55.6%** | 55.6% | 100.0% | 2.00 |

### Score Bucket Breakdown (`mode_b_full_neon` / `cv_student_veto`)

| GT Score Bucket | N | Mean MAE | Median | p90 | Exact % | <=1 pt | <=2 pts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low_0_2` | 12 | **0.083** | 0.00 | 0.00 | 91.7% | 100.0% | 100.0% |
| `mid_3_7` | 12 | **0.417** | 0.00 | 1.90 | 75.0% | 83.3% | 100.0% |
| `high_8p` | 12 | **1.667** | 1.25 | 2.85 | 41.7% | 50.0% | 83.3% |

### Mode D: Confidence-Gated Hybrid Cascade Pareto Curve (Out-of-Fold, `mode_b_full_neon`)

| Escalation Tier | Escalated N (%) | Mean MAE (Best) | Median | p90 | Exact % | <=1 pt | <=2 pts | Mean $/Match (Cons.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | **0.972** | 0.00 | 2.50 | 55.6% | 77.8% | 86.1% | $0.0000 ($0.0000) |
| Target 25% | 9 (25.0%) | **0.833** | 0.00 | 2.00 | 58.3% | 77.8% | 94.4% | $0.0214 ($0.0327) |
| Target 30% | 12 (33.3%) | **0.792** | 0.00 | 1.75 | 61.1% | 77.8% | 94.4% | $0.0306 ($0.0467) |
| Target 50% | 18 (50.0%) | **0.764** | 0.00 | 1.75 | 63.9% | 77.8% | 94.4% | $0.0401 ($0.0613) |
| Target 72% | 26 (72.2%) | **0.750** | 0.00 | 1.75 | 66.7% | 77.8% | 94.4% | $0.0517 ($0.0790) |
| Target 80% | 27 (75.0%) | **0.750** | 0.00 | 1.75 | 66.7% | 77.8% | 94.4% | $0.0531 ($0.0812) |
| Target 100% | 36 (100.0%) | **0.722** | 0.00 | 1.75 | 69.4% | 77.8% | 94.4% | $0.0648 ($0.0992) |

### Top Remaining Errors (`mode_b_full_neon` / `cv_student_veto`)

| Match ID | Broadcast | GT | CV v4 | Hybrid | Best Err | Exact-Side Err |
| --- | --- | --- | --- | --- | ---: | ---: |
| `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [0, 2] | [0, 2] | 10.0 | 10.0 |
| `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `ibjjf_hud` | [12, 0] | [6, 0] | [6, 0] | 3.0 | 3.0 |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_03756` | `smoothcomp_sauevents` | [0, 7] | [0, 3] | [0, 3] | 2.0 | 2.0 |
| `fac_smoothcomp_sauev_k7OEkJf1aVM_29026` | `smoothcomp_sauevents` | [0, 6] | [0, 2] | [0, 2] | 2.0 | 2.0 |
| `fac_ibjjf_hud_xrGlt61mQpU_04298` | `ibjjf_hud` | [0, 14] | [0, 10] | [0, 11] | 1.5 | 1.5 |
| `fac_smoothcomp_pbjjf_uS0oHo6GF2M_29454` | `smoothcomp_pbjjf` | [8, 2] | [7, 2] | [11, 2] | 1.5 | 1.5 |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_01770` | `smoothcomp_sauevents` | [10, 9] | [6, 8] | [7, 9] | 1.5 | 1.5 |
| `fac_smoothcomp_sauev_k7OEkJf1aVM_23360` | `smoothcomp_sauevents` | [0, 10] | [2, 7] | [0, 7] | 1.5 | 1.5 |
| `fac_ibjjf_hud_1TXZKaNWtHE_13590` | `ibjjf_hud` | [9, 0] | [9, 2] | [9, 2] | 1.0 | 1.0 |
| `fac_smoothcomp_pbjjf_mZVCSUssuOI_26518` | `smoothcomp_pbjjf` | [2, 3] | [0, 3] | [0, 3] | 1.0 | 1.0 |

## Stage 2: Full 216 Clean v2.4 Calibration Evaluation

| Mode | N | Mean MAE (Best) | Mean MAE (Exact Side) | Median | p75 | p90 | p95 | Exact (0.0) | <=1 pt | <=2 pts | Side Cons. | Mean Lat. | Mean $/Match (Cons.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mode A: Pure CV v4 ($0) | 216 | **0.935** | 0.949 | 0.00 | 1.12 | 3.00 | 3.62 | 53.7% | 75.0% | 85.2% | 99.2% | 0.5s | $0.0000 ($0.0000) |
| Mode B: Full-Match CV+Neon Agentic (`prob_fusion`) | 216 | **0.768** | 0.782 | 0.00 | 1.00 | 2.00 | 3.50 | 59.3% | 75.5% | 92.6% | 98.6% | 157.4s | $0.0411 ($0.0629) |
|   - fusion `neon_raw` | 216 | **0.771** | 0.785 | 0.00 | 1.00 | 2.00 | 3.50 | 60.2% | 75.5% | 92.1% | 98.6% | 157.4s | $0.0411 ($0.0629) |
|   - fusion `ref_confirmed` | 216 | **0.803** | 0.808 | 0.00 | 1.50 | 2.00 | 4.00 | 60.2% | 74.5% | 91.2% | 99.3% | 157.4s | $0.0411 ($0.0629) |
|   - fusion `cv_student_veto` | 216 | **0.831** | 0.831 | 0.00 | 1.12 | 2.00 | 4.00 | 59.3% | 75.0% | 90.3% | 100.0% | 157.4s | $0.0411 ($0.0629) |
|   - fusion `arm_enforced` | 216 | **0.771** | 0.785 | 0.00 | 1.00 | 2.00 | 3.50 | 60.2% | 75.5% | 92.1% | 98.6% | 157.4s | $0.0411 ($0.0629) |
|   - fusion `neon_verified` | 216 | **0.771** | 0.785 | 0.00 | 1.00 | 2.00 | 3.50 | 60.2% | 75.5% | 92.1% | 98.6% | 157.4s | $0.0411 ($0.0629) |
| Mode C: Targeted CV-Triggered Neon Clips (`cv_student_veto`) | 36 | **0.833** | 0.833 | 0.00 | 1.00 | 2.00 | 2.62 | 58.3% | 77.8% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `neon_raw` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `ref_confirmed` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `arm_enforced` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `neon_verified` | 36 | **0.847** | 0.847 | 0.00 | 1.12 | 2.00 | 2.62 | 58.3% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |
|   - fusion `prob_fusion` | 36 | **0.875** | 0.875 | 0.00 | 1.12 | 2.00 | 2.62 | 55.6% | 75.0% | 91.7% | 100.0% | 56.6s | $0.0493 ($0.0760) |

### Per-Broadcast Breakdown (`mode_b_full_neon` / `prob_fusion` vs Pure CV v4)

| Broadcast Family | N | CV v4 MAE | Hybrid MAE | CV Exact % | Hybrid Exact % | Hybrid <=1 pt | Hybrid <=2 pts | Hybrid p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.851 | **0.833** | 54.4% | **61.4%** | 75.4% | 87.7% | 3.20 |
| `ibjjf_hud` | 55 | 1.182 | **1.000** | 49.1% | **47.3%** | 70.9% | 90.9% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.188 | **0.927** | 45.8% | **50.0%** | 70.8% | 93.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.562 | **0.339** | 64.3% | **76.8%** | 83.9% | 98.2% | 1.50 |

### Score Bucket Breakdown (`mode_b_full_neon` / `prob_fusion`)

| GT Score Bucket | N | Mean MAE | Median | p90 | Exact % | <=1 pt | <=2 pts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `low_0_2` | 93 | **0.333** | 0.00 | 1.00 | 80.7% | 91.4% | 95.7% |
| `mid_3_7` | 48 | **0.500** | 0.00 | 2.00 | 64.6% | 83.3% | 97.9% |
| `high_8p` | 75 | **1.480** | 1.00 | 3.80 | 29.3% | 50.7% | 85.3% |

### Mode D: Confidence-Gated Hybrid Cascade Pareto Curve (Out-of-Fold, `mode_b_full_neon`)

| Escalation Tier | Escalated N (%) | Mean MAE (Best) | Median | p90 | Exact % | <=1 pt | <=2 pts | Mean $/Match (Cons.) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | **0.935** | 0.00 | 3.00 | 53.7% | 75.0% | 85.2% | $0.0000 ($0.0000) |
| Target 25% | 55 (25.5%) | **0.845** | 0.00 | 2.25 | 57.4% | 74.5% | 89.8% | $0.0146 ($0.0224) |
| Target 30% | 65 (30.1%) | **0.829** | 0.00 | 2.25 | 58.3% | 74.5% | 89.8% | $0.0166 ($0.0254) |
| Target 50% | 111 (51.4%) | **0.808** | 0.00 | 2.00 | 59.3% | 73.6% | 90.7% | $0.0251 ($0.0384) |
| Target 72% | 155 (71.8%) | **0.775** | 0.00 | 2.00 | 60.2% | 75.0% | 91.7% | $0.0333 ($0.0509) |
| Target 80% | 173 (80.1%) | **0.755** | 0.00 | 2.00 | 61.1% | 75.5% | 92.1% | $0.0367 ($0.0561) |
| Target 100% | 216 (100.0%) | **0.768** | 0.00 | 2.00 | 59.3% | 75.5% | 92.6% | $0.0411 ($0.0629) |

### Top Remaining Errors (`mode_b_full_neon` / `prob_fusion`)

| Match ID | Broadcast | GT | CV v4 | Hybrid | Best Err | Exact-Side Err |
| --- | --- | --- | --- | --- | ---: | ---: |
| `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | [6, 12] | [2, 0] | [2, 3] | 6.5 | 6.5 |
| `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [0, 2] | [0, 9] | 6.5 | 6.5 |
| `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [11, 3] | [12, 3] | 6.0 | 6.0 |
| `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | [0, 17] | [0, 6] | [0, 7] | 5.0 | 5.0 |
| `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674` | `smoothcomp_pbjjf` | [4, 20] | [4, 11] | [2, 12] | 5.0 | 5.0 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | [0, 16] | [0, 7] | [0, 6] | 5.0 | 5.0 |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | [0, 0] | [3, 0] | [9, 0] | 4.5 | 4.5 |
| `fac_cbjj_hud_XYDpt34co0U_20772` | `cbjj_hud` | [10, 0] | [6, 0] | [5, 4] | 4.5 | 4.5 |
| `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | [0, 22] | [0, 10] | [0, 14] | 4.0 | 4.0 |
| `fac_ibjjf_hud_1TXZKaNWtHE_03988` | `ibjjf_hud` | [0, 2] | [0, 2] | [0, 10] | 4.0 | 4.0 |

## Total API Spend Summary (All Cached Calls)
- Calls cached across modes: `252` (Mode B: `216`, Mode B v2: `0`, Mode C: `36`)
- Total input tokens: `667,823`, output tokens: `1,412,810`, thought tokens: `1,205,156`
- Total USD (`pricing.py` $1.50/$10.00): **$10.6503**
- Total USD (`gemini_cloud.py` conservative $3.00/$15.00): **$16.3287**
