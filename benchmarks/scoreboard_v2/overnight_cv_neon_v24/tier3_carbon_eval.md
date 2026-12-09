# RollMetrics Track A: Tier-3 `gemini-4-carbon` Forensic VAR Escalation (v2.4 Clean 216)

Generated UTC: `2026-12-09T15:32:55.615535+00:00`

## Tier-3 Carbon API Spend & Zero-Leakage Audit
- **Tier-3 Carbon calls cached**: `44` matches (target top-`44` zero-leakage causal priority queue).
- **Token usage**: `154,234` input, `443,624` output (`366,490` thought), mean latency `205.4s`.
- **Total Tier-3 spend**: **$4.6676** (`pricing.py` $1.50/$10.00) / **$7.1171** (conservative $3.00/$15.00; hard cap `$10.00`).
- **Mean Tier-3 cost per escalated match**: `$0.1061` (`$0.1618` cons.).
- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), temp MP4s and Gemini Files deleted in `finally:`, zero heldout access.

## Full Stack Progression Table (All 216 Clean v2.4 Calibration Matches)

| System | Tier-3 Esc | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure CV v5 ($0) | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 99.2% |
| Naive v5 0-0 Gate -> Neon Raw | 0.0% (0) | $0.0334 ($0.0512) | **0.7569** | 0.7708 | 0.00 | 1.00 | 2.00 | 3.50 | 62.0% | 75.5% | 91.7% | 98.5% |
| `caccf88` 2-Layer Rule Gate + State Graph (~75% LOVO) | 0.0% (0) | $0.0337 ($0.0516) | **0.7037** | 0.7176 | 0.00 | 1.00 | 2.00 | 3.12 | 62.5% | 77.8% | 93.1% | 98.5% |
| `3ed3e3c` Full Stack + Decision-1 (100% Neon+D1) | 0.0% (0) | $0.0411 ($0.0630) | **0.6528** | 0.6620 | 0.00 | 1.00 | 2.00 | 2.62 | 63.9% | 79.2% | 94.0% | 99.3% |
| **Full Stack + Tier-3 Carbon (LOVO 10%)** | 9.7% (21) | $0.0514 ($0.0787) | **0.6111** | 0.6204 | 0.00 | 1.00 | 2.00 | 2.12 | 63.9% | 80.1% | 94.9% | 99.3% |
| **Full Stack + Tier-3 Carbon (LOVO 15%)** | 15.7% (34) | $0.0574 ($0.0878) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 99.3% |
| **Full Stack + Tier-3 Carbon (LOVO 20%)** | 19.0% (41) | $0.0602 ($0.0921) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 99.3% |
| **Full Stack + Tier-3 Carbon (LOFO 10%)** | 11.6% (25) | $0.0522 ($0.0799) | **0.6111** | 0.6204 | 0.00 | 1.00 | 2.00 | 2.12 | 63.9% | 80.1% | 94.9% | 99.3% |
| **Full Stack + Tier-3 Carbon (LOFO 15%)** | 14.8% (32) | $0.0560 ($0.0857) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 99.3% |
| **Full Stack + Tier-3 Carbon (LOFO 20%)** | 19.4% (42) | $0.0617 ($0.0944) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 99.3% |

## 12-Fold Leave-One-Video-Out (LOVO by `video_id`)

### Tier-3 Escalation Pareto Table & Blowout (`15+` pts) Bucket MAE

| Tier-3 Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | p90 | p95 | `8-14` MAE | **`15+` Blowout MAE** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | $0.0411 ($0.0630) | **0.6528** | 0.6620 | 63.9% | 79.2% | 94.0% | 2.00 | 2.62 | 0.922 | **2.971** |
| Target 10% | 21 (9.7%) | $0.0514 ($0.0787) | **0.6111** | 0.6204 | 63.9% | 80.1% | 94.9% | 2.00 | 2.12 | 0.836 | **2.735** |
| Target 15% | 34 (15.7%) | $0.0574 ($0.0878) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 2.00 | 2.12 | 0.828 | **2.735** |
| Target 20% | 41 (19.0%) | $0.0602 ($0.0921) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 2.00 | 2.12 | 0.828 | **2.735** |

### Per-Broadcast Breakdown (Best Tier-3 `15%` vs `3ed3e3c` D1 Stack & Pure CV v5)

| Broadcast Family | N | v5 MAE | `3ed3e3c` D1 MAE | **+ Tier-3 Carbon MAE** | +T3 Exact % | +T3 <=1 pt | +T3 <=2 pts | +T3 p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.7456 | **0.6316** | 63.2% | 79.0% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8000 | **0.8182** | 54.5% | 78.2% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.7812 | **0.6979** | 60.4% | 77.1% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3036 | **0.3036** | 78.6% | 85.7% | 100.0% | 1.50 |

## 4-Fold Leave-One-Family-Out (LOFO by `hud_template`)

### Tier-3 Escalation Pareto Table & Blowout (`15+` pts) Bucket MAE

| Tier-3 Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | p90 | p95 | `8-14` MAE | **`15+` Blowout MAE** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | $0.0411 ($0.0630) | **0.6528** | 0.6620 | 63.9% | 79.2% | 94.0% | 2.00 | 2.62 | 0.922 | **2.971** |
| Target 10% | 25 (11.6%) | $0.0522 ($0.0799) | **0.6111** | 0.6204 | 63.9% | 80.1% | 94.9% | 2.00 | 2.12 | 0.836 | **2.735** |
| Target 15% | 32 (14.8%) | $0.0560 ($0.0857) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 2.00 | 2.12 | 0.828 | **2.735** |
| Target 20% | 42 (19.4%) | $0.0617 ($0.0944) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 2.00 | 2.12 | 0.828 | **2.735** |

### Per-Broadcast Breakdown (Best Tier-3 `15%` vs `3ed3e3c` D1 Stack & Pure CV v5)

| Broadcast Family | N | v5 MAE | `3ed3e3c` D1 MAE | **+ Tier-3 Carbon MAE** | +T3 Exact % | +T3 <=1 pt | +T3 <=2 pts | +T3 p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.7456 | **0.6316** | 63.2% | 79.0% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8000 | **0.8182** | 54.5% | 78.2% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.7812 | **0.6979** | 60.4% | 77.1% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3036 | **0.3036** | 78.6% | 85.7% | 100.0% | 1.50 |

### Tier-3 Fusion Mode Ablation (Diagnostic Across All Cached Matches on 216 Set)

| Fusion Mode | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | p90 | p95 | `15+` Blowout MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_d1` | **0.6528** | 0.6620 | 63.9% | 79.2% | 94.0% | 2.00 | 2.62 | **2.971** |
| `carbon_override_stack` | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 2.00 | 2.12 | **2.735** |
| `carbon_layer2a_stack` | **0.6412** | 0.6551 | 63.4% | 78.7% | 94.4% | 2.00 | 2.50 | **2.853** |
| `carbon_direct` | **0.6921** | 0.7060 | 62.0% | 77.3% | 93.5% | 2.00 | 3.50 | **2.794** |
| `carbon_ref_only` | **0.7060** | 0.7199 | 62.0% | 76.8% | 93.1% | 2.00 | 3.50 | **2.794** |
| `three_way_consensus` | **0.6921** | 0.7060 | 62.0% | 77.3% | 93.5% | 2.00 | 3.50 | **2.794** |
| `carbon_blowout_else_consensus` | **0.6921** | 0.7060 | 62.0% | 77.3% | 93.5% | 2.00 | 3.50 | **2.794** |

## Concrete Before/After on Blowout Outliers & Key Cases (12-Fold LOVO)

| Match ID | Broadcast | GT | Pure CV v5 | `3ed3e3c` D1 Stack | Carbon Raw | **+ Tier-3 Stack** | Err D1 -> +T3 | T3 Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [0, 5] | [0, 9] | [3, 9] | **[3, 9]** | 6.5 -> **5.0** | $0.1171 |
| `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674` | `smoothcomp_pbjjf` | [4, 20] | [4, 11] | [2, 13] | [4, 12] | **[4, 16]** | 4.5 -> **2.0** | $0.2690 |
| `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | [6, 12] | [3, 0] | [2, 3] | [2, 3] | **[2, 3]** | 6.5 -> **6.5** | $0.0732 |
| `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | [7, 0] | [13, 0] | [12, 0] | [14, 0] | **[12, 0]** | 2.5 -> **2.5** | $0.0272 |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | [0, 0] | [4, 0] | [5, 0] | [9, 0] | **[5, 0]** | 2.5 -> **2.5** | $0.0196 |

## Improved & Regressed Bouts Under Best Tier-3 Nested-OOF (12-Fold LOVO)

- **Improved**: `5` | **Regressed**: `2`

| Direction | Match ID | Broadcast | GT | `3ed3e3c` D1 | **+ Tier-3** | Err D1 -> +T3 |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_20772` | `cbjj_hud` | [10, 0] | [5, 4] | **[9, 0]** | 4.5 -> **0.5** |
| IMPROVED | `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674` | `smoothcomp_pbjjf` | [4, 20] | [2, 13] | **[4, 16]** | 4.5 -> **2.0** |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_00788` | `cbjj_hud` | [14, 0] | [18, 0] | **[14, 0]** | 2.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_08304` | `cbjj_hud` | [0, 13] | [0, 16] | **[0, 13]** | 1.5 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [0, 9] | **[3, 9]** | 6.5 -> **5.0** |
| REGRESSED | `fac_cbjj_hud_KferX2roQCo_07690` | `cbjj_hud` | [2, 10] | [2, 8] | [2, 6] | 1.0 -> 2.0 |
| REGRESSED | `fac_ibjjf_hud_1TXZKaNWtHE_13970` | `ibjjf_hud` | [10, 0] | [10, 0] | [8, 0] | 0.0 -> 1.0 |
