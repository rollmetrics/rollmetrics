# RollMetrics Overnight Track C: Causal Tier-4 2fps Chunked VAR Report (v2.4 Clean 216)

Generated UTC: `2026-12-10T04:01:15.810662+00:00`

## Spend, Cache Coverage & Zero-Leakage Audit
- **New overnight batch spend**: **$4.0464** (`pricing.py`) / **$6.2213** conservative (hard cap `$6.00`, `171` new chunk calls).
- **Total `cache/chunked_var/` coverage**: `43` matches cached (`285` 60s 2fps overlapping chunks, `44` seam duplicates removed).
- **Cumulative `chunked_var` spend across all `43` cached matches**: **$6.4984** (`pricing.py`) / **$9.9808** conservative (mean `$0.1511`/match).
- **Oracle ceiling across {v5, Neon, D1, Tier-3 Carbon, Tier-4 Chunked VAR}**: **`0.4213` MAE** (`74.1%` exact, `8` >2pt misses).
- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), locked Athlete A/B attire identity header across all chunks, temp MP4s and Gemini Files deleted in `finally:`, zero heldout access.

## Full Stack Progression Table (All 216 Clean v2.4 Calibration Matches)

| System | Tier-4 Esc | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure CV v5 ($0) | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 27 | 99.2% | **4.147** |
| `3ed3e3c` Full Stack + Decision-1 | 0.0% (0) | $0.0411 ($0.0630) | **0.6528** | 0.6620 | 0.00 | 1.00 | 2.00 | 2.62 | 63.9% | 79.2% | 94.0% | 13 | 99.3% | **2.971** |
| `d6a7da4` + Tier-3 Carbon (15% esc) | 0.0% (0) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 11 | 99.3% | **2.735** |
| **+ Tier-4 Causal VAR (LOVO 5%)** | 5.6% (12) | $0.0664 ($0.1016) | **0.5903** | 0.5995 | 0.00 | 1.00 | 2.00 | 2.12 | 65.3% | 80.1% | 94.9% | 11 | 99.3% | **2.500** |
| **+ Tier-4 Causal VAR (LOVO 10%)** | 10.2% (22) | $0.0722 ($0.1106) | **0.5764** | 0.5856 | 0.00 | 1.00 | 2.00 | 2.12 | 65.3% | 80.1% | 94.9% | 11 | 99.3% | **2.324** |
| **+ Tier-4 Causal VAR (LOVO 15%)** | 15.3% (33) | $0.0800 ($0.1226) | **0.5671** | 0.5764 | 0.00 | 1.00 | 2.00 | 2.12 | 65.7% | 80.6% | 94.9% | 11 | 99.3% | **2.324** |
| **+ Tier-4 Causal VAR (LOVO 20%)** | 18.5% (40) | $0.0862 ($0.1320) | **0.5671** | 0.5764 | 0.00 | 1.00 | 2.00 | 2.12 | 65.7% | 80.6% | 94.9% | 11 | 99.3% | **2.324** |
| **+ Tier-4 Causal VAR (LOVO 25%)** | 19.4% (42) | $0.0870 ($0.1333) | **0.5579** | 0.5671 | 0.00 | 1.00 | 2.00 | 2.12 | 66.2% | 81.0% | 94.9% | 11 | 99.3% | **2.324** |
| **+ Tier-4 Causal VAR (LOFO 5%)** | 5.6% (12) | $0.0664 ($0.1016) | **0.5903** | 0.5995 | 0.00 | 1.00 | 2.00 | 2.12 | 65.3% | 80.1% | 94.9% | 11 | 99.3% | **2.500** |
| **+ Tier-4 Causal VAR (LOFO 10%)** | 11.1% (24) | $0.0730 ($0.1118) | **0.5764** | 0.5856 | 0.00 | 1.00 | 2.00 | 2.12 | 65.3% | 80.1% | 94.9% | 11 | 99.3% | **2.324** |
| **+ Tier-4 Causal VAR (LOFO 15%)** | 16.7% (36) | $0.0818 ($0.1253) | **0.5671** | 0.5764 | 0.00 | 1.00 | 2.00 | 2.12 | 65.7% | 80.6% | 94.9% | 11 | 99.3% | **2.324** |
| **+ Tier-4 Causal VAR (LOFO 20%)** | 18.1% (39) | $0.0845 ($0.1294) | **0.5671** | 0.5764 | 0.00 | 1.00 | 2.00 | 2.12 | 65.7% | 80.6% | 94.9% | 11 | 99.3% | **2.324** |
| **+ Tier-4 Causal VAR (LOFO 25%)** | 19.0% (41) | $0.0865 ($0.1325) | **0.5579** | 0.5671 | 0.00 | 1.00 | 2.00 | 2.12 | 66.2% | 81.0% | 94.9% | 11 | 99.3% | **2.324** |

## 12-Fold Leave-One-Video-Out (LOVO by `video_id`)

| Tier-4 Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `8-14` MAE | **`15+` Blowout MAE** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.735** |
| Target 5% | 12 (5.6%) | $0.0664 ($0.1016) | **0.5903** | 0.5995 | 65.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.500** |
| Target 10% | 22 (10.2%) | $0.0722 ($0.1106) | **0.5764** | 0.5856 | 65.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.324** |
| Target 15% | 33 (15.3%) | $0.0800 ($0.1226) | **0.5671** | 0.5764 | 65.7% | 80.6% | 94.9% | 11 | 2.12 | 0.793 | **2.324** |
| Target 20% | 40 (18.5%) | $0.0862 ($0.1320) | **0.5671** | 0.5764 | 65.7% | 80.6% | 94.9% | 11 | 2.12 | 0.793 | **2.324** |
| Target 25% | 42 (19.4%) | $0.0870 ($0.1333) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | 0.759 | **2.324** |

### Per-Broadcast Breakdown (Best Tier-4 `25%` vs `d6a7da4` Tier-3)

| Broadcast Family | N | v5 MAE | `d6a7da4` T3 MAE | **+ Tier-4 VAR MAE** | Exact % | <=1 pt | <=2 pts | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.6316 | **0.5965** | 64.9% | 80.7% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8182 | **0.7545** | 56.4% | 78.2% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.6979 | **0.5833** | 64.6% | 79.2% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3036 | **0.3036** | 78.6% | 85.7% | 100.0% | 1.50 |

## 4-Fold Leave-One-Family-Out (LOFO by `hud_template`)

| Tier-4 Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `8-14` MAE | **`15+` Blowout MAE** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.735** |
| Target 5% | 12 (5.6%) | $0.0664 ($0.1016) | **0.5903** | 0.5995 | 65.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.500** |
| Target 10% | 24 (11.1%) | $0.0730 ($0.1118) | **0.5764** | 0.5856 | 65.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.324** |
| Target 15% | 36 (16.7%) | $0.0818 ($0.1253) | **0.5671** | 0.5764 | 65.7% | 80.6% | 94.9% | 11 | 2.12 | 0.793 | **2.324** |
| Target 20% | 39 (18.1%) | $0.0845 ($0.1294) | **0.5671** | 0.5764 | 65.7% | 80.6% | 94.9% | 11 | 2.12 | 0.793 | **2.324** |
| Target 25% | 41 (19.0%) | $0.0865 ($0.1325) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | 0.759 | **2.324** |

### Per-Broadcast Breakdown (Best Tier-4 `25%` vs `d6a7da4` Tier-3)

| Broadcast Family | N | v5 MAE | `d6a7da4` T3 MAE | **+ Tier-4 VAR MAE** | Exact % | <=1 pt | <=2 pts | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.6316 | **0.5965** | 64.9% | 80.7% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8182 | **0.7545** | 56.4% | 78.2% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.6979 | **0.5833** | 64.6% | 79.2% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3036 | **0.3036** | 78.6% | 85.7% | 100.0% | 1.50 |

### Diagnostic Tier-4 Fusion Mode Ablation (All Cached Chunked Matches on 216 Set)

| Fusion Mode | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `15+` Blowout MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_t3` | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.735** |
| `chunked_leader_or_cv_corroborated_union` | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** |
| `chunked_blowout_leader_union` | **0.5764** | 0.5856 | 65.3% | 80.1% | 94.9% | 11 | 2.12 | **2.324** |
| `chunked_leader_or_occluded_union` | **0.5856** | 0.5949 | 65.3% | 79.6% | 94.4% | 12 | 2.50 | **2.324** |
| `chunked_hi_conf_union_95` | **0.6250** | 0.6343 | 64.3% | 79.2% | 93.5% | 14 | 2.50 | **2.529** |
| `chunked_union_with_t3` | **0.6713** | 0.6898 | 63.0% | 78.7% | 92.6% | 16 | 2.62 | **2.559** |
| `chunked_direct` | **0.7014** | 0.7153 | 63.4% | 79.6% | 91.2% | 19 | 3.50 | **2.706** |
| `chunked_ref_only` | **0.7106** | 0.7338 | 63.0% | 78.7% | 91.2% | 19 | 3.50 | **2.882** |
| `chunked_layer2a_sg` | **0.6944** | 0.7083 | 63.0% | 80.1% | 91.2% | 19 | 3.50 | **2.971** |
| `chunked_blowout_upgrade` | **0.6690** | 0.6782 | 64.3% | 80.1% | 92.1% | 17 | 3.12 | **2.794** |

## Before/After on All 11 Big Misses from `d6a7da4` (12-Fold LOVO Best Tier)

| Match ID | Broadcast | GT | `d6a7da4` T3 | Chunked Raw | **+ Tier-4 Stack** | Err T3 -> +T4 | Cost |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | [6, 12] | [2, 3] | [2, 3] | **[2, 3]** | 6.5 -> **6.5** | $0.0990 |
| `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [12, 3] | [16, 3] | **[16, 3]** | 6.0 -> **4.0** | $0.1848 |
| `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | [0, 17] | [0, 7] | n/a | **[0, 7]** | 5.0 -> **5.0** | not escalated |
| `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [3, 9] | [3, 15] | **[3, 14]** | 5.0 -> **2.5** | $0.2403 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | [0, 16] | [0, 6] | n/a | **[0, 6]** | 5.0 -> **5.0** | not escalated |
| `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | [0, 22] | [0, 14] | [0, 14] | **[0, 14]** | 4.0 -> **4.0** | $0.3166 |
| `fac_ibjjf_hud_1TXZKaNWtHE_04450` | `ibjjf_hud` | [27, 0] | [20, 0] | [20, 0] | **[20, 0]** | 3.5 -> **3.5** | $0.1258 |
| `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | [4, 7] | [0, 5] | n/a | **[0, 5]** | 3.0 -> **3.0** | not escalated |
| `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `ibjjf_hud` | [12, 0] | [6, 0] | n/a | **[6, 0]** | 3.0 -> **3.0** | not escalated |
| `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | [7, 0] | [12, 0] | [13, 2] | **[12, 0]** | 2.5 -> **2.5** | $0.1690 |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | [0, 0] | [5, 0] | [5, 0] | **[5, 0]** | 2.5 -> **2.5** | $0.1621 |

## Improved & Regressed Bouts Under Best Tier-4 Nested-OOF (12-Fold LOVO)

- **Improved**: `7` | **Regressed**: `0`

| Direction | Match ID | Broadcast | GT | `d6a7da4` T3 | **+ Tier-4** | Err T3 -> +T4 |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [3, 9] | **[3, 14]** | 5.0 -> **2.5** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_07690` | `cbjj_hud` | [2, 10] | [2, 6] | **[2, 10]** | 2.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [12, 3] | **[16, 3]** | 6.0 -> **4.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_12812` | `smoothcomp_pbjjf` | [10, 0] | [6, 0] | **[10, 0]** | 2.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud__M8m2YiHlGw_03726` | `ibjjf_hud` | [0, 15] | [0, 13] | **[0, 15]** | 1.0 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_10800` | `smoothcomp_pbjjf` | [18, 0] | [16, 0] | **[18, 0]** | 1.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud__M8m2YiHlGw_00524` | `ibjjf_hud` | [0, 18] | [0, 16] | **[0, 19]** | 1.0 -> **0.5** |