# RollMetrics Multi-Chunk 2fps High-Resolution VAR (`chunked_var`) Report (v2.4 Clean 216)

Generated UTC: `2026-12-09T20:02:47.888087+00:00`

## Chunked VAR API Spend & Zero-Leakage Audit
- **Matches cached**: `22` (target top-`24` causal blowout priority queue).
- **Chunks processed**: `120` (`60s` windows, `50s` stride, `10s` overlap, `2 fps`, `<=720p`, `-an`), `28` seam duplicates removed.
- **Token usage**: `200,781` input, `407,600` output (`343,554` thought), mean match latency `174.9s`.
- **Total Chunked VAR spend**: **$2.5119** (`pricing.py` $1.50/$10.00) / **$3.8548** (conservative $3.00/$15.00; hard cap `$4.00`).
- **Mean cost per escalated match**: `$0.1142` (`$0.1752` cons.).
- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), locked Athlete A/B attire identity header across all chunks, temp MP4s and Gemini Files deleted in `finally:`, zero heldout access.

## Full Stack Progression Table (All 216 Clean v2.4 Calibration Matches)

| System | Chunked Esc | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure CV v5 ($0) | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 27 | 99.2% | **4.147** |
| `3ed3e3c` Full Stack + Decision-1 | 0.0% (0) | $0.0411 ($0.0630) | **0.6528** | 0.6620 | 0.00 | 1.00 | 2.00 | 2.62 | 63.9% | 79.2% | 94.0% | 13 | 99.3% | **2.971** |
| `d6a7da4` + Tier-3 Carbon (15% esc) | 0.0% (0) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 11 | 99.3% | **2.735** |
| **+ Chunked 2fps VAR (LOVO 5%)** | 5.6% (12) | $0.0634 ($0.0969) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| **+ Chunked 2fps VAR (LOVO 8%)** | 8.3% (18) | $0.0663 ($0.1014) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| **+ Chunked 2fps VAR (LOVO 10%)** | 9.7% (21) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| **+ Chunked 2fps VAR (LOVO 12%)** | 9.7% (21) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| **+ Chunked 2fps VAR (LOFO 5%)** | 5.1% (11) | $0.0628 ($0.0960) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| **+ Chunked 2fps VAR (LOFO 8%)** | 8.3% (18) | $0.0663 ($0.1014) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| **+ Chunked 2fps VAR (LOFO 10%)** | 9.7% (21) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| **+ Chunked 2fps VAR (LOFO 12%)** | 9.7% (21) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |

## 12-Fold Leave-One-Video-Out (LOVO by `video_id`)

| Chunked Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `8-14` MAE | **`15+` Blowout MAE** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.735** |
| Target 5% | 12 (5.6%) | $0.0634 ($0.0969) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |
| Target 8% | 18 (8.3%) | $0.0663 ($0.1014) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |
| Target 10% | 21 (9.7%) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |
| Target 12% | 21 (9.7%) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |

### Per-Broadcast Breakdown (Best Chunked Tier `5%` vs `d6a7da4` Tier-3)

| Broadcast Family | N | v5 MAE | `d6a7da4` T3 MAE | **+ Chunked VAR MAE** | Exact % | <=1 pt | <=2 pts | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.6316 | **0.6316** | 63.2% | 79.0% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8182 | **0.7727** | 54.5% | 78.2% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.6979 | **0.6771** | 62.5% | 77.1% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3036 | **0.3036** | 78.6% | 85.7% | 100.0% | 1.50 |

## 4-Fold Leave-One-Family-Out (LOFO by `hud_template`)

| Chunked Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `8-14` MAE | **`15+` Blowout MAE** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0 (0.0%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.735** |
| Target 5% | 11 (5.1%) | $0.0628 ($0.0960) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |
| Target 8% | 18 (8.3%) | $0.0663 ($0.1014) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |
| Target 10% | 21 (9.7%) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |
| Target 12% | 21 (9.7%) | $0.0675 ($0.1033) | **0.5926** | 0.6019 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | 0.828 | **2.529** |

### Per-Broadcast Breakdown (Best Chunked Tier `5%` vs `d6a7da4` Tier-3)

| Broadcast Family | N | v5 MAE | `d6a7da4` T3 MAE | **+ Chunked VAR MAE** | Exact % | <=1 pt | <=2 pts | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.6316 | **0.6316** | 63.2% | 79.0% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8182 | **0.7727** | 54.5% | 78.2% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.6979 | **0.6771** | 62.5% | 77.1% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3036 | **0.3036** | 78.6% | 85.7% | 100.0% | 1.50 |

### Diagnostic Chunked Fusion Mode Ablation (Across All Cached Matches on 216 Set)

| Fusion Mode | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `15+` Blowout MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_t3` | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.735** |
| `chunked_blowout_leader_union` | **0.5810** | 0.5903 | 64.8% | 80.1% | 94.9% | 11 | 2.12 | **2.382** |
| `chunked_union_with_t3` | **0.6250** | 0.6343 | 63.4% | 79.2% | 94.4% | 12 | 2.50 | **2.382** |
| `chunked_direct` | **0.6319** | 0.6458 | 63.9% | 79.6% | 93.5% | 14 | 2.62 | **2.500** |
| `chunked_ref_only` | **0.6273** | 0.6412 | 63.9% | 79.6% | 93.5% | 14 | 2.62 | **2.500** |
| `chunked_layer2a_sg` | **0.6412** | 0.6551 | 63.9% | 80.1% | 93.1% | 15 | 3.00 | **2.735** |
| `chunked_blowout_upgrade` | **0.6296** | 0.6389 | 63.9% | 80.1% | 94.0% | 13 | 2.62 | **2.588** |

## Before/After on All 11 Big Misses from `d6a7da4` (12-Fold LOVO)

| Match ID | Broadcast | GT | `d6a7da4` T3 | Chunked Raw | **+ Chunked Stack** | Err T3 -> +CVAR | Cost |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | [6, 12] | [2, 3] | n/a | **[2, 3]** | 6.5 -> **6.5** | not escalated |
| `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [12, 3] | [16, 3] | **[16, 3]** | 6.0 -> **4.0** | $0.1848 |
| `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | [0, 17] | [0, 7] | n/a | **[0, 7]** | 5.0 -> **5.0** | not escalated |
| `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [3, 9] | [3, 15] | **[3, 9]** | 5.0 -> **5.0** | $0.2403 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | [0, 16] | [0, 6] | n/a | **[0, 6]** | 5.0 -> **5.0** | not escalated |
| `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | [0, 22] | [0, 14] | [0, 14] | **[0, 14]** | 4.0 -> **4.0** | $0.3166 |
| `fac_ibjjf_hud_1TXZKaNWtHE_04450` | `ibjjf_hud` | [27, 0] | [20, 0] | [20, 0] | **[20, 0]** | 3.5 -> **3.5** | $0.1258 |
| `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | [4, 7] | [0, 5] | n/a | **[0, 5]** | 3.0 -> **3.0** | not escalated |
| `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `ibjjf_hud` | [12, 0] | [6, 0] | n/a | **[6, 0]** | 3.0 -> **3.0** | not escalated |
| `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | [7, 0] | [12, 0] | [13, 2] | **[12, 0]** | 2.5 -> **2.5** | $0.1690 |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | [0, 0] | [5, 0] | n/a | **[5, 0]** | 2.5 -> **2.5** | not escalated |

## Improved & Regressed Bouts Under Best Chunked Nested-OOF (12-Fold LOVO)

- **Improved**: `3` | **Regressed**: `0`

| Direction | Match ID | Broadcast | GT | `d6a7da4` T3 | **+ Chunked** | Err T3 -> +CVAR |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [12, 3] | **[16, 3]** | 6.0 -> **4.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_10800` | `smoothcomp_pbjjf` | [18, 0] | [16, 0] | **[18, 0]** | 1.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud__M8m2YiHlGw_00524` | `ibjjf_hud` | [0, 18] | [0, 16] | **[0, 19]** | 1.0 -> **0.5** |