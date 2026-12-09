# RollMetrics 2-Layer v5 + Gemini 4 Neon Router & Event-Level Arbitrator (v2.4 Clean 216)

Generated UTC: `2026-12-09T12:25:31.278209+00:00` | API Spend for this evaluation: **$0.00** (100% cached outputs).

## Executive Summary & Baselines (All 216 Clean v2.4 Calibration Matches)

| System | Escalation | $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure CV v5 ($0) | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 99.2% |
| Neon Mode B Raw (100%) | 100.0% (216) | $0.0411 ($0.0629) | **0.7708** | 0.7847 | 0.00 | 1.00 | 2.00 | 3.50 | 60.2% | 75.5% | 92.1% | 98.6% |
| Naive v5 0-0 Gate -> Neon Raw | 73.6% (159) | $0.0334 ($0.0512) | **0.7569** | 0.7708 | 0.00 | 1.00 | 2.00 | 3.50 | 62.0% | 75.5% | 91.7% | 98.5% |
| Layer 2A Nested-OOF Event Arbitrator + IBJJF State Graph (100%) | 100.0% (216) | $0.0411 ($0.0629) | **0.7130** | 0.7269 | 0.00 | 1.00 | 2.00 | 3.12 | 61.1% | 77.8% | 93.5% | 98.6% |
| Layer 2A Nested-OOF Event Arbitrator (No State Graph, 100%) | 100.0% (216) | $0.0411 ($0.0629) | **0.7222** | 0.7361 | 0.00 | 1.00 | 2.00 | 3.50 | 60.6% | 77.3% | 93.5% | 98.6% |
| Layer 2C Bernoulli IBJJF L1-Median Marginal (100%) | 100.0% (216) | $0.0411 ($0.0629) | **0.7477** | 0.7616 | 0.00 | 1.00 | 2.00 | 3.50 | 58.3% | 77.8% | 93.1% | 98.6% |
| Layer 2B Post-Call OOF Ridge Fallback (LOVO) | 100.0% (216) | $0.0411 ($0.0629) | **0.7616** | 0.7801 | 0.00 | 1.00 | 2.00 | 3.50 | 59.7% | 75.9% | 91.7% | 98.5% |
| **2-Layer Rule Gate + L2A + State Graph (LOVO ~75%)** | 74.5% (161) | $0.0337 ($0.0516) | **0.7037** | 0.7176 | 0.00 | 1.00 | 2.00 | 3.12 | 62.5% | 77.8% | 93.1% | 98.5% |
| **2-Layer Rule Gate + L2A + State Graph (LOFO ~75%)** | 73.1% (158) | $0.0332 ($0.0508) | **0.7083** | 0.7222 | 0.00 | 1.00 | 2.00 | 3.12 | 62.5% | 77.8% | 92.6% | 98.5% |
| Oracle Best-of-(v5, Neon Raw) [Upper Bound] | Oracle | $0.0137 ($0.0209) | **0.5023** | 0.5208 | 0.00 | 0.50 | 2.00 | 2.00 | 71.3% | 84.7% | 95.4% | 98.6% |

## Whole-Match IBJJF State-Machine Constraints & Follow-Up `gemini-decision-1` Veto Slot

- **Whole-Match State Graph (`SoftIBJJFStateGraph`)**: Enforcing single-cluster referee re-signal collapse (`< 3.0s` inside one `fx2` raise cluster with one `v5` transition) and unagreed back-to-back pin/pass re-score suppression (`<= 25s` without opponent reversal, `PAROU`, or sustained standing/guard/scramble reset) suppressed `3` false events across 216 bouts (`2` single-cluster splits including `KferX2roQCo_19220`, `1` unagreed duplicate guard passes without reset), improving 100%-escalation MAE from `0.7222` to **`0.7130`**.
- **Targeted `gemini-decision-1` (`$0.0002`/clip) Veto Slot (Follow-Up)**: After Layer 2A + State Graph arbitration, `76` disputed events remain across the 216 bouts (`68` `neon_only` + `8` `v5_rescue`, averaging `0.35` clips/bout). Routing ONLY those short `[-4s, +4s]` masked dispute clips through calibrated `gemini-decision-1` (`yes/no` referee-signal verification) would add only **`$0.00007`/match** (`~$0.015` across all 216 matches) while targeting the remaining unagreed false positives without ever re-running full-match Neon.

## 12-Fold Leave-One-Video-Out (LOVO by `video_id`)

### Layer 1 Router Comparison (All Feeding Nested-OOF Layer 2A Event Arbitrator)

| Layer 1 Router | ~30% Esc MAE | ~50% Esc MAE | ~65% Esc MAE | ~75% Esc MAE | ~75% Exact % | ~75% <=2 pts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Interpretable Rule Gate (v5-conf + post_gap + dur + 0-0 gate)** | 0.7870 | 0.7292 | 0.7060 | **0.7037** | 62.5% | 93.1% |
| OOF L2 Ridge (17 features, alpha=100) | 0.8310 | 0.8125 | 0.8171 | **0.7685** | 56.5% | 92.6% |
| OOF L2 Weighted Logistic (17 features, l2=30) | 0.8356 | 0.7708 | 0.7431 | **0.7384** | 58.8% | 93.1% |
| OOF Depth-2 Regression Tree (min_leaf=18) | 0.7894 | 0.8009 | 0.7847 | **0.7546** | 57.9% | 91.7% |

### Full Pareto Table: Winning 2-Layer Rule Gate + Nested-OOF L2A Event Arbitrator

| Target Tier | Escalation | $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 99.2% |
| Target 25% | 24.5% (53) | $0.0138 ($0.0211) | **0.7917** | 0.8056 | 0.00 | 1.00 | 2.25 | 3.50 | 57.4% | 78.2% | 89.8% | 98.5% |
| Target 30% | 29.2% (63) | $0.0157 ($0.0239) | **0.7870** | 0.8009 | 0.00 | 1.00 | 2.25 | 3.62 | 58.3% | 78.2% | 89.8% | 98.5% |
| Target 50% | 49.5% (107) | $0.0247 ($0.0377) | **0.7292** | 0.7431 | 0.00 | 1.00 | 2.00 | 3.12 | 60.2% | 78.2% | 91.7% | 98.5% |
| Target 65% | 65.3% (141) | $0.0308 ($0.0471) | **0.7060** | 0.7199 | 0.00 | 1.00 | 2.00 | 3.00 | 62.0% | 77.8% | 93.1% | 98.5% |
| Target 75% | 74.5% (161) | $0.0337 ($0.0516) | **0.7037** | 0.7176 | 0.00 | 1.00 | 2.00 | 3.12 | 62.5% | 77.8% | 93.1% | 98.5% |
| Target 85% | 84.3% (182) | $0.0383 ($0.0585) | **0.7130** | 0.7269 | 0.00 | 1.00 | 2.00 | 3.12 | 61.6% | 77.8% | 93.1% | 98.5% |
| Target 100% | 100.0% (216) | $0.0411 ($0.0629) | **0.7130** | 0.7269 | 0.00 | 1.00 | 2.00 | 3.12 | 61.1% | 77.8% | 93.5% | 98.6% |

### Per-Broadcast Breakdown at ~75% Escalation vs Pure CV v5

| Broadcast Family | N | v5 MAE | 2-Layer MAE | v5 Exact % | 2-Layer Exact % | 2-Layer <=1 pt | 2-Layer <=2 pts | 2-Layer p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | **0.8246** | 54.4% | **61.4%** | 73.7% | 87.7% | 2.70 |
| `ibjjf_hud` | 55 | 1.0545 | **0.8364** | 52.7% | **54.5%** | 76.4% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | **0.8750** | 52.1% | **54.2%** | 75.0% | 91.7% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | **0.3036** | 62.5% | **78.6%** | 85.7% | 100.0% | 1.50 |

## 4-Fold Leave-One-Family-Out (LOFO by `hud_template`)

### Layer 1 Router Comparison (All Feeding Nested-OOF Layer 2A Event Arbitrator)

| Layer 1 Router | ~30% Esc MAE | ~50% Esc MAE | ~65% Esc MAE | ~75% Esc MAE | ~75% Exact % | ~75% <=2 pts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Interpretable Rule Gate (v5-conf + post_gap + dur + 0-0 gate)** | 0.7870 | 0.7292 | 0.7106 | **0.7083** | 62.5% | 92.6% |
| OOF L2 Ridge (17 features, alpha=100) | 0.8403 | 0.8218 | 0.8241 | **0.7917** | 55.6% | 92.1% |
| OOF L2 Weighted Logistic (17 features, l2=30) | 0.8519 | 0.7940 | 0.7894 | **0.7616** | 56.5% | 93.1% |
| OOF Depth-2 Regression Tree (min_leaf=18) | 0.8472 | 0.8218 | 0.8287 | **0.8287** | 54.6% | 90.3% |

### Full Pareto Table: Winning 2-Layer Rule Gate + Nested-OOF L2A Event Arbitrator

| Target Tier | Escalation | $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 99.2% |
| Target 25% | 26.4% (57) | $0.0147 ($0.0224) | **0.8009** | 0.8148 | 0.00 | 1.00 | 2.50 | 3.62 | 57.4% | 78.2% | 89.3% | 98.5% |
| Target 30% | 29.2% (63) | $0.0157 ($0.0239) | **0.7870** | 0.8009 | 0.00 | 1.00 | 2.25 | 3.62 | 58.3% | 78.2% | 89.8% | 98.5% |
| Target 50% | 49.5% (107) | $0.0247 ($0.0378) | **0.7292** | 0.7431 | 0.00 | 1.00 | 2.00 | 3.12 | 60.2% | 78.2% | 91.7% | 98.5% |
| Target 65% | 63.9% (138) | $0.0304 ($0.0465) | **0.7106** | 0.7245 | 0.00 | 1.00 | 2.00 | 3.00 | 61.6% | 77.8% | 93.1% | 98.5% |
| Target 75% | 73.1% (158) | $0.0332 ($0.0508) | **0.7083** | 0.7222 | 0.00 | 1.00 | 2.00 | 3.12 | 62.5% | 77.8% | 92.6% | 98.5% |
| Target 85% | 84.7% (183) | $0.0385 ($0.0589) | **0.7176** | 0.7315 | 0.00 | 1.00 | 2.00 | 3.12 | 61.1% | 77.8% | 93.1% | 98.5% |
| Target 100% | 100.0% (216) | $0.0411 ($0.0629) | **0.7130** | 0.7269 | 0.00 | 1.00 | 2.00 | 3.12 | 61.1% | 77.8% | 93.5% | 98.6% |

### Per-Broadcast Breakdown at ~75% Escalation vs Pure CV v5

| Broadcast Family | N | v5 MAE | 2-Layer MAE | v5 Exact % | 2-Layer Exact % | 2-Layer <=1 pt | 2-Layer <=2 pts | 2-Layer p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | **0.8246** | 54.4% | **61.4%** | 73.7% | 87.7% | 2.70 |
| `ibjjf_hud` | 55 | 1.0545 | **0.8364** | 52.7% | **54.5%** | 76.4% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | **0.8750** | 52.1% | **54.2%** | 75.0% | 91.7% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | **0.3214** | 62.5% | **78.6%** | 85.7% | 98.2% | 1.50 |

## Concrete Before/After Examples on Key Benchmark Cases (12-Fold LOVO)

| Match ID | Broadcast | GT | Pure CV v5 | Neon Raw | 2-Layer Router (LOVO ~75%) | Err v5 -> Neon -> 2-Layer | Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fac_ibjjf_hud_1TXZKaNWtHE_03988` | `ibjjf_hud` | [0, 2] | [0, 2] | [0, 10] | **[0, 2]** | 0.0 -> 4.0 -> **0.0** | L2 vetoed 2 low-fx2 Neon FP |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | [0, 0] | [4, 0] | [9, 0] | **[9, 0]** | 2.0 -> 4.5 -> **4.5** | L2 kept Neon (1 agreed, 2 Neon-only) |
| `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09524` | `smoothcomp_pbjjf` | [14, 0] | [14, 0] | [7, 0] | **[14, 0]** | 0.0 -> 3.5 -> **0.0** | L2 rescued 2 high-conf v5; L2 student val override (1) |
| `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | [7, 0] | [13, 0] | [14, 0] | **[12, 0]** | 3.0 -> 3.5 -> **2.5** | IBJJF SG collapsed 1 single-cluster split |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_20586` | `smoothcomp_pbjjf` | [11, 2] | [6, 0] | [11, 2] | **[11, 2]** | 3.5 -> 0.0 -> **0.0** | L2 kept Neon (2 agreed, 2 Neon-only) |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_19452` | `smoothcomp_sauevents` | [11, 4] | [4, 4] | [11, 4] | **[11, 4]** | 3.5 -> 0.0 -> **0.0** | L2 kept Neon (4 agreed, 2 Neon-only) |

## Additional Top Protected & Rescued Bouts (12-Fold LOVO)

| Match ID | Broadcast | GT | Pure CV v5 | Neon Raw | 2-Layer Router | Err v5 -> Neon -> 2-Layer | Mechanism |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fac_ibjjf_hud_1TXZKaNWtHE_06754` | `ibjjf_hud` | [17, 0] | [8, 0] | [14, 0] | **[14, 0]** | 4.5 -> 1.5 -> **1.5** | L2 kept Neon (2 agreed, 2 Neon-only) |
| `fac_ibjjf_hud_1TXZKaNWtHE_13970` | `ibjjf_hud` | [10, 0] | [2, 0] | [12, 0] | **[12, 0]** | 4.0 -> 1.0 -> **1.0** | L2 kept Neon (1 agreed, 3 Neon-only) |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_08298` | `smoothcomp_pbjjf` | [2, 6] | [2, 0] | [2, 6] | **[2, 6]** | 3.0 -> 0.0 -> **0.0** | L2 kept Neon (1 agreed, 2 Neon-only) |
| `fac_cbjj_hud_XYDpt34co0U_05300` | `cbjj_hud` | [0, 13] | [0, 8] | [0, 13] | **[0, 13]** | 2.5 -> 0.0 -> **0.0** | L2 kept Neon (2 agreed, 2 Neon-only) |
| `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | [0, 22] | [0, 10] | [0, 14] | **[0, 14]** | 6.0 -> 4.0 -> **4.0** | L2 kept Neon (4 agreed, 1 Neon-only) |
| `fac_ibjjf_hud_1TXZKaNWtHE_06172` | `ibjjf_hud` | [0, 0] | [0, 0] | [4, 0] | **[0, 0]** | 0.0 -> 2.0 -> **0.0** | L1 skipped Neon ($0, kept clean v5) |
| `fac_ibjjf_hud__M8m2YiHlGw_04122` | `ibjjf_hud` | [0, 12] | [0, 8] | [0, 12] | **[0, 12]** | 2.0 -> 0.0 -> **0.0** | L2 kept Neon (3 agreed, 0 Neon-only) |
| `fac_ibjjf_hud__M8m2YiHlGw_12104` | `ibjjf_hud` | [0, 11] | [0, 11] | [0, 7] | **[0, 11]** | 0.0 -> 2.0 -> **0.0** | L2 rescued 1 high-conf v5 |
| `fac_ibjjf_hud_xrGlt61mQpU_03152` | `ibjjf_hud` | [2, 0] | [2, 4] | [2, 0] | **[2, 0]** | 2.0 -> 0.0 -> **0.0** | L2 kept Neon (1 agreed, 0 Neon-only) |
| `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | [3, 19] | [0, 5] | [0, 9] | **[0, 9]** | 8.5 -> 6.5 -> **6.5** | L2 kept Neon (2 agreed, 1 Neon-only) |
