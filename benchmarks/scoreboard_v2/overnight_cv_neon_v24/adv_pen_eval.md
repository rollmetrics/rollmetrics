# RollMetrics Track B: Complete IBJJF `PTS / ADV / PEN` + Tie-Break Winner Benchmark (v2.4 Clean 216)

Generated UTC: `2026-12-09T15:42:56.927326+00:00`

## Dataset & API Spend Audit
- **Dataset**: `knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl` (`216` Clean `v2.4` calibration matches; zero heldout access).
- **Advantages prevalence**: `115 / 216` (`53.2%`), `208` total events.
- **Penalties prevalence**: `35 / 216` (`16.2%`), `56` total events.
- **Points-tied matches decided by ADV/PEN**: `36 / 216` (`16.7%`; `18` non-submission).
- **Total `gemini-decision-1` bursts verified**: `990` across `201` matches (safety-blocked: `1`).
- **Total `gemini-decision-1` input tokens**: `2,077,144` | **Total actual spend**: **$0.20772** (`$0.00021`/burst, `$0.00096`/match across 216 bouts; hard cap `$0.75`).
- **Mean latency per burst**: `1332 ms` | **Zero-leakage**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), temp MP4s unlinked in `finally:`.

## 1. Advantages Benchmark (All 216 Clean v2.4 Matches)

| System | API $/Match | Best MAE | Exact-Side MAE | Median | p90 | Exact % | <=1 % | Side Cons. | Pred/GT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero Baseline | $0.00000 | **0.4815** | 0.4815 | 0.50 | 1.50 | 46.8% | 89.3% | 100.0% | 0/208 |
| Pure-CV `v5` Heuristic Baseline | $0.00000 | **0.7130** | 0.7546 | 0.50 | 1.50 | 34.3% | 81.9% | 85.9% | 468/208 |
| **Pure-CV Poisson-Binomial (12-Fold LOVO)** | $0.00000 | **0.3704** | 0.3889 | 0.25 | 1.00 | 50.0% | 96.3% | 91.7% | 132/208 |
| **Pure-CV Poisson-Binomial (4-Fold LOFO)** | $0.00000 | **0.3796** | 0.3981 | 0.00 | 1.00 | 50.5% | 94.9% | 90.5% | 130/208 |
| `gemini-decision-1` Only (12-Fold LOVO) | $0.00096 | **0.4051** | 0.4468 | 0.50 | 1.00 | 46.3% | 93.1% | 76.9% | 117/208 |
| **Pure-CV + Decision-1 Hybrid (12-Fold LOVO)** | $0.00096 | **0.3356** | 0.3495 | 0.00 | 1.00 | 52.8% | 95.4% | 94.8% | 149/208 |
| **Pure-CV + Decision-1 Hybrid (4-Fold LOFO)** | $0.00096 | **0.3449** | 0.3588 | 0.00 | 1.00 | 52.3% | 95.4% | 94.6% | 151/208 |
| Hybrid + IBJJF Penalty Cascade (12-Fold LOVO) | $0.00096 | **0.3356** | 0.3495 | 0.00 | 1.00 | 52.8% | 95.4% | 94.8% | 149/208 |
| Hybrid + IBJJF Penalty Cascade (4-Fold LOFO) | $0.00096 | **0.3449** | 0.3588 | 0.00 | 1.00 | 52.3% | 95.4% | 94.6% | 151/208 |

## 2. Penalties Benchmark (All 216 Clean v2.4 Matches)

| System | API $/Match | Best MAE | Exact-Side MAE | Median | p90 | Exact % | <=1 % | Side Cons. | Pred/GT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero Baseline | $0.00000 | **0.1296** | 0.1296 | 0.00 | 0.50 | 83.8% | 98.6% | 100.0% | 0/56 |
| Pure-CV `v5` Heuristic Baseline | $0.00000 | **0.1250** | 0.1250 | 0.00 | 0.50 | 81.0% | 99.1% | 100.0% | 50/56 |
| **Pure-CV Poisson-Binomial (12-Fold LOVO)** | $0.00000 | **0.1134** | 0.1134 | 0.00 | 0.50 | 85.2% | 99.1% | 100.0% | 23/56 |
| **Pure-CV Poisson-Binomial (4-Fold LOFO)** | $0.00000 | **0.1111** | 0.1111 | 0.00 | 0.50 | 85.7% | 99.1% | 100.0% | 24/56 |
| `gemini-decision-1` Only (12-Fold LOVO) | $0.00096 | **0.1227** | 0.1227 | 0.00 | 0.50 | 83.8% | 98.6% | 100.0% | 17/56 |
| **Pure-CV + Decision-1 Hybrid (12-Fold LOVO)** | $0.00096 | **0.1088** | 0.1088 | 0.00 | 0.50 | 85.7% | 99.1% | 100.0% | 21/56 |
| **Pure-CV + Decision-1 Hybrid (4-Fold LOFO)** | $0.00096 | **0.1088** | 0.1088 | 0.00 | 0.50 | 85.7% | 99.1% | 100.0% | 23/56 |

## 3. Unified Complete IBJJF `PTS / ADV / PEN` Scorecard (216 Clean Matches)

| Dimension | System (12-Fold LOVO) | Best MAE | Exact-Side MAE | Median | Exact % | <=1 % | 4-Fold LOFO Best MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Points** | `3ed3e3c` L2A + SG + Decision-1 Veto | **0.6644** | 0.6736 | 0.00 | 63.9% | 79.2% | **0.6759** |
| **Advantages** | Pure-CV Poisson-Binomial (`$0.00`) | **0.3704** | 0.3889 | 0.25 | 50.0% | 96.3% | **0.3796** |
| **Advantages** | Pure-CV + Decision-1 Hybrid | **0.3356** | 0.3495 | 0.00 | 52.8% | 95.4% | **0.3449** |
| **Penalties** | Pure-CV Poisson-Binomial (`$0.00`) | **0.1134** | 0.1134 | 0.00 | 85.2% | 99.1% | **0.1111** |
| **Penalties** | Pure-CV + Decision-1 Hybrid | **0.1088** | 0.1088 | 0.00 | 85.7% | 99.1% | **0.1088** |

## 4. Deterministic IBJJF Tie-Break Winner Accuracy (`PTS -> ADV -> Fewer PEN`)

| System | Non-Sub Score-Decided (n=84) Exact / Best | Points-Tied ADV/PEN-Decided All (n=36) Exact / Best | Points-Tied Non-Sub (n=18) Exact / Best | All Scoreboard-Leader (n=182) Exact / Best |
| --- | ---: | ---: | ---: | ---: |
| Pure-CV `v5` Pts + `v5` Adv/Pen (`$0`) | **90.5%** / 91.7% (76/84) | **77.8%** / 80.6% (28/36) | **88.9%** / 88.9% (16/18) | **90.1%** / 91.8% (164/182) |
| Pure-CV `v5` Pts + New Pure-CV Adv/Pen (`$0`, Posterior Tie-Break, LOVO) | **92.9%** / 92.9% (78/84) | **83.3%** / 80.6% (30/36) | **94.4%** / 94.4% (17/18) | **91.8%** / 91.8% (167/182) |
| `3ed3e3c` Pts Only (ADV=0, PEN=0, LOVO) | **73.8%** / 73.8% (62/84) | **8.3%** / 8.3% (3/36) | **5.6%** / 5.6% (1/18) | **77.5%** / 78.0% (141/182) |
| `3ed3e3c` Pts + `v5` Heuristic Adv/Pen (LOVO) | **92.9%** / 94.0% (78/84) | **72.2%** / 75.0% (26/36) | **83.3%** / 83.3% (15/18) | **91.8%** / 93.4% (167/182) |
| `3ed3e3c` Pts + New Pure-CV Adv/Pen (`+$0`, Integer Tie-Break, LOVO) | **86.9%** / 86.9% (73/84) | **52.8%** / 50.0% (19/36) | **61.1%** / 61.1% (11/18) | **86.8%** / 86.8% (158/182) |
| **`3ed3e3c` Pts + New Pure-CV Adv/Pen (`+$0`, Bayesian Posterior Tie-Break, LOVO)** | **94.0%** / 94.0% (79/84) | **80.6%** / 77.8% (29/36) | **88.9%** / 88.9% (16/18) | **93.4%** / 93.4% (170/182) |
| `3ed3e3c` Pts + Decision-1 Hybrid Adv/Pen (Integer Tie-Break, LOVO) | **91.7%** / 91.7% (77/84) | **55.6%** / 52.8% (20/36) | **77.8%** / 77.8% (14/18) | **87.9%** / 87.9% (160/182) |
| **`3ed3e3c` Pts + Decision-1 Hybrid Adv/Pen (Bayesian Posterior Tie-Break, LOVO)** | **92.9%** / 92.9% (78/84) | **77.8%** / 75.0% (28/36) | **83.3%** / 83.3% (15/18) | **92.9%** / 92.9% (169/182) |
| **`3ed3e3c` Pts + Decision-1 Hybrid Adv/Pen (Bayesian Posterior Tie-Break, LOFO)** | **94.0%** / 94.0% (79/84) | **80.6%** / 80.6% (29/36) | **88.9%** / 88.9% (16/18) | **93.4%** / 94.0% (170/182) |

## 5. Per-Broadcast Breakdown (12-Fold LOVO Hybrid Adv & Pen)

| Broadcast Family | N | Adv v5 MAE | Adv Pure-CV MAE | **Adv Hybrid MAE** | Adv Hybrid Exact | Pen v5 MAE | Pen Pure-CV MAE | **Pen Hybrid MAE** | Pen Hybrid Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 1.1228 | 0.4386 | **0.4298** | 40.4% | 0.1228 | 0.1579 | **0.1754** | 79.0% |
| `ibjjf_hud` | 55 | 0.7818 | 0.3273 | **0.3000** | 58.2% | 0.0818 | 0.0545 | **0.0636** | 90.9% |
| `smoothcomp_pbjjf` | 48 | 0.3958 | 0.2812 | **0.1979** | 66.7% | 0.1146 | 0.1146 | **0.0938** | 89.6% |
| `smoothcomp_sauevents` | 56 | 0.5000 | 0.4196 | **0.3929** | 48.2% | 0.1786 | 0.1250 | **0.0982** | 83.9% |
