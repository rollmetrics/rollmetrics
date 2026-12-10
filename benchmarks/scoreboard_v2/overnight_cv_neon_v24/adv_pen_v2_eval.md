# RollMetrics Track B v2: `a518b42` + 153 `train_v1` + Tier-4 Points (`0.5926`) Evaluation

Generated UTC: `2026-12-10T03:06:19.114251+00:00`

## Corpus & Zero-Leakage Audit (`$0.00` New Gemini API Spend)
- **Calibration evaluation set**: `216` Clean `v2.4` calibration matches across `12` videos & `4` broadcast families (zero heldout access).
- **Expanded training set (`train_v1`)**: `153` adult HD matches across `35` disjoint streams (`0` match_id overlap, `0` video_id overlap with calibration; `136` Adv events, `20` Pen events).
- **Strict LOFO family hygiene**: Every 4-Fold LOFO fold excludes the held-out `hud_template` from BOTH `calibration` and `train_v1`.
- **Gemini API spend**: **`$0.00` new API calls** (reuses existing `990` cached `gemini-decision-1` verdicts from `e9c4dca`).
- **Points integration**: Reconstructed `919239e` Tier-4 Points bit-for-bit from cache (`LOVO Best MAE = 0.5880`, `LOFO Best MAE = 0.5880`).

## 1. Advantages Ablation (216 Clean v2.4 Matches, LOVO & LOFO)

| System | LOVO Best MAE | LOVO Exact-Side | LOVO Exact % | LOVO <=1 % | LOFO Best MAE | LOFO Exact-Side | LOFO Exact % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure-CV `v5` Heuristic Baseline (`$0`) | **0.7130** | 0.7546 | 34.3% | 81.9% | **0.7130** | 0.7546 | 34.3% |
| `e9c4dca` Pure-CV (`student-v2` only, `$0`) | **0.3704** | 0.3889 | 50.0% | 96.3% | **0.3796** | 0.3981 | 50.5% |
| `e9c4dca` Hybrid (`student-v2` + D1) | **0.3356** | 0.3495 | 52.8% | 95.4% | **0.3449** | 0.3588 | 52.3% |
| v2 Pure-CV: `a518b42` only (`$0`) | **0.3634** | 0.3819 | 49.1% | 97.7% | **0.3588** | 0.3819 | 50.5% |
| **v2 Pure-CV: `a518b42` + 153 `train_v1` (`$0`)** | **0.3495** | 0.3588 | 50.0% | 97.7% | **0.3611** | 0.3704 | 50.0% |
| v2 Pure-CV: Dual-Cache (`a518b42` + `student-v2`) + `train_v1` (`$0`) | **0.3519** | 0.3611 | 49.5% | 97.7% | **0.3542** | 0.3634 | 50.5% |
| v2 Hybrid: `a518b42` only + D1 | **0.3241** | 0.3380 | 52.3% | 98.2% | **0.3333** | 0.3472 | 51.9% |
| **v2 Hybrid: `a518b42` + 153 `train_v1` + D1 (Single-Stage Joint)** | **0.3125** | 0.3218 | 55.6% | 97.7% | **0.3241** | 0.3333 | 54.6% |
| **v2 Hybrid: Dual-Cache (60/40) + 153 `train_v1` + D1** | **0.3009** | 0.3148 | 57.4% | 97.7% | **0.3333** | 0.3426 | 52.8% |

## 2. Penalties Ablation (216 Clean v2.4 Matches, LOVO & LOFO)

| System | LOVO Best MAE | LOVO Exact-Side | LOVO Exact % | LOVO <=1 % | LOFO Best MAE | LOFO Exact-Side | LOFO Exact % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure-CV `v5` Heuristic Baseline (`$0`) | **0.1250** | 0.1250 | 81.0% | 99.1% | **0.1250** | 0.1250 | 81.0% |
| `e9c4dca` Pure-CV (`student-v2` only, `$0`) | **0.1134** | 0.1134 | 85.2% | 99.1% | **0.1111** | 0.1111 | 85.7% |
| `e9c4dca` Hybrid (`student-v2` + D1) | **0.1088** | 0.1088 | 85.7% | 99.1% | **0.1088** | 0.1088 | 85.7% |
| v2 Pure-CV: `a518b42` only (`$0`) | **0.1088** | 0.1088 | 85.7% | 99.1% | **0.1111** | 0.1111 | 85.2% |
| **v2 Pure-CV: `a518b42` + 153 `train_v1` (`$0`)** | **0.1088** | 0.1088 | 85.2% | 99.1% | **0.1111** | 0.1111 | 85.2% |
| v2 Pure-CV: Dual-Cache (`a518b42` + `student-v2`) + `train_v1` (`$0`) | **0.1111** | 0.1111 | 84.7% | 99.1% | **0.1111** | 0.1111 | 85.2% |
| v2 Hybrid: `a518b42` only + D1 | **0.0949** | 0.0995 | 88.0% | 99.1% | **0.0995** | 0.0995 | 87.0% |
| **v2 Hybrid: `a518b42` + 153 `train_v1` + D1 (Single-Stage Joint)** | **0.0972** | 0.1019 | 87.5% | 99.1% | **0.0972** | 0.1019 | 87.5% |
| **v2 Hybrid: Dual-Cache (60/40) + 153 `train_v1` + D1** | **0.0949** | 0.0995 | 88.0% | 99.1% | **0.0972** | 0.1019 | 87.5% |

## 3. Unified Complete IBJJF `PTS / ADV / PEN` Scorecard (v2.4 Clean 216)

| Dimension | System | LOVO Best MAE | LOVO Exact-Side | LOVO Exact % | LOFO Best MAE | LOFO Exact % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Points** | Tier-4 `919239e` (Multi-Chunk VAR) | **0.5880** | 0.5972 | 65.3% | **0.5880** | 65.3% |
| **Advantages** | v2 Pure-CV (`a518b42` + `train_v1`, `$0`) | **0.3495** | 0.3588 | 50.0% | **0.3611** | 50.0% |
| **Advantages** | v2 Hybrid (`a518b42` + `train_v1` + D1) | **0.3125** | 0.3218 | 55.6% | **0.3241** | 54.6% |
| **Advantages** | v2 Dual-Cache (60/40) + `train_v1` + D1 | **0.3009** | 0.3148 | 57.4% | **0.3333** | 52.8% |
| **Penalties** | v2 Pure-CV (`a518b42` + `train_v1`, `$0`) | **0.1088** | 0.1088 | 85.2% | **0.1111** | 85.2% |
| **Penalties** | v2 Hybrid (`a518b42` + `train_v1` + D1) | **0.0972** | 0.1019 | 87.5% | **0.0972** | 87.5% |
| **Penalties** | v2 Dual-Cache (60/40) + `train_v1` + D1 | **0.0949** | 0.0995 | 88.0% | **0.0972** | 87.5% |

## 4. IBJJF Tie-Break Winner Accuracy (`PTS -> ADV -> Fewer PEN`) with Tier-4 Points (`0.5926`)

| System | Non-Sub Score-Decided (n=84) Exact / Best | Points-Tied All (n=36) Exact / Best | Points-Tied Non-Sub (n=18) Exact / Best | All Scoreboard-Leader (n=182) Exact / Best |
| --- | ---: | ---: | ---: | ---: |
| `e9c4dca` Ref: `3ed3e3c` Pts + v1 Hybrid (Integer, LOVO) | **91.7%** / 91.7% (77/84) | **55.6%** / 52.8% (20/36) | **77.8%** / 77.8% (14/18) | **87.9%** / 87.9% (160/182) |
| `e9c4dca` Ref: `3ed3e3c` Pts + v1 Hybrid (Bayesian Posterior, LOVO) | **92.9%** / 92.9% (78/84) | **77.8%** / 75.0% (28/36) | **83.3%** / 83.3% (15/18) | **92.9%** / 92.9% (169/182) |
| Tier-4 `919239e` Pts Only (`ADV=0, PEN=0`, LOVO) | **73.8%** / 73.8% (62/84) | **8.3%** / 8.3% (3/36) | **5.6%** / 5.6% (1/18) | **77.5%** / 78.0% (141/182) |
| Tier-4 Pts + v2 Pure-CV (`a518b42+train_v1`, Integer, LOVO) | **91.7%** / 91.7% (77/84) | **55.6%** / 55.6% (20/36) | **77.8%** / 77.8% (14/18) | **88.5%** / 89.0% (161/182) |
| **Tier-4 Pts + v2 Pure-CV (`a518b42+train_v1`, Bayesian Posterior, LOVO)** | **94.0%** / 94.0% (79/84) | **83.3%** / 83.3% (30/36) | **88.9%** / 88.9% (16/18) | **94.0%** / 94.5% (171/182) |
| Tier-4 Pts + v2 Hybrid (`a518b42+train_v1`, Integer, LOVO) | **92.9%** / 92.9% (78/84) | **63.9%** / 63.9% (23/36) | **83.3%** / 83.3% (15/18) | **90.1%** / 90.7% (164/182) |
| **Tier-4 Pts + v2 Hybrid (`a518b42+train_v1`, Bayesian Posterior, LOVO)** | **94.0%** / 94.0% (79/84) | **83.3%** / 83.3% (30/36) | **88.9%** / 88.9% (16/18) | **94.0%** / 94.5% (171/182) |
| **Tier-4 Pts + v2 Hybrid (`a518b42+train_v1`, Bayesian Posterior, LOFO)** | **94.0%** / 94.0% (79/84) | **83.3%** / 83.3% (30/36) | **88.9%** / 88.9% (16/18) | **94.0%** / 94.5% (171/182) |
| Tier-4 Pts + v2 Dual-Cache Hybrid (Integer, LOVO) | **92.9%** / 94.0% (78/84) | **63.9%** / 66.7% (23/36) | **83.3%** / 88.9% (15/18) | **89.6%** / 90.7% (163/182) |
| **Tier-4 Pts + v2 Dual-Cache Hybrid (Bayesian Posterior, LOVO)** | **94.0%** / 95.2% (79/84) | **83.3%** / 86.1% (30/36) | **88.9%** / 94.4% (16/18) | **94.0%** / 95.0% (171/182) |
| **Tier-4 Pts + v2 Dual-Cache Hybrid (Bayesian Posterior, LOFO)** | **94.0%** / 94.0% (79/84) | **83.3%** / 83.3% (30/36) | **88.9%** / 88.9% (16/18) | **94.0%** / 94.5% (171/182) |

## 5. Per-Broadcast Breakdown (12-Fold LOVO: `e9c4dca` vs v2 `a518b42+train_v1` vs v2 Dual-Cache)

| Broadcast Family | N | Adv `e9c4dca` | **Adv v2 `a5+tr`** | **Adv v2 Dual** | Pen `e9c4dca` | **Pen v2 `a5+tr`** | **Pen v2 Dual** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.4298 | **0.4123** | **0.3947** | 0.1754 | **0.1491** | **0.1491** |
| `ibjjf_hud` | 55 | 0.3000 | **0.2818** | **0.2636** | 0.0636 | **0.0364** | **0.0364** |
| `smoothcomp_pbjjf` | 48 | 0.1979 | **0.1875** | **0.1771** | 0.0938 | **0.0938** | **0.0938** |
| `smoothcomp_sauevents` | 56 | 0.3929 | **0.3482** | **0.3482** | 0.0982 | **0.1071** | **0.0982** |
