# RollMetrics Pure-CV v6.2 (`a518b42 + hand_student_v2_scaleaug`) & Multi-Perception Blend Report (Clean 216 v2.4)

Generated UTC: `2026-12-10T03:58:49.252136+00:00`

## Executive Summary
- **Zero API / Cloud spend (`$0.00`)**: Trained `v62_a518b42_scaleaug_w050` locally on Apple Silicon MPS using `fx2-cal-a518b42-scaleaug-6fps/` (`254/254`), `142/153` clean adult HD `train_v1` in `fx2-train-v1-a518b42-scaleaug-6fps/` (`ref_vis >= 0.65`, nonzero signal, `w=0.50`, `--norm-on-cal-only`), and `988` Pillar 8 matside bouts under strict 12-Fold LOVO and strict zero-family-overlap 4-Fold LOFO (`--strict-lofo-filter-extra`). Strictly zero `heldout` access; all prior caches and models remain untouched.
- **Standalone `v6.2` (`a518b42 + scaleaug`) Sets New All-Time Pure-CV Strict LOFO Record (`0.8935`) & Finger Value Accuracy (`85.3%`)**:
  - **Strict 4-Fold LOFO Clean 216**: **`0.8935`** (beats `v5` non-strict `0.9097` by `-0.0162`, `v6` `0.9213` by `-0.0278`, and `v6.1` `0.9306` by `-0.0371`), **Raw 254 `1.0787`** (beats `v5` `1.1024`), **p90 `2.50`**, **p95 `3.50`**, **`<= 2 pts 88.0%`** (`26` big misses vs `34` in `v6`), **`15+` Blowout MAE `3.647`**, **`ibjjf_hud 0.9273`**, and **Finger Value Accuracy `85.1%`**.
  - **12-Fold LOVO Clean 216**: **`0.8866`** (`-0.0231` recovery from `v6.1`'s `0.9097`), **p75 `1.00`**, **p90 `2.50`**, **p95 `3.50`**, **`<= 2 pts 88.0%`** (`26` big misses vs `27` in `v5`/`v6`), **`15+` Blowout MAE `3.706`** (`-0.441` vs `v5`'s `4.147`), **`ibjjf_hud 0.9455`** (`-0.1090` vs `v5`'s `1.0545`), and **Finger Value Accuracy `85.3%`** (`+3.7 pp` over `v5`'s `81.6%`). The LOVO/LOFO generalization gap collapsed to **`0.0069`**.
- **Multi-Perception Pure-CV Blend (`fx2-student-v2` + `fx2-cal-a518b42-scaleaug`, `$0.00`/match) Breaks ALL-TIME Pure-CV Records on BOTH LOVO & Strict LOFO**:
  - **`v5 + v6.2` (Strict Nested 12-Fold LOVO)**: **Clean 216 Mean MAE = `0.8380`** (beats `v5` `0.8542` by **`-0.0162`** and `v6` `0.8495` by **`-0.0115`**), Exact-Side **`0.8519`**, **p95 `3.00`** (`-0.62` vs `v5`), **`<= 2 pts 88.4%`** (`25` misses `>2pt`), **`15+` MAE `3.735`** (`-0.412` vs `v5`).
  - **`v6 + v6.2` (Strict Nested 12-Fold LOVO)**: **Clean 216 Mean MAE = `0.8426`**, Exact-Side **`0.8565`**, **p95 `3.00`**, **`<= 2 pts 88.9%`** (**`24` misses `>2pt`**, lowest Pure-CV tail error to date), **`ibjjf_hud 0.9182`**, **`15+` MAE `3.735`**.
  - **`v6 + v6.2` Symmetric Zero-Param `50/50` (`w=0.50, thr=0.48`)**: **LOVO `0.8472`** (beats both `v5` & `v6`) AND **Strict 4-Fold LOFO `0.8843`** (**new all-time strict LOFO record**, beating `v5` non-strict `0.9097` by **`-0.0254`** and `v6.2` standalone `0.8935` by `-0.0092`).
- **4-Tier Hybrid Stack (`$0.00` new API calls, apples-to-apples `919239e` 22-match Chunked VAR cache)**:
  - **`v6.2` standalone + 4-Tier Hybrid**: `0.6319` LOVO & LOFO (`>2pt = 12`), setting a **new all-time lowest `15+` Blowout MAE of `2.412`** (down `-0.117` from `v5`'s `2.529`, and Tier-3 `0%` CVAR `15+` MAE **`2.559`** vs `v5` `2.735`).
  - **`v5 + v6.2` Blend + 4-Tier Hybrid**: **`0.6065`** LOVO & LOFO (`>2pt = 11`, `15+` MAE `2.559`). With the existing `v5`-tuned `cv_neon_hybrid.py` arbitration thresholds untouched, `v5` (`0.5926`) and `v6 dw035` (`0.5926`) remain the lowest overall hybrid backbones while `v6.2` leads on `15+` blowouts (`2.412`).

## 1. Pure-CV 12-Fold LOVO Progression (Clean 216 v2.4, `$0.00`/Match)

| Model | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE | Raw 254 MAE | Val Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure-CV `v5` (`fx2-student-v2`) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 27 | 99.2% | **4.147** | 1.0374 | 81.6% |
| Pure-CV `v6` (`fx2-student-v2`, `clean 143`, `w=0.50`) | **0.8495** | 0.8634 | 0.00 | 1.00 | 2.50 | 3.50 | 56.5% | 76.8% | 87.5% | 27 | 99.2% | **4.176** | 1.0433 | 81.8% |
| Pure-CV `v6.1` (`a518b42` pre-scaleaug, `w=0.50`) | **0.9097** | 0.9236 | 0.00 | 1.12 | 3.00 | 3.62 | 53.2% | 75.0% | 86.1% | 30 | 99.2% | **4.088** | 1.1043 | 83.1% |
| **Pure-CV `v6.2` (`a518b42 + scaleaug`, `w=0.50`)** | **0.8866** | 0.9005 | 0.00 | 1.00 | 2.50 | 3.50 | 51.9% | 76.4% | 88.0% | 26 | 99.2% | **3.706** | 1.0728 | 85.3% |
| **Blend `v6 + v6.2` (Zero-Param `50/50`, `t=0.48`)** | **0.8472** | 0.8611 | 0.00 | 1.00 | 2.50 | 3.12 | 55.1% | 75.9% | 87.5% | 27 | 99.2% | **3.824** | n/a | n/a |
| **Blend `v6 + v6.2` (Strict Nested LOVO)** | **0.8426** | 0.8565 | 0.00 | 1.00 | 2.50 | 3.00 | 54.2% | 75.5% | 88.9% | 24 | 99.2% | **3.735** | n/a | n/a |
| **Blend `v5 + v6.2` (Strict Nested LOVO)** | **0.8380** | 0.8519 | 0.00 | 1.00 | 2.50 | 3.00 | 55.1% | 75.5% | 88.4% | 25 | 99.2% | **3.735** | n/a | n/a |

### Per-Broadcast 4-Family Breakdown (12-Fold LOVO, Clean 216)

| Broadcast Family | N | `v5` | `v6` | `v6.1` | **`v6.2` (`scaleaug`)** | **`v6 + v6.2` Nested** | **`v5 + v6.2` Nested** | Exact % (`v5+v6.2`) | <=2 pts | >2 pt | `15+` MAE (`v6.2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.8070 | 0.9035 | **0.8947** | **0.8509** | **0.8509** | 50.9% | 91.2% | 5 | 5.500 |
| `ibjjf_hud` | 55 | 1.0545 | 1.0364 | 1.0182 | **0.9455** | **0.9182** | **0.9364** | 58.2% | 87.3% | 7 | 3.125 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 1.0208 | 1.0625 | **1.1042** | **1.0000** | **0.9792** | 52.1% | 83.3% | 8 | 4.250 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.5625 | 0.6786 | **0.6339** | **0.6250** | **0.6071** | 58.9% | 91.1% | 5 | 3.333 |

## 2. Pure-CV Strict Zero-Family-Overlap 4-Fold LOFO Progression (Clean 216 v2.4, `$0.00`/Match)

| Model | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE | Raw 254 MAE | Val Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure-CV `v5` (non-strict LOFO, `summary.json`) | **0.9097** | n/a | 0.00 | 1.12 | 2.75 | 3.62 | 53.7% | 75.0% | 85.2% | n/a | 98.2% | n/a | 1.1024 | 82.7% |
| Pure-CV `v6` (strict LOFO, `fx2-student-v2`) | **0.9213** | 0.9352 | 0.00 | 1.00 | 3.00 | 4.00 | 54.2% | 75.5% | 84.3% | 34 | 99.2% | **4.088** | 1.1102 | 82.7% |
| Pure-CV `v6.1` (strict LOFO, `a518b42` pre-scaleaug) | **0.9306** | 0.9444 | 0.00 | 1.12 | 3.00 | 3.62 | 51.4% | 75.0% | 86.1% | 30 | 99.2% | **4.147** | 1.1220 | 83.3% |
| **Pure-CV `v6.2` (strict LOFO, `a518b42 + scaleaug`)** | **0.8935** | 0.9074 | 0.00 | 1.50 | 2.50 | 3.50 | 52.3% | 74.5% | 88.0% | 26 | 99.2% | **3.647** | 1.0787 | 85.1% |
| **Blend `v6 + v6.2` (strict LOFO, Zero-Param `50/50`)** | **0.8843** | 0.8981 | 0.00 | 1.50 | 2.50 | 3.50 | 54.6% | 73.6% | 87.0% | 28 | 99.2% | **3.824** | n/a | n/a |
| Blend `v6 + v6.2` (strict LOFO, `w=0.45, t=0.35`) | **0.8912** | 0.9097 | 0.00 | 1.50 | 2.50 | 3.50 | 52.8% | 74.5% | 87.0% | 28 | 98.5% | **3.676** | n/a | n/a |
| Blend `v6 + v6.2` (strict Nested LOFO) | **0.9144** | 0.9329 | 0.00 | 1.50 | 3.00 | 3.50 | 53.7% | 72.7% | 86.1% | 30 | 98.5% | **3.735** | n/a | n/a |

### Per-Broadcast 4-Family Breakdown (Strict Zero-Family-Overlap 4-Fold LOFO, Clean 216)

| Broadcast Family | N | `v6` LOFO | `v6.1` LOFO | **`v6.2` (`scaleaug`) LOFO** | **`v6 + v6.2` `50/50` LOFO** | Exact % (`50/50`) | <=2 pts (`v6.2`) | >2 pt (`v6.2`) | `15+` MAE (`v6.2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.9737 | 0.9386 | **0.9561** | **0.9561** | 49.1% | 87.7% | 7 | 5.500 |
| `ibjjf_hud` | 55 | 1.0727 | 1.0818 | **0.9273** | **0.9909** | 56.4% | 87.3% | 7 | 3.062 |
| `smoothcomp_pbjjf` | 48 | 1.0625 | 1.0938 | **1.0833** | **1.0104** | 50.0% | 85.4% | 7 | 4.250 |
| `smoothcomp_sauevents` | 56 | 0.5982 | 0.6339 | **0.6339** | **0.5982** | 62.5% | 91.1% | 5 | 3.167 |

## 3. 4-Tier Hybrid Stack Evaluation (`$0.00` New API Calls, Apples-to-Apples `919239e` 22-Match Cache)

| Stack Configuration | Chunked Esc | Amortized $/Match (Cons.) | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5` Baseline + 4-Tier Hybrid (LOVO 5%) | 5.6% (12) | $0.0634 ($0.0969) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| `v5` Baseline + 4-Tier Hybrid (LOFO 5%) | 5.1% (11) | $0.0628 ($0.0960) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| `v6.2` (`scaleaug`) + Tier-3 Carbon (0% CVAR) | 0.0% (0) | $0.0553 ($0.0846) | **0.6435** | 0.6528 | 0.00 | 1.00 | 2.00 | 2.50 | 62.0% | 79.6% | 94.0% | 13 | 99.3% | **2.559** |
| **`v6.2` (`scaleaug`) + 4-Tier Hybrid (LOVO 5%)** | 5.6% (12) | $0.0618 ($0.0946) | **0.6319** | 0.6412 | 0.00 | 1.00 | 2.00 | 2.50 | 62.5% | 79.6% | 94.4% | 12 | 99.3% | **2.412** |
| **`v6.2` (`scaleaug`) + 4-Tier Hybrid (LOFO 5%)** | 5.6% (12) | $0.0618 ($0.0946) | **0.6319** | 0.6412 | 0.00 | 1.00 | 2.00 | 2.50 | 62.5% | 79.6% | 94.4% | 12 | 99.3% | **2.412** |
| `v6.2` (Strict LOFO CV) + 4-Tier Hybrid (LOFO 8%) | 7.4% (16) | $0.0635 ($0.0972) | **0.6597** | 0.6690 | 0.00 | 1.00 | 2.00 | 2.50 | 61.1% | 78.2% | 94.4% | 12 | 99.3% | **2.412** |
| **`v5 + v6.2` Blend + 4-Tier Hybrid (LOVO 10%)** | 8.8% (19) | $0.0647 ($0.0990) | **0.6065** | 0.6157 | 0.00 | 1.00 | 2.00 | 2.12 | 63.4% | 79.6% | 94.9% | 11 | 99.3% | **2.559** |
| **`v5 + v6.2` Blend + 4-Tier Hybrid (LOFO 10%)** | 8.8% (19) | $0.0647 ($0.0990) | **0.6065** | 0.6157 | 0.00 | 1.00 | 2.00 | 2.12 | 63.4% | 79.6% | 94.9% | 11 | 99.3% | **2.559** |
| `v6 + v6.2` Blend + 4-Tier Hybrid (LOVO 10%) | 8.8% (19) | $0.0647 ($0.0990) | **0.6181** | 0.6273 | 0.00 | 1.00 | 2.00 | 2.50 | 63.0% | 79.2% | 94.4% | 12 | 99.3% | **2.559** |
| `v6 + v6.2` Blend (Strict LOFO CV) + Hybrid (LOFO 12%) | 9.7% (21) | $0.0654 ($0.1002) | **0.6505** | 0.6597 | 0.00 | 1.00 | 2.00 | 2.50 | 62.0% | 78.2% | 94.0% | 13 | 99.3% | **2.559** |

### Per-Broadcast 4-Family Breakdown (4-Tier Hybrid, `919239e` 22-Match Cache)

| Broadcast Family | N | `v5` Hybrid (LOVO 5%) | `v6.2` Hybrid (LOVO 5%) | `v5 + v6.2` Hybrid (LOVO 10%) | `v6 + v6.2` Hybrid (LOVO 10%) | Exact % (`v5+v6.2`) | <=2 pts | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.6316 | **0.6842** | **0.6228** | 0.6579 | 63.2% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 0.7727 | **0.7273** | **0.7727** | 0.7818 | 54.5% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 0.6771 | **0.7708** | **0.7292** | 0.7292 | 58.3% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.3036 | **0.3661** | **0.3214** | 0.3214 | 76.8% | 100.0% | 1.50 |

## 4. Artifacts & Guardrails
- Isolated `v6.2` outputs saved under `benchmarks/scoreboard_v2/cloud_runs/v62_a518b42_scaleaug_w050/` (`summary.json`, `ablation_report.json`, `shards/`, `shards_lofo/`, `model/temporal_decoder_v62.{npz,json}`).
- Untouched baselines & sibling files: `data/runtime/models/temporal_decoder_v1/`, `v5_overnight_pure_cv/`, `v6_train153_pure_cv/`, `v61_a518b42_*`, `fx2-student-v2-6fps/`, `backend/rollmetrics/video/cv_neon_hybrid.py`, and Track C's `cache/chunked_var/` additions were never modified.
- Strictly zero `heldout` access, zero new API spend (`$0.00`), and zero em-dashes.
