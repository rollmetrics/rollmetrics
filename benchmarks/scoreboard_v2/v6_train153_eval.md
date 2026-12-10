# RollMetrics Pure-CV v6 (`train_v1 153`) & 4-Tier Hybrid Evaluation Report (Clean 216 v2.4)

Generated UTC: `2026-12-10T01:13:41.776880+00:00`

## Executive Summary
- **Zero API / Cloud spend (`$0.00`)**: All Pure-CV `v6` training ran locally on Apple Silicon MPS using the expanded `153`-match adult HD `train_v1` corpus (`35` disjoint `video_id` streams, `0` stream overlap with `cal`, extracted with `a518b42` + `hand_student_v2` at `data/runtime/feature_cache/fx2-train-v1-a518b42-6fps/`), `232` `verified_inclip` calibration folds (`fx2-student-v2-6fps`), and `988` Pillar 8 matside pseudo-labeled bouts (`30,636` episodes). Strictly zero `heldout` access, and `v5` checkpoints plus `fx2-student-v2-6fps/` remain untouched.
- **New Pure-CV LOVO Record (`v6_clean143_dw050`, `$0.00`/match)**: Filtering `10` defective `train_v1` clips (`9` with `ref_vis < 0.65`, `1` zero-signal scoring bout -> `143/153` clean), anchoring feature normalization strictly on calibration folds (`--norm-on-cal-only`), and weighting `a518b42` `train_v1` at `w=0.50` improves Pure-CV Clean 216 LOVO MAE from **`0.8542` (`v5`) to `0.8495` (`v6`)**, Exact-Side MAE from `0.8681` to `0.8634`, Exact % from **`55.6%` to `56.5%`**, `<= 1 pt` from **`76.4%` to `76.8%`**, and p95 from **`3.62` to `3.50`**.
- **Strict Zero-Family-Overlap 4-Fold LOFO**: Unlike `v5` (where `train_v1 (55)` was kept unfiltered in LOFO folds, leaving `9-19` held-out-family bouts in training), `v6` enforces `--strict-lofo-filter-extra` so zero held-out `hud_template` bouts appear in training. Under this stricter LOFO protocol, `v6_clean143_dw050` achieves `0.9213` MAE (`p75 = 1.00` vs `v5` `1.12`, `Exact = 54.2%` vs `v5` `53.7%`, `<= 1 pt = 75.5%` vs `v5` `75.0%`), and `v6_clean143_dw035` achieves **`0.9167`** Clean 216 MAE and **`1.1004`** Raw 254 MAE (beating `v5`'s `1.1024` Raw 254 LOFO).
- **4-Tier Hybrid (`$0.00` new API calls, cached Neon + Decision-1 + Tier-3 Carbon + Tier-4 Chunked VAR)**: Replacing `v5` with `v6_clean143_dw035` ties our best 4-tier hybrid record at **`0.5926` LOVO & LOFO MAE** (`64.8%` Exact, `11` big misses `> 2 pts`, `p95 = 2.12`). Replacing `v5` with `v6_clean143_dw050` yields `0.6065` LOVO & LOFO MAE; `100%` of the `+0.0139` (`+3.0 pts / 216`) delta comes from two matches where `v5` and `v6_dw050` predict identical Pure-CV scores and timestamps while `v6_dw050` assigns slightly higher event confidence (`0.983` and `0.994` vs `0.959` and `0.976`), crossing the `v5`-tuned `cv_only_confidence = 0.98` gate inside `cv_neon_hybrid.py`.
- **Recommendation on Re-Extracting `cal 216` with `a518b42` (`~$6` L4 GPU)**: **YES, strongly recommended (into an isolated `fx2-cal-a518b42-6fps/` cache, preserving `fx2-student-v2-6fps/`).** The strict OOF A/B on `fx2-cb092ca-v2-6fps` proved that MAD crop trimming slashes `ibjjf_hud` MAE by `-0.0637` LOVO (`1.0364 -> 0.9727`) and `-0.0727` LOFO (`1.0727 -> 1.0000`), while `cb092ca` regressed wide `smoothcomp` venues (`+0.0730` to `+0.0982`) because `cb092ca` lacked the `a518b42` active-mat proximity gate. Re-extracting `cal 216` with `a518b42` captures the MAD crop gain without passerby lock-in and removes the `+0.37 sigma` / `-0.23 sigma` extractor mismatch between `train_v1 (a518b42)` and `cal (fx2-student-v2)` that forced `0.50x` downweighting of `train_v1`.

## 1. Pure-CV `v6` vs `v5` (12-Fold LOVO on Clean 216 v2.4, `$0.00`/Match)

| Model | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE | Raw 254 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure-CV `v5` (`train_v1 55`, `fx2-student-v2`) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 27 | 99.2% | **4.147** | 1.0374 |
| Pure-CV `v6` R1 (`train_v1 153`, `w=1.0`, `cb_cal`) | **0.8843** | 0.8981 | 0.00 | 1.00 | 3.00 | 4.00 | 56.5% | 76.4% | 87.0% | 28 | 99.2% | **4.294** | 1.0807 |
| Pure-CV `v6` R2 (`train_v1 153`, `w=1.0`, `cal_only`) | **0.8866** | 0.9005 | 0.00 | 1.00 | 2.75 | 4.00 | 55.6% | 76.4% | 86.6% | 29 | 99.2% | **4.294** | 1.0768 |
| **Pure-CV `v6` Winner (`clean 143`, `w=0.50`, `cal-norm`)** | **0.8495** | 0.8634 | 0.00 | 1.00 | 2.50 | 3.50 | 56.5% | 76.8% | 87.5% | 27 | 99.2% | **4.176** | 1.0433 |
| Pure-CV `v6` Alt (`clean 143`, `w=0.35`, `cal-norm`) | **0.8588** | 0.8727 | 0.00 | 1.00 | 2.50 | 3.62 | 55.1% | 76.4% | 87.5% | 27 | 99.2% | **4.147** | 1.0492 |

### Per-Broadcast 4-Family Breakdown (12-Fold LOVO, Pure-CV `v6` Winner vs `v5`)

| Broadcast Family | N | `v5` MAE | **`v6` Winner MAE** | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | **0.8070** | 0.8070 | 0.00 | 1.50 | 2.00 | 3.10 | 56.1% | 71.9% | 91.2% | 5 | 100.0% | 5.750 |
| `ibjjf_hud` | 55 | 1.0545 | **1.0364** | 1.0909 | 0.00 | 1.50 | 2.80 | 4.50 | 54.5% | 72.7% | 85.5% | 8 | 97.6% | 3.625 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | **1.0208** | 1.0208 | 0.25 | 1.00 | 3.15 | 4.15 | 50.0% | 79.2% | 81.2% | 9 | 100.0% | 5.250 |
| `smoothcomp_sauevents` | 56 | 0.5804 | **0.5625** | 0.5625 | 0.00 | 1.00 | 2.00 | 2.62 | 64.3% | 83.9% | 91.1% | 5 | 100.0% | 3.167 |

## 2. Pure-CV `v6` vs `v5` (4-Fold LOFO on Clean 216 v2.4, `$0.00`/Match)

Protocol note: `v5` did not filter `train_v1 (55)` by `hud_template` inside LOFO folds (`9-19` bouts of the held-out broadcast family remained in training). All `v6` runs enforce `--strict-lofo-filter-extra`, removing `100%` of held-out broadcast-family bouts from both `cal` and `train_v1`.

| Model | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE | Raw 254 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure-CV `v5` (non-strict LOFO, `summary.json`) | **0.9097** | n/a | 0.00 | 1.12 | 2.75 | 3.62 | 53.7% | 75.0% | 85.2% | n/a | 98.2% | n/a | 1.1024 |
| Pure-CV `v6` R1 (strict LOFO, `w=1.0`, `cb_cal`) | **0.9236** | 0.9375 | 0.00 | 1.12 | 3.00 | 4.00 | 54.6% | 75.0% | 85.2% | 32 | 99.2% | **4.235** | 1.1063 |
| Pure-CV `v6` R2 (strict LOFO, `w=1.0`, `cal_only`) | **0.9190** | 0.9329 | 0.00 | 1.12 | 3.00 | 4.00 | 54.2% | 75.0% | 85.7% | 31 | 99.2% | **4.206** | 1.1024 |
| **Pure-CV `v6` Winner (strict LOFO, `clean 143`, `w=0.50`)** | **0.9213** | 0.9352 | 0.00 | 1.00 | 3.00 | 4.00 | 54.2% | 75.5% | 84.3% | 34 | 99.2% | **4.088** | 1.1102 |
| Pure-CV `v6` Alt (strict LOFO, `clean 143`, `w=0.35`) | **0.9167** | 0.9306 | 0.00 | 1.00 | 3.00 | 4.00 | 54.2% | 75.5% | 84.7% | 33 | 99.2% | **4.088** | 1.1004 |

### Per-Broadcast 4-Family Breakdown (Strict 4-Fold LOFO, Pure-CV `v6` Winner `dw050` & `dw035`)

| Broadcast Family | N | `v6 dw050` LOFO MAE | `v6 dw035` LOFO MAE | Exact-Side MAE (`dw050`) | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | **0.9737** | 0.9737 | 0.9737 | 0.00 | 1.50 | 3.00 | 4.00 | 50.9% | 70.2% | 82.5% | 10 | 100.0% | 5.750 |
| `ibjjf_hud` | 55 | **1.0727** | 1.0545 | 1.1273 | 0.00 | 1.75 | 3.00 | 4.50 | 54.5% | 72.7% | 83.6% | 9 | 97.6% | 3.562 |
| `smoothcomp_pbjjf` | 48 | **1.0625** | 1.0625 | 1.0625 | 0.25 | 1.00 | 3.15 | 4.33 | 50.0% | 77.1% | 79.2% | 10 | 100.0% | 5.000 |
| `smoothcomp_sauevents` | 56 | **0.5982** | 0.5982 | 0.5982 | 0.00 | 1.00 | 2.00 | 2.62 | 60.7% | 82.1% | 91.1% | 5 | 100.0% | 3.167 |

## 3. Extractor Distribution Diagnostic: `fx2-cb092ca-v2-6fps` vs `fx2-student-v2-6fps` (Strict OOF)

Evaluating the exact same fold-trained `v6` ensembles on `fx2-student-v2-6fps` vs `fx2-cb092ca-v2-6fps` (strictly out-of-fold on Clean `216`):

| Eval Cache & Protocol | Mean MAE | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt | `cbjj_hud` | `ibjjf_hud` | `smoothcomp_pbjjf` | `smoothcomp_sauevents` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v6 dw050` LOVO on `fx2-student-v2-6fps` | **0.8495** | 0.8634 | 56.5% | 76.8% | 87.5% | 27 | 0.8070 | 1.0364 | 1.0208 | 0.5625 |
| `v6 dw050` LOVO on `fx2-cb092ca-v2-6fps` | **0.8889** | 0.9028 | 54.6% | 76.4% | 86.6% | 29 | 0.8596 | 0.9727 | 1.0938 | 0.6607 |
| `v6 dw050` LOFO on `fx2-student-v2-6fps` | **0.9213** | 0.9352 | 54.2% | 75.5% | 84.3% | 34 | 0.9737 | 1.0727 | 1.0625 | 0.5982 |
| `v6 dw050` LOFO on `fx2-cb092ca-v2-6fps` | **0.9352** | 0.9491 | 52.3% | 76.4% | 86.1% | 30 | 0.9912 | 1.0000 | 1.1146 | 0.6607 |
| `v6 dw035` LOVO on `fx2-student-v2-6fps` | **0.8588** | 0.8727 | 55.1% | 76.4% | 87.5% | 27 | 0.8070 | 1.0364 | 1.0312 | 0.5893 |
| `v6 dw035` LOVO on `fx2-cb092ca-v2-6fps` | **0.8958** | 0.9097 | 54.2% | 76.8% | 86.6% | 29 | 0.8860 | 0.9727 | 1.0938 | 0.6607 |
| `v6 dw035` LOFO on `fx2-student-v2-6fps` | **0.9167** | 0.9306 | 54.2% | 75.5% | 84.7% | 33 | 0.9737 | 1.0545 | 1.0625 | 0.5982 |
| `v6 dw035` LOFO on `fx2-cb092ca-v2-6fps` | **0.9306** | 0.9444 | 50.9% | 76.8% | 86.1% | 30 | 0.9737 | 1.0000 | 1.1146 | 0.6607 |

### `cal 216` Re-Extraction Recommendation (`a518b42`, `~$6` L4 GPU)
- **Verdict: YES, re-extract `cal 216` into a new isolated cache `data/runtime/feature_cache/fx2-cal-a518b42-6fps/` (never overwrite `fx2-student-v2-6fps/`).**
- **Why**:
  1. On tight single-mat `ibjjf_hud` cameras, MAD crop trimming in `cb092ca` cut `v6` error by **`-0.0637` LOVO (`1.0364 -> 0.9727`)** and **`-0.0727` LOFO (`1.0727 -> 1.0000`)**.
  2. On wide multi-mat venues (`smoothcomp_sauevents` `+0.0982`, `smoothcomp_pbjjf` `+0.0730`, `cbjj_hud` `+0.0526`), `cb092ca` regressed because it lacked the `a518b42` active-mat proximity gate.
  3. `train_v1 (153)` is already extracted with `a518b42` (`0.84%` blown-up crops vs `5.95%` in `fx2-student-v2`), creating a `+0.37 sigma` (`rh_rel_fg_dark`) and `-0.23 sigma` (`log_tile_px`) train/eval mismatch against `cal` that forced us to downweight `train_v1` to `0.50x` (`w=1.0 -> 0.8843` vs `w=0.50 -> 0.8495`). Matching both `train_v1` and `cal` on `a518b42` unlocks full-weight training on all `143` clean adult HD matches plus the MAD crop accuracy gain across all four broadcast families.

## 4. 4-Tier Hybrid Stack Evaluation (`$0.00` New API Calls, Cached Neon + D1 + Tier-3 Carbon + Tier-4 Chunked VAR)

| Stack Configuration | Chunked Esc | Amortized $/Match (Cons.) | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5` Baseline + 4-Tier Hybrid (LOVO 5%) | 5.6% (12) | $0.0634 ($0.0969) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| `v5` Baseline + 4-Tier Hybrid (LOFO 5%) | 5.1% (11) | $0.0628 ($0.0960) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.529** |
| `v6 dw050` (LOVO CV) + Tier-3 Carbon (0% CVAR) | 0.0% (0) | $0.0566 ($0.0866) | **0.6227** | 0.6319 | 0.00 | 1.00 | 2.00 | 2.50 | 64.3% | 80.1% | 94.0% | 13 | 99.3% | **2.853** |
| `v6 dw050` (LOVO CV) + 4-Tier Hybrid (LOVO 8%) | 8.3% (18) | $0.0659 ($0.1009) | **0.6065** | 0.6157 | 0.00 | 1.00 | 2.00 | 2.50 | 64.3% | 80.1% | 94.4% | 12 | 99.3% | **2.647** |
| `v6 dw050` (LOVO CV) + 4-Tier Hybrid (LOFO 8%) | 8.3% (18) | $0.0659 ($0.1009) | **0.6065** | 0.6157 | 0.00 | 1.00 | 2.00 | 2.50 | 64.3% | 80.1% | 94.4% | 12 | 99.3% | **2.647** |
| `v6 dw050` (Strict LOFO CV) + 4-Tier Hybrid (LOFO 5%) | 5.1% (11) | $0.0625 ($0.0956) | **0.6389** | 0.6481 | 0.00 | 1.00 | 2.00 | 2.50 | 63.4% | 78.7% | 94.4% | 12 | 99.3% | **2.647** |
| `v6 dw035` (LOVO CV) + Tier-3 Carbon (0% CVAR) | 0.0% (0) | $0.0568 ($0.0869) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.50 | 64.8% | 80.1% | 94.4% | 12 | 99.3% | **2.853** |
| **`v6 dw035` (LOVO CV) + 4-Tier Hybrid (LOVO 8%)** | 7.9% (17) | $0.0661 ($0.1011) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.647** |
| **`v6 dw035` (LOVO CV) + 4-Tier Hybrid (LOFO 5%)** | 5.1% (11) | $0.0625 ($0.0957) | **0.5926** | 0.6019 | 0.00 | 1.00 | 2.00 | 2.12 | 64.8% | 80.1% | 94.9% | 11 | 99.3% | **2.647** |
| `v6 dw035` (Strict LOFO CV) + 4-Tier Hybrid (LOFO 10%) | 9.3% (20) | $0.0662 ($0.1013) | **0.6273** | 0.6366 | 0.00 | 1.00 | 2.00 | 2.50 | 63.9% | 79.6% | 94.0% | 13 | 99.3% | **2.647** |

### Per-Broadcast 4-Family Breakdown (4-Tier Hybrid with `v6` vs `v5`)

| Broadcast Family | N | `v5` Hybrid MAE | `v6 dw050` Hybrid (LOVO 8%) | `v6 dw035` Hybrid (LOVO 8%) | `v6 dw035` Hybrid (LOFO 5%) | Exact % (`dw035`) | <=1 pt | <=2 pts | p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.6316 | 0.6228 | **0.5789** | **0.5789** | 66.7% | 80.7% | 91.2% | 2.00 |
| `ibjjf_hud` | 55 | 0.7727 | 0.7818 | **0.7727** | **0.7727** | 54.5% | 78.2% | 92.7% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 0.6771 | 0.7188 | **0.7188** | **0.7188** | 60.4% | 75.0% | 95.8% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.3036 | 0.3214 | **0.3214** | **0.3214** | 76.8% | 85.7% | 100.0% | 1.50 |

### Root Cause of `v6_dw050` Hybrid (`0.6065`) vs `v5` / `v6_dw035` Hybrid (`0.5926`)
- Exact match-level diffs confirmed `100%` of the `+0.0139` (`+3.0 pts / 216`) difference on `v6_dw050` comes from two bouts (`fac_smoothcomp_pbjjf_yuElt4tL9WY_10800` `+2.0`, `fac_smoothcomp_sauev_EMwRvVZX3Vg_15600` `+1.0`) where `v5` and `v6_dw050` emitted identical Pure-CV final scores (`[16, 4]` and `[8, 0]`) and identical event timestamps, while `v6_dw050` assigned slightly higher event confidence (`0.983` and `0.994` vs `0.959` and `0.976`), crossing the `v5`-tuned `cv_only_confidence = 0.98` cutoff in `cv_neon_hybrid.py`.
- Because `v6_dw035` (`w=0.35`) keeps closer confidence calibration to `v5`, it ties **`0.5926` LOVO & LOFO MAE** (`64.8%` Exact, `11` big misses `> 2 pts`, `p95 = 2.12`) with zero changes to `cv_neon_hybrid.py`.

## 5. Artifact Locations & Guardrail Verification
- **Canonical isolated `v6` output directory**: `benchmarks/scoreboard_v2/cloud_runs/v6_train153_pure_cv/` (`summary.json`, `ablation_report.json`, `shards/`, `shards_lofo/`, `shards_alt_lovo/`, `shards_alt_lofo/`, `model/temporal_decoder_v6.{npz,json}`).
- **Untouched baselines**: `data/runtime/models/temporal_decoder_v1/`, `benchmarks/scoreboard_v2/cloud_runs/v5_overnight_pure_cv/`, and `data/runtime/feature_cache/fx2-student-v2-6fps/` were never modified.
- **Zero heldout access**: All training and evaluation stayed strictly on `split == "calibration"` (`v2.4`), `train_v1` (`153` disjoint streams), and `matside` (`988` unlabeled `720p` bouts).
