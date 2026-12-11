# Track 3: RollMetrics Pure-CV v8 Evaluation Report (Adaptive 15 fps Burst Re-Sampling, 410 `train_cal`, `$0.00` API)

Generated UTC: `2026-12-11T04:32:38.380167+00:00`

## Executive Summary
- **Dataset & Zero-Leakage Guardrail**: Strictly `Dec10_Data_Pin` `split == "train_cal"` (`410` Gold HD matches across `50` streams) plus `952` Pillar 8 matside bouts. Zero overlap (`0`) with locked heldout streams (`9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk, sbbnwGeUhfI, yKYIlLbQMvk`). 100% masked video inputs; `$0.00` API spend.
- **Selected Winner**: **`v8c_merged_dr`** (`ensemble_k=5`, `epochs=60`, isolated 15 fps cache `data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug`).
- **Full `410` `train_cal` (`v8` vs `v7a`)**:
  - 5-Fold Stream-Grouped CV: **`0.8902`** vs `v7a` `0.8890` (delta **`+0.0012`**), Exact `53.9%`, `<=2pt 87.6%`, `>2pt 51`, Val Acc `83.8%`.
  - Strict 4-Fold LOFO: **`0.9122`** vs `v7a` `0.9207` (delta **`-0.0085`**), Exact `52.9%`, `<=2pt 87.3%`, `>2pt 52`, Val Acc `83.2%`.
- **Apples-to-Apples `Cal v2.4 (216)` Slice (`v8` vs `v7a`)**: **`0.8843`** 5-Fold Stream-CV (`+0.0047` vs `v7a` `0.8796`) / **`0.8935`** Strict LOFO (`+0.0046` vs `v7a` `0.8889`).
- **Frozen Production Checkpoint & OOF Export**: `benchmarks/scoreboard_v2/cloud_runs/dec10_v8_pure_cv/model/temporal_decoder_v8.npz` and `benchmarks/scoreboard_v2/cloud_runs/dec10_v8_pure_cv/oof_train_cal_410.json`.

## 1. Stage 3a: Multi-Scale Crop TTA Ablation (40 Hard `Cal v2.4` Matches, Frozen `v7`)

- **Decision**: `keep_tta=False` -> **`chosen_cache_mode=1x`** (1.0x MAE `1.9250`, TTA-prob MAE `1.9250`, TTA-emb MAE `1.9250`, delta `+0.0000`).
- **Latency/Match (MPS)**: decode `16405 ms` + 1.0x inf `1392 ms` (`17.80 s` total) vs 2-scale TTA inf `2595 ms` (`+1203 ms`, `19.00 s` total).

| Config | Frozen v7 MAE | 720p+Kids MAE | 10+ MAE | Exact % | <=2pt % | AUC (mean) | Finger Acc | +3 Pass Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_6fps_r_only` | **2.0250** | 1.4250 | 2.6250 | 20.0% | 67.5% | 0.8969 | 77.0% | 65.8% |
| `ref_existing_a518b42_r_plus_dr` | **1.9500** | 1.3250 | 2.5750 | 17.5% | 67.5% | 0.8947 | 76.2% | 63.4% |
| `adaptive_15fps_1x` | **1.9250** | 1.3250 | 2.5250 | 25.0% | 67.5% | 0.9001 | 78.4% | 70.0% |
| `adaptive_15fps_tta2_prob` | **1.9250** | 1.3250 | 2.5250 | 25.0% | 67.5% | 0.8994 | 78.4% | 70.0% |
| `adaptive_15fps_tta2_emb` | **1.9250** | 1.3250 | 2.5250 | 25.0% | 67.5% | 0.8994 | 78.4% | 70.0% |

## 2. Stage 3b: Isolated `410/410` `train_cal` 15 fps Feature Cache Build

- **Cache Dir**: `data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug` (`410/410` verified `.npz`, `1582.1 MB`, mode `1x`, temp dir `/tmp/rm_v8_15fps/` verified empty).
- **Build Time & Frame Budget**: `2285.0 s` wall-time (`15.3/19.9` bursts/match, decoding only **`11.9%`** of full 15 fps frames; `15100 ms` decode + `1446 ms` MPS inf per match).
- **Sharpness Lift (`410` matches)**: `749.3` (6 fps) -> **`1104.3`** (15 fps core top-5, **`+47.4%`**).
- **Finger & `+3` Guard-Pass Lift (`410` matches, frozen `v7`)**: Overall finger acc `77.7%` (6fps-r) / `77.5%` (ref-6fps+dr) -> **`78.0%`** (15fps-v8); `+3` pass acc `67.7%` -> **`68.9%`** (`+1.24 pp` vs 6fps-r, `+2.22 pp` vs ref-6fps+dr); frozen v7 MAE `0.8524` -> `0.8451` (ref GPU-dense `0.8061`).

## 3. Stage 3c: `Pure-CV v8` vs `Pure-CV v7a` on Full `410` `train_cal`

### Stratified 5-Fold Stream-Grouped CV (`410` Matches, `50` Streams)
| Model | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE | Rec | F1 | Val Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v7a` (6 fps scaleaug baseline) | 410 | **0.8890** | 1.1817 | 0.00 | 1.00 | 2.50 | 4.00 | 53.9% | 75.1% | 87.8% | 50 | 91.6% | 3.364 | 64.9% | 66.4% | 83.9% |
| `v8a` | 410 | **0.9122** | 1.2024 | 0.00 | 1.50 | 2.50 | 3.77 | 52.2% | 73.9% | 88.0% | 49 | 91.8% | 3.333 | 65.2% | 66.2% | 82.6% |
| **`v8c_merged_dr` (Winner)** | 410 | **0.8902** | 1.1829 | 0.00 | 1.50 | 2.50 | 3.50 | 53.9% | 74.6% | 87.6% | 51 | 91.6% | 3.318 | 65.4% | 66.7% | 83.8% |

### Strict Zero-Family-Overlap 4-Fold LOFO (`410` Matches, `4` HUD Families)
| Model | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE | Rec | F1 | Val Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v7a` (6 fps scaleaug baseline) | 410 | **0.9207** | 1.2110 | 0.00 | 1.50 | 2.55 | 4.00 | 52.7% | 73.9% | 87.6% | 51 | 91.4% | 3.409 | 64.0% | 65.8% | 83.5% |
| `v8a` | 410 | **0.9512** | 1.2463 | 0.00 | 1.50 | 3.00 | 3.77 | 52.4% | 72.4% | 86.6% | 55 | 91.4% | 3.485 | 64.3% | 66.0% | 82.6% |
| **`v8c_merged_dr` (Winner)** | 410 | **0.9122** | 1.2049 | 0.00 | 1.50 | 2.50 | 3.50 | 52.9% | 73.7% | 87.3% | 52 | 91.5% | 3.394 | 64.7% | 66.2% | 83.2% |

## 4. Nested Multi-Perception Pure-CV Ensembles (`$0.00`/Match)

### A. `Cal v2.4 (216)` Slice (`v5` `student_v2` + `v7` `6 fps scaleaug` + `v8` `15 fps scaleaug`, vs prior record `0.8380`)
| Model / Ensemble | Protocol | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5` standalone (`student_v2`) | 12-Fold LOVO | 216 | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 27 | 99.3% | 4.147 |
| `v7a` standalone (`6 fps scaleaug`) | 5-Fold Stream-CV | 216 | **0.8796** | 0.8935 | 0.00 | 1.00 | 2.50 | 3.50 | 53.2% | 75.9% | 88.9% | 24 | 99.3% | 3.676 |
| `v8` standalone (`15 fps scaleaug`) | 5-Fold Stream-CV | 216 | **0.8843** | 0.8981 | 0.00 | 1.50 | 2.50 | 3.50 | 52.8% | 74.5% | 88.4% | 25 | 99.3% | 3.647 |
| `v7a` standalone (`6 fps scaleaug`) | Strict 4-Fold LOFO | 216 | **0.8889** | 0.9028 | 0.00 | 1.12 | 2.50 | 3.50 | 53.2% | 75.0% | 88.4% | 25 | 99.3% | 3.765 |
| `v8` standalone (`15 fps scaleaug`) | Strict 4-Fold LOFO | 216 | **0.8935** | 0.9074 | 0.00 | 1.12 | 2.50 | 3.50 | 52.3% | 75.0% | 88.0% | 26 | 99.3% | 3.735 |
| **`v5 + v8` (1-to-1 Event Fusion)** | Strict Nested 12-Fold LOVO | 216 | **0.8287** | 0.8426 | 0.00 | 1.00 | 2.50 | 3.12 | 56.0% | 75.9% | 88.0% | 26 | 99.3% | 3.676 |
| **`v5 + v8` (1-to-1 Event Fusion)** | Strict Nested 12-Fold LOVO (Zero-Param Balanced) | 216 | **0.8194** | 0.8333 | 0.00 | 1.00 | 2.50 | 3.12 | 56.0% | 76.4% | 88.4% | 25 | 99.3% | 3.559 |
| **`v5 + v7 + v8` (1-to-1 Event Fusion)** | Strict Nested 12-Fold LOVO | 216 | **0.8310** | 0.8449 | 0.00 | 1.00 | 2.50 | 3.12 | 55.6% | 75.9% | 88.0% | 26 | 99.3% | 3.676 |
| **`v5 + v7 + v8` (1-to-1 Event Fusion)** | Strict Nested 12-Fold LOVO (Zero-Param Balanced) | 216 | **0.8218** | 0.8356 | 0.00 | 1.00 | 2.50 | 3.12 | 55.6% | 76.4% | 88.4% | 25 | 99.3% | 3.559 |
| **`v5 + v8` (1-to-1 Event Fusion)** | Strict Nested 5-Fold Stream-CV | 216 | **0.8287** | 0.8426 | 0.00 | 1.00 | 2.50 | 3.12 | 56.0% | 75.9% | 88.0% | 26 | 99.3% | 3.676 |
| **`v5 + v8` (1-to-1 Event Fusion)** | Strict Nested 5-Fold Stream-CV (Zero-Param Balanced) | 216 | **0.8194** | 0.8333 | 0.00 | 1.00 | 2.50 | 3.12 | 56.0% | 76.4% | 88.4% | 25 | 99.3% | 3.559 |
| **`v5 + v7 + v8` (1-to-1 Event Fusion)** | Strict Nested 5-Fold Stream-CV | 216 | **0.8310** | 0.8449 | 0.00 | 1.00 | 2.50 | 3.12 | 55.6% | 75.9% | 88.0% | 26 | 99.3% | 3.676 |
| **`v5 + v7 + v8` (1-to-1 Event Fusion)** | Strict Nested 5-Fold Stream-CV (Zero-Param Balanced) | 216 | **0.8218** | 0.8356 | 0.00 | 1.00 | 2.50 | 3.12 | 55.6% | 76.4% | 88.4% | 25 | 99.3% | 3.559 |
| `v5 + v7` (1-to-1 Event Fusion) | Strict Nested 12-Fold LOVO | 216 | **0.8426** | 0.8565 | 0.00 | 1.00 | 2.50 | 3.12 | 55.1% | 76.4% | 87.5% | 27 | 99.3% | 3.765 |
| `v5 + v7` (1-to-1 Event Fusion) | Strict Nested 12-Fold LOVO (Zero-Param Balanced) | 216 | **0.8333** | 0.8472 | 0.00 | 1.00 | 2.50 | 3.12 | 55.1% | 76.9% | 88.0% | 26 | 99.3% | 3.647 |
| `v7 + v8` (1-to-1 Event Fusion) | Strict Nested 5-Fold Stream-CV | 216 | **0.8611** | 0.8796 | 0.00 | 1.00 | 2.50 | 3.50 | 54.2% | 75.9% | 88.4% | 25 | 98.6% | 3.529 |
| `v7 + v8` (1-to-1 Event Fusion) | Strict Nested 5-Fold Stream-CV (Zero-Param Balanced) | 216 | **0.8611** | 0.8796 | 0.00 | 1.00 | 2.50 | 3.50 | 54.2% | 75.9% | 88.4% | 25 | 98.6% | 3.559 |
| `v7 + v8` (Posterior Mean) | Strict Nested 4-Fold LOFO | 216 | **0.9028** | 0.9167 | 0.00 | 1.00 | 2.50 | 3.50 | 51.4% | 75.5% | 87.5% | 27 | 99.3% | 3.735 |
| `v7 + v8` (Posterior Mean) | Strict Nested 4-Fold LOFO (Zero-Param Balanced) | 216 | **0.9167** | 0.9306 | 0.00 | 1.50 | 2.50 | 3.50 | 50.9% | 74.5% | 87.0% | 28 | 99.3% | 3.765 |

### B. Full `410` `train_cal` Ensemble (`v7` `6 fps` + `v8` `15 fps`)
| Model / Ensemble | Protocol | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v7 + v8` (Posterior Mean)** | Strict Nested 5-Fold Stream-CV | 410 | **0.8841** | 1.1793 | 0.00 | 1.00 | 2.50 | 3.77 | 52.7% | 75.1% | 87.8% | 50 | 91.5% | 3.288 |
| **`v7 + v8` (Posterior Mean)** | Strict Nested 5-Fold Stream-CV (50/50 Zero-Param) | 410 | **0.8854** | 1.1805 | 0.00 | 1.38 | 2.50 | 3.77 | 52.4% | 74.9% | 87.6% | 51 | 91.6% | 3.333 |
| **`v7 + v8` (1-to-1 Event Fusion)** | Strict Nested 5-Fold Stream-CV | 410 | **0.8902** | 1.1902 | 0.00 | 1.50 | 2.50 | 3.50 | 54.1% | 74.4% | 87.8% | 50 | 91.1% | 3.242 |
| **`v7 + v8` (1-to-1 Event Fusion)** | Strict Nested 5-Fold Stream-CV (50/50 Zero-Param) | 410 | **0.8927** | 1.1927 | 0.00 | 1.50 | 2.50 | 3.50 | 53.9% | 74.4% | 87.8% | 50 | 91.1% | 3.258 |
| **`v7 + v8` (Posterior Mean)** | Strict Nested 4-Fold LOFO | 410 | **0.9061** | 1.2012 | 0.00 | 1.50 | 2.50 | 3.50 | 51.5% | 74.6% | 87.6% | 51 | 91.5% | 3.348 |
| **`v7 + v8` (Posterior Mean)** | Strict Nested 4-Fold LOFO (50/50 Zero-Param) | 410 | **0.9305** | 1.2207 | 0.00 | 1.50 | 2.50 | 3.77 | 50.7% | 73.7% | 87.3% | 52 | 91.5% | 3.409 |
| `v7 + v8` (1-to-1 Event Fusion) | Strict Nested 4-Fold LOFO | 410 | **0.9280** | 1.2232 | 0.00 | 1.50 | 2.50 | 4.00 | 53.2% | 72.9% | 87.3% | 52 | 91.1% | 3.364 |
| `v7 + v8` (1-to-1 Event Fusion) | Strict Nested 4-Fold LOFO (50/50 Zero-Param) | 410 | **0.9293** | 1.2244 | 0.00 | 1.50 | 2.50 | 4.00 | 53.2% | 72.9% | 87.3% | 52 | 91.1% | 3.364 |

## 5. Winner (`v8c_merged_dr`) Detailed Breakdown: 5-Fold Stream-CV

| Slice | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall `train_cal` (410)** | 410 | **0.8902** | 1.1829 | 0.00 | 1.50 | 2.50 | 3.50 | 53.9% | 74.6% | 87.6% | 51 | 91.6% | 3.318 |
| Age: `adult_master` | 283 | **0.9205** | 1.3375 | 0.00 | 1.50 | 2.90 | 4.00 | 52.3% | 74.2% | 87.3% | 36 | 88.3% | 3.600 |
| Age: `kids` | 127 | **0.8228** | 0.8386 | 0.00 | 1.00 | 2.50 | 3.00 | 57.5% | 75.6% | 88.2% | 15 | 98.7% | 2.885 |
| Resolution: `1080p` | 267 | **0.8333** | 1.0094 | 0.00 | 1.00 | 2.50 | 3.50 | 53.9% | 75.3% | 89.5% | 28 | 95.7% | 2.971 |
| Resolution: `720p` | 143 | **0.9965** | 1.5070 | 0.00 | 1.50 | 3.00 | 4.50 | 53.8% | 73.4% | 83.9% | 23 | 84.1% | 3.688 |
| HUD: `cbjj_hud` | 113 | **0.8053** | 0.8230 | 0.00 | 1.00 | 2.00 | 3.20 | 51.3% | 76.1% | 90.3% | 11 | 98.4% | 3.000 |
| HUD: `ibjjf_hud` | 114 | **0.7763** | 1.3114 | 0.00 | 1.00 | 2.00 | 3.17 | 60.5% | 78.1% | 90.4% | 11 | 88.8% | 2.808 |
| HUD: `smoothcomp_pbjjf` | 71 | **1.2394** | 1.5634 | 0.50 | 2.00 | 3.50 | 4.75 | 46.5% | 64.8% | 81.7% | 13 | 92.1% | 4.214 |
| HUD: `smoothcomp_sauevents` | 112 | **0.8705** | 1.1741 | 0.00 | 1.00 | 3.00 | 3.72 | 54.5% | 75.9% | 85.7% | 16 | 88.2% | 3.500 |
| Bucket: `zero_0` | 116 | **0.1552** | 0.1552 | 0.00 | 0.00 | 0.50 | 1.50 | 89.7% | 94.0% | 100.0% | 0 | 100.0% | n/a |
| Bucket: `low_2_4` | 109 | **0.4083** | 0.5183 | 0.00 | 1.00 | 1.00 | 2.00 | 65.1% | 91.7% | 98.2% | 2 | 93.2% | n/a |
| Bucket: `mid_5_9` | 95 | **1.1000** | 1.4895 | 1.00 | 1.75 | 2.80 | 3.50 | 32.6% | 64.2% | 85.3% | 14 | 90.8% | n/a |
| Bucket: `high_10_14` | 57 | **1.5526** | 2.2018 | 1.00 | 2.00 | 3.20 | 4.10 | 24.6% | 50.9% | 75.4% | 14 | 92.9% | n/a |
| Bucket: `blowout_15p` | 33 | **3.3182** | 4.3485 | 3.00 | 4.50 | 5.50 | 7.40 | 3.0% | 21.2% | 36.4% | 21 | 87.5% | 3.318 |
| Slice: `Cal v2.4 (216)` | 216 | **0.8843** | 0.8981 | 0.00 | 1.50 | 2.50 | 3.50 | 52.8% | 74.5% | 88.4% | 25 | 99.3% | 3.647 |
| Slice: `train_v1 (127)` | 127 | **0.9528** | 1.2756 | 0.00 | 1.50 | 3.20 | 4.00 | 53.5% | 73.2% | 85.0% | 19 | 89.7% | 4.214 |
| Slice: `Promoted HD (67)` | 67 | **0.7910** | 1.9254 | 0.00 | 1.00 | 2.20 | 3.00 | 58.2% | 77.6% | 89.6% | 7 | 69.8% | 2.000 |

## 6. Winner (`v8c_merged_dr`) Detailed Breakdown: Strict 4-Fold LOFO

| Slice | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall `train_cal` (410)** | 410 | **0.9122** | 1.2049 | 0.00 | 1.50 | 2.50 | 3.50 | 52.9% | 73.7% | 87.3% | 52 | 91.5% | 3.394 |
| Age: `adult_master` | 283 | **0.9717** | 1.3887 | 0.50 | 1.50 | 2.50 | 4.00 | 49.5% | 72.1% | 86.6% | 38 | 88.2% | 3.725 |
| Age: `kids` | 127 | **0.7795** | 0.7953 | 0.00 | 1.00 | 2.50 | 3.00 | 60.6% | 77.2% | 89.0% | 14 | 98.7% | 2.885 |
| Resolution: `1080p` | 267 | **0.8521** | 1.0318 | 0.00 | 1.50 | 2.50 | 3.35 | 53.2% | 73.8% | 89.1% | 29 | 95.6% | 2.912 |
| Resolution: `720p` | 143 | **1.0245** | 1.5280 | 0.00 | 1.50 | 3.00 | 4.50 | 52.4% | 73.4% | 83.9% | 23 | 84.1% | 3.906 |
| HUD: `cbjj_hud` | 113 | **0.8761** | 0.8938 | 0.50 | 1.50 | 2.40 | 3.20 | 48.7% | 71.7% | 89.4% | 12 | 98.4% | 3.000 |
| HUD: `ibjjf_hud` | 114 | **0.7763** | 1.3202 | 0.00 | 1.00 | 2.00 | 3.17 | 60.5% | 78.1% | 90.4% | 11 | 88.8% | 2.731 |
| HUD: `smoothcomp_pbjjf` | 71 | **1.2465** | 1.5563 | 0.50 | 2.00 | 3.50 | 4.75 | 46.5% | 66.2% | 81.7% | 13 | 92.1% | 4.500 |
| HUD: `smoothcomp_sauevents` | 112 | **0.8750** | 1.1786 | 0.00 | 1.00 | 3.00 | 3.50 | 53.6% | 75.9% | 85.7% | 16 | 88.1% | 3.667 |
| Bucket: `zero_0` | 116 | **0.1767** | 0.1767 | 0.00 | 0.00 | 1.00 | 1.50 | 87.1% | 94.0% | 100.0% | 0 | 100.0% | n/a |
| Bucket: `low_2_4` | 109 | **0.4633** | 0.5734 | 0.00 | 1.00 | 1.50 | 2.00 | 62.4% | 88.1% | 97.2% | 3 | 93.2% | n/a |
| Bucket: `mid_5_9` | 95 | **1.0947** | 1.4842 | 1.00 | 1.75 | 2.80 | 3.50 | 36.8% | 64.2% | 85.3% | 14 | 90.6% | n/a |
| Bucket: `high_10_14` | 57 | **1.5263** | 2.1930 | 1.50 | 2.00 | 3.00 | 4.10 | 21.1% | 49.1% | 75.4% | 14 | 92.9% | n/a |
| Bucket: `blowout_15p` | 33 | **3.3939** | 4.3939 | 3.00 | 4.50 | 5.50 | 7.40 | 3.0% | 24.2% | 36.4% | 21 | 87.5% | 3.394 |
| Slice: `Cal v2.4 (216)` | 216 | **0.8935** | 0.9074 | 0.00 | 1.12 | 2.50 | 3.50 | 52.3% | 75.0% | 88.0% | 26 | 99.3% | 3.735 |
| Slice: `train_v1 (127)` | 127 | **1.0157** | 1.3307 | 0.00 | 1.50 | 3.00 | 4.50 | 50.4% | 69.3% | 84.3% | 20 | 89.4% | 4.286 |
| Slice: `Promoted HD (67)` | 67 | **0.7761** | 1.9254 | 0.00 | 1.00 | 2.00 | 3.00 | 59.7% | 77.6% | 91.0% | 6 | 69.8% | 2.056 |
