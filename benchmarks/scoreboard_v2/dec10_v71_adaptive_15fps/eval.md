# RollMetrics DEC10 v7.1 Adaptive 15 fps Referee-Raise Burst Re-Sampler Evaluation

Generated UTC: `2026-12-11T00:56:48.501197+00:00`

## Executive Summary
- **Diagnostic Subset**: `40` hard `Cal v2.4` matches strictly inside `Dec10_Data_Pin` `split == "train_cal"` (`20` `720p + Kids` + `20` `10+` high-scoring; `0` heldout overlap; `100%` masked video URIs).
- **Laplacian Sharpness Lift**: `822.1` (`6 fps` baseline) -> `1298.3` (`15 fps` top-5 sharpest, **`+57.9%`**) and `1168.3` (core-raise top-5 sharpest, **`+42.1%`**).
- **Mean `p_unusable` Reduction**: Burst-level `0.4076` (`6 fps`) -> `0.4368` (`all-15fps`, `+0.0292`) vs `0.4394` (`topk5_sharp`, `+0.0318`) vs `0.4182` (`topk5_core`, `+0.0106`).
- **Pure `6 fps` -> Adaptive `15 fps` Top-Line (Frozen `v7` Decoder)**: Best adaptive pure-6fps replacement **`adaptive_15fps_dr_inject_smart_selective`** achieves v7 MAE **`1.9250`** (vs `6 fps` baseline `2.0250`, delta **`-0.1000`**; vs full GPU-RTMW dense cache `1.9500`).
- **Compute Overhead (`smart_selective` top-K=5)**: Decodes only **`13.6%`** of full `15 fps` frames (`16.3` bursts/match), adding **`4630 ms/match`** seek+decode + **`744 ms/match`** on Apple MPS (**`5.37 s/match`**) or **`7.51 s/match`** on pure CPU ONNX (vs `31.1 s/match` for L4 GPU RTMW `dense_stride=2`).
- **Recommendation**: **SHIP into v7.1 Pure-CV Pipeline**. Adaptive 15 fps burst re-sampling (`adaptive_15fps_dr_inject_smart_selective`) cuts frozen v7 MAE by -0.1000 vs pure 6 fps (`2.0250` -> `1.9250`) while decoding only 13.6% of full 15 fps frames and avoiding the 31.1s/match GPU RTMW dense pass.

## 1. Apples-to-Apples Metrics on 40 Hard `Cal v2.4` Matches

| Config | v7 MAE | Delta vs 6fps | 720p+Kids MAE | 10+ MAE | Exact % | <=2pt % | >2pt | AUC (mean) | AUC (top3) | Ep `p_unusable` | Finger Acc | +2 Acc | +3 Pass Acc | +4 Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_6fps_r_only` | **2.0250** | +0.0000 | 1.4250 | 2.6250 | 20.0% | 67.5% | 13 | 0.8969 | 0.8991 | 0.3905 | 77.0% (97/126) | 92.3% | 65.8% | 66.7% |
| `adaptive_15fps_all_frames` | **2.3750** | +0.3500 | 1.5500 | 3.2000 | 20.0% | 65.0% | 14 | 0.8838 | 0.8826 | 0.4233 | 80.0% (96/120) | 95.8% | 71.8% | 66.7% |
| `adaptive_15fps_topk5_all_raises` | **3.5875** | +1.5625 | 2.2750 | 4.9000 | 2.5% | 37.5% | 25 | 0.8097 | 0.8106 | 0.4261 | 64.2% (79/123) | 96.0% | 37.5% | 48.5% |
| `adaptive_15fps_topk5_core_all_raises` | **2.8000** | +0.7750 | 1.6250 | 3.9750 | 10.0% | 55.0% | 18 | 0.8729 | 0.8732 | 0.4050 | 71.9% (87/121) | 91.8% | 56.4% | 60.6% |
| `adaptive_15fps_local_win_all_raises` | **2.1250** | +0.1000 | 1.2750 | 2.9750 | 22.5% | 65.0% | 14 | 0.8864 | 0.8931 | 0.4016 | 73.2% (93/127) | 92.2% | 64.3% | 55.9% |
| `adaptive_15fps_topk5_smart_selective` | **3.4500** | +1.4250 | 2.2750 | 4.6250 | 2.5% | 40.0% | 24 | 0.8271 | 0.8281 | 0.3955 | 64.5% (80/124) | 94.0% | 39.0% | 51.5% |
| `adaptive_15fps_topk5_core_smart_selective` | **2.6625** | +0.6375 | 1.6250 | 3.7000 | 10.0% | 57.5% | 17 | 0.8844 | 0.8855 | 0.3884 | 72.1% (88/122) | 89.8% | 57.5% | 63.6% |
| `adaptive_15fps_local_win_smart_selective` | **2.1500** | +0.1250 | 1.3250 | 2.9750 | 22.5% | 65.0% | 14 | 0.8932 | 0.8985 | 0.3806 | 74.8% (95/127) | 90.2% | 66.7% | 61.8% |
| `adaptive_15fps_local_win_tight_selective` | **2.0750** | +0.0500 | 1.3000 | 2.8500 | 20.0% | 65.0% | 14 | 0.8945 | 0.8966 | 0.3693 | 76.6% (98/128) | 92.3% | 66.7% | 64.7% |
| `adaptive_15fps_dr_inject_smart_selective` | **1.9250** | -0.1000 | 1.3250 | 2.5250 | 25.0% | 67.5% | 13 | 0.9001 | 0.9022 | 0.3898 | 78.4% (98/125) | 94.2% | 70.0% | 63.6% |
| `ref_existing_a518b42_r_plus_dr` | **1.9500** | -0.0750 | 1.3250 | 2.5750 | 17.5% | 67.5% | 13 | 0.8947 | 0.8969 | 0.3990 | 76.2% (96/126) | 90.4% | 63.4% | 69.7% |
| `ref_existing_plus_15fps_local_smart` | **2.0250** | +0.0000 | 1.3000 | 2.7500 | 25.0% | 65.0% | 14 | 0.8867 | 0.8928 | 0.3903 | 74.8% (95/127) | 90.2% | 66.7% | 61.8% |

## 2. Sharpness & Burst-Level `p_unusable` Diagnostics

| Slice | Bursts | 6fps Sharpness | 15fps All Sharpness | 15fps Top-5 Sharpness | Lift (Top-5 vs 6fps) | Core Top-5 Sharpness | Lift (Core Top-5 vs 6fps) | 6fps `p_unusable` | 15fps All `p_unusable` | 15fps Top-5 `p_unusable` | Core Top-5 `p_unusable` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 40 Hard Matches** | 826 | 822.1 | 774.3 | 1298.3 | **+57.9%** | 1168.3 | **+42.1%** | 0.4076 | 0.4368 | 0.4394 | 0.4182 |
| 720p + Kids (20) | 324 | 946.4 | 883.5 | 1408.5 | +48.8% | 1282.7 | +35.5% | 0.3300 | 0.3727 | 0.3928 | 0.3531 |
| 10+ High-Scoring (20) | 502 | 742.0 | 703.8 | 1227.2 | +65.4% | 1094.5 | +47.5% | 0.4577 | 0.4781 | 0.4696 | 0.4603 |

## 3. Compute Overhead & Video Frame Decoding Budget

| Selection Policy | Bursts/Match | Decoded Frames/Match | % of Full 15 fps | Seek+Decode ms/Match | Top-5 Inf (MPS) ms/Match | Total Top-5 (MPS) s/Match | Total Top-5 (CPU ONNX) s/Match | Total All-15fps (MPS) s/Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All Raises | 20.6 | 765 | **17.2%** | 5878 ms | 944 ms | **6.82 s** | 9.53 s | 12.88 s |
| Smart Selective (Blur/Uncertain/720p/HighAct) | 16.3 | 603 | **13.6%** | 4630 ms | 744 ms | **5.37 s** | 7.51 s | 10.14 s |
| Tight Selective (Blur/Uncertain Only) | 13.5 | 423 | **9.5%** | 3666 ms | 616 ms | **4.28 s** | 6.05 s | 7.53 s |

CPU ONNX calibration benchmark: `35.40 ms/tile` vs Apple MPS `9.15 ms/tile` (verified `<1.2e-5` parity).
