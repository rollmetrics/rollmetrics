# Track C: Cloud Run L4 Re-Extraction (`cb092ca`) Controlled A/B Eval (Clean Calibration n=216)

- **Protocol**: `strict_calibration_only_v24_gold_clean_zero_retraining_ab (zero heldout access, $0.00 API cost)`
- **Baseline Cache (untouched)**: `/Users/redacted/Documents/code/rollmetrics/data/runtime/feature_cache/fx2-student-v2-6fps`
- **Fresh `cb092ca` Cache**: `/Users/redacted/Documents/code/rollmetrics/data/runtime/feature_cache/fx2-cb092ca-v2-6fps` (`gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cb092ca-v2-6fps/`)
- **Pure-CV Checkpoint (zero retraining)**: `/Users/redacted/Documents/code/rollmetrics/data/runtime/models/temporal_decoder_v1/temporal_decoder_v1.npz` (`V5_E3_1_P4ab_hyb5_u115_expcal_cb_w30`)
- **Matches Evaluated**: `216 / 216` (`$0.00` API spend)
- **Cloud Run L4 Execution**: `rollmetrics-fx2-cb092ca-gpu-pxmp5` + `rollmetrics-rescore-cb092ca-gpu-z4krb` (wall: `20.1 (18.3m extract + 1.8m rescore) min`, estimated GPU cost: `$6.60-$7.75 (15x L4 extract + 12x L4 rescore)`, local disk: `857 MiB (947M on disk, 216/216)`)

## 1. Upstream Perception Deltas (216 Clean Calibration Bouts)

| Perception Metric | Baseline (`fx2-student-v2-6fps`) | Fresh `cb092ca` (`fx2-cb092ca-v2-6fps`) | Delta |
| --- | ---: | ---: | ---: |
| Referee visible frames | 92.14% | 92.28% | +0.14% |
| Referee track switches (total) | 8136 | 6461 | **-20.6%** |
| Referee track switches / bout | 37.67 | 29.91 | -7.76 |
| Total `r_frame` hand crops | 29918 | 30005 | 1.003x |
| Blown-up crops (`side > 3.5 * forearm`) | 1781 | 283 | **-1498** |
| Oversized crops (`side > 220 px`) | 1101 | 342 | -759 |
| GT event coverage (`>= 1 r_frame` in `[-25s,+3s]`) | 361/388 (93.0%) | 362/388 (93.3%) | +1 (+0.3%) |
| GT event high-conf coverage (`p_points >= 0.40`) | 311/388 (80.2%) | 314/388 (80.9%) | +3 (+0.8%) |

## 2. Controlled Pure-CV `v5` Apples-to-Apples A/B (Zero Retraining, n=216)

| Variant | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | `<= 1pt` % | `<= 2pts` % | Side Cons % | Arm-Side Cons % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`fx2-student-v2-6fps`) | 0.7824 | 0.7963 | 0.00 | 1.00 | 2.50 | 3.50 | 58.8% | 78.7% | 88.4% | 99.2% | 95.2% |
| **Fresh `cb092ca` (`fx2-cb092ca-v2-6fps`)** | **0.8287** | **0.8426** | **0.00** | **1.00** | **2.50** | **3.62** | **56.9%** | **78.2%** | **87.0%** | **99.2%** | **95.2%** |
| **Delta (Fresh minus Baseline)** | **+0.0463** | +0.0463 | +0.00 | +0.00 | +0.00 | +0.12 | -1.9% | -0.5% | -1.4% | +0.0% | +0.0% |

## 3. Per-Broadcast Family Breakdown (Pure-CV `v5`, n=216)

| Broadcast Family | N | Old MAE | New MAE | Delta MAE | Old Exact % | New Exact % | Old `<= 2pt` % | New `<= 2pt` % | Ref Switches Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.6930 | **0.7368** | +0.0438 | 61.4% | 57.9% | 93.0% | 89.5% | -28.0% |
| `ibjjf_hud` | 55 | 0.9636 | **0.9455** | -0.0181 | 56.4% | 52.7% | 87.3% | 87.3% | -14.6% |
| `smoothcomp_pbjjf` | 48 | 0.9688 | **1.0208** | +0.0520 | 52.1% | 52.1% | 81.2% | 81.2% | -12.7% |
| `smoothcomp_sauevents` | 56 | 0.5357 | **0.6429** | +0.1072 | 64.3% | 64.3% | 91.1% | 89.3% | -20.8% |

## 4. Largest Per-Match Changes (Pure-CV `v5` Best-Side MAE)

### Top Improved Bouts

| Match | Family | GT `[A,B]` | Old Pred | New Pred | Old MAE | New MAE | Delta |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | `[21, 0]` | `[13, 3]` | `[19, 3]` | 5.50 | 2.50 | **-3.00** |
| `fac_ibjjf_hud_xrGlt61mQpU_04298` | `ibjjf_hud` | `[0, 14]` | `[0, 10]` | `[0, 13]` | 2.00 | 0.50 | **-1.50** |
| `fac_cbjj_hud_KferX2roQCo_02002` | `cbjj_hud` | `[8, 0]` | `[5, 0]` | `[7, 0]` | 1.50 | 0.50 | **-1.00** |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_05032` | `smoothcomp_sauevents` | `[2, 12]` | `[2, 10]` | `[2, 12]` | 1.00 | 0.00 | **-1.00** |
| `fac_smoothcomp_sauev_k7OEkJf1aVM_15020` | `smoothcomp_sauevents` | `[0, 2]` | `[0, 3]` | `[0, 2]` | 0.50 | 0.00 | **-0.50** |

### Top Regressed Bouts

| Match | Family | GT `[A,B]` | Old Pred | New Pred | Old MAE | New MAE | Delta |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_19452` | `smoothcomp_sauevents` | `[11, 4]` | `[4, 4]` | `[2, 2]` | 3.50 | 5.50 | +2.00 |
| `fac_smoothcomp_sauev_k7OEkJf1aVM_07856` | `smoothcomp_sauevents` | `[13, 0]` | `[12, 0]` | `[8, 0]` | 0.50 | 2.50 | +2.00 |
| `fac_ibjjf_hud__M8m2YiHlGw_04122` | `ibjjf_hud` | `[0, 12]` | `[0, 12]` | `[0, 8]` | 0.00 | 2.00 | +2.00 |
| `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674` | `smoothcomp_pbjjf` | `[4, 20]` | `[4, 11]` | `[4, 8]` | 4.50 | 6.00 | +1.50 |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_01770` | `smoothcomp_sauevents` | `[10, 9]` | `[6, 8]` | `[3, 8]` | 2.50 | 4.00 | +1.50 |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | `[0, 0]` | `[3, 0]` | `[6, 0]` | 1.50 | 3.00 | +1.50 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_10376` | `smoothcomp_pbjjf` | `[2, 2]` | `[2, 3]` | `[2, 5]` | 0.50 | 1.50 | +1.00 |
| `fac_cbjj_hud_KferX2roQCo_00000` | `cbjj_hud` | `[5, 0]` | `[5, 0]` | `[3, 0]` | 0.00 | 1.00 | +1.00 |
| `fac_ibjjf_hud_xrGlt61mQpU_02018` | `ibjjf_hud` | `[2, 5]` | `[5, 2]` | `[7, 2]` | 0.00 | 1.00 | +1.00 |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_18684` | `smoothcomp_sauevents` | `[0, 0]` | `[0, 0]` | `[2, 0]` | 0.00 | 1.00 | +1.00 |

## 5. Forensic Root-Cause Analysis & Promotion Recommendation

1. **Upstream perception improved on all target metrics (`1.003x` crop ratio)**:
   - Referee track switches dropped **`-20.6%`** (`8,136 -> 6,461`) across all four broadcast families (`cbjj -28.0%`, `sauev -20.8%`, `ibjjf -14.6%`, `pbjjf -12.7%`).
   - Blown-up hand crops (`side > 3.5 * forearm`) dropped **`-84.1%`** (`1,781 -> 283`), oversized crops (`> 220 px`) dropped **`-68.9%`** (`1,101 -> 342`), and high-confidence (`p_points >= 0.40`) GT scoring coverage rose **`311/388 -> 314/388` (`+0.8%`)**.
   - On `ibjjf_hud`, Pure-CV `v5` MAE improved **`0.9636 -> 0.9455` (`-0.0181`)**, led by `xrGlt61mQpU_00252` (`5.50 -> 2.50`, `-3.00` pts) and `xrGlt61mQpU_04298` (`2.00 -> 0.50`, `-1.50` pts), plus `EMwRvVZX3Vg_05032` (`1.00 -> 0.00` exact).
2. **Why zero-retraining Pure-CV `v5` overall MAE shifted `+0.0463` (`0.7824 -> 0.8287`)**:
   - **Baseline in-sample advantage**: `temporal_decoder_v1.npz` was trained on all `287` calibration bouts from `fx2-student-v2-6fps` (its in-sample clean-216 MAE is `0.7824`, compared to `0.8542` strict LOVO OOF). Borderline raises sit near the `0.396` threshold (`k7OEkJf1aVM_07856` had identical `74/74` raises and `43/43` high-conf raises yet dropped `12 -> 8`; `KferX2roQCo_00000` gained high-conf raises `37 -> 38` yet shifted `5 -> 3`).
   - **Wide-venue foreground-passerby lock-in**: On wide multi-mat `smoothcomp` venues (`EMwRvVZX3Vg_19452`: `-36` high-conf frames, `uS0oHo6GF2M_09674`: `-29` high-conf frames), a larger foreground bystander/coach (`area ~ 0.018-0.020`) temporarily took `ref_tid` and then suppressed the smaller center-mat referee (`area ~ 0.007-0.009`) via `bg_scale_w` + `1.18` hysteresis.
3. **Recommendation**:
   - Keep `fx2-student-v2-6fps` untouched as the active `v5` cache (`v5` zero-retraining MAE `0.7824` vs `0.8287`; `fx2-cb092ca-v2-6fps` remains safely isolated in GCS and locally for follow-up analysis).
   - Keep the `hand_center_and_span` MAD outlier trim (`-84.1%` blown-up crops, `99.74%` normal tiles bit-exact), and before any `v6` re-extraction, gate `bg_scale_w` by active-mat proximity (`dist <= 0.18`) so a foreground passerby cannot suppress a center-mat referee.

