# Calibration `v2.4` (`254` Matches / Clean `216`) `a518b42` L4 Feature Cache & `hand_student_v2` Telemetry

- **Protocol**: `strict_calibration_v24_only_a518b42 (zero heldout access, masked HD only)`
- **Dataset**: `knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl` (`254` raw, `232` `verified_inclip`, `216` clean; `169` at 1080p, `85` at 720p; `134` `hudmask_v2`, `120` `hudmask_v1`)
- **Code Commit**: `7bd59ae` (includes `a518b42` proximity-gated `ActiveMatRoleTracker` and `cb092ca` MAD hand-crop span trim)
- **GCS Materialized Cache**: `gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cal-a518b42-6fps/`
- **GCS Raw / Overlays**: `gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cal-a518b42-raw-6fps/` and `gs://rollmetrics-ibjjf-vault/feature_cache/fx2_cal_a518b42_student_v2_overlay/`
- **Local Synced Cache**: `data/runtime/feature_cache/fx2-cal-a518b42-6fps/` (`1054.8 MiB` / `1.1G`, `254/254`, `0` schema errors, verified with `resolve_bout_npz_path`)
- **Cloud Run L4 Execution (`europe-west4`)**:
  - Extract (`15x L4`, 3 workers/GPU): `rollmetrics-fx2-cal-a518b42-gpu-rf4qd` (`1347.6s` / `22.5 min`, `4.83` L4-hrs)
  - `hand_student_v2` Multiframe Rescore (`12x L4`): `rollmetrics-rescore-cal-a518b42-gpu-25hrh` (`119.6s` / `2.0 min`, `0.32` L4-hrs)
  - Combined Wall / GPU-Hours / Estimated Cost: `24.5 min`, `5.15` L4-hrs, `~$6.44-$7.47` (`$0.00` Gemini API spend)

## Overall Completeness & Quality (`254 / 254` Calibration Matches)

| Metric | Value |
| --- | ---: |
| Verified matches (Raw / `verified_inclip` / Clean) | `254 / 254` / `232 / 232` / `216 / 216` (`100.0%`) |
| Matches with `>= 1` captured raise | `254 / 254` (`100.0%`) |
| Total sampled frames (`6 fps`) | `411,096` |
| Referee visible fraction | `93.25%` |
| Referee track switches (total / per bout) | `8,671` (`34.14 / bout`) |
| Total `r_frame` crops / `dr_t` dense crops | `37,702` (`148.4 / bout`) / `100,704` (`396.5 / bout`) |
| Blown-up hand crops (`side > 3.5 * forearm`) | `344 / 37,702` (`0.91%`) |
| Oversized hand crops (`side > 220 px`) | `559 / 37,702` (`1.48%`) |
| `hand_student_v2` scored tile coverage (`r_ps`, `r_pv`, `r_emb` float16 768-d) | `37,702 / 37,702` (`100.0%`) |
| Mean `p_points` / `frac(p_points >= 0.40)` / Mean `p_unusable` | `0.2599` / `24.98%` / `0.3074` |

## Clean `216` 3-Way Comparison (Baseline vs `cb092ca` vs `a518b42`)

| Metric | Baseline (`fx2-student-v2-6fps`) | Old `cb092ca` (`fx2-cb092ca-v2-6fps`) | Fresh `a518b42` (`fx2-cal-a518b42-6fps`) | `a518b42` vs Baseline |
| --- | ---: | ---: | ---: | ---: |
| Referee visible % | `92.14%` | `92.28%` | `92.83%` | `+0.69 pp` |
| Referee track switches (total / bout) | `8,136` (`37.67`) | `6,461` (`29.91`) | `6,833` (`31.63`) | `-16.0%` (`-1,303`) |
| Blown-up crops (`side > 3.5 * forearm`) | `1,781` (`5.95%`) | `283` (`0.94%`) | `281` (`0.93%`) | `-84.2%` (`-1,500`) |
| Oversized crops (`side > 220 px`) | `1,101` (`3.68%`) | `342` (`1.14%`) | `340` (`1.13%`) | `-69.1%` (`-761`) |
| Total `r_frame` crops (`crop ratio`) | `29,918` (`1.000x`) | `30,005` (`1.003x`) | `30,118` (`1.007x`) | `+200` |
| GT scoring events covered (any raise) | `361 / 388` (`93.04%`) | `362 / 388` (`93.30%`) | `362 / 388` (`93.30%`) | `+1` |
| GT scoring events covered (`p_points >= 0.40`) | `311 / 388` (`80.15%`) | `314 / 388` (`80.93%`) | `314 / 388` (`80.93%`) | `+3` |
| Mean `p_points` / `frac >= 0.40` / Mean `p_unusable` | `0.2614` / `25.18%` / `0.2973` | `0.2573` / `24.88%` / `0.3103` | `0.2582` / `24.97%` / `0.3110` | `mean p_pts -0.0032` |

## Clean `216` Per-Broadcast Family Breakdown (Baseline -> `cb092ca` -> `a518b42`)

| Broadcast Family | N | Ref Vis % | Ref Switches | Blown-Up (`> 3.5x` FA) | GT `p >= 0.40` Hits |
| --- | ---: | --- | --- | --- | --- |
| `cbjj_hud` | 57 | `89.14%` -> `89.33%` -> `89.84%` | `2,954` -> `2,127` -> `2,286` | `937` -> `156` -> `157` | `77` -> `77` -> `77` / `96` |
| `ibjjf_hud` | 55 | `90.96%` -> `91.03%` -> `91.59%` | `2,477` -> `2,116` -> `2,238` | `345` -> `51` -> `49` | `106` -> `108` -> `107` / `128` |
| `smoothcomp_pbjjf` | 48 | `95.83%` -> `96.17%` -> `96.70%` | `939` -> `820` -> `821` | `254` -> `51` -> `51` | `64` -> `65` -> `65` / `90` |
| `smoothcomp_sauevents` | 56 | `95.70%` -> `95.68%` -> `96.31%` | `1,766` -> `1,398` -> `1,488` | `245` -> `25` -> `24` | `64` -> `64` -> `65` / `74` |

## Spot-Check Verification: Wide Smoothcomp Regressions & `cb092ca` Wins

| Match ID | Role | Ref Vis % (Base -> `cb092ca` -> `a518b42`) | High-Conf Raises (`p >= 0.40`) | GT `p >= 0.40` Hits | Blown-Up (`> 3.5x` FA) |
| --- | --- | --- | --- | --- | --- |
| `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674` | `regression_smoothcomp_pbjjf` | `96.9%` -> `96.9%` -> `97.0%` | `151` -> `127` -> `155` | `4` -> `4` -> `4` / `6` | `5` -> `0` -> `0` |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_19452` | `regression_smoothcomp_sauevents` | `99.9%` -> `99.8%` -> `99.8%` | `76` -> `40` -> `82` | `2` -> `0` -> `2` / `3` | `3` -> `0` -> `0` |
| `fac_ibjjf_hud_xrGlt61mQpU_00252` | `cb092ca_win_W03_ibjjf` | `91.2%` -> `90.0%` -> `92.6%` | `90` -> `113` -> `118` | `3` -> `5` -> `5` / `7` | `15` -> `4` -> `4` |
| `fac_cbjj_hud_chfbGb6-kEg_06468` | `cb092ca_win_W02_cbjj` | `94.3%` -> `95.6%` -> `95.5%` | `66` -> `63` -> `63` | `4` -> `4` -> `4` / `6` | `11` -> `4` -> `4` |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_11832` | `cb092ca_win_Z15_sauevents` | `99.8%` -> `99.8%` -> `99.8%` | `86` -> `86` -> `86` | `2` -> `2` -> `2` / `4` | `7` -> `0` -> `0` |
