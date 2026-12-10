# RollMetrics DEC10 `v7` Adv/Pen & IBJJF Tie-Break Evaluation (`Dec10_Data_Pin` `train_cal`, `n=410`)

Generated UTC: `2026-12-10T21:17:43.978423+00:00`

## Corpus & Zero-Leakage Audit (`$0.00` Gemini API Spend)
- **Dataset**: `Dec10_Data_Pin/matches_gold.jsonl`, strictly `split == 'train_cal'` (`410` Gold HD matches across `50` unique streams and `4` broadcast families).
- **Zero heldout access**: Asserted `0` matches with `split == 'heldout'` and `0` matches from the 6 locked heldout streams (`9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk, sbbnwGeUhfI, yKYIlLbQMvk`).
- **Feature caches**: `a518b42 + scaleaug` (`calibration_v24=216`, `train_v1=127`, `heldout_v22(train_cal)=67`).
- **Blind state context (`cv_decision1_states.jsonl`)**: `410/410` matched; strictly filtered to blind CV keyframe reasons (`match_start`, `fx2_change_point`, `quiet_interval_fill`, `periodic`, `uniform`), excluding GT-sampled `pre_score`/`at_score` keyframes.
- **Selected frozen `v7` model**: `v2_48d_nested_tuned` trained on all `410` `train_cal` matches (`benchmarks/scoreboard_v2/dec10_v7_adv_pen/model_v7_train_cal_410.npz`).

## 1. Advantages Ablations Across All `410` `train_cal` Matches (`$0.00` Pure-CV)

| Ablation | 5-Fold Stream Best MAE | 5-Fold Exact-Side | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact-Side | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1: `v2` Baseline (48-d, unified, L2=12) | **0.3195** | 0.3537 | 55.6% | 96.3% | **0.3195** | 0.3561 | 54.4% | 96.6% |
| A2: `v2` Baseline (48-d, multi-domain, L2=12) | **0.3195** | 0.3561 | 54.9% | 96.6% | **0.3183** | 0.3549 | 54.1% | 96.8% |
| A3: `v7` + Blind State/Context (60-d, uniform L2=12) | **0.3341** | 0.3634 | 52.4% | 96.3% | **0.3341** | 0.3659 | 53.2% | 96.1% |
| A4: `v7` + Blind State/Context (60-d, block L2=6 / state L2=200) | **0.3232** | 0.3549 | 54.6% | 97.1% | **0.3159** | 0.3549 | 55.6% | 96.3% |
| A5: `v7` + Blind State/Context (60-d, block L2 nested / state L2=200) | **0.3280** | 0.3598 | 53.7% | 97.1% | **0.3171** | 0.3561 | 55.4% | 96.3% |
| **A6: `v7` 48-d Core CV + Nested-CV Tuned L2/Bag** | **0.3207** | 0.3549 | 55.4% | 96.3% | **0.3110** | 0.3500 | 56.3% | 96.6% |

## 2. Penalties Ablations Across All `410` `train_cal` Matches (`$0.00` Pure-CV)

| Ablation | 5-Fold Stream Best MAE | 5-Fold Exact-Side | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact-Side | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1: `v2` Baseline (48-d, unified, L2=16) | **0.1037** | 0.1037 | 86.6% | 98.8% | **0.1085** | 0.1110 | 85.6% | 98.8% |
| A2: `v2` Baseline (48-d, multi-domain, L2=16) | **0.1061** | 0.1061 | 86.3% | 98.8% | **0.1098** | 0.1098 | 85.1% | 98.8% |
| A3: `v7` + Blind State/Context (60-d, uniform L2=16) | **0.1073** | 0.1073 | 86.3% | 98.8% | **0.1159** | 0.1183 | 84.9% | 98.5% |
| A4: `v7` + Blind State/Context (60-d, block L2=6 / state L2=200) | **0.0976** | 0.0976 | 87.6% | 98.8% | **0.1098** | 0.1098 | 85.4% | 98.8% |
| A5: `v7` + Blind State/Context (60-d, block L2 nested / state L2=200) | **0.1024** | 0.1024 | 86.8% | 98.8% | **0.1073** | 0.1073 | 86.1% | 98.8% |
| **A6: `v7` 48-d Core CV + Nested-CV Tuned L2/Bag** | **0.1024** | 0.1024 | 87.3% | 98.8% | **0.1049** | 0.1073 | 86.6% | 98.8% |

## 3. Slice Breakdowns for Selected `v7` (`v2_48d_nested_tuned`, `n=410`)

### Advantages by Slice

| Slice | n | 5-Fold Stream Best MAE | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All `train_cal`** | 410 | **0.3207** | 55.4% | 96.3% | **0.3110** | 56.3% | 96.6% |
| Adult / Master | 283 | **0.3357** | 52.3% | 96.1% | **0.3180** | 55.1% | 96.1% |
| Kids | 127 | **0.2874** | 62.2% | 96.8% | **0.2953** | 59.1% | 97.6% |
| 1080p HD | 267 | **0.3446** | 53.9% | 95.1% | **0.3277** | 55.4% | 95.5% |
| 720p HD | 143 | **0.2762** | 58.0% | 98.6% | **0.2797** | 58.0% | 98.6% |
| Camera: `matside_low` | 362 | **0.3329** | 53.9% | 96.1% | **0.3177** | 55.5% | 96.4% |
| Camera: `elevated_wide` | 48 | **0.2292** | 66.7% | 97.9% | **0.2604** | 62.5% | 97.9% |
| Family: `ibjjf_hud` | 114 | **0.2939** | 58.8% | 95.6% | **0.2895** | 58.8% | 95.6% |
| Family: `cbjj_hud` | 113 | **0.4159** | 45.1% | 94.7% | **0.3761** | 47.8% | 95.6% |
| Family: `smoothcomp_sauevents` | 112 | **0.2991** | 58.9% | 96.4% | **0.2991** | 59.8% | 96.4% |
| Family: `smoothcomp_pbjjf` | 71 | **0.2465** | 60.6% | 100.0% | **0.2606** | 60.6% | 100.0% |
| Pool: `calibration_v24` (216) | 216 | **0.3310** | 54.2% | 96.8% | **0.3171** | 55.6% | 96.8% |
| Pool: `train_v1` (127) | 127 | **0.3150** | 55.1% | 96.1% | **0.3110** | 55.1% | 96.1% |
| Pool: `heldout_v22` train_cal (67) | 67 | **0.2985** | 59.7% | 95.5% | **0.2910** | 61.2% | 97.0% |

### Penalties by Slice

| Slice | n | 5-Fold Stream Best MAE | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All `train_cal`** | 410 | **0.1024** | 87.3% | 98.8% | **0.1049** | 86.6% | 98.8% |
| Adult / Master | 283 | **0.1166** | 86.9% | 98.2% | **0.1254** | 85.5% | 98.2% |
| Kids | 127 | **0.0709** | 88.2% | 100.0% | **0.0591** | 89.0% | 100.0% |
| 1080p HD | 267 | **0.1142** | 85.4% | 98.5% | **0.1180** | 84.3% | 98.5% |
| 720p HD | 143 | **0.0804** | 90.9% | 99.3% | **0.0804** | 90.9% | 99.3% |
| Camera: `matside_low` | 362 | **0.1105** | 86.5% | 98.6% | **0.1133** | 85.6% | 98.6% |
| Camera: `elevated_wide` | 48 | **0.0417** | 93.8% | 100.0% | **0.0417** | 93.8% | 100.0% |
| Family: `ibjjf_hud` | 114 | **0.0833** | 89.5% | 99.1% | **0.1053** | 85.1% | 99.1% |
| Family: `cbjj_hud` | 113 | **0.1726** | 79.7% | 97.3% | **0.1593** | 81.4% | 97.3% |
| Family: `smoothcomp_sauevents` | 112 | **0.0804** | 88.4% | 99.1% | **0.0804** | 88.4% | 99.1% |
| Family: `smoothcomp_pbjjf` | 71 | **0.0563** | 94.4% | 100.0% | **0.0563** | 94.4% | 100.0% |
| Pool: `calibration_v24` (216) | 216 | **0.1111** | 86.1% | 99.1% | **0.1111** | 85.7% | 99.1% |
| Pool: `train_v1` (127) | 127 | **0.0748** | 90.5% | 98.4% | **0.0827** | 89.8% | 98.4% |
| Pool: `heldout_v22` train_cal (67) | 67 | **0.1269** | 85.1% | 98.5% | **0.1269** | 83.6% | 98.5% |

## 4. Apples-to-Apples `Cal v2.4 (216)` Comparison vs Prior Records

| System (Cal v2.4, n=216) | Adv LOVO/Stream Best MAE | Adv LOFO Best MAE | Adv Exact % (LOVO/S5) | Pen LOVO/Stream Best MAE | Pen LOFO Best MAE | Pen Exact % (LOVO/S5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior `v2` Pure-CV (`09cb271`, `a518b42 + train_v1`, `$0`) | **0.3495** | **0.3611** | 50.0% | **0.1088** | **0.1111** | 85.2% |
| Prior `v2` Hybrid Single (`09cb271`, `+ D1`) | **0.3125** | **0.3241** | 55.6% | **0.0972** | **0.0972** | 87.5% |
| Prior `v2` Hybrid Dual-Cache (`09cb271`, `+ D1`) | **0.3009** | **0.3333** | 57.4% | **0.0949** | **0.0972** | 88.0% |
| **DEC10 `v7` Pure-CV (5-Fold Stream-CV / 4-Fold LOFO on 410, `$0`)** | **0.3310** | **0.3171** | 54.2% | **0.1111** | **0.1111** | 86.1% |
| **DEC10 `v7` Pure-CV (12-Fold LOVO / 4-Fold LOFO on 410, `$0`)** | **0.3264** | **0.3264** | 54.6% | **0.1019** | **0.1157** | 86.6% |
| **DEC10 `v7` Hybrid (`410 scaleaug 48-d core CV + 990 cached D1`, `$0` new API)** | **0.2940** | **0.3241** | 58.3% | **0.0972** | **0.1019** | 87.5% |

## 5. IBJJF Tie-Break Winner Accuracy (`PTS -> ADV -> Fewer PEN`)

| Evaluation Cohort & System | Non-Sub Score-Decided Exact / Best | Points-Tied All Exact / Best | Points-Tied Non-Sub Exact / Best | All Scoreboard-Leader Exact / Best |
| --- | ---: | ---: | ---: | ---: |
| 410 `train_cal`: GT Points + `v7` Pure-CV OOF (5-Fold, Bayesian) | **95.5%** / 96.6% (170/178) | **78.0%** / 83.0% (46/59) | **74.2%** / 80.7% (23/31) | **96.1%** / 97.0% (317/330) |
| 410 `train_cal`: GT Points + `v7` Pure-CV OOF (4-Fold LOFO, Bayesian) | **94.4%** / 95.5% (168/178) | **74.6%** / 79.7% (44/59) | **67.7%** / 74.2% (21/31) | **95.5%** / 96.4% (315/330) |
| Cal 216: `v6.2` Pure-CV Points + `ADV=0, PEN=0` (LOVO) | **73.8%** / 73.8% (62/84) | **22.2%** / 22.2% (8/36) | **22.2%** / 22.2% (4/18) | **77.5%** / 78.0% (141/182) |
| Cal 216: `v6.2` Pure-CV Points + `v7` Pure-CV (LOVO, Bayesian) | **92.9%** / 92.9% (78/84) | **88.9%** / 88.9% (32/36) | **94.4%** / 94.4% (17/18) | **92.9%** / 93.4% (169/182) |
| Cal 216: `v6.2` Pure-CV Points + `v7` Pure-CV (LOFO, Bayesian) | **90.5%** / 91.7% (76/84) | **86.1%** / 88.9% (31/36) | **83.3%** / 88.9% (15/18) | **92.3%** / 93.4% (168/182) |
| Cal 216: Tier-4 `919239e` Points + `v7` Pure-CV (LOVO, Bayesian) | **94.0%** / 94.0% (79/84) | **83.3%** / 83.3% (30/36) | **88.9%** / 88.9% (16/18) | **94.0%** / 94.5% (171/182) |
| Cal 216: Tier-4 `919239e` Points + `v7` Hybrid (LOVO, Bayesian) | **91.7%** / 92.9% (77/84) | **75.0%** / 75.0% (27/36) | **77.8%** / 83.3% (14/18) | **92.3%** / 92.9% (168/182) |
| Cal 216: Tier-4 `919239e` Points + `v7` Hybrid (LOFO, Bayesian) | **91.7%** / 92.9% (77/84) | **77.8%** / 80.6% (28/36) | **77.8%** / 83.3% (14/18) | **92.9%** / 94.0% (169/182) |
