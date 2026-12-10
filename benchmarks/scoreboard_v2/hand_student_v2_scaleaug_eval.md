# Hand Student v2 Scale-Aug (`hand_student_v2_scaleaug`) Evaluation Report

Generated UTC: `2026-12-10T03:35:28.142542+00:00`

## Executive Summary
- **Isolated Training & Export (`~$0.50` L4 GPU, `$0.00` Gemini API)**: Trained `hand_student_v2_scaleaug` (DINOv2-S/14, last 6 blocks unfrozen, K=5 temporal attention pooling) on `dataset_v2.npz` (254 human labels across 135 venues + 1,544 Neon teacher labels, zero `heldout` overlap) with burst-consistent centered zoom augmentation (`55%` tight `0.58x..0.86x` MAD-trimmed simulation + `45%` standard `0.82x..1.00x` context, `+/-8%` centered jitter). Exported to isolated `gs://rollmetrics-ibjjf-vault/models/hand_student_v2_scaleaug/` with ONNX parity `9.39e-06` (`< 1e-4`).
- **Strict 5-Fold Venue-Grouped CV (`254` human labels)**:
  - `cv_std`: Finger Value Acc `0.8482` (`top50 0.9464`), 5-way Signal Acc `0.7362`, Points F1 `0.8917`, AUROC `0.9512`.
  - `cv_std_zoom078` (`0.78x` MAD zoom): Finger Value Acc `0.8482` (`0.0000` drop), Signal Acc `0.7480` (`+0.0118`), Points F1 `0.8980`.
  - `cv_fx2` / `cv_fx2_zoom082`: Finger Value Acc `0.8514` / `0.8514` (`top50 0.9730` on both, `0.0000` zoom degradation), Signal Acc `0.7857` / `0.7857`.
  - `cv_all`: Finger Value Acc `0.8661`, Points F1 `0.8971`, AUROC `0.9516`.
- **Fast `12x L4` Rescoring (`6.0 min` total, `~$0.85` GPU)**: Rescored both `a518b42` raw caches into isolated prefixes and synced locally:
  - `data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps/` (`254/254`)
  - `data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps/` (`153/153`)
- **Clean `216` Audit (`cal_a518b42_scaleaug` vs `cal_a518b42` vs baseline `student_v2`)**:
  - Overall `ALL`: GT capture rose `280 -> 282 -> 283/336`, episode `p_unusable` dropped `0.4374 -> 0.4228` (matching baseline `0.4221`), frame `p_unusable` dropped `0.3110 -> 0.3051`, overall `auc_top3` recovered `0.8946 -> 0.8966`, and GT-episode finger value accuracy jumped `0.7615 -> 0.7808` (beating baseline `0.7706`).
  - Strong gains on `ibjjf_hud` (`auc_mean 0.8799 -> 0.8947`, `auc_top3 0.8836 -> 0.8952`, GT finger value acc `0.7606 -> 0.8451`) and `smoothcomp_pbjjf` (`auc_top3 0.8667 -> 0.8756`, `ep_unusable 0.4246 -> 0.3880`).
  - Tradeoff on `cbjj_hud` (`auc_top3 0.9197 -> 0.9109`, though `ep_unusable` improved `0.4834 -> 0.4567`) and `smoothcomp_sauevents` (`auc_top3 0.8840 -> 0.8765`, while finger value acc improved `0.8108 -> 0.8378`). Aggressive `0.58x` crops trimmed arm context that helps binary point-vs-procedural separation on `cbjj_hud` and `sauevents`.

## 1. Strict 5-Fold Venue-Grouped Human CV (`254` Bursts, `135` Venues)

| Model / Eval Split | Value Acc | Value Top-50% | Signal Acc | Points F1 | Points AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hand_student_v2` (baseline) `cv_std` | 0.8750 | 0.9643 | 0.7638 | 0.9091 | 0.9539 |
| `hand_student_v2` (baseline) `cv_fx2` | 0.8649 | 0.9730 | 0.8095 | 0.9150 | 0.9242 |
| `hand_student_v2_scaleaug` `cv_std` | 0.8482 | 0.9464 | 0.7362 | 0.8917 | 0.9512 |
| `hand_student_v2_scaleaug` `cv_std_zoom078` | 0.8482 | 0.9464 | 0.7480 | 0.8980 | 0.9508 |
| `hand_student_v2_scaleaug` `cv_fx2` | 0.8514 | 0.9730 | 0.7857 | 0.8933 | 0.9032 |
| `hand_student_v2_scaleaug` `cv_fx2_zoom082` | 0.8514 | 0.9730 | 0.7857 | 0.8831 | 0.8903 |
| `hand_student_v2_scaleaug` `cv_all` | 0.8661 | 0.9643 | 0.7402 | 0.8971 | 0.9516 |

## 2. Clean `216` Binary Point-Raise AUROC & `p_unusable` Comparison Across All 4 Families

| Family | `student_v2` AUC (mean/top3) | `a518b42` AUC (mean/top3) | **`a518b42_scaleaug` AUC (mean/top3)** | Delta vs `a518b42` (top3) | `ep_unusable` (`v2` -> `a518` -> `sa`) | `fr_unusable` (`v2` -> `a518` -> `sa`) | GT Val Acc (`v2` -> `a518` -> `sa`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ALL` | 0.8923 / 0.8978 | 0.8899 / 0.8946 | **0.8913 / 0.8966** | +0.0020 | 0.4221 -> 0.4374 -> 0.4228 | 0.2973 -> 0.3110 -> 0.3051 | 0.7706 -> 0.7615 -> 0.7808 |
| `cbjj_hud` | 0.9151 / 0.9277 | 0.9059 / 0.9197 | **0.8963 / 0.9109** | -0.0088 | 0.4815 -> 0.4834 -> 0.4567 | 0.3556 -> 0.3653 -> 0.3480 | 0.7123 -> 0.7260 -> 0.6986 |
| `ibjjf_hud` | 0.8877 / 0.8954 | 0.8799 / 0.8836 | **0.8947 / 0.8952** | +0.0116 | 0.3537 -> 0.3858 -> 0.3941 | 0.2403 -> 0.2624 -> 0.2726 | 0.7857 -> 0.7606 -> 0.8451 |
| `smoothcomp_pbjjf` | 0.8311 / 0.8373 | 0.8598 / 0.8667 | **0.8675 / 0.8756** | +0.0089 | 0.3931 -> 0.4246 -> 0.3880 | 0.2760 -> 0.2888 -> 0.2621 | 0.8158 -> 0.7838 -> 0.7632 |
| `smoothcomp_sauevents` | 0.9042 / 0.9039 | 0.8870 / 0.8840 | **0.8764 / 0.8765** | -0.0075 | 0.3883 -> 0.4059 -> 0.4088 | 0.2574 -> 0.2704 -> 0.2885 | 0.8108 -> 0.8108 -> 0.8378 |

## 3. Isolated Artifacts, Cost & Guardrails
- Model checkpoint (GCS): `gs://rollmetrics-ibjjf-vault/models/hand_student_v2_scaleaug/` (local: `data/runtime/models/hand_student_v2_scaleaug/`)
- Calibration cache (GCS + local): `gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cal-a518b42-scaleaug-6fps/` -> `data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps/` (`254/254`)
- Train v1 cache (GCS + local): `gs://rollmetrics-ibjjf-vault/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps/` -> `data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps/` (`153/153`)
- Estimated Cloud Run L4 GPU cost: `~$1.35` total (`~$0.50` training + `~$0.85` 12x L4 rescoring across 407 bouts); `$0.00` Gemini API spend.
- Untouched baselines: `models/hand_student_v2/`, `fx2-student-v2-6fps/`, `fx2-cal-a518b42-6fps/`, `fx2-train-v1-a518b42-6fps/`. Zero `heldout` access, zero em-dashes.
