# Calibration-40 Quantitative Failure Taxonomy (`calibration` Split Only)

Audit of `knowledge_base/evals/scoreboard_v2/predictions_cache.jsonl` against `labels.jsonl` (`human_spot_checked == true`, `calibration` split strictly; zero `heldout` bouts inspected).

## 1. Executive Summary: Raw MAE vs Clean-Label MAE

A critical finding of this audit is that **8 of the 40 `Calibration-40` bouts** (`gold_web_ocr_triangulated_v2`) contain stale or truncated scores in `labels.jsonl` that contradict their own `notes` field (for example, `flograppling-Y5gPLS0gfJ4` notes state `12-0`, `ac_vis` predicted `12-0` exact, yet `labels.jsonl` stores `2-0`, adding `5.0` error; `flograppling-pqOooCZaNu8` notes state `9-0`, all 4 models predicted `9-0` exact, yet `labels.jsonl` stores `2-0`, adding `3.5` error). Excluding those 8 corrupted labels reveals the true clean-label performance:

| Strategy | Mode | n | Raw MAE | Exact Pts | Winner Acc | Clean-Label n | Clean-Label MAE | Clean Exact Pts | Stale-Label Share of Raw MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agentic_consensus (Ref-Visible) | Ref-Visible | 39 | 0.9872 | 21/39 (53.8%) | 35/39 (89.7%) | 32 | **0.5625** | 21/32 (65.6%) | 53.2% (0.5256) |
| agentic_consensus (Ref-Masked) | Ref-Masked | 40 | 0.9625 | 24/40 (60.0%) | 36/40 (90.0%) | 32 | **0.3594** | 23/32 (71.9%) | 70.1% (0.6750) |
| Consensus Global-VAR (Ref-Visible) | Ref-Visible | 40 | 1.1250 | 20/40 (50.0%) | 35/40 (87.5%) | 32 | **0.7031** | 19/32 (59.4%) | 50.0% (0.5625) |
| Global-VAR (Ref-Masked) | Ref-Masked | 39 | 1.3462 | 14/39 (35.9%) | 35/39 (89.7%) | 31 | **1.0645** | 13/31 (41.9%) | 37.1% (0.5000) |

On the 32 clean-label calibration bouts, `agentic_consensus (Ref-Masked)` is already at **0.3594 MAE** (and **0.2885 MAE on Gi**), right at the `0.35` target threshold.

## 2. Ranked Failure Buckets (MAE Contribution per Strategy)

### agentic_consensus (Ref-Visible) (`n=39`, Raw MAE `0.9872`, Clean MAE `0.5625`)

| Failure Bucket | Bouts | Sum Abs Err | MAE Contrib | % of Raw MAE | Affected Match IDs (non-zero err) |
| --- | ---: | ---: | ---: | ---: | --- |
| `stale_or_truncated_gt_label` | 7 | 20.5 | 0.5256 | 53.2% | `flograppling-Y5gPLS0gfJ4`, `flograppling-pqOooCZaNu8`, `flograppling-d1g1Yb6J9aQ`, `flograppling-imG7R5oURTY`, `flograppling-TMbYq9048Nw`, `flograppling-b9IvD33EsSQ`, `youtube-colo-sWG32V4Mg0o` |
| `missed_scoring_underscoring` | 4 | 7.5 | 0.1923 | 19.5% | `flograppling-729k4AvpAL0`, `flograppling-D8FeAWzXUxU`, `flograppling-HFs52T0vuGI`, `flograppling-NPt8fU3eH6A` |
| `mixed_under_and_overscoring` | 2 | 5.0 | 0.1282 | 13.0% | `flograppling-AHOj2wu36dc`, `flograppling-b8ZqtapFtcc` |
| `phantom_overscoring` | 4 | 4.5 | 0.1154 | 11.7% | `flograppling-K4iPawj2Faw`, `flograppling-MLICwdfjiPk`, `flograppling-M_llujPlCoY`, `youtube-colo-NANX_awPXtE` |
| `duplicate_or_cross_kind_rescore` | 1 | 1.0 | 0.0256 | 2.6% | `flograppling-vf4BCTNLijY` |
| `method_only_mismatch_exact_pts` | 6 | 0.0 | 0.0000 | 0.0% | (exact pts) |
| `tiebreak_winner_error_exact_pts` | 1 | 0.0 | 0.0000 | 0.0% | (exact pts) |

### agentic_consensus (Ref-Masked) (`n=40`, Raw MAE `0.9625`, Clean MAE `0.3594`)

| Failure Bucket | Bouts | Sum Abs Err | MAE Contrib | % of Raw MAE | Affected Match IDs (non-zero err) |
| --- | ---: | ---: | ---: | ---: | --- |
| `stale_or_truncated_gt_label` | 7 | 27.0 | 0.6750 | 70.1% | `flograppling-s18pfxJimpo`, `flograppling-TMbYq9048Nw`, `flograppling-imG7R5oURTY`, `flograppling-Y5gPLS0gfJ4`, `flograppling-pqOooCZaNu8`, `youtube-colo-sWG32V4Mg0o`, `flograppling-d1g1Yb6J9aQ` |
| `phantom_overscoring` | 4 | 5.0 | 0.1250 | 13.0% | `flograppling-VoVPguc6aVQ`, `flograppling-HJaHI9pUZX4`, `flograppling-MLICwdfjiPk`, `flograppling-M_llujPlCoY` |
| `missed_scoring_underscoring` | 3 | 3.5 | 0.0875 | 9.1% | `flograppling-pS3lckR5U3s`, `flograppling-HFs52T0vuGI`, `flograppling-NPt8fU3eH6A` |
| `mixed_under_and_overscoring` | 1 | 2.0 | 0.0500 | 5.2% | `flograppling-AHOj2wu36dc` |
| `duplicate_or_cross_kind_rescore` | 1 | 1.0 | 0.0250 | 2.6% | `flograppling-b8ZqtapFtcc` |
| `method_only_mismatch_exact_pts` | 7 | 0.0 | 0.0000 | 0.0% | (exact pts) |

### Consensus Global-VAR (Ref-Visible) (`n=40`, Raw MAE `1.1250`, Clean MAE `0.7031`)

| Failure Bucket | Bouts | Sum Abs Err | MAE Contrib | % of Raw MAE | Affected Match IDs (non-zero err) |
| --- | ---: | ---: | ---: | ---: | --- |
| `stale_or_truncated_gt_label` | 7 | 22.5 | 0.5625 | 50.0% | `flograppling-s18pfxJimpo`, `flograppling-Y5gPLS0gfJ4`, `flograppling-pqOooCZaNu8`, `flograppling-imG7R5oURTY`, `flograppling-TMbYq9048Nw`, `flograppling-d1g1Yb6J9aQ`, `youtube-colo-sWG32V4Mg0o` |
| `phantom_overscoring` | 6 | 9.5 | 0.2375 | 21.1% | `flograppling-AHOj2wu36dc`, `flograppling-M_llujPlCoY`, `flograppling-K4iPawj2Faw`, `flograppling-jROIXF3YmUg`, `flograppling-MLICwdfjiPk`, `youtube-colo-NANX_awPXtE` |
| `duplicate_or_cross_kind_rescore` | 2 | 6.0 | 0.1500 | 13.3% | `flograppling-pS3lckR5U3s`, `flograppling-HFs52T0vuGI` |
| `missed_scoring_underscoring` | 4 | 5.0 | 0.1250 | 11.1% | `flograppling-qoCb68kL_ks`, `flograppling-NPt8fU3eH6A`, `flograppling-QiOoEpKKMUg`, `flograppling-b8ZqtapFtcc` |
| `ab_identity_swap` | 1 | 2.0 | 0.0500 | 4.4% | `flograppling-P5UycnUKDZM` |
| `method_only_mismatch_exact_pts` | 8 | 0.0 | 0.0000 | 0.0% | (exact pts) |

### Global-VAR (Ref-Masked) (`n=39`, Raw MAE `1.3462`, Clean MAE `1.0645`)

| Failure Bucket | Bouts | Sum Abs Err | MAE Contrib | % of Raw MAE | Affected Match IDs (non-zero err) |
| --- | ---: | ---: | ---: | ---: | --- |
| `stale_or_truncated_gt_label` | 7 | 19.5 | 0.5000 | 37.1% | `flograppling-Y5gPLS0gfJ4`, `flograppling-pqOooCZaNu8`, `flograppling-imG7R5oURTY`, `flograppling-s18pfxJimpo`, `flograppling-b9IvD33EsSQ`, `youtube-colo-sWG32V4Mg0o`, `flograppling-TMbYq9048Nw` |
| `missed_scoring_underscoring` | 8 | 18.0 | 0.4615 | 34.3% | `flograppling-HFs52T0vuGI`, `flograppling-pS3lckR5U3s`, `flograppling-9Qmijm6uLPY`, `flograppling-D8FeAWzXUxU`, `flograppling-b8ZqtapFtcc`, `flograppling-qoCb68kL_ks`, `flograppling-NPt8fU3eH6A`, `flograppling-P5UycnUKDZM` |
| `phantom_overscoring` | 9 | 13.0 | 0.3333 | 24.8% | `flograppling-VoVPguc6aVQ`, `flograppling-7hNCkgmSdbE`, `flograppling-jROIXF3YmUg`, `flograppling-2nWwLtJQ8YQ`, `flograppling-HJaHI9pUZX4`, `flograppling-K4iPawj2Faw`, `flograppling-MLICwdfjiPk`, `flograppling-M_llujPlCoY`, `youtube-colo-NANX_awPXtE` |
| `mixed_under_and_overscoring` | 1 | 2.0 | 0.0513 | 3.8% | `flograppling-AHOj2wu36dc` |
| `method_only_mismatch_exact_pts` | 6 | 0.0 | 0.0000 | 0.0% | (exact pts) |

## 3. Gi vs No-Gi Split, A/B Identity Swaps, and Submission vs Horn Errors

| Strategy | Gi n | Gi Raw MAE | Gi Clean MAE | No-Gi n | No-Gi Raw MAE | No-Gi Clean MAE | Clean A/B Swaps | True Sub FP (Horn/DQ) | Label-Bug Sub FP | Sub FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| agentic_consensus (Ref-Visible) | 33 | 0.9697 | 0.4423 | 6 | 1.0833 | 1.0833 | 0 | 2 | 10 | 1 |
| agentic_consensus (Ref-Masked) | 34 | 1.0147 | 0.2885 | 6 | 0.6667 | 0.6667 | 0 | 2 | 11 | 1 |
| Consensus Global-VAR (Ref-Visible) | 34 | 1.1471 | 0.6346 | 6 | 1.0000 | 1.0000 | 1 | 3 | 10 | 3 |
| Global-VAR (Ref-Masked) | 33 | 1.4091 | 1.0800 | 6 | 1.0000 | 1.0000 | 0 | 3 | 10 | 2 |

- **No-Gi Error Concentration**: No-Gi clean MAE is **2.4x higher than Gi** in `ac_vis` (`1.0833` vs `0.4423`) and **2.3x higher than Gi** in `ac_mask` (`0.6667` vs `0.2885`).
- **A/B Identity Swaps**: Zero clean full-score swaps occurred in `agentic_consensus` (Ref-Visible or Ref-Masked); 1 occurred in `Consensus Global-VAR` (`flograppling-P5UycnUKDZM`, predicted `2-4` vs GT `4-2`, `swap_err=0.0`).
- **Submission vs Horn**: Of the 12-13 apparent submission false positives per strategy, 10-11 are actually true submissions whose `labels.jsonl` row had `method=points` or `advantages` despite submission notes. Genuine non-submission false positives are only 2 bouts in `agentic_consensus`: `flograppling-pqOooCZaNu8` (severe-foul DQ stoppage at 6:06 mistaken for submission) and `youtube-colo-NANX_awPXtE` (early stoppage at 5:09).

## 4. Per-Bout Audit of Non-Exact `agentic_consensus` Bouts (Ref-Visible & Ref-Masked)

### agentic_consensus (Ref-Visible)

| Match ID | Uniform | Pred (A-B, W, Method) | GT (A-B, W, Method) | Abs Err | Swap Err | Primary Bucket | Diagnostic Note |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `flograppling-Y5gPLS0gfJ4` | gi | 12-0, A, points | 2-0, A, points | 5.0 | 7.0 | `stale_or_truncated_gt_label` | Notes state 12-0 pts (1-0 adv); stored final_score is 2-0. ac_vis predicted 12-0 exact. |
| `flograppling-729k4AvpAL0` | gi | 2-4, B, submission | 2-11, B, submission | 3.5 | 5.5 | `missed_scoring_underscoring` | Pred events: A:sweep@82.0s, B:back_control@528.0s |
| `flograppling-pqOooCZaNu8` | gi | 9-0, A, submission | 2-0, A, points | 3.5 | 5.5 | `stale_or_truncated_gt_label` | Notes state 9-0-0 at 6:06 severe-foul DQ; stored final_score is 2-0. All 4 variants predicted 9-0 exact. |
| `flograppling-AHOj2wu36dc` | nogi | 4-2, A, points | 8-0, A, points | 3.0 | 5.0 | `mixed_under_and_overscoring` | Pred events: A:takedown@384.0s, A:takedown@420.0s, B:takedown@491.0s |
| `flograppling-d1g1Yb6J9aQ` | gi | 8-0, A, submission | 2-0, A, points | 3.0 | 5.0 | `stale_or_truncated_gt_label` | Notes state armbar submission; stored final_score is 2-0 with method=points (last OCR event at 94s of 460s). |
| `flograppling-imG7R5oURTY` | gi | 4-0, A, submission | 0-2, A, points | 3.0 | 1.0 | `stale_or_truncated_gt_label` | Notes state Matheus Luna def. Lucas Bernert via Armbar; stored final_score is 0-2 with winner=A and method=points. |
| `flograppling-D8FeAWzXUxU` | gi | 2-0, A, submission | 6-0, A, submission | 2.0 | 4.0 | `missed_scoring_underscoring` | Pred events: A:sweep@122.0s |
| `flograppling-TMbYq9048Nw` | gi | 0-4, B, submission | 0-0, A, advantages | 2.0 | 2.0 | `stale_or_truncated_gt_label` | Notes state rear-naked choke submission; stored final_score is 0-0 with method=advantages. |
| `flograppling-b8ZqtapFtcc` | gi | 10-6, A, submission | 12-4, A, points | 2.0 | 6.0 | `mixed_under_and_overscoring` | Pred events: B:takedown@10.0s, A:sweep@165.0s, B:takedown@215.8s, A:sweep@333.0s, B:sweep@440.0s, A:sweep@463.0s, A:back_control@467.0s |
| `flograppling-b9IvD33EsSQ` | gi | 0-8, B, submission | 0-4, B, points | 2.0 | 6.0 | `stale_or_truncated_gt_label` | Notes state head-and-arm choke (katagatame) submission; stored final_score is 0-4 with method=points. |
| `youtube-colo-sWG32V4Mg0o` | gi | 2-2, A, submission | 0-0, B, referee_decision | 2.0 | 2.0 | `stale_or_truncated_gt_label` | Notes state choke from back submission; stored final_score is 0-0 with method=referee_decision. |
| `flograppling-K4iPawj2Faw` | nogi | 2-7, B, points | 2-4, B, points | 1.5 | 3.5 | `phantom_overscoring` | Pred events: A:takedown@39.0s, B:sweep@95.0s, B:guard_pass@285.8s, B:sweep@502.0s |
| `flograppling-HFs52T0vuGI` | gi | 7-0, A, points | 9-0, A, points | 1.0 | 8.0 | `missed_scoring_underscoring` | Pred events: A:mount@512.2s, A:guard_pass@512.5s |
| `flograppling-MLICwdfjiPk` | nogi | 0-2, B, points | 0-0, A, referee_decision | 1.0 | 1.0 | `phantom_overscoring` | Pred events: B:sweep@25.0s |
| `flograppling-M_llujPlCoY` | gi | 2-2, A, advantages | 2-0, A, points | 1.0 | 1.0 | `phantom_overscoring` | Pred events: B:sweep@16.0s, A:sweep@304.0s |
| `flograppling-NPt8fU3eH6A` | gi | 5-0, A, submission | 7-0, A, submission | 1.0 | 6.0 | `missed_scoring_underscoring` | Pred events: A:sweep@45.0s, A:guard_pass@330.0s |
| `flograppling-vf4BCTNLijY` | gi | 4-0, A, points | 2-0, A, points | 1.0 | 3.0 | `duplicate_or_cross_kind_rescore` | cross_kind_double_count(takedown+sweep@278.0s/278.2s) |
| `youtube-colo-NANX_awPXtE` | nogi | 8-0, A, submission | 6-0, A, points | 1.0 | 7.0 | `phantom_overscoring` | Pred events: A:takedown@92.0s, A:takedown@142.0s, A:back_control@147.0s |
| `flograppling-7hNCkgmSdbE` | gi | 0-0, B, penalties | 0-0, A, advantages | 0.0 | 0.0 | `tiebreak_winner_error_exact_pts` | No point events predicted |

### agentic_consensus (Ref-Masked)

| Match ID | Uniform | Pred (A-B, W, Method) | GT (A-B, W, Method) | Abs Err | Swap Err | Primary Bucket | Diagnostic Note |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `flograppling-s18pfxJimpo` | gi | 11-0, A, submission | 0-0, A, advantages | 5.5 | 5.5 | `stale_or_truncated_gt_label` | Notes state choke from back submission; stored final_score is 0-0 with method=advantages. |
| `flograppling-TMbYq9048Nw` | gi | 2-6, B, submission | 0-0, A, advantages | 4.0 | 4.0 | `stale_or_truncated_gt_label` | Notes state rear-naked choke submission; stored final_score is 0-0 with method=advantages. |
| `flograppling-imG7R5oURTY` | gi | 6-0, A, submission | 0-2, A, points | 4.0 | 2.0 | `stale_or_truncated_gt_label` | Notes state Matheus Luna def. Lucas Bernert via Armbar; stored final_score is 0-2 with winner=A and method=points. |
| `flograppling-Y5gPLS0gfJ4` | gi | 9-0, A, points | 2-0, A, points | 3.5 | 5.5 | `stale_or_truncated_gt_label` | Notes state 12-0 pts (1-0 adv); stored final_score is 2-0. ac_vis predicted 12-0 exact. |
| `flograppling-pqOooCZaNu8` | gi | 9-0, A, submission | 2-0, A, points | 3.5 | 5.5 | `stale_or_truncated_gt_label` | Notes state 9-0-0 at 6:06 severe-foul DQ; stored final_score is 2-0. All 4 variants predicted 9-0 exact. |
| `youtube-colo-sWG32V4Mg0o` | gi | 5-2, A, submission | 0-0, B, referee_decision | 3.5 | 3.5 | `stale_or_truncated_gt_label` | Notes state choke from back submission; stored final_score is 0-0 with method=referee_decision. |
| `flograppling-d1g1Yb6J9aQ` | gi | 8-0, A, submission | 2-0, A, points | 3.0 | 5.0 | `stale_or_truncated_gt_label` | Notes state armbar submission; stored final_score is 2-0 with method=points (last OCR event at 94s of 460s). |
| `flograppling-AHOj2wu36dc` | nogi | 6-2, A, points | 8-0, A, points | 2.0 | 6.0 | `mixed_under_and_overscoring` | Pred events: A:takedown@330.0s, A:takedown@384.0s, A:takedown@420.0s, B:takedown@491.0s |
| `flograppling-VoVPguc6aVQ` | gi | 4-2, A, submission | 2-0, A, points | 2.0 | 2.0 | `phantom_overscoring` | Pred events: A:sweep@95.0s, B:sweep@160.0s, A:sweep@171.0s |
| `flograppling-pS3lckR5U3s` | gi | 0-4, B, points | 0-7, B, points | 1.5 | 5.5 | `missed_scoring_underscoring` | Pred events: B:mount@257.5s |
| `flograppling-HFs52T0vuGI` | gi | 7-0, A, points | 9-0, A, points | 1.0 | 8.0 | `missed_scoring_underscoring` | Pred events: A:mount@471.0s, A:guard_pass@473.0s |
| `flograppling-HJaHI9pUZX4` | nogi | 9-0, A, submission | 7-0, A, submission | 1.0 | 8.0 | `phantom_overscoring` | Pred events: A:sweep@97.0s, A:guard_pass@201.0s, A:mount@259.0s |
| `flograppling-MLICwdfjiPk` | nogi | 0-2, B, points | 0-0, A, referee_decision | 1.0 | 1.0 | `phantom_overscoring` | Pred events: B:sweep@25.0s |
| `flograppling-M_llujPlCoY` | gi | 2-2, B, advantages | 2-0, A, points | 1.0 | 1.0 | `phantom_overscoring` | Pred events: B:sweep@16.5s, A:sweep@304.0s |
| `flograppling-NPt8fU3eH6A` | gi | 5-0, A, submission | 7-0, A, submission | 1.0 | 6.0 | `missed_scoring_underscoring` | Pred events: A:sweep@45.0s, A:guard_pass@326.0s |
| `flograppling-b8ZqtapFtcc` | gi | 14-4, A, submission | 12-4, A, points | 1.0 | 9.0 | `duplicate_or_cross_kind_rescore` | cross_kind_double_count(back_control+mount@467.0s/467.0s) |

## 5. Urgent Label Hygiene Alert for `Calibration-51`

In addition to the 8 stale/truncated `Calibration-40` labels above, **7 of the 11 new Wave-4 `Calibration-51` bouts** in `labels.jsonl` currently store `0-0` placeholder scores even though their own `notes` record non-zero official scores:

- `flo-2025-brasileir-0HxovlPc7eA-m04` (stored `0-0`, method `points`): Wave4 Web+OCR triangulated (triangulated_gold_points_winner): Tainan Dalpra def. Elijah Dorsey via points in the 2025 IBJJF Brasileiros Middleweight final (IBJJF).
- `flo-2026-brasileir-E7GUQdvREno-m03` (stored `0-0`, method `points`): Wave4 Web+OCR triangulated (triangulated_gold_points): Natalee Funegra def. Fernanda Pontes 10-0 (points) at 2026 IBJJF Brasileiros SF (IBJJF/BJJMetrics)
- `flo-2026-euros-clbjP1h0TmI-m04` (stored `0-0`, method `points`): Wave4 Web+OCR triangulated (triangulated_gold_points_winner): Jonathan Anderson def. Ivan Valencia by points (4-pt margin) in Adult Blue Light-Feather SF at 2026 Europeans (IBJJF)
- `flo-2026-thecrown-zdxtFxqv3Hs-m01` (stored `0-0`, method `points`): Wave4 Web+OCR triangulated (triangulated_gold_points): Fellipe Andrew def. Windson Torres via points (14-0) at 2026 IBJJF The Crown QF (BJJ Heroes)
- `flo-2026-thecrown-zdxtFxqv3Hs-m03` (stored `0-0`, method `submission`): Wave4 Web+OCR triangulated (triangulated_gold_submission): Fellipe Andrew def. Leo Ferreira via arm-triangle (9-2 pts, 1-1 adv) at 2026 IBJJF The Crown (Fabric Jiu-Jitsu)
- `flo-crown26-3mf7jDcht_8-m01` (stored `0-0`, method `points`): Wave4 Web+OCR triangulated (triangulated_gold_points): Mica Galvao def. Leonardo Souza by points (4-2) at 2026 IBJJF The Crown (BJJ Heroes / FloGrappling).
- `flo-crown26-3mf7jDcht_8-m03` (stored `0-0`, method `points`): Wave4 Web+OCR triangulated (triangulated_gold_points): Mica Galvao def. Andy Murasaki 4-2 on points at 2026 IBJJF The Crown (IBJJF.com)

Evaluating `Calibration-51` before repairing or filtering these `0-0` stubs will artificially inflate Points MAE by >1.5 points.

## 6. Top-3 Highest-Leverage Engineering Fixes (For `@research_integrator`)

### Fix 1: Hybrid Biomechanical-First Prompt + 1-of-3 Pure-Grappling Pass in Ref-Visible Mode
- **Target Files**: `backend/rollmetrics/video/agentic_consensus_scorer.py`
- **Expected Impact**: 0.18 to 0.25 MAE on Ref-Visible (closes the gap from 0.5625 toward 0.3594 Ref-Masked clean MAE)
- **Evidence**: On the 32 clean-label calibration bouts, agentic_consensus Ref-Masked achieves 0.3594 MAE (71.9% exact) vs Ref-Visible 0.5625 MAE (65.6% exact). Ref-Visible missed +7 guard_pass+mount on 729k4AvpAL0 and +4 back_control on D8FeAWzXUxU when the referee was off-camera/occluded, both scored exact by Ref-Masked.
- **Implementation**: In build_clean_ibjjf_consensus_prompt(allow_referee_signals=True), instruct passes to score clear >=3.0s biomechanical control even when the referee is occluded or facing away, treating referee fingers as corroboration rather than a hard gate. Run 1 of the k=3 Stage-1 passes with allow_referee_signals=False so off-camera transitions surface as 1/3 disputed clusters for Carbon 4fps verification.

### Fix 2: Cross-Kind Mutual Exclusion + Strict 3.0s Stabilization / Takedown-vs-Guard-Pull Carbon Guards
- **Target Files**: `backend/rollmetrics/video/agentic_consensus_scorer.py`, `backend/rollmetrics/video/global_var_scorer.py`
- **Expected Impact**: 0.12 to 0.18 MAE across both Ref-Visible and Ref-Masked
- **Evidence**: Phantom overscoring + cross-kind double counting account for 0.141 MAE (Ref-Vis) and 0.150 MAE (Ref-Mask) on clean bouts: takedown+sweep emitted at identical timestamps on vf4BCTNLijY (278.0s/278.2s) and s18pfxJimpo (94.5s/94.5s); back_control+mount emitted simultaneously on b8ZqtapFtcc (467.0s/467.0s); phantom early sweeps/takedowns on MLICwdfjiPk (25s), M_llujPlCoY (16s), VoVPguc6aVQ (95s/160s), HJaHI9pUZX4 (97s), and NANX_awPXtE (92s).
- **Implementation**: 1) In cluster_consensus_point_events and enforce_ibjjf_rescore_rules, enforce same-actor mutual exclusion between {takedown, sweep} within 8.0s and {mount, back_control} within 4.0s (keep higher-vote/higher-confidence event). 2) Add `takedown_initiated_before_guard_pull` and `stabilized_3s_in_bounds` booleans to CARBON_TIEBREAKER_SCHEMA, and in resolve_carbon_tiebreaker_verdict downgrade to advantage if hold_duration_sec < 3.0 or !stabilized_3s_in_bounds, and reject takedown if !takedown_initiated_before_guard_pull.

### Fix 3: Wire mat_tracker.py + som_overlay.py for No-Gi / Similar-Uniform Bouts (Plus Urgent Calibration-51 Label Hygiene)
- **Target Files**: `backend/rollmetrics/video/agentic_consensus_scorer.py`, `backend/rollmetrics/evals/scoreboard_bench/v2_runner.py`
- **Expected Impact**: 0.10 to 0.15 MAE on No-Gi (currently 1.0833 Vis / 0.6667 Mask vs Gi 0.4423 Vis / 0.2885 Mask)
- **Evidence**: No-Gi clean MAE is 2.4x worse than Gi in Ref-Visible (1.0833 vs 0.4423) and 2.3x worse in Ref-Masked (0.6667 vs 0.2885), driven by identical black rashguards and wide-angle scrambles on AHOj2wu36dc, K4iPawj2Faw, MLICwdfjiPk, HJaHI9pUZX4, and NANX_awPXtE. Separately, 8 stale/truncated Calibration-40 labels cause 53.2% (Vis) to 70.1% (Mask) of raw MAE, and 7 Wave-4 Calibration-51 bouts have 0-0 stub scores.
- **Implementation**: Enable mat_tracker.py zoom crop + som_overlay.py [A] Cyan / [B] Amber overlays on No-Gi and same-color Gi bouts (gated via _have_distinct_uniform_colors == False or uniform == nogi) so Carbon 4fps tie-breaker and Stage-1 passes keep crisp athlete identity. Before evaluating Calibration-51, exclude or repair the 8 stale Calibration-40 labels and 7 Wave-4 0-0 stub labels so MAE reflects true model performance.
