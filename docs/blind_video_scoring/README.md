# RollMetrics Blind-Video IBJJF Scoring & BJJ Position Mapping (512-Match Benchmark)

End-to-end engineering, dataset methodology, and sealed-vault results for the **RollMetrics Blind-Video IBJJF Scoring Benchmark** across **512 intact tournament matches** (`39.58` hours, `56` unique streams, `44` tournaments, `30` venues; `322` Train / `87` Cold Dev-Val / `103` Sealed Vault).

Every model operates strictly on **100% HUD-masked broadcast video** (`0` scoreboard pixels exposed) with **audio stripped (`-an`)** and stream-disjoint splits (`0` stream overlap between train, dev-val, and sealed vault).

---

## 1. Final Sealed Vault & 512-Match Unified Scorecard (Phase 2)

![RollMetrics Phase 2 Final Sealed Vault Scorecard](./figures/phase2_final_vault103_scorecard.jpg)

![RollMetrics Phase 2 Sprint 3 Unified Match Scoring Scorecard](./figures/phase2_sprint3_unified_scorecard.jpg)

### Unified 5-Endpoint Results (`20,000`-Draw Paired Bootstrap, `seed = 42`)

| Endpoint | Starting Baseline (`Vault-103` / `All 512`) | Phase 2 Unified System (`Cold Dev-Val-87`) | Phase 2 Unified System (`Sealed Vault-103`) | Phase 2 Unified System (`All 512 Matches`) | `All 512` Paired Bootstrap `p` vs Start |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Points MAE** (`VLM-3W + blind_ref`) | `0.592` / `0.583` | **`0.345`** (`73.6%` Ex; Primary `0.362` / `77.0%` Ex) | **`0.529`** (`62.1%` Ex, **`98.1%` `<=2` pts**) | **`0.446 +/- 0.037`** (`96.1%` `<=2` pts) | **`p < 0.0001`** (`p = 0.024` vs Step 4) |
| **Advantages MAE** | `0.252` / `0.314` | **`0.207`** (`84.4%` F1, `p = 0.018` vs Ref-only) | **`0.209`** (`66.0%` Ex, `78.3%` F1, `0.886` AUC) | **`0.241`** (`80.5%` F1) | **`p < 0.0001`** (`p1 = 0.049` vs Ref-only) |
| **Penalties MAE** (`IBJJF 4-Step Cascade`) | `0.053` / `0.070` | **`0.063`** (`90.8%` Ex) | **`0.044`** (**`93.2%` Ex**, `73.7%` F1, `0.928` AUC) | **`0.058`** (**`91.2%` Ex**, `73.3%` F1) | `p1 = 0.056` |
| **Submission Detection F1** | `63.9%` / `68.9%` | **`73.4%`** (`80.6%` Prec, `+7.5 pp` vs Ref-only) | **`68.4%`** (`84.4%` Prec, `0.780` AUC) | **`75.3%`** (`0.816` AUC) | **`p = 0.0059`** (`p1 = 0.035` vs Ref-only) |
| **End-Method Accuracy** | `53.4%` / `61.7%` | **`72.4%`** (`+9.2 pp`, `p = 0.016` vs Ref-only) | **`61.2%`** (`+7.8 pp` vs Start) | **`71.7%`** | **`p < 0.0001`** (`p = 0.024` vs Ref-only) |
| **Correct Winner Side** | `87.7%` / `84.4%` | **`84.5%`** (`VLM-3W` `85.9%`, `p = 0.007` vs Start) | **`91.4%` (`74/81`)** (`+7.4 pp`, **`p = 0.033`** vs Ref-only) | **`88.7%` (`n = 435`)** | **`p = 0.0093`** (`p = 0.0055` vs Ref-only) |

---

## 2. Dual-Tier Production Architecture & Model Inventory

![RollMetrics Final Dual-Tier System Architecture](./figures/rollmetrics_final_architecture_diagram.jpg)

| Operational Mode | Models Executed | Wall Time / Match | Marginal Cost / Match | Realtime Capable? | Sealed Vault-103 Summary |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Pure Local CV (`Fast-CV v4`)** | 2-class `YOLO11s-pose FP16` (`88.7 fps`, `15.1x` vs `fx2`) + wrist-gated `RTMW` (`13.1%`) + `336px/224px` `Hand Student v4` (`DINOv2-B/14` ONNX) + `BiGRU-TCN` | `28.5s` on 1x L4 GPU | `$0.00` API (`~$0.008` GPU) | **Yes** (with causal sliding window) | `0.88` pts (`0.75` across 512), `-18.7%` ref hijacks |
| **Ref-Blind Athletes Only** | `YOLO11s-pose` athlete crops (`99.2%` ref-masked) + `gemini-decision-2` `11`-state BJJ position mapper + Viterbi `3.0s` `IBJJFRefereeEngine` | `~25s` | `$0.012` API | **Yes** (`3s` cadence) | `1.91` pts (`1.88` across 512, `p < 0.0001` vs legacy), `65.9%` sub F1, `27.9%` value-matched transition recall (`2.6x` legacy, `p = 0.0086`) |
| **Fast Live-Ready Hybrid** | `Fast-CV v4` + `gemini-decision-2` referee & ending strips (`178 ms/burst`) + ref-blind BJJ position map | `~32s` | `$0.015` API | **Yes (`~1-2s` live lag)** | `0.86` pts (`0.63` Dev-Val), `0.21` adv, `0.07` pen, `66.7%` sub F1, `87.7%` winner |
| **Full Unified Offline VAR** | Whole-match `gemini-4-neon` (`Hero` + `Adaptive Zoom v3`) + direct HTTP-Range `8 fps` uncapped `96s` Micro-VAR + blind-ref & active-ending verifiers + `IBJJFRefereeEngine` | `~90s to 150s` | `~$0.20` API | No (post-match replay) | `0.53` pts (`98.1% <= 2` pts; `0.45` across 512), `0.21` adv, `0.04` pen (`93.2%` Ex), `68.4%` sub F1, **`91.4%` winner** |

---

## 3. Uniform-v2 Points Progression & Blowout Uncapping (Steps 1 to 7)

![RollMetrics Uniform-v2 Step 7 Sealed Heldout-103 Verification](./figures/uniform_v2_step7_heldout103_verification.jpg)

![RollMetrics Uniform-v2 Step 7 Calibration and Blowout Ablation](./figures/uniform_v2_step7_results.jpg)

Key engineering findings established across Uniform-v2 Steps 1 through 7:
1. **Eliminating Calibration Overfitting:** Resetting onto stream-disjoint `Train-322` (`39` streams), untouched `Dev-Val-87` (`11` streams), and sealed `Heldout-103` (`6` streams) with 100% uniform production voters cured `Legacy v14`'s `+0.238` generalization gap (`0.374 -> 0.612` on Heldout-103).
2. **Curing Self-Anchoring Bias:** Replacing first-pass point guesses on `8 fps` Micro-VAR clip banners with neutral `AUDIT_WINDOW` / `LOCAL_ALARM` headers and explicit flat-palm advantage vs separated-finger criteria reduced overcounts by `30%`.
3. **Uncapping `38s` High-Tempo Reels (`Step 7`):** Lifting the Micro-VAR ceiling to `96s / 14` alarms via direct HTTP-Range (`0` full video downloads) cut `Train-322` LOVO MAE to `0.4441` (`p = 0.0041` vs Step 6A), cold `Dev-Val-87` MAE to `0.3563`, and recovered `-0.0534` MAE over `Step 6A` on sealed `Heldout-103` (`p = 0.0208`, `8W / 2L`).
4. **Proposal Backbone vs Final Voter:** `Fast-CV v4` works best as the `10x` tracker, candidate generator, and trigger backbone (`VLM-3W` reaches `0.339` to `0.345` on Dev-Val and `98.1% <= 2` pts on Heldout-103 without local CV direct-vote variance on unseen camera angles).

---

## 4. Dataset, Annotation & Public Benchmark Release Protocol

- **Corpus (`512` Intact Matches, `1` Corrupt Stream Quarantined):** `378` Gi / `134` NoGi; `359` Adult/Master / `153` Kids; `318` `1080p` / `194` `720p`; `452` matside-low / `60` elevated-wide; `4` broadcast HUD families; `1,079` verified scoring moments (`837` points, `206` advantages, `36` penalties); `243` submissions (`47.5%`).
- **OCR & Bracket Audit:** `512/512` passed zero-pixel HUD leakage checks; direct pixel inspection of `20` bracket-discrepancy and `0-0` advantage matches confirmed **`0 / 20` OCR digit errors (`100%` pixel-exact)**.
- **Supervision (`Hand Student v4`):** Trained strictly on `Train-322` (`2,476` dual-crop bursts including `288` human-verified burst labels across `18` gesture classes and armband polarity).
- **Video-Free Public Release Architecture:** Annotations can be distributed with zero copyrighted video redistribution via (1) a pointer-only manifest (`video_id`, `[start_sec, end_sec]`, normalized HUD mask boxes, split IDs, and verified IBJJF labels) paired with an open `yt-dlp + ffmpeg` reconstitution script, and (2) non-invertible derived pose/embedding trajectories (`ath_kp`, `ref_kp`, `11`-state BJJ position curves) so models remain reproducible even if upstream streams expire.

---

## 5. Code & Aggregate Data Layout

- `docs/blind_video_scoring/aggregate_metrics_512.json`: Match-ID-free `20,000`-draw bootstrap metrics across all splits for Phase 1 and Phase 2.
- `scripts/uniform_v2/`: Scrubbed Uniform-v2 (Steps 3 to 7) and Phase 2 (Sprints 1 to 3 + Vault verifiers) training, extraction, Viterbi position decoding, and evaluation pipelines.
- `backend/rollmetrics/rules/`: Production `IBJJFRefereeEngine` (`state_machine.py`), canonical BJJ position graph (`transitions.py`), temporal smoother, and division legality matrix.
