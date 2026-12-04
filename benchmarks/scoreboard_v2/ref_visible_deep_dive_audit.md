# Deep-Dive Audit: Why `Ref-Visible` Underperformed `Ref-Masked` (`calibration` Split Only)

Audit scope: Strictly `calibration_match_ids` from `knowledge_base/evals/scoreboard_v2/splits.json` (`n=39` shared bouts across `agentic_consensus` Ref-Visible, `agentic_consensus` Ref-Masked, and `agentic_consensus_tracked` Ref-Visible). Zero `heldout` bouts were inspected. Structured data: [ref_visible_deep_dive_audit.json](ref_visible_deep_dive_audit.json).

## 1. Executive Summary

On the 39 shared `calibration` bouts, `Ref-Visible` underperformed `Ref-Masked` across both pipelines:

| Strategy | Mode | n | Points MAE | Exact Final Pts | Winner Acc | Under / Over Bouts | Sum Pred vs True Pts (Net Bias) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `agentic_consensus` | Ref-Masked | 39 | **0.6538** | **25/39 (64.1%)** | 35/39 (89.7%) | 4 / 9 | 217 vs 194 (+23) |
| `agentic_consensus` | Ref-Visible | 39 | 0.7179 | 23/39 (59.0%) | 35/39 (89.7%) | 5 / 10 | 204 vs 194 (+10) |
| `agentic_consensus_tracked` | Ref-Visible | 39 | 0.9487 | 20/39 (51.3%) | 35/39 (89.7%) | 8 / 9 | 188 vs 194 (-6) |

Four quantitative root causes explain the paradox:

1. **Absence-of-Signal Penalty in Tight-Zoom Broadcasts (Causes B + D)**: In 5 representative FloGrappling failure clips (30 frames inspected at exact scoring timestamps), tight camera zoom cropped the standing center referee above the waist in **22/22 scoring frames (0% readable upper-body/hands)**. Because `agentic_consensus` Ref-Visible tells Neon to combine grappling with referee signals, missing referee confirmation caused **5x more real point events to be downgraded to advantages** (`5` vs `1` in `Ref-Masked`).
2. **Carbon Boolean Over-Rejection Caused the Entire `agentic_consensus_tracked` Regression (Causes A + B)**: Contrary to hypothesis, `mat_tracker` actually **improved** No-Gi Ref-Visible MAE by `-0.2500` (`1.0833 -> 0.8333`, `n=6`). The entire `+0.3182` MAE regression (`0.6515 -> 0.9697`) occurred on the **33 untracked Contrast-Gi bouts where `mat_tracker` never ran**, driven by Carbon's added `stabilized_3s_in_bounds` and `takedown_initiated_before_guard_pull` hard vetoes plus 1/3-split SoM overlays on Contrast Gi.
3. **`ref_gesture_detector.py` Is 100% Unwired and Wristband Lock Is Absent (Cause C)**: Zero callsites in `backend/rollmetrics/` import or call `ref_gesture_detector.py`. Only `3/39 (7.7%)` calibration bouts include explicit Green/Yellow IBJJF band text in appearance metadata (`K4iPawj2Faw`, `MLICwdfjiPk`, `M_llujPlCoY`).
4. **MediaPipe Is Unavailable and Yellow Mat Borders Trigger HSV False Positives (Cause D)**: `mediapipe` is uninstalled in `.venv` (`scan_video_for_ref_gestures()` returns `0` signals), and `detect_green_yellow_wristband_hsv()` false-positives on IBJJF yellow mat borders (`27.45%` yellow pixels in `K4iPawj2Faw`, `8.08%` in `D8FeAWzXUxU`) because yellow pixels alone can exceed `min_green_yellow_ratio=0.08`.

## 2. Root Cause Breakdown

### Cause A: Tracker / Crop Regressions (`mat_tracker` / `som_overlay`)

Splitting the 39 shared bouts by `should_apply_mat_tracker(division)` (No-Gi or same-color Gi vs Contrast Gi):

| Subset | n | `ac_vis` MAE | `ac_mask` MAE | `act_vis` MAE | `act_vis` vs `ac_vis` | Net Pts Bias (`ac_vis -> act_vis`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tracked (No-Gi)** | 6 | 1.0833 | 0.6667 | **0.8333** | **-0.2500 (improved)** | +5 -> +6 |
| **Untracked (Contrast Gi)** | 33 | **0.6515** | **0.6515** | 0.9697 | **+0.3182 (regressed)** | +5 -> -12 |

- On the 6 No-Gi bouts where `mat_tracker` actually cropped and tracked the mat, `act_vis` improved `flograppling-AHOj2wu36dc` (`3.0 -> 2.0`) and `flograppling-K4iPawj2Faw` (`1.5 -> 1.0`).
- On the 33 Contrast-Gi bouts where `mat_tracker` was skipped, `act_vis` regressed on 7 bouts (`sum delta MAE = +11.5`) and doubled under-scored bouts (`4 -> 8`), flipping net bias from `+5` to `-12` points.
- Note that `should_apply_som_overlay()` still ran on Contrast Gi whenever `cluster.vote_count == 1`, adding synthetic cyan/amber overlays to clean Blue-vs-White Gi clips during Carbon tie-breaker review.

### Cause B: Carbon Over-Rejection and Downgrading of Real Calls

Event-level alignment against the 57 ground-truth point events across the 39 shared bouts (`+/-25s` window):

| Strategy | GT Point Events | Exact Match | Wrong Magnitude | Downgraded to Adv | Actor Swap | Completely Missed | False Positive Pts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ac_vis` | 57 | 29 | 7 | **5** | 2 | 14 | 44 |
| `ac_mask` | 57 | 27 | 7 | **1** | 2 | 20 | 51 |
| `act_vis` | 57 | 27 | 7 | **4** | 2 | **17** | 41 |

Key failure bouts proving Carbon over-rejection and absence-of-referee downgrading:

| Match ID | Uniform | GT Pts | `ac_vis` | `ac_mask` | `act_vis` | Mechanism |
| --- | --- | --- | --- | --- | --- | --- |
| `flograppling-HFs52T0vuGI` | Gi | 9-0 | 7-0 (1.0) | 7-0 (1.0) | **0-2 (5.5)** | `act_vis` Carbon downgraded real `+7` pass+mount at `t=512s` to a single `+1 adv` (`+4.5 MAE` hit). |
| `flograppling-729k4AvpAL0` | Gi | 2-11 | **2-4 (3.5)** | 2-11 (0.0) | **2-4 (3.5)** | Both Ref-Visible runs downgraded/missed B's `+7` pass+mount (`t=293s` adv); referee cropped off-frame. |
| `flograppling-D8FeAWzXUxU` | Gi | 6-0 | **2-0 (2.0)** | 6-0 (0.0) | **2-0 (2.0)** | Both Ref-Visible runs downgraded A's `+4` back control (`t=251-284s`) to `+1 adv`; referee cropped above waist. |
| `flograppling-d1g1Yb6J9aQ` | Gi | 8-0 | 8-0 (0.0) | 8-0 (0.0) | **5-0 (1.5)** | `act_vis` Carbon downgraded A's `+3` guard pass at `t=282s` to `+1 adv`. |
| `flograppling-pS3lckR5U3s` | Gi | 0-7 | 0-7 (0.0) | 0-4 (1.5) | **0-4 (1.5)** | `act_vis` Carbon downgraded B's `+3` guard pass to `+1 adv`. |
| `flograppling-QiOoEpKKMUg` | Gi | 6-6 | 6-6 (0.0) | 6-6 (0.0) | **4-6 (1.0)** | `act_vis` Carbon rejected A's real `+2` sweep at `t=531.5s`. |
| `flograppling-P5UycnUKDZM` | Gi | 4-0 | 4-2 (1.0) | 4-2 (1.0) | **2-2 (2.0)** | `act_vis` Carbon rejected A's real `+2` takedown at `t=254.5s`. |

Meanwhile, `ac_vis` beat `ac_mask` on 7 bouts (`sum gain = +10.5`, e.g., `Y5gPLS0gfJ4`, `pS3lckR5U3s`, `VoVPguc6aVQ`, `HJaHI9pUZX4`) where visible wide-angle referee framing suppressed phantom over-scoring.

### Cause C: Wristband / Arm Attribution Errors and Zero Wiring

- `grep` across `backend/rollmetrics/` confirms **0 callsites** for `ground_referee_wristband_mapping()`, `format_ibjjf_ref_gesture_prompt_block()`, `build_ref_gesture_var_prompt()`, `scan_video_for_ref_gestures()`, or `reconcile_gesture_and_biomechanics()`.
- Only `3/39 (7.7%)` calibration bouts declare the Green/Yellow IBJJF band in `matches.jsonl` appearance strings (`flograppling-K4iPawj2Faw`, `flograppling-MLICwdfjiPk`, `flograppling-M_llujPlCoY`).
- Without wristband grounding, `ac_vis` still incurred `2` event-level actor attribution swaps and `7` wrong-magnitude point errors (e.g., `flograppling-K4iPawj2Faw` scored `+3 guard_pass` when GT was `+1 adv`; `flograppling-b9IvD33EsSQ` scored `+4 back_control` at `t=157s` when GT was `0 pts`).

### Cause D: Broadcast Referee Visibility Rate and MediaPipe Feasibility

Direct frame inspection of 5 representative `Ref-Visible` failure clips (`clips/{mid}/masked.mp4`, 6 frames per clip = 30 frames total, 22 frames inside active scoring windows):

| Clip | Scoring Moment Inspected | Referee Framing in Scoring Frames | `scan_video_for_ref_gestures()` | Full-Frame HSV Yellow FP |
| --- | --- | --- | ---: | --- |
| `flograppling-729k4AvpAL0` | `t=296..304s`, `424..432s` | Off-frame at `300s`/`304s`; raised arm cropped above top edge at `424s` | 0 | No (2.7%) |
| `flograppling-D8FeAWzXUxU` | `t=250..258s`, `280..288s` | Shins/waist only in all 6 frames; upper body & raised hands cropped above `y=0` | 0 | **Yes (8.1% at 258s)** |
| `flograppling-HFs52T0vuGI` | `t=506..522s` | Off-frame in 5/6 frames; back-to-camera shoulders cropped at `522s` | 0 | No (0.4%) |
| `flograppling-K4iPawj2Faw` | `t=38..42s`, `284..296s` | Raised arm at `42s` has hand cropped above `y=0`; off-frame/legs-only at `284..296s` | 0 | **Yes (27.5% at 284s)** |
| `flograppling-b9IvD33EsSQ` | `t=154..162s`, `314..350s` | Off-frame or legs/waist only in all 6 frames; hands above shoulder always cropped | 0 | No (2.6%) |

Aggregate visibility across the 30 inspected frames:
- **Referee upper body + hands readable in scoring frames**: `0 / 22 (0.0%)`
- **Referee legs/waist only (upper body & raised hand cropped above `y=0`)**: `15 / 30 (50.0%)`
- **Referee completely off-frame**: `12 / 30 (40.0%)`
- **Referee full body visible (wide neutral/reset shots only)**: `3 / 30 (10.0%)`

Implications for MediaPipe:
1. `is_mediapipe_available()` is `False` in `.venv` (and `.task` pose/hand models are absent), so `scan_video_for_ref_gestures()` is a no-op today.
2. Even with MediaPipe installed, tight broadcast framing cuts off shoulders and raised hands above `y=0` in ~90% of scoring moments, capping pure-MediaPipe recall on FloGrappling clips near zero. MediaPipe pose/hand scanning is viable only on wide fixed-angle matside cameras (e.g., tripod/IBJJF matside feeds), and must remain an optional precision booster rather than a required gate.
3. `detect_green_yellow_wristband_hsv()` currently sums `yellow_ratio + green_ratio >= 0.08`, allowing yellow IBJJF mat borders alone to trigger a positive match. It must require **both** green and yellow pixels (`green_ratio >= 0.015 and yellow_ratio >= 0.015`).

## 3. Actionable Design: Referee-Authority `Ref-Visible` Scorer

To beat `Ref-Masked` (`0.65 MAE`) and push toward `<0.35 MAE`, `Ref-Visible` must follow an **Asymmetric Precision-First Architecture (Biomechanics-Default, Referee-Override-Only-When-Visibly-Confirmed)**:

1. **Stage 0: Wire Wristband Lock (`ground_referee_wristband_mapping`)**:
   - Run `ground_referee_wristband_mapping()` in parallel with `ground_athlete_identities()` inside `score_video_agentic_consensus()` when `allow_referee_signals=True` (zero extra latency; 2-frame vision fallback when metadata lacks Green/Yellow band text).
   - Inject `format_ibjjf_ref_gesture_prompt_block(wristband_anchor)` into Stage-1 Neon prompts and Stage-2 Carbon prompts.
   - Fix `detect_green_yellow_wristband_hsv()` to require `green_ratio >= 0.015 and yellow_ratio >= 0.015` (eliminating yellow-mat false positives).

2. **Stage 1: Eliminate the Absence-of-Signal Penalty**:
   - Update `build_clean_ibjjf_consensus_prompt(allow_referee_signals=True)` with an explicit asymmetric rule: *"Broadcast cameras frequently zoom in and crop the referee out of frame. NEVER downgrade or skip a clear >=3.0s biomechanical score just because the referee is off-frame or cropped above the waist. Treat referee gestures as authoritative ONLY when the referee's raised hand and fingers are clearly visible inside the frame."*

3. **Stage 2: Referee-Override Carbon Tie-Breaker (`CARBON_TIEBREAKER_SCHEMA`)**:
   - Add 4 optional fields to `CARBON_TIEBREAKER_SCHEMA` when `allow_referee_signals=True`:
     - `referee_upper_body_visible: boolean`
     - `ref_gesture_kind: enum` (`two_fingers_vertical`, `three_fingers_vertical`, `four_fingers_vertical`, `arm_horizontal_advantage`, `penalty_fist`, `match_end_x_arms`, `ref_occluded`, `none`)
     - `ref_signaling_arm: enum` (`wristband`, `bare`, `right`, `left`, `both`, `none`)
     - `ref_finger_count: integer`
   - **Override Rule 1 (Positive Referee Authority)**: If `referee_upper_body_visible == True` and `ref_gesture_kind in {2, 3, 4}_fingers_vertical` with `confidence >= 0.78`, **bypass** the strict `stabilized_3s_in_bounds`, `legs_cleared_for_3s`, `both_hooks_or_body_triangle_for_3s`, and `takedown_initiated_before_guard_pull` vetoes, and call `reconcile_gesture_and_biomechanics()` with the Stage-0 `RefWristbandAnchor`.
   - **Override Rule 2 (Negative Veto Only When Clearly Visible)**: Downgrade a candidate point to advantage via referee gesture ONLY when `referee_upper_body_visible == True` and `ref_gesture_kind == arm_horizontal_advantage`. When `referee_upper_body_visible == False`, fall back 100% cleanly to the `Ref-Masked` biomechanical adjudication.
   - **Override Rule 3 (Fix Untracked Gi Over-Rejection)**:
     - Scope `stabilized_3s_in_bounds` hard downgrade strictly to `1/3` single-pass clusters (do not hard-downgrade `2/3` majority clusters on Contrast Gi, which caused the `HFs52T0vuGI` `+4.5 MAE`, `d1g1Yb6J9aQ` `+1.5 MAE`, and `pS3lckR5U3s` `+1.5 MAE` regressions).
     - Restrict `should_apply_som_overlay()` to No-Gi and same-color Gi only (remove the `cluster.vote_count == 1` trigger on Contrast Gi).
     - Keep `mat_tracker` enabled for No-Gi and same-color Gi where it delivered `-0.25 MAE`.

4. **Expected Calibration Impact**:
   - Restoring `2/3`-majority protection and removing Contrast-Gi SoM recovers the `+0.318 MAE` untracked regression immediately (`0.95 -> 0.65 MAE`).
   - Adding asymmetric Stage-1 prompting + Referee-Override Carbon recovers the `D8FeAWzXUxU` (`+2.0`) and `729k4AvpAL0` (`+3.5`) absence-of-signal downgrades while preserving the 7 bouts where visible referee signals already beat `Ref-Masked`, targeting **`~0.45-0.50 MAE`** raw (and **`<0.35 MAE`** clean-label) on `calibration`.
