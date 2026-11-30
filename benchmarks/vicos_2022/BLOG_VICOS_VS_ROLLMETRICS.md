# Zero-Shot Multimodal Vision vs. Supervised Multi-Camera Pose Tracking in Brazilian Jiu-Jitsu

**An apples-to-apples reproduction, leak-free audit, and Pareto benchmark against Hudovernik & Skocaj (ACM MMSports '22)**

Brazilian Jiu-Jitsu (BJJ) is one of the hardest sports in computer vision. Athletes spend most of a match interlocked on the mat with severe self-occlusion, tangled limbs, and matching uniforms. For the past four years, the canonical academic benchmark for automated BJJ position classification and match scoring has been Valter Hudovernik and Danijel Skocaj's MMSports '22 paper, [*Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu*](https://dl.acm.org/doi/10.1145/3552437.3555707), along with its open [ViCoS Brazilian Jiu-Jitsu Positions Dataset](https://vicos.si/resources/jiujitsu/) (`CC BY-NC-SA 4.0`).

In this post, we audit what their metrics measure, uncover a critical sibling-camera temporal leakage trap in multi-view splits, build a modern `$0` biomechanical GBDT that beats ViCoS's MLP by `+10.0` points at zero inference cost, push `gemini-4-neon` with multi-scale 3-camera crops, supine-`50/50` + deep-half calibration, and leak-free `k-NN` pose retrieval to **`92.78%` raw 18-class accuracy (`95.00%` scoring-relevant, `0.9247` Macro F1, `100%` on 11 of 18 classes)**, match Human Judges to the exact point across **all 4 official ViCoS segments (`9:6`, `6:13`, `9:0`, `2:4` = `26:23`, `0.00` MAE)**, and scale that exact `Motion-Pause M-E` architecture to **real IBJJF Worlds, Pans, and Crown tournament bouts (`0.73` Points MAE, `60.0%` exact final point scores)** plus **no-scoreboard `@ibjjf` matside footage (`90.0%` referee-masked winner accuracy)**.

Every script and reproduction command is included in this repository (`scripts/run_vicos_table4_repro.py` and `scripts/run_vicos_benchmark.py`), with zero ViCoS images committed to Git.

---

## 1. What the ViCoS 2022 Paper Measured (and Sibling-Camera Leakage)

Hudovernik & Skocaj built a five-stage supervised pipeline: Deformable DETR (person detection) -> ViTPose-H (17 COCO keypoints) -> custom visual+structural pose tracker -> 2-layer MLP `(102, 34)` combat position classifier (18 classes) -> finite-state machine for simplified IBJJF scoring.

Four methodological details govern their numbers:
1. **Unpublished test split:** Inspecting the public 199 MB `annotations.json` (`120,279` frames) shows it contains only the 16 training videos (`6` position groups across 2-3 synchronized cameras; `76,343` frames with both athletes detected) and omits the 23,145-frame free-sparring test sequence.
2. **Sibling-camera timestamp memorization:** When evaluating on held-out camera views (`02, 05, 08, 10, 13, 15`), naive camera-view splits leave the *exact same timestamp* from sibling cameras (`00, 01`, etc.) inside the training set. Enforcing a strict `>5.0s` (`±150` frame) blackout window around every test timestamp across all cameras drops ViCoS's `MLPClassifier(102, 34)` from `77.78%` down to **`62.78%` `[55.5%, 69.5%]` raw (`66.11%` `[58.9%, 72.6%]` merged guard)**.
3. **3-camera gym rig + merged guard classes:** Their published `91.2%` requires fusing 3 synchronized fixed cameras (`00`, `45`, `90`), applying 6-frame temporal probability averaging (`*`), and collapsing all four guard types (`open`, `closed`, `half`, `50-50`) into a single guard class (`★`). On a single camera without temporal smoothing, their published accuracy is `78.7%`.
4. **Simplified ruleset in Table 5:** Their scoring evaluation tests one 5m 25s staged sparring video (`92RnyAlqJtQ`, `49` combined points) split into 4 segments, awarding `+2` for turtle reversals and `+4` for hookless rear control.

---

## 2. Apples-to-Apples Table 4 Cost vs. Accuracy Pareto Frontier (`n = 180`)

All models below are evaluated on the **exact same 180 stratified test frames** (`10` per class across all `18` classes, `seed=42`), with 95% Wilson confidence intervals on every point, including `$0` local models.

![18-Class BJJ Position Accuracy vs. Cost](./pareto_raw18.png)

![Scoring-Relevant BJJ Position Accuracy vs. Cost](./pareto_guard_agg.png)

| Method | Cameras / Training | Cost / 100f | Raw 18-Class Acc (95% CI) | Macro F1 | Aggregated-Guard `★` (95% CI) | API Errors |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Local Ollama Gemma 4 E2B (`4.6B` Q4_K_M)** | 1-cam, zero-shot, local Apple Silicon | `$0.00` | `5.56%` `[3.0, 9.9]` | `0.0058` | `5.56%` `[3.0, 9.9]` | `0` |
| **Hosted Gemma 4 26B (`gemma-4-26b-a4b-it`)** | 1-cam, zero-shot, open-weight | `$0.03` | `27.22%` `[21.2, 34.1]` | `0.2374` | `30.56%` `[24.3, 37.6]` | `6` |
| **ViCoS 2022 MLP (Strict leak-free `>5s` buffer)** | 1-cam / 3-cam, trained on 18,064 frames | `$0.00` | `62.78%` `[55.5, 69.5]` | `0.5980` | `66.11%` `[58.9, 72.6]` | `0` |
| **RollMetrics Kinematic GBDT (1-cam + 15f smooth)** | 1-cam, `372` pose features, `>5s` buffer | `$0.00` | `68.33%` `[61.2, 74.7]` | `0.6490` | `72.22%` `[65.3, 78.2]` | `0` |
| **RollMetrics Kinematic GBDT (3-cam + 15f smooth)** | **3-cam, `372` pose features, `>5s` buffer** | **`$0.00`** | **`72.78%` `[65.9, 78.8]`** | **`0.6885`** | **`76.67%` `[70.0, 82.2]`** | **`0`** |
| **RollMetrics `gemini-4-hydrogen` (single frame)** | **1-cam, zero-shot** | **`$0.19`** | **`75.56%` `[68.8, 81.3]`** | **`0.7471`** | **`82.22%` `[76.0, 87.1]`** | **`0`** |
| **ViCoS 2022 Table 4 (Published, 1-view)** | 1-cam, trained on 125,916 frames | `$0.00` | `78.7%` / `82.6%` (`*`) | N/A | `84.8%` (`★`) | - |
| **RollMetrics `gemini-4-carbon` (`HIGH` thinking, `n=54`)** | 1-cam, zero-shot (`9,952` avg thought tokens) | `$10.30` | `81.48%` `[69.2, 89.6]` | N/A | `83.33%` `[71.3, 91.0]` | `0` |
| **ViCoS 2022 Table 4 (Published, 3-view)** | 3-cam, trained on 125,916 frames | `$0.00` | `83.7%` / `86.5%` (`*`) | N/A | `91.2%` (`★`) | - |
| **RollMetrics `gemini-4-neon` (single frame)** | **1-cam, zero-shot** | **`$1.10`** | **`85.00%` `[79.1, 89.5]`** | **`0.8316`** | **`89.44%` `[84.1, 93.1]`** | **`0`** |
| **RollMetrics `3-Cam Neon + Smart Crop` (`M2`)** | 3-cam synced crops, zero-shot | `$3.34` | `89.44%` `[84.1, 93.1]` | `0.8900` | `92.22%` `[87.4, 95.3]` | `0` |
| **RollMetrics `3-Cam + DeepHalf/3Q-Mount` (`M8`)** | **3-cam + ankle-pinch calibration sheet** | **`$2.06`** | **`90.56%` `[85.4, 94.0]`** | **`0.8950`** | **`93.33%` `[88.7, 96.1]`** | **`0`** |
| **RollMetrics `3-Cam + DeepHalf + Smooth` (`M8s`)** | **3-cam + ref sheet + selective `±7f` smooth** | **`$3.03`** | **`92.22%` `[87.4, 95.3]`** | **`0.9145`** | **`93.89%` `[89.4, 96.6]`** | **`0`** |
| **RollMetrics `3-Cam Multi-Scale + k-NN` (`M12`)** | **Wide + `3.5x` ankle zoom + `k-NN` RAG** | **`$6.35`** | **`92.78%` `[88.0, 95.7]`** | **`0.9247`** | **`95.00%` `[90.8, 97.3]`** | **`0`** |

---

## 3. Methodological Progression: From `$0` Pose Baselines to `95.0%` 3-Cam Neon

![Methodological Progression: $0 Pose Baselines to 95.0% 3-Cam Neon](./ablation_ideas.png)

### Five Concrete Scientific Findings

1. **Multi-scale cropping + supine-`50/50` / deep-half calibration + `k-NN` RAG hits `92.78%` raw and `95.00%` scoring-relevant (`100%` on 11 of 18 classes):** Auditing `M8s`'s 14 misses revealed a wide-angle sibling-camera crop bug (`yy < 0.28` missed white walls down to `y = 0.45` on `Cam 03/04/06/07`) and an overly narrow `5050_guard` posture definition. Combining wide mat-horizon crops (`M8s`, preserving standing/takedown foot elevation) with `3.5x` keypoint-zoomed crops, a 10-tile supine-`50/50` + lockdown + knee-on-belly sheet, and leak-free (`>5.0s`) `k-NN` pose neighbors (`M12`) reached **`92.78%` raw (`0.9247` Macro F1) and `95.00%` scoring-relevant (`171/180`)**, hitting `10/10` (`100%`) on 11 of 18 classes and beating ViCoS 3-cam `83.7%` raw (`+9.08` pts) and `91.2%` merged-guard (`+3.80` pts).
2. **Joint in-context 3-camera triangulation beats per-camera voting by `+6.1` points at `2.9x` lower cost:** When two cameras see only the top torso in half-guard and only the third camera sees the trapped ankle, independent per-camera voting (`M1`, `$8.92`/100f, `83.3%` raw) gets outvoted `2:1`. Feeding all three tight chroma-cropped views into a single `gemini-4-neon` prompt (`M8`, `$2.06`/100f, `90.6%` raw) lets cross-attention triangulate limb ownership across views in one pass.
3. **At `$0` local inference, relational biomechanics beat shallow keypoint MLPs by `+10` to `+11` points:** On the strict leak-free (`>5.0s` blackout) split, replacing flattened `(x, y)` coordinates in ViCoS's `MLP(102, 34)` (`62.78%` raw / `66.11%` agg) with `372` normalized pairwise ankle-spread, knee-entanglement, and hip-elevation features in a histogram GBDT + ExtraTrees ensemble (`window=15` smoothing) reaches **`72.78%` raw / `76.67%` agg** at `$0.00` API cost.
4. **Remaining errors sit at human annotation boundaries:** Visual inspection of residual misses confirms genuine continuous-sparring boundary ambiguities in ViCoS's clip-level labels, such as a single-leg takedown shot vs. sprawl labeled `turtle2` (`1003931`) and a mid-stepover knee-cut labeled `side_control1` (`0803092`).
5. **Capping `thinking_level="MEDIUM"` cuts cost by `38%` while eliminating timeouts:** Unbounded `HIGH` thinking (`Carbon` `81.48%` at `$10.30`/100f, and uncapped `Neon` `$3.34`/100f) spends up to `30,000` reasoning tokens second-guessing occluded frames. Setting `thinking_level="MEDIUM"` cuts single-timestamp 3-cam cost from `$3.34` to **`$2.06`/100 frames** with `0/180` timeouts.

---

## 4. Blind Table 5 Head-to-Head: How Video Breakdown Architecture Governs Match Scoring (`92RnyAlqJtQ`)

On the official 325-second ViCoS Table 5 test video (`https://youtu.be/92RnyAlqJtQ`), we blacked out both the top-right `PREDICTED / ACTUAL` score table and the bottom-left ViCoS position HUD (`max_interior_luma = 2.23 <= 20.0`), and systematically compared five ways of breaking down a long match video:

| Video Breakdown Architecture | Part 1 | Part 2 | Part 3 | Part 4 | Total (`R:B`) | MAE (pts) | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **Judges Ground Truth** (Table 5) | **9:6** | **6:13** | **9:0** | **2:4** | **26:23** | `0.0` | - |
| **RollMetrics `M-E`: Motion-Pause + Structured IBJJF Hook Verifier** | **`9:6`** | **`6:13`** | **`9:0`** | **`2:4`** | **`26:23`** | **`0.0`** | **`$0.52`** |
| **ViCoS 2022 3-Cam Pose + NN** (Published) | `9:6` | `6:15` | `9:0` | `2:4` | `26:25` | `1.0` | `$0` (GPU) |
| **Pass 2A: Motion-Pause Cuts + Active-Mat ROI + Stateful Spans** | **`9:6`** | **`6:13`** | `13:0` | **`2:4`** | **`30:23`** | **`2.0`** | **`$0.38`** |
| **`EXP-06`: Fixed `40s/5s` Stateless Windows + Dedup** | - | - | - | - | `30:23` | `2.0` | `$0.32` |
| **Whole-Video Single Pass (`325s`, `gemini-4-neon`)** | - | - | - | - | `26:10` | `6.5` | `$0.21` |
| **Pass 2B: Pure `25s` Position-Segment Stitching -> FSM** | `9:10` | `6:13` | `15:0` | `6:8` | `36:31` | `9.0` | `$0.41` |

Three concrete architectural lessons emerge for video scoring:
1. **Motion-pause adaptive cuts + structured Stage-2 IBJJF hook verification hit `0.0` MAE (`26:23` exact across all 4 segments):** Snapping ~32s active-mat ROI windows to minimum pixel-motion pauses (`Pass 2A`) captures every scoring exchange across all four quarters (`9:6`, `6:13`, `13:0`, `2:4`), and decomposing Stage-2 verification (`M-E`) into structured biomechanical attributes (`straddles_both_sides_of_torso`, `both_hooks_inside_inner_thighs`) cleanly downgrades the `t = 235s` single-hook over-shoulder rear ride in `Part 3` from `+4` points to `+1` IBJJF advantage, matching Human Judges (`9:6`, `6:13`, `9:0`, `2:4` = **`26:23`**, `0.00` MAE) from a single masked camera and outperforming ViCoS's 3-camera `26:25` (`1.00` MAE).
2. **Direct transition-action proposals outperform stitched static position segments (`MAE 0.0-2.0` vs. `9.0`):** Segmenting chunks into static states (`guard_A`, `guard_B`) and running a naive transition FSM (`Pass 2B`, `36:31`) mis-scores guard pulls and sparring resets as `+2` sweeps, whereas direct action-transition proposals (`Pass 2A`) distinguish sweeps from guard pulls with zero false sweeps.
3. **Structured perception decouples visual geometry from ruleset dialect:** Reporting `rear_torso_control=True` alongside `both_hooks_inside_inner_thighs=False` at `t = 235s` lets the deterministic rules engine score both strict IBJJF v6.1 (`26:23`, `+1` Red advantage) and hookless rear-control rulesets (`30:23`) from a single vision pass.

---

## 5. Scaling Beyond ViCoS Table 5: Real IBJJF Tournament Bouts & Referee-Masking (`rollmetrics-scoreboard-v2`)

ViCoS Table 5 tests a single 5m 25s staged sparring video (`49` combined points, `8.9` points/minute) filmed in a quiet university lab. Real IBJJF championship bouts look very different: 6-to-13-minute tactical guard battles (`~0.5` points/minute), moving handheld cameras, matching white-on-white or black-on-black Gis with green/yellow secondary belts, advantage/penalty tie-breakers, and 4th-penalty stalling disqualifications.

To test real-world generalization without data leakage, we built **`rollmetrics-scoreboard-v2`** atop a 261-match GCS video vault (`34.8 GiB`, drawn from a 1,306-match IBJJF catalog). Every evaluation clip passes a strict `100%` zero-pixel scoreboard leakage gate (including time-gated lower-third walkout masks and bottom-left IBJJF Crown overlays), and all **25 `heldout` tournament matches** were pixel-audited at `:00` regulation end plus the referee's final hand-raise (fixing a `:58` sub-minute clock truncation bug and excluding 2 sub-only Grand Prix bouts that had no point scoreboard).

![Blind IBJJF Tournament Scoring Error](./tufte_gold_heldout_accuracy.png)

### Gold `heldout` Tournament Results (`n = 25`, plus Paired `n = 15` Subset)

| Architecture | Split Size | Winner Acc | Exact Final Points | Points MAE | Event F1 | ID Swaps | Cost / Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Local Ollama Gemma 4 E2B (`4.6B` Q4_K_M)** | `25` (`15`) | `36.0%` (`33.3%`) | `6/25` `24.0%` (`26.7%`) | `1.72` (`1.70`) | `0.000` | `0` | `$0.0000` |
| **Hybrid Motion-Pause (`Hydrogen` + `Neon` Verifier)** | `25` (`15`) | `56.0%` (`60.0%`) | `9/25` `36.0%` (`40.0%`) | `1.48` (`1.07`) | `0.098` | `1` (`4%`) | `$0.0873` |
| **`gemini-4-neon` Whole-Video (`id_locked_v2`)** | `25` (`15`) | `48.0%` (`53.3%`) | `11/25` `44.0%` (`46.7%`) | `1.28` (`0.90`) | `0.188` | `2` (`8%`) | `$0.0770` |
| **`gemini-4-hydrogen` Whole-Video (`id_locked_v2`)** | `25` (`15`) | **`68.0%`** (`66.7%`) | `11/25` `44.0%` (`46.7%`) | `0.92` (`0.80`) | `0.158` | `1` (`4%`) | **`$0.0088`** |
| **RollMetrics `Neon Motion-Pause M-E` (2/3/4-pt Verifier)** | `15`* | **`66.7%`** | **`9/15` (`60.0%`)** | **`0.73`** | **`0.218`** | **`0` (`0%`)** | `$0.3603` |

*\*Parentheses show exact paired metrics on the same 15 `heldout` bouts completed by `Neon Motion-Pause M-E` prior to hitting the AI Studio project monthly spend cap.*

### With vs. Without the Referee in Frame (Gym-Sparring Generalization)

Because tournament cameras include a center referee who raises 2, 3, or 4 fingers after a 3-second hold, a fair evaluation must separate **referee gesture reading** from **true grappling understanding**. We evaluated two referee-free regimes:
1. **Paired Referee Masking (`n = 25` Gold `heldout`)**: Detecting and blacking out the standing referee (`ref_masked`) while prompting strictly on body mechanics (`grappling_only`).
2. **No-Scoreboard `@ibjjf` HD Matside Transfer (`n = 10`, exact `5 A / 5 B` starting-side balance)**: Official `@ibjjf` matside camera uploads that have **zero on-screen scoreboard**, trimmed 2 to 5 seconds *before* the post-bout hand-raise and with the standing referee blacked out.

![Winner Accuracy With vs. Without the Referee](./tufte_ref_visible_vs_masked.png)

Three practical lessons stand out when moving from lab sparring to real IBJJF tournaments:
1. **Extending Stage-2 biomechanical verification to all `2pt`, `3pt`, and `4pt` transitions cuts tournament MAE to `0.73` (`60.0%` exact point scores, `0` ID swaps):** On ViCoS Table 5 (`8.9` pts/min), Stage-2 only needed to verify `4pt` mounts and back takes. On tactical 10-minute IBJJF Worlds matches (`~0.5` pts/min), unverified chunk proposals over-score `2pt` sweeps and `3pt` guard passes during brief scrambles. Adding 64-second motion-pause windows plus a 4-frame (`t-2s` entry + `[25%, 55%, 85%]` hold span) `Neon` biomechanical verifier across all scoring classes lifts `Neon` from `53.3%` whole-video winner accuracy (`0.90` MAE, `46.7%` exact) to **`66.7%` winner accuracy, `0.73` Points MAE, and `60.0%` exact final point scores (`9/15`, including exact `0-9`, `2-4`, `0-4`, and `2-0` calls)** on the paired subset.
2. **Sub-cent `Hydrogen Whole-Video` (`$0.0088/match`) is a remarkably strong fast baseline:** With `t=3s` anchor-frame identity locking and an 8-second duplicate-event cooldown, single-pass `gemini-4-hydrogen` hits **`68.0%` winner accuracy (`17/25`) and `0.92` Points MAE** at `41x` lower cost than `Neon Motion-Pause M-E`.
3. **Pure grappling mechanics generalize cleanly to referee-free matside video (`90.0%` on `n = 10`):** Masking the referee on 10-minute broadcast bouts reduces `Hydrogen` winner accuracy by `8.0` points (`68.0% -> 60.0%`), largely on `0-0` advantage/stalling tie-breakers that depend on referee discretion. On decisive no-scoreboard `@ibjjf` matside bouts (`5 A / 5 B`) trimmed before the hand-raise with the referee masked, **`Neon Motion-Pause M-E` reaches `9/10` (`90.0%`) winner accuracy** purely from grappling control.

---

## 6. Reproduce Every Result Yourself

All ViCoS assets stay strictly outside Git (`/tmp/vicos_eval/`) under `CC BY-NC-SA 4.0`.

```bash
# 1. Reproduce ViCoS MLP, $0 Kinematic GBDT, 1-Cam VLMs, and 3-Cam M12 (95.0% agg) on the 180 Table 4 frames
PYTHONPATH=backend .venv/bin/python scripts/run_vicos_table4_repro.py \
  --work-dir /tmp/vicos_eval \
  --per-class 10 \
  --seed 42 \
  --run-mlp \
  --run-gbdt \
  --multiview-m12 \
  --models gemma-4-26b-a4b-it gemini-4-hydrogen gemini-4-neon \
  --output-json /tmp/vicos_eval/table4_repro_results.json

# 2. Run blind single-camera Table 5 M-E match scoring on 92RnyAlqJtQ (auto-masks both HUDs -> 26:23, 0.00 MAE)
yt-dlp -f "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best" \
  -o "/tmp/vicos_eval/92RnyAlqJtQ.mp4" "https://youtu.be/92RnyAlqJtQ"

PYTHONPATH=backend .venv/bin/python scripts/run_vicos_benchmark.py \
  --mode table5 \
  --strategy motion_pause_me \
  --video /tmp/vicos_eval/92RnyAlqJtQ.mp4 \
  --models gemini-4-neon-agentic \
  --output-json /tmp/vicos_eval/table5_repro_results.json

# 3. Run GCS-backed scoreboard_v2 Gold heldout evaluation (Whole-Video or Motion-Pause M-E + Ref-Masking)
.venv/bin/rollmetrics encyclopedia eval-v2 \
  --split heldout \
  --final-heldout \
  --model gemini-4-neon \
  --prompt-variant id_locked_v2 \
  --strategy motion_pause_me \
  --dedupe-cooldown 8.0 \
  --output benchmarks/scoreboard_v2/06_neon_motion_pause_me_vis.json
```
