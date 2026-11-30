# Zero-Shot Multimodal Vision vs. Supervised Multi-Camera Pose Tracking in Brazilian Jiu-Jitsu

**An apples-to-apples reproduction, leak-free audit, and Pareto benchmark against Hudovernik & Skocaj (ACM MMSports '22)**

Brazilian Jiu-Jitsu (BJJ) is one of the hardest sports in computer vision. Athletes spend most of a match interlocked on the mat with severe self-occlusion, tangled limbs, and matching uniforms. For the past four years, the canonical academic benchmark for automated BJJ position classification and match scoring has been Valter Hudovernik and Danijel Skocaj's MMSports '22 paper, [*Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu*](https://dl.acm.org/doi/10.1145/3552437.3555707), along with its open [ViCoS Brazilian Jiu-Jitsu Positions Dataset](https://vicos.si/resources/jiujitsu/) (`CC BY-NC-SA 4.0`).

In this post, we audit what their metrics measure, uncover a critical sibling-camera temporal leakage trap in multi-view splits, build a modern `$0` biomechanical GBDT that beats ViCoS's MLP by `+10.0` points at zero inference cost, and scale `gemini-4-neon` with synchronized 3-camera crops and selective temporal smoothing to **`90.00%` raw 18-class accuracy (`92.78%` scoring-relevant)** across all 180 stratified test frames with zero training on ViCoS images.

Every script and reproduction command is included in this repository (`scripts/run_vicos_table4_repro.py` and `scripts/run_vicos_benchmark.py`), with zero ViCoS images committed to Git.

---

## 1. What the ViCoS 2022 Paper Measured (and Sibling-Camera Leakage)

Hudovernik & Skocaj built a five-stage supervised pipeline: Deformable DETR (person detection) -> ViTPose-H (17 COCO keypoints) -> custom visual+structural pose tracker -> 2-layer MLP `(102, 34)` combat position classifier (18 classes) -> finite-state machine for simplified IBJJF scoring.

Four methodological details govern their numbers:
1. **Unpublished test split:** Inspecting the public 199 MB `annotations.json` (`120,279` frames) shows it contains only the 16 training videos (`6` position groups across 2-3 synchronized cameras; `76,343` frames with both athletes detected) and omits the 23,145-frame free-sparring test sequence.
2. **Sibling-camera timestamp memorization:** When evaluating on held-out camera views (`02, 05, 08, 10, 13, 15`), naive camera-view splits leave the *exact same timestamp* from sibling cameras (`00, 01`, etc.) inside the training set. Enforcing a strict `>5.0s` (`±150` frame) blackout window around every test timestamp across all cameras drops ViCoS's `MLPClassifier(102, 34)` from `77.78%` down to **`62.78%` `[55.5%, 69.5%]` raw (`66.11%` `[58.9%, 72.6%]` merged guard)**.
3. **3-camera gym rig + merged guard classes:** Their published `91.2%` requires fusing 3 synchronized fixed cameras (`00`, `45`, `90`), applying 6-frame temporal probability averaging (`*`), and collapsing all four guard types (`open`, `closed`, `half`, `50-50`) into a single guard class (`★`). On a single camera without temporal smoothing, their published accuracy is `78.7%`.
4. **Simplified ruleset in Table 5:** Their scoring evaluation tests one 5m 25s staged sparring video (`92RnyAlqJtQ`, `49` combined points) split into 4 segments, awarding `+2` for turtle reversals and `+4` for hookless back control.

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
| **RollMetrics `gemini-4-neon` (Crop + Few-Shot, `M3`)** | 1-cam, zero-shot + training boundary sheet | `$3.58` | `83.89%` `[77.8, 88.5]` | `0.8224` | `88.33%` `[82.8, 92.2]` | `0` |
| **RollMetrics `gemini-4-neon` (single frame)** | **1-cam, zero-shot** | **`$1.10`** | **`85.00%` `[79.1, 89.5]`** | **`0.8316`** | **`89.44%` `[84.1, 93.1]`** | **`0`** |
| **RollMetrics `3-Cam Neon + Smart Crop` (`M2`)** | **3-cam synced crops, zero-shot** | **`$3.34`** | **`89.44%` `[84.1, 93.1]`** | **`0.8900`** | **`92.22%` `[87.4, 95.3]`** | **`0`** |
| **RollMetrics `3-Cam Neon + Crop + Smooth` (`M7`)** | **3-cam + selective `±7f` prob smooth** | **`$4.40`** | **`90.00%` `[84.7, 93.6]`** | **`0.8949`** | **`92.78%` `[88.0, 95.7]`** | **`0`** |

---

## 3. Seven Next-Gen Ablations: Why Joint 3-Camera Cropping Wins

To understand every lever between `$0` pose baselines and `$4.40`/100f frontier vision, we tested seven targeted hypotheses under strict camera synchronization (`seq 11` `29.799 fps` vs. `seq 13` `30.005 fps` ratio-aligned with zero label lookup) and `>5.0s` training blackouts:

![Methodological Progression: $0 Pose Baselines to 3-Cam Neon](./ablation_ideas.png)

| Hypothesis | Split | Raw 18-Class Acc | Scoring-Relevant (Agg) | Cost / 100f | Key Takeaway |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **Idea 7: `$0` Relational Kinematic GBDT (`372` features)** | `n=180` | `72.8%` (`131/180`) | `76.7%` (`138/180`) | `$0.00` | Crushes ViCoS MLP (`62.8%`/`66.1%`) by `+10.0` pts raw at `$0` via cross-athlete ankle/knee/hip distances |
| **Idea 3: Separate Skeleton Canvas (`M4`)** | `n=36` | `75.0%` (`27/36`) | `83.3%` (`30/36`) | `$3.31` | Side-by-side 2D COCO stick figures still propagate noisy occluded keypoint swaps into VLM reasoning |
| **Idea 4: Biomechanical Text Scalars + Crop (`M5`)** | `n=36` | `83.3%` (`30/36`) | `91.7%` (`33/36`) | `$3.85` | Matches few-shot sheet on `n=36` without obscuring pixels |
| **Idea 2: 1-Cam Smart Crop + Few-Shot Boundary Sheet (`M3`)** | `n=180` | `83.9%` (`151/180`) | `88.3%` (`159/180`) | `$3.58` | Eliminates all 90s high-res timeouts (`0/180` errors) |
| **Idea 1A: 3-Cam Independent Per-View Vote (`M1`)** | `n=36` | `83.3%` (`30/36`) | `91.7%` (`33/36`) | `$8.92` | Majority voting fails when 2 of 3 cameras cannot see a trapped half-guard ankle, while tripling prompt cost |
| **Idea 5: 3-Cam + Few-Shot + `Carbon LOW` Escalation (`M6`)** | `n=36` | `86.1%` (`31/36`) | `88.9%` (`32/36`) | `$3.73` | `Carbon LOW` eliminates `30k`-token timeouts, though overriding confident `Neon` `mount` calls hurts precision |
| **Idea 1B: 3-Cam Joint Smart Crop Strip (`M2`)** | `n=180` | **`89.4%`** (`161/180`) | **`92.2%`** (`166/180`) | **`$3.34`** | **Single-prompt cross-view triangulation doubles `half_guard1` recall (`40% -> 80%`) and hits `90%-100%` on 15/18 classes** |
| **Idea 6: Selective `±7f` Probability Smoothing (`M7`)** | `n=180` | **`90.0%`** (`162/180`) | **`92.8%`** (`167/180`) | **`$4.40`** | **`conf < 0.90` (`22.8%` of frames) captures `68.4%` of errors; independent `±0.23s` smoothing reaches `90.0%` raw / `92.8%` agg** |

### Five Concrete Scientific Findings

1. **Joint in-context 3-camera triangulation beats per-camera voting by `+5.6` points at `2.6x` lower cost:** When two cameras see only the top torso in half-guard and only the third camera sees the trapped ankle, independent per-camera voting (`M1`, `$8.92`/100f) gets outvoted `2:1` into `open_guard` or `closed_guard`. Feeding all three tight chroma-cropped views into a single `gemini-4-neon` prompt (`M2`, `$3.34`/100f) lets cross-attention triangulate limb ownership across views, lifting `half_guard1` accuracy from `40%` (1-cam) to `80%` and reaching `90%-100%` across 15 of 18 classes (`Macro F1 = 0.8900`).
2. **Calibrated confidence enables cheap selective temporal smoothing (`90.00%` raw / `92.78%` agg):** On `M2`, frames with `confidence >= 0.90` (`139/180` frames) already achieve **`95.68%` raw 18-class accuracy**, while the `41` uncertain frames (`conf < 0.90`) concentrate `13` of the `19` total errors. Smoothing only those uncertain timestamps across `[t - 7, t, t + 7]` (`±0.23s`) in probability space (`M7`) avoids multi-frame visual transition bleed and lifts full-set accuracy to **`90.00%` raw (`0.8949` Macro F1) and `92.78%` scoring-relevant**, beating ViCoS's published 3-camera `83.7%` raw (`+6.30` pts), `86.5%` smoothed (`+3.50` pts), and `91.2%` merged-guard (`+1.58` pts) benchmarks with zero ViCoS training.
3. **Remaining errors sit at human annotation boundaries:** Direct visual inspection of `M2`'s four misses on the `n=36` audit split revealed genuine IBJJF boundary ambiguities in the ViCoS labels: a single-leg takedown shot vs. sprawl labeled `turtle2` (`1003931`), an inside counter-foot-sweep (`ko-uchi-gari`) mid-exchange (`1309175`), a mid-stepover knee-cut into mount labeled `side_control1` (`0803092`), and seated shin-on-shin contact (`0503165`).
4. **At `$0` local inference, relational biomechanics beat shallow keypoint MLPs by `+10` to `+11` points:** On the strict leak-free (`>5.0s` blackout) split, replacing flattened `(x, y)` coordinates in ViCoS's `MLP(102, 34)` (`62.78%` raw / `66.11%` agg) with `372` normalized pairwise ankle-spread, knee-entanglement, and hip-elevation features in a histogram GBDT + ExtraTrees ensemble (`window=15` smoothing) reaches **`72.78%` raw / `76.67%` agg** at `$0.00` API cost.
5. **Unbounded `HIGH` thinking hurts occluded visual perception:** Both `gemini-4-carbon` (`HIGH` thinking, `81.48%` at `$10.30`/100f) and uncapped `Neon` occasionally spend `15,000-30,000` reasoning tokens second-guessing clean visual evidence on occluded `mount`/`half_guard` frames. Capping `thinking_level="MEDIUM"` eliminates socket timeouts (`0/180` errors) while preserving frontier accuracy.

---

## 4. Blind Table 5 Head-to-Head: Full-Match Scoring (`92RnyAlqJtQ`)

On the official 325-second ViCoS Table 5 test video (`https://youtu.be/92RnyAlqJtQ`), we blacked out both the top-right `PREDICTED / ACTUAL` score table and the bottom-left ViCoS position HUD via `ffmpeg`, verified zero leakage across 5 sampled frames (`max_interior_luma = 2.23 <= 20.0`), and evaluated both whole-video and overlapping sliding-window (`EXP-06`) pipelines:

| Method | Camera Rig / Training | Red Score | Blue Score | Winner | MAE (pts) | Cost |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **Judges Ground Truth** (Table 5) | Human Judges | `26` | `23` | `Red` | `0.0` | - |
| **ViCoS 2022 Pose + NN** (Published) | 3-cam, trained on same gym/athletes | `26` | `25` | `Red` | `1.0` | `$0` (Local GPU) |
| **RollMetrics `EXP-06` (`40s/5s` sliding windows + dedup)** | **1-cam, zero-shot, full IBJJF v6.1** | **`30`** | **`23`** | **`Red`** | **`2.0`** | **`$0.32`** |
| **RollMetrics `gemini-4-neon-agentic`** (whole video) | 1-cam, zero-shot, full IBJJF v6.1 | `26` | `10` | `Red` | `6.5` | `$0.21` |
| **RollMetrics `gemini-4-hydrogen-agentic`** | 1-cam, zero-shot, full IBJJF v6.1 | `18` | `8` | `Red` | `11.5` | `$0.02` |

Replacing a single 325-second pass (`MAE 6.5`) with 10 overlapping `40s` windows (`5s` overlap) and `deduplicate_overlapping_raw_events(merge_window_sec=4.0)` recovers rapid back-and-forth transitions on Blue (`23` exact vs. Judges `23`) and cuts single-camera zero-shot MAE to **`2.0` points** (`137.1s`, `$0.324`). Meanwhile, on real broadcast tournament footage (`rollmetrics-scoreboard-v1`, 81 held-out IBJJF matches across 122 events), RollMetrics reaches `80.25%` winner accuracy where a fixed 3-camera lab rig cannot be deployed.

---

## 5. Reproduce Every Result Yourself

All ViCoS assets stay strictly outside Git (`/tmp/vicos_eval/`) under `CC BY-NC-SA 4.0`.

```bash
# 1. Reproduce ViCoS MLP + RollMetrics VLMs on the exact same 180 stratified Table 4 frames
PYTHONPATH=backend .venv/bin/python scripts/run_vicos_table4_repro.py \
  --work-dir /tmp/vicos_eval \
  --per-class 10 \
  --seed 42 \
  --run-mlp \
  --models gemma-4-26b-a4b-it gemini-4-hydrogen gemini-4-neon \
  --output-json /tmp/vicos_eval/table4_repro_results.json

# 2. Run blind single-camera Table 5 match scoring on 92RnyAlqJtQ (auto-masks both HUDs)
yt-dlp -f "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best" \
  -o "/tmp/vicos_eval/92RnyAlqJtQ.mp4" "https://youtu.be/92RnyAlqJtQ"

PYTHONPATH=backend .venv/bin/python scripts/run_vicos_benchmark.py \
  --mode table5 \
  --video /tmp/vicos_eval/92RnyAlqJtQ.mp4 \
  --models gemini-4-hydrogen-agentic gemini-4-neon-agentic \
  --output-json /tmp/vicos_eval/table5_repro_results.json
```
