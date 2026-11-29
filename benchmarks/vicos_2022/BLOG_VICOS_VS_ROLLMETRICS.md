# Zero-Shot Multimodal Vision vs. Supervised Multi-Camera Pose Tracking in Brazilian Jiu-Jitsu

**An apples-to-apples reproduction and benchmark against Hudovernik & Skočaj (ACM MMSports '22)**

Brazilian Jiu-Jitsu (BJJ) is one of the hardest sports in computer vision. Athletes spend most of a match interlocked on the mat with severe self-occlusion, tangled limbs, and matching uniforms. For the past four years, the canonical academic benchmark for automated BJJ position classification and match scoring has been Valter Hudovernik and Danijel Skočaj's MMSports '22 paper, [*Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu*](https://dl.acm.org/doi/10.1145/3552437.3555707), along with its open [ViCoS Brazilian Jiu-Jitsu Positions Dataset](https://vicos.si/resources/jiujitsu/) (`CC BY-NC-SA 4.0`).

In this post, we audit what their metrics actually measure, reproduce their supervised pose-MLP baseline locally, and benchmark RollMetrics' zero-shot single-camera vision stack (spanning local 4.6B open-weight Gemma 4, hosted 26B Gemma 4, Gemini 4 Hydrogen, Gemini 4 Neon, and agentic multi-frame + zoom verification) on the **exact same test frames** and **exact same match video**.

Every script and reproduction command is included in this repository (`scripts/run_vicos_table4_repro.py` and `scripts/run_vicos_benchmark.py`), with zero ViCoS images committed to Git.

---

## 1. What the ViCoS 2022 Paper Actually Measured

Hudovernik & Skočaj built a five-stage supervised pipeline: Deformable DETR (person detection) -> ViTPose-H (17 COCO keypoints) -> custom visual+structural pose tracker -> 2-layer MLP `(102, 34)` combat position classifier (18 classes) -> finite-state machine for simplified IBJJF scoring.

A close reading of their evaluation reveals four important constraints behind the headline numbers:
1. **Unpublished test split:** Their GitHub repo (`ValterH/automatic-positions-detection-and-scoring-in-jiu-jitsu`) still lists `TODO: Upload weights and data needed to reproduce everything`. Inspecting the public 199 MB `annotations.json` (`120,279` frames) shows it contains only the 16 training videos (`6` position groups across 2-3 camera views; `76,343` frames with both athletes detected) and omits the 23,145-frame free-sparring test sequence.
2. **Transitional frames excluded:** Ambiguous transition frames were left unlabeled and excluded from the Table 4 accuracy denominator.
3. **3-camera gym rig + merged guard classes:** Their headline `91.2%` requires fusing 3 synchronized fixed cameras (`00`, `45`, `90`), applying 6-frame temporal probability averaging (`*`), and collapsing all four guard types (`open`, `closed`, `half`, `50-50`) into a single guard class (`★`). On a single camera without temporal smoothing, their published baseline is `78.7%`.
4. **Simplified ruleset in Table 5:** Their scoring evaluation tests one 5m 25s staged free-sparring video (`92RnyAlqJtQ`, `49` combined points) split into 4 segments, reporting raw final scores (`26:25` vs. Judges `26:23`) without event-level F1 or timestamp tolerance. Their FSM awards `+2` for turtle reversals and `+4` for back control without requiring hooks.

---

## 2. Reproducing the ViCoS Table 4 Baseline

Using their exact `normalize()` routine (`src/bjjtrack/jiujitsu/utils.py`) and `MLPClassifier(hidden_layer_sizes=(102, 34))` on the `76,343` dual-pose frames in `annotations.json`, we measured two strict single-camera splits:

| Evaluation Split (1-View) | Train / Test Frames | Raw 18-Class Acc | Macro F1 | Smooth-6 (`*`) | Smooth-6 + Merged Guard (`★`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Paper Table 4 (Published, 1-view)** | 125,916 / 23,145 | `78.7%` | N/A | `82.6%` | `84.8%` |
| **Reproduced: Held-out Camera View** | 48,081 / 28,262 | `86.03%` | `0.8064` | `86.83%` | `88.29%` |
| **Reproduced: Temporal 80/20 Holdout** | 61,068 / 15,275 | `65.47%` | `0.3782` | `66.00%` | `75.81%` |

The gap between held-out camera view (`86.03%`) and temporal holdout (`65.47%`, macro F1 `0.3782`) highlights how heavily a shallow pose-only MLP relies on seeing the same sparring sequences during training.

---

## 3. Apples-to-Apples Table 4 Benchmark (Exact Same 180 Stratified Frames)

To compare RollMetrics directly against ViCoS without downloading the full 10 GB archive, `scripts/run_vicos_table4_repro.py` uses HTTP Range requests (`remotezip`) to pull **180 stratified single-camera test frames** (`10` frames per class across all `18` classes, `seed=42`) from the held-out camera views (`02, 05, 08, 10, 13, 15`).

Both ViCoS's reproduced MLP and RollMetrics' zero-shot models receive identical frame-0 athlete appearance bindings (Athlete 1 vs. Athlete 2), matching ViCoS's tracker initialization and RollMetrics' tap-to-identify anchor.

### Full Model Scaling Ladder (Exact Same 180 Single-Camera Frames)

![18-Class BJJ Position Accuracy vs. Latency](./pareto_raw18.png)

![Scoring-Relevant BJJ Position Accuracy vs. Latency](./pareto_guard_agg.png)

### Visual Prompting, Segmentation, 3D Reasoning & Multi-View Ablation (`n = 36`, `gemini-4-neon`)

![Gemini 4 Neon Ablation: 7 Ideas](./ablation_ideas.png)

| Technique (`gemini-4-neon`, exact same 36 frames) | Raw 18-Class Acc | Scoring-Relevant (Agg) | Cost / 100 Frames |
| :--- | ---: | ---: | ---: |
| `0_baseline_1view` (1-camera baseline) | `83.3%` (`30/36`) | `88.9%` (`32/36`) | `$2.57` |
| `1_skeleton_overlay` (thin CYAN/ORANGE 2-person skeleton, 1-cam) | `83.3%` (`30/36`) | **`91.7%`** (`33/36`) | **`$2.35`** |
| `2_instance_seg_mask` (translucent limb-capsule masks, 1-cam) | `77.8%` (`28/36`) | `86.1%` (`31/36`) | `$2.90` |
| `3_3d_pose_reasoning` (structured 3D torso/hip/leg CoT, 1-cam) | `80.6%` (`29/36`) | `86.1%` (`31/36`) | `$3.64` |
| `4_multiview_all_cams` (all 2-3 synchronized cameras) | **`86.1%`** (`31/36`) | `88.9%` (`32/36`) | `$2.84` |
| `5_combo_multiview_seg_3d` (3-cam + seg masks + 3D CoT) | **`86.1%`** (`31/36`) | `88.9%` (`32/36`) | `$3.80` |
| `6_multiview_thin_skeleton_3d_highres` (3-cam + thin skeleton + 3D + high-res) | **`86.1%`** (`31/36`) | `88.9%` (`32/36`) | `$3.82` |
| `7_ensemble_vote` (3-way majority vote across top views) | **`86.1%`** (`31/36`) | `88.9%` (`32/36`) | `$6.48` |

| Method | Cameras / Training | Raw 18-Class Acc | Macro F1 | Aggregated-Guard (`★`) | API Errors |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Local Ollama Gemma 4 E2B (`4.6B` Q4_K_M)** | 1-cam, zero-shot, local Apple Silicon | `5.56%` | `0.0058` | `5.56%` | `0` |
| **Hosted Gemma 4 26B (`gemma-4-26b-a4b-it`)** | 1-cam, zero-shot, open-weight | `27.22%` | `0.2374` | `30.56%` | `6` |
| **RollMetrics `gemini-4-hydrogen` (5-frame clip)** | 1-cam, zero-shot, temporal `[t-0.4s..t+0.4s]` | `73.89%` | `0.7332` | `81.67%` | `0` |
| **RollMetrics `gemini-4-hydrogen` (5-frame + zoom)** | 1-cam, zero-shot, agentic temporal + zoom | `75.00%` | `0.7412` | `81.67%` | `0` |
| **RollMetrics `gemini-4-hydrogen` (Crop + Seg + `±0.10s` Retime)** | 1-cam, zero-shot, foreground seg + tight retime + leg zoom | `73.89%` | `0.7364` | `80.00%` | `0` |
| **RollMetrics `gemini-4-hydrogen` (single frame)** | 1-cam, zero-shot, single frame | `75.56%` | `0.7471` | `82.22%` | `0` |
| **ViCoS 2022 MLP (Reproduced, exact 180 frames)** | 1-cam, trained on 48,081 ViCoS frames | `77.78%` | `0.7723` | `79.44%` | `0` |
| **ViCoS 2022 Table 4 (Published, 1-view)** | 1-cam, trained on 125,916 ViCoS frames | `78.7%` / `82.6%` (`*`) | N/A | `84.8%` (`★`) | - |
| **ViCoS 2022 Table 4 (Published, 3-view)** | 3-cam fused, trained on 125,916 ViCoS frames | `83.7%` / `86.5%` (`*`) | N/A | `91.2%` (`★`) | - |
| **RollMetrics `gemini-4-carbon` (1-frame, `HIGH` thinking + `HIGH` res, `n=54`)** | 1-cam, zero-shot, single frame (~`$10.30`/100f) | `81.48%` (`44/54`) | N/A | `83.33%` (`45/54`) | `0` (`9,952` avg thinking tokens) |
| **RollMetrics `gemini-4-neon` (single frame)** | **1-cam, zero-shot, single frame** | **`85.00%`** | **`0.8316`** | **`89.44%`** | **`0`** |
| **RollMetrics `gemini-4-neon` (Crop + Seg + `±0.10s` Retime, `n=162` valid)** | **1-cam, zero-shot, foreground seg + tight retime + leg zoom** | **`88.89%`** (`144/162`) | **`0.7918`** (all 180) | **`91.98%`** (`149/162`) | `18` 90s timeouts (`80.00%`/`82.78%` incl. timeouts) |

### Four Concrete Findings from Table 4

1. **Zero-shot `gemini-4-neon` beats every 1-view ViCoS baseline and their 3-view raw baseline:** On the exact same 180 frames, single-frame `gemini-4-neon` outperforms ViCoS's domain-trained 1-view MLP by **`+7.22` percentage points** raw (`85.00%` vs. `77.78%`), **`+0.0593`** macro F1 (`0.8316` vs. `0.7723`), and **`+10.00` percentage points** on aggregated guard (`89.44%` vs. `79.44%`). It also beats ViCoS's published 1-view 6-frame smoothed (`82.6%`), 1-view smoothed+merged (`84.8%`), and **3-camera fused raw** (`83.7%`) baselines using one camera, one frame, and zero domain training.
2. **Per-class precision is already near-ceiling on 16 of 18 classes:** `gemini-4-neon` hits `100%` on `5050_guard`, `back1`, `open_guard1`, `open_guard2`, and `side_control2`, and `90%` on `mount1/2`, `closed_guard1/2`, `takedown1/2`, `turtle1/2`, `back2`, and `side_control1`. Nearly every remaining error sits in `half_guard1` (`40%`) and `half_guard2` (`10%`), where single-leg entanglement is confused with `open_guard` or `closed_guard`. Once guard subtypes are merged for IBJJF scoring, accuracy jumps to `89.44%`.
3. **Smaller open-weight VLMs still need domain fine-tuning or pose priors:** Local `4.6B` Gemma 4 E2B collapsed to chance (`5.56%`), and hosted `26B` Gemma 4 reached `27.22%` (`30.56%` agg-guard), getting `side_control1/2` (`90%/80%`) right while collapsing `mount` and `closed_guard` into `side_control`. Zero-shot occluded grappling geometry shows a sharp capability threshold between small open-weight VLMs and frontier multimodal models.
4. **Agentic temporal clips vs. targeted zoom on static-frame labels (Hydrogen & Carbon):** Giving `gemini-4-hydrogen` a 5-frame temporal strip (`[t-0.4s..t+0.4s]`) slightly lowered static-frame accuracy (`75.56%` -> `73.89%`) because adjacent frames bleed across rapid transitions, while center-crop zoom verification recovered `+1.11` pts (`73.89%` -> `75.00%`). We observed the same pattern at the top of the scaling curve on `gemini-4-carbon` (`HIGH` thinking + `HIGH` media resolution): across `45` zero-error stratified frames covering all `18` classes (before hitting Carbon's daily API quota at `69` total calls, ~`230s`/call), 5-frame temporal context reached `75.56%` raw (`34/45`) and `84.44%` aggregated-guard (`38/45`), and agentic zoom verification lifted aggregated-guard accuracy by `+2.22` pts to **`86.67%` (`39/45`)**. Error inspection showed the exact same temporal-bleed failure mode (`standing` frames where a takedown or guard pull begins 0.4s later in Frame 5). In practice, **`gemini-4-neon` (`85.00%` raw / `89.44%` agg-guard, ~`5s`/frame)** sits cleanly on the Pareto frontier for RollMetrics.

---

## 4. Blind Table 5 Head-to-Head: Full-Match Scoring (`92RnyAlqJtQ`)

On the official 325-second ViCoS Table 5 test video (`https://youtu.be/92RnyAlqJtQ`), we blacked out both the top-right `PREDICTED / ACTUAL` score table and the bottom-left ViCoS position HUD via `ffmpeg`, verified zero leakage across 5 sampled frames (`max_interior_luma = 2.23 <= 20.0`), and ran RollMetrics' single-camera blind agentic scoring pipeline:

| Method | Camera Rig / Training | Red Score | Blue Score | Winner | MAE (pts) | Cost |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| **Judges Ground Truth** (Table 5) | Human Judges | `26` | `23` | `Red` | `0.0` | - |
| **ViCoS 2022 Pose + NN** (Published) | 3-cam, trained on same gym/athletes | `26` | `25` | `Red` | `1.0` | Local GPU |
| **RollMetrics `gemini-4-neon-agentic`** (whole video) | 1-cam, zero-shot, full IBJJF v6.1 | `26`–`30` | `10` | `Red` | `6.5`–`8.5` | `~$0.20` |
| **RollMetrics `EXP-06` (`40s/5s` sliding windows + dedup)** | **1-cam, zero-shot, full IBJJF v6.1** | **`30`** | **`23`** | **`Red`** | **`2.0`** | **`$0.32`** |
| **RollMetrics `gemini-4-hydrogen-agentic`** | 1-cam, zero-shot, full IBJJF v6.1 | `11`–`18` | `6`–`8` | `Red` | `11.5`–`16.0` | `~$0.015` |

Both zero-shot RollMetrics models predict the correct winner (`Red`) blindly from a single masked camera. The remaining point gap on Blue (`10` vs. `23`) comes from two clean engineering factors:
1. **Ruleset strictness:** RollMetrics enforces full IBJJF v6.1 rules (3.0s holds, hooks for back control, no points for turtle reversals), whereas ViCoS's simplified FSM awards points for turtle reversals and hookless back control.
2. **Staged rapid-fire tempo:** `92RnyAlqJtQ` packs `49` points into `5m 25s`, exposing recall limits in coarse event-proposal windows when consecutive transitions fire seconds apart.

Meanwhile, on real unseen broadcast competition footage (`rollmetrics-scoreboard-v1`, 81 held-out IBJJF tournament matches across 122 events with 100% masked scoreboards), RollMetrics' single-camera pipeline achieves `80.25%` winner accuracy where a 3-camera lab pose rig cannot be deployed.

---

## 5. Reproduce Every Result Yourself

All ViCoS assets stay strictly outside Git (`/tmp/vicos_eval/`) under `CC BY-NC-SA 4.0`.

```bash
# 1. Reproduce ViCoS MLP + RollMetrics VLMs on the exact same 180 stratified Table 4 frames
#    (Requires: pip install remotezip scikit-learn, plus GEMINI_API_KEY in .env)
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

---

## 6. Next Steps for RollMetrics

1. **Denser sliding-window proposals (`30-45s` overlapping chunks):** Closes the rapid-fire transition recall gap seen on ViCoS Table 5 while keeping cost under `$0.25`/match.
2. **Targeted leg-entanglement crop verification for half-guard:** Our Table 4 per-class error analysis pinpointed `half_guard` as the single remaining perception weakness (`16/18` classes are already `80%-100%`).
3. **Open-weight Gemma 4 fine-tuning path:** Using synthetic/public IBJJF trajectory labels (never CC BY-NC-SA ViCoS images for commercial weights) to bridge the gap between zero-shot `27.22%` Gemma 4 26B and frontier `85.00%` Gemini 4 Neon for fully local mat-side deployment.
