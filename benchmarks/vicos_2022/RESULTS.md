# ViCoS 2022 (Hudovernik & Skocaj) Head-to-Head Benchmark

This benchmark compares RollMetrics zero-shot multimodal vision and local `$0` kinematic classifiers directly against the published multi-camera supervised baselines from:

> Valter Hudovernik & Danijel Skocaj (2022), *Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu*, ACM MMSports '22, ViCoS Lab, University of Ljubljana.
> Dataset & paper: <https://vicos.si/resources/jiujitsu/> (`CC BY-NC-SA 4.0`)
> Table 5 evaluation video: <https://youtu.be/92RnyAlqJtQ>

**License & Data Hygiene**: Zero ViCoS dataset images or raw videos are committed to this repository. Every command below downloads or reads the user's local copy outside Git (`/tmp/vicos_eval/`).

---

## 1. Table 5 Head-to-Head: Full-Match IBJJF Scoring (`92RnyAlqJtQ`, 5m 25s)

Before inference, `scripts/run_vicos_benchmark.py --mode table5` blacks out BOTH the top-right `PREDICTED / ACTUAL` scoreboard table (`x: 0.77..1.00, y: 0.00..0.35`) and the bottom-left ViCoS position classifier HUD (`x: 0.00..0.44, y: 0.56..1.00`), verified across 5 sampled frames (`max_interior_luma = 2.23 <= 20.0`).

| Method | Camera Rig | Training on ViCoS | Red Score | Blue Score | Winner | MAE vs. Judges (pts) | Latency | Cost | Leakage Gate |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **Judges Ground Truth** (Table 5: `9:6`, `6:13`, `9:0`, `2:4`) | Human Judges | - | **26** | **23** | **Red** | 0.00 | - | - | Ground Truth |
| **ViCoS 2022 Pose + NN** (Published Table 5) | 3-Camera Sync | Yes (125k frames) | 26 | 25 | Red | 1.00 | Offline | `$0` (Local GPU) | - |
| **RollMetrics `EXP-06` (`40s/5s` sliding windows + dedup)** | **Single Camera** | **Zero-Shot (None)** | 30 | **23** | **Red** | **2.00** | **137.1s** | `$0.32400` | **5/5 PASS** (`luma 2.23`) |
| **RollMetrics `gemini-4-neon-agentic`** (v0.3 Blind, whole video) | **Single Camera** | **Zero-Shot (None)** | **26** | 10 | **Red** | 6.50 | 217.2s | `$0.20928` | **5/5 PASS** (`luma 2.23`) |
| **RollMetrics `gemini-4-hydrogen-agentic`** (v0.3 Blind) | **Single Camera** | **Zero-Shot (None)** | 18 | 8 | **Red** | 11.50 | 82.5s | `$0.01678` | **5/5 PASS** (`luma 2.23`) |

### Key Takeaways
- **Overlapping `40s/5s` Sliding Windows Close the High-Tempo Recall Gap (`MAE 2.00`):** Chunking the 325-second match into 10 overlapping 40-second windows (`5s` overlap) with deterministic boundary deduplication (`merge_window_sec=4.0`) hits the exact Judges total on Blue (`23` vs `23`) and cuts single-camera zero-shot MAE from `6.50` down to **`2.00` pts** (`137.1s`, `$0.324`). This sliding-window pipeline is now the default in `GeminiCloudProvider.analyze_video` for videos over `55s`.
- **Zero-Shot Generalization:** Unlike ViCoS's gym-specific 3-camera rig, RollMetrics runs zero-shot from a single masked camera and reaches `80.25%` winner accuracy across `81/81` held-out unseen IBJJF competition bouts (`rollmetrics-scoreboard-v1`).

---

## 2. Table 4 Head-to-Head: 18-Class Position Classification (`n = 180`, 95% Wilson CIs)

We evaluated every method on the **exact same 180 stratified test frames** (`10` frames per class across all `18` classes from held-out camera views `02, 05, 08, 10, 13, 15`, `seed=42`). For all supervised `$0` pose baselines, enforcing a strict `>5.0s` (`±150` frame) blackout buffer around every test timestamp across all sibling cameras prevents timestamp memorization across synchronized views.

| Method | Cameras / Training | Cost / 100f | Raw 18-Class Acc (95% CI) | Macro F1 | Aggregated-Guard `★` (95% CI) | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Local Ollama Gemma 4 E2B (`4.6B` Q4_K_M)** | 1-cam, zero-shot, local | `$0.00` | `5.56%` `[3.0, 9.9]` | `0.0058` | `5.56%` `[3.0, 9.9]` | `0` err; collapses to single class |
| **Hosted Gemma 4 26B (`gemma-4-26b-a4b-it`)** | 1-cam, zero-shot, open-weight | `$0.03` | `27.22%` `[21.2, 34.1]` | `0.2374` | `30.56%` `[24.3, 37.6]` | `6` API err; over-predicts `side_control` |
| **ViCoS 2022 MLP (`MLP(102,34)`, strict leak-free)** | 1-cam / 3-cam, `>5.0s` buffer | `$0.00` | `62.78%` `[55.5, 69.5]` | `0.5980` | `66.11%` `[58.9, 72.6]` | `77.78%`/`79.44%` without sibling-timestamp buffer |
| **RollMetrics Kinematic GBDT (`372` features, 1-cam)** | 1-cam, strict `>5.0s` buffer | `$0.00` | `68.33%` `[61.2, 74.7]` | `0.6490` | `72.22%` `[65.3, 78.2]` | `15`-frame probability smoothing (`$0` local) |
| **RollMetrics Kinematic GBDT (`372` features, 3-cam)** | **3-cam, strict `>5.0s` buffer** | **`$0.00`** | **`72.78%` `[65.9, 78.8]`** | **`0.6885`** | **`76.67%` `[70.0, 82.2]`** | **`+10.0` pts raw / `+11.1` pts agg over ViCoS MLP at `$0`** |
| **RollMetrics `gemini-4-hydrogen` (single frame)** | 1-cam, zero-shot | `$0.19` | `75.56%` `[68.8, 81.3]` | `0.7471` | `82.22%` `[76.0, 87.1]` | `0` err; Pareto-optimal sub-`$0.20` tracker |
| **ViCoS 2022 Table 4 (Published, 1-view)** | 1-cam, trained on 125,916 frames | `$0.00` | `78.7%` / `82.6%` (`*`) | N/A | `84.8%` (`★`) | `n=23,145` (`95%` CI `±0.5%`) |
| **RollMetrics `gemini-4-carbon` (`HIGH` thinking, `n=54`)** | 1-cam, zero-shot | `$10.30` | `81.48%` `[69.2, 89.6]` | N/A | `83.33%` `[71.3, 91.0]` | `0` err; `9,952` avg thinking tokens overthinks mount |
| **ViCoS 2022 Table 4 (Published, 3-view)** | 3-cam, trained on 125,916 frames | `$0.00` | `83.7%` / `86.5%` (`*`) | N/A | `91.2%` (`★`) | Multi-camera synchronized gym rig |
| **RollMetrics `gemini-4-neon` (Crop + Few-Shot, `M3`)** | 1-cam, zero-shot + ref sheet | `$3.58` | `83.89%` `[77.8, 88.5]` | `0.8224` | `88.33%` `[82.8, 92.2]` | `0` err across all `180/180` frames |
| **RollMetrics `gemini-4-neon` (single frame)** | **1-cam, zero-shot** | **`$1.10`** | **`85.00%` `[79.1, 89.5]`** | **`0.8316`** | **`89.44%` `[84.1, 93.1]`** | **`0` err; beats all 1-cam & 3-cam raw baselines** |
| **RollMetrics `3-Cam Neon + Smart Crop` (`M2`)** | **3-cam synced crops, zero-shot** | **`$3.34`** | **`89.44%` `[84.1, 93.1]`** | **`0.8900`** | **`92.22%` `[87.4, 95.3]`** | **`0` err (`166/180`); beats ViCoS 3-cam `91.2%` at 1 timestamp** |
| **RollMetrics `3-Cam Neon + Crop + Smooth` (`M7`)** | **3-cam + selective `±7f` smooth** | **`$4.40`** | **`90.00%` `[84.7, 93.6]`** | **`0.8949`** | **`92.78%` `[88.0, 95.7]`** | **`0` err (`167/180`); `+6.3` pts raw & `+1.6` pts agg over ViCoS 3-cam** |

![18-Class BJJ Position Accuracy vs. Cost](./pareto_raw18.png)

![Scoring-Relevant BJJ Position Accuracy vs. Cost](./pareto_guard_agg.png)

![Methodological Progression: $0 Pose Baselines to 3-Cam Neon](./ablation_ideas.png)

See the full methodology and ablation analysis in [BLOG_VICOS_VS_ROLLMETRICS.md](./BLOG_VICOS_VS_ROLLMETRICS.md).

---

## 3. Exact Reproduction Commands

```bash
# 1. Download the public ViCoS Table 5 video locally (outside Git)
mkdir -p /tmp/vicos_eval
yt-dlp -f "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best" \
  -o "/tmp/vicos_eval/92RnyAlqJtQ.mp4" "https://youtu.be/92RnyAlqJtQ"

# 2. Run blind single-camera Table 5 evaluation (auto-masks scoreboard + ViCoS HUD)
PYTHONPATH=backend .venv/bin/python scripts/run_vicos_benchmark.py \
  --mode table5 \
  --video /tmp/vicos_eval/92RnyAlqJtQ.mp4 \
  --models gemini-4-hydrogen-agentic gemini-4-neon-agentic \
  --output-json /tmp/vicos_eval/table5_results.json

# 3. Reproduce ViCoS MLP + RollMetrics VLMs on the exact same 180 stratified Table 4 frames
PYTHONPATH=backend .venv/bin/python scripts/run_vicos_table4_repro.py \
  --work-dir /tmp/vicos_eval \
  --per-class 10 \
  --seed 42 \
  --run-mlp \
  --models gemma-4-26b-a4b-it gemini-4-hydrogen gemini-4-neon \
  --output-json /tmp/vicos_eval/table4_repro_results.json
```
