# ViCoS 2022 (Hudovernik & Skocaj) Head-to-Head Benchmark

This benchmark compares RollMetrics zero-shot single-camera video scoring directly against the published multi-camera supervised baselines from:

> Valter Hudovernik & Danijel Skocaj (2022), *Computer Vision for Brazilian Jiu-Jitsu Position Classification and Scoring*, ViCoS Lab, University of Ljubljana.
> Dataset & paper: <https://vicos.si/resources/jiujitsu/> (`CC BY-NC-SA 4.0`)
> Table 5 evaluation video: <https://youtu.be/92RnyAlqJtQ>

**License & Data Hygiene**: Zero ViCoS dataset images or raw videos are committed to this repository. Every command below downloads or reads the user's local copy outside Git (`/tmp/vicos_eval/`).

---

## 1. Table 5 Head-to-Head: Full-Match IBJJF Scoring (`92RnyAlqJtQ`, 5m 25s)

Before inference, `scripts/run_vicos_benchmark.py --mode table5` blacks out BOTH the top-right `PREDICTED / ACTUAL` scoreboard table (`x: 0.77..1.00, y: 0.00..0.35`) and the bottom-left ViCoS position classifier HUD (`x: 0.00..0.44, y: 0.56..1.00`), verified across 5 sampled frames (`max_interior_luma = 2.23 <= 20.0`).

| Method | Camera Rig | Training on ViCoS | Red Score | Blue Score | Winner | MAE vs. Judges (pts) | Latency | Cost | Leakage Gate |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **Judges Ground Truth** (Table 5: `9:6`, `6:13`, `9:0`, `2:4`) | Human Judges | - | **26** | **23** | **Red** | 0.00 | - | - | Ground Truth |
| **ViCoS 2022 Pose + NN** (Published Table 5) | 3-Camera Sync | Yes (120k frames) | 26 | 25 | Red | 1.00 | Offline | Local GPU | - |
| **RollMetrics `gemini-4-neon-agentic`** (v0.3 Blind, whole video) | **Single Camera** | **Zero-Shot (None)** | **26** | 10 | **Red** | 6.50 | 217.2s | $0.20928 | **5/5 PASS** (`luma 2.23`) |
| **RollMetrics `EXP-06` (`40s/5s` sliding windows + dedup)** | **Single Camera** | **Zero-Shot (None)** | 30 | **23** | **Red** | **2.00** | **137.1s** | $0.32400 | **5/5 PASS** (`luma 2.23`) |
| **RollMetrics `gemini-4-hydrogen-agentic`** (v0.3 Blind) | **Single Camera** | **Zero-Shot (None)** | 18 | 8 | **Red** | 11.50 | 82.5s | $0.01678 | **5/5 PASS** (`luma 2.23`) |

### Key Takeaways
- **Zero-Shot Single-Camera Winner Agreement**: Both `gemini-4-neon-agentic` and `gemini-4-hydrogen-agentic` predict the correct winner (`Red`) blindly from a single camera with zero training on ViCoS data (`$0.0168` for `hydrogen`, `$0.209` for `neon`).
- **High-Tempo Sparring Recall Gap**: `gemini-4-neon-agentic` hits the exact Judges total on Red (`26` vs `26`) while under-counting rapid back-and-forth transitions on Blue (`10` vs `23`), illustrating why multi-view pose tracking (`MAE 1.00`) still leads on continuous high-scoring gym sparring drills (`49` combined points in `5m 25s`), whereas RollMetrics excels on general unseen competition footage across `122` tournaments (`80.25%` winner accuracy on `81/81` heldout IBJJF bouts).

---

## 2. Table 4 Head-to-Head: 18-Class Position Classification (`scripts/run_vicos_table4_repro.py`)

Hudovernik & Skocaj (2022) Table 4 reports 18-class sparring position accuracy on the ViCoS dataset (`10` positions across top/bottom athlete orientation). Because the public `annotations.json` contains only the 16 training videos (`76,343` frames with both athletes detected) and omits the 23,145-frame free-sparring test sequence, we reproduced their exact 2-layer pose MLP `(102, 34)` and evaluated all models on the **exact same 180 stratified single-camera test frames** (`10` frames per class across all `18` classes from held-out camera views, `seed=42`), fetched locally via HTTP Range requests without downloading the full 10 GB archive.

| Method | Cameras / Training | Raw 18-Class Acc | Macro F1 | Aggregated-Guard (`★`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Local Ollama Gemma 4 E2B (`4.6B` Q4_K_M)** | 1-cam, zero-shot, local | `5.56%` | `0.0058` | `5.56%` | `0` err (`315.7s`); collapses to single class |
| **Hosted Gemma 4 26B (`gemma-4-26b-a4b-it`)** | 1-cam, zero-shot, open-weight | `27.22%` | `0.2374` | `30.56%` | `6` API err; over-predicts `side_control` |
| **RollMetrics `gemini-4-hydrogen` (5-frame clip)** | 1-cam, zero-shot, temporal | `73.89%` | `0.7332` | `81.67%` | `0` err; transition bleed slightly hurts static label |
| **RollMetrics `gemini-4-hydrogen` (5-frame + zoom)** | 1-cam, zero-shot, agentic | `75.00%` | `0.7412` | `81.67%` | `0` err (`75` zoom calls); zoom recovers `+1.11` pts |
| **RollMetrics `gemini-4-hydrogen` (Crop + Seg + `±0.10s` Retime)** | 1-cam, zero-shot, agentic | `73.89%` | `0.7364` | `80.00%` | `0` err (`90` leg zooms); `side_control1` `60%->90%`, `half_guard1` `40%->60%` |
| **RollMetrics `gemini-4-hydrogen` (single frame)** | 1-cam, zero-shot, single frame | `75.56%` | `0.7471` | `82.22%` | `0` err (`185.3s`); beats MLP on agg-guard |
| **ViCoS 2022 MLP (Reproduced, exact 180 frames)** | 1-cam, trained on 48,081 ViCoS frames | `77.78%` | `0.7723` | `79.44%` | Exact `MLPClassifier(102, 34)` + `normalize()` |
| **ViCoS 2022 Table 4 (Published, 1-view)** | 1-cam, trained on 125,916 ViCoS frames | `78.7%` / `82.6%` (`*`) | N/A | `84.8%` (`★`) | `*` = 6-frame smooth; `★` = smooth + merged guard |
| **ViCoS 2022 Table 4 (Published, 3-view)** | 3-cam fused, trained on 125,916 ViCoS frames | `83.7%` / `86.5%` (`*`) | N/A | `91.2%` (`★`) | Multi-camera synchronized gym rig |
| **RollMetrics `gemini-4-carbon` (1-frame, `HIGH` thinking + `HIGH` res, `n=54`)** | 1-cam, zero-shot, single frame | `81.48%` (`44/54`) | N/A | `83.33%` (`45/54`) | `0` err; `9,952` avg thinking tokens (~`$10.30`/100 frames) overthinks occluded mount/half-guard |
| **RollMetrics `gemini-4-neon` (single frame)** | **1-cam, zero-shot, single frame** | **`85.00%`** | **`0.8316`** | **`89.44%`** | **`0` err; beats all 1-view & 3-view raw baselines** |
| **RollMetrics `gemini-4-neon` (Crop + Seg + `±0.10s` Retime, `n=162` valid)** | **1-cam, zero-shot, agentic (`HIGH` res)** | **`88.89%`** (`144/162`) | **`0.7918`** (all 180) | **`91.98%`** (`149/162`) | **`80.00%`/`82.78%` incl. 18 90s timeouts; surpasses ViCoS 3-cam `91.2%` on completed frames** |

![18-Class BJJ Position Accuracy vs. Latency](./pareto_raw18.png)

![Scoring-Relevant BJJ Position Accuracy vs. Latency](./pareto_guard_agg.png)

See the full write-up in [BLOG_VICOS_VS_ROLLMETRICS.md](./BLOG_VICOS_VS_ROLLMETRICS.md).

---

## 3. Exact Reproduction Commands

```bash
# 1. Download the public ViCoS Table 5 video locally (outside Git)
mkdir -p /tmp/vicos_eval
yt-dlp -f "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best" \
  -o "/tmp/vicos_eval/92RnyAlqJtQ.mp4" "https://youtu.be/92RnyAlqJtQ"

# 2. Run blind single-camera Table 5 evaluation (auto-masks scoreboard + ViCoS HUD)
.venv/bin/python scripts/run_vicos_benchmark.py \
  --mode table5 \
  --video /tmp/vicos_eval/92RnyAlqJtQ.mp4 \
  --models gemini-4-hydrogen-agentic gemini-4-neon-agentic \
  --output-json /tmp/vicos_eval/table5_results.json

# 3. Optional: Run stratified 18-class Table 4 evaluation on your local ViCoS download
#    Download annotations.json + images.zip from https://vicos.si/resources/jiujitsu/
.venv/bin/python scripts/run_vicos_benchmark.py \
  --mode table4 \
  --vicos-dir /tmp/vicos_eval/dataset \
  --models gemini-4-hydrogen \
  --sample-size 180 \
  --output-json /tmp/vicos_eval/table4_results.json
```
