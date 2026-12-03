# RollMetrics Engineering and Experiment Research Plan

**Status:** Active Technical Roadmap (M1 Baseline)
**Scope:** Vision, Segmentation/Masking, Thinking Calibration, Temporal Match Scoring, Small-Model Distillation, and RollMetrics Eval v2
**Primary Repository Anchor:** `HEAD` (`de615bb` baseline -> current `main`), [docs/ISSUES_ARCHIVE.md](docs/ISSUES_ARCHIVE.md) (archived engineering discussions `#1`, `#2` Comments 1-9, and `#4`), and `.github/workflows/{ci,deploy,nightly}.yml`.

---

## 1. Executive Summary and Empirical Baseline

RollMetrics combines multimodal vision models (`Gemini 4 Hydrogen`, `Gemini 4 Neon`, `Gemini 4 Carbon`, hosted `Gemma 4 26B`, and local Ollama `Gemma 4 E2B`) with a deterministic IBJJF v6.1 referee state machine (`backend/rollmetrics/rules/state_machine.py`) and zero-leakage evaluation harnesses (`backend/rollmetrics/evals/scoreboard_bench/`). Across the ViCoS 2022 reproduction, 7-idea ablation study, blind Table 5 full-match evaluation, and `rollmetrics-scoreboard-v1` held-out tournament suite, empirical experiments establish four clear findings:

1. **Zero-shot frontier vision already beats multi-camera supervised ViCoS baselines on static positions:** On the exact same `180` stratified ViCoS Table 4 frames (`10` per class across `18` classes, `seed=42`), single-camera `gemini-4-neon` reaches `85.00%` (`153/180`) raw 18-class accuracy and `89.44%` (`161/180`) aggregated-guard accuracy at `$1.10` per 100 frames (`4.93s`/frame), surpassing both the reproduced ViCoS 1-view MLP (`77.78%` raw / `79.44%` agg) and published ViCoS 1-view (`78.7%` raw / `84.8%` smooth+agg) and 3-view raw (`83.7%`) baselines. Adding foreground dimming, tight ROI cropping (`>=480px`), and `+/-0.10s` retiming lifts `gemini-4-neon` on completed frames (`n=162`, excluding `18` `90s` HTTP timeouts) to `88.89%` (`144/162`) raw and `91.98%` (`149/162`) aggregated-guard (`~$2.40`/100f combined Stage 1 + 71 Stage-2 leg-zoom loop), exceeding ViCoS's 3-view smoothed+aggregated ceiling (`91.2%`).
2. **Oracle thin skeletons help while thick masks and long clip windows hurt:** In the `n=36` ablation study (`gemini-4-neon`), an **oracle-pose** thin 2-person COCO skeleton overlay (`3-4px` lines rendered from ViCoS ground-truth `pose1`/`pose2` with pre-assigned Athlete 1/2 colors, sent as `2` images alongside the raw frame) lifts aggregated-guard accuracy to `91.7%` (`33/36`) at `$2.35`/100f (lower cost than `0_baseline_1view` `$2.57`/100f due to output/thinking-token variance), whereas thick translucent limb-capsule segmentation masks (`13-18px`) obscure ankle/shin boundaries and drop raw accuracy by `-5.5` percentage points (`83.3% -> 77.8%`, `28/36`). Likewise, `+/-0.40s` 5-frame clips introduce transition bleed on static labels (`Hydrogen`: `75.56% -> 73.89%`; `Neon`: `65.56%` overall raw across `142/180` valid frames and `38` `"standing"` fallbacks), whereas tight `+/-0.10s` retiming avoids bleed.
3. **Uncalibrated `HIGH` thinking causes severe cost and accuracy regressions:** On `n=54` single-frame Table 4 samples, `gemini-4-carbon` with `thinking_level="HIGH"` and `MEDIA_RESOLUTION_HIGH` averaged `9,952.0` output+thinking tokens per frame (`~$10.30`/100f using Neon `$1.50/$10.00` per 1M rates as a lower-bound proxy, since `pricing.py` lacks Carbon's official tariff) and burned `15,878` to `30,932` tokens overthinking occluded `mount` frames (`0804800`, `0805708`, `0807384`) into `half_guard`, scoring `81.48%` (`44/54`) raw, below `gemini-4-neon` at nearly `10x` the proxy cost.
4. **Full-match temporal scoring and local small models have sharp structural gaps:** On blind ViCoS Table 5 (`92RnyAlqJtQ`, `325s`, Judges `26:23`), `gemini-4-neon-agentic` predicts the correct winner (`Red`) with `26:10` (`MAE 6.50`, `$0.20928`) in the latest `RESULTS.md` run (`30:10`, `MAE 8.50`, `$0.19636` in the earlier run), under-counting rapid Blue bursts (`10` vs `23`) due to single-pass whole-video ingestion (`enable_mat_crop=False`) and IBJJF v6.1 vs ViCoS FSM divergence. Meanwhile, zero-shot small open-weights models collapse on fine-grained leg entanglement (`Ollama Gemma 4 E2B` / `gemma3:4b`: `5.56%` Table 4, `2.5%` storyboard held-out winner; hosted `Gemma 4 26B`: `27.22%` Table 4, `55.0%` heldout winner / `10.12` MAE pts).

### 1.1 Artifact Provenance Map

Because RollMetrics evolved rapidly across recent commits and local benchmark runs, every number in this document is anchored to its exact repository state or external artifact path:

| Provenance Layer | Location / Commit | Verified Contents |
| :--- | :--- | :--- |
| **`HEAD` (Repository Tip)** | `de615bb` | `benchmarks/vicos_2022/RESULTS.md` (68 lines, Table 5 + Table 4 published baselines), `scripts/run_vicos_benchmark.py` (355 lines), `benchmarks/scoreboard_v1/{LEADERBOARD,DATASET_CATALOG,METRICS_AND_HARNESSES}.md`, `knowledge_base/evals/scoreboard_v2/manifest.json` (`239` matches: `73` cal / `166` heldout, `81` OCR GT [`54` cal / `27` heldout], `239` `gemini-4-hydrogen` 4-layer auto-annotations, `17` `v2_cal <-> v1_heldout` overlapping `video_id`s), and all `backend/rollmetrics/` modules. |
| **Stashed ViCoS Deliverables** | `stash@{0}` (`71f7be3`) & untracked parent `stash@{0}^3` (`d11c20a`) | Updated 80-line `benchmarks/vicos_2022/RESULTS.md` (Table 4 ladder + Carbon + Crop/Seg/Retime), `benchmarks/vicos_2022/BLOG_VICOS_VS_ROLLMETRICS.md` (141 lines), `scripts/run_vicos_table4_repro.py` (432 lines), and Tufte/Pareto figures (`pareto_raw18.png`, `pareto_guard_agg.png`, `ablation_ideas.png`, `pareto_frontier.png`). |
| **External Scratch Logs** | `/tmp/vicos_eval/` (outside Git, `CC BY-NC-SA 4.0` hygiene) | Raw evaluation scripts (`eval_smart_crop_retime_180.py`, `run_ablation36_lab.py`, `run_idea6_winner.py`, `eval_carbon_single_frame.py`, `eval_carbon_agentic_table4_180.py`, `eval_ollama_gemma4_180.py`, `reproduce_table4.py`, `analyze_ablation_and_plot.py`, `make_tufte_cost_pareto_ci.py`, `make_pareto_plot.py`) and JSON/JSONL logs (`table4_*.json`, `table4_carbon_1frame_ckpt.jsonl`, `ablation36_runs/*.json`, `table5_results.json`, `rollmetrics_table5_results.json`). |
| **Archived Design Issues** | [docs/ISSUES_ARCHIVE.md](docs/ISSUES_ARCHIVE.md) (`#1`, `#2` Comments 1-9, `#4`) | `#1`: Switchable ADCC No-Gi ruleset architecture alongside IBJJF v6.1. `#2`: Literature survey, ViCoS Table 4 reproduction, Table 5 runs, scaling ladder, Carbon diagnostics, Smart Crop/Retime, and 7-idea ablation summary. `#4`: RollMetrics Eval v2 3-tier pyramid (`clips-v1`, `scoreboard-v2`, multi-referee `Fleiss' kappa` + 5 hard slices) and 5 implementation phases. |

### 1.2 Baseline Tables

#### Table A: ViCoS 2022 Table 4 Reproduction (`scripts/run_vicos_table4_repro.py` / `/tmp/vicos_eval/table4_reproduction.json`)

The public ViCoS `annotations.json` contains `120,279` total frames across 16 training videos (`76,343` frames with both `pose1` and `pose2` present) and omits the `23,145`-frame free-sparring test sequence (`BLOG_VICOS_VS_ROLLMETRICS.md:18`, GH `#2` Comment 1). Reproducing their exact 1-view `MLPClassifier(hidden_layer_sizes=(102, 34))` with `normalize_pose_pair` shows sharp degradation on temporally unseen exchanges:

| Split (1-View Pose MLP `(102, 34)`) | Train / Test Frames | Raw 18-Class Acc | Macro F1 | Smooth-6 Acc | Raw Agg-Guard Acc | Smooth-6 + Agg-Guard | Elapsed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Table 4 Published (1-view) | 125,916 / 23,145 | 78.7% | N/A | 82.6% | N/A | 84.8% | - |
| Paper Table 4 Published (3-view) | 125,916 / 23,145 | 83.7% | N/A | 86.5% | N/A | 91.2% | - |
| Reproduced: Held-out Camera View (`02,05,08,10,13,15`) | 48,081 / 28,262 | 86.03% | 0.8064 | 86.83% | 87.55% | 88.29% | 6.0s |
| Reproduced: Temporal 80/20 Holdout | 61,068 / 15,275 | 65.47% | 0.3782 | 66.00% | 75.38% | 75.81% | 8.6s |
| Reproduced: Exact 180 Stratified (`seed=42`) | 48,081 / 180 | 77.78% | 0.7723 | N/A | 79.44% | N/A | - |

#### Table B: Table 4 Model Scaling Ladder (`n=180` Stratified Frames, `seed=42`, `10`/class across `18` classes)

Sources: `stash@{0}:benchmarks/vicos_2022/RESULTS.md`, `/tmp/vicos_eval/table4_*.json`, `make_tufte_cost_pareto_ci.py`, `make_pareto_plot.py`.

| Method & Configuration | Valid / Total (`n`) | Raw 18-Class Acc (95% Wilson CI) | Macro F1 | Agg-Guard Acc (95% CI) | Errors | Total Time (Per Frame) | Cost / 100f |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ollama Gemma 4 E2B (`gemma3:4b` tag, Q4_K_M local)* | 180 / 180 | 5.56% (`10/180`, `[3.0, 9.9]`) | 0.0058 | 5.56% (`[3.0, 9.9]`) | 0 | 315.7s (`1.75s`) | `$0.00` (`$0.005` plot floor) |
| Hosted Gemma 4 26B (`gemma-4-26b-a4b-it`) | 180 / 180 | 27.22% (`49/180`, `[21.2, 34.1]`) | 0.2374 | 30.56% (`55/180`, `[24.3, 37.6]`) | 6 | 2023.6s (`11.2s`) | `$0.0256` |
| `gemini-4-hydrogen` (5-frame `[t-0.4s..t+0.4s]`) | 180 / 180 | 73.89% | 0.7332 | 81.67% | 0 | 427.4s (with zoom) | - |
| `gemini-4-hydrogen` (5-frame + `75` zooms) | 180 / 180 | 75.00% | 0.7412 | 81.67% | 0 | 427.4s | - |
| `gemini-4-hydrogen` (Crop + Seg + `+/-0.10s`, stage1) | 180 / 180 | 73.33% | 0.7333 | 79.44% | 0 | 534.3s (w/ Stage 2)** | - |
| `gemini-4-hydrogen` (Crop + Seg + `+/-0.10s` + `90` leg zooms) | 180 / 180 | 73.89% | 0.7364 | 80.00% | 0 | 534.3s (`2.97s`)** | - |
| `gemini-4-hydrogen` (1-frame) | 180 / 180 | 75.56% (`136/180`, `[68.8, 81.3]`) | 0.7471 | 82.22% (`148/180`, `[76.0, 87.1]`) | 0 | 185.3s (`1.03s`) | `$0.193` |
| ViCoS 2022 MLP `(102, 34)` (reproduced) | 180 / 180 | 77.78% (`140/180`) | 0.7723 | 79.44% (`143/180`) | 0 | Local CPU | Local |
| `gemini-4-carbon` (5-frame, `HIGH` think + `HIGH` res)*** | 45 / 180 | 75.56% (`34/45` valid) / 18.89% (`34/180` real) / 23.33% (`42/180` w/ fallbacks) | 0.2946 (all 180) | 84.44% (`38/45` valid) / 21.11% (`38/180` real) / 25.56% (`46/180` w/ fallbacks) | 135 (quota, `8` `"standing"` hits) | 1704.3s (~`230s`/call, 69 calls) | - |
| `gemini-4-carbon` (5-frame + `24` zooms, `HIGH` think)*** | 45 / 180 | 75.56% (`34/45` valid) / 18.89% (`34/180` real) / 23.33% (`42/180` w/ fallbacks) | 0.2970 (all 180) | 86.67% (`39/45` valid) / 21.67% (`39/180` real) / 26.11% (`47/180` w/ fallbacks) | 135 (quota, `8` `"standing"` hits) | 1704.3s (~`230s`/call) | - |
| `gemini-4-carbon` (1-frame, `HIGH` think + `HIGH` res)**** | 54 / 54 | 81.48% (`44/54`, `[69.2, 89.6]`) | N/A | 83.33% (`45/54`, `[71.3, 91.0]`) | 0 | 890.5s (`16.5s`) | `~$10.30` (Neon-rate proxy) |
| `gemini-4-neon` (5-frame `[t-0.4s..t+0.4s]`)*** | 142 / 180 | 65.56% (all 180, w/ fallbacks) | 0.6332 | 68.89% (all 180, w/ fallbacks) | 38 (`"standing"` fallback) | 1357.9s | - |
| `gemini-4-neon` (1-frame) | 180 / 180 | **85.00%** (`153/180`, `[79.1, 89.5]`) | **0.8316** | **89.44%** (`161/180`, `[84.1, 93.1]`) | 0 | 887.1s (`4.93s`) | `$1.10` |
| `gemini-4-neon` (Crop + Seg + `+/-0.10s`, stage1, `HIGH` res)** | 162 / 180 | 88.89% (`144/162`, `[83.1, 92.9]`) / 80.00% (all 180) | 0.7898 (all 180) | 91.98% (`149/162`, `[86.8, 95.3]`) / 82.78% (all 180) | 18 (`90s` timeout) | Combined w/ Stage 2** | Combined w/ Stage 2** |
| `gemini-4-neon` (Crop + Seg + `+/-0.10s` + `71` leg zooms)** | 162 / 180 | **88.89%** (`144/162`, `[83.1, 92.9]`) / 80.00% (all 180) | 0.7918 (all 180) | **91.98%** (`149/162`, `[86.8, 95.3]`) / 82.78% (all 180) | 18 (`90s` timeout) | 2323.7s (`12.9s`, combined) | `~$2.40` (combined) |

*\*Tag Discrepancy Note:* `/tmp/vicos_eval/eval_ollama_gemma4_180.py:77` sent `"model": "gemma3:4b"` to local Ollama (`11434`) while `/tmp/vicos_eval/table4_180_ollama_gemma4.json:2` recorded `"model_id": "ollama/gemma4-e2b-q4_k_m (local gemma3:4b)"`, mirroring `backend/rollmetrics/evals/pricing.py:74-75` which aliases `gemma3:4b` to `ollama/gemma4:e2b-it-q4_K_M`, and `backend/rollmetrics/config.py:43-44` which still defaults `ollama_vision_model = "gemma3:4b"`. By contrast, `scoreboard_v1/latest_results.json` logged `"ollama/gemma4:e2b-it-q4_K_M"`. All future local baselines must verify and record the exact pulled Ollama manifest digest and tag.
*\*\*Combined Stage-1 + Stage-2 Loop:* `/tmp/vicos_eval/eval_smart_crop_retime_180.py:179-273` executes Stage 1 and Stage 2 (`71` Neon / `90` Hydrogen leg zooms) inside one `eval_model` loop, recording one combined `elapsed_sec` (`2323.7s` = `12.9s`/frame for Neon; `534.3s` = `2.97s`/frame for Hydrogen) and combined `~$2.40`/100f cost; Stage 1 alone was not timed separately.
*\*\*\*Error-Fallback Inflation:* Both `eval_carbon_agentic_table4_180.py:148` and the Neon 5-frame runner initialize `lbl1 = "standing"` on terminal API/quota exceptions. For Carbon 5-frame (`135` quota errors, `45` valid), `8/135` failed frames happened to have ground-truth `"standing"`, inflating raw accuracy from `34/180` (`18.89%` real) to `42/180` (`23.33%`) and agg-guard from `38/180` (`21.11%`) / `39/180` (`21.67%`) to `46/180` (`25.56%`) / `47/180` (`26.11%`). Neon 5-frame (`142/180` valid, `38` errors) similarly fell back to `"standing"` (`per_class_acc["standing"] = 0.50`) with no valid-only summary saved in `table4_180_agentic_video.json`.
*\*\*\*\*Carbon Pricing Proxy:* `backend/rollmetrics/evals/pricing.py` has no `gemini-4-carbon` tariff (falling back to `$0.25/$1.50` = `$1.55`/100f at `2,331.5` in / `9,952.0` out+think tokens). `~$10.30`/100f (`$10.3017`) is a lower-bound proxy computed at Neon rates (`$1.50/$10.00` per 1M tokens).

#### Table C: Per-Class Table 4 Accuracy (`n=10` frames/class in `n=180` JSONs)

Sources: `/tmp/vicos_eval/table4_apples_to_apples_results.json`, `table4_180_smart_crop_retime.json`, `table4_180_gemma4_clean.json`. (In Neon Crop+Seg+LegZoom, the `18` `90s` timeouts count as misses in the 180-frame per-class vector.)

| Class | Gemma 4 26B | Hydrogen (1f) | Hydrogen (Crop+Seg+LegZoom) | Neon (1f) | Neon (Crop+Seg+LegZoom, 18 timeouts as misses) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `5050_guard` | 0.30 | 0.50 | 0.30 | **1.00** | 0.80 |
| `back1` / `back2` | 0.10 / 0.00 | 0.80 / 0.90 | 0.70 / 0.90 | **1.00** / 0.90 | **1.00** / **1.00** |
| `closed_guard1` / `closed_guard2` | 0.00 / 0.00 | 0.80 / 0.90 | 0.80 / 0.80 | 0.90 / 0.90 | **1.00** / 0.90 |
| `half_guard1` / `half_guard2` | 0.10 / 0.00 | 0.40 / 0.20 | 0.50 (`0.60` s1) / 0.30 | **0.40** / **0.10** | **0.40** / **0.00** |
| `mount1` / `mount2` | 0.00 / 0.10 | 0.70 / 0.80 | 0.70 / 0.80 | 0.90 / 0.90 | 0.80 / 0.80 |
| `open_guard1` / `open_guard2` | 0.20 / 0.50 | **1.00** / **1.00** | **1.00** / **1.00** | **1.00** / **1.00** | **1.00** / **1.00** |
| `side_control1` / `side_control2` | **0.90** / **0.80** | 0.60 / 0.90 | **0.90** / 0.80 | 0.90 / **1.00** | 0.70 / 0.80 |
| `standing` | 0.40 | 0.90 | 0.70 | 0.80 | 0.80 |
| `takedown1` / `takedown2` | 0.40 / 0.40 | 0.80 / 0.70 | 0.70 / 0.70 | 0.90 / 0.90 | 0.90 / 0.70 |
| `turtle1` / `turtle2` | 0.50 / 0.20 | 0.80 / 0.90 | 0.80 / 0.90 | 0.90 / 0.90 | 0.90 / 0.90 |

#### Table D: 7-Idea Ablation Study on `n=36` Stratified Frames (`gemini-4-neon`)

Sources: `/tmp/vicos_eval/analyze_ablation_and_plot.py`, `/tmp/vicos_eval/run_ablation36_lab.py`, `/tmp/vicos_eval/ablation36_runs/*.json`, `ablation_ideas.png`, `GH #2` Comment 9.

*Oracle-Pose Caveat:* Ideas `1`, `2`, `5`, `6`, and `7` (via `6`) are **oracle-pose upper bounds**. `/tmp/vicos_eval/run_ablation36_lab.py:140-157` renders ViCoS ground-truth COCO keypoints (`pose1`, `pose2`) with pre-assigned Athlete 1 (`CYAN`) and Athlete 2 (`ORANGE`) colors and sends **2 images** (`Original image` + overlay) vs **1 image** in `0_baseline_1view`. The lower `$2.35`/100f cost on `1_skeleton_overlay` vs `$2.57`/100f on `0_baseline_1view` stems from output/thinking-token variance rather than fewer input tokens.

| Idea & Treatment | Raw 18-Class (95% CI) | Agg-Guard (95% CI) | Cost / 100f | Elapsed | Exact Misses (`ablation36_runs/*.json`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `0_baseline_1view` (1-cam, 1 image) | 83.3% (`30/36`) | 88.9% (`32/36`) | `$2.57` | - | Baseline reference (from `analyze_ablation_and_plot.py` & GH `#2` #9) |
| `1_skeleton_overlay` (oracle GT COCO pose, thin CYAN/ORANGE, 1-cam, 2 images) | 83.3% (`30/36`) | **91.7%** (`33/36`) | **`$2.35`** | - | Oracle-pose upper bound; lowest cost via output-token variance (`run_ablation36_lab.py:140-148`) |
| `2_instance_seg_mask` (oracle GT COCO pose, thick `13-18px` capsules, 1-cam, 2 images) | 77.8% (`28/36`, `[61.9, 88.3]`) | 86.1% (`31/36`, `[71.3, 93.9]`) | `$2.90` | 563.3s | `0503165(hg2->og2)`, `1309271(st->td1)`, `1309175(td1->td2)`, `1003931(tu2->td1)`, `0501207(hg1->og1)`, `0503373(hg2->cg2)`, `0803092(sc1->m1)`, `1300475(st->og1)` |
| `3_3d_pose_reasoning` (structured 3D CoT JSON, 1-cam) | 80.6% (`29/36`, `[65.0, 90.2]`) | 86.1% (`31/36`, `[71.3, 93.9]`) | `$3.64` | 441.2s | `0503165(hg2->og2)`, `1309271(st->td1)`, `1309175(td1->td2)`, `1003931(tu2->td1)`, `0503373(hg2->cg2)`, `0803092(sc1->m1)`, `1300475(st->og1)` |
| `4_multiview_all_cams` (2-3 synchronized cams) | **86.1%** (`31/36`, `[71.3, 93.9]`) | 88.9% (`32/36`, `[74.7, 95.6]`) | `$2.84` | 167.8s | `0503165(hg2->og2)`, `1309271(st->td1)`, `1309175(td1->td2)`, `1003931(tu2->td1)`, `0803092(sc1->m1)` |
| `5_combo_multiview_seg_3d` (3-cam + oracle seg masks + 3D CoT) | **86.1%** (`31/36`, `[71.3, 93.9]`) | 88.9% (`32/36`, `[74.7, 95.6]`) | `$3.80` | 222.5s | `0503165(hg2->og2)`, `1309175(td1->td2)`, `1003931(tu2->td1)`, `0501207(hg1->5050)`, `0803092(sc1->m1)` |
| `6_multiview_thin_skeleton_3d_highres` (3-cam + oracle thin skeleton + 3D + `HIGH`) | **86.1%** (`31/36`, `[71.3, 93.9]`) | 88.9% (`32/36`, `[74.7, 95.6]`) | `$3.82` | 422.3s | Oracle-pose upper bound; `0503165(hg2->og2)`, `1309175(td1->td2)`, `1003931(tu2->td1)`, `0501207(hg1->5050)`, `0803092(sc1->m1)` |
| `7_ensemble_vote` (3-way majority across ideas 4, 6, 3) | **86.1%** (`31/36`) | 88.9% (`32/36`) | `$6.48` | offline | Computed from `4_multiview`, `6_multiview_thin_skeleton` (oracle pose), `3_3d_pose_reasoning` |

#### Table E: Blind Full-Match ViCoS Table 5 (`92RnyAlqJtQ`, `325s`) & `scoreboard_v1` Heldout (`N=81` bouts)

Sources: `benchmarks/vicos_2022/RESULTS.md`, `/tmp/vicos_eval/table5_results.json`, `/tmp/vicos_eval/rollmetrics_table5_results.json`, `GH #2` Comment 2, `benchmarks/scoreboard_v1/LEADERBOARD.md`.

**ViCoS Table 5 (`92RnyAlqJtQ`, Judges GT: Part 1 `9:6`, Part 2 `6:13`, Part 3 `9:0`, Part 4 `2:4` = Total Red `26` : Blue `23`, Winner `Red`):**

| Method & Run Version | Rig / Ruleset | Red : Blue | Winner | MAE (pts) | Events | Latency | Cost | Leakage Gate |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| ViCoS 2022 Pose + NN (Published) | 3-cam / ViCoS FSM | `26 : 25` | Red | `1.00` | ~16 | Offline | Local GPU | - |
| `gemini-4-neon-agentic` (v0.3 `RESULTS.md` / `table5_results.json`) | 1-cam blind / IBJJF v6.1 | `26 : 10` | Red | `6.50` | `12` | `217.2s` | `$0.20928` | 5/5 (`luma 2.23`) |
| `gemini-4-neon-agentic` (earlier GH `#2` #2 / `rollmetrics_table5_results.json`) | 1-cam blind / IBJJF v6.1 | `30 : 10` | Red | `8.50` | `14` | `199.3s` | `$0.19636` | 5/5 (`luma 2.23`) |
| `gemini-4-hydrogen-agentic` (v0.3 `RESULTS.md` / `table5_results.json`) | 1-cam blind / IBJJF v6.1 | `18 : 8` | Red | `11.50` | `11` | `82.5s` | `$0.01678` | 5/5 (`luma 2.23`) |
| `gemini-4-hydrogen-agentic` (earlier GH `#2` #2 / `rollmetrics_table5_results.json`) | 1-cam blind / IBJJF v6.1 | `11 : 6` | Red | `16.00` | `10` | `59.3s` | `$0.01358` | 5/5 (`luma 2.23`) |

**`rollmetrics-scoreboard-v1` Heldout (`122` labeled bouts: `41` calibration / `81` heldout, `525` GT events; Labeler spot-check `n=8`: `75.0%` winner acc, `75.0%` exact score, `0.625` MAE pts, `0.0625` MAE adv, `0.125` MAE pen, `70.6%` Event F1):**

| Model & Mode | Heldout `N` | Winner Acc | Exact Score | MAE Pts | MAE Adv | MAE Pen | Event F1 (@5s) | P50 Latency | Cost / Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-neon-agentic` | 10 | 90.0% | 30.0% | 0.80 | 0.45 | 0.10 | 26.9% | 283.8s | `$0.20783` |
| `gemini-4-hydrogen-agentic` | 81 | 80.2% | 8.6% | 1.51 | 0.81 | 0.32 | 18.0% | 53.6s | `$0.01046` |
| `ollama/gemma4:e2b-it-q4_K_M-agentic` | 9 | 55.6% | 0.0% | 1.94 | 0.89 | 0.11 | 4.3% | 234.2s | `$0.0000` |
| `gemma-4-26b-a4b-it` (storyboard) | 20 | 55.0% | 0.0% | 10.12 | 0.78 | 0.53 | 0.0% | 21.7s | `$0.00048` |
| `gemini-4-hydrogen` (storyboard) | 20 | 50.0% | 10.0% | 1.60 | 0.72 | 0.53 | 3.8% | 8.1s | `$0.00261` |
| `ollama/gemma4:e2b-it-q4_K_M` (storyboard) | 81 | 2.5% | 4.9% | 2.44 | 1.12 | 0.57 | 0.0% | 6.3s | `$0.0000` |

**Current `rollmetrics-scoreboard-v2` Data & Split Audit (`knowledge_base/evals/scoreboard_v2/`):**
- **Splits & `v1 <-> v2` Cross-Benchmark Overlap:** `scoreboard_v2/splits.json` contains `239` matches (`73` `calibration` / `166` `heldout`, `0` `"dev"` matches because `splits.py` and `schema.py` currently support only `"calibration"` and `"heldout"`). Cross-checking `video_id` sets against `scoreboard_v1/splits.json` (`24` cal / `51` heldout `video_id`s) reveals **`17` shared `video_id`s between `scoreboard_v2` `calibration` and `scoreboard_v1` `heldout`** (`729k4AvpAL0`, `7hNCkgmSdbE`, `BplNp1W3P2w`, `D8FeAWzXUxU`, `HFs52T0vuGI`, `OKbu_rJUY7A`, `QeRM7SwYPzo`, `Qqa1MfhikuM`, `TMbYq9048Nw`, `V4c_pfpjUZQ`, `XaJtZBxO4I4`, `b9IvD33EsSQ`, `imG7R5oURTY`, `jROIXF3YmUg`, `oWVUjZm-ZUc`, `s18pfxJimpo`, `ua9NzBhXjSw`), plus `22` shared `video_id`s between `v2` `heldout` and `v1` `heldout`. Any training or tuning run evaluated on `v1` `heldout` MUST exclude those `17` overlapping `video_id`s (`N=56` clean `v2` `calibration` bouts), or unify `v1+v2` into a single zero-overlap split table.
- **Ground-Truth Coverage Gap:** `scoreboard_v2/labels.jsonl` currently holds `81` OCR GT records: `54/73` in `calibration` and only **`27/166` (`16.3%`) in `heldout`**. Meanwhile, `annotations.jsonl` (`239` rows) consists entirely of `annotator_id = "gemini_4layer:gemini-4-hydrogen"` auto-labels with `0/239` `ground_truth.winner` fields, `26` empty `scoring_events` lists, and `35/239` `ocr_agreement_score > 0`. Completing OCR + human-verified GT for the remaining `139/166` `v2` `heldout` matches is a mandatory P0/P1 gate before `P2` leaderboard publication.

---

## 2. Codebase Hook Audit & Bottleneck Diagnosis

Inspecting `HEAD` (`de615bb`) reveals that several high-value modules already exist and pass unit tests, yet remain disconnected from the scoring and benchmark loops:

1. **Pre-inference visual conditioning, missing pose estimator, and production tracking (`pyproject.toml`, `backend/rollmetrics/video/tracking.py`):**
   - `compute_mat_crop_box` (`lines 193-210`) computes only a static bout-wide normalized crop box (`min_width=0.50`, `min_height=0.55`). It does not apply soft background dimming, per-frame tight ROI upscaling (`>=480px`), `+/-0.10s` retimed strips, lower-body crops, or thin skeleton overlays.
   - `pyproject.toml` lists zero pose/keypoint dependencies (`mediapipe`, `vitpose`, `mmpose`, `openpose`), and `backend/rollmetrics/` currently contains zero keypoint/skeleton estimation modules (`tracking.py:107` accepts only an optional external `yolo_detector` bounding-box callable). All `ablation36` skeleton/mask results used oracle ViCoS GT keypoints (`pose1`, `pose2`).
   - `lock_athlete_identities` (`lines 247-365`, weighted `0.65` HSV histogram + `0.35` centroid continuity, `0.25` EMA, `0.08` swap-risk margin at `line 254` / `line 342`) is only called inside `backend/tests/test_issue2_vision_pipeline.py`, never inside `MatchAnalyzer` (`backend/rollmetrics/video/analyzer.py`) or `score_masked_video_agentic` (`backend/rollmetrics/evals/scoreboard_bench/runner.py:458-670`).
   - `scripts/run_vicos_benchmark.py:217` explicitly passes `enable_mat_crop=False` on Table 5.
2. **Temporal smoothing disconnected (`backend/rollmetrics/rules/temporal_smoother.py`):**
   - `TemporalPositionSmoother` (`lines 33-139`: centered majority window, `<1.0s` flicker-dropout bridge, `>=3.0s` hold verification) and `smooth_scoring_events` (`lines 153-197`: `2.0s` merge window, `0.5s` clamp on occluded flicker) are only imported by unit tests, never wired into `MatchAnalyzer`, `LiveRefereeSession`, or `score_masked_video_agentic`.
3. **Whole-clip ingestion bottleneck (`backend/rollmetrics/evals/scoreboard_bench/runner.py:458-670`):**
   - `score_masked_video_agentic` uploads the entire masked MP4 (`325s`+ at `480p`) in one `interactions.create` call (`processing="agentic"`, `line 587`), retrying only if `len(raw_evs) == 0 and bout_dur > 60.0` (`lines 624-628`). Rapid-fire exchanges (like ViCoS Table 5 Part 2, where Blue scored `13` points) saturate single-pass recall.
4. **Uncalibrated thinking & telemetry/pricing gaps (`gemini_cloud.py`, `runner.py`, `schema.py`, `ollama_local.py`, `pricing.py`, `config.py`):**
   - Both `runner.py:410` (storyboard mode) and `runner.py:477` (agentic mode) couple thinking directly to model name (`"high"` whenever `"neon"` appears), and `gemini_cloud.py:183-184` sends `{"thinking_level": thinking_level}` with no token cap.
   - `ProviderTelemetry` (`providers/base.py:26`) and `gemini_cloud.py:195` already track `thought_tokens` separately, whereas `MatchPredictionRecord` (`scoreboard_bench/schema.py:181-196`) lacks a `thought_tokens` field and `runner.py:419-420, 607-608` fold `total_thought_tokens` directly into `output_tokens`.
   - `evals/pricing.py:24-69` lacks an entry for `gemini-4-carbon`, causing Carbon to fall back to the default `$0.25 / $1.50` per 1M custom cloud rates (`lines 115-125`, `$1.55`/100f vs `$10.30`/100f at Neon rates).
   - `ollama_local.py:131, 148-155` `chat_json` omits `"think": False` (unlike `model_bench.py:294`), and `config.py:43-44` defaults to `"gemma3:4b"` instead of `"gemma4:e2b-it-q4_k_m"`.
5. **Eval v2 scaffolding partially disconnected & split/GT gaps (`splits.py`, `schema.py`, `runner.py`, `ref_ablation.py`, `id_lock_eval.py`, `next_wave.py`):**
   - `knowledge_base/evals/scoreboard_v2/` holds `239` matches (`73` calibration / `166` heldout, `81` OCR GT labels [`27/166` in `heldout`], `239` `gemini-4-hydrogen` auto-annotations), with `17` `video_id`s shared between `v2` `calibration` and `v1` `heldout` and `0` matches in `"dev"` (`splits.py` and `schema.py` support only `"calibration"` and `"heldout"`).
   - `runner.py:690` hardcodes `kb_root / "evals" / "scoreboard_v1"`, and `splits.py` hardcodes `"rollmetrics-scoreboard-v1"` in both `compute_splits_content_hash` (`line 26`) and `build_deterministic_splits` group hashing (`line 52`, `f"rollmetrics-scoreboard-v1::{gk}"`), so `exporter.py:83-87` computes a v1-keyed hash before mutating `splits.benchmark_id`.
   - `ref_ablation.py` (`evaluate_pre_signal_cutoff`, `detect_standing_referee_box`, `render_ref_ablated_clip`), `next_wave.py` (`mask_referee_region`, `evaluate_position_segmentation`), and `id_lock_eval.py` (`evaluate_athlete_id_lock`) are not yet invoked by `run_scoreboard_bench` or `export_benchmark_leaderboard.py`.
6. **Ruleset parity gap (`rules/base.py` vs `rules/state_machine.py`):**
   - `get_ruleset_engine` (`rules/base.py:57-78`) supports `ibjjf`, `adcc`, and `sparring`. Table 5 evaluations run IBJJF v6.1 (`3.0s` stabilization, hooks/body-triangle required for back control, `0` pts for turtle reversals, `6.0s` cooldown) against ViCoS GT scored under a simplified sparring FSM.

---

## 3. Methodological Research Tracks (R1)

### Track 1: Vision, Segmentation, ROI Cropping, Skeleton Rendering, `half_guard1/2`, and Static Noise Floor

#### 1.1 Causal Diagnosis of Visual Conditioning Results
- **Why soft dimming + tight ROI (`>=480px`) + `+/-0.10s` retiming succeeded on Neon (`88.9%` raw / `92.0%` agg-guard on `n=162`):** In `/tmp/vicos_eval/eval_smart_crop_retime_180.py:56-122`, chroma+motion foreground segmentation (`is_blue_bg`, `is_upper_wall`, `motion > 16.0`) isolates the grappling pair (`1st..99th` percentiles + `16%` padding), dims surrounding mat/wall pixels via `dim_factor = 0.65 + 0.35 * soft_alpha`, and Lanczos-upscales the crop to `>=480px` height. Crucially, foreground athlete pixels retain full texture and edge sharpness while irrelevant background tokens are suppressed. Pairing this with a tight `+/-0.10s` (`+/-3` frame) strip (`t - 0.10s`, green-bordered `TARGET t = 0`, `t + 0.10s`) provides local micro-velocity cues without crossing transition boundaries. By contrast, `+/-0.40s` (`+/-12` frames) 5-frame strips bled across rapid transitions (`standing` frames where a takedown or guard pull begins 0.4s later in Frame 5), lowering Hydrogen (`75.56% -> 73.89%`) and Carbon (`1309271`, `1300475`) and causing `38` errors on Neon (`65.56%`).
- **Why oracle thin 2-person skeletons beat thick limb-capsule segmentation masks (`91.7%` vs `86.1%` agg-guard):** In `/tmp/vicos_eval/run_ablation36_lab.py:54-99, 140-157`, `draw_skeleton_overlay` renders `3px` torso/arm lines and `4px` leg/hip lines (`CYAN` for Athlete 1, `ORANGE` for Athlete 2) using ground-truth ViCoS COCO keypoints (`pose1`, `pose2`) with pre-assigned Athlete 1/2 colors, and passes **2 images** (`Original image` + skeleton overlay) vs **1 image** in `0_baseline_1view` (where `$2.35` vs `$2.57` stems from output/thinking-token variance). Thus `91.7%` is an **oracle-pose upper bound** showing that crisp limb-to-torso ownership resolves tangles without hiding gi/skin boundaries. Conversely, `draw_instance_seg_mask` paints `18px`-wide translucent leg capsules (`alpha=85` + `2px` border) directly over ankles and knees. On `half_guard1/2`, where classification hinges on whether a single shin/ankle (`~5-15px` width) is trapped between both opponent legs or free, thick capsules obscure the exact entanglement boundary, causing three half-guard misses (`0503165`, `0501207`, `0503373`) and a `-5.5` pt raw drop (`83.3% -> 77.8%`).
- **Why `half_guard1/2` (`40%` / `10%` raw, `0%` crop+leg_zoom) and the 4-5 frame Bayes noise floor persist:** On `n=180`, `half_guard1/2` accounts for `15/27` (`55.6%`) of Neon's errors. Inspecting `eval_smart_crop_retime_180.py:118-122` reveals why its `lower_zoom` (`bottom 75%` of the tight ROI) failed to raise `half_guard2` (`0.00` on Neon): a static bottom-75% crop still lacks explicit left/right leg-entanglement focus when athletes are horizontal, and `MEDIA_RESOLUTION_HIGH` caused `18/180` `90s` HTTP timeouts (which reduced Neon's 180-frame denominator score to `80.0%`). Meanwhile, across all multi-view and ensemble ablations (`4`, `5`, `6`, `7` in `ablation36_runs/*.json`), Neon converged on the exact same `4` core frames (`0503165`, `1309175`, `1003931`, `0803092`) plus `1` boundary frame (`0501207` or `1309271`). These represent true static-frame boundary ambiguity (`takedown` vs `turtle`, `side_control` vs `mount`, `half_guard` vs `open_guard` mid-transition) that single timestamps cannot resolve.

#### 1.2 Concrete Track 1 Engineering Remedies
1. **Composable `VisionPreprocessConfig` in `video/tracking.py`:** Port soft background dimming (`0.65..1.0`), `>=480px` Lanczos ROI cropping, `+/-0.10s` retimed micro-strips, and optional thin `3-4px` 2-person skeleton overlays (`pose_conf > 0.2`) behind composable flags. Never enable thick translucent limb capsules (`alpha=85`, `13-18px`) in production inference.
2. **Concrete Monocular 2-Person Pose Estimator & Track-ID Binder:** Because `pyproject.toml` and `backend/rollmetrics/` currently contain zero keypoint estimation modules, implement and benchmark a dedicated 2-person monocular COCO-17 pose estimator (e.g., `YOLOv8-Pose` / `RTMPose-m` / `MediaPipe PoseLandmarker` wrapped behind an optional callable in `video/tracking.py` alongside `yolo_detector`) paired with `lock_athlete_identities` (`tracking.py:247`) to bind persistent `Athlete A/1 (CYAN)` vs `Athlete B/2 (ORANGE)` colors across frames. Explicitly measure predicted-pose skeleton accuracy against the `91.7%` oracle-GT upper bound on `ablation36`.
3. **Adaptive Resolution & Timeout Budget Fix:** Raise `eval_smart_crop_retime_180` request timeout from `90s` to `180s` (with bounded `max_workers=4` concurrency), log Stage-1 and Stage-2 latency/cost separately, and test `MEDIA_RESOLUTION_MEDIUM` on tight `>=480px` crops (since tight ROI cropping already increases pixel density per athlete by `2-3x`, `MEDIUM` resolution avoids the `18` timeouts at roughly half the input token cost).
4. **Knee-Line & Ankle-Trap Detector for `half_guard1/2`:** Replace blind `bottom 75%` cropping with a pose-anchored hip-to-ankle bounding crop (`[min(hip_y, knee_y, ankle_y) - 10%, max(knee_y, ankle_y) + 10%]`) plus an explicit structured prompt query: *"Count how many legs of Athlete X are inside Athlete Y's legs and whether Athlete Y's ankles are crossed behind the waist or locking one shin."*
5. **Resolving the Static Noise Floor via Temporal Context & Identity Locking:** Transition classification to short `3-10s` temporal clips (`rollmetrics-clips-v1`) rather than isolated frozen frames, and wire `lock_athlete_identities` (`tracking.py:247`) into `MatchAnalyzer` and `scoreboard_bench/runner.py` so top/bottom perspective (`1` vs `2`, `A` vs `B`) persists across scrambles.

---

### Track 2: Reasoning and Thinking Calibration

#### 2.1 Causal Diagnosis of Carbon's Overthinking Regression
In `/tmp/vicos_eval/eval_carbon_single_frame.py:82-87`, `gemini-4-carbon` was invoked with `ThinkingConfig(thinking_level="HIGH")` and `MEDIA_RESOLUTION_HIGH` on static single frames (`n=54`). Telemetry from `/tmp/vicos_eval/table4_carbon_1frame.json` and `table4_carbon_1frame_ckpt.jsonl` reveals severe miscalibration:
- **Token explosion:** `avg_in_tokens = 2,331.5`, `avg_out_plus_think_tokens = 9,952.0` (`~$10.30`/100f Neon-rate lower-bound proxy at `$1.50/$10.00` per 1M tokens, since `pricing.py` has no Carbon tariff and defaults to `$0.25/$1.50` = `$1.55`/100f), with extreme spikes on occluded `mount` frames: `0804800` (`mount1 -> half_guard2`, `15,878` tokens), `0805708` (`mount1 -> half_guard2`, `27,006` tokens), `0807384` (`mount2 -> half_guard1`, `30,932` tokens), and `0808290` (`mount2`, `36,150` in / `39,406` out+think).
- **Overthinking mechanism:** When an athlete's lower shins are occluded beneath a heavy mount, unbounded `HIGH` thinking causes the model to hypothesize hidden leg entanglement (`half_guard`) rather than trusting macro chest-to-chest torso straddling (`mount`), degrading raw accuracy to `81.48%` (`44/54`), below `gemini-4-neon` (`85.00%` at `$1.10`/100f). In 5-frame mode, `HIGH` thinking hit ~`230s`/call and exhausted daily API quotas (`135/180` errors, `18.89%` real raw / `23.33%` w/ fallbacks).
- **Codebase coupling:** `runner.py:410` (storyboard) and `runner.py:477` (agentic) couple thinking directly to model name (`"high"` whenever `"neon"` appears), and `ollama_local.py:148-155` omits `"think": False` in `chat_json`, risking slow internal reasoning chains on local quantized models.

#### 2.2 Concrete Track 2 Engineering Remedies
1. **Decouple `thinking_level` from Model Name (`gemini_cloud.py`, `runner.py`):** Default frame-level position classification and live tracking to `LOW` (or `MINIMAL`), full-video event extraction to `MEDIUM`, and reserve `HIGH` strictly for confidence-gated dispute/stabilization adjudication (`confidence < 0.72` or `needs_review=True` or zero-event `>60s` match retry).
2. **Hard Output/Thinking Token Caps:** Enforce explicit `max_output_tokens` caps (`<= 512` for single-frame JSON classification, `<= 2,048` for `MEDIUM` video windows, `<= 4,096` for `HIGH` dispute adjudication) to eliminate `15k-31k` token spirals on occluded frames.
3. **Telemetry & Pricing Completeness:** Preserve `thought_tokens` separately in `MatchPredictionRecord` (`scoreboard_bench/schema.py:181-196`) and `runner.py:419-420, 607-608` (matching `ProviderTelemetry` in `providers/base.py:26` and `gemini_cloud.py:195`, which already track `thought_tokens` rather than folding `total_thought_tokens` into `output_tokens`), and register `gemini-4-carbon` in `MODEL_PRICING_TABLE` (`evals/pricing.py:24-69`) so cost-Pareto exports never fall back to `$0.25/$1.50` defaults.
4. **Ollama Thinking Parity:** Propagate `"think": False` and `"num_predict": 260` (matching `model_bench.py:294`) into `OllamaLocalProvider.chat_json` (`ollama_local.py:148-155`) for deterministic low-latency local JSON inference.

---

### Track 3: Temporal and Full-Match Scoring (Closing Table 5 & High-Tempo Bursts)

#### 3.1 Causal Diagnosis of the Table 5 `26:10` vs. `26:23` Gap
On the `325s` ViCoS Table 5 test video (`92RnyAlqJtQ`, `49` total points across 4 parts), `gemini-4-neon-agentic` matched Red (`26` vs `26` in `table5_results.json`, `30` in the earlier `rollmetrics_table5_results.json`) while under-counting Blue (`10` vs `23`, concentrated in Part 2 where Blue scored `13` points). Two distinct mechanisms cause this gap:
1. **Whole-Video Single-Pass Recall Saturation + Uncropped Mat:** `scripts/run_vicos_benchmark.py:217` disables mat cropping (`enable_mat_crop=False`), and `score_masked_video_agentic` (`runner.py:458-670`) sends all `325s` in a single `processing="agentic"` API call. The zero-event retry (`lines 624-628`) only fires when `len(raw_evs) == 0`, so a pass that detects `12` events still misses rapid back-and-forth transitions packed seconds apart.
2. **Ruleset Divergence (`IBJJF v6.1` vs. ViCoS Simplified FSM):** `IBJJFRefereeEngine` (`state_machine.py:26-27`) enforces `MIN_STABILIZATION_SEC = 3.0`, `POSITION_RESCORE_COOLDOWN_SEC = 6.0`, strict hooks/body-triangle for `back_control`, and `0` points for turtle reversals. ViCoS's simplified FSM awards points for turtle reversals and hookless back control. Without a dedicated ruleset flag, Table 5 mixes vision recall errors with intentional IBJJF legality rejections.

#### 3.2 Concrete Track 3 Engineering Remedies
1. **Overlapping Chunked Sliding-Window Extraction (`runner.py` & `analyzer.py`):** Split matches exceeding `60s` into overlapping `35s` chunks (`25s` stride, `10s` overlap, averaging `~21.7` chunks and up to `35` chunks on `scoreboard_v2` `calibration`) with `enable_mat_crop=True`. Merge duplicate event proposals across overlap zones by deduplicating `(actor, kind)` events within `<= 4.0s` on the merged full-match timeline **before** feeding `TemporalPositionSmoother` or `IBJJFRefereeEngine`, preserving the highest-confidence observation and maximum verified `hold_duration_sec` so truncated chunk-edge holds (`<3.0s` in chunk `k`, `>=3.0s` in chunk `k+1`) never trigger premature advantage calls or cooldown blocks.
2. **Wire `TemporalPositionSmoother` & `smooth_scoring_events` (`rules/temporal_smoother.py`):** Feed frame/chunk state predictions through `TemporalPositionSmoother(window_size=3, max_dropout_sec=1.0, min_hold_sec=3.0)` and `smooth_scoring_events(merge_window_sec=2.0)` inside `MatchAnalyzer` and `score_masked_video_agentic`. This bridges `<1.0s` occlusion flicker without diluting true `>=3.0s` IBJJF holds.
3. **Add `--ruleset vicos_simplified` Parity Profile (`rules/base.py`):** Add a research-only `vicos_simplified` ruleset engine (accepting hookless back control, turtle reversals, and reduced hold thresholds matching ViCoS Table 5) strictly for apples-to-apples ViCoS Table 5 parity testing, while keeping production `IBJJFRefereeEngine` (`3.0s` stabilization, hooks/body-triangle, `6.0s` cooldown, 4-step penalty cascade) completely intact.

---

### Track 4: Cost-Accuracy Pareto and Small-Model Improvements

#### 4.1 Cross-Tier Pareto Analysis (Local Open-Weights vs. Cloud Frontier)
Combining Table 4 (`n=180` / `54` / `162`) and `scoreboard_v1` heldout (`N=81` bouts) reveals a steep non-linear Pareto frontier:

| Tier & Model | Table 4 Raw (18-Class) | Table 4 Agg-Guard | Table 4 Latency | Table 4 Cost/100f | `scoreboard_v1` Winner | `scoreboard_v1` MAE Pts | `scoreboard_v1` Cost/Match | Pareto Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Local Q4_K_M:** `ollama/gemma4:e2b-it-q4_K_M` (`gemma3:4b`) | 5.56% | 5.56% | 1.75s | `$0.00` | 2.5% (story) / 55.6% (agentic, `N=9`) | 2.44 / 1.94 | `$0.0000` | Zero-cost edge baseline (capability floor) |
| **Open-Weight Cloud MoE:** `gemma-4-26b-a4b-it` | 27.22% | 30.56% | 11.2s | `$0.0256` | 55.0% (`N=20`) | 10.12 | `$0.00048` | Weak zero-shot on occluded/guard classes |
| **Fast Cloud Tracker:** `gemini-4-hydrogen` (1f / agentic) | 75.56% | 82.22% | 1.03s | `$0.193` | 50.0% (story) / 80.2% (agentic, `N=81`) | 1.60 / 1.51 | `$0.00261` / `$0.01046` | Optimal live HUD & high-volume filter |
| **Frontier Adjudicator:** `gemini-4-neon` (1f / agentic) | 85.00% | 89.44% | 4.93s | `$1.10` | 90.0% (`N=10`) | 0.80 | `$0.20783` | Core Pareto knee (price-performance sweet spot) |
| **Frontier + Vision Conditioning:** `Neon + Crop + Seg + +/-0.10s` (`n=162`) | 88.89% | 91.98% | 12.9s (combined S1+S2) | `~$2.40` (combined S1+S2) | TBD (Eval v2) | TBD | TBD | Current accuracy frontier |
| **Frontier + Oracle Thin Skeleton:** `Neon + 1-cam Oracle Thin Skeleton` (`n=36`) | 83.3% | 91.7% | - | `$2.35` | TBD | TBD | TBD | Oracle-GT pose upper bound (`2` images) |
| **Max-Think Frontier:** `gemini-4-carbon` (1f `HIGH` think, `n=54`) | 81.48% | 83.33% | 16.5s (230s 5f) | `~$10.30` (Neon-rate proxy) | Not evaluated | - | - | Strictly dominated (off-Pareto due to overthinking) |

#### 4.2 Closing the Small-Model Gap (`Gemma 4 E2B` & `26B`) Under License Hygiene
Zero-shot `Gemma 4 E2B` (`5.56%`) collapses to a single majority guess, while `Gemma 4 26B` (`27.22%`) achieves `90%`/`80%` on `side_control1/2` yet scores `0%` on `closed_guard1/2`, `half_guard2`, and `mount1`. To bridge this gap for privacy-preserving local Apple Silicon (`M3 16 GB`) and `$0.03`/100f open-weight cloud deployment:
1. **Strict ViCoS Licensing Firewall (`CONTRIBUTING.md:41`, `vicos_adapter.py:3-8`):** ViCoS 2022 is `CC BY-NC-SA 4.0`. ViCoS frames and labels MUST NEVER be used to train or fine-tune commercial RollMetrics models or LoRA adapters.
2. **Legally Clean Non-ViCoS Distillation Corpus:** Build SFT/QLoRA training sets exclusively from:
   - `knowledge_base/evals/scoreboard_v2/annotations.jsonl` **strictly restricted to `calibration` excluding the `17` `video_id`s shared with `scoreboard_v1` `heldout` (`N=56` clean `calibration` bouts)** plus non-eval IBJJF Match Encyclopedia bouts stored in `gs://rollmetrics-ibjjf-vault` (`v1` and `v2` `heldout` are never touched).
   - HuggingFace `carlosj934/BJJ_Positions_Submissions` (check license compatibility per release) and synthetic 2-athlete pose-to-text geometric trajectories generated from RollMetrics' deterministic `IBJJFRefereeEngine` state transitions.
   - Teacher-distilled trajectories (`gemini-4-neon` with `LOW`/`MEDIUM` thinking + OCR-verified `scoreboard_v2` ground truth) pairing tight mat-cropped frames (`>=480px`), predicted-pose thin 2-person skeleton overlays (with jittered blackout-box positions/aspect ratios and diverse non-broadcast encyclopedia angles so `Gemma 4` cannot overfit to broadcast overlay silhouettes), and structured 3D hip/leg-trap CoT reasoning traces.
3. **Two-Stage Local-to-Cloud Cascade:** Run local `Gemma 4 E2B`/`E4B` (or `Hydrogen` at `$0.010`/match) as a continuous motion/transition detector at `$0.00`-`$0.19`/100f, escalating only frames/windows with transition change or `confidence < 0.85` to `gemini-4-neon` (`MEDIUM` thinking).

---

## 4. Evaluation and Training Methodology (R2: RollMetrics Eval v2)

As established in GitHub issue `#4`, ViCoS Table 4 has reached a static-frame Bayes noise floor (`~86%-92%`) driven by single-frame motion ambiguity (`takedown1` vs `takedown2`), single-annotator noise, and clean gym footage. RollMetrics Eval v2 replaces frozen gym frames with a 3-tier leakage-free evaluation pyramid.

### 4.1 The 3-Tier Evaluation Pyramid

1. **Tier 1: Temporal Action-Clip Benchmark (`rollmetrics-clips-v1`):**
   - **Dataset:** `150` masked `3-10s` video clips extracted deterministically via `yt-dlp`/`ffmpeg` from public URLs (manifest-only JSONL in Git, zero copyrighted MP4s committed) balanced across `10` classes: `takedown`, `sweep`, `guard_pass`, `knee_on_belly`, `mount`, `back_take`, `back_control_hooks`, `submission_attempt`, `no_score_scramble`, and `advantage_near_miss`.
   - **Schema (`backend/rollmetrics/evals/clips_v1/schema.py`):** `(t_entry_sec, t_stabilized_sec, hold_duration_sec, athlete_id, ibjjf_points, ibjjf_advantage, hard_slice_tags, ruling_notes, referee_votes)`. Makes `3.0s` stabilization and directional initiation physically observable.
2. **Tier 2: Scaled Zero-Leakage Match Benchmark (`rollmetrics-scoreboard-v2`):**
   - **Current State & Labeling Prerequisite:** `knowledge_base/evals/scoreboard_v2/` currently contains `239` matches (`73` `calibration` / `166` `heldout`, `0` `"dev"` matches since `splits.py` and `schema.py` support only `"calibration"` and `"heldout"`). `labels.jsonl` holds `54/73` OCR GT records in `calibration` and only `27/166` (`16.3%`) in `heldout` (`81` total), while `annotations.jsonl` holds `239` `gemini_4layer:gemini-4-hydrogen` auto-labels (`0/239` `ground_truth.winner`, `26` empty `scoring_events`, `35/239` `ocr_agreement_score > 0`). In addition, `v2` `calibration` shares `17` `video_id`s with `v1` `heldout`.
   - **Target Scale, Split Unification & Labeling Gate:** Before `P2` leaderboard publication, (a) complete OCR + human-verified GT labeling for the remaining `139/166` `v2` `heldout` matches, (b) either exclude the `17` overlapping `video_id`s from tuning/SFT (`N=56` clean `calibration`) or unify `v1+v2` event-grouped splits with `0` shared `video_id`s across `v1`/`v2` `heldout`, and (c) extend `splits.py` and `schema.py` to support an optional 3-way `calibration` / `dev` / `heldout` split (`250+` matches across Gi and No-Gi, all 5 belt levels, and diverse camera angles; until `"dev"` is added in `splits.py`, validate tuning/SFT via k-fold CV inside the clean `N=56` `calibration` split).
   - **Pluggable Rulesets:** Support `ibjjf` (v6.1), `adcc` (Issue `#1`), and `vicos_simplified` (Table 5 research parity only) via `rules/base.py`.
   - **Codebase Fix Required:** Parameterize `run_scoreboard_bench(dataset_version="scoreboard_v1" | "scoreboard_v2")` (`runner.py:690`) and fix `splits.py` to accept `benchmark_id` dynamically in both `compute_splits_content_hash` (`line 26`) and `build_deterministic_splits` group hashing (`line 52`, `f"rollmetrics-scoreboard-v1::{gk}"`).
3. **Tier 3: Human Referee Ceiling & 5 Hard Diagnostic Slices:**
   - **Multi-Referee Consensus (`scripts/referee_consensus_audit.py`):** Blind independent scoring by `2-3` black-belt coaches/referees on `100` `clips-v1` clips and `30` `scoreboard-v2` matches. Compute `Fleiss' kappa`, pairwise `Cohen's kappa`, and human accuracy vs official tournament scoreboard GT, tagging clips as `unanimous` vs `disputed`.
   - **5 Hard Diagnostic Slices:**
     1. *3.0s Stabilization Near-Misses:* `2.0-2.6s` (`+1` adv) vs `3.1-4.0s` (`+2/+3/+4` pts), building on `STABILIZATION_EDGE_CASES` (`next_wave.py:48-194`).
     2. *Strict IBJJF Control Criteria:* Hooks/body-triangle vs hookless back rides, knee-on-belly posture, locked-submission pass downgrades.
     3. *Matching Uniforms & Heavy Occlusion:* White-vs-white Gi, black-vs-black No-Gi, crossing referees.
     4. *High-Tempo Scoring Bursts:* `>= 3` scoring events within `30s` (modeling Table 5 Part 2 density).
     5. *Full-Match Identity Persistence:* Tap-to-identify `ID-Lock %` across `t=0 -> t=mid -> t=end` using `id_lock_eval.py`.

### 4.2 Referee-Signal Leakage Audit & Standardized Statistics
- **Mat-Only vs. Full-Mat Ablation (`ref_ablation.py` & `next_wave.py`):** Integrate `evaluate_pre_signal_cutoff(lead_sec=1.5, fallback_scoreboard_lag_sec=2.5)`, `detect_standing_referee_box`, `render_ref_ablated_clip(mode="black"|"blur")`, and `mask_referee_region` directly into the `scoreboard_v2` runner to quantify `ref_signal_dependency_gap = full_mat_event_f1 - pre_signal_event_f1`. Models that score primarily by reading referee fingers after the exchange will fail this gate.
- **Statistical Discipline (`export_benchmark_leaderboard.py` & `scripts/plot_pareto_tufte.py`):** Report `95%` Wilson score intervals for all binary/categorical rates (winner accuracy, exact score, Table 4 accuracy) and `95%` bootstrap CIs (`1,000` resamples) for MAE and Event F1 (`+/-3.0s` and `+/-5.0s` tolerances). Enforce the **apples-to-apples Pareto rule**: model-to-model comparison plots must use identical prompts, resolution, and frame conditioning; architectural ablations (crops, skeletons, chunking, thinking sweeps) are plotted separately.

### 4.3 Zero-Leakage and Anti-Contamination Governance
1. **Pixel & OCR Blackout Gate (`masking.py:99-145`):** Every evaluation frame/clip must pass `assert_frame_leakage_free` (`max_luma <= 20.0`, `std <= 2.0`, `glyph_edge_density <= 0.001`, zero `tesseract` OCR text) across sampled timestamps.
2. **Strict Split Isolation (`splits.py:138-177`):** Every tuning, prompt-engineering, threshold-sweeping, or LoRA/SFT experiment runs with `tuning_mode=True` strictly on `calibration` (`N=41` in v1; `N=56` non-`v1`-overlapping or `N=73` in v2) or k-fold validation / optional `dev` once implemented. Any run accessing `heldout` under `tuning_mode=True` permanently marks `.tuning_ledger.json` and raises `HoldoutContaminationError`.
3. **Training Data Firewall:** Automated pre-export assertions verify zero overlap against both `v1` and `v2` `heldout_video_ids` / `heldout_match_ids` (specifically blocking the `17` `v2_cal <-> v1_heldout` `video_id`s whenever `v1` is evaluated) and zero ViCoS (`CC BY-NC-SA 4.0`) paths/hashes in any fine-tuning manifest.

---

## 5. Actionable Experiment Specifications (R3)

Each experiment below is self-contained, falsifiable, zero-leakage compliant, and budgeted using `backend/rollmetrics/evals/pricing.py` rates (`Hydrogen`: `$0.25/$1.50` per 1M, `Neon`: `$1.50/$10.00` per 1M, `Gemma 4 26B`: `$0.10/$0.30` per 1M, `Ollama E2B`: `$0.00`).

### Track 1 Experiments (Vision, Segmentation, ROI, Skeletons, `half_guard`, Noise Floor)

#### `EXP-01`: Timeout-Free Smart Crop, Soft Dimming, and `+/-0.10s` Retiming at `MEDIUM` vs `HIGH` Resolution
- **Hypothesis:** Raising the HTTP timeout from `90s` to `180s` and using `MEDIA_RESOLUTION_MEDIUM` on tight `>=480px` foreground-dimmed ROI crops with `+/-0.10s` strips eliminates all `18/180` Neon timeout errors while preserving `>= 88.0%` raw 18-class accuracy (`>= 91.0%` agg-guard) and cutting per-100f cost by `>= 30%` (from `~$2.40` to `<= $1.65`).
- **Control vs. Treatment Arms:**
  - *Control:* `Neon (1-frame, raw)` (`85.00%` / `89.44%`, `$1.10`/100f) and prior `Neon + Crop + Seg + +/-0.10s (HIGH res, 90s timeout)` (`88.89%` on `n=162`, `80.00%` on `n=180`).
  - *Treatment A:* Same `segment_crop_and_retime` (`dim_factor=0.65+0.35*alpha`, `>=480px`, `+/-0.10s` strip) + `MEDIA_RESOLUTION_HIGH` + `180s` timeout + `max_workers=4`.
  - *Treatment B:* Same preprocessing + `MEDIA_RESOLUTION_MEDIUM` + `180s` timeout.
- **Dataset & Split Scope:** ViCoS Table 4 `n=180` (`seed=42`, research-only) + `scoreboard_v2` `calibration` (`N=73`) storyboard sample (`73` bouts).
- **Zero-Leakage & Split Guards:** ViCoS external `/tmp/vicos_eval/` only; `scoreboard_v2` passes `assert_frame_leakage_free` (`max_luma <= 20.0`) and `enforce_split_discipline(..., split="calibration", tuning_mode=True)`.
- **Primary & Secondary Metrics:** Primary: Raw 18-class Acc & Agg-Guard Acc (95% Wilson CI) on full `n=180` (zero excluded frames). Secondary: Timeout error count (`target = 0`), P50/P95 latency, USD/100f.
- **Failure Modes & Mitigations:** Rate-limit `429` bursts under concurrent `HIGH` res calls; mitigate via adaptive exponential backoff and capping `max_workers=4`.
- **Budget & Stop/Go:** `~$7.50` total (`2 x 180` frames + `73` cal bouts). **Go** to wire into `VisionPreprocessConfig` if `errors == 0` and Treatment B achieves `>= 87.5%` raw on `n=180` at `<= $1.65`/100f.

#### `EXP-02`: Monocular 2-Person Pose Estimator + Pose-Anchored Lower-Body Crop & Thin Skeleton Overlay for `half_guard1/2`
- **Hypothesis:** Integrating a lightweight monocular 2-person COCO-17 pose estimator (`YOLOv8-Pose` / `RTMPose-m` / `MediaPipe`) bound via `lock_athlete_identities` (`tracking.py:247`) to drive (a) thin `3-4px` 2-person skeleton overlays and (b) a pose-anchored hip-to-ankle crop (`[min(hip,knee,ankle)-10%, max(knee,ankle)+10%]`) with structured field `trapped_leg_count: 0|1|2` lifts `half_guard1/2` combined accuracy on `gemini-4-neon` from `25.0%` (`5/20` = `40%` `hg1` + `10%` `hg2`) to `>= 65.0%` (`>= 13/20`) without degrading `closed_guard` or `open_guard`, while closing within `<= 2.5` pts of the `91.7%` oracle-GT-pose `ablation36` upper bound.
- **Control vs. Treatment Arms:**
  - *Control:* `Neon (1-frame)` (`hg1=40%`, `hg2=10%`), `Neon + bottom-75% leg_zoom` (`hg1=40%`, `hg2=0%`), and oracle-GT ViCoS `1_skeleton_overlay` (`91.7%` agg-guard on `n=36`).
  - *Treatment A (Predicted Pose):* `Neon` + `VisionPreprocessConfig(dim_bg=True, tight_roi=True, thin_skeleton=True)` using `YOLOv8-Pose` / `RTMPose-m` + `lock_athlete_identities` (comparing `YOLOv8-Pose` vs `RTMPose-m` vs `MediaPipe` CPU/MPS latency and keypoint PCK).
  - *Treatment B (Pose + Stage-2 Hip-to-Ankle Crop):* Treatment A + conditional Stage-2 pose-anchored hip-to-ankle crop (`trigger: lbl1 in GUARD_LABELS or conf1 < 0.88`) with `trapped_leg_count: 0|1|2`.
- **Dataset & Split Scope:** ViCoS `ablation36` (`n=36`, benchmarking predicted pose vs oracle `pose1`/`pose2`), ViCoS Table 4 `n=180` (`20` `half_guard1/2` + `50` other guard frames), and `rollmetrics-clips-v1` `calibration` half-guard/pass slice (`n=30` clips).
- **Zero-Leakage & Split Guards:** Zero ViCoS images in Git; `clips-v1` masked and locked to `calibration`.
- **Primary & Secondary Metrics:** Primary: `half_guard1` & `half_guard2` per-class accuracy, overall Raw/Agg-Guard Acc (95% Wilson CI), and predicted-pose vs oracle-pose gap on `ablation36`. Secondary: `closed_guard`/`open_guard` regression delta, local pose inference ms/frame, USD/100f.
- **Failure Modes & Mitigations:** Noisy keypoint detection or Athlete 1/2 ID swaps when athletes are stacked; mitigate by gating skeleton drawing strictly on `conf > 0.25`, freezing `lock_athlete_identities` EMA updates on `margin < 0.08`, and passing raw crop alongside overlay.
- **Budget & Stop/Go:** `~$7.00` total (`36` ablation frames + `180` frames + `~70` conditional zooms + `30` clips; `$0.00` local pose inference). **Go** if predicted-pose `ablation36` reaches `>= 88.9%` agg-guard, combined `half_guard1/2` reaches `>= 65%`, and overall Raw 18-class reaches `>= 90.0%` on `n=180`.

#### `EXP-03`: Breaking the Static Noise Floor via Temporal Clip Context + `lock_athlete_identities`
- **Hypothesis:** Replacing frozen single frames with `3.0s` asymmetric entry-to-hold clips (`[t-2.0s, t-0.5s, t=0, t+0.10s]` plus `lock_athlete_identities` HSV+centroid continuity) resolves at least `3/5` of the static Bayes noise floor frames (`0503165`, `1309175`, `1003931`, `0803092`, `0501207`/`1309271`) and reduces A/B identity swap rate on `scoreboard_v2` `calibration` by `>= 40%` relative to unanchored inference.
- **Control vs. Treatment Arms:**
  - *Control:* Single-frame `Neon` on ViCoS `ablation36` (`86.1%` ceiling across multi-view/ensemble) and un-tracked `score_masked_video_agentic` (`lock_athlete_identities` disabled).
  - *Treatment:* `3.0s` entry-context temporal strip + `lock_athlete_identities(appearance_weight=0.65, spatial_weight=0.35, ema_alpha=0.25)` injecting per-window athlete bounding-box anchors into the prompt.
- **Dataset & Split Scope:** ViCoS `ablation36` (`n=36` sequences) + `id_lock_eval` cases + `scoreboard_v2` `calibration` (`N=73`, matching-kit & scramble subset `n=20`).
- **Zero-Leakage & Split Guards:** `enforce_split_discipline(..., split="calibration", tuning_mode=True)`; `assert_frame_leakage_free`.
- **Primary & Secondary Metrics:** Primary: `ablation36` Raw/Agg accuracy (95% CI) and `ID-Lock %` (`t=0 -> t=mid -> t=end`). Secondary: A/B swap error rate in `MatchPredictionRecord`, `swap_risk_rate`.
- **Failure Modes & Mitigations:** Identical black-rashguard No-Gi kits reduce HSV discriminability; mitigate by freezing EMA updates when `margin < 0.08` (`tracking.py:342`) and prioritizing spatial centroid continuity.
- **Budget & Stop/Go:** `~$5.50` (`36` ViCoS clips + `20` `scoreboard_v2` cal matches). **Go** to merge `lock_athlete_identities` into `MatchAnalyzer` & `runner.py` if `ablation36` reaches `>= 91.7%` (`33/36` raw) or `ID-Lock %` improves by `>= +10` pts on matching-kit bouts.

---

### Track 2 Experiments (Reasoning & Thinking Calibration)

#### `EXP-04`: Carbon & Neon Thinking-Level Sweep (`LOW` / `MEDIUM` / `HIGH`) with Hard Token Caps
- **Hypothesis:** Bounding `gemini-4-carbon` from `HIGH` to `LOW` or `MEDIUM` thinking with `max_output_tokens <= 768` eliminates the `15k-31k` token overthinking spiral on occluded `mount` frames (`0804800`, `0805708`, `0807384`), lifting Carbon single-frame accuracy from `81.48%` (`44/54`) to `>= 87.0%` (`>= 47/54`) while reducing `avg_out_plus_think_tokens` by `>= 75%` (`9,952 -> <= 2,500`) and eliminating quota timeouts.
- **Control vs. Treatment Arms:**
  - *Control:* `gemini-4-carbon` (`thinking_level="HIGH"`, uncapped, `81.48%`, `9,952` avg out+think tokens, `~$10.30`/100f Neon-rate lower-bound proxy).
  - *Treatment A:* `gemini-4-carbon` (`thinking_level="LOW"`, `max_output_tokens=512`, `MEDIA_RESOLUTION_HIGH`).
  - *Treatment B:* `gemini-4-carbon` (`thinking_level="MEDIUM"`, `max_output_tokens=1024`, `MEDIA_RESOLUTION_HIGH`).
  - *Treatment C:* `gemini-4-neon` (`thinking_level="LOW"` vs `"MEDIUM"` vs `"HIGH"`, `max_output_tokens=512`/`1024`).
- **Dataset & Split Scope:** Exact same `n=54` Carbon Table 4 subset (`0`-error baseline), then `n=180` if quota/budget permits; plus `scoreboard_v2` `calibration` (`N=25` disputed/tie bouts).
- **Zero-Leakage & Split Guards:** Telemetry logged separately via updated `MatchPredictionRecord` (`schema.py`) and `runner.py:419-420, 607-608` (matching `ProviderTelemetry` in `providers/base.py:26` and `gemini_cloud.py:195`), with Carbon rates registered in `pricing.py`; `calibration` split only.
- **Primary & Secondary Metrics:** Primary: Raw 18-class Acc (95% CI), `avg_thought_tokens`, `avg_out_tokens`. Secondary: API quota/timeout errors (`target=0`), latency P50/P95, USD/100f.
- **Failure Modes & Mitigations:** Too-tight `max_output_tokens` truncates JSON before `{"label": ...}`; mitigate by emitting `label` first in JSON schema or placing reasoning inside API thinking tokens with `output_tokens >= 256` headroom.
- **Budget & Stop/Go:** `~$8.00` (`54 x 2` Carbon low/med runs + Neon sweep). **Go** to replace `runner.py:410, 477` hardcoded `"high"` defaults with `"medium"` (`"low"` for storyboard/frame scans) if `MEDIUM`/`LOW` matches or exceeds `HIGH` accuracy at `<= 30%` of the token cost.

#### `EXP-05`: Confidence-Gated Dispute Escalation & Ollama `"think": False` Unification
- **Hypothesis:** Running `gemini-4-hydrogen` (`LOW` thinking) or `gemini-4-neon` (`LOW` thinking) as Stage 1 and escalating to `Neon` (`MEDIUM` thinking) only when `confidence < 0.85` or `needs_review=True` matches `100%` of unconditional `Neon HIGH` accuracy on `scoreboard_v2` `calibration` while cutting match adjudication cost by `>= 45%`. Separately, adding `"think": False` to `OllamaLocalProvider.chat_json` cuts local M3 latency by `>= 25%` with zero accuracy loss.
- **Control vs. Treatment Arms:**
  - *Control:* Unconditional `Neon (HIGH)` (`runner.py:410, 477`) and `OllamaLocalProvider.chat_json` without `"think": False`.
  - *Treatment:* Confidence-gated cascade (`Hydrogen/Neon LOW` -> `Neon MEDIUM` when `confidence < 0.85` or `len(events) == 0`) and `OllamaLocalProvider.chat_json(..., think=False)`.
- **Dataset & Split Scope:** `scoreboard_v2` `calibration` (`N=73` matches) + `model_bench.py` 6 golden fixtures for Ollama latency check.
- **Zero-Leakage & Split Guards:** `enforce_split_discipline(..., split="calibration", tuning_mode=True)`; `assert_frame_leakage_free`.
- **Primary & Secondary Metrics:** Primary: Winner Acc, Event F1 (@5s), USD/match. Secondary: Escalation rate (`%` of calls routed to Stage 2), P50 latency.
- **Failure Modes & Mitigations:** Overconfident wrong Stage-1 predictions fail to trigger escalation; calibrate threshold on `calibration` ROC curve (targeting `>= 90%` recall on missed events).
- **Budget & Stop/Go:** `~$6.50` (`73` cal matches). **Go** if cost drops `>= 45%` with `<= 1.5%` Winner Acc / Event F1 delta vs unconditional `Neon`.

---

### Track 3 Experiments (Table 5 & Full-Match Temporal Scoring)

#### `EXP-06`: Ruleset Divergence Isolation (`--ruleset vicos_simplified` vs. `IBJJF v6.1`) on Table 5
- **Hypothesis:** Capturing one fresh `gemini-4-neon-agentic` raw `RawObservedEvent` stream on `92RnyAlqJtQ` and replaying that identical stream deterministically under both `IBJJFRefereeEngine` (`ibjjf` v6.1) and `--ruleset vicos_simplified` (awarding `+2` for turtle reversals and `+4` for hookless back control) reduces Table 5 MAE vs Judges (`26:23`) by `>= 1.5` points without altering vision calls, isolating ruleset strictness from vision under-recall. (Note: `/tmp/vicos_eval/table5_results.json` and `rollmetrics_table5_results.json` store aggregate counters only with zero raw event lists, so a fresh event capture is required before `$0.00` deterministic replay.)
- **Control vs. Treatment Arms:**
  - *Control:* `IBJJFRefereeEngine` (`ibjjf` v6.1, `26:10`, MAE `6.50` baseline; fresh capture replayed under `ibjjf`).
  - *Treatment:* `ViCoSSimplifiedEngine` (`--ruleset vicos_simplified` in `rules/base.py`, keeping production `IBJJFRefereeEngine` unchanged) replayed on the exact same captured `RawObservedEvent` list, plus one prompt-aligned `vicos_simplified` vision extraction pass.
- **Dataset & Split Scope:** ViCoS Table 5 (`92RnyAlqJtQ`, `325s`, Judges `26:23`).
- **Zero-Leakage & Split Guards:** 5-frame blackout verification (`max_luma <= 20.0`). Persist the captured `RawObservedEvent` JSON from the initial Neon pass (`~$0.21`), run `$0.00` deterministic ruleset replay (`ibjjf` vs `vicos_simplified`), then run one prompt-aligned pass (`~$0.21`).
- **Primary & Secondary Metrics:** Primary: Table 5 MAE vs Judges (`Red 26 : Blue 23`), Blue score recall (`10 -> target >= 14`). Secondary: Production `IBJJFRefereeEngine` regression test pass (`100%` of `STABILIZATION_EDGE_CASES`).
- **Failure Modes & Mitigations:** Conflating `vicos_simplified` with IBJJF production scoring; guard behind explicit `--ruleset` flag and separate Table 5 parity column.
- **Budget & Stop/Go:** `~$0.42` total (`~$0.21` raw-event capture + `$0.00` deterministic ruleset replay + `~$0.21` prompt-aligned Neon pass). **Go** to report dual Table 5 rows (Strict IBJJF v6.1 vs ViCoS Parity) in `RESULTS.md`.

#### `EXP-07`: Overlapping `35s` Sliding Windows + `enable_mat_crop=True` + Ordered Deduplication + `TemporalPositionSmoother`
- **Hypothesis:** Replacing single-pass `325s` video ingestion with overlapping `35s` sliding windows (`10s` overlap / `25s` stride, averaging `~21.7` chunks and up to `35` chunks on `scoreboard_v2` `calibration` where `mean_dur = 540.1s` and `max = 880.0s`), enabling `compute_mat_crop_box` (`enable_mat_crop=True`), deduplicating `(actor, kind)` within `4.0s` on the merged full-match timeline **before** `TemporalPositionSmoother` / `IBJJFRefereeEngine`, and smoothing via `smooth_scoring_events` + `TemporalPositionSmoother` closes the Table 5 Blue under-recall (`10 -> >= 18`, MAE `6.50 -> <= 3.50`) and increases `scoreboard_v2` `calibration` Event F1 (@5s) from `~26.9%` to `>= 42.0%`.
- **Control vs. Treatment Arms:**
  - *Control:* Whole-clip `score_masked_video_agentic` (`enable_mat_crop=False` on Table 5, no chunking, no `TemporalPositionSmoother`).
  - *Treatment A:* `35s` overlapping chunks (`25s` stride) + `enable_mat_crop=True` + pre-smoother `(actor, kind)` `4.0s` overlap deduplication on the merged timeline.
  - *Treatment B:* Treatment A + `TemporalPositionSmoother` & `smooth_scoring_events(merge_window_sec=2.0)` applied strictly after timeline merge & deduplication.
- **Dataset & Split Scope:** ViCoS Table 5 (`92RnyAlqJtQ`, `325s`, `13` chunks) + `scoreboard_v2` `calibration` high-tempo burst slice (`n=25` matches with `>= 3` events in `30s`, `mean_dur = 540.1s`).
- **Zero-Leakage & Split Guards:** Scoreboard blacked out in full-frame coordinates **before** `compute_mat_crop_box` (`masking.py:183`); `enforce_split_discipline(..., split="calibration", tuning_mode=True)`.
- **Primary & Secondary Metrics:** Primary: Table 5 MAE & Blue score; `scoreboard_v2` Event F1 (`@3s` and `@5s`, 95% bootstrap CI) & 6-counter MAE. Secondary: Deduplicated duplicate-event rate, USD/match (`target <= $0.55` for `Neon` chunked or `<= $0.25` with `Hydrogen` triage), P50 latency.
- **Failure Modes & Mitigations:** A `>= 3.0s` hold starting near `t=33s` is truncated to `<3.0s` in chunk 1 (`[0-35s]`) and reaches `>= 3.0s` in chunk 2 (`[25-60s]`); deduplicating `(actor, kind)` within `4.0s` on the merged full-match timeline **before** `TemporalPositionSmoother` and `IBJJFRefereeEngine` (preserving max `hold_duration_sec` and confidence) prevents truncated chunk-edge proposals from triggering premature advantage calls or `6.0s` cooldown blocks.
- **Budget & Stop/Go:** `~$16.00` (`Table 5 x 2` + `25` cal matches x `~22` chunks avg at `35s` window / `25s` stride). **Go** to wire chunking + pre-smoother deduplication + `TemporalPositionSmoother` into `runner.py` & `MatchAnalyzer` if Event F1 improves `>= +10` pts and Table 5 MAE drops `<= 4.0`.

---

### Track 4 Experiments (Cost-Accuracy Pareto & Small-Model Improvements)

#### `EXP-08`: Non-ViCoS Teacher Distillation & QLoRA SFT for `Gemma 4 E2B` and `Gemma 4 26B`
- **Hypothesis:** Fine-tuning `Gemma 4 E2B` (and `26B` via LoRA/SFT) on `~4,000` teacher-distilled (`Neon MEDIUM`) and OCR-verified keyframes/clips sourced strictly from clean non-overlapping `scoreboard_v2` `calibration` (`N=56` bouts after excluding the `17` `video_id`s shared with `scoreboard_v1` `heldout`) and non-eval IBJJF Match Encyclopedia bouts (zero `v1`/`v2` `heldout`, zero ViCoS) lifts local `Gemma 4 E2B` out of single-class collapse (`5.56% -> >= 45.0%` Table 4 zero-shot transfer; `2.5% -> >= 55.0%` `scoreboard_v2` storyboard winner acc) and raises `26B` from `27.22%` to `>= 60.0%` on Table 4 transfer.
- **Control vs. Treatment Arms:**
  - *Control:* Zero-shot `ollama/gemma4:e2b-it-q4_K_M` (`5.56%` Table 4, `2.5%` heldout storyboard) and zero-shot `gemma-4-26b-a4b-it` (`27.22%` Table 4, `55.0%` heldout winner / `10.12` MAE).
  - *Treatment A:* SFT/QLoRA on tight mat-cropped (`>=480px`) frames + structured 8-state canonical position & scoring JSON targets.
  - *Treatment B:* Treatment A + predicted-pose thin 2-person skeleton overlay (from `EXP-02` monocular pose estimator + `lock_athlete_identities`) + synthetic `IBJJFRefereeEngine` trajectory CoT traces.
- **Dataset & Split Scope:** Train strictly on the `N=56` `v1`-clean `scoreboard_v2` `calibration` bouts (excluding all `17` `video_id`s shared with `v1` `heldout`, or using unified `v1+v2` event-grouped zero-overlap splits) + non-eval encyclopedia matches. Validate via 5-fold event-grouped CV inside `calibration` (`N=56`) or an explicit `"dev"` split once added to `splits.py`/`schema.py`, then evaluate once on `scoreboard_v2` `heldout` (`N=166`) after the P0/P1 `139/166` OCR+human labeling gate completes, plus research-only ViCoS Table 4 `n=180` zero-shot cross-domain check.
- **Zero-Leakage & Split Guards:** Automated pre-training manifest check asserting `0` `v1`/`v2` `heldout_video_ids` (explicitly rejecting the `17` `v2_cal <-> v1_heldout` IDs) and `0` ViCoS (`CC BY-NC-SA 4.0`) paths/hashes (`CONTRIBUTING.md:41`); all frames pass `assert_frame_leakage_free`.
- **Primary & Secondary Metrics:** Primary: `scoreboard_v2` Winner Acc & MAE Pts (95% CI); ViCoS Table 4 out-of-domain Macro F1. Secondary: Local M3 `16 GB` memory footprint & tokens/sec, USD/100f.
- **Failure Modes & Mitigations:** Overfitting to FloGrappling camera angles and broadcast blackout-box silhouettes shared between `calibration` and `heldout`; mitigate by mixing diverse non-broadcast matside encyclopedia camera angles, jittering blackout-box positions and aspect ratios during SFT, applying uniform color jitter, and horizontal flipping (flipping `athlete_a`/`athlete_b` left/right labels consistently).
- **Budget & Stop/Go:** `~$18.00` teacher-labeling (`Neon` on encyclopedia/clean cal frames) + local/A100 QLoRA compute (`~$25`). **Go** to ship local Q4_K_M adapter if `E2B` exceeds `55%` winner accuracy / `<= 1.8` MAE pts at `$0.00` runtime cost.

#### `EXP-09`: Training-Free Small-Model Conditioning (`gemma4:e4b-it-q4_k_m`, Predicted Pose Skeleton, Structured CoT)
- **Hypothesis:** Switching local default from `gemma3:4b`/`e2b` to `gemma4:e4b-it-q4_k_m` (`ollama_local.py:31`) with `"think": False`, tight `>=480px` mat-dimmed ROI crop, and predicted-pose thin 2-person skeleton overlay (`EXP-02` monocular pose estimator + `lock_athlete_identities`) improves training-free local accuracy from `5.56%` to `>= 25.0%` on Table 4 (`n=180`) and lifts `gemma-4-26b-a4b-it` from `27.22%` to `>= 42.0%` (`$0.026`/100f), while benchmarking predicted-pose vs oracle-GT skeleton inputs.
- **Control vs. Treatment Arms:**
  - *Control:* Raw full-frame `ollama/gemma4:e2b` (`gemma3:4b` tag, `5.56%`) and raw `gemma-4-26b-a4b-it` (`27.22%`), plus oracle-GT skeleton upper bound on `ablation36`.
  - *Treatment:* `gemma4:e4b-it-q4_k_m` (local) and `gemma-4-26b-a4b-it` (cloud) with tight dimmed ROI + `YOLOv8-Pose`/`RTMPose` + `lock_athlete_identities` thin skeleton + 3-field compact spatial JSON (`top_athlete`, `leg_state`, `label`).
- **Dataset & Split Scope:** ViCoS Table 4 `n=180` + `ablation36` (`n=36` predicted vs oracle pose check) + `clips-v1` `calibration` (`n=50` clips).
- **Zero-Leakage & Split Guards:** External `/tmp/vicos_eval/` + `calibration` only.
- **Primary & Secondary Metrics:** Primary: Raw 18-class Acc, Macro F1, `clips-v1` Event Acc (95% Wilson CI), predicted-pose vs oracle-pose delta. Secondary: Apple M3 `16 GB` RAM usage & P50 latency (`target <= 3.0s`/frame including local pose inference).
- **Failure Modes & Mitigations:** JSON schema parse errors on smaller quantized models when CoT fields are added; mitigate via `parse_json_lenient` and keeping `num_predict <= 160`.
- **Budget & Stop/Go:** `$0.00` (local Ollama + local pose) + `~$0.15` (`26B` cloud). **Go** to update `config.py:43-44` default to `gemma4:e4b-it-q4_k_m` if M3 latency stays `<= 3.5s`/f and accuracy beats `e2b` by `>= +15` pts.

#### `EXP-10`: Hybrid Local-to-Cloud Two-Stage Cascade on the Unified Pareto Frontier
- **Hypothesis:** A two-stage cascade using local `Gemma 4 E4B` (or `Hydrogen LOW` at `$0.19`/100f) to filter static/neutral segments and routing only predicted transitions or low-confidence windows (`confidence < 0.85`) to `Neon MEDIUM` achieves within `<= 2.0%` of `Neon`'s standalone accuracy (`90%` winner / `0.80` MAE) at `<= 45%` of `Neon`'s per-match cost (`<= $0.095`/match vs `$0.208`/match).
- **Control vs. Treatment Arms:**
  - *Control:* Standalone `gemini-4-hydrogen-agentic` (`$0.0105`/match, `80.2%` winner) and standalone `gemini-4-neon-agentic` (`$0.2078`/match, `90.0%` winner).
  - *Treatment A:* Local `Gemma 4` motion/transition gate -> `Neon` chunks on active windows.
  - *Treatment B:* `Hydrogen` `45s` chunk triage -> `Neon MEDIUM` adjudication only on flagged scoring/dispute windows.
- **Dataset & Split Scope:** `scoreboard_v2` `calibration` (`N=73`) for escalation threshold selection; single locked run on `heldout` (`N=166`, `mean_dur = 463.9s`) post-freeze and after the `139/166` OCR+human GT labeling gate completes.
- **Zero-Leakage & Split Guards:** Strict `enforce_split_discipline` separation between `calibration` threshold sweep and `heldout` reporting; `assert_frame_leakage_free`.
- **Primary & Secondary Metrics:** Primary: Winner Acc, Event F1 (@5s), Points MAE, USD/match (95% CIs). Secondary: Cloud token reduction `%`, P50 wall latency.
- **Failure Modes & Mitigations:** Stage-1 false negatives silently drop true points before Stage-2 sees them; mitigate by escalating on visual kinetic energy spikes (`motion_acc` peaks) even when Stage-1 confidence is nominal.
- **Budget & Stop/Go:** `~$6.00` (`calibration`) + `~$17.00` (single locked `heldout` `N=166` cascade run). **Go** if Pareto-dominates both standalone `Hydrogen` and `Neon` in the `$0.05-$0.10`/match band.

---

### R2 Experiments (RollMetrics Eval v2, Zero-Leakage, and Human Ceiling)

#### `EXP-11`: `rollmetrics-clips-v1` Curation (`150` Clips) & Multi-Referee Human Ceiling (`Fleiss' kappa`)
- **Hypothesis:** Curating `150` `3-10s` masked clips (`rollmetrics-clips-v1`) scored blindly by `3` black-belt referees establishes a measurable human inter-rater ceiling (`Fleiss' kappa >= 0.70` overall, `>= 0.85` on `unanimous` clips vs `<= 0.50` on `3.0s` boundary/occlusion `disputed` clips) and eliminates the static-frame ambiguity seen in ViCoS `ablation36`.
- **Control vs. Treatment Arms:**
  - *Control:* ViCoS static single-frame labels (single annotator, no hold duration).
  - *Treatment:* `clips-v1` (`10` event classes, `(t_entry, t_stabilized, hold_duration_sec, athlete_id, ibjjf_points, ibjjf_advantage)`) evaluated with `Hydrogen`, `Neon`, and `3` human black belts via `scripts/referee_consensus_audit.py`.
- **Dataset & Split Scope:** `150` clips extracted from public `scoreboard_v2` `calibration`/`heldout` URLs (`50` calibration / `100` heldout, zero MP4s committed to Git), `100` clips audited by `3` referees.
- **Zero-Leakage & Split Guards:** Every extracted clip passes `assert_frame_leakage_free` (`max_luma <= 20.0`, `glyph_edge_density <= 0.001`); split inherits parent match `video_id` group so zero clip-to-match leakage occurs.
- **Primary & Secondary Metrics:** Primary: `Fleiss' kappa`, pairwise `Cohen's kappa`, model accuracy stratified by `unanimous` vs `disputed` slices (95% Wilson CI). Secondary: Mean stabilization error (`|pred_hold - gt_hold|`).
- **Failure Modes & Mitigations:** Ambiguous clip start/end cuts hide entry initiation; enforce `t_entry - 1.5s` pre-roll and `t_end + 1.0s` post-roll in `scripts/extract_eval_clips.py`.
- **Budget & Stop/Go:** `~$4.50` (`Hydrogen` + `Neon` baseline sweep across `150` clips) + internal coach annotation time. **Go** once `clips-v1` schema (`backend/rollmetrics/evals/clips_v1/schema.py`) and consensus audit pass CI.

#### `EXP-12`: `rollmetrics-scoreboard-v2` Harness Integration, `splits.py` Fix, GT Labeling Gate, `id_lock_eval`, and CI Leaderboard
- **Hypothesis:** Parameterizing `run_scoreboard_bench` for `scoreboard_v2` (`239 -> 250+` matches), fixing `splits.py:26, 52` `benchmark_id` hashing, unifying `v1+v2` splits (or adding an optional `"dev"` split in `splits.py`/`schema.py` with `0` `v1`/`v2` cross-`heldout` overlap), completing OCR + human-verified GT for the remaining `139/166` `heldout` matches, wiring `evaluate_athlete_id_lock` (`t=0 -> t=mid -> t=end`), and adding 95% Wilson/bootstrap CIs to `export_benchmark_leaderboard.py` eliminates hash-mismatch fragility and reveals statistically significant per-hard-slice performance gaps (`p < 0.05`) across `Hydrogen`, `Neon`, and `Gemma 4`.
- **Control vs. Treatment Arms:**
  - *Control:* Hardcoded `scoreboard_v1` runner (`runner.py:690`), hardcoded `"rollmetrics-scoreboard-v1"` hashes (`splits.py:26, 52`), partial `27/166` `v2` `heldout` OCR GT, point-estimate-only `LEADERBOARD.md`.
  - *Treatment:* Unified `v1`/`v2` runner with clean `calibration`/`dev`/`heldout` support (`0` `v1_heldout <-> v2_cal` overlap), parameterized `compute_splits_content_hash` & `build_deterministic_splits(..., benchmark_id=...)`, `166/166` verified `heldout` GT, `id_lock_eval` checkpoints, and hard-slice + 95% CI leaderboard generation + `scripts/plot_pareto_tufte.py`.
- **Dataset & Split Scope:** `knowledge_base/evals/scoreboard_v2/` (`239` matches: `73` cal / `166` heldout, `mean_dur = 487.2s`, expanding to `250+`) and `scoreboard_v1` (`122` bouts) for backward regression check.
- **Zero-Leakage & Split Guards:** Re-verify `splits_content_sha256` across both `v1` (`07c4febe...`) and `v2` (`24751185...` updated cleanly when `splits.py:26, 52` use `benchmark_id="rollmetrics-scoreboard-v2"`); `0` cross-split `video_id` overlap across `v1` and `v2` `heldout`; `100%` `assert_frame_leakage_free`; `166/166` OCR+human GT gate before `heldout` scoring.
- **Primary & Secondary Metrics:** Primary: Winner Acc, 6-counter Exact Match, Points/Adv/Pen MAE, Event F1 (`@3s`, `@5s`), `ID-Lock %`, all with 95% Wilson/bootstrap CIs across the 5 hard slices. Secondary: Apples-to-apples Cost/Match Pareto frontier.
- **Failure Modes & Mitigations:** Changing `splits.py:26, 52` invalidates existing `scoreboard_v2/splits.json` hash computed in `exporter.py:83-87`, and publishing `heldout` with only `27/166` OCR GT (`16.3%`) would evaluate against `gemini-4-hydrogen` auto-labels (`0/239` `ground_truth.winner`); regenerate `scoreboard_v2/splits.json` and `manifest.json` atomically in the same PR while keeping `v1` identical, and block `P2` publication until all `139/166` remaining `heldout` matches have OCR + human-verified GT.
- **Budget & Stop/Go:** `~$3.50` (`Hydrogen` `calibration` replay/eval) + `~$58.66` full `scoreboard_v2` baseline (`239` matches at `mean_dur = 487.2s`: `~$55.85` `Neon` [`~$36.94` on `166` `heldout` alone + `~$18.91` `cal`] + `~$2.81` `Hydrogen`), plus OCR+human verification passes on `139` `heldout` matches. **Go** to publish `benchmarks/scoreboard_v2/{README,LEADERBOARD}.md`.

#### `EXP-13`: Referee-Signal Leakage & Mat-Only Ablation (`ref_ablation.py` + `mask_referee_region`)
- **Hypothesis:** Masking or blurring the standing referee (`render_ref_ablated_clip` + `mask_referee_region`) and cutting off predictions after referee hand-raise (`evaluate_pre_signal_cutoff`, `lead_sec=1.5s`) reveals a statistically significant `ref_signal_dependency_gap >= 0.08` Event F1 on current uncropped `Hydrogen`/`Neon` prompts, which Track 1 + Track 3 conditioning (`enable_mat_crop=True` + `35s` windows + `TemporalPositionSmoother`) reduces to `<= 0.03`.
- **Control vs. Treatment Arms:**
  - *Control:* Full-mat masked video (`score_masked_video_agentic` baseline) evaluated on both full timeline and `pre_signal_event_f1` (`cutoff = t_ref_signal - 1.5s`).
  - *Treatment:* Referee-ablated MP4 (`render_ref_ablated_clip(mode="black")` and `mode="blur"`) + Track 1/3 mat-cropped sliding-window pipeline.
- **Dataset & Split Scope:** `scoreboard_v2` `calibration` (`n=30` matches containing `vision_metadata.referee_signals` in `annotations.jsonl`).
- **Zero-Leakage & Split Guards:** Dual masking (scoreboard blackout + referee blackout/blur); `calibration` split only (`tuning_mode=True`).
- **Primary & Secondary Metrics:** Primary: `ref_signal_dependency_gap` (`full_mat_event_f1 - pre_signal_event_f1`), Event F1 retention under `ref_ablated` (`black` / `blur`). Secondary: `detect_standing_referee_box` recall on `vision_metadata.referee_signals`.
- **Failure Modes & Mitigations:** Referee walking directly behind overlapping athletes causes false blackout over athletes; use `mode="blur"` (`boxblur=20:5`) as primary comparison alongside `mode="black"` and skip frames where referee box overlaps central athlete IoU `> 0.35`.
- **Budget & Stop/Go:** `~$7.00` (`30` cal matches x `2` arms). **Go** if `ref_signal_dependency_gap` drops to `<= 0.03` on the improved pipeline, confirming genuine grappling perception.

#### `EXP-14`: Automated Zero-Leakage, Split-Discipline, and Licensing Firewall CI Gate
- **Hypothesis:** Adding a fast deterministic CI gate (`pytest` + CLI check) covering `assert_frame_leakage_free` (`allow_codec_luma_floor=0.0` lossless PNG & `<= 20.0` H.264 MP4), `enforce_split_discipline` cross-split and cross-version (`v1 <-> v2`) `heldout_video_ids` checks, `scoreboard_v2` `splits.py:26, 52` `benchmark_id` hash integrity, `heldout` OCR/human GT completeness checks before leaderboard export, and `CC BY-NC-SA 4.0` ViCoS exclusion prevents 100% of synthetic leakage, split-hash drift, and non-commercial data-contamination regressions.
- **Control vs. Treatment Arms:**
  - *Control:* Current CI (tests `masking.py` and `splits.py` on synthetic/v1 fixtures; does not enforce `scoreboard_v2` manifest integrity, `v1`/`v2` cross-overlap checks, or training-manifest ViCoS firewall).
  - *Treatment:* Extended deterministic CI suite verifying `scoreboard_v1` + `scoreboard_v2` + `clips-v1` manifests, flagging the `17` `v2_cal <-> v1_heldout` `video_id`s in training exporters, testing `HoldoutContaminationError` ledger enforcement, and verifying `166/166` `v2` `heldout` GT coverage before `P2` export.
- **Dataset & Split Scope:** `knowledge_base/evals/scoreboard_v1/`, `scoreboard_v2/`, `clips_v1/` manifests and synthetic corrupted test fixtures (`max_luma=25.0`, shared `video_id`, ViCoS URI injection).
- **Zero-Leakage & Split Guards:** Self-testing invariant gate; `$0.00` API cost.
- **Primary & Secondary Metrics:** Primary: `100%` detection of injected leakage, cross-version split overlap, hash mismatch, unlabeled `heldout` export attempts, and ViCoS commercial export violations; CI runtime `<= 15s`.
- **Failure Modes & Mitigations:** Flaky `tesseract` OCR absence across CI containers; test both pure-NumPy pixel/edge-density gates (`max_luma`, `std`, `glyph_edge_density <= 0.001`) and mocked/installed `tesseract`.
- **Budget & Stop/Go:** `$0.00` (local CPU / GitHub Actions). **Go** unconditionally as P0 release blocker before any `EXP-08` or `EXP-12` execution.

---

## 6. Prioritized Roadmap & Milestone Gates (P0 / P1 / P2)

Linked directly to [docs/ISSUES_ARCHIVE.md](docs/ISSUES_ARCHIVE.md) (`#1` ADCC ruleset, `#2` ViCoS vision & ablation improvements, and `#4` RollMetrics Eval v2).

| Priority | Milestone & Target Files | Linked Experiments & Issues | Exit Gate Criteria |
| :---: | :--- | :--- | :--- |
| **P0** | **Telemetry, Pricing, Hash Integrity, GT Labeling Start & Firewall Gate**<br>- `backend/rollmetrics/evals/pricing.py` (add `gemini-4-carbon`)<br>- `backend/rollmetrics/providers/gemini_cloud.py` & `evals/scoreboard_bench/{runner.py,schema.py}` (decouple `runner.py:410, 477` `thinking_level`, preserve `thought_tokens` in `MatchPredictionRecord`, cap `max_output_tokens`)<br>- `backend/rollmetrics/providers/ollama_local.py` & `config.py` (`think=False`, `gemma4:e2b`/`e4b` default)<br>- `backend/rollmetrics/evals/scoreboard_bench/{splits.py,schema.py}` (dynamic `benchmark_id` hash at `splits.py:26, 52`, optional `dev` split, `v1 <-> v2` overlap firewall)<br>- CI zero-leakage & ViCoS firewall gate; launch `139/166` `v2` `heldout` OCR+human GT labeling | `EXP-04`, `EXP-05`, `EXP-14`<br>(GH `#2`, `#4` Phase 4) | - `Carbon` `LOW`/`MEDIUM` eliminates `15k-31k` mount spikes (`errors == 0`)<br>- `splits.py` validates `v1` and `v2` hashes cleanly and flags `v1`/`v2` `heldout` overlap<br>- Zero-leakage CI gate passes in `<= 15s` at `$0.00` |
| **P1** | **Vision Conditioning, Monocular Pose, Temporal Windows & Eval v2 Core**<br>- `backend/rollmetrics/video/tracking.py` (`VisionPreprocessConfig`: soft dimming, `>=480px` crop, `+/-0.10s` strip, concrete monocular 2-person pose estimator + `lock_athlete_identities` binder, hip-to-ankle zoom)<br>- `backend/rollmetrics/rules/temporal_smoother.py` & `video/analyzer.py` (deduplicate `(actor, kind)` within `4.0s` on merged timeline **before** `TemporalPositionSmoother` + `smooth_scoring_events`)<br>- `backend/rollmetrics/evals/scoreboard_bench/runner.py` (`35s` overlapping chunks, `enable_mat_crop=True`, `dataset_version="scoreboard_v2"`, `ref_ablation.py`, `id_lock_eval.py`)<br>- `backend/rollmetrics/rules/base.py` (`--ruleset vicos_simplified` research parity)<br>- `backend/rollmetrics/evals/clips_v1/schema.py`, `scripts/extract_eval_clips.py`, `scripts/referee_consensus_audit.py`<br>- Complete `166/166` `scoreboard_v2` `heldout` OCR + human-verified GT labels | `EXP-01`, `EXP-02`, `EXP-03`, `EXP-06`, `EXP-07`, `EXP-11`, `EXP-12`, `EXP-13`<br>(GH `#2`, `#4` Phases 1-4) | - Predicted-pose skeleton reaches `>= 88.9%` agg-guard on `ablation36`; `Neon` Table 4 `n=180` reaches `>= 90.0%` raw (`0` timeouts) and `half_guard1/2 >= 65%`<br>- Table 5 MAE drops `<= 4.0` (with dual IBJJF / ViCoS parity table)<br>- `scoreboard_v2` Event F1 `@5s >= 42.0%` on `cal`, `ref_signal_dependency_gap <= 0.03`<br>- `clips-v1` (`150` clips) + `Fleiss' kappa` published; `166/166` `v2` `heldout` GT verified |
| **P2** | **Non-ViCoS Distillation, Hybrid Cascade & Open Eval v2 Release**<br>- `backend/rollmetrics/encyclopedia/` -> SFT/QLoRA exporter (`N=56` clean `v2` `calibration` excluding `17` `v1`-`heldout` `video_id`s + encyclopedia only; jittered blackout boxes & non-broadcast angles)<br>- Local `Gemma 4 E2B/E4B` & `26B` fine-tuned weights / LoRA adapters<br>- Hybrid local-to-cloud cascade router (`providers/factory.py` / `video/analyzer.py`)<br>- `scripts/export_benchmark_leaderboard.py` (95% CIs + hard slices), `scripts/plot_pareto_tufte.py`, `benchmarks/scoreboard_v2/{README,LEADERBOARD}.md` | `EXP-08`, `EXP-09`, `EXP-10`, `EXP-12`<br>(Archive `#4` Phases 4-5) | - Fine-tuned local `Gemma 4` achieves `>= 55%` winner acc / `<= 1.8` MAE at `$0.00`/match<br>- Hybrid cascade beats standalone `Hydrogen` & `Neon` in `$0.05-$0.10`/match Pareto band<br>- Single locked `scoreboard_v2` `heldout` (`N=166`, `166/166` verified GT, `~$58.66` full-`v2` Neon+Hydrogen budget) leaderboard published with 95% Wilson/bootstrap CIs |

---

## 7. Archived Design Specifications & CI/CD Workflow Summary

All historical engineering discussions are preserved verbatim in [docs/ISSUES_ARCHIVE.md](docs/ISSUES_ARCHIVE.md):

1. **Switchable ADCC Ruleset (Archive `#1`):** Dual-ruleset architecture supporting both IBJJF v6.1 and ADCC No-Gi (`RulesetEngine` protocol in `backend/rollmetrics/rules/base.py`, ADCC `ADCCRefereeEngine` handling non-scoring first half, `-1` guard-pull penalties in points period, `2`/`4` takedowns, `3` pass/back/knee-on-belly, `2` sweep/mount, `4` clean sweep, and overtime scoring).
2. **Related Work, ViCoS 2022 Reproduction & 7-Idea Vision Ablation (Archive `#2`, Comments 1-9):** Full competitive landscape survey, ViCoS Table 4/Table 5 reproduction logs, model scaling ladder (`Ollama Gemma 4 E2B` -> `Gemma 4 26B` -> `Hydrogen` -> `Neon` -> `Carbon`), thinking-budget diagnostics, and 7-idea ablation study results.
3. **RollMetrics Eval v2 Design Spec (Archive `#4`):** 3-tier benchmark pyramid (`clips-v1`, `scoreboard-v2`, multi-referee `Fleiss' kappa` + 5 hard-slice stress tests) and 5-phase implementation schedule.
4. **CI/CD & Automated Verification Workflows (`.github/workflows/`):**
   - `ci.yml`: PII/secret hygiene gate, Ruff backend lint, full backend pytest with line and critical-module branch coverage gates, landing media contract audit (`scripts/audit_media_contracts.py`), Knowledge Base `v0.1.0` evals, `scoreboard-v1` benchmark replay, frontend Vitest coverage + Vite build, and multi-stage Docker Playwright E2E smoke test.
   - `deploy.yml`: Workload Identity Federation GCP auth, Artifact Registry Docker build/push, Cloud Run deployment (`rollmetrics`, `us-central1`, `4Gi`/`2 vCPU`, Resend transactional email `noreply@rollmetrics.ca`), and post-deploy `/api/health` + auth-gate verification.
   - `nightly.yml`: Scheduled canary media and benchmark regression checks.
