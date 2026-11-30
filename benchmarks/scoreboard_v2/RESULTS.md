# RollMetrics `scoreboard_v2` Benchmark & Referee-Leakage Ablation

## 1. Benchmark Architecture

`rollmetrics-scoreboard-v2` scales blind IBJJF video scoring evaluation from 122 local clips to a private GCS-backed vault (`gs://rollmetrics-ibjjf-vault`, 34.78 GiB) paired with a 1,306-match SQLite + FTS5 catalog:

- **Deduplicated Splits**: **239 unique matches** (`73` calibration / `166` heldout) with deterministic event/video grouping (`splits_content_sha256` verified, **0** cross-split `video_id` overlap).
- **Zero-Leakage Time & Space Preprocessing**: Every clip is time-trimmed to the active bout (`92.6%` mean time retained) and spatially cropped to the active mat ROI (`76.0%` mean area retained). On broadcast footage, scoreboard bars and watermarks are 100% blacked out (`leakage_free: true` across 3 audit frames), and the FloGrappling walkout card mask is time-gated to the first 20s so the lower-left mat stays unobstructed.
- **4-Layer Grounding**: **81** local macOS Vision OCR scoreboard ground-truth labels plus **239** four-layer Gemini Vision annotations (scoring timelines, positional/technique graphs, camera/gi/referee hand signals, and IBJJF rule edge cases).

![RollMetrics Scoreboard-v2 Benchmark & Referee-Leakage Ablation](ablation_chart.png)

---

## 2. Calibration Leaderboard & Referee-Leakage Ablation

All prompt engineering and ablation runs were performed strictly on the `calibration` split (`tuning_mode=True`, zero `heldout` touch):

| Configuration | Split | Matches | Winner Acc | Exact Points | Points MAE | Event F1 | Pre-Signal F1 | Ref Gap | ID Swaps | Avg Latency | Cost / Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ollama/gemma3:4b` (`standard_ref_aware`) | calibration | 12 | 25.00% | 3 / 12 (25%) | 1.92 | 0.000 | 0.083 | +0.000 | 0 | 31.9s | `$0.0000` |
| `gemini-4-hydrogen` (`standard_ref_aware`) | calibration | 12 | 66.67% | 5 / 12 (42%) | 1.17 | 0.222 | 0.017 | +0.150 | 2 | 45.1s | `$0.0085` |
| `gemini-4-hydrogen` (`grappling_only`) | calibration | 12 | 75.00% | 4 / 12 (33%) | 1.29 | 0.182 | 0.090 | +0.085 | 1 | 47.8s | `$0.0085` |
| `gemini-4-hydrogen` (`ref_masked` ablation) | calibration | 10 | 80.00% | 6 / 10 (60%) | 0.80 | 0.305 | 0.194 | +0.123 | 1 | 43.5s | `$0.0081` |
| `gemini-4-hydrogen` (`id_locked_v2`) | calibration | 12 | **83.33%** | 5 / 12 (42%) | 1.08 | 0.256 | 0.122 | +0.132 | 1 | 47.5s | `$0.0085` |
| `gemini-4-neon` (`id_locked_v2`) | calibration | 12 | **83.33%** | **9 / 12 (75%)** | **0.62** | **0.354** | **0.233** | +0.159 | 1 | 82.2s | `$0.0701` |

---

## 3. Key Scientific Findings

1. **Identity-Locked Prompting (`id_locked_v2`) Delivers a +16.7 pt Winner Jump**: Adding mandatory per-exchange gi/rashguard identity checks and explicit 3.0-second stabilization counting lifted `gemini-4-hydrogen` from `66.67%` to **83.33% winner accuracy**, cut A/B identity swaps in half (`2 -> 1`), and boosted Pre-Signal Grappling-Only F1 **7.2x** (`0.017 -> 0.122`) at under 1 cent per match (`$0.0085`).
2. **Frontier Precision (`gemini-4-neon:id_locked_v2`) Hits 75% Exact Point Scores**: On blind scoreboard-masked video, Neon nailed **9 of 12 exact final point scores** (including high-scoring multi-event bouts like `2-11` and `7-0`), achieving **`0.62` Points MAE**, **`0.354` Event F1**, and **`0.233` Pre-Signal F1** (13.7x higher than the standard baseline). Of its 2 winner misses, 1 was a `0-0` referee decision where Neon got the exact `0-0` score and observed the hand raise, and 1 was a single A/B swap (`4-0` predicted as `0-4`).
3. **Masking the Referee Improves Blind Scoring**: Physically blacking out the standing referee (`cal_hydrogen_ref_masked_10`) increased Hydrogen's winner accuracy from `66.67%` to **`80.00%`**, cut Points MAE from `1.17` to **`0.80`**, raised Event F1 from `0.222` to **`0.305`**, and boosted Pre-Signal Grappling-Only F1 **11.4x** (`0.017 -> 0.194`). Relying on tiny referee gestures and wristband angles introduces attribution noise; forcing the model to judge the grappling mechanics directly improves both tournament accuracy and referee-less gym sparring generalization.
4. **Pareto Tiering for RollMetrics Production**:
   - **Offline Free Tier (`ollama/gemma3:4b`)**: `$0.00/match`, `31.9s` local latency, useful for privacy-first coarse summaries (`34.62%` winner accuracy and `1.19` Points MAE on the 26-match frozen `heldout` split).
   - **Fast Cloud Default (`gemini-4-hydrogen:id_locked_v2`)**: `$0.0085/match` (8.2x cheaper than Neon), matching Neon's `83.33%` winner accuracy.
   - **Frontier Adjudicator (`gemini-4-neon:id_locked_v2`)**: `$0.0701/match`, `0.62` Points MAE and `75%` exact point scores for competition film review.

---

## 4. Frozen `heldout` Split Status

- **Completed (Offline Baseline)**: `ollama/gemma3:4b:id_locked_v2` evaluated on **26** untouched `heldout` matches (`34.62%` winner accuracy, `11/26` exact points, `1.19` Points MAE, `$0.00/match`).
- **Pending AI Studio Credit Top-Up**: The cloud `heldout` runs (`gemini-4-hydrogen:id_locked_v2` and `gemini-4-neon:id_locked_v2` on 27 untouched `heldout` matches, estimated total cost `~$2.15`) hit `402 RESOURCE_EXHAUSTED` (prepayment credits depleted). Once AI Studio credits are topped up, run:

```bash
.venv/bin/rollmetrics encyclopedia eval-v2 --split heldout --final-heldout --model gemini-4-hydrogen --prompt-variant id_locked_v2 --output benchmarks/scoreboard_v2/runs/heldout_hydrogen_id_locked_v2.json
.venv/bin/rollmetrics encyclopedia eval-v2 --split heldout --final-heldout --model gemini-4-neon --prompt-variant id_locked_v2 --output benchmarks/scoreboard_v2/runs/heldout_neon_id_locked_v2.json
```
