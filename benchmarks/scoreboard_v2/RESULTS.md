# RollMetrics `scoreboard_v2` Benchmark & Referee-Leakage Study

## 1. Benchmark Design & Human-Verified Gold `heldout` (`n = 25`)

`rollmetrics-scoreboard-v2` evaluates blind IBJJF match scoring across real World Championship, Pan Championship, IBJJF Crown, and colored-belt bouts stored in a private GCS vault (`gs://rollmetrics-ibjjf-vault`, `34.78 GiB`, `261` processed matches from a `1,306`-match SQLite + FTS5 catalog):

- **Strict Split Hygiene**: Deterministic event/video-grouped `calibration` (`54` OCR-labeled matches) and `heldout` (`25` human-verified Gold matches) splits verified by SHA256 (`splits.json`), with **0** cross-split `video_id` overlap.
- **100% Human-Verified Gold `heldout` (`n = 25`)**: Every `heldout` bout was visually audited at `:00` regulation end plus the post-bout referee hand-raise (`labeler_id = "gold_human_verified_v2"`):
  - Fixed a `:58` sub-minute clock parser bug that previously truncated the final 60 seconds of FloGrappling bouts (recovering late sweeps and two 4th-penalty stalling disqualifications).
  - Excluded 2 submission-only No-Gi Grand Prix bouts that had no points scoreboard.
  - Added the `ibjjf_crown_bottom_left` mask preset for 3 IBJJF Crown bouts and explicit Green/Yellow competition belt anchors for same-color Gi bouts.
- **Zero-Leakage Gate**: Every clip enforces a `100%` zero-pixel interior luma check across scoreboard bars, walkout cards (`active_until_sec = 20.0`), and watermarks before inference.

![Blind IBJJF Tournament Scoring Error](tufte_gold_heldout_accuracy.png)

---

## 2. Gold `heldout` Leaderboard (`n = 25`, plus Paired `n = 15` Subset)

| Architecture | Split Size | Winner Acc | Exact Final Points | Points MAE | Event F1 | ID Swaps | Cost / Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ollama/gemma3:4b` (`Local Gemma 4 E2B`, Storyboard) | `25` (`15`) | `36.0%` (`33.3%`) | `6/25` `24.0%` (`26.7%`) | `1.72` (`1.70`) | `0.000` | `0` | `$0.0000` |
| `Hybrid Motion-Pause` (`Hydrogen` Chunks + `Neon` Verifier) | `25` (`15`) | `56.0%` (`60.0%`) | `9/25` `36.0%` (`40.0%`) | `1.48` (`1.07`) | `0.098` | `1` (`4%`) | `$0.0873` |
| `gemini-4-neon` (`Whole-Video`, `id_locked_v2 + dedupe_8s`) | `25` (`15`) | `48.0%` (`53.3%`) | `11/25` `44.0%` (`46.7%`) | `1.28` (`0.90`) | `0.188` | `2` (`8%`) | `$0.0770` |
| `gemini-4-hydrogen` (`Whole-Video`, `id_locked_v2 + dedupe_8s`) | `25` (`15`) | **`68.0%`** (`66.7%`) | `11/25` `44.0%` (`46.7%`) | `0.92` (`0.80`) | `0.158` | `1` (`4%`) | **`$0.0088`** |
| **`Neon Motion-Pause M-E` (64s Windows + 2/3/4-pt `Neon` Verifier)** | `15`* | **`66.7%`** | **`9/15` (`60.0%`)** | **`0.73`** | **`0.218`** | **`0` (`0%`)** | `$0.3603` |

*\*Parentheses show exact paired metrics on the same 15 `heldout` bouts completed by `Neon Motion-Pause M-E` before reaching the AI Studio project monthly spend cap.*

---

## 3. Referee-Visible vs. Referee-Masked & Matside Transfer

![Winner Accuracy With vs. Without the Referee](tufte_ref_visible_vs_masked.png)

| Study Regime | Footage | Referee State | Matches | Winner Acc | Points MAE | Cost / Match |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `Hydrogen Whole-Video` (`id_locked_v2`) | Broadcast (Scoreboard Masked) | **Referee Visible** | `25` | `68.0%` (`17/25`) | `0.92` | `$0.0088` |
| `Hydrogen Whole-Video` (`grappling_only`) | Broadcast (Scoreboard Masked) | **Referee Masked** | `25` | `60.0%` (`15/25`) | `1.54` | `$0.0088` |
| **`Neon Motion-Pause M-E` (`grappling_only`)** | **`@ibjjf` HD Matside (No Scoreboard, `5 A / 5 B`)** | **Referee Masked + Pre-Raise Trim** | **`10`** | **`90.0%` (`9/10`)** | N/A (No Board) | `$0.3302` |

---

## 4. Calibration Split Ablations (`n = 12`, Tuning Split)

All prompt engineering, 8-second duplicate cooldowns, and referee-masking checks were developed on `calibration` (`tuning_mode = True`):

| Configuration | Split | Matches | Winner Acc | Exact Points | Points MAE | Event F1 | Pre-Signal F1 | Cost / Match |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ollama/gemma3:4b` (`standard_ref_aware`) | calibration | `12` | `25.0%` | `3/12` (`25%`) | `1.92` | `0.000` | `0.083` | `$0.0000` |
| `gemini-4-hydrogen` (`standard_ref_aware`) | calibration | `12` | `66.7%` | `5/12` (`42%`) | `1.17` | `0.222` | `0.017` | `$0.0085` |
| `gemini-4-hydrogen` (`ref_masked` ablation) | calibration | `10` | `80.0%` | `6/10` (`60%`) | `0.80` | `0.305` | `0.194` | `$0.0081` |
| `gemini-4-hydrogen` (`id_locked_v2 + dedupe_8s`) | calibration | `12` | `83.3%` | `8/12` (`67%`) | `0.58` | `0.312` | `0.122` | `$0.0084` |
| `gemini-4-neon` (`id_locked_v2`) | calibration | `12` | `83.3%` | `9/12` (`75%`) | `0.62` | `0.354` | `0.233` | `$0.0701` |
