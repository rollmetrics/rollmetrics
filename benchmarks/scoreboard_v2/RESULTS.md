# RollMetrics `scoreboard_v2` Benchmark & Referee-Leakage Study

## 1. Benchmark Design & Human-Verified Gold `heldout` (`n = 25`)

`rollmetrics-scoreboard-v2` evaluates blind IBJJF match scoring across real World Championship, Pan Championship, IBJJF Crown, and colored-belt bouts stored in a private GCS vault (`gs://rollmetrics-ibjjf-vault`, `34.78 GiB`, `261` processed matches from a `1,306`-match SQLite + FTS5 catalog):

- **Strict Split Hygiene**: Deterministic event/video-grouped `calibration` (`53` OCR-labeled matches, including `15` human-verified Gold `calibration` bouts) and `heldout` (`25` human-verified Gold matches) splits verified by SHA256 (`splits.json`), with **0** cross-split `video_id` overlap.
- **100% Human-Verified Gold `heldout` (`n = 25`)**: Every `heldout` bout was visually audited at `:00` regulation end plus the post-bout referee hand-raise (`labeler_id = "gold_human_verified_v2"`):
  - Fixed a `:58` sub-minute clock parser bug that previously truncated the final 60 seconds of FloGrappling bouts (recovering late sweeps and two 4th-penalty stalling disqualifications).
  - Excluded 2 submission-only No-Gi Grand Prix bouts that had no points scoreboard.
  - Added the `ibjjf_crown_bottom_left` mask preset for 3 IBJJF Crown bouts and explicit Green/Yellow competition belt anchors for same-color Gi bouts.
- **Zero-Leakage Gate**: Every clip enforces a `100%` zero-pixel interior luma check across scoreboard bars, walkout cards (`active_until_sec = 20.0`), and watermarks before inference.

![Blind IBJJF Tournament Scoring Error](tufte_gold_heldout_accuracy.png)

---

## 2. Complete Gold `heldout` Leaderboard (`n = 25/25`, Zero Errors)

| Architecture | Split Size | Winner Acc | Exact Final Points | Points MAE | Event F1 | ID Swaps | Cost / Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ollama/gemma3:4b` (`Local Gemma 4 E2B`, Storyboard) | `25` | `36.0%` (`9/25`) | `6/25` (`24.0%`) | `1.72` | `0.000` | `0` (`0%`) | `$0.0000` |
| `Hybrid Motion-Pause` (`Hydrogen` Chunks + `Neon` Verifier) | `25` | `56.0%` (`14/25`) | `9/25` (`36.0%`) | `1.48` | `0.098` | `1` (`4%`) | `$0.0873` |
| `gemini-4-neon` (`Whole-Video`, `id_locked_v2 + dedupe_8s`) | `25` | `48.0%` (`12/25`) | `11/25` (`44.0%`) | `1.28` | `0.188` | `2` (`8%`) | `$0.0770` |
| `Neon Motion-Pause M-E` (64s Windows + 2/3/4-pt `Neon` Verifier) | `25` | `64.0%` (`16/25`) | **`12/25` (`48.0%`)** | `1.22` | `0.160` | `1` (`4%`) | `$0.4084` |
| **`gemini-4-hydrogen` (`Whole-Video`, `id_locked_v2 + dedupe_8s`)** | **`25`** | `68.0%` (`17/25`) | `11/25` (`44.0%`) | **`0.92`** | `0.158` | `1` (`4%`) | **`$0.0088`** |
| **`Consensus Global-VAR` (`Neon + Hydrogen` + `540p` Video VAR)** | **`25`** | **`72.0%` (`18/25`)** | **`12/25` (`48.0%`)** | `0.98` | **`0.217`** | `3` (`12%`) | `$0.1974` |

---

## 3. Referee-Visible vs. Referee-Masked & Matside Transfer (`n = 25` + `n = 10`)

![Winner Accuracy With vs. Without the Referee](tufte_ref_visible_vs_masked.png)

| Study Regime | Footage | Referee State | Matches | Winner Acc | Exact Points | Points MAE | Event F1 | Cost / Match |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hydrogen Whole-Video` (`id_locked_v2`) | Broadcast (Scoreboard Masked) | **Referee Visible** | `25` | `68.0%` (`17/25`) | `11/25` (`44.0%`) | **`0.92`** | `0.158` | `$0.0088` |
| `Hydrogen Whole-Video` (`grappling_only`) | Broadcast (Scoreboard Masked) | **Referee Masked** | `25` | `60.0%` (`15/25`) | `7/25` (`28.0%`) | `1.54` | `0.088` | `$0.0088` |
| `Neon Motion-Pause M-E` (`id_locked_v2`) | Broadcast (Scoreboard Masked) | **Referee Visible** | `25` | `64.0%` (`16/25`) | **`12/25` (`48.0%`)** | `1.22` | `0.160` | `$0.4084` |
| `Neon Motion-Pause M-E` (`grappling_only`) | Broadcast (Scoreboard Masked) | **Referee Masked** | `25` | `56.0%` (`14/25`) | `4/25` (`16.0%`) | `2.74` | `0.065` | `$0.4492` |
| **`Consensus Global-VAR` (`id_locked_v2`)** | Broadcast (Scoreboard Masked) | **Referee Visible** | **`25`** | **`72.0%` (`18/25`)** | **`12/25` (`48.0%`)** | `0.98` | **`0.217`** | `$0.1974` |
| **`Consensus Global-VAR` (`grappling_only`, `gblur`)** | Broadcast (Scoreboard Masked) | **Referee Masked** | **`25`** | **`72.0%` (`18/25`)** | `9/25` (`36.0%`) | `1.36` | **`0.208`** | `$0.1807` |
| **`Neon Motion-Pause M-E` (`grappling_only`)** | **`@ibjjf` HD Matside (No Scoreboard, `5 A / 5 B`)** | **Referee Masked + Pre-Raise Trim** | **`10`** | **`90.0%` (`9/10`)** | N/A (No Board) | N/A | N/A | `$0.3302` |

---

## 4. Gold Calibration Split Ablations (`n = 15`, Tuning Split)

All architectural ablations, asymmetric 2-model consensus rules, 20-second stalling-clock deduplication, and upper-band Gaussian referee blurring (`gblur=sigma=22`, `y1 <= 0.48`) were developed strictly on `calibration` (`tuning_mode = True`):

| Configuration | Split | Matches | Winner Acc | Exact Points | Points MAE | Event F1 | ID Swaps | Cost / Match |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `gemini-4-hydrogen` (`Whole-Video`, `id_locked_v2 + dedupe_8s`) | calibration | `15` | `73.3%` (`11/15`) | `6/15` (`40.0%`) | `1.33` | `0.218` | `2` | `$0.0086` |
| `Global-VAR v1` (`Neon + Hydrogen` + Video VAR, pre-consensus) | calibration | `15` | `73.3%` (`11/15`) | `7/15` (`46.7%`) | `1.03` | `0.348` | `2` | `$0.2173` |
| **`Consensus Global-VAR` (`Ref-Masked gblur`, `grappling_only`)** | **calibration** | **`15`** | **`93.3%` (`14/15`)** | `6/15` (`40.0%`) | `1.00` | `0.312` | **`0`** | `$0.2314` |
| **`Consensus Global-VAR` (`Ref-Visible`, `id_locked_v2`)** | **calibration** | **`15`** | **`93.3%` (`14/15`)** | **`10/15` (`66.7%`)** | **`0.63`** | **`0.339`** | **`0`** | `$0.2497` |
