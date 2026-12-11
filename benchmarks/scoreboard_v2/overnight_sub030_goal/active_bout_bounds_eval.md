# Active-Bout Boundary Detector Evaluation (Cal v2.4 216)

Generated UTC: `2026-12-11T05:18:13.996370+00:00`

## 1. Scan Coverage, Spend, and Zero-Leakage Audit
- **Dataset**: Cal v2.4 (216 matches strictly inside train_cal, zero Dec10 heldout)
- **Matches Scanned**: `216/216` (100% masked video, temp MP4s purged in `finally:`)
- **Total Frames Scanned**: `5643` (`gemini-decision-1`, `resolution=low`, `$0.10 / 1M` input tokens)
- **Exact API Spend**: **`$0.3494`** (`3,494,028` input tokens; hard cap `$0.60`)
- **Detected Bout Boundaries**: `133` matches trimmed (`111` pre-bout start trims, `53` post-bout end trims; `8192.0s` / `56028.0s` = **`14.6%`** non-bout dead time removed); `0` matches had M1-Direct events outside `[t_bout_start, t_bout_end]`.

## 2. Impact on Wave 2b M1-Direct (12-Fold LOVO & 4-Fold LOFO)

| System & Protocol | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | Delta MAE | Wins / Regs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1-Direct Baseline (12-Fold LOVO) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | 0.0000 | - |
| **M1-Direct + Bout Bounds (12-Fold LOVO)** | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **+0.0000** | 0 / 0 |
| M1-Direct Baseline (4-Fold LOFO) | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | 0.0000 | - |
| **M1-Direct + Bout Bounds (4-Fold LOFO)** | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **+0.0000** | 0 / 0 |

## 3. Matches With Trimmed M1-Direct Events (LOVO)

| Delta Err | Match ID | Bounds [start, end] / Dur | Reason | GT | Before | After | Dropped Events |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | `(none: 100% of M1-Direct events occurred strictly inside detected [t_bout_start, t_bout_end])` | - | - | - | - | - | - |

## 4. Top Dead-Time Trims (Non-Bout Lead-In & Post-Ceremony Seconds Removed)

| Trimmed (s) | Match ID | Active Window [start, end] / Dur | Start / End Reason |
| ---: | --- | --- | --- |
| 551.0s | `fac_cbjj_hud_KferX2roQCo_16090` | `[282.0, 371.0]` / 640s | `pre_bout_empty_mat_gap` / `post_bout_empty_mat_gap` |
| 302.0s | `fac_cbjj_hud_KferX2roQCo_13766` | `[302.0, 556.0]` / 556s | `pre_bout_empty_mat_gap` / `full_clip` |
| 270.0s | `fac_ibjjf_hud_xrGlt61mQpU_03152` | `[270.0, 672.0]` / 672s | `pre_bout_empty_mat_gap` / `full_clip` |
| 214.0s | `fac_cbjj_hud_KferX2roQCo_00854` | `[214.0, 550.0]` / 550s | `pre_bout_empty_mat_gap` / `full_clip` |
| 198.0s | `fac_cbjj_hud_KferX2roQCo_09136` | `[198.0, 476.0]` / 476s | `pre_bout_empty_mat_gap` / `full_clip` |
| 195.0s | `fac_ibjjf_hud_1TXZKaNWtHE_12154` | `[195.0, 526.0]` / 526s | `pre_bout_empty_mat_gap` / `full_clip` |
| 166.0s | `fac_ibjjf_hud__M8m2YiHlGw_12104` | `[166.0, 436.0]` / 436s | `pre_bout_empty_mat_gap` / `full_clip` |
| 164.0s | `fac_smoothcomp_sauev_EMwRvVZX3Vg_13272` | `[142.0, 362.0]` / 384s | `pre_bout_empty_mat_gap` / `post_bout_winner_hand_raise` |
| 162.0s | `fac_ibjjf_hud_xrGlt61mQpU_06332` | `[150.0, 426.0]` / 438s | `pre_bout_empty_mat_gap` / `post_bout_winner_hand_raise` |
| 158.0s | `fac_cbjj_hud_KferX2roQCo_18560` | `[158.0, 560.0]` / 560s | `pre_bout_empty_mat_gap` / `full_clip` |
| 154.5s | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `[150.0, 321.5]` / 326s | `pre_bout_empty_mat_gap` / `post_bout_winner_hand_raise` |
| 132.0s | `fac_cbjj_hud_KferX2roQCo_19220` | `[132.0, 514.0]` / 514s | `pre_bout_empty_mat_gap` / `full_clip` |
| 122.0s | `fac_cbjj_hud_KferX2roQCo_11888` | `[122.0, 274.0]` / 274s | `pre_bout_empty_mat_gap` / `full_clip` |
| 118.0s | `fac_cbjj_hud_KferX2roQCo_17340` | `[118.0, 662.0]` / 662s | `pre_bout_empty_mat_gap` / `full_clip` |
| 118.0s | `fac_ibjjf_hud_1TXZKaNWtHE_06754` | `[118.0, 390.0]` / 390s | `pre_bout_winner_hand_raise` / `full_clip` |
