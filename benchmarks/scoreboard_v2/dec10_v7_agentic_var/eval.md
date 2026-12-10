# Dec10 v7 Agentic High-FPS (5 fps) + High-Thinking Referee-Zoom VAR Benchmark (Cal v2.4 216)

Generated UTC: `2026-12-10T21:15:32.340909+00:00`

## API Verification, Spend & Zero-Leakage Audit
- **API sampling verification**: `processing={"fps": 5, "content_layers": ["frames"]}`, `resolution="medium"`, `thinking_level="high"` on `gemini-4-neon` (mean `92.0` input tokens/frame across `12,582` 5fps composite frames, proving native 5fps sampling vs 1fps default).
- **Matches cached**: `41` (strictly `Cal v2.4`, zero heldout access, cache kept out of public git).
- **Total High-FPS VAR spend**: **$6.7075** (`pricing.py` $1.50/$10.00) / **$10.9294** conservative (hard cap `$10.00`).
- **Mean cost / latency per match**: `$0.1636` (`$0.2666` cons.), mean latency `121.5s`.
- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), locked Athlete A/B attire identity, temp MP4s and Gemini Files deleted in `finally:`, zero Dec10 heldout access.

## Head-to-Head Progression Table (All 216 Clean Cal v2.4 Matches)

| System | Escalated | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE | `720p` MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure CV v5 ($0) | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 27 | 99.2% | **4.147** | 0.870 |
| Pure CV v6.2 ($0) | 0.0% (0) | $0.0000 ($0.0000) | **0.8866** | 0.9005 | 0.00 | 1.00 | 2.50 | 3.50 | 51.9% | 76.4% | 88.0% | 26 | 99.2% | **3.706** | 0.935 |
| `d6a7da4` Tier-3 Carbon (15% esc) | 0.0% (0) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 11 | 99.3% | **2.735** | 0.519 |
| `9762554` Tier-4 2fps Chunked VAR (record) | 19.9% (43) | $0.0871 ($0.1334) | **0.5579** | 0.5671 | 0.00 | 1.00 | 2.00 | 2.12 | 66.2% | 81.0% | 94.9% | 11 | 99.3% | **2.324** | 0.448 |
| **5fps Ref-Zoom VAR replacing 2fps (on T3) (LOVO 20%)** | 19.0% (41) | $0.0881 ($0.1378) | **0.5856** | 0.5949 | 0.00 | 1.00 | 2.00 | 2.12 | 65.3% | 81.0% | 94.9% | 11 | 99.3% | **2.647** | 0.500 |
| **5fps Ref-Zoom VAR replacing 2fps (on T3) (LOFO 15%)** | 16.7% (36) | $0.0852 ($0.1331) | **0.6065** | 0.6157 | 0.00 | 1.00 | 2.00 | 2.12 | 64.3% | 80.1% | 94.9% | 11 | 99.3% | **2.647** | 0.500 |
| **5fps Ref-Zoom VAR stacked on 2fps (Tier-5) (LOVO 20%)** | 19.0% (41) | $0.1182 ($0.1840) | **0.5440** | 0.5532 | 0.00 | 1.00 | 2.00 | 2.00 | 66.7% | 81.9% | 95.4% | 10 | 99.3% | **2.235** | 0.429 |
| **5fps Ref-Zoom VAR stacked on 2fps (Tier-5) (LOFO 20%)** | 18.5% (40) | $0.1174 ($0.1828) | **0.5440** | 0.5532 | 0.00 | 1.00 | 2.00 | 2.00 | 66.7% | 81.9% | 95.4% | 10 | 99.3% | **2.235** | 0.429 |

## Track 1: Head-to-Head 5fps Ref-Zoom VAR vs 2fps Chunked VAR (Both on Tier-3 Base)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | $/Match (Cons.) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.735** | 0.519 | `noop_keep_base` |
| 5% | 12 (5.6%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.735** | 0.519 | `noop_keep_base` |
| 10% | 22 (10.2%) | $0.0719 ($0.1115) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.735** | 0.519 | `highfps_dual_var_combo_rescue, noop_keep_base` |
| 15% | 33 (15.3%) | $0.0836 ($0.1305) | **0.5926** | 0.6019 | 64.8% | 80.6% | 94.9% | 11 | 2.12 | **2.647** | 0.500 | `highfps_dual_var_combo_rescue` |
| 20% | 41 (19.0%) | $0.0881 ($0.1378) | **0.5856** | 0.5949 | 65.3% | 81.0% | 94.9% | 11 | 2.12 | **2.647** | 0.500 | `highfps_dual_var_combo_rescue` |
| 25% | 41 (19.0%) | $0.0881 ($0.1378) | **0.5856** | 0.5949 | 65.3% | 81.0% | 94.9% | 11 | 2.12 | **2.647** | 0.500 | `highfps_dual_var_combo_rescue` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | $/Match (Cons.) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.735** | 0.519 | `noop_keep_base` |
| 5% | 12 (5.6%) | $0.0570 ($0.0872) | **0.6088** | 0.6181 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.735** | 0.519 | `noop_keep_base` |
| 10% | 24 (11.1%) | $0.0700 ($0.1084) | **0.6227** | 0.6319 | 63.9% | 79.6% | 94.9% | 11 | 2.12 | **2.735** | 0.519 | `highfps_dual_var_combo_rescue, highfps_leader_or_cv_combo_union, noop_keep_base` |
| 15% | 36 (16.7%) | $0.0852 ($0.1331) | **0.6065** | 0.6157 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.647** | 0.500 | `highfps_dual_var_combo_rescue, highfps_leader_or_cv_combo_union` |
| 20% | 40 (18.5%) | $0.0873 ($0.1366) | **0.6065** | 0.6157 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.647** | 0.500 | `highfps_dual_var_combo_rescue, highfps_leader_or_cv_combo_union` |
| 25% | 41 (19.0%) | $0.0881 ($0.1378) | **0.6065** | 0.6157 | 64.3% | 80.1% | 94.9% | 11 | 2.12 | **2.647** | 0.500 | `highfps_dual_var_combo_rescue, highfps_leader_or_cv_combo_union` |

## Track 2: Additive Tier-5 (5fps Ref-Zoom VAR Stacked on 0.5579 2fps Chunked VAR)

### 12-Fold LOVO (`video_id`)

| Target | Esc N (%) | $/Match (Cons.) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | $0.0871 ($0.1334) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.448 | `noop_keep_base` |
| 5% | 12 (5.6%) | $0.0871 ($0.1334) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.448 | `noop_keep_base` |
| 10% | 22 (10.2%) | $0.1020 ($0.1577) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.448 | `highfps_dual_var_combo_rescue, noop_keep_base` |
| 15% | 33 (15.3%) | $0.1121 ($0.1740) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.448 | `highfps_dual_var_combo_rescue, noop_keep_base` |
| 20% | 41 (19.0%) | $0.1182 ($0.1840) | **0.5440** | 0.5532 | 66.7% | 81.9% | 95.4% | 10 | 2.00 | **2.235** | 0.429 | `highfps_dual_var_combo_rescue` |
| 25% | 41 (19.0%) | $0.1182 ($0.1840) | **0.5440** | 0.5532 | 66.7% | 81.9% | 95.4% | 10 | 2.00 | **2.235** | 0.429 | `highfps_dual_var_combo_rescue` |

### 4-Fold LOFO (`hud_template`)

| Target | Esc N (%) | $/Match (Cons.) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `720p` MAE | Modes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0% | 0 (0.0%) | $0.0871 ($0.1334) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.448 | `noop_keep_base` |
| 5% | 12 (5.6%) | $0.0871 ($0.1334) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.448 | `noop_keep_base` |
| 10% | 24 (11.1%) | $0.1000 ($0.1546) | **0.5579** | 0.5671 | 66.2% | 81.0% | 94.9% | 11 | 2.12 | **2.324** | 0.448 | `highfps_dual_var_combo_rescue, noop_keep_base` |
| 15% | 36 (16.7%) | $0.1153 ($0.1793) | **0.5509** | 0.5602 | 66.2% | 81.5% | 95.4% | 10 | 2.00 | **2.235** | 0.429 | `highfps_dual_var_combo_rescue` |
| 20% | 40 (18.5%) | $0.1174 ($0.1828) | **0.5440** | 0.5532 | 66.7% | 81.9% | 95.4% | 10 | 2.00 | **2.235** | 0.429 | `highfps_dual_var_combo_rescue` |
| 25% | 41 (19.0%) | $0.1182 ($0.1840) | **0.5440** | 0.5532 | 66.7% | 81.9% | 95.4% | 10 | 2.00 | **2.235** | 0.429 | `highfps_dual_var_combo_rescue` |

## Before/After on All 11 Big Misses (vs 0.5579 2fps Tier-4 Record)

| Match ID | Broadcast | Res | GT | 2fps T4 | 5fps Raw | **+5fps Best** | Err T4 -> +5fps | Cost |
| --- | --- | ---: | --- | --- | --- | --- | --- | ---: |
| `fac_ibjjf_hud_1TXZKaNWtHE_06454` | `ibjjf_hud` | 1080p | [6, 12] | [2, 3] | [2, 3] | **[2, 3]** | 6.5 -> **6.5** | $0.0616 |
| `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | 1080p | [21, 0] | [16, 3] | [12, 0] | **[16, 3]** | 4.0 -> **4.0** | $0.1130 |
| `fac_cbjj_hud_chfbGb6-kEg_06468` | `cbjj_hud` | 1080p | [0, 17] | [0, 7] | not cached | **[0, 7]** | 5.0 -> **5.0** | n/a |
| `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | 720p | [3, 19] | [3, 14] | [3, 14] | **[3, 17]** | 2.5 -> **1.0** | $0.3484 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | 720p | [0, 16] | [0, 6] | not cached | **[0, 6]** | 5.0 -> **5.0** | n/a |
| `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | 1080p | [0, 22] | [0, 14] | [0, 11] | **[0, 14]** | 4.0 -> **4.0** | $0.1681 |
| `fac_ibjjf_hud_1TXZKaNWtHE_04450` | `ibjjf_hud` | 1080p | [27, 0] | [20, 0] | [17, 0] | **[20, 0]** | 3.5 -> **3.5** | $0.1993 |
| `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | 1080p | [4, 7] | [0, 5] | not cached | **[0, 5]** | 3.0 -> **3.0** | n/a |
| `fac_ibjjf_hud_1TXZKaNWtHE_01472` | `ibjjf_hud` | 1080p | [12, 0] | [6, 0] | [6, 0] | **[6, 0]** | 3.0 -> **3.0** | $0.0501 |
| `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | 1080p | [7, 0] | [12, 0] | [14, 0] | **[12, 0]** | 2.5 -> **2.5** | $0.2605 |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | 1080p | [0, 0] | [5, 0] | [9, 0] | **[5, 0]** | 2.5 -> **2.5** | $0.1482 |

## Improved & Regressed Bouts Under Best Additive Tier-5 Nested LOVO (vs 0.5579)

- **Improved**: `2` | **Regressed**: `0`

| Direction | Match ID | Broadcast | Res | GT | 2fps T4 | **+5fps** | Err T4 -> +5fps |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_12210` | `cbjj_hud` | 1080p | [0, 7] | [0, 4] | **[0, 7]** | 1.5 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216` | `smoothcomp_pbjjf` | 720p | [3, 19] | [3, 14] | **[3, 17]** | 2.5 -> **1.0** |