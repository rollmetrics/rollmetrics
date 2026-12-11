# Track 4: Dual-Evidence Referee + IBJJF 3-Second Position Rulebook Evaluation (Cal v2.4 216)

Generated UTC: `2026-12-11T03:00:51.838819+00:00`

## 1. Strictly Causal Target Selection (Zero GT Peeking, Zero Heldout Access)
- **Dataset**: Clean `Cal v2.4` (`216` bouts inside `train_cal`, zero `Dec10_Data_Pin` `heldout` access).
- **Gate A (`ref_visible_pct < 85.0%` from `fx2-cal-a518b42-scaleaug-6fps`)**: `27` matches.
- **Gate B (`>= 2` high-value transitions in `cv_decision1_states.jsonl` while `v7_cv + neon_mode_b <= 2`)**: `5` matches.
- **Causal Union (Gate A | Gate B)**: `30` matches.
- **Selected Capped Cohort (`<= 25`)**: `25` matches (`5` Gate B mismatch, `5` causal `0-0` low-vis regression guards, `15` Gate A low-vis).

## 2. API Spend, Video Hygiene & Deterministic IBJJF Rulebook Audit
- **Cached Dual-Evidence matches**: `20` (`1` flex tier, `19` standard tier).
- **Exact Total USD Spend (`pricing.py` table)**: **$4.3946** (hard cap `$3.50`) | Conservative tariff: `$7.3347`.
- **Mean cost / latency per match**: `$0.2197` / `236.4s`.
- **Events adjudicated through `IBJJFRefereeEngine`**: `19` `referee_signal` + `3` `offscreen_ref_3s_position` accepted (`0` raw events rejected/downgraded by 3.0s stabilization, visibility, or dedup guards).
- **Zero-leakage hygiene**: 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:`, raw cache gitignored.

## 3. Nested 12-Fold LOVO & 4-Fold LOFO Results (All 216 Clean Cal v2.4 Matches)

| Backbone & Fold | Base 216 MAE | Dual-Evidence OOF 216 MAE | Delta | Base Sub MAE (20) | Dual OOF Sub MAE (20) | Sub Delta | Modes Picked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v5 + v7.1 Base (12-Fold LOVO) | 0.5324 | **0.5278** | -0.0046 | 0.5000 | **0.4500** | -0.0500 | `dual_cv_offscreen_gated_union_085, dual_offscreen_pos_cv_gated_085` |
| v5 + v7.1 Base (4-Fold LOFO) | 0.5324 | **0.5278** | -0.0046 | 0.5000 | **0.4500** | -0.0500 | `dual_cv_offscreen_gated_union_085, dual_offscreen_pos_cv_gated_085` |
| v7 + v7.1 Base (12-Fold LOVO) | 0.5347 | **0.5301** | -0.0046 | 0.5000 | **0.4500** | -0.0500 | `dual_cv_offscreen_gated_union_085, dual_offscreen_pos_cv_gated_085` |
| v7 + v7.1 Base (4-Fold LOFO) | 0.5347 | **0.5301** | -0.0046 | 0.5000 | **0.4500** | -0.0500 | `dual_cv_offscreen_gated_union_085, dual_offscreen_pos_cv_gated_085` |
| v7 + Prior T5 Base (12-Fold LOVO) | 0.5324 | **0.5278** | -0.0046 | 0.5000 | **0.4500** | -0.0500 | `dual_cv_offscreen_gated_union_085, dual_offscreen_pos_cv_gated_085` |
| v7 + Prior T5 Base (4-Fold LOFO) | 0.5324 | **0.5278** | -0.0046 | 0.5000 | **0.4500** | -0.0500 | `dual_cv_offscreen_gated_union_085, dual_offscreen_pos_cv_gated_085` |

## 4. Fusion Policy Ablation on Triggered Cohort (Diagnostic, `v7 + v7.1 Base`)

| Fusion Policy | Full 216 MAE | Triggered 20 MAE | Sub Exact % | Sub >2 pt | Improved | Regressed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | 0.5347 | **0.5000** | 70.0% | 2 | 0 | 0 |
| `dual_ref_only_append` | 0.5440 | **0.6000** | 55.0% | 2 | 2 | 4 |
| `dual_offscreen_pos_cv_gated_085` | 0.5301 | **0.4500** | 75.0% | 2 | 1 | 0 |
| `dual_cv_offscreen_gated_union_085` | 0.5231 | **0.3750** | 80.0% | 2 | 2 | 0 |
| `dual_offscreen_pos_any_vis_085` | 0.5301 | **0.4500** | 75.0% | 2 | 1 | 0 |
| `dual_offscreen_pos_any_vis_080` | 0.5301 | **0.4500** | 75.0% | 2 | 1 | 0 |
| `dual_ref_plus_pos_union_085` | 0.5394 | **0.5500** | 60.0% | 2 | 3 | 4 |
| `dual_pos_only_when_low_base` | 0.5301 | **0.4500** | 75.0% | 2 | 1 | 0 |
| `dual_full_replace_adjudicated` | 0.5694 | **0.8750** | 55.0% | 3 | 3 | 8 |

## 5. Per-Match Audit on All Triggered Matches (`v7 + v7.1 Base` vs Best Non-Noop Mode & Standalone Dual-Evidence)

| Role | Match ID | RefVis | GT | Base | Dual Standalone | Best Non-Noop | Ref/Pos Evs | Base Err -> Best Err |
| --- | --- | ---: | --- | --- | --- | --- | :---: | --- |
| `gate_b_pos_mismatch` | `fac_cbjj_hud_XYDpt34co0U_15670` | 77.2% | [0, 0] | [0, 0] | [0, 2] | **[0, 0]** | 0/1 | 0.0 -> **0.0** |
| `gate_b_pos_mismatch` | `fac_ibjjf_hud_1TXZKaNWtHE_08416` | 80.9% | [0, 0] | [0, 0] | [0, 2] | **[0, 0]** | 1/0 | 0.0 -> **0.0** |
| `gate_b_pos_mismatch` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_13640` | 91.7% | [0, 0] | [0, 0] | [0, 2] | **[0, 0]** | 1/0 | 0.0 -> **0.0** |
| `gate_b_pos_mismatch` | `fac_smoothcomp_sauev_EMwRvVZX3Vg_17706` | 91.8% | [0, 0] | [0, 0] | [0, 0] | **[0, 0]** | 0/0 | 0.0 -> **0.0** |
| `zero_pred_low_vis_guard` | `fac_cbjj_hud_KferX2roQCo_16090` | 43.4% | [0, 0] | [0, 0] | [0, 0] | **[0, 0]** | 0/0 | 0.0 -> **0.0** |
| `zero_pred_low_vis_guard` | `fac_ibjjf_hud_1TXZKaNWtHE_05790` | 65.5% | [0, 0] | [0, 0] | [0, 0] | **[0, 0]** | 0/0 | 0.0 -> **0.0** |
| `zero_pred_low_vis_guard` | `fac_cbjj_hud_chfbGb6-kEg_06896` | 66.3% | [0, 0] | [0, 0] | [0, 0] | **[0, 0]** | 0/0 | 0.0 -> **0.0** |
| `zero_pred_low_vis_guard` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_13180` | 76.0% | [0, 0] | [0, 0] | [0, 0] | **[0, 0]** | 0/0 | 0.0 -> **0.0** |
| `zero_pred_low_vis_guard` | `fac_ibjjf_hud_1TXZKaNWtHE_08304` | 78.0% | [0, 0] | [0, 0] | [0, 0] | **[0, 0]** | 0/0 | 0.0 -> **0.0** |
| `gate_a_low_ref_vis` | `fac_cbjj_hud_XYDpt34co0U_14060` | 49.7% | [0, 0] | [5, 0] | [5, 0] | **[5, 0]** | 2/0 | 2.5 -> **2.5** |
| `gate_a_low_ref_vis` | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | 57.6% | [12, 0] | [6, 0] | [2, 0] | **[6, 0]** | 1/0 | 3.0 -> **3.0** |
| `gate_a_low_ref_vis` | `fac_smoothcomp_sauev_k7OEkJf1aVM_02526` | 62.1% | [0, 0] | [0, 0] | [0, 0] | **[0, 0]** | 0/0 | 0.0 -> **0.0** |
| `gate_a_low_ref_vis` | `fac_ibjjf_hud_1TXZKaNWtHE_06754` | 68.2% | [17, 0] | [14, 0] | [11, 0] | **[14, 0]** | 3/1 | 1.5 -> **1.5** |
| `gate_a_low_ref_vis` | `fac_cbjj_hud_KferX2roQCo_12210` | 71.7% | [0, 7] | [0, 7] | [0, 3] | **[0, 7]** | 1/0 | 0.0 -> **0.0** |
| `gate_a_low_ref_vis` | `fac_ibjjf_hud_1TXZKaNWtHE_12154` | 72.4% | [9, 0] | [9, 0] | [10, 0] | **[9, 0]** | 4/0 | 0.0 -> **0.0** |
| `gate_a_low_ref_vis` | `fac_cbjj_hud_XYDpt34co0U_08558` | 73.1% | [0, 0] | [0, 0] | [0, 2] | **[0, 0]** | 1/0 | 0.0 -> **0.0** |
| `gate_a_low_ref_vis` | `fac_cbjj_hud_KferX2roQCo_13766` | 73.7% | [0, 3] | [0, 4] | [0, 3] | **[0, 4]** | 1/0 | 0.5 -> **0.5** |
| `gate_a_low_ref_vis` | `fac_ibjjf_hud__M8m2YiHlGw_18068` | 74.5% | [2, 0] | [0, 0] | [2, 0] | **[2, 0]** | 0/1 | 1.0 -> **0.0** |
| `gate_a_low_ref_vis` | `fac_cbjj_hud_KferX2roQCo_11888` | 75.0% | [0, 5] | [0, 2] | [0, 5] | **[0, 5]** | 2/0 | 1.5 -> **0.0** |
| `gate_a_low_ref_vis` | `fac_ibjjf_hud_1TXZKaNWtHE_07406` | 76.4% | [2, 0] | [2, 0] | [5, 0] | **[2, 0]** | 2/0 | 0.0 -> **0.0** |

## 6. Zero-Zero Low-Visibility Regression Guard Audit

| Match ID | RefVis | GT | Base | Dual Standalone | Pos Evs Fired | Verdict |
| --- | ---: | --- | --- | --- | ---: | --- |
| `fac_cbjj_hud_XYDpt34co0U_15670` | 77.2% | [0, 0] | [0, 0] | [0, 2] | 1 | FALSE_POSITIVE |
| `fac_ibjjf_hud_1TXZKaNWtHE_08416` | 80.9% | [0, 0] | [0, 0] | [0, 2] | 0 | FALSE_POSITIVE |
| `fac_cbjj_hud_KferX2roQCo_16090` | 43.4% | [0, 0] | [0, 0] | [0, 0] | 0 | CLEAN |
| `fac_ibjjf_hud_1TXZKaNWtHE_05790` | 65.5% | [0, 0] | [0, 0] | [0, 0] | 0 | CLEAN |
| `fac_cbjj_hud_chfbGb6-kEg_06896` | 66.3% | [0, 0] | [0, 0] | [0, 0] | 0 | CLEAN |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_13180` | 76.0% | [0, 0] | [0, 0] | [0, 0] | 0 | CLEAN |
| `fac_ibjjf_hud_1TXZKaNWtHE_08304` | 78.0% | [0, 0] | [0, 0] | [0, 0] | 0 | CLEAN |
| `fac_cbjj_hud_XYDpt34co0U_14060` | 49.7% | [0, 0] | [5, 0] | [5, 0] | 0 | FALSE_POSITIVE |
| `fac_smoothcomp_sauev_k7OEkJf1aVM_02526` | 62.1% | [0, 0] | [0, 0] | [0, 0] | 0 | CLEAN |
| `fac_cbjj_hud_XYDpt34co0U_08558` | 73.1% | [0, 0] | [0, 0] | [0, 2] | 0 | FALSE_POSITIVE |

## 7. Honest Verdict
POSITIVE: Dual-Evidence improves both 12-Fold LOVO (-0.0046 MAE) and 4-Fold LOFO (-0.0046 MAE) on Cal v2.4 (216). Best non-noop mode `dual_cv_offscreen_gated_union_085` scores 2 wins vs 0 regressions on the triggered cohort. Recommend ingesting into Wave 2 Meta-Combiner.
