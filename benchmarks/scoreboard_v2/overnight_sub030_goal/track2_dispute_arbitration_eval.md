# Track 2: Targeted 8fps + Decision-1 V2 Dispute Resolution & Multi-Model Carbon Arbitration

Generated UTC: `2026-12-11T03:42:09.390840+00:00`

## Execution Counts, Spend & Zero-Leakage Audit
- **Stage 2a (`d1_v2_disputes`)**: `269` clips across `160` matches | **$0.0331** (`pricing.py`)
- **Stage 2b (`zoom8_disputes`)**: `40` matches (`62` targeted 10s 8fps clips) | **$4.5673** (`pricing.py`)
- **Stage 2c (`tier3_carbon_expanded`)**: `49` new matches + `44` reused (`93` total Carbon matches) | **$4.0407** (`pricing.py`)
- **Total Incremental Track 2 Spend (`pricing.py`)**: **$8.6411** (cap `$9.50`) | Conservative: **$13.3682**
- **Zero-leakage invariant**: Strictly `Cal v2.4 (216)` inside `train_cal`; zero `Dec10_Data_Pin` `heldout` access; 100% masked video (`-an`); all temp MP4s and Gemini Files deleted in `finally:`.

## Head-to-Head Summary (Nested 12-Fold LOVO & Strict 4-Fold LOFO on Cal v2.4 216)

| Backbone & System | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v5 Backbone | Baseline v7.1 (LOVO) | **0.5324** | 0.5417 | 67.6% | 82.4% | 95.4% | 10 | **0.172** | **0.406** | **0.650** | 0.803 | 2.118 |
| **v5 Backbone | Track 2 Arbitration (Nested 12-Fold LOVO)** | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **0.129** | **0.292** | **0.500** | 0.829 | 2.118 |
| **v5 Backbone | Track 2 Arbitration (Strict 4-Fold LOFO)** | **0.4792** | 0.4884 | 71.8% | 84.7% | 94.9% | 11 | **0.129** | **0.292** | **0.500** | 0.829 | 2.118 |
| v7 Backbone | Baseline v7.1 (LOVO) | **0.5347** | 0.5440 | 66.7% | 82.9% | 94.9% | 11 | **0.172** | **0.385** | **0.575** | 0.855 | 2.176 |
| **v7 Backbone | Track 2 Arbitration (Nested 12-Fold LOVO)** | **0.5116** | 0.5208 | 68.5% | 84.3% | 94.4% | 12 | **0.129** | **0.354** | **0.550** | 0.882 | 2.176 |
| **v7 Backbone | Track 2 Arbitration (Strict 4-Fold LOFO)** | **0.5116** | 0.5208 | 68.5% | 84.3% | 94.4% | 12 | **0.129** | **0.354** | **0.550** | 0.882 | 2.176 |

## v5 Backbone: Per-Strategy Diagnostic Ablation (All 216 Cal v2.4 Matches)

| Strategy | Mean MAE | Exact % | <=1 pt | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_v71` | **0.5324** | 67.6% | 82.4% | 10 | 0.172 | 0.406 | 0.650 | 0.803 | 2.118 |
| `stage2a_d1v2_add_62` | **0.5255** | 68.1% | 82.9% | 10 | 0.156 | 0.406 | 0.650 | 0.803 | 2.118 |
| `stage2a_d1v2_add_66` | **0.5185** | 68.5% | 83.3% | 10 | 0.140 | 0.406 | 0.650 | 0.803 | 2.118 |
| `stage2a_d1v2_add_70` | **0.5185** | 68.5% | 83.3% | 10 | 0.140 | 0.406 | 0.650 | 0.803 | 2.118 |
| `stage2b_zoom8_veto_only` | **0.5208** | 68.5% | 82.9% | 10 | 0.156 | 0.385 | 0.650 | 0.803 | 2.118 |
| `stage2b_zoom8_corrob_92` | **0.5046** | 69.9% | 83.8% | 11 | 0.145 | 0.354 | 0.550 | 0.829 | 2.118 |
| `stage2c_carbon_2of3_only` | **0.5231** | 68.1% | 82.9% | 10 | 0.172 | 0.365 | 0.650 | 0.803 | 2.118 |
| `stage2c_carbon_full_d1_60` | **0.5069** | 69.4% | 83.3% | 10 | 0.172 | 0.312 | 0.600 | 0.803 | 2.118 |
| `track2_2a_plus_2b_d1_66` | **0.4977** | 70.4% | 84.3% | 11 | 0.129 | 0.354 | 0.550 | 0.829 | 2.118 |
| `track2_2b_plus_2c_maj` | **0.4861** | 71.3% | 84.3% | 11 | 0.145 | 0.292 | 0.500 | 0.829 | 2.118 |
| `track2_full_2a2b2c_strict` | **0.4884** | 70.8% | 84.7% | 11 | 0.129 | 0.312 | 0.550 | 0.829 | 2.118 |
| `track2_full_2a2b2c_d1_60` | **0.4792** | 71.8% | 84.7% | 11 | 0.129 | 0.292 | 0.500 | 0.829 | 2.118 |
| `track2_full_2a2b2c_d1_66_hv` | **0.4792** | 71.8% | 84.7% | 11 | 0.129 | 0.292 | 0.500 | 0.829 | 2.118 |

### v5 Backbone: Improved vs Regressed (Nested LOVO vs Baseline v7.1)
- **Improved**: `9` | **Regressed**: `1` | Fold choices (LOVO): `['track2_full_2a2b2c_d1_60']` | Fold choices (LOFO): `['track2_full_2a2b2c_d1_60']`

| Direction | Match ID | Broadcast | GT | Base | **Track 2** | Err Base -> Track 2 |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_smoothcomp_pbjjf_uS0oHo6GF2M_20742` | `smoothcomp_pbjjf` | [0, 9] | [0, 5] | **[0, 9]** | 2.0 -> **0.0** |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_22122` | `smoothcomp_pbjjf` | [0, 3] | [0, 7] | **[0, 3]** | 2.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_02900` | `cbjj_hud` | [0, 2] | [0, 5] | **[0, 2]** | 1.5 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_11888` | `cbjj_hud` | [0, 5] | [0, 2] | **[0, 5]** | 1.5 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_17262` | `ibjjf_hud` | [0, 2] | [0, 5] | **[0, 2]** | 1.5 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_00000` | `cbjj_hud` | [5, 0] | [3, 0] | **[5, 0]** | 1.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_08748` | `cbjj_hud` | [0, 2] | [0, 0] | **[0, 2]** | 1.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud__M8m2YiHlGw_21226` | `ibjjf_hud` | [0, 8] | [0, 6] | **[0, 8]** | 1.0 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_06332` | `ibjjf_hud` | [2, 2] | [2, 4] | **[2, 2]** | 1.0 -> **0.0** |
| REGRESSED | `fac_smoothcomp_sauev_k7OEkJf1aVM_23360` | `smoothcomp_sauevents` | [0, 10] | [0, 7] | [2, 7] | 1.5 -> 2.5 |

## v7 Backbone: Per-Strategy Diagnostic Ablation (All 216 Cal v2.4 Matches)

| Strategy | Mean MAE | Exact % | <=1 pt | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_v71` | **0.5347** | 66.7% | 82.9% | 11 | 0.172 | 0.385 | 0.575 | 0.855 | 2.176 |
| `stage2a_d1v2_add_62` | **0.5278** | 67.1% | 83.3% | 11 | 0.156 | 0.385 | 0.575 | 0.855 | 2.176 |
| `stage2a_d1v2_add_66` | **0.5208** | 67.6% | 83.8% | 11 | 0.140 | 0.385 | 0.575 | 0.855 | 2.176 |
| `stage2a_d1v2_add_70` | **0.5255** | 67.1% | 83.8% | 11 | 0.140 | 0.406 | 0.575 | 0.855 | 2.176 |
| `stage2b_zoom8_veto_only` | **0.5278** | 67.1% | 83.3% | 11 | 0.156 | 0.385 | 0.575 | 0.855 | 2.176 |
| `stage2b_zoom8_corrob_92` | **0.5116** | 68.5% | 84.3% | 12 | 0.145 | 0.354 | 0.475 | 0.882 | 2.176 |
| `stage2c_carbon_2of3_only` | **0.5347** | 66.7% | 82.9% | 11 | 0.156 | 0.385 | 0.650 | 0.855 | 2.176 |
| `stage2c_carbon_full_d1_60` | **0.5185** | 68.1% | 83.3% | 11 | 0.156 | 0.333 | 0.600 | 0.855 | 2.176 |
| `track2_2a_plus_2b_d1_66` | **0.5046** | 69.0% | 84.7% | 12 | 0.129 | 0.354 | 0.475 | 0.882 | 2.176 |
| `track2_2b_plus_2c_maj` | **0.5093** | 69.0% | 83.8% | 12 | 0.145 | 0.333 | 0.500 | 0.882 | 2.176 |
| `track2_full_2a2b2c_strict` | **0.5116** | 68.5% | 84.3% | 12 | 0.129 | 0.354 | 0.550 | 0.882 | 2.176 |
| `track2_full_2a2b2c_d1_60` | **0.5023** | 69.4% | 84.3% | 12 | 0.129 | 0.333 | 0.500 | 0.882 | 2.176 |
| `track2_full_2a2b2c_d1_66_hv` | **0.5023** | 69.4% | 84.3% | 12 | 0.129 | 0.333 | 0.500 | 0.882 | 2.176 |

### v7 Backbone: Improved vs Regressed (Nested LOVO vs Baseline v7.1)
- **Improved**: `5` | **Regressed**: `2` | Fold choices (LOVO): `['track2_2a_plus_2b_d1_66', 'track2_full_2a2b2c_d1_60']` | Fold choices (LOFO): `['track2_2a_plus_2b_d1_66', 'track2_full_2a2b2c_d1_60']`

| Direction | Match ID | Broadcast | GT | Base | **Track 2** | Err Base -> Track 2 |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_smoothcomp_pbjjf_uS0oHo6GF2M_20742` | `smoothcomp_pbjjf` | [0, 9] | [0, 5] | **[0, 9]** | 2.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_02900` | `cbjj_hud` | [0, 2] | [0, 5] | **[0, 2]** | 1.5 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_11888` | `cbjj_hud` | [0, 5] | [0, 2] | **[0, 5]** | 1.5 -> **0.0** |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_17262` | `ibjjf_hud` | [0, 2] | [0, 5] | **[0, 2]** | 1.5 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_08748` | `cbjj_hud` | [0, 2] | [0, 0] | **[0, 2]** | 1.0 -> **0.0** |
| REGRESSED | `fac_smoothcomp_pbjjf_mZVCSUssuOI_31298` | `smoothcomp_pbjjf` | [0, 8] | [0, 8] | [0, 5] | 0.0 -> 1.5 |
| REGRESSED | `fac_smoothcomp_sauev_k7OEkJf1aVM_23360` | `smoothcomp_sauevents` | [0, 10] | [0, 7] | [2, 7] | 1.5 -> 2.5 |
