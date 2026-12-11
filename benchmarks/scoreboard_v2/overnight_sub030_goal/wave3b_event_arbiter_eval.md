# Wave 3b: Context-Aware Single-Event 8fps Composite Referee-Zoom Adjudicator (Cal v2.4 216)

Generated UTC: `2026-12-11T06:54:43.236408+00:00`

## Execution Counts, Verdict Breakdown & Spend Audit
- **Adjudicated Clusters**: `222` disputed clusters across `102` matches (from `214` strictly causal candidates).
- **Exact Incremental Spend (`pricing.py`)**: **$6.6565** (cap `$7.50`, mean `$0.0300`/cluster; conservative `$11.0583`).
- **Zero-Leakage & Cleanup**: Strictly `Cal v2.4 (216)` (`train_cal` only, zero `Heldout-103` access), 100% masked `-an` `1280x512` 8fps composite video, all temp MP4s and Gemini Files deleted in `finally:`.

### Adjudicator Verdict Breakdown

| Verdict / Action | Count |
| --- | ---: |
| `score_new` | 178 |
| `duplicate_resignal` | 10 |
| `advantage_only` | 1 |
| `penalty_only` | 0 |
| `reset_or_non_scoring` | 7 |
| `no_gesture_visible` | 26 |
| `value_correction` | 10 |

## Head-to-Head Summary (Nested 12-Fold LOVO & Strict 4-Fold LOFO on Cal v2.4 216)

| Stack & Protocol | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1-Direct (0.4583) | Baseline | **0.4583** | 0.4676 | 71.3% | 83.8% | 95.4% | 10 | **0.118** | **0.312** | **0.500** | 0.855 | 1.794 |
| **M1-Direct (0.4583) | + Wave 3b (Nested 12-Fold LOVO)** | **0.4421** | 0.4514 | 71.8% | 84.7% | 96.3% | 8 | **0.107** | **0.312** | **0.450** | 0.895 | 1.618 |
| **M1-Direct (0.4583) | + Wave 3b (Strict 4-Fold LOFO)** | **0.4421** | 0.4514 | 71.8% | 84.7% | 96.3% | 8 | **0.107** | **0.312** | **0.450** | 0.895 | 1.618 |
| Wave 2a on Track 2 (0.4398) | Baseline | **0.4352** | 0.4444 | 73.2% | 85.7% | 95.4% | 10 | **0.129** | **0.292** | **0.475** | 0.684 | 1.912 |
| **Wave 2a on Track 2 (0.4398) | + Wave 3b (Nested 12-Fold LOVO)** | **0.4329** | 0.4421 | 72.7% | 85.7% | 95.4% | 10 | **0.118** | **0.292** | **0.425** | 0.711 | 1.941 |
| **Wave 2a on Track 2 (0.4398) | + Wave 3b (Strict 4-Fold LOFO)** | **0.4329** | 0.4421 | 72.7% | 85.7% | 95.4% | 10 | **0.118** | **0.292** | **0.425** | 0.711 | 1.941 |
| M1-Direct + Wave 2a Combined | Baseline | **0.4352** | 0.4444 | 72.7% | 84.3% | 95.4% | 10 | **0.118** | **0.312** | **0.475** | 0.763 | 1.735 |
| **M1-Direct + Wave 2a Combined | + Wave 3b (Nested 12-Fold LOVO)** | **0.4144** | 0.4236 | 72.7% | 85.2% | 96.8% | 7 | **0.107** | **0.312** | **0.425** | 0.776 | 1.559 |
| **M1-Direct + Wave 2a Combined | + Wave 3b (Strict 4-Fold LOFO)** | **0.4144** | 0.4236 | 72.7% | 85.2% | 96.8% | 7 | **0.107** | **0.312** | **0.425** | 0.776 | 1.559 |

## M1-Direct (0.4583): Diagnostic Policy Table & Match Diffs

| Policy | Mean MAE | Exact % | <=1 pt | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.4583** | 71.3% | 83.8% | 10 | 0.118 | 0.312 | 0.500 | 0.855 | 1.794 |
| `w3b_veto_phantom_side_le4` | **0.4491** | 71.8% | 84.3% | 10 | 0.107 | 0.312 | 0.450 | 0.855 | 1.794 |
| `w3b_veto_lowmid_le10` | **0.4560** | 71.8% | 84.3% | 11 | 0.107 | 0.312 | 0.450 | 0.895 | 1.794 |
| `w3b_val_upgrade_4pt_only` | **0.4491** | 71.3% | 83.8% | 7 | 0.118 | 0.312 | 0.500 | 0.855 | 1.677 |
| `w3b_blowout_rescue_only` | **0.4537** | 71.3% | 84.3% | 10 | 0.118 | 0.312 | 0.500 | 0.855 | 1.735 |
| `w3b_full_phantom_le4_4pt_rescue` | **0.4352** | 71.8% | 84.7% | 7 | 0.107 | 0.312 | 0.450 | 0.855 | 1.618 |
| `w3b_full_lowmid_le10_all_upgrade` | **0.4421** | 71.8% | 84.7% | 8 | 0.107 | 0.312 | 0.450 | 0.895 | 1.618 |

### Improved vs Regressed (M1-Direct (0.4583), Nested LOVO)
- **Improved**: `6` | **Regressed**: `1` | LOVO folds: `['w3b_full_lowmid_le10_all_upgrade', 'w3b_full_phantom_le4_4pt_rescue']` | LOFO folds: `['w3b_full_lowmid_le10_all_upgrade', 'w3b_full_phantom_le4_4pt_rescue']`

| Direction | Match ID | Broadcast | GT | Base | **Wave 3b** | Err Base -> Wave 3b |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | [0, 16] | [0, 10] | **[0, 12]** | 3.0 -> **2.0** |
| IMPROVED | `fac_smoothcomp_sauev_k7OEkJf1aVM_09214` | `smoothcomp_sauevents` | [0, 0] | [0, 4] | **[0, 2]** | 2.0 -> **1.0** |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_06754` | `ibjjf_hud` | [17, 0] | [14, 0] | **[18, 0]** | 1.5 -> **0.5** |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_13590` | `ibjjf_hud` | [9, 0] | [9, 2] | **[9, 0]** | 1.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | [0, 22] | [0, 17] | **[0, 18]** | 2.5 -> **2.0** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [16, 0] | **[17, 0]** | 2.5 -> **2.0** |
| REGRESSED | `fac_smoothcomp_sauev_k7OEkJf1aVM_12750` | `smoothcomp_sauevents` | [11, 0] | [7, 0] | [4, 0] | 2.0 -> 3.5 |

## Wave 2a on Track 2 (0.4398): Diagnostic Policy Table & Match Diffs

| Policy | Mean MAE | Exact % | <=1 pt | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.4352** | 73.2% | 85.7% | 10 | 0.129 | 0.292 | 0.475 | 0.684 | 1.912 |
| `w3b_veto_phantom_side_le4` | **0.4259** | 73.6% | 86.1% | 10 | 0.118 | 0.292 | 0.425 | 0.684 | 1.912 |
| `w3b_veto_lowmid_le10` | **0.4375** | 73.6% | 86.1% | 11 | 0.118 | 0.292 | 0.425 | 0.724 | 1.971 |
| `w3b_val_upgrade_4pt_only` | **0.4398** | 72.2% | 85.2% | 9 | 0.129 | 0.292 | 0.475 | 0.711 | 1.912 |
| `w3b_blowout_rescue_only` | **0.4306** | 73.2% | 86.1% | 10 | 0.129 | 0.292 | 0.475 | 0.684 | 1.853 |
| `w3b_full_phantom_le4_4pt_rescue` | **0.4259** | 72.7% | 86.1% | 9 | 0.118 | 0.292 | 0.425 | 0.711 | 1.853 |
| `w3b_full_lowmid_le10_all_upgrade` | **0.4398** | 72.7% | 86.1% | 10 | 0.118 | 0.292 | 0.425 | 0.763 | 1.912 |

### Improved vs Regressed (Wave 2a on Track 2 (0.4398), Nested LOVO)
- **Improved**: `2` | **Regressed**: `3` | LOVO folds: `['w3b_full_phantom_le4_4pt_rescue', 'w3b_veto_phantom_side_le4']` | LOFO folds: `['w3b_full_phantom_le4_4pt_rescue', 'w3b_veto_phantom_side_le4']`

| Direction | Match ID | Broadcast | GT | Base | **Wave 3b** | Err Base -> Wave 3b |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_smoothcomp_sauev_k7OEkJf1aVM_09214` | `smoothcomp_sauevents` | [0, 0] | [0, 4] | **[0, 2]** | 2.0 -> **1.0** |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_13590` | `ibjjf_hud` | [9, 0] | [9, 2] | **[9, 0]** | 1.0 -> **0.0** |
| REGRESSED | `fac_cbjj_hud_KferX2roQCo_02416` | `cbjj_hud` | [4, 7] | [2, 7] | [2, 8] | 1.0 -> 1.5 |
| REGRESSED | `fac_cbjj_hud_XYDpt34co0U_11522` | `cbjj_hud` | [0, 11] | [0, 11] | [0, 12] | 0.0 -> 0.5 |
| REGRESSED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_10800` | `smoothcomp_pbjjf` | [18, 0] | [18, 0] | [19, 0] | 0.0 -> 0.5 |

## M1-Direct + Wave 2a Combined: Diagnostic Policy Table & Match Diffs

| Policy | Mean MAE | Exact % | <=1 pt | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noop_keep_base` | **0.4352** | 72.7% | 84.3% | 10 | 0.118 | 0.312 | 0.475 | 0.763 | 1.735 |
| `w3b_veto_phantom_side_le4` | **0.4259** | 73.2% | 84.7% | 10 | 0.107 | 0.312 | 0.425 | 0.763 | 1.735 |
| `w3b_veto_lowmid_le10` | **0.4375** | 73.2% | 84.7% | 11 | 0.107 | 0.312 | 0.425 | 0.803 | 1.794 |
| `w3b_val_upgrade_4pt_only` | **0.4282** | 72.2% | 84.3% | 7 | 0.118 | 0.312 | 0.475 | 0.776 | 1.618 |
| `w3b_blowout_rescue_only` | **0.4306** | 72.7% | 84.7% | 10 | 0.118 | 0.312 | 0.475 | 0.763 | 1.677 |
| `w3b_full_phantom_le4_4pt_rescue` | **0.4144** | 72.7% | 85.2% | 7 | 0.107 | 0.312 | 0.425 | 0.776 | 1.559 |
| `w3b_full_lowmid_le10_all_upgrade` | **0.4259** | 72.7% | 85.2% | 8 | 0.107 | 0.312 | 0.425 | 0.816 | 1.618 |

### Improved vs Regressed (M1-Direct + Wave 2a Combined, Nested LOVO)
- **Improved**: `6` | **Regressed**: `1` | LOVO folds: `['w3b_full_phantom_le4_4pt_rescue']` | LOFO folds: `['w3b_full_phantom_le4_4pt_rescue']`

| Direction | Match ID | Broadcast | GT | Base | **Wave 3b** | Err Base -> Wave 3b |
| --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | `smoothcomp_pbjjf` | [0, 16] | [0, 10] | **[0, 12]** | 3.0 -> **2.0** |
| IMPROVED | `fac_smoothcomp_sauev_k7OEkJf1aVM_09214` | `smoothcomp_sauevents` | [0, 0] | [0, 4] | **[0, 2]** | 2.0 -> **1.0** |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_06754` | `ibjjf_hud` | [17, 0] | [14, 0] | **[18, 0]** | 1.5 -> **0.5** |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_13590` | `ibjjf_hud` | [9, 0] | [9, 2] | **[9, 0]** | 1.0 -> **0.0** |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_02854` | `cbjj_hud` | [0, 22] | [0, 17] | **[0, 18]** | 2.5 -> **2.0** |
| IMPROVED | `fac_ibjjf_hud_xrGlt61mQpU_00252` | `ibjjf_hud` | [21, 0] | [16, 0] | **[17, 0]** | 2.5 -> **2.0** |
| REGRESSED | `fac_cbjj_hud_XYDpt34co0U_11522` | `cbjj_hud` | [0, 11] | [0, 11] | [0, 12] | 0.0 -> 0.5 |
