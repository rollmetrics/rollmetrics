# DEC10 v7.1 (Track C) Gemini Decision-1 & Neon Prompt Optimization A/B

Generated UTC: `2026-12-11T01:10:07.605167+00:00`

## Safety & Spend Audit
- **Zero Dec10 heldout access**: Strictly `Cal v2.4 (216)` and non-heldout `train_cal` records.
- **100% masked video only**: Every URI validated for `masked` and no `raw.mp4`; audio stripped (`-an`).
- **Zero temp/remote bloat**: All temporary MP4 clips and uploaded Gemini Files unlinked in `finally:`.
- **Exact Total API Spend (`pricing.py`)**: **$1.8340** (cap `$3.50`): Sub-Exp 1a `$0.01954`, Sub-Exp 1b `$0.02568`, Sub-Exp 2 `$1.7887`.

## Sub-Experiment 1a: `gemini-decision-1` Dispute Veto Visual Rubric (60 Cal v2.4 Events)

Balanced set: `30` true scoring point raises vs `30` true 0-pt / reset / non-scoring raises. Total spend: **$0.01308**.

| Metric | Baseline (`cv_neon_hybrid`) | V2 Sharp IBJJF Rubric | Delta |
| --- | ---: | ---: | ---: |
| `p_ref` ROC AUC | 0.7489 | **0.7189** | -0.0300 |
| `p_ref` Brier Score (lower better) | 0.2441 | **0.2476** | +0.0035 |
| `p_ref` F1 @ 0.50 | 0.2857 | **0.2286** | -0.0571 |
| `p_ref` Precision @ 0.50 | 1.0000 | **0.8000** | -0.2000 |
| `p_ref` Recall @ 0.50 | 0.1667 | **0.1333** | -0.0334 |
| `p_ref` Overall Non-Scoring FPR @ 0.50 | 0.0% | **3.3%** | +3.3pp |
| `p_ref` 0-pt Reset FPR @ 0.50 (n=15) | 0.0% (0/15) | **0.0% (0/15)** | +0.0pp |
| `1 - p0` Choice ROC AUC | 0.7089 | **0.7778** | +0.0689 |
| `1 - p0` Choice Brier Score | 0.2342 | **0.2498** | +0.0156 |
| `1 - p0` Choice F1 @ 0.50 | 0.7000 | **0.7059** | +0.0059 |
| 4-Way Choice Accuracy (`0/2/3/4`) | 46.7% | **40.0%** | -6.7pp |
| Positive Finger Value Acc (`2/3/4`, n=30) | 23.3% | **30.0%** | +6.7pp |
| API Spend (USD) | $0.00582 | $0.00726 | $+0.00144 |

### Sub-Experiment 1a Follow-up: V2b Competing-Class Visual Rubric (`gesture_class`)

4-way competing gesture class (`overhead_points` vs `side_advantage` vs `reset_stop_procedural` vs `no_ref_gesture`) on the exact same 60 clips. Incremental spend: **$0.00646**.

| Metric | V2b Competing-Class Rubric |
| --- | ---: |
| `p_overhead_points` ROC AUC | **0.7044** |
| `p_overhead_points` Brier Score | **0.2302** |
| `p_overhead_points` F1 @ 0.50 (Prec / Rec) | **0.5000** (0.7857 / 0.3667) |
| `p_overhead_points` Non-Scoring FPR @ 0.50 | **10.0%** |
| `p_overhead_points` 0-pt Reset FPR @ 0.50 (n=15) | **0.0% (0/15)** |
| `1 - p0` Choice ROC AUC / Brier / F1 | **0.6889** / 0.2442 / 0.7143 |
| 4-Way Choice Acc / Pos Finger Acc | 43.3% / 26.7% |

## Sub-Experiment 1b: `gemini-decision-1` Uniform / Outfit Rubric (50 `train_cal` Matches)

Stratified set: `25` nogi + `25` gi (`100` athletes) across all 4 broadcast families. Total spend: **$0.01586**.

| Slice | Baseline Per-Athlete Acc | V2 Lapel/Belt vs Spandex Acc | Delta |
| --- | ---: | ---: | ---: |
| **No-Gi (`25` matches, `50` athletes)** | 66.0% (33/50) | **78.0% (39/50)** | +12.0pp |
| **Gi (`25` matches, `50` athletes)** | 80.0% (40/50) | **72.0% (36/50)** | -8.0pp |
| **Overall (`50` matches, `100` athletes)** | 73.0% (73/100) | **75.0% (75/100)** | +2.0pp |
| Both-Athletes Match Acc (No-Gi) | 64.0% | **76.0%** | +12.0pp |
| Both-Athletes Match Acc (Gi) | 80.0% | **68.0%** | -12.0pp |

### No-Gi Per-Broadcast Breakdown

| Broadcast Family | Baseline No-Gi Acc | V2 No-Gi Acc | Delta |
| --- | ---: | ---: | ---: |
| `cbjj_hud` | 71.4% (10/14) | **78.6% (11/14)** | +7.1pp |
| `ibjjf_hud` | 41.7% (5/12) | **66.7% (8/12)** | +25.0pp |
| `smoothcomp_pbjjf` | 66.7% (8/12) | **66.7% (8/12)** | +0.0pp |
| `smoothcomp_sauevents` | 83.3% (10/12) | **100.0% (12/12)** | +16.7pp |

### Sub-Experiment 1b Follow-up: V2b Binary Gi-vs-NoGi Gate + Outfit Rubric

Adds a shared-prefill binary `match_uniform_type` (`gi` vs `nogi`) gate to eliminate the 4-vs-1 Gi class probability split. Incremental spend: **$0.00982**.

| Slice | Baseline | V2b Binary Gate | Delta vs Baseline |
| --- | ---: | ---: | ---: |
| **No-Gi (`25` matches, `50` athletes)** | 66.0% (33/50) | **76.0% (38/50)** | +10.0pp |
| **Gi (`25` matches, `50` athletes)** | 80.0% (40/50) | **76.0% (38/50)** | -4.0pp |
| **Overall (`50` matches, `100` athletes)** | 73.0% (73/100) | **76.0% (76/100)** | +3.0pp |

## Sub-Experiment 2: `gemini-4-neon` 5fps High-Thinking Referee-Zoom Prompt A/B (20-Match Stress Set)

- **Acceptance Gate Verdict**: **FAIL** (lower 20-match MAE + 0 regressions / 0 new FPs on 10 clean guards).
- **Reused cached v7 Baseline matches**: `8` / 20.
- **Exact Incremental Spend (`pricing.py`)**: **$1.7887** (Baseline new: `$0.4983`, V2: `$1.2905`).

### Aggregate Summary

| Slice | N | Baseline MAE | V2 MAE | Delta MAE | Base Exact % | V2 Exact % | Improved / Regressed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **All 20 Stress Matches** | 20 | 2.2500 | **2.3500** | +0.1000 | 50.0% | **45.0%** | 0 / 1 |
| Big Misses Total (`>2 pt`) | 10 | 4.5000 | **4.5000** | +0.0000 | 0.0% | **0.0%** | 0 / 0 |
| Blowout / Under-Counts | 8 | 4.6250 | **4.6250** | +0.0000 | 0.0% | **0.0%** | 0 / 0 |
| Reset / Over-Count FPs | 2 | 4.0000 | **4.0000** | +0.0000 | 0.0% | **0.0%** | 0 / 0 |
| Clean Regression Guards | 10 | 0.0000 | **0.2000** | +0.2000 | 100.0% | **90.0%** | 0 / 1 (new FP=1) |

### Per-Match Breakdown (All 20 Matches)

| Group | Match ID | GT | Baseline 5fps | V2 5fps | Err Base -> V2 | Delta | V2 Cost |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| `blowout_undercount` | `fac_ibjjf_hud_1TXZKaNWtHE_06454` | [6, 12] | [2, 3] | [2, 3] | 6.5 -> **6.5** | +0.0 | $0.0305 |
| `blowout_undercount` | `fac_ibjjf_hud_xrGlt61mQpU_00252` | [21, 0] | [12, 0] | [12, 0] | 4.5 -> **4.5** | +0.0 | $0.0538 |
| `blowout_undercount` | `fac_cbjj_hud_chfbGb6-kEg_06468` | [0, 17] | [0, 7] | [0, 7] | 5.0 -> **5.0** | +0.0 | $0.0653 |
| `blowout_undercount` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_19340` | [0, 16] | [0, 8] | [0, 8] | 4.0 -> **4.0** | +0.0 | $0.0596 |
| `blowout_undercount` | `fac_cbjj_hud_chfbGb6-kEg_02854` | [0, 22] | [0, 11] | [0, 11] | 5.5 -> **5.5** | +0.0 | $0.0719 |
| `blowout_undercount` | `fac_ibjjf_hud_1TXZKaNWtHE_04450` | [27, 0] | [17, 0] | [17, 0] | 5.0 -> **5.0** | +0.0 | $0.0618 |
| `blowout_undercount` | `fac_cbjj_hud_KferX2roQCo_02416` | [4, 7] | [2, 12] | [2, 12] | 3.5 -> **3.5** | +0.0 | $0.1227 |
| `blowout_undercount` | `fac_ibjjf_hud_1TXZKaNWtHE_01472` | [12, 0] | [6, 0] | [6, 0] | 3.0 -> **3.0** | +0.0 | $0.0227 |
| `reset_fp` | `fac_cbjj_hud_KferX2roQCo_19220` | [7, 0] | [14, 0] | [14, 0] | 3.5 -> **3.5** | +0.0 | $0.1464 |
| `reset_fp` | `fac_cbjj_hud_XYDpt34co0U_14060` | [0, 0] | [9, 0] | [9, 0] | 4.5 -> **4.5** | +0.0 | $0.0618 |
| `regression_guard` | `fac_cbjj_hud_chfbGb6-kEg_06896` | [0, 0] | [0, 0] | [0, 0] | 0.0 -> **0.0** | +0.0 | $0.0148 |
| `regression_guard` | `fac_ibjjf_hud_1TXZKaNWtHE_08304` | [0, 0] | [0, 0] | [0, 0] | 0.0 -> **0.0** | +0.0 | $0.0094 |
| `regression_guard` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_10154` | [0, 0] | [0, 0] | [0, 0] | 0.0 -> **0.0** | +0.0 | $0.0086 |
| `regression_guard` | `fac_ibjjf_hud_xrGlt61mQpU_03152` | [2, 0] | [2, 0] | [2, 0] | 0.0 -> **0.0** | +0.0 | $0.0806 |
| `regression_guard` | `fac_smoothcomp_sauev_k7OEkJf1aVM_10308` | [2, 0] | [2, 0] | [2, 0] | 0.0 -> **0.0** | +0.0 | $0.0186 |
| `regression_guard` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_06374` | [2, 0] | [2, 0] | [6, 0] | 0.0 -> **2.0** | +2.0 | $0.1526 |
| `regression_guard` | `fac_smoothcomp_pbjjf_yuElt4tL9WY_13492` | [0, 3] | [0, 3] | [0, 3] | 0.0 -> **0.0** | +0.0 | $0.1087 |
| `regression_guard` | `fac_smoothcomp_sauev_k7OEkJf1aVM_13410` | [0, 3] | [0, 3] | [0, 3] | 0.0 -> **0.0** | +0.0 | $0.0298 |
| `regression_guard` | `fac_cbjj_hud_KferX2roQCo_04530` | [5, 0] | [5, 0] | [5, 0] | 0.0 -> **0.0** | +0.0 | $0.0590 |
| `regression_guard` | `fac_smoothcomp_sauev_k7OEkJf1aVM_03068` | [0, 5] | [0, 5] | [0, 5] | 0.0 -> **0.0** | +0.0 | $0.1119 |
