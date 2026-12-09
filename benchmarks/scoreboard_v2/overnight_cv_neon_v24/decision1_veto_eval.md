# RollMetrics `gemini-decision-1` Targeted Dispute-Veto Evaluation (v2.4 Clean 216)

Generated UTC: `2026-12-09T12:41:40.558508+00:00`

## API Spend & Zero-Leakage Audit
- **Total `gemini-decision-1` clips evaluated**: `110` across `78` matches (`neon_only=68`, `v5_rescue=8`, `agreed_val_disagree=34`).
- **Total `gemini-decision-1` input tokens**: `109,656` | **Total actual spend**: **$0.01098** (`$0.00010`/clip, `$0.00005`/match across 216 bouts; cap `$0.50`).
- **Mean latency per clip**: `1200 ms` | **Safety-blocked clips**: `0`.
- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), temp MP4s unlinked in `finally:`, zero heldout access.

## Headline Comparison vs `caccf88` Baseline (All 216 Clean v2.4 Matches)

| System | Escalation | Total $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure CV v5 ($0) | 0.0% (0) | $0.0000 ($0.0000) | **0.8542** | 0.8681 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 99.2% |
| `caccf88` Base: L2A + State Graph (100%) | 100.0% (216) | $0.0411 ($0.0629) | **0.7130** | 0.7269 | 0.00 | 1.00 | 2.00 | 3.12 | 61.1% | 77.8% | 93.5% | 98.6% |
| `caccf88` + Decision-1 Nested-OOF (100%, LOVO) | 100.0% (216) | $0.0411 ($0.0630) | **0.6644** | 0.6736 | 0.00 | 1.00 | 2.00 | 3.00 | 63.9% | 79.2% | 93.5% | 99.3% |
| `caccf88` + Decision-1 Nested-OOF (100%, LOFO) | 100.0% (216) | $0.0411 ($0.0630) | **0.6759** | 0.6852 | 0.00 | 1.00 | 2.00 | 3.00 | 63.4% | 78.7% | 93.5% | 99.3% |
| `caccf88` Base: Rule Gate ~50% (LOVO) | 49.5% (107) | $0.0247 ($0.0377) | **0.7292** | 0.7431 | 0.00 | 1.00 | 2.00 | 3.12 | 60.2% | 78.2% | 91.7% | 98.5% |
| **Rule Gate + L2A + SG + Decision-1 ~50% (LOVO)** | 49.5% (107) | $0.0247 ($0.0377) | **0.7407** | 0.7500 | 0.00 | 1.00 | 2.00 | 3.12 | 59.3% | 77.8% | 91.2% | 99.2% |
| `caccf88` Base: Rule Gate ~75% (LOVO) | 74.5% (161) | $0.0337 ($0.0516) | **0.7037** | 0.7176 | 0.00 | 1.00 | 2.00 | 3.12 | 62.5% | 77.8% | 93.1% | 98.5% |
| **Rule Gate + L2A + SG + Decision-1 ~75% (LOVO)** | 74.5% (161) | $0.0337 ($0.0516) | **0.6875** | 0.6968 | 0.00 | 1.00 | 2.00 | 3.00 | 63.0% | 78.2% | 93.1% | 99.3% |
| `caccf88` Base: Rule Gate ~75% (LOFO) | 73.1% (158) | $0.0332 ($0.0508) | **0.7083** | 0.7222 | 0.00 | 1.00 | 2.00 | 3.12 | 62.5% | 77.8% | 92.6% | 98.5% |
| **Rule Gate + L2A + SG + Decision-1 ~75% (LOFO)** | 73.1% (158) | $0.0332 ($0.0508) | **0.6921** | 0.7014 | 0.00 | 1.00 | 2.00 | 3.00 | 63.0% | 78.2% | 92.6% | 99.3% |

## 12-Fold Leave-One-Video-Out (LOVO by `video_id`)

| Target Tier | Escalation | Total $/Match (Cons.) | Base MAE (`caccf88`) | **With Decision-1 MAE** | Delta MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0.0% (0) | $0.0000 ($0.0000) | 0.8542 | **0.8542** | +0.0000 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 99.2% |
| Target 25% | 24.5% (53) | $0.0138 ($0.0211) | 0.7917 | **0.7731** | -0.0186 | 0.00 | 1.00 | 2.00 | 3.50 | 56.9% | 78.7% | 90.3% | 99.2% |
| Target 30% | 29.2% (63) | $0.0157 ($0.0239) | 0.7870 | **0.7778** | -0.0092 | 0.00 | 1.00 | 2.00 | 3.50 | 56.9% | 78.7% | 90.3% | 99.2% |
| Target 50% | 49.5% (107) | $0.0247 ($0.0377) | 0.7292 | **0.7407** | +0.0115 | 0.00 | 1.00 | 2.00 | 3.12 | 59.3% | 77.8% | 91.2% | 99.2% |
| Target 65% | 65.3% (141) | $0.0308 ($0.0471) | 0.7060 | **0.6968** | -0.0092 | 0.00 | 1.00 | 2.00 | 3.00 | 62.5% | 78.2% | 92.6% | 99.3% |
| Target 75% | 74.5% (161) | $0.0337 ($0.0516) | 0.7037 | **0.6875** | -0.0162 | 0.00 | 1.00 | 2.00 | 3.00 | 63.0% | 78.2% | 93.1% | 99.3% |
| Target 85% | 84.3% (182) | $0.0383 ($0.0586) | 0.7130 | **0.6806** | -0.0324 | 0.00 | 1.00 | 2.00 | 3.00 | 63.0% | 78.7% | 93.1% | 99.3% |
| Target 100% | 100.0% (216) | $0.0411 ($0.0630) | 0.7130 | **0.6644** | -0.0486 | 0.00 | 1.00 | 2.00 | 3.00 | 63.9% | 79.2% | 93.5% | 99.3% |

### Per-Broadcast Breakdown at ~75% Escalation (`caccf88` Base vs + Decision-1)

| Broadcast Family | N | v5 MAE | `caccf88` Base MAE | **+ Decision-1 MAE** | +D1 Exact % | +D1 <=1 pt | +D1 <=2 pts | +D1 p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.8246 | **0.7719** | 59.6% | 73.7% | 89.5% | 2.20 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8364 | **0.8455** | 56.4% | 78.2% | 90.9% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.8750 | **0.8542** | 56.2% | 75.0% | 91.7% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3036 | **0.3036** | 78.6% | 85.7% | 100.0% | 1.50 |

## 4-Fold Leave-One-Family-Out (LOFO by `hud_template`)

| Target Tier | Escalation | Total $/Match (Cons.) | Base MAE (`caccf88`) | **With Decision-1 MAE** | Delta MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 0% | 0.0% (0) | $0.0000 ($0.0000) | 0.8542 | **0.8542** | +0.0000 | 0.00 | 1.00 | 2.50 | 3.62 | 55.6% | 76.4% | 87.5% | 99.2% |
| Target 25% | 26.4% (57) | $0.0147 ($0.0224) | 0.8009 | **0.8241** | +0.0232 | 0.00 | 1.00 | 2.50 | 4.00 | 56.9% | 77.8% | 88.9% | 100.0% |
| Target 30% | 29.2% (63) | $0.0157 ($0.0239) | 0.7870 | **0.7917** | +0.0047 | 0.00 | 1.00 | 2.25 | 3.62 | 57.9% | 78.2% | 89.8% | 99.2% |
| Target 50% | 49.5% (107) | $0.0247 ($0.0378) | 0.7292 | **0.7477** | +0.0185 | 0.00 | 1.00 | 2.00 | 3.50 | 59.7% | 77.8% | 91.2% | 99.2% |
| Target 65% | 63.9% (138) | $0.0304 ($0.0465) | 0.7106 | **0.7014** | -0.0092 | 0.00 | 1.00 | 2.00 | 3.00 | 62.0% | 78.2% | 92.6% | 99.3% |
| Target 75% | 73.1% (158) | $0.0332 ($0.0508) | 0.7083 | **0.6921** | -0.0162 | 0.00 | 1.00 | 2.00 | 3.00 | 63.0% | 78.2% | 92.6% | 99.3% |
| Target 85% | 84.7% (183) | $0.0385 ($0.0589) | 0.7176 | **0.6921** | -0.0255 | 0.00 | 1.00 | 2.00 | 3.00 | 62.5% | 78.2% | 93.1% | 99.3% |
| Target 100% | 100.0% (216) | $0.0411 ($0.0630) | 0.7130 | **0.6759** | -0.0371 | 0.00 | 1.00 | 2.00 | 3.00 | 63.4% | 78.7% | 93.5% | 99.3% |

### Per-Broadcast Breakdown at ~75% Escalation (`caccf88` Base vs + Decision-1)

| Broadcast Family | N | v5 MAE | `caccf88` Base MAE | **+ Decision-1 MAE** | +D1 Exact % | +D1 <=1 pt | +D1 <=2 pts | +D1 p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 57 | 0.7895 | 0.8246 | **0.7719** | 59.6% | 73.7% | 89.5% | 2.20 |
| `ibjjf_hud` | 55 | 1.0545 | 0.8364 | **0.8455** | 56.4% | 78.2% | 90.9% | 2.00 |
| `smoothcomp_pbjjf` | 48 | 1.0208 | 0.8750 | **0.8542** | 56.2% | 75.0% | 91.7% | 2.00 |
| `smoothcomp_sauevents` | 56 | 0.5804 | 0.3214 | **0.3214** | 78.6% | 85.7% | 98.2% | 1.50 |

## Key Famous Cases (12-Fold LOVO ~75%)

| Match ID | Broadcast | GT | v5 | `caccf88` Base | **+ Decision-1** | Err Base -> +D1 | D1 Clips Summary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | [0, 0] | [4, 0] | [9, 0] | **[5, 0]** | 4.5 -> **2.5** | [d1_vetoed_neon_only=1] neon_only@146s(+3): p_ref=0.44,p0=0.14,ch=3,resig=0.28 ; neon_only@151s(+4): p_ref=0.35,p0=0.41,ch=4,resig=0.41 |
| `fac_cbjj_hud_KferX2roQCo_19220` | `cbjj_hud` | [7, 0] | [13, 0] | [12, 0] | **[12, 0]** | 2.5 -> **2.5** | agreed_val_disagree@353s(+3): p_ref=0.84,p0=0.04,ch=3,resig=0.23 ; neon_only@440s(+3): p_ref=0.51,p0=0.09,ch=3 |
| `fac_ibjjf_hud_1TXZKaNWtHE_03988` | `ibjjf_hud` | [0, 2] | [0, 2] | [0, 2] | **[0, 2]** | 0.0 -> **0.0** | No disputed clips |
| `fac_smoothcomp_pbjjf_uS0oHo6GF2M_09524` | `smoothcomp_pbjjf` | [14, 0] | [14, 0] | [14, 0] | **[14, 0]** | 0.0 -> **0.0** | v5_rescue@38s(+4): p_ref=0.80,p0=0.11,ch=4,resig=0.25 ; v5_rescue@51s(+4): p_ref=0.71,p0=0.14,ch=4,resig=0.30 |
| `fac_smoothcomp_pbjjf_yuElt4tL9WY_20586` | `smoothcomp_pbjjf` | [11, 2] | [6, 0] | [11, 2] | **[11, 2]** | 0.0 -> **0.0** | neon_only@66s(+2): p_ref=0.74,p0=0.08,ch=2 ; agreed_val_disagree@134s(+3): p_ref=0.73,p0=0.06,ch=3 ; neon_only@184s(+4): p_ref=0.82,p0=0.05,ch=4 |
| `fac_smoothcomp_sauev_EMwRvVZX3Vg_19452` | `smoothcomp_sauevents` | [11, 4] | [4, 4] | [11, 4] | **[11, 4]** | 0.0 -> **0.0** | neon_only@239s(+3): p_ref=0.72,p0=0.04,ch=3,resig=0.33 ; neon_only@246s(+4): p_ref=0.29,p0=0.33,ch=4,resig=0.44 |

## Newly Fixed & Regressed Matches (12-Fold LOVO ~75%)

- **Improved bouts**: `7` | **Regressed bouts**: `4`

| Direction | Match ID | Broadcast | GT | `caccf88` Base | + Decision-1 | Err Base -> +D1 | D1 Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_14060` | `cbjj_hud` | [0, 0] | [9, 0] | **[5, 0]** | 4.5 -> **2.5** | [d1_vetoed_neon_only=1] neon_only@146s(+3): p_ref=0.44,p0=0.14,ch=3,resig=0.28 ; neon_only@151s(+4): p_ref=0.35,p0=0.41,ch=4,resig=0.41 |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_03284` | `ibjjf_hud` | [3, 0] | [7, 0] | **[3, 0]** | 2.0 -> **0.0** | [d1_vetoed_neon_only=1] neon_only@200s(+4): p_ref=0.33,p0=0.26,ch=4 |
| IMPROVED | `fac_cbjj_hud_XYDpt34co0U_18800` | `cbjj_hud` | [0, 0] | [7, 0] | **[4, 0]** | 3.5 -> **2.0** | [d1_vetoed_neon_only=1] neon_only@108s(+3): p_ref=0.27,p0=0.37,ch=3 |
| IMPROVED | `fac_cbjj_hud_chfbGb6-kEg_09390` | `cbjj_hud` | [0, 4] | [0, 7] | **[0, 4]** | 1.5 -> **0.0** | [d1_vetoed_neon_only=1] neon_only@152s(+3): p_ref=0.32,p0=0.20,ch=3,resig=0.28 |
| IMPROVED | `fac_ibjjf_hud_1TXZKaNWtHE_17262` | `ibjjf_hud` | [0, 2] | [0, 5] | **[0, 2]** | 1.5 -> **0.0** | [d1_vetoed_neon_only=1] neon_only@157s(+3): p_ref=0.43,p0=0.15,ch=3 |
| IMPROVED | `fac_smoothcomp_pbjjf_yuElt4tL9WY_05882` | `smoothcomp_pbjjf` | [2, 2] | [2, 4] | **[2, 2]** | 1.0 -> **0.0** | [d1_vetoed_neon_only=1] neon_only@202s(+2): p_ref=0.33,p0=0.43,ch=2 |
| IMPROVED | `fac_cbjj_hud_KferX2roQCo_17340` | `cbjj_hud` | [5, 0] | [7, 0] | **[4, 0]** | 1.0 -> **0.5** | [d1_vetoed_neon_only=1] neon_only@596s(+3): p_ref=0.24,p0=0.28,ch=3 |
| REGRESSED | `fac_ibjjf_hud_1TXZKaNWtHE_13970` | `ibjjf_hud` | [10, 0] | [12, 0] | [2, 0] | 1.0 -> 4.0 | [d1_vetoed_neon_only=3] neon_only@255s(+2): p_ref=0.28,p0=0.34,ch=2 ; neon_only@272s(+4): p_ref=0.41,p0=0.17,ch=4,resig=0.26 ; neon_only@285s(+4): p_ref=0.45,p0=0.20,ch=4,resig=0.27 |
| REGRESSED | `fac_cbjj_hud_KferX2roQCo_11888` | `cbjj_hud` | [0, 5] | [0, 5] | [0, 2] | 0.0 -> 1.5 | [d1_vetoed_neon_only=1] neon_only@234s(+3): p_ref=0.33,p0=0.17,ch=3 |
| REGRESSED | `fac_cbjj_hud_KferX2roQCo_00000` | `cbjj_hud` | [5, 0] | [5, 0] | [3, 0] | 0.0 -> 1.0 | [d1_vetoed_neon_only=1] neon_only@132s(+2): p_ref=0.25,p0=0.43,ch=2 |
| REGRESSED | `fac_ibjjf_hud__M8m2YiHlGw_18068` | `ibjjf_hud` | [2, 0] | [2, 0] | [0, 0] | 0.0 -> 1.0 | [d1_vetoed_neon_only=1] neon_only@108s(+2): p_ref=0.28,p0=0.54,ch=0 |
