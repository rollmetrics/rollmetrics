# Pure-CV v5 Overnight Optimization Summary (`fx2-student-v2-6fps`)

- **Protocol**: Strict 12-Fold Leave-One-Venue-Out (LOVO) and 4-Fold Leave-One-Family-Out (LOFO), zero `heldout` access, `>= 720p` HD only (`0` legacy `480p` clips).
- **API Cost**: `$0.00`/match (pure-NumPy runtime checkpoint `temporal_decoder_v1.npz`, `380 KB`, zero PyTorch runtime dependency).
- **Data Used**: All `1,297` rescored HD matches in `gs://rollmetrics-ibjjf-vault/feature_cache/fx2-student-v2-6fps/`:
  - `254` calibration bouts (`v2.4/dataset_hd_cal_verified.jsonl`: `216` single-camera OCR-verified clean eval set; `232` `verified_inclip` clean training pool excluding `22` unverified splices/jump-cuts and repairing `11` mid-match/end-HUD rows with exact `in_clip_verified_points_a/b`)
  - `55` newly harvested adult HD broadcast matches (`train_v1`, 14 unseen tournaments + refined `event_labels_train_v1.jsonl`)
  - `988` `720p` matside matches (`952` `dataset_matside_1075.jsonl` + `36` `dataset_train_gcs_hd_v1.jsonl`) across `151` unseen venues used for fold-safe Pillar 8 semi-supervised self-training.
- **Winning Configuration**: `V5_E3_1_P4ab_hyb5_u115_expcal_cb_w30` (`K=5` diverse multi-dilation/multi-width `P4ab + v2` hybrid `postcal_median` ensemble, asymmetric under-count DP loss `1.15`, clean E-step `em_miss_prob=0.07`, class-balanced Pillar 8 self-training `w=0.30, emb_w=0.25, pos>=0.85, val>=0.80, neg<=0.08`, unlocked 24-point calibration grid).

## Strict 12-Fold LOVO & 4-Fold LOFO Comparison (`v2.4` Clean 216 & Raw 254)

| Stage / Variant | Split | R254 MAE (Exact) | 174 Unseen | C216 Mean | Med | p75 | p90 | p95 | C216 Exact | `<= 1pt` | `<= 2pt` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior Best (`combo_tail_audit` A7a) | LOVO | 1.0965 (50.0%) | 0.8853 | 0.9120 | 0.00 | 1.00 | 2.75 | 3.50 | 53.7% | 75.5% | 86.6% |
| Prior Shipped (`v4_combo_studentv2_trn55`) | LOVO | 1.1240 (49.6%) | 0.9088 | 0.9352 | 0.00 | 1.12 | 3.00 | 3.62 | 53.7% | 75.0% | 85.2% |
| Exp 1A (`ocr_clean` 221 only, `A7a`) | LOVO | 1.1260 (49.2%) | 0.9118 | 0.9444 | 0.00 | 1.50 | 3.00 | 3.50 | 52.8% | 74.5% | 86.1% |
| Exp 1B (`verified_inclip` 232 + `trn55`, `A7a`) | LOVO | 1.1201 (49.6%) | 0.8882 | 0.9306 | 0.00 | 1.00 | 3.00 | 3.50 | 53.7% | 75.5% | 85.6% |
| Exp 1B + Asymmetric DP (`V5_A7a_under120`) | LOVO | 1.0984 (50.0%) | 0.8824 | 0.9028 | 0.00 | 1.00 | 2.50 | 3.62 | 54.6% | 75.5% | 86.6% |
| Exp 2 Control (`V5_ST0_A7a_under115`, `w=0.0`) | LOVO | 1.1024 (50.4%) | 0.8794 | 0.9144 | 0.00 | 1.12 | 2.75 | 3.62 | 54.6% | 75.0% | 86.6% |
| Exp 2 Pillar 8 (`V5_ST1_A7a_under115_w25`, 952) | LOVO | 1.0630 (50.4%) | 0.8676 | 0.8750 | 0.00 | 1.00 | 2.50 | 3.62 | 55.1% | 77.3% | 86.6% |
| Exp 2 Pillar 8 (`V5_ST4_P4ab_hybrid5`, 952) | LOVO | 1.0433 (52.0%) | 0.8676 | 0.8588 | 0.00 | 1.00 | 2.50 | 3.62 | 56.5% | 76.9% | 86.6% |
| **Exp 3 Winner (`V5_E3_1_P4ab_hyb5`, all 1,297)** | **LOVO** | **1.0374 (51.6%)** | **0.8500** | **0.8542** | **0.00** | **1.00** | **2.50** | **3.62** | **55.6%** | **76.4%** | **87.5%** |
| Prior Best (`combo_tail_audit` P4ab) | LOFO | 1.1319 (49.2%) | 0.9382 | 0.9352 | 0.00 | 1.12 | 3.00 | 3.50 | 53.2% | 75.0% | 85.2% |
| Prior Shipped (`v4_combo_studentv2_trn55`) | LOFO | 1.1240 (49.6%) | 0.9000 | - | - | - | - | - | - | - | - |
| Exp 2 Control (`V5_ST0_A7a_under115`, `w=0.0`) | LOFO | 1.1398 (49.2%) | 0.9235 | 0.9560 | 0.00 | 1.12 | 3.00 | 4.12 | 52.8% | 75.0% | 85.6% |
| Exp 2 Pillar 8 (`V5_ST4_P4ab_hybrid5`, 952) | LOFO | 1.1043 (49.6%) | 0.9088 | 0.9190 | 0.00 | 1.12 | 2.50 | 3.62 | 54.2% | 75.0% | 85.2% |
| **Exp 3 Winner (`V5_E3_1_P4ab_hyb5`, all 1,297)** | **LOFO** | **1.1024 (48.4%)** | **0.9059** | **0.9097** | **0.00** | **1.12** | **2.75** | **3.62** | **53.7%** | **75.0%** | **85.2%** |

## Key Findings

1. **Clean-GT Repair (`verified_inclip` 232) + `train_v1` (55)**: Simply dropping all 33 `ocr_verified_clean=False` rows removed 11 high-scoring (`8.55` avg pts vs `5.70`) human-burst-labeled bouts that carry exact `in_clip_verified_points_a/b`, hurting calibration recall (`0.9444`). Repairing those 11 bouts with exact `in_clip_verified_points_a/b` while excluding the 22 unverified splices/jump-cuts and adding `train_v1` (55) recovered baseline accuracy cleanly (`0.9306` LOVO / `0.9444` LOFO).
2. **Pillar 8 Semi-Supervised Self-Training (`-0.0394` pts controlled gain)**: On identical `K=1` settings (`ST0` vs `ST1`), fold-safe 2-round self-training over `952` `720p` matside matches (`654` high-confidence positives with `q>=0.85, v_max>=0.80` + balanced negatives + weighted `r_emb` Ridge refit) cut Clean 216 Mean MAE from `0.9144 -> 0.8750` (`-0.0394` pts) and Raw 254 from `1.1024 -> 1.0630`.
3. **Diverse `K=5` `P4ab + v2` Hybrid + Tail/Calibration Unlock**: Combining multi-dilation/multi-width `K=5` `P4ab + v2` `postcal_median`, asymmetric under-count DP loss (`1.15`), clean E-step (`em_miss_prob=0.07`), class-balanced Pillar 8 value weighting across all `988` `720p` matside matches (`1,297` total HD matches), and the unlocked 24-point calibration grid (`beta` up to `+0.8`) achieved **0.8542 Clean 216 LOVO / 0.9097 Clean 216 LOFO** (**1.0374 Raw 254 LOVO / 1.1024 Raw 254 LOFO**).
4. **Dropped Features**: Extra 10-d `burst_stats` regressed Clean 216 (`0.9306 -> 0.9375`) and was excluded from the shipped v5 model. Supervised `train_gcs_hd_v1` (36 matside bouts with zero timeline events) hurt supervised alignment and was moved to the Pillar 8 unlabeled self-training pool.
