# `train_v1` (`153` Adult HD Matches) `a518b42` L4 Feature Cache & `hand_student_v2` Telemetry

- **Protocol**: `strict_train_v1_only_a518b42 (zero calibration/heldout overlap, masked_v2 HD only)`
- **Dataset**: `knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_v1.jsonl` (`153` matches across `35` disjoint streams; `110` at 1080p, `43` at 720p)
- **Code Commit**: `a7b3a38` (includes `a518b42` proximity-gated `ActiveMatRoleTracker` and `cb092ca` MAD hand-crop span trim)
- **GCS Materialized Cache**: `gs://rollmetrics-ibjjf-vault/feature_cache/fx2-train-v1-a518b42-6fps/`
- **Local Synced Cache**: `data/runtime/feature_cache/fx2-train-v1-a518b42-6fps/` (`798.3 MiB` / `873M`, `153/153`, verified with `resolve_bout_npz_path`)
- **Cloud Run L4 Execution (`europe-west4`)**:
  - Extract (`15x L4`, 3 workers/GPU): `rollmetrics-fx2-trnv1-a518b42-gpu-ws52s` (`920.3s` / `15.3 min`)
  - `hand_student_v2` Multiframe Rescore (`12x L4`): `rollmetrics-rescore-trnv1-a518b42-gpu-gjt7w` (`95.4s` / `1.6 min`)
  - Combined Wall / Estimated GPU Cost: `16.9 min`, `~$5.53-$6.51` (`$0.00` Gemini API spend)

## Overall Quality Telemetry (`153 / 153` Matches)

| Metric | Value |
| --- | ---: |
| Verified matches (`features.npz` + schema OK) | `153 / 153` (`100.0%`) |
| Matches with `>= 1` captured raise | `149 / 153` (`97.4%`) |
| Total sampled frames (`6 fps`) | `305,490` |
| Referee visible fraction | `91.89%` |
| Referee track switches (total / per bout) | `5,648` (`36.92 / bout`) |
| Total `r_frame` crops / `dr_t` dense crops | `21,902` (`143.2 / bout`) / `55,099` (`360.1 / bout`) |
| Blown-up hand crops (`side > 3.5 * forearm`) | `185 / 21,902` (`0.84%`) |
| Oversized hand crops (`side > 220 px`) | `414 / 21,902` (`1.89%`) |
| `hand_student_v2` scored tile coverage (`r_ps`, `r_pv`, `r_emb` float16 768-d) | `21,902 / 21,902` (`100.0%`) |
| Mean `p_points` / `frac(p_points >= 0.40)` / Mean `p_unusable` | `0.1988` / `18.52%` / `0.2976` |

## Per-Broadcast Family Breakdown

| Broadcast Family | N | Ref Vis % | Ref Switches / Bout | `r_frame` / Bout | Blown-Up (`> 3.5x` FA) | Oversized (`> 220 px`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cbjj_hud` | 45 | 97.71% | 39.73 | 171.2 | 49 | 63 |
| `ibjjf_hud` | 42 | 92.50% | 34.52 | 169.2 | 73 | 272 |
| `smoothcomp_pbjjf` | 28 | 70.95% | 27.21 | 82.6 | 26 | 9 |
| `smoothcomp_sauevents` | 38 | 97.40% | 43.37 | 125.7 | 37 | 70 |
