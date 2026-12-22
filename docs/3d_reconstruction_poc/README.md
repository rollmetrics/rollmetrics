# RollMetrics 3D Two-Body BJJ Reconstruction PoC (`v1` to `v7` Retrospective & Benchmark)

Engineering retrospective, multi-model quantitative benchmark, and architectural assessment of monocular `3D` two-fighter Brazilian Jiu-Jitsu physics reconstruction across `v1` through `v7` on two `1080p` `30.0 fps` `Train-322` NoGi matches (`14.0 s` / `420` frames each, `840` frames total; `100%` HUD-masked video, `0` `Dev-Val-87` and `0` `Heldout-103` overlap).

---

## 1. Iteration Progression (`v1` through `v7`)

| Version | Core Stack | Key Unlock | Observed Limitation / Why We Iterated |
| :--- | :--- | :--- | :--- |
| **`v1`** | `RTMW3D-x` (`133`-pt ONNX) + `16`-capsule PyTorch SDF + `3D` Gauss Linking Integral (`Lk`) | Proved topological guard vs pass separation (`\|Lk\| ~ 1.0` to `0.03`) | Coarse cylinder mannequins, no skin geometry |
| **`v2`** | `Multi-HMR ViT-L 672` + `Anny v0.6.2` (`13,718`-vertex LBS mesh, `75` bones) + `2x` SSAA Phong renderer | Realistic anatomical human mesh geometry | Single-frame athlete swaps and mat depth misalignment |
| **`v3`** | Per-frame `SAM 2.1-Tiny` silhouettes + mat-line camera calibration + `MuJoCo 4.x` welds + `24`-state Viterbi | Rashguard-matched identities, `.glb` export, `24`-state timeline | `4` to `8 fps` too choppy; referee hijack in Match 1 |
| **`v4`** | Native `30.0 fps` 3-object `SAM 2.1-Large VideoPredictor` referee erasure + `RTMW-133` chirality + `1 Hz` supine/prone tables | **`0 / 840` referee hijacks**, `99.69%` torso orientation accuracy | Per-frame `mj_resetData` (`419` resets) caused `5,475 m/s^3` limb jitter |
| **`v5`** | Unbroken `480 Hz` `MuJoCo` (`0` resets, `13,440` steps) + `C^2` cubic B-spline + locked tripod cameras | Cut jerk **`-98.5%`** (`82.5 m/s^3`) and `0.00 deg` hinge error | Fake `6-DoF` pelvis sky-hook (`920 N`) levitated `77%` of weight (`352.9 N` vs `1,526.4 N` `2Mg`); `2D` silhouette loss drifted `32.5 px` off athletes |
| **`v6`** | `Sapiens-Pose-1B` (`308` Goliath landmarks) + `CoTracker3` `2D` camera rays + `21`-body rig + `0.0 N` pelvis root actuation + `0.0` silhouette weight | **`0.0 N / 0.0 N*m` root force**, **`99.71%` `2Mg` mat load** (`1,522.0 N`), **`10.96 px`** `35`-landmark ray fit, `3.77e-15` momentum leak | Overhead `90 deg` view revealed `0.40 to 0.77 m` camera-depth ghost-wrestling split, backward hip/spine folding from symmetric ball cones, disabled self-collision (`32,692` overlaps), `113` flip frames, and `519 m/s^3` jerk |
| **`v7` (WIP)** | Asymmetric `3`-axis clinical ROM hinges + intra-fighter self-collision + `Sapiens-Normal-1B` + differentiable `Z`-buffer occlusion ordering + `C^2` motor prior (landed in `backend/rollmetrics/video/reconstruction_3d*.py`) | Eliminated backward ROM folds (`0` violations), self-penetration (`0` > `0.5 cm`), and upside-down flips (`0 / 840`); side-control window reached `12.7 to 13.6 px`, `174 m/s^3` jerk, `0.07 to 0.08 m` torso depth | Full-clip single-camera `10.5 deg` MPC remains slow (`15+ min` per `14s` clip) and fights severe monocular occlusion tradeoffs (`30 to 63 px` drift in pre-repair full pass); paused to reassess strategy |

---

## 2. Quantitative Multi-Model Benchmark (`840` Native `30.0 fps` Frames)

All runnable baselines were scored with identical formulas on `19` matched body and toe joints (`Reproj19`), engaged torso depth separation (`\|dY\|`), clinical ROM limits, intra-fighter non-adjacent sphere self-penetration (`> 1.5 cm`), `3D` joint jerk, torso supine/prone accuracy, and `128x128` per-pixel `Z`-buffer occlusion ordering against `SAM 2` masks and `Sapiens-Normal-1B` surface normals:

| Model / Pipeline | Reproj19 (px) | Engaged `\|dY\|` Mean / Max (m) | ROM Viol. Frames | Self-Pen `>1.5cm` Events | Mean Jerk (`m/s^3`) | Supine/Prone Acc (%) | Flip Frames | Z-Buffer Order Acc (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTMW3D-x** (2024 3D SimCC ONNX, L4 CUDA) | `16.46` | `0.670 / 5.453` | `503` | `N/A` | `26,584.8` | `67.90` | `226` | `N/A` |
| **Multi-HMR Anny** (2024 ViT-L 672, L4 CUDA) | `67.38` | `0.929 / 3.822` | `3` | `3,681` | `38,201.7` | `58.20` | `344` | `48.48` |
| **`v4`** (`30 fps` Per-Frame Welds) | `23.70` | `0.090 / 0.313` | `173` | `44,003` | `5,474.8` | `99.69` | `0` | `52.77` |
| **`v5`** (`480 Hz` `15`-Body, Root Wrench) | `30.46` | `0.190 / 0.468` | `144` | `32,487` | `82.5` | `99.75` | `0` | `63.23` |
| **`v6`** (`480 Hz` `21`-Body, `0 N` Root, `0.0` Sil) | `14.32` (`10.96` on 35) | `0.405 / 0.773` | `150` | `32,692` | `519.1` | `95.10` | `113` | `71.39` |

---

## 3. 2024 to 2026 External Research Model Feasibility Audit (Live Probing)

Probed directly on local `.venv_v3` (Python `3.12`) and Cloud Run NVIDIA L4 GPU (`Python 3.11`, `PyTorch 2.5.1+cu124`, CUDA `12.4`), with zero synthetic substitutes:

1. **Meta `Sapiens-Pose-1B` (`308` Goliath landmarks) & `Sapiens-Normal-1B` + `CoTracker3`:** Fully public (`HTTP 200`), ran cleanly at `30.0 fps` on `2x` Cloud Run L4 GPUs (`~6 min` for `1,680` crops), providing sharp `2D` anatomical rays and crisp surface normals (`0.64 to 0.67` cosine alignment against posed `Anny` meshes).
2. **Meta `SAM 3D Body` (`facebook/sam-3d-body-dinov3`) + `SAM-Body4D`:** Highest-leverage drop-in upgrade over `Multi-HMR Anny` (`67.4 px`, `344` flips) because it accepts explicit `SAM 2` mask and keypoint prompts on Meta's anatomical Momentum Human Rig. Currently gated on HuggingFace (`HTTP 401`, requires `HF_TOKEN` after accepting Meta's SAM License).
3. **Meta `ActionMesh` / `ActionMeshV2`:** Rig-free single-subject video-to-animated-mesh `4D` diffusion. Lacks anatomical bones/joints, gravity, and two-body non-penetration; unsuitable as a standalone BJJ physics/position backbone.
4. **`PromptHMR`, `NVlabs/ProtoMotions` + `MaskedMimic`, `MultiPhys` + `InterMimic`, `PhysHMR`, `VideoMimic`, `SkillMimic`:** Blocked in current containers by either gated `SMPL`/`SMPL-X` `.pkl` assets, missing `IsaacLab`/`Genesis`, or deprecated Python `3.8` `IsaacGym` wheels, and lack pre-trained two-fighter close-contact grappling policies.

---

## 4. Key Engineering Lessons & Strategic Next Forks

1. **Why Single-Camera `10.5 deg` Broadcast -> `MuJoCo` Hit Diminishing Returns:** Almost `0%` of public `3D` human models (`AMASS`, `COCO`, `Goliath`, `BEDLAM`) cover entangled horizontal two-body grappling. At a `10.5 deg` camera angle, online `92`-actuator physics shooting must spend `15+` minutes per `14s` clip trading off occluded depth accuracy against natural posture.
2. **Code Preserved on Branch `wip/reconstruction-3d-v7`:**
   - `backend/rollmetrics/video/reconstruction_3d.py`: Unified `3D` evaluation metrics, kinematic outlier/swap gating, and `Z`-buffer occlusion utilities.
   - `backend/rollmetrics/video/reconstruction_3d_rig.py`: Self-contained `21`-body `AnnyMuJoCoRigV7` (asymmetric `3`-axis clinical ROM hinges, intra-fighter self-collision exclusions, `C^2` smooth torque splines) with zero `data/runtime/` imports.
   - `backend/rollmetrics/cli.py` and `backend/tests/test_reconstruction_3d.py`: CLI wiring and `30` unit tests (`ruff check backend` clean).
3. **Recommended Next Strategic Forks:**
   - **Ship proven `2D`/VLM scoring & position timelines into `rollmetrics.ca`** (`0.446` Points MAE, `91.4%` winner accuracy, `24`-state BJJ timeline) and fix `ci.yml` optional `[cv]` deps.
   - **Build real-time matside mode** using `Fast-CV v4` (`88.7 fps`) plus causal position tracking.
   - **Fix `3D` from the data side** via either a `1`-hour `SAM 3D Body` L4 test (with `HF_TOKEN`) or a `4`-phone multi-view academy capture (`~2` hours of live rolling) to auto-triangulate `< 1 cm` `4D` BJJ ground truth.
   - **Release the `512`-match benchmark dataset** via the video-free pointer manifest and derived pose trajectories.
