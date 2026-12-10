#!/usr/bin/env bash
set -euo pipefail

# Dedicated 1-L4 Cloud Run GPU launcher for Hand Student v2 training + fx2 rescoring.
# Uses a separate job name (`rollmetrics-hand-student-v2-gpu`) so it never collides with
# `rollmetrics-feature-cache-gpu`, and reuses the prebuilt `rollmetrics-cv-gpu:cache-v1` image
# (PyTorch 2.5.1 CUDA 12.4 + DINOv2 hub + onnxruntime-gpu 1.20.2) with zero Docker rebuilds.
#
# Usage:
#   ./scripts/run_hand_student_v2_gpu.sh [RUN_TAG] [MODE]
# Modes:
#   train_and_rescore (default): 5-fold v1 vs v2 S/14 vs v2 B/14 CV + final ONNX export + 254-bout fx2 GPU rescore
#   train_only:                  CV + final ONNX export only
#   rescore_only:                rescore 254-bout fx2 using gs://rollmetrics-ibjjf-vault/models/hand_student_v2

RUN_TAG="${1:-hand_student_v2_$(date +%Y%m%d_%H%M%S)}"
MODE="${2:-train_and_rescore}"

PROJECT_ID="$(gcloud config get-value project 2>/dev/null)"
REGION="${ROLLMETRICS_V2_REGION:-europe-west4}"
TASKS="${ROLLMETRICS_V2_TASKS:-1}"
JOB_NAME="rollmetrics-hand-student-v2-gpu"
IMAGE="${ROLLMETRICS_V2_IMAGE:-us-central1-docker.pkg.dev/collyder-74093/cloud-run-source-deploy/rollmetrics-cv-gpu:cache-v1}"

GCS_DATA_DIR="gs://rollmetrics-ibjjf-vault/hand_student_v2_data"
GCS_MODEL_DIR="${ROLLMETRICS_V2_GCS_MODEL_DIR:-gs://rollmetrics-ibjjf-vault/models/hand_student_v2}"
GCS_OVERLAY_DIR="${ROLLMETRICS_V2_GCS_OVERLAY_DIR:-gs://rollmetrics-ibjjf-vault/feature_cache/fx2_student_v2_overlay}"
GCS_BUNDLE_DIR="gs://rollmetrics-ibjjf-vault/cv_code_bundle/${RUN_TAG}"

LOCAL_DATA="data/runtime/models/hand_student_v2/dataset_v2.npz"
LOCAL_VITB_WEIGHTS="${HOME}/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth"
V23_DATASET="knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
CAL254_IDS_DIR="benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards"

mkdir -p data/runtime/models/hand_student_v2

if [[ "${MODE}" != "rescore_only" ]]; then
  if [[ ! -f "${LOCAL_DATA}" || "${ROLLMETRICS_REPACK_DATA:-0}" == "1" ]]; then
    echo "==> [1/4] Packing dataset_v2.npz (254 human + 1,544 teacher + matched fx2 crops)..."
    .venv/bin/python scripts/train_hand_student_v2.py --pack-data "${LOCAL_DATA}"
  fi
  echo "==> [2/4] Syncing dataset + optional ViT-B weights to ${GCS_DATA_DIR}..."
  if [[ "${ROLLMETRICS_REPACK_DATA:-0}" == "1" ]] || ! gcloud storage ls "${GCS_DATA_DIR}/dataset_v2.npz" >/dev/null 2>&1; then
    gcloud storage cp "${LOCAL_DATA}" "${GCS_DATA_DIR}/dataset_v2.npz" >/dev/null
  else
    echo "    dataset_v2.npz already in GCS (set ROLLMETRICS_REPACK_DATA=1 to overwrite)."
  fi
  if [[ -f "${LOCAL_VITB_WEIGHTS}" ]]; then
    if ! gcloud storage ls "${GCS_DATA_DIR}/dinov2_vitb14_pretrain.pth" >/dev/null 2>&1; then
      gcloud storage cp "${LOCAL_VITB_WEIGHTS}" "${GCS_DATA_DIR}/dinov2_vitb14_pretrain.pth" >/dev/null
    fi
  fi
fi

echo "==> [3/4] Uploading live code + cal254 bout list to ${GCS_BUNDLE_DIR}..."
TMP_DIR="$(mktemp -d /tmp/rm_v2_gpu_XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT
ls "${CAL254_IDS_DIR}"/*.json | xargs -n1 basename | sed 's/\.json$//' > "${TMP_DIR}/cal254_ids.txt"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' -czf "${TMP_DIR}/code.tar.gz" \
  backend/rollmetrics \
  scripts/train_hand_student_v2.py \
  scripts/rescore_fx2_with_student_v2.py \
  "${V23_DATASET}"
gcloud storage cp "${TMP_DIR}/code.tar.gz" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null
gcloud storage cp "${TMP_DIR}/cal254_ids.txt" "${GCS_BUNDLE_DIR}/cal254_ids.txt" >/dev/null

# Self-contained remote GPU runner script uploaded to GCS
cat > "${TMP_DIR}/run_remote.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail

mkdir -p /tmp/v2_work/code /tmp/v2_work/weights /tmp/v2_work/out /tmp/v2_work/overlays /tmp/v2_work/cal254_ids
gcloud storage cp "${RM_CODE_TAR_URI}" /tmp/v2_work/code.tar.gz >/dev/null
tar -xzf /tmp/v2_work/code.tar.gz -C /tmp/v2_work/code
gcloud storage cp "${RM_IDS_URI}" /tmp/v2_work/cal254_ids.txt >/dev/null
while IFS= read -r mid; do
  [[ -n "${mid}" ]] && touch "/tmp/v2_work/cal254_ids/${mid}.json"
done < /tmp/v2_work/cal254_ids.txt

export PYTHONPATH="/tmp/v2_work/code/backend:/tmp/v2_work/code:${PYTHONPATH:-}"
cd /tmp/v2_work/code

python -c "import torch, onnxruntime as ort; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', 'ORT:', ort.get_available_providers())"
python -c "import onnx" 2>/dev/null || pip install --no-cache-dir -q onnx

if [[ "${RM_MODE}" != "rescore_only" ]]; then
  echo "==> Downloading dataset_v2.npz..."
  gcloud storage cp "${RM_DATA_DIR}/dataset_v2.npz" /tmp/v2_work/dataset_v2.npz >/dev/null
  if gcloud storage ls "${RM_DATA_DIR}/dinov2_vitb14_pretrain.pth" >/dev/null 2>&1; then
    gcloud storage cp "${RM_DATA_DIR}/dinov2_vitb14_pretrain.pth" /tmp/v2_work/weights/dinov2_vitb14_pretrain.pth >/dev/null
  fi
  # Symlink baked dinov2_vits14 weights if present
  HUB_CKPT="$(python -c 'import torch; from pathlib import Path; print(Path(torch.hub.get_dir()) / "checkpoints" / "dinov2_vits14_pretrain.pth")')"
  if [[ -f "${HUB_CKPT}" ]]; then
    ln -sf "${HUB_CKPT}" /tmp/v2_work/weights/dinov2_vits14_pretrain.pth
  fi

  echo "==> Running train_hand_student_v2.py..."
  EXTRA_FLAGS=()
  if [[ "${RM_SKIP_VITB:-0}" == "1" ]]; then EXTRA_FLAGS+=(--skip-vitb); fi
  if [[ "${RM_SKIP_V1:-0}" == "1" ]]; then EXTRA_FLAGS+=(--skip-v1); fi
  if [[ "${RM_CROP_SCALE_AUG:-0}" == "1" ]]; then EXTRA_FLAGS+=(--crop-scale-aug); fi
  if [[ -n "${RM_FORCE_BACKBONE:-}" ]]; then EXTRA_FLAGS+=(--force-backbone "${RM_FORCE_BACKBONE}"); fi
  python scripts/train_hand_student_v2.py \
    --data /tmp/v2_work/dataset_v2.npz \
    --out-dir /tmp/v2_work/out \
    --weights-dir /tmp/v2_work/weights \
    --run-suite \
    --upload "${RM_MODEL_DIR}" \
    "${EXTRA_FLAGS[@]}"
else
  echo "==> Downloading existing hand_student_v2 ONNX models from ${RM_MODEL_DIR}..."
  gcloud storage cp "${RM_MODEL_DIR}/student_v2*" /tmp/v2_work/out/ >/dev/null
fi

if [[ "${RM_MODE}" != "train_only" ]]; then
  echo "==> Rescoring 254 v2.3 fx2 bouts on CUDA L4 GPU..."
  python scripts/rescore_fx2_with_student_v2.py \
    --dataset "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl" \
    --ids-from /tmp/v2_work/cal254_ids \
    --model-dir /tmp/v2_work/out \
    --cache-dir /tmp/nonexistent_local_cache \
    --gcs-cache-prefix "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps" \
    --overlay-dir /tmp/v2_work/overlays \
    --gcs-overlay-prefix "${RM_OVERLAY_DIR}" \
    --device cuda:0 \
    --batch-size 64
fi

echo "==> GPU job complete."
EOF
gcloud storage cp "${TMP_DIR}/run_remote.sh" "${GCS_BUNDLE_DIR}/run_remote.sh" >/dev/null

if [[ "${ROLLMETRICS_V2_CROP_SCALE_AUG:-0}" == "1" && "${GCS_MODEL_DIR%/}" == "gs://rollmetrics-ibjjf-vault/models/hand_student_v2" ]]; then
  echo "ERROR: Refusing to overwrite baseline gs://rollmetrics-ibjjf-vault/models/hand_student_v2 with scaleaug; set ROLLMETRICS_V2_GCS_MODEL_DIR to an isolated path." >&2
  exit 2
fi

ENV_VARS="RM_MODE=${MODE},RM_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,RM_IDS_URI=${GCS_BUNDLE_DIR}/cal254_ids.txt,RM_DATA_DIR=${GCS_DATA_DIR},RM_MODEL_DIR=${GCS_MODEL_DIR},RM_OVERLAY_DIR=${GCS_OVERLAY_DIR},RM_SKIP_VITB=${ROLLMETRICS_V2_SKIP_VITB:-0},RM_SKIP_V1=${ROLLMETRICS_V2_SKIP_V1:-0},RM_CROP_SCALE_AUG=${ROLLMETRICS_V2_CROP_SCALE_AUG:-0},RM_FORCE_BACKBONE=${ROLLMETRICS_V2_FORCE_BACKBONE:-}"

echo "==> [4/4] Launching 1-L4 Cloud Run GPU job ${JOB_NAME} (${MODE}, region=${REGION})..."
COMMON=(
  --project "${PROJECT_ID}"
  --region "${REGION}"
  --image "${IMAGE}"
  --tasks "${TASKS}"
  --parallelism "${TASKS}"
  --set-env-vars "${ENV_VARS}"
  --command /bin/bash
  --args="-c,gcloud storage cp ${GCS_BUNDLE_DIR}/run_remote.sh /tmp/run_remote.sh && chmod +x /tmp/run_remote.sh && /tmp/run_remote.sh"
  --max-retries 1
  --task-timeout 2h
)
if gcloud beta run jobs describe "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" >/dev/null 2>&1; then
  gcloud beta run jobs update "${JOB_NAME}" --quiet "${COMMON[@]}" >/dev/null
else
  gcloud beta run jobs create "${JOB_NAME}" --quiet "${COMMON[@]}" \
    --cpu 8 --memory 32Gi --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy >/dev/null
fi

WAIT_FLAG="--wait"
if [[ "${ROLLMETRICS_V2_ASYNC:-0}" == "1" ]]; then
  WAIT_FLAG="--async"
fi
gcloud run jobs execute "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" "${WAIT_FLAG}"
