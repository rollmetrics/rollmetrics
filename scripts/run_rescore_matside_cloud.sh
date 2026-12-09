#!/usr/bin/env bash
set -euo pipefail

# Dedicated 15-L4 Cloud Run GPU launcher for rescoring all 988 remaining >= 720p matches
# (952 matside + 36 train_gcs_hd_v1) with `hand_student_v2` (`student_v2_emb.onnx` +
# `student_v2_burst.onnx`), uploading both compact overlays and stripped materialized
# `fx2-student-v2-6fps` feature caches directly to GCS with zero local disk usage.
#
# Uses dedicated job name `rollmetrics-rescore-v2-gpu` so it never collides with
# `rollmetrics-temporal-train-gpu` or `rollmetrics-feature-cache-gpu`, and reuses the
# prebuilt `rollmetrics-cv-gpu:cache-v1` image (CUDA 12.4 + onnxruntime-gpu + httpx).
#
# Usage:
#   ./scripts/run_rescore_matside_cloud.sh <RUN_TAG> [OPTIONS...]
#
# Options:
#   --tasks N          Cloud Run task count (default: 15)
#   --parallelism N    Cloud Run parallelism (default: equals --tasks)
#   --region REGION    Cloud Run region (default: europe-west4)
#   --batch-size N     ONNX CUDA inference batch size (default: 128)
#   --max-bouts N      Optional cap on total bouts for smoke testing (default: 0 = all 988)
#   --overwrite        Recompute even if overlay + materialized files already exist in GCS
#   --wait             Wait for Cloud Run execution to complete (default)
#   --async            Launch execution asynchronously without waiting
#   --dry-run          Validate bundle and print remote script + gcloud commands without launching

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <RUN_TAG> [--tasks 15] [--parallelism 15] [--wait|--async] [--dry-run]" >&2
  exit 2
fi

RUN_TAG="$1"
shift

REGION="${ROLLMETRICS_RESCORE_REGION:-europe-west4}"
JOB_NAME="${ROLLMETRICS_RESCORE_JOB_NAME:-rollmetrics-rescore-v2-gpu}"
IMAGE="${ROLLMETRICS_RESCORE_IMAGE:-us-central1-docker.pkg.dev/collyder-74093/cloud-run-source-deploy/rollmetrics-cv-gpu:cache-v1}"
TASKS="${ROLLMETRICS_RESCORE_TASKS:-15}"
PARALLELISM=""
CPU="${ROLLMETRICS_RESCORE_CPU:-6}"
MEMORY="${ROLLMETRICS_RESCORE_MEMORY:-24Gi}"
BATCH_SIZE="${ROLLMETRICS_RESCORE_BATCH_SIZE:-128}"
MAX_BOUTS=0
OVERWRITE=0
WAIT_MODE=1
DRY_RUN=0

GCS_MODEL_DIR="${ROLLMETRICS_RESCORE_MODEL_URI:-gs://rollmetrics-ibjjf-vault/models/hand_student_v2}"
GCS_SRC_PREFIX="${ROLLMETRICS_RESCORE_SRC_PREFIX:-gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps}"
GCS_OVERLAY_PREFIX="${ROLLMETRICS_RESCORE_OVERLAY_PREFIX:-gs://rollmetrics-ibjjf-vault/feature_cache/fx2_student_v2_overlay}"
GCS_MATERIALIZE_PREFIX="${ROLLMETRICS_RESCORE_MATERIALIZE_PREFIX:-gs://rollmetrics-ibjjf-vault/feature_cache/fx2-student-v2-6fps}"
GCS_SUMMARY_PREFIX="gs://rollmetrics-ibjjf-vault/rescore_runs/${RUN_TAG}"
GCS_BUNDLE_DIR="gs://rollmetrics-ibjjf-vault/cv_code_bundle/rescore_${RUN_TAG}"

MATSIDE_MANIFEST="knowledge_base/evals/scoreboard_v2/train_v1/dataset_matside_1075.jsonl"
TRAIN_HD_MANIFEST="knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_gcs_hd_v1.jsonl"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks)
      TASKS="${2:?--tasks requires an integer}"
      shift 2
      ;;
    --parallelism)
      PARALLELISM="${2:?--parallelism requires an integer}"
      shift 2
      ;;
    --region)
      REGION="${2:?--region requires a value}"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="${2:?--batch-size requires an integer}"
      shift 2
      ;;
    --max-bouts)
      MAX_BOUTS="${2:?--max-bouts requires an integer}"
      shift 2
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    --wait)
      WAIT_MODE=1
      shift
      ;;
    --async)
      WAIT_MODE=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${PARALLELISM}" ]]; then
  PARALLELISM="${TASKS}"
fi

PROJECT_ID="${ROLLMETRICS_GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    PROJECT_ID="collyder-74093"
  else
    echo "ERROR: Could not determine GCP project (set ROLLMETRICS_GCP_PROJECT or run gcloud config set project)" >&2
    exit 1
  fi
fi

TAR_PATHS=(
  backend/rollmetrics
  scripts/rescore_fx2_with_student_v2.py
  scripts/rescore_gcs_cloud_job.py
  "${MATSIDE_MANIFEST}"
  "${TRAIN_HD_MANIFEST}"
)
for p in "${TAR_PATHS[@]}"; do
  if [[ ! -e "${p}" ]]; then
    echo "ERROR: Required path missing: ${p}" >&2
    exit 1
  fi
done

EXTRA_PY_ARGS=(
  --dataset "${MATSIDE_MANIFEST}"
  --dataset "${TRAIN_HD_MANIFEST}"
  --model-dir /tmp/rescore_v2/model
  --gcs-src-prefix "${GCS_SRC_PREFIX}"
  --gcs-overlay-prefix "${GCS_OVERLAY_PREFIX}"
  --gcs-materialize-prefix "${GCS_MATERIALIZE_PREFIX}"
  --gcs-summary-prefix "${GCS_SUMMARY_PREFIX}"
  --mode multiframe
  --device cuda:0
  --batch-size "${BATCH_SIZE}"
  --prefetch-workers 2
  --decode-workers 2
  --upload-workers 3
  --compress-level 1
  --min-height 720
)
if [[ "${MAX_BOUTS}" -gt 0 ]]; then
  EXTRA_PY_ARGS+=(--max-bouts "${MAX_BOUTS}")
fi
if [[ "${OVERWRITE}" == "1" ]]; then
  EXTRA_PY_ARGS+=(--overwrite)
fi

QUOTED_PY_ARGS=""
for tok in "${EXTRA_PY_ARGS[@]}"; do
  QUOTED_PY_ARGS+=" $(printf '%q' "${tok}")"
done

TMP_DIR="$(mktemp -d /tmp/rm_rescore_cloud_XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

cat > "${TMP_DIR}/run_remote.sh" << EOF
#!/usr/bin/env bash
set -euo pipefail

mkdir -p /tmp/rescore_v2/code /tmp/rescore_v2/model
gcloud storage cp "\${RM_CODE_TAR_URI}" /tmp/rescore_v2/code.tar.gz >/dev/null
tar -xzf /tmp/rescore_v2/code.tar.gz -C /tmp/rescore_v2/code

gcloud storage cp \\
  "\${RM_MODEL_DIR}/student_v2_emb.onnx" \\
  "\${RM_MODEL_DIR}/student_v2_burst.onnx" \\
  "\${RM_MODEL_DIR}/student_v2_meta.json" \\
  /tmp/rescore_v2/model/ >/dev/null

export PYTHONPATH="/tmp/rescore_v2/code/backend:/tmp/rescore_v2/code/scripts:\${PYTHONPATH:-}"
cd /tmp/rescore_v2/code

python -c "import torch, onnxruntime as ort; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'ORT:', ort.get_available_providers())"

exec python scripts/rescore_gcs_cloud_job.py${QUOTED_PY_ARGS}
EOF

ENV_VARS="RM_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,RM_MODEL_DIR=${GCS_MODEL_DIR},ROLLMETRICS_CV_DEVICE=cuda:0"
REMOTE_CMD="gcloud storage cp ${GCS_BUNDLE_DIR}/run_remote.sh /tmp/run_remote.sh && chmod +x /tmp/run_remote.sh && /tmp/run_remote.sh"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "==> [DRY RUN] Job: ${JOB_NAME} (project=${PROJECT_ID}, region=${REGION}, tasks=${TASKS}, parallelism=${PARALLELISM})"
  echo "==> [DRY RUN] Image: ${IMAGE}"
  echo "==> [DRY RUN] Bundle URI: ${GCS_BUNDLE_DIR}"
  echo "==> [DRY RUN] Summary URI: ${GCS_SUMMARY_PREFIX}"
  echo "==> [DRY RUN] Generated run_remote.sh:"
  cat "${TMP_DIR}/run_remote.sh"
  echo "==> [DRY RUN] Cloud Run command:"
  echo "gcloud beta run jobs create/update ${JOB_NAME} --project ${PROJECT_ID} --region ${REGION} --image ${IMAGE} --tasks ${TASKS} --parallelism ${PARALLELISM} --cpu ${CPU} --memory ${MEMORY} --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --max-retries 1 --task-timeout 2h --command /bin/bash --args=\"-c,${REMOTE_CMD}\""
  exit 0
fi

echo "==> [1/3] Uploading hot-swap code + 988 HD manifests to ${GCS_BUNDLE_DIR}"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='*heldout*' -czf "${TMP_DIR}/code.tar.gz" "${TAR_PATHS[@]}"
if tar -tzf "${TMP_DIR}/code.tar.gz" | grep -qi "heldout"; then
  echo "ERROR: Heldout file detected inside code.tar.gz; aborting." >&2
  exit 1
fi
TAR_KB="$(du -sk "${TMP_DIR}/code.tar.gz" | awk '{print $1}')"
echo "    code.tar.gz size: ${TAR_KB} KB"
gcloud storage cp "${TMP_DIR}/code.tar.gz" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null
gcloud storage cp "${TMP_DIR}/run_remote.sh" "${GCS_BUNDLE_DIR}/run_remote.sh" >/dev/null

echo "==> [2/3] Deploying ${TASKS}x L4 Cloud Run GPU job ${JOB_NAME} (${REGION}, parallelism=${PARALLELISM}, ${CPU} vCPU / ${MEMORY} RAM)"
COMMON=(
  --project "${PROJECT_ID}"
  --region "${REGION}"
  --image "${IMAGE}"
  --tasks "${TASKS}"
  --parallelism "${PARALLELISM}"
  --cpu "${CPU}"
  --memory "${MEMORY}"
  --gpu 1
  --gpu-type nvidia-l4
  --no-gpu-zonal-redundancy
  --set-env-vars "${ENV_VARS}"
  --command /bin/bash
  --args="-c,${REMOTE_CMD}"
  --max-retries 1
  --task-timeout 2h
)
if gcloud beta run jobs describe "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" >/dev/null 2>&1; then
  gcloud beta run jobs update "${JOB_NAME}" --quiet "${COMMON[@]}" >/dev/null
else
  gcloud beta run jobs create "${JOB_NAME}" --quiet "${COMMON[@]}" >/dev/null
fi

WAIT_FLAG="--wait"
if [[ "${WAIT_MODE}" == "0" ]]; then
  WAIT_FLAG="--async"
fi

echo "==> [3/3] Executing ${JOB_NAME} (${WAIT_FLAG}) -> summaries: ${GCS_SUMMARY_PREFIX}"
gcloud run jobs execute "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" "${WAIT_FLAG}"
