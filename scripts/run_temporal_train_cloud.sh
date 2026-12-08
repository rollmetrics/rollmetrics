#!/usr/bin/env bash
set -euo pipefail

# Zero-local-disk Cloud Run L4 GPU launcher for Temporal IBJJF Match Decoder training & Pillar 8 self-training.
# Reuses the prebuilt `rollmetrics-cv-gpu:cache-v1` image (PyTorch 2.5.1 CUDA 12.4 + NumPy + httpx + gcloud)
# with zero Docker rebuilds and hot-swaps live code + non-heldout manifests via GCS `code.tar.gz`.
#
# Usage:
#   ./scripts/run_temporal_train_cloud.sh <RUN_TAG> [OPTIONS...] [-- <TRAIN_ARGS...>]
#
# Options:
#   --wait                     Wait for Cloud Run job completion and auto-download compact (<5 MB) outputs
#   --async                    Launch job asynchronously without waiting (default unless ROLLMETRICS_TEMPORAL_WAIT=1)
#   --dry-run                  Validate bundle and print remote script + gcloud commands without executing
#   --region REGION            Cloud Run region (default: europe-west4, or ROLLMETRICS_TEMPORAL_REGION)
#   --extractor-version VER    Feature cache version (default: fx2-wide-prox-raise-6fps)
#   --download-workers N       Parallel GCS download threads inside container (default: 16)
#   --no-strip-jpegs           Keep raw JPEG hand crops in /tmp/fx_cache (default: strip on download)
#   --no-strip-polygons        Keep segmentation polygon blobs in /tmp/fx_cache (default: strip on download)
#   --extra-manifest PATH      Additional non-heldout JSONL manifest to stage (repeatable)
#   --local-model-dir DIR      Local destination for downloaded .npz/.json checkpoint (default: data/runtime/models/temporal_decoder_v1)
#
# Examples:
#   # 254 cal + 183 multi-venue train_gcs_v1 on 1x L4 GPU and pull compact summary/checkpoint back
#   ./scripts/run_temporal_train_cloud.sh v3_cal_plus_gcs183 --wait -- \
#     --extra-train-dataset knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_gcs_v1.jsonl \
#     --epochs 60
#
#   # All 1,403 bouts (254 cal + 183 GCS + 952 matside) with JPEG/polygon stripping
#   ./scripts/run_temporal_train_cloud.sh v3_all1403 --wait \
#     --extra-manifest knowledge_base/evals/scoreboard_v2/train_v1/dataset_matside_1075.jsonl -- \
#     --extra-train-dataset knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_gcs_v1.jsonl \
#     --epochs 60

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <RUN_TAG> [--wait|--async] [--dry-run] [OPTIONS...] [-- <TRAIN_ARGS...>]" >&2
  exit 2
fi

RUN_TAG="$1"
shift

REGION="${ROLLMETRICS_TEMPORAL_REGION:-europe-west4}"
JOB_NAME="${ROLLMETRICS_TEMPORAL_JOB_NAME:-rollmetrics-temporal-train-gpu}"
IMAGE="${ROLLMETRICS_TEMPORAL_IMAGE:-us-central1-docker.pkg.dev/collyder-74093/cloud-run-source-deploy/rollmetrics-cv-gpu:cache-v1}"
EXTRACTOR_VERSION="${ROLLMETRICS_EXTRACTOR_VERSION:-fx2-wide-prox-raise-6fps}"
GCS_CACHE_ROOT="${ROLLMETRICS_GCS_CACHE_ROOT:-gs://rollmetrics-ibjjf-vault/feature_cache}"
GCS_RUNS_ROOT="${ROLLMETRICS_GCS_RUNS_ROOT:-gs://rollmetrics-ibjjf-vault/temporal_runs}"
LOCAL_MODEL_DIR="${ROLLMETRICS_LOCAL_MODEL_DIR:-data/runtime/models/temporal_decoder_v1}"
WAIT_MODE="${ROLLMETRICS_TEMPORAL_WAIT:-0}"
DRY_RUN=0
DOWNLOAD_WORKERS=16
STRIP_JPEGS=1
STRIP_POLYGONS=1

EXTRA_MANIFESTS=()
FORWARD_ARGS=()
PASSTHROUGH=0

while [[ $# -gt 0 ]]; do
  if [[ "${PASSTHROUGH}" == "1" ]]; then
    FORWARD_ARGS+=("$1")
    shift
    continue
  fi
  case "$1" in
    --)
      PASSTHROUGH=1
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
    --region)
      REGION="${2:?--region requires a value}"
      shift 2
      ;;
    --extractor-version)
      EXTRACTOR_VERSION="${2:?--extractor-version requires a value}"
      shift 2
      ;;
    --download-workers)
      DOWNLOAD_WORKERS="${2:?--download-workers requires a value}"
      shift 2
      ;;
    --no-strip-jpegs)
      STRIP_JPEGS=0
      shift
      ;;
    --no-strip-polygons)
      STRIP_POLYGONS=0
      shift
      ;;
    --extra-manifest)
      EXTRA_MANIFESTS+=("${2:?--extra-manifest requires a path}")
      shift 2
      ;;
    --local-model-dir)
      LOCAL_MODEL_DIR="${2:?--local-model-dir requires a directory}"
      shift 2
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

# Ensure --run-tag is always aligned with RUN_TAG unless explicitly overridden
HAS_RUN_TAG=0
for arg in "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"; do
  if [[ "${arg}" == "--run-tag" || "${arg}" == --run-tag=* ]]; then
    HAS_RUN_TAG=1
    break
  fi
done
if [[ "${HAS_RUN_TAG}" == "0" ]]; then
  FORWARD_ARGS+=(--run-tag "${RUN_TAG}")
fi

# Reject any heldout path passed via extra manifests or forwarded arguments
for arg in "${EXTRA_MANIFESTS[@]+"${EXTRA_MANIFESTS[@]}"}" "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"; do
  LOWER_ARG="$(printf '%s' "${arg}" | tr '[:upper:]' '[:lower:]')"
  if [[ "${LOWER_ARG}" == *heldout* ]]; then
    echo "ERROR: Refusing heldout argument: ${arg}" >&2
    exit 1
  fi
done

PROJECT_ID="${ROLLMETRICS_GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    PROJECT_ID="collyder-74093"
  else
    echo "ERROR: Could not determine GCP project (run gcloud config set project ... or set ROLLMETRICS_GCP_PROJECT)" >&2
    exit 1
  fi
fi

GCS_BUNDLE_DIR="gs://rollmetrics-ibjjf-vault/cv_code_bundle/temporal_${RUN_TAG}"
GCS_OUTPUT_URI="${GCS_RUNS_ROOT%/}/${RUN_TAG}"
CAL254_IDS_DIR="benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards"

# Assemble allowlisted non-heldout files for hot-swap code.tar.gz (< 2 MB)
TAR_PATHS=(
  backend/rollmetrics
  scripts/cloud_temporal_train_wrapper.py
  scripts/train_temporal_decoder.py
  scripts/eval_event_level.py
)
OPTIONAL_FILES=(
  knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl
  knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl
  knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl
  knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_v1.jsonl
  knowledge_base/evals/scoreboard_v2/train_v1/event_labels_train_v1.jsonl
  knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_gcs_hd_v1.jsonl
  knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_gcs_v1.jsonl
  knowledge_base/evals/scoreboard_v2/train_v1/dataset_matside_1075.jsonl
  knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl
  knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl
  data/runtime/hand_crops/vlm_pilot_v1/prelabels_v1.jsonl
)
for f in "${OPTIONAL_FILES[@]}"; do
  if [[ -f "${f}" ]]; then
    TAR_PATHS+=("${f}")
  fi
done
for f in "${EXTRA_MANIFESTS[@]+"${EXTRA_MANIFESTS[@]}"}"; do
  if [[ -f "${f}" ]]; then
    ALREADY=0
    for existing in "${TAR_PATHS[@]}"; do
      if [[ "${existing}" == "${f}" ]]; then
        ALREADY=1
        break
      fi
    done
    if [[ "${ALREADY}" == "0" ]]; then
      TAR_PATHS+=("${f}")
    fi
  fi
done

# Build safely shell-quoted wrapper arguments for remote execution
WRAPPER_ARGS=(
  --gcs-cache-root "${GCS_CACHE_ROOT}"
  --extractor-version "${EXTRACTOR_VERSION}"
  --cache-dir /tmp/fx_cache
  --gcs-output-uri "${GCS_OUTPUT_URI}"
  --download-workers "${DOWNLOAD_WORKERS}"
)
if [[ "${STRIP_JPEGS}" == "1" ]]; then
  WRAPPER_ARGS+=(--strip-jpegs)
else
  WRAPPER_ARGS+=(--no-strip-jpegs)
fi
if [[ "${STRIP_POLYGONS}" == "1" ]]; then
  WRAPPER_ARGS+=(--strip-polygons)
else
  WRAPPER_ARGS+=(--no-strip-polygons)
fi
for m in "${EXTRA_MANIFESTS[@]+"${EXTRA_MANIFESTS[@]}"}"; do
  WRAPPER_ARGS+=(--extra-manifest "${m}")
done
WRAPPER_ARGS+=(--)
for a in "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"; do
  WRAPPER_ARGS+=("${a}")
done

QUOTED_WRAPPER_ARGS=""
for tok in "${WRAPPER_ARGS[@]}"; do
  QUOTED_WRAPPER_ARGS+=" $(printf '%q' "${tok}")"
done

TMP_DIR="$(mktemp -d /tmp/rm_temporal_cloud_XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

cat > "${TMP_DIR}/run_remote.sh" << EOF
#!/usr/bin/env bash
set -euo pipefail

mkdir -p /tmp/hotcode /tmp/fx_cache
gcloud storage cp "\${RM_CODE_TAR_URI}" /tmp/hotcode/code.tar.gz >/dev/null
tar -xzf /tmp/hotcode/code.tar.gz -C /tmp/hotcode

if [[ -n "\${RM_IDS_URI:-}" ]]; then
  STUB_DIR="/tmp/hotcode/${CAL254_IDS_DIR}"
  mkdir -p "\${STUB_DIR}"
  gcloud storage cp "\${RM_IDS_URI}" /tmp/hotcode/cal254_ids.txt >/dev/null
  while IFS= read -r mid; do
    [[ -n "\${mid}" ]] && : > "\${STUB_DIR}/\${mid}.json"
  done < /tmp/hotcode/cal254_ids.txt
fi

export PYTHONPATH="/tmp/hotcode/backend:/tmp/hotcode/scripts:\${PYTHONPATH:-}"
cd /tmp/hotcode

python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
df -h /tmp || true

exec python scripts/cloud_temporal_train_wrapper.py${QUOTED_WRAPPER_ARGS}
EOF

ENV_VARS="RM_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,RM_IDS_URI=${GCS_BUNDLE_DIR}/cal254_ids.txt,ROLLMETRICS_CV_DEVICE=cuda:0"
REMOTE_CMD="gcloud storage cp ${GCS_BUNDLE_DIR}/run_remote.sh /tmp/run_remote.sh && chmod +x /tmp/run_remote.sh && /tmp/run_remote.sh"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "==> [DRY RUN] Job: ${JOB_NAME} (project=${PROJECT_ID}, region=${REGION}, image=${IMAGE})"
  echo "==> [DRY RUN] Bundle URI: ${GCS_BUNDLE_DIR}"
  echo "==> [DRY RUN] Output URI: ${GCS_OUTPUT_URI}"
  echo "==> [DRY RUN] Tar paths (${#TAR_PATHS[@]}): ${TAR_PATHS[*]}"
  echo "==> [DRY RUN] Generated run_remote.sh:"
  cat "${TMP_DIR}/run_remote.sh"
  echo "==> [DRY RUN] Cloud Run command:"
  echo "gcloud beta run jobs create/update ${JOB_NAME} --project ${PROJECT_ID} --region ${REGION} --image ${IMAGE} --tasks 1 --parallelism 1 --cpu 8 --memory 32Gi --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --max-retries 1 --task-timeout 3h --command /bin/bash --args=\"-c,${REMOTE_CMD}\""
  exit 0
fi

echo "==> [1/3] Uploading hot-swap code + manifests to ${GCS_BUNDLE_DIR}"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='*heldout*' -czf "${TMP_DIR}/code.tar.gz" "${TAR_PATHS[@]}"
if tar -tzf "${TMP_DIR}/code.tar.gz" | grep -qi "heldout"; then
  echo "ERROR: Heldout file detected inside code.tar.gz; aborting." >&2
  exit 1
fi
TAR_KB="$(du -sk "${TMP_DIR}/code.tar.gz" | awk '{print $1}')"
echo "    code.tar.gz size: ${TAR_KB} KB"
gcloud storage cp "${TMP_DIR}/code.tar.gz" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null
gcloud storage cp "${TMP_DIR}/run_remote.sh" "${GCS_BUNDLE_DIR}/run_remote.sh" >/dev/null

if [[ -d "${CAL254_IDS_DIR}" ]]; then
  find "${CAL254_IDS_DIR}" -maxdepth 1 -name '*.json' -exec basename {} .json \; | sort > "${TMP_DIR}/cal254_ids.txt"
  gcloud storage cp "${TMP_DIR}/cal254_ids.txt" "${GCS_BUNDLE_DIR}/cal254_ids.txt" >/dev/null
else
  ENV_VARS="RM_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,ROLLMETRICS_CV_DEVICE=cuda:0"
fi

echo "==> [2/3] Deploying 1x L4 Cloud Run GPU job ${JOB_NAME} (${REGION}, 8 vCPU / 32Gi RAM)"
COMMON=(
  --project "${PROJECT_ID}"
  --region "${REGION}"
  --image "${IMAGE}"
  --tasks 1
  --parallelism 1
  --set-env-vars "${ENV_VARS}"
  --command /bin/bash
  --args="-c,${REMOTE_CMD}"
  --max-retries 1
  --task-timeout 3h
)
if gcloud beta run jobs describe "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" >/dev/null 2>&1; then
  gcloud beta run jobs update "${JOB_NAME}" --quiet "${COMMON[@]}" >/dev/null
else
  gcloud beta run jobs create "${JOB_NAME}" --quiet "${COMMON[@]}" \
    --cpu 8 --memory 32Gi --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy >/dev/null
fi

WAIT_FLAG="--async"
if [[ "${WAIT_MODE}" == "1" ]]; then
  WAIT_FLAG="--wait"
fi

echo "==> [3/3] Executing ${JOB_NAME} (${WAIT_FLAG}) -> outputs: ${GCS_OUTPUT_URI}"
gcloud run jobs execute "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" "${WAIT_FLAG}"

if [[ "${WAIT_MODE}" == "1" ]]; then
  LOCAL_RUN_DIR="benchmarks/scoreboard_v2/cloud_runs/${RUN_TAG}"
  mkdir -p "${LOCAL_RUN_DIR}/shards" "${LOCAL_MODEL_DIR}"
  echo "==> Downloading compact outputs (< 5 MB) from ${GCS_OUTPUT_URI}..."
  for fname in summary.json ablation_report.json run_manifest.json; do
    if gcloud storage ls "${GCS_OUTPUT_URI}/${fname}" >/dev/null 2>&1; then
      gcloud storage cp "${GCS_OUTPUT_URI}/${fname}" "${LOCAL_RUN_DIR}/${fname}" >/dev/null
    fi
  done
  if gcloud storage ls "${GCS_OUTPUT_URI}/shards/" >/dev/null 2>&1; then
    gcloud storage cp -r "${GCS_OUTPUT_URI}/shards/*.json" "${LOCAL_RUN_DIR}/shards/" >/dev/null
  fi
  if gcloud storage ls "${GCS_OUTPUT_URI}/model/" >/dev/null 2>&1; then
    gcloud storage cp "${GCS_OUTPUT_URI}/model/*" "${LOCAL_MODEL_DIR}/" >/dev/null
  fi
  echo "==> Synced compact outputs locally:"
  du -sh "${LOCAL_RUN_DIR}" "${LOCAL_MODEL_DIR}" 2>/dev/null || true
else
  echo "==> Job launched asynchronously. Pull compact outputs when complete with:"
  echo "    gcloud storage cp -r ${GCS_OUTPUT_URI}/* benchmarks/scoreboard_v2/cloud_runs/${RUN_TAG}/"
fi
