#!/usr/bin/env bash
set -euo pipefail

# Per-bout CV feature cache extraction on Cloud Run L4 GPU jobs (resumable, one job per region).
# Usage:
#   ./scripts/run_feature_cache_cloud.sh <RUN_TAG> [TASKS=17] [DATASET] [SPLITS] [EXTRA_ARGS...]
# Env:
#   ROLLMETRICS_FX_REGION   (default europe-west4)      ROLLMETRICS_FX_PARALLELISM (default = TASKS)
#   ROLLMETRICS_FX_IMAGE    (default rollmetrics-cv-gpu:cache-v1)
#   ROLLMETRICS_FX_MODE     feature_extract (default) | feature_parity
#   ROLLMETRICS_FX_WORKERS  worker processes per GPU (default 3)
#   ROLLMETRICS_FX_WAIT=1   block until the execution finishes
# Examples:
#   ./scripts/run_feature_cache_cloud.sh fx_smoke 1 knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl \
#       knowledge_base/evals/scoreboard_v2/snapshots/v2.2/splits.json --max-bouts,3
#   ./scripts/run_feature_cache_cloud.sh fx_full 17 <v2.3 dataset> <v2.3 splits>
# EXTRA_ARGS is comma-separated job args; use ';' inside --only lists (e.g. --only,id1;id2).

RUN_TAG="${1:?Pass a unique RUN_TAG}"
TASKS="${2:-17}"
DATASET_LOCAL="${3:-knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl}"
SPLITS_LOCAL="${4:-knowledge_base/evals/scoreboard_v2/snapshots/v2.2/splits.json}"
EXTRA_ARGS="${5:-}"

PROJECT_ID="$(gcloud config get-value project 2>/dev/null)"
REGION="${ROLLMETRICS_FX_REGION:-europe-west4}"
JOB_NAME="rollmetrics-feature-cache-gpu"
IMAGE="${ROLLMETRICS_FX_IMAGE:-us-central1-docker.pkg.dev/collyder-74093/cloud-run-source-deploy/rollmetrics-cv-gpu:cache-v1}"
MODE="${ROLLMETRICS_FX_MODE:-feature_extract}"
WORKERS="${ROLLMETRICS_FX_WORKERS:-3}"
PARALLELISM="${ROLLMETRICS_FX_PARALLELISM:-${TASKS}}"
GCS_BUNDLE_DIR="gs://rollmetrics-ibjjf-vault/cv_code_bundle/${RUN_TAG}"

TMP_BASE="$(mktemp /tmp/rm_fx_XXXXXX)"
TMP_TAR="${TMP_BASE}.tar.gz"
trap 'rm -f "${TMP_TAR}" "${TMP_BASE}"' EXIT

echo "==> [1/2] Uploading code + dataset to ${GCS_BUNDLE_DIR}"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' -czf "${TMP_TAR}" backend/rollmetrics "${SPLITS_LOCAL}"
gcloud storage cp "${TMP_TAR}" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null
gcloud storage cp "${DATASET_LOCAL}" "${GCS_BUNDLE_DIR}/dataset.jsonl" >/dev/null

if [[ "${MODE}" == "feature_parity" ]]; then
  ARGS="--dataset,/tmp/hot_dataset.jsonl,--splits,/tmp/hotcode/${SPLITS_LOCAL},--model-dir,/app/models,--device,cuda:0,--output,gs://rollmetrics-ibjjf-vault/feature_cache/_parity/${RUN_TAG}"
else
  ARGS="--dataset,/tmp/hot_dataset.jsonl,--splits,/tmp/hotcode/${SPLITS_LOCAL},--model-dir,/app/models,--device,cuda:0,--workers,${WORKERS}"
fi
if [[ -n "${EXTRA_ARGS}" ]]; then
  ARGS="${ARGS},${EXTRA_ARGS}"
fi
ENV_VARS="ROLLMETRICS_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,ROLLMETRICS_DATASET_URI=${GCS_BUNDLE_DIR}/dataset.jsonl,ROLLMETRICS_JOB_MODE=${MODE},ROLLMETRICS_CV_DEVICE=cuda:0,ROLLMETRICS_HAND_STUDENT=1"

echo "==> [2/2] ${MODE}: ${TASKS} L4 tasks (parallelism ${PARALLELISM}, ${WORKERS} workers/GPU) in ${REGION}"
COMMON=(--project "${PROJECT_ID}" --region "${REGION}" --image "${IMAGE}" --tasks "${TASKS}" --parallelism "${PARALLELISM}"
        --set-env-vars "${ENV_VARS}" --args="${ARGS}" --max-retries 1 --task-timeout 3h)
if gcloud beta run jobs describe "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" >/dev/null 2>&1; then
  gcloud beta run jobs update "${JOB_NAME}" --quiet "${COMMON[@]}" >/dev/null
else
  gcloud beta run jobs create "${JOB_NAME}" --quiet "${COMMON[@]}" --cpu 8 --memory 32Gi --gpu 1 --gpu-type nvidia-l4 \
    --no-gpu-zonal-redundancy --command /app/entrypoint_hotswap.sh >/dev/null
fi
WAIT_ARGS=()
if [[ "${ROLLMETRICS_FX_WAIT:-0}" == "1" ]]; then
  WAIT_ARGS=(--wait)
else
  WAIT_ARGS=(--async)
fi
gcloud run jobs execute "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" "${WAIT_ARGS[@]}"
