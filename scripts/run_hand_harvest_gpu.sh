#!/usr/bin/env bash
set -euo pipefail

# Zero-rebuild L4 GPU referee hand-crop harvest around HUD-labeled windows (training data only).
# Usage: ./scripts/run_hand_harvest_gpu.sh <RUN_TAG> [TASKS=12] [DATASET] [LABELS]

RUN_TAG="${1:?Pass a RUN_TAG (e.g. hand_harvest_v1)}"
TASKS="${2:-12}"
DATASET_LOCAL="${3:-knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl}"
LABELS_LOCAL="${4:-knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl}"

PROJECT_ID="$(gcloud config get-value project 2>/dev/null)"
REGION="${ROLLMETRICS_GPU_REGION:-europe-west4}"
JOB_NAME="rollmetrics-cv-eval-gpu"
GCS_BUNDLE_DIR="gs://rollmetrics-ibjjf-vault/cv_code_bundle/${RUN_TAG}"
GCS_OUT="gs://rollmetrics-ibjjf-vault/hand_crops/${RUN_TAG}"
MAX_PAR="${ROLLMETRICS_GPU_MAX_PAR:-3}"
PARALLELISM=$(( TASKS > MAX_PAR ? MAX_PAR : TASKS ))
EXCLUDE="${ROLLMETRICS_HARVEST_EXCLUDE:-}"
EXCLUDE_ARG=""
if [[ -n "${EXCLUDE}" ]]; then
  EXCLUDE_ARG=",--exclude,${EXCLUDE}"
fi

TMP_BASE="$(mktemp /tmp/rm_harvest_XXXXXX)"
TMP_TAR="${TMP_BASE}.tar.gz"
trap 'rm -f "${TMP_TAR}" "${TMP_BASE}"' EXIT

echo "==> [1/3] Uploading code + labels to ${GCS_BUNDLE_DIR}..."
COPYFILE_DISABLE=1 tar -czf "${TMP_TAR}" backend/rollmetrics "${LABELS_LOCAL}"
gcloud storage cp "${TMP_TAR}" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null
gcloud storage cp "${DATASET_LOCAL}" "${GCS_BUNDLE_DIR}/dataset.jsonl" >/dev/null

echo "==> [2/3] Launching ${TASKS} L4 GPU harvest tasks (parallelism=${PARALLELISM}, region=${REGION})..."
gcloud run jobs update "${JOB_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --tasks "${TASKS}" \
  --parallelism "${PARALLELISM}" \
  --set-env-vars "ROLLMETRICS_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,ROLLMETRICS_DATASET_URI=${GCS_BUNDLE_DIR}/dataset.jsonl,ROLLMETRICS_CV_DEVICE=cuda:0,ROLLMETRICS_JOB_MODE=harvest_hands" \
  --args="--dataset,/tmp/hot_dataset.jsonl,--labels,/tmp/hotcode/${LABELS_LOCAL},--output,${GCS_OUT},--model-dir,/app/models,--device,cuda:0,--fps,8${EXCLUDE_ARG}" >/dev/null

gcloud run jobs execute "${JOB_NAME}" --project "${PROJECT_ID}" --region "${REGION}" --wait

echo "==> [3/3] Downloading crops + metadata from ${GCS_OUT}..."
LOCAL_OUT="data/runtime/hand_crops/${RUN_TAG}"
mkdir -p "${LOCAL_OUT}/raw"
gcloud storage cp "${GCS_OUT}/*.jsonl" "${GCS_OUT}/*.tar" "${LOCAL_OUT}/raw/" >/dev/null
for t in "${LOCAL_OUT}"/raw/*.tar; do tar -xf "$t" -C "${LOCAL_OUT}/raw"; done
cat "${LOCAL_OUT}"/raw/*.jsonl > "${LOCAL_OUT}/crops_meta.jsonl"
echo "crops: $(wc -l < "${LOCAL_OUT}/crops_meta.jsonl") -> ${LOCAL_OUT}"
