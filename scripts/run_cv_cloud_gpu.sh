#!/usr/bin/env bash
set -euo pipefail

# Zero-Rebuild NVIDIA L4 GPU Cloud Run CV Grading (full native resolution & native frame rate).
# Usage:
#   ./scripts/run_cv_cloud_gpu.sh <RUN_TAG> [TASKS=3] [MAX_BOUTS=0] [DATASET_LOCAL_PATH] [SPLITS_LOCAL] [YOLO_IMGSZ=1280] [TARGET_FPS=0] [SCOUT_FPS=4.0]
# Example:
#   ./scripts/run_cv_cloud_gpu.sh gpu_pilot15 3 15 knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl

RUN_TAG="${1:?Pass a unique RUN_TAG (e.g. gpu_pilot15)}"
TASKS="${2:-3}"
MAX_BOUTS="${3:-0}"
DATASET_LOCAL="${4:-knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl}"
SPLITS_LOCAL="${5:-knowledge_base/evals/scoreboard_v2/snapshots/v2.2/splits.json}"
YOLO_IMGSZ="${6:-1280}"
TARGET_FPS="${7:-12.0}"
SCOUT_FPS="${8:-4.0}"

PROJECT_ID="$(gcloud config get-value project 2>/dev/null)"
REGION="${ROLLMETRICS_GPU_REGION:-europe-west4}"
JOB_NAME="rollmetrics-cv-eval-gpu"
GCS_BUNDLE_DIR="gs://rollmetrics-ibjjf-vault/cv_code_bundle/${RUN_TAG}"
GCS_SHARD_OUT="gs://rollmetrics-ibjjf-vault/cv_eval_shards/${RUN_TAG}"
MAX_PAR="${ROLLMETRICS_GPU_MAX_PAR:-3}"
# Optional: ROLLMETRICS_GPU_IMAGE (e.g. rollmetrics-cv-gpu:student-v1) and ROLLMETRICS_GPU_EXTRA_ENV
# (comma-separated KEY=VALUE pairs, e.g. ROLLMETRICS_HAND_STUDENT=1,ROLLMETRICS_HAND_STUDENT_SHADOW=1)
IMAGE_ARGS=()
if [[ -n "${ROLLMETRICS_GPU_IMAGE:-}" ]]; then
  IMAGE_ARGS=(--image "${ROLLMETRICS_GPU_IMAGE}")
fi
EXTRA_ENV="${ROLLMETRICS_GPU_EXTRA_ENV:+,${ROLLMETRICS_GPU_EXTRA_ENV}}"
PARALLELISM=$(( TASKS > MAX_PAR ? MAX_PAR : TASKS ))

TMP_BASE="$(mktemp /tmp/rm_cv_gpu_XXXXXX)"
TMP_TAR="${TMP_BASE}.tar.gz"
trap 'rm -f "${TMP_TAR}" "${TMP_BASE}"' EXIT

echo "==> [1/3] Packing & uploading live Python CV code + dataset (${DATASET_LOCAL}) to ${GCS_BUNDLE_DIR} (<2s)..."
if [[ "${SPLITS_LOCAL}" != "none" && -f "${SPLITS_LOCAL}" ]]; then
  COPYFILE_DISABLE=1 tar -czf "${TMP_TAR}" backend/rollmetrics "${SPLITS_LOCAL}"
  SPLITS_ARG=",--splits,/tmp/hotcode/${SPLITS_LOCAL}"
else
  COPYFILE_DISABLE=1 tar -czf "${TMP_TAR}" backend/rollmetrics
  SPLITS_ARG=""
fi
gcloud storage cp "${TMP_TAR}" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null
gcloud storage cp "${DATASET_LOCAL}" "${GCS_BUNDLE_DIR}/dataset.jsonl" >/dev/null

EXTRA_ARGS=""
if [[ "${MAX_BOUTS}" -gt 0 ]]; then
  EXTRA_ARGS=",--max-bouts,${MAX_BOUTS}"
fi

MODE_ARGS="--scout-fps,${SCOUT_FPS},--target-fps,${TARGET_FPS}"
if [[ "${SCOUT_FPS}" == "0" || "${SCOUT_FPS}" == "0.0" ]]; then
  MODE_ARGS="--no-coarse-to-fine,--target-fps,${TARGET_FPS}"
fi

echo "==> [2/3] Launching ${TASKS} NVIDIA L4 GPU tasks (parallelism=${PARALLELISM}, region=${REGION}, imgsz=${YOLO_IMGSZ}, scout_fps=${SCOUT_FPS}, zoom_fps=${TARGET_FPS})..."
gcloud run jobs update "${JOB_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --tasks "${TASKS}" \
  --parallelism "${PARALLELISM}" \
  ${IMAGE_ARGS[@]+"${IMAGE_ARGS[@]}"} \
  --set-env-vars "ROLLMETRICS_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,ROLLMETRICS_DATASET_URI=${GCS_BUNDLE_DIR}/dataset.jsonl,ROLLMETRICS_CV_DEVICE=cuda:0,ROLLMETRICS_YOLO_IMGSZ=${YOLO_IMGSZ},ROLLMETRICS_BATCH_SIZE=32,ROLLMETRICS_CV_PIPELINE=${ROLLMETRICS_CV_PIPELINE:-legacy}${EXTRA_ENV}" \
  --args="--dataset,/tmp/hot_dataset.jsonl${SPLITS_ARG},--split,calibration,--model-dir,/app/models,--device,cuda:0,${MODE_ARGS},--yolo-imgsz,${YOLO_IMGSZ},--batch-size,32,--output,${GCS_SHARD_OUT}${EXTRA_ARGS}" >/dev/null

gcloud run jobs execute "${JOB_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --wait

echo "==> [3/3] Downloading & aggregating GPU shards from ${GCS_SHARD_OUT}..."
LOCAL_OUT="benchmarks/scoreboard_v2/cloud_runs/${RUN_TAG}"
mkdir -p "${LOCAL_OUT}/shards"
gcloud storage cp -r "${GCS_SHARD_OUT}/*.json" "${LOCAL_OUT}/shards/" >/dev/null
.venv/bin/python -c "
import json, sys
from pathlib import Path
sys.path.insert(0, 'backend')
from rollmetrics.video.cv_batch_job import aggregate_shard_results
shards = [json.loads(p.read_text()) for p in sorted(Path('${LOCAL_OUT}/shards').glob('*.json'))]
agg = aggregate_shard_results(shards)
Path('${LOCAL_OUT}/summary.json').write_text(json.dumps(agg, indent=2) + '\n')
print(json.dumps(agg, indent=2))
"
