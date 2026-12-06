#!/usr/bin/env bash
set -euo pipefail

# Build, deploy, and run the 50-way parallel Cloud Run Job for RollMetrics CV referee evals.
# Usage:
#   ./scripts/deploy_and_run_cv_job.sh [PROJECT_ID] [REGION] [TASKS] [SPLIT] [GCS_OUTPUT_PREFIX]
# Example:
#   ./scripts/deploy_and_run_cv_job.sh collyder-74093 us-central1 50 calibration gs://rollmetrics-ibjjf-vault/cv_eval_shards/v2.2_cal

PROJECT_ID="${1:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${2:-us-central1}"
TASKS="${3:-50}"
SPLIT="${4:-calibration}"
GCS_OUT="${5:-gs://rollmetrics-ibjjf-vault/cv_eval_shards/v2.2_${SPLIT}}"
JOB_NAME="rollmetrics-cv-eval"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/cloud-run-source-deploy/${JOB_NAME}:latest"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: pass PROJECT_ID or configure gcloud default project." >&2
  exit 1
fi

echo "==> Building ${IMAGE} via Cloud Build (E2_HIGHCPU_8)..."
gcloud builds submit \
  --project "${PROJECT_ID}" \
  --config cloudbuild.cv-job.yaml \
  --ignore-file .dockerignore \
  --substitutions "_IMAGE=${IMAGE}" \
  .

echo "==> Deploying Cloud Run Job ${JOB_NAME} (${TASKS} parallel tasks, 4 vCPU / 8 GiB)..."
gcloud run jobs deploy "${JOB_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --image "${IMAGE}" \
  --tasks "${TASKS}" \
  --parallelism "${TASKS}" \
  --cpu 4 \
  --memory 8Gi \
  --task-timeout 3600s \
  --max-retries 1 \
  --args="--dataset,/app/knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset.jsonl,--splits,/app/knowledge_base/evals/scoreboard_v2/snapshots/v2.2/splits.json,--split,${SPLIT},--model-dir,/app/models,--output,${GCS_OUT}"

echo "==> Executing ${JOB_NAME}..."
gcloud run jobs execute "${JOB_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --wait

echo "==> Done! Shards written to ${GCS_OUT}/"
