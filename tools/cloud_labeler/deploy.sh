#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ASSETS_SRC="${LABELER_ASSETS_SRC:-${REPO_ROOT}/data/runtime/hand_crops/train_v1_active_queue}"

PROJECT="${GCP_PROJECT:-rollmetrics}"
REGION="${GCP_REGION:-us-central1}"
SERVICE="${CLOUD_RUN_SERVICE:-rollmetrics-labeler}"
SERVICE_ACCOUNT="${CLOUD_RUN_SA:-rollmetrics-runner@rollmetrics.iam.gserviceaccount.com}"
GOOGLE_CLIENT_ID="${LABELER_GOOGLE_CLIENT_ID:?Set LABELER_GOOGLE_CLIENT_ID}"
ALLOWLIST="${LABELER_ALLOWLIST_EMAILS:?Set LABELER_ALLOWLIST_EMAILS}"
GCS_BUCKET="${LABELER_GCS_BUCKET:-rollmetrics-media-store}"
GCS_PREFIX="${LABELER_GCS_PREFIX:-hand_labels/active_queue_v1}"

if [[ ! -f "${ASSETS_SRC}/crops_meta.jsonl" || ! -f "${ASSETS_SRC}/priority.json" ]]; then
  echo "ERROR: Missing active queue assets in ${ASSETS_SRC}" >&2
  exit 1
fi

STAGE_DIR="$(mktemp -d -t rollmetrics_labeler_stage.XXXXXX)"
cleanup() {
  rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

cp "${SCRIPT_DIR}/Dockerfile" "${STAGE_DIR}/Dockerfile"
cp "${SCRIPT_DIR}/.dockerignore" "${STAGE_DIR}/.dockerignore"
cp "${SCRIPT_DIR}/requirements.txt" "${STAGE_DIR}/requirements.txt"
cp "${SCRIPT_DIR}/app.py" "${STAGE_DIR}/app.py"
cp "${SCRIPT_DIR}/index.html" "${STAGE_DIR}/index.html"
cp "${SCRIPT_DIR}/match_context.html" "${STAGE_DIR}/match_context.html"

mkdir -p "${STAGE_DIR}/assets"
cp "${ASSETS_SRC}/crops_meta.jsonl" "${STAGE_DIR}/assets/"
cp "${ASSETS_SRC}/priority.json" "${STAGE_DIR}/assets/"
if [[ -f "${ASSETS_SRC}/match_context.json" ]]; then
  cp "${ASSETS_SRC}/match_context.json" "${STAGE_DIR}/assets/"
fi
cp -R "${ASSETS_SRC}/gifs" "${STAGE_DIR}/assets/gifs"
cp -R "${ASSETS_SRC}/raw" "${STAGE_DIR}/assets/raw"

echo "Deploying ${SERVICE} from staged context ($(du -sh "${STAGE_DIR}" | awk '{print $1}'))..."
gcloud run deploy "${SERVICE}" \
  --project "${PROJECT}" \
  --region "${REGION}" \
  --source "${STAGE_DIR}" \
  --service-account "${SERVICE_ACCOUNT}" \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 1 \
  --memory 1Gi \
  --cpu 1 \
  --set-env-vars "^|^LABELER_ENV=cloud|LABELER_GOOGLE_CLIENT_ID=${GOOGLE_CLIENT_ID}|LABELER_ALLOWLIST_EMAILS=${ALLOWLIST}|LABELER_GCS_BUCKET=${GCS_BUCKET}|LABELER_GCS_PREFIX=${GCS_PREFIX}"
