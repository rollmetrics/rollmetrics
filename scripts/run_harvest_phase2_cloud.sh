#!/usr/bin/env bash
set -euo pipefail

# Build, deploy, smoke-test, execute, and merge RollMetrics Phase 2 harvesting on Cloud Run Jobs.
#
# Usage:
#   scripts/run_harvest_phase2_cloud.sh build
#   scripts/run_harvest_phase2_cloud.sh deploy
#   scripts/run_harvest_phase2_cloud.sh smoke
#   scripts/run_harvest_phase2_cloud.sh run <STAGED_GCS_PREFIX> [TASKS=12] [EXTRA_ARGS...]
#   scripts/run_harvest_phase2_cloud.sh merge <STAGED_GCS_PREFIX>

export PATH="/opt/homebrew/share/google-cloud-sdk/bin:${HOME}/google-cloud-sdk/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"

PROJECT="${ROLLMETRICS_GCP_PROJECT:-collyder-74093}"
REGION="${ROLLMETRICS_HARVEST_REGION:-us-central1}"
JOB="${ROLLMETRICS_HARVEST_JOB:-rollmetrics-harvest-phase2}"
IMAGE="${ROLLMETRICS_HARVEST_IMAGE:-us-central1-docker.pkg.dev/${PROJECT}/cloud-run-source-deploy/${JOB}:latest}"
CPU="${ROLLMETRICS_HARVEST_CPU:-4}"
MEMORY="${ROLLMETRICS_HARVEST_MEMORY:-8Gi}"
TASK_TIMEOUT="${ROLLMETRICS_HARVEST_TIMEOUT:-3600}"
MAX_RETRIES="${ROLLMETRICS_HARVEST_RETRIES:-1}"
OCR_WORKERS="${ROLLMETRICS_HARVEST_OCR_WORKERS:-4}"
ENCODE_WORKERS="${ROLLMETRICS_HARVEST_ENCODE_WORKERS:-2}"
UPLOAD_WORKERS="${ROLLMETRICS_HARVEST_UPLOAD_WORKERS:-5}"
GCS_CLIPS_PREFIX="${ROLLMETRICS_GCS_CLIPS_PREFIX:-gs://rollmetrics-ibjjf-vault/train_clips_hd}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  PY_BIN="python3"
fi

cmd="${1:?Usage: $0 build|deploy|smoke|run|merge ...}"
shift

case "${cmd}" in
  build)
    ctx="$(mktemp -d /tmp/rm_harvest_p2_ctx_XXXXXX)"
    trap 'rm -rf "${ctx}"' EXIT
    mkdir -p \
      "${ctx}/deploy/harvest_phase2" \
      "${ctx}/backend" \
      "${ctx}/scripts" \
      "${ctx}/knowledge_base/evals/scoreboard_v2/factory_staging"
    cp "${REPO_ROOT}/deploy/harvest_phase2/Dockerfile" "${ctx}/deploy/harvest_phase2/"
    cp "${REPO_ROOT}/pyproject.toml" "${REPO_ROOT}/README.md" "${ctx}/"
    cp -R "${REPO_ROOT}/backend/rollmetrics" "${ctx}/backend/rollmetrics"
    find "${ctx}/backend/rollmetrics" -name "__pycache__" -type d -exec rm -rf {} +
    cp "${REPO_ROOT}/scripts/harvest_train_v1.py" "${REPO_ROOT}/scripts/factory_segment_and_label.py" "${ctx}/scripts/"
    cp "${REPO_ROOT}/knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json" \
       "${ctx}/knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json"

    echo "==> Building ${IMAGE} via Cloud Build (project=${PROJECT})"
    gcloud builds submit "${ctx}" \
      --project "${PROJECT}" \
      --config "${REPO_ROOT}/deploy/harvest_phase2/cloudbuild.yaml" \
      --substitutions "_IMAGE=${IMAGE}"
    ;;

  deploy)
    echo "==> Deploying Cloud Run Job ${JOB} (${CPU} vCPU / ${MEMORY}, timeout=${TASK_TIMEOUT}s, project=${PROJECT}, region=${REGION})"
    common=(
      --project "${PROJECT}"
      --region "${REGION}"
      --image "${IMAGE}"
      --cpu "${CPU}"
      --memory "${MEMORY}"
      --task-timeout "${TASK_TIMEOUT}"
      --max-retries "${MAX_RETRIES}"
      --parallelism 0
    )
    if gcloud run jobs describe "${JOB}" --project "${PROJECT}" --region "${REGION}" >/dev/null 2>&1; then
      gcloud run jobs update "${JOB}" --quiet "${common[@]}"
    else
      gcloud run jobs create "${JOB}" --quiet "${common[@]}" --tasks 1
    fi
    ;;

  smoke)
    echo "==> Running 1-task live smoke verification on ${JOB} (${PROJECT} / ${REGION})"
    gcloud run jobs execute "${JOB}" \
      --project "${PROJECT}" \
      --region "${REGION}" \
      --tasks 1 \
      --args="--smoke-test,--gcs-prefix,${GCS_CLIPS_PREFIX}" \
      --wait
    ;;

  run)
    staged_prefix="${1:?Usage: $0 run <STAGED_GCS_PREFIX> [TASKS=12] [EXTRA_ARGS...]}"
    shift
    tasks="12"
    if [[ $# -ge 1 && "$1" =~ ^[0-9]+$ ]]; then
      tasks="$1"
      shift
    fi
    wait_flag="--wait"
    extra_py_args=()
    for arg in "$@"; do
      if [[ "${arg}" == "--async" ]]; then
        wait_flag="--async"
      elif [[ "${arg}" == "--wait" ]]; then
        wait_flag="--wait"
      else
        extra_py_args+=("${arg}")
      fi
    done

    py_args=(
      --process-gcs-staged-prefix "${staged_prefix}"
      --gcs-prefix "${GCS_CLIPS_PREFIX}"
      --ocr-workers "${OCR_WORKERS}"
      --encode-workers "${ENCODE_WORKERS}"
      --upload-workers "${UPLOAD_WORKERS}"
    )
    if [[ ${#extra_py_args[@]} -gt 0 ]]; then
      py_args+=("${extra_py_args[@]}")
    fi
    joined="$(IFS=,; echo "${py_args[*]}")"

    echo "==> Executing ${JOB} (${tasks} parallel tasks) on ${staged_prefix}"
    gcloud run jobs execute "${JOB}" \
      --project "${PROJECT}" \
      --region "${REGION}" \
      --tasks "${tasks}" \
      --args="${joined}" \
      "${wait_flag}"
    ;;

  merge)
    staged_prefix="${1:?Usage: $0 merge <STAGED_GCS_PREFIX>}"
    shift
    shards_prefix="${staged_prefix%/}"
    if [[ "${shards_prefix}" != */_shards ]]; then
      shards_prefix="${shards_prefix}/_shards"
    fi
    echo "==> Merging Cloud Run shards from ${shards_prefix} into local train_v1 manifests"
    "${PY_BIN}" "${REPO_ROOT}/scripts/harvest_train_v1.py" \
      --merge-gcs-shards "${shards_prefix}" "$@"
    ;;

  *)
    echo "ERROR: Unknown command '${cmd}'. Expected: build|deploy|smoke|run|merge" >&2
    exit 2
    ;;
esac
