#!/usr/bin/env bash
set -euo pipefail

# Dedicated 12x L4 Cloud Run GPU rescoring runner for `hand_student_v2_scaleaug` on `a518b42` raw caches.
# Rescores BOTH:
#   - cal:      gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cal-a518b42-raw-6fps
#               -> gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cal-a518b42-scaleaug-6fps
#               -> data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps
#   - train_v1: gs://rollmetrics-ibjjf-vault/feature_cache/fx2-train-v1-a518b42-raw-6fps
#               -> gs://rollmetrics-ibjjf-vault/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps
#               -> data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps
#
# Strict isolation: NEVER overwrites baseline `fx2-student-v2-6fps`, `fx2-cal-a518b42-6fps`,
# `fx2-train-v1-a518b42-6fps`, or `models/hand_student_v2`.
#
# Usage:
#   ./scripts/run_rescore_a518b42_scaleaug.sh [cal|train_v1|both] [--tasks 12] [--sync-only] [--dry-run]

TARGET="${1:-both}"
if [[ $# -ge 1 ]]; then
  shift
fi

TASKS="${ROLLMETRICS_SCALEAUG_RESCORE_TASKS:-12}"
REGION="${ROLLMETRICS_SCALEAUG_REGION:-europe-west4}"
IMAGE="${ROLLMETRICS_SCALEAUG_IMAGE:-us-central1-docker.pkg.dev/collyder-74093/cloud-run-source-deploy/rollmetrics-cv-gpu:cache-v1}"
GCS_MODEL_DIR="${ROLLMETRICS_SCALEAUG_MODEL_URI:-gs://rollmetrics-ibjjf-vault/models/hand_student_v2_scaleaug}"
SYNC_ONLY=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks)
      TASKS="${2:?--tasks requires an integer}"
      shift 2
      ;;
    --region)
      REGION="${2:?--region requires a value}"
      shift 2
      ;;
    --sync-only)
      SYNC_ONLY=1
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

PROJECT_ID="${ROLLMETRICS_GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
GCS_CACHE_ROOT="gs://rollmetrics-ibjjf-vault/feature_cache"

TMP_DIR="$(mktemp -d /tmp/rm_scaleaug_rescore_XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

build_code_tar() {
  local tar_path="${TMP_DIR}/code.tar.gz"
  COPYFILE_DISABLE=1 tar --exclude='__pycache__' -czf "${tar_path}" \
    backend/rollmetrics \
    scripts/rescore_fx2_with_student_v2.py \
    scripts/rescore_gcs_cloud_job.py
  echo "${tar_path}"
}

assert_isolated_path() {
  local p="$1"
  case "${p}" in
    *"fx2-student-v2-6fps"*|*"fx2-cal-a518b42-6fps"*|*"fx2-train-v1-a518b42-6fps"*|*"models/hand_student_v2")
      echo "ERROR: Refusing to touch protected baseline path: ${p}" >&2
      exit 2
      ;;
  esac
}

run_one_target() {
  local name="$1"
  local job_name="$2"
  local gcs_manifest="$3"
  local gcs_raw="$4"
  local gcs_overlay="$5"
  local gcs_final="$6"
  local local_final="$7"
  local expected_n="$8"

  assert_isolated_path "${gcs_overlay}"
  assert_isolated_path "${gcs_final}"
  assert_isolated_path "${local_final}"
  assert_isolated_path "${GCS_MODEL_DIR}"

  local run_tag="scaleaug_${name}_$(date +%Y%m%d_%H%M%S)"
  local gcs_bundle="gs://rollmetrics-ibjjf-vault/cv_code_bundle/${run_tag}"
  local gcs_summary="gs://rollmetrics-ibjjf-vault/rescore_runs/${run_tag}"

  if [[ "${SYNC_ONLY}" == "0" ]]; then
    local code_tar
    code_tar="$(build_code_tar)"

    cat > "${TMP_DIR}/run_remote_${name}.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail

mkdir -p /tmp/rescore_sa/code /tmp/rescore_sa/model
gcloud storage cp "\${RM_CODE_TAR_URI}" /tmp/rescore_sa/code.tar.gz >/dev/null
tar -xzf /tmp/rescore_sa/code.tar.gz -C /tmp/rescore_sa/code
gcloud storage cp "\${RM_MANIFEST_URI}" /tmp/rescore_sa/manifest.jsonl >/dev/null

gcloud storage cp \\
  "\${RM_MODEL_DIR}/student_v2_emb.onnx" \\
  "\${RM_MODEL_DIR}/student_v2_burst.onnx" \\
  "\${RM_MODEL_DIR}/student_v2_meta.json" \\
  /tmp/rescore_sa/model/ >/dev/null

export PYTHONPATH="/tmp/rescore_sa/code/backend:/tmp/rescore_sa/code/scripts:\${PYTHONPATH:-}"
cd /tmp/rescore_sa/code

python -c "import torch, onnxruntime as ort; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'ORT:', ort.get_available_providers())"

exec python scripts/rescore_gcs_cloud_job.py \\
  --dataset /tmp/rescore_sa/manifest.jsonl \\
  --model-dir /tmp/rescore_sa/model \\
  --gcs-src-prefix "${gcs_raw}" \\
  --gcs-overlay-prefix "${gcs_overlay}" \\
  --gcs-materialize-prefix "${gcs_final}" \\
  --gcs-summary-prefix "${gcs_summary}" \\
  --mode multiframe \\
  --device cuda:0 \\
  --batch-size 128 \\
  --prefetch-workers 2 \\
  --decode-workers 2 \\
  --upload-workers 3 \\
  --compress-level 1 \\
  --min-height 720
EOF

    local env_vars="RM_CODE_TAR_URI=${gcs_bundle}/code.tar.gz,RM_MANIFEST_URI=${gcs_manifest},RM_MODEL_DIR=${GCS_MODEL_DIR},ROLLMETRICS_CV_DEVICE=cuda:0"
    local remote_cmd="gcloud storage cp ${gcs_bundle}/run_remote.sh /tmp/run_remote.sh && chmod +x /tmp/run_remote.sh && /tmp/run_remote.sh"

    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "==> [DRY RUN] ${name}: ${job_name} (${TASKS}x L4, ${REGION})"
      echo "    Model:       ${GCS_MODEL_DIR}"
      echo "    Manifest:    ${gcs_manifest}"
      echo "    Source:      ${gcs_raw}"
      echo "    Overlay:     ${gcs_overlay}"
      echo "    Materialize: ${gcs_final}"
      echo "    Local sync:  ${local_final}"
      return 0
    fi

    echo "==> [${name} 1/3] Uploading rescore code bundle to ${gcs_bundle}..."
    gcloud storage cp "${code_tar}" "${gcs_bundle}/code.tar.gz" >/dev/null
    gcloud storage cp "${TMP_DIR}/run_remote_${name}.sh" "${gcs_bundle}/run_remote.sh" >/dev/null

    echo "==> [${name} 2/3] Launching ${job_name} (${TASKS}x L4 in ${REGION})..."
    local common=(
      --project "${PROJECT_ID}"
      --region "${REGION}"
      --image "${IMAGE}"
      --tasks "${TASKS}"
      --parallelism "${TASKS}"
      --cpu 6
      --memory 24Gi
      --gpu 1
      --gpu-type nvidia-l4
      --no-gpu-zonal-redundancy
      --set-env-vars "${env_vars}"
      --command /bin/bash
      --args="-c,${remote_cmd}"
      --max-retries 1
      --task-timeout 1h
    )
    if gcloud beta run jobs describe "${job_name}" --project "${PROJECT_ID}" --region "${REGION}" >/dev/null 2>&1; then
      gcloud beta run jobs update "${job_name}" --quiet "${common[@]}" >/dev/null
    else
      gcloud beta run jobs create "${job_name}" --quiet "${common[@]}" >/dev/null
    fi

    gcloud run jobs execute "${job_name}" --project "${PROJECT_ID}" --region "${REGION}" --wait
  fi

  echo "==> [${name} 3/3] Verifying ${expected_n} features.npz in ${gcs_final} and syncing to ${local_final}..."
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "==> [DRY RUN] gcloud storage rsync --recursive ${gcs_final}/ ${local_final}/"
    return 0
  fi
  local gcs_count
  gcs_count="$(gcloud storage ls "${gcs_final}/*/*/features.npz" | wc -l | tr -d ' ')"
  echo "    GCS count: ${gcs_count} / ${expected_n}"
  if [[ "${gcs_count}" -ne "${expected_n}" ]]; then
    echo "ERROR: Expected ${expected_n} materialized features.npz in ${gcs_final}, found ${gcs_count}" >&2
    exit 1
  fi
  mkdir -p "${local_final}"
  gcloud storage rsync --recursive "${gcs_final}/" "${local_final}/" >/dev/null
  local local_count
  local_count="$(find "${local_final}" -name 'features.npz' | wc -l | tr -d ' ')"
  echo "    Local synced: ${local_count} / ${expected_n} ($(du -sh "${local_final}" | awk '{print $1}'))"
}

if [[ "${TARGET}" == "cal" || "${TARGET}" == "both" ]]; then
  run_one_target \
    "cal254" \
    "rollmetrics-rescore-cal-scaleaug-gpu" \
    "gs://rollmetrics-ibjjf-vault/manifests/cal254_v24_a518b42.jsonl" \
    "${GCS_CACHE_ROOT}/fx2-cal-a518b42-raw-6fps" \
    "${GCS_CACHE_ROOT}/fx2_cal_a518b42_scaleaug_overlay" \
    "${GCS_CACHE_ROOT}/fx2-cal-a518b42-scaleaug-6fps" \
    "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps" \
    254
fi

if [[ "${TARGET}" == "train_v1" || "${TARGET}" == "both" ]]; then
  run_one_target \
    "train_v1_153" \
    "rollmetrics-rescore-trnv1-scaleaug-gpu" \
    "gs://rollmetrics-ibjjf-vault/manifests/train_v1_153_a518b42.jsonl" \
    "${GCS_CACHE_ROOT}/fx2-train-v1-a518b42-raw-6fps" \
    "${GCS_CACHE_ROOT}/fx2_train_v1_a518b42_scaleaug_overlay" \
    "${GCS_CACHE_ROOT}/fx2-train-v1-a518b42-scaleaug-6fps" \
    "data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps" \
    153
fi
