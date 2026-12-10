#!/usr/bin/env bash
set -euo pipefail

# Parallel Cloud Run L4 GPU feature extraction + hand_student_v2 multiframe rescoring
# for all 254 v2.4 calibration bouts (Clean 216 + verified_inclip 232 + Raw 254)
# using the proximity-gated a518b42 ActiveMatRoleTracker and MAD-trimmed
# hand_center_and_span on HEAD.
#
# Strictly isolated write prefixes (never touches fx2-student-v2-6fps,
# fx2-cb092ca-v2-6fps, fx2-train-v1-a518b42-6fps, or heldout):
#   Manifest:  gs://rollmetrics-ibjjf-vault/manifests/cal254_v24_a518b42.jsonl
#   Raw fx2:   gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cal-a518b42-raw-6fps/
#   Overlays:  gs://rollmetrics-ibjjf-vault/feature_cache/fx2_cal_a518b42_student_v2_overlay/
#   Stripped:  gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cal-a518b42-6fps/
#   Local:     data/runtime/feature_cache/fx2-cal-a518b42-6fps/
#
# Usage:
#   ./scripts/run_extract_cal_a518b42.sh [RUN_TAG] [--stage all|extract|rescore|sync] \
#       [--tasks 15] [--rescore-tasks 12] [--workers 3] [--max-bouts 0] [--wait|--async] [--dry-run]

RUN_TAG="${1:-cal254_a518b42}"
if [[ $# -ge 1 ]]; then
  shift
fi

STAGE="all"
EXTRACT_TASKS="${ROLLMETRICS_CAL_A518B42_TASKS:-15}"
RESCORE_TASKS="${ROLLMETRICS_CAL_A518B42_RESCORE_TASKS:-12}"
WORKERS="${ROLLMETRICS_CAL_A518B42_WORKERS:-3}"
REGION="${ROLLMETRICS_CAL_A518B42_REGION:-europe-west4}"
IMAGE="${ROLLMETRICS_CAL_A518B42_IMAGE:-us-central1-docker.pkg.dev/collyder-74093/cloud-run-source-deploy/rollmetrics-cv-gpu:cache-v1}"
EXTRACT_JOB="rollmetrics-fx2-cal-a518b42-gpu"
RESCORE_JOB="rollmetrics-rescore-cal-a518b42-gpu"
MAX_BOUTS=0
WAIT_MODE=1
DRY_RUN=0

SRC_DATASET="knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
GCS_MANIFEST="gs://rollmetrics-ibjjf-vault/manifests/cal254_v24_a518b42.jsonl"
GCS_MODEL_DIR="gs://rollmetrics-ibjjf-vault/models/hand_student_v2"
GCS_CACHE_ROOT="gs://rollmetrics-ibjjf-vault/feature_cache"
RAW_EXTRACTOR_VER="fx2-cal-a518b42-raw-6fps"
GCS_RAW_PREFIX="${GCS_CACHE_ROOT}/${RAW_EXTRACTOR_VER}"
GCS_OVERLAY_PREFIX="${GCS_CACHE_ROOT}/fx2_cal_a518b42_student_v2_overlay"
GCS_FINAL_PREFIX="${GCS_CACHE_ROOT}/fx2-cal-a518b42-6fps"
LOCAL_FINAL_DIR="data/runtime/feature_cache/fx2-cal-a518b42-6fps"
GCS_BUNDLE_DIR="gs://rollmetrics-ibjjf-vault/cv_code_bundle/${RUN_TAG}"
GCS_RESCORE_SUMMARY="gs://rollmetrics-ibjjf-vault/rescore_runs/${RUN_TAG}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="${2:?--stage requires all|extract|rescore|sync}"
      shift 2
      ;;
    --tasks)
      EXTRACT_TASKS="${2:?--tasks requires an integer}"
      shift 2
      ;;
    --rescore-tasks)
      RESCORE_TASKS="${2:?--rescore-tasks requires an integer}"
      shift 2
      ;;
    --workers)
      WORKERS="${2:?--workers requires an integer}"
      shift 2
      ;;
    --region)
      REGION="${2:?--region requires a value}"
      shift 2
      ;;
    --max-bouts)
      MAX_BOUTS="${2:?--max-bouts requires an integer}"
      shift 2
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

case "${STAGE}" in
  all|extract|rescore|sync) ;;
  *)
    echo "ERROR: Invalid --stage '${STAGE}' (expected all|extract|rescore|sync)" >&2
    exit 2
    ;;
esac

# Isolation guard: never target protected cache prefixes
for target in "${GCS_RAW_PREFIX}" "${GCS_OVERLAY_PREFIX}" "${GCS_FINAL_PREFIX}" "${LOCAL_FINAL_DIR}"; do
  for protected in "fx2-student-v2-6fps" "fx2-cb092ca-v2-6fps" "fx2-train-v1-a518b42-6fps"; do
    if [[ "${target}" == *"${protected}"* ]]; then
      echo "ERROR: Refusing to write to protected prefix ${target}" >&2
      exit 1
    fi
  done
done

PROJECT_ID="${ROLLMETRICS_GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT_ID}" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    PROJECT_ID="collyder-74093"
  else
    echo "ERROR: Could not determine GCP project." >&2
    exit 1
  fi
fi

PY_BIN=".venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  PY_BIN="python3"
fi

TMP_DIR="$(mktemp -d /tmp/rm_cal254_a518b42_XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

MANIFEST_LOCAL="${TMP_DIR}/cal254_v24_a518b42.jsonl"

build_validated_manifest() {
  "${PY_BIN}" - "${SRC_DATASET}" "${MANIFEST_LOCAL}" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

rows = []
seen_mids = set()
clean_count = 0
v1_count = 0
v2_count = 0
for line_no, line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
    if not line.strip():
        continue
    row = json.loads(line)
    mid = str(row.get("match_id") or "").strip()
    if not mid or mid in seen_mids:
        raise SystemExit(f"ERROR: Missing or duplicate match_id at {src}:{line_no}: {mid!r}")
    seen_mids.add(mid)
    split = str(row.get("split") or "").strip().lower()
    if split != "calibration":
        raise SystemExit(f"ERROR: Non-calibration row at {src}:{line_no}: split={split!r}")
    uri = str(row.get("gcs_masked_uri") or "")
    if not uri.startswith("gs://") or "masked" not in uri or "raw.mp4" in uri:
        raise SystemExit(f"ERROR: Unsafe video URI at {src}:{line_no}: {uri!r}")
    if "heldout" in json.dumps(row).lower():
        raise SystemExit(f"ERROR: Heldout marker found in row {mid!r}")
    norm = dict(row)
    stem = Path(uri).stem
    if stem == "masked_v2":
        norm["mask_version"] = "v2"
        v2_count += 1
    elif stem == "masked":
        norm["mask_version"] = "v1"
        v1_count += 1
    else:
        raise SystemExit(f"ERROR: Unexpected masked stem at {src}:{line_no}: {uri!r}")
    if bool(norm.get("gold_hd_singlecam_ocr_clean")):
        clean_count += 1
    rows.append(norm)

if len(rows) != 254:
    raise SystemExit(f"ERROR: Expected 254 calibration rows, got {len(rows)}")

dst.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")
print(
    f"[manifest] validated {len(rows)} v2.4 calibration masked HD rows "
    f"(clean={clean_count}, v2={v2_count}, v1={v1_count}, 0 heldout) -> {dst}"
)
PY
}

package_clean_code_bundle() {
  local tar_path="${TMP_DIR}/code.tar.gz"
  git archive --format=tar.gz -o "${tar_path}" HEAD \
    backend/rollmetrics \
    scripts/rescore_fx2_with_student_v2.py \
    scripts/rescore_gcs_cloud_job.py
  if tar -tzf "${tar_path}" | grep -qi "heldout"; then
    echo "ERROR: Heldout file detected inside code.tar.gz; aborting." >&2
    exit 1
  fi
  echo "${tar_path}"
}

run_extract_stage() {
  echo "==> [Extract 1/3] Building validated 254-bout calibration manifest and code tarball (HEAD=$(git rev-parse --short HEAD))"
  build_validated_manifest
  local code_tar
  code_tar="$(package_clean_code_bundle)"

  local extra_args="--dataset,/tmp/hot_dataset.jsonl,--split,calibration,--model-dir,/app/models,--device,cuda:0,--workers,${WORKERS},--extractor-version,${RAW_EXTRACTOR_VER},--output,${GCS_CACHE_ROOT},--dense-stride,2"
  if [[ "${MAX_BOUTS}" -gt 0 ]]; then
    extra_args="${extra_args},--max-bouts,${MAX_BOUTS}"
  fi
  local env_vars="ROLLMETRICS_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,ROLLMETRICS_DATASET_URI=${GCS_MANIFEST},ROLLMETRICS_JOB_MODE=feature_extract,ROLLMETRICS_CV_DEVICE=cuda:0,ROLLMETRICS_HAND_STUDENT=1"

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "==> [DRY RUN] Stage 1 Extract Job: ${EXTRACT_JOB} (${EXTRACT_TASKS} L4 tasks, ${WORKERS} workers/GPU, ${REGION})"
    echo "    Manifest: ${GCS_MANIFEST}"
    echo "    Output:   ${GCS_RAW_PREFIX}/"
    echo "    Args:     ${extra_args}"
    return 0
  fi

  echo "==> [Extract 2/3] Uploading manifest and code bundle to GCS"
  gcloud storage cp "${MANIFEST_LOCAL}" "${GCS_MANIFEST}" >/dev/null
  gcloud storage cp "${code_tar}" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null

  echo "==> [Extract 3/3] Deploying & running ${EXTRACT_JOB} (${EXTRACT_TASKS}x L4, parallelism=${EXTRACT_TASKS}, ${WORKERS} workers/GPU)"
  local common=(
    --project "${PROJECT_ID}"
    --region "${REGION}"
    --image "${IMAGE}"
    --tasks "${EXTRACT_TASKS}"
    --parallelism "${EXTRACT_TASKS}"
    --cpu 8
    --memory 24Gi
    --gpu 1
    --gpu-type nvidia-l4
    --no-gpu-zonal-redundancy
    --command /app/entrypoint_hotswap.sh
    --set-env-vars "${env_vars}"
    --args="${extra_args}"
    --max-retries 1
    --task-timeout 2h
  )
  if gcloud beta run jobs describe "${EXTRACT_JOB}" --project "${PROJECT_ID}" --region "${REGION}" >/dev/null 2>&1; then
    gcloud beta run jobs update "${EXTRACT_JOB}" --quiet "${common[@]}" >/dev/null
  else
    gcloud beta run jobs create "${EXTRACT_JOB}" --quiet "${common[@]}" >/dev/null
  fi

  local wait_flag="--wait"
  if [[ "${WAIT_MODE}" == "0" ]]; then
    wait_flag="--async"
  fi
  gcloud run jobs execute "${EXTRACT_JOB}" --project "${PROJECT_ID}" --region "${REGION}" "${wait_flag}"
}

run_rescore_stage() {
  echo "==> [Rescore 1/3] Preparing hand_student_v2 multiframe rescore bundle -> ${GCS_FINAL_PREFIX}/"
  build_validated_manifest
  local code_tar
  code_tar="$(package_clean_code_bundle)"

  local py_args=(
    --dataset /tmp/rescore_v2/cal254_v24_a518b42.jsonl
    --model-dir /tmp/rescore_v2/model
    --gcs-src-prefix "${GCS_RAW_PREFIX}"
    --gcs-overlay-prefix "${GCS_OVERLAY_PREFIX}"
    --gcs-materialize-prefix "${GCS_FINAL_PREFIX}"
    --gcs-summary-prefix "${GCS_RESCORE_SUMMARY}"
    --mode multiframe
    --device cuda:0
    --batch-size 128
    --prefetch-workers 2
    --decode-workers 2
    --upload-workers 3
    --compress-level 1
    --min-height 720
  )
  if [[ "${MAX_BOUTS}" -gt 0 ]]; then
    py_args+=(--max-bouts "${MAX_BOUTS}")
  fi

  local quoted_args=""
  local tok
  for tok in "${py_args[@]}"; do
    quoted_args+=" $(printf '%q' "${tok}")"
  done

  cat > "${TMP_DIR}/run_rescore_remote.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail

mkdir -p /tmp/rescore_v2/code /tmp/rescore_v2/model
gcloud storage cp "\${RM_CODE_TAR_URI}" /tmp/rescore_v2/code.tar.gz >/dev/null
tar -xzf /tmp/rescore_v2/code.tar.gz -C /tmp/rescore_v2/code
gcloud storage cp "\${RM_MANIFEST_URI}" /tmp/rescore_v2/cal254_v24_a518b42.jsonl >/dev/null

gcloud storage cp \\
  "\${RM_MODEL_DIR}/student_v2_emb.onnx" \\
  "\${RM_MODEL_DIR}/student_v2_burst.onnx" \\
  "\${RM_MODEL_DIR}/student_v2_meta.json" \\
  /tmp/rescore_v2/model/ >/dev/null

export PYTHONPATH="/tmp/rescore_v2/code/backend:/tmp/rescore_v2/code/scripts:\${PYTHONPATH:-}"
cd /tmp/rescore_v2/code

python -c "import torch, onnxruntime as ort; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'ORT:', ort.get_available_providers())"

exec python scripts/rescore_gcs_cloud_job.py${quoted_args}
EOF

  local env_vars="RM_CODE_TAR_URI=${GCS_BUNDLE_DIR}/code.tar.gz,RM_MANIFEST_URI=${GCS_MANIFEST},RM_MODEL_DIR=${GCS_MODEL_DIR},ROLLMETRICS_CV_DEVICE=cuda:0"
  local remote_cmd="gcloud storage cp ${GCS_BUNDLE_DIR}/run_rescore_remote.sh /tmp/run_rescore_remote.sh && chmod +x /tmp/run_rescore_remote.sh && /tmp/run_rescore_remote.sh"

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "==> [DRY RUN] Stage 2 Rescore Job: ${RESCORE_JOB} (${RESCORE_TASKS} L4 tasks, ${REGION})"
    echo "    Source:      ${GCS_RAW_PREFIX}/"
    echo "    Materialize: ${GCS_FINAL_PREFIX}/"
    cat "${TMP_DIR}/run_rescore_remote.sh"
    return 0
  fi

  echo "==> [Rescore 2/3] Uploading rescore script and code bundle to GCS"
  gcloud storage cp "${MANIFEST_LOCAL}" "${GCS_MANIFEST}" >/dev/null
  gcloud storage cp "${code_tar}" "${GCS_BUNDLE_DIR}/code.tar.gz" >/dev/null
  gcloud storage cp "${TMP_DIR}/run_rescore_remote.sh" "${GCS_BUNDLE_DIR}/run_rescore_remote.sh" >/dev/null

  echo "==> [Rescore 3/3] Deploying & running ${RESCORE_JOB} (${RESCORE_TASKS}x L4, parallelism=${RESCORE_TASKS})"
  local common=(
    --project "${PROJECT_ID}"
    --region "${REGION}"
    --image "${IMAGE}"
    --tasks "${RESCORE_TASKS}"
    --parallelism "${RESCORE_TASKS}"
    --cpu 6
    --memory 24Gi
    --gpu 1
    --gpu-type nvidia-l4
    --no-gpu-zonal-redundancy
    --set-env-vars "${env_vars}"
    --command /bin/bash
    --args="-c,${remote_cmd}"
    --max-retries 1
    --task-timeout 2h
  )
  if gcloud beta run jobs describe "${RESCORE_JOB}" --project "${PROJECT_ID}" --region "${REGION}" >/dev/null 2>&1; then
    gcloud beta run jobs update "${RESCORE_JOB}" --quiet "${common[@]}" >/dev/null
  else
    gcloud beta run jobs create "${RESCORE_JOB}" --quiet "${common[@]}" >/dev/null
  fi

  local wait_flag="--wait"
  if [[ "${WAIT_MODE}" == "0" ]]; then
    wait_flag="--async"
  fi
  gcloud run jobs execute "${RESCORE_JOB}" --project "${PROJECT_ID}" --region "${REGION}" "${wait_flag}"
}

run_sync_stage() {
  echo "==> [Sync] Verifying 254/254 compact features.npz in ${GCS_FINAL_PREFIX}/ and syncing to ${LOCAL_FINAL_DIR}/"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "==> [DRY RUN] gcloud storage rsync --recursive ${GCS_FINAL_PREFIX}/ ${LOCAL_FINAL_DIR}/"
    return 0
  fi
  local gcs_count
  gcs_count="$(gcloud storage ls "${GCS_FINAL_PREFIX}/*/*/features.npz" | wc -l | tr -d ' ')"
  echo "    GCS materialized count: ${gcs_count} / 254"
  if [[ "${gcs_count}" -ne 254 ]]; then
    echo "ERROR: Expected 254 materialized features.npz in ${GCS_FINAL_PREFIX}, found ${gcs_count}" >&2
    exit 1
  fi
  mkdir -p "${LOCAL_FINAL_DIR}"
  gcloud storage rsync --recursive "${GCS_FINAL_PREFIX}/" "${LOCAL_FINAL_DIR}/"
  local local_count
  local_count="$(find "${LOCAL_FINAL_DIR}" -name 'features.npz' | wc -l | tr -d ' ')"
  echo "    Local synced count: ${local_count} / 254 ($(du -sh "${LOCAL_FINAL_DIR}" | awk '{print $1}'))"
}

if [[ "${STAGE}" == "all" || "${STAGE}" == "extract" ]]; then
  run_extract_stage
fi
if [[ "${STAGE}" == "all" || "${STAGE}" == "rescore" ]]; then
  run_rescore_stage
fi
if [[ "${STAGE}" == "all" || "${STAGE}" == "sync" ]]; then
  run_sync_stage
fi
