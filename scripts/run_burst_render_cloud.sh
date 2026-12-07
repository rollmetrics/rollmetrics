#!/usr/bin/env bash
set -euo pipefail

# Renders hand-burst labeling clips (render_burst_gifs.py --format mp4) on Cloud Run CPU tasks. Pure CV, $0 API.
# Bash on purpose: flags live in arrays, so nothing depends on shell word-splitting (zsh never splits an unquoted
# $VAR, so a "--flag value" string would reach gcloud as one argument there).
#
# Usage:
#   scripts/run_burst_render_cloud.sh build                     # Cloud Build -> rollmetrics-cv-render image
#   scripts/run_burst_render_cloud.sh inputs                    # upload models, datasets, crops_meta to GCS
#   scripts/run_burst_render_cloud.sh job                       # create/update the Cloud Run job
#   scripts/run_burst_render_cloud.sh exec <pool> <tasks> [renderer args...]   # e.g. --limit 3 for a smoke test
#   scripts/run_burst_render_cloud.sh sync <pool>               # GCS -> <crops>/videos/, atomic per-file moves
# Pools: hand_harvest_v2, venue_scan_v1. Outputs: gs://rollmetrics-ibjjf-vault/hand_crops/<pool>/$ROLLMETRICS_RENDER_TAG

PROJECT="${ROLLMETRICS_PROJECT:-collyder-74093}"
REG="us-central1-docker.pkg.dev/${PROJECT}/cloud-run-source-deploy"
GPU="${ROLLMETRICS_RENDER_GPU:-0}"  # 1 = one L4 per task in europe-west4 (3 L4s of quota)
if [[ "${GPU}" == "1" ]]; then
  REGION="${ROLLMETRICS_RENDER_REGION:-europe-west4}"
  JOB="rollmetrics-burst-render-gpu"
  IMAGE="${REG}/rollmetrics-cv-render-gpu:latest"
  BASE_IMAGE="${REG}/rollmetrics-cv-gpu:latest"
  DEVICE="cuda"
else
  REGION="${ROLLMETRICS_RENDER_REGION:-us-central1}"  # same region as the vault bucket and the image registry
  JOB="rollmetrics-burst-render"
  IMAGE="${REG}/rollmetrics-cv-render:latest"
  BASE_IMAGE="${REG}/rollmetrics-cv-eval:latest"
  DEVICE="cpu"
fi
INPUTS="gs://rollmetrics-ibjjf-vault/burst_render/inputs"
TAG="${ROLLMETRICS_RENDER_TAG:-videos_v4}"
CPU="${ROLLMETRICS_RENDER_CPU:-4}"
MEM="${ROLLMETRICS_RENDER_MEM:-16Gi}"
WORKERS="${ROLLMETRICS_RENDER_WORKERS:-2}"
THREADS="${ROLLMETRICS_RENDER_THREADS:-2}"
RTMW="rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx"

out_uri() { echo "gs://rollmetrics-ibjjf-vault/hand_crops/$1/${TAG}"; }

cmd="${1:?build|inputs|job|exec|sync}"
shift

case "${cmd}" in
  build)
    ctx="$(mktemp -d /tmp/rm_render_ctx_XXXXXX)"
    trap 'rm -rf "${ctx}"' EXIT
    mkdir -p "${ctx}/scripts"
    cp Dockerfile.cv-render "${ctx}/"
    cp scripts/render_burst_gifs.py scripts/burst_tracker_v2.py scripts/label_hand_bursts.py \
       scripts/cloud_render_bursts.sh "${ctx}/scripts/"
    gcloud builds submit "${ctx}" --project "${PROJECT}" --config cloudbuild.cv-render.yaml \
      --substitutions "_IMAGE=${IMAGE},_BASE_IMAGE=${BASE_IMAGE}"
    ;;
  inputs)
    gcloud storage cp --quiet data/runtime/models/yolo26s-seg.pt "${HOME}/.cache/rtmlib/hub/checkpoints/${RTMW}" \
      "${INPUTS}/models/"
    gcloud storage cp --quiet knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl "${INPUTS}/datasets/"
    gcloud storage cp --quiet data/runtime/hand_crops/hand_harvest_v2/crops_meta.jsonl "${INPUTS}/hand_harvest_v2/"
    gcloud storage cp --quiet data/runtime/hand_crops/venue_scan_v1/crops_meta.jsonl \
      data/runtime/hand_crops/venue_scan_v1/scan_dataset.jsonl "${INPUTS}/venue_scan_v1/"
    ;;
  job)
    common=(--project "${PROJECT}" --region "${REGION}" --image "${IMAGE}" --cpu "${CPU}" --memory "${MEM}"
            --task-timeout 3600 --max-retries 2
            --set-env-vars "RENDER_INPUTS=${INPUTS},BURST_THREADS=${THREADS},BURST_SEG_DEVICE=${DEVICE},BURST_POSE_DEVICE=${DEVICE}")
    if [[ "${GPU}" == "1" ]]; then
      common+=(--gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy --parallelism "${ROLLMETRICS_RENDER_MAX_PAR:-3}")
    else
      common+=(--parallelism 0)
    fi
    if gcloud run jobs describe "${JOB}" --project "${PROJECT}" --region "${REGION}" >/dev/null 2>&1; then
      gcloud run jobs update "${JOB}" "${common[@]}"
    else
      gcloud run jobs create "${JOB}" "${common[@]}" --tasks 1
    fi
    ;;
  exec)
    pool="${1:?pool}"
    tasks="${2:?tasks}"
    shift 2
    args=(--crops "data/runtime/hand_crops/${pool}" --format mp4 --workers "${WORKERS}" --upload-gcs "$(out_uri "${pool}")")
    if [[ "${pool}" == "venue_scan_v1" ]]; then
      args+=(--dataset data/runtime/hand_crops/venue_scan_v1/scan_dataset.jsonl)
    fi
    args+=("$@")
    joined="$(IFS=,; echo "${args[*]}")"
    gcloud run jobs execute "${JOB}" --project "${PROJECT}" --region "${REGION}" --tasks "${tasks}" \
      --update-env-vars "RENDER_POOL=${pool}" --args="${joined}" --async --format="value(metadata.name)"
    ;;
  sync)
    pool="${1:?pool}"
    dst="data/runtime/hand_crops/${pool}/videos"
    tmp="data/runtime/hand_crops/${pool}/.cloud_sync_tmp"  # same filesystem as dst, so mv is an atomic rename
    mkdir -p "${dst}" "${tmp}"
    gcloud storage rsync "$(out_uri "${pool}")" "${tmp}" --quiet
    moved=0
    for track in "${tmp}"/*_track.json; do
      [[ -e "${track}" ]] || continue
      sid="$(basename "${track}" _track.json)"
      if [[ -s "${tmp}/${sid}_stack.mp4" && -s "${tmp}/${sid}_side.mp4" ]]; then
        mv -f "${tmp}/${sid}_stack.mp4" "${dst}/${sid}_stack.mp4"
        mv -f "${tmp}/${sid}_side.mp4" "${dst}/${sid}_side.mp4"
        mv -f "${track}" "${dst}/${sid}_track.json"
        moved=$((moved + 1))
      fi
    done
    echo "synced ${moved} bursts -> ${dst} (leftovers stay in ${tmp})"
    ;;
  *)
    echo "unknown command: ${cmd}" >&2
    exit 2
    ;;
esac
