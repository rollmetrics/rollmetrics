#!/usr/bin/env bash
set -euo pipefail

# Cloud Run task entrypoint for Dockerfile.cv-render (runs inside the container).
# Env:
#   RENDER_INPUTS  gs:// prefix holding models/, <pool>/crops_meta.jsonl and datasets/ (see run_burst_render_cloud.sh)
#   RENDER_POOL    hand crops pool name, e.g. hand_harvest_v2 or venue_scan_v1
# Args are passed straight to scripts/render_burst_gifs.py (the shard comes from CLOUD_RUN_TASK_INDEX/COUNT).

: "${RENDER_INPUTS:?set RENDER_INPUTS}"
: "${RENDER_POOL:?set RENDER_POOL}"
cd /app

POOL_DIR="/app/data/runtime/hand_crops/${RENDER_POOL}"
CKPT_DIR="${HOME}/.cache/rtmlib/hub/checkpoints"
mkdir -p "${POOL_DIR}" /app/data/runtime/models "${CKPT_DIR}" /app/knowledge_base/evals/scoreboard_v2/snapshots/v2.2

gcloud storage cp --quiet "${RENDER_INPUTS}/models/yolo26s-seg.pt" /app/data/runtime/models/
gcloud storage cp --quiet "${RENDER_INPUTS}/models/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx" "${CKPT_DIR}/"
gcloud storage cp --quiet "${RENDER_INPUTS}/datasets/dataset_hd_cal.jsonl" /app/knowledge_base/evals/scoreboard_v2/snapshots/v2.2/
gcloud storage cp --quiet "${RENDER_INPUTS}/${RENDER_POOL}/*" "${POOL_DIR}/"

echo "[entry] task ${CLOUD_RUN_TASK_INDEX:-0}/${CLOUD_RUN_TASK_COUNT:-1} pool=${RENDER_POOL} nproc=$(nproc)"
exec python scripts/render_burst_gifs.py "$@"
