#!/usr/bin/env bash
set -euo pipefail

# Optional hot-code sync from GCS (<1s startup, 0s Docker rebuilds!)
if [[ -n "${ROLLMETRICS_CODE_TAR_URI:-}" ]]; then
  mkdir -p /tmp/hotcode
  gcloud storage cp "${ROLLMETRICS_CODE_TAR_URI}" /tmp/hotcode/code.tar.gz >/dev/null
  tar -xzf /tmp/hotcode/code.tar.gz -C /tmp/hotcode
  export PYTHONPATH="/tmp/hotcode/backend:/tmp/hotcode:${PYTHONPATH:-}"
fi

# Optional dataset manifest sync from GCS (e.g. upgraded 1080p/720p dataset_hd_cal.jsonl)
if [[ -n "${ROLLMETRICS_DATASET_URI:-}" ]]; then
  gcloud storage cp "${ROLLMETRICS_DATASET_URI}" /tmp/hot_dataset.jsonl >/dev/null
fi

exec python -m rollmetrics.video.cv_batch_job "$@"
