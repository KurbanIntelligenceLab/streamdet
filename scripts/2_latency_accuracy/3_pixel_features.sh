#!/bin/bash
# Pixel model features: CLIP ViT-B/32 embeddings per chunk, matched cell.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python -m streamdet.features.pixel_chunk_features \
  --manifest "${VIDAUDIT_RESULTS:?set VIDAUDIT_RESULTS to the VidAudit results dir}/baseline_clip_subset.csv" \
  --num-shards "${NUM_SHARDS:-16}" --shard-index "$TASK_ID" \
  --out "$OUT"
