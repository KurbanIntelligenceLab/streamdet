#!/bin/bash
# Long-form cell: clips of 128+ frames, length-matched across sources.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
python -m streamdet.data.manifest_longform \
  --data-root "${DATA_DIR:?set DATA_DIR}" --min-frames 128 --per-source 400 \
  --out "$OUT"
