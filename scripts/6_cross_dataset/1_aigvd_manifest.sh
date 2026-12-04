#!/bin/bash
# AIGVDBench manifest (seven generators and one real source) from the video tree.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
python -m streamdet.data.manifest_videos \
  --root "${DATA_DIR:?set DATA_DIR}/aigvdbench/extracted" --real-name Real \
  --per-gen 400 --out "$OUT"
