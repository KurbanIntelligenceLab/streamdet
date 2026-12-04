#!/bin/bash
# Codec stage deferring to the pixel model: compute accounting and the deferral sweep (Prop. 3).
# MACs: stage 1 ~1e5 per GOP (CPU parse + score), pixel model 1.76e10 per chunk.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
python -m streamdet.analysis.cascade \
  --stage1 'results/stream-scores/sh_0000.csv' \
  --stage2 'results/pixel-scores/sh_0000.csv' \
  --c1 "${C1_MACS:-1e5}" --c2 "${C2_MACS:-1.76e10}" \
  --out "$OUT"
