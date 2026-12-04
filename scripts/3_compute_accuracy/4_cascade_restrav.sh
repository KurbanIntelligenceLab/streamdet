#!/bin/bash
# Codec stage deferring to ReStraV on the same clip table. ReStraV scores the whole deferred clip
# (one chunk per clip, ~1.4e11 MACs), so a deferred decision waits for stream end.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
python -m streamdet.analysis.cascade \
  --stage1 'results/stream-scores/sh_0000.csv' \
  --stage2 'results/restrav-readout/sh_0000.csv' \
  --c1 "${C1_MACS:-1e5}" --c2 "${C2_MACS:-1.4e11}" \
  --out "$OUT"
