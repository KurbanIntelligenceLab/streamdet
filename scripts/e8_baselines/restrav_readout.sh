#!/bin/bash
# Baseline: LOGO readout over ReStraV features (audited split path, seed 42),
# on the codec stage's clip table so ReStraV, codec and pixel share one split.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
python -m streamdet.scoring.restrav_readout \
  --features 'results/restrav-feat/sh_*.csv' \
  --manifest "${VIDAUDIT_RESULTS:?set VIDAUDIT_RESULTS to the VidAudit results dir}/baseline_clip_subset.csv" \
  --order-from 'results/gopfeat-27k/sh_*.csv' \
  --out "$OUT"
