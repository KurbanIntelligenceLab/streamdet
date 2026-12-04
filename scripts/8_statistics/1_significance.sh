#!/bin/bash
# Bootstrap CIs and paired McNemar tests for every decision-accuracy point.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
python -m streamdet.analysis.significance \
  --stage1 results/stream-scores/sh_0000.csv \
  --stage2 results/pixel-scores/sh_0000.csv \
  --vlm 'results/vlm-scores/sh_*.csv' --knee-width 0.10
