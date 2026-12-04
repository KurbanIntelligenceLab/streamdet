#!/bin/bash
# Positive control: the same LOGO readout on the re-extracted table.
set -euo pipefail
export PYTHONPATH="${REPO_ROOT:-$PWD}:${VIDAUDIT_PATH:-}:${PYTHONPATH:-}"
python -m streamdet.scoring.audited_readout \
  --features 'results/e1-refeat/sh_*.csv' \
  --out "$OUT"
