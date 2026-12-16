#!/usr/bin/env bash
# Chapter 7: run the whitened low-rank analysis (GPU, ~10 min), the held-out check (~6.5 min),
# and write the tables of the figure. Run from the repository root (SKIP_RUN=1 to only render):
#   bash manual/scripts/07-whitening.sh
# Arguments go to the run, e.g. --model.device_map mps or cpu (the configurations set cuda).
set -euo pipefail

OUT=manual/figures/07-whitening

if [[ -z "${SKIP_RUN:-}" ]]; then
  uv run python -m tensor_spectra run --config manual/configs/07-whitening.yaml "$@"
  uv run python manual/scripts/07-held-out.py "$@"
fi

# The static approximation figures do not draw the whitened curves: pgfplots tables instead.
rm -rf "$OUT" && mkdir -p "$OUT"
uv run python manual/scripts/07-tables.py
