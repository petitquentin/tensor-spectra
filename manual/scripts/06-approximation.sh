#!/usr/bin/env bash
# Chapter 6: run both approximation analyses (GPU, ~12 min each on an RTX 5000 Ada), render the
# figure and write the tables. Run from the repository root (SKIP_RUN=1 to only render):
#   bash manual/scripts/06-approximation.sh
# Arguments go to the run, e.g. --model.device_map mps or cpu (the configurations set cuda).
set -euo pipefail

OUT=manual/figures/06-approximation

if [[ -z "${SKIP_RUN:-}" ]]; then
  uv run python -m tensor_spectra run --config manual/configs/06-approximation.yaml "$@"
  uv run python -m tensor_spectra run --config manual/configs/06-approximation-pre.yaml "$@"
fi

rm -rf "$OUT" && mkdir -p "$OUT"
uv run python -m tensor_spectra figures --input runs/manual/ch06-approximation/result.json \
  --format pgf --out "$OUT" --only approximation --targets kv_cache.K
uv run python manual/scripts/06-tables.py
