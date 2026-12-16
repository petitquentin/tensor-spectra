#!/usr/bin/env bash
# Chapter 5: run the cross-layer analysis (GPU, ~160 s on an RTX 5000 Ada) and render its
# figures. Run from the repository root (SKIP_RUN=1 to only render):
#   bash manual/scripts/05-cross-layer.sh
# The CKA check without the first token is a separate script (GPU, ~1 min):
#   uv run python manual/scripts/05-massive-token.py
# Arguments go to the run, e.g. --model.device_map mps or cpu (the configurations set cuda).
set -euo pipefail

RESULT=runs/manual/ch05-cross-layer/result.json
OUT=manual/figures/05-cross-layer

if [[ -z "${SKIP_RUN:-}" ]]; then
  uv run python -m tensor_spectra run --config manual/configs/05-cross-layer.yaml "$@"
fi

rm -rf "$OUT"
uv run python -m tensor_spectra figures --input "$RESULT" --format pgf --out "$OUT" \
  --sequence-lengths 8192 --only inter_layer --targets kv_cache.K hidden_states
