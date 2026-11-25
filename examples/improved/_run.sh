#!/usr/bin/env bash
set -euo pipefail

# Shared runner sourced by run.sh and full/run.sh after a preset sets MODEL, RUN_NAME,
# OUTPUT_DIR and FIGURE_DIR. Not meant to be executed directly.
#
# Results retain sequence-length suffixes; figures combine the saved sweeps
# under OUTPUT_DIR and are written directly into FIGURE_DIR.

SEQUENCE_LENGTHS="${SEQUENCE_LENGTHS:-32,64,128,256,512,1024,2048}"
N_SAMPLES="${N_SAMPLES:-1}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
TARGETS="${TARGETS:-kv_cache.K,kv_cache.V,queries.Q,hidden_states}"
FIGURES="${FIGURES:-spectra,singular_values_depth,singular_value_ratio_depth,rank_depth,rank_length,heatmap,norms,inter_layer,target_comparison}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

cmd=(
  uv run python examples/tinyllama_spectra_analysis.py
  --model "$MODEL"
  --run-name "$RUN_NAME"
  --output-dir "$OUTPUT_DIR"
  --figure-dir "$FIGURE_DIR"
  --sequence-lengths "$SEQUENCE_LENGTHS"
  --n-samples "$N_SAMPLES"
  --dtype "$DTYPE"
  --device-map "$DEVICE_MAP"
  --attn-implementation "$ATTN_IMPLEMENTATION"
  --targets "$TARGETS"
  --output-verbosity spectra
  --granularity per_unit
  --figures "$FIGURES"
  --no-figures
)

if [[ -n "${REVISION:-}" ]]; then
  cmd+=(--revision "$REVISION")
fi
if [[ "${SKIP_EXISTING:-0}" == "1" ]]; then
  cmd+=(--skip-existing)
fi
if [[ "${EXPAND_GQA:-0}" == "1" ]]; then
  cmd+=(--expand-gqa)
fi
if [[ "${APPROXIMATION:-0}" == "1" ]]; then
  cmd+=(--approximation --combined-approximation --attention-aware)
  FIGURES="$FIGURES,approximation"
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  cmd+=(--dry-run)
fi

"${cmd[@]}"

if [[ "${DRY_RUN:-0}" == "1" || "${NO_FIGURES:-0}" == "1" ]]; then
  exit 0
fi

# Restrict aggregation to this experiment family, including earlier lengths.
shopt -s nullglob
results=("$OUTPUT_DIR/$RUN_NAME"-s*/result.json)
if [[ ${#results[@]} == 0 ]]; then
  printf 'No result.json found for %s in %s\n' "$RUN_NAME" "$OUTPUT_DIR" >&2
  exit 1
fi

uv run python -m tensor_spectra figures \
  --input "${results[@]}" \
  --out "$FIGURE_DIR" \
  --format png \
  --dpi "${DPI:-200}" \
  --models "$MODEL" \
  --targets "$TARGETS" \
  --only "$FIGURES"
