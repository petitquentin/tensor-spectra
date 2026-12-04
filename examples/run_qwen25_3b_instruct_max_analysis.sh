#!/usr/bin/env bash
set -euo pipefail

# Maximum-information TensorSpectra analysis for Qwen2.5 3B Instruct.
#
# Run from the repository root:
#
#   bash examples/run_qwen25_3b_instruct_max_analysis.sh
#
# The first run resolves the model's `main` branch to an immutable commit SHA.
# For an exact rerun, copy the printed SHA and run:
#
#   REVISION=<40-char-commit-sha> bash examples/run_qwen25_3b_instruct_max_analysis.sh
#
# This configuration is intentionally heavy: it selects activation targets,
# attention probabilities, static weights, approximation curves, top singular
# vectors, raw matrices, and optional row/column value statistics. Keep the
# default short sequence lengths for a first run, then increase them once the
# pipeline works on your hardware.

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
RUN_NAME="${RUN_NAME:-qwen25-3b-instruct-max-analysis}"
OUTPUT_DIR="${OUTPUT_DIR:-runs}"
FIGURE_DIR="${FIGURE_DIR:-figures/qwen25-3b-instruct-max-analysis}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"

SEQUENCE_LENGTHS="${SEQUENCE_LENGTHS:-32,64,128,256}"
N_SAMPLES="${N_SAMPLES:-1}"
if [[ -z "${DEVICE_MAP:-}" ]]; then
  DEVICE_MAP="$(uv run python -c 'import torch; print("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")')"
fi
if [[ -z "${DTYPE:-}" ]]; then
  if [[ "$DEVICE_MAP" == "cpu" ]]; then
    DTYPE="float32"
  else
    DTYPE="float16"
  fi
fi
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"

TARGETS="${TARGETS:-kv_cache.K,kv_cache.V,queries.Q,hidden_states,mlp_activations,attention_probs,weights.q_proj,weights.k_proj,weights.v_proj,weights.o_proj,weights.up_proj,weights.gate_proj,weights.down_proj}"
FIGURES="${FIGURES:-spectra,singular_values_depth,singular_value_ratio_depth,rank_depth,rank_length,heatmap,norms,inter_layer,approximation,target_comparison}"
GRANULARITY="${GRANULARITY:-per_unit}"
OUTPUT_VERBOSITY="${OUTPUT_VERBOSITY:-full}"
TOP_K_VECTORS="${TOP_K_VECTORS:-32}"
ATTENTION_TOP_K="${ATTENTION_TOP_K:-64}"
MLP_POINT="${MLP_POINT:-post_activation}"
SYNTHETIC_MODE="${SYNTHETIC_MODE:-natural}"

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
  --figures "$FIGURES"
  --granularity "$GRANULARITY"
  --output-verbosity "$OUTPUT_VERBOSITY"
  --top-k-vectors "$TOP_K_VECTORS"
  --attention-top-k "$ATTENTION_TOP_K"
  --mlp-point "$MLP_POINT"
  --synthetic-mode "$SYNTHETIC_MODE"
  --compute-singular-vectors
  --cross-unit-principal-angles
  --per-row-value-stats
  --per-col-value-stats
  --approximation
  --combined-approximation
  --attention-aware
)

if [[ -n "${REVISION:-}" ]]; then
  cmd+=(--revision "$REVISION")
fi

if [[ "${EXPAND_GQA:-0}" == "1" ]]; then
  cmd+=(--expand-gqa)
fi

if [[ "${NO_EMBEDDINGS:-0}" == "1" ]]; then
  cmd+=(--no-embeddings)
fi

if [[ "${NO_CROSS_LAYER:-0}" == "1" ]]; then
  cmd+=(--no-cross-layer)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  cmd+=(--dry-run)
fi

if [[ "${SKIP_EXISTING:-0}" == "1" ]]; then
  cmd+=(--skip-existing)
fi

if [[ "${NO_FIGURES:-0}" == "1" ]]; then
  cmd+=(--no-figures)
fi

if [[ "${AGGREGATE_EXISTING:-1}" == "1" ]]; then
  cmd+=(--aggregate-existing)
fi

if [[ "${FLAT_OUTPUT:-0}" == "1" ]]; then
  cmd+=(--flat-output)
fi

"${cmd[@]}"
