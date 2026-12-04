#!/usr/bin/env bash
set -euo pipefail

# End-to-end Llama 3.2 1B spectra demo.
#
# Run from the repository root:
#
#   bash examples/run_llama32_1b_spectra.sh
#
# The first run resolves the model's `main` branch to an immutable commit SHA.
# For an exact rerun, copy the printed SHA and run:
#
#   REVISION=<40-char-commit-sha> bash examples/run_llama32_1b_spectra.sh
#
# This Meta Llama checkpoint is gated on Hugging Face. Make sure you have access
# and are authenticated with a valid token before running.

MODEL="${MODEL:-meta-llama/Llama-3.2-1B}"
RUN_NAME="${RUN_NAME:-llama32-1b-spectra-e2e}"
OUTPUT_DIR="${OUTPUT_DIR:-runs}"
FIGURE_DIR="${FIGURE_DIR:-figures/llama32-1b-spectra-e2e}"

# The Codex sandbox cannot write to some home-directory caches. This default is
# harmless outside the sandbox and can be overridden by setting UV_CACHE_DIR.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

# Each distinct length list is written under a deterministic `-s...` suffix, so
# separate explorations do not overwrite one another.
SEQUENCE_LENGTHS="${SEQUENCE_LENGTHS:-32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536}"
N_SAMPLES="${N_SAMPLES:-1}"

# `auto` lets Transformers/Accelerate place the model on available hardware.
# Use DEVICE_MAP=cpu and DTYPE=float32 for a CPU-only smoke run.
DEVICE_MAP="${DEVICE_MAP:-auto}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"

# These targets give a compact view across cache tensors, query tensors, and
# hidden states. Add `mlp_activations` or `attention_probs` once the default run
# is behaving well on your machine.
TARGETS="${TARGETS:-kv_cache.K,kv_cache.V,queries.Q,hidden_states}"
FIGURES="${FIGURES:-spectra,singular_values_depth,singular_value_ratio_depth,rank_depth,rank_length,heatmap,norms,inter_layer,target_comparison}"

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
)

if [[ -n "${REVISION:-}" ]]; then
  cmd+=(--revision "$REVISION")
fi

if [[ "${EXPAND_GQA:-0}" == "1" ]]; then
  cmd+=(--expand-gqa)
fi

if [[ "${APPROXIMATION:-0}" == "1" ]]; then
  cmd+=(--approximation)
fi

if [[ "${AGGREGATE_EXISTING:-1}" == "1" ]]; then
  cmd+=(--aggregate-existing)
fi

if [[ "${FLAT_OUTPUT:-0}" == "1" ]]; then
  cmd+=(--flat-output)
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

"${cmd[@]}"
