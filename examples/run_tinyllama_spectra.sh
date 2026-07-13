#!/usr/bin/env bash
set -euo pipefail

# End-to-end TinyLlama spectra demo.
#
# Run from the repository root:
#
#   bash examples/run_tinyllama_spectra.sh
#
# The first run resolves TinyLlama's `main` branch to an immutable commit SHA.
# For an exact rerun, copy the printed SHA and run:
#
#   REVISION=<40-char-commit-sha> bash examples/run_tinyllama_spectra.sh

MODEL="${MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
RUN_NAME="${RUN_NAME:-tinyllama-spectra-e2e}"
OUTPUT_DIR="${OUTPUT_DIR:-runs}"
FIGURE_DIR="${FIGURE_DIR:-figures/tinyllama-spectra-e2e}"

# The Codex sandbox cannot write to some home-directory caches. This default is
# harmless outside the sandbox and can be overridden by setting UV_CACHE_DIR.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

# Two short lengths are enough to exercise depth and length-trend plots without
# making the example painfully slow. Increase them after the pipeline works.
SEQUENCE_LENGTHS="${SEQUENCE_LENGTHS:-64,128}"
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

"${cmd[@]}"
