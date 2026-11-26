#!/usr/bin/env bash
set -euo pipefail

# Like examples/improved/run.sh, but sweep every power of two from 32 up to the model's
# configured context limit (read from its config without loading weights).
# Run from the repository root:
#   bash examples/improved/full/run.sh tinyllama
#   bash examples/improved/full/run.sh --list
# SEQUENCE_LENGTHS overrides the automatic discovery.

HERE="$(dirname "${BASH_SOURCE[0]}")"
source "$HERE/../presets.sh"
if [[ "${1:-}" == "--list" ]]; then
  list_presets
  exit 0
fi
load_preset "${1:-}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
if [[ -z "${SEQUENCE_LENGTHS:-}" ]]; then
  context_cmd=(
    uv run python "$HERE/sequence_lengths.py"
    --model "$MODEL"
  )
  if [[ -n "${REVISION:-}" ]]; then
    context_cmd+=(--revision "$REVISION")
  fi
  SEQUENCE_LENGTHS="$("${context_cmd[@]}")"
fi

source "$HERE/../_run.sh"
