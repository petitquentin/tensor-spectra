#!/usr/bin/env bash
set -euo pipefail

# Discover the model's native context limit without loading its weights.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
if [[ -z "${SEQUENCE_LENGTHS:-}" ]]; then
  context_cmd=(
    uv run python "$(dirname "${BASH_SOURCE[0]}")/sequence_lengths.py"
    --model "$MODEL"
  )
  if [[ -n "${REVISION:-}" ]]; then
    context_cmd+=(--revision "$REVISION")
  fi
  SEQUENCE_LENGTHS="$("${context_cmd[@]}")"
fi

source "$(dirname "${BASH_SOURCE[0]}")/../_run.sh"
