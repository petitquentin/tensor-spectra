#!/usr/bin/env bash
set -euo pipefail

# Analyze TinyLlama/TinyLlama-1.1B-Chat-v1.0 and generate the complete default figure catalogue.
# Sweep powers of two from 32 through the model context limit.
# Run from the repository root:
#   bash examples/improved/full/run_tinyllama_improved.sh

MODEL="${MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
RUN_NAME="${RUN_NAME:-tinyllama-improved}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/improved/tinyllama}"
FIGURE_DIR="${FIGURE_DIR:-figures/improved/tinyllama}"

source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
