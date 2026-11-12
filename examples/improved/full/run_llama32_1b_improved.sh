#!/usr/bin/env bash
set -euo pipefail

# Analyze meta-llama/Llama-3.2-1B and generate the complete default figure catalogue.
# Sweep powers of two from 32 through the model context limit.
# Run from the repository root:
#   bash examples/improved/full/run_llama32_1b_improved.sh

MODEL="${MODEL:-meta-llama/Llama-3.2-1B}"
RUN_NAME="${RUN_NAME:-llama32-1b-improved}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/improved/llama32-1b}"
FIGURE_DIR="${FIGURE_DIR:-figures/improved/llama32-1b}"

source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
