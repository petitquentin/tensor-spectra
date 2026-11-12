#!/usr/bin/env bash
set -euo pipefail

# Analyze meta-llama/Llama-3.1-8B-Instruct and generate the complete default figure catalogue.
# Sweep powers of two from 32 through the model context limit.
# Run from the repository root:
#   bash examples/improved/full/run_llama31_8b_instruct_improved.sh

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
RUN_NAME="${RUN_NAME:-llama31-8b-instruct-improved}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/improved/llama31-8b-instruct}"
FIGURE_DIR="${FIGURE_DIR:-figures/improved/llama31-8b-instruct}"

source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
