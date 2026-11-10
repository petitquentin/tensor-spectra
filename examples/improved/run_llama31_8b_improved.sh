#!/usr/bin/env bash
set -euo pipefail

# Analyze meta-llama/Llama-3.1-8B and generate the complete default figure catalogue.
# Run from the repository root:
#   bash examples/improved/run_llama31_8b_improved.sh

MODEL="${MODEL:-meta-llama/Llama-3.1-8B}"
RUN_NAME="${RUN_NAME:-llama31-8b-improved}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/improved/llama31-8b}"
FIGURE_DIR="${FIGURE_DIR:-figures/improved/llama31-8b}"

source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
