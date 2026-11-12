#!/usr/bin/env bash
set -euo pipefail

# Analyze Qwen/Qwen2.5-14B-Instruct and generate the complete default figure catalogue.
# Sweep powers of two from 32 through the model context limit.
# Run from the repository root:
#   bash examples/improved/full/run_qwen25_14b_improved.sh

MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct}"
RUN_NAME="${RUN_NAME:-qwen25-14b-improved}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/improved/qwen25-14B}"
FIGURE_DIR="${FIGURE_DIR:-figures/improved/qwen25-14B}"

source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
