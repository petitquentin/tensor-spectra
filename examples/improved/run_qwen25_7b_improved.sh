#!/usr/bin/env bash
set -euo pipefail

# Analyze Qwen/Qwen2.5-7B-Instruct and generate the complete default figure catalogue.
# Run from the repository root:
#   bash examples/improved/run_qwen25_7b_improved.sh

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
RUN_NAME="${RUN_NAME:-qwen25-7b-improved}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/improved/qwen25-7b}"
FIGURE_DIR="${FIGURE_DIR:-figures/improved/qwen25-7b}"

source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
