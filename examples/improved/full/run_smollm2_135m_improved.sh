#!/usr/bin/env bash
set -euo pipefail

# Analyze HuggingFaceTB/SmolLM2-135M and generate the complete default figure catalogue.
# Sweep powers of two from 32 through the model context limit.
# Run from the repository root:
#   bash examples/improved/full/run_smollm2_135m_improved.sh

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-135M}"
RUN_NAME="${RUN_NAME:-smollm2-135m-improved}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/improved/smollm2-135m}"
FIGURE_DIR="${FIGURE_DIR:-figures/improved/smollm2-135m}"

source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
