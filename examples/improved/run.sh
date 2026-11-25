#!/usr/bin/env bash
set -euo pipefail

# Analyze a preset model over lengths 32-2048 and render the default figure catalogue.
# Run from the repository root:
#   bash examples/improved/run.sh tinyllama
#   bash examples/improved/run.sh --list
# See examples/improved/README.md for environment overrides.

source "$(dirname "${BASH_SOURCE[0]}")/presets.sh"
if [[ "${1:-}" == "--list" ]]; then
  list_presets
  exit 0
fi
load_preset "${1:-}"
source "$(dirname "${BASH_SOURCE[0]}")/_run.sh"
