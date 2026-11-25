# Model presets shared by examples/improved/run.sh and examples/improved/full/run.sh.
# Format: preset|model|run name|results directory|figures directory
# Each value is only a default: MODEL, RUN_NAME, OUTPUT_DIR and FIGURE_DIR override it.

IMPROVED_PRESETS="
tinyllama|TinyLlama/TinyLlama-1.1B-Chat-v1.0|tinyllama-improved|runs/improved/tinyllama|figures/improved/tinyllama
smollm2_135m|HuggingFaceTB/SmolLM2-135M|smollm2-135m-improved|runs/improved/smollm2-135m|figures/improved/smollm2-135m
llama32_1b|meta-llama/Llama-3.2-1B|llama32-1b-improved|runs/improved/llama32-1b|figures/improved/llama32-1b
llama31_8b|meta-llama/Llama-3.1-8B|llama31-8b-improved|runs/improved/llama31-8b|figures/improved/llama31-8b
llama31_8b_instruct|meta-llama/Llama-3.1-8B-Instruct|llama31-8b-instruct-improved|runs/improved/llama31-8b-instruct|figures/improved/llama31-8b-instruct
qwen25_3b|Qwen/Qwen2.5-3B-Instruct|qwen25-3b-improved|runs/improved/qwen25-3b|figures/improved/qwen25-3b
qwen25_7b|Qwen/Qwen2.5-7B-Instruct|qwen25-7b-improved|runs/improved/qwen25-7b|figures/improved/qwen25-7b
qwen25_14b|Qwen/Qwen2.5-14B-Instruct|qwen25-14b-improved|runs/improved/qwen25-14B|figures/improved/qwen25-14B
"

list_presets() {
  printf '%s\n' "$IMPROVED_PRESETS" | sed '/^$/d' | cut -d'|' -f1
}

# load_preset NAME: set MODEL, RUN_NAME, OUTPUT_DIR, FIGURE_DIR (keeping caller overrides).
load_preset() {
  local line
  line="$(printf '%s\n' "$IMPROVED_PRESETS" | grep "^$1|" || true)"
  if [[ -z "$1" || -z "$line" ]]; then
    printf 'Unknown or missing preset %q. Available presets:\n' "${1:-}" >&2
    list_presets >&2
    return 1
  fi
  local name model run_name output_dir figure_dir
  IFS='|' read -r name model run_name output_dir figure_dir <<<"$line"
  MODEL="${MODEL:-$model}"
  RUN_NAME="${RUN_NAME:-$run_name}"
  OUTPUT_DIR="${OUTPUT_DIR:-$output_dir}"
  FIGURE_DIR="${FIGURE_DIR:-$figure_dir}"
}
