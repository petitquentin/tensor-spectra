"""KV-cache extraction example for Meta Llama 3.1 8B (gated)."""

from kv_cache_report import main

MODEL = "meta-llama/Llama-3.1-8B"
PROMPT = "TensorSpectra studies the numerical structure of transformer tensors."


if __name__ == "__main__":
    main(MODEL, PROMPT)
