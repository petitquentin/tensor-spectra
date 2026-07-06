"""KV-cache extraction example for Meta Llama 3.2 1B (gated)."""

from kv_cache_report import main

MODEL = "meta-llama/Llama-3.2-1B"
PROMPT = "Analyze this short prompt with the Llama 3.2 1B KV cache."


if __name__ == "__main__":
    main(MODEL, PROMPT)
