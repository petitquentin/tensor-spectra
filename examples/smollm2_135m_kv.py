"""KV-cache extraction example for the open SmolLM2 135M model."""

from kv_cache_report import main

MODEL = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "Small language models make convenient spectral-analysis examples."


if __name__ == "__main__":
    main(MODEL, PROMPT)
