"""KV-cache extraction example for the open TinyLlama 1.1B model."""

from kv_cache_report import main

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
PROMPT = "Explain why low-rank structure can be useful for model compression."


if __name__ == "__main__":
    main(MODEL, PROMPT)
