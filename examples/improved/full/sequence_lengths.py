"""Discover powers of two within a model's configured native context window."""

from __future__ import annotations

import argparse

from transformers import AutoConfig


def sequence_lengths(max_length: int) -> list[int]:
    """Include 32 and every subsequent power of two up to max_length."""
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 32:
        raise ValueError("Model max_position_embeddings must be an integer of at least 32")
    lengths = []
    length = 32
    while length <= max_length:
        lengths.append(length)
        length *= 2
    return lengths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    args = parser.parse_args()
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    try:
        lengths = sequence_lengths(getattr(config, "max_position_embeddings", None))
    except ValueError as exc:
        parser.error(str(exc))
    print(",".join(map(str, lengths)))


if __name__ == "__main__":
    main()
