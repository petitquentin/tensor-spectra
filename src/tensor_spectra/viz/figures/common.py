"""Plot helpers shared by figure builders (series grouping, labels, line drawing)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def short_model(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def profile_groups(
    rows: Sequence[dict[str, Any]], *, representative_lengths: bool = False
) -> list[tuple[tuple[str, int | None], list[dict[str, Any]]]]:
    grouped: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["model"]), row.get("sequence_length"))
        grouped.setdefault(key, []).append(row)
    if representative_lengths:
        selected: set[tuple[str, int | None]] = set()
        for model in sorted({key[0] for key in grouped}):
            keys = sorted(
                (key for key in grouped if key[0] == model),
                key=lambda key: -1 if key[1] is None else key[1],
            )
            for index in {0, len(keys) // 2, len(keys) - 1}:
                selected.add(keys[index])
        grouped = {key: value for key, value in grouped.items() if key in selected}
    return [
        (key, sorted(values, key=lambda item: item.get("layer", item.get("sequence_length", 0))))
        for key, values in sorted(
            grouped.items(), key=lambda item: (item[0][0], -1 if item[0][1] is None else item[0][1])
        )
    ]


def condition_series_label(model: str, length: int | None) -> str:
    suffix = "static" if length is None else f"S={length:g}"
    return f"{short_model(model)} · {suffix}"


def plot_profile(
    axis: Any,
    rows: Sequence[dict[str, Any]],
    *,
    x_key: str,
    representative_lengths: bool = False,
) -> None:
    for (model, length), values in profile_groups(
        rows, representative_lengths=representative_lengths
    ):
        x = np.asarray([value[x_key] for value in values], dtype=float)
        median = np.asarray([value["median"] for value in values], dtype=float)
        lower = np.asarray([value["q10"] for value in values], dtype=float)
        upper = np.asarray([value["q90"] for value in values], dtype=float)
        (line,) = axis.plot(
            x,
            median,
            marker="o",
            markersize=3,
            label=condition_series_label(model, length),
        )
        axis.fill_between(x, lower, upper, color=line.get_color(), alpha=0.14, linewidth=0)


def plot_line(axis: Any, points: Sequence[tuple[float, float]], label: str, **kwargs: Any) -> None:
    if points:
        axis.plot(
            [point[0] for point in points], [point[1] for point in points], label=label, **kwargs
        )
