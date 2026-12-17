"""Approximation error curves (low rank, whitened, quantized, Pareto, attention), levels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    approximation_data,
    condition_label,
    occupied_levels_profiles,
    representative_occurrences,
)
from tensor_spectra.viz.style import plt

# Downstream quantity measured by the whitened curve, by calibration source.
_WHITENED_LABELS = {
    "queries.Q": "logit error · whitened",
    "attention_probabilities": "output error (exact keys) · whitened",
    "inputs": "projection-output error · whitened",
}


def _low_rank_panel(axis: Axes, data: dict[str, Any]) -> None:
    low_rank = data.get("low_rank", {})
    ranks = low_rank.get("ranks", [])
    for key in ("frobenius_error", "spectral_error", "energy_retained"):
        if key in low_rank:
            axis.plot(ranks, low_rank[key], marker="o", label=key.replace("_", " "))
    whitening = low_rank.get("whitening")
    if isinstance(whitening, dict) and whitening.get("frobenius_error"):
        axis.plot(
            whitening.get("ranks", ranks),
            whitening["frobenius_error"],
            marker="^",
            linestyle=":",
            label=_WHITENED_LABELS.get(whitening.get("source"), "whitened error"),
        )
    axis.set_xlabel("Retained rank")
    axis.set_ylabel("Relative error / energy")
    axis.set_ylim(bottom=0)
    axis.set_title("Low-rank reconstruction")
    axis.legend(fontsize=7)


def _quantization_panel(axis: Axes, data: dict[str, Any]) -> None:
    quantization = data.get("quantization", {})
    bits = quantization.get("bits", [])
    if quantization.get("frobenius_error"):
        axis.plot(bits, quantization["frobenius_error"], marker="o", label="Frobenius error")
    axis.set_xlabel("Quantization bits")
    axis.set_ylabel("Relative Frobenius error")
    axis.set_title(f"Quantization ({quantization.get('granularity', '')})")
    if quantization.get("sqnr_db"):
        sqnr_axis = axis.twinx()
        sqnr_axis.plot(
            bits,
            quantization["sqnr_db"],
            color="#D55E00",
            marker="s",
            linestyle="--",
            label="SQNR",
        )
        sqnr_axis.set_ylabel("SQNR (dB)")


def _pareto_fronts(data: dict[str, Any]) -> list[list[dict[str, Any]]]:
    fronts = [(record.get("combined") or {}).get("pareto") for record in data.get("records", [])]
    return [front for front in fronts if front]


def _pareto_panel(axis: Axes, data: dict[str, Any]) -> None:
    for index, pareto in enumerate(_pareto_fronts(data)):
        axis.plot(
            [point["bits_per_value"] for point in pareto],
            [point["frobenius_error"] for point in pareto],
            color="#999999",
            alpha=0.18,
            linewidth=0.7,
            label="per matrix" if index == 0 else None,
        )
    combined = data.get("combined", {})
    if combined.get("best_error"):
        axis.plot(
            combined.get("budgets_bits_per_value", []),
            combined["best_error"],
            color="#0072B2",
            marker="o",
            linewidth=2,
            label="mean budget optimum",
        )
    axis.set_xlabel("Bits per original value")
    axis.set_ylabel("Relative Frobenius error")
    axis.set_title("Low-rank + quantization Pareto")
    axis.legend(fontsize=7)


# Attention-output curves of the attention-aware block: what is approximated in each.
_OUTPUT_CURVES = (
    ("attention_output_error", "output error"),
    ("attention_output_error_keys_only", "output error, keys only"),
    ("attention_output_error_values_only", "output error, values only"),
)


def _attention_aware_panel(axis: Axes, data: dict[str, Any]) -> None:
    functional = data.get("attention_aware", {})
    for section, marker, linestyle, suffix in (
        ("low_rank", "o", "-", "low rank"),
        ("quantization", "s", "--", "quantized"),
    ):
        curves = functional.get(section, {})
        x_values = curves.get("ranks" if section == "low_rank" else "bits", [])
        # One color per quantity, shared by its low-rank (solid) and quantized (dashed) curves.
        for index, (key, label) in enumerate((("logit_error", "logit error"), *_OUTPUT_CURVES)):
            values = curves.get(key)
            if values and any(value is not None for value in values):
                axis.plot(
                    x_values,
                    [np.nan if value is None else value for value in values],
                    color=f"C{index}",
                    marker=marker,
                    linestyle=linestyle,
                    label=f"{label} · {suffix}",
                )
    axis.set_xlabel("Retained rank (solid) / bits (dashed)")
    axis.set_ylabel("Relative functional error")
    axis.set_title("Attention-aware sensitivity")
    axis.legend(fontsize=6)


def approximation_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    """Low-rank (with the whitened curve when computed) and quantization error curves, then the
    combined Pareto fronts and the attention-aware errors when the run computed them."""
    data = approximation_data(occurrences)
    if data is None:
        return None
    panels: list[Callable[[Axes, dict[str, Any]], None]] = [_low_rank_panel, _quantization_panel]
    if _pareto_fronts(data) or data.get("combined", {}).get("best_error"):
        panels.append(_pareto_panel)
    if data.get("attention_aware", {}).get("enabled"):
        panels.append(_attention_aware_panel)
    rows, columns = (2, 2) if len(panels) == 4 else (1, len(panels))
    figure, axes = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(max(size[0], 5.5 * columns), max(size[1], 3.5 * rows)),
    )
    for panel, axis in zip(panels, axes.flat, strict=True):
        panel(axis, data)
    figure.suptitle(f"{target}: approximation fidelity — {data.get('selection', '')}")
    return figure


_SIDE_TITLES = {
    "left": "Left factor $A$ (one column per direction)",
    "right": "Right factor $B$ (one row per direction)",
}


def occupied_levels_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    """Occupied quantization levels and code entropy of each direction of the combined factors.

    One condition (model and length) is drawn, at the largest rank of the combined surface:
    mean over matrices with a min-max band, one line per bit width, and the ``2^b`` levels
    (``b`` bits of entropy) a direction could use as a dashed line.
    """
    occurrences = representative_occurrences(occurrences)
    rows = occupied_levels_profiles(occurrences, filters)
    if not rows:
        return None
    sides = [side for side in ("left", "right") if any(row["side"] == side for row in rows)]
    figure, axes = plt.subplots(
        2,
        len(sides),
        squeeze=False,
        sharex=True,
        figsize=(max(size[0], 5.5 * len(sides)), max(size[1], 6.5)),
    )
    colormap = plt.get_cmap("viridis")
    widths = sorted({row["bits"] for row in rows})
    colors = {
        bits: colormap(index / max(len(widths) - 1, 1) * 0.85) for index, bits in enumerate(widths)
    }
    for column, side in enumerate(sides):
        for row in (row for row in rows if row["side"] == side):
            color = colors[row["bits"]]
            for line, (quantity, ceiling) in enumerate(
                (("levels", 2 ** row["bits"]), ("entropy", row["bits"]))
            ):
                axis = axes[line, column]
                values = row[quantity]
                axis.plot(
                    row["direction"],
                    values["mean"],
                    color=color,
                    marker="o",
                    markersize=2.5,
                    label=f"{row['bits']} bits (n={row['count']})",
                )
                if row["count"] > 1:
                    axis.fill_between(
                        row["direction"],
                        values["min"],
                        values["max"],
                        color=color,
                        alpha=0.16,
                        linewidth=0,
                    )
                axis.axhline(ceiling, color=color, linestyle="--", linewidth=0.8, alpha=0.7)
        axes[0, column].set_title(_SIDE_TITLES[side])
        axes[0, column].set_ylabel("Occupied levels")
        axes[0, column].set_yscale("log", base=2)
        axes[1, column].set_ylabel("Code entropy (bits)")
        axes[1, column].set_ylim(bottom=0)
        axes[1, column].set_xlabel(r"Direction $i$ (singular value $\sigma_i$)")
        axes[1, column].xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0, column].legend(fontsize=7, title="mean; band = min-max", title_fontsize=7)
    figure.suptitle(f"{target} · {condition_label(occurrences)} · rank {rows[0]['rank']}")
    return figure
