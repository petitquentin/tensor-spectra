"""Cross-target (Q/K/V) spectral comparison figure."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    cluster_agreement_series,
    rank_length_profiles,
)
from tensor_spectra.viz.figures.common import short_model
from tensor_spectra.viz.style import plt


def target_comparison_figure(
    grouped: dict[str, list[TargetOccurrence]],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    """Build one Q/K/V comparison figure across models and sequence lengths."""
    preferred = ("queries.Q", "kv_cache.K", "kv_cache.V")
    targets = [target for target in preferred if target in grouped]
    if len(targets) < 2:
        return None
    colors = {
        "queries.Q": "#009E73",
        "kv_cache.K": "#0072B2",
        "kv_cache.V": "#D55E00",
    }
    figure, axes = plt.subplots(2, 2, figsize=(max(size[0], 11), max(size[1], 7)))
    metric_specs = (
        ("effective_rank_fraction", "Effective-rank fraction", "Fraction of maximum rank"),
        ("energy_rank_0.95_fraction", "95%-energy-rank fraction", "Fraction of maximum rank"),
        ("stable_rank", "Stable rank", "Stable rank"),
    )
    for axis, (metric, title, ylabel) in zip(axes.flat[:3], metric_specs, strict=True):
        plotted = False
        for target in targets:
            rows = rank_length_profiles(grouped[target], filters).get(metric, [])
            by_model: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                by_model.setdefault(str(row["model"]), []).append(row)
            for model, values in sorted(by_model.items()):
                values.sort(key=lambda item: item["sequence_length"])
                x = np.asarray([item["sequence_length"] for item in values], dtype=float)
                median = np.asarray([item["median"] for item in values], dtype=float)
                lower = np.asarray([item["q10"] for item in values], dtype=float)
                upper = np.asarray([item["q90"] for item in values], dtype=float)
                label = f"{target} · {short_model(model)}"
                axis.plot(x, median, marker="o", markersize=3, color=colors[target], label=label)
                axis.fill_between(x, lower, upper, color=colors[target], alpha=0.10, linewidth=0)
                plotted = True
        if not plotted:
            axis.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
            continue
        axis.set_xscale("log")
        axis.set_xlabel("Sequence length")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        if metric.endswith("_fraction"):
            axis.set_ylim(0, 1.02)

    runs_by_path = {
        occurrence.run.path: occurrence.run for target in targets for occurrence in grouped[target]
    }
    agreement = cluster_agreement_series(list(runs_by_path.values()), targets=frozenset(targets))
    agreement_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in agreement:
        agreement_groups.setdefault((row["model"], row["pair"]), []).append(row)
    for (model, pair), values in sorted(agreement_groups.items()):
        values.sort(key=lambda item: item["sequence_length"])
        axes[1, 1].plot(
            [item["sequence_length"] for item in values],
            [item["adjusted_rand_index"] for item in values],
            marker="o",
            markersize=3,
            label=f"{pair} · {short_model(model)}",
        )
    if agreement_groups:
        axes[1, 1].set_xscale("log")
        axes[1, 1].axhline(0, color="black", linewidth=0.8, linestyle=":")
        axes[1, 1].set_xlabel("Sequence length")
        axes[1, 1].set_ylabel("Adjusted Rand index")
        axes[1, 1].set_ylim(-1.02, 1.02)
        axes[1, 1].set_title("Cross-target depth-phase agreement")
        axes[1, 1].legend(fontsize=6)
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "Cross-target clustering\nagreement unavailable",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
        )
        axes[1, 1].set_axis_off()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=7)
        figure.subplots_adjust(bottom=0.17)
    figure.suptitle("Q/K/V spectral comparison (median and 10-90% across layers/units)")
    return figure
