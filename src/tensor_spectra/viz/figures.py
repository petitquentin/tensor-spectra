"""Static figure catalogue and deterministic PNG/PGF rendering."""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tensor_spectra-matplotlib")

from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    ResultRun,
    TargetOccurrence,
    ViewFilters,
    VisualizationWarning,
    approximation_data,
    cluster_agreement_series,
    heatmap_data,
    inter_layer_data,
    norm_depth_profiles,
    rank_depth_profiles,
    rank_length_profiles,
    select_targets,
    singular_value_depth_profiles,
    spectral_envelopes,
    target_axes,
)
from tensor_spectra.viz.style import apply_style, plt

FIGURE_NAMES = (
    "spectra",
    "singular_values_depth",
    "singular_value_ratio_depth",
    "rank_depth",
    "rank_length",
    "heatmap",
    "norms",
    "inter_layer",
    "approximation",
    "target_comparison",
)

_PER_TARGET_FIGURE_NAMES = tuple(name for name in FIGURE_NAMES if name != "target_comparison")


def _short_model(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def _profile_groups(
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


def _condition_series_label(model: str, length: int | None) -> str:
    suffix = "static" if length is None else f"S={length:g}"
    return f"{_short_model(model)} · {suffix}"


def _plot_profile(
    axis: Any,
    rows: Sequence[dict[str, Any]],
    *,
    x_key: str,
    representative_lengths: bool = False,
) -> None:
    for (model, length), values in _profile_groups(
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
            label=_condition_series_label(model, length),
        )
        axis.fill_between(x, lower, upper, color=line.get_color(), alpha=0.14, linewidth=0)


def _line(axis: Any, points: Sequence[tuple[float, float]], label: str, **kwargs: Any) -> None:
    if points:
        axis.plot(
            [point[0] for point in points], [point[1] for point in points], label=label, **kwargs
        )


def _spectra_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    data = spectral_envelopes(occurrences, filters)
    if data is None:
        return None
    rows, columns = target_axes(occurrences)
    figure, axes = plt.subplots(1, 2, figsize=(max(size[0], 9), max(size[1], 4)))
    for item in data["envelopes"]:
        x = np.asarray(item["x"], dtype=float)
        fit = ""
        if item["alpha"] is not None:
            fit = rf", $\alpha$={item['alpha']:.2f}"
            if item["decay_r2"] is not None:
                fit += f", R²={item['decay_r2']:.2f}"
        label = f"{item['phase']} (n={item['count']}{fit})"
        (line,) = axes[0].plot(x, item["spectrum_median"], label=label)
        axes[0].fill_between(
            x,
            item["spectrum_q10"],
            item["spectrum_q90"],
            color=line.get_color(),
            alpha=0.16,
            linewidth=0,
        )
        axes[1].plot(x, item["energy_median"], label=item["phase"])
        axes[1].fill_between(
            x,
            item["energy_q10"],
            item["energy_q90"],
            color=line.get_color(),
            alpha=0.16,
            linewidth=0,
        )
        if item["alpha"] is not None and len(x) > 1:
            median = np.asarray(item["spectrum_median"], dtype=float)
            valid = (x > 0) & (median > 0)
            alpha = float(item["alpha"])
            intercept = np.mean(np.log(median[valid]) + alpha * np.log(x[valid]))
            fitted = np.exp(intercept) * x ** (-alpha)
            axes[0].plot(x, fitted, color=line.get_color(), linestyle="--", alpha=0.55)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(f"Normalized singular index ({rows} x {columns})")
    axes[0].set_ylabel(r"Normalized singular value $\sigma_i/\sigma_1$")
    axes[1].set_xlabel("Retained rank fraction")
    axes[1].set_ylabel(r"Cumulative squared energy $E(k)$")
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(fontsize=6, title="Depth phase; median [10%, 90%]")
    axes[1].legend(fontsize=7)
    figure.suptitle(f"{target}: normalized spectral shape — {data['condition']}")
    return figure


def _singular_values_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    profiles = singular_value_depth_profiles(occurrences, filters)
    groups = _profile_groups(profiles)
    if not groups:
        return None
    figure, axes = plt.subplots(
        len(groups),
        1,
        figsize=(max(size[0], 8), max(size[1], 4) * len(groups)),
        squeeze=False,
    )
    for axis, ((model, length), rows) in zip(axes.flat, groups, strict=True):
        all_values = []
        for name, label, color in (
            ("largest", "Largest SV", "#EF3340"),
            ("smallest", "Smallest SV", "#457FA2"),
        ):
            layers, medians = [], []
            for row in rows:
                statistic = row[name]
                layers.append(row["layer"])
                medians.append(statistic["median"] if statistic is not None else np.nan)
                if statistic is None:
                    continue
                values = statistic["values"]
                all_values.extend(values)
                axis.scatter(
                    [row["layer"]] * len(values),
                    values,
                    color=color,
                    alpha=0.22,
                    s=18,
                    edgecolors="none",
                )
            if np.any(np.isfinite(medians)):
                axis.plot(
                    layers,
                    medians,
                    color=color,
                    marker="o",
                    markersize=6,
                    markeredgecolor="white",
                    linewidth=2.5,
                    label=label,
                )
        if any(value == 0 for value in all_values):
            positive = [value for value in all_values if value > 0]
            axis.set_yscale("symlog", linthresh=min(positive) if positive else 1.0)
            axis.text(
                0.02,
                0.02,
                "Symmetric log scale (includes zero)",
                transform=axis.transAxes,
                fontsize=7,
            )
        else:
            axis.set_yscale("log")
        axis.set_xticks([row["layer"] for row in rows])
        axis.set_xlabel("Layer ID")
        axis.set_ylabel("Singular Value")
        axis.set_title(f"Per-Layer SVD · {_condition_series_label(model, length)}")
        axis.grid(True, which="minor", alpha=0.12, linestyle=":")
        axis.legend(title="Median; dots = units/samples", fontsize=8, title_fontsize=7)
    figure.suptitle(target)
    return figure


def _singular_value_ratio_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    groups = _profile_groups(
        [
            row
            for row in singular_value_depth_profiles(occurrences, filters)
            if row["ratio"] is not None
        ]
    )
    if not groups:
        return None
    figure, axes = plt.subplots(
        len(groups),
        1,
        squeeze=False,
        figsize=(max(size[0], 8), max(size[1], 4) * len(groups)),
    )
    for axis, ((model, length), rows) in zip(axes.flat, groups, strict=True):
        layers, medians, infinite_layers = [], [], []
        has_finite = False
        for row in rows:
            values = np.asarray(row["ratio"]["values"])
            finite = values[np.isfinite(values)]
            has_finite |= bool(finite.size)
            axis.scatter(
                [row["layer"]] * len(finite),
                finite,
                color="#0072B2",
                alpha=0.22,
                s=18,
                edgecolors="none",
            )
            median = row["ratio"]["median"]
            layers.append(row["layer"])
            medians.append(median if np.isfinite(median) else np.nan)
            if np.any(np.isinf(values)):
                infinite_layers.append(row["layer"])
        axis.plot(layers, medians, marker="o", color="#0072B2", label="Median ratio")
        axis.set_yscale("log")
        if not has_finite:
            axis.set_ylim(1, 10)
        if infinite_layers:
            axis.scatter(
                infinite_layers,
                [0.96] * len(infinite_layers),
                transform=axis.get_xaxis_transform(),
                marker="^",
                color="#EF3340",
                label=r"$\infty$: zero smallest SV (any unit/sample)",
            )
        axis.set_xticks(layers)
        axis.set_xlabel("Layer ID")
        axis.set_ylabel(r"Singular-value ratio $\sigma_{\max}/\sigma_{\min}$")
        axis.set_title(f"Per-Layer SV Ratio · {_condition_series_label(model, length)}")
        axis.grid(True, which="minor", alpha=0.12, linestyle=":")
        axis.legend(title="Dots = individual units/samples", fontsize=7, title_fontsize=7)
    figure.suptitle(target)
    return figure


def _rank_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    profiles = rank_depth_profiles(occurrences, filters)
    if not profiles:
        return None
    figure, axes = plt.subplots(2, 2, figsize=(max(size[0], 10), max(size[1], 6)))
    specifications = (
        ("effective_rank", "Effective-rank fraction", "Fraction of maximum rank"),
        ("energy_rank_0.95", "95%-energy-rank fraction", "Fraction of maximum rank"),
        ("stable_rank", "Stable rank", "Stable rank"),
        ("condition_number", "Condition number", r"$\sigma_1/\sigma_r$"),
    )
    for axis, (name, title, ylabel) in zip(axes.flat, specifications, strict=True):
        rows = profiles.get(name, [])
        if not rows:
            axis.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
            continue
        _plot_profile(axis, rows, x_key="layer", representative_lengths=True)
        axis.set_xlabel("Layer")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        if name in {"effective_rank", "energy_rank_0.95"}:
            axis.set_ylim(0, 1.02)
        elif name == "condition_number":
            axis.set_yscale("log")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(
            handles, labels, loc="outside lower center", ncol=min(3, len(handles)), fontsize=7
        )
        figure.subplots_adjust(bottom=0.16)
    figure.suptitle(f"{target}: spectral rank by depth (median and 10-90% range)")
    return figure


def _rank_length_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    profiles = rank_length_profiles(occurrences)
    if not profiles:
        return None
    figure, axes = plt.subplots(1, 3, figsize=(max(size[0], 12), max(size[1], 4)))
    specifications = (
        ("effective_rank_fraction", "Effective-rank fraction", "Fraction of maximum rank"),
        ("energy_rank_0.95_fraction", "95%-energy-rank fraction", "Fraction of maximum rank"),
        ("stable_rank", "Stable rank", "Stable rank"),
    )
    for axis, (name, title, ylabel) in zip(axes, specifications, strict=True):
        rows = profiles.get(name, [])
        if not rows:
            axis.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
            continue
        # Length profiles are grouped by model; the length itself is the x coordinate.
        model_rows: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            model_rows.setdefault(str(row["model"]), []).append(row)
        for model, values in sorted(model_rows.items()):
            values.sort(key=lambda item: item["sequence_length"])
            x = np.asarray([value["sequence_length"] for value in values], dtype=float)
            median = np.asarray([value["median"] for value in values], dtype=float)
            lower = np.asarray([value["q10"] for value in values], dtype=float)
            upper = np.asarray([value["q90"] for value in values], dtype=float)
            (line,) = axis.plot(x, median, marker="o", label=_short_model(model))
            axis.fill_between(x, lower, upper, color=line.get_color(), alpha=0.14, linewidth=0)
        axis.set_xscale("log")
        axis.set_xlabel("Sequence length")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        if name.endswith("_fraction"):
            axis.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7, title="Model")
    figure.suptitle(f"{target}: rank saturation (median and 10-90% across layers/units)")
    return figure


def _heatmap_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    specifications = (
        (("rank", "effective_entropy"), True, "Effective-rank fraction", None),
        (("energy_rank", "0.95"), True, "95%-energy-rank fraction", None),
        (("rank", "stable"), False, "Stable rank", None),
        (("condition_number",), False, r"$\log_{10}$ condition number", "log10"),
        (("decay", "alpha"), False, "Spectral-decay exponent", None),
        (("decay", "r2"), False, r"Decay fit $R^2$", None),
    )
    panels = [
        (heatmap_data(occurrences, path, filters, normalize_rank=normalize), title, transform)
        for path, normalize, title, transform in specifications
    ]
    available = [data for data, _, _ in panels if data is not None]
    if not available:
        return None
    figure, axes = plt.subplots(2, 3, figsize=(max(size[0], 13), max(size[1], 7)))
    for axis, (data, title, transform) in zip(axes.flat, panels, strict=True):
        if data is None:
            axis.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
            continue
        matrix = np.asarray(data["matrix"], dtype=float)
        if transform == "log10":
            matrix = np.log10(np.where(matrix > 0, matrix, np.nan))
        image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis")
        units = data["units"]
        unit_step = max(1, int(np.ceil(len(units) / 16)))
        unit_positions = range(0, len(units), unit_step)
        axis.set_xticks(list(unit_positions), [units[index] for index in unit_positions])
        axis.set_yticks(range(len(data["layers"])), data["layers"])
        axis.set_xlabel("Unit")
        axis.set_ylabel("Layer")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(f"{target}: layer x unit spectral maps - {available[0]['condition']}")
    return figure


def _norms_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    data = norm_depth_profiles(occurrences, filters)
    if data is None:
        return None
    rows, columns = target_axes(occurrences)
    profiles = data["profiles"]
    figure, axes = plt.subplots(1, 3, figsize=(max(size[0], 12), max(size[1], 4)))
    for axis, prefix, semantic in zip(axes[:2], ("row", "column"), (rows, columns), strict=True):
        for statistic, label in (("p50", "median"), ("p99", "p99"), ("max", "maximum")):
            values = profiles.get(f"{prefix}_{statistic}", [])
            if not values:
                continue
            axis.plot(
                [value["layer"] for value in values],
                [value["median"] for value in values],
                marker="o",
                markersize=3,
                label=label,
            )
        axis.set_xlabel("Layer")
        axis.set_ylabel(r"$\ell_2$ norm")
        axis.set_title(f"{semantic.title()} norm distribution")
        axis.legend(fontsize=7)

    for name, label in (
        ("row_tail_ratio", f"{rows} p99 / median"),
        ("column_tail_ratio", f"{columns} p99 / median"),
    ):
        values = profiles.get(name, [])
        if values:
            axes[2].plot(
                [value["layer"] for value in values],
                [value["median"] for value in values],
                marker="o",
                markersize=3,
                label=label,
            )
    outliers = profiles.get("column_outlier_fraction", [])
    outlier_axis = None
    if outliers:
        outlier_axis = axes[2].twinx()
        outlier_axis.plot(
            [value["layer"] for value in outliers],
            [value["median"] for value in outliers],
            color="#009E73",
            marker="s",
            markersize=3,
            label=f"{columns} outlier fraction",
        )
        outlier_axis.set_ylabel("Outlier fraction")
        outlier_axis.set_ylim(bottom=0)
    axes[2].axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    axes[2].set_xlabel("Layer")
    axes[2].set_ylabel("p99 / median ratio")
    axes[2].set_title("Tail concentration and outliers")
    handles, labels = axes[2].get_legend_handles_labels()
    if outlier_axis is not None:
        outlier_handles, outlier_labels = outlier_axis.get_legend_handles_labels()
        handles += outlier_handles
        labels += outlier_labels
    axes[2].legend(handles, labels, fontsize=7)
    figure.suptitle(f"{target}: norm tails — {data['condition']}")
    return figure


def _draw_dendrogram(axis: Any, linkage: Sequence[Sequence[float]], leaf_count: int) -> None:
    """Draw a deterministic dendrogram directly from SciPy-compatible linkage rows."""
    if not linkage or leaf_count <= 1:
        axis.text(
            0.5, 0.5, "Clustering unavailable", ha="center", va="center", transform=axis.transAxes
        )
        return
    positions: dict[int, tuple[float, float]] = {
        leaf: (float(leaf), 0.0) for leaf in range(leaf_count)
    }
    for step, row in enumerate(linkage):
        left, right, height = int(row[0]), int(row[1]), float(row[2])
        if left not in positions or right not in positions:
            continue
        left_x, left_height = positions[left]
        right_x, right_height = positions[right]
        axis.plot([left_x, left_x], [left_height, height], color="#333333", linewidth=0.9)
        axis.plot([right_x, right_x], [right_height, height], color="#333333", linewidth=0.9)
        axis.plot([left_x, right_x], [height, height], color="#333333", linewidth=0.9)
        positions[leaf_count + step] = ((left_x + right_x) / 2.0, height)
    axis.set_xticks(range(leaf_count), range(leaf_count), rotation=90)
    axis.set_xlabel("Layer leaf")
    axis.set_ylabel("Linkage distance")


def _inter_layer_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    data = inter_layer_data(occurrences)
    if data is None:
        return None
    measures = data.get("measures", {})
    if not measures and "matrix" in data:
        measures = {str(data.get("measure", "similarity")): data}
    selected_measures = [
        (name, measure)
        for name, measure in measures.items()
        if isinstance(measure, dict) and "matrix" in measure
    ][:3]
    if not selected_measures and "matrix" in data:
        selected_measures = [(str(data.get("measure", "similarity")), data)]
    if not selected_measures:
        return None
    figure, axes = plt.subplots(2, 3, figsize=(max(size[0], 13), max(size[1], 7)))
    for axis in axes[0]:
        axis.set_axis_off()
    for axis, (name, measure) in zip(axes[0], selected_measures, strict=False):
        axis.set_axis_on()
        matrix = np.asarray(measure["matrix"], dtype=float)
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        axis.set_xlabel("Layer")
        axis.set_ylabel("Layer")
        display_name = "CKA" if name == "cka" else name.replace("_", " ").title()
        axis.set_title(display_name)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    for name, measure in selected_measures:
        adjacent = np.asarray(measure.get("adjacent_curve", []), dtype=float)
        if len(adjacent):
            axes[1, 0].plot(
                np.arange(len(adjacent)),
                adjacent,
                marker="o",
                markersize=3,
                label=name.replace("_", " "),
            )
    axes[1, 0].set_xlabel("Layer pair L → L+1")
    axes[1, 0].set_ylabel("Similarity")
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].set_title("Adjacent-layer similarity")
    axes[1, 0].legend(fontsize=7)

    layers = data.get("layers", list(range(len(data.get("matrix", [])))))
    linkage = data.get("clustering", {}).get("linkage", [])
    _draw_dendrogram(axes[1, 1], linkage, len(layers))
    dendrogram_suffix = " (representative sample)" if data.get("replicate_count", 1) > 1 else ""
    axes[1, 1].set_title(f"Agglomerative dendrogram{dendrogram_suffix}")

    clustering = data.get("clustering", {})
    labels = clustering.get("labels", [])
    if labels:
        axes[1, 2].step(layers, labels, where="mid", marker="o", markersize=3)
        axes[1, 2].set_yticks(sorted(set(labels)))
        axes[1, 2].set_xlabel("Layer")
        axes[1, 2].set_ylabel("Cluster")
        score = clustering.get("silhouette")
        score_label = f" (silhouette={score:.2f})" if isinstance(score, (int, float)) else ""
        axes[1, 2].set_title(f"Depth phases{score_label}")
    else:
        axes[1, 2].text(
            0.5,
            0.5,
            "Cluster labels unavailable",
            ha="center",
            va="center",
            transform=axes[1, 2].transAxes,
        )
        axes[1, 2].set_axis_off()
    figure.suptitle(f"{target}: inter-layer geometry — {data.get('selection', '')}")
    return figure


def _approximation_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    data = approximation_data(occurrences)
    if data is None:
        return None
    figure, axes = plt.subplots(2, 2, figsize=(max(size[0], 11), max(size[1], 7)))
    low_rank = data.get("low_rank", {})
    ranks = low_rank.get("ranks", [])
    for key in ("frobenius_error", "spectral_error", "energy_retained"):
        if key in low_rank:
            axes[0, 0].plot(ranks, low_rank[key], marker="o", label=key.replace("_", " "))
    axes[0, 0].set_xlabel("Retained rank")
    axes[0, 0].set_ylabel("Relative error / energy")
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_title("Low-rank reconstruction")
    axes[0, 0].legend(fontsize=7)

    quantization = data.get("quantization", {})
    bits = quantization.get("bits", [])
    if quantization.get("frobenius_error"):
        axes[0, 1].plot(
            bits,
            quantization["frobenius_error"],
            marker="o",
            label="Frobenius error",
        )
    axes[0, 1].set_xlabel("Quantization bits")
    axes[0, 1].set_ylabel("Relative Frobenius error")
    axes[0, 1].set_title(f"Quantization ({quantization.get('granularity', '')})")
    if quantization.get("sqnr_db"):
        sqnr_axis = axes[0, 1].twinx()
        sqnr_axis.plot(
            bits,
            quantization["sqnr_db"],
            color="#D55E00",
            marker="s",
            linestyle="--",
            label="SQNR",
        )
        sqnr_axis.set_ylabel("SQNR (dB)")

    records = data.get("records", [])
    pareto_series = [record.get("combined", {}).get("pareto", []) for record in records]
    for index, pareto in enumerate(pareto_series):
        if not pareto:
            continue
        axes[1, 0].plot(
            [point["bits_per_value"] for point in pareto],
            [point["frobenius_error"] for point in pareto],
            color="#999999",
            alpha=0.18,
            linewidth=0.7,
            label="per matrix" if index == 0 else None,
        )
    combined = data.get("combined", {})
    if combined.get("best_error"):
        axes[1, 0].plot(
            combined.get("budgets_bits_per_value", []),
            combined["best_error"],
            color="#0072B2",
            marker="o",
            linewidth=2,
            label="mean budget optimum",
        )
    axes[1, 0].set_xlabel("Bits per original value")
    axes[1, 0].set_ylabel("Relative Frobenius error")
    axes[1, 0].set_title("Low-rank + quantization Pareto")
    axes[1, 0].legend(fontsize=7)

    functional = data.get("attention_aware", {})
    if functional.get("enabled"):
        functional_low_rank = functional.get("low_rank", {})
        for key, label in (
            ("logit_error", "logit error · low rank"),
            ("attention_output_error", "output error · low rank"),
        ):
            values = functional_low_rank.get(key)
            if values:
                axes[1, 1].plot(
                    functional_low_rank.get("ranks", []),
                    values,
                    marker="o",
                    label=label,
                )
        functional_quant = functional.get("quantization", {})
        for key, label in (
            ("logit_error", "logit error · quantized"),
            ("attention_output_error", "output error · quantized"),
        ):
            values = functional_quant.get(key)
            if values:
                axes[1, 1].plot(
                    functional_quant.get("bits", []),
                    values,
                    marker="s",
                    linestyle="--",
                    label=label,
                )
        axes[1, 1].set_xlabel("Retained rank (solid) / bits (dashed)")
        axes[1, 1].set_ylabel("Relative functional error")
        axes[1, 1].set_title("Attention-aware sensitivity")
        axes[1, 1].legend(fontsize=6)
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "Enable attention-aware analysis\nto measure logit/output error",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
        )
        axes[1, 1].set_axis_off()
    figure.suptitle(f"{target}: approximation fidelity — {data.get('selection', '')}")
    return figure


def _target_comparison_figure(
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
                label = f"{target} · {_short_model(model)}"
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
            label=f"{pair} · {_short_model(model)}",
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


_BUILDERS = {
    "spectra": _spectra_figure,
    "singular_values_depth": _singular_values_depth_figure,
    "singular_value_ratio_depth": _singular_value_ratio_depth_figure,
    "rank_depth": _rank_depth_figure,
    "rank_length": _rank_length_figure,
    "heatmap": _heatmap_figure,
    "norms": _norms_figure,
    "inter_layer": _inter_layer_figure,
    "approximation": _approximation_figure,
}


def build_figure(
    name: str,
    target: str,
    occurrences: Sequence[TargetOccurrence],
    *,
    filters: ViewFilters | None = None,
    size: tuple[float, float] = (8.0, 4.0),
) -> Figure | None:
    """Build one catalogue figure without writing it."""
    if name not in _BUILDERS:
        if name == "target_comparison":
            raise ValueError("target_comparison requires grouped targets; use render_figures")
        raise ValueError(f"unknown figure name {name!r}; choose from {', '.join(FIGURE_NAMES)}")
    apply_style()
    active = filters or ViewFilters()
    builder = _BUILDERS[name]
    if name in {
        "spectra",
        "singular_values_depth",
        "singular_value_ratio_depth",
        "rank_depth",
        "heatmap",
        "norms",
    }:
        figure = builder(target, occurrences, active, size)
    else:
        figure = builder(target, occurrences, size)
    if figure is not None:
        figure.tight_layout()
    return figure


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _write_pgf(figure: Figure, path: Path) -> None:
    """Write deterministic, TeX-engine-independent PGF paths from Matplotlib lines."""
    lines = [
        "% TensorSpectra deterministic PGF",
        r"\begingroup",
        r"\begin{pgfpicture}",
        r"\pgfpathrectangle{\pgfpoint{0cm}{0cm}}{\pgfpoint{12cm}{7cm}}",
        r"\pgfusepath{stroke}",
    ]
    axis_count = max(len(figure.axes), 1)
    for axis_index, axis in enumerate(figure.axes):
        lines.append(f"% axis {axis_index}: {axis.get_title()}")
        lines.append(f"% xlabel: {axis.get_xlabel()}")
        lines.append(f"% ylabel: {axis.get_ylabel()}")
        left = 0.5 + axis_index * (11 / axis_count)
        width = 10 / axis_count
        for plotted in axis.lines:
            x = np.asarray(plotted.get_xdata(), dtype=float)
            y = np.asarray(plotted.get_ydata(), dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            x, y = x[finite], y[finite]
            if not len(x):
                continue
            x_range = np.ptp(x) or 1.0
            y_range = np.ptp(y) or 1.0
            normalized_x = left + width * (x - x.min()) / x_range
            normalized_y = 0.5 + 5.8 * (y - y.min()) / y_range
            lines.append(
                rf"\pgfpathmoveto{{\pgfpoint{{{normalized_x[0]:.6f}cm}}{{{normalized_y[0]:.6f}cm}}}}"
            )
            lines.extend(
                rf"\pgfpathlineto{{\pgfpoint{{{x_value:.6f}cm}}{{{y_value:.6f}cm}}}}"
                for x_value, y_value in zip(normalized_x[1:], normalized_y[1:], strict=True)
            )
            lines.append(r"\pgfusepath{stroke}")
    lines.extend((r"\end{pgfpicture}", r"\endgroup", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


def render_figures(
    runs: Sequence[ResultRun],
    output_dir: str | Path,
    *,
    format: str = "png",
    only: Sequence[str] | None = None,
    filters: ViewFilters | None = None,
    dpi: int = 200,
    size: tuple[float, float] = (9.0, 4.0),
) -> list[Path]:
    """Render selected catalogue figures per target and return written paths."""
    if format not in {"png", "pgf"}:
        raise ValueError("figure format must be png or pgf")
    selected = tuple(only) if only is not None else FIGURE_NAMES
    unknown = set(selected) - set(FIGURE_NAMES)
    if unknown:
        raise ValueError(f"unknown figures: {', '.join(sorted(unknown))}")
    active = filters or ViewFilters()
    grouped = select_targets(runs, active)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target, occurrences in grouped.items():
        tasks = []
        for name in (name for name in selected if name in _PER_TARGET_FIGURE_NAMES):
            if name in {"singular_values_depth", "singular_value_ratio_depth"}:
                conditions: dict[tuple[str, int | None], list[TargetOccurrence]] = {}
                for occurrence in occurrences:
                    key = (occurrence.run.model, occurrence.sequence_length)
                    conditions.setdefault(key, []).append(occurrence)
                for (model, length), condition in sorted(
                    conditions.items(), key=lambda item: (item[0][0], item[0][1] or -1)
                ):
                    suffix = "static" if length is None else f"s{length}"
                    tasks.append((name, condition, f"__{_slug(model)}__{suffix}"))
            else:
                tasks.append((name, occurrences, ""))
        for name, condition, suffix in tasks:
            figure = build_figure(name, target, condition, filters=active, size=size)
            if figure is None:
                warnings.warn(
                    f"skipping {name} for {target}: required data is unavailable",
                    VisualizationWarning,
                    stacklevel=2,
                )
                continue
            path = destination / f"{_slug(target)}__{name}{suffix}.{format}"
            if format == "png":
                figure.savefig(
                    path,
                    dpi=dpi,
                    metadata={"Software": "TensorSpectra", "Creation Time": None},
                )
            else:
                _write_pgf(figure, path)
            plt.close(figure)
            written.append(path)
    if "target_comparison" in selected:
        figure = _target_comparison_figure(grouped, active, size)
        if figure is None:
            warnings.warn(
                "skipping target_comparison: at least two of queries.Q, kv_cache.K, "
                "and kv_cache.V with per-unit rank data are required",
                VisualizationWarning,
                stacklevel=2,
            )
        else:
            figure.tight_layout()
            path = destination / f"cross_target__target_comparison.{format}"
            if format == "png":
                figure.savefig(
                    path,
                    dpi=dpi,
                    metadata={"Software": "TensorSpectra", "Creation Time": None},
                )
            else:
                _write_pgf(figure, path)
            plt.close(figure)
            written.append(path)
    return written
