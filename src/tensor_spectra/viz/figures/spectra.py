"""Singular-value spectra and depth profiles of singular values and their ratios."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    depth_axis_label,
    singular_values_depth_profiles,
    spectral_envelopes,
    target_axes,
)
from tensor_spectra.viz.figures.common import condition_series_label, profile_groups
from tensor_spectra.viz.style import plt


def spectra_figure(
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


def singular_values_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    profiles = singular_values_depth_profiles(occurrences, filters)
    groups = profile_groups(profiles)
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
        axis.set_xlabel(depth_axis_label(occurrences))
        axis.set_ylabel("Singular Value")
        axis.set_title(f"Per-Layer SVD · {condition_series_label(model, length)}")
        axis.grid(True, which="minor", alpha=0.12, linestyle=":")
        axis.legend(title="Median; dots = units/samples", fontsize=8, title_fontsize=7)
    figure.suptitle(target)
    return figure


def condition_number_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    """Condition number sigma_max / sigma_min of every unit and sample against depth.

    Each ratio is taken per matrix from its stored spectrum, then the median is drawn per layer;
    a zero smallest singular value is marked as infinite.
    """
    groups = profile_groups(
        [
            row
            for row in singular_values_depth_profiles(occurrences, filters)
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
        axis.set_xlabel(depth_axis_label(occurrences))
        axis.set_ylabel(r"Condition number $\kappa = \sigma_{\max}/\sigma_{\min}$")
        axis.set_title(f"Per-Layer Condition Number · {condition_series_label(model, length)}")
        axis.grid(True, which="minor", alpha=0.12, linestyle=":")
        axis.legend(title="Dots = individual units/samples", fontsize=7, title_fontsize=7)
    figure.suptitle(target)
    return figure
