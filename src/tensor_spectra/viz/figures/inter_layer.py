"""Inter-layer similarity matrices, adjacency curves, and clustering dendrograms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    depth_axis_label,
    inter_layer_data,
)
from tensor_spectra.viz.style import plt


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


def inter_layer_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    data = inter_layer_data(occurrences)
    if data is None:
        return None
    depth_label = depth_axis_label(occurrences)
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
        axis.set_xlabel(depth_label)
        axis.set_ylabel(depth_label)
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
    axes[1, 0].set_xlabel(f"{depth_label} pair L → L+1")
    axes[1, 0].set_ylabel("Similarity")
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].set_title("Adjacent-layer similarity")
    if axes[1, 0].get_legend_handles_labels()[0]:  # no adjacent pair with a single layer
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
        axes[1, 2].set_xlabel(depth_label)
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
