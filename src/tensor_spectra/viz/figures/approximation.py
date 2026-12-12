"""Low-rank, quantization, and combined approximation error curves; occupied levels."""

from __future__ import annotations

from collections.abc import Sequence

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


def approximation_figure(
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
