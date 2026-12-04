"""Low-rank, quantization, and combined approximation error curves."""

from __future__ import annotations

from collections.abc import Sequence

from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    approximation_data,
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
