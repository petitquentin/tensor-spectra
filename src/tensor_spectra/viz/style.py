"""Deterministic, headless Matplotlib style."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tensor_spectra-matplotlib")

import matplotlib

matplotlib.use("Agg", force=True)

from matplotlib import pyplot as plt

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "path.simplify": False,
        }
    )
