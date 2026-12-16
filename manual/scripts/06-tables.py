"""Chapter 6: approximation curves of both runs as pgfplots tables (rank and bit width).

Run from the repository root: uv run python manual/scripts/06-tables.py
"""

from __future__ import annotations

from pathlib import Path

from tensor_spectra.logging import read

OUT = Path("manual/figures/06-approximation")
post = read("runs/manual/ch06-approximation/result.json")["aggregates"]["per_target"]
pre = read("runs/manual/ch06-approximation-pre/result.json")["aggregates"]["per_target"]


def mean(block: dict, key: str) -> list[float]:
    """The run-level mean curve of one approximation field."""
    return block[key]["mean"]


columns = {}
for side, targets in (("post", post), ("pre", pre)):
    keys = targets["kv_cache.K"]["approximation"]
    attention = keys["attention_aware"]
    columns[f"K_{side}_frobenius"] = mean(keys["low_rank"], "frobenius_error")
    columns[f"logit_{side}"] = mean(attention["low_rank"], "logit_error")
    columns[f"output_{side}"] = mean(attention["low_rank"], "attention_output_error")
    # attention_aware.separate_kv: keys alone, then values alone approximated.
    columns[f"output_K_{side}"] = mean(attention["low_rank"], "attention_output_error_keys_only")
    columns[f"output_V_{side}"] = mean(attention["low_rank"], "attention_output_error_values_only")
    columns[f"K_{side}_quant"] = mean(keys["quantization"], "frobenius_error")
    columns[f"qlogit_{side}"] = mean(attention["quantization"], "logit_error")
    columns[f"qoutput_{side}"] = mean(attention["quantization"], "attention_output_error")
    columns[f"qoutput_K_{side}"] = mean(
        attention["quantization"], "attention_output_error_keys_only"
    )
    columns[f"qoutput_V_{side}"] = mean(
        attention["quantization"], "attention_output_error_values_only"
    )
values = post["kv_cache.V"]["approximation"]
columns["V_frobenius"] = mean(values["low_rank"], "frobenius_error")
columns["V_quant"] = mean(values["quantization"], "frobenius_error")

ranks = post["kv_cache.K"]["approximation"]["low_rank"]["ranks"]
bits = post["kv_cache.K"]["approximation"]["quantization"]["bits"]
for name, axis, label, keys in (
    (
        "rank",
        ranks,
        "rank",
        [
            "K_post_frobenius",
            "K_pre_frobenius",
            "V_frobenius",
            "logit_post",
            "logit_pre",
            "output_post",
            "output_pre",
            "output_K_post",
            "output_K_pre",
            "output_V_post",
            "output_V_pre",
        ],
    ),
    (
        "bits",
        bits,
        "bits",
        [
            "K_post_quant",
            "K_pre_quant",
            "V_quant",
            "qlogit_post",
            "qlogit_pre",
            "qoutput_post",
            "qoutput_pre",
            "qoutput_K_post",
            "qoutput_K_pre",
            "qoutput_V_post",
            "qoutput_V_pre",
        ],
    ),
):
    lines = [" ".join([label, *keys])]
    for index, x in enumerate(axis):
        lines.append(" ".join([str(x), *(f"{columns[key][index]:.6f}" for key in keys)]))
    (OUT / f"curves_{name}.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / f"curves_{name}.dat")
