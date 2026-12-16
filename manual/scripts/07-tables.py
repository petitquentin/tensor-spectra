"""Chapter 7: plain and whitened low-rank curves as a pgfplots table, and the rows of two tables.

Reads the run (runs/manual/ch07-whitening/result.json) and the output of 07-held-out.py
(held-out.json next to it). Run from the repository root:
    uv run python manual/scripts/07-tables.py [held-out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tensor_spectra.logging import read

RUN = Path("runs/manual/ch07-whitening")
OUT = Path("manual/figures/07-whitening")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj")

result = read(RUN / "result.json")
held_out = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else RUN / "held-out.json").read_text())
curves = held_out["curves"]
targets = result["aggregates"]["per_target"]
weights = result["model_level"]["targets"]


def low_rank(target: str) -> dict:
    return targets[target]["approximation"]["low_rank"]


keys, values = low_rank("kv_cache.K"), low_rank("kv_cache.V")
attention = targets["kv_cache.K"]["approximation"]["attention_aware"]["low_rank"]
key_all = curves["kv_cache.K, logit error on all queries"]
value_all = curves["kv_cache.V, output error (values only) on all queries"]

# Figure: run-level means over all queries, by rank of the 64 head channels.
columns = {
    "K_matrix": keys["frobenius_error"]["mean"],
    "K_logit_plain": key_all["plain"],
    "K_logit_whitened": keys["whitening"]["frobenius_error"]["mean"],
    "V_matrix": values["frobenius_error"]["mean"],
    "V_output_plain": value_all["plain"],
    "V_output_whitened": values["whitening"]["frobenius_error"]["mean"],
    "KV_output_plain": attention["attention_output_error"]["mean"],
}
lines = [" ".join(["rank", *columns])]
for index, rank in enumerate(keys["ranks"]):
    lines.append(" ".join([str(rank), *(f"{column[index]:.6f}" for column in columns.values())]))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "curves_kv.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(OUT / "curves_kv.dat")


def row(label: str, *values: float | str) -> str:
    cells = [value if isinstance(value, str) else f"{value:.2f}" for value in values]
    return " & ".join([label, *cells]) + r" \\"


def write(name: str, rows: list[str]) -> None:
    """Rows of a LaTeX table, read by the chapter with \\input."""
    (OUT / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(OUT / name)


# Held-out table (KV): second half of each prompt, at ranks 8, 16, 32 and 48.
picks = [keys["ranks"].index(rank) for rank in (8, 16, 32, 48)]
rows = []
key_half = curves["kv_cache.K, logit error on the queries of the second half"]
value_half = curves["kv_cache.V, output error (values only) on the queries of the second half"]
for index in picks:
    rows.append(
        row(
            str(keys["ranks"][index]),
            *(key_half[name][index] for name in ("plain", "held-out", "in-sample")),
            *(value_half[name][index] for name in ("plain", "held-out", "in-sample")),
        )
    )
write("table_kv.tex", rows)

# Weights table at a quarter of the rank: matrix error, k_0.95, output errors on another prompt.
quarter = held_out["fractions"].index(0.25)
rows = []
for name in PROJECTIONS:
    block = weights[f"weights.{name}"]["approximation"]["low_rank"]
    other = curves[f"weights.{name}, output error on the inputs of another prompt"]
    rows.append(
        row(
            r"\cmd{" + name.replace("_", r"\_") + "}",
            block["frobenius_error"][quarter],
            f"{block['k_0.95_mean']:.0f}",
            f"{block['whitening']['k_0.95_mean']:.0f}",
            block["whitening"]["frobenius_error"][quarter],
            *(other[method][quarter] for method in ("plain", "held-out", "in-sample")),
        )
    )
write("table_weights.tex", rows)
