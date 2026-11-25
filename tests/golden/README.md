# Golden-output regression tests

`tests/test_golden.py` freezes the numerical output of the analysis stack so refactors and
performance work cannot silently change results.

| Scenario | What it covers |
|---|---|
| `analysis_default` | All synthetic targets (K, V, Q, hidden states, attention probs, a static weight), every cross-layer measure, singular vectors, reconstruction + attention-aware approximation |
| `analysis_variants` | Per-unit Hungarian cross-layer matching, fixed-k complete linkage, whitened low rank with per-row errors, symmetric per-group clipped quantization, full attention SVD, exponential decay fit, value stats |
| `analysis_per_row_quant` | Per-model granularity, identity unit matching, per-row clipped quantization |
| `cli_end_to_end` | `python -m tensor_spectra run` on the cached tiny Llama checkpoint (skipped when not cached) |

Synthetic inputs come from `tensor_spectra.testing.synthetic_bundles("golden")`: deterministic,
structured matrices with no model or network access.

Floats are compared with `rel_tol=1e-4`, `abs_tol=1e-6` (see `harness.py`); integers, strings,
keys, and list lengths must match exactly. Condition numbers use `rel_tol=1e-2`: for
ill-conditioned matrices (kappa ~ 1e5, e.g. causal attention maps) the float32 smallest singular
value, hence the ratio, differs across LAPACK/BLAS builds by more than 1e-4.

## Updating

Only regenerate when a numerical change is **intended**, and review the JSON diff in the commit:

```bash
TENSOR_SPECTRA_UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py
git diff --stat tests/golden/data
```
