# Targets and benchmark data

What can be extracted (`targets.selected`) and which inputs are fed to the model. Every target is normalized to `MatrixRecord`/`TargetBundle` (see [architecture.md](architecture.md#data-model)).

## Extracting KV-cache matrices

Extraction uses a target registry and a shared-forward extraction driver. The built-in
`kv_cache.K` and `kv_cache.V` targets read post-projection cache tensors from
`past_key_values` and normalize every layer/head to a detached float32 `[tokens, channels]`
matrix:

```python
import torch

from tensor_spectra.extraction import capture_targets

input_ids = torch.tensor([[1, 2, 3, 4]])
bundles = capture_targets(model, input_ids, config)
keys = bundles["kv_cache.K"]
```

By default the first capture error is raised. Pass `failures={}` to isolate failures per target
instead: a failing plugin (an out-of-memory error during the forward, a rejected input, a failed
extraction or calibration) only loses its own targets, which are recorded in the dict as
`target -> "ErrorType: message"`, and the other targets are still returned. If the shared forward
itself fails, it is replayed once per plugin; a replayed plugin runs without the forward settings
of the others (e.g. without the eager attention forced by `attention_probs`). `targets=[...]`
captures a subset of `targets.selected`.

Each `MatrixRecord` carries explicit axis semantics and RoPE flags. Each `TargetBundle` records
the layer/unit counts, matrix shape, original runtime dtype, and whether the attention kernel was
forced. GQA/MQA retains only distinct KV heads by default; set `targets.kv_cache.expand_gqa: true`
to duplicate each KV head across its query-head group for cross-model comparison.

## Additional built-in targets

The same registry and normalized `TargetBundle` interface provide:

- `queries.Q` captures per-head pre- or post-RoPE query matrices through architecture-checked
  attention hooks.
- `hidden_states` uses `output_hidden_states=True`; embedding output is optional and recorded as
  layer 0 when included.
- `mlp_activations` captures `pre_activation`, `post_activation`, or `down_proj_in` matrices and
  records the selected hook point.
- `attention_probs` forces eager attention, enforces `max_sequence_length`, and supports
  deterministic randomized top-k spectra marked as `truncated@k`.
- `weights.q_proj`, `weights.k_proj`, `weights.v_proj`, `weights.o_proj`, `weights.up_proj`,
  `weights.gate_proj`, and `weights.down_proj` read static checkpoint weights. Attention
  projections can be split per head without losing exact reconstruction of the original matrix.

All selected activation targets share one model forward per sample. Static targets run without a
benchmark or model forward and serialize under `model_level`; mixed runs analyze static weights
once while activation targets remain per-sample.

## Benchmark data

Deterministic benchmark adapters emit normalized `BenchmarkSample` records
containing `input_ids`, requested and actual lengths, task, source index, and metadata.

The synthetic adapter supports `natural`, `repeated`, and `random` modes. With
`force_exact_length: true`, every mode produces exactly the requested token count. Natural mode
without forcing stays within 10% below the requested length. Sample selection and random tokens are
derived from the configured seed and recorded `source_index`, making them reproducible regardless
of call order.

The real-data adapter uses the pinned
[`self-long/RULER-llama3-1M`](https://huggingface.co/datasets/self-long/RULER-llama3-1M)
dataset for the 13 RULER tasks and supported lengths from 4K through 1M. Its download test is
opt-in:

```bash
uv run pytest -m slow tests/test_data.py
```

Runs selecting only `weights.*` targets return no adapter and do not tokenize or load benchmark
data.
