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

No target reads the logits, so the forward asks for the last position's only
(`logits_to_keep=1`, or `num_logits_to_keep=1` on older Transformers) when the model's forward
accepts it. At long context this removes the `[L, vocab]` logits tensor, about 9 GiB in float32
for a 152k vocabulary at 16k tokens.

Sliding-window layers (Mistral, Gemma 2/3, Cohere2, GPT-OSS, ...) keep only their last window of
tokens in the cache: a prompt longer than the window fails with an explicit error under
`source: past_key_values`; use `targets.kv_cache.source: hooks` to capture every token. Query and
KV bundles also carry each layer's attention model (scaling, sliding window, logit soft-capping),
which attention-aware errors and value whitening use to recompute attention as the model does.

Each `MatrixRecord` carries explicit axis semantics and RoPE flags. Each `TargetBundle` records
the layer/unit counts, matrix shape, original runtime dtype, and whether the attention kernel was
forced. GQA/MQA retains only distinct KV heads by default; set `targets.kv_cache.expand_gqa: true`
to duplicate each KV head across its query-head group for cross-model comparison.

`targets.kv_cache.source: hooks` recomputes keys and values from the attention input instead of
reading the cache, which also gives pre-RoPE keys (`rope: pre`); `queries.Q` always uses hooks.
Recomputation applies the projection bias, any normalization the attention module applies to
its projections before RoPE (Qwen3 and Gemma3 per-head `q_norm`/`k_norm`, OLMo2 whole-projection
norms, Cohere and Phi layer norms), and the rotation of the model's own modeling file
(`apply_rotary_pos_emb`, e.g. Cohere's interleaved RoPE; partial rotary dimensions rotate only
the leading channels), so post-RoPE hook captures equal the cached tensors (tested for Llama,
Qwen2, Qwen3, OLMo2, Cohere and Phi). Models whose modeling file defines no such function
(remote code) fall back to the Llama convention; an unrecognized signature is refused. Set
`targets.kv_cache.qk_norm: skip` (or `targets.queries.qk_norm: skip`) to capture the raw
projection without that normalization; records then carry `flags.qk_norm_applied: false`
(`true` when the normalization is applied, `null` for models without one). Skipping requires
hooks and is refused with attention-aware approximation and KV whitening, which need the
tensors the model attends with. Hooks refuse attention modules with a normalization they cannot
reproduce (an unrecognized `*norm*` child, or one without weights whose scope is ambiguous).

## Additional built-in targets

The same registry and normalized `TargetBundle` interface provide:

- `queries.Q` captures per-head pre- or post-RoPE query matrices through architecture-checked
  attention hooks.
- `hidden_states` uses `output_hidden_states=True`; embedding output is optional and recorded as
  layer 0 when included.
- `mlp_activations` captures `pre_activation`, `post_activation`, or `down_proj_in` matrices and
  records the selected hook point.
- `attention_probs` forces eager attention, enforces `max_sequence_length`, and supports
  deterministic randomized top-k spectra marked as `truncated@k` (`svd`, `top_k`,
  `oversampling`, `power_iterations`); row/column statistics stay exact and each matrix
  records its randomized-SVD parameters and seed under `svd`.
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

`data.task` takes one task or a list. A run over several tasks draws `n_samples` rows for every
task and sequence length (task by task, then length by length); each task draws the same rows as
a run over that task alone, and the result adds `aggregates.by_task`:

```yaml
data:
  benchmark: ruler
  task: [niah_single_1, niah_multikey_1, vt, cwe, fwe, qa_1]
  sequence_lengths: [16384]
  truncation: middle
```

The dataset was generated with the Llama 3 tokenizer; other tokenizers can produce more tokens
than the target length. `data.truncation` chooses where the excess is removed: `end` (default,
the question at the end of the prompt is lost), `middle` (keeps the leading special tokens, the
first half of the budget and the last half, so the instructions and the question survive), or
`start` (keeps the leading special tokens and the last tokens). Each RULER sample records
`tokenized_length`, `truncated_tokens` and `truncation` in its metadata. Shorter prompts are
padded only with `force_exact_length`.

Runs selecting only `weights.*` targets return no adapter and do not tokenize or load benchmark
data.
