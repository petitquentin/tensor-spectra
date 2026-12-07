# Configuration, reproducibility, and the CLI

How a run is described (typed YAML + dotted overrides), how models are pinned and loaded, and how the `run` command behaves. For the code layout see [architecture.md](architecture.md).

## Reproducibility core

```python
from tensor_spectra.repro import collect_environment, config_hash, set_global_seed

set_global_seed(7)
environment = collect_environment()
digest = config_hash({"seed": 7, "model": {"dtype": "float32"}})
```

`set_global_seed` seeds Python, NumPy, and PyTorch and enables deterministic PyTorch settings.
`collect_environment` records the key library, platform, accelerator, and repository versions.
`config_hash` produces a stable SHA-256 digest from a configuration-like object.

Bitwise determinism is only promised for the same configuration and pinned environment.
Different hardware, Python/library versions, or accelerator kernels can produce numerical drift;
the environment record exists to make those differences explicit.

## Configuration

A run is described by one YAML file matching section 8 of the specification. Configuration is
strictly typed: unknown fields and unsupported values are rejected instead of being silently
ignored. The model ID is required; its revision is optional. When omitted, the current `main`
revision is resolved on Hugging Face to an immutable commit SHA before hashing or running the
configuration. Branches and tags are resolved in the same way; an exact 40-character commit SHA
skips this Hub lookup. Model and tokenizer always load from the same resolved commit.

```yaml
seed: 7
run_name: tiny-example
model:
  hf_id: hf-internal-testing/tiny-random-LlamaForCausalLM
  revision: 9fb191250dd56d0ba7ec9785a025ed29c03d5998
  dtype: float32
  device_map: cpu
targets:
  selected: [kv_cache.K, kv_cache.V]
data:
  benchmark: synthetic
  task: repeated-tokens
  sequence_lengths: [16]
  n_samples: 2
```

Load, serialize, and hash a configuration through the public API:

```python
from tensor_spectra.config import config_hash, dump_config, load_config

config = load_config(
    "config.yaml",
    overrides=["--model.dtype", "float32", "--targets.selected", "[kv_cache.K]"],
)
dump_config(config, "resolved-config.yaml")
digest = config_hash(config)
```

Override values use YAML syntax, so booleans, numbers, lists, and `null` retain their types. Both
`--data.n_samples 4` and `--data.n_samples=4` forms are accepted. A complete test configuration
is available in [`tests/configs/tiny.yaml`](../tests/configs/tiny.yaml).

## Loading and inspecting models

Model and tokenizer loading uses the same resolved 40-character Hugging Face commit revision for
both artifacts. The configured runtime dtype, device map, attention implementation, and remote-code
policy are applied during loading; models are returned in evaluation mode.

```python
from tensor_spectra.config import load_config
from tensor_spectra.models import describe, load_model_and_tokenizer

config = load_config("config.yaml")
model, tokenizer = load_model_and_tokenizer(config)
architecture = describe(model)
```

`architecture` normalizes common Hugging Face configuration names into `n_layers`, `n_heads`,
`n_kv_heads`, `d_head`, `d_ff`, `hidden_size`, `rope`, and `gqa_factor`. CPU loading is supported
with `model.device_map: cpu`; Hugging Face sharding strategies such as `auto` are passed through.
The whole model must fit on the selected devices: if Accelerate offloads part of it to CPU RAM or
disk (its weights are then meta tensors), loading fails with `OffloadedModelError`, which names the
offloaded modules. Set `model.device_map` to a single device that holds the model (`cuda`, `mps`,
or `cpu`), use a smaller `model.dtype`, or use a smaller model.

## End-to-end CLI

Run the complete model → data → extraction → analysis → logging pipeline directly from a
Hugging Face model ID, using its latest `main` revision:

```bash
python -m tensor_spectra run --model HuggingFaceTB/SmolLM2-135M
```

Use `--revision <commit-sha-or-branch-or-tag>` to select a particular revision. The exact resolved
SHA is printed when loading and recorded in the result JSON, together with the resolved config
and its hash. Resolving `main`, a branch, or a tag requires Hub access; supplying a full commit SHA
avoids that lookup and allows loading already cached model files offline.

Without `--config`, other settings use the schema defaults (KV-cache K/V targets, one synthetic
sample at length 1024, `bfloat16`, and automatic device placement). For a small CPU run:

```bash
python -m tensor_spectra run \
  --model HuggingFaceTB/SmolLM2-135M \
  --model.dtype float32 \
  --model.device_map cpu \
  --data.sequence_lengths '[32]'
```

You can also start from a YAML configuration:

```bash
uv run python -m tensor_spectra run --config tests/configs/tiny.yaml
```

`--model` overrides the YAML model ID and resolves its latest `main` unless `--revision` is also
given; the old YAML revision is discarded even if the ID is unchanged. With only `--config`, an
existing pinned revision is preserved. `--revision` alone overrides the configured model's
revision. The aliases `--model.hf_id` and `--model.revision` are also supported, including the
`--option=value` form. See `python -m tensor_spectra run --help` for these options.

The canonical result is written to `<output.dir>/<run_name>/result.json`, with an optional
`result.npz` sidecar. Dotted overrides follow the same YAML parsing rules as the configuration API:

```bash
uv run python -m tensor_spectra run \
  --config tests/configs/tiny.yaml \
  --analysis.compute_singular_vectors true \
  --data.n_samples 4 \
  --output.dir ./my-runs
```

Validate the configuration, load and inspect the model, check target support, and print the full
target × task × sequence-length × sample plan without loading benchmark samples or running analysis:

```bash
uv run python -m tensor_spectra run --config tests/configs/tiny.yaml --dry-run
```

Use `--skip-existing` for idempotent jobs. It exits successfully without loading the model when the
canonical `result.json` already exists:

```bash
uv run python -m tensor_spectra run --config tests/configs/tiny.yaml --skip-existing
```

Every analyzed sample is checkpointed under `<output.dir>/<run_name>/.checkpoints/`. If a run is
interrupted (crash, out-of-memory, job time limit), rerun the same command with `--resume`: samples
whose checkpoint matches the configuration hash are restored instead of recomputed, samples whose
extraction failed are retried, and the checkpoints are deleted once `result.json` is written. A run
without `--resume` discards existing checkpoints.

```bash
uv run python -m tensor_spectra run --config my-run.yaml --resume
```

Failures are isolated per target: a target that fails in one sample (for instance
`attention_probs` running out of memory) is recorded under `failures` with that sample, and the
other targets of the sample are still captured and analyzed. A static target whose capture fails
with the first sample is retried with the next one. A sample with any failed extraction is not
checkpointed, so `--resume` captures it again. `aggregates.run_summary` reports successful samples, failed samples, target
failures, and the total analyzed matrix count.
