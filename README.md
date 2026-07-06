# TensorSpectra

TensorSpectra is a reproducible Python framework for extracting user-selected tensor
populations from Hugging Face Transformer models and computing numerical and spectral
descriptors. The KV cache is the flagship target; queries, hidden states, MLP activations,
attention maps, and weights are planned as additional targets.

The project is under incremental development following [SPECS.md](SPECS.md). Steps 0–1 provide
the package scaffold, reproducibility core, and typed configuration system; model loading and
spectral analysis are not yet implemented.

## Development setup with uv

Install [uv](https://docs.astral.sh/uv/), then create the project environment and install the
locked dependencies:

```bash
uv sync --dev
```

This creates `.venv` and uses the Python version in `.python-version`. Run commands inside the
environment without activating it:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

After changing dependencies, run `uv lock` and commit the updated `uv.lock`.

## Reproducibility core

```python
from tensorspectra.repro import collect_environment, config_hash, set_global_seed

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
ignored. In particular, model and tokenizer revisions must be supplied explicitly.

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
from tensorspectra.config import config_hash, dump_config, load_config

config = load_config(
    "config.yaml",
    overrides=["--model.dtype", "float32", "--targets.selected", "[kv_cache.K]"],
)
dump_config(config, "resolved-config.yaml")
digest = config_hash(config)
```

Override values use YAML syntax, so booleans, numbers, lists, and `null` retain their types. Both
`--data.n_samples 4` and `--data.n_samples=4` forms are accepted. A complete test configuration
is available in [`tests/configs/tiny.yaml`](tests/configs/tiny.yaml).

## Loading and inspecting models

Model and tokenizer loading uses the same required 40-character Hugging Face commit revision for
both artifacts. The configured runtime dtype, device map, attention implementation, and remote-code
policy are applied during loading; models are returned in evaluation mode.

```python
from tensorspectra.config import load_config
from tensorspectra.models import describe, load_model_and_tokenizer

config = load_config("config.yaml")
model, tokenizer = load_model_and_tokenizer(config)
architecture = describe(model)
```

`architecture` normalizes common Hugging Face configuration names into `n_layers`, `n_heads`,
`n_kv_heads`, `d_head`, `d_ff`, `hidden_size`, `rope`, and `gqa_factor`. CPU loading is supported
with `model.device_map: cpu`; Hugging Face sharding strategies such as `auto` are passed through.
