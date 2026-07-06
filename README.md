# TensorSpectra

TensorSpectra is a reproducible Python framework for extracting user-selected tensor
populations from Hugging Face Transformer models and computing numerical and spectral
descriptors. The KV cache is the flagship target; queries, hidden states, MLP activations,
attention maps, and weights are planned as additional targets.

The project is under incremental development following [SPECS.md](SPECS.md). Step 0 provides
the package scaffold and reproducibility core; model loading and spectral analysis are not yet
implemented.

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
