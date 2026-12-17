# TensorSpectra

![Author](https://img.shields.io/badge/author-petitquentin-orange)

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/tensor-spectra?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/tensor-spectra)

![Last commit](https://img.shields.io/github/last-commit/petitquentin/tensor-spectra)
![Repo size](https://img.shields.io/github/repo-size/petitquentin/tensor-spectra)

![PyPI](https://img.shields.io/pypi/v/tensor-spectra)
![Python versions](https://img.shields.io/pypi/pyversions/tensor-spectra)
![Wheel](https://img.shields.io/pypi/wheel/tensor-spectra)
![License](https://img.shields.io/pypi/l/tensor-spectra)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25321354.svg)](https://doi.org/10.5281/zenodo.25321354)

TensorSpectra is a reproducible Python framework for extracting user-selected tensor
populations from Hugging Face Transformer models and computing numerical and spectral
descriptors. The KV cache is the flagship target, accompanied by queries, hidden states, MLP
activations, attention maps, and decoder projection weights.

Every run pins the model revision, records the resolved configuration, its hash, and the
environment, and writes a schema-versioned JSON result (plus an optional NPZ sidecar) that the
figure renderer and the interactive explorer read without loading the model.

## Installation

Install the PyPI package (Python 3.10 or newer):

```bash
python -m pip install tensor-spectra
python -m tensor_spectra --help
```

The distribution is named `tensor-spectra`; the Python import is `tensor_spectra`. PDF export from
the web explorer needs the `pdf` extra (`pip install 'tensor-spectra[pdf]'`, plus Chrome or
Chromium).

## Quick start

Analyze a model (latest `main` revision, resolved to a commit SHA) with schema defaults —
KV-cache K/V, one synthetic sample of 1024 tokens, `bfloat16`, automatic device placement:

```bash
python -m tensor_spectra run --model HuggingFaceTB/SmolLM2-135M
```

A small CPU run with dotted overrides, a YAML config, or a dry run that only prints the plan:

```bash
python -m tensor_spectra run --model HuggingFaceTB/SmolLM2-135M \
  --model.dtype float32 --model.device_map cpu --data.sequence_lengths '[32]'
python -m tensor_spectra run --config tests/configs/tiny.yaml
python -m tensor_spectra run --config tests/configs/tiny.yaml --dry-run
```

Render figures or explore a saved result:

```bash
python -m tensor_spectra figures --input runs/<run_name>/result.json --out figures
python -m tensor_spectra explore --input runs/<run_name>/result.json --port 8050
```

Or run every analysis on one model and render every figure into one folder, with an HTML
gallery (`full_analysis/index.html`; see [docs/visualization.md](docs/visualization.md#full-analysis)):

```bash
python -m tensor_spectra full --model HuggingFaceTB/SmolLM2-135M --out full_analysis
```

The same pipeline is available from Python:

```python
from tensor_spectra.config import load_config
from tensor_spectra.pipeline import run_pipeline

outcome = run_pipeline(load_config("tests/configs/tiny.yaml"))
print(outcome.output_path)
```

## Documentation

The documentation is published at <https://petitquentin.github.io/tensor-spectra/>, with one
version per release and a `dev` version for the unreleased code. Its sources are the Markdown
files below:

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Pipeline, module map, data model, invariants, how to add targets/metrics/figures |
| [docs/configuration.md](docs/configuration.md) | Reproducibility, YAML configuration and overrides, model loading, `run` CLI options |
| [docs/targets.md](docs/targets.md) | Extraction targets (KV cache, queries, hidden states, MLP, attention, weights) and benchmark data |
| [docs/analysis.md](docs/analysis.md) | Spectral engine, orchestration, cross-layer similarity, approximation, result logging |
| [docs/model-analysis-output.md](docs/model-analysis-output.md) | Field-by-field reference of the result document |
| [docs/visualization.md](docs/visualization.md) | Static figure catalogue and the web explorer |
| [docs/figures-and-analysis.md](docs/figures-and-analysis.md) | How to read each figure (local file, not versioned) |
| [docs/examples.md](docs/examples.md) | Real-model example scripts and presets |
| [CHANGELOG.md](CHANGELOG.md) | Changes in each release |
| [docs/history/](docs/history/) | Original specification and past audits |

## Development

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

Preview the documentation site locally (MkDocs with the Material theme, configured in
`mkdocs.yml`):

```bash
uv run --group docs mkdocs serve
```

Numerical regressions are guarded by golden-output tests (`tests/test_golden.py`, see
[`tests/golden/README.md`](tests/golden/README.md)); analysis performance is measured with
[`benchmarks/bench_analysis.py`](benchmarks/README.md) on synthetic, model-shaped inputs.

Contributor and AI-agent orientation (commands, layout, conventions) is in [AGENTS.md](AGENTS.md).

### Branches and releases

- `dev` is the integration branch: push work and open feature pull requests against `dev`.
- `main` only receives pull requests from `dev`, merged with a merge commit. Each merge into
  `main` is a release: the `Release` workflow runs the CI, publishes the package to PyPI, then
  tags `vX.Y.Z` and creates the GitHub release.
- Before opening the `dev` → `main` pull request, bump `project.version` in `pyproject.toml`
  above the latest version on PyPI. The `Release gate` checks reject pull requests into `main`
  that do not come from `dev` or that reuse a published version; branch rules on `main` require
  these checks and the CI to pass.
- Record user-visible changes in [CHANGELOG.md](CHANGELOG.md) and date the new version's section
  in the same pull request.

## Citation

If you use TensorSpectra in your research, please cite the software archived on Zenodo,
[doi:10.5281/zenodo.25321354](https://doi.org/10.5281/zenodo.25321354). This DOI always resolves to the latest version; each release also has its
own DOI, listed on the Zenodo page. GitHub's "Cite this repository" button gives the same
reference in APA and BibTeX from [CITATION.cff](CITATION.cff).

```bibtex
@software{petit_tensorspectra,
  author    = {Petit, Quentin},
  title     = {TensorSpectra: reproducible spectral analysis of tensors from Transformer models},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25321354},
  url       = {https://doi.org/10.5281/zenodo.25321354}
}
```

## License

TensorSpectra is released under the [MIT License](LICENSE).
