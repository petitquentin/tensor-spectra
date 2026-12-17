# TensorSpectra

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

Render figures or explore a saved result:

```bash
python -m tensor_spectra figures --input runs/<run_name>/result.json --out figures
python -m tensor_spectra explore --input runs/<run_name>/result.json --port 8050
```

Or run every analysis on one model and render every figure into one folder, with an HTML
gallery (see [Full analysis](visualization.md#full-analysis)):

```bash
python -m tensor_spectra full --model HuggingFaceTB/SmolLM2-135M --out full_analysis
```

The same pipeline is available from Python:

```python
from tensor_spectra.config import load_config
from tensor_spectra.pipeline import run_pipeline

outcome = run_pipeline(load_config("config.yaml"))
print(outcome.output_path)
```

## Where to go next

| Page | Contents |
|---|---|
| [Gallery](gallery.md) | Example figures from a full analysis of Qwen2.5-0.5B-Instruct |
| [Configuration and CLI](configuration.md) | Reproducibility, YAML configuration and overrides, model loading, `run` CLI options |
| [Extraction targets](targets.md) | KV cache, queries, hidden states, MLP, attention, weights, and benchmark data |
| [Analyses](analysis.md) | Spectral engine, cross-layer similarity, approximation, result logging |
| [Figures and explorer](visualization.md) | Static figure catalogue and the web explorer |
| [Examples](examples.md) | Real-model example scripts and presets |
| [Limitations](limitations.md) | What is refused or approximated, and what to do instead |
| [Result document](model-analysis-output.md) | Field-by-field reference of the result document |
| [Architecture](architecture.md) | Pipeline, module map, data model, and how to extend the library |
| [Changelog](../CHANGELOG.md) | Changes in each release |

## Citation

If you use TensorSpectra in your research, please cite it as
[doi:10.5281/zenodo.25321354](https://doi.org/10.5281/zenodo.25321354) (Zenodo; this DOI resolves to the latest version, and each release has its
own DOI on the Zenodo page). The full metadata are in [CITATION.cff](../CITATION.cff).

```bibtex
@software{petit_tensorspectra,
  author    = {Petit, Quentin},
  title     = {TensorSpectra: reproducible spectral analysis of tensors from Transformer models},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25321354},
  url       = {https://doi.org/10.5281/zenodo.25321354}
}
```

TensorSpectra is released under the MIT License.
