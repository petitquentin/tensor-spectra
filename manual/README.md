# User manual: configurations, scripts and figures

The TensorSpectra user manual is a PDF of worked examples, distributed separately from this
repository. This folder holds what is needed to reproduce it: the configuration of every run,
the scripts that run them and post-process the results, and the figures and tables they
produced. Run every command from the repository root; results go to `runs/manual/`.

| Chapter | Configuration | Script |
|---|---|---|
| 3. Spectra of keys, values and queries | `configs/03-spectra.yaml` | `scripts/03-spectra.sh` |
| 4. Before and after RoPE | `configs/04-rope.yaml` | `scripts/04-rope.sh` |
| 5. Cross-layer similarity | `configs/05-cross-layer.yaml` | `scripts/05-cross-layer.sh`, `scripts/05-massive-token.py` |
| 6. Low rank and quantization | `configs/06-approximation.yaml`, `configs/06-approximation-pre.yaml` | `scripts/06-approximation.sh`, `scripts/06-tables.py` |
| 7. Whitened low rank | `configs/07-whitening.yaml` | `scripts/07-whitening.sh`, `scripts/07-held-out.py`, `scripts/07-tables.py` |

Chapters 1 and 2 use the default run and the result of chapter 3. Each `.sh` script runs the
analysis and renders the figures into `figures/<chapter>/`; set `SKIP_RUN=1` to only render
from an existing result. The configurations set `model.device_map: cuda`; on another device,
give the override to the script, which passes its arguments on to the runs (and
`05-massive-token.py` and `07-held-out.py` accept it too):

```bash
bash manual/scripts/03-spectra.sh --model.device_map mps    # or cpu
```

The run times given in the manual were measured on an NVIDIA RTX 5000 Ada laptop GPU (16 GB);
chapter 1 of the manual compares them with Apple M5 and M5 Max machines, on MPS and CPU.

The figures are outputs of `python -m tensor_spectra figures --format pgf` (PGF with their
raster images) and `--format dat` (pgfplots tables). The documentation is at
<https://petitquentin.github.io/tensor-spectra/>.
