from __future__ import annotations

import json
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest
import torch

from tensor_spectra.analysis import run
from tensor_spectra.cli import runner
from tensor_spectra.config import load_config
from tensor_spectra.extraction import MatrixRecord, TargetBundle
from tensor_spectra.logging import ResultValidationError, write
from tensor_spectra.viz import ViewFilters, load_results, render_figures, select_targets
from tensor_spectra.viz.data import VisualizationWarning, spectrum_series
from tensor_spectra.viz.figures import build_figure

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"
STABLE_ENVIRONMENT = {
    "python": "test",
    "torch": "test",
    "transformers": "test",
    "numpy": "test",
    "cuda": None,
    "cuda_available": False,
    "gpu": None,
    "os": "test-os",
    "git_sha": "0" * 40,
}


def _record(
    target: str,
    layer: int,
    matrix: torch.Tensor,
    *,
    static: bool,
) -> MatrixRecord:
    return MatrixRecord(
        target=target,
        layer=layer,
        unit=0 if not static else None,
        matrix=matrix.float(),
        axes=(
            {"rows": "out_dim", "cols": "in_dim"}
            if static
            else {"rows": "tokens", "cols": "channels"}
        ),  # type: ignore[arg-type]
        flags={"rope_applied": False, "hook_point": None},
    )


def _bundle(target: str, *, static: bool) -> TargetBundle:
    records = [
        _record(
            target,
            layer,
            torch.tensor([[3.0 + layer, 0.0], [0.0, 1.0], [1.0, 0.5]])
            if not static
            else torch.tensor([[2.0 + layer, 0.0], [0.0, 1.0]]),
            static=static,
        )
        for layer in range(2)
    ]
    first = records[0].matrix
    return TargetBundle(
        target=target,
        static=static,
        records=records,
        meta={
            "n_layers": 2,
            "n_units": 1,
            "R": first.shape[0],
            "C": first.shape[1],
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )


def _result_fixture(tmp_path: Path, *, summary: bool = False) -> Path:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K", "weights.q_proj"]
    config.output.verbosity = "summary" if summary else "full"
    config.output.save_sidecar_npz = not summary
    config.analysis.compute_singular_vectors = not summary
    analysis = run(
        [
            _bundle("kv_cache.K", static=False),
            _bundle("weights.q_proj", static=True),
        ],
        config,
    )
    return write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        sample={
            "sample_id": 0,
            "task": "viz",
            "target_length": 3,
            "actual_length": 3,
            "source_index": 0,
            "metadata": {},
        },
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )


def test_data_selectors_load_targets_and_sidecar_spectra(tmp_path: Path) -> None:
    path = _result_fixture(tmp_path)
    runs = load_results([path])
    grouped = select_targets(runs)
    assert set(grouped) == {"kv_cache.K", "weights.q_proj"}
    spectra = spectrum_series(grouped["kv_cache.K"])
    assert len(spectra) == 2
    assert len(spectra[0]["values"]) == 2
    assert spectra[0]["values"][0] >= spectra[0]["values"][1] > 0

    filtered = ViewFilters(
        models=frozenset({"hf-internal-testing/tiny-random-LlamaForCausalLM"}),
        sequence_lengths=frozenset({3}),
        layers=frozenset({1}),
        units=frozenset({0}),
    )
    selected = select_targets(runs, filtered)
    filtered_spectra = spectrum_series(selected["kv_cache.K"], filtered)
    assert len(filtered_spectra) == 1
    assert filtered_spectra[0]["layer"] == 1


def test_png_catalogue_is_valid_and_pixel_deterministic(tmp_path: Path) -> None:
    path = _result_fixture(tmp_path)
    runs = load_results([path])
    first = render_figures(
        runs,
        tmp_path / "first",
        format="png",
        only=["spectra", "inter_layer", "approximation"],
    )
    second = render_figures(
        runs,
        tmp_path / "second",
        format="png",
        only=["spectra", "inter_layer", "approximation"],
    )
    assert first
    assert len(first) == len(second)
    for left, right in zip(first, second, strict=True):
        assert left.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        np.testing.assert_array_equal(mpimg.imread(left), mpimg.imread(right))


def test_pgf_is_inputable_and_byte_deterministic(tmp_path: Path) -> None:
    path = _result_fixture(tmp_path)
    runs = load_results([path])
    filters = ViewFilters(targets=frozenset({"kv_cache.K"}))
    first = render_figures(
        runs,
        tmp_path / "first",
        format="pgf",
        only=["inter_layer"],
        filters=filters,
    )
    second = render_figures(
        runs,
        tmp_path / "second",
        format="pgf",
        only=["inter_layer"],
        filters=filters,
    )
    assert len(first) == len(second) == 1
    assert "\\begin{pgfpicture}" in first[0].read_text(encoding="utf-8")
    assert first[0].read_bytes() == second[0].read_bytes()


def test_cli_selection_emits_only_requested_target_and_figure(tmp_path: Path) -> None:
    path = _result_fixture(tmp_path)
    output = tmp_path / "cli"
    code = runner.main(
        [
            "figures",
            "--input",
            str(path),
            "--format",
            "png",
            "--out",
            str(output),
            "--only",
            "inter_layer",
            "--targets",
            "kv_cache.K",
        ]
    )
    assert code == 0
    assert [path.name for path in output.iterdir()] == ["kv_cache.K__inter_layer.png"]


def test_weight_axis_labels_do_not_leak_token_semantics(tmp_path: Path) -> None:
    path = _result_fixture(tmp_path)
    grouped = select_targets(load_results([path]))
    figure = build_figure("spectra", "weights.q_proj", grouped["weights.q_proj"])
    assert figure is not None
    labels = " ".join(axis.get_xlabel() + " " + axis.get_ylabel() for axis in figure.axes)
    assert "out_dim" in labels
    assert "in_dim" in labels
    assert "token" not in labels.lower()


def test_summary_and_missing_sidecar_are_nonfatal(tmp_path: Path) -> None:
    summary_path = _result_fixture(tmp_path / "summary", summary=True)
    with pytest.warns(VisualizationWarning, match="skipping spectra"):
        written = render_figures(
            load_results([summary_path]),
            tmp_path / "summary-figs",
            only=["spectra", "rank_depth"],
        )
    assert written
    assert all("rank_depth" in path.name for path in written)

    full_path = _result_fixture(tmp_path / "missing")
    full_path.with_suffix(".npz").unlink()
    grouped = select_targets(load_results([full_path]))
    with pytest.warns(VisualizationWarning, match="missing NPZ sidecar"):
        assert spectrum_series(grouped["kv_cache.K"]) == []


def test_visualization_refuses_incompatible_schema(tmp_path: Path) -> None:
    path = _result_fixture(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_version"] = "1.0.0"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ResultValidationError, match="unsupported schema_version"):
        load_results([path])
