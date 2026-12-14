from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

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
from tensor_spectra.viz.data import (
    ResultRun,
    TargetOccurrence,
    VisualizationWarning,
    heatmap_data,
    rank_length_profiles,
    spectral_envelopes,
    spectrum_series,
)
from tensor_spectra.viz.figures import build_figure
from tensor_spectra.viz.figures.render import tex_escape_text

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
    limited = spectrum_series(grouped["kv_cache.K"], limit=1)
    assert len(limited) == 1
    np.testing.assert_array_equal(limited[0]["values"], spectra[0]["values"])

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
    text = first[0].read_text(encoding="utf-8")
    assert "\\begin{pgfpicture}" in text
    # Self-contained (tick labels use \mathdefault) and free of local installation paths.
    assert "\\providecommand{\\mathdefault}" in text
    assert "site-packages" not in text and str(Path.home()) not in text
    assert first[0].read_bytes() == second[0].read_bytes()
    for image in sorted((tmp_path / "first").glob("*.png")):
        assert image.read_bytes() == (tmp_path / "second" / image.name).read_bytes()


def test_tex_escape_keeps_math_and_escapes_text() -> None:
    assert (
        tex_escape_text(r"kv_cache.K: $\log_{10}$ cond, 10-90% & #1 {x}")
        == r"kv\_cache.K: $\log_{10}$ cond, 10-90\% \& \#1 \{x\}"
    )
    assert tex_escape_text("L \u2192 L+1 \u00b7 R\u00b2") == (
        r"L $\rightarrow$ L+1 \textperiodcentered{} R$^{2}$"
    )


def test_pgf_keeps_the_plotted_content(tmp_path: Path) -> None:
    runs = load_results([_result_fixture(tmp_path)])
    filters = ViewFilters(targets=frozenset({"kv_cache.K"}))
    written = render_figures(
        runs, tmp_path / "pgf", format="pgf", only=["heatmap", "norms"], filters=filters
    )
    by_name = {path.name: path.read_text(encoding="utf-8") for path in written}

    heatmap = by_name["kv_cache.K__heatmap.pgf"]
    # Heatmap rasters are written next to the .pgf and included by name.
    images = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", heatmap)
    assert images
    assert all((tmp_path / "pgf" / image).is_file() for image in images)

    norms = by_name["kv_cache.K__norms.pgf"]
    figure = build_figure(
        "norms",
        "kv_cache.K",
        select_targets(runs, filters)["kv_cache.K"],
        filters=filters,
    )
    assert figure is not None
    for axis in figure.axes:
        # Titles and axis labels survive (LaTeX-escaped), and bars are filled paths.
        for text in (axis.get_title(), axis.get_xlabel(), axis.get_ylabel()):
            if text:
                assert tex_escape_text(text) in norms
    assert r"\pgfusepath{fill}" in norms or r"\pgfusepath{stroke,fill}" in norms
    assert r"\definecolor{currentfill}" in norms


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not installed")
def test_pgf_figures_compile_with_latex(tmp_path: Path) -> None:
    runs = load_results([_result_fixture(tmp_path)])
    output = tmp_path / "pgf"
    written = render_figures(runs, output, format="pgf")
    assert written
    for figure in written:
        document = output / f"{figure.stem}-doc.tex"
        document.write_text(
            "\\documentclass{article}\n\\usepackage{pgf}\n\\begin{document}\n"
            f"\\input{{{figure.name}}}\n\\end{{document}}\n",
            encoding="utf-8",
        )
        completed = subprocess.run(
            ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", document.name],
            cwd=output,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stdout[-2000:]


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


def _rank_target(value: float, *, length: int) -> dict[str, Any]:
    unit = {
        "unit": 0,
        "shape": [length, 4],
        "rank": {"effective_entropy": value, "stable": value / 2},
        "energy_rank": {"0.95": min(4, int(np.ceil(value)))},
        "condition_number": 10.0,
        "decay": {"type": "power_law", "alpha": 1.0, "r2": 0.9},
        "singular_values": [value, 1.0, 0.5, 0.25],
        "row_norm_stats": {"p50": 1.0, "p99": 1.5, "max": 2.0},
        "col_norm_stats": {
            "p50": 1.0,
            "p99": 2.0,
            "max": 3.0,
            "outlier_count": 1,
        },
    }
    return {
        "static": False,
        "axes": {"rows": "tokens", "cols": "channels"},
        "meta": {"R": length, "C": 4},
        "layers": [{"layer": 0, "units": [unit]}],
    }


def _occurrence(run: ResultRun, target: str, value: float, length: int) -> TargetOccurrence:
    return TargetOccurrence(
        run=run,
        target=target,
        result=_rank_target(value, length=length),
        sequence_length=length,
        sample_id=length,
        static=False,
    )


def test_condition_specific_views_select_longest_length_without_pooling() -> None:
    run = ResultRun(Path("result.json"), {}, "test/model")
    occurrences = [
        _occurrence(run, "kv_cache.K", 1.0, 4),
        _occurrence(run, "kv_cache.K", 3.0, 16),
    ]

    heatmap = heatmap_data(occurrences)
    assert heatmap is not None
    assert heatmap["sequence_length"] == 16
    np.testing.assert_allclose(heatmap["matrix"], [[3.0]])

    envelopes = spectral_envelopes(occurrences)
    assert envelopes is not None
    assert "S=16" in envelopes["condition"]
    assert envelopes["matrix_count"] == 1


def test_rank_length_profiles_are_dimensionless_and_keep_dispersion() -> None:
    run = ResultRun(Path("result.json"), {}, "test/model")
    occurrences = [
        _occurrence(run, "kv_cache.K", 2.0, 4),
        _occurrence(run, "kv_cache.K", 3.0, 16),
    ]
    profile = rank_length_profiles(occurrences)["effective_rank_fraction"]
    assert [row["sequence_length"] for row in profile] == [4, 16]
    assert [row["median"] for row in profile] == pytest.approx([0.5, 0.75])
    assert all(row["count"] == 1 for row in profile)


def test_cross_target_comparison_renders_once(tmp_path: Path) -> None:
    targets = {
        "queries.Q": _rank_target(2.0, length=16),
        "kv_cache.K": _rank_target(2.5, length=16),
        "kv_cache.V": _rank_target(3.0, length=16),
    }
    run = ResultRun(
        Path("result.json"),
        {
            "model_level": {"targets": {}},
            "samples": [
                {
                    "sample_id": 0,
                    "sequence_length": 16,
                    "targets": targets,
                }
            ],
            "aggregates": {},
        },
        "test/model",
    )
    written = render_figures([run], tmp_path, format="png", only=["target_comparison"], dpi=80)
    assert [path.name for path in written] == ["cross_target__target_comparison.png"]
    assert written[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def _endpoint_occurrence(
    model: str, length: int, values: list[list[float]], *, truncated: bool = False
) -> TargetOccurrence:
    return TargetOccurrence(
        ResultRun(Path("result.json"), {}, model),
        "kv_cache.K",
        {
            "layers": [
                {
                    "layer": 2,
                    "units": [
                        {
                            "unit": index,
                            "shape": [length, 2],
                            "singular_values": spectrum,
                            "spectrum": "truncated@1" if truncated else "full",
                        }
                        for index, spectrum in enumerate(values)
                    ],
                }
            ]
        },
        length,
        0,
        False,
    )


def test_singular_value_profiles_preserve_conditions_replicates_and_filters() -> None:
    from tensor_spectra.viz.data import singular_values_depth_profiles

    occurrences = [
        _endpoint_occurrence("a", 4, [[10, 1], [20, 3]]),
        _endpoint_occurrence("a", 4, [[30, 5]]),
        _endpoint_occurrence("a", 8, [[100, 9]]),
        _endpoint_occurrence("b", 4, [[200, 0]]),
    ]
    rows = singular_values_depth_profiles(occurrences)
    assert len(rows) == 3
    assert rows[0]["largest"]["median"] == 20
    assert rows[0]["smallest"]["values"] == [1, 3, 5]
    assert rows[1]["largest"]["median"] == 100
    assert rows[2]["smallest"]["median"] == 0
    filtered = singular_values_depth_profiles(
        occurrences,
        ViewFilters(models=frozenset({"a"}), sequence_lengths=frozenset({4}), units=frozenset({1})),
    )
    assert len(filtered) == 1
    assert filtered[0]["largest"]["values"] == [20]
    assert singular_values_depth_profiles(occurrences, ViewFilters(layers=frozenset({0}))) == []


def test_singular_value_profiles_do_not_use_top_k_tail_as_minimum() -> None:
    from tensor_spectra.viz.data import singular_values_depth_profiles

    occurrence = _endpoint_occurrence("a", 4, [[10]], truncated=True)
    with pytest.warns(VisualizationWarning, match="truncated"):
        rows = singular_values_depth_profiles([occurrence])
    assert rows[0]["largest"]["median"] == 10
    assert rows[0]["smallest"] is None


def test_singular_value_depth_figure_matches_raw_endpoints_and_keeps_zero() -> None:
    from tensor_spectra.viz.style import plt

    for minimum, scale in [(1, "log"), (0, "symlog")]:
        occurrence = _endpoint_occurrence("a", 4, [[10, minimum], [20, minimum]])
        figure = build_figure("singular_values_depth", "kv_cache.K", [occurrence])
        assert figure is not None
        axis = figure.axes[0]
        assert axis.get_yscale() == scale
        assert axis.get_xlabel() == "Layer"
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [15])
        np.testing.assert_allclose(axis.lines[1].get_ydata(), [minimum])
        plt.close(figure)


def test_singular_value_depth_renders_all_lengths_and_models(tmp_path: Path) -> None:
    occurrences = [
        _endpoint_occurrence(model, length, [[10, 1]])
        for model in ["a", "b"]
        for length in [4, 8, 16, 32]
    ]
    runs = [
        ResultRun(
            Path(f"{occurrence.run.model}-{occurrence.sequence_length}.json"),
            {
                "model_level": {"targets": {}},
                "samples": [
                    {
                        "sample_id": 0,
                        "sequence_length": occurrence.sequence_length,
                        "targets": {"kv_cache.K": occurrence.result},
                    }
                ],
            },
            occurrence.run.model,
        )
        for occurrence in occurrences
    ]
    written = render_figures(runs, tmp_path, only=["singular_values_depth"], dpi=40)
    assert {path.name for path in written} == {
        f"kv_cache.K__singular_values_depth__{model}__s{length}.png"
        for model in ["a", "b"]
        for length in [4, 8, 16, 32]
    }
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in written)


def test_singular_value_depth_resolves_sidecars(tmp_path: Path) -> None:
    from tensor_spectra.viz.data import singular_values_depth_profiles

    runs = load_results([_result_fixture(tmp_path)])
    occurrences = select_targets(runs)["kv_cache.K"]
    rows = singular_values_depth_profiles(occurrences)
    spectra = spectrum_series(occurrences)
    assert len(rows) == 2
    for row, spectrum in zip(rows, spectra, strict=True):
        assert row["largest"]["median"] == pytest.approx(spectrum["values"][0])
        assert row["smallest"]["median"] == pytest.approx(spectrum["values"][-1])


def test_ratio_is_computed_per_matrix_before_aggregation() -> None:
    from tensor_spectra.viz.data import singular_values_depth_profiles
    from tensor_spectra.viz.style import plt

    occurrence = _endpoint_occurrence("a", 4, [[100, 10], [20, 1], [30, 10]])
    rows = singular_values_depth_profiles([occurrence])
    assert rows[0]["ratio"]["values"] == [10, 20, 3]
    assert rows[0]["ratio"]["median"] == 10
    figure = build_figure("condition_number_depth", "kv_cache.K", [occurrence])
    assert figure is not None
    assert figure.axes[0].get_yscale() == "log"
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), [10])
    plt.close(figure)


def test_ratio_retains_infinity_and_excludes_truncated_spectra() -> None:
    from tensor_spectra.viz.data import singular_values_depth_profiles
    from tensor_spectra.viz.style import plt

    occurrence = _endpoint_occurrence("a", 4, [[10, 0], [0, 0], [20, 1]])
    row = singular_values_depth_profiles([occurrence])[0]
    assert row["ratio"]["values"] == [float("inf"), float("inf"), 20]
    assert np.isinf(row["ratio"]["median"])
    figure = build_figure("condition_number_depth", "kv_cache.K", [occurrence])
    assert figure is not None
    assert np.isnan(figure.axes[0].lines[0].get_ydata()[0])
    assert any(
        "zero smallest SV" in label for label in figure.axes[0].get_legend_handles_labels()[1]
    )
    plt.close(figure)
    with pytest.warns(VisualizationWarning, match="truncated"):
        assert (
            build_figure(
                "condition_number_depth",
                "kv_cache.K",
                [_endpoint_occurrence("a", 4, [[10]], truncated=True)],
            )
            is None
        )


# Depth profiles of arbitrary metrics, layer spectra, and pgfplots tables --------------------


def _offset_bundle(n_layers: int, seed: int) -> TargetBundle:
    generator = torch.Generator().manual_seed(seed)
    records = []
    for layer in range(n_layers):
        for unit in range(2):
            noise = torch.randn(12, 3, generator=generator)
            offset = torch.tensor([4.0 + layer, -2.0, 1.0])
            records.append(
                MatrixRecord(
                    target="kv_cache.K",
                    layer=layer,
                    unit=unit,
                    matrix=noise + offset,
                    axes={"rows": "tokens", "cols": "channels"},  # type: ignore[arg-type]
                    flags={"rope_applied": False, "hook_point": None},
                )
            )
    return TargetBundle(
        target="kv_cache.K",
        static=False,
        records=records,
        meta={
            "n_layers": n_layers,
            "n_units": 2,
            "R": 12,
            "C": 3,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )


def _composed_result(tmp_path: Path, model: str, n_layers: int) -> Path:
    from tensor_spectra.logging.io import LoggedSample, write_many

    config = load_config(CONFIG_PATH)
    config.model.hf_id = model
    config.targets.selected = ["kv_cache.K"]
    config.output.verbosity = "full"
    config.output.save_sidecar_npz = False
    config.analysis.compose = "layer_group"
    config.analysis.layer_group_size = 2
    config.analysis.sigma_ratios = [2]
    config.analysis.offset.enabled = True
    samples = [
        LoggedSample(
            sample_id,
            run([_offset_bundle(n_layers, seed=10 * n_layers + sample_id)], config),
            {
                "sample_id": sample_id,
                "task": "viz",
                "target_length": 12,
                "actual_length": 12,
                "source_index": sample_id,
                "metadata": {},
            },
        )
        for sample_id in range(3)
    ]
    return write_many(
        samples,
        config,
        output_path=tmp_path / _slug_model(model) / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )


def _slug_model(model: str) -> str:
    return model.replace("/", "_")


def test_metric_value_resolves_paths_spectra_and_dotted_keys() -> None:
    from tensor_spectra.viz.data import metric_value

    unit = {
        "singular_values": [9.0, 3.0, 1.0],
        "energy_rank": {"0.95": 2},
        "sigma_ratios": {"2": 3.0},
        "condition_number": float("inf"),
        "offset": {"cos_u1_ones": 0.99, "bias": None},
        "centered_spectrum": {"singular_values": [2.0, 1.0], "energy_rank": {"0.9": 1}},
        "valid": True,
    }
    path = Path("result.json")
    assert metric_value(unit, "singular_values.1", path) == 9.0
    assert metric_value(unit, "singular_values.3", path) == 1.0
    assert metric_value(unit, "singular_values.4", path) is None
    assert metric_value(unit, "singular_values.0", path) is None
    assert metric_value(unit, "centered_spectrum.singular_values.2", path) == 1.0
    assert metric_value(unit, "energy_rank.0.95", path) == 2.0
    assert metric_value(unit, "centered_spectrum.energy_rank.0.9", path) == 1.0
    assert metric_value(unit, "sigma_ratios.2", path) == 3.0
    assert metric_value(unit, "offset.cos_u1_ones", path) == 0.99
    assert metric_value(unit, "offset.bias.to_sigma1", path) is None
    assert metric_value(unit, "condition_number", path) is None
    assert metric_value(unit, "valid", path) is None
    assert metric_value(unit, "missing.path", path) is None


def test_metric_depth_profiles_follow_layer_groups_across_samples(tmp_path: Path) -> None:
    from tensor_spectra.viz.data import depth_axis_label, metric_depth_profiles

    runs = load_results([_composed_result(tmp_path, "test/deep", 5)])
    occurrences = select_targets(runs)["kv_cache.K"]
    assert depth_axis_label(occurrences) == "Layer group"
    assert depth_axis_label(occurrences, "relative") == "Relative depth"

    rows = metric_depth_profiles(occurrences, "singular_values.1")
    # Layers 0-1 and 2-3 are composed; trailing layer 4 is dropped but still sets the span.
    assert [row["layer"] for row in rows] == [0, 1]
    assert [row["source_layers"] for row in rows] == [[0, 1], [2, 3]]
    assert [row["relative_depth"] for row in rows] == pytest.approx([0.125, 0.625])
    for row in rows:
        expected = [
            occurrence.result["layers"][row["layer"]]["units"][0]["singular_values"][0]
            for occurrence in occurrences
        ]
        assert row["count"] == 3
        assert row["mean"] == pytest.approx(np.mean(expected))
        assert (row["min"], row["max"]) == pytest.approx((min(expected), max(expected)))

    ratio = metric_depth_profiles(occurrences, "sigma_ratios.2")
    cosine = metric_depth_profiles(occurrences, "offset.cos_u1_ones")
    centered = metric_depth_profiles(occurrences, "centered_spectrum.singular_values.1")
    assert all(row["min"] >= 1 for row in ratio)
    assert all(0.9 < row["mean"] <= 1 for row in cosine)
    # Removing the column mean removes the dominant direction.
    assert all(c["mean"] < r["mean"] for c, r in zip(centered, rows, strict=True))
    assert metric_depth_profiles(occurrences, "no.such.metric") == []


def test_layer_spectra_profiles_summarize_raw_and_centered(tmp_path: Path) -> None:
    from tensor_spectra.viz.data import layer_spectra_profiles

    occurrences = select_targets(load_results([_composed_result(tmp_path, "test/m", 4)]))[
        "kv_cache.K"
    ]
    raw = layer_spectra_profiles(occurrences)
    centered = layer_spectra_profiles(occurrences, centered=True)
    assert [row["layer"] for row in raw] == [0, 1]
    assert [row["count"] for row in raw] == [3, 3]
    first = np.asarray(
        [item.result["layers"][0]["units"][0]["singular_values"] for item in occurrences]
    )
    np.testing.assert_allclose(raw[0]["mean"], first.mean(axis=0))
    np.testing.assert_allclose(raw[0]["max"], first.max(axis=0))
    # Two layers of two 3-channel heads side by side: 12 x 12 composed matrices.
    assert list(raw[0]["index"]) == list(range(1, 13))
    assert len(centered) == 2
    assert np.all(centered[0]["mean"] < raw[0]["mean"][0])


def _read_table(path: Path) -> np.ndarray:
    """Parse a pgfplots table as pgfplots does: ``%`` lines are comments, then a header row."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith("%")]
    return np.genfromtxt(lines, names=True)


def test_dat_tables_hold_depth_profiles_and_layer_spectra(tmp_path: Path) -> None:
    from tensor_spectra.viz.data import layer_spectra_profiles, metric_depth_profiles

    results = tmp_path / "results"
    paths = [
        _composed_result(results, "test/deep", 9),
        _composed_result(results, "test/shallow", 5),
    ]
    runs = load_results(paths)
    output = tmp_path / "tables"
    metrics = ["singular_values.1", "energy_rank.0.95"]
    written = render_figures(runs, output, format="dat", metrics=metrics)
    assert sorted(path.name for path in written) == [
        "kv_cache.K__layer_spectra__test_deep__s12.dat",
        "kv_cache.K__layer_spectra__test_shallow__s12.dat",
        "kv_cache.K__layer_spectra_centered__test_deep__s12.dat",
        "kv_cache.K__layer_spectra_centered__test_shallow__s12.dat",
        "kv_cache.K__metric_depth__test_deep__s12.dat",
        "kv_cache.K__metric_depth__test_shallow__s12.dat",
    ]
    occurrences = [
        item for item in select_targets(runs)["kv_cache.K"] if item.run.model == "test/deep"
    ]

    table = _read_table(output / "kv_cache.K__metric_depth__test_deep__s12.dat")
    rows = metric_depth_profiles(occurrences, "singular_values.1")
    assert list(table["layer"]) == [0, 1, 2, 3]
    assert list(table["first_layer"]) == [0, 2, 4, 6]
    assert list(table["last_layer"]) == [1, 3, 5, 7]
    np.testing.assert_allclose(table["depth"], [row["relative_depth"] for row in rows])
    for statistic in ("mean", "min", "max", "q10", "q90", "count"):
        np.testing.assert_allclose(
            table[f"singular_values_1_{statistic}"],
            [row[statistic] for row in rows],
            rtol=1e-8,
        )
    assert "energy_rank_0_95_mean" in table.dtype.names

    spectra = _read_table(output / "kv_cache.K__layer_spectra__test_deep__s12.dat")
    profiles = layer_spectra_profiles(occurrences)
    assert list(spectra["index"]) == list(range(1, 13))
    np.testing.assert_allclose(spectra["l3_mean"], profiles[3]["mean"], rtol=1e-8)

    with pytest.raises(ValueError, match="format dat supports only"):
        render_figures(runs, output, format="dat", only=["spectra"])
    with pytest.raises(ValueError, match="depth must be"):
        render_figures(runs, output, only=["metric_depth"], depth="absolute")


def test_metric_depth_overlays_models_on_relative_depth(tmp_path: Path) -> None:
    paths = [
        _composed_result(tmp_path, "test/deep", 9),
        _composed_result(tmp_path, "test/shallow", 5),
    ]
    occurrences = select_targets(load_results(paths))["kv_cache.K"]
    figure = build_figure(
        "metric_depth",
        "kv_cache.K",
        occurrences,
        metrics=["singular_values.1", "sigma_ratios.2", "offset.cos_u1_ones"],
        depth="relative",
        band="quantile",
    )
    assert figure is not None
    assert len(figure.axes) == 3
    for axis in figure.axes:
        assert axis.get_xlabel() == "Relative depth"
        assert len(axis.get_lines()) == 2
        xs = [line.get_xdata() for line in axis.get_lines()]
        assert all(0 <= value <= 1 for x in xs for value in x)
    assert figure.axes[1].get_ylabel() == r"$\sigma_1/\sigma_{2}$"

    single = build_figure(
        "metric_depth",
        "kv_cache.K",
        [item for item in occurrences if item.run.model == "test/deep"],
    )
    assert single is not None
    axis = single.axes[0]
    assert axis.get_xlabel() == "Layer group"
    assert [tick.get_text() for tick in axis.get_xticklabels()] == ["0-1", "2-3", "4-5", "6-7"]


def test_cli_renders_metric_depth_and_layer_spectra(tmp_path: Path) -> None:
    paths = [
        _composed_result(tmp_path / "results", "test/deep", 9),
        _composed_result(tmp_path / "results", "test/shallow", 5),
    ]
    output = tmp_path / "figures"
    code = runner.main(
        [
            "figures",
            "--input",
            str(tmp_path / "results"),
            "--out",
            str(output),
            "--only",
            "metric_depth,layer_spectra",
            "--metrics",
            "singular_values.1,offset.cos_u1_ones",
            "--depth",
            "relative",
            "--dpi",
            "60",
        ]
    )
    assert code == 0
    assert len(paths) == 2
    assert sorted(path.name for path in output.iterdir()) == [
        "kv_cache.K__layer_spectra__test_deep__s12.png",
        "kv_cache.K__layer_spectra__test_shallow__s12.png",
        "kv_cache.K__metric_depth.png",
    ]
    code = runner.main(
        [
            "figures",
            "--input",
            str(tmp_path / "results"),
            "--out",
            str(output / "dat"),
            "--format",
            "dat",
            "--only",
            "metric_depth",
        ]
    )
    assert code == 0
    assert len(list((output / "dat").glob("*.dat"))) == 2


def _occupied_levels_result(tmp_path: Path) -> Path:
    from tensor_spectra.logging.io import LoggedSample, write_many

    config = load_config(CONFIG_PATH)
    config.model.hf_id = "test/levels"
    config.targets.selected = ["kv_cache.K"]
    config.output.save_sidecar_npz = False
    config.cross_layer.enabled = False
    config.approximation.enabled = True
    config.approximation.low_rank.ranks = [1, 2, 3]
    config.approximation.quantization.bits = [2, 4, 8]
    config.approximation.combined.enabled = True
    config.approximation.combined.left.granularity = "per_col"
    config.approximation.combined.right.granularity = "per_row"
    config.approximation.combined.right.bits = [2, 4]
    config.approximation.combined.occupied_levels = True
    samples = [
        LoggedSample(
            sample_id,
            run([_offset_bundle(2, seed=40 + sample_id)], config),
            {
                "sample_id": sample_id,
                "task": "viz",
                "target_length": 12,
                "actual_length": 12,
                "source_index": sample_id,
                "metadata": {},
            },
        )
        for sample_id in range(2)
    ]
    return write_many(
        samples,
        config,
        output_path=tmp_path / "levels" / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )


def test_occupied_levels_profiles_summarize_each_direction(tmp_path: Path) -> None:
    from tensor_spectra.viz.data import occupied_levels_profiles

    runs = load_results([_occupied_levels_result(tmp_path)])
    occurrences = select_targets(runs)["kv_cache.K"]
    rows = occupied_levels_profiles(occurrences)
    assert [(row["side"], row["bits"]) for row in rows] == [
        ("left", 2),
        ("left", 4),
        ("left", 8),
        ("right", 2),
        ("right", 4),
    ]
    # 2 samples x 2 layers x 2 heads, each counted once per side and width.
    assert all(row["count"] == 8 and row["rank"] == 3 for row in rows)
    assert all(list(row["direction"]) == [1, 2, 3] for row in rows)

    expected = []
    for occurrence in occurrences:
        for record in occurrence.result["approximation"]["records"]:
            point = next(
                point
                for point in record["combined"]["surface"]
                if point["rank"] == 3 and point["left_bits"] == 4
            )
            expected.append(point["occupied_levels"]["left"])
    left4 = rows[1]
    np.testing.assert_allclose(left4["levels"]["mean"], np.mean(expected, axis=0))
    np.testing.assert_allclose(left4["levels"]["max"], np.max(expected, axis=0))
    assert np.all(left4["levels"]["max"] <= 16)
    assert np.all(left4["entropy"]["max"] <= 4 + 1e-12)

    first_layer = occupied_levels_profiles(occurrences, ViewFilters(layers=frozenset({0})))
    assert all(row["count"] == 4 for row in first_layer)
    assert occupied_levels_profiles(occurrences, rank=1)[0]["direction"].tolist() == [1]
    assert (
        occupied_levels_profiles(
            select_targets(load_results([_result_fixture(tmp_path)]))["kv_cache.K"]
        )
        == []
    )


def test_occupied_levels_figure_and_table(tmp_path: Path) -> None:
    from tensor_spectra.viz.data import occupied_levels_profiles

    runs = load_results([_occupied_levels_result(tmp_path)])
    written = render_figures(runs, tmp_path / "png", only=["occupied_levels"])
    assert [path.name for path in written] == ["kv_cache.K__occupied_levels__test_levels__s12.png"]
    figure = build_figure("occupied_levels", "kv_cache.K", select_targets(runs)["kv_cache.K"])
    assert figure is not None and len(figure.axes) == 4

    tables = render_figures(runs, tmp_path / "dat", format="dat", only=["occupied_levels"])
    assert [path.name for path in tables] == ["kv_cache.K__occupied_levels__test_levels__s12.dat"]
    assert "% rank: 3" in tables[0].read_text()
    table = _read_table(tables[0])
    rows = occupied_levels_profiles(select_targets(runs)["kv_cache.K"])
    assert list(table["direction"]) == [1, 2, 3]
    np.testing.assert_allclose(table["right_b2_entropy_mean"], rows[3]["entropy"]["mean"])
    np.testing.assert_allclose(table["left_b8_levels_min"], rows[2]["levels"]["min"])
    assert list(table["left_b4_count"]) == [8, 8, 8]


def _approximation_result(tmp_path: Path, *, combined: bool) -> Path:
    from tensor_spectra.testing import synthetic_bundles

    config = load_config(CONFIG_PATH)
    config.model.hf_id = "test/approximation"
    config.targets.selected = ["queries.Q", "kv_cache.K", "kv_cache.V"]
    config.output.save_sidecar_npz = False
    config.cross_layer.enabled = False
    config.approximation.low_rank.ranks = [1, 2, 4]
    config.approximation.low_rank.whiten = True
    config.approximation.combined.enabled = combined
    config.approximation.attention_aware.enabled = not combined
    config.approximation.attention_aware.separate_kv = not combined
    bundles = synthetic_bundles("golden", targets=config.targets.selected, seed=config.seed)
    return write(
        run(list(bundles.values()), config),
        config,
        output_path=tmp_path / f"approximation-{combined}" / "result.json",
        sample={
            "sample_id": 0,
            "task": "viz",
            "target_length": 12,
            "actual_length": 12,
            "source_index": 0,
            "metadata": {},
        },
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )


def _legend_labels(axis: Any) -> list[str]:
    legend = axis.get_legend()
    return [text.get_text() for text in legend.get_texts()] if legend is not None else []


def test_approximation_figure_draws_whitened_curve_and_only_computed_panels(
    tmp_path: Path,
) -> None:
    runs = load_results([_approximation_result(tmp_path, combined=False)])
    occurrences = select_targets(runs)
    figure = build_figure("approximation", "kv_cache.K", occurrences["kv_cache.K"])
    assert figure is not None
    titles = [axis.get_title() for axis in figure.axes if axis.get_title()]
    # No combined block: no empty Pareto panel.
    assert titles == [
        "Low-rank reconstruction",
        "Quantization (per_col)",
        "Attention-aware sensitivity",
    ]
    assert "logit error · whitened" in _legend_labels(figure.axes[0])
    whitened = next(line for line in figure.axes[0].lines if line.get_label().endswith("whitened"))
    expected = occurrences["kv_cache.K"][0].result["approximation"]["low_rank"]["whitening"]
    np.testing.assert_allclose(whitened.get_ydata(), expected["frobenius_error"])
    values = build_figure("approximation", "kv_cache.V", occurrences["kv_cache.V"])
    assert "output error (exact keys) · whitened" in _legend_labels(values.axes[0])
    functional = _legend_labels(
        next(axis for axis in figure.axes if axis.get_title() == "Attention-aware sensitivity")
    )
    assert "output error, keys only · low rank" in functional
    assert "output error, values only · quantized" in functional

    runs = load_results([_approximation_result(tmp_path, combined=True)])
    figure = build_figure("approximation", "kv_cache.K", select_targets(runs)["kv_cache.K"])
    titles = [axis.get_title() for axis in figure.axes if axis.get_title()]
    assert titles == [
        "Low-rank reconstruction",
        "Quantization (per_col)",
        "Low-rank + quantization Pareto",
    ]


def _rope_bundle(n_layers: int, seed: int) -> TargetBundle:
    """Pre-RoPE keys [12 tokens, 4 channels] per head, with a toy RoPE per layer."""
    generator = torch.Generator().manual_seed(seed)
    records = [
        MatrixRecord(
            target="kv_cache.K",
            layer=layer,
            unit=unit,
            matrix=torch.randn(12, 4, generator=generator) + torch.tensor([3.0, 0.0, 1.0, 0.0]),
            axes={"rows": "tokens", "cols": "channels"},  # type: ignore[arg-type]
            flags={"rope_applied": False, "hook_point": "self_attn.pre_rope"},
        )
        for layer in range(n_layers)
        for unit in range(2)
    ]

    def rotation(theta: float):
        def rotate(matrix: torch.Tensor) -> torch.Tensor:
            angles = torch.arange(matrix.shape[0], dtype=matrix.dtype)[:, None] * torch.tensor(
                [theta, theta / 10], dtype=matrix.dtype
            )
            even, odd = matrix[:, 0::2], matrix[:, 1::2]
            cos, sin = torch.cos(angles), torch.sin(angles)
            return torch.cat([even * cos - odd * sin, even * sin + odd * cos], dim=1)

        return rotate

    return TargetBundle(
        target="kv_cache.K",
        static=False,
        records=records,
        meta={
            "n_layers": n_layers,
            "n_units": 2,
            "R": 12,
            "C": 4,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
        rotations={layer: rotation(0.5 + layer) for layer in range(n_layers)},
    )


def _rope_result(tmp_path: Path) -> Path:
    from tensor_spectra.logging.io import LoggedSample, write_many

    config = load_config(CONFIG_PATH)
    config.model.hf_id = "test/rope"
    config.targets.selected = ["kv_cache.K"]
    config.targets.kv_cache.source = "hooks"
    config.targets.kv_cache.rope = "pre"
    config.analysis.rope_comparison = True
    config.analysis.sigma_ratios = [2]
    config.output.save_sidecar_npz = False
    config.cross_layer.enabled = False
    config.approximation.enabled = False
    samples = [
        LoggedSample(
            sample_id,
            run([_rope_bundle(3, seed=70 + sample_id)], config),
            {
                "sample_id": sample_id,
                "task": "viz",
                "target_length": 12,
                "actual_length": 12,
                "source_index": sample_id,
                "metadata": {},
            },
        )
        for sample_id in range(2)
    ]
    return write_many(
        samples,
        config,
        output_path=tmp_path / "rope" / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )


def test_rope_comparison_profiles_pair_pre_and_post_per_layer(tmp_path: Path) -> None:
    from tensor_spectra.viz.data import rope_comparison_profiles

    occurrences = select_targets(load_results([_rope_result(tmp_path)]))["kv_cache.K"]
    profiles = rope_comparison_profiles(occurrences)
    assert list(profiles)[:4] == [
        "pre.norms.spectral",
        "post.norms.spectral",
        "pre.rank.stable",
        "post.rank.stable",
    ]
    assert list(profiles)[-3:] == [
        "pre.sigma_ratios.2",
        "post.sigma_ratios.2",
        "spectrum_relative_change",
    ]
    assert "pre.norms.frobenius" not in profiles  # RoPE preserves it: not drawn
    # 2 samples x 2 heads per layer.
    rows = profiles["post.rank.stable"]
    assert [row["layer"] for row in rows] == [0, 1, 2]
    assert all(row["count"] == 4 for row in rows)
    expected = [
        record["post"]["rank"]["stable"]
        for occurrence in occurrences
        for record in occurrence.result["rope_comparison"]["records"]
        if record["layer"] == 1
    ]
    assert rows[1]["mean"] == pytest.approx(np.mean(expected))
    # The toy rotation changes the spectrum, so pre and post differ.
    assert all(row["mean"] > 0 for row in profiles["spectrum_relative_change"])

    filtered = rope_comparison_profiles(
        occurrences, ViewFilters(layers=frozenset({2}), units=frozenset({0}))
    )
    assert [(row["layer"], row["count"]) for row in filtered["pre.norms.spectral"]] == [(2, 2)]
    plain = select_targets(load_results([_result_fixture(tmp_path)]))["kv_cache.K"]
    assert rope_comparison_profiles(plain) == {}


def test_rope_comparison_figure_and_table(tmp_path: Path) -> None:
    import warnings

    from tensor_spectra.viz.data import rope_comparison_profiles

    runs = load_results([_rope_result(tmp_path)])
    written = render_figures(runs, tmp_path / "png", only=["rope_comparison"])
    assert [path.name for path in written] == ["kv_cache.K__rope_comparison__test_rope__s12.png"]
    figure = build_figure("rope_comparison", "kv_cache.K", select_targets(runs)["kv_cache.K"])
    # sigma_1, stable, effective rank, kappa, 3 energy ranks, sigma_1/sigma_2, change.
    assert figure is not None and len([axis for axis in figure.axes if axis.get_visible()]) == 9

    tables = render_figures(runs, tmp_path / "dat", format="dat", only=["rope_comparison"])
    assert [path.name for path in tables] == ["kv_cache.K__rope_comparison__test_rope__s12.dat"]
    table = _read_table(tables[0])
    profiles = rope_comparison_profiles(select_targets(runs)["kv_cache.K"])
    assert list(table["layer"]) == [0, 1, 2]
    np.testing.assert_allclose(
        table["post_rank_stable_mean"], [row["mean"] for row in profiles["post.rank.stable"]]
    )
    np.testing.assert_allclose(
        table["spectrum_relative_change_max"],
        [row["max"] for row in profiles["spectrum_relative_change"]],
    )

    # Without a comparison: keys and queries warn, other targets are silently left out.
    plain = load_results([_result_fixture(tmp_path)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert render_figures(plain, tmp_path / "plain", only=["rope_comparison"]) == []
    messages = [str(warning.message) for warning in caught]
    assert messages and all("kv_cache.K" in message for message in messages)
