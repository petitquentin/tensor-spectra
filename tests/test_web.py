from __future__ import annotations

import base64
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from tensor_spectra.cli import runner
from tensor_spectra.logging import ResultValidationError, validate_document
from tensor_spectra.viz.data import ResultRun
from tensor_spectra.web import (
    VIEW_NAMES,
    ExportError,
    PresetError,
    ResultLibrary,
    apply_view_preset,
    build_figure,
    control_options,
    create_app,
    decode_uploaded_result,
    figure_to_pdf,
    read_view_preset,
    run_from_store,
    run_to_store,
    view_preset,
)
from tensor_spectra.web.data import target_selector_style


def _unit(layer: int, *, spectra: bool) -> dict[str, Any]:
    unit = {
        "unit": 0,
        "axes": {"rows": "tokens", "cols": "channels"},
        "flags": {"rope_applied": True, "hook_point": None},
        "shape": [4, 2],
        "valid": True,
        "issues": [],
        "spectrum": "full",
        "norms": {"frobenius": 3.5 + layer, "spectral": 3.0 + layer, "nuclear": 4.0 + layer},
        "rank": {
            "algebraic": 2,
            "effective_entropy": 1.5 + layer,
            "stable": 1.2 + layer,
            "numerical": {"0.01": 2},
        },
        "energy_rank": {"0.95": 2 + layer},
        "condition_number": 3.0 + layer,
        "row_norm_stats": {"mean": 1.0 + layer},
        "col_norm_stats": {"mean": 2.0 + layer},
        "decay": {"type": "power_law", "alpha": 1.0, "r2": 0.9},
    }
    if spectra:
        unit["singular_values"] = [3.0 + layer, 1.0]
    return unit


def _target(*, spectra: bool = True, static: bool = False) -> dict[str, Any]:
    layers = [
        {
            "layer": layer,
            "layer_summary": {
                "rank.effective_entropy": {"mean": 1.5 + layer},
                "rank.stable": {"mean": 1.2 + layer},
                "energy_rank.0.95": {"mean": 2.0 + layer},
                "condition_number": {"mean": 3.0 + layer},
            },
            "units": [_unit(layer, spectra=spectra)],
        }
        for layer in range(2)
    ]
    return {
        "static": static,
        "axes": {
            "rows": "out_dim" if static else "tokens",
            "cols": "in_dim" if static else "channels",
        },
        "meta": {
            "n_layers": 2,
            "n_units": 1,
            "R": 4,
            "C": 2,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
        "granularity": "per_unit",
        "model_summary": {"rank.effective_entropy": {"mean": 2.0}},
        "layers": layers,
        "inter_layer_similarity": {
            "enabled": True,
            "measure": "cka",
            "layers": [0, 1],
            "matrix": [[1.0, 0.8], [0.8, 1.0]],
            "adjacent_curve": [0.8],
            "clustering": {
                "enabled": True,
                "labels": [0, 1],
                "linkage": [[0, 1, 0.2, 2]],
            },
        },
        "approximation": {
            "enabled": True,
            "low_rank": {
                "ranks": [1, 2],
                "frobenius_error": [0.4, 0.0],
                "spectral_error": [0.3, 0.0],
            },
            "quantization": {
                "bits": [2, 4, 8],
                "granularity": "per_col",
                "frobenius_error": [0.3, 0.1, 0.01],
                "sqnr_db": [10.0, 20.0, 35.0],
            },
            "records": [
                {
                    "layer": 0,
                    "unit": 0,
                    "combined": {
                        "pareto": [
                            {"bits_per_value": 1.0, "frobenius_error": 0.4},
                            {"bits_per_value": 2.0, "frobenius_error": 0.2},
                        ]
                    },
                }
            ],
        },
    }


def _document(*, spectra: bool = True, single_target: bool = False) -> dict[str, Any]:
    sample_targets = {"kv_cache.K": _target(spectra=spectra)}
    if not single_target:
        sample_targets["hidden_states"] = _target(spectra=spectra)
    document = {
        "schema_version": "2.0.0",
        "run": {
            "run_name": "web-test",
            "config_hash": "0" * 64,
            "config": {"model": {"hf_id": "test/model"}},
            "targets_selected": list(sample_targets),
            "model_metadata": {"hf_id": "test/model"},
            "environment": {
                "python": "test",
                "torch": "test",
                "transformers": "test",
                "numpy": "test",
                "cuda": None,
                "cuda_available": False,
                "gpu": None,
                "os": "test",
                "git_sha": "0" * 40,
            },
            "timestamps": {"written_at": "fixed"},
        },
        "model_level": {"targets": {}},
        "samples": [
            {
                "sample_id": 0,
                "task": "web",
                "sequence_length": 8,
                "token_length_actual": 8,
                "source_index": 0,
                "metadata": {},
                "targets": sample_targets,
            }
        ],
        "aggregates": {},
        "failures": [],
    }
    validate_document(document)
    return document


def _run(*, spectra: bool = True, single_target: bool = False) -> ResultRun:
    return ResultRun(
        Path("result.json"), _document(spectra=spectra, single_target=single_target), "test/model"
    )


def _component_ids(component: Any) -> set[str]:
    found = {component.id} if getattr(component, "id", None) else set()
    children = getattr(component, "children", None)
    if isinstance(children, list):
        for child in children:
            found.update(_component_ids(child))
    elif children is not None and not isinstance(children, str):
        found.update(_component_ids(children))
    return found


def test_control_options_and_all_views_are_plot_ready() -> None:
    run = _run()
    options = control_options(run, "kv_cache.K")
    assert options["targets"] == ["hidden_states", "kv_cache.K"]
    assert options["sequence_lengths"] == [8]
    assert options["layers"] == [0, 1]
    assert options["units"] == [0]
    assert set(options["views"]) == set(VIEW_NAMES)

    for view in VIEW_NAMES:
        figure = build_figure(run, "kv_cache.K", view)
        assert len(figure.data) > 0, view


def test_reactive_filters_and_series_visibility_change_the_plot() -> None:
    run = _run()
    complete = build_figure(run, "kv_cache.K", "spectra")
    layer_one = build_figure(run, "kv_cache.K", "spectra", layers=[1])
    assert len(complete.data) == 4
    assert len(layer_one.data) == 2

    all_norms = build_figure(run, "kv_cache.K", "norms")
    row_only = build_figure(run, "kv_cache.K", "norms", visible_series=["row"])
    assert len(all_norms.data) == 2
    assert len(row_only.data) == 1


def test_summary_only_result_disables_spectra_gracefully() -> None:
    run = _run(spectra=False)
    assert "spectra" not in control_options(run)["views"]
    figure = build_figure(run, "kv_cache.K", "spectra")
    assert not figure.data
    assert "unavailable" in figure.layout.annotations[0].text.lower()


def test_upload_decode_store_round_trip_and_malformed_error() -> None:
    document = _document()
    encoded = base64.b64encode(json.dumps(document).encode()).decode()
    uploaded = decode_uploaded_result(f"data:application/json;base64,{encoded}", "result.json")
    assert uploaded.path.name == "result.json"
    assert not uploaded.path.parent.exists()  # sidecars are never read from the server's cwd
    restored = run_from_store(run_to_store(uploaded))
    assert restored.document == document
    assert restored.model == "test/model"

    with pytest.raises(ResultValidationError, match="cannot decode"):
        decode_uploaded_result("data:application/json;base64,not-base64")


def test_app_layout_callbacks_and_single_target_behavior(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    path.write_text(json.dumps(_document(single_target=True)), encoding="utf-8")
    app = create_app(path)
    ids = _component_ids(app.layout)
    assert {
        "result-store",
        "upload-result",
        "target-selector",
        "view-selector",
        "metric-selector",
        "explorer-graph",
        "export-button",
        "preset-save-button",
        "preset-upload",
        "preset-store",
    } <= ids
    assert len(app.callback_map) >= 5
    assert target_selector_style(True) == {"display": "none"}
    assert control_options(_run(single_target=True))["single_target"] is True


def test_explore_cli_passes_server_options(monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, Any] = {}

    def fake_launch(path: str | None, **kwargs: Any) -> None:
        called.update({"path": path, **kwargs})

    monkeypatch.setattr(runner, "launch_explorer", fake_launch)
    assert (
        runner.main(
            [
                "explore",
                "--input",
                "result.json",
                "other/",
                "--host",
                "0.0.0.0",
                "--port",
                "9000",
                "--debug",
            ]
        )
        == 0
    )
    assert called == {
        "path": ["result.json", "other/"],
        "host": "0.0.0.0",
        "port": 9000,
        "debug": True,
    }


def _named_run(name: str, path: str, *, scale: float = 1.0) -> ResultRun:
    document = _document()
    document["run"]["run_name"] = name
    document["run"]["timestamps"] = {"written_at": name}
    for target in document["samples"][0]["targets"].values():
        for layer in target["layers"]:
            layer["layer_summary"]["rank.effective_entropy"]["mean"] *= scale
    validate_document(document)
    return ResultRun(Path(path), document, "test/model")


def test_targets_are_overlaid_in_every_view() -> None:
    run = _run()
    targets = ["kv_cache.K", "hidden_states"]
    options = control_options(run, targets)
    assert options["selected_targets"] == targets
    assert set(options["views"]) == set(VIEW_NAMES)

    depth = build_figure(run, targets, "rank_depth")
    assert [trace.name for trace in depth.data] == targets
    assert depth.data[0].line.color != depth.data[1].line.color
    assert "kv_cache.K, hidden_states" in depth.layout.title.text

    spectra = build_figure(run, targets, "spectra")
    # One legend entry per target, every layer of both targets drawn.
    assert [trace.name for trace in spectra.data if trace.showlegend is not False] == targets
    assert len(spectra.data) == 8

    heatmap = build_figure(run, targets, "heatmap")
    assert len(heatmap.data) == 2
    assert {trace.coloraxis for trace in heatmap.data} == {"coloraxis"}

    inter_layer = build_figure(run, targets, "inter_layer")
    assert sum(trace.type == "heatmap" for trace in inter_layer.data) == 2
    assert [trace.name for trace in inter_layer.data if trace.type == "scatter"] == targets

    approximation = build_figure(run, targets, "approximation")
    names = {trace.name for trace in approximation.data}
    assert {"kv_cache.K frobenius_error", "hidden_states Pareto"} <= names

    norms = build_figure(run, targets, "norms", visible_series=["row"])
    assert [trace.name for trace in norms.data] == [f"{t} row norms" for t in targets]


def test_runs_are_overlaid_with_distinct_labels() -> None:
    first = _named_run("baseline", "a/result.json")
    second = _named_run("baseline", "b/result.json", scale=2.0)
    third = _named_run("whitened", "c/result.json")
    runs = [first, second, third]
    assert control_options(runs, "kv_cache.K")["runs"] == [
        "baseline [1]",
        "baseline [2]",
        "whitened",
    ]
    figure = build_figure(runs, "kv_cache.K", "rank_depth")
    assert [trace.name for trace in figure.data] == ["baseline [1]", "baseline [2]", "whitened"]
    assert list(figure.data[1].y) == [2 * value for value in figure.data[0].y]

    both = build_figure(runs[:2], ["kv_cache.K", "hidden_states"], "rank_length")
    assert [trace.name for trace in both.data] == [
        "baseline [1] · kv_cache.K",
        "baseline [1] · hidden_states",
        "baseline [2] · kv_cache.K",
        "baseline [2] · hidden_states",
    ]


def test_result_library_deduplicates_and_keeps_documents_on_the_server() -> None:
    library = ResultLibrary()
    first = _named_run("one", "a/result.json")
    key = library.add(first)
    assert library.add(_named_run("one", "a/result.json")) == key
    other = library.add(_named_run("two", "a/result.json"))
    assert other != key
    assert library.get([other, "missing", key]) == [library.get([other])[0], first]
    library.clear()
    assert library.get([key]) == []


def test_whitened_low_rank_curve_is_drawn_when_present() -> None:
    document = _document(single_target=True)
    target = document["samples"][0]["targets"]["kv_cache.K"]
    target["approximation"]["low_rank"]["whitening"] = {
        "applied": True,
        "source": "queries.Q",
        "frobenius_error": [0.2, 0.0],
    }
    run = ResultRun(Path("result.json"), document, "test/model")
    figure = build_figure(run, "kv_cache.K", "approximation")
    whitened = [trace for trace in figure.data if trace.name == "whitened frobenius_error"]
    assert len(whitened) == 1
    assert list(whitened[0].x) == [1, 2]
    hidden = build_figure(run, "kv_cache.K", "approximation", visible_series=["frobenius_error"])
    assert "whitened frobenius_error" not in {trace.name for trace in hidden.data}


def test_sqnr_is_drawn_on_its_own_decibel_axis() -> None:
    figure = build_figure(_run(), "kv_cache.K", "approximation")
    traces = {trace.name: trace for trace in figure.data}
    error_axis = traces["quant frobenius_error"].yaxis
    sqnr_axis = traces["quant sqnr_db"].yaxis
    assert sqnr_axis != error_axis
    assert traces["frobenius_error"].yaxis != sqnr_axis
    layout = figure.layout
    assert layout[error_axis.replace("y", "yaxis")].title.text == "Relative error"
    assert layout[sqnr_axis.replace("y", "yaxis")].title.text == "SQNR (dB)"
    assert layout[sqnr_axis.replace("y", "yaxis")].overlaying == error_axis


def test_view_preset_round_trips_and_stores_full_filters_as_all() -> None:
    run = _run()
    preset = view_preset(
        run,
        targets=["kv_cache.K"],
        view="spectra",
        metric="stable_rank",
        sequence_lengths=[8],
        layers=[1],
        units=[0],
        visible_series=["row"],
    )
    # Filters covering every available value stay portable to a larger model.
    assert preset["sequence_lengths"] is None
    assert preset["units"] is None
    assert preset["layers"] == [1]
    encoded = base64.b64encode(json.dumps(preset).encode()).decode()
    restored = read_view_preset(f"data:application/json;base64,{encoded}")
    assert restored == preset

    values, notes = apply_view_preset(restored, run)
    assert notes == []
    assert values == {
        "targets": ["kv_cache.K"],
        "view": "spectra",
        "metric": "stable_rank",
        "sequence_lengths": [8],
        "layers": [1],
        "units": [0],
        "visible_series": ["row"],
    }
    figure = build_figure(
        run,
        values["targets"],
        values["view"],
        metric=values["metric"],
        layers=values["layers"],
    )
    assert len(figure.data) == 2


def test_view_preset_drops_what_the_results_lack() -> None:
    preset = read_view_preset(
        {
            "tensor_spectra_view_preset": 1,
            "targets": ["queries.Q", "kv_cache.K"],
            "view": "spectra",
            "metric": "unknown_metric",
            "sequence_lengths": None,
            "layers": [1, 7],
            "units": [3],
            "visible_series": None,
        }
    )
    values, notes = apply_view_preset(preset, _run(spectra=False))
    assert values["targets"] == ["kv_cache.K"]
    assert values["view"] != "spectra"  # summary-only result: no spectra view
    assert values["metric"] == "effective_rank"
    assert values["layers"] == [1]
    assert values["units"] == [0]  # nothing kept: every unit
    assert len(values["visible_series"]) > 1
    assert notes == [
        "target queries.Q is not loaded",
        "view spectra is not available",
        "metric unknown_metric is not available",
        "layers 7 not available",
        "units 3 not available",
    ]
    with pytest.raises(PresetError, match="none of the preset"):
        apply_view_preset({**preset, "targets": ["queries.Q"]}, _run())


@pytest.mark.parametrize(
    "contents",
    [
        "not json",
        "data:application/json;base64,!!!",
        {"targets": ["kv_cache.K"]},
        {"tensor_spectra_view_preset": 1, "targets": []},
        {"tensor_spectra_view_preset": 1, "targets": ["kv_cache.K"], "layers": [1.5]},
        {"tensor_spectra_view_preset": 1, "targets": ["kv_cache.K"], "view": 3},
    ],
)
def test_malformed_view_presets_are_rejected(contents: Any) -> None:
    with pytest.raises(PresetError):
        read_view_preset(contents)


def test_pdf_export_reports_a_missing_kaleido(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def without_kaleido(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kaleido":
            raise ImportError("no kaleido")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_kaleido)
    with pytest.raises(ExportError, match=r"tensor-spectra\[pdf\]"):
        figure_to_pdf(build_figure(_run(), "kv_cache.K", "rank_depth"))


def _has_chrome() -> bool:
    names = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")
    return (
        any(shutil.which(name) for name in names)
        or Path("/Applications/Google Chrome.app").exists()
    )


@pytest.mark.skipif(
    importlib.util.find_spec("kaleido") is None or not _has_chrome(),
    reason="PDF export needs Kaleido and Chrome",
)
def test_overlay_figure_exports_to_pdf() -> None:
    figure = build_figure(_run(), ["kv_cache.K", "hidden_states"], "approximation")
    content = figure_to_pdf(figure.to_dict())
    assert content.startswith(b"%PDF-")
    assert len(content) > 1000
