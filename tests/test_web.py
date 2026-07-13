from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from tensor_spectra.cli import runner
from tensor_spectra.logging import ResultValidationError, validate_document
from tensor_spectra.viz.data import ResultRun
from tensor_spectra.web import (
    VIEW_NAMES,
    build_figure,
    control_options,
    create_app,
    decode_uploaded_result,
    run_from_store,
    run_to_store,
)
from tensor_spectra.web.data import target_selector_style


def _unit(layer: int, *, spectra: bool) -> dict[str, Any]:
    unit = {
        "unit": 0,
        "axes": {"rows": "tokens", "cols": "channels"},
        "flags": {"rope_applied": True, "hook_point": None},
        "rank": {"effective_entropy": 1.5 + layer, "stable": 1.2 + layer},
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
                    "combined": {
                        "pareto": [
                            {"bits_per_value": 1.0, "frobenius_error": 0.4},
                            {"bits_per_value": 2.0, "frobenius_error": 0.2},
                        ]
                    }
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
        "path": "result.json",
        "host": "0.0.0.0",
        "port": 9000,
        "debug": True,
    }
