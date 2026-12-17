import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
import torch

from tensor_spectra.analysis import run
from tensor_spectra.config import TensorSpectraConfig, config_hash, load_config
from tensor_spectra.extraction import MatrixRecord, TargetBundle
from tensor_spectra.logging import (
    SCHEMA_VERSION,
    ResultValidationError,
    load_schema,
    read,
    resolve_array,
    upgrade_document,
    write,
)

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"
STABLE_ENVIRONMENT = {
    "python": "3.13.9",
    "torch": "test",
    "transformers": "test",
    "numpy": "test",
    "cuda": None,
    "cuda_available": False,
    "gpu": None,
    "os": "test-os",
    "git_sha": "0" * 40,
}


def matrix_record(
    target: str,
    layer: int,
    unit: int | None,
    matrix: torch.Tensor,
    axes: dict[str, str],
) -> MatrixRecord:
    return MatrixRecord(
        target=target,
        layer=layer,
        unit=unit,
        matrix=matrix.to(dtype=torch.float32),
        axes=axes,  # type: ignore[arg-type]
        flags={"rope_applied": target == "kv_cache.K", "hook_point": None},
    )


def mixed_analysis() -> tuple[dict[str, Any], Any]:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K", "weights.q_proj"]
    config.output.verbosity = "full"
    config.output.save_sidecar_npz = True
    config.analysis.compute_singular_vectors = True
    activation = TargetBundle(
        target="kv_cache.K",
        static=False,
        records=[
            matrix_record(
                "kv_cache.K",
                0,
                0,
                torch.tensor([[3.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
                {"rows": "tokens", "cols": "channels"},
            )
        ],
        meta={
            "n_layers": 1,
            "n_units": 1,
            "R": 3,
            "C": 2,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )
    static = TargetBundle(
        target="weights.q_proj",
        static=True,
        records=[
            matrix_record(
                "weights.q_proj",
                0,
                None,
                torch.tensor([[2.0, 0.0], [0.0, 1.0]]),
                {"rows": "out_dim", "cols": "in_dim"},
            )
        ],
        meta={
            "n_layers": 1,
            "n_units": 1,
            "R": 2,
            "C": 2,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )
    return run([activation, static], config), config


def unit(document: dict[str, Any], *, static: bool) -> dict[str, Any]:
    if static:
        target = document["model_level"]["targets"]["weights.q_proj"]
    else:
        target = document["samples"][0]["targets"]["kv_cache.K"]
    return target["layers"][0]["units"][0]


def references(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith("_ref"):
                found.append(item)
            found.extend(references(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(references(item))
    return found


def test_write_validates_mixed_activation_and_static_document(tmp_path: Path) -> None:
    analysis, config = mixed_analysis()
    output_path = tmp_path / "result.json"

    write(
        analysis,
        config,
        output_path=output_path,
        sample={
            "sample_id": 4,
            "task": "synthetic-test",
            "target_length": 3,
            "actual_length": 3,
            "source_index": 17,
            "metadata": {"mode": "fixture"},
        },
        model_metadata={"n_layers": 1, "n_heads": 1},
        environment=STABLE_ENVIRONMENT,
        written_at="2026-01-01T00:00:00+00:00",
    )
    document = read(output_path)

    jsonschema.validate(document, load_schema())
    assert document["schema_version"] == SCHEMA_VERSION == "3.0.0"
    assert set(document["model_level"]["targets"]) == {"weights.q_proj"}
    assert set(document["samples"][0]["targets"]) == {"kv_cache.K"}
    assert document["samples"][0]["sample_id"] == 4
    assert document["run"]["model_metadata"] == {"n_heads": 1, "n_layers": 1}
    assert isinstance(unit(document, static=False)["norms"]["frobenius"], float)


def test_json_contains_no_non_finite_numbers_and_records_flags(tmp_path: Path) -> None:
    analysis, config = mixed_analysis()
    analysis["summary"]["unstable_metric"] = float("inf")
    output_path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    raw_json = output_path.read_text(encoding="utf-8")
    document = read(output_path)

    assert "Infinity" not in raw_json
    assert "NaN" not in raw_json
    summary = document["aggregates"]["analysis_summary"]
    assert summary["unstable_metric"] is None
    assert summary["unstable_metric_non_finite"] is True


def test_infinite_sigma_ratio_is_flagged_and_validates(tmp_path: Path) -> None:
    # sigma_1 / sigma_k is infinite when sigma_k is exactly zero (rank-deficient layer).
    analysis, config = mixed_analysis()
    record = analysis["targets"]["kv_cache.K"]["layers"][0]["units"][0]
    record["sigma_ratios"] = {"2": 3.0, "128": float("inf")}
    output_path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    document = read(output_path)

    jsonschema.validate(document, load_schema())
    assert unit(document, static=False)["sigma_ratios"] == {
        "2": 3.0,
        "128": None,
        "128_non_finite": True,
    }


def test_sidecar_references_resolve_to_original_arrays(tmp_path: Path) -> None:
    analysis, config = mixed_analysis()
    output_path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    document = read(output_path)
    activation_unit = unit(document, static=False)
    in_memory_unit = analysis["targets"]["kv_cache.K"]["layers"][0]["units"][0]

    reloaded_spectrum = resolve_array(activation_unit["singular_values_ref"], output_path)
    assert reloaded_spectrum.dtype == np.float32
    np.testing.assert_allclose(
        reloaded_spectrum,
        in_memory_unit["singular_values"],
    )
    np.testing.assert_allclose(
        resolve_array(activation_unit["matrix_ref"], output_path),
        in_memory_unit["matrix"].numpy(),
    )
    np.testing.assert_allclose(
        resolve_array(activation_unit["singular_vectors"]["left_ref"], output_path),
        in_memory_unit["singular_vectors"]["left"].numpy(),
    )
    all_references = references(document)
    assert all_references
    assert all(
        "targets/kv_cache.K" in ref or "targets/weights.q_proj" in ref for ref in all_references
    )
    assert all(resolve_array(ref, output_path).size > 0 for ref in all_references)


def test_sidecar_is_opened_once_and_reopened_when_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = tmp_path / "result.npz"
    np.savez_compressed(sidecar, **{f"targets/a/{index}": np.full(3, index) for index in range(5)})
    opened = []
    original_load = np.load

    def counting_load(*args: Any, **kwargs: Any) -> Any:
        opened.append(args[0])
        return original_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", counting_load)
    result_path = tmp_path / "result.json"
    for index in range(5):
        value = resolve_array(f"npz://result.npz#targets/a/{index}", result_path)
        np.testing.assert_array_equal(value, np.full(3, index))
    assert len(opened) == 1

    np.savez_compressed(sidecar, **{"targets/a/0": np.arange(7)})
    np.testing.assert_array_equal(
        resolve_array("npz://result.npz#targets/a/0", result_path), np.arange(7)
    )
    assert len(opened) == 2
    with pytest.raises(ResultValidationError, match="missing NPZ sidecar key"):
        resolve_array("npz://result.npz#targets/a/1", result_path)


def test_repeated_writes_are_equal_after_masking_timestamp(tmp_path: Path) -> None:
    analysis, config = mixed_analysis()
    first_path = write(
        analysis,
        config,
        output_path=tmp_path / "first" / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="first-time",
    )
    second_path = write(
        analysis,
        config,
        output_path=tmp_path / "second" / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="second-time",
    )
    first = read(first_path)
    second = read(second_path)
    first["run"]["timestamps"] = {}
    second["run"]["timestamps"] = {}

    assert first == second


def test_embedded_config_remains_consistent_with_its_hash_at_low_precision(
    tmp_path: Path,
) -> None:
    analysis, config = mixed_analysis()
    config.output.float_precision = 1
    output_path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    document = read(output_path)
    reloaded_config = TensorSpectraConfig.model_validate(document["run"]["config"])

    assert config_hash(reloaded_config) == document["run"]["config_hash"]


@pytest.mark.parametrize("version", [None, "1.0.0", "4.0.0", 3])
def test_read_rejects_missing_or_wrong_schema_version(tmp_path: Path, version: str | None) -> None:
    analysis, config = mixed_analysis()
    valid_path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    document = deepcopy(json.loads(valid_path.read_text(encoding="utf-8")))
    if version is None:
        document.pop("schema_version")
    else:
        document["schema_version"] = version
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ResultValidationError, match="schema_version"):
        read(invalid_path)


def test_read_accepts_later_minor_versions_of_the_current_major(tmp_path: Path) -> None:
    analysis, config = mixed_analysis()
    path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_version"] = "3.4.1"
    path.write_text(json.dumps(document), encoding="utf-8")

    assert read(path)["schema_version"] == "3.4.1"


def test_schema_2_documents_are_upgraded_on_read(tmp_path: Path) -> None:
    analysis, config = mixed_analysis()
    path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_version"] = "2.0.0"
    document["run"]["config"]["figures"] = {"dpi": 200}
    document["run"]["config"]["extraction"] = {"analysis_dtype": "float32"}
    document["run"]["config"]["analysis"]["compose"] = "head"
    path.write_text(json.dumps(document), encoding="utf-8")

    upgraded = read(path)
    assert upgraded["schema_version"] == SCHEMA_VERSION
    assert {"figures", "extraction"}.isdisjoint(upgraded["run"]["config"])
    assert upgraded["run"]["config"]["analysis"]["compose"] == "unit"
    assert TensorSpectraConfig.model_validate(upgraded["run"]["config"])


def test_upgrade_document_applies_the_3_0_0_renames() -> None:
    old = {
        "schema_version": "2.0.0",
        "unit": {
            "flags": {"rope_applied": False, "hook_point": "self_attn.pre_rope_without_qk_norm"},
            "centered": {"rank": {"stable": 2.0}},
            "summary": {"centered.rank.stable": {"mean": 2.0}, "rank.stable": {"mean": 3.0}},
        },
        "other_flags": {"flags": {"rope_applied": None, "hook_point": None}},
        "target": {
            "composition": {"mode": "head", "requested": "layer", "reason": "static"},
            "inter_layer_similarity": {"granularity": "layer"},
            "rope_comparison": {
                "enabled": True,
                "records": [
                    {
                        "pre": {"spectral_norm": 1.0, "frobenius_norm": 2.0, "stable_rank": 3.0},
                        "post": {"effective_rank": 4.0, "energy_rank": {"0.9": 1}},
                    }
                ],
                "summary": {
                    "pre": {"stable_rank": 3.0, "energy_rank.0.9": 1.0},
                    "post": {"effective_rank": 4.0},
                },
            },
            "approximation": {
                "low_rank": {
                    "centered": True,
                    "whitening": {"applied": True, "source": "o_proj inputs"},
                },
                "attention_aware": {"key_space": "pre_rope", "centered": True},
            },
        },
        "aggregate": {
            "rope_comparison": {"pre": {"spectral_norm": {"mean": 1.0}}, "post": {}},
            "whitening": {"applied": False, "reason": "none"},
            "values": {"whitening": {"applied": True, "source": "attention probabilities"}},
        },
    }
    new = upgrade_document(old)

    assert old["unit"]["centered"] == {"rank": {"stable": 2.0}}  # the input is not modified
    assert new["schema_version"] == SCHEMA_VERSION
    assert new["unit"]["flags"] == {
        "rope_applied": False,
        "hook_point": "self_attn.pre_rope",
        "qk_norm_applied": False,
    }
    assert new["other_flags"]["flags"]["qk_norm_applied"] is None
    assert new["unit"]["centered_spectrum"] == {"rank": {"stable": 2.0}}
    assert set(new["unit"]["summary"]) == {"centered_spectrum.rank.stable", "rank.stable"}
    target = new["target"]
    assert target["composition"]["mode"] == "unit"
    assert target["inter_layer_similarity"]["granularity"] == "per_layer"
    record = target["rope_comparison"]["records"][0]
    assert record["pre"] == {"norms": {"spectral": 1.0, "frobenius": 2.0}, "rank": {"stable": 3.0}}
    assert record["post"] == {"rank": {"effective_entropy": 4.0}, "energy_rank": {"0.9": 1}}
    assert target["rope_comparison"]["summary"] == {
        "pre": {"rank.stable": 3.0, "energy_rank.0.9": 1.0},
        "post": {"rank.effective_entropy": 4.0},
    }
    low_rank = target["approximation"]["low_rank"]
    assert low_rank["centered"] is True
    assert low_rank["whitening"] == {"enabled": True, "source": "inputs"}
    assert target["approximation"]["attention_aware"]["key_space"] == "pre"
    aggregate = new["aggregate"]
    assert aggregate["rope_comparison"]["pre"] == {"norms.spectral": {"mean": 1.0}}
    assert aggregate["whitening"] == {"enabled": False, "reason": "none"}
    assert aggregate["values"]["whitening"]["source"] == "attention_probabilities"
    current = {"schema_version": SCHEMA_VERSION, "unit": {"centered": {"x": 1}}}
    assert upgrade_document(current) is current


def test_sidecar_can_be_disabled_and_arrays_become_lists(tmp_path: Path) -> None:
    analysis, config = mixed_analysis()
    config.output.save_sidecar_npz = False
    output_path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    document = read(output_path)
    activation_unit = unit(document, static=False)

    assert isinstance(activation_unit["singular_values"], list)
    assert isinstance(activation_unit["matrix"], list)
    assert not output_path.with_suffix(".npz").exists()


def test_read_rejects_non_standard_nan_constant(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"schema_version": "3.0.0", "value": NaN}', encoding="utf-8")

    with pytest.raises(ResultValidationError, match="non-finite JSON constant"):
        read(path)


@pytest.mark.parametrize("sidecar", [True, False])
def test_results_are_compact_and_column_vectors_follow_the_sidecar(
    tmp_path: Path, sidecar: bool
) -> None:
    config = load_config(
        CONFIG_PATH,
        ["--output.save_sidecar_npz", str(sidecar).lower(), "--analysis.per_col_norms", "true"],
    )
    config.cross_layer.enabled = False
    config.approximation.enabled = False
    bundle = TargetBundle(
        target="kv_cache.K",
        static=False,
        records=[
            MatrixRecord(
                target="kv_cache.K",
                layer=0,
                unit=0,
                matrix=torch.arange(24, dtype=torch.float32).reshape(6, 4) ** 1.5,
                axes={"rows": "tokens", "cols": "channels"},
                flags={"rope_applied": True, "hook_point": None},
            )
        ],
        meta={
            "n_layers": 1,
            "n_units": 1,
            "R": 6,
            "C": 4,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )
    path = write(
        run([bundle], config),
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="fixed",
    )
    text = path.read_text(encoding="utf-8")
    # Indentation made real results ~2.7x larger: the JSON is written compact.
    assert text.count("\n") == 1
    unit = read(path)["samples"][0]["targets"]["kv_cache.K"]["layers"][0]["units"][0]
    stats = unit["column_stats"]
    if sidecar:
        # Per-column vectors go to the NPZ, like singular values and per-axis value stats.
        assert set(stats) == {"dynamic_range_ref", "excess_kurtosis_ref"}
        assert resolve_array(stats["dynamic_range_ref"], path).shape == (4,)
    else:
        assert len(stats["dynamic_range"]) == 4
        assert len(stats["excess_kurtosis"]) == 4


def _written(tmp_path: Path, config: TensorSpectraConfig, bundles: Any) -> dict[str, Any]:
    analysis = run(bundles, config)
    path = write(
        analysis,
        config,
        output_path=tmp_path / f"{len(list(tmp_path.iterdir()))}" / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="2026-01-01T00:00:00+00:00",
    )
    return read(path)


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["--output.verbosity", "full", "--analysis.compute_singular_vectors", "true"],
        ["--output.verbosity", "summary", "--output.save_sidecar_npz", "false"],
        ["--analysis.granularity", "per_layer", "--analysis.compose", "layer"],
        ["--analysis.granularity", "per_model", "--analysis.sigma_ratios", "[2]"],
    ],
)
def test_real_documents_match_the_detailed_target_schema(
    tmp_path: Path, overrides: list[str]
) -> None:
    from tensor_spectra.testing import synthetic_bundles

    config = load_config(CONFIG_PATH, overrides=overrides)
    config.targets.selected = [
        "kv_cache.K",
        "kv_cache.V",
        "queries.Q",
        "attention_probs",
        "weights.up_proj",
    ]
    bundles = synthetic_bundles("golden", targets=tuple(config.targets.selected))
    # write() validates before writing and read() validates again.
    document = _written(tmp_path, config, bundles)
    jsonschema.validate(document, load_schema())


def _target(document: dict[str, Any]) -> dict[str, Any]:
    return document["samples"][0]["targets"]["kv_cache.K"]


@pytest.mark.parametrize(
    ("corrupt", "location"),
    [
        (lambda doc: _target(doc).update(granularity="per_head"), "granularity"),
        (
            lambda doc: _target(doc)["model_summary"]["rank.stable"].update(count=-1),
            "rank.stable",
        ),
        (lambda doc: _target(doc)["layers"][0].pop("layer_summary"), "layers.0"),
        (
            lambda doc: _target(doc)["layers"][0]["units"][0].update(spectrum="partial"),
            "units.0.spectrum",
        ),
        (
            lambda doc: _target(doc)["layers"][0]["units"][0]["rank"].update(algebraic=1.5),
            "rank.algebraic",
        ),
        (
            lambda doc: _target(doc)["layers"][0]["units"][0].update(singular_values_ref="x.npz"),
            "singular_values_ref",
        ),
        (lambda doc: _target(doc)["inter_layer_similarity"].pop("enabled"), "inter_layer"),
        (lambda doc: _target(doc)["approximation"]["records"][0].pop("layer"), "records.0"),
    ],
)
def test_schema_rejects_malformed_target_internals(
    tmp_path: Path, corrupt: Any, location: str
) -> None:
    analysis, config = mixed_analysis()
    path = write(
        analysis,
        config,
        output_path=tmp_path / "result.json",
        environment=STABLE_ENVIRONMENT,
        written_at="2026-01-01T00:00:00+00:00",
    )
    document = read(path)
    corrupt(document)
    with pytest.raises(jsonschema.ValidationError) as error:
        jsonschema.validate(document, load_schema())
    assert location in ".".join(str(part) for part in error.value.absolute_path) + str(
        error.value.message
    )
