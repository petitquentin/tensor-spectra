from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from tensor_spectra.config import ConfigError, config_hash, dump_config, load_config

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


@pytest.fixture(autouse=True)
def hub_info(monkeypatch) -> Mock:
    info = Mock(side_effect=AssertionError("unexpected Hub lookup"))
    monkeypatch.setattr("tensor_spectra.config.io.HfApi.model_info", info)
    return info


def _config_with_change(tmp_path: Path, dotted_path: str, value: object) -> Path:
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cursor = data
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_yaml_round_trip_is_semantically_equal(tmp_path: Path) -> None:
    loaded = load_config(CONFIG_PATH)
    dumped_path = tmp_path / "round-trip.yaml"

    dump_config(loaded, dumped_path)

    assert load_config(dumped_path) == loaded


def test_dotted_overrides_parse_values_as_yaml() -> None:
    loaded = load_config(
        CONFIG_PATH,
        ["--model.dtype", "float32", "--targets.selected", "[kv_cache.K]"],
    )

    assert loaded.model.dtype == "float32"
    assert loaded.targets.selected == ["kv_cache.K"]


def test_equals_style_override_is_supported() -> None:
    loaded = load_config(CONFIG_PATH, ["--data.n_samples=3"])

    assert loaded.data.n_samples == 3


@pytest.mark.parametrize(
    ("dotted_path", "value", "expected_message"),
    [
        ("model.dtype", "float7", "model.dtype"),
        ("model.revision", "", "model.revision"),
        ("model.revision", 123, "model.revision"),
        ("data.n_samples", -1, "data.n_samples"),
        ("data.sequence_lengths", [], "data.sequence_lengths"),
        ("targets.selected", ["not_a_target"], "targets.selected"),
    ],
)
def test_invalid_config_has_a_clear_error(
    tmp_path: Path, dotted_path: str, value: object, expected_message: str
) -> None:
    path = _config_with_change(tmp_path, dotted_path, value)

    with pytest.raises(ConfigError) as error:
        load_config(path)

    message = str(error.value)
    assert "invalid TensorSpectra configuration" in message
    assert expected_message in message


def test_unknown_field_is_rejected(tmp_path: Path) -> None:
    path = _config_with_change(tmp_path, "model.typo", True)

    with pytest.raises(ConfigError, match="Extra inputs are not permitted"):
        load_config(path)


def test_removed_weights_matrices_points_to_targets_selected(tmp_path: Path) -> None:
    path = _config_with_change(tmp_path, "targets.weights.matrices", ["q_proj"])

    with pytest.raises(ConfigError, match=r"matrices was removed.*targets\.selected"):
        load_config(path)


@pytest.mark.parametrize(
    ("dotted", "value", "message"),
    [
        ("figures.dpi", 300, r"figures section was removed.*tensor_spectra figures"),
        ("extraction.analysis_dtype", "float32", r"extraction section was removed"),
    ],
)
def test_removed_sections_point_to_their_replacement(
    tmp_path: Path, dotted: str, value: object, message: str
) -> None:
    path = _config_with_change(tmp_path, dotted, value)

    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_config_hash_is_stable_and_changes_after_mutation() -> None:
    first = load_config(CONFIG_PATH)
    second = load_config(CONFIG_PATH)

    assert config_hash(first) == config_hash(second)
    second.seed += 1
    assert config_hash(first) != config_hash(second)


def test_pre_rope_requires_hook_capture() -> None:
    with pytest.raises(ConfigError, match="requires source='hooks'"):
        load_config(CONFIG_PATH, ["--targets.kv_cache.rope", "pre"])


def test_skipping_the_qk_norm_requires_hooks_and_excludes_attention_aware() -> None:
    with pytest.raises(ConfigError, match=r"qk_norm='skip' requires source='hooks'"):
        load_config(CONFIG_PATH, ["--targets.kv_cache.qk_norm", "skip"])
    with pytest.raises(ConfigError, match="attention_aware needs the queries and keys"):
        load_config(
            CONFIG_PATH,
            [
                "--targets.selected",
                "[queries.Q, kv_cache.K]",
                "--targets.queries.qk_norm",
                "skip",
                "--approximation.attention_aware.enabled",
                "true",
            ],
        )


def test_composition_excludes_expanded_gqa_and_kv_whitening() -> None:
    assert load_config(CONFIG_PATH, ["--analysis.compose", "layer"]).analysis.compose == "layer"
    with pytest.raises(ConfigError, match="expand_gqa would repeat"):
        load_config(
            CONFIG_PATH,
            ["--analysis.compose", "layer", "--targets.kv_cache.expand_gqa", "true"],
        )
    with pytest.raises(ConfigError, match=r"cannot be combined with analysis\.compose"):
        load_config(
            CONFIG_PATH,
            [
                "--analysis.compose",
                "layer_group",
                "--targets.selected",
                "[queries.Q, kv_cache.K]",
                "--approximation.low_rank.whiten",
                "true",
            ],
        )
    with pytest.raises(ConfigError):
        load_config(CONFIG_PATH, ["--analysis.layer_group_size", "1"])


def test_attention_aware_requires_queries() -> None:
    with pytest.raises(ConfigError, match=r"requires 'queries\.Q'"):
        load_config(CONFIG_PATH, ["--approximation.attention_aware.enabled", "true"])


@pytest.mark.parametrize("overrides", [["model.dtype", "float32"], ["--model.dtype"]])
def test_malformed_override_is_rejected(overrides: list[str]) -> None:
    with pytest.raises(ConfigError):
        load_config(CONFIG_PATH, overrides)


@pytest.mark.parametrize("revision", [None, "main", "release-v1"])
def test_symbolic_or_null_yaml_revision_is_pinned(tmp_path, hub_info, revision) -> None:
    hub_info.side_effect = None
    hub_info.return_value = SimpleNamespace(sha="b" * 40)
    path = _config_with_change(tmp_path, "model.revision", revision)

    config = load_config(path)

    assert config.model.revision == "b" * 40
    hub_info.assert_called_once_with(config.model.hf_id, revision=revision or "main")


def test_missing_yaml_revision_is_pinned_before_dumping_and_hashing(tmp_path, hub_info) -> None:
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    del data["model"]["revision"]
    path = tmp_path / "latest.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    hub_info.side_effect = None
    hub_info.return_value = SimpleNamespace(sha="b" * 40)

    config = load_config(path)
    resolved_path = tmp_path / "resolved.yaml"
    dump_config(config, resolved_path)
    reloaded = load_config(resolved_path)

    assert reloaded.model.revision == "b" * 40
    assert config_hash(config) == config_hash(reloaded)
    hub_info.assert_called_once_with(config.model.hf_id, revision="main")


@pytest.mark.parametrize(
    "model_id", ["other/model", "hf-internal-testing/tiny-random-LlamaForCausalLM"]
)
def test_explicit_model_selection_discards_yaml_revision(hub_info, model_id) -> None:
    hub_info.side_effect = None
    hub_info.return_value = SimpleNamespace(sha="c" * 40)

    config = load_config(CONFIG_PATH, model_id=model_id)

    assert config.model.hf_id == model_id
    assert config.model.revision == "c" * 40
    assert config.model.dtype == "float32"
    hub_info.assert_called_once_with(model_id, revision="main")


@pytest.mark.parametrize("with_revision", [False, True])
def test_dotted_model_selection_uses_new_models_revision(hub_info, with_revision) -> None:
    hub_info.side_effect = None
    hub_info.return_value = SimpleNamespace(sha="d" * 40)
    overrides = ["--model.hf_id=other/model"]
    if with_revision:
        overrides.extend(["--model.revision", "release-v1"])

    config = load_config(CONFIG_PATH, overrides)

    assert config.model.hf_id == "other/model"
    assert config.model.revision == "d" * 40
    hub_info.assert_called_once_with(
        "other/model", revision="release-v1" if with_revision else "main"
    )


def test_model_only_uses_defaults_and_pinned_sha_needs_no_hub(hub_info) -> None:
    config = load_config(model_id="other/model", revision="b" * 40)

    assert config.model.hf_id == "other/model"
    assert config.model.revision == "b" * 40
    assert config.targets.selected == ["kv_cache.K", "kv_cache.V"]
    assert config.data.sequence_lengths == [1024]
    hub_info.assert_not_called()


def test_pinned_revision_override_preserves_yaml_model(hub_info) -> None:
    config = load_config(CONFIG_PATH, revision="b" * 40)

    assert config.model.hf_id == "hf-internal-testing/tiny-random-LlamaForCausalLM"
    assert config.model.revision == "b" * 40
    hub_info.assert_not_called()


def test_explicit_model_selection_honors_dotted_revision(hub_info) -> None:
    config = load_config(CONFIG_PATH, ["--model.revision", "b" * 40], model_id="other/model")

    assert config.model.hf_id == "other/model"
    assert config.model.revision == "b" * 40
    hub_info.assert_not_called()


def test_resolution_failure_explains_model_revision_and_offline_alternative(hub_info) -> None:
    hub_info.side_effect = RuntimeError("Hub is unavailable")

    with pytest.raises(ConfigError) as error:
        load_config(model_id="other/model")

    assert "other/model" in str(error.value)
    assert "main" in str(error.value)
    assert "Hub is unavailable" in str(error.value)
    assert "40-character commit SHA" in str(error.value)


@pytest.mark.parametrize("sha", [None, "not-a-commit"])
def test_invalid_resolved_commit_is_rejected(hub_info, sha) -> None:
    hub_info.side_effect = None
    hub_info.return_value = SimpleNamespace(sha=sha)

    with pytest.raises(ConfigError, match="did not return a valid commit SHA"):
        load_config(model_id="other/model")
