from pathlib import Path

import pytest
import yaml

from tensor_spectra.config import ConfigError, config_hash, dump_config, load_config

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


def _config_with_change(tmp_path: Path, dotted_path: str, value: object) -> Path:
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cursor = data
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        cursor = cursor[part]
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
        ("model.revision", "main", "model.revision"),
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


def test_config_hash_is_stable_and_changes_after_mutation() -> None:
    first = load_config(CONFIG_PATH)
    second = load_config(CONFIG_PATH)

    assert config_hash(first) == config_hash(second)
    second.seed += 1
    assert config_hash(first) != config_hash(second)


def test_pre_rope_requires_hook_capture() -> None:
    with pytest.raises(ConfigError, match="requires source='hooks'"):
        load_config(CONFIG_PATH, ["--targets.kv_cache.rope", "pre"])


def test_attention_aware_requires_queries() -> None:
    with pytest.raises(ConfigError, match=r"requires 'queries\.Q'"):
        load_config(CONFIG_PATH, ["--approximation.attention_aware.enabled", "true"])


@pytest.mark.parametrize("overrides", [["model.dtype", "float32"], ["--model.dtype"]])
def test_malformed_override_is_rejected(overrides: list[str]) -> None:
    with pytest.raises(ConfigError):
        load_config(CONFIG_PATH, overrides)
