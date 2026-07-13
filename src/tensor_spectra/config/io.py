"""YAML serialization and command-line-style override handling."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from tensor_spectra.config.schema import TensorSpectraConfig
from tensor_spectra.repro import config_hash as _stable_hash


class ConfigError(ValueError):
    """Raised when configuration input cannot be parsed or validated."""


def _parse_override_tokens(tokens: Sequence[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            raise ConfigError(f"override key must start with '--': {token!r}")
        token = token[2:]
        if "=" in token:
            key, raw_value = token.split("=", 1)
            index += 1
        else:
            if index + 1 >= len(tokens):
                raise ConfigError(f"missing value for override '--{token}'")
            key, raw_value = token, tokens[index + 1]
            index += 2
        if not key or any(not part for part in key.split(".")):
            raise ConfigError(f"invalid dotted override path: {key!r}")
        parsed.append((key, raw_value))
    return parsed


def apply_overrides(data: Mapping[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``--dotted.path YAML_VALUE`` overrides to raw config data."""
    result = copy.deepcopy(dict(data))
    for dotted_key, raw_value in _parse_override_tokens(overrides):
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML value for '--{dotted_key}': {exc}") from exc

        path = dotted_key.split(".")
        cursor: dict[str, Any] = result
        for part in path[:-1]:
            current = cursor.get(part)
            if current is None:
                current = {}
                cursor[part] = current
            if not isinstance(current, dict):
                raise ConfigError(f"cannot override '--{dotted_key}': '{part}' is not a mapping")
            cursor = current
        cursor[path[-1]] = value
    return result


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> TensorSpectraConfig:
    """Load, override, and validate a TensorSpectra YAML configuration."""
    config_path = Path(path)
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config '{config_path}': {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in config '{config_path}': {exc}") from exc

    if not isinstance(loaded, dict):
        raise ConfigError(f"config '{config_path}' must contain a YAML mapping at its root")
    if overrides:
        loaded = apply_overrides(loaded, overrides)
    try:
        return TensorSpectraConfig.model_validate(loaded)
    except ValidationError as exc:
        raise ConfigError(f"invalid TensorSpectra configuration:\n{exc}") from exc


def dump_config(config: TensorSpectraConfig, path: str | Path) -> None:
    """Serialize a validated configuration to YAML."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


def config_hash(config: TensorSpectraConfig) -> str:
    """Hash a fully materialized config, including schema defaults."""
    return _stable_hash(config.model_dump(mode="json"))
