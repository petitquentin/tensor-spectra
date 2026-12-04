"""YAML serialization and command-line-style override handling."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi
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


def _pin_model_revision(data: dict[str, Any]) -> None:
    """Resolve a missing revision, branch, or tag before validation and hashing."""
    model = data.get("model")
    if not isinstance(model, dict):
        return
    hf_id = model.get("hf_id")
    revision = model.get("revision")
    # Leave malformed fields to the schema's normal validation errors.
    if not isinstance(hf_id, str) or not hf_id.strip():
        return
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        return
    requested = revision.strip() if revision is not None else "main"
    if re.fullmatch(r"[0-9a-fA-F]{40}", requested):
        model["revision"] = requested
        return

    try:
        info = HfApi().model_info(hf_id.strip(), revision=requested)
    except Exception as exc:
        raise ConfigError(
            f"cannot resolve Hugging Face model '{hf_id}' at revision '{requested}': {exc}. "
            "Supply an exact 40-character commit SHA to skip Hub resolution."
        ) from exc
    if not isinstance(info.sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", info.sha):
        raise ConfigError(
            f"Hugging Face did not return a valid commit SHA for '{hf_id}' at '{requested}'"
        )
    model["revision"] = info.sha


def load_config(
    path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
    *,
    model_id: str | None = None,
    revision: str | None = None,
) -> TensorSpectraConfig:
    """Load settings and pin the selected model to an immutable Hub revision.

    Without a YAML path, schema defaults supply the run settings. Explicit model
    selection replaces the YAML model ID and clears its revision unless a new
    revision is also supplied. Missing revisions resolve the current ``main``;
    branches and tags resolve once, while exact commit SHAs need no Hub lookup.
    """
    loaded: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path)
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ConfigError(f"cannot read config '{config_path}': {exc}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in config '{config_path}': {exc}") from exc

        if not isinstance(loaded, dict):
            raise ConfigError(f"config '{config_path}' must contain a YAML mapping at its root")

    keys: set[str] = set()
    if overrides:
        loaded = apply_overrides(loaded, overrides)
        keys = {key for key, _ in _parse_override_tokens(overrides)}
        if (
            "model.hf_id" in keys
            and "model.revision" not in keys
            and isinstance(loaded.get("model"), dict)
        ):
            loaded["model"].pop("revision", None)
    if model_id is not None or revision is not None:
        model = loaded.setdefault("model", {})
        if not isinstance(model, dict):
            raise ConfigError("model must be a mapping")
        if model_id is not None:
            model["hf_id"] = model_id
            if "model.revision" not in keys:
                model.pop("revision", None)
        if revision is not None:
            model["revision"] = revision
    _pin_model_revision(loaded)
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
