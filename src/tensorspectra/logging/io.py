"""Schema-versioned result document construction, writing, and reading."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from tensorspectra.config import TensorSpectraConfig, config_hash
from tensorspectra.repro import collect_environment

from .serialization import SerializationError, serialize_value, write_json

SCHEMA_VERSION = "2.0.0"


class ResultValidationError(ValueError):
    """Raised when a result is missing, incompatible, or schema-invalid."""


def load_schema() -> dict[str, Any]:
    schema_path = files("tensorspectra.logging").joinpath("result.schema.json")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def validate_document(document: dict[str, Any]) -> None:
    version = document.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ResultValidationError(
            f"unsupported schema_version {version!r}; expected {SCHEMA_VERSION!r}"
        )
    try:
        jsonschema.Draft202012Validator(load_schema()).validate(document)
    except jsonschema.ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "<root>"
        raise ResultValidationError(f"result schema error at {location}: {exc.message}") from exc


def _sample_fields(config: TensorSpectraConfig, sample: Any | None) -> dict[str, Any]:
    if sample is None:
        target_length = config.data.sequence_lengths[0]
        return {
            "sample_id": 0,
            "task": config.data.task,
            "sequence_length": target_length,
            "token_length_actual": target_length,
            "source_index": None,
            "metadata": {},
        }
    if isinstance(sample, dict):
        getter = sample.get
    else:

        def getter(name: str, default: Any = None) -> Any:
            return getattr(sample, name, default)

    target_length = getter("target_length", config.data.sequence_lengths[0])
    return {
        "sample_id": getter("sample_id", 0),
        "task": getter("task", config.data.task),
        "sequence_length": target_length,
        "token_length_actual": getter("actual_length", target_length),
        "source_index": getter("source_index"),
        "metadata": getter("metadata", {}),
    }


def build_document(
    analysis_result: dict[str, Any],
    config: TensorSpectraConfig,
    *,
    sample: Any | None = None,
    model_metadata: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    written_at: str | None = None,
) -> dict[str, Any]:
    """Wrap a Step 6 analysis tree in the schema 2.0.0 reproducibility envelope."""
    targets = analysis_result.get("targets")
    if not isinstance(targets, dict):
        raise SerializationError("analysis_result must contain a targets mapping")
    static_targets = {
        name: target for name, target in targets.items() if target.get("static") is True
    }
    activation_targets = {
        name: target for name, target in targets.items() if target.get("static") is not True
    }
    samples = []
    if activation_targets:
        samples.append({**_sample_fields(config, sample), "targets": activation_targets})
    timestamp = written_at or datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": SCHEMA_VERSION,
        "run": {
            "run_name": config.run_name,
            "config_hash": config_hash(config),
            "config": config.model_dump(mode="json"),
            "targets_selected": list(config.targets.selected),
            "model_metadata": model_metadata or {},
            "environment": environment or collect_environment(),
            "timestamps": {"written_at": timestamp},
        },
        "model_level": {"targets": static_targets},
        "samples": samples,
        "aggregates": {"analysis_summary": analysis_result.get("summary", {})},
        "failures": list(analysis_result.get("failures", [])),
    }


def _default_output_path(config: TensorSpectraConfig) -> Path:
    return config.output.dir / config.run_name / "result.json"


def write(
    analysis_result: dict[str, Any],
    config: TensorSpectraConfig,
    *,
    output_path: str | Path | None = None,
    sample: Any | None = None,
    model_metadata: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    written_at: str | None = None,
) -> Path:
    """Write schema-valid JSON and an optional namespaced NPZ sidecar."""
    path = Path(output_path) if output_path is not None else _default_output_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = path.with_suffix(".npz")
    document = build_document(
        analysis_result,
        config,
        sample=sample,
        model_metadata=model_metadata,
        environment=environment,
        written_at=written_at,
    )
    arrays: dict[str, np.ndarray] = {}
    serialized, _ = serialize_value(
        document,
        precision=config.output.float_precision,
        sidecar_name=sidecar_path.name,
        save_sidecar=config.output.save_sidecar_npz,
        arrays=arrays,
    )
    validate_document(serialized)

    temporary_json = path.with_name(f".{path.name}.tmp")
    write_json(temporary_json, serialized)
    if arrays:
        temporary_sidecar = sidecar_path.with_name(f".{sidecar_path.name}.tmp.npz")
        np.savez_compressed(temporary_sidecar, **arrays)
        os.replace(temporary_sidecar, sidecar_path)
    elif sidecar_path.exists():
        sidecar_path.unlink()
    os.replace(temporary_json, path)
    return path


def read(path: str | Path) -> dict[str, Any]:
    """Read and validate a TensorSpectra result document."""
    result_path = Path(path)

    def reject_non_finite(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    try:
        document = json.loads(
            result_path.read_text(encoding="utf-8"),
            parse_constant=reject_non_finite,
        )
    except (OSError, ValueError) as exc:
        raise ResultValidationError(f"cannot read result '{result_path}': {exc}") from exc
    if not isinstance(document, dict):
        raise ResultValidationError("result root must be a JSON object")
    validate_document(document)
    return document


def resolve_array(reference: str, result_path: str | Path) -> np.ndarray:
    """Resolve one ``npz://filename#namespaced/key`` sidecar reference."""
    if not reference.startswith("npz://") or "#" not in reference:
        raise ResultValidationError(f"invalid NPZ reference: {reference!r}")
    location, key = reference.removeprefix("npz://").split("#", maxsplit=1)
    sidecar_path = Path(result_path).parent / location
    if not sidecar_path.is_file():
        raise ResultValidationError(f"missing NPZ sidecar: {sidecar_path}")
    with np.load(sidecar_path, allow_pickle=False) as sidecar:
        if key not in sidecar:
            raise ResultValidationError(f"missing NPZ sidecar key: {key}")
        return sidecar[key].copy()
