"""Schema-versioned result document construction, writing, and reading."""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from tensor_spectra.analysis.aggregate import aggregate_samples
from tensor_spectra.config import TensorSpectraConfig, config_hash
from tensor_spectra.repro import collect_environment

from .migrate import upgrade_document
from .serialization import SerializationError, serialize_value, write_json

# Major: renamed or removed fields (older majors are upgraded on read, see migrate.py).
# Minor: new optional fields; readers accept every minor of their major version.
SCHEMA_VERSION = "3.0.0"


class ResultValidationError(ValueError):
    """Raised when a result is missing, incompatible, or schema-invalid."""


@dataclass(frozen=True, slots=True)
class LoggedSample:
    """One successfully analyzed sample and its stable run-local identifier."""

    sample_id: int
    analysis_result: dict[str, Any]
    sample: Any


def load_schema() -> dict[str, Any]:
    schema_path = files("tensor_spectra.logging").joinpath("result.schema.json")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def validate_document(document: dict[str, Any]) -> None:
    version = document.get("schema_version")
    major = SCHEMA_VERSION.split(".")[0]
    if not isinstance(version, str) or version.split(".")[0] != major:
        raise ResultValidationError(
            f"unsupported schema_version {version!r}; expected {major}.x (current "
            f"{SCHEMA_VERSION}; read() upgrades 2.x documents)"
        )
    try:
        jsonschema.Draft202012Validator(load_schema()).validate(document)
    except jsonschema.ValidationError as exc:
        location = ".".join(str(part) for part in exc.absolute_path) or "<root>"
        raise ResultValidationError(f"result schema error at {location}: {exc.message}") from exc


def _sample_fields(
    config: TensorSpectraConfig,
    sample: Any | None,
    *,
    sample_id: int | None = None,
) -> dict[str, Any]:
    if sample is None:
        target_length = config.data.sequence_lengths[0]
        return {
            "sample_id": 0 if sample_id is None else sample_id,
            "task": ",".join(config.data.tasks),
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
        "sample_id": getter("sample_id", 0) if sample_id is None else sample_id,
        "task": getter("task", ",".join(config.data.tasks)),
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
    """Wrap an analysis tree in the schema-versioned reproducibility envelope."""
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
        "aggregates": {
            **aggregate_samples(samples, config),
            "analysis_summary": analysis_result.get("summary", {}),
            "cross_target": analysis_result.get("cross_target", {}),
        },
        "failures": list(analysis_result.get("failures", [])),
    }


def _default_output_path(config: TensorSpectraConfig) -> Path:
    return config.output.dir / config.run_name / "result.json"


def result_path(config: TensorSpectraConfig) -> Path:
    """Return the canonical output path for a validated configuration."""
    return _default_output_path(config)


def build_run_document(
    results: list[LoggedSample],
    config: TensorSpectraConfig,
    *,
    failures: list[dict[str, Any]] | None = None,
    model_metadata: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    written_at: str | None = None,
) -> dict[str, Any]:
    """Build one result envelope from all successful samples in a CLI run."""
    model_targets: dict[str, Any] = {}
    samples: list[dict[str, Any]] = []
    analysis_summaries: list[dict[str, Any]] = []
    matrix_count = 0

    for result in results:
        targets = result.analysis_result.get("targets")
        if not isinstance(targets, dict):
            raise SerializationError("analysis_result must contain a targets mapping")
        static_targets = {
            name: target for name, target in targets.items() if target.get("static") is True
        }
        activation_targets = {
            name: target for name, target in targets.items() if target.get("static") is not True
        }
        for name, target in static_targets.items():
            existing = model_targets.get(name)
            if existing is not None and existing != target:
                raise SerializationError(f"static target '{name}' changed between samples")
            model_targets[name] = target
        if activation_targets:
            samples.append(
                {
                    **_sample_fields(config, result.sample, sample_id=result.sample_id),
                    "targets": activation_targets,
                }
            )
        summary = result.analysis_result.get("summary", {})
        analysis_summaries.append(
            {
                "sample_id": result.sample_id,
                **summary,
                "cross_target": result.analysis_result.get(
                    "cross_target", summary.get("cross_target", {})
                ),
            }
        )
        matrix_count += int(summary.get("matrix_count", 0))

    recorded_failures = list(failures or [])
    failed_sample_ids = {
        item.get("sample_id")
        for item in recorded_failures
        if isinstance(item.get("sample_id"), int)
    }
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
        "model_level": {"targets": model_targets},
        "samples": samples,
        "aggregates": {
            **aggregate_samples(samples, config),
            "analysis_summaries": analysis_summaries,
            "run_summary": {
                "successful_sample_count": len(samples),
                "failed_sample_count": len(failed_sample_ids),
                "failure_count": len(recorded_failures),
                "matrix_count": matrix_count,
            },
        },
        "failures": recorded_failures,
    }


def _write_document(document: dict[str, Any], config: TensorSpectraConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = path.with_suffix(".npz")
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
    document = build_document(
        analysis_result,
        config,
        sample=sample,
        model_metadata=model_metadata,
        environment=environment,
        written_at=written_at,
    )
    return _write_document(document, config, path)


def write_many(
    results: list[LoggedSample],
    config: TensorSpectraConfig,
    *,
    output_path: str | Path | None = None,
    failures: list[dict[str, Any]] | None = None,
    model_metadata: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    written_at: str | None = None,
) -> Path:
    """Write all successful samples and failures from an end-to-end run."""
    path = Path(output_path) if output_path is not None else _default_output_path(config)
    document = build_run_document(
        results,
        config,
        failures=failures,
        model_metadata=model_metadata,
        environment=environment,
        written_at=written_at,
    )
    return _write_document(document, config, path)


def read(path: str | Path) -> dict[str, Any]:
    """Read and validate a TensorSpectra result document (2.x documents are upgraded)."""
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
    document = upgrade_document(document)
    validate_document(document)
    return document


# Opening a sidecar parses its whole zip directory (~18 ms for 11k arrays) while reading one
# array takes ~0.1 ms, so the last few opened sidecars stay open. Entries are keyed by
# modification time and size: a rewritten sidecar is opened again. Evicted archives are not
# closed explicitly (another thread may still read them); they close when garbage-collected.
_SIDECAR_CACHE_SIZE = 4
_open_sidecars: OrderedDict[tuple[str, int, int], Any] = OrderedDict()
_sidecar_lock = threading.Lock()


def _open_sidecar(path: Path) -> Any:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _sidecar_lock:
        archive = _open_sidecars.get(key)
        if archive is None:
            archive = np.load(path, allow_pickle=False)
            _open_sidecars[key] = archive
            while len(_open_sidecars) > _SIDECAR_CACHE_SIZE:
                _open_sidecars.popitem(last=False)
        else:
            _open_sidecars.move_to_end(key)
        return archive


def resolve_array(reference: str, result_path: str | Path) -> np.ndarray:
    """Resolve one ``npz://filename#namespaced/key`` sidecar reference."""
    if not reference.startswith("npz://") or "#" not in reference:
        raise ResultValidationError(f"invalid NPZ reference: {reference!r}")
    location, key = reference.removeprefix("npz://").split("#", maxsplit=1)
    sidecar_path = Path(result_path).parent / location
    if not sidecar_path.is_file():
        raise ResultValidationError(f"missing NPZ sidecar: {sidecar_path}")
    sidecar = _open_sidecar(sidecar_path)
    if key not in sidecar:
        raise ResultValidationError(f"missing NPZ sidecar key: {key}")
    return sidecar[key]
