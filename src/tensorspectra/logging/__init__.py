"""Schema-versioned JSON and NPZ result logging."""

from tensorspectra.logging.io import (
    SCHEMA_VERSION,
    LoggedSample,
    ResultValidationError,
    build_document,
    build_run_document,
    load_schema,
    read,
    resolve_array,
    result_path,
    validate_document,
    write,
    write_many,
)
from tensorspectra.logging.serialization import SerializationError

__all__ = [
    "SCHEMA_VERSION",
    "LoggedSample",
    "ResultValidationError",
    "SerializationError",
    "build_document",
    "build_run_document",
    "load_schema",
    "read",
    "resolve_array",
    "result_path",
    "validate_document",
    "write",
    "write_many",
]
