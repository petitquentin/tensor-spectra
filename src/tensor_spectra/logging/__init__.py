"""Schema-versioned JSON and NPZ result logging."""

from tensor_spectra.logging.io import (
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
from tensor_spectra.logging.migrate import upgrade_document
from tensor_spectra.logging.serialization import SerializationError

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
    "upgrade_document",
    "validate_document",
    "write",
    "write_many",
]
