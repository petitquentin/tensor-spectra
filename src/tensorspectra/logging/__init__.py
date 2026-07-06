"""Schema-versioned JSON and NPZ result logging."""

from tensorspectra.logging.io import (
    SCHEMA_VERSION,
    ResultValidationError,
    build_document,
    load_schema,
    read,
    resolve_array,
    validate_document,
    write,
)
from tensorspectra.logging.serialization import SerializationError

__all__ = [
    "SCHEMA_VERSION",
    "ResultValidationError",
    "SerializationError",
    "build_document",
    "load_schema",
    "read",
    "resolve_array",
    "validate_document",
    "write",
]
