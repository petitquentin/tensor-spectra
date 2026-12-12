"""Model loading and architecture introspection."""

from tensor_spectra.models.introspection import (
    ArchitectureMetadata,
    ModelIntrospectionError,
    describe,
    first_model_device,
    input_device,
)
from tensor_spectra.models.loading import (
    ModelLoadError,
    OffloadedModelError,
    load_model_and_tokenizer,
    load_model_skeleton,
    reject_offloaded,
)

__all__ = [
    "ArchitectureMetadata",
    "ModelIntrospectionError",
    "ModelLoadError",
    "OffloadedModelError",
    "describe",
    "first_model_device",
    "input_device",
    "load_model_and_tokenizer",
    "load_model_skeleton",
    "reject_offloaded",
]
