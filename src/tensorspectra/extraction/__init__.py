"""Normalized tensor extraction framework."""

from tensorspectra.extraction.driver import CaptureError, capture_targets
from tensorspectra.extraction.records import (
    AxisSemantics,
    BundleMetadata,
    MatrixRecord,
    RecordFlags,
    RecordValidationError,
    TargetBundle,
)
from tensorspectra.extraction.registry import (
    ArchitectureSupport,
    RegistryError,
    SupportStatus,
    TargetPlugin,
    TargetRegistry,
    UnknownTargetError,
    UnsupportedTargetError,
)
from tensorspectra.extraction.targets import KVCachePlugin

default_registry = TargetRegistry()
default_registry.register(KVCachePlugin())

__all__ = [
    "ArchitectureSupport",
    "AxisSemantics",
    "BundleMetadata",
    "CaptureError",
    "KVCachePlugin",
    "MatrixRecord",
    "RecordFlags",
    "RecordValidationError",
    "RegistryError",
    "SupportStatus",
    "TargetBundle",
    "TargetPlugin",
    "TargetRegistry",
    "UnknownTargetError",
    "UnsupportedTargetError",
    "capture_targets",
    "default_registry",
]
