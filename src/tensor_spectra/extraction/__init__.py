"""Normalized tensor extraction framework."""

from tensor_spectra.extraction.driver import CaptureError, capture_targets
from tensor_spectra.extraction.records import (
    AttentionSpec,
    AxisSemantics,
    BundleMetadata,
    MatrixRecord,
    RecordFlags,
    RecordValidationError,
    TargetBundle,
)
from tensor_spectra.extraction.registry import (
    ArchitectureSupport,
    RegistryError,
    SupportStatus,
    TargetPlugin,
    TargetRegistry,
    UnknownTargetError,
    UnsupportedTargetError,
)
from tensor_spectra.extraction.targets import (
    AttentionProbsPlugin,
    HiddenStatesPlugin,
    KVCachePlugin,
    MLPActivationsPlugin,
    QueriesPlugin,
    WeightsPlugin,
)

default_registry = TargetRegistry()
default_registry.register(KVCachePlugin())
default_registry.register(QueriesPlugin())
default_registry.register(HiddenStatesPlugin())
default_registry.register(MLPActivationsPlugin())
default_registry.register(AttentionProbsPlugin())
default_registry.register(WeightsPlugin())

__all__ = [
    "ArchitectureSupport",
    "AttentionProbsPlugin",
    "AttentionSpec",
    "AxisSemantics",
    "BundleMetadata",
    "CaptureError",
    "HiddenStatesPlugin",
    "KVCachePlugin",
    "MLPActivationsPlugin",
    "MatrixRecord",
    "QueriesPlugin",
    "RecordFlags",
    "RecordValidationError",
    "RegistryError",
    "SupportStatus",
    "TargetBundle",
    "TargetPlugin",
    "TargetRegistry",
    "UnknownTargetError",
    "UnsupportedTargetError",
    "WeightsPlugin",
    "capture_targets",
    "default_registry",
]
