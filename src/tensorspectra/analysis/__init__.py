"""Target-independent analysis orchestration."""

from tensorspectra.analysis.orchestrator import AnalysisError, estimate_result_bytes, run
from tensorspectra.analysis.subspaces import principal_angles

__all__ = ["AnalysisError", "estimate_result_bytes", "principal_angles", "run"]
