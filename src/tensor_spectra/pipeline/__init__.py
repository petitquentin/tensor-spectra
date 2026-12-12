"""Programmatic end-to-end pipeline (model -> data -> extraction -> analysis -> logging)."""

from tensor_spectra.pipeline.full import (
    FULL_RUNS,
    FullAnalysisOutcome,
    FullRun,
    describe_plan,
    plan_full_analysis,
    run_full_analysis,
)
from tensor_spectra.pipeline.run import RunOutcome, dry_run_plan, run_pipeline

__all__ = [
    "FULL_RUNS",
    "FullAnalysisOutcome",
    "FullRun",
    "RunOutcome",
    "describe_plan",
    "dry_run_plan",
    "plan_full_analysis",
    "run_full_analysis",
    "run_pipeline",
]
