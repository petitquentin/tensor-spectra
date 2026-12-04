"""Programmatic end-to-end pipeline (model -> data -> extraction -> analysis -> logging)."""

from tensor_spectra.pipeline.run import RunOutcome, dry_run_plan, run_pipeline

__all__ = ["RunOutcome", "dry_run_plan", "run_pipeline"]
