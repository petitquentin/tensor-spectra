"""Command-line entry points for end-to-end TensorSpectra runs."""

from tensor_spectra.cli.runner import RunOutcome, dry_run_plan, main, run_pipeline

__all__ = ["RunOutcome", "dry_run_plan", "main", "run_pipeline"]
