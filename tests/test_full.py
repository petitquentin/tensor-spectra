"""Full analysis mode: run planning, end-to-end figure report, and figure-only re-rendering."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from tensor_spectra.cli import runner
from tensor_spectra.config import ConfigError
from tensor_spectra.logging import read
from tensor_spectra.pipeline import full, plan_full_analysis
from tensor_spectra.viz.names import FIGURE_NAMES
from tensor_spectra.viz.report import METRIC_FAMILIES, ReportOutcome

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
REVISION = "9fb191250dd56d0ba7ec9785a025ed29c03d5998"


@pytest.fixture(autouse=True)
def _offline_tiny_model(monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/tmp/tensor_spectra-hf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _plan(tmp_path: Path, **options):
    return {
        variant.name: variant
        for variant in plan_full_analysis(TINY, tmp_path, revision=REVISION, **options)
    }


def test_plan_configures_each_run_and_skips_what_the_model_cannot_do(tmp_path) -> None:
    plan = _plan(tmp_path, overrides=["--model.dtype", "float32"])

    main = plan["main"]
    assert main.config is not None
    assert set(main.targets) == set(full.ALL_TARGETS)
    assert main.config.model.revision == REVISION
    assert main.config.model.dtype == "float32"  # overrides reach every run
    assert main.config.output.dir == tmp_path / "runs"
    assert main.config.approximation.attention_aware.enabled
    assert main.config.approximation.low_rank.whiten
    assert "attention_probs" not in (main.config.approximation.targets or [])
    assert main.config.analysis.offset.enabled
    assert main.config.approximation.combined.occupied_levels

    pre_rope = plan["pre_rope"].config
    assert pre_rope is not None
    assert pre_rope.targets.kv_cache.source == "hooks"
    assert pre_rope.targets.kv_cache.rope == pre_rope.targets.queries.rope == "pre"
    assert pre_rope.analysis.rope_comparison
    assert pre_rope.approximation.attention_aware.key_space == "pre_rope"

    layer = plan["layer"].config
    assert layer is not None and layer.analysis.compose == "layer"
    assert plan["layer"].targets == ["kv_cache.K", "kv_cache.V", "queries.Q"]
    # The tiny model has two decoder layers: fewer than two groups of four.
    assert plan["layer_group"].config is None
    assert "fewer than two groups" in (plan["layer_group"].skipped or "")


def test_plan_drops_unsupported_and_unrequested_targets(tmp_path) -> None:
    plan = _plan(
        tmp_path,
        sequence_lengths=[8192],
        targets=["kv_cache.V", "attention_probs"],
        variants=["main", "pre_rope"],
    )

    main = plan["main"]
    assert main.targets == ["kv_cache.V"]
    assert "max_sequence_length" in main.dropped["attention_probs"]
    assert main.dropped["queries.Q"] == "not requested"
    assert main.config is not None
    # Attention-aware errors and KV whitening need the queries, which were not requested.
    assert not main.config.approximation.attention_aware.enabled
    assert not main.config.approximation.low_rank.whiten
    assert plan["pre_rope"].skipped == "neither kv_cache.K nor queries.Q was requested"

    with pytest.raises(ConfigError, match="unknown full-analysis runs"):
        plan_full_analysis(TINY, tmp_path, revision=REVISION, variants=["everything"])
    with pytest.raises(ConfigError, match="unknown targets"):
        plan_full_analysis(TINY, tmp_path, revision=REVISION, targets=["kv_cache.X"])


@pytest.fixture(scope="module")
def full_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("full")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HOME", "/tmp/tensor_spectra-hf")
        patch.setenv("HF_HUB_OFFLINE", "1")
        code = runner.main(
            [
                "full",
                "--model",
                TINY,
                "--revision",
                REVISION,
                "--out",
                str(out),
                "--runs",
                "main",
                "--targets",
                "kv_cache.K",
                "queries.Q",
                "--sequence-lengths",
                "8",
                "16",
                "--n-samples",
                "1",
                "--dpi",
                "40",
                "--model.dtype",
                "float32",
                "--model.device_map",
                "cpu",
                "--data.force_exact_length",
                "true",
            ]
        )
    assert code == 0
    return out


def test_full_analysis_writes_runs_figures_tables_and_index(full_run) -> None:
    assert (full_run / "runs" / "main" / "result.json").is_file()
    assert (full_run / "configs" / "main.yaml").is_file()
    assert sorted(path.name for path in (full_run / "runs").iterdir()) == ["main"]

    main = read(full_run / "runs" / "main" / "result.json")
    assert set(main["samples"][0]["targets"]) == {"kv_cache.K", "queries.Q"}
    assert "attention_aware" in main["samples"][0]["targets"]["kv_cache.K"]["approximation"]

    summary = json.loads((full_run / "summary.json").read_text())
    assert summary["revision"] == REVISION
    assert summary["runs"]["main"]["result"] == "runs/main/result.json"
    sections = summary["figures"]["main"]
    # Every catalogue figure is drawn for this run (metric_depth once per metric family),
    # except the RoPE comparison, which needs the pre-RoPE captures of the pre_rope run.
    expected = {name for name in FIGURE_NAMES if name not in {"metric_depth", "rope_comparison"}}
    assert expected <= set(sections)
    assert {f"metric_depth/{family}" for family in ("singular_values", "rank", "offset")} <= set(
        sections
    )
    assert set(sections) - expected <= {f"metric_depth/{family}" for family in METRIC_FAMILIES}
    for paths in summary["figures"].values():
        for files in paths.values():
            assert files and all((full_run / path).is_file() for path in files)
    assert summary["tables"]["main"]
    assert all(path.endswith(".dat") for path in summary["tables"]["main"])

    index = (full_run / "index.html").read_text()
    pngs = {path.relative_to(full_run).as_posix() for path in full_run.rglob("*.png")}
    assert pngs and pngs == set(re.findall(r"<img src='([^']+)'", index))


def test_figures_only_renders_existing_results_without_the_model(
    full_run, tmp_path, monkeypatch
) -> None:
    shutil.copytree(full_run / "runs", tmp_path / "runs")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("--figures-only must not plan, load or run anything")

    rendered = {}

    def render(results, output_dir, **_options):
        rendered.update(results)
        return ReportOutcome(figures={name: {} for name in results})

    monkeypatch.setattr(full, "plan_full_analysis", forbidden)
    monkeypatch.setattr(full, "run_pipeline", forbidden)
    monkeypatch.setattr("tensor_spectra.viz.report.render_report", render)

    assert runner.main(["full", "--out", str(tmp_path), "--figures-only"]) == 0
    assert set(rendered) == {"main"}
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert set(summary["runs"]) == {"main"}


def test_full_requires_a_model_unless_rendering_existing_results(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit):
        runner.main(["full", "--out", str(tmp_path)])
    assert "requires --model" in capsys.readouterr().err
    assert runner.main(["full", "--out", str(tmp_path), "--figures-only"]) == 2
