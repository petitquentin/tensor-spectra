from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

from tensor_spectra.viz import FIGURE_NAMES

EXAMPLE = runpy.run_path(
    str(Path(__file__).parents[1] / "examples" / "tinyllama_spectra_analysis.py")
)
build_config: Any = EXAMPLE["build_config"]
figure_plan: Any = EXAMPLE["figure_plan"]
parser: Any = EXAMPLE["parser"]
related_result_paths: Any = EXAMPLE["related_result_paths"]
sequence_length_tag: Any = EXAMPLE["sequence_length_tag"]

REVISION = "0" * 40


def _args(*extra: str):
    return parser().parse_args(["--revision", REVISION, *extra])


def test_sequence_length_tags_are_order_independent_and_distinct() -> None:
    assert sequence_length_tag([128]) == "s128"
    assert sequence_length_tag([128, 32, 64]) == "s32-64-128"
    assert sequence_length_tag([32, 64, 128, 256, 512]).startswith("s32-to-512-n5-")
    assert sequence_length_tag([32, 64, 128, 256, 1024]) != sequence_length_tag(
        [32, 64, 128, 512, 1024]
    )
    try:
        parser().parse_args(["--sequence-lengths", "32,32"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("duplicate sequence lengths should be rejected")


def test_example_config_scopes_results_and_figures_by_length() -> None:
    first = build_config(_args("--sequence-lengths", "32"), REVISION)
    second = build_config(_args("--sequence-lengths", "64"), REVISION)

    assert first.run_name == "tinyllama-spectra-e2e-s32"
    assert second.run_name == "tinyllama-spectra-e2e-s64"
    assert first.output.dir / first.run_name != second.output.dir / second.run_name
    assert figure_plan(_args("--sequence-lengths", "32")).out_dir.name.endswith("-s32")
    assert figure_plan(_args("--sequence-lengths", "64")).out_dir.name.endswith("-s64")


def test_flat_output_is_explicit_and_approximation_adds_its_figure() -> None:
    flat_args = _args("--sequence-lengths", "32", "--flat-output")
    assert build_config(flat_args, REVISION).run_name == "tinyllama-spectra-e2e"
    assert figure_plan(flat_args).out_dir.name == "tinyllama-spectra-e2e"

    complete = figure_plan(_args("--sequence-lengths", "32", "--approximation"))
    # The example captures post-RoPE keys and queries only: no RoPE comparison to draw.
    assert set(complete.only) == set(FIGURE_NAMES) - {"rope_comparison"}


def test_related_results_include_all_preserved_length_runs(tmp_path) -> None:
    first = tmp_path / "demo-s32" / "result.json"
    second = tmp_path / "demo-s64" / "result.json"
    unrelated = tmp_path / "other-s128" / "result.json"
    for path in (first, second, unrelated):
        path.parent.mkdir(parents=True)
        path.write_text("{}", encoding="utf-8")

    assert related_result_paths(tmp_path, "demo", second) == [
        first.resolve(),
        second.resolve(),
    ]


def test_all_spectra_wrappers_enable_scoped_aggregation_and_new_figures() -> None:
    examples = Path(__file__).parents[1] / "examples"
    wrappers = sorted(examples.glob("run_*spectra.sh")) + sorted(
        examples.glob("run_*max_analysis.sh")
    )
    assert len(wrappers) == 5
    for wrapper in wrappers:
        source = wrapper.read_text(encoding="utf-8")
        assert "target_comparison" in source
        assert "--aggregate-existing" in source
        assert "--flat-output" in source


def test_improved_presets_forward_models_and_render_saved_sweeps(tmp_path, monkeypatch) -> None:
    import json
    import os
    import subprocess
    import sys

    presets = {
        "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
        "llama32_1b": "meta-llama/Llama-3.2-1B",
        "llama31_8b": "meta-llama/Llama-3.1-8B",
        "llama31_8b_instruct": "meta-llama/Llama-3.1-8B-Instruct",
        "qwen25_3b": "Qwen/Qwen2.5-3B-Instruct",
        "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
        "qwen25_14b": "Qwen/Qwen2.5-14B-Instruct",
    }
    root = Path(__file__).parents[1]
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CALL_LOG'], 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    fake_uv.chmod(0o755)
    log_path = tmp_path / "calls.jsonl"
    output = tmp_path / "saved runs"
    result = output / "test-s32" / "result.json"
    result.parent.mkdir(parents=True)
    result.write_text("{}")
    # Isolate the wrappers from any model or figure overrides in the invoking shell.
    for key in (
        "MODEL",
        "FIGURES",
        "NO_FIGURES",
        "DRY_RUN",
        "EXPAND_GQA",
        "APPROXIMATION",
    ):
        monkeypatch.delenv(key, raising=False)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CALL_LOG": str(log_path),
        "RUN_NAME": "test",
        "OUTPUT_DIR": str(output),
        "FIGURE_DIR": str(tmp_path / "plots"),
        "REVISION": REVISION,
        "SKIP_EXISTING": "1",
    }
    for name, model in presets.items():
        log_path.write_text("")
        script = root / "examples" / "improved" / "run.sh"
        subprocess.run(["bash", str(script), name], cwd=root, env=environment, check=True)
        analysis, figures = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert analysis[analysis.index("--model") + 1] == model
        assert "--skip-existing" in analysis
        assert analysis[analysis.index("--output-verbosity") + 1] == "spectra"
        assert analysis[analysis.index("--granularity") + 1] == "per_unit"
        assert figures[figures.index("--input") + 1] == str(result)
        assert figures[figures.index("--models") + 1] == model
        assert {"singular_values_depth", "condition_number_depth"} <= set(
            figures[figures.index("--only") + 1].split(",")
        )
        subprocess.run(
            ["bash", str(script), name],
            cwd=root,
            env={**environment, "NO_FIGURES": "1"},
            check=True,
        )
        assert len(log_path.read_text().splitlines()) == 3
    listed = subprocess.run(
        ["bash", str(root / "examples" / "improved" / "run.sh"), "--list"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert listed == list(presets)
    unknown = subprocess.run(
        ["bash", str(root / "examples" / "improved" / "run.sh"), "missing"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert unknown.returncode != 0
    assert "Unknown or missing preset" in unknown.stderr
