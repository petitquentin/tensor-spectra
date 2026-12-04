from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
FULL = ROOT / "examples" / "improved" / "full"
HELPER = runpy.run_path(str(FULL / "sequence_lengths.py"))


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (32, [32]),
        (100, [32, 64]),
        (128, [32, 64, 128]),
        (131072, [2**power for power in range(5, 18)]),
    ],
)
def test_full_sequence_lengths(limit, expected) -> None:
    assert HELPER["sequence_lengths"](limit) == expected


@pytest.mark.parametrize("limit", [None, True, 0, 31, "2048", 64.5])
def test_full_sequence_lengths_reject_invalid_limits(limit) -> None:
    with pytest.raises(ValueError, match="max_position_embeddings"):
        HELPER["sequence_lengths"](limit)


def test_context_discovery_reads_selected_model_revision(monkeypatch, capsys) -> None:
    calls = []

    def load_config(model, **kwargs):
        calls.append((model, kwargs))
        return SimpleNamespace(max_position_embeddings=256)

    monkeypatch.setattr(HELPER["AutoConfig"], "from_pretrained", load_config)
    monkeypatch.setattr(
        sys,
        "argv",
        ["sequence_lengths.py", "--model", "custom/model", "--revision", "custom-revision"],
    )
    HELPER["main"]()
    assert calls == [("custom/model", {"revision": "custom-revision"})]
    assert capsys.readouterr().out.strip() == "32,64,128,256"


def test_full_presets_discover_lengths_and_reuse_parent_runner(tmp_path, monkeypatch) -> None:
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CALL_LOG'], 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[3].endswith('sequence_lengths.py'):\n"
        "    print('32,64,128,256,512,1024,2048,4096')\n"
    )
    fake_uv.chmod(0o755)
    for key in (
        "MODEL",
        "SEQUENCE_LENGTHS",
        "NO_FIGURES",
        "DRY_RUN",
        "FIGURES",
        "APPROXIMATION",
        "EXPAND_GQA",
    ):
        monkeypatch.delenv(key, raising=False)
    log = tmp_path / "calls.jsonl"
    output = tmp_path / "saved runs"
    result = output / "test-s32" / "result.json"
    result.parent.mkdir(parents=True)
    result.write_text("{}")
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CALL_LOG": str(log),
        "REVISION": "a" * 40,
        "RUN_NAME": "test",
        "OUTPUT_DIR": str(output),
        "FIGURE_DIR": str(tmp_path / "figures"),
    }
    runner = FULL / "run.sh"
    presets = subprocess.run(
        ["bash", str(runner), "--list"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.split()
    assert len(presets) == 8
    for preset in presets:
        log.write_text("")
        subprocess.run(["bash", str(runner), preset], cwd=ROOT, env=environment, check=True)
        discover, analysis, figures = [json.loads(line) for line in log.read_text().splitlines()]
        assert discover[discover.index("--model") + 1] == analysis[analysis.index("--model") + 1]
        assert discover[discover.index("--revision") + 1] == environment["REVISION"]
        assert analysis[analysis.index("--sequence-lengths") + 1] == (
            "32,64,128,256,512,1024,2048,4096"
        )
        assert "--no-figures" in analysis
        assert figures[figures.index("--input") + 1] == str(result)

    log.write_text("")
    subprocess.run(
        ["bash", str(runner), presets[0]],
        cwd=ROOT,
        env={**environment, "SEQUENCE_LENGTHS": "32,64", "DRY_RUN": "1"},
        check=True,
    )
    (analysis,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert analysis[analysis.index("--sequence-lengths") + 1] == "32,64"
    assert "--dry-run" in analysis
