"""Browser smoke test of the Dash explorer (Playwright + headless Chromium).

Skipped when Playwright or its Chromium build is missing: ``uv run playwright install
--only-shell chromium`` installs the browser.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tensor_spectra.analysis import run
from tensor_spectra.config import load_config
from tensor_spectra.logging import write
from tensor_spectra.testing import synthetic_bundles
from tensor_spectra.web import create_app

sync_api = pytest.importorskip("playwright.sync_api")

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"
TARGETS = ["kv_cache.K", "hidden_states"]
TIMEOUT_MS = 20_000


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    with sync_api.sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch()
        except sync_api.Error as exc:
            pytest.skip(f"Playwright Chromium is not installed: {exc.message.splitlines()[0]}")
        yield chromium
        chromium.close()


def _result(directory: Path) -> Path:
    config = load_config(CONFIG_PATH)
    config.targets.selected = TARGETS
    config.output.verbosity = "spectra"
    bundles = synthetic_bundles("golden", targets=TARGETS)
    analysis = run([bundles[target] for target in TARGETS], config)
    return write(
        analysis,
        config,
        output_path=directory / "result.json",
        sample={
            "sample_id": 0,
            "task": "browser",
            "target_length": 24,
            "actual_length": 24,
            "source_index": 0,
            "metadata": {},
        },
        written_at="fixed",
    )


@pytest.fixture
def explorer_url(tmp_path: Path) -> Iterator[str]:
    from werkzeug.serving import make_server

    app = create_app(_result(tmp_path))
    server = make_server("127.0.0.1", 0, app.server, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        thread.join()


def _choose(page: Any, dropdown: str, option: str) -> None:
    page.locator(f"#{dropdown}").click()
    page.get_by_role("option", name=option, exact=True).click()


def _download_preset(page: Any) -> dict[str, Any]:
    with page.expect_download() as download:
        page.locator("#preset-save-button").click()
    return json.loads(Path(download.value.path()).read_text(encoding="utf-8"))


def test_explorer_switches_views_and_restores_a_view_preset(
    browser: Any, explorer_url: str, tmp_path: Path
) -> None:
    page = browser.new_page(accept_downloads=True)
    page.set_default_timeout(TIMEOUT_MS)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: message.type == "error" and errors.append(message.text))
    page.goto(explorer_url)

    title = page.locator("#explorer-graph .gtitle")
    sync_api.expect(title).to_have_text("hidden_states: spectra")

    _choose(page, "view-selector", "approximation")
    sync_api.expect(title).to_have_text("hidden_states: approximation")
    sync_api.expect(page.locator("#explorer-graph")).to_contain_text("SQNR (dB)")

    saved = _download_preset(page)
    assert saved["targets"] == ["hidden_states"]
    assert saved["view"] == "approximation"
    assert saved["layers"] is None

    _choose(page, "view-selector", "rank depth")
    sync_api.expect(title).to_have_text("hidden_states: rank depth")

    # A preset for another target, view and layer subset is applied in one step.
    preset = {**saved, "targets": ["kv_cache.K"], "view": "norms", "layers": [1, 2]}
    preset_path = tmp_path / "view.json"
    preset_path.write_text(json.dumps(preset), encoding="utf-8")
    page.locator("#preset-upload input[type=file]").set_input_files(preset_path)
    sync_api.expect(page.locator("#preset-status")).to_have_text("View preset applied.")
    sync_api.expect(title).to_have_text("kv_cache.K: norms")
    assert _download_preset(page) == preset

    # Applying the same file again works (uploads are emptied once read).
    _choose(page, "view-selector", "heatmap")
    sync_api.expect(title).to_have_text("kv_cache.K: heatmap")
    page.locator("#preset-upload input[type=file]").set_input_files(preset_path)
    sync_api.expect(title).to_have_text("kv_cache.K: norms")

    broken_path = tmp_path / "broken.json"
    broken_path.write_text("{}", encoding="utf-8")
    page.locator("#preset-upload input[type=file]").set_input_files(broken_path)
    sync_api.expect(page.locator("#preset-status")).to_have_text(re.compile("^Error: "))
    sync_api.expect(title).to_have_text("kv_cache.K: norms")

    # Results can be uploaded, cleared, and the same file uploaded again.
    status = page.locator("#load-status")
    upload = page.locator("#upload-result input[type=file]")
    upload.set_input_files(tmp_path / "result.json")
    sync_api.expect(status).to_contain_text("2 results available to overlay")
    page.locator("#clear-button").click()
    sync_api.expect(status).to_have_text("Cleared all results.")
    upload.set_input_files(tmp_path / "result.json")
    sync_api.expect(status).to_have_text(re.compile(r"^Loaded <uploaded>/result\.json"))
    # An uploaded result comes without its NPZ sidecar: no spectra view, the next one is shown.
    sync_api.expect(title).to_have_text("hidden_states: rank depth")
    assert errors == []
