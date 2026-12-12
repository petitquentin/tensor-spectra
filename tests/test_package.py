import importlib.util


def test_import() -> None:
    import tensor_spectra

    assert tensor_spectra.__version__


def test_legacy_alias_was_removed() -> None:
    spec = importlib.util.find_spec("tensorspectra")
    # A stale __pycache__ folder left by an older checkout is a namespace package without code.
    assert spec is None or spec.origin is None


def test_cli_exports_only_its_entry_point() -> None:
    import tensor_spectra.cli

    assert tensor_spectra.cli.__all__ == ["main"]
