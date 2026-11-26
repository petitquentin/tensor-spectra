def test_import() -> None:
    import tensor_spectra

    assert tensor_spectra.__version__


def test_legacy_alias_warns_and_forwards() -> None:
    import importlib
    import sys

    import pytest

    sys.modules.pop("tensorspectra", None)
    with pytest.warns(DeprecationWarning, match="tensor_spectra"):
        legacy = importlib.import_module("tensorspectra")
    import tensor_spectra

    assert legacy.__version__ == tensor_spectra.__version__
