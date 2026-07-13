"""Backward-compatible import alias for :mod:`tensor_spectra`."""

from importlib import import_module

_module = import_module("tensor_spectra")

__all__ = getattr(_module, "__all__", [])
__doc__ = _module.__doc__
__path__ = _module.__path__

for _name in __all__:
    globals()[_name] = getattr(_module, _name)

__version__ = _module.__version__
