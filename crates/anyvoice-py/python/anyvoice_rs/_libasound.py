"""Lets the extension module load on a Linux without ALSA (used by the package's `__init__`)."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path


# Only in the Linux wheels, see release_python.yml
_COPY = Path(__file__).with_name("libasound.so.2")


def ensure_loadable() -> None:
    """Load our copy of libasound if the system has none.

    The system's own comes first: `default` is usually a plugin for PulseAudio or PipeWire, which
    only works with the libasound that it was built for.
    """
    if not _COPY.exists():
        return
    try:
        import_module("anyvoice_rs._anyvoice_rs")
    except ImportError:
        from ctypes import CDLL

        CDLL(str(_COPY))  # The linker now finds it by its name
