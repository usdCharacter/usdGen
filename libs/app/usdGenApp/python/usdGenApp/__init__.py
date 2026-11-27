# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""usdGen app layer: nanobind bindings over the C++ app facades."""

import os
import sys


def _dllSearchDirs():
    """Windows dirs for _usdGenApp's dependent DLLs (Python 3.8+ ignores
    PATH for them): usdGen's library dir, the CUDA runtime, OpenUSD's core.
    The pxr package is never imported here."""
    here = os.path.dirname(os.path.abspath(__file__))
    # <build>/python/usdGenApp and <prefix>/lib/python/usdGenApp both sit
    # two levels below the libraries.
    dirs = [os.path.dirname(os.path.dirname(here))]
    # The CUDA runtime: CUDA_PATH can name a removed toolkit, so every
    # installed one is a candidate (newest first).
    cuda = sorted((k for k in os.environ if k.startswith("CUDA_PATH_V")),
                  reverse=True)
    for var in ["CUDA_PATH"] + cuda:
        root = os.environ.get(var, "")
        if root:
            dirs.append(os.path.join(root, "bin"))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if entry and (os.path.isfile(os.path.join(entry, "usd_tf.dll"))
                      or os.path.isfile(os.path.join(entry, "libpxr_tf.dll"))):
            dirs.extend((entry, os.path.join(os.path.dirname(entry), "bin")))
    found = []
    for d in dirs:
        if os.path.isdir(d) and d not in found:
            found.append(d)
    return found


# Kept open for the process: delay-loaded dependents resolve later.
_dllDirectories = []
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _dllDirectories = [os.add_dll_directory(d) for d in _dllSearchDirs()]

from ._usdGenApp import __version__  # noqa: E402,F401
