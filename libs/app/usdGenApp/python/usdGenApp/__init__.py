# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""usdGen app layer: nanobind bindings over the C++ app facades."""

import os

# S39: BLAS threads are pinned before the first "import numpy"; the module
# hands arrays out as numpy arrays.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def _dllDirs():
    """Windows: where _usdGenApp's dependent DLLs live (Python 3.8+ ignores
    PATH for an extension's dependencies): usdGen's library dir, the CUDA
    runtime, and the OpenUSD lib and bin dirs named on PATH."""
    here = os.path.dirname(os.path.abspath(__file__))
    # <build>/python/usdGenApp -> <build>; <prefix>/lib/python/usdGenApp
    # -> <prefix>/lib.
    candidates = [os.path.join(here, "..", "..")]
    for var in ("CUDA_PATH",) + tuple(
            "CUDA_PATH_V12_%d" % minor for minor in range(10)):
        root = os.environ.get(var, "")
        if root:
            candidates.append(os.path.join(root, "bin"))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if entry and (os.path.isfile(os.path.join(entry, "usd_tf.dll"))
                      or os.path.isfile(os.path.join(entry, "libpxr_tf.dll"))):
            candidates.append(entry)
            candidates.append(os.path.join(os.path.dirname(entry), "bin"))
    dirs = []
    for candidate in candidates:
        candidate = os.path.normcase(os.path.realpath(candidate))
        if os.path.isdir(candidate) and candidate not in dirs:
            dirs.append(candidate)
    return dirs


# Held for the process: libraries the engine loads later resolve too.
_dllCookies = []
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    _dllCookies = [os.add_dll_directory(d) for d in _dllDirs()]

from ._usdGenApp import __version__  # noqa: E402,F401
