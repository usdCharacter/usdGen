# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""usdGen app layer: nanobind bindings over the C++ app facades."""

import os


def _dllDirs():
    """Windows: dirs the module's dependent DLLs load from. Python 3.8+
    ignores PATH for an extension module's dependencies."""
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = []

    def add(path):
        path = os.path.normpath(path) if path else ""
        if path and os.path.isdir(path) and path not in dirs:
            dirs.append(path)

    for entry in os.environ.get("USDGEN_APP_DLL_DIRS", "").split(os.pathsep):
        add(entry.strip().strip('"'))
    # usdGenApp.dll: the build root (<build>/python/usdGenApp) or an
    # install prefix's bin or lib.
    up2 = os.path.dirname(os.path.dirname(here))
    up3 = os.path.dirname(up2)
    for root in (up2, up3):
        for sub in ("", "bin", "lib"):
            candidate = os.path.join(root, sub)
            if os.path.isfile(os.path.join(candidate, "usdGenApp.dll")):
                add(candidate)
    # The CUDA runtime.
    for var in ["CUDA_PATH"] + ["CUDA_PATH_V12_%d" % v for v in range(10)]:
        root = os.environ.get(var, "")
        if root:
            add(os.path.join(root, "bin"))
    # The OpenUSD core (lib) and its third-party DLLs (bin) from PATH.
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if entry and (os.path.isfile(os.path.join(entry, "usd_tf.dll"))
                      or os.path.isfile(os.path.join(entry, "libpxr_tf.dll"))):
            add(entry)
            add(os.path.join(os.path.dirname(entry), "bin"))
    return dirs


# Kept open for the process: the cookies only widen the DLL search.
_dllCookies = []
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for _dir in _dllDirs():
        _dllCookies.append(os.add_dll_directory(_dir))

from ._usdGenApp import __version__  # noqa: E402,F401
