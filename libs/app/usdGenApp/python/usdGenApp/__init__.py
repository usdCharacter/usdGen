# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""usdGen app layer: nanobind bindings over the C++ app facades."""

import os
import sys


def _dllDirs():
    """Windows: Python 3.8+ ignores PATH for an extension's dependent DLLs.

    usdGen's library dir (build tree: two up from the staged package;
    install: <prefix>/lib or <prefix>/bin), the CUDA runtime, and the
    OpenUSD core (PATH entries holding usd_tf.dll, plus the sibling bin
    with its third-party DLLs).
    """
    here = os.path.dirname(os.path.abspath(__file__))
    up1 = os.path.dirname(here)
    up2 = os.path.dirname(up1)
    candidates = [up1, up2, os.path.join(up2, "bin"),
                  os.path.join(os.path.dirname(up2), "bin")]
    dirs = [d for d in candidates
            if os.path.isfile(os.path.join(d, "usdGen.dll"))]
    # One CUDA runtime: CUDA_PATH, else the newest CUDA_PATH_V12_* present.
    versioned = sorted(
        (v for v in os.environ if v.upper().startswith("CUDA_PATH_V12_")),
        key=lambda v: int(v.rsplit("_", 1)[-1]) if v.rsplit("_", 1)[-1].isdigit() else -1,
        reverse=True)
    for var in ["CUDA_PATH"] + versioned:
        bindir = os.path.join(os.environ.get(var, ""), "bin")
        if os.environ.get(var) and os.path.isdir(bindir):
            dirs.append(bindir)
            break
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if entry and (os.path.isfile(os.path.join(entry, "usd_tf.dll"))
                      or os.path.isfile(os.path.join(entry, "libpxr_tf.dll"))):
            dirs.extend([entry, os.path.join(os.path.dirname(entry), "bin")])
    seen = []
    for d in dirs:
        d = os.path.normcase(os.path.normpath(d))
        if os.path.isdir(d) and d not in seen:
            seen.append(d)
    return seen


# Cookies stay open for the process: the module's dependencies load now,
# but usdGen loads its plugins (CUDA, Vulkan backends) later.
_dllCookies = []
if sys.platform == "win32":
    _dllCookies = [os.add_dll_directory(d) for d in _dllDirs()]

from ._usdGenApp import __version__  # noqa: E402,F401
