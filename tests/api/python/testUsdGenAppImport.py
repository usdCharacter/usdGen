# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""13.0: usdGenApp imports in plain python, without pxr, from the staged
package. argv: expected version, staged package dir."""

import os
import sys
import warnings


def _fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def _norm(path):
    return os.path.normcase(os.path.realpath(path))


def main():
    expected, staged = sys.argv[1], sys.argv[2]
    # A binding registered twice (one C++ type bound in two files) is only a
    # RuntimeWarning from nanobind; it is a bug all the same.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import usdGenApp
        from usdGenApp import _usdGenApp
    for w in caught:
        _fail("importing usdGenApp warned: %s" % w.message)

    if usdGenApp.__version__ != expected:
        _fail("usdGenApp.__version__ %r, expected %r"
              % (usdGenApp.__version__, expected))
    if _usdGenApp.__version__ != expected:
        _fail("_usdGenApp.__version__ %r, expected %r"
              % (_usdGenApp.__version__, expected))
    for mod in (usdGenApp, _usdGenApp):
        where = _norm(os.path.dirname(mod.__file__))
        if where != _norm(staged):
            _fail("%s loaded from %s, not the staged %s"
                  % (mod.__name__, where, staged))
    if any(name == "pxr" or name.startswith("pxr.") for name in sys.modules):
        _fail("importing usdGenApp pulled in pxr")
    print("PASS: usdGenApp %s from %s" % (expected, staged))


if __name__ == "__main__":
    main()
