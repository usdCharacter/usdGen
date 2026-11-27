// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// usdGenApp._usdGenApp: the one extension module (step 13). The bindings
// over the app facades land in their own files; 13.0 ships the empty module.

#include <nanobind/nanobind.h>

NB_MODULE(_usdGenApp, m) {
    m.attr("__version__") = USDGEN_APP_VERSION;
}
