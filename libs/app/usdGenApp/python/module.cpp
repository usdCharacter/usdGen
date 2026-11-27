// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// usdGenApp._usdGenApp: the one extension module (step 13). The bindings
// over the app facades land in their own files; 13.0 ships the empty module.

#include <nanobind/nanobind.h>

namespace usdGenApp {
void BindPomadeStage(nanobind::module_ &m);  // pomadeStage.cpp (B2)
}

NB_MODULE(_usdGenApp, m) {
    m.attr("__version__") = USDGEN_APP_VERSION;
    usdGenApp::BindPomadeStage(m);
}
