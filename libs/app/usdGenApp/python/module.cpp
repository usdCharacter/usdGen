// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// usdGenApp._usdGenApp: the one extension module (step 13). The bindings
// over the app facades live in their own files beside this one.

#include "pomade.h"

#include <nanobind/nanobind.h>

namespace usdGenApp {
void BindPomadeStage(nanobind::module_ &m);  // pomadeStage.cpp (B2)
void BindBrush(nanobind::module_ &m);        // brush.cpp (B3)
void BindExprTools(nanobind::module_ &m);    // exprTools.cpp (B4)
}  // namespace usdGenApp

NB_MODULE(_usdGenApp, m) {
    m.attr("__version__") = USDGEN_APP_VERSION;
    usdGenApp::BindPomade(m);        // pomade.cpp (B1)
    usdGenApp::BindPomadeStage(m);
    usdGenApp::BindBrush(m);
    usdGenApp::BindExprTools(m);
}
