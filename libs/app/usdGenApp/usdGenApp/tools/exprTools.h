// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenApp/tools/exprTools.h — the expression-editor facade (step 13.2).
// One static method per C entry point in usdGenToolsApi.h, named as the C
// function minus "UsdGenTools_", same arguments and return codes;
// usdGenToolsApi.h documents the contracts and the sizing protocol.
#ifndef USDGEN_APP_EXPR_TOOLS_H
#define USDGEN_APP_EXPR_TOOLS_H

#include "usdGenApp/export.h"

namespace usdGenApp {

class USDGEN_APP_API ExprTools {
public:
    static int ApiVersion();
    static int CompileExpression(const char *source, int domain, int components,
                                 char *errBuf, int errLen);
    static int ListVariables(int domain, char *buf, int len);
    static int ListFunctions(char *buf, int len);
};

}  // namespace usdGenApp

#endif  // USDGEN_APP_EXPR_TOOLS_H
