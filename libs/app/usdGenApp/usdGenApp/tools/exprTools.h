// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenApp/tools/exprTools.h — the expression-editor facade the usdview
// tools reach through usdGenApp._usdGenApp.ExprTools. It compiles and
// describes an expression without embedding a copy of the language in
// Python, carries no session state, touches no stage and no GPU, and is safe
// to call from any thread. No method throws. Strings are UTF-8 and always
// NUL-terminated on success.
//
// Sizing protocol for the two list methods: they return the number of bytes
// required INCLUDING the terminating NUL. Call once with (buf=nullptr,
// len=0) to size, allocate, call again. When len is large enough the text is
// written; when it is not, nothing is written and the required size is still
// returned. A negative return is an error.
#ifndef USDGEN_APP_EXPR_TOOLS_H
#define USDGEN_APP_EXPR_TOOLS_H

#include "usdGenApp/export.h"

/* Status codes for ExprTools::CompileExpression. */
#define USDGEN_TOOLS_OK          0 /* compiles clean                        */
#define USDGEN_TOOLS_DIAGNOSTICS 1 /* did not compile; errBuf holds records */
#define USDGEN_TOOLS_BAD_ARGS    2 /* NULL source, or a domain/components
                                      value outside the accepted set        */

/* Evaluation domains, matching usdGen::expr::Domain and the spellings of the
 * usdGen:evaluation customData on the consuming attribute. */
#define USDGEN_TOOLS_DOMAIN_GROOM     1
#define USDGEN_TOOLS_DOMAIN_PRIMITIVE 2
#define USDGEN_TOOLS_DOMAIN_POINT     4

/* Bumped whenever the delimited-text record layouts below change, so a
 * Python plugin from a different build refuses to misparse them.
 *
 * 2: ListFunctions gained a trailing <category> field. */
#define USDGEN_TOOLS_API_VERSION 2

namespace usdGenApp {

class USDGEN_APP_API ExprTools {
public:
    static int ApiVersion();
    /* Compile `source` for `domain` (one of the three USDGEN_TOOLS_DOMAIN_*
     * values) producing `components` (1-4) floats, and report what the engine
     * frontend says about it.
     *
     * On USDGEN_TOOLS_DIAGNOSTICS, errBuf receives one record per diagnostic,
     * records separated by '\n' and fields by '\t':
     *
     *     <line>\t<column>\t<message>
     *
     * line and column are 1-based positions into `source`; both are 0 when the
     * diagnostic carries no position. The text is truncated (still NUL-terminated)
     * rather than failing if errBuf is too small; 4096 bytes holds any diagnostic
     * the frontend currently produces. errBuf may be NULL when errLen is 0, which
     * asks for the status only. */
    static int CompileExpression(const char *source, int domain, int components,
                                 char *errBuf, int errLen);
    /* The expression variable table, one record per line, fields tab-separated:
     *
     *     <name>\t<scalarType>\t<components>\t<domains>\t<valid>\t<doc>
     *
     * name        includes the leading '$'.
     * scalarType  "float32", "float64", "int32", "uint32", ... or "invalid" for
     *             the polymorphic $value, whose type is the consumer's.
     * components  decimal; "0" for $value, again because the consumer decides.
     * domains     comma-separated subset of groom,primitive,point in which the
     *             variable is defined.
     * valid       "1" when the variable is available in `domain`, else "0", so a
     *             browser can grey out the rest instead of hiding them. Pass 0 for
     *             `domain` to get "1" everywhere.
     * doc         one line of prose.
     *
     * Every variable is always listed, whatever `domain` is. */
    static int ListVariables(int domain, char *buf, int len);
    /* The functions and operators an expression may use, one record per line,
     * fields tab-separated:
     *
     *     <name>\t<signature>\t<doc>\t<insert>\t<category>
     *
     * `insert` is the text an editor should put at the cursor; a '|' in it marks
     * where the cursor should land afterwards, and there is at most one.
     *
     * `category` is the group a browser should file the function under ("Math",
     * "Trigonometry", "Noise", "Curves", ...). It is the engine's own category
     * when usdGen::expr::FunctionInfo carries one and a name-based classification
     * otherwise, so the field is always present and never empty. */
    static int ListFunctions(char *buf, int len);
};

}  // namespace usdGenApp

#endif  // USDGEN_APP_EXPR_TOOLS_H
