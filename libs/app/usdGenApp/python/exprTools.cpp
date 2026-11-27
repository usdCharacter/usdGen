// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// 13.3 B4: nanobind bindings for usdGenApp::ExprTools and
// usdGenApp::PlaybackStatus. Methods keep the facade names; out-buffers
// become return values (the sizing protocol runs here). Both facades are
// stateless, so there is no handle and no ctypes interop.

#include "usdGenApp/playback/playbackStatus.h"
#include "usdGenApp/tools/exprTools.h"
#include "usdGenApp/tools/usdGenToolsApi.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace nb = nanobind;

namespace usdGenApp {
namespace {

// exprApi.py's buffer; the facade truncates past it (usdGenToolsApi.h).
constexpr int kErrorBufferBytes = 4096;

// The list entry points' size-then-read protocol. Retries when the text
// grew between the calls.
template <typename Call>
std::string ReadList(char const *what, Call call)
{
    int needed = call(nullptr, 0);
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (needed < 0) throw std::runtime_error(std::string(what) + " failed");
        if (needed <= 1) return std::string();
        std::string text(size_t(needed), '\0');
        int const written = call(&text[0], needed);
        if (written < 0) throw std::runtime_error(std::string(what) + " failed");
        if (written <= needed) {
            text.resize(size_t(written) - 1);
            return text;
        }
        needed = written;
    }
    throw std::runtime_error(std::string(what) + " kept growing");
}

std::tuple<int, std::string> CompileExpression(std::string const &source,
                                               int domain, int components)
{
    std::string diagnostics(size_t(kErrorBufferBytes), '\0');
    int const status = ExprTools::CompileExpression(
        source.c_str(), domain, components, &diagnostics[0], kErrorBufferBytes);
    diagnostics.resize(std::char_traits<char>::length(diagnostics.c_str()));
    return {status, std::move(diagnostics)};
}

std::string ListVariables(int domain)
{
    return ReadList("ExprTools.ListVariables", [domain](char *buf, int len) {
        return ExprTools::ListVariables(domain, buf, len);
    });
}

std::string ListFunctions()
{
    return ReadList("ExprTools.ListFunctions", [](char *buf, int len) {
        return ExprTools::ListFunctions(buf, len);
    });
}

// Returns the JSON text; 0 from the facade (an exception inside) raises.
std::string CopyPlaybackStatusJson(std::string const &selectorJson,
                                   double requestedFrame)
{
    char const *selector = selectorJson.c_str();
    size_t needed = PlaybackStatus::CopyPlaybackStatusJson(selector, requestedFrame,
                                                           nullptr, 0);
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (needed == 0)
            throw std::runtime_error("PlaybackStatus.CopyPlaybackStatusJson failed");
        std::string text(needed, '\0');
        size_t const written = PlaybackStatus::CopyPlaybackStatusJson(
            selector, requestedFrame, &text[0], needed);
        if (written == 0)
            throw std::runtime_error("PlaybackStatus.CopyPlaybackStatusJson failed");
        if (written <= needed) {
            text.resize(written - 1);
            return text;
        }
        needed = written;
    }
    throw std::runtime_error("PlaybackStatus.CopyPlaybackStatusJson kept growing");
}

}  // namespace

void BindExprTools(nb::module_ &m)
{
    using Release = nb::call_guard<nb::gil_scoped_release>;

    nb::class_<ExprTools> tools(m, "ExprTools",
        "Expression-editor facade (usdGenToolsApi.h): compile, variables, functions.");
    tools.attr("API_VERSION") = USDGEN_TOOLS_API_VERSION;
    tools.attr("OK") = USDGEN_TOOLS_OK;
    tools.attr("DIAGNOSTICS") = USDGEN_TOOLS_DIAGNOSTICS;
    tools.attr("BAD_ARGS") = USDGEN_TOOLS_BAD_ARGS;
    tools.attr("DOMAIN_GROOM") = USDGEN_TOOLS_DOMAIN_GROOM;
    tools.attr("DOMAIN_PRIMITIVE") = USDGEN_TOOLS_DOMAIN_PRIMITIVE;
    tools.attr("DOMAIN_POINT") = USDGEN_TOOLS_DOMAIN_POINT;
    tools.def_static("ApiVersion", &ExprTools::ApiVersion);
    tools.def_static("CompileExpression", &CompileExpression,
        nb::arg("source"), nb::arg("domain"), nb::arg("components") = 1, Release(),
        "(status, diagnostics): status is OK, DIAGNOSTICS or BAD_ARGS; diagnostics "
        "holds 'line\\tcolumn\\tmessage' records on DIAGNOSTICS.");
    tools.def_static("ListVariables", &ListVariables, nb::arg("domain") = 0,
        "The variable table, one tab-separated record per line.");
    tools.def_static("ListFunctions", &ListFunctions,
        "The function table, one tab-separated record per line.");

    nb::class_<PlaybackStatus> playback(m, "PlaybackStatus",
        "Read-only, nonblocking playback publication snapshot.");
    playback.def_static("CopyPlaybackStatusJson", &CopyPlaybackStatusJson,
        nb::arg("selectorJson"), nb::arg("requestedFrame"), Release(),
        "The readiness reply as JSON text; raises RuntimeError on failure.");
}

}  // namespace usdGenApp
