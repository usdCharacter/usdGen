# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""13.3 B4: the ExprTools and PlaybackStatus bindings, in plain python
without pxr."""

import json
import sys


def _fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def _check(cond, msg):
    if not cond:
        _fail(msg)


def main():
    from usdGenApp import _usdGenApp
    tools = _usdGenApp.ExprTools

    _check(tools.ApiVersion() == tools.API_VERSION == 2,
           "ApiVersion %r, API_VERSION %r" % (tools.ApiVersion(), tools.API_VERSION))

    status, text = tools.CompileExpression("$t * 2", tools.DOMAIN_POINT)
    _check(status == tools.OK and text == "", "clean compile: %r %r" % (status, text))

    status, text = tools.CompileExpression("1 +", tools.DOMAIN_GROOM, 1)
    _check(status == tools.DIAGNOSTICS, "bad compile status %r" % status)
    fields = text.splitlines()[0].split("\t") if text else []
    _check(len(fields) >= 3 and fields[0].isdigit() and fields[1].isdigit(),
           "diagnostic record %r" % text)

    status, text = tools.CompileExpression("1", 3, 1)
    _check(status == tools.BAD_ARGS and text == "", "bad domain: %r %r" % (status, text))
    status, _ = tools.CompileExpression("1", tools.DOMAIN_POINT, 5)
    _check(status == tools.BAD_ARGS, "bad components: %r" % status)

    variables = tools.ListVariables()
    rows = [line.split("\t") for line in variables.splitlines()]
    _check(rows and all(len(r) == 6 for r in rows), "variable records")
    names = {r[0]: r for r in rows}
    _check("$t" in names and names["$t"][4] == "1", "$t missing or invalid")
    groomList = tools.ListVariables(tools.DOMAIN_GROOM)
    groomRows = {l.split("\t")[0]: l.split("\t") for l in groomList.splitlines()}
    _check(set(groomRows) == set(names), "every variable listed in every domain")
    _check(groomRows["$t"][4] == "0", "$t valid in the groom domain")

    functions = tools.ListFunctions()
    rows = [line.split("\t") for line in functions.splitlines()]
    _check(rows and all(len(r) == 5 and r[4] for r in rows), "function records")
    byName = {r[0]: r for r in rows}
    _check("sin" in byName and byName["sin"][4] == "Trigonometry", "sin row")
    _check("+" in byName and byName["+"][4] == "Operators", "+ row")

    copy = _usdGenApp.PlaybackStatus.CopyPlaybackStatusJson
    reply = json.loads(copy("not json", 1.0))
    _check(reply.get("state") == "unavailable" and reply.get("ready") is False,
           "invalid selector reply %r" % reply)
    reply = json.loads(copy(json.dumps({"renderer": "GL", "roots": []}), 1.0))
    _check(reply.get("state") in ("unavailable", "pending") and "signature" in reply,
           "no-index reply %r" % reply)

    if any(name == "pxr" or name.startswith("pxr.") for name in sys.modules):
        _fail("the bindings pulled in pxr")
    print("PASS: ExprTools and PlaybackStatus bindings")


if __name__ == "__main__":
    main()
