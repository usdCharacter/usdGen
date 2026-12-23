// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// A description's operators run in the composed order of the prims under Ops,
// last to first. USD composes child names from the weakest opinion up, so a
// variant (or an inherit, or a reference) that only overrides one operator
// brings it to the front of the stack, whether or not its values win. The
// groom then cooks in an order nobody wrote, or not at all.
#ifndef USDGEN_USD_WALK_OPERATOR_ORDER_H
#define USDGEN_USD_WALK_OPERATOR_ORDER_H

#include "pxr/base/tf/token.h"
#include "pxr/usd/sdf/primSpec.h"
#include "pxr/usd/usd/prim.h"

#include <algorithm>
#include <string>
#include <vector>

namespace usdGenImaging {

/// Says so when the operators under `description`/Ops do not compose in the
/// order a layer defines them in and no layer reorders them. Empty when all
/// is as written.
inline std::string
UsdGenOperatorOrderWarning(PXR_NS::UsdPrim const &description)
{
    using Names = std::vector<std::string>;
    auto const list = [](Names const &names, char const *quote) {
        std::string text;
        for (std::string const &name : names) text += (text.empty() ? "" : ", ") + (quote + name + quote);
        return text;
    };
    std::string found;
    auto const visit = [&](auto const &self, PXR_NS::UsdPrim const &parent) -> void {
        Names composed;
        for (PXR_NS::UsdPrim const &child : parent.GetChildren()) {
            composed.push_back(child.GetName().GetString());
            self(self, child);
        }
        if (composed.size() < 2 || !found.empty()) return;
        PXR_NS::SdfPrimSpecHandleVector const specs = parent.GetPrimStack();
        for (PXR_NS::SdfPrimSpecHandle const &spec : specs)
            if (spec->HasNameChildrenOrder()) return;   // somebody chose this order
        for (PXR_NS::SdfPrimSpecHandle const &spec : specs) {
            Names written;
            for (PXR_NS::SdfPrimSpecHandle const &child : spec->GetNameChildren())
                if (child->GetSpecifier() == PXR_NS::SdfSpecifierDef &&
                    std::find(composed.begin(), composed.end(), child->GetName()) != composed.end())
                    written.push_back(child->GetName());
            // The same prims as composed, and everything else where it is.
            Names now, wanted = composed;
            for (std::string &name : wanted) {
                if (std::find(written.begin(), written.end(), name) == written.end()) continue;
                now.push_back(name);
                name = written[now.size() - 1];
            }
            if (now == written) continue;
            std::string const path = "<" + parent.GetPath().GetString() + ">";
            found = path + ": the operators are written as " + list(written, "") + " but compose as " +
                list(now, "") + ", and they run in that order, last to first. A variant, inherit or "
                "reference that names an operator moves it to the front. Unless that is meant, author "
                "on " + path + ": reorder nameChildren = [" + list(wanted, "\"") + "]";
            return;
        }
    };
    if (PXR_NS::UsdPrim const ops = description.GetChild(PXR_NS::TfToken("Ops"))) visit(visit, ops);
    return found;
}

} // namespace usdGenImaging

#endif // USDGEN_USD_WALK_OPERATOR_ORDER_H
