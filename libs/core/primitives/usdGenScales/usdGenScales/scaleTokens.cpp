// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenScales/scaleTokens.h"
#include "usdGen/api/ext/tokenScope.h"
#include <atomic>

namespace usdGen {

namespace {
std::atomic<UsdGenScaleTokenTable const *> gScaleTokens{nullptr};
}

UsdGenScaleTokenTable const &UsdGenScaleTokens() noexcept
{
    if (UsdGenScaleTokenTable const *t = gScaleTokens.load(std::memory_order_acquire)) return *t;
    UsdGenScaleTokenTable *fresh = new UsdGenScaleTokenTable;
    {
        UsdGenCompileTokenScope scope;
        fresh->displayColor = UsdGenInternToken("displayColor");
        fresh->scaleLayer = UsdGenInternToken("scaleLayer");
        fresh->scaleFlowT = UsdGenInternToken("scaleFlowT");
        fresh->scaleRoughness = UsdGenInternToken("scaleRoughness");
        fresh->scaleIridescence = UsdGenInternToken("scaleIridescence");
        fresh->scaleMetallic = UsdGenInternToken("scaleMetallic");
        fresh->scaleWear = UsdGenInternToken("scaleWear");
        fresh->scalePattern = UsdGenInternToken("scalePattern");
        fresh->scaleRootUV = UsdGenInternToken("scaleRootUV");
        fresh->relSizeMap = UsdGenInternToken("usdGen:sizeMap");
        fresh->relPrototypeMap = UsdGenInternToken("usdGen:prototypeMap");
        fresh->relSurfaceColorMap = UsdGenInternToken("usdGen:surfaceColorMap");
        fresh->relColorMap = UsdGenInternToken("usdGen:colorMap");
    }
    UsdGenScaleTokenTable const *expected = nullptr;
    if (!gScaleTokens.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
        delete fresh;
        return *expected;
    }
    return *fresh;
}

}  // namespace usdGen
