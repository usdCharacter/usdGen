// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// Lock-free token table for usdGenScales dynamic channels and map relationships.
#pragma once
#include "usdGen/api/token.h"
#include "usdGenScales/export.h"

namespace usdGen {

struct UsdGenScaleTokenTable {
    UsdGenToken displayColor;
    UsdGenToken scaleLayer;
    UsdGenToken scaleFlowT;
    UsdGenToken scaleRoughness;
    UsdGenToken scaleIridescence;
    UsdGenToken scaleMetallic;
    UsdGenToken scaleWear;
    UsdGenToken scalePattern;
    UsdGenToken scaleRootUV;
    UsdGenToken relSizeMap;
    UsdGenToken relPrototypeMap;
    UsdGenToken relSurfaceColorMap;
    UsdGenToken relColorMap;
};

USDGEN_SCALES_API UsdGenScaleTokenTable const &UsdGenScaleTokens() noexcept;

}  // namespace usdGen
