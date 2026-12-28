// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// Interned plane and vocabulary tokens for usdGenFeathers.
// Interned once in usdGenRegister_usdGenFeathers before registries freeze.
#pragma once
#include "usdGenFeathers/export.h"
#include "usdGen/api/token.h"

namespace usdGen {

struct UsdGenFeatherTokenTable {
    // Feather extra planes on UsdGenCurveSet:
    //   featherId          (uniform int)   - parent feather index
    //   featherPart        (uniform int)   - 0=rachis, 1=left barb, 2=right barb, 3=downy barb
    //   featherLayer       (uniform int)   - imbrication layer rank (0 = bottom)
    //   featherRachisT     (uniform float) - attachment coordinate along rachis [0, 1]
    //   featherSide        (uniform float) - -1 left, 0 rachis, +1 right
    //   featherUV          (vertex float2) - (u_vane [0..1], v_rachis [0..1])
    //   displayColor       (vertex float3) - stamped linear RGB color
    //   featherIridescence (vertex float)  - structural iridescence weight [0..1]
    //   featherRoughness   (vertex float)  - surface roughness [0.05..1]
    UsdGenToken featherId;
    UsdGenToken featherPart;
    UsdGenToken featherLayer;
    UsdGenToken featherRachisT;
    UsdGenToken featherSide;
    UsdGenToken featherUV;
    UsdGenToken displayColor;
    UsdGenToken featherIridescence;
    UsdGenToken featherRoughness;
    // Map relationship names
    UsdGenToken lengthMap;
    UsdGenToken colorMap;
    UsdGenToken surfaceColorMap;
};

USDGEN_FEATHERS_API UsdGenFeatherTokenTable const &UsdGenFeatherTokens() noexcept;

}  // namespace usdGen
