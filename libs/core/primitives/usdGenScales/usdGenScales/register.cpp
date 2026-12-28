// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenScales' registration: ScaleSet type first (the op ports name it),
// then ScaleGrow, ScaleJitter, ScaleProfile, ScaleLay, ScaleStyle, and ScaleStamp.
#include "usdGen/api/ext/registrar.h"
#include "usdGenScales/export.h"
#include "usdGenScales/ops/scaleGrow.h"
#include "usdGenScales/ops/scaleJitter.h"
#include "usdGenScales/ops/scaleLay.h"
#include "usdGenScales/ops/scaleProfile.h"
#include "usdGenScales/ops/scaleStamp.h"
#include "usdGenScales/ops/scaleStyle.h"
#include "usdGenScales/types/scaleSet.h"

using namespace usdGen;

extern "C" USDGEN_SCALES_API void usdGenRegister_usdGenScales(UsdGenRegistrar &r);
extern "C" USDGEN_SCALES_API void usdGenRegister(UsdGenRegistrar &r);

extern "C" void usdGenRegister(UsdGenRegistrar &r)
{
    usdGenRegister_usdGenScales(r);
}

extern "C" void usdGenRegister_usdGenScales(UsdGenRegistrar &r)
{
    UsdGenRegisterScaleSet(r);
    UsdGenRegisterScaleGrowOp(r);
    UsdGenRegisterScaleJitterOp(r);
    UsdGenRegisterScaleProfileOp(r);
    UsdGenRegisterScaleLayOp(r);
    UsdGenRegisterScaleStyleOp(r);
    UsdGenRegisterScaleStampOp(r);
}
