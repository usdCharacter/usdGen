// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenScales' registration: the ScaleSet type first (the op ports name
// it), then ScaleGrow and ScaleJitter. CPU only: no kernels register.
#include "usdGen/api/ext/registrar.h"
#include "usdGenScales/export.h"
#include "usdGenScales/ops/scaleGrow.h"
#include "usdGenScales/ops/scaleJitter.h"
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
}
