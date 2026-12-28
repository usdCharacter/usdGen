// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenFeatherRachis: generates central feather shafts (rachii) from scattered
// surface roots (RootSet -> CurveSet), with along-rachis arch, tip curve, twist,
// width taper profile, lift/azimuth controls, and optional lengthMap.
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenFeathers/export.h"

namespace usdGen {
class UsdGenRegistrar;
USDGEN_FEATHERS_API UsdGenOpId UsdGenRegisterFeatherRachisOp(UsdGenRegistrar &r);
}  // namespace usdGen
