// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenFeatherStyle: feather-aware styling operator (barb clumping/ribbons,
// ruffle, fray, downy fluff, along-rachis arch/twist/cupping, per-feather
// rigid pitch/yaw/roll/scale jitter).
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenFeathers/export.h"

namespace usdGen {
class UsdGenRegistrar;
USDGEN_FEATHERS_API UsdGenOpId UsdGenRegisterFeatherStyleOp(UsdGenRegistrar &r);
}  // namespace usdGen
