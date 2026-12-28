// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenScales/export.h"

namespace usdGen {
class UsdGenRegistrar;
USDGEN_SCALES_API UsdGenOpId UsdGenRegisterScaleProfileOp(UsdGenRegistrar &r);
}  // namespace usdGen
