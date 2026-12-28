// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenFeatherLay: laminates and imbricates feathers onto the bound surface
// without surface or feather-to-feather interpenetrations. Works on rachii-only
// curves or full feathers (rachii + barbs) grouped by featherId.
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenFeathers/export.h"

namespace usdGen {
class UsdGenRegistrar;
USDGEN_FEATHERS_API UsdGenOpId UsdGenRegisterFeatherLayOp(UsdGenRegistrar &r);
}  // namespace usdGen
