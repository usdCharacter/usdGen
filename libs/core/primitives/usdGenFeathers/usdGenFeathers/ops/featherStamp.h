// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenFeatherStamp: stamps image textures (feather-local featherUV and/or
// body surface rootUV) or generates procedural feather patterns (gradient,
// barred, ocellated, scalloped, mottled, striped) into per-CV displayColor,
// featherIridescence, and featherRoughness primvars.
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenFeathers/export.h"

namespace usdGen {
class UsdGenRegistrar;
USDGEN_FEATHERS_API UsdGenOpId UsdGenRegisterFeatherStampOp(UsdGenRegistrar &r);
}  // namespace usdGen
