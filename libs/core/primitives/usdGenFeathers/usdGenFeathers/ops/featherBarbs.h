// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenFeatherBarbs: generates and scatters pennaceous and downy barbs along
// incoming rachis curves (CurveSet -> CurveSet), with vane silhouette profiles,
// asymmetry, barb angle ramps, cupping, barbule splits, and featherUV coordinates.
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenFeathers/export.h"

namespace usdGen {
class UsdGenRegistrar;
USDGEN_FEATHERS_API UsdGenOpId UsdGenRegisterFeatherBarbsOp(UsdGenRegistrar &r);
}  // namespace usdGen
