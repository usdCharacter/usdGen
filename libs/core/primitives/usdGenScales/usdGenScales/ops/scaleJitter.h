// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// ScaleJitter: styler ScaleSet -> ScaleSet.
//   rotateJitter (degrees about the scale's normal, Capture), sizeJitter (0..1, Value).
// Per-scale draws on (seed, id). Capture turns the orientations (Frame
// channels only change through an owning capture); Evaluate scales the
// sizes and carries the positions.
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenScales/export.h"

namespace usdGen {

class UsdGenRegistrar;

/// "UsdGenScaleJitter".
USDGEN_SCALES_API UsdGenOpId UsdGenRegisterScaleJitterOp(UsdGenRegistrar &r);

}  // namespace usdGen
