// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// ScaleGrow: generator RootSet -> ScaleSet, one scale per root.
//   size (float, 0.01, Value, expression-admissible), sizeRandom (0..1, Value),
//   tilt (degrees about the root tangent, Capture), prototypeCount (>= 1, Capture).
// Capture fixes the topology, ids, orientation (frame then tilt), prototype
// and passthroughs; Evaluate writes positions and
// size * (1 + sizeRandom * draw(seed, id)) per chunk.
#pragma once
#include "usdGen/api/ids.h"
#include "usdGenScales/export.h"

namespace usdGen {

class UsdGenRegistrar;

/// "UsdGenScaleGrow".
USDGEN_SCALES_API UsdGenOpId UsdGenRegisterScaleGrowOp(UsdGenRegistrar &r);

}  // namespace usdGen
