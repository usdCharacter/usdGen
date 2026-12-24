// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// A map prim read once at every strand root, on the rest surface: a
// UsdGenPtexMap or UsdGenPaintMap exactly as ptex() reads it, through a private
// one-line `ptex("map")` expression, and a UsdGenImageMap at the surface's uv
// under the root. The value preview, the look's colour map and the operators
// that take a map as a relationship read it here.
#pragma once

#include "usdGenExpr/cpuParameters.h"
#include "usdGenSurface/surfaceInput.h"
#include "usdGenCurves/ops/opUtil.h"
#include "usdGenCurves/types/curveSet.h"
#include "usdGen/api/graphSpec.h"

#include <cstdint>
#include <string>
#include <vector>

namespace usdGen {

/// An operator-less node rooted on the description's surface: what an
/// expression is evaluated for when no operator owns it.
UsdGenOpNode UsdGenRootedNode(UsdGenGraphSpec const &desc);

/// Evaluates `node`'s expressions over `strands` at `frame`. *message gets what
/// was reported, whether or not it succeeded.
bool UsdGenEvaluateRooted(UsdGenCpuParameters *parameters, UsdGenGraphSpec const &desc,
                          UsdGenOpNode const &node, UsdGenCurveSetView const &strands,
                          double frame, std::string *message);

class UsdGenRootMap
{
public:
    /// Reads `map`, an input of `desc`. With `channels` 3 a texture that has
    /// three gives them as they are stored; otherwise the map gives the one
    /// value an operator reads (usdGen:map:channel, scale, offset and clamp).
    /// A map that cannot be sampled gives usdGen:map:default. False when there
    /// is nothing to give. *message says why, or what else is worth saying.
    bool Read(UsdGenGraphSpec const &desc, UsdGenNodeKey map, unsigned channels,
              UsdGenCurveSetView const &strands, double frame, std::string *message);

    unsigned Components() const { return _components; }      // per strand, 1 or 3
    std::vector<double> const &Values() const { return _values; }

private:
    bool ReadImage(UsdGenGraphSpec const &desc, UsdGenMapInputView const &map, unsigned channels,
                   UsdGenCurveSetView const &strands, std::string *message);

    UsdGenCpuParameters _parameters;
    UsdGenGraphSpec _world;            // what the private expression sees
    std::vector<double> _values;
    unsigned _components = 1;
};

/// Digest of what decides where on a map each strand root reads: the surface's
/// rest mesh and its uv set. An operator that keeps the samples it captured
/// digests this and not the surface's generation, which follows the pose, so
/// it does not read its map again on every frame.
class UsdGenRootMapSurfaceDigest
{
public:
    uint64_t Digest(UsdGenSurfaceInputView const &surface);

private:
    opUtil::ContentDigestCache<UsdGenVec3f> _points;
    opUtil::ContentDigestCache<int> _counts, _corners;
    opUtil::ContentDigestCache<UsdGenVec2f> _uv;
};

} // namespace usdGen
