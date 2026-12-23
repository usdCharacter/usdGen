// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// A map prim read once at every strand root, on the rest surface: a
// UsdGenPtexMap or UsdGenPaintMap exactly as ptex() reads it, through a private
// one-line `ptex("map")` expression, and a UsdGenImageMap at the surface's uv
// under the root. The value preview, the look's colour map and the operators
// that take a map as a relationship read it here.
#pragma once

#include "usdGenExpr/cpuParameters.h"
#include "usdGenCurves/types/curveSet.h"
#include "usdGen/api/graphSpec.h"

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

} // namespace usdGen
