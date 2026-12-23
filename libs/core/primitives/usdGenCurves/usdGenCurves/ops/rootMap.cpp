// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenCurves/ops/rootMap.h"
#include "usdGenCurves/ops/opUtil.h"
#include "usdGenCurves/ops/strandUtil.h"
#include "usdGenCurves/types/curveTokens.h"
#include "usdGenSurface/imagePayload.h"
#include "usdGenSurface/maps/mapInput.h"
#include "usdGenSurface/maps/ptexMap.h"
#include "usdGenSurface/surfaceInput.h"
#include "usdGenExpr/exprInput.h"
#include "usdGenExpr/expressions/valueShape.h"
#include "usdGen/api/engineTokens.h"
#include "usdGen/api/value.h"

#include "usdGenMath/math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

namespace usdGen {

namespace {

using Domain = expr::Domain;

/// The surface every operator of the description roots on (ADR R15), which is
/// what ptex() needs to place a strand root on a face.
UsdGenPoolVector<UsdGenNodeKey> RootSurfaces(UsdGenGraphSpec const &desc)
{
    for (UsdGenOpNode const &node : desc.nodes)
        if (!node.surfaces.empty()) return node.surfaces;
    return {};
}

void SetParam(UsdGenMapData *map, UsdGenToken const &name, UsdGenValue value)
{
    for (UsdGenParamValue &param : map->params) {
        if (param.name == name) {
            param.value = std::move(value);
            return;
        }
    }
    map->params.push_back({name, std::move(value), false});
}

void EraseParam(UsdGenMapData *map, char const *name)
{
    map->params.erase(std::remove_if(map->params.begin(), map->params.end(),
                                     [&](UsdGenParamValue const &p) { return p.name == name; }),
                      map->params.end());
}

/// A token parameter's text, or empty.
std::string ParamText(UsdGenMapInputView const &map, char const *name)
{
    for (UsdGenParamValue const &param : map.params)
        if (param.name == name && param.value.IsHolding<UsdGenToken>())
            return param.value.UncheckedGet<UsdGenToken>().GetString();
    return {};
}

/// The surface's uv set at every strand root's place on its own rest face.
/// `found` is 0 for a root that names no face. False when the surface has no
/// uv set that fits its topology.
bool RootSurfaceUvs(UsdGenGraphSpec const &desc, UsdGenSurfaceInputView const &surface,
                    UsdGenCurveSetView const &strands, std::vector<UsdGenVec2f> *uvs,
                    std::vector<uint8_t> *found)
{
    size_t const curves = strands.totalCurves;
    uvs->assign(curves, UsdGenVec2f(0.0f));
    found->assign(curves, 0);
    UsdGenSpan<const int> const counts = surface.faceVertexCounts, corners = surface.faceVertexIndices;
    UsdGenSpan<const UsdGenVec3f> const points =
        surface.restPoints.empty() ? surface.points : surface.restPoints;
    UsdGenSpan<const UsdGenVec2f> const uv = surface.uv;
    bool const perPoint = uv.size() == points.size();
    if (uv.empty() || (!perPoint && uv.size() != corners.size())) return false;
    std::vector<size_t> start(counts.size() + 1, 0);
    for (size_t f = 0; f < counts.size(); ++f) start[f + 1] = start[f] + size_t(std::max(0, counts[f]));
    if (start.back() != corners.size() ||
        std::any_of(corners.begin(), corners.end(),
                    [&](int p) { return p < 0 || size_t(p) >= points.size(); }))
        return false;
    auto at = [&](size_t corner) { return uv[perPoint ? size_t(corners[corner]) : corner]; };

    // A limit-surface Scatter already stores the place, as rootUV on the quad.
    // Every other root is projected onto its face.
    bool limitUv = false;
    for (UsdGenOpNode const &node : desc.nodes)
        limitUv = limitUv || UsdGenNodeEmitsLimitSurfaceUv(desc, node);
    limitUv = limitUv && strands.rootUV.size() == curves;
    std::vector<uint32_t> spans;   // spans[c] is strand c's root CV
    std::string ignored;
    if (!opUtil::CurveSpans(strands, &spans, &ignored)) return false;
    for (size_t c = 0; c < curves; ++c) {
        int const face = strands.rootPrim[c];
        if (face < 0 || size_t(face) >= counts.size()) continue;
        size_t const first = start[size_t(face)], end = start[size_t(face) + 1];
        if (limitUv && end - first == 4) {
            float const u = strands.rootUV[c][0], v = strands.rootUV[c][1];
            (*uvs)[c] = (at(first) * (1.0f - u) + at(first + 1) * u) * (1.0f - v) +
                        (at(first + 3) * (1.0f - u) + at(first + 2) * u) * v;
            (*found)[c] = 1;
            continue;
        }
        if (spans[c] >= strands.totalCvs) continue;
        UsdGenVec3d const root(opUtil::RestPoint(strands, spans[c]));
        double nearest = std::numeric_limits<double>::max();
        for (size_t k = first + 1; k + 1 < end; ++k) {
            UsdGenVec3d const p0(points[size_t(corners[first])]), p1(points[size_t(corners[k])]),
                p2(points[size_t(corners[k + 1])]);
            UsdGenVec3d const w = strand::ClosestBary(root, p0, p1, p2);
            double const distance = (p0 * w[0] + p1 * w[1] + p2 * w[2] - root).GetLengthSq();
            if (!(distance < nearest)) continue;
            nearest = distance;
            (*uvs)[c] = at(first) * w[0] + at(k) * w[1] + at(k + 1) * w[2];
            (*found)[c] = 1;
        }
    }
    return true;
}

} // namespace

UsdGenOpNode UsdGenRootedNode(UsdGenGraphSpec const &desc)
{
    UsdGenOpNode node;
    node.key = desc.description;
    // No op type: only the node's bindings are evaluated.
    node.surfaces = RootSurfaces(desc);
    return node;
}

bool UsdGenEvaluateRooted(UsdGenCpuParameters *parameters, UsdGenGraphSpec const &desc,
                          UsdGenOpNode const &node, UsdGenCurveSetView const &strands,
                          double frame, std::string *message)
{
    double const rate = desc.timeCodesPerSecond;
    double const seconds = std::isfinite(rate) && rate > 0.0 ? frame / rate : frame;
    std::vector<std::string> diagnostics;
    bool changed = false;
    bool const ok = parameters->Evaluate(desc, node, strands, frame, seconds, 0,
                                         &changed, &diagnostics);
    for (std::string &warning : parameters->TakeWarnings())
        diagnostics.push_back(std::move(warning));
    message->clear();
    for (std::string const &text : diagnostics) {
        if (!message->empty()) *message += "; ";
        *message += text;
    }
    return ok;
}

bool UsdGenRootMap::Read(UsdGenGraphSpec const &desc, UsdGenNodeKey key, unsigned channels,
                         UsdGenCurveSetView const &strands, double frame, std::string *message)
{
    message->clear();
    _values.clear();
    _components = 1;
    UsdGenInputRecord const *const record = UsdGenFindMapInput(desc, key);
    if (!record) {
        *message = desc.Label(key) + " is not a map prim";
        return false;
    }
    UsdGenMapInputView const map = UsdGenMapInputView::Of(*record);
    if (UsdGenMapHas(map, kUsdGenTypeMapImage)) return ReadImage(desc, map, channels, strands, message);
    if (!UsdGenMapHas(map, kUsdGenTypeMapExprSampleable)) {
        *message = desc.Label(key) + " is a " + map.type.GetString() +
            "; only a UsdGenImageMap, UsdGenPtexMap or UsdGenPaintMap can be read at the strands";
        return false;
    }
    // The first three texture channels as they are stored. A painted map, and a
    // texture with fewer channels, hold the one value an operator reads.
    bool colour = channels == 3 && UsdGenMapHas(map, kUsdGenTypeMapPtex);
    if (colour) {
        std::shared_ptr<const UsdGenPtexTexture> const texture = UsdGenPtexTexture::Open(
            std::string(map.resolvedAssetPath), UsdGenPtexMapOptions(), nullptr);
        colour = texture && texture->NumChannels() >= 3;
    }
    unsigned const components = colour ? 3u : 1u;

    // ptex("map") in a world of its own: the description's surfaces and
    // placement, and a copy of the map the expression's input targets.
    _world.description = desc.description;
    _world.labels = desc.labels;
    _world.xformMatrix = desc.xformMatrix;
    _world.timeCodesPerSecond = desc.timeCodesPerSecond;
    UsdGenSpan<const UsdGenInputRecord> const surfaces = UsdGenSurfaceInputs(desc);
    _world.inputs.assign(surfaces.begin(), surfaces.end());
    UsdGenCurveTokenTable const &tokens = UsdGenCurveTokens();
    expr::ValueShape const floatShape = expr::ValueShapeFromNativeType(UsdGenTokens().float_);
    UsdGenOpNode node = UsdGenRootedNode(desc);
    for (unsigned k = 0; k < components; ++k) {
        UsdGenMapData copy;
        UsdGenCopyMapData(map, &copy);
        UsdGenNodeKey const copyKey = _world.DeriveKey(key, tokens.previewChannels[k]);
        if (colour) {
            SetParam(&copy, tokens.mapChannel, UsdGenValue(tokens.rgbChannels[k]));
            SetParam(&copy, tokens.mapFirstChannel, UsdGenValue(0));
            SetParam(&copy, tokens.mapChannelCount, UsdGenValue(3));
            EraseParam(&copy, "map:scale");
            EraseParam(&copy, "map:offset");
            EraseParam(&copy, "map:clamp");
        }
        UsdGenExpressionData expression;
        expression.source = "ptex(\"map\")";
        expression.inputs.push_back({tokens.map, {copyKey}, {}, {copyKey}});
        expression.outputs.push_back({UsdGenTokens().result, UsdGenTokens().float_, floatShape});
        UsdGenParamBinding binding;
        binding.expression = copyKey;
        binding.output = UsdGenTokens().result;
        binding.nativeType = UsdGenTokens().float_;
        binding.destination = tokens.previewChannels[k];
        binding.destinationShape = floatShape;
        binding.domain = Domain::Primitive;
        binding.literal = UsdGenValue(0.0f);
        node.expressionBindings.push_back(std::move(binding));
        _world.inputs.push_back(UsdGenMapRecord(copy, copyKey, map.paintSurface, UsdGenText()));
        _world.inputs.push_back(UsdGenExpressionRecord(expression, copyKey, UsdGenText()));
    }
    _world.SortInputs();
    if (!UsdGenEvaluateRooted(&_parameters, _world, node, strands, frame, message)) return false;
    size_t const curves = strands.totalCurves;
    _values.assign(curves * components, 0.0);
    for (unsigned k = 0; k < components; ++k) {
        UsdGenExpressionValue const *const value = _parameters.Find(tokens.previewChannels[k]);
        if (!value || value->count != curves) {
            *message = desc.Label(key) + " produced no value per strand";
            return false;
        }
        for (size_t c = 0; c < curves; ++c) _values[c * components + k] = value->values[c];
    }
    _components = components;
    return true;
}

bool UsdGenRootMap::ReadImage(UsdGenGraphSpec const &desc, UsdGenMapInputView const &map,
                              unsigned wanted, UsdGenCurveSetView const &strands,
                              std::string *message)
{
    size_t const curves = strands.totalCurves;
    UsdGenPoolVector<UsdGenNodeKey> const surfaces = RootSurfaces(desc);
    UsdGenInputRecord const *const surface =
        surfaces.empty() ? nullptr : UsdGenFindSurfaceInput(desc, surfaces.front());
    if (!surface || strands.rootPrim.size() != curves) {
        *message = desc.Label(map.key) + " needs strands rooted on a usdGen:surface mesh";
        return false;
    }
    UsdGenMapOptions options;
    UsdGenParseMapOptions(map, &options, nullptr);

    // An image that cannot be read is not a broken groom: as with ptex(), every
    // strand reads usdGen:map:default, and the reason is reported.
    std::vector<UsdGenVec2f> uvs;
    std::vector<uint8_t> found;
    if (!RootSurfaceUvs(desc, UsdGenSurfaceInputView::Of(*surface), strands, &uvs, &found))
        *message = desc.Label(surface->key) + " has no usable uv set";
    else if (map.resolvedAssetPath.empty())
        *message = "the map has no usdGen:map:file";
    else if (!map.imagePayload || !map.imagePayload->IsValid())
        *message = "cannot read " + std::string(map.resolvedAssetPath);
    if (!message->empty()) {
        *message = desc.Label(map.key) + ": " + *message + "; using usdGen:map:default";
        _values.assign(curves, options.fallback);
        return true;
    }

    // Three channels are read as they are; one is the value an operator reads.
    UsdGenImagePayload const &image = *map.imagePayload;
    unsigned const channels = wanted == 3 && image.Channels() >= 3 ? 3u : 1u;
    std::string const wrap = ParamText(map, "map:wrap");
    UsdGenImageSampleOptions sample[3];
    for (UsdGenImageSampleOptions &s : sample) {
        s.filter = options.filter == "nearest" ? UsdGenImageFilter::Nearest : UsdGenImageFilter::Bilinear;
        s.wrap = wrap == "repeat" ? UsdGenImageWrap::Repeat
            : wrap == "mirror" ? UsdGenImageWrap::Mirror
            : wrap == "black" ? UsdGenImageWrap::Black : UsdGenImageWrap::Clamp;
        s.clampOutput = false;
    }
    sample[1].channel = UsdGenImageChannel::G;
    sample[2].channel = UsdGenImageChannel::B;
    if (channels == 1) {
        // A grey image asked for as a colour is its first channel.
        std::string const channel =
            wanted == 3 && options.channel == "rgb" ? "r" : options.channel;
        UsdGenImageSampleOptions &s = sample[0];
        s.channel = channel == "g" ? UsdGenImageChannel::G : channel == "b" ? UsdGenImageChannel::B
            : channel == "a" ? UsdGenImageChannel::A
            : channel == "luminance" ? UsdGenImageChannel::Luminance : UsdGenImageChannel::R;
        s.scale = float(options.scale);
        s.offset = float(options.offset);
        s.clampOutput = options.clamp && options.clampLo < options.clampHi;
        s.outputMin = float(options.clampLo);
        s.outputMax = float(options.clampHi);
        std::string error;
        if (channel == "rgb") error = "three channels cannot make one value";
        else ValidateUsdGenImageSampleOptions(image, s, &error);
        if (!error.empty()) {
            *message = desc.Label(map.key) + ": usdGen:map:channel \"" + channel + "\": " + error;
            return false;
        }
    }
    _values.assign(curves * channels, options.fallback);
    size_t misses = 0;
    for (size_t c = 0; c < curves; ++c) {
        if (!found[c]) { ++misses; continue; }
        for (unsigned k = 0; k < channels; ++k)
            _values[c * channels + k] =
                UsdGenImageSampler::Sample(image, uvs[c][0], uvs[c][1], sample[k]);
    }
    if (misses)
        *message = desc.Label(map.key) + ": " + std::to_string(misses) + " of " + std::to_string(curves) +
            " strand roots name no face of " + desc.Label(surface->key) + "; they read usdGen:map:default";
    _components = channels;
    return true;
}

uint64_t UsdGenRootMapSurfaceDigest::Digest(UsdGenSurfaceInputView const &surface)
{
    opUtil::Digest d;
    // A surface without rest points is its own rest.
    d.Mix(_points.Digest(surface.data,
                         surface.restPoints.empty() ? surface.points : surface.restPoints));
    d.Mix(_counts.Digest(surface.data, surface.faceVertexCounts));
    d.Mix(_corners.Digest(surface.data, surface.faceVertexIndices));
    d.Mix(_uv.Digest(surface.data, surface.uv));
    return d.h;
}

} // namespace usdGen
