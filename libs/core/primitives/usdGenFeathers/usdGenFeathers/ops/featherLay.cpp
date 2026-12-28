// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenFeathers/ops/featherLay.h"
#include "usdGenFeathers/featherMath.h"
#include "usdGenFeathers/featherTokens.h"

#include "usdGen/api/diagnostics.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/opDef.h"
#include "usdGen/api/ext/registrar.h"
#include "usdGenCurves/types/curveSet.h"
#include "usdGenSurface/surfaceInput.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace usdGen {

namespace {

using namespace feathers;
using D = expr::Domain;

enum Param : UsdGenParamSlot {
    kInput,
    kSurface,
    kSeed,
    kEnabled,
    kMask,
    kLayAngle,
    kSurfaceOffset,
    kConformStrength,
    kFlowDirection,
    kAlignToFlow,
    kOverlapOrder,
    kVaneFootprintWidth,
    kLayerThickness,
    kIterations,
    kPreserveLength,
    kCount
};

constexpr char const *kOverlapOrders[] = {"upstreamOver", "downstreamOver", "byId"};
constexpr char const *kTokens[] = {"upstreamOver", "downstreamOver", "byId"};
enum Tok : uint32_t { kTokUpstreamOver, kTokDownstreamOver, kTokById };

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kIntGroom{expr::ScalarType::Int32, 1, "int", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatAll{expr::ScalarType::Float32, 1, "float", D::All};
constexpr UsdGenExprAdmission kVec3Groom{expr::ScalarType::Float32, 3, "vector3f", D::Groom};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"surface", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Value, true, kBoolGroom},
    {"mask", UsdGenParamClass::Value, true, kFloatAll},
    {"layAngle", UsdGenParamClass::Capture, true, kFloatGroom},
    {"surfaceOffset", UsdGenParamClass::Capture, true, kFloatGroom},
    {"conformStrength", UsdGenParamClass::Capture, true, kFloatGroom},
    {"flowDirection", UsdGenParamClass::Capture, true, kVec3Groom},
    {"alignToFlow", UsdGenParamClass::Capture, true, kFloatGroom},
    {"overlapOrder", UsdGenParamClass::Capture, true, {}, UsdGenSpan(kOverlapOrders)},
    {"vaneFootprintWidth", UsdGenParamClass::Capture, true, kFloatGroom},
    {"layerThickness", UsdGenParamClass::Capture, true, kFloatGroom},
    {"iterations", UsdGenParamClass::Capture, true, kIntGroom},
    {"preserveLength", UsdGenParamClass::Capture, true, kBoolGroom},
};

UsdGenPlaneDecl const kOutputs[] = {
    {"featherLayer", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Int, 1},
};

struct LayValues {
    float layAngle = 10.0f;
    float surfaceOffset = 0.002f;
    float conformStrength = 1.0f;
    UsdGenVec3f flowDirection{0.0f, 0.0f, 1.0f};
    float alignToFlow = 0.5f;
    UsdGenToken overlapOrder;
    float vaneFootprintWidth = 0.04f;
    float layerThickness = 0.0035f;
    int iterations = 4;
    bool preserveLength = true;
};

LayValues ReadValues(UsdGenParamView const *p, UsdGenOpRecord const &rec)
{
    LayValues v;
    v.overlapOrder = rec.Token(kTokUpstreamOver);
    if (p) {
        v.layAngle = float(p->GetDouble(kLayAngle, 10.0));
        v.surfaceOffset = float(p->GetDouble(kSurfaceOffset, 0.002));
        v.conformStrength = float(p->GetDouble(kConformStrength, 1.0));
        v.flowDirection = ReadVec3Param(p, kFlowDirection, UsdGenVec3f(0.0f, 0.0f, 1.0f));
        v.alignToFlow = float(p->GetDouble(kAlignToFlow, 0.5));
        v.overlapOrder = p->GetToken(kOverlapOrder, v.overlapOrder);
        v.vaneFootprintWidth = float(p->GetDouble(kVaneFootprintWidth, 0.04));
        v.layerThickness = float(p->GetDouble(kLayerThickness, 0.0035));
        v.iterations = p->GetInt(kIterations, 4);
        v.preserveLength = p->GetBool(kPreserveLength, true);
    }
    return v;
}

bool ValidateValues(LayValues const &v, UsdGenDiagnostics *diag)
{
    auto err = [&](char const *msg) {
        if (diag) diag->Error(msg);
        return false;
    };
    if (!std::isfinite(v.layAngle) || v.layAngle < 0.0f || v.layAngle > 89.0f)
        return err("UsdGenFeatherLay: usdGen:layAngle must be in [0, 89] degrees");
    if (!std::isfinite(v.surfaceOffset) || v.surfaceOffset < 0.0f)
        return err("UsdGenFeatherLay: usdGen:surfaceOffset must be >= 0");
    if (!std::isfinite(v.conformStrength) || v.conformStrength < 0.0f || v.conformStrength > 1.0f)
        return err("UsdGenFeatherLay: usdGen:conformStrength must be in [0, 1]");
    if (!std::isfinite(v.alignToFlow) || v.alignToFlow < 0.0f || v.alignToFlow > 1.0f)
        return err("UsdGenFeatherLay: usdGen:alignToFlow must be in [0, 1]");
    if (!std::isfinite(v.vaneFootprintWidth) || v.vaneFootprintWidth < 0.0f)
        return err("UsdGenFeatherLay: usdGen:vaneFootprintWidth must be >= 0");
    if (!std::isfinite(v.layerThickness) || v.layerThickness < 0.0f)
        return err("UsdGenFeatherLay: usdGen:layerThickness must be >= 0");
    if (v.iterations < 1 || v.iterations > 32)
        return err("UsdGenFeatherLay: usdGen:iterations must be in [1, 32]");
    return true;
}

struct FeatherUnit {
    int32_t featherId = 0;
    uint32_t rachisCurve = UINT32_MAX;
    std::vector<uint32_t> curves;
    UsdGenVec3f rootPos{0.0f, 0.0f, 0.0f};
    UsdGenVec3f surfN{0.0f, 1.0f, 0.0f};
    float rankKey = 0.0f;
    int32_t layer = 0;

    // Spine summary for fast feather-vs-feather overlap tests.
    std::vector<UsdGenVec3f> spinePts;
    std::vector<Frame3> spineFrames;
    std::vector<float> spineHalfWidth;
    UsdGenVec3f bmin{0.0f, 0.0f, 0.0f};
    UsdGenVec3f bmax{0.0f, 0.0f, 0.0f};
};

struct FeatherLayCapture final : public UsdGenCapture {
    std::vector<float> result;        // totalCvs * 3
    std::vector<int32_t> layer;       // totalCurves
    uint64_t upTopology = 0;
    uint64_t upValue = 0;
    uint32_t upCurves = 0;
    uint32_t upCvs = 0;

    std::unique_ptr<UsdGenCapture> Clone() const override
    {
        return std::make_unique<FeatherLayCapture>(*this);
    }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        UsdGenCurveSetView const up = UsdGenCurveSetView::Of(in);
        return up.topologyVersion == upTopology && up.valueVersion == upValue &&
               up.totalCurves == upCurves && up.totalCvs == upCvs;
    }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        result.clear();
        layer.clear();
        upTopology = upValue = 0;
        upCurves = upCvs = 0;
        return true;
    }
};

class FeatherLayOp final : public UsdGenOp {
public:
    explicit FeatherLayOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return ValidateValues(ReadValues(&params, Record()), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        LayValues const v = ReadValues(ctx.params, Record());
        Fnv64 d;
        d.Mix(uint64_t(ctx.seed));
        d.MixFloat(v.layAngle);
        d.MixFloat(v.surfaceOffset);
        d.MixFloat(v.conformStrength);
        d.MixVec3(v.flowDirection);
        d.MixFloat(v.alignToFlow);
        d.MixToken(v.overlapOrder);
        d.MixFloat(v.vaneFootprintWidth);
        d.MixFloat(v.layerThickness);
        d.Mix(uint64_t(v.iterations));
        d.Mix(uint64_t(v.preserveLength));
        d.Mix(ctx.upstreamGeneration);
        if (ctx.desc) {
            UsdGenSurfaceInputView const surf = UsdGenSurfaceAt(*ctx.desc, ctx.surface);
            if (!surf.points.empty() || !surf.restPoints.empty()) d.Mix(surf.surfaceGeneration);
        }
        return d.Epoch(0x464C6179010101ull);
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<FeatherLayCapture>();
    }

    uint32_t PlanesTouched() const override { return kPlanePoints; }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<FeatherLayCapture *>(out);
        LayValues const v = ReadValues(ctx.params, Record());
        if (!ValidateValues(v, diag)) return false;

        UsdGenCurveSetView const up = UsdGenCurveSetView::Of(in.Primary());
        cap.upTopology = up.topologyVersion;
        cap.upValue = up.valueVersion;
        cap.upCurves = up.totalCurves;
        cap.upCvs = up.totalCvs;

        uint32_t const nCurves = up.totalCurves;
        uint32_t const nCvs = up.totalCvs;
        cap.result.resize(size_t(nCvs) * 3);
        cap.layer.assign(nCurves, 0);
        if (nCurves == 0 || nCvs == 0) return true;

        // Copy initial CV positions.
        std::vector<UsdGenVec3f> pts(nCvs);
        for (uint32_t i = 0; i < nCvs; ++i)
            pts[i] = UsdGenVec3f(up.px[i], up.py[i], up.pz[i]);

        // Curve spans.
        bool const ragged = up.cvOffsets.size() == size_t(nCurves) + 1;
        uint32_t const uniformCvs = (!ragged && nCurves > 0) ? (nCvs / nCurves) : 0u;
        auto curveSpan = [&](uint32_t c, uint32_t &first, uint32_t &count) {
            first = ragged ? uint32_t(up.cvOffsets[c]) : c * uniformCvs;
            count = ragged ? (uint32_t(up.cvOffsets[c + 1]) - first) : uniformCvs;
        };

        // Build surface BVH if a bound surface is available.
        SurfaceBvh bvh;
        if (ctx.desc) {
            UsdGenSurfaceInputView const surf = UsdGenSurfaceAt(*ctx.desc, ctx.surface);
            bvh.Build(surf);
        }

        // Group curves into feathers by featherId (or one feather per curve when absent).
        UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
        UsdGenPlaneView pFid, pPart, pRachisT;
        bool const hasFid = up.FindPlane(ft.featherId, &pFid, nullptr) && pFid.i.size() == nCurves;
        bool const hasPart = up.FindPlane(ft.featherPart, &pPart, nullptr) && pPart.i.size() == nCurves;
        bool const hasRachisT = up.FindPlane(ft.featherRachisT, &pRachisT, nullptr) && pRachisT.f.size() == nCurves;

        std::unordered_map<int32_t, uint32_t> idToUnit;
        std::vector<FeatherUnit> units;
        units.reserve(hasFid ? std::min<size_t>(nCurves, 4096) : nCurves);

        for (uint32_t c = 0; c < nCurves; ++c) {
            int32_t const fid = hasFid ? pFid.i[c] : int32_t(c);
            int32_t const part = hasPart ? pPart.i[c] : kPartRachis;
            auto it = idToUnit.find(fid);
            uint32_t uIdx = 0;
            if (it == idToUnit.end()) {
                uIdx = uint32_t(units.size());
                idToUnit.emplace(fid, uIdx);
                FeatherUnit u;
                u.featherId = fid;
                units.push_back(std::move(u));
            } else {
                uIdx = it->second;
            }
            FeatherUnit &u = units[uIdx];
            u.curves.push_back(c);
            if (part == kPartRachis && u.rachisCurve == UINT32_MAX) u.rachisCurve = c;
        }
        for (FeatherUnit &u : units) {
            if (u.rachisCurve == UINT32_MAX && !u.curves.empty()) u.rachisCurve = u.curves.front();
        }

        UsdGenVec3f const flowDir = SafeNormalize(v.flowDirection, UsdGenVec3f(0.0f, 0.0f, 1.0f));
        float const layRad = v.layAngle * kDegToRad;
        float const sinLay = std::sin(layRad);
        float const cosLay = std::cos(layRad);

        // Helper: query local surface point & outward normal.
        auto surfaceQuery = [&](UsdGenVec3f const &p, UsdGenVec3f const &fallbackN) -> ClosestPointHit {
            if (!bvh.Empty()) {
                ClosestPointHit h = bvh.ClosestPoint(p);
                if (h.valid) return h;
            }
            ClosestPointHit h;
            h.normal = SafeNormalize(fallbackN, UsdGenVec3f(0.0f, 1.0f, 0.0f));
            h.point = p - h.normal * UsdGenDot(p, h.normal);
            h.signedDist = UsdGenDot(p - h.point, h.normal);
            h.valid = true;
            return h;
        };

        // Helper: rebuild a feather unit's spine frames, half-width envelope, and AABB.
        auto updateUnitEnvelope = [&](FeatherUnit &u) {
            uint32_t rFirst = 0, rCount = 0;
            curveSpan(u.rachisCurve, rFirst, rCount);
            u.spinePts.resize(rCount);
            u.spineFrames.resize(rCount);
            u.spineHalfWidth.assign(rCount, 0.0f);
            for (uint32_t i = 0; i < rCount; ++i) u.spinePts[i] = pts[rFirst + i];
            if (rCount >= 2) {
                ClosestPointHit const h0 = surfaceQuery(u.spinePts[0], u.surfN);
                u.surfN = h0.normal;
                u.spineFrames[0] = MakeOrthonormalFrame(u.spinePts[1] - u.spinePts[0], u.surfN);
                for (uint32_t i = 1; i < rCount; ++i) {
                    UsdGenVec3f const ti = (i + 1 < rCount) ? (u.spinePts[i + 1] - u.spinePts[i - 1])
                                                            : (u.spinePts[i] - u.spinePts[i - 1]);
                    ClosestPointHit const hi = surfaceQuery(u.spinePts[i], u.spineFrames[i - 1].N);
                    u.spineFrames[i] = MakeOrthonormalFrame(ti, hi.normal);
                }
            }
            bool const hasBarbs = u.curves.size() > 1;
            if (!hasBarbs) {
                // Rachis-only mode: assume smooth feather silhouette profile of width vaneFootprintWidth.
                for (uint32_t i = 0; i < rCount; ++i) {
                    float const t = rCount > 1 ? float(i) / float(rCount - 1) : 0.0f;
                    float const profile = std::sin(Clamp01(t) * kPi);
                    u.spineHalfWidth[i] = v.vaneFootprintWidth * (0.15f + 0.85f * std::pow(profile, 0.65f));
                }
            } else {
                // Full-feather mode: measure actual lateral reach of barbs along each spine station.
                for (uint32_t c : u.curves) {
                    if (c == u.rachisCurve) continue;
                    uint32_t bFirst = 0, bCount = 0;
                    curveSpan(c, bFirst, bCount);
                    if (bCount == 0) continue;
                    UsdGenVec3f const &tip = pts[bFirst + bCount - 1];
                    // Find nearest spine station.
                    uint32_t bestI = 0;
                    float bestD2 = std::numeric_limits<float>::max();
                    for (uint32_t i = 0; i < rCount; ++i) {
                        float const d2 = (tip - u.spinePts[i]).GetLengthSq();
                        if (d2 < bestD2) { bestD2 = d2; bestI = i; }
                    }
                    float const lat = std::fabs(UsdGenDot(tip - u.spinePts[bestI], u.spineFrames[bestI].B));
                    u.spineHalfWidth[bestI] = std::max(u.spineHalfWidth[bestI], lat);
                }
                // Fill any sparse spine station by neighbor max so vane envelope is watertight.
                for (uint32_t i = 1; i + 1 < rCount; ++i) {
                    u.spineHalfWidth[i] = std::max(
                        u.spineHalfWidth[i],
                        0.5f * (u.spineHalfWidth[i - 1] + u.spineHalfWidth[i + 1]));
                }
            }

            UsdGenVec3f mn(std::numeric_limits<float>::max());
            UsdGenVec3f mx(-std::numeric_limits<float>::max());
            float const pad = (hasBarbs ? 0.0f : v.vaneFootprintWidth) + v.layerThickness * 2.0f;
            for (uint32_t c : u.curves) {
                uint32_t f0 = 0, cnt = 0;
                curveSpan(c, f0, cnt);
                for (uint32_t i = 0; i < cnt; ++i) {
                    UsdGenVec3f const &p = pts[f0 + i];
                    for (int k = 0; k < 3; ++k) {
                        mn[k] = std::min(mn[k], p[k] - pad);
                        mx[k] = std::max(mx[k], p[k] + pad);
                    }
                }
            }
            u.bmin = mn;
            u.bmax = mx;
        };

        // ---- Step 1: Surface-conforming lay-down of every feather unit ----
        for (FeatherUnit &u : units) {
            uint32_t rFirst = 0, rCount = 0;
            curveSpan(u.rachisCurve, rFirst, rCount);
            if (rCount < 2) continue;

            UsdGenVec3f const origRoot = pts[rFirst];
            UsdGenVec3f const hintN = u.rachisCurve < up.rootN.size()
                ? up.rootN[u.rachisCurve] : UsdGenVec3f(0.0f, 1.0f, 0.0f);
            ClosestPointHit const rootHit = surfaceQuery(origRoot, hintN);
            u.surfN = rootHit.normal;
            u.rootPos = rootHit.point + u.surfN * v.surfaceOffset;

            // Capture original rachis frames & local barb coordinates before conforming.
            std::vector<UsdGenVec3f> oldRachis(rCount);
            std::vector<Frame3> oldFrames(rCount);
            std::vector<float> segLens(rCount - 1, 0.0f);
            for (uint32_t i = 0; i < rCount; ++i) oldRachis[i] = pts[rFirst + i];
            for (uint32_t i = 0; i + 1 < rCount; ++i)
                segLens[i] = (oldRachis[i + 1] - oldRachis[i]).GetLength();

            oldFrames[0] = MakeOrthonormalFrame(oldRachis[1] - oldRachis[0], u.surfN);
            for (uint32_t i = 1; i < rCount; ++i) {
                UsdGenVec3f const ti = (i + 1 < rCount) ? (oldRachis[i + 1] - oldRachis[i - 1])
                                                        : (oldRachis[i] - oldRachis[i - 1]);
                oldFrames[i] = TransportFrame(oldFrames[i - 1], ti);
            }

            // Determine target tangent heading on the surface at the root.
            UsdGenVec3f origHeading = oldRachis.back() - oldRachis.front();
            UsdGenVec3f projOrig = origHeading - u.surfN * UsdGenDot(origHeading, u.surfN);
            UsdGenVec3f projFlow = flowDir - u.surfN * UsdGenDot(flowDir, u.surfN);
            UsdGenVec3f fallbackT = u.rachisCurve < up.rootT.size()
                ? (up.rootT[u.rachisCurve] - u.surfN * UsdGenDot(up.rootT[u.rachisCurve], u.surfN))
                : UsdGenVec3f(0.0f, 0.0f, 1.0f);
            UsdGenVec3f headingOrig = SafeNormalize(projOrig, SafeNormalize(fallbackT, UsdGenVec3f(1.0f, 0.0f, 0.0f)));
            UsdGenVec3f headingFlow = SafeNormalize(projFlow, headingOrig);
            UsdGenVec3f heading = SafeNormalize(
                headingOrig * (1.0f - v.alignToFlow) + headingFlow * v.alignToFlow, headingFlow);

            // Helper: enforce clearance strictly along local normal (no horizontal snap-back at open borders).
            auto clampAboveSurface = [&](UsdGenVec3f &p, UsdGenVec3f const &hintN,
                                         float minH, float) {
                ClosestPointHit const h = surfaceQuery(p, hintN);
                float const dn = UsdGenDot(p - h.point, h.normal);
                if (dn < minH) {
                    p += h.normal * (minH - dn);
                }
            };

            // Compute conformed rachis by marching along the surface at elevation layAngle.
            std::vector<UsdGenVec3f> newRachis(rCount);
            newRachis[0] = origRoot + (u.rootPos - origRoot) * v.conformStrength;
            UsdGenVec3f curDir = heading;
            float cumArc = 0.0f;
            for (uint32_t i = 1; i < rCount; ++i) {
                float const segL = segLens[i - 1];
                cumArc += segL;
                // Advance tangent to local surface at target elevation angle.
                ClosestPointHit const prevHit = surfaceQuery(newRachis[i - 1], u.surfN);
                UsdGenVec3f const locN = prevHit.normal;
                UsdGenVec3f stepT = SafeNormalize(curDir - locN * UsdGenDot(curDir, locN), curDir);
                UsdGenVec3f const stepDir = SafeNormalize(stepT * cosLay + locN * sinLay, stepT);
                UsdGenVec3f candidate = newRachis[i - 1] + stepDir * segL;

                // Clamp against surface curvature so the feather hugs convex & concave meshes cleanly
                // without hooking backward past open trailing edges.
                float const targetHeight = v.surfaceOffset + cumArc * sinLay;
                float const edgeTol = std::max(segL * 0.45f, v.surfaceOffset * 3.0f);
                clampAboveSurface(candidate, locN, targetHeight, edgeTol);
                if (v.preserveLength && segL > 1e-7f) {
                    UsdGenVec3f const d = candidate - newRachis[i - 1];
                    float const dl = d.GetLength();
                    if (dl > 1e-7f) candidate = newRachis[i - 1] + d * (segL / dl);
                    clampAboveSurface(candidate, locN, v.surfaceOffset, edgeTol);
                }
                UsdGenVec3f const moved = candidate - newRachis[i - 1];
                if (moved.GetLengthSq() > 1e-10f) curDir = SafeNormalize(moved, stepT);

                // Blend between original rachis and conformed rachis by conformStrength.
                newRachis[i] = oldRachis[i] + (candidate - oldRachis[i]) * v.conformStrength;
                clampAboveSurface(newRachis[i], locN, v.surfaceOffset, edgeTol);
            }

            // Build new frames along conformed rachis.
            std::vector<Frame3> newFrames(rCount);
            ClosestPointHit const nh0 = surfaceQuery(newRachis[0], u.surfN);
            newFrames[0] = MakeOrthonormalFrame(newRachis[1] - newRachis[0], nh0.normal);
            for (uint32_t i = 1; i < rCount; ++i) {
                UsdGenVec3f const ti = (i + 1 < rCount) ? (newRachis[i + 1] - newRachis[i - 1])
                                                        : (newRachis[i] - newRachis[i - 1]);
                ClosestPointHit const nhi = surfaceQuery(newRachis[i], newFrames[i - 1].N);
                newFrames[i] = MakeOrthonormalFrame(ti, nhi.normal);
            }

            // Commit new rachis positions.
            for (uint32_t i = 0; i < rCount; ++i) pts[rFirst + i] = newRachis[i];

            // Transport barbs attached to this rachis continuously from oldFrames to newFrames.
            if (u.curves.size() > 1) {
                float const barbEdgeTol = std::max(v.surfaceOffset * 4.0f, 0.015f);
                for (uint32_t c : u.curves) {
                    if (c == u.rachisCurve) continue;
                    uint32_t bFirst = 0, bCount = 0;
                    curveSpan(c, bFirst, bCount);
                    if (bCount == 0) continue;
                    float fIdx = 0.0f;
                    if (hasRachisT) {
                        fIdx = Clamp01(pRachisT.f[c]) * float(rCount - 1);
                    } else {
                        UsdGenVec3f const bRoot = pts[bFirst];
                        uint32_t bestI = 0;
                        float bestD2 = std::numeric_limits<float>::max();
                        for (uint32_t i = 0; i < rCount; ++i) {
                            float const d2 = (bRoot - oldRachis[i]).GetLengthSq();
                            if (d2 < bestD2) { bestD2 = d2; bestI = i; }
                        }
                        fIdx = float(bestI);
                    }
                    uint32_t const i0 = std::min(rCount - 1, uint32_t(std::floor(fIdx)));
                    uint32_t const i1 = std::min(rCount - 1, i0 + 1);
                    float const alpha = Clamp01(fIdx - float(i0));
                    UsdGenVec3f const ro = oldRachis[i0] * (1.0f - alpha) + oldRachis[i1] * alpha;
                    UsdGenVec3f const rn = newRachis[i0] * (1.0f - alpha) + newRachis[i1] * alpha;
                    Frame3 const fo = MakeOrthonormalFrame(
                        oldFrames[i0].T * (1.0f - alpha) + oldFrames[i1].T * alpha,
                        oldFrames[i0].N * (1.0f - alpha) + oldFrames[i1].N * alpha);
                    Frame3 const fn = MakeOrthonormalFrame(
                        newFrames[i0].T * (1.0f - alpha) + newFrames[i1].T * alpha,
                        newFrames[i0].N * (1.0f - alpha) + newFrames[i1].N * alpha);
                    for (uint32_t i = 0; i < bCount; ++i) {
                        UsdGenVec3f const rel = pts[bFirst + i] - ro;
                        float const lt = UsdGenDot(rel, fo.T);
                        float const ln = UsdGenDot(rel, fo.N);
                        float const lb = UsdGenDot(rel, fo.B);
                        UsdGenVec3f np = rn + fn.T * lt + fn.N * ln + fn.B * lb;
                        clampAboveSurface(np, fn.N, v.surfaceOffset, barbEdgeTol);
                        pts[bFirst + i] = np;
                    }
                }
            }

            // Imbrication ordering key.
            if (v.overlapOrder == Record().Token(kTokUpstreamOver)) {
                // Smaller projection along flowDir = further upstream = HIGHER rank (sits OVER downstream).
                u.rankKey = -UsdGenDot(u.rootPos, flowDir);
            } else if (v.overlapOrder == Record().Token(kTokDownstreamOver)) {
                u.rankKey = UsdGenDot(u.rootPos, flowDir);
            } else {
                u.rankKey = float(u.featherId);
            }
            updateUnitEnvelope(u);
        }

        // ---- Step 2: Sort feathers bottom-to-top by imbrication rank ----
        std::vector<uint32_t> order(units.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (units[a].rankKey != units[b].rankKey) return units[a].rankKey < units[b].rankKey;
            return units[a].featherId < units[b].featherId;
        });

        auto boxesOverlap = [](UsdGenVec3f const &aMin, UsdGenVec3f const &aMax,
                               UsdGenVec3f const &bMin, UsdGenVec3f const &bMax) noexcept {
            return aMin[0] <= bMax[0] && aMax[0] >= bMin[0] &&
                   aMin[1] <= bMax[1] && aMax[1] >= bMin[1] &&
                   aMin[2] <= bMax[2] && aMax[2] >= bMin[2];
        };

        // Project point P onto a lower feather unit `lo`'s vane envelope.
        // Sets `outOverlap = true` whenever P falls inside `lo`'s shingle footprint
        // within vertical proximity; sets `outLift > 0` when P penetrates below `thickness`.
        auto checkVaneOverlap = [&](UsdGenVec3f const &p, FeatherUnit const &lo,
                                    float thickness, float &outLift) -> bool {
            outLift = 0.0f;
            size_t const m = lo.spinePts.size();
            if (m < 2) return false;
            // Find closest point on lo's rachis polyline.
            float bestD2 = std::numeric_limits<float>::max();
            UsdGenVec3f bestQ = lo.spinePts[0];
            Frame3 bestF = lo.spineFrames[0];
            float bestHalfW = lo.spineHalfWidth[0];
            bool insideSpan = false;
            for (size_t i = 0; i + 1 < m; ++i) {
                UsdGenVec3f const &a = lo.spinePts[i];
                UsdGenVec3f const &b = lo.spinePts[i + 1];
                UsdGenVec3f const ab = b - a;
                float const ab2 = ab.GetLengthSq();
                float u = ab2 > 1e-12f ? UsdGenDot(p - a, ab) / ab2 : 0.0f;
                float const uc = Clamp01(u);
                UsdGenVec3f const q = a + ab * uc;
                float const d2 = (p - q).GetLengthSq();
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestQ = q;
                    bestHalfW = lo.spineHalfWidth[i] * (1.0f - uc) + lo.spineHalfWidth[i + 1] * uc;
                    UsdGenVec3f const tn = SafeNormalize(
                        lo.spineFrames[i].T * (1.0f - uc) + lo.spineFrames[i + 1].T * uc,
                        lo.spineFrames[i].T);
                    UsdGenVec3f const nn = SafeNormalize(
                        lo.spineFrames[i].N * (1.0f - uc) + lo.spineFrames[i + 1].N * uc,
                        lo.spineFrames[i].N);
                    bestF = MakeOrthonormalFrame(tn, nn);
                    bool const atStart = (i == 0 && u < -0.05f);
                    bool const atEnd = (i + 2 == m && u > 1.05f);
                    insideSpan = !atStart && !atEnd;
                }
            }
            if (!insideSpan) return false;
            UsdGenVec3f const diff = p - bestQ;
            float const lateral = std::fabs(UsdGenDot(diff, bestF.B));
            if (lateral > bestHalfW + thickness * 0.5f) return false;
            float const height = UsdGenDot(diff, bestF.N);
            float const maxBackDepth = thickness * 4.5f;
            float const maxStackSpan = std::max(bestHalfW * 2.5f, thickness * 16.0f);
            if (height <= -maxBackDepth || height > maxStackSpan) return false;
            if (height < thickness) {
                outLift = std::min(thickness - height, thickness * 3.0f);
            }
            return true;
        };

        // ---- Step 3: Iterative non-interpenetrating imbrication resolution ----
        std::vector<float> stationLift;
        for (int iter = 0; iter < v.iterations; ++iter) {
            for (size_t idx = 0; idx < order.size(); ++idx) {
                FeatherUnit &hi = units[order[idx]];
                uint32_t rFirst = 0, rCount = 0;
                curveSpan(hi.rachisCurve, rFirst, rCount);
                if (rCount < 2) continue;

                stationLift.assign(rCount, 0.0f);
                bool anyOverlap = false;
                bool anyLift = false;
                int32_t maxUnderLayer = -1;

                // Test against all lower-ranked feathers whose AABBs overlap.
                for (size_t j = 0; j < idx; ++j) {
                    FeatherUnit const &lo = units[order[j]];
                    if (!boxesOverlap(hi.bmin, hi.bmax, lo.bmin, lo.bmax)) continue;

                    bool unitOverlap = false;
                    // Test rachis stations (plus left/right vane footprint sample points for rachis-only).
                    bool const hiHasBarbs = hi.curves.size() > 1;
                    for (uint32_t i = 0; i < rCount; ++i) {
                        float const hw = hiHasBarbs ? 0.0f : hi.spineHalfWidth[i];
                        UsdGenVec3f const samples[3] = {
                            hi.spinePts[i],
                            hi.spinePts[i] - hi.spineFrames[i].B * (hw * 0.65f),
                            hi.spinePts[i] + hi.spineFrames[i].B * (hw * 0.65f),
                        };
                        int const nSamples = hiHasBarbs ? 1 : 3;
                        for (int s = 0; s < nSamples; ++s) {
                            float lift = 0.0f;
                            if (checkVaneOverlap(samples[s], lo, v.layerThickness, lift)) {
                                unitOverlap = true;
                                if (lift > 0.0f) {
                                    stationLift[i] = std::max(stationLift[i], lift);
                                    anyLift = true;
                                }
                            }
                        }
                    }

                    // If barbs are present, also test actual barb CVs so no barb dips into `lo`.
                    if (hiHasBarbs) {
                        for (uint32_t c : hi.curves) {
                            if (c == hi.rachisCurve) continue;
                            uint32_t bFirst = 0, bCount = 0;
                            curveSpan(c, bFirst, bCount);
                            if (bCount == 0) continue;
                            // Map barb to its nearest rachis station for coherent feather lift.
                            uint32_t bestI = 0;
                            float bestD2 = std::numeric_limits<float>::max();
                            for (uint32_t i = 0; i < rCount; ++i) {
                                float const d2 = (pts[bFirst] - hi.spinePts[i]).GetLengthSq();
                                if (d2 < bestD2) { bestD2 = d2; bestI = i; }
                            }
                            for (uint32_t k = 0; k < bCount; ++k) {
                                float lift = 0.0f;
                                if (checkVaneOverlap(pts[bFirst + k], lo, v.layerThickness, lift)) {
                                    unitOverlap = true;
                                    if (lift > 0.0f) {
                                        stationLift[bestI] = std::max(stationLift[bestI], lift);
                                        anyLift = true;
                                    }
                                }
                            }
                        }
                    }

                    if (unitOverlap) {
                        anyOverlap = true;
                        maxUnderLayer = std::max(maxUnderLayer, lo.layer);
                    }
                }

                if (anyOverlap) {
                    hi.layer = std::max(hi.layer, maxUnderLayer + 1);
                }
                if (anyLift) {
                    // Smooth lift profile along the rachis so the shaft stays C1-continuous
                    // while still clearing every lower feather (>= raw stationLift).
                    for (uint32_t i = 1; i < rCount; ++i) {
                        stationLift[i] = std::max(stationLift[i], stationLift[i - 1] * 0.85f);
                    }
                    for (uint32_t i = rCount - 1; i > 0; --i) {
                        stationLift[i - 1] = std::max(stationLift[i - 1], stationLift[i] * 0.55f);
                    }
                    // Anchor root gently near follicle unless root itself overlaps a lower vane.
                    stationLift[0] *= 0.35f;

                    // Lift rachis stations along local surface normal.
                    for (uint32_t i = 0; i < rCount; ++i) {
                        if (stationLift[i] > 0.0f) {
                            pts[rFirst + i] += hi.spineFrames[i].N * stationLift[i];
                        }
                    }
                    // Lift barbs smoothly along their continuous rachisT attachment station.
                    if (hi.curves.size() > 1) {
                        for (uint32_t c : hi.curves) {
                            if (c == hi.rachisCurve) continue;
                            uint32_t bFirst = 0, bCount = 0;
                            curveSpan(c, bFirst, bCount);
                            if (bCount == 0) continue;
                            float fIdx = 0.0f;
                            if (hasRachisT) {
                                fIdx = Clamp01(pRachisT.f[c]) * float(rCount - 1);
                            } else {
                                uint32_t bestI = 0;
                                float bestD2 = std::numeric_limits<float>::max();
                                for (uint32_t i = 0; i < rCount; ++i) {
                                    float const d2 = (pts[bFirst] - hi.spinePts[i]).GetLengthSq();
                                    if (d2 < bestD2) { bestD2 = d2; bestI = i; }
                                }
                                fIdx = float(bestI);
                            }
                            uint32_t const i0 = std::min(rCount - 1, uint32_t(std::floor(fIdx)));
                            uint32_t const i1 = std::min(rCount - 1, i0 + 1);
                            float const alpha = Clamp01(fIdx - float(i0));
                            UsdGenVec3f const delta =
                                (hi.spineFrames[i0].N * stationLift[i0]) * (1.0f - alpha) +
                                (hi.spineFrames[i1].N * stationLift[i1]) * alpha;
                            for (uint32_t k = 0; k < bCount; ++k) {
                                pts[bFirst + k] += delta;
                            }
                        }
                    }

                    // Final per-CV surface clearance enforcement (normal-only, no horizontal pullback).
                    for (uint32_t c : hi.curves) {
                        uint32_t f0 = 0, cnt = 0;
                        curveSpan(c, f0, cnt);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            ClosestPointHit const sh = surfaceQuery(pts[f0 + k], hi.surfN);
                            float const dn = UsdGenDot(pts[f0 + k] - sh.point, sh.normal);
                            if (dn < v.surfaceOffset)
                                pts[f0 + k] += sh.normal * (v.surfaceOffset - dn);
                        }
                    }
                    updateUnitEnvelope(hi);
                }
            }
        }

        // Write final positions & layer ranks into capture.
        for (uint32_t i = 0; i < nCvs; ++i) {
            cap.result[size_t(i) * 3 + 0] = pts[i][0];
            cap.result[size_t(i) * 3 + 1] = pts[i][1];
            cap.result[size_t(i) * 3 + 2] = pts[i][2];
        }
        for (FeatherUnit const &u : units) {
            for (uint32_t c : u.curves) cap.layer[c] = u.layer;
        }
        return true;
    }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        UsdGenCurveChunk curve(chunk);
        auto const &cap = static_cast<FeatherLayCapture const &>(captureIn);
        UsdGenParamView const *p = ctx.params;
        UsdGenParamField const maskField = p ? p->GetScalarField(kMask, 1.0) : UsdGenParamField{1.0};
        size_t const curveBase = curve.desc ? size_t(curve.desc->firstCurve) : 0;
        size_t const firstCv = curve.desc ? size_t(curve.desc->firstCv) : 0;
        bool const ragged = curve.cvOffsets != nullptr;
        int *layerOut = (curve.outCount > 0 && curve.outI) ? curve.outI[0] : nullptr;

        for (uint32_t c = 0; c < curve.curveCount; ++c) {
            size_t const n = ragged ? size_t(curve.cvOffsets[c + 1] - curve.cvOffsets[c])
                                    : size_t(curve.cvCount);
            size_t const g = ragged ? size_t(curve.cvOffsets[c] - curve.cvOffsets[0])
                                    : curve.Cv(c, 0);
            size_t const absCurve = curveBase + c;
            if (layerOut)
                layerOut[c] = absCurve < cap.layer.size() ? cap.layer[absCurve] : 0;
            for (size_t i = 0; i < n; ++i) {
                size_t const o = g + i;
                size_t const cv = firstCv + o;
                float const m = Clamp01(float(maskField.Value(absCurve, cv)));
                if (m <= 0.0f || cv * 3 + 2 >= cap.result.size()) {
                    curve.px[o] = curve.inPx[o];
                    curve.py[o] = curve.inPy[o];
                    curve.pz[o] = curve.inPz[o];
                } else {
                    float const *r = &cap.result[cv * 3];
                    curve.px[o] = m >= 1.0f ? r[0] : curve.inPx[o] + (r[0] - curve.inPx[o]) * m;
                    curve.py[o] = m >= 1.0f ? r[1] : curve.inPy[o] + (r[1] - curve.inPy[o]) * m;
                    curve.pz[o] = m >= 1.0f ? r[2] : curve.inPz[o] + (r[2] - curve.inPz[o]) * m;
                }
            }
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<FeatherLayOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterFeatherLayOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenFeatherLay";
    d.displayName = "FeatherLay";
    d.create = &Create;
    d.countChanges = 0;
    d.params = UsdGenSpan(kParams);
    d.outputPlanes = UsdGenSpan(kOutputs);
    d.tokens = UsdGenSpan(kTokens);
    return r.RegisterOp(d);
}

}  // namespace usdGen
