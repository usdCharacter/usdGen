// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenScaleLay — Non-interpenetrating surface lamination and roof-shingle
// imbrication for UsdGenScaleSet. Conforms every scale onto the bound surface
// mesh via BVH closest-point queries, aligns tangent frames to flowDirection,
// and iteratively resolves overlapping scale-to-scale and scale-to-surface
// penetrations via normal clearance lift + gentle shingle pitch lift.
// Emits uniform int `scaleLayer` recording imbrication stacking depth.
#include "usdGenScales/ops/scaleLay.h"
#include "usdGenScales/ops/scaleMath.h"
#include "usdGenScales/types/scaleSet.h"

#include "usdGen/api/diagnostics.h"
#include "usdGen/api/writeSet.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/opDef.h"
#include "usdGen/api/ext/registrar.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace usdGen {

namespace {

using namespace scales;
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
    kFootprintLength,
    kFootprintWidth,
    kLayerThickness,
    kMaxPitchLift,
    kIterations,
    kCount
};

enum Tok : uint8_t {
    kTokUpstreamOver,
    kTokDownstreamOver,
    kTokBySize,
    kTokById,
    kTokCount
};

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kIntGroom{expr::ScalarType::Int32, 1, "int", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatAll{expr::ScalarType::Float32, 1, "float", D::Groom | D::Primitive};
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
    {"overlapOrder", UsdGenParamClass::Capture},
    {"footprintLength", UsdGenParamClass::Capture, true, kFloatGroom},
    {"footprintWidth", UsdGenParamClass::Capture, true, kFloatGroom},
    {"layerThickness", UsdGenParamClass::Capture, true, kFloatGroom},
    {"maxPitchLift", UsdGenParamClass::Capture, true, kFloatGroom},
    {"iterations", UsdGenParamClass::Capture, true, kIntGroom},
};

UsdGenPlaneDecl const kOutputs[] = {
    {"scaleLayer", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Int, 1},
};

char const *const kTokens[kTokCount] = {"upstreamOver", "downstreamOver", "bySize", "byId"};
char const *gTypes[1] = {nullptr};

struct LayValues {
    float layAngle = 10.0f;
    float surfaceOffset = 0.002f;
    float conformStrength = 1.0f;
    V3 flowDirection{0.0f, 0.0f, 1.0f};
    float alignToFlow = 0.85f;
    UsdGenToken overlapOrder;
    float footprintLength = 0.90f;   // in local prototype +X units (multiplied by scale.x)
    float footprintWidth = 0.48f;    // half-width in local prototype +/-Z units (multiplied by scale.z)
    float layerThickness = 0.003f;
    float maxPitchLift = 18.0f;
    int iterations = 6;
};

LayValues ReadValues(UsdGenParamView const *p, UsdGenOpRecord const &rec)
{
    LayValues v;
    v.overlapOrder = rec.Token(kTokUpstreamOver);
    if (p) {
        v.layAngle = float(p->GetDouble(kLayAngle, 10.0));
        v.surfaceOffset = std::max(0.0f, float(p->GetDouble(kSurfaceOffset, 0.002)));
        v.conformStrength = Clamp01(float(p->GetDouble(kConformStrength, 1.0)));
        v.flowDirection = ReadVec3Param(p, kFlowDirection, {0.0f, 0.0f, 1.0f});
        v.alignToFlow = Clamp01(float(p->GetDouble(kAlignToFlow, 0.85)));
        v.overlapOrder = p->GetToken(kOverlapOrder, rec.Token(kTokUpstreamOver));
        v.footprintLength = std::max(0.05f, float(p->GetDouble(kFootprintLength, 0.90)));
        v.footprintWidth = std::max(0.05f, float(p->GetDouble(kFootprintWidth, 0.48)));
        v.layerThickness = std::max(1e-5f, float(p->GetDouble(kLayerThickness, 0.003)));
        v.maxPitchLift = Clamp(float(p->GetDouble(kMaxPitchLift, 18.0)), 0.0f, 65.0f);
        v.iterations = std::max(1, std::min(20, p->GetInt(kIterations, 6)));
    }
    return v;
}

bool Validate(LayValues const &v, UsdGenDiagnostics *diag)
{
    char const *err = nullptr;
    if (!std::isfinite(v.layAngle) || v.layAngle < -45.0f || v.layAngle > 85.0f)
        err = "ScaleLay: layAngle must be in [-45, 85] degrees";
    else if (!std::isfinite(v.surfaceOffset) || v.surfaceOffset < 0.0f)
        err = "ScaleLay: surfaceOffset must be >= 0";
    else if (!std::isfinite(v.layerThickness) || v.layerThickness <= 0.0f)
        err = "ScaleLay: layerThickness must be > 0";
    if (err && diag) diag->Error(err);
    return !err;
}

struct ScaleItem {
    uint32_t idx = 0;
    uint64_t id = 0;
    V3 pos{0, 0, 0};
    V3 surfN{0, 1, 0};
    V3 T{1, 0, 0}, N{0, 1, 0}, B{0, 0, 1};
    Quat orient;
    float lenFwd = 0.05f;
    float lenBack = 0.015f;
    float halfW = 0.025f;
    float basePitchDeg = 10.0f;
    float extraPitchDeg = 0.0f;
    float rankKey = 0.0f;
    int32_t layer = 0;
    V3 bmin{0, 0, 0}, bmax{0, 0, 0};
};

class ScaleLayCapture final : public UsdGenCapture {
public:
    UsdGenRef<const UsdGenElementSet> set;
    std::vector<float> posOut;      // n * 3
    std::vector<int32_t> layerOut;  // n
    uint64_t upTopology = 0, upValue = 0;
    uint32_t upCount = 0;

    UsdGenRef<const UsdGenElementSet> Output() const override { return set; }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        return in.topologyVersion == upTopology && in.valueVersion == upValue && in.count[1] == upCount;
    }
    std::unique_ptr<UsdGenCapture> Clone() const override { return std::make_unique<ScaleLayCapture>(*this); }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        set = {};
        posOut.clear();
        layerOut.clear();
        upTopology = upValue = 0;
        upCount = 0;
        return true;
    }
};

class ScaleLayOp final : public UsdGenOp {
public:
    explicit ScaleLayOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return Validate(ReadValues(&params, Record()), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        LayValues const v = ReadValues(ctx.params, Record());
        Digest d;
        d.MixU64(ctx.seed);
        d.MixFloat(v.layAngle);
        d.MixFloat(v.surfaceOffset);
        d.MixFloat(v.conformStrength);
        d.MixVec3(v.flowDirection);
        d.MixFloat(v.alignToFlow);
        d.MixToken(v.overlapOrder);
        d.MixFloat(v.footprintLength);
        d.MixFloat(v.footprintWidth);
        d.MixFloat(v.layerThickness);
        d.MixFloat(v.maxPitchLift);
        d.MixInt(v.iterations);
        if (ctx.desc) {
            UsdGenSurfaceInputView const surf = UsdGenSurfaceAt(*ctx.desc, ctx.surface);
            d.MixU64(surf.surfaceGeneration);
        }
        return d.Finish();
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<ScaleLayCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<ScaleLayCapture *>(out);
        LayValues const v = ReadValues(ctx.params, Record());
        if (!Validate(v, diag)) return false;

        UsdGenElementSetView const &primary = in.Primary();
        uint32_t const n = primary.channels ? primary.count[1] : 0u;
        if (n && !UsdGenIsScaleSet(primary)) {
            if (diag) diag->Error("ScaleLay: input is not a ScaleSet");
            return false;
        }
        cap.upTopology = primary.topologyVersion;
        cap.upValue = primary.valueVersion;
        cap.upCount = n;
        cap.posOut.assign(size_t(n) * 3, 0.0f);
        cap.layerOut.assign(n, 0);

        UsdGenSlot const written[1] = {kScaleOrient};
        UsdGenWriteSet w = BeginScaleCaptureWrite(
            UsdGenScaleSetLayout(), primary, n,
            UsdGenSpan<const UsdGenSlot>(written, 1));

        if (n == 0) {
            cap.set = std::move(w).Seal();
            return true;
        }

        float const *px = primary.Column<float>(kScalePx);
        float const *py = primary.Column<float>(kScalePy);
        float const *pz = primary.Column<float>(kScalePz);
        float const *orientIn = primary.Column<float>(kScaleOrient);
        float const *sizeIn = primary.Column<float>(kScaleSize);
        uint64_t const *ids = primary.Column<uint64_t>(kScaleId);

        SurfaceBvh bvh;
        if (ctx.desc) {
            UsdGenSurfaceInputView const surf = UsdGenSurfaceAt(*ctx.desc, ctx.surface);
            bvh.Build(surf);
        }

        auto surfaceQuery = [&](V3 const &p, V3 const &fallbackN) -> ClosestPointHit {
            if (!bvh.Empty()) {
                ClosestPointHit const h = bvh.ClosestPoint(p);
                if (h.valid) return h;
            }
            ClosestPointHit h;
            h.normal = SafeNormalize(fallbackN, {0.0f, 1.0f, 0.0f});
            h.point = Sub(p, Mul(h.normal, Dot(p, h.normal)));
            h.signedDist = Dot(Sub(p, h.point), h.normal);
            h.valid = true;
            return h;
        };

        V3 const flowDir = SafeNormalize(v.flowDirection, {0.0f, 0.0f, 1.0f});
        std::vector<ScaleItem> items(n);

        auto refreshItem = [&](ScaleItem &s) {
            // Reconstruct pitched orientation from base tangent frame + (basePitchDeg + extraPitchDeg).
            V3 const baseT = SafeNormalize(Sub(s.T, Mul(s.surfN, Dot(s.T, s.surfN))), s.T);
            Quat const flatQ = FrameOrientation(baseT, s.surfN);
            // Positive rotation around local Z (= T x N = B) tilts local +X tip upward toward +Y (= surfN)!
            s.orient = Canonical(Mul(flatQ, AxisAngle(2, s.basePitchDeg + s.extraPitchDeg)));
            FrameAxes(s.orient, s.T, s.N, s.B);
            // Compute world-space AABB around the scale's 5 footprint corners + thickness padding.
            V3 const pts[5] = {
                Sub(s.pos, Mul(s.T, s.lenBack)),
                Add(s.pos, Mul(s.T, s.lenFwd)),
                Add(Add(s.pos, Mul(s.T, s.lenFwd * 0.45f)), Mul(s.B, s.halfW)),
                Sub(Add(s.pos, Mul(s.T, s.lenFwd * 0.45f)), Mul(s.B, s.halfW)),
                Add(s.pos, Mul(s.N, v.layerThickness)),
            };
            float const pad = v.layerThickness * 2.5f;
            V3 mn{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
            V3 mx{-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
            for (V3 const &pt : pts) {
                mn.x = std::min(mn.x, pt.x - pad); mn.y = std::min(mn.y, pt.y - pad); mn.z = std::min(mn.z, pt.z - pad);
                mx.x = std::max(mx.x, pt.x + pad); mx.y = std::max(mx.y, pt.y + pad); mx.z = std::max(mx.z, pt.z + pad);
            }
            s.bmin = mn;
            s.bmax = mx;
        };

        // ---- Step 1: Surface-conforming orientation & anchor placement ----
        for (uint32_t c = 0; c < n; ++c) {
            ScaleItem &s = items[c];
            s.idx = c;
            s.id = ids ? ids[c] : uint64_t(c);
            V3 const origPos{px[c], py[c], pz[c]};
            Quat const q0{orientIn[size_t(c) * 4 + 0], orientIn[size_t(c) * 4 + 1],
                          orientIn[size_t(c) * 4 + 2], orientIn[size_t(c) * 4 + 3]};
            V3 t0, n0, b0;
            FrameAxes(q0, t0, n0, b0);

            ClosestPointHit const hit = surfaceQuery(origPos, n0);
            s.surfN = hit.normal;
            V3 const conformedPos = Add(hit.point, Mul(s.surfN, v.surfaceOffset));
            s.pos = LerpV3(origPos, conformedPos, v.conformStrength);
            // Enforce minimum surface clearance at anchor.
            float const dn0 = Dot(Sub(s.pos, hit.point), hit.normal);
            if (dn0 < v.surfaceOffset) s.pos = Add(s.pos, Mul(hit.normal, v.surfaceOffset - dn0));

            V3 projOrig = Sub(t0, Mul(s.surfN, Dot(t0, s.surfN)));
            V3 projFlow = Sub(flowDir, Mul(s.surfN, Dot(flowDir, s.surfN)));
            V3 const headOrig = SafeNormalize(projOrig, SafeNormalize(projFlow, {1.0f, 0.0f, 0.0f}));
            V3 const headFlow = SafeNormalize(projFlow, headOrig);
            s.T = SafeNormalize(Add(Mul(headOrig, 1.0f - v.alignToFlow), Mul(headFlow, v.alignToFlow)), headFlow);

            float const sx = std::max(1e-4f, sizeIn[size_t(c) * 3 + 0]);
            float const sz = std::max(1e-4f, sizeIn[size_t(c) * 3 + 2]);
            s.lenFwd = sx * v.footprintLength;
            s.lenBack = sx * 0.25f;
            s.halfW = sz * v.footprintWidth;
            s.basePitchDeg = v.layAngle;
            s.extraPitchDeg = 0.0f;

            // Ensure trailing tip & lateral edges do not dip beneath convex/concave surface!
            refreshItem(s);
            for (int k = 0; k < 2; ++k) {
                V3 const tip = Add(s.pos, Mul(s.T, s.lenFwd));
                ClosestPointHit const th = surfaceQuery(tip, s.surfN);
                float const tdn = Dot(Sub(tip, th.point), th.normal);
                if (tdn < v.surfaceOffset) {
                    float const deficit = v.surfaceOffset - tdn;
                    float const addPitch = std::asin(Clamp(deficit / std::max(s.lenFwd, 1e-4f), 0.0f, 0.95f)) / kDegToRad;
                    s.basePitchDeg = std::min(s.basePitchDeg + addPitch + 0.5f, 75.0f);
                    refreshItem(s);
                }
            }

            if (v.overlapOrder == Record().Token(kTokUpstreamOver)) {
                // Further upstream along flowDir gets HIGHER rank (sits OVER downstream scales).
                s.rankKey = -Dot(s.pos, flowDir);
            } else if (v.overlapOrder == Record().Token(kTokDownstreamOver)) {
                s.rankKey = Dot(s.pos, flowDir);
            } else if (v.overlapOrder == Record().Token(kTokBySize)) {
                s.rankKey = sx;
            } else {
                s.rankKey = float(s.id & 0xFFFFFu);
            }
        }

        // ---- Step 2: Sort bottom-to-top by imbrication order ----
        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (items[a].rankKey != items[b].rankKey) return items[a].rankKey < items[b].rankKey;
            return items[a].id < items[b].id;
        });

        auto boxesOverlap = [](V3 const &aMin, V3 const &aMax, V3 const &bMin, V3 const &bMax) noexcept {
            return aMin.x <= bMax.x && aMax.x >= bMin.x &&
                   aMin.y <= bMax.y && aMax.y >= bMin.y &&
                   aMin.z <= bMax.z && aMax.z >= bMin.z;
        };

        // Test sample point `p` of an upper scale against lower scale `lo`'s oriented elliptical/diamond footprint.
        // Returns true if `p` falls inside `lo`'s shingle footprint within vertical proximity; sets `outLift > 0`
        // when `p` penetrates below `thickness` above `lo`'s top surface.
        auto checkScaleOverlap = [&](V3 const &p, ScaleItem const &lo,
                                     float thickness, float &outLift) -> bool {
            outLift = 0.0f;
            V3 const d = Sub(p, lo.pos);
            float const lx = Dot(d, lo.T);
            float const ly = Dot(d, lo.N);
            float const lz = Dot(d, lo.B);
            if (lx < -lo.lenBack || lx > lo.lenFwd) return false;
            // Tapered scale silhouette width along local X: wider near middle, pointed at tip.
            float const u = Clamp01((lx + lo.lenBack) / std::max(lo.lenFwd + lo.lenBack, 1e-5f));
            float const widthProfile = std::sin(u * kPi);
            float const localHalfW = lo.halfW * (0.28f + 0.72f * std::pow(widthProfile, 0.55f));
            if (std::fabs(lz) > localHalfW + thickness * 0.4f) return false;

            float const maxBack = thickness * 5.0f;
            float const maxStack = std::max(lo.lenFwd * 1.2f, thickness * 14.0f);
            if (ly <= -maxBack || ly > maxStack) return false;
            if (ly < thickness) {
                outLift = std::min(thickness - ly, thickness * 3.0f);
            }
            return true;
        };

        // ---- Step 3: Iterative non-interpenetrating shingle imbrication ----
        for (int iter = 0; iter < v.iterations; ++iter) {
            for (size_t rank = 0; rank < order.size(); ++rank) {
                ScaleItem &hi = items[order[rank]];
                // 6 footprint sample points on `hi`: base-center, mid-center, tip, left-flank, right-flank, tip-shoulder.
                V3 const samples[6] = {
                    hi.pos,
                    Add(hi.pos, Mul(hi.T, hi.lenFwd * 0.45f)),
                    Add(hi.pos, Mul(hi.T, hi.lenFwd)),
                    Add(Add(hi.pos, Mul(hi.T, hi.lenFwd * 0.45f)), Mul(hi.B, hi.halfW * 0.85f)),
                    Sub(Add(hi.pos, Mul(hi.T, hi.lenFwd * 0.45f)), Mul(hi.B, hi.halfW * 0.85f)),
                    Add(hi.pos, Mul(hi.T, hi.lenFwd * 0.78f)),
                };
                float const leverFrac[6] = {0.0f, 0.45f, 1.0f, 0.45f, 0.45f, 0.78f};

                bool anyOverlap = false;
                float baseLift = 0.0f;
                float tipLift = 0.0f;
                int32_t maxUnderLayer = -1;

                for (size_t j = 0; j < rank; ++j) {
                    ScaleItem const &lo = items[order[j]];
                    if (!boxesOverlap(hi.bmin, hi.bmax, lo.bmin, lo.bmax)) continue;
                    bool unitOverlap = false;
                    for (int s = 0; s < 6; ++s) {
                        float lift = 0.0f;
                        if (checkScaleOverlap(samples[s], lo, v.layerThickness, lift)) {
                            unitOverlap = true;
                            if (lift > 0.0f) {
                                if (leverFrac[s] < 0.25f) {
                                    baseLift = std::max(baseLift, lift);
                                } else {
                                    tipLift = std::max(tipLift, lift);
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
                if (baseLift > 0.0f || tipLift > 0.0f) {
                    // Resolve tip penetration first with gentle pitch lift (up to maxPitchLift),
                    // then resolve any remaining clearance with normal translation!
                    float remainingTip = tipLift;
                    if (remainingTip > 0.0f && hi.extraPitchDeg < v.maxPitchLift) {
                        float const availDeg = v.maxPitchLift - hi.extraPitchDeg;
                        float const wantDeg = std::asin(
                            Clamp(remainingTip / std::max(hi.lenFwd * 0.75f, 1e-4f), 0.0f, 0.9f)) / kDegToRad;
                        float const applyDeg = std::min(availDeg, wantDeg);
                        hi.extraPitchDeg += applyDeg;
                        float const gained = hi.lenFwd * 0.75f * std::sin(applyDeg * kDegToRad);
                        remainingTip = std::max(0.0f, remainingTip - gained);
                    }
                    float const totalPosLift = std::max(baseLift, remainingTip);
                    if (totalPosLift > 0.0f) {
                        hi.pos = Add(hi.pos, Mul(hi.surfN, totalPosLift));
                    }
                    // Final normal-only surface clearance check on anchor & tip.
                    ClosestPointHit const ah = surfaceQuery(hi.pos, hi.surfN);
                    float const adn = Dot(Sub(hi.pos, ah.point), ah.normal);
                    if (adn < v.surfaceOffset) hi.pos = Add(hi.pos, Mul(ah.normal, v.surfaceOffset - adn));
                    refreshItem(hi);
                }
            }
        }

        UsdGenSpan<float> const orientOut = w.Write<float>(kScaleOrient);
        for (uint32_t c = 0; c < n; ++c) {
            ScaleItem const &s = items[c];
            cap.posOut[size_t(c) * 3 + 0] = s.pos.x;
            cap.posOut[size_t(c) * 3 + 1] = s.pos.y;
            cap.posOut[size_t(c) * 3 + 2] = s.pos.z;
            cap.layerOut[c] = s.layer;
            orientOut[size_t(c) * 4 + 0] = s.orient.i;
            orientOut[size_t(c) * 4 + 1] = s.orient.j;
            orientOut[size_t(c) * 4 + 2] = s.orient.k;
            orientOut[size_t(c) * 4 + 3] = s.orient.w;
        }
        cap.set = std::move(w).Seal();
        return true;
    }

    uint32_t PlanesTouched() const override { return kPlanePoints | kPlaneWidths; }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        auto const &cap = static_cast<ScaleLayCapture const &>(captureIn);
        uint32_t const n = chunk.range ? chunk.range->count[0] : 0u;
        if (!n) return;
        uint32_t const first = chunk.range->first[0];
        UsdGenParamView const *p = ctx.params;
        UsdGenParamField const maskField = p ? p->GetScalarField(kMask, 1.0) : UsdGenParamField{1.0};

        auto const *inPx = static_cast<float const *>(chunk.in[kScalePx]);
        auto const *inPy = static_cast<float const *>(chunk.in[kScalePy]);
        auto const *inPz = static_cast<float const *>(chunk.in[kScalePz]);
        auto *outPx = static_cast<float *>(chunk.out[kScalePx]);
        auto *outPy = static_cast<float *>(chunk.out[kScalePy]);
        auto *outPz = static_cast<float *>(chunk.out[kScalePz]);
        auto const *inSz = static_cast<float const *>(chunk.in[kScaleSize]);
        auto *outSz = static_cast<float *>(chunk.out[kScaleSize]);
        int32_t *layerOut = (chunk.emittedCount > 0 && chunk.emitted && chunk.out)
            ? static_cast<int32_t *>(chunk.out[chunk.emitted[0]]) : nullptr;

        for (uint32_t i = 0; i < n; ++i) {
            size_t const e = size_t(first) + i;
            float const m = Clamp01(float(maskField.Value(e, e)));
            if (e * 3 + 2 < cap.posOut.size()) {
                outPx[i] = inPx[i] + (cap.posOut[e * 3 + 0] - inPx[i]) * m;
                outPy[i] = inPy[i] + (cap.posOut[e * 3 + 1] - inPy[i]) * m;
                outPz[i] = inPz[i] + (cap.posOut[e * 3 + 2] - inPz[i]) * m;
            } else {
                outPx[i] = inPx[i]; outPy[i] = inPy[i]; outPz[i] = inPz[i];
            }
            for (int k = 0; k < 3; ++k) outSz[size_t(i) * 3 + k] = inSz[size_t(i) * 3 + k];
            if (layerOut) layerOut[i] = e < cap.layerOut.size() ? cap.layerOut[e] : 0;
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<ScaleLayOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterScaleLayOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenScaleLay";
    d.displayName = "ScaleLay";
    d.create = &Create;
    gTypes[0] = UsdGenScaleSetTypeName();
    d.inputTypes = UsdGenSpan(gTypes);
    d.outputType = UsdGenScaleSetTypeName();
    d.params = UsdGenSpan(kParams);
    d.outputPlanes = UsdGenSpan(kOutputs);
    d.tokens = UsdGenSpan(kTokens);
    return r.RegisterOp(d);
}

}  // namespace usdGen
