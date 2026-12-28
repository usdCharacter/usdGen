// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenScaleProfile — Anatomical sizing, aspect ratio shaping, body flow
// alignment, pitch ramp control, and size/flow/map-driven prototype selection
// on UsdGenScaleSet. Emits per-scale `scaleFlowT` in [0, 1].
#include "usdGenScales/ops/scaleProfile.h"
#include "usdGenScales/ops/scaleMath.h"
#include "usdGenScales/scaleTokens.h"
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
    kSizeScale,
    kSizeMin,
    kSizeMax,
    kSizeRamp,
    kAspectRatio,
    kFlowDirection,
    kAlignToFlow,
    kFlowTwist,
    kPitch,
    kPitchRamp,
    kPrototypeMode,
    kPrototypeCount,
    kSizeMap,
    kPrototypeMap,
    kCount
};

enum Tok : uint8_t {
    kTokKeep,
    kTokBySize,
    kTokByFlow,
    kTokMap,
    kTokRandom,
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
    {"sizeScale", UsdGenParamClass::Capture, true, kFloatGroom},
    {"sizeMin", UsdGenParamClass::Capture, true, kFloatGroom},
    {"sizeMax", UsdGenParamClass::Capture, true, kFloatGroom},
    {"sizeRamp:knots", UsdGenParamClass::Capture},
    {"aspectRatio", UsdGenParamClass::Capture, true, kVec3Groom},
    {"flowDirection", UsdGenParamClass::Capture, true, kVec3Groom},
    {"alignToFlow", UsdGenParamClass::Capture, true, kFloatGroom},
    {"flowTwist", UsdGenParamClass::Capture, true, kFloatGroom},
    {"pitch", UsdGenParamClass::Capture, true, kFloatGroom},
    {"pitchRamp:knots", UsdGenParamClass::Capture},
    {"prototypeMode", UsdGenParamClass::Capture},
    {"prototypeCount", UsdGenParamClass::Capture, true, kIntGroom},
    {"sizeMap", UsdGenParamClass::Capture},
    {"prototypeMap", UsdGenParamClass::Capture},
};

UsdGenMapSlotDecl const kMapSlots[] = {
    {"usdGen:sizeMap"},
    {"usdGen:prototypeMap"},
};

UsdGenPlaneDecl const kOutputs[] = {
    {"scaleFlowT", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 1},
};

char const *const kTokens[kTokCount] = {"keep", "bySize", "byFlow", "map", "random"};
char const *gTypes[1] = {nullptr};

struct ProfileValues {
    float sizeScale = 1.0f;
    float sizeMin = 0.0f;
    float sizeMax = 100.0f;
    Ramp sizeRamp;
    V3 aspectRatio{1.0f, 1.0f, 1.0f};
    V3 flowDirection{0.0f, 0.0f, 1.0f};
    float alignToFlow = 0.0f;
    float flowTwist = 0.0f;
    float pitch = 0.0f;
    Ramp pitchRamp;
    UsdGenToken prototypeMode;
    int prototypeCount = 0;
};

ProfileValues ReadValues(UsdGenParamView const *p, UsdGenOpRecord const &rec)
{
    ProfileValues v;
    v.prototypeMode = rec.Token(kTokKeep);
    if (p) {
        v.sizeScale = float(p->GetDouble(kSizeScale, 1.0));
        v.sizeMin = float(p->GetDouble(kSizeMin, 0.0));
        v.sizeMax = float(p->GetDouble(kSizeMax, 100.0));
        v.aspectRatio = ReadVec3Param(p, kAspectRatio, {1.0f, 1.0f, 1.0f});
        v.flowDirection = ReadVec3Param(p, kFlowDirection, {0.0f, 0.0f, 1.0f});
        v.alignToFlow = Clamp01(float(p->GetDouble(kAlignToFlow, 0.0)));
        v.flowTwist = float(p->GetDouble(kFlowTwist, 0.0));
        v.pitch = float(p->GetDouble(kPitch, 0.0));
        v.prototypeMode = p->GetToken(kPrototypeMode, rec.Token(kTokKeep));
        v.prototypeCount = p->GetInt(kPrototypeCount, 0);
    }
    v.sizeRamp.Load(p, kSizeRamp, {{0.0f, 1.0f}, {1.0f, 1.0f}});
    v.pitchRamp.Load(p, kPitchRamp, {{0.0f, 1.0f}, {1.0f, 1.0f}});
    return v;
}

bool Validate(ProfileValues const &v, UsdGenDiagnostics *diag)
{
    char const *err = nullptr;
    if (!std::isfinite(v.sizeScale) || v.sizeScale < 0.0f)
        err = "ScaleProfile: sizeScale must be finite and >= 0";
    else if (!std::isfinite(v.sizeMin) || !std::isfinite(v.sizeMax) || v.sizeMin < 0.0f || v.sizeMax < v.sizeMin)
        err = "ScaleProfile: sizeMin/sizeMax must satisfy 0 <= sizeMin <= sizeMax";
    else if (v.aspectRatio.x <= 0.0f || v.aspectRatio.y <= 0.0f || v.aspectRatio.z <= 0.0f)
        err = "ScaleProfile: aspectRatio components must be > 0";
    else if (v.prototypeCount < 0)
        err = "ScaleProfile: prototypeCount must be >= 0";
    if (err && diag) diag->Error(err);
    return !err;
}

class ScaleProfileCapture final : public UsdGenCapture {
public:
    UsdGenRef<const UsdGenElementSet> set;
    std::vector<float> sizeOut;    // n * 3
    std::vector<float> flowT;      // n
    uint64_t upTopology = 0, upValue = 0;
    uint32_t upCount = 0;

    UsdGenRef<const UsdGenElementSet> Output() const override { return set; }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        return in.topologyVersion == upTopology && in.valueVersion == upValue && in.count[1] == upCount;
    }
    std::unique_ptr<UsdGenCapture> Clone() const override { return std::make_unique<ScaleProfileCapture>(*this); }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        set = {};
        sizeOut.clear();
        flowT.clear();
        upTopology = upValue = 0;
        upCount = 0;
        return true;
    }
};

class ScaleProfileOp final : public UsdGenOp {
public:
    explicit ScaleProfileOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return Validate(ReadValues(&params, Record()), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        ProfileValues const v = ReadValues(ctx.params, Record());
        Digest d;
        d.MixU64(ctx.seed);
        d.MixFloat(v.sizeScale);
        d.MixFloat(v.sizeMin);
        d.MixFloat(v.sizeMax);
        v.sizeRamp.Mix(d);
        d.MixVec3(v.aspectRatio);
        d.MixVec3(v.flowDirection);
        d.MixFloat(v.alignToFlow);
        d.MixFloat(v.flowTwist);
        d.MixFloat(v.pitch);
        v.pitchRamp.Mix(d);
        d.MixToken(v.prototypeMode);
        d.MixInt(v.prototypeCount);
        UsdGenScaleTokenTable const &st = UsdGenScaleTokens();
        if (UsdGenResolvedMapValue const *sm = FindBoundMap(ctx, st.relSizeMap)) {
            d.MixU64(sm->identity);
            d.MixU64(sm->textureGeneration);
        }
        if (UsdGenResolvedMapValue const *pm = FindBoundMap(ctx, st.relPrototypeMap)) {
            d.MixU64(pm->identity);
            d.MixU64(pm->textureGeneration);
        }
        return d.Finish();
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<ScaleProfileCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<ScaleProfileCapture *>(out);
        ProfileValues const v = ReadValues(ctx.params, Record());
        if (!Validate(v, diag)) return false;

        UsdGenElementSetView const &primary = in.Primary();
        uint32_t const n = primary.channels ? primary.count[1] : 0u;
        if (n && !UsdGenIsScaleSet(primary)) {
            if (diag) diag->Error("ScaleProfile: input is not a ScaleSet");
            return false;
        }
        cap.upTopology = primary.topologyVersion;
        cap.upValue = primary.valueVersion;
        cap.upCount = n;
        cap.sizeOut.assign(size_t(n) * 3, 1.0f);
        cap.flowT.assign(n, 0.0f);

        UsdGenSlot const written[2] = {kScaleOrient, kScaleProto};
        UsdGenWriteSet w = BeginScaleCaptureWrite(
            UsdGenScaleSetLayout(), primary, n,
            UsdGenSpan<const UsdGenSlot>(written, 2));

        if (n > 0) {
            float const *px = primary.Column<float>(kScalePx);
            float const *py = primary.Column<float>(kScalePy);
            float const *pz = primary.Column<float>(kScalePz);
            float const *orientIn = primary.Column<float>(kScaleOrient);
            float const *sizeIn = primary.Column<float>(kScaleSize);
            int32_t const *protoIn = primary.Column<int32_t>(kScaleProto);
            float const *uvIn = primary.Column<float>(kScaleUv);
            uint64_t const *ids = primary.Column<uint64_t>(kScaleId);

            UsdGenSpan<float> const orientOut = w.Write<float>(kScaleOrient);
            UsdGenSpan<int32_t> const protoOut = w.Write<int32_t>(kScaleProto);

            UsdGenScaleTokenTable const &st = UsdGenScaleTokens();
            auto const sizeImg = ImagePayloadOf(ctx, FindBoundMap(ctx, st.relSizeMap));
            auto const protoImg = ImagePayloadOf(ctx, FindBoundMap(ctx, st.relPrototypeMap));

            V3 const flowDir = SafeNormalize(v.flowDirection, {0.0f, 0.0f, 1.0f});
            float minProj = std::numeric_limits<float>::max();
            float maxProj = -std::numeric_limits<float>::max();
            for (uint32_t c = 0; c < n; ++c) {
                float const proj = Dot({px[c], py[c], pz[c]}, flowDir);
                minProj = std::min(minProj, proj);
                maxProj = std::max(maxProj, proj);
            }
            float const invSpan = (maxProj - minProj) > 1e-6f ? 1.0f / (maxProj - minProj) : 0.0f;

            // Compute sizes and flowT first so bySize prototype mode can normalize cleanly.
            float minSz = std::numeric_limits<float>::max();
            float maxSz = -std::numeric_limits<float>::max();
            std::vector<float> scalarSz(n, 1.0f);

            for (uint32_t c = 0; c < n; ++c) {
                float const proj = Dot({px[c], py[c], pz[c]}, flowDir);
                float const ft = invSpan > 0.0f ? Clamp01((proj - minProj) * invSpan) : 0.5f;
                cap.flowT[c] = ft;

                float const u = uvIn ? uvIn[size_t(c) * 2 + 0] : 0.5f;
                float const vv = uvIn ? uvIn[size_t(c) * 2 + 1] : ft;
                float mapMult = 1.0f;
                if (sizeImg && sizeImg->IsValid()) {
                    mapMult = std::max(0.0f, SampleImageLuminance(*sizeImg, u, vv));
                }
                float const rampMult = std::max(0.0f, v.sizeRamp.Eval(ft));
                float const baseX = sizeIn[size_t(c) * 3 + 0];
                float const baseY = sizeIn[size_t(c) * 3 + 1];
                float const baseZ = sizeIn[size_t(c) * 3 + 2];
                float const m = v.sizeScale * rampMult * mapMult;
                float const sx = Clamp(baseX * m * v.aspectRatio.x, v.sizeMin, v.sizeMax);
                float const sy = Clamp(baseY * m * v.aspectRatio.y, v.sizeMin, v.sizeMax);
                float const sz = Clamp(baseZ * m * v.aspectRatio.z, v.sizeMin, v.sizeMax);
                cap.sizeOut[size_t(c) * 3 + 0] = sx;
                cap.sizeOut[size_t(c) * 3 + 1] = sy;
                cap.sizeOut[size_t(c) * 3 + 2] = sz;
                float const avg = (sx + sy + sz) * (1.0f / 3.0f);
                scalarSz[c] = avg;
                minSz = std::min(minSz, avg);
                maxSz = std::max(maxSz, avg);

                // Orientation: optionally align tangent to flowDirection + flowTwist + pitch ramp.
                Quat q{orientIn[size_t(c) * 4 + 0], orientIn[size_t(c) * 4 + 1],
                       orientIn[size_t(c) * 4 + 2], orientIn[size_t(c) * 4 + 3]};
                V3 T, N, B;
                FrameAxes(q, T, N, B);
                if (v.alignToFlow > 1e-5f) {
                    V3 projFlow = Sub(flowDir, Mul(N, Dot(flowDir, N)));
                    if (Normalize(projFlow)) {
                        V3 const newT = SafeNormalize(
                            Add(Mul(T, 1.0f - v.alignToFlow), Mul(projFlow, v.alignToFlow)), projFlow);
                        q = FrameOrientation(newT, N);
                    }
                }
                if (std::fabs(v.flowTwist) > 1e-5f) {
                    float const twistDeg = v.flowTwist * (u * 2.0f - 1.0f);
                    q = Canonical(Mul(q, AxisAngle(1, twistDeg)));
                }
                float const pitchDeg = v.pitch * v.pitchRamp.Eval(ft);
                if (std::fabs(pitchDeg) > 1e-5f) {
                    // Positive pitch tilts +X tip upward toward +Y normal (rotation around +Z = B = T x N).
                    q = Canonical(Mul(q, AxisAngle(2, pitchDeg)));
                }
                orientOut[size_t(c) * 4 + 0] = q.i;
                orientOut[size_t(c) * 4 + 1] = q.j;
                orientOut[size_t(c) * 4 + 2] = q.k;
                orientOut[size_t(c) * 4 + 3] = q.w;
            }

            // Prototype selection.
            int const pCount = v.prototypeCount;
            bool const keepProto = (pCount <= 0 || v.prototypeMode == Record().Token(kTokKeep));
            float const invSzSpan = (maxSz - minSz) > 1e-6f ? 1.0f / (maxSz - minSz) : 0.0f;
            for (uint32_t c = 0; c < n; ++c) {
                if (keepProto) {
                    protoOut[c] = protoIn ? protoIn[c] : 0;
                    continue;
                }
                float sel = 0.0f;
                if (v.prototypeMode == Record().Token(kTokBySize)) {
                    sel = invSzSpan > 0.0f ? Clamp01((scalarSz[c] - minSz) * invSzSpan) : 0.5f;
                } else if (v.prototypeMode == Record().Token(kTokByFlow)) {
                    sel = cap.flowT[c];
                } else if (v.prototypeMode == Record().Token(kTokMap) && protoImg && protoImg->IsValid()) {
                    float const u = uvIn ? uvIn[size_t(c) * 2 + 0] : 0.5f;
                    float const vv = uvIn ? uvIn[size_t(c) * 2 + 1] : cap.flowT[c];
                    sel = Clamp01(SampleImageLuminance(*protoImg, u, vv));
                } else {
                    uint64_t const sid = ids ? ids[c] : uint64_t(c);
                    sel = UsdGenDraw01(int(ctx.seed), sid, kSaltProto);
                }
                int const idx = std::min(pCount - 1, std::max(0, int(sel * float(pCount))));
                protoOut[c] = idx;
            }
        }

        cap.set = std::move(w).Seal();
        return true;
    }

    uint32_t PlanesTouched() const override { return kPlanePoints | kPlaneWidths; }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        auto const &cap = static_cast<ScaleProfileCapture const &>(captureIn);
        uint32_t const n = chunk.range ? chunk.range->count[0] : 0u;
        if (!n) return;
        uint32_t const first = chunk.range->first[0];
        UsdGenParamView const *p = ctx.params;
        UsdGenParamField const maskField = p ? p->GetScalarField(kMask, 1.0) : UsdGenParamField{1.0};

        // Pass positions unchanged.
        UsdGenSlot const pos[3] = {kScalePx, kScalePy, kScalePz};
        for (int k = 0; k < 3; ++k) {
            auto const *src = static_cast<float const *>(chunk.in[pos[k]]);
            auto *dst = static_cast<float *>(chunk.out[pos[k]]);
            for (uint32_t i = 0; i < n; ++i) dst[i] = src[i];
        }
        auto const *inSz = static_cast<float const *>(chunk.in[kScaleSize]);
        auto *outSz = static_cast<float *>(chunk.out[kScaleSize]);
        float *flowOut = (chunk.emittedCount > 0 && chunk.emitted && chunk.out)
            ? static_cast<float *>(chunk.out[chunk.emitted[0]]) : nullptr;

        for (uint32_t i = 0; i < n; ++i) {
            size_t const e = size_t(first) + i;
            float const m = Clamp01(float(maskField.Value(e, e)));
            for (int k = 0; k < 3; ++k) {
                float const s0 = inSz[size_t(i) * 3 + k];
                float const s1 = (e * 3 + k < cap.sizeOut.size()) ? cap.sizeOut[e * 3 + k] : s0;
                outSz[size_t(i) * 3 + k] = s0 + (s1 - s0) * m;
            }
            if (flowOut) flowOut[i] = e < cap.flowT.size() ? cap.flowT[e] : 0.0f;
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<ScaleProfileOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterScaleProfileOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenScaleProfile";
    d.displayName = "ScaleProfile";
    d.create = &Create;
    gTypes[0] = UsdGenScaleSetTypeName();
    d.inputTypes = UsdGenSpan(gTypes);
    d.outputType = UsdGenScaleSetTypeName();
    d.params = UsdGenSpan(kParams);
    d.mapSlots = UsdGenSpan(kMapSlots);
    d.outputPlanes = UsdGenSpan(kOutputs);
    d.tokens = UsdGenSpan(kTokens);
    return r.RegisterOp(d);
}

}  // namespace usdGen
