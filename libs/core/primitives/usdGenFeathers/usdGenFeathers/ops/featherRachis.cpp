// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenFeathers/ops/featherRachis.h"
#include "usdGenFeathers/featherMath.h"
#include "usdGenFeathers/featherTokens.h"

#include "usdGen/api/diagnostics.h"
#include "usdGen/api/engineTokens.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/opDef.h"
#include "usdGen/api/ext/registrar.h"
#include "usdGenCurves/types/curveBuffer.h"
#include "usdGenCurves/types/curveCapture.h"
#include "usdGenCurves/types/curveSet.h"
#include "usdGenSurface/types/rootSet.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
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
    kSegments,
    kLength,
    kLengthRandom,
    kDirection,
    kDirectionVector,
    kLift,
    kAzimuth,
    kAzimuthRandom,
    kPitchRandom,
    kArch,
    kArchKnots,
    kTipCurve,
    kTwist,
    kRootWidth,
    kTipWidth,
    kWidthKnots,
    kLengthMap,
    kCount
};

constexpr char const *kDirections[] = {"surfaceTangent", "surfaceNormal", "vector"};
constexpr char const *kTokens[] = {"surfaceTangent", "surfaceNormal", "vector"};
enum Tok : uint32_t { kTokSurfaceTangent, kTokSurfaceNormal, kTokVector };

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kIntGroom{expr::ScalarType::Int32, 1, "int", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatRoot{expr::ScalarType::Float32, 1, "float", D::Groom | D::Primitive};
constexpr UsdGenExprAdmission kFloat2Root{expr::ScalarType::Float32, 2, "float2", D::Groom | D::Primitive};
constexpr UsdGenExprAdmission kVec3Root{expr::ScalarType::Float32, 3, "vector3f", D::Groom | D::Primitive};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"surface", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Capture, true, kBoolGroom},
    {"segments", UsdGenParamClass::Topology, true, kIntGroom},
    {"length", UsdGenParamClass::Capture, true, kFloatRoot},
    {"lengthRandom", UsdGenParamClass::Capture, true, kFloat2Root},
    {"direction", UsdGenParamClass::Capture, true, {}, UsdGenSpan(kDirections)},
    {"directionVector", UsdGenParamClass::Capture, true, kVec3Root},
    {"lift", UsdGenParamClass::Capture, true, kFloatRoot},
    {"azimuth", UsdGenParamClass::Capture, true, kFloatRoot},
    {"azimuthRandom", UsdGenParamClass::Capture, true, kFloatGroom},
    {"pitchRandom", UsdGenParamClass::Capture, true, kFloatGroom},
    {"arch", UsdGenParamClass::Capture, true, kFloatRoot},
    {"arch:knots", UsdGenParamClass::Capture},
    {"tipCurve", UsdGenParamClass::Capture, true, kFloatRoot},
    {"twist", UsdGenParamClass::Capture, true, kFloatRoot},
    {"rootWidth", UsdGenParamClass::Capture, true, kFloatRoot},
    {"tipWidth", UsdGenParamClass::Capture, true, kFloatRoot},
    {"width:knots", UsdGenParamClass::Capture},
    {"lengthMap", UsdGenParamClass::Structural},
};

constexpr UsdGenMapSlotDecl kMapSlots[] = {{"usdGen:lengthMap"}};
char const *gInputTypes[1] = {nullptr};

struct RachisValues {
    int segments = 10;
    float length = 0.18f;
    float lengthRandLo = 0.85f;
    float lengthRandHi = 1.15f;
    UsdGenToken direction;
    UsdGenVec3f directionVector{0.0f, 0.0f, 1.0f};
    float lift = 18.0f;
    float azimuth = 0.0f;
    float azimuthRandom = 0.0f;
    float pitchRandom = 0.0f;
    float arch = 18.0f;
    float tipCurve = 0.0f;
    float twist = 0.0f;
    float rootWidth = 0.0045f;
    float tipWidth = 0.0008f;
    Ramp archRamp;
    Ramp widthRamp;
};

RachisValues ReadValues(UsdGenParamView const *p, UsdGenOpRecord const &rec)
{
    RachisValues v;
    v.direction = rec.Token(kTokSurfaceTangent);
    if (p) {
        v.segments = p->GetInt(kSegments, 10);
        v.length = float(p->GetDouble(kLength, 0.18));
        ReadVec2Param(p, kLengthRandom, 0.85f, 1.15f, v.lengthRandLo, v.lengthRandHi);
        v.direction = p->GetToken(kDirection, v.direction);
        v.directionVector = ReadVec3Param(p, kDirectionVector, UsdGenVec3f(0.0f, 0.0f, 1.0f));
        v.lift = float(p->GetDouble(kLift, 18.0));
        v.azimuth = float(p->GetDouble(kAzimuth, 0.0));
        v.azimuthRandom = float(p->GetDouble(kAzimuthRandom, 0.0));
        v.pitchRandom = float(p->GetDouble(kPitchRandom, 0.0));
        v.arch = float(p->GetDouble(kArch, 18.0));
        v.tipCurve = float(p->GetDouble(kTipCurve, 0.0));
        v.twist = float(p->GetDouble(kTwist, 0.0));
        v.rootWidth = float(p->GetDouble(kRootWidth, 0.0045));
        v.tipWidth = float(p->GetDouble(kTipWidth, 0.0008));
    }
    v.archRamp.Load(p, kArchKnots, {{0.0f, 0.0f}, {0.35f, 0.4f}, {1.0f, 1.0f}});
    v.widthRamp.Load(p, kWidthKnots, {{0.0f, 1.0f}, {0.15f, 0.85f}, {0.70f, 0.42f}, {1.0f, 0.0f}});
    return v;
}

bool ValidateValues(RachisValues const &v, UsdGenDiagnostics *diag)
{
    auto err = [&](char const *msg) {
        if (diag) diag->Error(msg);
        return false;
    };
    if (v.segments < 1 || v.segments > 256)
        return err("UsdGenFeatherRachis: usdGen:segments must be in [1, 256]");
    if (!std::isfinite(v.length) || v.length < 0.0f)
        return err("UsdGenFeatherRachis: usdGen:length must be finite and >= 0");
    if (!std::isfinite(v.lengthRandLo) || !std::isfinite(v.lengthRandHi) ||
        v.lengthRandLo < 0.0f || v.lengthRandHi < v.lengthRandLo)
        return err("UsdGenFeatherRachis: usdGen:lengthRandom must satisfy 0 <= lo <= hi");
    if (!std::isfinite(v.rootWidth) || v.rootWidth < 0.0f ||
        !std::isfinite(v.tipWidth) || v.tipWidth < 0.0f)
        return err("UsdGenFeatherRachis: rootWidth and tipWidth must be finite and >= 0");
    return true;
}

struct FeatherRachisCapture final : public UsdGenCurveCapture {
    uint64_t upTopology = 0;
    uint64_t upValue = 0;
    uint32_t upCount = 0;

    bool OwnsBuffer() const override { return true; }
    std::unique_ptr<UsdGenCapture> Clone() const override
    {
        return std::make_unique<FeatherRachisCapture>(*this);
    }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        UsdGenRootSetView const roots = UsdGenRootSetView::Of(in);
        return roots.topologyVersion == upTopology && roots.valueVersion == upValue &&
               roots.totalCurves == upCount;
    }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        UsdGenRecycleBuffer(_buffer);
        upTopology = upValue = 0;
        upCount = 0;
        return true;
    }
};

class FeatherRachisOp final : public UsdGenOp {
public:
    explicit FeatherRachisOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return ValidateValues(ReadValues(&params, Record()), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        RachisValues const v = ReadValues(ctx.params, Record());
        Fnv64 d;
        d.Mix(uint64_t(ctx.seed));
        d.Mix(uint64_t(v.segments));
        d.MixFloat(v.length);
        d.MixFloat(v.lengthRandLo);
        d.MixFloat(v.lengthRandHi);
        d.MixToken(v.direction);
        d.MixVec3(v.directionVector);
        d.MixFloat(v.lift);
        d.MixFloat(v.azimuth);
        d.MixFloat(v.azimuthRandom);
        d.MixFloat(v.pitchRandom);
        d.MixFloat(v.arch);
        d.MixFloat(v.tipCurve);
        d.MixFloat(v.twist);
        d.MixFloat(v.rootWidth);
        d.MixFloat(v.tipWidth);
        v.archRamp.MixDigest(d);
        v.widthRamp.MixDigest(d);
        d.Mix(ctx.upstreamGeneration);
        if (UsdGenResolvedMapValue const *m = FindBoundMap(ctx, UsdGenFeatherTokens().lengthMap)) {
            d.Mix(m->identity);
            d.Mix(m->textureGeneration);
        }
        return d.Epoch(0x4652616368697301ull);
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<FeatherRachisCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<FeatherRachisCapture *>(out);
        RachisValues const v = ReadValues(ctx.params, Record());
        if (!ValidateValues(v, diag)) return false;

        UsdGenElementSetView const &primary = in.Primary();
        UsdGenRootSetView const roots = UsdGenRootSetView::Of(primary);
        if (!roots.valid && primary.channels && primary.count[1]) {
            if (diag) diag->Error("UsdGenFeatherRachis: input is not a RootSet");
            return false;
        }

        uint32_t const n = roots.valid ? roots.totalCurves : 0u;
        uint32_t const cvCount = uint32_t(v.segments) + 1u;
        uint32_t const totalCvs = n * cvCount;

        cap.upTopology = roots.topologyVersion;
        cap.upValue = roots.valueVersion;
        cap.upCount = n;

        UsdGenCurveBuffer &buf = cap.MutableBuffer();
        UsdGenRecycleBuffer(buf);
        buf.totalCurves = n;
        buf.totalCvs = totalCvs;
        buf.topologyVersion = roots.topologyVersion + 1;
        buf.valueVersion = roots.valueVersion + 1;

        if (n == 0) return true;

        buf.px.resize(totalCvs);
        buf.py.resize(totalCvs);
        buf.pz.resize(totalCvs);
        buf.rest.resize(totalCvs);
        buf.width.resize(totalCvs);
        buf.hairT.resize(totalCvs);
        buf.curveId.resize(n);
        buf.rootPrim.resize(n);
        buf.rootUV.resize(n);
        buf.rootT.resize(n);
        buf.rootN.resize(n);
        buf.rootB.resize(n);

        // Feather metadata planes.
        UsdGenEngineTokens const &et = UsdGenTokens();
        UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();

        UsdGenPlane pFeatherId{ft.featherId, et.uniform, et.int_, 1, {}, {}};
        UsdGenPlane pFeatherPart{ft.featherPart, et.uniform, et.int_, 1, {}, {}};
        UsdGenPlane pFeatherLayer{ft.featherLayer, et.uniform, et.int_, 1, {}, {}};
        UsdGenPlane pRachisT{ft.featherRachisT, et.uniform, et.float_, 1, {}, {}};
        UsdGenPlane pSide{ft.featherSide, et.uniform, et.float_, 1, {}, {}};
        UsdGenPlane pFeatherUV{ft.featherUV, et.vertex, et.float_, 2, {}, {}};

        pFeatherId.i.resize(n);
        pFeatherPart.i.resize(n);
        pFeatherLayer.i.resize(n);
        pRachisT.f.resize(n);
        pSide.f.resize(n);
        pFeatherUV.f.resize(size_t(totalCvs) * 2);

        UsdGenParamView const *params = ctx.params;
        UsdGenParamField const lenField = params ? params->GetScalarField(kLength, v.length) : UsdGenParamField{v.length};
        UsdGenParamField const liftField = params ? params->GetScalarField(kLift, v.lift) : UsdGenParamField{v.lift};
        UsdGenParamField const azField = params ? params->GetScalarField(kAzimuth, v.azimuth) : UsdGenParamField{v.azimuth};
        UsdGenParamField const archField = params ? params->GetScalarField(kArch, v.arch) : UsdGenParamField{v.arch};
        UsdGenParamField const tipCurveField = params ? params->GetScalarField(kTipCurve, v.tipCurve) : UsdGenParamField{v.tipCurve};
        UsdGenParamField const twistField = params ? params->GetScalarField(kTwist, v.twist) : UsdGenParamField{v.twist};
        UsdGenParamField const rootWField = params ? params->GetScalarField(kRootWidth, v.rootWidth) : UsdGenParamField{v.rootWidth};
        UsdGenParamField const tipWField = params ? params->GetScalarField(kTipWidth, v.tipWidth) : UsdGenParamField{v.tipWidth};

        std::shared_ptr<const UsdGenImagePayload> const lengthImg =
            ImagePayloadOf(ctx, FindBoundMap(ctx, ft.lengthMap));

        bool const hasIds = roots.curveId.size() == n;
        bool const hasPrim = roots.rootPrim.size() == n;
        bool const hasUv = roots.rootUV.size() == n;
        bool const hasT = roots.rootT.size() == n;
        bool const hasN = roots.rootN.size() == n;
        bool const dirNormal = v.direction == Record().Token(kTokSurfaceNormal);
        bool const dirVector = v.direction == Record().Token(kTokVector);

        float const invSeg = 1.0f / float(v.segments);

        for (uint32_t c = 0; c < n; ++c) {
            uint64_t const cid = hasIds ? roots.curveId[c] : uint64_t(c);
            UsdGenVec3f const rootPos(roots.px[c], roots.py[c], roots.pz[c]);
            UsdGenVec2f const uv = hasUv ? roots.rootUV[c] : UsdGenVec2f(0.5f, 0.5f);
            UsdGenVec3f const surfN = SafeNormalize(
                hasN ? roots.rootN[c] : UsdGenVec3f(0.0f, 1.0f, 0.0f),
                UsdGenVec3f(0.0f, 1.0f, 0.0f));
            UsdGenVec3f surfT = hasT ? roots.rootT[c] : UsdGenVec3f(1.0f, 0.0f, 0.0f);
            surfT = SafeNormalize(surfT - surfN * UsdGenDot(surfT, surfN),
                                  std::fabs(surfN[1]) < 0.9f ? UsdGenVec3f(0.0f, 1.0f, 0.0f)
                                                             : UsdGenVec3f(1.0f, 0.0f, 0.0f));
            surfT = SafeNormalize(surfT - surfN * UsdGenDot(surfT, surfN), UsdGenVec3f(1.0f, 0.0f, 0.0f));

            // Base launch direction before lift/azimuth.
            UsdGenVec3f baseDir = surfT;
            if (dirNormal) {
                baseDir = surfN;
            } else if (dirVector) {
                UsdGenVec3f proj = v.directionVector - surfN * UsdGenDot(v.directionVector, surfN);
                if (proj.GetLengthSq() > 1e-8f) baseDir = SafeNormalize(proj, surfT);
                else baseDir = SafeNormalize(v.directionVector, surfT);
            }

            float const azDeg = float(azField.Value(c, c)) +
                                v.azimuthRandom * DrawSigned(int(ctx.seed), cid, kSaltRachisAzimuth);
            float const liftDeg = float(liftField.Value(c, c)) +
                                  v.pitchRandom * DrawSigned(int(ctx.seed), cid, kSaltRachisPitch);

            // Rotate tangent around surface normal by azimuth.
            UsdGenVec3f const dirAz = RotateAxisAngle(baseDir, surfN, azDeg * kDegToRad);
            Frame3 frame = MakeOrthonormalFrame(dirAz, surfN);
            // Lift away from surface around lateral binormal B = T x N (B x T = +N, so +liftRad tilts toward +surfN).
            if (!dirNormal && std::fabs(liftDeg) > 1e-5f) {
                float const liftRad = liftDeg * kDegToRad;
                frame.T = SafeNormalize(RotateAxisAngle(frame.T, frame.B, liftRad), frame.T);
                frame.N = SafeNormalize(UsdGenCross(frame.B, frame.T), frame.N);
            }

            // Compute target rachis length with random range and optional lengthMap.
            float const rLen = v.lengthRandLo +
                               (v.lengthRandHi - v.lengthRandLo) * Draw01(int(ctx.seed), cid, kSaltRachisLength);
            float mapMult = 1.0f;
            if (lengthImg && lengthImg->IsValid()) {
                UsdGenImageSampleOptions opt;
                opt.channel = UsdGenImageChannel::Luminance;
                opt.clampOutput = false;
                mapMult = std::max(0.0f, UsdGenImageSampler::Sample(*lengthImg, uv[0], uv[1], opt));
            }
            float const totalLen = std::max(0.0f, float(lenField.Value(c, c)) * rLen * mapMult);
            float const segLen = totalLen * invSeg;

            float const archRad = float(archField.Value(c, c)) * kDegToRad;
            float const tipCurveRad = float(tipCurveField.Value(c, c)) * kDegToRad;
            float const twistRad = float(twistField.Value(c, c)) * kDegToRad;
            float const rWidth = std::max(0.0f, float(rootWField.Value(c, c)));
            float const tWidth = std::max(0.0f, float(tipWField.Value(c, c)));

            buf.curveId[c] = cid;
            buf.rootPrim[c] = hasPrim ? roots.rootPrim[c] : 0;
            buf.rootUV[c] = uv;
            buf.rootT[c] = frame.T;
            buf.rootN[c] = frame.N;
            buf.rootB[c] = frame.B;

            pFeatherId.i[c] = int32_t(c);
            pFeatherPart.i[c] = kPartRachis;
            pFeatherLayer.i[c] = 0;
            pRachisT.f[c] = 0.0f;
            pSide.f[c] = 0.0f;

            UsdGenVec3f pos = rootPos;
            Frame3 cur = frame;
            size_t const baseCv = size_t(c) * cvCount;
            float prevRamp = v.archRamp.Eval(0.0f);
            for (uint32_t i = 0; i < cvCount; ++i) {
                float const t = float(i) * invSeg;
                size_t const idx = baseCv + i;
                if (i > 0) {
                    float const curRamp = v.archRamp.Eval(t);
                    float const dRamp = curRamp - prevRamp;
                    prevRamp = curRamp;
                    // Arch bends around lateral axis B = T x N (negative rotation droops back toward -N).
                    if (std::fabs(archRad * dRamp) > 1e-7f) {
                        cur.T = SafeNormalize(RotateAxisAngle(cur.T, cur.B, -archRad * dRamp), cur.T);
                        cur.N = SafeNormalize(UsdGenCross(cur.B, cur.T), cur.N);
                    }
                    // Lateral tip curve bends around vane normal N.
                    if (std::fabs(tipCurveRad * invSeg) > 1e-7f) {
                        float const dCurve = tipCurveRad * invSeg * (0.4f + 1.2f * t);
                        cur.T = SafeNormalize(RotateAxisAngle(cur.T, cur.N, dCurve), cur.T);
                        cur.B = SafeNormalize(UsdGenCross(cur.T, cur.N), cur.B);
                    }
                    // Twist rotates vane frame around rachis tangent T.
                    if (std::fabs(twistRad * invSeg) > 1e-7f) {
                        cur.N = SafeNormalize(RotateAxisAngle(cur.N, cur.T, twistRad * invSeg), cur.N);
                        cur.B = SafeNormalize(UsdGenCross(cur.T, cur.N), cur.B);
                    }
                    pos += cur.T * segLen;
                }
                buf.px[idx] = pos[0];
                buf.py[idx] = pos[1];
                buf.pz[idx] = pos[2];
                buf.rest[idx] = pos;
                buf.hairT[idx] = t;
                float const wFactor = Clamp01(v.widthRamp.Eval(t));
                buf.width[idx] = tWidth + (rWidth - tWidth) * wFactor;
                pFeatherUV.f[idx * 2 + 0] = 0.5f;
                pFeatherUV.f[idx * 2 + 1] = t;
            }
        }

        buf.extraCurve.push_back(std::move(pFeatherId));
        buf.extraCurve.push_back(std::move(pFeatherLayer));
        buf.extraCurve.push_back(std::move(pFeatherPart));
        buf.extraCurve.push_back(std::move(pRachisT));
        buf.extraCurve.push_back(std::move(pSide));
        buf.extraCv.push_back(std::move(pFeatherUV));
        return true;
    }

    uint32_t PlanesTouched() const override { return 0; }

    void Evaluate(UsdGenEvalContext const &, UsdGenCapture const &, UsdGenChunkView const &) const override
    {
        // Owning generator: Capture builds the complete CurveSet in cap._buffer.
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<FeatherRachisOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterFeatherRachisOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenFeatherRachis";
    d.displayName = "FeatherRachis";
    d.create = &Create;
    d.countChanges = UsdGenCountsAtLevel(2);
    d.traits = kUsdGenOpGenerator | kUsdGenOpCaptureOwnsRestAndPlanes;
    gInputTypes[0] = UsdGenRootSetTypeName();
    d.inputTypes = UsdGenSpan(gInputTypes);
    d.params = UsdGenSpan(kParams);
    d.mapSlots = UsdGenSpan(kMapSlots);
    d.tokens = UsdGenSpan(kTokens);
    return r.RegisterOp(d);
}

}  // namespace usdGen
