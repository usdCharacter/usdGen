// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenFeathers/ops/featherBarbs.h"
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
    kKeepRachis,
    kBarbsPerSide,
    kBarbDensity,
    kBarbDistribution,
    kBarbSegments,
    kCalamusFraction,
    kDownyFraction,
    kVaneWidth,
    kAsymmetry,
    kVaneProfileKnots,
    kBarbAngle,
    kBarbAngleKnots,
    kBarbCurve,
    kBarbCupping,
    kBarbWidth,
    kBarbTipTaper,
    kRachisWidthScale,
    kBarbRandomLength,
    kBarbRandomAngle,
    kSplitCount,
    kSplitWidth,
    kSplitDepth,
    kDownyCurl,
    kTwistAlongRachis,
    kCount
};

constexpr char const *kDistributions[] = {"uniform", "scattered", "paired"};
constexpr char const *kTokens[] = {"uniform", "scattered", "paired"};
enum Tok : uint32_t { kTokUniform, kTokScattered, kTokPaired };

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kIntGroom{expr::ScalarType::Int32, 1, "int", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatRoot{expr::ScalarType::Float32, 1, "float", D::Groom | D::Primitive};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"surface", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Capture, true, kBoolGroom},
    {"keepRachis", UsdGenParamClass::Topology, true, kBoolGroom},
    {"barbsPerSide", UsdGenParamClass::Topology, true, kIntGroom},
    {"barbDensity", UsdGenParamClass::Topology, true, kFloatGroom},
    {"barbDistribution", UsdGenParamClass::Capture, true, {}, UsdGenSpan(kDistributions)},
    {"barbSegments", UsdGenParamClass::Topology, true, kIntGroom},
    {"calamusFraction", UsdGenParamClass::Capture, true, kFloatRoot},
    {"downyFraction", UsdGenParamClass::Capture, true, kFloatRoot},
    {"vaneWidth", UsdGenParamClass::Capture, true, kFloatRoot},
    {"asymmetry", UsdGenParamClass::Capture, true, kFloatRoot},
    {"vaneProfile:knots", UsdGenParamClass::Capture},
    {"barbAngle", UsdGenParamClass::Capture, true, kFloatRoot},
    {"barbAngle:knots", UsdGenParamClass::Capture},
    {"barbCurve", UsdGenParamClass::Capture, true, kFloatRoot},
    {"barbCupping", UsdGenParamClass::Capture, true, kFloatRoot},
    {"barbWidth", UsdGenParamClass::Capture, true, kFloatRoot},
    {"barbTipTaper", UsdGenParamClass::Capture, true, kFloatGroom},
    {"rachisWidthScale", UsdGenParamClass::Capture, true, kFloatGroom},
    {"barbRandomLength", UsdGenParamClass::Capture, true, kFloatGroom},
    {"barbRandomAngle", UsdGenParamClass::Capture, true, kFloatGroom},
    {"splitCount", UsdGenParamClass::Capture, true, kIntGroom},
    {"splitWidth", UsdGenParamClass::Capture, true, kFloatGroom},
    {"splitDepth", UsdGenParamClass::Capture, true, kFloatGroom},
    {"downyCurl", UsdGenParamClass::Capture, true, kFloatGroom},
    {"twistAlongRachis", UsdGenParamClass::Capture, true, kFloatRoot},
};

struct BarbValues {
    bool keepRachis = true;
    int barbsPerSide = 36;
    float barbDensity = 0.0f;
    UsdGenToken distribution;
    int barbSegments = 6;
    float calamusFraction = 0.14f;
    float downyFraction = 0.18f;
    float vaneWidth = 0.045f;
    float asymmetry = 0.0f;
    float barbAngle = 36.0f;
    float barbCurve = 0.25f;
    float barbCupping = 0.08f;
    float barbWidth = 0.0018f;
    float barbTipTaper = 0.35f;
    float rachisWidthScale = 1.0f;
    float barbRandomLength = 0.04f;
    float barbRandomAngle = 2.0f;
    int splitCount = 2;
    float splitWidth = 0.03f;
    float splitDepth = 0.45f;
    float downyCurl = 0.35f;
    float twistAlongRachis = 0.0f;
    Ramp vaneProfile;
    Ramp angleProfile;
};

BarbValues ReadValues(UsdGenParamView const *p, UsdGenOpRecord const &rec)
{
    BarbValues v;
    v.distribution = rec.Token(kTokUniform);
    if (p) {
        v.keepRachis = p->GetBool(kKeepRachis, true);
        v.barbsPerSide = p->GetInt(kBarbsPerSide, 36);
        v.barbDensity = float(p->GetDouble(kBarbDensity, 0.0));
        v.distribution = p->GetToken(kBarbDistribution, v.distribution);
        v.barbSegments = p->GetInt(kBarbSegments, 6);
        v.calamusFraction = float(p->GetDouble(kCalamusFraction, 0.14));
        v.downyFraction = float(p->GetDouble(kDownyFraction, 0.18));
        v.vaneWidth = float(p->GetDouble(kVaneWidth, 0.045));
        v.asymmetry = float(p->GetDouble(kAsymmetry, 0.0));
        v.barbAngle = float(p->GetDouble(kBarbAngle, 36.0));
        v.barbCurve = float(p->GetDouble(kBarbCurve, 0.25));
        v.barbCupping = float(p->GetDouble(kBarbCupping, 0.08));
        v.barbWidth = float(p->GetDouble(kBarbWidth, 0.0018));
        v.barbTipTaper = float(p->GetDouble(kBarbTipTaper, 0.35));
        v.rachisWidthScale = float(p->GetDouble(kRachisWidthScale, 1.0));
        v.barbRandomLength = float(p->GetDouble(kBarbRandomLength, 0.04));
        v.barbRandomAngle = float(p->GetDouble(kBarbRandomAngle, 2.0));
        v.splitCount = p->GetInt(kSplitCount, 2);
        v.splitWidth = float(p->GetDouble(kSplitWidth, 0.03));
        v.splitDepth = float(p->GetDouble(kSplitDepth, 0.45));
        v.downyCurl = float(p->GetDouble(kDownyCurl, 0.35));
        v.twistAlongRachis = float(p->GetDouble(kTwistAlongRachis, 0.0));
    }
    v.vaneProfile.Load(p, kVaneProfileKnots,
                       {{0.0f, 0.0f}, {0.12f, 0.55f}, {0.35f, 0.96f},
                        {0.72f, 1.0f}, {0.92f, 0.62f}, {1.0f, 0.05f}});
    v.angleProfile.Load(p, kBarbAngleKnots,
                        {{0.0f, 1.35f}, {0.30f, 1.05f}, {0.80f, 0.85f}, {1.0f, 0.45f}});
    return v;
}

bool ValidateValues(BarbValues const &v, UsdGenDiagnostics *diag)
{
    auto err = [&](char const *msg) {
        if (diag) diag->Error(msg);
        return false;
    };
    if (v.barbsPerSide < 1 || v.barbsPerSide > 512)
        return err("UsdGenFeatherBarbs: usdGen:barbsPerSide must be in [1, 512]");
    if (!std::isfinite(v.barbDensity) || v.barbDensity < 0.0f)
        return err("UsdGenFeatherBarbs: usdGen:barbDensity must be finite and >= 0");
    if (v.barbSegments < 1 || v.barbSegments > 64)
        return err("UsdGenFeatherBarbs: usdGen:barbSegments must be in [1, 64]");
    if (!std::isfinite(v.calamusFraction) || v.calamusFraction < 0.0f || v.calamusFraction >= 0.98f)
        return err("UsdGenFeatherBarbs: usdGen:calamusFraction must be in [0, 0.98)");
    if (!std::isfinite(v.downyFraction) || v.downyFraction < 0.0f || v.downyFraction > 1.0f)
        return err("UsdGenFeatherBarbs: usdGen:downyFraction must be in [0, 1]");
    if (!std::isfinite(v.vaneWidth) || v.vaneWidth < 0.0f)
        return err("UsdGenFeatherBarbs: usdGen:vaneWidth must be finite and >= 0");
    if (!std::isfinite(v.asymmetry) || v.asymmetry < -0.9f || v.asymmetry > 0.9f)
        return err("UsdGenFeatherBarbs: usdGen:asymmetry must be in [-0.9, 0.9]");
    if (!std::isfinite(v.barbWidth) || v.barbWidth < 0.0f)
        return err("UsdGenFeatherBarbs: usdGen:barbWidth must be finite and >= 0");
    if (v.splitCount < 0 || v.splitCount > 32)
        return err("UsdGenFeatherBarbs: usdGen:splitCount must be in [0, 32]");
    return true;
}

/// Sample a polyline rachis at normalized arc-length parameter s in [0, 1].
struct RachisSample {
    UsdGenVec3f pos;
    Frame3 frame;
    float width = 0.002f;
};

struct RachisPolyline {
    std::vector<UsdGenVec3f> pts;
    std::vector<float> cumS;      // normalized [0, 1]
    std::vector<Frame3> frames;
    std::vector<float> widths;
    float totalLength = 0.0f;

    void Build(UsdGenCurveSetView const &in, size_t firstCv, size_t count,
               UsdGenVec3f const &rootNHint, float twistRad)
    {
        pts.resize(count);
        widths.resize(count);
        cumS.resize(count, 0.0f);
        frames.resize(count);
        for (size_t i = 0; i < count; ++i) {
            size_t const p = firstCv + i;
            pts[i] = UsdGenVec3f(in.px[p], in.py[p], in.pz[p]);
            widths[i] = p < in.width.size() ? in.width[p] : 0.002f;
            if (i > 0) cumS[i] = cumS[i - 1] + (pts[i] - pts[i - 1]).GetLength();
        }
        totalLength = count > 0 ? cumS.back() : 0.0f;
        if (totalLength > 1e-8f) {
            float const inv = 1.0f / totalLength;
            for (float &s : cumS) s *= inv;
        } else {
            for (size_t i = 0; i < count; ++i)
                cumS[i] = count > 1 ? float(i) / float(count - 1) : 0.0f;
        }
        // Build Bishop rotation-minimizing frames along the rachis.
        UsdGenVec3f t0 = count > 1 ? (pts[1] - pts[0]) : UsdGenVec3f(0.0f, 1.0f, 0.0f);
        frames[0] = MakeOrthonormalFrame(t0, rootNHint);
        for (size_t i = 1; i < count; ++i) {
            UsdGenVec3f ti;
            if (i + 1 < count) ti = pts[i + 1] - pts[i - 1];
            else ti = pts[i] - pts[i - 1];
            frames[i] = TransportFrame(frames[i - 1], ti);
        }
        if (std::fabs(twistRad) > 1e-6f) {
            for (size_t i = 0; i < count; ++i) {
                float const ang = twistRad * cumS[i];
                frames[i].N = SafeNormalize(RotateAxisAngle(frames[i].N, frames[i].T, ang), frames[i].N);
                frames[i].B = SafeNormalize(UsdGenCross(frames[i].T, frames[i].N), frames[i].B);
            }
        }
    }

    RachisSample Sample(float s) const noexcept
    {
        RachisSample out;
        if (pts.empty()) return out;
        if (pts.size() == 1 || s <= 0.0f) {
            out.pos = pts.front();
            out.frame = frames.front();
            out.width = widths.front();
            return out;
        }
        if (s >= 1.0f) {
            out.pos = pts.back();
            out.frame = frames.back();
            out.width = widths.back();
            return out;
        }
        size_t hi = 1;
        while (hi < cumS.size() - 1 && cumS[hi] < s) ++hi;
        size_t const lo = hi - 1;
        float const span = cumS[hi] - cumS[lo];
        float const u = span > 1e-7f ? Clamp01((s - cumS[lo]) / span) : 0.0f;
        out.pos = pts[lo] + (pts[hi] - pts[lo]) * u;
        out.width = widths[lo] + (widths[hi] - widths[lo]) * u;
        UsdGenVec3f const t = SafeNormalize(frames[lo].T * (1.0f - u) + frames[hi].T * u, frames[lo].T);
        UsdGenVec3f const n = SafeNormalize(frames[lo].N * (1.0f - u) + frames[hi].N * u, frames[lo].N);
        out.frame = MakeOrthonormalFrame(t, n);
        return out;
    }
};

struct FeatherBarbsCapture final : public UsdGenCurveCapture {
    uint64_t upTopology = 0;
    uint64_t upValue = 0;
    uint32_t upCurves = 0;
    uint32_t upCvs = 0;

    bool OwnsBuffer() const override { return true; }
    std::unique_ptr<UsdGenCapture> Clone() const override
    {
        return std::make_unique<FeatherBarbsCapture>(*this);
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
        UsdGenRecycleBuffer(_buffer);
        upTopology = upValue = 0;
        upCurves = upCvs = 0;
        return true;
    }
};

class FeatherBarbsOp final : public UsdGenOp {
public:
    explicit FeatherBarbsOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return ValidateValues(ReadValues(&params, Record()), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        BarbValues const v = ReadValues(ctx.params, Record());
        Fnv64 d;
        d.Mix(uint64_t(ctx.seed));
        d.Mix(uint64_t(v.keepRachis));
        d.Mix(uint64_t(v.barbsPerSide));
        d.MixFloat(v.barbDensity);
        d.MixToken(v.distribution);
        d.Mix(uint64_t(v.barbSegments));
        d.MixFloat(v.calamusFraction);
        d.MixFloat(v.downyFraction);
        d.MixFloat(v.vaneWidth);
        d.MixFloat(v.asymmetry);
        d.MixFloat(v.barbAngle);
        d.MixFloat(v.barbCurve);
        d.MixFloat(v.barbCupping);
        d.MixFloat(v.barbWidth);
        d.MixFloat(v.barbTipTaper);
        d.MixFloat(v.rachisWidthScale);
        d.MixFloat(v.barbRandomLength);
        d.MixFloat(v.barbRandomAngle);
        d.Mix(uint64_t(v.splitCount));
        d.MixFloat(v.splitWidth);
        d.MixFloat(v.splitDepth);
        d.MixFloat(v.downyCurl);
        d.MixFloat(v.twistAlongRachis);
        v.vaneProfile.MixDigest(d);
        v.angleProfile.MixDigest(d);
        d.Mix(ctx.upstreamGeneration);
        return d.Epoch(0x4642617262730101ull);
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<FeatherBarbsCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<FeatherBarbsCapture *>(out);
        BarbValues const v = ReadValues(ctx.params, Record());
        if (!ValidateValues(v, diag)) return false;

        UsdGenCurveSetView const up = UsdGenCurveSetView::Of(in.Primary());
        cap.upTopology = up.topologyVersion;
        cap.upValue = up.valueVersion;
        cap.upCurves = up.totalCurves;
        cap.upCvs = up.totalCvs;

        UsdGenCurveBuffer &buf = cap.MutableBuffer();
        UsdGenRecycleBuffer(buf);
        buf.topologyVersion = up.topologyVersion + 1;
        buf.valueVersion = up.valueVersion + 1;

        if (up.totalCurves == 0 || up.totalCvs == 0) {
            buf.totalCurves = 0;
            buf.totalCvs = 0;
            return true;
        }

        // Read optional upstream feather planes (featherId, featherLayer).
        UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
        UsdGenEngineTokens const &et = UsdGenTokens();
        UsdGenPlaneView inFeatherId, inFeatherLayer;
        bool hasInFeatherId = up.FindPlane(ft.featherId, &inFeatherId, nullptr) &&
                              inFeatherId.i.size() == up.totalCurves;
        bool hasInFeatherLayer = up.FindPlane(ft.featherLayer, &inFeatherLayer, nullptr) &&
                                 inFeatherLayer.i.size() == up.totalCurves;

        // Compute per-curve spans of input rachii.
        bool const upRagged = up.cvOffsets.size() == size_t(up.totalCurves) + 1;
        uint32_t const upUniformCvs = (!upRagged && up.totalCurves > 0)
            ? (up.totalCvs / up.totalCurves) : 0u;

        UsdGenParamView const *params = ctx.params;
        UsdGenParamField const calamusField = params ? params->GetScalarField(kCalamusFraction, v.calamusFraction) : UsdGenParamField{v.calamusFraction};
        UsdGenParamField const downyField = params ? params->GetScalarField(kDownyFraction, v.downyFraction) : UsdGenParamField{v.downyFraction};
        UsdGenParamField const vaneWField = params ? params->GetScalarField(kVaneWidth, v.vaneWidth) : UsdGenParamField{v.vaneWidth};
        UsdGenParamField const asymField = params ? params->GetScalarField(kAsymmetry, v.asymmetry) : UsdGenParamField{v.asymmetry};
        UsdGenParamField const angleField = params ? params->GetScalarField(kBarbAngle, v.barbAngle) : UsdGenParamField{v.barbAngle};
        UsdGenParamField const curveField = params ? params->GetScalarField(kBarbCurve, v.barbCurve) : UsdGenParamField{v.barbCurve};
        UsdGenParamField const cupField = params ? params->GetScalarField(kBarbCupping, v.barbCupping) : UsdGenParamField{v.barbCupping};
        UsdGenParamField const barbWField = params ? params->GetScalarField(kBarbWidth, v.barbWidth) : UsdGenParamField{v.barbWidth};
        UsdGenParamField const twistField = params ? params->GetScalarField(kTwistAlongRachis, v.twistAlongRachis) : UsdGenParamField{v.twistAlongRachis};

        bool const isScattered = v.distribution == Record().Token(kTokScattered);
        bool const isPaired = v.distribution == Record().Token(kTokPaired);
        uint32_t const barbCvCount = uint32_t(v.barbSegments) + 1u;
        float const invBarbSeg = 1.0f / float(v.barbSegments);

        // First pass: build polylines and count exact curves & CVs for one clean allocation.
        std::vector<RachisPolyline> rachii(up.totalCurves);
        std::vector<uint32_t> barbsPerRachisSide(up.totalCurves, 0);
        uint32_t outCurves = 0;
        uint32_t outCvs = 0;
        bool needRagged = false;
        uint32_t firstCurveCvs = 0;

        for (uint32_t r = 0; r < up.totalCurves; ++r) {
            size_t const rFirst = upRagged ? size_t(up.cvOffsets[r]) : size_t(r) * upUniformCvs;
            size_t const rCount = upRagged ? (size_t(up.cvOffsets[r + 1]) - rFirst) : size_t(upUniformCvs);
            if (rCount < 2) continue;

            UsdGenVec3f const rootN = r < up.rootN.size() ? up.rootN[r] : UsdGenVec3f(0.0f, 1.0f, 0.0f);
            float const twistRad = float(twistField.Value(r, rFirst)) * kDegToRad;
            rachii[r].Build(up, rFirst, rCount, rootN, twistRad);

            uint32_t nSide = uint32_t(v.barbsPerSide);
            if (v.barbDensity > 0.0f) {
                nSide = uint32_t(std::clamp(int(std::lround(v.barbDensity * rachii[r].totalLength)), 2, 512));
            }
            barbsPerRachisSide[r] = nSide;

            if (v.keepRachis) {
                if (outCurves == 0) firstCurveCvs = uint32_t(rCount);
                else if (uint32_t(rCount) != firstCurveCvs) needRagged = true;
                outCurves += 1;
                outCvs += uint32_t(rCount);
            }
            if (outCurves == 0) firstCurveCvs = barbCvCount;
            else if (barbCvCount != firstCurveCvs) needRagged = true;
            outCurves += 2 * nSide;
            outCvs += 2 * nSide * barbCvCount;
        }

        buf.totalCurves = outCurves;
        buf.totalCvs = outCvs;
        if (outCurves == 0) return true;

        buf.px.resize(outCvs);
        buf.py.resize(outCvs);
        buf.pz.resize(outCvs);
        buf.rest.resize(outCvs);
        buf.width.resize(outCvs);
        buf.hairT.resize(outCvs);
        buf.curveId.resize(outCurves);
        buf.rootPrim.resize(outCurves);
        buf.rootUV.resize(outCurves);
        buf.rootT.resize(outCurves);
        buf.rootN.resize(outCurves);
        buf.rootB.resize(outCurves);
        if (needRagged) buf.cvOffsets.resize(size_t(outCurves) + 1);

        UsdGenPlane pFeatherId{ft.featherId, et.uniform, et.int_, 1, {}, {}};
        UsdGenPlane pFeatherPart{ft.featherPart, et.uniform, et.int_, 1, {}, {}};
        UsdGenPlane pFeatherLayer{ft.featherLayer, et.uniform, et.int_, 1, {}, {}};
        UsdGenPlane pRachisT{ft.featherRachisT, et.uniform, et.float_, 1, {}, {}};
        UsdGenPlane pSide{ft.featherSide, et.uniform, et.float_, 1, {}, {}};
        UsdGenPlane pFeatherUV{ft.featherUV, et.vertex, et.float_, 2, {}, {}};

        pFeatherId.i.resize(outCurves);
        pFeatherPart.i.resize(outCurves);
        pFeatherLayer.i.resize(outCurves);
        pRachisT.f.resize(outCurves);
        pSide.f.resize(outCurves);
        pFeatherUV.f.resize(size_t(outCvs) * 2);

        uint32_t curCurve = 0;
        uint32_t curCv = 0;
        std::vector<float> splitPos;
        splitPos.reserve(size_t(std::max(v.splitCount, 0)));

        for (uint32_t r = 0; r < up.totalCurves; ++r) {
            RachisPolyline const &rp = rachii[r];
            if (rp.pts.size() < 2) continue;

            size_t const rFirst = upRagged ? size_t(up.cvOffsets[r]) : size_t(r) * upUniformCvs;
            int32_t const fid = hasInFeatherId ? inFeatherId.i[r] : int32_t(r);
            int32_t const flayer = hasInFeatherLayer ? inFeatherLayer.i[r] : 0;
            uint64_t const baseId = r < up.curveId.size() ? up.curveId[r] : uint64_t(r);
            int32_t const rootPrim = r < up.rootPrim.size() ? up.rootPrim[r] : 0;
            UsdGenVec2f const rootUv = r < up.rootUV.size() ? up.rootUV[r] : UsdGenVec2f(0.5f, 0.5f);
            UsdGenVec3f const rootT = r < up.rootT.size() ? up.rootT[r] : rp.frames.front().T;
            UsdGenVec3f const rootN = r < up.rootN.size() ? up.rootN[r] : rp.frames.front().N;
            UsdGenVec3f const rootB = r < up.rootB.size() ? up.rootB[r] : rp.frames.front().B;

            // 1. Optionally emit the central rachis curve.
            if (v.keepRachis) {
                uint32_t const rCount = uint32_t(rp.pts.size());
                if (needRagged) buf.cvOffsets[curCurve] = int(curCv);
                buf.curveId[curCurve] = baseId * 2049ull;
                buf.rootPrim[curCurve] = rootPrim;
                buf.rootUV[curCurve] = rootUv;
                buf.rootT[curCurve] = rootT;
                buf.rootN[curCurve] = rootN;
                buf.rootB[curCurve] = rootB;
                pFeatherId.i[curCurve] = fid;
                pFeatherPart.i[curCurve] = kPartRachis;
                pFeatherLayer.i[curCurve] = flayer;
                pRachisT.f[curCurve] = 0.0f;
                pSide.f[curCurve] = 0.0f;

                for (uint32_t i = 0; i < rCount; ++i) {
                    uint32_t const dst = curCv + i;
                    buf.px[dst] = rp.pts[i][0];
                    buf.py[dst] = rp.pts[i][1];
                    buf.pz[dst] = rp.pts[i][2];
                    buf.rest[dst] = rp.pts[i];
                    buf.width[dst] = rp.widths[i] * v.rachisWidthScale;
                    buf.hairT[dst] = rp.cumS[i];
                    pFeatherUV.f[size_t(dst) * 2 + 0] = 0.5f;
                    pFeatherUV.f[size_t(dst) * 2 + 1] = rp.cumS[i];
                }
                curCurve += 1;
                curCv += rCount;
            }

            // 2. Emit left (side = -1) and right (side = +1) barbs along rachis.
            float const calamus = Clamp(float(calamusField.Value(r, rFirst)), 0.0f, 0.95f);
            float const downySpan = Clamp(float(downyField.Value(r, rFirst)), 0.0f, 1.0f - calamus);
            float const vaneW = std::max(0.0f, float(vaneWField.Value(r, rFirst)));
            float const asym = Clamp(float(asymField.Value(r, rFirst)), -0.85f, 0.85f);
            float const baseAngleDeg = Clamp(float(angleField.Value(r, rFirst)), 5.0f, 89.0f);
            float const barbCurveAmt = float(curveField.Value(r, rFirst));
            float const cuppingAmt = float(cupField.Value(r, rFirst));
            float const bWidth = std::max(0.0f, float(barbWField.Value(r, rFirst)));
            uint32_t const nSide = barbsPerRachisSide[r];
            float const activeSpan = std::max(1e-4f, 1.0f - calamus);

            for (int sideIdx = 0; sideIdx < 2; ++sideIdx) {
                float const side = sideIdx == 0 ? -1.0f : 1.0f;
                float const sideWidthScale = sideIdx == 0 ? (1.0f - asym) : (1.0f + asym);

                // Deterministic split locations along the pennaceous zone of this vane side.
                splitPos.clear();
                for (int sIdx = 0; sIdx < v.splitCount; ++sIdx) {
                    uint64_t const sk = (baseId << 8) ^ uint64_t(sideIdx * 64 + sIdx);
                    float const sp = calamus + downySpan +
                                     (1.0f - calamus - downySpan) *
                                         (0.15f + 0.72f * Draw01(int(ctx.seed), sk, kSaltBarbSplit));
                    splitPos.push_back(sp);
                }

                for (uint32_t b = 0; b < nSide; ++b) {
                    uint64_t const barbKey = baseId * 2049ull + uint64_t(sideIdx) * 1024ull + uint64_t(b) + 1ull;

                    // Normalized position along the active barb zone [0, 1].
                    float uZone = nSide > 1 ? float(b) / float(nSide - 1) : 0.5f;
                    if (isScattered) {
                        float const jitter = (0.42f / float(std::max(nSide, 1u))) *
                                             DrawSigned(int(ctx.seed), barbKey, kSaltBarbPos);
                        uZone = Clamp01(uZone + jitter);
                    } else if (!isPaired && sideIdx == 1 && nSide > 1) {
                        // Subtle natural stagger between left & right sides.
                        uZone = Clamp01(uZone + 0.35f / float(nSide));
                    }

                    float const attachS = Clamp(calamus + uZone * activeSpan, 0.0f, 0.995f);
                    bool const isDowny = downySpan > 1e-4f && attachS < (calamus + downySpan);
                    float const downyBlend = isDowny
                        ? Clamp01(1.0f - (attachS - calamus) / std::max(downySpan, 1e-4f))
                        : 0.0f;

                    RachisSample const rs = rp.Sample(attachS);
                    float const profile = std::max(0.0f, v.vaneProfile.Eval(uZone));
                    float const angleMult = std::max(0.15f, v.angleProfile.Eval(uZone));

                    // Evaluate barbule splits (notch parting & slight barb recession).
                    float splitAngleOffset = 0.0f;
                    float splitLenScale = 1.0f;
                    if (!isDowny && !splitPos.empty() && v.splitWidth > 1e-4f) {
                        for (float sp : splitPos) {
                            float const ds = attachS - sp;
                            float const ad = std::fabs(ds);
                            if (ad < v.splitWidth) {
                                float const w = 1.0f - ad / v.splitWidth;
                                float const sign = ds >= 0.0f ? 1.0f : -1.0f;
                                // Part barbs away from the split center.
                                splitAngleOffset += sign * w * v.splitDepth * 14.0f;
                                splitLenScale *= 1.0f - 0.18f * v.splitDepth * w * w;
                            }
                        }
                    }

                    float const randLen = 1.0f + v.barbRandomLength *
                                          DrawSigned(int(ctx.seed), barbKey, kSaltBarbLength);
                    float const randAng = v.barbRandomAngle *
                                          DrawSigned(int(ctx.seed), barbKey, kSaltBarbAngle);

                    // Downy barbs are slightly more splayed, wispy, and irregular.
                    float const effAngleDeg = Clamp(
                        baseAngleDeg * angleMult + splitAngleOffset + randAng + downyBlend * 18.0f,
                        6.0f, 88.0f);
                    float const effAngleRad = effAngleDeg * kDegToRad;
                    float const barbLen = std::max(
                        1e-5f,
                        vaneW * sideWidthScale * profile * splitLenScale * randLen *
                            (1.0f - 0.25f * downyBlend));

                    // Launch direction in the local vane plane spanned by (T, side * B).
                    UsdGenVec3f const outLateral = rs.frame.B * side;
                    UsdGenVec3f const dir0 = SafeNormalize(
                        rs.frame.T * std::cos(effAngleRad) + outLateral * std::sin(effAngleRad),
                        outLateral);
                    UsdGenVec3f const vaneN = rs.frame.N;

                    if (needRagged) buf.cvOffsets[curCurve] = int(curCv);
                    buf.curveId[curCurve] = barbKey;
                    buf.rootPrim[curCurve] = rootPrim;
                    buf.rootUV[curCurve] = rootUv;
                    buf.rootT[curCurve] = dir0;
                    buf.rootN[curCurve] = vaneN;
                    buf.rootB[curCurve] = SafeNormalize(UsdGenCross(dir0, vaneN), rs.frame.T);

                    pFeatherId.i[curCurve] = fid;
                    pFeatherPart.i[curCurve] = isDowny ? kPartDownyBarb
                                                       : (sideIdx == 0 ? kPartLeftBarb : kPartRightBarb);
                    pFeatherLayer.i[curCurve] = flayer;
                    pRachisT.f[curCurve] = attachS;
                    pSide.f[curCurve] = side;

                    float const downyPhase = Draw01(int(ctx.seed), barbKey, kSaltBarbDowny) * kTwoPi;
                    float const downyLift = DrawSigned(int(ctx.seed), barbKey + 17ull, kSaltBarbDowny);
                    // Start barb slightly embedded inside the rachis edge so there is zero seam gap.
                    UsdGenVec3f const attachPos = rs.pos + outLateral * (rs.width * 0.28f);

                    for (uint32_t i = 0; i < barbCvCount; ++i) {
                        float const bt = float(i) * invBarbSeg;
                        uint32_t const dst = curCv + i;

                        // Pennaceous barbs curve gently forward toward the feather tip along bt^2,
                        // and cup transversely along -vaneN proportional to bt^2.
                        float const along = barbLen * bt;
                        float const forwardSweep = barbCurveAmt * barbLen * bt * bt * (1.0f - 0.6f * downyBlend);
                        float const cupDrop = -cuppingAmt * barbLen * bt * bt * (1.0f - downyBlend);

                        UsdGenVec3f pt = attachPos + dir0 * along + rs.frame.T * forwardSweep + vaneN * cupDrop;

                        // Downy zone adds 3D organic curl and lofting.
                        if (downyBlend > 0.0f && v.downyCurl > 0.0f) {
                            float const curlAmp = v.downyCurl * downyBlend * barbLen * 0.28f * bt * bt;
                            float const wave = std::sin(bt * 4.5f + downyPhase);
                            float const loft = std::cos(bt * 3.1f + downyPhase) + 0.45f * downyLift;
                            pt += rs.frame.T * (wave * curlAmp) + vaneN * (loft * curlAmp);
                        }

                        buf.px[dst] = pt[0];
                        buf.py[dst] = pt[1];
                        buf.pz[dst] = pt[2];
                        buf.rest[dst] = pt;
                        buf.hairT[dst] = bt;

                        float const taper = 1.0f - (1.0f - Clamp01(v.barbTipTaper)) * bt;
                        float const downyThin = 1.0f - 0.35f * downyBlend;
                        buf.width[dst] = bWidth * taper * downyThin;

                        // Feather-local 2D UV coordinate (u in [0,1] across full vane, v in [0,1] base->tip).
                        float const maxSideW = std::max(vaneW * std::max(1.0f - asym, 1.0f + asym), 1e-5f);
                        float const lateralFrac = Clamp01((barbLen * std::sin(effAngleRad) * bt) / maxSideW);
                        float const featherU = Clamp01(0.5f + 0.5f * side * lateralFrac);
                        float const deltaV = rp.totalLength > 1e-5f
                            ? (along * std::cos(effAngleRad) + forwardSweep) / rp.totalLength
                            : 0.0f;
                        float const featherV = Clamp01(attachS + deltaV);
                        pFeatherUV.f[size_t(dst) * 2 + 0] = featherU;
                        pFeatherUV.f[size_t(dst) * 2 + 1] = featherV;
                    }

                    curCurve += 1;
                    curCv += barbCvCount;
                }
            }
        }

        if (needRagged) buf.cvOffsets[curCurve] = int(curCv);

        buf.extraCurve.push_back(std::move(pFeatherId));
        buf.extraCurve.push_back(std::move(pFeatherLayer));
        buf.extraCurve.push_back(std::move(pFeatherPart));
        buf.extraCurve.push_back(std::move(pRachisT));
        buf.extraCurve.push_back(std::move(pSide));
        buf.extraCv.push_back(std::move(pFeatherUV));
        return true;
    }

    uint32_t PlanesTouched() const override { return 0; }

    void Evaluate(UsdGenEvalContext const &, UsdGenCapture const &, UsdGenChunkView const &) const override {}
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<FeatherBarbsOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterFeatherBarbsOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenFeatherBarbs";
    d.displayName = "FeatherBarbs";
    d.create = &Create;
    d.countChanges = UsdGenCountsAtLevel(1) | UsdGenCountsAtLevel(2);
    d.traits = kUsdGenOpGenerator | kUsdGenOpCaptureOwnsRestAndPlanes;
    d.params = UsdGenSpan(kParams);
    d.tokens = UsdGenSpan(kTokens);
    return r.RegisterOp(d);
}

}  // namespace usdGen
