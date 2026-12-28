// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenScaleStyle — Organic scale styling on UsdGenScaleSet: progressive
// flare along flow/UV, roll wave rippling, 3-axis pitch/yaw/roll breakup,
// non-uniform size & aspect jitter, coherent 2D lift noise, brick row shift,
// and deterministic battle wear / chipped edges (`scaleWear`).
#include "usdGenScales/ops/scaleStyle.h"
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
#include <memory>
#include <vector>

namespace usdGen {

namespace {

using namespace scales;
using D = expr::Domain;

enum Param : UsdGenParamSlot {
    kInput,
    kSeed,
    kEnabled,
    kMask,
    kFlare,
    kFlareRamp,
    kRollWave,
    kWaveFrequency,
    kPitchJitter,
    kYawJitter,
    kRollJitter,
    kSizeJitter,
    kAspectJitter,
    kLiftNoise,
    kNoiseFrequency,
    kRowShift,
    kEdgeWear,
    kChippedFraction,
    kCount
};

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatAll{expr::ScalarType::Float32, 1, "float", D::Groom | D::Primitive};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Value, true, kBoolGroom},
    {"mask", UsdGenParamClass::Value, true, kFloatAll},
    {"flare", UsdGenParamClass::Capture, true, kFloatGroom},
    {"flare:knots", UsdGenParamClass::Capture},
    {"rollWave", UsdGenParamClass::Capture, true, kFloatGroom},
    {"waveFrequency", UsdGenParamClass::Capture, true, kFloatGroom},
    {"pitchJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"yawJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"rollJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"sizeJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"aspectJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"liftNoise", UsdGenParamClass::Capture, true, kFloatGroom},
    {"noiseFrequency", UsdGenParamClass::Capture, true, kFloatGroom},
    {"rowShift", UsdGenParamClass::Capture, true, kFloatGroom},
    {"edgeWear", UsdGenParamClass::Capture, true, kFloatGroom},
    {"chippedFraction", UsdGenParamClass::Capture, true, kFloatGroom},
};

UsdGenPlaneDecl const kOutputs[] = {
    {"scaleWear", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 1},
};

char const *gTypes[1] = {nullptr};

struct StyleValues {
    float flare = 0.0f;
    Ramp flareRamp;
    float rollWave = 0.0f;
    float waveFrequency = 4.0f;
    float pitchJitter = 0.0f;
    float yawJitter = 0.0f;
    float rollJitter = 0.0f;
    float sizeJitter = 0.0f;
    float aspectJitter = 0.0f;
    float liftNoise = 0.0f;
    float noiseFrequency = 4.0f;
    float rowShift = 0.0f;
    float edgeWear = 0.0f;
    float chippedFraction = 0.0f;
};

StyleValues ReadValues(UsdGenParamView const *p)
{
    StyleValues v;
    if (p) {
        v.flare = float(p->GetDouble(kFlare, 0.0));
        v.rollWave = float(p->GetDouble(kRollWave, 0.0));
        v.waveFrequency = std::max(0.01f, float(p->GetDouble(kWaveFrequency, 4.0)));
        v.pitchJitter = std::max(0.0f, float(p->GetDouble(kPitchJitter, 0.0)));
        v.yawJitter = std::max(0.0f, float(p->GetDouble(kYawJitter, 0.0)));
        v.rollJitter = std::max(0.0f, float(p->GetDouble(kRollJitter, 0.0)));
        v.sizeJitter = Clamp(float(p->GetDouble(kSizeJitter, 0.0)), 0.0f, 0.95f);
        v.aspectJitter = Clamp(float(p->GetDouble(kAspectJitter, 0.0)), 0.0f, 0.95f);
        v.liftNoise = float(p->GetDouble(kLiftNoise, 0.0));
        v.noiseFrequency = std::max(0.01f, float(p->GetDouble(kNoiseFrequency, 4.0)));
        v.rowShift = float(p->GetDouble(kRowShift, 0.0));
        v.edgeWear = Clamp01(float(p->GetDouble(kEdgeWear, 0.0)));
        v.chippedFraction = Clamp01(float(p->GetDouble(kChippedFraction, 0.0)));
    }
    v.flareRamp.Load(p, kFlareRamp, {{0.0f, 1.0f}, {1.0f, 1.0f}});
    return v;
}

bool Validate(StyleValues const &v, UsdGenDiagnostics *diag)
{
    char const *err = nullptr;
    if (!std::isfinite(v.flare) || std::fabs(v.flare) > 90.0f)
        err = "ScaleStyle: flare must be in [-90, 90] degrees";
    if (err && diag) diag->Error(err);
    return !err;
}

class ScaleStyleCapture final : public UsdGenCapture {
public:
    UsdGenRef<const UsdGenElementSet> set;
    std::vector<float> posOut;   // n * 3
    std::vector<float> sizeOut;  // n * 3
    std::vector<float> wearOut;  // n
    uint64_t upTopology = 0, upValue = 0;
    uint32_t upCount = 0;

    UsdGenRef<const UsdGenElementSet> Output() const override { return set; }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        return in.topologyVersion == upTopology && in.valueVersion == upValue && in.count[1] == upCount;
    }
    std::unique_ptr<UsdGenCapture> Clone() const override { return std::make_unique<ScaleStyleCapture>(*this); }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        set = {};
        posOut.clear();
        sizeOut.clear();
        wearOut.clear();
        upTopology = upValue = 0;
        upCount = 0;
        return true;
    }
};

class ScaleStyleOp final : public UsdGenOp {
public:
    explicit ScaleStyleOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return Validate(ReadValues(&params), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        StyleValues const v = ReadValues(ctx.params);
        Digest d;
        d.MixU64(ctx.seed);
        d.MixFloat(v.flare);
        v.flareRamp.Mix(d);
        d.MixFloat(v.rollWave);
        d.MixFloat(v.waveFrequency);
        d.MixFloat(v.pitchJitter);
        d.MixFloat(v.yawJitter);
        d.MixFloat(v.rollJitter);
        d.MixFloat(v.sizeJitter);
        d.MixFloat(v.aspectJitter);
        d.MixFloat(v.liftNoise);
        d.MixFloat(v.noiseFrequency);
        d.MixFloat(v.rowShift);
        d.MixFloat(v.edgeWear);
        d.MixFloat(v.chippedFraction);
        return d.Finish();
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<ScaleStyleCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<ScaleStyleCapture *>(out);
        StyleValues const v = ReadValues(ctx.params);
        if (!Validate(v, diag)) return false;

        UsdGenElementSetView const &primary = in.Primary();
        uint32_t const n = primary.channels ? primary.count[1] : 0u;
        if (n && !UsdGenIsScaleSet(primary)) {
            if (diag) diag->Error("ScaleStyle: input is not a ScaleSet");
            return false;
        }
        cap.upTopology = primary.topologyVersion;
        cap.upValue = primary.valueVersion;
        cap.upCount = n;
        cap.posOut.assign(size_t(n) * 3, 0.0f);
        cap.sizeOut.assign(size_t(n) * 3, 1.0f);
        cap.wearOut.assign(n, 0.0f);

        UsdGenSlot const written[1] = {kScaleOrient};
        UsdGenWriteSet w = BeginScaleCaptureWrite(
            UsdGenScaleSetLayout(), primary, n,
            UsdGenSpan<const UsdGenSlot>(written, 1));

        if (n > 0) {
            float const *px = primary.Column<float>(kScalePx);
            float const *py = primary.Column<float>(kScalePy);
            float const *pz = primary.Column<float>(kScalePz);
            float const *orientIn = primary.Column<float>(kScaleOrient);
            float const *sizeIn = primary.Column<float>(kScaleSize);
            float const *uvIn = primary.Column<float>(kScaleUv);
            uint64_t const *ids = primary.Column<uint64_t>(kScaleId);

            UsdGenScaleTokenTable const &st = UsdGenScaleTokens();
            UsdGenSlot const flowSlot = FindChannelSlot(primary, st.scaleFlowT);
            float const *flowIn = (flowSlot != kUsdGenNoSlot && primary.Has(flowSlot))
                ? primary.Column<float>(flowSlot) : nullptr;

            UsdGenSpan<float> const orientOut = w.Write<float>(kScaleOrient);

            for (uint32_t c = 0; c < n; ++c) {
                uint64_t const sid = ids ? ids[c] : uint64_t(c);
                float const u = uvIn ? uvIn[size_t(c) * 2 + 0] : 0.5f;
                float const vv = uvIn ? uvIn[size_t(c) * 2 + 1] : 0.5f;
                float const ft = flowIn ? Clamp01(flowIn[c]) : vv;

                V3 pos{px[c], py[c], pz[c]};
                Quat q{orientIn[size_t(c) * 4 + 0], orientIn[size_t(c) * 4 + 1],
                       orientIn[size_t(c) * 4 + 2], orientIn[size_t(c) * 4 + 3]};
                V3 T, N, B;
                FrameAxes(q, T, N, B);

                float const sx0 = sizeIn[size_t(c) * 3 + 0];
                float const sy0 = sizeIn[size_t(c) * 3 + 1];
                float const sz0 = sizeIn[size_t(c) * 3 + 2];

                // Progressive flare + coherent 2D billow noise + jittered pitch/yaw/roll.
                float const n2d = (Fbm2D(u * v.noiseFrequency, vv * v.noiseFrequency,
                                         uint32_t(ctx.seed) ^ kSaltStyleNoise, 3) - 0.5f) * 2.0f;
                float const flareDeg = v.flare * v.flareRamp.Eval(ft);
                float const pitchDeg = flareDeg + v.liftNoise * 16.0f * n2d +
                                       v.pitchJitter * Signed(ctx.seed, sid, kSaltStylePitch);
                float const yawDeg = v.yawJitter * Signed(ctx.seed, sid, kSaltStyleYaw);
                float const waveDeg = v.rollWave * std::sin((u * v.waveFrequency + vv * 0.5f) * kTwoPi);
                float const rollDeg = waveDeg + v.rollJitter * Signed(ctx.seed, sid, kSaltStyleRoll);

                if (std::fabs(pitchDeg) > 1e-5f) q = Canonical(Mul(q, AxisAngle(2, pitchDeg)));
                if (std::fabs(yawDeg) > 1e-5f) q = Canonical(Mul(q, AxisAngle(1, yawDeg)));
                if (std::fabs(rollDeg) > 1e-5f) q = Canonical(Mul(q, AxisAngle(0, rollDeg)));

                // Optional coherent lift displacement & brick-like row stagger.
                if (std::fabs(v.liftNoise) > 1e-5f) {
                    pos = Add(pos, Mul(N, std::max(0.0f, n2d * v.liftNoise * sx0 * 0.15f)));
                }
                if (std::fabs(v.rowShift) > 1e-5f) {
                    float const stagger = ((int(std::floor(vv * 16.0f)) & 1) ? 0.5f : -0.5f) * v.rowShift * sz0;
                    pos = Add(pos, Mul(B, stagger));
                }

                // Deterministic battle wear / chipped scales.
                float const wearDraw = UsdGenDraw01(int(ctx.seed), sid, kSaltStyleWear);
                bool const chipped = v.chippedFraction > 0.0f && wearDraw < v.chippedFraction;
                float wear = v.edgeWear * (0.4f + 0.6f * Fbm2D(u * 6.0f + 3.1f, vv * 6.0f, uint32_t(ctx.seed), 2));
                if (chipped) {
                    wear = Clamp01(wear + 0.65f);
                    q = Canonical(Mul(q, AxisAngle(2, 6.0f * Signed(ctx.seed, sid + 17ull, kSaltStyleWear))));
                }
                cap.wearOut[c] = Clamp01(wear);

                // Size & aspect ratio breakup (chipped scales slightly shortened).
                float const sMult = 1.0f + v.sizeJitter * Signed(ctx.seed, sid, kSaltJitterSize);
                float const aDraw = v.aspectJitter * Signed(ctx.seed, sid, kSaltStyleAspect);
                float const chipLen = chipped ? 0.86f : 1.0f;
                cap.sizeOut[size_t(c) * 3 + 0] = std::max(1e-4f, sx0 * sMult * (1.0f + aDraw) * chipLen);
                cap.sizeOut[size_t(c) * 3 + 1] = std::max(1e-4f, sy0 * sMult);
                cap.sizeOut[size_t(c) * 3 + 2] = std::max(1e-4f, sz0 * sMult * (1.0f - aDraw * 0.5f));

                cap.posOut[size_t(c) * 3 + 0] = pos.x;
                cap.posOut[size_t(c) * 3 + 1] = pos.y;
                cap.posOut[size_t(c) * 3 + 2] = pos.z;

                orientOut[size_t(c) * 4 + 0] = q.i;
                orientOut[size_t(c) * 4 + 1] = q.j;
                orientOut[size_t(c) * 4 + 2] = q.k;
                orientOut[size_t(c) * 4 + 3] = q.w;
            }
        }

        cap.set = std::move(w).Seal();
        return true;
    }

    uint32_t PlanesTouched() const override { return kPlanePoints | kPlaneWidths; }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        auto const &cap = static_cast<ScaleStyleCapture const &>(captureIn);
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
        float *wearOut = (chunk.emittedCount > 0 && chunk.emitted && chunk.out)
            ? static_cast<float *>(chunk.out[chunk.emitted[0]]) : nullptr;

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
            for (int k = 0; k < 3; ++k) {
                float const s0 = inSz[size_t(i) * 3 + k];
                float const s1 = (e * 3 + k < cap.sizeOut.size()) ? cap.sizeOut[e * 3 + k] : s0;
                outSz[size_t(i) * 3 + k] = s0 + (s1 - s0) * m;
            }
            if (wearOut) wearOut[i] = (e < cap.wearOut.size() ? cap.wearOut[e] : 0.0f) * m;
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<ScaleStyleOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterScaleStyleOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenScaleStyle";
    d.displayName = "ScaleStyle";
    d.create = &Create;
    gTypes[0] = UsdGenScaleSetTypeName();
    d.inputTypes = UsdGenSpan(gTypes);
    d.outputType = UsdGenScaleSetTypeName();
    d.params = UsdGenSpan(kParams);
    d.outputPlanes = UsdGenSpan(kOutputs);
    return r.RegisterOp(d);
}

}  // namespace usdGen
