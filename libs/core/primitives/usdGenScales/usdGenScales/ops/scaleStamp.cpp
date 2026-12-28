// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// UsdGenScaleStamp — 2D macro texture stamping & procedural scale coloration
// for UsdGenScaleSet. Supports surfaceColorMap (rootUV) stamping, 6 procedural
// reptile/fish/armor patterns (gradient, banded, diamond, spotted, mottled,
// iridescent), imbrication layer depth shading, per-scale HSV jitter, and
// metallic/roughness/iridescence look channels published to Hydra instances.
#include "usdGenScales/ops/scaleStamp.h"
#include "usdGenScales/ops/scaleMath.h"
#include "usdGenScales/scaleTokens.h"
#include "usdGenScales/types/scaleSet.h"

#include "usdGen/api/diagnostics.h"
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
    kStampMode,
    kPattern,
    kBaseColor,
    kSecondaryColor,
    kAccentColor,
    kPatternFrequency,
    kPatternContrast,
    kSurfaceBlend,
    kLayerShading,
    kRoughness,
    kRoughnessJitter,
    kMetallic,
    kIridescence,
    kHueJitter,
    kSaturationJitter,
    kValueJitter,
    kSurfaceColorMap,
    kCount
};

enum Tok : uint8_t {
    kTokProcedural,
    kTokSurfaceMap,
    kTokBlend,
    kTokGradient,
    kTokBanded,
    kTokDiamond,
    kTokSpotted,
    kTokMottled,
    kTokIridescent,
    kTokCount
};

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatAll{expr::ScalarType::Float32, 1, "float", D::Groom | D::Primitive};
constexpr UsdGenExprAdmission kVec3Groom{expr::ScalarType::Float32, 3, "vector3f", D::Groom};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Value, true, kBoolGroom},
    {"mask", UsdGenParamClass::Value, true, kFloatAll},
    {"stampMode", UsdGenParamClass::Capture},
    {"pattern", UsdGenParamClass::Capture},
    {"baseColor", UsdGenParamClass::Capture, true, kVec3Groom},
    {"secondaryColor", UsdGenParamClass::Capture, true, kVec3Groom},
    {"accentColor", UsdGenParamClass::Capture, true, kVec3Groom},
    {"patternFrequency", UsdGenParamClass::Capture, true, kFloatGroom},
    {"patternContrast", UsdGenParamClass::Capture, true, kFloatGroom},
    {"surfaceBlend", UsdGenParamClass::Capture, true, kFloatGroom},
    {"layerShading", UsdGenParamClass::Capture, true, kFloatGroom},
    {"roughness", UsdGenParamClass::Capture, true, kFloatGroom},
    {"roughnessJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"metallic", UsdGenParamClass::Capture, true, kFloatGroom},
    {"iridescence", UsdGenParamClass::Capture, true, kFloatGroom},
    {"hueJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"saturationJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"valueJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"surfaceColorMap", UsdGenParamClass::Capture},
};

UsdGenMapSlotDecl const kMapSlots[] = {
    {"usdGen:surfaceColorMap"},
};

UsdGenPlaneDecl const kOutputs[] = {
    {"displayColor", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 3},
    {"scaleRoughness", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 1},
    {"scaleIridescence", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 1},
    {"scaleMetallic", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 1},
    {"scalePattern", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 1},
    {"scaleRootUV", UsdGenPlaneRate::Uniform, UsdGenPlaneScalar::Float, 2},
};

char const *const kTokens[kTokCount] = {
    "procedural", "surfaceMap", "blend",
    "gradient", "banded", "diamond", "spotted", "mottled", "iridescent",
};
char const *gTypes[1] = {nullptr};

struct StampValues {
    UsdGenToken stampMode;
    UsdGenToken pattern;
    V3 baseColor{0.18f, 0.44f, 0.28f};
    V3 secondaryColor{0.06f, 0.12f, 0.08f};
    V3 accentColor{0.78f, 0.68f, 0.28f};
    float patternFrequency = 4.5f;
    float patternContrast = 0.85f;
    float surfaceBlend = 0.85f;
    float layerShading = 0.12f;
    float roughness = 0.28f;
    float roughnessJitter = 0.08f;
    float metallic = 0.05f;
    float iridescence = 0.25f;
    float hueJitter = 0.02f;
    float saturationJitter = 0.06f;
    float valueJitter = 0.08f;
};

StampValues ReadValues(UsdGenParamView const *p, UsdGenOpRecord const &rec)
{
    StampValues v;
    v.stampMode = rec.Token(kTokProcedural);
    v.pattern = rec.Token(kTokDiamond);
    if (p) {
        v.stampMode = p->GetToken(kStampMode, rec.Token(kTokProcedural));
        v.pattern = p->GetToken(kPattern, rec.Token(kTokDiamond));
        v.baseColor = ReadVec3Param(p, kBaseColor, {0.18f, 0.44f, 0.28f});
        v.secondaryColor = ReadVec3Param(p, kSecondaryColor, {0.06f, 0.12f, 0.08f});
        v.accentColor = ReadVec3Param(p, kAccentColor, {0.78f, 0.68f, 0.28f});
        v.patternFrequency = std::max(0.1f, float(p->GetDouble(kPatternFrequency, 4.5)));
        v.patternContrast = Clamp01(float(p->GetDouble(kPatternContrast, 0.85)));
        v.surfaceBlend = Clamp01(float(p->GetDouble(kSurfaceBlend, 0.85)));
        v.layerShading = Clamp01(float(p->GetDouble(kLayerShading, 0.12)));
        v.roughness = Clamp(float(p->GetDouble(kRoughness, 0.28)), 0.04f, 1.0f);
        v.roughnessJitter = Clamp01(float(p->GetDouble(kRoughnessJitter, 0.08)));
        v.metallic = Clamp01(float(p->GetDouble(kMetallic, 0.05)));
        v.iridescence = Clamp01(float(p->GetDouble(kIridescence, 0.25)));
        v.hueJitter = Clamp(float(p->GetDouble(kHueJitter, 0.02)), 0.0f, 0.5f);
        v.saturationJitter = Clamp01(float(p->GetDouble(kSaturationJitter, 0.06)));
        v.valueJitter = Clamp01(float(p->GetDouble(kValueJitter, 0.08)));
    }
    return v;
}

V3 EvalProceduralScalePattern(StampValues const &v, UsdGenOpRecord const &rec,
                              float u, float vv, uint32_t seed, float &iriBoost) noexcept
{
    iriBoost = 0.0f;
    float const du = std::fabs(u - 0.5f) * 2.0f;  // 0 at dorsal spine, 1 at flanks
    float const freq = v.patternFrequency;
    float const contrast = v.patternContrast;

    if (v.pattern == rec.Token(kTokGradient)) {
        V3 mid = LerpV3(v.baseColor, v.secondaryColor, SmoothStep(0.15f, 0.85f, du));
        return LerpV3(mid, v.accentColor, SmoothStep(0.55f, 0.95f, vv) * 0.65f);
    }
    if (v.pattern == rec.Token(kTokBanded)) {
        float const wobble = (Fbm2D(u * 3.0f, vv * 3.0f, seed, 2) - 0.5f) * 0.22f;
        float const phase = (vv * freq + wobble) * kTwoPi;
        float const wave = 0.5f + 0.5f * std::sin(phase);
        float const band = SmoothStep(0.5f - 0.35f * (1.0f - contrast * 0.7f),
                                      0.5f + 0.35f * (1.0f - contrast * 0.7f), wave);
        float const rim = SmoothStep(0.75f, 0.98f, std::fabs(std::cos(phase)));
        V3 c = LerpV3(v.secondaryColor, v.baseColor, band);
        return LerpV3(c, v.accentColor, rim * 0.45f * contrast);
    }
    if (v.pattern == rec.Token(kTokDiamond)) {
        // Rattlesnake / python diamondback dorsal lozenges with dark borders and bright centers.
        float const su = (u - 0.5f) * freq * 1.15f;
        float const sv = vv * freq;
        float const fu = su - std::floor(su + 0.5f);
        float const fv = sv - std::floor(sv + 0.5f);
        float const manhattan = std::fabs(fu) * 1.35f + std::fabs(fv);
        float const inside = 1.0f - SmoothStep(0.28f, 0.42f, manhattan);
        float const border = SmoothStep(0.22f, 0.34f, manhattan) * (1.0f - SmoothStep(0.36f, 0.50f, manhattan));
        float const dorsalMask = 1.0f - SmoothStep(0.55f, 0.98f, du);
        V3 c = LerpV3(v.baseColor, v.secondaryColor, border * contrast * (0.4f + 0.6f * dorsalMask));
        c = LerpV3(c, v.accentColor, inside * dorsalMask * contrast * 0.85f);
        iriBoost = inside * 0.5f;
        return c;
    }
    if (v.pattern == rec.Token(kTokSpotted)) {
        float const n1 = Fbm2D(u * freq * 1.6f, vv * freq * 1.6f, seed, 2);
        float const spot = SmoothStep(0.56f, 0.70f, n1);
        float const ring = SmoothStep(0.48f, 0.57f, n1) * (1.0f - spot);
        V3 c = LerpV3(v.baseColor, v.secondaryColor, spot * contrast);
        return LerpV3(c, v.accentColor, ring * 0.55f * contrast);
    }
    if (v.pattern == rec.Token(kTokIridescent)) {
        // Rainbow boa / iridescent fish lateral stripe with structural sheen.
        float const lateral = 1.0f - SmoothStep(0.08f, 0.55f, std::fabs(du - 0.35f));
        float const ripple = 0.5f + 0.5f * std::sin((vv * freq + u * 2.0f) * kTwoPi);
        V3 c = LerpV3(v.secondaryColor, v.baseColor, 0.35f + 0.65f * (1.0f - du * 0.6f));
        c = LerpV3(c, v.accentColor, lateral * (0.5f + 0.5f * ripple) * contrast);
        iriBoost = 0.6f + 0.4f * lateral;
        return c;
    }
    // Mottled multi-octave camouflage (default fallback).
    float const n = Fbm2D(u * freq, vv * freq, seed, 3);
    float const hi = SmoothStep(0.62f, 0.82f, n);
    float const lo = 1.0f - SmoothStep(0.24f, 0.44f, n);
    V3 c = LerpV3(v.baseColor, v.secondaryColor, lo * contrast);
    return LerpV3(c, v.accentColor, hi * 0.65f * contrast);
}

class ScaleStampCapture final : public UsdGenCapture {
public:
    std::vector<float> color;       // n * 3
    std::vector<float> roughness;   // n
    std::vector<float> iridescence; // n
    std::vector<float> metallic;    // n
    std::vector<float> pattern;     // n
    std::vector<float> rootUV;      // n * 2
    uint64_t upTopology = 0, upValue = 0;
    uint32_t upCount = 0;

    // Does not modify static channels: returning null Output() preserves ALL upstream
    // static and dynamic channels zero-copy while Evaluate writes our 6 outputPlanes!
    UsdGenRef<const UsdGenElementSet> Output() const override { return {}; }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        return in.topologyVersion == upTopology && in.valueVersion == upValue && in.count[1] == upCount;
    }
    std::unique_ptr<UsdGenCapture> Clone() const override { return std::make_unique<ScaleStampCapture>(*this); }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        color.clear();
        roughness.clear();
        iridescence.clear();
        metallic.clear();
        pattern.clear();
        rootUV.clear();
        upTopology = upValue = 0;
        upCount = 0;
        return true;
    }
};

class ScaleStampOp final : public UsdGenOp {
public:
    explicit ScaleStampOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &, UsdGenDiagnostics *) override { return true; }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        StampValues const v = ReadValues(ctx.params, Record());
        Digest d;
        d.MixU64(ctx.seed);
        d.MixToken(v.stampMode);
        d.MixToken(v.pattern);
        d.MixVec3(v.baseColor);
        d.MixVec3(v.secondaryColor);
        d.MixVec3(v.accentColor);
        d.MixFloat(v.patternFrequency);
        d.MixFloat(v.patternContrast);
        d.MixFloat(v.surfaceBlend);
        d.MixFloat(v.layerShading);
        d.MixFloat(v.roughness);
        d.MixFloat(v.roughnessJitter);
        d.MixFloat(v.metallic);
        d.MixFloat(v.iridescence);
        d.MixFloat(v.hueJitter);
        d.MixFloat(v.saturationJitter);
        d.MixFloat(v.valueJitter);
        UsdGenScaleTokenTable const &st = UsdGenScaleTokens();
        if (UsdGenResolvedMapValue const *sm = FindBoundMap(ctx, st.relSurfaceColorMap)) {
            d.MixU64(sm->identity);
            d.MixU64(sm->textureGeneration);
        }
        return d.Finish();
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<ScaleStampCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<ScaleStampCapture *>(out);
        StampValues const v = ReadValues(ctx.params, Record());
        UsdGenElementSetView const &primary = in.Primary();
        uint32_t const n = primary.channels ? primary.count[1] : 0u;
        if (n && !UsdGenIsScaleSet(primary)) {
            if (diag) diag->Error("ScaleStamp: input is not a ScaleSet");
            return false;
        }
        cap.upTopology = primary.topologyVersion;
        cap.upValue = primary.valueVersion;
        cap.upCount = n;
        cap.color.assign(size_t(n) * 3, 0.5f);
        cap.roughness.assign(n, v.roughness);
        cap.iridescence.assign(n, v.iridescence);
        cap.metallic.assign(n, v.metallic);
        cap.pattern.assign(n, 0.5f);
        cap.rootUV.assign(size_t(n) * 2, 0.5f);

        if (n == 0) return true;

        float const *uvIn = primary.Column<float>(kScaleUv);
        uint64_t const *ids = primary.Column<uint64_t>(kScaleId);

        UsdGenScaleTokenTable const &st = UsdGenScaleTokens();
        UsdGenSlot const layerSlot = FindChannelSlot(primary, st.scaleLayer);
        int32_t const *layerIn = (layerSlot != kUsdGenNoSlot && primary.Has(layerSlot))
            ? primary.Column<int32_t>(layerSlot) : nullptr;
        UsdGenSlot const wearSlot = FindChannelSlot(primary, st.scaleWear);
        float const *wearIn = (wearSlot != kUsdGenNoSlot && primary.Has(wearSlot))
            ? primary.Column<float>(wearSlot) : nullptr;

        auto const surfImg = ImagePayloadOf(ctx, FindBoundMap(ctx, st.relSurfaceColorMap));
        bool const hasSurfImg = surfImg && surfImg->IsValid();
        bool const modeSurface = v.stampMode == Record().Token(kTokSurfaceMap);
        bool const modeBlend = v.stampMode == Record().Token(kTokBlend);

        for (uint32_t c = 0; c < n; ++c) {
            uint64_t const sid = ids ? ids[c] : uint64_t(c);
            float const u = uvIn ? Clamp01(uvIn[size_t(c) * 2 + 0]) : 0.5f;
            float const vv = uvIn ? Clamp01(uvIn[size_t(c) * 2 + 1]) : 0.5f;
            cap.rootUV[size_t(c) * 2 + 0] = u;
            cap.rootUV[size_t(c) * 2 + 1] = vv;

            float iriBoost = 0.0f;
            V3 procCol = EvalProceduralScalePattern(v, Record(), u, vv, uint32_t(ctx.seed), iriBoost);
            V3 col = procCol;
            if (hasSurfImg && (modeSurface || modeBlend)) {
                V3 const texCol = SampleImageRGB(*surfImg, u, vv);
                if (modeSurface) {
                    col = texCol;
                } else {
                    // Multiply/modulate macro body texture by normalized procedural shading.
                    float const luma = 0.299f * procCol.x + 0.587f * procCol.y + 0.114f * procCol.z;
                    V3 const modTex = Mul(texCol, 0.65f + 0.55f * Clamp01(luma));
                    col = LerpV3(procCol, modTex, v.surfaceBlend);
                }
            }

            // Subtle imbrication depth shading (exposed upper layers read slightly brighter).
            if (layerIn && v.layerShading > 1e-5f) {
                float const layerBoost = 1.0f - v.layerShading * (1.0f / (1.0f + 0.6f * float(std::max(0, layerIn[c]))));
                col = Mul(col, layerBoost);
            }

            // Coherent per-scale HSV jitter.
            float const dh = v.hueJitter * Signed(ctx.seed, sid, kSaltStampHue);
            float const ds = v.saturationJitter * Signed(ctx.seed, sid, kSaltStampSat);
            float const dv = v.valueJitter * Signed(ctx.seed, sid, kSaltStampVal);
            if (std::fabs(dh) > 1e-5f || std::fabs(ds) > 1e-5f || std::fabs(dv) > 1e-5f) {
                V3 hsv = RgbToHsv(col);
                hsv.x += dh;
                hsv.y = Clamp01(hsv.y + ds);
                hsv.z = std::max(0.0f, hsv.z * (1.0f + dv));
                col = HsvToRgb(hsv);
            }

            float const wear = wearIn ? Clamp01(wearIn[c]) : 0.0f;
            float const rough = Clamp(v.roughness + v.roughnessJitter * Signed(ctx.seed, sid, kSaltStampRough) +
                                      wear * 0.35f, 0.05f, 1.0f);

            cap.color[size_t(c) * 3 + 0] = Clamp01(col.x);
            cap.color[size_t(c) * 3 + 1] = Clamp01(col.y);
            cap.color[size_t(c) * 3 + 2] = Clamp01(col.z);
            cap.roughness[c] = rough;
            cap.iridescence[c] = Clamp01(v.iridescence * (0.55f + 0.45f * iriBoost) * (1.0f - wear * 0.6f));
            cap.metallic[c] = Clamp01(v.metallic * (1.0f - wear * 0.5f));
            cap.pattern[c] = UsdGenDraw01(int(ctx.seed), sid, kSaltStampPat);
        }
        return true;
    }

    uint32_t PlanesTouched() const override { return 0; }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        auto const &cap = static_cast<ScaleStampCapture const &>(captureIn);
        uint32_t const n = chunk.range ? chunk.range->count[0] : 0u;
        if (!n || !chunk.emitted || !chunk.out) return;
        uint32_t const first = chunk.range->first[0];
        UsdGenParamView const *p = ctx.params;
        UsdGenParamField const maskField = p ? p->GetScalarField(kMask, 1.0) : UsdGenParamField{1.0};

        auto outF = [&](uint16_t k) -> float * {
            return k < chunk.emittedCount ? static_cast<float *>(chunk.out[chunk.emitted[k]]) : nullptr;
        };
        float *colOut = outF(0);
        float *roughOut = outF(1);
        float *iriOut = outF(2);
        float *metalOut = outF(3);
        float *patOut = outF(4);
        float *uvOut = outF(5);

        for (uint32_t i = 0; i < n; ++i) {
            size_t const e = size_t(first) + i;
            float const m = Clamp01(float(maskField.Value(e, e)));
            if (colOut && e * 3 + 2 < cap.color.size()) {
                colOut[size_t(i) * 3 + 0] = cap.color[e * 3 + 0] * m + 0.5f * (1.0f - m);
                colOut[size_t(i) * 3 + 1] = cap.color[e * 3 + 1] * m + 0.5f * (1.0f - m);
                colOut[size_t(i) * 3 + 2] = cap.color[e * 3 + 2] * m + 0.5f * (1.0f - m);
            }
            if (roughOut && e < cap.roughness.size()) roughOut[i] = cap.roughness[e];
            if (iriOut && e < cap.iridescence.size()) iriOut[i] = cap.iridescence[e] * m;
            if (metalOut && e < cap.metallic.size()) metalOut[i] = cap.metallic[e] * m;
            if (patOut && e < cap.pattern.size()) patOut[i] = cap.pattern[e];
            if (uvOut && e * 2 + 1 < cap.rootUV.size()) {
                uvOut[size_t(i) * 2 + 0] = cap.rootUV[e * 2 + 0];
                uvOut[size_t(i) * 2 + 1] = cap.rootUV[e * 2 + 1];
            }
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<ScaleStampOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterScaleStampOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenScaleStamp";
    d.displayName = "ScaleStamp";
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
