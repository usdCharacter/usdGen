// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenFeathers/ops/featherStamp.h"
#include "usdGenFeathers/featherMath.h"
#include "usdGenFeathers/featherTokens.h"

#include "usdGen/api/diagnostics.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/opDef.h"
#include "usdGen/api/ext/registrar.h"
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
    kMask,
    kStampMode,
    kPattern,
    kBaseColor,
    kSecondaryColor,
    kAccentColor,
    kRachisColor,
    kCalamusColor,
    kDownyColor,
    kPatternFrequency,
    kPatternContrast,
    kBarChevron,
    kEyeCenterV,
    kEyeRadius,
    kSurfaceBlend,
    kIridescence,
    kRachisRoughness,
    kBarbRoughness,
    kDownyRoughness,
    kHueJitter,
    kSaturationJitter,
    kValueJitter,
    kColorMap,
    kSurfaceColorMap,
    kCount
};

constexpr char const *kStampModes[] = {"procedural", "imageMap", "surfaceMap", "blend"};
constexpr char const *kPatterns[] = {"gradient", "barred", "ocellated", "scalloped", "mottled", "striped"};
constexpr char const *kTokens[] = {
    "procedural", "imageMap", "surfaceMap", "blend",
    "gradient", "barred", "ocellated", "scalloped", "mottled", "striped"
};
enum Tok : uint32_t {
    kTokProcedural, kTokImageMap, kTokSurfaceMap, kTokBlend,
    kTokGradient, kTokBarred, kTokOcellated, kTokScalloped, kTokMottled, kTokStriped
};

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatAll{expr::ScalarType::Float32, 1, "float", D::All};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"surface", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Value, true, kBoolGroom},
    {"mask", UsdGenParamClass::Value, true, kFloatAll},
    {"stampMode", UsdGenParamClass::Capture, true, {}, UsdGenSpan(kStampModes)},
    {"pattern", UsdGenParamClass::Capture, true, {}, UsdGenSpan(kPatterns)},
    {"baseColor", UsdGenParamClass::Capture},
    {"secondaryColor", UsdGenParamClass::Capture},
    {"accentColor", UsdGenParamClass::Capture},
    {"rachisColor", UsdGenParamClass::Capture},
    {"calamusColor", UsdGenParamClass::Capture},
    {"downyColor", UsdGenParamClass::Capture},
    {"patternFrequency", UsdGenParamClass::Capture, true, kFloatGroom},
    {"patternContrast", UsdGenParamClass::Capture, true, kFloatGroom},
    {"barChevron", UsdGenParamClass::Capture, true, kFloatGroom},
    {"eyeCenterV", UsdGenParamClass::Capture, true, kFloatGroom},
    {"eyeRadius", UsdGenParamClass::Capture, true, kFloatGroom},
    {"surfaceBlend", UsdGenParamClass::Capture, true, kFloatGroom},
    {"iridescence", UsdGenParamClass::Capture, true, kFloatGroom},
    {"rachisRoughness", UsdGenParamClass::Capture, true, kFloatGroom},
    {"barbRoughness", UsdGenParamClass::Capture, true, kFloatGroom},
    {"downyRoughness", UsdGenParamClass::Capture, true, kFloatGroom},
    {"hueJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"saturationJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"valueJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"colorMap", UsdGenParamClass::Structural},
    {"surfaceColorMap", UsdGenParamClass::Structural},
};

constexpr UsdGenMapSlotDecl kMapSlots[] = {
    {"usdGen:colorMap"},
    {"usdGen:surfaceColorMap"},
};

UsdGenPlaneDecl const kOutputs[] = {
    {"displayColor", UsdGenPlaneRate::Vertex, UsdGenPlaneScalar::Float, 3},
    {"featherIridescence", UsdGenPlaneRate::Vertex, UsdGenPlaneScalar::Float, 1},
    {"featherRoughness", UsdGenPlaneRate::Vertex, UsdGenPlaneScalar::Float, 1},
};

struct StampValues {
    UsdGenToken stampMode;
    UsdGenToken pattern;
    UsdGenVec3f baseColor{0.48f, 0.34f, 0.22f};
    UsdGenVec3f secondaryColor{0.10f, 0.07f, 0.05f};
    UsdGenVec3f accentColor{0.12f, 0.52f, 0.64f};
    UsdGenVec3f rachisColor{0.62f, 0.56f, 0.44f};
    UsdGenVec3f calamusColor{0.76f, 0.72f, 0.62f};
    UsdGenVec3f downyColor{0.58f, 0.54f, 0.48f};
    float patternFrequency = 6.0f;
    float patternContrast = 0.85f;
    float barChevron = 0.28f;
    float eyeCenterV = 0.76f;
    float eyeRadius = 0.22f;
    float surfaceBlend = 0.5f;
    float iridescence = 0.0f;
    float rachisRoughness = 0.22f;
    float barbRoughness = 0.48f;
    float downyRoughness = 0.78f;
    float hueJitter = 0.02f;
    float saturationJitter = 0.05f;
    float valueJitter = 0.08f;
};

StampValues ReadValues(UsdGenParamView const *p, UsdGenOpRecord const &rec)
{
    StampValues v;
    v.stampMode = rec.Token(kTokProcedural);
    v.pattern = rec.Token(kTokBarred);
    if (p) {
        v.stampMode = p->GetToken(kStampMode, v.stampMode);
        v.pattern = p->GetToken(kPattern, v.pattern);
        v.baseColor = ReadVec3Param(p, kBaseColor, v.baseColor);
        v.secondaryColor = ReadVec3Param(p, kSecondaryColor, v.secondaryColor);
        v.accentColor = ReadVec3Param(p, kAccentColor, v.accentColor);
        v.rachisColor = ReadVec3Param(p, kRachisColor, v.rachisColor);
        v.calamusColor = ReadVec3Param(p, kCalamusColor, v.calamusColor);
        v.downyColor = ReadVec3Param(p, kDownyColor, v.downyColor);
        v.patternFrequency = float(p->GetDouble(kPatternFrequency, 6.0));
        v.patternContrast = float(p->GetDouble(kPatternContrast, 0.85));
        v.barChevron = float(p->GetDouble(kBarChevron, 0.28));
        v.eyeCenterV = float(p->GetDouble(kEyeCenterV, 0.76));
        v.eyeRadius = float(p->GetDouble(kEyeRadius, 0.22));
        v.surfaceBlend = float(p->GetDouble(kSurfaceBlend, 0.5));
        v.iridescence = float(p->GetDouble(kIridescence, 0.0));
        v.rachisRoughness = float(p->GetDouble(kRachisRoughness, 0.22));
        v.barbRoughness = float(p->GetDouble(kBarbRoughness, 0.48));
        v.downyRoughness = float(p->GetDouble(kDownyRoughness, 0.78));
        v.hueJitter = float(p->GetDouble(kHueJitter, 0.02));
        v.saturationJitter = float(p->GetDouble(kSaturationJitter, 0.05));
        v.valueJitter = float(p->GetDouble(kValueJitter, 0.08));
    }
    return v;
}

bool ValidateValues(StampValues const &v, UsdGenDiagnostics *diag)
{
    auto err = [&](char const *msg) {
        if (diag) diag->Error(msg);
        return false;
    };
    if (!std::isfinite(v.patternFrequency) || v.patternFrequency < 0.0f)
        return err("UsdGenFeatherStamp: usdGen:patternFrequency must be >= 0");
    if (!std::isfinite(v.patternContrast) || v.patternContrast < 0.0f || v.patternContrast > 1.0f)
        return err("UsdGenFeatherStamp: usdGen:patternContrast must be in [0, 1]");
    if (!std::isfinite(v.eyeRadius) || v.eyeRadius <= 0.01f || v.eyeRadius > 1.0f)
        return err("UsdGenFeatherStamp: usdGen:eyeRadius must be in (0.01, 1]");
    if (!std::isfinite(v.iridescence) || v.iridescence < 0.0f || v.iridescence > 1.0f)
        return err("UsdGenFeatherStamp: usdGen:iridescence must be in [0, 1]");
    return true;
}

inline UsdGenVec3f Lerp3(UsdGenVec3f const &a, UsdGenVec3f const &b, float t) noexcept
{
    return a + (b - a) * Clamp01(t);
}

struct FeatherStampCapture final : public UsdGenCapture {
    std::vector<float> color;        // totalCvs * 3
    std::vector<float> iridescence;  // totalCvs
    std::vector<float> roughness;    // totalCvs
    uint64_t upTopology = 0;
    uint64_t upValue = 0;
    uint32_t upCurves = 0;
    uint32_t upCvs = 0;

    std::unique_ptr<UsdGenCapture> Clone() const override
    {
        return std::make_unique<FeatherStampCapture>(*this);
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
        color.clear();
        iridescence.clear();
        roughness.clear();
        upTopology = upValue = 0;
        upCurves = upCvs = 0;
        return true;
    }
};

class FeatherStampOp final : public UsdGenOp {
public:
    explicit FeatherStampOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return ValidateValues(ReadValues(&params, Record()), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        StampValues const v = ReadValues(ctx.params, Record());
        UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
        Fnv64 d;
        d.Mix(uint64_t(ctx.seed));
        d.MixToken(v.stampMode);
        d.MixToken(v.pattern);
        d.MixVec3(v.baseColor);
        d.MixVec3(v.secondaryColor);
        d.MixVec3(v.accentColor);
        d.MixVec3(v.rachisColor);
        d.MixVec3(v.calamusColor);
        d.MixVec3(v.downyColor);
        d.MixFloat(v.patternFrequency);
        d.MixFloat(v.patternContrast);
        d.MixFloat(v.barChevron);
        d.MixFloat(v.eyeCenterV);
        d.MixFloat(v.eyeRadius);
        d.MixFloat(v.surfaceBlend);
        d.MixFloat(v.iridescence);
        d.MixFloat(v.rachisRoughness);
        d.MixFloat(v.barbRoughness);
        d.MixFloat(v.downyRoughness);
        d.MixFloat(v.hueJitter);
        d.MixFloat(v.saturationJitter);
        d.MixFloat(v.valueJitter);
        d.Mix(ctx.upstreamGeneration);
        if (UsdGenResolvedMapValue const *m = FindBoundMap(ctx, ft.colorMap)) {
            d.Mix(m->identity);
            d.Mix(m->textureGeneration);
        }
        if (UsdGenResolvedMapValue const *m = FindBoundMap(ctx, ft.surfaceColorMap)) {
            d.Mix(m->identity);
            d.Mix(m->textureGeneration);
        }
        return d.Epoch(0x465374616D7001ull);
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<FeatherStampCapture>();
    }

    uint32_t PlanesTouched() const override { return 0; }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<FeatherStampCapture *>(out);
        StampValues const v = ReadValues(ctx.params, Record());
        if (!ValidateValues(v, diag)) return false;

        UsdGenCurveSetView const up = UsdGenCurveSetView::Of(in.Primary());
        cap.upTopology = up.topologyVersion;
        cap.upValue = up.valueVersion;
        cap.upCurves = up.totalCurves;
        cap.upCvs = up.totalCvs;

        uint32_t const nCurves = up.totalCurves;
        uint32_t const nCvs = up.totalCvs;
        cap.color.resize(size_t(nCvs) * 3);
        cap.iridescence.resize(nCvs);
        cap.roughness.resize(nCvs);
        if (nCurves == 0 || nCvs == 0) return true;

        UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
        UsdGenPlaneView pFid, pPart, pUV;
        bool const hasFid = up.FindPlane(ft.featherId, &pFid, nullptr) && pFid.i.size() == nCurves;
        bool const hasPart = up.FindPlane(ft.featherPart, &pPart, nullptr) && pPart.i.size() == nCurves;
        bool const hasUV = up.FindPlane(ft.featherUV, &pUV, nullptr) && pUV.f.size() == size_t(nCvs) * 2;

        std::shared_ptr<const UsdGenImagePayload> const featherImg =
            ImagePayloadOf(ctx, FindBoundMap(ctx, ft.colorMap));
        std::shared_ptr<const UsdGenImagePayload> const surfaceImg =
            ImagePayloadOf(ctx, FindBoundMap(ctx, ft.surfaceColorMap));

        bool const modeImage = v.stampMode == Record().Token(kTokImageMap);
        bool const modeSurface = v.stampMode == Record().Token(kTokSurfaceMap);
        bool const modeBlend = v.stampMode == Record().Token(kTokBlend);

        bool const patGradient = v.pattern == Record().Token(kTokGradient);
        bool const patBarred = v.pattern == Record().Token(kTokBarred);
        bool const patOcellated = v.pattern == Record().Token(kTokOcellated);
        bool const patScalloped = v.pattern == Record().Token(kTokScalloped);
        bool const patMottled = v.pattern == Record().Token(kTokMottled);
        bool const patStriped = v.pattern == Record().Token(kTokStriped);

        bool const ragged = up.cvOffsets.size() == size_t(nCurves) + 1;
        uint32_t const uniformCvs = (!ragged && nCurves > 0) ? (nCvs / nCurves) : 0u;

        // Evaluate procedural feather pattern at feather-local UV (u in [0,1], v in [0,1]).
        auto evalPattern = [&](float fu, float fv, uint32_t fSeed, float &iriBoost) -> UsdGenVec3f {
            iriBoost = 0.0f;
            float const du = std::fabs(fu - 0.5f) * 2.0f;  // 0 at rachis, 1 at outer vane edge
            float const contrast = Clamp01(v.patternContrast);
            if (patGradient) {
                UsdGenVec3f c = Lerp3(v.baseColor, v.secondaryColor, Smoothstep(0.05f, 0.95f, fv));
                float const edgeGlow = Smoothstep(0.55f, 1.0f, fv) * Smoothstep(0.2f, 0.9f, du);
                c = Lerp3(c, v.accentColor, edgeGlow * contrast * 0.45f);
                iriBoost = Smoothstep(0.45f, 1.0f, fv);
                return c;
            }
            if (patBarred) {
                // Classic raptor/owl chevron barring across the vane!
                float const vPhase = (fv - v.barChevron * du * 0.25f) * v.patternFrequency;
                float const wave = 0.5f + 0.5f * std::sin(vPhase * kTwoPi);
                float const bar = Smoothstep(0.35f, 0.72f, wave) * contrast;
                // Subtle dark distal tip band.
                float const tipBand = Smoothstep(0.84f, 0.94f, fv) * contrast;
                UsdGenVec3f c = Lerp3(v.baseColor, v.secondaryColor, std::max(bar, tipBand));
                // Warm accent highlight along bar borders.
                float const border = Smoothstep(0.22f, 0.36f, wave) * (1.0f - Smoothstep(0.36f, 0.52f, wave));
                c = Lerp3(c, v.accentColor, border * 0.35f);
                iriBoost = Smoothstep(0.5f, 1.0f, fv) * (0.4f + 0.6f * (1.0f - bar));
                return c;
            }
            if (patOcellated) {
                // Peacock / pheasant eyespot (concentric ocellus near eyeCenterV).
                float const eu = (fu - 0.5f) * 1.45f;
                float const ev = (fv - v.eyeCenterV);
                float const r = std::sqrt(eu * eu + ev * ev) / std::max(v.eyeRadius, 0.02f);
                // Base iridescent green/bronze vane gradient.
                UsdGenVec3f c = Lerp3(v.baseColor, v.accentColor, Smoothstep(0.15f, 0.85f, fv) * 0.35f);
                // Outer bronze/gold halo ring (r in 0.72..1.05).
                float const outerRing = (1.0f - Smoothstep(0.75f, 1.08f, r)) * Smoothstep(0.50f, 0.75f, r);
                // Bright turquoise/emerald ring (r in 0.36..0.70).
                float const midRing = (1.0f - Smoothstep(0.48f, 0.72f, r)) * Smoothstep(0.24f, 0.44f, r);
                // Deep sapphire/indigo pupil (r < 0.34).
                float const pupil = 1.0f - Smoothstep(0.22f, 0.36f, r);
                UsdGenVec3f const goldHalo = Lerp3(v.baseColor, UsdGenVec3f(0.88f, 0.68f, 0.18f), 0.75f);
                c = Lerp3(c, goldHalo, outerRing * contrast);
                c = Lerp3(c, v.accentColor, midRing * contrast);
                c = Lerp3(c, v.secondaryColor, pupil * contrast);
                iriBoost = Clamp01(0.35f + 0.65f * (1.0f - Smoothstep(0.0f, 1.15f, r)));
                return c;
            }
            if (patScalloped) {
                // Contour covert feather with pale shaft center and bold crescent dark edge/tip!
                float const distEdge = std::sqrt(du * du * 0.85f + std::pow(Smoothstep(0.25f, 1.0f, fv), 2.0f));
                float const rim = Smoothstep(0.68f, 0.92f, distEdge) * contrast;
                float const subRim = Smoothstep(0.50f, 0.68f, distEdge) * (1.0f - Smoothstep(0.68f, 0.82f, distEdge));
                UsdGenVec3f c = Lerp3(v.baseColor, v.accentColor, subRim * 0.65f);
                c = Lerp3(c, v.secondaryColor, rim);
                iriBoost = Smoothstep(0.4f, 0.95f, fv);
                return c;
            }
            if (patMottled) {
                // Organic dappled / camouflaged plumage using multi-octave fBM in feather UV.
                float const n1 = Fbm2D(fu * v.patternFrequency * 1.4f, fv * v.patternFrequency * 2.0f, fSeed, 3);
                float const n2 = ValueNoise2D(fu * v.patternFrequency * 3.1f, fv * v.patternFrequency * 4.2f, fSeed + 7919u);
                float const spots = Smoothstep(0.42f, 0.68f, n1) * contrast;
                float const flecks = Smoothstep(0.68f, 0.84f, n2) * contrast;
                UsdGenVec3f c = Lerp3(v.baseColor, v.secondaryColor, spots);
                c = Lerp3(c, v.accentColor, flecks * 0.55f);
                iriBoost = Smoothstep(0.5f, 1.0f, fv) * 0.4f;
                return c;
            }
            if (patStriped) {
                // Longitudinal vane streaks parallel to the rachis.
                float const sWave = 0.5f + 0.5f * std::cos(du * v.patternFrequency * kPi);
                float const stripe = Smoothstep(0.35f, 0.70f, sWave) * contrast;
                float const shaftStripe = (1.0f - Smoothstep(0.0f, 0.22f, du)) * contrast;
                UsdGenVec3f c = Lerp3(v.baseColor, v.secondaryColor, stripe);
                c = Lerp3(c, v.accentColor, shaftStripe * 0.7f);
                iriBoost = Smoothstep(0.3f, 1.0f, fv) * 0.6f;
                return c;
            }
            return v.baseColor;
        };

        for (uint32_t c = 0; c < nCurves; ++c) {
            uint32_t const first = ragged ? uint32_t(up.cvOffsets[c]) : c * uniformCvs;
            uint32_t const count = ragged ? (uint32_t(up.cvOffsets[c + 1]) - first) : uniformCvs;
            int32_t const fid = hasFid ? pFid.i[c] : int32_t(c);
            int32_t const part = hasPart ? pPart.i[c] : kPartLeftBarb;
            UsdGenVec2f const rootUv = c < up.rootUV.size() ? up.rootUV[c] : UsdGenVec2f(0.5f, 0.5f);

            // Per-feather coherent HSV jitter (all barbs of one feather shift together).
            uint64_t const fKey = uint64_t(uint32_t(fid)) + 1ull;
            float const dh = v.hueJitter * 0.5f * DrawSigned(int(ctx.seed), fKey, kSaltStampHue);
            float const ds = v.saturationJitter * DrawSigned(int(ctx.seed), fKey, kSaltStampSat);
            float const dv = v.valueJitter * DrawSigned(int(ctx.seed), fKey, kSaltStampVal);
            uint32_t const fSeed = uint32_t(ctx.seed) ^ (uint32_t(fid) * 2654435761u);

            // Sample optional body surface texture once at the feather root UV.
            UsdGenVec3f surfColor(1.0f, 1.0f, 1.0f);
            bool const hasSurfTex = surfaceImg && surfaceImg->IsValid();
            if (hasSurfTex) surfColor = SampleImageRGB(*surfaceImg, rootUv[0], rootUv[1], false);
            bool const hasFeatherTex = featherImg && featherImg->IsValid();

            for (uint32_t i = 0; i < count; ++i) {
                uint32_t const cv = first + i;
                float const ht = cv < up.hairT.size() ? up.hairT[cv]
                                                      : (count > 1 ? float(i) / float(count - 1) : 0.0f);
                float const fu = hasUV ? pUV.f[size_t(cv) * 2 + 0] : 0.5f;
                float const fv = hasUV ? pUV.f[size_t(cv) * 2 + 1] : ht;

                UsdGenVec3f col(0.5f, 0.5f, 0.5f);
                float iri = 0.0f;
                float rough = v.barbRoughness;

                if (part == kPartRachis) {
                    // Calamus base blends smoothly into rachis color and subtly picks up tip tint.
                    float const calBlend = Smoothstep(0.05f, 0.28f, fv);
                    col = Lerp3(v.calamusColor, v.rachisColor, calBlend);
                    if (modeSurface && hasSurfTex) col = Lerp3(col, surfColor, 0.35f);
                    else if (modeImage && hasFeatherTex)
                        col = Lerp3(col, SampleImageRGB(*featherImg, 0.5f, fv, false), 0.45f);
                    iri = v.iridescence * 0.15f;
                    rough = v.rachisRoughness;
                } else if (part == kPartDownyBarb) {
                    col = v.downyColor;
                    if ((modeSurface || modeBlend) && hasSurfTex) col = Lerp3(col, surfColor, 0.45f);
                    iri = 0.0f;
                    rough = v.downyRoughness;
                } else {
                    float iriBoost = 0.0f;
                    UsdGenVec3f procCol = evalPattern(fu, fv, fSeed, iriBoost);
                    if (modeImage && hasFeatherTex) {
                        col = SampleImageRGB(*featherImg, fu, fv, false);
                        iriBoost = Smoothstep(0.35f, 1.0f, fv);
                    } else if (modeSurface && hasSurfTex) {
                        // Subtle root-to-tip shading variation over the stamped body color.
                        col = surfColor * (0.82f + 0.28f * fv);
                        iriBoost = Smoothstep(0.45f, 1.0f, fv);
                    } else if (modeBlend) {
                        UsdGenVec3f localCol = hasFeatherTex ? SampleImageRGB(*featherImg, fu, fv, false) : procCol;
                        if (hasSurfTex) {
                            UsdGenVec3f const mulCol(localCol[0] * surfColor[0] * 1.4f,
                                                     localCol[1] * surfColor[1] * 1.4f,
                                                     localCol[2] * surfColor[2] * 1.4f);
                            col = Lerp3(localCol, mulCol, Clamp01(v.surfaceBlend));
                        } else {
                            col = localCol;
                        }
                    } else {
                        col = procCol;
                    }
                    iri = Clamp01(v.iridescence * (0.25f + 0.75f * iriBoost));
                    rough = v.barbRoughness;
                }

                // Apply per-feather HSV jitter cleanly.
                if (std::fabs(dh) > 1e-5f || std::fabs(ds) > 1e-5f || std::fabs(dv) > 1e-5f) {
                    UsdGenVec3f hsv = RgbToHsv(col);
                    hsv[0] = hsv[0] + dh;
                    hsv[1] = Clamp01(hsv[1] + ds);
                    hsv[2] = std::max(0.0f, hsv[2] * (1.0f + dv));
                    col = HsvToRgb(hsv);
                }

                cap.color[size_t(cv) * 3 + 0] = Clamp01(col[0]);
                cap.color[size_t(cv) * 3 + 1] = Clamp01(col[1]);
                cap.color[size_t(cv) * 3 + 2] = Clamp01(col[2]);
                cap.iridescence[cv] = iri;
                cap.roughness[cv] = Clamp(rough, 0.05f, 1.0f);
            }
        }
        return true;
    }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        UsdGenCurveChunk curve(chunk);
        auto const &cap = static_cast<FeatherStampCapture const &>(captureIn);
        UsdGenParamView const *p = ctx.params;
        UsdGenParamField const maskField = p ? p->GetScalarField(kMask, 1.0) : UsdGenParamField{1.0};
        size_t const curveBase = curve.desc ? size_t(curve.desc->firstCurve) : 0;
        size_t const firstCv = curve.desc ? size_t(curve.desc->firstCv) : 0;
        bool const ragged = curve.cvOffsets != nullptr;

        float *colOut = (curve.outCount > 0 && curve.outF) ? curve.outF[0] : nullptr;
        float *iriOut = (curve.outCount > 1 && curve.outF) ? curve.outF[1] : nullptr;
        float *roughOut = (curve.outCount > 2 && curve.outF) ? curve.outF[2] : nullptr;

        for (uint32_t c = 0; c < curve.curveCount; ++c) {
            size_t const n = ragged ? size_t(curve.cvOffsets[c + 1] - curve.cvOffsets[c])
                                    : size_t(curve.cvCount);
            size_t const g = ragged ? size_t(curve.cvOffsets[c] - curve.cvOffsets[0])
                                    : curve.Cv(c, 0);
            size_t const absCurve = curveBase + c;
            for (size_t i = 0; i < n; ++i) {
                size_t const o = g + i;
                size_t const cv = firstCv + o;
                float const m = Clamp01(float(maskField.Value(absCurve, cv)));
                if (colOut && cv * 3 + 2 < cap.color.size()) {
                    colOut[o * 3 + 0] = cap.color[cv * 3 + 0] * m + 0.5f * (1.0f - m);
                    colOut[o * 3 + 1] = cap.color[cv * 3 + 1] * m + 0.5f * (1.0f - m);
                    colOut[o * 3 + 2] = cap.color[cv * 3 + 2] * m + 0.5f * (1.0f - m);
                }
                if (iriOut && cv < cap.iridescence.size())
                    iriOut[o] = cap.iridescence[cv] * m;
                if (roughOut && cv < cap.roughness.size())
                    roughOut[o] = cap.roughness[cv];
            }
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<FeatherStampOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterFeatherStampOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenFeatherStamp";
    d.displayName = "FeatherStamp";
    d.create = &Create;
    d.countChanges = 0;
    d.params = UsdGenSpan(kParams);
    d.mapSlots = UsdGenSpan(kMapSlots);
    d.outputPlanes = UsdGenSpan(kOutputs);
    d.tokens = UsdGenSpan(kTokens);
    return r.RegisterOp(d);
}

}  // namespace usdGen
