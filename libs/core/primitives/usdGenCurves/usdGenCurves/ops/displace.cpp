// usdGen — UsdGenDisplaceOp implementation. 02-schema.md §2.7, 04 §3.
// Height-field displacement along the rest root normal:
//   P[i] += N_root * amount * ((sample - base) * scale + offset) * mask.
//
// Capture reads the map of rel usdGen:displace:map once at every strand root
// (04 §3: "map sampled per root (CPU, capture, S37)", ops/rootMap.h) and keeps
// the samples; without one the sample is 0. A relationship cannot carry an
// expression, but an in-memory description may still connect one to
// displace:map, and that field then takes the map's place.
// amount/base/scale/offset/mask are sampled per CV; mask clamps to [0, 1].
// Every CV including the root moves (no lockRoots on this type), so at zero
// effect (amount 0, mask 0, or a zero field) Evaluate copies the input
// bit-for-bit. mode = vector fails closed: a map gives one scalar per strand
// (usdGen:map:channel), so no vector reaches the kernel. Capture also
// validates literals and connected values.
#include "usdGenCurves/ops/displace.h"
#include "usdGen/api/token.h"
#include "usdGen/api/span.h"
#include "usdGenCurves/types/curveCapture.h"
#include "usdGenCurves/types/curveSet.h"
#include "usdGenCurves/ops/stylerParams.h"
#include "usdGen/api/engineTokens.h"

#include "usdGenCurves/ops/opUtil.h"
#include "usdGenCurves/ops/strandUtil.h"
#include "usdGenSurface/maps/mapInput.h"
#include "usdGenSurface/surfaceInput.h"

#include "usdGenMath/math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "usdGen/api/ext/registrar.h"


namespace usdGen {

using namespace displaceP;

namespace {

struct UsdGenDisplaceCapture final : public UsdGenCapturePayload
{
    std::vector<float> samples;   // the map per strand; empty without one
    std::unique_ptr<UsdGenCapture> Clone() const override
    {
        return std::make_unique<UsdGenDisplaceCapture>(*this);
    }
};

bool Finite(double v) { return std::isfinite(v); }

}  // namespace

namespace {
using D = expr::Domain;
constexpr UsdGenExprAdmission kFloatAll{expr::ScalarType::Float32, 1, "float", D::All};
constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kFloatRoot{expr::ScalarType::Float32, 1, "float", D::Groom | D::Primitive};
constexpr char const *kModes[] = {"height", "vector"};
constexpr UsdGenMapSlotDecl kMaps[] = {{"usdGen:displace:map"}};
UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"surface", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"mode", UsdGenParamClass::Structural, true, {}, UsdGenSpan(kModes)},
    {"displace:map", UsdGenParamClass::Structural, true, kFloatRoot},
    {"enabled", UsdGenParamClass::Value, true, kBoolGroom},
    {"mask", UsdGenParamClass::Value, true, kFloatAll},
    {"displace:amount", UsdGenParamClass::Value, true, kFloatAll},
    {"displace:base", UsdGenParamClass::Value, true, kFloatAll},
    {"displace:scale", UsdGenParamClass::Value, true, kFloatAll},
    {"displace:offset", UsdGenParamClass::Value, true, kFloatAll},
};
std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &r, void *) { return std::make_unique<UsdGenDisplaceOp>(r); }
}  // namespace
std::unique_ptr<UsdGenCapture> UsdGenDisplaceOp::CreateCapture() const
{
    return std::make_unique<UsdGenDisplaceCapture>();
}
uint32_t UsdGenDisplaceOp::PlanesTouched() const
{
    return kPlanePoints;
}

bool UsdGenDisplaceOp::Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag)
{
    UsdGenToken const *unknown = nullptr;
    int const mode = UsdGenStylerEnum(params, kMode, kModeHeight, &unknown);
    if (mode < 0) {
        if (diag) diag->Error("UsdGenDisplace: unknown usdGen:mode '" + unknown->GetString() + "'");
        return false;
    }
    if (mode == kModeVector) {
        if (diag) diag->Error("UsdGenDisplace: usdGen:mode 'vector' is not supported: "
                              "usdGen:displace:map gives one height per strand");
        return false;
    }
    for (UsdGenParamSlot s : {kAmount, kBase, kScale, kOffset}) {
        char const *const name = kParams[s].name;
        double const v = params.GetDoubleLiteral(s, 0.0);
        if (!Finite(v)) {
            if (diag) diag->Error(std::string("UsdGenDisplace: usdGen:") + name +
                                  " must be finite");
            return false;
        }
    }
    return true;
}

UsdGenEpoch UsdGenDisplaceOp::CaptureDigest(UsdGenCaptureContext const &ctx) const
{
    // The digest is the structural mode token plus the upstream generation and
    // the seed. Value edits (including connected-value edits, which the
    // scheduler folds into the capture identity separately) sweep without
    // recapturing anything. A bound map is read on the rest surface (its own
    // identity is mixed by the scheduler too).
    UsdGenParamView const *p = ctx.params ? &*ctx.params : nullptr;
    uint64_t h = 1469598103934665603ULL;
    auto feed = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ULL; };
    feed(p ? uint64_t(UsdGenStylerEnum(*p, kMode, kModeHeight) + 2) : 0u);
    feed(ctx.upstreamGeneration);
    feed(uint64_t(ctx.seed));
    if (ctx.desc && ctx.surface < UsdGenSurfaceInputs(*ctx.desc).size() &&
        !strand::BoundMaps(ctx.desc, ctx.mapBindings, ctx.mapBindingCount,
                           Record().MapRelationships()[0]).empty())
        feed(_surfaceDigest.Digest(UsdGenSurfaceAt(*ctx.desc, ctx.surface)));
    return {h, h ^ 0x9E3779B97F4A7C15ull};
}

bool UsdGenDisplaceOp::Capture(
    UsdGenCaptureContext const &ctx,
    UsdGenOpInputs const &in,
    UsdGenCapture *out,
    UsdGenDiagnostics *diag)
{
    UsdGenCurveSetView const upstream = UsdGenCurveSetView::Of(in.Primary());
    std::vector<float> &samples = static_cast<UsdGenDisplaceCapture *>(out)->samples;
    samples.clear();
    UsdGenParamView const *p = ctx.params ? &*ctx.params : nullptr;
    if (!p) return true;
    // Literals and the mode token are validated here (the CPU lane never
    // calls Bind) and every connected value is scanned, so a non-finite
    // expression fails closed at capture instead of writing NaN points.
    if (!Bind(*p, diag)) return false;
    std::vector<uint32_t> spans;
    std::string spansError;
    if (!opUtil::CurveSpans(upstream, &spans, &spansError)) {
        if (diag) diag->Error("UsdGenDisplace: upstream CV topology " + spansError);
        return false;
    }
    uint32_t const R = upstream.totalCurves;
    UsdGenParamField const map = p->GetScalarField(kMap, 0.0);
    UsdGenParamField const amount = p->GetScalarField(kAmount, 0.0);
    UsdGenParamField const base = p->GetScalarField(kBase, 0.5);
    UsdGenParamField const scale = p->GetScalarField(kScale, 1.0);
    UsdGenParamField const offset = p->GetScalarField(kOffset, 0.0);
    UsdGenParamField const mask = p->GetScalarField(kMask, 1.0);
    for (UsdGenParamField const *field : {&map, &amount, &base, &scale, &offset, &mask}) {
        if (field->connected && field->components != 1) {
            if (diag) diag->Error("UsdGenDisplace: connected height controls must be "
                                  "scalar float");
            return false;
        }
    }
    std::vector<UsdGenMapInputView> const maps = strand::BoundMaps(
        ctx.desc, ctx.mapBindings, ctx.mapBindingCount, Record().MapRelationships()[0]);
    if (!maps.empty() && !map.connected) {
        UsdGenRootMap reader;
        std::string message;
        bool const read = reader.Read(*ctx.desc, maps.front().key, 1, upstream, 0.0, &message);
        if (diag && !message.empty()) {
            message = "UsdGenDisplace: usdGen:displace:map: " + message;
            if (read) diag->Warn(message);
            else diag->Error(message);
        }
        if (!read) return false;
        samples.assign(reader.Values().begin(), reader.Values().end());
    }
    for (uint32_t c = 0; c != R; ++c) {
        if (!Finite(c < samples.size() ? double(samples[c]) : map.Value(c, spans[c]))) {
            if (diag) diag->Error("UsdGenDisplace: per-strand displace:map must be finite");
            return false;
        }
        for (uint32_t cv = spans[c]; cv != spans[c + 1]; ++cv) {
            if (!Finite(amount.Value(c, cv)) || !Finite(base.Value(c, cv)) ||
                !Finite(scale.Value(c, cv)) || !Finite(offset.Value(c, cv)) ||
                !Finite(mask.Value(c, cv))) {
                if (diag) diag->Error("UsdGenDisplace: per-CV amount/base/scale/offset/mask "
                                      "must be finite");
                return false;
            }
        }
    }
    return true;
}

void UsdGenDisplaceOp::Evaluate(
    UsdGenEvalContext const &ctx,
    UsdGenCapture const &captureIn,
    UsdGenChunkView const &chunk) const
{
    UsdGenCurveChunk curve(chunk);
    UsdGenCurveChunk const *view = &curve;
    std::vector<float> const &samples = static_cast<UsdGenDisplaceCapture const &>(captureIn).samples;
    UsdGenParamView const *p = ctx.params ? &*ctx.params : nullptr;
    UsdGenParamField const mapField =
        p ? p->GetScalarField(kMap, 0.0) : UsdGenParamField{0.0};
    UsdGenParamField const amountField =
        p ? p->GetScalarField(kAmount, 0.0) : UsdGenParamField{0.0};
    UsdGenParamField const baseField =
        p ? p->GetScalarField(kBase, 0.5) : UsdGenParamField{0.5};
    UsdGenParamField const scaleField =
        p ? p->GetScalarField(kScale, 1.0) : UsdGenParamField{1.0};
    UsdGenParamField const offsetField =
        p ? p->GetScalarField(kOffset, 0.0) : UsdGenParamField{0.0};
    UsdGenParamField const maskField =
        p ? p->GetScalarField(kMask, 1.0) : UsdGenParamField{1.0};
    float *px = view->px, *py = view->py, *pz = view->pz;
    auto const *inPx = view->inPx, *inPy = view->inPy, *inPz = view->inPz;
    auto const *rootN = view->rootN;
    size_t const curveBase = view->desc ? size_t(view->desc->firstCurve) : 0;
    size_t const cvBase = view->desc ? size_t(view->desc->firstCv) : 0;
    auto const *cvOff = view->cvOffsets;
    bool const ragged = cvOff != nullptr;

    for (uint32_t c = 0; c < view->curveCount; ++c) {
        size_t const n = ragged ? size_t(cvOff[c + 1] - cvOff[c]) : size_t(view->cvCount);
        size_t const g = ragged ? size_t(cvOff[c] - cvOff[0]) : view->Cv(c, 0);
        if (!n) continue;
        size_t const curve = curveBase + c;
        // The map sample is per strand root (04 §3: sampled per root); the
        // remaining controls vary per CV.
        float const sample = curve < samples.size()
            ? samples[curve] : static_cast<float>(mapField.Value(curve, cvBase + g));
        UsdGenVec3f const N = rootN ? rootN[c] : UsdGenVec3f(0.0f, 0.0f, 1.0f);
        for (size_t i = 0; i < n; ++i) {
            size_t const o = g + i;
            size_t const cv = cvBase + o;
            float const mask = std::clamp(
                static_cast<float>(maskField.Value(curve, cv)), 0.0f, 1.0f);
            float const amount = static_cast<float>(amountField.Value(curve, cv));
            float const base = static_cast<float>(baseField.Value(curve, cv));
            float const scale = static_cast<float>(scaleField.Value(curve, cv));
            float const offset = static_cast<float>(offsetField.Value(curve, cv));
            float const d = amount * ((sample - base) * scale + offset) * mask;
            if (d == 0.0f) {
                px[o] = inPx[o]; py[o] = inPy[o]; pz[o] = inPz[o];
                continue;
            }
            px[o] = inPx[o] + N[0] * d;
            py[o] = inPy[o] + N[1] * d;
            pz[o] = inPz[o] + N[2] * d;
        }
    }
}

UsdGenOpId UsdGenRegisterDisplaceOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenDisplace";
    d.displayName = "Displace";
    d.create = &Create;
    d.countChanges = 0;
    d.params = UsdGenSpan(kParams);
    d.mapSlots = UsdGenSpan(kMaps);
    return r.RegisterOp(d);
}

}  // namespace usdGen