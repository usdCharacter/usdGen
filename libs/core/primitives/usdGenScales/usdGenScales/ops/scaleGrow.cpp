// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenScales/ops/scaleGrow.h"
#include "usdGenScales/ops/scaleMath.h"
#include "usdGenScales/types/scaleSet.h"
#include "usdGenSurface/types/rootSet.h"

#include "usdGen/api/diagnostics.h"
#include "usdGen/api/writeSet.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/opDef.h"
#include "usdGen/api/ext/registrar.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace usdGen {

namespace {

using namespace scales;
using D = expr::Domain;

enum Param : UsdGenParamSlot { kInput, kSeed, kEnabled, kSize, kSizeRandom, kTilt, kPrototypeCount, kCount };

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kIntGroom{expr::ScalarType::Int32, 1, "int", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatRoot{expr::ScalarType::Float32, 1, "float", D::Groom | D::Primitive};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Capture, true, kBoolGroom},
    {"size", UsdGenParamClass::Value, true, kFloatRoot},
    {"sizeRandom", UsdGenParamClass::Value, true, kFloatGroom},
    {"tilt", UsdGenParamClass::Capture, true, kFloatGroom},
    {"prototypeCount", UsdGenParamClass::Capture, true, kIntGroom},
};
char const *gInputTypes[1] = {nullptr};

constexpr double kDefaultSize = 0.01;

enum Failure : uint32_t { kFailNone, kFailChunk };

char const *FailureMessage(uint32_t code)
{
    return code == kFailChunk ? "UsdGenScaleGrow: a chunk has no position or size column" : nullptr;
}

uint64_t Bits(double d)
{
    uint64_t u;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

struct Values {
    double tilt = 0.0, size = kDefaultSize, sizeRandom = 0.0;
    int prototypeCount = 1;
};

Values Read(UsdGenParamView const *p)
{
    Values v;
    if (!p) return v;
    v.tilt = p->GetDouble(kTilt, 0.0);
    v.size = p->GetDouble(kSize, kDefaultSize);
    v.sizeRandom = p->GetDouble(kSizeRandom, 0.0);
    v.prototypeCount = p->GetInt(kPrototypeCount, 1);
    return v;
}

bool Check(Values const &v, UsdGenDiagnostics *diag)
{
    char const *error = nullptr;
    if (!std::isfinite(v.size) || v.size < 0.0) error = "UsdGenScaleGrow: usdGen:size must be finite and >= 0";
    else if (!std::isfinite(v.sizeRandom) || v.sizeRandom < 0.0 || v.sizeRandom > 1.0)
        error = "UsdGenScaleGrow: usdGen:sizeRandom must be in [0, 1]";
    else if (!std::isfinite(v.tilt) || v.tilt < -180.0 || v.tilt > 180.0)
        error = "UsdGenScaleGrow: usdGen:tilt must be in [-180, 180] degrees";
    else if (v.prototypeCount < 1) error = "UsdGenScaleGrow: usdGen:prototypeCount must be >= 1";
    if (error && diag) diag->Error(error);
    return !error;
}

float ScaleSize(double size, double sizeRandom, float draw)
{
    return float(size) * (1.0f + float(sizeRandom) * draw);
}

class ScaleGrowCapture final : public UsdGenCapture
{
public:
    UsdGenRef<const UsdGenElementSet> set;
    std::vector<float> draw;               // per scale, [-1, 1)
    uint64_t upTopology = 0, upValue = 0;
    uint32_t upCount = 0;

    UsdGenRef<const UsdGenElementSet> Output() const override { return set; }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        UsdGenRootSetView const roots = UsdGenRootSetView::Of(in);
        return roots.topologyVersion == upTopology && roots.valueVersion == upValue &&
               roots.totalCurves == upCount;
    }
    std::unique_ptr<UsdGenCapture> Clone() const override { return std::make_unique<ScaleGrowCapture>(*this); }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        set = {};
        draw.clear();
        upTopology = upValue = 0;
        upCount = 0;
        return true;
    }
};

class ScaleGrowOp final : public UsdGenOp
{
public:
    explicit ScaleGrowOp(UsdGenOpRecord const &record) noexcept : UsdGenOp(record) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return Check(Read(&params), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        Values const v = Read(ctx.params);
        uint64_t h = 0xcbf29ce484222325ull;
        auto feed = [&h](uint64_t x) { h = (h ^ x) * 0x100000001b3ull; };
        feed(Bits(v.tilt));
        feed(uint64_t(uint32_t(v.prototypeCount)));
        feed(ctx.seed);
        return {h, h ^ 0x9E3779B97F4A7C15ull};
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<ScaleGrowCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<ScaleGrowCapture *>(out);
        Values const v = Read(ctx.params);
        if (!Check(v, diag)) return false;
        UsdGenElementLayout const &layout = UsdGenScaleSetLayout();
        if (!layout.channels.size()) {
            if (diag) diag->Error("UsdGenScaleGrow: the ScaleSet type is not registered");
            return false;
        }
        UsdGenElementSetView const &primary = in.Primary();
        UsdGenRootSetView const roots = UsdGenRootSetView::Of(primary);
        if (!roots.valid && primary.channels && primary.count[1]) {
            if (diag) diag->Error("UsdGenScaleGrow: the input is not a RootSet");
            return false;
        }
        uint32_t const n = roots.valid ? roots.totalCurves : 0u;
        UsdGenParamField const sizeField =
            ctx.params ? ctx.params->GetScalarField(kSize, v.size) : UsdGenParamField{v.size};

        cap.upTopology = roots.topologyVersion;
        cap.upValue = roots.valueVersion;
        cap.upCount = roots.totalCurves;
        cap.draw.assign(n, 0.0f);

        UsdGenRef<const UsdGenChannelTable> const table = UsdGenChannelTable::Make(layout, {});
        uint32_t const counts[1] = {n};
        UsdGenWriteSet w = UsdGenWriteSet::Fresh(table, UsdGenSpan<const uint32_t>(counts, 1));
        UsdGenSlot all[kScaleSlotCount];
        for (uint32_t s = 0; s < kScaleSlotCount; ++s) all[s] = UsdGenSlot(s);
        w.Plan(n ? UsdGenSpan<const UsdGenSlot>(all, kScaleSlotCount) : UsdGenSpan<const UsdGenSlot>());
        if (n) {
            UsdGenSpan<float> const px = w.Write<float>(kScalePx), py = w.Write<float>(kScalePy),
                                    pz = w.Write<float>(kScalePz);
            UsdGenSpan<uint64_t> const id = w.Write<uint64_t>(kScaleId);
            UsdGenSpan<float> const orient = w.Write<float>(kScaleOrient), size = w.Write<float>(kScaleSize);
            UsdGenSpan<int32_t> const proto = w.Write<int32_t>(kScaleProto), face = w.Write<int32_t>(kScaleFace);
            UsdGenSpan<float> const uv = w.Write<float>(kScaleUv);
            if (px.size() != n || py.size() != n || pz.size() != n || id.size() != n ||
                orient.size() != size_t(n) * 4 || size.size() != size_t(n) * 3 || proto.size() != n ||
                face.size() != n || uv.size() != size_t(n) * 2) {
                if (diag) diag->Error("UsdGenScaleGrow: output columns have the wrong size");
                return false;
            }
            bool const hasIds = roots.curveId.size() == n, hasT = roots.rootT.size() == n,
                       hasN = roots.rootN.size() == n, hasUv = roots.rootUV.size() == n,
                       hasFace = roots.rootPrim.size() == n;
            Quat const tilt = AxisAngle(0, float(v.tilt));
            for (uint32_t c = 0; c < n; ++c) {
                uint64_t const rootId = hasIds ? roots.curveId[c] : uint64_t(c);
                px[c] = roots.px[c];
                py[c] = roots.py[c];
                pz[c] = roots.pz[c];
                id[c] = rootId;
                V3 const t = hasT ? V3{roots.rootT[c][0], roots.rootT[c][1], roots.rootT[c][2]} : V3{1.0f, 0.0f, 0.0f};
                V3 const nn = hasN ? V3{roots.rootN[c][0], roots.rootN[c][1], roots.rootN[c][2]} : V3{0.0f, 1.0f, 0.0f};
                Quat const q = Canonical(Mul(FrameOrientation(t, nn), tilt));
                orient[size_t(c) * 4 + 0] = q.i;
                orient[size_t(c) * 4 + 1] = q.j;
                orient[size_t(c) * 4 + 2] = q.k;
                orient[size_t(c) * 4 + 3] = q.w;
                float const d = Signed(ctx.seed, rootId, kSaltSize);
                cap.draw[c] = d;
                float const s = ScaleSize(sizeField.Value(c, c), v.sizeRandom, d);
                size[size_t(c) * 3 + 0] = size[size_t(c) * 3 + 1] = size[size_t(c) * 3 + 2] = s;
                int const p = int(UsdGenDraw01(int(ctx.seed), rootId, kSaltProto) * float(v.prototypeCount));
                proto[c] = std::min(p, v.prototypeCount - 1);
                uv[size_t(c) * 2 + 0] = hasUv ? roots.rootUV[c][0] : 0.0f;
                uv[size_t(c) * 2 + 1] = hasUv ? roots.rootUV[c][1] : 0.0f;
                face[c] = hasFace ? roots.rootPrim[c] : 0;
            }
        }
        cap.set = std::move(w).Seal();
        return true;
    }

    uint32_t PlanesTouched() const override { return kPlanePoints | kPlaneWidths; }

    /// Positions from the capture; size from the live params and the captured draw.
    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        auto const &cap = static_cast<ScaleGrowCapture const &>(captureIn);
        uint32_t const n = chunk.range ? chunk.range->count[0] : 0u;
        if (!n) return;
        uint32_t const first = chunk.range->first[0];
        if (!cap.set || !chunk.out || !chunk.out[kScalePx] || !chunk.out[kScalePy] || !chunk.out[kScalePz] ||
            !chunk.out[kScaleSize] || size_t(first) + n > cap.draw.size()) {
            if (ctx.failureCode) ctx.failureCode->store(kFailChunk, std::memory_order_relaxed);
            return;
        }
        Values const v = Read(ctx.params);
        UsdGenParamField const sizeField =
            ctx.params ? ctx.params->GetScalarField(kSize, v.size) : UsdGenParamField{v.size};
        UsdGenSlot const pos[3] = {kScalePx, kScalePy, kScalePz};
        for (int k = 0; k < 3; ++k) {
            float const *src = cap.set->Column<float>(pos[k]).data() + first;
            auto *dst = static_cast<float *>(chunk.out[pos[k]]);
            for (uint32_t i = 0; i < n; ++i) dst[i] = src[i];
        }
        auto *size = static_cast<float *>(chunk.out[kScaleSize]);
        for (uint32_t i = 0; i < n; ++i) {
            size_t const e = size_t(first) + i;
            float const s = ScaleSize(sizeField.Value(e, e), v.sizeRandom, cap.draw[e]);
            size[size_t(i) * 3 + 0] = size[size_t(i) * 3 + 1] = size[size_t(i) * 3 + 2] = s;
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &record, void *)
{
    return std::make_unique<ScaleGrowOp>(record);
}

}  // namespace

UsdGenOpId UsdGenRegisterScaleGrowOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenScaleGrow";
    d.displayName = "ScaleGrow";
    d.create = &Create;
    d.countChanges = UsdGenCountsAtLevel(1);
    d.traits = kUsdGenOpGenerator;
    gInputTypes[0] = UsdGenRootSetTypeName();
    d.inputTypes = UsdGenSpan(gInputTypes);
    d.outputType = UsdGenScaleSetTypeName();
    d.params = UsdGenSpan(kParams);
    d.hooks.failureMessage = &FailureMessage;
    return r.RegisterOp(d);
}

}  // namespace usdGen
