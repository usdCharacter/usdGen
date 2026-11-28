// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenScales/ops/scaleJitter.h"
#include "usdGenScales/ops/scaleMath.h"
#include "usdGenScales/types/scaleSet.h"

#include "usdGen/api/diagnostics.h"
#include "usdGen/api/writeSet.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/opDef.h"
#include "usdGen/api/ext/registrar.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace usdGen {

namespace {

using namespace scales;
using D = expr::Domain;

enum Param : UsdGenParamSlot { kInput, kSeed, kEnabled, kRotateJitter, kSizeJitter, kCount };

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Value, true, kBoolGroom},
    {"rotateJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"sizeJitter", UsdGenParamClass::Value, true, kFloatGroom},
};
char const *gTypes[1] = {nullptr};

enum Failure : uint32_t { kFailNone, kFailChunk };

char const *FailureMessage(uint32_t code)
{
    return code == kFailChunk ? "UsdGenScaleJitter: a chunk has no position, id or size column" : nullptr;
}

uint64_t Bits(double d)
{
    uint64_t u;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

bool Check(double rotateJitter, double sizeJitter, UsdGenDiagnostics *diag)
{
    char const *error = nullptr;
    if (!std::isfinite(rotateJitter) || rotateJitter < 0.0 || rotateJitter > 180.0)
        error = "UsdGenScaleJitter: usdGen:rotateJitter must be in [0, 180] degrees";
    else if (!std::isfinite(sizeJitter) || sizeJitter < 0.0 || sizeJitter > 1.0)
        error = "UsdGenScaleJitter: usdGen:sizeJitter must be in [0, 1]";
    if (error && diag) diag->Error(error);
    return !error;
}

double RotateJitter(UsdGenParamView const *p) { return p ? p->GetDouble(kRotateJitter, 0.0) : 0.0; }
double SizeJitter(UsdGenParamView const *p) { return p ? p->GetDouble(kSizeJitter, 0.0) : 0.0; }

/// Owns the turned orientations; every other channel follows the input.
class ScaleJitterCapture final : public UsdGenCapture
{
public:
    UsdGenRef<const UsdGenElementSet> set;
    uint64_t upTopology = 0, upValue = 0;
    uint32_t upCount = 0;

    UsdGenRef<const UsdGenElementSet> Output() const override { return set; }
    bool ValidForTopology(UsdGenElementSetView const &in) const override
    {
        return in.topologyVersion == upTopology && in.valueVersion == upValue && in.count[1] == upCount;
    }
    std::unique_ptr<UsdGenCapture> Clone() const override { return std::make_unique<ScaleJitterCapture>(*this); }
    bool Recyclable() const override { return true; }
    bool Recycle() override
    {
        set = {};
        upTopology = upValue = 0;
        upCount = 0;
        return true;
    }
};

class ScaleJitterOp final : public UsdGenOp
{
public:
    explicit ScaleJitterOp(UsdGenOpRecord const &record) noexcept : UsdGenOp(record) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return Check(RotateJitter(&params), SizeJitter(&params), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        uint64_t h = 0xcbf29ce484222325ull;
        auto feed = [&h](uint64_t x) { h = (h ^ x) * 0x100000001b3ull; };
        feed(Bits(RotateJitter(ctx.params)));
        feed(ctx.seed);
        return {h, h ^ 0x9E3779B97F4A7C15ull};
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<ScaleJitterCapture>();
    }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<ScaleJitterCapture *>(out);
        double const turn = RotateJitter(ctx.params);
        if (!Check(turn, SizeJitter(ctx.params), diag)) return false;
        UsdGenElementSetView const &primary = in.Primary();
        uint32_t const n = primary.channels ? primary.count[1] : 0u;
        if (n && !UsdGenIsScaleSet(primary)) {
            if (diag) diag->Error("UsdGenScaleJitter: the input is not a ScaleSet");
            return false;
        }
        if (n && (!primary.Has(kScaleId) || !primary.Has(kScaleOrient) ||
                  primary.Values(kScaleId) != n || primary.Values(kScaleOrient) != size_t(n) * 4)) {
            if (diag) diag->Error("UsdGenScaleJitter: the input has no ids or orientations");
            return false;
        }
        cap.upTopology = primary.topologyVersion;
        cap.upValue = primary.valueVersion;
        cap.upCount = n;

        UsdGenRef<const UsdGenChannelTable> const table = UsdGenChannelTable::Make(UsdGenScaleSetLayout(), {});
        uint32_t const counts[1] = {n};
        UsdGenWriteSet w = UsdGenWriteSet::Fresh(table, UsdGenSpan<const uint32_t>(counts, 1));
        UsdGenSlot const written[1] = {kScaleOrient};
        w.Plan(n ? UsdGenSpan<const UsdGenSlot>(written, 1) : UsdGenSpan<const UsdGenSlot>());
        if (n) {
            UsdGenSpan<float> const orient = w.Write<float>(kScaleOrient);
            if (orient.size() != size_t(n) * 4) {
                if (diag) diag->Error("UsdGenScaleJitter: output columns have the wrong size");
                return false;
            }
            uint64_t const *ids = primary.Column<uint64_t>(kScaleId);
            float const *src = primary.Column<float>(kScaleOrient);
            for (uint32_t c = 0; c < n; ++c) {
                float const *q0 = src + size_t(c) * 4;
                Quat const q{q0[0], q0[1], q0[2], q0[3]};
                Quat const r = turn == 0.0
                    ? q : Canonical(Mul(q, AxisAngle(1, float(turn) * Signed(ctx.seed, ids[c], kSaltJitterTurn))));
                float *dst = orient.data() + size_t(c) * 4;
                dst[0] = r.i;
                dst[1] = r.j;
                dst[2] = r.k;
                dst[3] = r.w;
            }
        }
        cap.set = std::move(w).Seal();
        return true;
    }

    uint32_t PlanesTouched() const override { return kPlanePoints | kPlaneWidths; }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &, UsdGenChunkView const &chunk) const override
    {
        uint32_t const n = chunk.range ? chunk.range->count[0] : 0u;
        if (!n) return;
        UsdGenSlot const pos[3] = {kScalePx, kScalePy, kScalePz};
        bool ok = chunk.in && chunk.out && chunk.in[kScaleId] && chunk.in[kScaleSize] && chunk.out[kScaleSize];
        for (int k = 0; ok && k < 3; ++k) ok = chunk.in[pos[k]] && chunk.out[pos[k]];
        if (!ok) {
            if (ctx.failureCode) ctx.failureCode->store(kFailChunk, std::memory_order_relaxed);
            return;
        }
        for (int k = 0; k < 3; ++k) {
            auto const *src = static_cast<float const *>(chunk.in[pos[k]]);
            auto *dst = static_cast<float *>(chunk.out[pos[k]]);
            for (uint32_t i = 0; i < n; ++i) dst[i] = src[i];
        }
        float const jitter = float(SizeJitter(ctx.params));
        auto const *ids = static_cast<uint64_t const *>(chunk.in[kScaleId]);
        auto const *src = static_cast<float const *>(chunk.in[kScaleSize]);
        auto *dst = static_cast<float *>(chunk.out[kScaleSize]);
        for (uint32_t i = 0; i < n; ++i) {
            float const f = 1.0f + jitter * Signed(ctx.seed, ids[i], kSaltJitterSize);
            for (int k = 0; k < 3; ++k) dst[size_t(i) * 3 + k] = src[size_t(i) * 3 + k] * f;
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &record, void *)
{
    return std::make_unique<ScaleJitterOp>(record);
}

}  // namespace

UsdGenOpId UsdGenRegisterScaleJitterOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenScaleJitter";
    d.displayName = "ScaleJitter";
    d.create = &Create;
    gTypes[0] = UsdGenScaleSetTypeName();
    d.inputTypes = UsdGenSpan(gTypes);
    d.outputType = UsdGenScaleSetTypeName();
    d.params = UsdGenSpan(kParams);
    d.hooks.failureMessage = &FailureMessage;
    return r.RegisterOp(d);
}

}  // namespace usdGen
