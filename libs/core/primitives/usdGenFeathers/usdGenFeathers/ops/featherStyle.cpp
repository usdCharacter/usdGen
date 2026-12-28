// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenFeathers/ops/featherStyle.h"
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
#include <unordered_map>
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
    kBarbClump,
    kBarbClumpSize,
    kRuffle,
    kFray,
    kDownyFluff,
    kArch,
    kTwist,
    kCupping,
    kProfileKnots,
    kPitchJitter,
    kYawJitter,
    kRollJitter,
    kScaleJitter,
    kCount
};

constexpr UsdGenExprAdmission kBoolGroom{expr::ScalarType::Bool, 1, "bool", D::Groom};
constexpr UsdGenExprAdmission kIntGroom{expr::ScalarType::Int32, 1, "int", D::Groom};
constexpr UsdGenExprAdmission kFloatGroom{expr::ScalarType::Float32, 1, "float", D::Groom};
constexpr UsdGenExprAdmission kFloatAll{expr::ScalarType::Float32, 1, "float", D::All};

UsdGenParamDecl const kParams[kCount] = {
    {"input", UsdGenParamClass::Capture},
    {"surface", UsdGenParamClass::Capture},
    {"seed", UsdGenParamClass::Capture},
    {"enabled", UsdGenParamClass::Value, true, kBoolGroom},
    {"mask", UsdGenParamClass::Value, true, kFloatAll},
    {"barbClump", UsdGenParamClass::Capture, true, kFloatGroom},
    {"barbClumpSize", UsdGenParamClass::Capture, true, kIntGroom},
    {"ruffle", UsdGenParamClass::Capture, true, kFloatGroom},
    {"fray", UsdGenParamClass::Capture, true, kFloatGroom},
    {"downyFluff", UsdGenParamClass::Capture, true, kFloatGroom},
    {"arch", UsdGenParamClass::Capture, true, kFloatGroom},
    {"twist", UsdGenParamClass::Capture, true, kFloatGroom},
    {"cupping", UsdGenParamClass::Capture, true, kFloatGroom},
    {"profile:knots", UsdGenParamClass::Capture},
    {"pitchJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"yawJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"rollJitter", UsdGenParamClass::Capture, true, kFloatGroom},
    {"scaleJitter", UsdGenParamClass::Capture, true, kFloatGroom},
};

struct StyleValues {
    float barbClump = 0.0f;
    int barbClumpSize = 4;
    float ruffle = 0.0f;
    float fray = 0.0f;
    float downyFluff = 0.0f;
    float arch = 0.0f;
    float twist = 0.0f;
    float cupping = 0.0f;
    float pitchJitter = 0.0f;
    float yawJitter = 0.0f;
    float rollJitter = 0.0f;
    float scaleJitter = 0.0f;
    Ramp profile;
};

StyleValues ReadValues(UsdGenParamView const *p)
{
    StyleValues v;
    if (p) {
        v.barbClump = float(p->GetDouble(kBarbClump, 0.0));
        v.barbClumpSize = p->GetInt(kBarbClumpSize, 4);
        v.ruffle = float(p->GetDouble(kRuffle, 0.0));
        v.fray = float(p->GetDouble(kFray, 0.0));
        v.downyFluff = float(p->GetDouble(kDownyFluff, 0.0));
        v.arch = float(p->GetDouble(kArch, 0.0));
        v.twist = float(p->GetDouble(kTwist, 0.0));
        v.cupping = float(p->GetDouble(kCupping, 0.0));
        v.pitchJitter = float(p->GetDouble(kPitchJitter, 0.0));
        v.yawJitter = float(p->GetDouble(kYawJitter, 0.0));
        v.rollJitter = float(p->GetDouble(kRollJitter, 0.0));
        v.scaleJitter = float(p->GetDouble(kScaleJitter, 0.0));
    }
    v.profile.Load(p, kProfileKnots, {{0.0f, 0.0f}, {0.3f, 0.7f}, {1.0f, 1.0f}});
    return v;
}

bool ValidateValues(StyleValues const &v, UsdGenDiagnostics *diag)
{
    auto err = [&](char const *msg) {
        if (diag) diag->Error(msg);
        return false;
    };
    if (!std::isfinite(v.barbClump) || v.barbClump < 0.0f || v.barbClump > 1.0f)
        return err("UsdGenFeatherStyle: usdGen:barbClump must be in [0, 1]");
    if (v.barbClumpSize < 1 || v.barbClumpSize > 64)
        return err("UsdGenFeatherStyle: usdGen:barbClumpSize must be in [1, 64]");
    if (!std::isfinite(v.fray) || v.fray < 0.0f || v.fray > 1.0f)
        return err("UsdGenFeatherStyle: usdGen:fray must be in [0, 1]");
    if (!std::isfinite(v.scaleJitter) || v.scaleJitter < 0.0f || v.scaleJitter > 0.9f)
        return err("UsdGenFeatherStyle: usdGen:scaleJitter must be in [0, 0.9]");
    return true;
}

struct FeatherStyleCapture final : public UsdGenCapture {
    std::vector<float> result;   // totalCvs * 3
    uint64_t upTopology = 0;
    uint64_t upValue = 0;
    uint32_t upCurves = 0;
    uint32_t upCvs = 0;

    std::unique_ptr<UsdGenCapture> Clone() const override
    {
        return std::make_unique<FeatherStyleCapture>(*this);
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
        result.clear();
        upTopology = upValue = 0;
        upCurves = upCvs = 0;
        return true;
    }
};

class FeatherStyleOp final : public UsdGenOp {
public:
    explicit FeatherStyleOp(UsdGenOpRecord const &rec) noexcept : UsdGenOp(rec) {}

    bool Bind(UsdGenParamView const &params, UsdGenDiagnostics *diag) override
    {
        return ValidateValues(ReadValues(&params), diag);
    }

    UsdGenEpoch CaptureDigest(UsdGenCaptureContext const &ctx) const override
    {
        StyleValues const v = ReadValues(ctx.params);
        Fnv64 d;
        d.Mix(uint64_t(ctx.seed));
        d.MixFloat(v.barbClump);
        d.Mix(uint64_t(v.barbClumpSize));
        d.MixFloat(v.ruffle);
        d.MixFloat(v.fray);
        d.MixFloat(v.downyFluff);
        d.MixFloat(v.arch);
        d.MixFloat(v.twist);
        d.MixFloat(v.cupping);
        d.MixFloat(v.pitchJitter);
        d.MixFloat(v.yawJitter);
        d.MixFloat(v.rollJitter);
        d.MixFloat(v.scaleJitter);
        v.profile.MixDigest(d);
        d.Mix(ctx.upstreamGeneration);
        return d.Epoch(0x465374796C6501ull);
    }

    std::unique_ptr<UsdGenCapture> CreateCapture() const override
    {
        return std::make_unique<FeatherStyleCapture>();
    }

    uint32_t PlanesTouched() const override { return kPlanePoints; }

    bool Capture(UsdGenCaptureContext const &ctx, UsdGenOpInputs const &in, UsdGenCapture *out,
                 UsdGenDiagnostics *diag) override
    {
        auto &cap = *static_cast<FeatherStyleCapture *>(out);
        StyleValues const v = ReadValues(ctx.params);
        if (!ValidateValues(v, diag)) return false;

        UsdGenCurveSetView const up = UsdGenCurveSetView::Of(in.Primary());
        cap.upTopology = up.topologyVersion;
        cap.upValue = up.valueVersion;
        cap.upCurves = up.totalCurves;
        cap.upCvs = up.totalCvs;

        uint32_t const nCurves = up.totalCurves;
        uint32_t const nCvs = up.totalCvs;
        cap.result.resize(size_t(nCvs) * 3);
        if (nCurves == 0 || nCvs == 0) return true;

        std::vector<UsdGenVec3f> pts(nCvs);
        for (uint32_t i = 0; i < nCvs; ++i)
            pts[i] = UsdGenVec3f(up.px[i], up.py[i], up.pz[i]);

        bool const ragged = up.cvOffsets.size() == size_t(nCurves) + 1;
        uint32_t const uniformCvs = (!ragged && nCurves > 0) ? (nCvs / nCurves) : 0u;
        auto curveSpan = [&](uint32_t c, uint32_t &first, uint32_t &count) {
            first = ragged ? uint32_t(up.cvOffsets[c]) : c * uniformCvs;
            count = ragged ? (uint32_t(up.cvOffsets[c + 1]) - first) : uniformCvs;
        };

        UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
        UsdGenPlaneView pFid, pPart, pRachisT, pSide;
        bool const hasFid = up.FindPlane(ft.featherId, &pFid, nullptr) && pFid.i.size() == nCurves;
        bool const hasPart = up.FindPlane(ft.featherPart, &pPart, nullptr) && pPart.i.size() == nCurves;
        bool const hasRachisT = up.FindPlane(ft.featherRachisT, &pRachisT, nullptr) && pRachisT.f.size() == nCurves;
        bool const hasSide = up.FindPlane(ft.featherSide, &pSide, nullptr) && pSide.f.size() == nCurves;

        struct Group {
            int32_t fid = 0;
            uint32_t rachis = UINT32_MAX;
            std::vector<uint32_t> leftBarbs;
            std::vector<uint32_t> rightBarbs;
            std::vector<uint32_t> allCurves;
        };
        std::unordered_map<int32_t, uint32_t> map;
        std::vector<Group> groups;
        for (uint32_t c = 0; c < nCurves; ++c) {
            int32_t const fid = hasFid ? pFid.i[c] : int32_t(c);
            int32_t const part = hasPart ? pPart.i[c] : kPartRachis;
            float const side = hasSide ? pSide.f[c] : 0.0f;
            auto it = map.find(fid);
            uint32_t idx = 0;
            if (it == map.end()) {
                idx = uint32_t(groups.size());
                map.emplace(fid, idx);
                groups.push_back(Group{fid, UINT32_MAX, {}, {}, {}});
            } else {
                idx = it->second;
            }
            Group &g = groups[idx];
            g.allCurves.push_back(c);
            if (part == kPartRachis && g.rachis == UINT32_MAX) {
                g.rachis = c;
            } else if (side < 0.0f || part == kPartLeftBarb) {
                g.leftBarbs.push_back(c);
            } else {
                g.rightBarbs.push_back(c);
            }
        }

        // Helper: barb clumping on one vane side (ordered along featherRachisT).
        auto clumpSideBarbs = [&](std::vector<uint32_t> &sideBarbs) {
            if (v.barbClump <= 0.0f || v.barbClumpSize < 2 || sideBarbs.size() < 2) return;
            std::sort(sideBarbs.begin(), sideBarbs.end(), [&](uint32_t a, uint32_t b) {
                float const ta = hasRachisT ? pRachisT.f[a] : float(a);
                float const tb = hasRachisT ? pRachisT.f[b] : float(b);
                return ta < tb;
            });
            size_t const step = size_t(v.barbClumpSize);
            for (size_t base = 0; base < sideBarbs.size(); base += step) {
                size_t const end = std::min(sideBarbs.size(), base + step);
                size_t const center = base + (end - base) / 2;
                uint32_t cFirst = 0, cCount = 0;
                curveSpan(sideBarbs[center], cFirst, cCount);
                if (cCount < 2) continue;
                UsdGenVec3f const cRoot = pts[cFirst];
                UsdGenVec3f const cTip = pts[cFirst + cCount - 1];
                for (size_t k = base; k < end; ++k) {
                    if (k == center) continue;
                    uint32_t const bc = sideBarbs[k];
                    if (hasPart && pPart.i[bc] == kPartDownyBarb) continue;
                    uint32_t bFirst = 0, bCount = 0;
                    curveSpan(bc, bFirst, bCount);
                    if (bCount < 2) continue;
                    float const rT = hasRachisT ? pRachisT.f[bc] : 0.5f;
                    float const env = Clamp01(v.profile.Eval(rT));
                    UsdGenVec3f const bRoot = pts[bFirst];
                    // Pull barb tips smoothly toward the clump leader's tip while anchoring roots!
                    for (uint32_t i = 1; i < bCount; ++i) {
                        float const bt = float(i) / float(bCount - 1);
                        // Blend toward center barb's trajectory shifted so root stays attached.
                        uint32_t const ci = std::min(cCount - 1, uint32_t(std::lround(bt * float(cCount - 1))));
                        UsdGenVec3f const target = bRoot + (pts[cFirst + ci] - cRoot) * (1.0f - 0.5f * bt) +
                                                   (cTip - bRoot) * (0.5f * bt * bt);
                        float const w = v.barbClump * env * bt * bt;
                        pts[bFirst + i] = pts[bFirst + i] + (target - pts[bFirst + i]) * w;
                    }
                }
            }
        };

        for (Group &g : groups) {
            if (g.allCurves.empty()) continue;
            uint32_t const refCurve = g.rachis != UINT32_MAX ? g.rachis : g.allCurves.front();
            uint32_t rFirst = 0, rCount = 0;
            curveSpan(refCurve, rFirst, rCount);
            if (rCount < 2) continue;

            UsdGenVec3f const rootPos = pts[rFirst];
            UsdGenVec3f const rDir = pts[rFirst + rCount - 1] - rootPos;
            float const featherLen = std::max(rDir.GetLength(), 1e-4f);
            UsdGenVec3f const rootN = refCurve < up.rootN.size() ? up.rootN[refCurve] : UsdGenVec3f(0.0f, 1.0f, 0.0f);
            Frame3 const rootFrame = MakeOrthonormalFrame(rDir, rootN);

            // 1. Barb-level styling: clumping, ruffle, fray, downy fluff, cupping.
            clumpSideBarbs(g.leftBarbs);
            clumpSideBarbs(g.rightBarbs);

            for (uint32_t c : g.allCurves) {
                int32_t const part = hasPart ? pPart.i[c] : kPartRachis;
                if (part == kPartRachis) continue;
                uint32_t bFirst = 0, bCount = 0;
                curveSpan(c, bFirst, bCount);
                if (bCount < 2) continue;
                uint64_t const cid = c < up.curveId.size() ? up.curveId[c] : uint64_t(c);
                float const rT = hasRachisT ? pRachisT.f[c] : 0.5f;
                float const env = Clamp01(v.profile.Eval(rT));
                UsdGenVec3f const bN = c < up.rootN.size() ? SafeNormalize(up.rootN[c], rootFrame.N) : rootFrame.N;
                UsdGenVec3f const bT = SafeNormalize(pts[bFirst + bCount - 1] - pts[bFirst], rootFrame.B);
                UsdGenVec3f const bSide = SafeNormalize(UsdGenCross(bN, bT), rootFrame.T);
                float const barbLen = (pts[bFirst + bCount - 1] - pts[bFirst]).GetLength();

                float const ruffleDraw = DrawSigned(int(ctx.seed), cid, kSaltStyleRuffle);
                float const frayDraw = Draw01(int(ctx.seed), cid, kSaltStyleFray);
                bool const isFrayed = v.fray > 0.0f && frayDraw < v.fray * 0.35f;
                float const fraySign = DrawSigned(int(ctx.seed), cid + 31ull, kSaltStyleFray);
                float const frayLift = DrawSigned(int(ctx.seed), cid + 67ull, kSaltStyleFray);

                for (uint32_t i = 1; i < bCount; ++i) {
                    float const bt = float(i) / float(bCount - 1);
                    float const bt2 = bt * bt;
                    UsdGenVec3f delta(0.0f, 0.0f, 0.0f);

                    if (v.ruffle != 0.0f) {
                        delta += bN * (v.ruffle * env * barbLen * 0.25f * ruffleDraw * bt2);
                    }
                    if (v.cupping != 0.0f && part != kPartDownyBarb) {
                        delta += bN * (-v.cupping * env * barbLen * 0.35f * bt2);
                    }
                    if (isFrayed && part != kPartDownyBarb) {
                        float const fAmt = v.fray * env * barbLen * 0.42f * bt2;
                        delta += bSide * (fraySign * fAmt) + bN * (frayLift * fAmt * 0.5f);
                    }
                    if (v.downyFluff > 0.0f && part == kPartDownyBarb) {
                        float const phase = frayDraw * kTwoPi;
                        float const amp = v.downyFluff * barbLen * 0.45f * bt2;
                        delta += bN * (std::sin(bt * 4.0f + phase) * amp) +
                                 bSide * (std::cos(bt * 3.5f + phase) * amp);
                    }
                    pts[bFirst + i] += delta;
                }
            }

            // 2. Whole-feather along-rachis arch & twist (keeping barbs attached to their rachis).
            if (std::fabs(v.arch) > 1e-4f || std::fabs(v.twist) > 1e-4f) {
                float const archRad = v.arch * kDegToRad;
                float const twistRad = v.twist * kDegToRad;
                for (uint32_t c : g.allCurves) {
                    uint32_t f0 = 0, cnt = 0;
                    curveSpan(c, f0, cnt);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        UsdGenVec3f rel = pts[f0 + i] - rootPos;
                        float const s = Clamp01(UsdGenDot(rel, rootFrame.T) / featherLen);
                        float const env = Clamp01(v.profile.Eval(s));
                        if (std::fabs(twistRad) > 1e-5f) {
                            float const ang = twistRad * s * env;
                            // Rotate perpendicular offset around rachis axis T.
                            UsdGenVec3f const axial = rootFrame.T * UsdGenDot(rel, rootFrame.T);
                            UsdGenVec3f const perp = rel - axial;
                            rel = axial + RotateAxisAngle(perp, rootFrame.T, ang);
                        }
                        if (std::fabs(archRad) > 1e-5f) {
                            float const bend = -archRad * s * env * 0.5f;
                            rel = RotateAxisAngle(rel, rootFrame.B, bend);
                        }
                        pts[f0 + i] = rootPos + rel;
                    }
                }
            }

            // 3. Per-feather rigid jitter around rootPos (pitch/yaw/roll/scale).
            bool const hasRigid = std::fabs(v.pitchJitter) > 1e-4f || std::fabs(v.yawJitter) > 1e-4f ||
                                  std::fabs(v.rollJitter) > 1e-4f || std::fabs(v.scaleJitter) > 1e-4f;
            if (hasRigid) {
                uint64_t const fKey = uint64_t(uint32_t(g.fid)) + 1ull;
                float const pitch = v.pitchJitter * kDegToRad * DrawSigned(int(ctx.seed), fKey, kSaltStylePitch);
                float const yaw = v.yawJitter * kDegToRad * DrawSigned(int(ctx.seed), fKey, kSaltStyleYaw);
                float const roll = v.rollJitter * kDegToRad * DrawSigned(int(ctx.seed), fKey, kSaltStyleRoll);
                float const scale = 1.0f + v.scaleJitter * DrawSigned(int(ctx.seed), fKey, kSaltStyleScale);
                for (uint32_t c : g.allCurves) {
                    uint32_t f0 = 0, cnt = 0;
                    curveSpan(c, f0, cnt);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        UsdGenVec3f rel = (pts[f0 + i] - rootPos) * scale;
                        rel = RotateAxisAngle(rel, rootFrame.T, roll);
                        rel = RotateAxisAngle(rel, rootFrame.B, pitch);
                        rel = RotateAxisAngle(rel, rootFrame.N, yaw);
                        pts[f0 + i] = rootPos + rel;
                    }
                }
            }
        }

        for (uint32_t i = 0; i < nCvs; ++i) {
            cap.result[size_t(i) * 3 + 0] = pts[i][0];
            cap.result[size_t(i) * 3 + 1] = pts[i][1];
            cap.result[size_t(i) * 3 + 2] = pts[i][2];
        }
        return true;
    }

    void Evaluate(UsdGenEvalContext const &ctx, UsdGenCapture const &captureIn,
                  UsdGenChunkView const &chunk) const override
    {
        UsdGenCurveChunk curve(chunk);
        auto const &cap = static_cast<FeatherStyleCapture const &>(captureIn);
        UsdGenParamView const *p = ctx.params;
        UsdGenParamField const maskField = p ? p->GetScalarField(kMask, 1.0) : UsdGenParamField{1.0};
        size_t const curveBase = curve.desc ? size_t(curve.desc->firstCurve) : 0;
        size_t const firstCv = curve.desc ? size_t(curve.desc->firstCv) : 0;
        bool const ragged = curve.cvOffsets != nullptr;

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
                if (m <= 0.0f || cv * 3 + 2 >= cap.result.size()) {
                    curve.px[o] = curve.inPx[o];
                    curve.py[o] = curve.inPy[o];
                    curve.pz[o] = curve.inPz[o];
                } else {
                    float const *r = &cap.result[cv * 3];
                    curve.px[o] = m >= 1.0f ? r[0] : curve.inPx[o] + (r[0] - curve.inPx[o]) * m;
                    curve.py[o] = m >= 1.0f ? r[1] : curve.inPy[o] + (r[1] - curve.inPy[o]) * m;
                    curve.pz[o] = m >= 1.0f ? r[2] : curve.inPz[o] + (r[2] - curve.inPz[o]) * m;
                }
            }
        }
    }
};

std::unique_ptr<UsdGenOp> Create(UsdGenOpRecord const &rec, void *)
{
    return std::make_unique<FeatherStyleOp>(rec);
}

}  // namespace

UsdGenOpId UsdGenRegisterFeatherStyleOp(UsdGenRegistrar &r)
{
    UsdGenOpDef d;
    d.name = "UsdGenFeatherStyle";
    d.displayName = "FeatherStyle";
    d.create = &Create;
    d.countChanges = 0;
    d.params = UsdGenSpan(kParams);
    return r.RegisterOp(d);
}

}  // namespace usdGen
