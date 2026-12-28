// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// Shared math, deterministic hashing, ramp evaluation, Bishop frame transport,
// triangle-mesh closest-point BVH, and RGB image sampling for usdGenFeathers.
#pragma once

#include "usdGen/api/cowArray.h"
#include "usdGen/api/span.h"
#include "usdGen/api/value.h"
#include "usdGen/api/ext/op.h"
#include "usdGenMath/math.h"
#include "usdGenMath/vec.h"
#include "usdGenMath/hash.h"
#include "usdGenSurface/imagePayload.h"
#include "usdGenSurface/maps/mapInput.h"
#include "usdGenSurface/surfaceInput.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace usdGen {
namespace feathers {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kDegToRad = kPi / 180.0f;

// Feather part IDs stored in uniform int plane `featherPart`.
constexpr int32_t kPartRachis = 0;
constexpr int32_t kPartLeftBarb = 1;
constexpr int32_t kPartRightBarb = 2;
constexpr int32_t kPartDownyBarb = 3;

// Deterministic hash salts for feather operators.
constexpr uint32_t kSaltRachisLength = 0x46520001u;
constexpr uint32_t kSaltRachisAzimuth = 0x46520002u;
constexpr uint32_t kSaltRachisPitch = 0x46520003u;
constexpr uint32_t kSaltBarbPos = 0x46420001u;
constexpr uint32_t kSaltBarbLength = 0x46420002u;
constexpr uint32_t kSaltBarbAngle = 0x46420003u;
constexpr uint32_t kSaltBarbSplit = 0x46420004u;
constexpr uint32_t kSaltBarbDowny = 0x46420005u;
constexpr uint32_t kSaltStylePitch = 0x46530001u;
constexpr uint32_t kSaltStyleYaw = 0x46530002u;
constexpr uint32_t kSaltStyleRoll = 0x46530003u;
constexpr uint32_t kSaltStyleScale = 0x46530004u;
constexpr uint32_t kSaltStyleFray = 0x46530005u;
constexpr uint32_t kSaltStyleRuffle = 0x46530006u;
constexpr uint32_t kSaltStampHue = 0x46540001u;
constexpr uint32_t kSaltStampSat = 0x46540002u;
constexpr uint32_t kSaltStampVal = 0x46540003u;

inline float Clamp01(float v) noexcept { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }
inline float Clamp(float v, float lo, float hi) noexcept { return v < lo ? lo : (v > hi ? hi : v); }
inline float Smoothstep(float e0, float e1, float x) noexcept
{
    float const t = Clamp01((x - e0) / std::max(e1 - e0, 1e-6f));
    return t * t * (3.0f - 2.0f * t);
}

inline float Draw01(int seed, uint64_t id, uint32_t salt) noexcept
{
    return UsdGenDraw01(seed, id, salt);
}

inline float DrawSigned(int seed, uint64_t id, uint32_t salt) noexcept
{
    return Draw01(seed, id, salt) * 2.0f - 1.0f;
}

inline uint64_t DoubleBits(double d) noexcept
{
    uint64_t u = 0;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

inline uint64_t FloatBits(float f) noexcept
{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint64_t(u);
}

struct Fnv64 {
    uint64_t h = 0xcbf29ce484222325ull;
    void Mix(uint64_t x) noexcept { h = (h ^ x) * 0x100000001b3ull; }
    void MixDouble(double d) noexcept { Mix(DoubleBits(d)); }
    void MixFloat(float f) noexcept { Mix(FloatBits(f)); }
    void MixVec3(UsdGenVec3f const &v) noexcept
    {
        MixFloat(v[0]);
        MixFloat(v[1]);
        MixFloat(v[2]);
    }
    void MixToken(UsdGenToken const &t) noexcept
    {
        char const *s = t.GetText();
        while (*s) Mix(uint8_t(*s++));
        Mix(0xffu);
    }
    UsdGenEpoch Epoch(uint64_t tag) const noexcept { return {h, h ^ tag}; }
};

inline UsdGenVec3f SafeNormalize(UsdGenVec3f const &v, UsdGenVec3f const &fallback) noexcept
{
    float const l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (l2 <= 1e-16f) return fallback;
    return v * (1.0f / std::sqrt(l2));
}

inline UsdGenVec3f RotateAxisAngle(UsdGenVec3f const &v, UsdGenVec3f const &unitAxis, float radians) noexcept
{
    if (std::fabs(radians) <= 1e-9f) return v;
    float const c = std::cos(radians);
    float const s = std::sin(radians);
    float const dot = UsdGenDot(unitAxis, v);
    UsdGenVec3f const cr = UsdGenCross(unitAxis, v);
    return v * c + cr * s + unitAxis * (dot * (1.0f - c));
}

/// Orthonormal frame along a curve (T = unit tangent, N = surface/up normal, B = T x N).
struct Frame3 {
    UsdGenVec3f T{0.0f, 1.0f, 0.0f};
    UsdGenVec3f N{0.0f, 0.0f, 1.0f};
    UsdGenVec3f B{1.0f, 0.0f, 0.0f};
};

inline Frame3 MakeOrthonormalFrame(UsdGenVec3f const &tangent, UsdGenVec3f const &normalHint) noexcept
{
    Frame3 f;
    f.T = SafeNormalize(tangent, UsdGenVec3f(0.0f, 1.0f, 0.0f));
    UsdGenVec3f n = normalHint - f.T * UsdGenDot(normalHint, f.T);
    if (n.GetLengthSq() <= 1e-10f) {
        UsdGenVec3f alt = std::fabs(f.T[1]) < 0.9f ? UsdGenVec3f(0.0f, 1.0f, 0.0f)
                                                   : UsdGenVec3f(1.0f, 0.0f, 0.0f);
        n = alt - f.T * UsdGenDot(alt, f.T);
    }
    f.N = SafeNormalize(n, UsdGenVec3f(0.0f, 0.0f, 1.0f));
    f.B = SafeNormalize(UsdGenCross(f.T, f.N), UsdGenVec3f(1.0f, 0.0f, 0.0f));
    f.N = SafeNormalize(UsdGenCross(f.B, f.T), f.N);
    return f;
}

/// Rotation-minimizing (Bishop) frame transport from f0 to new tangent t1.
inline Frame3 TransportFrame(Frame3 const &f0, UsdGenVec3f const &t1Raw) noexcept
{
    UsdGenVec3f const t1 = SafeNormalize(t1Raw, f0.T);
    UsdGenVec3f const axis = UsdGenCross(f0.T, t1);
    float const sinA = axis.GetLength();
    float const cosA = Clamp(UsdGenDot(f0.T, t1), -1.0f, 1.0f);
    Frame3 f1;
    f1.T = t1;
    if (sinA > 1e-6f) {
        UsdGenVec3f const u = axis * (1.0f / sinA);
        float const angle = std::atan2(sinA, cosA);
        f1.N = RotateAxisAngle(f0.N, u, angle);
        f1.B = RotateAxisAngle(f0.B, u, angle);
    } else if (cosA < 0.0f) {
        f1.N = -f0.N;
        f1.B = f0.B;
    } else {
        f1.N = f0.N;
        f1.B = f0.B;
    }
    // Re-orthonormalize to prevent drift on long rachii.
    f1.N = SafeNormalize(f1.N - f1.T * UsdGenDot(f1.N, f1.T), f0.N);
    f1.B = SafeNormalize(UsdGenCross(f1.T, f1.N), f0.B);
    return f1;
}

/// Evaluate a sorted (pos, val) float2 knot ramp with linear or Catmull-Rom interpolation.
struct Ramp {
    std::vector<UsdGenVec2f> knots;
    bool linear = false;

    void Load(UsdGenParamView const *params, UsdGenParamSlot slot,
              std::vector<UsdGenVec2f> const &fallback)
    {
        knots.clear();
        if (params) {
            UsdGenValue const empty;
            UsdGenValue const &v = params->GetValue(slot, empty);
            if (v.IsHolding<UsdGenVec2fArray>()) {
                UsdGenVec2fArray const arr = v.UncheckedGet<UsdGenVec2fArray>();
                knots.assign(arr.begin(), arr.end());
            } else if (v.IsHolding<UsdGenFloatArray>()) {
                UsdGenFloatArray const arr = v.UncheckedGet<UsdGenFloatArray>();
                for (size_t i = 0; i + 1 < arr.size(); i += 2)
                    knots.emplace_back(arr[i], arr[i + 1]);
            }
        }
        if (knots.empty()) knots = fallback;
        std::sort(knots.begin(), knots.end(),
                  [](UsdGenVec2f const &a, UsdGenVec2f const &b) { return a[0] < b[0]; });
    }

    float Eval(float t) const noexcept
    {
        if (knots.empty()) return 1.0f;
        if (knots.size() == 1 || t <= knots.front()[0]) return knots.front()[1];
        if (t >= knots.back()[0]) return knots.back()[1];
        size_t hi = 1;
        while (hi < knots.size() - 1 && knots[hi][0] < t) ++hi;
        size_t const lo = hi - 1;
        float const x0 = knots[lo][0], x1 = knots[hi][0];
        float const span = x1 - x0;
        float const u = span > 1e-6f ? Clamp01((t - x0) / span) : 0.0f;
        float const y1 = knots[lo][1], y2 = knots[hi][1];
        if (linear || knots.size() < 3) return y1 + (y2 - y1) * u;
        float const y0 = lo > 0 ? knots[lo - 1][1] : (2.0f * y1 - y2);
        float const y3 = hi + 1 < knots.size() ? knots[hi + 1][1] : (2.0f * y2 - y1);
        float const u2 = u * u, u3 = u2 * u;
        return 0.5f * ((2.0f * y1) + (-y0 + y2) * u +
                       (2.0f * y0 - 5.0f * y1 + 4.0f * y2 - y3) * u2 +
                       (-y0 + 3.0f * y1 - 3.0f * y2 + y3) * u3);
    }

    void MixDigest(Fnv64 &d) const noexcept
    {
        d.Mix(uint64_t(knots.size()));
        for (UsdGenVec2f const &k : knots) {
            d.MixFloat(k[0]);
            d.MixFloat(k[1]);
        }
    }
};

inline void ReadVec2Param(UsdGenParamView const *p, UsdGenParamSlot slot,
                          float defaultLo, float defaultHi, float &lo, float &hi) noexcept
{
    lo = defaultLo;
    hi = defaultHi;
    if (!p) return;
    UsdGenValue const empty;
    UsdGenValue const &v = p->GetValue(slot, empty);
    if (v.IsHolding<UsdGenVec2f>()) {
        UsdGenVec2f const r = v.UncheckedGet<UsdGenVec2f>();
        lo = r[0];
        hi = r[1];
    } else if (v.IsHolding<UsdGenFloatArray>()) {
        UsdGenFloatArray const a = v.UncheckedGet<UsdGenFloatArray>();
        if (a.size() >= 2) {
            lo = a[0];
            hi = a[1];
        }
    }
}

inline UsdGenVec3f ReadVec3Param(UsdGenParamView const *p, UsdGenParamSlot slot,
                                 UsdGenVec3f const &fallback) noexcept
{
    if (!p) return fallback;
    UsdGenValue const empty;
    UsdGenValue const &v = p->GetValue(slot, empty);
    if (v.IsHolding<UsdGenVec3f>()) return v.UncheckedGet<UsdGenVec3f>();
    if (v.IsHolding<UsdGenVec3d>()) {
        UsdGenVec3d const d = v.UncheckedGet<UsdGenVec3d>();
        return UsdGenVec3f(float(d[0]), float(d[1]), float(d[2]));
    }
    return fallback;
}

/// 2D deterministic value noise + fBM in UV space for procedural feather mottling/micro-variation.
inline float Hash2D(int ix, int iy, uint32_t seed) noexcept
{
    uint64_t k = (uint64_t(uint32_t(ix)) << 32) | uint64_t(uint32_t(iy));
    return UsdGenDraw01(int(seed), k, 0x9e3779b9u);
}

inline float ValueNoise2D(float x, float y, uint32_t seed) noexcept
{
    int const ix = int(std::floor(x));
    int const iy = int(std::floor(y));
    float const fx = x - float(ix);
    float const fy = y - float(iy);
    float const ux = fx * fx * (3.0f - 2.0f * fx);
    float const uy = fy * fy * (3.0f - 2.0f * fy);
    float const a = Hash2D(ix, iy, seed);
    float const b = Hash2D(ix + 1, iy, seed);
    float const c = Hash2D(ix, iy + 1, seed);
    float const d = Hash2D(ix + 1, iy + 1, seed);
    return (a + (b - a) * ux) * (1.0f - uy) + (c + (d - c) * ux) * uy;
}

inline float Fbm2D(float x, float y, uint32_t seed, int octaves = 3) noexcept
{
    float sum = 0.0f, amp = 0.5f, norm = 0.0f, freq = 1.0f;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * ValueNoise2D(x * freq, y * freq, seed + uint32_t(o) * 1013u);
        norm += amp;
        amp *= 0.5f;
        freq *= 2.03f;
    }
    return norm > 0.0f ? sum / norm : 0.0f;
}

/// RGB <-> HSV color helpers (h in [0, 1)).
inline UsdGenVec3f RgbToHsv(UsdGenVec3f const &c) noexcept
{
    float const r = std::max(0.0f, c[0]);
    float const g = std::max(0.0f, c[1]);
    float const b = std::max(0.0f, c[2]);
    float const mx = std::max({r, g, b});
    float const mn = std::min({r, g, b});
    float const d = mx - mn;
    float h = 0.0f;
    if (d > 1e-6f) {
        if (mx == r) h = std::fmod((g - b) / d + 6.0f, 6.0f) / 6.0f;
        else if (mx == g) h = ((b - r) / d + 2.0f) / 6.0f;
        else h = ((r - g) / d + 4.0f) / 6.0f;
    }
    float const s = mx > 1e-6f ? d / mx : 0.0f;
    return UsdGenVec3f(h, s, mx);
}

inline UsdGenVec3f HsvToRgb(UsdGenVec3f const &hsv) noexcept
{
    float const h = hsv[0] - std::floor(hsv[0]);
    float const s = Clamp01(hsv[1]);
    float const v = std::max(0.0f, hsv[2]);
    float const hh = h * 6.0f;
    int const i = int(std::floor(hh)) % 6;
    float const f = hh - std::floor(hh);
    float const p = v * (1.0f - s);
    float const q = v * (1.0f - s * f);
    float const t = v * (1.0f - s * (1.0f - f));
    switch (i) {
    case 0: return UsdGenVec3f(v, t, p);
    case 1: return UsdGenVec3f(q, v, p);
    case 2: return UsdGenVec3f(p, v, t);
    case 3: return UsdGenVec3f(p, q, v);
    case 4: return UsdGenVec3f(t, p, v);
    default: return UsdGenVec3f(v, p, q);
    }
}

/// Bilinear RGB sampling from a UsdGenImagePayload (UV (0,0) = bottom-left).
inline UsdGenVec3f SampleImageRGB(UsdGenImagePayload const &img, float u, float v,
                                  bool repeat = false) noexcept
{
    if (!img.IsValid() || img.Width() == 0 || img.Height() == 0 || img.Channels() == 0)
        return UsdGenVec3f(1.0f, 1.0f, 1.0f);
    if (repeat) {
        u = u - std::floor(u);
        v = v - std::floor(v);
    } else {
        u = Clamp01(u);
        v = Clamp01(v);
    }
    uint32_t const W = img.Width(), H = img.Height(), C = img.Channels();
    float const *data = img.Data();
    float const vRow = img.Orientation() == UsdGenImageRowOrientation::TopDown ? (1.0f - v) : v;
    float const fx = u * float(W - 1);
    float const fy = vRow * float(H - 1);
    uint32_t const x0 = std::min(W - 1, uint32_t(std::floor(fx)));
    uint32_t const y0 = std::min(H - 1, uint32_t(std::floor(fy)));
    uint32_t const x1 = std::min(W - 1, x0 + 1);
    uint32_t const y1 = std::min(H - 1, y0 + 1);
    float const tx = fx - float(x0);
    float const ty = fy - float(y0);
    auto fetch = [&](uint32_t x, uint32_t y) -> UsdGenVec3f {
        float const *p = data + (size_t(y) * W + x) * C;
        if (C >= 3) return UsdGenVec3f(p[0], p[1], p[2]);
        return UsdGenVec3f(p[0], p[0], p[0]);
    };
    UsdGenVec3f const c00 = fetch(x0, y0);
    UsdGenVec3f const c10 = fetch(x1, y0);
    UsdGenVec3f const c01 = fetch(x0, y1);
    UsdGenVec3f const c11 = fetch(x1, y1);
    UsdGenVec3f const c0 = c00 + (c10 - c00) * tx;
    UsdGenVec3f const c1 = c01 + (c11 - c01) * tx;
    return c0 + (c1 - c0) * ty;
}

/// Find the first resolved map bound to `relationship` (or nullptr).
inline UsdGenResolvedMapValue const *FindBoundMap(UsdGenCaptureContext const &ctx,
                                                  UsdGenToken const &relationship) noexcept
{
    if (!ctx.mapBindings || ctx.mapBindingCount == 0 || !ctx.maps || ctx.mapCount == 0)
        return nullptr;
    for (uint32_t i = 0; i < ctx.mapBindingCount; ++i) {
        if (ctx.mapBindings[i].relationship != relationship) continue;
        UsdGenNodeKey const key = ctx.mapBindings[i].map;
        for (uint32_t j = 0; j < ctx.mapCount; ++j) {
            if (ctx.maps[j] && ctx.maps[j]->key == key) return ctx.maps[j];
        }
    }
    return nullptr;
}

/// Find decoded ImagePayload from a resolved map (nullptr if not an ImageMap or not decoded).
inline std::shared_ptr<const UsdGenImagePayload> ImagePayloadOf(UsdGenCaptureContext const &ctx,
                                                                UsdGenResolvedMapValue const *m) noexcept
{
    if (!m || !ctx.desc) return {};
    UsdGenInputRecord const *rec = UsdGenFindMapInput(*ctx.desc, m->key);
    if (!rec) return {};
    UsdGenMapInputView const view = UsdGenMapInputView::Of(*rec);
    return view.imagePayload;
}

/// Compact triangle-mesh BVH for exact closest-point and signed-distance queries on a surface.
struct SurfaceTri {
    UsdGenVec3f a, b, c;
    UsdGenVec3f n;
    UsdGenVec3f bmin, bmax, centroid;
};

struct ClosestPointHit {
    UsdGenVec3f point{0.0f, 0.0f, 0.0f};
    UsdGenVec3f normal{0.0f, 1.0f, 0.0f};
    float distSq = std::numeric_limits<float>::max();
    float signedDist = 0.0f;
    bool valid = false;
};

class SurfaceBvh {
public:
    bool Build(UsdGenSurfaceInputView const &surface)
    {
        tris_.clear();
        nodes_.clear();
        UsdGenSpan<const UsdGenVec3f> const pts =
            !surface.points.empty() ? surface.points : surface.restPoints;
        if (pts.empty() || surface.faceVertexCounts.empty() || surface.faceVertexIndices.empty())
            return false;

        // Compute smooth vertex normals for reliable sign evaluation at edges/vertices.
        std::vector<UsdGenVec3f> vNormals(pts.size(), UsdGenVec3f(0.0f, 0.0f, 0.0f));
        size_t idxOff = 0;
        for (size_t f = 0; f < surface.faceVertexCounts.size(); ++f) {
            int const fvc = surface.faceVertexCounts[f];
            if (fvc < 3 || idxOff + size_t(fvc) > surface.faceVertexIndices.size()) {
                idxOff += size_t(std::max(fvc, 0));
                continue;
            }
            int const i0 = surface.faceVertexIndices[idxOff];
            if (i0 < 0 || size_t(i0) >= pts.size()) {
                idxOff += size_t(fvc);
                continue;
            }
            for (int k = 1; k + 1 < fvc; ++k) {
                int const i1 = surface.faceVertexIndices[idxOff + size_t(k)];
                int const i2 = surface.faceVertexIndices[idxOff + size_t(k + 1)];
                if (i1 < 0 || size_t(i1) >= pts.size() || i2 < 0 || size_t(i2) >= pts.size())
                    continue;
                UsdGenVec3f const &pa = pts[i0];
                UsdGenVec3f const &pb = pts[i1];
                UsdGenVec3f const &pc = pts[i2];
                UsdGenVec3f const fn = UsdGenCross(pb - pa, pc - pa);
                float const len2 = fn.GetLengthSq();
                if (len2 <= 1e-18f) continue;
                UsdGenVec3f const unitN = fn * (1.0f / std::sqrt(len2));
                vNormals[i0] += unitN;
                vNormals[i1] += unitN;
                vNormals[i2] += unitN;
                SurfaceTri tri;
                tri.a = pa;
                tri.b = pb;
                tri.c = pc;
                tri.n = unitN;
                tri.bmin = UsdGenVec3f(std::min({pa[0], pb[0], pc[0]}),
                                       std::min({pa[1], pb[1], pc[1]}),
                                       std::min({pa[2], pb[2], pc[2]}));
                tri.bmax = UsdGenVec3f(std::max({pa[0], pb[0], pc[0]}),
                                       std::max({pa[1], pb[1], pc[1]}),
                                       std::max({pa[2], pb[2], pc[2]}));
                tri.centroid = (pa + pb + pc) * (1.0f / 3.0f);
                tris_.push_back(tri);
            }
            idxOff += size_t(fvc);
        }
        if (tris_.empty()) return false;
        nodes_.reserve(tris_.size() * 2);
        BuildNode(0, uint32_t(tris_.size()));
        return true;
    }

    bool Empty() const noexcept { return tris_.empty(); }

    ClosestPointHit ClosestPoint(UsdGenVec3f const &p) const noexcept
    {
        ClosestPointHit best;
        if (nodes_.empty()) return best;
        uint32_t stack[64];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            Node const &node = nodes_[stack[--top]];
            if (BoxDistSq(p, node.bmin, node.bmax) >= best.distSq) continue;
            if (node.count > 0) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    SurfaceTri const &t = tris_[node.start + i];
                    UsdGenVec3f const cp = ClosestOnTriangle(p, t.a, t.b, t.c);
                    UsdGenVec3f const diff = p - cp;
                    float const d2 = diff.GetLengthSq();
                    if (d2 < best.distSq) {
                        best.distSq = d2;
                        best.point = cp;
                        best.normal = t.n;
                        best.signedDist = UsdGenDot(diff, t.n);
                        best.valid = true;
                    }
                }
            } else {
                float const dl = BoxDistSq(p, nodes_[node.left].bmin, nodes_[node.left].bmax);
                float const dr = BoxDistSq(p, nodes_[node.right].bmin, nodes_[node.right].bmax);
                if (dl < dr) {
                    if (dr < best.distSq && top < 64) stack[top++] = node.right;
                    if (dl < best.distSq && top < 64) stack[top++] = node.left;
                } else {
                    if (dl < best.distSq && top < 64) stack[top++] = node.left;
                    if (dr < best.distSq && top < 64) stack[top++] = node.right;
                }
            }
        }
        return best;
    }

private:
    struct Node {
        UsdGenVec3f bmin, bmax;
        uint32_t left = 0, right = 0;
        uint32_t start = 0, count = 0;
    };

    static float BoxDistSq(UsdGenVec3f const &p, UsdGenVec3f const &mn,
                           UsdGenVec3f const &mx) noexcept
    {
        float d2 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float const v = p[k];
            if (v < mn[k]) { float const e = mn[k] - v; d2 += e * e; }
            else if (v > mx[k]) { float const e = v - mx[k]; d2 += e * e; }
        }
        return d2;
    }

    // Christer Ericson, Real-Time Collision Detection §5.1.5
    static UsdGenVec3f ClosestOnTriangle(UsdGenVec3f const &p, UsdGenVec3f const &a,
                                         UsdGenVec3f const &b, UsdGenVec3f const &c) noexcept
    {
        UsdGenVec3f const ab = b - a, ac = c - a, ap = p - a;
        float const d1 = UsdGenDot(ab, ap), d2 = UsdGenDot(ac, ap);
        if (d1 <= 0.0f && d2 <= 0.0f) return a;
        UsdGenVec3f const bp = p - b;
        float const d3 = UsdGenDot(ab, bp), d4 = UsdGenDot(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) return b;
        float const vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
            float const v = d1 / std::max(d1 - d3, 1e-12f);
            return a + ab * v;
        }
        UsdGenVec3f const cp = p - c;
        float const d5 = UsdGenDot(ab, cp), d6 = UsdGenDot(ac, cp);
        if (d6 >= 0.0f && d5 <= d6) return c;
        float const vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
            float const w = d2 / std::max(d2 - d6, 1e-12f);
            return a + ac * w;
        }
        float const va = d3 * d6 - d5 * d4;
        if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
            float const w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-12f);
            return b + (c - b) * w;
        }
        float const denom = 1.0f / std::max(va + vb + vc, 1e-12f);
        float const v = vb * denom;
        float const w = vc * denom;
        return a + ab * v + ac * w;
    }

    uint32_t BuildNode(uint32_t start, uint32_t end)
    {
        uint32_t const idx = uint32_t(nodes_.size());
        nodes_.emplace_back();
        UsdGenVec3f mn(std::numeric_limits<float>::max());
        UsdGenVec3f mx(-std::numeric_limits<float>::max());
        for (uint32_t i = start; i < end; ++i) {
            for (int k = 0; k < 3; ++k) {
                mn[k] = std::min(mn[k], tris_[i].bmin[k]);
                mx[k] = std::max(mx[k], tris_[i].bmax[k]);
            }
        }
        nodes_[idx].bmin = mn;
        nodes_[idx].bmax = mx;
        uint32_t const count = end - start;
        if (count <= 4) {
            nodes_[idx].start = start;
            nodes_[idx].count = count;
            return idx;
        }
        UsdGenVec3f const ext = mx - mn;
        int axis = 0;
        if (ext[1] > ext[axis]) axis = 1;
        if (ext[2] > ext[axis]) axis = 2;
        uint32_t const mid = start + count / 2;
        std::nth_element(tris_.begin() + start, tris_.begin() + mid, tris_.begin() + end,
                         [axis](SurfaceTri const &l, SurfaceTri const &r) {
                             return l.centroid[axis] < r.centroid[axis];
                         });
        uint32_t const left = BuildNode(start, mid);
        uint32_t const right = BuildNode(mid, end);
        nodes_[idx].left = left;
        nodes_[idx].right = right;
        return idx;
    }

    std::vector<SurfaceTri> tris_;
    std::vector<Node> nodes_;
};

}  // namespace feathers
}  // namespace usdGen
