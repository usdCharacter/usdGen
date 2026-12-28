// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// Shared math, quaternion/frame utilities, knot ramps, deterministic noise,
// color/image helpers, and triangle-mesh BVH closest-point queries for usdGenScales.
#pragma once
#include "usdGen/api/ext/op.h"
#include "usdGen/api/graphSpec.h"
#include "usdGen/api/types.h"
#include "usdGen/api/value.h"
#include "usdGen/api/writeSet.h"
#include "usdGenMath/hash.h"
#include "usdGenSurface/imagePayload.h"
#include "usdGenSurface/maps/mapInput.h"
#include "usdGenSurface/surfaceInput.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace usdGen {
namespace scales {

// Draw salts (pinned: changing existing salts is a look change).
constexpr uint32_t kSaltSize = 0x5363537Au;          // "ScSz"
constexpr uint32_t kSaltProto = 0x53635072u;         // "ScPr"
constexpr uint32_t kSaltJitterTurn = 0x53634A52u;    // "ScJR"
constexpr uint32_t kSaltJitterSize = 0x53634A53u;    // "ScJS"
constexpr uint32_t kSaltStylePitch = 0x53635350u;    // "ScSP"
constexpr uint32_t kSaltStyleYaw = 0x53635359u;      // "ScSY"
constexpr uint32_t kSaltStyleRoll = 0x53635352u;     // "ScSR"
constexpr uint32_t kSaltStyleAspect = 0x53635341u;   // "ScSA"
constexpr uint32_t kSaltStyleWear = 0x53635357u;     // "ScSW"
constexpr uint32_t kSaltStyleNoise = 0x5363534Eu;    // "ScSN"
constexpr uint32_t kSaltStampHue = 0x53634875u;      // "ScHu"
constexpr uint32_t kSaltStampSat = 0x53635361u;      // "ScSa"
constexpr uint32_t kSaltStampVal = 0x53635661u;      // "ScVa"
constexpr uint32_t kSaltStampRough = 0x53635267u;    // "ScRg"
constexpr uint32_t kSaltStampPat = 0x53635061u;      // "ScPa"

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kDegToRad = kPi / 180.0f;

inline float Clamp(float x, float lo, float hi) noexcept { return x < lo ? lo : (x > hi ? hi : x); }
inline float Clamp01(float x) noexcept { return Clamp(x, 0.0f, 1.0f); }
inline float SmoothStep(float e0, float e1, float x) noexcept
{
    float const t = Clamp01((x - e0) / (std::fabs(e1 - e0) > 1e-7f ? (e1 - e0) : 1.0f));
    return t * t * (3.0f - 2.0f * t);
}

struct Quat { float i = 0.0f, j = 0.0f, k = 0.0f, w = 1.0f; };
struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline V3 Add(V3 a, V3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 Sub(V3 a, V3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 Mul(V3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float Dot(V3 a, V3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 Cross(V3 a, V3 b) noexcept
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float LengthSq(V3 v) noexcept { return Dot(v, v); }
inline float Length(V3 v) noexcept { return std::sqrt(LengthSq(v)); }

/// False (v unchanged) when v is degenerate or not finite.
inline bool Normalize(V3 &v) noexcept
{
    float const len = std::sqrt(Dot(v, v));
    if (!(len > 1.0e-12f) || !std::isfinite(len)) return false;
    v = Mul(v, 1.0f / len);
    return true;
}

inline V3 SafeNormalize(V3 v, V3 fb) noexcept
{
    return Normalize(v) ? v : fb;
}

/// Hamilton product a * b (b applied first).
inline Quat Mul(Quat a, Quat b) noexcept
{
    Quat q;
    q.w = a.w * b.w - a.i * b.i - a.j * b.j - a.k * b.k;
    q.i = a.w * b.i + a.i * b.w + a.j * b.k - a.k * b.j;
    q.j = a.w * b.j - a.i * b.k + a.j * b.w + a.k * b.i;
    q.k = a.w * b.k + a.i * b.j - a.j * b.i + a.k * b.w;
    return q;
}

/// Rotate vector v by unit quaternion q.
inline V3 Rotate(Quat q, V3 v) noexcept
{
    V3 const u{q.i, q.j, q.k};
    V3 const t = Mul(Cross(u, v), 2.0f);
    return Add(Add(v, Mul(t, q.w)), Cross(u, t));
}

/// Rotation by 'degrees' about local axis 0 (x), 1 (y) or 2 (z).
inline Quat AxisAngle(int axis, float degrees) noexcept
{
    constexpr float kHalfRadians = kPi / 360.0f;
    float const h = degrees * kHalfRadians;
    float const s = std::sin(h);
    Quat q;
    q.w = std::cos(h);
    (axis == 0 ? q.i : axis == 1 ? q.j : q.k) = s;
    return q;
}

/// Unit length, real part >= 0 (one sign per rotation).
inline Quat Canonical(Quat q) noexcept
{
    float const len = std::sqrt(q.i * q.i + q.j * q.j + q.k * q.k + q.w * q.w);
    if (!(len > 0.0f) || !std::isfinite(len)) return Quat{};
    float const s = (q.w < 0.0f ? -1.0f : 1.0f) / len;
    return {q.i * s, q.j * s, q.k * s, q.w * s};
}

/// Rotation by 'radians' about arbitrary unit axis.
inline Quat AxisAngleVec(V3 axis, float radians) noexcept
{
    V3 a = axis;
    if (!Normalize(a) || std::fabs(radians) < 1e-8f) return Quat{};
    float const h = radians * 0.5f;
    float const s = std::sin(h);
    return Canonical({a.x * s, a.y * s, a.z * s, std::cos(h)});
}

/// The rotation taking local x, y, z to the root frame (tangent, normal,
/// tangent x normal): the normal is kept, the tangent is made orthogonal to
/// it. Degenerate inputs fall back to +Y and the axis least aligned with it.
inline Quat FrameOrientation(V3 tangent, V3 normal) noexcept
{
    V3 n = normal;
    if (!Normalize(n)) n = {0.0f, 1.0f, 0.0f};
    V3 t = Sub(tangent, Mul(n, Dot(tangent, n)));
    if (!Normalize(t)) {
        V3 const a = std::fabs(n.x) <= std::fabs(n.y) && std::fabs(n.x) <= std::fabs(n.z)
            ? V3{1.0f, 0.0f, 0.0f} : std::fabs(n.y) <= std::fabs(n.z) ? V3{0.0f, 1.0f, 0.0f}
                                                                      : V3{0.0f, 0.0f, 1.0f};
        t = Sub(a, Mul(n, Dot(a, n)));
        Normalize(t);
    }
    V3 const b = Cross(t, n);
    // Columns t, n, b; Shepperd's method.
    float const m00 = t.x, m01 = n.x, m02 = b.x;
    float const m10 = t.y, m11 = n.y, m12 = b.y;
    float const m20 = t.z, m21 = n.z, m22 = b.z;
    float const trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        float const s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.i = (m21 - m12) / s;
        q.j = (m02 - m20) / s;
        q.k = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        float const s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.i = 0.25f * s;
        q.j = (m01 + m10) / s;
        q.k = (m02 + m20) / s;
    } else if (m11 > m22) {
        float const s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.i = (m01 + m10) / s;
        q.j = 0.25f * s;
        q.k = (m12 + m21) / s;
    } else {
        float const s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.i = (m02 + m20) / s;
        q.j = (m12 + m21) / s;
        q.k = 0.25f * s;
    }
    return Canonical(q);
}

/// Extract local tangent (X), normal (Y), binormal (Z) axes from orientation quaternion.
inline void FrameAxes(Quat q, V3 &T, V3 &N, V3 &B) noexcept
{
    T = SafeNormalize(Rotate(q, {1.0f, 0.0f, 0.0f}), {1.0f, 0.0f, 0.0f});
    N = SafeNormalize(Rotate(q, {0.0f, 1.0f, 0.0f}), {0.0f, 1.0f, 0.0f});
    B = SafeNormalize(Cross(T, N), {0.0f, 0.0f, 1.0f});
}

/// Uniform draw in [-1, 1) on (seed, id).
inline float Signed(uint32_t seed, uint64_t id, uint32_t salt) noexcept
{
    return UsdGenDraw01(int(seed), id, salt) * 2.0f - 1.0f;
}

/// FNV-1a digest builder for capture epochs.
struct Digest {
    uint64_t h = 0xcbf29ce484222325ull;
    void MixU64(uint64_t v) noexcept
    {
        h ^= v;
        h *= 0x100000001b3ull;
    }
    void MixInt(int v) noexcept { MixU64(uint64_t(uint32_t(v))); }
    void MixFloat(float v) noexcept
    {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        MixU64(u);
    }
    void MixDouble(double v) noexcept
    {
        uint64_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        MixU64(u);
    }
    void MixVec3(V3 const &v) noexcept { MixFloat(v.x); MixFloat(v.y); MixFloat(v.z); }
    void MixToken(UsdGenToken const &t) noexcept
    {
        char const *s = t.GetText();
        if (!s) { MixU64(0); return; }
        for (size_t i = 0; s[i] != '\0'; ++i) MixU64(uint8_t(s[i]));
        MixU64(0xFFu);
    }
    UsdGenEpoch Finish() const noexcept { return {h, h ^ 0x9E3779B97F4A7C15ull}; }
};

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

    void Mix(Digest &d) const noexcept
    {
        d.MixInt(int(knots.size()));
        for (auto const &k : knots) { d.MixFloat(k[0]); d.MixFloat(k[1]); }
    }
};

inline V3 ReadVec3Param(UsdGenParamView const *p, UsdGenParamSlot slot, V3 fallback) noexcept
{
    if (!p) return fallback;
    UsdGenValue const empty;
    UsdGenValue const &v = p->GetValue(slot, empty);
    if (v.IsHolding<UsdGenVec3f>()) {
        UsdGenVec3f const a = v.UncheckedGet<UsdGenVec3f>();
        return {a[0], a[1], a[2]};
    }
    if (v.IsHolding<UsdGenVec3d>()) {
        UsdGenVec3d const a = v.UncheckedGet<UsdGenVec3d>();
        return {float(a[0]), float(a[1]), float(a[2])};
    }
    return fallback;
}

/// 2D deterministic value noise + fBM in UV space.
inline float Hash2D(int ix, int iy, uint32_t seed) noexcept
{
    uint64_t const k = (uint64_t(uint32_t(ix)) << 32) | uint64_t(uint32_t(iy));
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
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * ValueNoise2D(x, y, seed + uint32_t(i) * 1013u);
        norm += amp;
        x *= 2.03f;
        y *= 2.07f;
        amp *= 0.5f;
    }
    return norm > 0.0f ? sum / norm : 0.5f;
}

/// RGB <-> HSV color conversions.
inline V3 RgbToHsv(V3 c) noexcept
{
    float const r = c.x, g = c.y, b = c.z;
    float const mx = std::max(r, std::max(g, b));
    float const mn = std::min(r, std::min(g, b));
    float const d = mx - mn;
    float h = 0.0f;
    if (d > 1e-6f) {
        if (mx == r) h = std::fmod((g - b) / d, 6.0f);
        else if (mx == g) h = (b - r) / d + 2.0f;
        else h = (r - g) / d + 4.0f;
        h /= 6.0f;
        if (h < 0.0f) h += 1.0f;
    }
    float const s = mx > 1e-6f ? d / mx : 0.0f;
    return {h, s, mx};
}

inline V3 HsvToRgb(V3 hsv) noexcept
{
    float h = hsv.x - std::floor(hsv.x);
    float const s = Clamp01(hsv.y);
    float const v = std::max(0.0f, hsv.z);
    float const c = v * s;
    float const x = c * (1.0f - std::fabs(std::fmod(h * 6.0f, 2.0f) - 1.0f));
    float const m = v - c;
    int const sector = int(std::floor(h * 6.0f)) % 6;
    float r = 0, g = 0, b = 0;
    switch (sector) {
    case 0: r = c; g = x; b = 0; break;
    case 1: r = x; g = c; b = 0; break;
    case 2: r = 0; g = c; b = x; break;
    case 3: r = 0; g = x; b = c; break;
    case 4: r = x; g = 0; b = c; break;
    default: r = c; g = 0; b = x; break;
    }
    return {r + m, g + m, b + m};
}

inline V3 LerpV3(V3 a, V3 b, float t) noexcept
{
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}

/// Bilinear RGB sampling from a UsdGenImagePayload at UV in [0, 1]^2.
inline V3 SampleImageRGB(UsdGenImagePayload const &img, float u, float v) noexcept
{
    if (!img.IsValid()) return {1.0f, 1.0f, 1.0f};
    uint32_t const w = img.Width();
    uint32_t const h = img.Height();
    uint32_t const ch = img.Channels();
    float const uu = Clamp01(u);
    float const vv = Clamp01(v);
    float const fx = uu * float(w > 1 ? w - 1 : 0);
    float const fy = (img.Orientation() == UsdGenImageRowOrientation::TopDown ? (1.0f - vv) : vv) *
                     float(h > 1 ? h - 1 : 0);
    uint32_t const x0 = std::min(w - 1, uint32_t(std::floor(fx)));
    uint32_t const y0 = std::min(h - 1, uint32_t(std::floor(fy)));
    uint32_t const x1 = std::min(w - 1, x0 + 1);
    uint32_t const y1 = std::min(h - 1, y0 + 1);
    float const tx = fx - float(x0);
    float const ty = fy - float(y0);
    float const *data = img.Data();
    auto fetch = [&](uint32_t x, uint32_t y) -> V3 {
        size_t const off = (size_t(y) * size_t(w) + size_t(x)) * size_t(ch);
        if (ch >= 3) return {data[off], data[off + 1], data[off + 2]};
        float const g = data[off];
        return {g, g, g};
    };
    V3 const c00 = fetch(x0, y0);
    V3 const c10 = fetch(x1, y0);
    V3 const c01 = fetch(x0, y1);
    V3 const c11 = fetch(x1, y1);
    return LerpV3(LerpV3(c00, c10, tx), LerpV3(c01, c11, tx), ty);
}

inline float SampleImageLuminance(UsdGenImagePayload const &img, float u, float v) noexcept
{
    V3 const rgb = SampleImageRGB(img, u, v);
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

/// Find the first resolved map bound to `rel` (or nullptr).
inline UsdGenResolvedMapValue const *FindBoundMap(UsdGenCaptureContext const &ctx,
                                                  UsdGenToken const &rel) noexcept
{
    if (!ctx.mapBindings || ctx.mapBindingCount == 0 || !ctx.maps || ctx.mapCount == 0)
        return nullptr;
    for (uint32_t i = 0; i < ctx.mapBindingCount; ++i) {
        if (ctx.mapBindings[i].relationship != rel) continue;
        UsdGenNodeKey const key = ctx.mapBindings[i].map;
        for (uint32_t j = 0; j < ctx.mapCount; ++j) {
            if (ctx.maps[j] && ctx.maps[j]->key == key) return ctx.maps[j];
        }
    }
    return nullptr;
}

inline std::shared_ptr<const UsdGenImagePayload> ImagePayloadOf(UsdGenCaptureContext const &ctx,
                                                                UsdGenResolvedMapValue const *m) noexcept
{
    if (!m || !ctx.desc) return {};
    UsdGenInputRecord const *rec = UsdGenFindMapInput(*ctx.desc, m->key);
    if (!rec) return {};
    UsdGenMapInputView const view = UsdGenMapInputView::Of(*rec);
    return view.imagePayload;
}

/// Closest point on triangle ABC + outward normal.
struct ClosestPointHit {
    V3 point{0.0f, 0.0f, 0.0f};
    V3 normal{0.0f, 1.0f, 0.0f};
    float distSq = std::numeric_limits<float>::max();
    float signedDist = 0.0f;
    bool valid = false;
};

inline V3 ClosestPointOnTriangle(V3 const &p, V3 const &a, V3 const &b, V3 const &c) noexcept
{
    V3 const ab = Sub(b, a);
    V3 const ac = Sub(c, a);
    V3 const ap = Sub(p, a);
    float const d1 = Dot(ab, ap);
    float const d2 = Dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    V3 const bp = Sub(p, b);
    float const d3 = Dot(ab, bp);
    float const d4 = Dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    float const vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float const v = d1 / (d1 - d3);
        return Add(a, Mul(ab, v));
    }

    V3 const cp = Sub(p, c);
    float const d5 = Dot(ab, cp);
    float const d6 = Dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    float const vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float const w = d2 / (d2 - d6);
        return Add(a, Mul(ac, w));
    }

    float const va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return Add(b, Mul(Sub(c, b), w));
    }

    float const denom = 1.0f / (va + vb + vc);
    float const v = vb * denom;
    float const w = vc * denom;
    return Add(Add(a, Mul(ab, v)), Mul(ac, w));
}

/// Compact AABB BVH over a triangulated UsdGenSurfaceInputView for fast closest-point queries.
class SurfaceBvh {
public:
    struct Tri {
        V3 a, b, c;
        V3 n;
        V3 bmin, bmax, centroid;
    };
    struct Node {
        V3 bmin, bmax;
        uint32_t left = 0, right = 0, first = 0, count = 0;
    };

    bool Empty() const noexcept { return _tris.empty(); }

    void Build(UsdGenSurfaceInputView const &surf)
    {
        _tris.clear();
        _nodes.clear();
        UsdGenSpan<const UsdGenVec3f> const pts = !surf.points.empty() ? surf.points : surf.restPoints;
        if (pts.empty() || surf.faceVertexCounts.empty() || surf.faceVertexIndices.empty()) return;

        auto toV3 = [](UsdGenVec3f const &v) noexcept -> V3 { return {v[0], v[1], v[2]}; };
        size_t cursor = 0;
        for (size_t f = 0; f < surf.faceVertexCounts.size(); ++f) {
            int const fvc = surf.faceVertexCounts[f];
            if (fvc < 3 || cursor + size_t(fvc) > surf.faceVertexIndices.size()) {
                cursor += size_t(std::max(0, fvc));
                continue;
            }
            int const i0 = surf.faceVertexIndices[cursor];
            if (i0 < 0 || size_t(i0) >= pts.size()) { cursor += size_t(fvc); continue; }
            V3 const p0 = toV3(pts[size_t(i0)]);
            for (int k = 1; k + 1 < fvc; ++k) {
                int const i1 = surf.faceVertexIndices[cursor + size_t(k)];
                int const i2 = surf.faceVertexIndices[cursor + size_t(k + 1)];
                if (i1 < 0 || i2 < 0 || size_t(i1) >= pts.size() || size_t(i2) >= pts.size()) continue;
                V3 const p1 = toV3(pts[size_t(i1)]);
                V3 const p2 = toV3(pts[size_t(i2)]);
                V3 const cr = Cross(Sub(p1, p0), Sub(p2, p0));
                if (LengthSq(cr) < 1e-16f) continue;
                Tri t;
                t.a = p0; t.b = p1; t.c = p2;
                t.n = SafeNormalize(cr, {0.0f, 1.0f, 0.0f});
                t.bmin = {std::min(p0.x, std::min(p1.x, p2.x)),
                          std::min(p0.y, std::min(p1.y, p2.y)),
                          std::min(p0.z, std::min(p1.z, p2.z))};
                t.bmax = {std::max(p0.x, std::max(p1.x, p2.x)),
                          std::max(p0.y, std::max(p1.y, p2.y)),
                          std::max(p0.z, std::max(p1.z, p2.z))};
                t.centroid = Mul(Add(Add(p0, p1), p2), 1.0f / 3.0f);
                _tris.push_back(t);
            }
            cursor += size_t(fvc);
        }
        if (_tris.empty()) return;
        _nodes.reserve(_tris.size() * 2);
        BuildNode(0, uint32_t(_tris.size()));
    }

    ClosestPointHit ClosestPoint(V3 const &p) const noexcept
    {
        ClosestPointHit best;
        if (_nodes.empty()) return best;
        uint32_t stack[64];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            Node const &nd = _nodes[stack[--top]];
            if (BoxDistSq(p, nd.bmin, nd.bmax) >= best.distSq) continue;
            if (nd.count > 0) {
                for (uint32_t i = nd.first; i < nd.first + nd.count; ++i) {
                    Tri const &t = _tris[i];
                    V3 const q = ClosestPointOnTriangle(p, t.a, t.b, t.c);
                    float const d2 = LengthSq(Sub(p, q));
                    if (d2 < best.distSq) {
                        best.distSq = d2;
                        best.point = q;
                        best.normal = t.n;
                        best.signedDist = Dot(Sub(p, q), t.n);
                        best.valid = true;
                    }
                }
            } else {
                float const dl = BoxDistSq(p, _nodes[nd.left].bmin, _nodes[nd.left].bmax);
                float const dr = BoxDistSq(p, _nodes[nd.right].bmin, _nodes[nd.right].bmax);
                if (dl < dr) {
                    if (dr < best.distSq && top < 64) stack[top++] = nd.right;
                    if (dl < best.distSq && top < 64) stack[top++] = nd.left;
                } else {
                    if (dl < best.distSq && top < 64) stack[top++] = nd.left;
                    if (dr < best.distSq && top < 64) stack[top++] = nd.right;
                }
            }
        }
        return best;
    }

private:
    static float BoxDistSq(V3 const &p, V3 const &mn, V3 const &mx) noexcept
    {
        float dx = p.x < mn.x ? mn.x - p.x : (p.x > mx.x ? p.x - mx.x : 0.0f);
        float dy = p.y < mn.y ? mn.y - p.y : (p.y > mx.y ? p.y - mx.y : 0.0f);
        float dz = p.z < mn.z ? mn.z - p.z : (p.z > mx.z ? p.z - mx.z : 0.0f);
        return dx * dx + dy * dy + dz * dz;
    }

    uint32_t BuildNode(uint32_t first, uint32_t count)
    {
        uint32_t const idx = uint32_t(_nodes.size());
        _nodes.push_back(Node{});
        V3 mn{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
        V3 mx{-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
        for (uint32_t i = first; i < first + count; ++i) {
            mn.x = std::min(mn.x, _tris[i].bmin.x); mn.y = std::min(mn.y, _tris[i].bmin.y); mn.z = std::min(mn.z, _tris[i].bmin.z);
            mx.x = std::max(mx.x, _tris[i].bmax.x); mx.y = std::max(mx.y, _tris[i].bmax.y); mx.z = std::max(mx.z, _tris[i].bmax.z);
        }
        _nodes[idx].bmin = mn;
        _nodes[idx].bmax = mx;
        if (count <= 6) {
            _nodes[idx].first = first;
            _nodes[idx].count = count;
            return idx;
        }
        V3 const ext = Sub(mx, mn);
        int const axis = (ext.y > ext.x && ext.y >= ext.z) ? 1 : (ext.z > ext.x ? 2 : 0);
        uint32_t const mid = first + count / 2;
        std::nth_element(_tris.begin() + first, _tris.begin() + mid, _tris.begin() + first + count,
                         [axis](Tri const &a, Tri const &b) {
                             float const ca = axis == 0 ? a.centroid.x : (axis == 1 ? a.centroid.y : a.centroid.z);
                             float const cb = axis == 0 ? b.centroid.x : (axis == 1 ? b.centroid.y : b.centroid.z);
                             return ca < cb;
                         });
        uint32_t const l = BuildNode(first, mid - first);
        uint32_t const r = BuildNode(mid, first + count - mid);
        _nodes[idx].left = l;
        _nodes[idx].right = r;
        return idx;
    }

    std::vector<Tri> _tris;
    std::vector<Node> _nodes;
};

/// Helper: find a dynamic channel slot by name on an element set view.
inline UsdGenSlot FindChannelSlot(UsdGenElementSetView const &set, UsdGenToken const &name) noexcept
{
    if (!set.channels) return kUsdGenNoSlot;
    return set.channels->Find(name);
}

/// Build a Fresh UsdGenWriteSet for a ScaleSet Capture that plans `staticWritten`
/// AND carries forward every upstream dynamic channel from `primary` so no
/// upstream scale primvars (scaleFlowT, scaleLayer, scaleWear, ...) are dropped.
inline UsdGenWriteSet BeginScaleCaptureWrite(UsdGenElementLayout const &layout,
                                             UsdGenElementSetView const &primary,
                                             uint32_t n,
                                             UsdGenSpan<const UsdGenSlot> staticWritten)
{
    std::vector<UsdGenChannelDesc> dyn;
    std::vector<UsdGenSlot> srcSlots;
    if (primary.channels && n > 0) {
        for (UsdGenSlot s = primary.channels->StaticCount(); s < primary.channels->Size(); ++s) {
            if (primary.Has(s) && primary.columns[s]) {
                dyn.push_back((*primary.channels)[s]);
                srcSlots.push_back(s);
            }
        }
    }
    UsdGenRef<const UsdGenChannelTable> const table = UsdGenChannelTable::Make(
        layout, UsdGenSpan<const UsdGenChannelDesc>(dyn.data(), dyn.size()));
    uint32_t const counts[1] = {n};
    UsdGenWriteSet w = UsdGenWriteSet::Fresh(table, UsdGenSpan<const uint32_t>(counts, 1));
    std::vector<UsdGenSlot> planned;
    if (n > 0) {
        planned.insert(planned.end(), staticWritten.begin(), staticWritten.end());
        for (size_t i = 0; i < dyn.size(); ++i)
            planned.push_back(UsdGenSlot(table->StaticCount() + i));
    }
    w.Plan(UsdGenSpan<const UsdGenSlot>(planned.data(), planned.size()));
    if (n > 0) {
        for (size_t i = 0; i < dyn.size(); ++i) {
            UsdGenSlot const dst = UsdGenSlot(table->StaticCount() + i);
            UsdGenSlot const src = srcSlots[i];
            size_t const srcBytes = size_t(primary.Values(src)) * UsdGenScalarBytes(dyn[i].scalar);
            UsdGenSpan<uint8_t> const dstSpan = w.Write<uint8_t>(dst, 0);
            size_t const copyN = std::min(srcBytes, dstSpan.size());
            if (copyN > 0 && dstSpan.data())
                std::memcpy(dstSpan.data(), primary.columns[src], copyN);
        }
    }
    return w;
}

}  // namespace scales
}  // namespace usdGen
