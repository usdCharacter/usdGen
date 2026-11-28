// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// Private helpers of the scale ops: quaternions (i, j, k, real) in float,
// the frame-to-orientation rule and the per-scale draw salts.
#pragma once
#include "usdGenMath/hash.h"
#include <cmath>
#include <cstdint>

namespace usdGen {
namespace scales {

// Draw salts (pinned: changing one is a look change).
constexpr uint32_t kSaltSize = 0x5363537Au;        // "ScSz"
constexpr uint32_t kSaltProto = 0x53635072u;       // "ScPr"
constexpr uint32_t kSaltJitterTurn = 0x53634A52u;  // "ScJR"
constexpr uint32_t kSaltJitterSize = 0x53634A53u;  // "ScJS"

struct Quat { float i = 0.0f, j = 0.0f, k = 0.0f, w = 1.0f; };
struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 Cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 Sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 Mul(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
/// False (v unchanged) when v is degenerate or not finite.
inline bool Normalize(V3 &v)
{
    float const len = std::sqrt(Dot(v, v));
    if (!(len > 1.0e-12f) || !std::isfinite(len)) return false;
    v = Mul(v, 1.0f / len);
    return true;
}

/// Hamilton product a * b (b applied first).
inline Quat Mul(Quat a, Quat b)
{
    Quat q;
    q.w = a.w * b.w - a.i * b.i - a.j * b.j - a.k * b.k;
    q.i = a.w * b.i + a.i * b.w + a.j * b.k - a.k * b.j;
    q.j = a.w * b.j - a.i * b.k + a.j * b.w + a.k * b.i;
    q.k = a.w * b.k + a.i * b.j - a.j * b.i + a.k * b.w;
    return q;
}

/// Rotation by 'degrees' about local axis 0 (x), 1 (y) or 2 (z).
inline Quat AxisAngle(int axis, float degrees)
{
    constexpr float kHalfRadians = 3.14159265358979323846f / 360.0f;
    float const h = degrees * kHalfRadians;
    float const s = std::sin(h);
    Quat q;
    q.w = std::cos(h);
    (axis == 0 ? q.i : axis == 1 ? q.j : q.k) = s;
    return q;
}

/// Unit length, real part >= 0 (one sign per rotation).
inline Quat Canonical(Quat q)
{
    float const len = std::sqrt(q.i * q.i + q.j * q.j + q.k * q.k + q.w * q.w);
    if (!(len > 0.0f) || !std::isfinite(len)) return Quat{};
    float const s = (q.w < 0.0f ? -1.0f : 1.0f) / len;
    return {q.i * s, q.j * s, q.k * s, q.w * s};
}

/// The rotation taking local x, y, z to the root frame (tangent, normal,
/// tangent x normal): the normal is kept, the tangent is made orthogonal to
/// it. Degenerate inputs fall back to +Y and the axis least aligned with it.
inline Quat FrameOrientation(V3 tangent, V3 normal)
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

/// Uniform draw in [-1, 1) on (seed, id).
inline float Signed(uint32_t seed, uint64_t id, uint32_t salt)
{
    return UsdGenDraw01(int(seed), id, salt) * 2.0f - 1.0f;
}

}  // namespace scales
}  // namespace usdGen
