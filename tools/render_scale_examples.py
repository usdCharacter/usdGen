#!/usr/bin/env python3
"""Generate usdGen scale textures, sculpted 3D prototype meshes, USD example
scenes, operation-stack diagram, and usdview/Storm renders for visual
verification.

Usage:
    python3 tools/render_scale_examples.py --generate-only
    python3 tools/render_scale_examples.py --render
"""

# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "examples" / "scales"
TEXTURES_DIR = EXAMPLES_DIR / "textures"
RENDERS_DIR = ROOT / "renders" / "scales"


def camera_matrix(eye, target, up=(0.0, 1.0, 0.0)):
    def unit(v):
        d = math.sqrt(sum(x * x for x in v))
        return tuple(x / d for x in v) if d > 1e-12 else (0.0, 0.0, 1.0)

    def cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    back = unit(tuple(eye[i] - target[i] for i in range(3)))
    right = unit(cross(up, back))
    real_up = cross(back, right)
    rows = [(*right, 0.0), (*real_up, 0.0), (*back, 0.0), (*eye, 1.0)]
    return "( " + ", ".join("(" + ", ".join(f"{v:.7f}" for v in row) + ")" for row in rows) + " )"


def fmt_pts(pts):
    return "[" + ", ".join(f"({x:.5f}, {y:.5f}, {z:.5f})" for x, y, z in pts) + "]"


def fmt_uvs(uvs):
    return "[" + ", ".join(f"({u:.5f}, {v:.5f})" for u, v in uvs) + "]"


def compute_smooth_normals(pts, counts, indices):
    accum = [[0.0, 0.0, 0.0] for _ in pts]
    cursor = 0
    for c in counts:
        i0, i1, i2 = indices[cursor], indices[cursor + 1], indices[cursor + 2]
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        for k in range(c):
            vi = indices[cursor + k]
            accum[vi][0] += nx
            accum[vi][1] += ny
            accum[vi][2] += nz
        cursor += c
    out = []
    for nx, ny, nz in accum:
        d = math.sqrt(nx * nx + ny * ny + nz * nz)
        out.append((nx / d, ny / d, nz / d) if d > 1e-12 else (0.0, 1.0, 0.0))
    return out


def build_curved_patch_mesh(name, cx, cy, cz, size_x, size_z, arch_y, seg_u=18, seg_v=18,
                            mat="/World/Looks/Skin", bend_mode="dome"):
    """Build a smoothly arched body/dome surface mesh with outward +Y normals."""
    pts = []
    uvs = []
    for j in range(seg_v + 1):
        v = j / seg_v
        z = (v - 0.5) * size_z
        for i in range(seg_u + 1):
            u = i / seg_u
            x = (u - 0.5) * size_x
            nx = (u - 0.5) * 2.0
            nz = (v - 0.5) * 2.0
            if bend_mode == "cylinder":
                # Arched across X (spine down the center), gently curved along Z
                y = arch_y * math.cos(nx * 1.18) * (0.90 + 0.10 * math.cos(nz * 0.9)) - arch_y * 0.42
            else:
                y = arch_y * math.cos(nx * 1.15) * math.cos(nz * 0.95) - arch_y * 0.45
            pts.append((cx + x, cy + y, cz + z))
            uvs.append((u, v))
    counts = []
    indices = []
    for j in range(seg_v):
        for i in range(seg_u):
            a = j * (seg_u + 1) + i
            b = a + 1
            c = a + (seg_u + 1) + 1
            d = a + (seg_u + 1)
            counts.append(4)
            # Outward +Y winding
            indices.extend([a, d, c, b])
    normals = compute_smooth_normals(pts, counts, indices)
    return f'''    def Mesh "{name}" (prepend apiSchemas = ["UsdGenRestAPI", "MaterialBindingAPI"]) {{
        rel material:binding = <{mat}>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [{", ".join(str(c) for c in counts)}]
        int[] faceVertexIndices = [{", ".join(str(i) for i in indices)}]
        point3f[] points = {fmt_pts(pts)}
        normal3f[] normals = {fmt_pts(normals)} (interpolation = "vertex")
        point3f[] primvars:rest = {fmt_pts(pts)} (interpolation = "vertex")
        texCoord2f[] primvars:st = {fmt_uvs(uvs)} (interpolation = "vertex")
    }}'''


def build_scale_prototype_mesh(name, shape="diamond", mat="/World/Looks/ScaleDefault"):
    """Build a sculpted 3D scale prototype mesh in local prototype space:
      +X: base (0) to trailing tip (1.0)
      +Y: outward thickness / dome / dorsal keel
      +Z: lateral width (symmetric around 0)
      vertex primvars:st: s in [0,1] base->tip, t in [0,1] left->right (0.5 = keel)
    Omits primvars:displayColor so instancer-level displayColor binds in Storm.
    """
    nu = 9
    nv = 8

    def profile(u, v_signed):
        # u in [0,1] base->tip, v_signed in [-1,1] left->right
        av = abs(v_signed)
        if shape == "diamond":
            # Keeled dragon/viper kite scale
            if u < 0.35:
                half_w = 0.24 + 0.34 * math.sin((u / 0.35) * math.pi * 0.5)
            else:
                t = (u - 0.35) / 0.65
                half_w = 0.58 * ((1.0 - t) ** 0.72)
            half_w = max(0.015, half_w)
            dome = math.sin(max(0.0, min(1.0, u)) * math.pi) * (1.0 - av * av)
            keel = (1.0 - min(1.0, av * 2.2)) ** 2 * math.sin(u * math.pi * 0.92)
            edge_bevel = max(0.0, 1.0 - (av ** 4)) * (1.0 - 0.55 * (u ** 3))
            top_y = 0.025 * edge_bevel + 0.10 * dome + 0.11 * keel
            bot_y = 0.005 * dome
            x_len = 1.02
        elif shape == "cycloid":
            # Rounded overlapping fish/rainbow-boa cycloid scale
            half_w = 0.26 + 0.32 * math.sin((u ** 0.78) * math.pi)
            if u > 0.72:
                t = (u - 0.72) / 0.28
                half_w = max(0.04, 0.56 * math.sqrt(max(0.0, 1.0 - t * t * 0.96)))
            dome = (0.35 + 0.65 * math.sin(u * math.pi * 0.88)) * (1.0 - 0.82 * av * av)
            ripple = 0.008 * math.sin(u * math.pi * 8.0) * (1.0 - av * av)
            top_y = 0.018 + 0.095 * dome + ripple
            bot_y = 0.004 * dome
            x_len = 0.96
        elif shape == "scute":
            # Tall dorsal ridge armored scute with pronounced central crest
            if u < 0.38:
                half_w = 0.30 + 0.34 * math.sin((u / 0.38) * math.pi * 0.5)
            else:
                t = (u - 0.38) / 0.62
                half_w = 0.64 * ((1.0 - t) ** 0.65)
            half_w = max(0.02, half_w)
            dome = math.sin(u * math.pi) * (1.0 - av * av)
            crest = ((1.0 - min(1.0, av * 2.6)) ** 2) * (math.sin(u * math.pi) ** 0.85)
            top_y = 0.035 + 0.11 * dome + 0.24 * crest
            bot_y = 0.006 * dome
            x_len = 1.10
        else:
            # Beveled hexagonal/shield armor plate
            if u < 0.20:
                half_w = 0.42 + 0.14 * (u / 0.20)
            elif u < 0.68:
                half_w = 0.56
            else:
                t = (u - 0.68) / 0.32
                half_w = 0.56 * (1.0 - 0.86 * (t ** 1.15))
            half_w = max(0.04, half_w)
            bevel = min(1.0, (1.0 - av) * 4.0) * min(1.0, (1.0 - u) * 5.0 + 0.15) * min(1.0, u * 6.0 + 0.25)
            boss = (1.0 - min(1.0, av * 2.0)) ** 2 * math.sin(u * math.pi)
            top_y = 0.022 + 0.088 * bevel + 0.055 * boss
            bot_y = 0.005 * bevel
            x_len = 1.00

        x = u * x_len
        z = v_signed * half_w
        # Slight longitudinal arch so trailing tip hugs downward slightly
        arch_drop = -0.028 * (u * u)
        return x, top_y + arch_drop, bot_y + arch_drop, z

    # Build top grid + bottom grid stitched cleanly along perimeter
    pts = []
    uvs = []
    # Top vertices: indices 0 .. (nu+1)*(nv+1)-1
    # st.x = lateral width in [0,1] (0.5 = central keel), st.y = base->tip in [0,1]
    for i in range(nu + 1):
        u = i / nu
        for j in range(nv + 1):
            t = j / nv
            vs = (t - 0.5) * 2.0
            x, ty, _, z = profile(u, vs)
            pts.append((x, ty, z))
            uvs.append((t, u))
    top_count = len(pts)
    # Bottom vertices
    for i in range(nu + 1):
        u = i / nu
        for j in range(nv + 1):
            t = j / nv
            vs = (t - 0.5) * 2.0
            x, _, by, z = profile(u, vs)
            pts.append((x, by, z))
            uvs.append((t, u))

    counts = []
    indices = []
    stride = nv + 1

    # Top surface: normal points +Y (since +X x +Z = -Y, use (a, b, c, d) where a=(i,j), b=(i,j+1), c=(i+1,j+1), d=(i+1,j))
    # Check: (b-a) = +Z, (d-a) = +X -> (+Z) x (+X) = +Y!
    for i in range(nu):
        for j in range(nv):
            a = i * stride + j
            b = i * stride + (j + 1)
            c = (i + 1) * stride + (j + 1)
            d = (i + 1) * stride + j
            counts.append(4)
            indices.extend([a, b, c, d])

    # Bottom surface: normal points -Y
    for i in range(nu):
        for j in range(nv):
            a = top_count + i * stride + j
            b = top_count + i * stride + (j + 1)
            c = top_count + (i + 1) * stride + (j + 1)
            d = top_count + (i + 1) * stride + j
            counts.append(4)
            indices.extend([a, d, c, b])

    # Stitch side walls (left j=0, right j=nv, base i=0, tip i=nu)
    for i in range(nu):
        # Left wall (j=0, outward -Z): (a_top, d_top, d_bot, a_bot)
        a_t = i * stride
        d_t = (i + 1) * stride
        a_b = top_count + a_t
        d_b = top_count + d_t
        counts.append(4)
        indices.extend([a_t, d_t, d_b, a_b])
        # Right wall (j=nv, outward +Z)
        b_t = i * stride + nv
        c_t = (i + 1) * stride + nv
        b_b = top_count + b_t
        c_b = top_count + c_t
        counts.append(4)
        indices.extend([b_t, b_b, c_b, c_t])
    for j in range(nv):
        # Tip wall (i=nu, outward +X)
        d_t = nu * stride + j
        c_t = nu * stride + (j + 1)
        d_b = top_count + d_t
        c_b = top_count + c_t
        counts.append(4)
        indices.extend([d_t, c_t, c_b, d_b])
        # Base wall (i=0, outward -X)
        a_t = j
        b_t = j + 1
        a_b = top_count + a_t
        b_b = top_count + b_t
        counts.append(4)
        indices.extend([a_t, a_b, b_b, b_t])

    normals = compute_smooth_normals(pts, counts, indices)
    return f'''        def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            rel material:binding = <{mat}>
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [{", ".join(str(c) for c in counts)}]
            int[] faceVertexIndices = [{", ".join(str(i) for i in indices)}]
            point3f[] points = {fmt_pts(pts)}
            normal3f[] normals = {fmt_pts(normals)} (interpolation = "vertex")
            texCoord2f[] primvars:st = {fmt_uvs(uvs)} (interpolation = "vertex")
        }}'''


def generate_textures():
    """Generate crisp procedural 2D PNG maps for scale macro stamping and anatomical sizing."""
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Koi / Dragon Body Macro Color Map (u across flanks/spine, v head->tail)
    w, h = 512, 512
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        v = 1.0 - y / (h - 1)
        for x in range(w):
            u = x / (w - 1)
            spine = abs(u - 0.5) * 2.0  # 0 at dorsal spine, 1 at lower flanks
            # Base warm pearl-ivory flanks blending into golden-amber upper flanks
            r = 0.90 - 0.10 * (1.0 - spine)
            g = 0.84 - 0.24 * (1.0 - spine)
            b = 0.72 - 0.44 * (1.0 - spine)

            # Bold vermilion-crimson koi/dragon dorsal saddles along spine
            saddle_wave = math.sin(v * math.pi * 3.5 + 0.35 * math.sin(u * math.pi * 2.0))
            saddle_reach = 0.52 + 0.26 * saddle_wave
            if spine < saddle_reach:
                t = max(0.0, min(1.0, (saddle_reach - spine) * 8.0))
                cr, cg, cb = 0.86, 0.14, 0.06
                # Rich gold dorsal ridge accent right along the spine centerline
                if spine < 0.16:
                    gt = max(0.0, min(1.0, (0.16 - spine) * 10.0))
                    cr = cr * (1.0 - gt) + 0.94 * gt
                    cg = cg * (1.0 - gt) + 0.68 * gt
                    cb = cb * (1.0 - gt) + 0.12 * gt
                r = r * (1.0 - t) + cr * t
                g = g * (1.0 - t) + cg * t
                b = b * (1.0 - t) + cb * t

            # Crisp sumi-ink obsidian tiger/koi markings on mid-flanks
            spots = [
                (0.24, 0.22, 0.10), (0.76, 0.28, 0.11),
                (0.20, 0.56, 0.12), (0.80, 0.62, 0.10),
                (0.32, 0.82, 0.09), (0.68, 0.86, 0.11),
                (0.50, 0.44, 0.08), (0.50, 0.74, 0.07),
            ]
            for sx, sy, sr in spots:
                d = math.hypot((u - sx) * 1.1, (v - sy) * 0.9)
                if d < sr:
                    st = max(0.0, min(1.0, (sr - d) / (sr * 0.35)))
                    r = r * (1.0 - st) + 0.05 * st
                    g = g * (1.0 - st) + 0.06 * st
                    b = b * (1.0 - st) + 0.08 * st

            # Subtle turquoise-emerald lateral accent band near belly edge
            if 0.62 < spine < 0.82:
                bt = math.sin(((spine - 0.62) / 0.20) * math.pi) * (0.45 + 0.45 * math.sin(v * math.pi * 6.0))
                bt = max(0.0, min(0.75, bt))
                r = r * (1.0 - bt) + 0.08 * bt
                g = g * (1.0 - bt) + 0.56 * bt
                b = b * (1.0 - bt) + 0.54 * bt

            px[x, y] = (
                int(max(0.0, min(1.0, r)) * 255),
                int(max(0.0, min(1.0, g)) * 255),
                int(max(0.0, min(1.0, b)) * 255),
            )
    img.save(TEXTURES_DIR / "koi_dragon_color_map.png")

    # 2. Anatomical Scale Size Map (large dorsal scutes at u=0.5, smaller flank scales on edges)
    smap = Image.new("RGB", (256, 256))
    spx = smap.load()
    for y in range(256):
        v = 1.0 - y / 255.0
        for x in range(256):
            u = x / 255.0
            spine = abs(u - 0.5) * 2.0
            # Largest along central spine (1.0), tapering smoothly to 0.42 on lower flanks,
            # plus mild head-to-tail graduation along v
            dorsal = math.exp(-(spine * spine) * 3.8)
            tail_taper = 0.82 + 0.18 * math.sin(v * math.pi * 0.85 + 0.15)
            val = (0.40 + 0.60 * dorsal) * tail_taper
            iv = int(max(0.0, min(1.0, val)) * 255)
            spx[x, y] = (iv, iv, iv)
    smap.save(TEXTURES_DIR / "dragon_size_map.png")


def studio_lights(sky_asset="../maps/StinsonBeach.hdr"):
    return f'''    def DistantLight "Key" {{
        color3f inputs:color = (1.0, 0.95, 0.88)
        float inputs:intensity = 1.35
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-40, -34, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DistantLight "Rim" {{
        color3f inputs:color = (0.76, 0.88, 1.0)
        float inputs:intensity = 0.85
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-24, 148, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DistantLight "Fill" {{
        color3f inputs:color = (0.86, 0.91, 1.0)
        float inputs:intensity = 0.48
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-55, 42, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DomeLight "Sky" {{
        asset inputs:texture:file = @{sky_asset}@
        color3f inputs:color = (0.86, 0.90, 0.98)
        float inputs:intensity = 0.36
    }}'''


def scale_materials():
    return '''    def Scope "Looks" {
        def Material "Plinth" {
            token outputs:surface.connect = </World/Looks/Plinth/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.042, 0.050, 0.062)
                float inputs:roughness = 0.86
                token outputs:surface
            }
        }
        def Material "Skin" {
            token outputs:surface.connect = </World/Looks/Skin/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.065, 0.058, 0.054)
                float inputs:roughness = 0.78
                token outputs:surface
            }
        }
        def Material "SkinCopper" {
            token outputs:surface.connect = </World/Looks/SkinCopper/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.28, 0.14, 0.09)
                float inputs:roughness = 0.65
                token outputs:surface
            }
        }
        def Material "ScaleDragon" {
            token outputs:surface.connect = </World/Looks/ScaleDragon/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdGenScaleSurface"
                color3f inputs:edgeColor = (0.86, 0.74, 0.34)
                float inputs:clearcoat = 0.48
                float inputs:iridescenceGain = 0.65
                float inputs:iridescenceShift = 0.32
                color3f inputs:iridescenceColor = (0.18, 0.88, 0.58)
                float inputs:rootOcclusion = 0.56
                float inputs:edgeHighlight = 0.28
                float inputs:ridgeStrength = 0.45
                float inputs:ringFrequency = 7.0
                float inputs:ambientFill = 0.32
                token outputs:surface
            }
        }
        def Material "ScaleIridescent" {
            token outputs:surface.connect = </World/Looks/ScaleIridescent/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdGenScaleSurface"
                color3f inputs:edgeColor = (0.72, 0.86, 0.98)
                float inputs:clearcoat = 0.78
                float inputs:iridescenceGain = 1.05
                float inputs:iridescenceShift = 0.52
                color3f inputs:iridescenceColor = (0.18, 0.86, 0.98)
                float inputs:rootOcclusion = 0.50
                float inputs:edgeHighlight = 0.32
                float inputs:ridgeStrength = 0.34
                float inputs:ringFrequency = 9.0
                float inputs:ambientFill = 0.32
                token outputs:surface
            }
        }
        def Material "ScaleGlossy" {
            token outputs:surface.connect = </World/Looks/ScaleGlossy/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdGenScaleSurface"
                color3f inputs:edgeColor = (0.94, 0.84, 0.56)
                float inputs:clearcoat = 0.82
                float inputs:iridescenceGain = 0.28
                float inputs:iridescenceShift = 0.26
                color3f inputs:iridescenceColor = (0.96, 0.74, 0.32)
                float inputs:rootOcclusion = 0.52
                float inputs:edgeHighlight = 0.22
                float inputs:ridgeStrength = 0.36
                float inputs:ringFrequency = 6.5
                float inputs:ambientFill = 0.32
                token outputs:surface
            }
        }
        def Material "ScaleArmor" {
            token outputs:surface.connect = </World/Looks/ScaleArmor/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdGenScaleSurface"
                color3f inputs:edgeColor = (0.88, 0.84, 0.78)
                float inputs:clearcoat = 0.40
                float inputs:iridescenceGain = 0.62
                float inputs:iridescenceShift = 0.40
                color3f inputs:iridescenceColor = (0.44, 0.74, 0.98)
                float inputs:rootOcclusion = 0.58
                float inputs:edgeHighlight = 0.36
                float inputs:ridgeStrength = 0.48
                float inputs:ringFrequency = 5.5
                float inputs:ambientFill = 0.34
                token outputs:surface
            }
        }
    }'''


def backdrop_box(cx=0.0, cy=-0.12, cz=0.0, sx=3.4, sy=0.03, sz=2.2):
    return f'''    def Cube "Backdrop" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        rel material:binding = </World/Looks/Plinth>
        double size = 1.0
        double3 xformOp:translate = ({cx}, {cy}, {cz})
        float3 xformOp:scale = ({sx}, {sy}, {sz})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}'''


def write_hero_types_scene():
    """Scene 1: Gallery of 4 distinct scale morphologies & shaders side-by-side."""
    patches = [
        ("PatchDragon", -0.78, 0.0, 0.0, "ProtoDragon", "ScaleDragon", "diamond",
         "(0.12, 0.48, 0.28)", "(0.04, 0.09, 0.07)", "(0.86, 0.72, 0.24)",
         4.8, 0.90, 0.22, 0.16, 0.52, 0.0, 0.0, "(1.18, 1.0, 0.92)"),
        ("PatchFish", -0.26, 0.0, 0.0, "ProtoCycloid", "ScaleIridescent", "iridescent",
         "(0.08, 0.44, 0.58)", "(0.10, 0.16, 0.42)", "(0.76, 0.46, 0.88)",
         4.2, 0.88, 0.14, 0.24, 0.95, 0.0, 0.0, "(1.00, 0.95, 1.08)"),
        ("PatchCoral", 0.26, 0.0, 0.0, "ProtoCoral", "ScaleGlossy", "banded",
         "(0.84, 0.14, 0.08)", "(0.05, 0.05, 0.06)", "(0.96, 0.82, 0.34)",
         3.6, 0.96, 0.16, 0.04, 0.20, 0.0, 0.0, "(1.12, 0.95, 0.96)"),
        ("PatchArmor", 0.78, 0.0, 0.0, "ProtoArmor", "ScaleArmor", "mottled",
         "(0.34, 0.38, 0.44)", "(0.16, 0.13, 0.11)", "(0.82, 0.64, 0.34)",
         5.0, 0.82, 0.26, 0.84, 0.42, 0.55, 0.30, "(1.10, 1.05, 1.02)"),
    ]

    meshes_str = "\n".join(
        build_curved_patch_mesh(p[0], p[1], p[2], p[3], 0.44, 0.56, 0.11, seg_u=16, seg_v=18)
        for p in patches
    )
    protos_str = "\n".join([
        build_scale_prototype_mesh("ProtoDragon", "diamond", "/World/Looks/ScaleDragon"),
        build_scale_prototype_mesh("ProtoCycloid", "cycloid", "/World/Looks/ScaleIridescent"),
        build_scale_prototype_mesh("ProtoCoral", "diamond", "/World/Looks/ScaleGlossy"),
        build_scale_prototype_mesh("ProtoArmor", "armor", "/World/Looks/ScaleArmor"),
    ])

    descs = []
    for idx, p in enumerate(patches):
        (mesh_name, _, _, _, proto_name, _, pattern, base_c, sec_c, acc_c,
         freq, contrast, rough, metal, irid, wear, chipped, aspect) = p
        seed_base = 100 + idx * 20
        descs.append(f'''        def UsdGenDescription "Scales_{idx}" {{
            rel usdGen:surface = </World/{mesh_name}>
            def Scope "Ops" {{
                def UsdGenScaleStamp "Stamp" {{
                    uniform token usdGen:stampMode = "procedural"
                    uniform token usdGen:pattern = "{pattern}"
                    color3f usdGen:baseColor = {base_c}
                    color3f usdGen:secondaryColor = {sec_c}
                    color3f usdGen:accentColor = {acc_c}
                    float usdGen:patternFrequency = {freq}
                    float usdGen:patternContrast = {contrast}
                    float usdGen:layerShading = 0.14
                    float usdGen:roughness = {rough}
                    float usdGen:roughnessJitter = 0.06
                    float usdGen:metallic = {metal}
                    float usdGen:iridescence = {irid}
                    float usdGen:hueJitter = 0.018
                    float usdGen:saturationJitter = 0.05
                    float usdGen:valueJitter = 0.06
                    int usdGen:seed = {seed_base + 6}
                }}
                def UsdGenScaleStyle "Style" {{
                    float usdGen:flare = {3.5 if idx == 3 else 1.5}
                    float usdGen:pitchJitter = {3.0 if idx == 3 else 1.2}
                    float usdGen:yawJitter = {3.5 if idx == 3 else 1.5}
                    float usdGen:rollJitter = {3.0 if idx == 3 else 1.2}
                    float usdGen:edgeWear = {wear}
                    float usdGen:chippedFraction = {chipped}
                    int usdGen:seed = {seed_base + 5}
                }}
                def UsdGenScaleLay "Lay" {{
                    float usdGen:layAngle = 7.0
                    float usdGen:surfaceOffset = 0.002
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.96
                    uniform token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:footprintLength = 0.92
                    float usdGen:footprintWidth = 0.48
                    float usdGen:layerThickness = 0.003
                    float usdGen:maxPitchLift = 18.0
                    int usdGen:iterations = 7
                    int usdGen:seed = {seed_base + 4}
                }}
                def UsdGenScaleProfile "Profile" {{
                    float usdGen:sizeScale = 1.0
                    float2[] usdGen:sizeRamp:knots = [(0, 0.88), (0.45, 1.06), (1, 0.94)]
                    vector3f usdGen:aspectRatio = {aspect}
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 1.0
                    float usdGen:pitch = 3.0
                    int usdGen:seed = {seed_base + 3}
                }}
                def UsdGenScaleGrow "Grow" {{
                    float usdGen:size = 0.072
                    float usdGen:sizeRandom = 0.08
                    float usdGen:tilt = 0.0
                    int usdGen:prototypeCount = 1
                    rel usdGen:prototypes = [</World/Prototypes/{proto_name}>]
                    int usdGen:seed = {seed_base + 2}
                }}
                def UsdGenScatter "Scatter" {{
                    uniform token usdGen:distribution = "even"
                    uniform token usdGen:countMode = "surface"
                    float usdGen:density = 1150.0
                    int usdGen:seed = {seed_base + 1}
                }}
            }}
        }}''')

    cam = camera_matrix((0.0, 1.24, 1.98), (0.0, 0.02, 0.02))
    usda = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World" {{
{studio_lights()}
{scale_materials()}
{backdrop_box(0.0, -0.10, 0.0, 3.6, 0.03, 2.2)}
{meshes_str}
    def Scope "Prototypes" {{
        token visibility = "invisible"
{protos_str}
    }}
    def Xform "Groom" {{
{chr(10).join(descs)}
    }}
    def Camera "Cam" {{
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21.375
        float2 clippingRange = (0.01, 100)
        matrix4d xformOp:transform = {cam}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
'''
    out = EXAMPLES_DIR / "scale-hero-types.usda"
    out.write_text(usda)
    print(f"Wrote {out}")


def write_laminated_comparison_scene():
    """Scene 2: Side-by-side curved domes: Left = UsdGenScaleLay vs Right = raw unlaminated."""
    left_dome = build_curved_patch_mesh("DomeLaminated", -0.44, 0.0, 0.0, 0.72, 0.78, 0.22,
                                        seg_u=20, seg_v=20, mat="/World/Looks/SkinCopper")
    right_dome = build_curved_patch_mesh("DomeUnlaminated", 0.44, 0.0, 0.0, 0.72, 0.78, 0.22,
                                         seg_u=20, seg_v=20, mat="/World/Looks/SkinCopper")
    proto = build_scale_prototype_mesh("DiamondScale", "diamond", "/World/Looks/ScaleDragon")
    cam = camera_matrix((0.0, 0.88, 1.62), (0.0, 0.02, 0.02))
    usda = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World" {{
{studio_lights()}
{scale_materials()}
{backdrop_box(0.0, -0.18, 0.0, 3.6, 0.03, 2.4)}
{left_dome}
{right_dome}
    def Scope "Prototypes" {{
        token visibility = "invisible"
{proto}
    }}
    def Xform "Groom" {{
        # Left dome: UsdGenScaleLay non-interpenetrating roof-shingle imbrication
        def UsdGenDescription "LaminatedScales" {{
            rel usdGen:surface = </World/DomeLaminated>
            def Scope "Ops" {{
                def UsdGenScaleStamp "Stamp" {{
                    uniform token usdGen:stampMode = "procedural"
                    uniform token usdGen:pattern = "diamond"
                    color3f usdGen:baseColor = (0.14, 0.50, 0.30)
                    color3f usdGen:secondaryColor = (0.04, 0.08, 0.06)
                    color3f usdGen:accentColor = (0.88, 0.72, 0.24)
                    float usdGen:patternFrequency = 4.6
                    float usdGen:patternContrast = 0.90
                    float usdGen:layerShading = 0.16
                    float usdGen:roughness = 0.22
                    float usdGen:metallic = 0.16
                    float usdGen:iridescence = 0.48
                    int usdGen:seed = 205
                }}
                def UsdGenScaleLay "Lay" {{
                    float usdGen:layAngle = 5.5
                    float usdGen:surfaceOffset = 0.003
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 1.0
                    uniform token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:footprintLength = 0.95
                    float usdGen:footprintWidth = 0.50
                    float usdGen:layerThickness = 0.003
                    float usdGen:maxPitchLift = 16.0
                    int usdGen:iterations = 8
                    int usdGen:seed = 204
                }}
                def UsdGenScaleProfile "Profile" {{
                    vector3f usdGen:aspectRatio = (1.22, 1.0, 0.96)
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.95
                    int usdGen:seed = 203
                }}
                def UsdGenScaleGrow "Grow" {{
                    float usdGen:size = 0.092
                    float usdGen:sizeRandom = 0.08
                    float usdGen:tilt = -22.0
                    int usdGen:prototypeCount = 1
                    rel usdGen:prototypes = [</World/Prototypes/DiamondScale>]
                    int usdGen:seed = 202
                }}
                def UsdGenScatter "Scatter" {{
                    uniform token usdGen:distribution = "even"
                    uniform token usdGen:countMode = "surface"
                    float usdGen:density = 1120.0
                    int usdGen:seed = 201
                }}
            }}
        }}

        # Right dome: same roots & grow without UsdGenScaleLay (tilted / intersecting skin & neighbors)
        def UsdGenDescription "UnlaminatedScales" {{
            rel usdGen:surface = </World/DomeUnlaminated>
            def Scope "Ops" {{
                def UsdGenScaleStamp "Stamp" {{
                    uniform token usdGen:stampMode = "procedural"
                    uniform token usdGen:pattern = "diamond"
                    color3f usdGen:baseColor = (0.14, 0.50, 0.30)
                    color3f usdGen:secondaryColor = (0.04, 0.08, 0.06)
                    color3f usdGen:accentColor = (0.88, 0.72, 0.24)
                    float usdGen:patternFrequency = 4.6
                    float usdGen:patternContrast = 0.90
                    float usdGen:layerShading = 0.0
                    float usdGen:roughness = 0.22
                    float usdGen:metallic = 0.16
                    float usdGen:iridescence = 0.48
                    int usdGen:seed = 205
                }}
                def UsdGenScaleJitter "Jitter" {{
                    float usdGen:rotateJitter = 52.0
                    float usdGen:sizeJitter = 0.12
                    int usdGen:seed = 204
                }}
                def UsdGenScaleProfile "Profile" {{
                    vector3f usdGen:aspectRatio = (1.22, 1.0, 0.96)
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.30
                    float usdGen:pitch = -20.0
                    int usdGen:seed = 203
                }}
                def UsdGenScaleGrow "Grow" {{
                    float usdGen:size = 0.092
                    float usdGen:sizeRandom = 0.08
                    float usdGen:tilt = -22.0
                    int usdGen:prototypeCount = 1
                    rel usdGen:prototypes = [</World/Prototypes/DiamondScale>]
                    int usdGen:seed = 202
                }}
                def UsdGenScatter "Scatter" {{
                    uniform token usdGen:distribution = "even"
                    uniform token usdGen:countMode = "surface"
                    float usdGen:density = 1120.0
                    int usdGen:seed = 201
                }}
            }}
        }}
    }}
    def Camera "Cam" {{
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21.375
        float2 clippingRange = (0.01, 100)
        matrix4d xformOp:transform = {cam}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
'''
    out = EXAMPLES_DIR / "scale-laminated-comparison.usda"
    out.write_text(usda)
    print(f"Wrote {out}")


def write_body_stamping_scene():
    """Scene 3: Whole-body 2D macro texture stamping (surfaceColorMap) + sizeMap + bySize prototypes."""
    body_mesh = build_curved_patch_mesh("DragonBack", 0.0, 0.0, 0.0, 1.18, 1.04, 0.24,
                                        seg_u=24, seg_v=22, mat="/World/Looks/Skin", bend_mode="cylinder")
    protos = "\n".join([
        build_scale_prototype_mesh("FlankCycloid", "cycloid", "/World/Looks/ScaleGlossy"),
        build_scale_prototype_mesh("MidDiamond", "diamond", "/World/Looks/ScaleGlossy"),
        build_scale_prototype_mesh("DorsalScute", "scute", "/World/Looks/ScaleGlossy"),
    ])
    cam = camera_matrix((0.46, 1.08, 1.56), (0.0, 0.02, 0.03))
    usda = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World" {{
{studio_lights()}
{scale_materials()}
{backdrop_box(0.0, -0.18, 0.0, 3.6, 0.03, 2.6)}
{body_mesh}
    def Scope "Prototypes" {{
        token visibility = "invisible"
{protos}
    }}
    def Scope "Maps" {{
        def UsdGenImageMap "BodyColorMap" {{
            asset usdGen:map:file = @./textures/koi_dragon_color_map.png@
            token usdGen:map:filter = "bilinear"
        }}
        def UsdGenImageMap "BodySizeMap" {{
            asset usdGen:map:file = @./textures/dragon_size_map.png@
            token usdGen:map:filter = "bilinear"
        }}
    }}
    def Xform "Groom" {{
        def UsdGenDescription "BodyScales" {{
            rel usdGen:surface = </World/DragonBack>
            def Scope "Ops" {{
                def UsdGenScaleStamp "Stamp" {{
                    rel usdGen:surfaceColorMap = </World/Maps/BodyColorMap>
                    uniform token usdGen:stampMode = "blend"
                    uniform token usdGen:pattern = "spotted"
                    color3f usdGen:baseColor = (0.90, 0.85, 0.78)
                    color3f usdGen:secondaryColor = (0.28, 0.16, 0.12)
                    color3f usdGen:accentColor = (0.98, 0.82, 0.36)
                    float usdGen:surfaceBlend = 0.88
                    float usdGen:patternContrast = 0.25
                    float usdGen:layerShading = 0.15
                    float usdGen:roughness = 0.18
                    float usdGen:roughnessJitter = 0.05
                    float usdGen:metallic = 0.10
                    float usdGen:iridescence = 0.32
                    float usdGen:hueJitter = 0.012
                    float usdGen:saturationJitter = 0.04
                    float usdGen:valueJitter = 0.05
                    int usdGen:seed = 305
                }}
                def UsdGenScaleLay "Lay" {{
                    float usdGen:layAngle = 7.0
                    float usdGen:surfaceOffset = 0.003
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.98
                    uniform token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:footprintLength = 0.94
                    float usdGen:footprintWidth = 0.50
                    float usdGen:layerThickness = 0.0035
                    float usdGen:maxPitchLift = 18.0
                    int usdGen:iterations = 8
                    int usdGen:seed = 304
                }}
                def UsdGenScaleProfile "Profile" {{
                    rel usdGen:sizeMap = </World/Maps/BodySizeMap>
                    float usdGen:sizeScale = 1.08
                    vector3f usdGen:aspectRatio = (1.16, 1.0, 1.02)
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.96
                    uniform token usdGen:prototypeMode = "bySize"
                    int usdGen:prototypeCount = 3
                    int usdGen:seed = 303
                }}
                def UsdGenScaleGrow "Grow" {{
                    float usdGen:size = 0.108
                    float usdGen:sizeRandom = 0.05
                    int usdGen:prototypeCount = 3
                    rel usdGen:prototypes = [
                        </World/Prototypes/FlankCycloid>,
                        </World/Prototypes/MidDiamond>,
                        </World/Prototypes/DorsalScute>,
                    ]
                    int usdGen:seed = 302
                }}
                def UsdGenScatter "Scatter" {{
                    uniform token usdGen:distribution = "even"
                    uniform token usdGen:countMode = "surface"
                    float usdGen:density = 1350.0
                    int usdGen:seed = 301
                }}
            }}
        }}
    }}
    def Camera "Cam" {{
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21.375
        float2 clippingRange = (0.01, 100)
        matrix4d xformOp:transform = {cam}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
'''
    out = EXAMPLES_DIR / "scale-body-stamping.usda"
    out.write_text(usda)
    print(f"Wrote {out}")


def write_styled_armor_scene():
    """Scene 4: Full 6-op stack with progressive flare, roll waves, battle wear, metallic/iridescent armor."""
    torso = build_curved_patch_mesh("ArmorTorso", 0.0, 0.0, 0.0, 1.08, 0.96, 0.25,
                                    seg_u=22, seg_v=20, mat="/World/Looks/Skin", bend_mode="cylinder")
    protos = "\n".join([
        build_scale_prototype_mesh("ArmorShield", "armor", "/World/Looks/ScaleArmor"),
        build_scale_prototype_mesh("ArmorDiamond", "diamond", "/World/Looks/ScaleArmor"),
        build_scale_prototype_mesh("ArmorScute", "scute", "/World/Looks/ScaleArmor"),
    ])
    cam = camera_matrix((-0.56, 0.94, 1.54), (0.0, 0.03, 0.04))
    usda = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World" {{
{studio_lights()}
{scale_materials()}
{backdrop_box(0.0, -0.18, 0.0, 3.6, 0.03, 2.6)}
{torso}
    def Scope "Prototypes" {{
        token visibility = "invisible"
{protos}
    }}
    def Xform "Groom" {{
        def UsdGenDescription "StyledArmor" {{
            rel usdGen:surface = </World/ArmorTorso>
            def Scope "Ops" {{
                def UsdGenScaleStamp "Stamp" {{
                    uniform token usdGen:stampMode = "procedural"
                    uniform token usdGen:pattern = "mottled"
                    color3f usdGen:baseColor = (0.28, 0.34, 0.42)
                    color3f usdGen:secondaryColor = (0.12, 0.10, 0.09)
                    color3f usdGen:accentColor = (0.86, 0.66, 0.28)
                    float usdGen:patternFrequency = 4.2
                    float usdGen:patternContrast = 0.85
                    float usdGen:layerShading = 0.18
                    float usdGen:roughness = 0.24
                    float usdGen:roughnessJitter = 0.09
                    float usdGen:metallic = 0.78
                    float usdGen:iridescence = 0.54
                    float usdGen:hueJitter = 0.025
                    float usdGen:saturationJitter = 0.06
                    float usdGen:valueJitter = 0.08
                    int usdGen:seed = 406
                }}
                def UsdGenScaleStyle "Style" {{
                    float usdGen:flare = 10.5
                    float2[] usdGen:flare:knots = [(0, 0.08), (0.55, 0.32), (1, 1.0)]
                    float usdGen:rollWave = 7.0
                    float usdGen:waveFrequency = 3.5
                    float usdGen:pitchJitter = 2.8
                    float usdGen:yawJitter = 3.8
                    float usdGen:rollJitter = 3.2
                    float usdGen:sizeJitter = 0.08
                    float usdGen:aspectJitter = 0.08
                    float usdGen:liftNoise = 5.0
                    float usdGen:noiseFrequency = 4.0
                    float usdGen:rowShift = 0.14
                    float usdGen:edgeWear = 0.48
                    float usdGen:chippedFraction = 0.28
                    int usdGen:seed = 405
                }}
                def UsdGenScaleLay "Lay" {{
                    float usdGen:layAngle = 7.5
                    float usdGen:surfaceOffset = 0.003
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.94
                    uniform token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:footprintLength = 0.94
                    float usdGen:footprintWidth = 0.50
                    float usdGen:layerThickness = 0.0035
                    float usdGen:maxPitchLift = 18.0
                    int usdGen:iterations = 8
                    int usdGen:seed = 404
                }}
                def UsdGenScaleProfile "Profile" {{
                    float usdGen:sizeScale = 1.06
                    float2[] usdGen:sizeRamp:knots = [(0, 0.82), (0.45, 1.08), (1, 1.18)]
                    vector3f usdGen:aspectRatio = (1.22, 1.05, 0.96)
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.95
                    float usdGen:pitch = 3.5
                    uniform token usdGen:prototypeMode = "byFlow"
                    int usdGen:prototypeCount = 3
                    int usdGen:seed = 403
                }}
                def UsdGenScaleGrow "Grow" {{
                    float usdGen:size = 0.092
                    float usdGen:sizeRandom = 0.08
                    int usdGen:prototypeCount = 3
                    rel usdGen:prototypes = [
                        </World/Prototypes/ArmorShield>,
                        </World/Prototypes/ArmorDiamond>,
                        </World/Prototypes/ArmorScute>,
                    ]
                    int usdGen:seed = 402
                }}
                def UsdGenScatter "Scatter" {{
                    uniform token usdGen:distribution = "even"
                    uniform token usdGen:countMode = "surface"
                    float usdGen:density = 960.0
                    int usdGen:seed = 401
                }}
            }}
        }}
    }}
    def Camera "Cam" {{
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21.375
        float2 clippingRange = (0.01, 100)
        matrix4d xformOp:transform = {cam}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
'''
    out = EXAMPLES_DIR / "scale-styled-armor.usda"
    out.write_text(usda)
    print(f"Wrote {out}")


def generate_operation_stack_diagram():
    """Generate a crisp architecture/operation-stack diagram PNG for usdGenScales."""
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 1860, 1140
    img = Image.new("RGB", (W, H), (16, 22, 30))
    draw = ImageDraw.Draw(img)

    def load_font(size, bold=False):
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
        for path in candidates:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
        return ImageFont.load_default()

    def wrap_text(text, font, max_w):
        words = text.split()
        lines = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if draw.textlength(cand, font=font) <= max_w:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    f_title = load_font(34, bold=True)
    f_sub = load_font(17, bold=False)
    f_sec = load_font(16, bold=True)
    f_node = load_font(20, bold=True)
    f_meta = load_font(14, bold=False)
    f_small = load_font(13, bold=False)
    f_badge = load_font(12, bold=True)

    # Header band
    draw.rectangle([0, 0, W, 102], fill=(22, 31, 42))
    draw.line([0, 102, W, 102], fill=(48, 70, 88), width=2)
    draw.text((42, 20), "usdGenScales — Procedural Scale Operation Stack", fill=(244, 232, 210), font=f_title)
    draw.text((42, 64), "Bottom-to-top USD operator stack under UsdGenDescription/Ops  •  Instanced ScaleSet channels, map inputs, and Storm shader", fill=(154, 180, 198), font=f_sub)

    stack_x = 42
    stack_w = 1040
    nodes = [
        ("UsdGenScaleStamp", "STYLER / LOOK", (56, 132, 166), (26, 48, 60),
         "Stamps 2D macro textures (surfaceColorMap in rootUV) or generates 6 procedural patterns (diamond, banded, spotted, mottled, gradient, iridescent) with layerShading and HSV jitter.",
         "Emits: instance displayColor (float3), scaleRoughness, scaleIridescence, scaleMetallic, scalePattern, scaleRootUV",
         ["usdGen:surfaceColorMap"]),
        ("UsdGenScaleStyle", "STYLER / WEAR", (168, 114, 62), (50, 38, 28),
         "Organic scale silhouette breakup: flow-modulated flare ramp, sinusoidal rollWave, coherent 2D liftNoise, 3-axis pitch/yaw/roll & aspect jitter, brick rowShift, and battle wear.",
         "Updates: orientation, scale, position  •  Emits: instance scaleWear (float)",
         []),
        ("UsdGenScaleLay", "LAMINATION / IMBRICATION", (76, 154, 112), (24, 50, 38),
         "BVH closest-point surface conforming + flow tangent alignment + iterative roof-shingle imbrication solver (upstreamOver / downstreamOver / bySize / byId) with zero surface penetrations.",
         "Emits: instance scaleLayer (int)  •  Enforces: dist >= surfaceOffset & separation >= layerThickness",
         ["usdGen:surface (Mesh)"]),
        ("UsdGenScaleProfile", "PROFILER / PROTOTYPES", (146, 98, 178), (44, 30, 56),
         "Anatomical sizing (sizeRamp:knots + sizeMap), non-uniform aspectRatio (L/T/W), flowDirection alignment, pitchRamp, and prototypeMode (keep | bySize | byFlow | map | random).",
         "Updates: scale, orientation, protoIndex  •  Emits: instance scaleFlowT (float)",
         ["usdGen:sizeMap", "usdGen:prototypeMap"]),
        ("UsdGenScaleGrow", "GENERATOR (RootSet -> ScaleSet)", (186, 134, 64), (54, 42, 26),
         "Spawns one instanced scale per scattered root with base size, sizeRandom, tilt, prototypeCount, and usdGen:prototypes target meshes (also pairs with lightweight UsdGenScaleJitter).",
         "Emits: ScaleSet (__px/py/pz, __orientation, __scale, __protoIndex, __rootUV, __rootPrim, __scaleId)",
         ["usdGen:prototypes (Mesh[])"]),
        ("UsdGenScatter", "GENERATOR (Surface -> RootSet)", (84, 116, 152), (28, 39, 52),
         "Scatters surface roots (even/Poisson, uvGrid, random, vertex, perGuide) carrying surface rest frames (rootT, rootN, rootB) and rootUV.",
         "Emits: UsdGenRootSet",
         ["usdGen:surface (Mesh)", "usdGen:densityMap"]),
    ]

    # Top output banner: Hydra Instances + Storm
    out_y = 122
    out_h = 74
    draw.rounded_rectangle([stack_x, out_y, stack_x + stack_w, out_y + out_h], radius=12, fill=(30, 56, 66), outline=(92, 184, 198), width=2)
    draw.text((stack_x + 22, out_y + 12), "Hydra Instances Publisher (usdGenImaging)  →  Storm: UsdGenScaleSurface", fill=(224, 248, 250), font=f_node)
    draw.text((stack_x + 22, out_y + 44), "Publishes HdInstancer + prototypes with instance displayColor & packed vec4 scaleSurfaceParams (rough, irid, metal, wear)", fill=(166, 212, 222), font=f_meta)

    cur_y = out_y + out_h + 26
    card_h = 124
    gap = 18

    ax = stack_x + stack_w // 2
    draw.line([ax, cur_y, ax, out_y + out_h + 2], fill=(120, 196, 210), width=3)
    draw.polygon([(ax, out_y + out_h), (ax - 8, out_y + out_h + 14), (ax + 8, out_y + out_h + 14)], fill=(120, 196, 210))

    for idx, (title, badge, accent, fill, desc, emits, rels) in enumerate(nodes):
        y0 = cur_y + idx * (card_h + gap)
        y1 = y0 + card_h
        draw.rounded_rectangle([stack_x, y0, stack_x + stack_w, y1], radius=12, fill=fill, outline=accent, width=2)
        draw.rounded_rectangle([stack_x, y0, stack_x + 10, y1], radius=4, fill=accent)
        exec_num = len(nodes) - idx
        draw.text((stack_x + 24, y0 + 10), f"{exec_num}. {title}", fill=(248, 240, 226), font=f_node)

        bw = int(draw.textlength(badge, font=f_badge)) + 24
        bx = stack_x + stack_w - bw - 16
        draw.rounded_rectangle([bx, y0 + 10, bx + bw, y0 + 32], radius=10, fill=accent)
        draw.text((bx + 12, y0 + 14), badge, fill=(14, 18, 22), font=f_badge)

        desc_lines = wrap_text(desc, f_small, stack_w - 44)
        ty = y0 + 40
        for line in desc_lines[:2]:
            draw.text((stack_x + 24, ty), line, fill=(214, 224, 232), font=f_small)
            ty += 18
        draw.text((stack_x + 24, y0 + 78), emits, fill=(154, 212, 194), font=f_small)
        if rels:
            draw.text((stack_x + 24, y0 + 99), "Inputs / Maps:  " + "   |   ".join(rels), fill=(236, 198, 134), font=f_small)

        if idx + 1 < len(nodes):
            ny0 = y1 + gap
            draw.line([ax, ny0, ax, y1 + 2], fill=(136, 164, 182), width=3)
            draw.polygon([(ax, y1), (ax - 7, y1 + 11), (ax + 7, y1 + 11)], fill=(136, 164, 182))

    # Right column: Rendered configurations
    rx = stack_x + stack_w + 32
    rw = W - rx - 42
    panel_bottom = cur_y + len(nodes) * card_h + (len(nodes) - 1) * gap
    draw.rounded_rectangle([rx, out_y, rx + rw, panel_bottom], radius=14, fill=(21, 29, 39), outline=(54, 74, 92), width=2)
    draw.text((rx + 22, out_y + 18), "Rendered usdview Configurations", fill=(244, 232, 210), font=f_node)
    draw.text((rx + 22, out_y + 46), "Execution order runs bottom → top inside Ops", fill=(146, 174, 192), font=f_meta)
    draw.line([rx + 20, out_y + 74, rx + rw - 20, out_y + 74], fill=(48, 66, 82), width=1)

    configs = [
        ("1. Scale Morphology & Shader Gallery", "examples/scales/scale-hero-types.usda", (186, 134, 64), [
            "Ops: Scatter → ScaleGrow → Profile → Lay → Style → Stamp",
            "• Keeled emerald/gold dragon diamond scales",
            "• Iridescent pearl-teal cycloid fish/boa scales",
            "• Glossy coral-snake banded scales",
            "• Battle-worn metallic beveled armor plates",
        ]),
        ("2. Laminated vs Unlaminated Domes", "examples/scales/scale-laminated-comparison.usda", (76, 154, 112), [
            "Ops: Scatter(even) → ScaleGrow → Profile → Lay → Stamp",
            "• Left dome: UsdGenScaleLay (upstreamOver, layAngle=9°,",
            "  8 passes, zero dome or neighbor interpenetrations)",
            "• Right dome: same roots without ScaleLay (raw tilt/jitter)",
            "• Clear comparison of roof-shingle imbrication vs chaos",
        ]),
        ("3. Macro Body Stamping & Scute Graduation", "examples/scales/scale-body-stamping.usda", (56, 132, 166), [
            "Ops: Scatter → Grow → Profile(sizeMap, bySize)",
            "     → Lay → Stamp(blend + surfaceColorMap)",
            "• koi_dragon_color_map.png stamps crimson saddles & ink spots",
            "• dragon_size_map.png graduates flank scales → dorsal scutes",
            "• prototypeMode=bySize switches 3 sculpted 3D meshes",
        ]),
        ("4. Full 6-Op Styled Battle Armor", "examples/scales/scale-styled-armor.usda", (168, 114, 62), [
            "Ops: Scatter → Grow → Profile(byFlow) → Lay",
            "     → Style(flare/wave/wear) → Stamp(mottled metallic)",
            "• Progressive trailing flare + rollWave + 2D liftNoise",
            "• Brick rowShift + edgeWear=0.48 + chippedFraction=0.28",
            "• Metallic Damascus steel & bronze with iridescent patina",
        ]),
    ]

    cy = out_y + 92
    for title, path, color, bullets in configs:
        ch = 186
        draw.rounded_rectangle([rx + 18, cy, rx + rw - 18, cy + ch], radius=10, fill=(28, 38, 50), outline=color, width=2)
        draw.text((rx + 32, cy + 12), title, fill=(246, 236, 218), font=f_sec)
        draw.text((rx + 32, cy + 34), path, fill=(134, 178, 198), font=f_small)
        by = cy + 58
        for line in bullets:
            draw.text((rx + 32, by), line, fill=(208, 220, 228), font=f_small)
            by += 20
        cy += ch + 18

    draw.text((rx + 22, panel_bottom - 34), "Extension: libusdGenScales.so  •  Zero edits to libs/core/usdGen", fill=(130, 162, 180), font=f_small)

    out_path = RENDERS_DIR / "operation_stack.png"
    img.save(out_path)
    print(f"Wrote {out_path}")


def capture_usdview(scene_path: Path, out_png: Path, width=1280, height=760):
    """Launch usdview (Storm HdSt) under Xvfb and dump its rendered viewport image."""
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    usd = os.environ.get("USD", str(ROOT.parent / "OpenUSD_26_08"))
    py = os.environ.get("PY", str(ROOT.parent / "usd-venv" / "bin" / "python3"))
    usdview = Path(usd) / "bin" / "usdview"
    env = os.environ.copy()
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["GALLIUM_DRIVER"] = "llvmpipe"
    env["QT_QPA_PLATFORM"] = "xcb"
    cmd = [
        "xvfb-run", "-a", "-s", f"-screen 0 {width + 320}x{height + 240}x24",
        py, str(usdview),
        "--renderer", "Storm",
        "--camera", "Cam",
        "--complexity", "veryhigh",
        "--defaultsettings",
        "--viewportSize", f"{width}x{height}",
        "--dumpFirstImage", str(out_png),
        "--quitAfterStartup",
        str(scene_path),
    ]
    print("Running usdview:", " ".join(cmd))
    subprocess.run(cmd, env=env, check=True)
    print(f"Captured usdview image: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    generate_textures()
    write_hero_types_scene()
    write_laminated_comparison_scene()
    write_body_stamping_scene()
    write_styled_armor_scene()
    generate_operation_stack_diagram()

    if args.render or not args.generate_only:
        scenes = [
            ("scale-hero-types.usda", "scale_hero_types.png"),
            ("scale-laminated-comparison.usda", "scale_laminated_comparison.png"),
            ("scale-body-stamping.usda", "scale_body_stamping.png"),
            ("scale-styled-armor.usda", "scale_styled_armor.png"),
        ]
        for usda, png in scenes:
            capture_usdview(EXAMPLES_DIR / usda, RENDERS_DIR / png)


if __name__ == "__main__":
    main()
