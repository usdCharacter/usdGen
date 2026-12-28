#!/usr/bin/env python3
"""Generate usdGen feather textures, USD example scenes, operation-stack diagram,
and usdview/Storm renders for visual verification.

Usage:
    python3 tools/render_feather_examples.py --generate-only
    python3 tools/render_feather_examples.py --render
"""

# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "examples" / "feathers"
TEXTURES_DIR = EXAMPLES_DIR / "textures"
RENDERS_DIR = ROOT / "renders" / "feathers"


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


def build_curved_patch_mesh(name, cx, cy, cz, size_x, size_z, arch_y, seg_u=16, seg_v=16, mat="/World/Looks/Skin"):
    """Build a smoothly arched wing/body surface mesh with outward +Y normals."""
    pts = []
    uvs = []
    for j in range(seg_v + 1):
        v = j / seg_v
        z = (v - 0.5) * size_z
        for i in range(seg_u + 1):
            u = i / seg_u
            x = (u - 0.5) * size_x
            # Smooth dome/wing airfoil camber in both X and Z
            nx = (u - 0.5) * 2.0
            nz = (v - 0.5) * 2.0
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
    return f'''    def Mesh "{name}" (prepend apiSchemas = ["UsdGenRestAPI", "MaterialBindingAPI"]) {{
        rel material:binding = <{mat}>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [{", ".join(str(c) for c in counts)}]
        int[] faceVertexIndices = [{", ".join(str(i) for i in indices)}]
        point3f[] points = {fmt_pts(pts)}
        point3f[] primvars:rest = {fmt_pts(pts)} (interpolation = "vertex")
        texCoord2f[] primvars:st = {fmt_uvs(uvs)} (interpolation = "vertex")
    }}'''


def generate_textures():
    """Generate crisp procedural 2D PNG textures for feather stamping and body plumage."""
    TEXTURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Kingfisher 2D Feather Texture (u in [0,1] across vane, v in [0,1] base->tip)
    w, h = 256, 512
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        v = 1.0 - y / (h - 1)  # top of image = tip (v=1)
        for x in range(w):
            u = x / (w - 1)
            du = abs(u - 0.5) * 2.0
            # Warm sunset amber lower vane -> vivid turquoise/cobalt mid-upper vane -> gold tip edge
            t_mid = max(0.0, min(1.0, (v - 0.25) / 0.38))
            t_tip = max(0.0, min(1.0, (v - 0.78) / 0.16))
            # Diagonal chevron speckles along barbs
            stripe = 0.5 + 0.5 * math.sin((v * 14.0 - du * 3.5) * math.pi)
            spot = max(0.0, math.sin(v * 26.0) * math.cos(du * 9.0))
            # Base amber-ochre
            r = 0.85 * (1.0 - t_mid) + 0.06 * t_mid
            g = 0.42 * (1.0 - t_mid) + 0.58 * t_mid
            b = 0.10 * (1.0 - t_mid) + 0.86 * t_mid
            # Turquoise bands in upper vane
            if v > 0.35:
                band = (0.5 + 0.5 * math.sin((v * 9.0 - du * 2.2) * math.pi)) ** 2
                r = r * (1.0 - 0.35 * band) + 0.02 * (0.35 * band)
                g = g * (1.0 - 0.35 * band) + 0.85 * (0.35 * band)
                b = b * (1.0 - 0.35 * band) + 0.92 * (0.35 * band)
            # Dark navy scalloped border & crisp cream-gold tip crescent
            rim = max(0.0, min(1.0, (math.hypot(du * 0.95, max(0.0, v - 0.15)) - 0.82) / 0.18))
            r = r * (1.0 - 0.75 * rim) + 0.04 * (0.75 * rim)
            g = g * (1.0 - 0.75 * rim) + 0.07 * (0.75 * rim)
            b = b * (1.0 - 0.75 * rim) + 0.18 * (0.75 * rim)
            # Bright tip flash
            r = r * (1.0 - 0.65 * t_tip) + 0.96 * (0.65 * t_tip)
            g = g * (1.0 - 0.65 * t_tip) + 0.82 * (0.65 * t_tip)
            b = b * (1.0 - 0.65 * t_tip) + 0.36 * (0.65 * t_tip)
            # Fine barb texture micro-modulation
            micro = 0.90 + 0.10 * stripe + 0.06 * spot
            px[x, y] = (
                int(max(0.0, min(1.0, r * micro)) * 255),
                int(max(0.0, min(1.0, g * micro)) * 255),
                int(max(0.0, min(1.0, b * micro)) * 255),
            )
    img.save(TEXTURES_DIR / "feather_kingfisher.png")

    # 2. Whole-Body Wing Plumage Macro Texture (rootUV: u across wing span, v leading->trailing)
    w, h = 512, 512
    wing = Image.new("RGB", (w, h))
    wpx = wing.load()
    for y in range(h):
        v = 1.0 - y / (h - 1)  # v=0 leading edge (top of flow), v=1 trailing edge
        for x in range(w):
            u = x / (w - 1)
            # Shoulder golden-chestnut coverts (v < 0.35), iridescent teal/cobalt speculum bar
            # (0.35 <= v < 0.62), dark espresso primaries with bright ivory trailing edge!
            wave_v = v + 0.06 * math.sin(u * math.pi * 2.0)
            if wave_v < 0.36:
                t = wave_v / 0.36
                r, g, b = 0.78 - 0.22 * t, 0.48 - 0.18 * t, 0.18 - 0.06 * t
            elif wave_v < 0.44:
                # Crisp ivory wing bar separator
                r, g, b = 0.92, 0.88, 0.78
            elif wave_v < 0.68:
                # Vivid kingfisher/jay teal-cobalt speculum bar
                t = (wave_v - 0.44) / 0.24
                r = 0.08 + 0.04 * math.sin(u * 12.0)
                g = 0.42 + 0.28 * (1.0 - t)
                b = 0.72 + 0.20 * t
            elif wave_v < 0.88:
                # Deep slate-chocolate flight feathers
                r, g, b = 0.14, 0.12, 0.13
            else:
                # Warm golden-ivory trailing tips
                r, g, b = 0.88, 0.76, 0.56
            wpx[x, y] = (
                int(max(0.0, min(1.0, r)) * 255),
                int(max(0.0, min(1.0, g)) * 255),
                int(max(0.0, min(1.0, b)) * 255),
            )
    wing.save(TEXTURES_DIR / "wing_plumage_map.png")

    # 3. Wing Feather Length Map (short coverts at leading edge v=0 -> long flight feathers at v=1)
    lmap = Image.new("RGB", (256, 256))
    lpx = lmap.load()
    for y in range(256):
        v = 1.0 - y / 255.0
        for x in range(256):
            u = x / 255.0
            span_taper = 0.82 + 0.18 * math.sin(u * math.pi)
            val = (0.45 + 0.55 * (v ** 0.85)) * span_taper
            iv = int(max(0.0, min(1.0, val)) * 255)
            lpx[x, y] = (iv, iv, iv)
    lmap.save(TEXTURES_DIR / "wing_length_map.png")


def studio_lights(sky_asset="../maps/StinsonBeach.hdr"):
    return f'''    def DistantLight "Key" {{
        color3f inputs:color = (1.0, 0.94, 0.86)
        float inputs:intensity = 1.25
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-38, -32, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DistantLight "Rim" {{
        color3f inputs:color = (0.76, 0.88, 1.0)
        float inputs:intensity = 0.70
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-25, 145, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DistantLight "Fill" {{
        color3f inputs:color = (0.85, 0.90, 1.0)
        float inputs:intensity = 0.45
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-55, 40, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DomeLight "Sky" {{
        asset inputs:texture:file = @{sky_asset}@
        color3f inputs:color = (0.86, 0.90, 0.98)
        float inputs:intensity = 0.35
    }}'''


def feather_materials():
    return '''    def Scope "Looks" {
        def Material "Plinth" {
            token outputs:surface.connect = </World/Looks/Plinth/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.045, 0.055, 0.068)
                float inputs:roughness = 0.88
                token outputs:surface
            }
        }
        def Material "Skin" {
            token outputs:surface.connect = </World/Looks/Skin/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.08, 0.065, 0.058)
                float inputs:roughness = 0.82
                token outputs:surface
            }
        }
        def Material "FeatherDefault" {
            token outputs:surface.connect = </World/Looks/FeatherDefault/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdGenFeatherStrands"
                float inputs:specular = 0.45
                float inputs:iridescenceGain = 0.45
                float inputs:iridescenceShift = 0.28
                color3f inputs:iridescenceColor = (0.16, 0.78, 0.65)
                float inputs:translucency = 0.32
                float inputs:diffuseWrap = 0.46
                float inputs:ambientFill = 0.30
                float inputs:selfShadow = 0.35
                token outputs:surface
            }
        }
        def Material "FeatherIridescent" {
            token outputs:surface.connect = </World/Looks/FeatherIridescent/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdGenFeatherStrands"
                float inputs:specular = 0.55
                float inputs:iridescenceGain = 0.52
                float inputs:iridescenceShift = 0.42
                color3f inputs:iridescenceColor = (0.10, 0.82, 0.68)
                float inputs:translucency = 0.32
                float inputs:diffuseWrap = 0.40
                float inputs:ambientFill = 0.26
                float inputs:selfShadow = 0.30
                token outputs:surface
            }
        }
    }'''


def write_hero_showcase_scene():
    """Scene 1: 5 distinct hero feathers showcasing rachis/barb shapes, styles,
    procedural patterns, iridescence, and 2D image texture stamping."""
    feathers = [
        ("HawkRemige", -0.44, "/World/Looks/FeatherDefault", '''
                def UsdGenFeatherStamp "stamp" {
                    int usdGen:seed = 101
                    token usdGen:stampMode = "procedural"
                    token usdGen:pattern = "barred"
                    color3f usdGen:baseColor = (0.76, 0.58, 0.36)
                    color3f usdGen:secondaryColor = (0.09, 0.06, 0.04)
                    color3f usdGen:accentColor = (0.88, 0.68, 0.42)
                    color3f usdGen:rachisColor = (0.82, 0.76, 0.62)
                    color3f usdGen:calamusColor = (0.90, 0.87, 0.78)
                    color3f usdGen:downyColor = (0.80, 0.76, 0.70)
                    float usdGen:patternFrequency = 5.5
                    float usdGen:patternContrast = 0.94
                    float usdGen:barChevron = 0.34
                    float usdGen:iridescence = 0.14
                }
                def UsdGenFeatherStyle "style" {
                    int usdGen:seed = 102
                    float usdGen:barbClump = 0.16
                    int usdGen:barbClumpSize = 4
                    float usdGen:downyFluff = 0.40
                }
                def UsdGenFeatherBarbs "barbs" {
                    int usdGen:seed = 103
                    int usdGen:barbsPerSide = 128
                    int usdGen:barbSegments = 7
                    float usdGen:calamusFraction = 0.15
                    float usdGen:downyFraction = 0.14
                    float usdGen:vaneWidth = 0.072
                    float usdGen:asymmetry = -0.34
                    float2[] usdGen:vaneProfile:knots = [(0, 0), (0.10, 0.50), (0.32, 0.94), (0.78, 0.98), (0.94, 0.56), (1, 0.05)]
                    float usdGen:barbAngle = 32
                    float2[] usdGen:barbAngle:knots = [(0, 1.25), (0.55, 1.0), (0.86, 0.58), (1, 0.18)]
                    float usdGen:barbCurve = 0.28
                    float usdGen:barbCupping = 0.06
                    float usdGen:barbWidth = 0.0029
                    float usdGen:barbTipTaper = 0.45
                    int usdGen:splitCount = 3
                    float usdGen:splitWidth = 0.022
                    float usdGen:splitDepth = 0.55
                }
                def UsdGenFeatherRachis "rachis" {
                    int usdGen:seed = 104
                    int usdGen:segments = 16
                    float usdGen:length = 0.45
                    float2 usdGen:lengthRandom = (1, 1)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, -1)
                    float usdGen:lift = 82
                    float usdGen:arch = 12
                    float usdGen:tipCurve = 14
                    float usdGen:rootWidth = 0.0070
                    float usdGen:tipWidth = 0.0010
                }'''),
        ("PeacockOcellus", -0.22, "/World/Looks/FeatherIridescent", '''
                def UsdGenFeatherStamp "stamp" {
                    int usdGen:seed = 201
                    token usdGen:stampMode = "procedural"
                    token usdGen:pattern = "ocellated"
                    color3f usdGen:baseColor = (0.04, 0.32, 0.18)
                    color3f usdGen:secondaryColor = (0.03, 0.04, 0.24)
                    color3f usdGen:accentColor = (0.04, 0.74, 0.68)
                    color3f usdGen:rachisColor = (0.36, 0.44, 0.22)
                    color3f usdGen:calamusColor = (0.72, 0.68, 0.56)
                    color3f usdGen:downyColor = (0.22, 0.36, 0.22)
                    float usdGen:patternContrast = 1.0
                    float usdGen:eyeCenterV = 0.68
                    float usdGen:eyeRadius = 0.28
                    float usdGen:iridescence = 0.88
                }
                def UsdGenFeatherStyle "style" {
                    int usdGen:seed = 202
                    float usdGen:barbClump = 0.12
                    int usdGen:barbClumpSize = 3
                    float usdGen:downyFluff = 0.45
                }
                def UsdGenFeatherBarbs "barbs" {
                    int usdGen:seed = 203
                    int usdGen:barbsPerSide = 132
                    int usdGen:barbSegments = 7
                    float usdGen:calamusFraction = 0.16
                    float usdGen:downyFraction = 0.20
                    float usdGen:vaneWidth = 0.092
                    float usdGen:asymmetry = 0.0
                    float2[] usdGen:vaneProfile:knots = [(0, 0), (0.18, 0.38), (0.45, 0.68), (0.70, 1.0), (0.88, 0.62), (0.96, 0.22), (1, 0.02)]
                    float usdGen:barbAngle = 36
                    float2[] usdGen:barbAngle:knots = [(0, 1.2), (0.60, 1.0), (0.88, 0.55), (1, 0.18)]
                    float usdGen:barbCurve = 0.24
                    float usdGen:barbCupping = 0.05
                    float usdGen:barbWidth = 0.0029
                    float usdGen:barbTipTaper = 0.50
                    int usdGen:splitCount = 1
                    float usdGen:splitWidth = 0.018
                    float usdGen:splitDepth = 0.28
                }
                def UsdGenFeatherRachis "rachis" {
                    int usdGen:seed = 204
                    int usdGen:segments = 16
                    float usdGen:length = 0.45
                    float2 usdGen:lengthRandom = (1, 1)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, -1)
                    float usdGen:lift = 84
                    float usdGen:arch = 10
                    float usdGen:rootWidth = 0.0058
                    float usdGen:tipWidth = 0.0009
                }'''),
        ("JayScalloped", 0.00, "/World/Looks/FeatherDefault", '''
                def UsdGenFeatherStamp "stamp" {
                    int usdGen:seed = 301
                    token usdGen:stampMode = "procedural"
                    token usdGen:pattern = "scalloped"
                    color3f usdGen:baseColor = (0.14, 0.46, 0.88)
                    color3f usdGen:secondaryColor = (0.04, 0.06, 0.14)
                    color3f usdGen:accentColor = (0.94, 0.95, 0.98)
                    color3f usdGen:rachisColor = (0.16, 0.20, 0.28)
                    color3f usdGen:calamusColor = (0.80, 0.80, 0.84)
                    color3f usdGen:downyColor = (0.44, 0.52, 0.64)
                    float usdGen:patternContrast = 0.96
                    float usdGen:iridescence = 0.48
                }
                def UsdGenFeatherStyle "style" {
                    int usdGen:seed = 302
                    float usdGen:barbClump = 0.22
                    int usdGen:barbClumpSize = 4
                    float usdGen:cupping = 0.10
                    float usdGen:downyFluff = 0.50
                }
                def UsdGenFeatherBarbs "barbs" {
                    int usdGen:seed = 303
                    int usdGen:barbsPerSide = 124
                    int usdGen:barbSegments = 7
                    float usdGen:calamusFraction = 0.14
                    float usdGen:downyFraction = 0.20
                    float usdGen:vaneWidth = 0.082
                    float usdGen:asymmetry = 0.0
                    float2[] usdGen:vaneProfile:knots = [(0, 0), (0.15, 0.64), (0.45, 0.98), (0.78, 0.94), (0.94, 0.60), (1, 0.08)]
                    float usdGen:barbAngle = 38
                    float2[] usdGen:barbAngle:knots = [(0, 1.2), (0.60, 1.0), (0.88, 0.55), (1, 0.18)]
                    float usdGen:barbCurve = 0.20
                    float usdGen:barbCupping = 0.09
                    float usdGen:barbWidth = 0.0030
                    float usdGen:barbTipTaper = 0.45
                    int usdGen:splitCount = 2
                    float usdGen:splitWidth = 0.022
                    float usdGen:splitDepth = 0.38
                }
                def UsdGenFeatherRachis "rachis" {
                    int usdGen:seed = 304
                    int usdGen:segments = 14
                    float usdGen:length = 0.42
                    float2 usdGen:lengthRandom = (1, 1)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, -1)
                    float usdGen:lift = 82
                    float usdGen:arch = 14
                    float usdGen:rootWidth = 0.0060
                    float usdGen:tipWidth = 0.0009
                }'''),
        ("KingfisherImageStamped", 0.22, "/World/Looks/FeatherIridescent", '''
                def UsdGenFeatherStamp "stamp" {
                    int usdGen:seed = 401
                    token usdGen:stampMode = "imageMap"
                    rel usdGen:colorMap = </World/Maps/KingfisherTex>
                    color3f usdGen:rachisColor = (0.78, 0.68, 0.48)
                    color3f usdGen:calamusColor = (0.88, 0.84, 0.74)
                    color3f usdGen:downyColor = (0.82, 0.50, 0.22)
                    float usdGen:iridescence = 0.55
                    float usdGen:hueJitter = 0
                    float usdGen:saturationJitter = 0
                    float usdGen:valueJitter = 0
                }
                def UsdGenFeatherStyle "style" {
                    int usdGen:seed = 402
                    float usdGen:barbClump = 0.14
                    int usdGen:barbClumpSize = 4
                    float usdGen:downyFluff = 0.35
                }
                def UsdGenFeatherBarbs "barbs" {
                    int usdGen:seed = 403
                    int usdGen:barbsPerSide = 132
                    int usdGen:barbSegments = 7
                    float usdGen:calamusFraction = 0.14
                    float usdGen:downyFraction = 0.15
                    float usdGen:vaneWidth = 0.080
                    float usdGen:asymmetry = 0.10
                    float2[] usdGen:vaneProfile:knots = [(0, 0), (0.14, 0.58), (0.42, 0.96), (0.76, 1.0), (0.93, 0.65), (1, 0.06)]
                    float usdGen:barbAngle = 34
                    float2[] usdGen:barbAngle:knots = [(0, 1.2), (0.60, 1.0), (0.88, 0.55), (1, 0.18)]
                    float usdGen:barbCurve = 0.22
                    float usdGen:barbCupping = 0.07
                    float usdGen:barbWidth = 0.0029
                    float usdGen:barbTipTaper = 0.45
                    int usdGen:splitCount = 2
                    float usdGen:splitWidth = 0.020
                    float usdGen:splitDepth = 0.32
                }
                def UsdGenFeatherRachis "rachis" {
                    int usdGen:seed = 404
                    int usdGen:segments = 16
                    float usdGen:length = 0.44
                    float2 usdGen:lengthRandom = (1, 1)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, -1)
                    float usdGen:lift = 83
                    float usdGen:arch = 11
                    float usdGen:tipCurve = -8
                    float usdGen:rootWidth = 0.0062
                    float usdGen:tipWidth = 0.0009
                }'''),
        ("OwlRuffledMottled", 0.44, "/World/Looks/FeatherDefault", '''
                def UsdGenFeatherStamp "stamp" {
                    int usdGen:seed = 501
                    token usdGen:stampMode = "procedural"
                    token usdGen:pattern = "mottled"
                    color3f usdGen:baseColor = (0.68, 0.48, 0.30)
                    color3f usdGen:secondaryColor = (0.13, 0.08, 0.05)
                    color3f usdGen:accentColor = (0.90, 0.80, 0.64)
                    color3f usdGen:rachisColor = (0.62, 0.52, 0.40)
                    color3f usdGen:calamusColor = (0.84, 0.80, 0.72)
                    color3f usdGen:downyColor = (0.76, 0.70, 0.62)
                    float usdGen:patternFrequency = 5.0
                    float usdGen:patternContrast = 0.94
                    float usdGen:iridescence = 0.08
                }
                def UsdGenFeatherStyle "style" {
                    int usdGen:seed = 502
                    float usdGen:barbClump = 0.52
                    int usdGen:barbClumpSize = 5
                    float usdGen:ruffle = 0.38
                    float usdGen:fray = 0.55
                    float usdGen:downyFluff = 0.80
                    float usdGen:twist = 14
                }
                def UsdGenFeatherBarbs "barbs" {
                    int usdGen:seed = 503
                    int usdGen:barbsPerSide = 124
                    int usdGen:barbSegments = 7
                    float usdGen:calamusFraction = 0.14
                    float usdGen:downyFraction = 0.26
                    float usdGen:vaneWidth = 0.078
                    float usdGen:asymmetry = 0.15
                    float2[] usdGen:vaneProfile:knots = [(0, 0), (0.15, 0.68), (0.45, 0.98), (0.78, 0.92), (0.94, 0.58), (1, 0.06)]
                    float usdGen:barbAngle = 36
                    float2[] usdGen:barbAngle:knots = [(0, 1.2), (0.60, 1.0), (0.88, 0.55), (1, 0.18)]
                    float usdGen:barbCurve = 0.20
                    float usdGen:barbCupping = 0.08
                    float usdGen:barbWidth = 0.0029
                    float usdGen:barbTipTaper = 0.40
                    int usdGen:splitCount = 5
                    float usdGen:splitWidth = 0.028
                    float usdGen:splitDepth = 0.70
                    float usdGen:downyCurl = 0.55
                }
                def UsdGenFeatherRachis "rachis" {
                    int usdGen:seed = 504
                    int usdGen:segments = 16
                    float usdGen:length = 0.44
                    float2 usdGen:lengthRandom = (1, 1)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, -1)
                    float usdGen:lift = 81
                    float usdGen:arch = 16
                    float usdGen:rootWidth = 0.0064
                    float usdGen:tipWidth = 0.0010
                }'''),
    ]

    meshes = []
    descs = []
    for name, cx, mat, ops in feathers:
        hw = 0.015
        meshes.append(f'''    def Mesh "Base_{name}" (prepend apiSchemas = ["UsdGenRestAPI", "MaterialBindingAPI"]) {{
        rel material:binding = </World/Looks/Plinth>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 3, 2, 1]
        point3f[] points = [({cx - hw:.4f}, 0, {-hw:.4f}), ({cx + hw:.4f}, 0, {-hw:.4f}), ({cx + hw:.4f}, 0, {hw:.4f}), ({cx - hw:.4f}, 0, {hw:.4f})]
        point3f[] primvars:rest = [({cx - hw:.4f}, 0, {-hw:.4f}), ({cx + hw:.4f}, 0, {-hw:.4f}), ({cx + hw:.4f}, 0, {hw:.4f}), ({cx - hw:.4f}, 0, {hw:.4f})] (interpolation = "vertex")
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "vertex")
    }}''')
        descs.append(f'''        def UsdGenDescription "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            rel material:binding = <{mat}>
            rel usdGen:surface = </World/Base_{name}>
            token usdGen:curve:basis = "bspline"
            float usdGen:width:default = 0.0028
            def Scope "Ops" {{{ops}
                def UsdGenScatter "scatter" {{
                    int usdGen:seed = 1
                    float usdGen:density = 1111.2
                    token usdGen:distribution = "uvGrid"
                    token usdGen:countMode = "surface"
                }}
            }}
        }}''')

    content = f'''#usda 1.0
# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
    doc = "usdGenFeathers hero feather gallery: barred hawk remige, peacock ocellated plume, scalloped blue jay covert, 2D image-stamped kingfisher feather, and ruffled mottled owl feather."
)
def Xform "World" {{
    def Camera "Cam" {{
        matrix4d xformOp:transform = {camera_matrix((0.0, 0.24, 1.46), (0.0, 0.22, -0.02))}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        float2 clippingRange = (0.01, 50)
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21
    }}
{studio_lights()}
{feather_materials()}
    def Scope "Maps" {{
        def UsdGenImageMap "KingfisherTex" {{
            asset usdGen:map:file = @./textures/feather_kingfisher.png@
            token usdGen:map:filter = "bilinear"
        }}
    }}
    def Mesh "Plinth" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        rel material:binding = </World/Looks/Plinth>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4, 4]
        int[] faceVertexIndices = [0, 3, 2, 1, 0, 1, 5, 4]
        point3f[] points = [(-1.8, -0.002, -0.42), (1.8, -0.002, -0.42), (1.8, -0.002, 0.8), (-1.8, -0.002, 0.8), (-1.8, 1.4, -0.42), (1.8, 1.4, -0.42)]
    }}
{chr(10).join(meshes)}
    def Xform "Groom" {{
{chr(10).join(descs)}
    }}
}}
'''
    (EXAMPLES_DIR / "feather-hero-showcase.usda").write_text(content, encoding="utf-8")


def write_laminated_comparison_scene():
    """Scene 2: Side-by-side comparison on two curved wing domes:
    Left = laminated & imbricated with UsdGenFeatherLay (zero interpenetrations);
    Right = unlaminated raw lofted feathers."""
    dome_left = build_curved_patch_mesh("DomeLaminated", -0.34, 0.0, 0.0, 0.52, 0.56, 0.14)
    dome_right = build_curved_patch_mesh("DomeUnlaminated", 0.34, 0.0, 0.0, 0.52, 0.56, 0.14)
    content = f'''#usda 1.0
# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
    doc = "usdGenFeathers lamination comparison: left curved dome uses UsdGenFeatherLay for non-interpenetrating imbricated shingling; right dome shows unlaminated feathers."
)
def Xform "World" {{
    def Camera "Cam" {{
        matrix4d xformOp:transform = {camera_matrix((0.0, 0.88, 1.48), (0.0, -0.02, 0.04))}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        float2 clippingRange = (0.01, 50)
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21
    }}
{studio_lights()}
{feather_materials()}
    def Mesh "Floor" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        rel material:binding = </World/Looks/Plinth>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 3, 2, 1]
        point3f[] points = [(-2.5, -0.18, -2.5), (2.5, -0.18, -2.5), (2.5, -0.18, 2.5), (-2.5, -0.18, 2.5)]
    }}
{dome_left}
{dome_right}
    def Xform "Groom" {{
        def UsdGenDescription "LaminatedPlumage" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            rel material:binding = </World/Looks/FeatherDefault>
            rel usdGen:surface = </World/DomeLaminated>
            token usdGen:curve:basis = "bspline"
            float usdGen:width:default = 0.0024
            def Scope "Ops" {{
                def UsdGenFeatherStamp "stamp" {{
                    int usdGen:seed = 17
                    token usdGen:stampMode = "procedural"
                    token usdGen:pattern = "scalloped"
                    color3f usdGen:baseColor = (0.68, 0.44, 0.22)
                    color3f usdGen:secondaryColor = (0.12, 0.08, 0.05)
                    color3f usdGen:accentColor = (0.90, 0.78, 0.56)
                    color3f usdGen:rachisColor = (0.76, 0.66, 0.48)
                    color3f usdGen:calamusColor = (0.84, 0.78, 0.68)
                    color3f usdGen:downyColor = (0.58, 0.48, 0.36)
                    float usdGen:patternContrast = 0.92
                    float usdGen:iridescence = 0.22
                    float usdGen:hueJitter = 0.025
                    float usdGen:valueJitter = 0.08
                }}
                def UsdGenFeatherLay "lay" {{
                    int usdGen:seed = 15
                    float usdGen:layAngle = 7.0
                    float usdGen:surfaceOffset = 0.0035
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.92
                    token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:layerThickness = 0.0045
                    int usdGen:iterations = 6
                    bool usdGen:preserveLength = true
                }}
                def UsdGenFeatherBarbs "barbs" {{
                    int usdGen:seed = 13
                    int usdGen:barbsPerSide = 48
                    int usdGen:barbSegments = 5
                    float usdGen:calamusFraction = 0.12
                    float usdGen:downyFraction = 0.12
                    float usdGen:vaneWidth = 0.046
                    float usdGen:barbAngle = 32
                    float usdGen:barbCurve = 0.22
                    float usdGen:barbCupping = 0.07
                    float usdGen:barbWidth = 0.0026
                    int usdGen:splitCount = 1
                }}
                def UsdGenFeatherRachis "rachis" {{
                    int usdGen:seed = 11
                    int usdGen:segments = 10
                    float usdGen:length = 0.165
                    float2 usdGen:lengthRandom = (0.92, 1.08)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, 1)
                    float usdGen:lift = 16
                    float usdGen:arch = 52
                    float usdGen:azimuthRandom = 12
                    float usdGen:pitchRandom = 10
                    float usdGen:rootWidth = 0.0042
                    float usdGen:tipWidth = 0.0008
                }}
                def UsdGenScatter "scatter" {{
                    int usdGen:seed = 9
                    float usdGen:density = 300
                    token usdGen:distribution = "even"
                    token usdGen:countMode = "surface"
                }}
            }}
        }}
        def UsdGenDescription "UnlaminatedPlumage" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            rel material:binding = </World/Looks/FeatherDefault>
            rel usdGen:surface = </World/DomeUnlaminated>
            token usdGen:curve:basis = "bspline"
            float usdGen:width:default = 0.0024
            def Scope "Ops" {{
                def UsdGenFeatherStamp "stamp" {{
                    int usdGen:seed = 17
                    token usdGen:stampMode = "procedural"
                    token usdGen:pattern = "scalloped"
                    color3f usdGen:baseColor = (0.68, 0.44, 0.22)
                    color3f usdGen:secondaryColor = (0.12, 0.08, 0.05)
                    color3f usdGen:accentColor = (0.90, 0.78, 0.56)
                    color3f usdGen:rachisColor = (0.76, 0.66, 0.48)
                    color3f usdGen:calamusColor = (0.84, 0.78, 0.68)
                    color3f usdGen:downyColor = (0.58, 0.48, 0.36)
                    float usdGen:patternContrast = 0.92
                    float usdGen:iridescence = 0.22
                    float usdGen:hueJitter = 0.025
                    float usdGen:valueJitter = 0.08
                }}
                def UsdGenFeatherBarbs "barbs" {{
                    int usdGen:seed = 13
                    int usdGen:barbsPerSide = 48
                    int usdGen:barbSegments = 5
                    float usdGen:calamusFraction = 0.12
                    float usdGen:downyFraction = 0.12
                    float usdGen:vaneWidth = 0.046
                    float usdGen:barbAngle = 32
                    float usdGen:barbCurve = 0.22
                    float usdGen:barbCupping = 0.07
                    float usdGen:barbWidth = 0.0026
                    int usdGen:splitCount = 1
                }}
                def UsdGenFeatherRachis "rachis" {{
                    int usdGen:seed = 11
                    int usdGen:segments = 10
                    float usdGen:length = 0.165
                    float2 usdGen:lengthRandom = (0.92, 1.08)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, 1)
                    float usdGen:lift = 16
                    float usdGen:arch = 52
                    float usdGen:azimuthRandom = 12
                    float usdGen:pitchRandom = 10
                    float usdGen:rootWidth = 0.0042
                    float usdGen:tipWidth = 0.0008
                }}
                def UsdGenScatter "scatter" {{
                    int usdGen:seed = 9
                    float usdGen:density = 300
                    token usdGen:distribution = "even"
                    token usdGen:countMode = "surface"
                }}
            }}
        }}
    }}
}}
'''
    (EXAMPLES_DIR / "feather-laminated-surface.usda").write_text(content, encoding="utf-8")


def write_body_stamping_scene():
    """Scene 3: Whole-body macro plumage texture stamping + lengthMap graduation + lamination."""
    wing_mesh = build_curved_patch_mesh("WingSurface", 0.0, 0.0, 0.0, 0.82, 0.62, 0.14, seg_u=20, seg_v=16)
    content = f'''#usda 1.0
# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
    doc = "usdGenFeathers whole-body macro plumage stamping: blends wing_plumage_map.png in rootUV with per-feather scalloped micro-patterns, lengthMap covert-to-remige graduation, and non-interpenetrating lamination."
)
def Xform "World" {{
    def Camera "Cam" {{
        matrix4d xformOp:transform = {camera_matrix((0.38, 0.90, 1.24), (0.02, -0.02, 0.08))}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        float2 clippingRange = (0.01, 50)
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21
    }}
{studio_lights()}
{feather_materials()}
    def Scope "Maps" {{
        def UsdGenImageMap "WingColorMap" {{
            asset usdGen:map:file = @./textures/wing_plumage_map.png@
            token usdGen:map:filter = "bilinear"
        }}
        def UsdGenImageMap "WingLengthMap" {{
            asset usdGen:map:file = @./textures/wing_length_map.png@
            token usdGen:map:filter = "bilinear"
        }}
    }}
    def Mesh "Floor" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        rel material:binding = </World/Looks/Plinth>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 3, 2, 1]
        point3f[] points = [(-2.5, -0.18, -2.5), (2.5, -0.18, -2.5), (2.5, -0.18, 2.5), (-2.5, -0.18, 2.5)]
    }}
{wing_mesh}
    def Xform "Groom" {{
        def UsdGenDescription "WingPlumage" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            rel material:binding = </World/Looks/FeatherIridescent>
            rel usdGen:surface = </World/WingSurface>
            token usdGen:curve:basis = "bspline"
            float usdGen:width:default = 0.0024
            def Scope "Ops" {{
                def UsdGenFeatherStamp "stamp" {{
                    int usdGen:seed = 31
                    token usdGen:stampMode = "blend"
                    token usdGen:pattern = "scalloped"
                    rel usdGen:surfaceColorMap = </World/Maps/WingColorMap>
                    color3f usdGen:baseColor = (0.84, 0.82, 0.78)
                    color3f usdGen:secondaryColor = (0.36, 0.34, 0.34)
                    color3f usdGen:accentColor = (0.98, 0.96, 0.92)
                    color3f usdGen:rachisColor = (0.55, 0.50, 0.44)
                    color3f usdGen:calamusColor = (0.76, 0.72, 0.65)
                    color3f usdGen:downyColor = (0.58, 0.54, 0.50)
                    float usdGen:patternContrast = 0.58
                    float usdGen:surfaceBlend = 0.94
                    float usdGen:iridescence = 0.45
                    float usdGen:hueJitter = 0.015
                    float usdGen:valueJitter = 0.05
                }}
                def UsdGenFeatherLay "lay" {{
                    int usdGen:seed = 29
                    float usdGen:layAngle = 7.5
                    float usdGen:surfaceOffset = 0.0035
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0.10, 0, 1)
                    float usdGen:alignToFlow = 0.96
                    token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:layerThickness = 0.0042
                    int usdGen:iterations = 6
                    bool usdGen:preserveLength = true
                }}
                def UsdGenFeatherBarbs "barbs" {{
                    int usdGen:seed = 27
                    int usdGen:barbsPerSide = 52
                    int usdGen:barbSegments = 5
                    float usdGen:calamusFraction = 0.12
                    float usdGen:downyFraction = 0.10
                    float usdGen:vaneWidth = 0.048
                    float usdGen:asymmetry = -0.16
                    float usdGen:barbAngle = 32
                    float usdGen:barbCurve = 0.24
                    float usdGen:barbCupping = 0.07
                    float usdGen:barbWidth = 0.0027
                    int usdGen:splitCount = 1
                }}
                def UsdGenFeatherRachis "rachis" {{
                    int usdGen:seed = 25
                    int usdGen:segments = 10
                    float usdGen:length = 0.21
                    float2 usdGen:lengthRandom = (0.94, 1.06)
                    rel usdGen:lengthMap = </World/Maps/WingLengthMap>
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0.10, 0, 1)
                    float usdGen:lift = 14
                    float usdGen:arch = 16
                    float usdGen:rootWidth = 0.0044
                    float usdGen:tipWidth = 0.0008
                }}
                def UsdGenScatter "scatter" {{
                    int usdGen:seed = 23
                    float usdGen:density = 280
                    token usdGen:distribution = "even"
                    token usdGen:countMode = "surface"
                }}
            }}
        }}
    }}
}}
'''
    (EXAMPLES_DIR / "feather-body-stamping.usda").write_text(content, encoding="utf-8")


def write_styled_plumage_scene():
    """Scene 4: Dense organic ruffled & styled barred plumage with barb clumping,
    fraying, downy fluff, and per-feather rigid jitter on a curved mantle."""
    mantle = build_curved_patch_mesh("MantleSurface", 0.0, 0.0, 0.0, 0.68, 0.64, 0.16, seg_u=18, seg_v=18)
    content = f'''#usda 1.0
# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
    doc = "usdGenFeathers dense styled plumage: scattered barred feathers laminated over a curved mantle and styled with UsdGenFeatherStyle (barb clumping, ruffle, fray, downy fluff, per-feather orientation jitter)."
)
def Xform "World" {{
    def Camera "Cam" {{
        matrix4d xformOp:transform = {camera_matrix((-0.38, 0.80, 1.18), (0.0, -0.01, 0.06))}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        float2 clippingRange = (0.01, 50)
        float focalLength = 42
        float horizontalAperture = 36
        float verticalAperture = 21
    }}
{studio_lights()}
{feather_materials()}
    def Mesh "Floor" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        rel material:binding = </World/Looks/Plinth>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 3, 2, 1]
        point3f[] points = [(-2.5, -0.18, -2.5), (2.5, -0.18, -2.5), (2.5, -0.18, 2.5), (-2.5, -0.18, 2.5)]
    }}
{mantle}
    def Xform "Groom" {{
        def UsdGenDescription "StyledPlumage" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            rel material:binding = </World/Looks/FeatherDefault>
            rel usdGen:surface = </World/MantleSurface>
            token usdGen:curve:basis = "bspline"
            float usdGen:width:default = 0.0024
            def Scope "Ops" {{
                def UsdGenFeatherStamp "stamp" {{
                    int usdGen:seed = 61
                    token usdGen:stampMode = "procedural"
                    token usdGen:pattern = "barred"
                    color3f usdGen:baseColor = (0.76, 0.56, 0.34)
                    color3f usdGen:secondaryColor = (0.11, 0.08, 0.06)
                    color3f usdGen:accentColor = (0.88, 0.68, 0.38)
                    color3f usdGen:rachisColor = (0.72, 0.62, 0.46)
                    color3f usdGen:calamusColor = (0.82, 0.76, 0.66)
                    color3f usdGen:downyColor = (0.70, 0.64, 0.56)
                    float usdGen:patternFrequency = 4.5
                    float usdGen:patternContrast = 0.90
                    float usdGen:barChevron = 0.35
                    float usdGen:iridescence = 0.18
                    float usdGen:hueJitter = 0.025
                    float usdGen:saturationJitter = 0.06
                    float usdGen:valueJitter = 0.10
                }}
                def UsdGenFeatherStyle "style" {{
                    int usdGen:seed = 59
                    float usdGen:barbClump = 0.42
                    int usdGen:barbClumpSize = 4
                    float usdGen:ruffle = 0.24
                    float usdGen:fray = 0.30
                    float usdGen:downyFluff = 0.60
                    float usdGen:arch = 6.0
                    float usdGen:pitchJitter = 3.0
                    float usdGen:yawJitter = 5.5
                    float usdGen:rollJitter = 4.5
                    float usdGen:scaleJitter = 0.12
                }}
                def UsdGenFeatherLay "lay" {{
                    int usdGen:seed = 57
                    float usdGen:layAngle = 8.5
                    float usdGen:surfaceOffset = 0.0035
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, 0, 1)
                    float usdGen:alignToFlow = 0.88
                    token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:layerThickness = 0.0045
                    int usdGen:iterations = 6
                    bool usdGen:preserveLength = true
                }}
                def UsdGenFeatherBarbs "barbs" {{
                    int usdGen:seed = 55
                    int usdGen:barbsPerSide = 50
                    int usdGen:barbSegments = 5
                    token usdGen:barbDistribution = "scattered"
                    float usdGen:calamusFraction = 0.12
                    float usdGen:downyFraction = 0.16
                    float usdGen:vaneWidth = 0.048
                    float usdGen:barbAngle = 34
                    float usdGen:barbCurve = 0.22
                    float usdGen:barbCupping = 0.08
                    float usdGen:barbWidth = 0.0026
                    int usdGen:splitCount = 3
                    float usdGen:splitWidth = 0.025
                    float usdGen:splitDepth = 0.52
                }}
                def UsdGenFeatherRachis "rachis" {{
                    int usdGen:seed = 53
                    int usdGen:segments = 10
                    float usdGen:length = 0.18
                    float2 usdGen:lengthRandom = (0.88, 1.12)
                    token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, 0, 1)
                    float usdGen:lift = 16
                    float usdGen:arch = 20
                    float usdGen:azimuthRandom = 8
                    float usdGen:rootWidth = 0.0044
                    float usdGen:tipWidth = 0.0008
                }}
                def UsdGenScatter "scatter" {{
                    int usdGen:seed = 51
                    float usdGen:density = 270
                    token usdGen:distribution = "even"
                    token usdGen:countMode = "surface"
                }}
            }}
        }}
    }}
}}
'''
    (EXAMPLES_DIR / "feather-styled-plumage.usda").write_text(content, encoding="utf-8")


def generate_operation_stack_diagram():
    """Render a crisp, high-resolution PNG diagram of the usdGenFeathers operation stack."""
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 1800, 1100
    img = Image.new("RGB", (W, H), (16, 22, 29))
    draw = ImageDraw.Draw(img)

    def load_font(size, bold=False):
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
        for p in candidates:
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
        return ImageFont.load_default()

    def wrap_text(text, font, max_w):
        words = text.split(" ")
        lines, cur = [], ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if draw.textlength(cand, font=font) <= max_w or not cur:
                cur = cand
            else:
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
    draw.text((42, 20), "usdGenFeathers — Procedural Feather Operation Stack", fill=(244, 232, 210), font=f_title)
    draw.text((42, 64), "Bottom-to-top USD operator stack under UsdGenDescription/Ops  •  Data types, map inputs, emitted primvars, and Storm shader", fill=(154, 180, 198), font=f_sub)

    # Left column: USD Ops stack
    stack_x = 42
    stack_w = 1040
    nodes = [
        ("UsdGenFeatherStamp", "STYLER / LOOK", (56, 132, 166), (26, 48, 60),
         "Stamps 2D textures (featherUV colorMap, rootUV surfaceColorMap) or generates 6 procedural feather patterns (barred, ocellated, scalloped, mottled, striped, gradient) with per-feather HSV jitter.",
         "Emits: vertex displayColor (float3), featherIridescence (float), featherRoughness (float)",
         ["usdGen:colorMap", "usdGen:surfaceColorMap"]),
        ("UsdGenFeatherStyle", "STYLER", (168, 114, 62), (50, 38, 28),
         "Feather-aware shaping keyed by featherId & featherPart: barb clumping/ribbons, ruffle, fray, downy fluff, along-rachis arch/twist/cupping, and rigid pitch/yaw/roll/scale jitter.",
         "Updates: points (CurveSet) coherently per feather unit (barbs stay attached to rachis)",
         []),
        ("UsdGenFeatherLay", "LAMINATION / IMBRICATION", (76, 154, 112), (24, 50, 38),
         "Surface-conforming lay-down via BVH closest-point + directional shingle ordering (upstreamOver) + iterative feather-to-feather & surface non-interpenetration solver.",
         "Emits: uniform featherLayer (int)  •  Enforces: dist >= surfaceOffset & clearance >= layerThickness",
         ["usdGen:surface (Mesh)"]),
        ("UsdGenFeatherBarbs", "GENERATOR (CurveSet -> CurveSet)", (146, 98, 178), (44, 30, 56),
         "Generates/scatters left, right & downy barbs along Bishop frames on each rachis: vaneProfile/barbAngle ramps, asymmetry, calamus/downy zones, cupping, splits/notches.",
         "Emits: featherId, featherPart (0..3), featherRachisT, featherSide, vertex featherUV (float2)",
         []),
        ("UsdGenFeatherRachis", "GENERATOR (RootSet -> CurveSet)", (186, 134, 64), (54, 42, 26),
         "Grows central shafts (rachii) from scattered roots with lift, azimuth, arch:knots, tipCurve, twist, calamus-to-tip width:knots taper, and lengthMap modulation.",
         "Emits: CurveSet rachis shafts + featherId, featherPart=0, featherUV=(0.5, t)",
         ["usdGen:lengthMap"]),
        ("UsdGenScatter", "GENERATOR (Surface -> RootSet)", (84, 116, 152), (28, 39, 52),
         "Scatters surface roots (even/Poisson, uvGrid, random, vertex, perGuide) with rest frames (rootT, rootN, rootB) and rootUV.",
         "Emits: UsdGenRootSet",
         ["usdGen:surface (Mesh)", "usdGen:densityMap"]),
    ]

    # Top output banner: Hydra + Storm
    out_y = 122
    out_h = 74
    draw.rounded_rectangle([stack_x, out_y, stack_x + stack_w, out_y + out_h], radius=12, fill=(30, 56, 66), outline=(92, 184, 198), width=2)
    draw.text((stack_x + 22, out_y + 12), "Hydra Curve Publisher (usdGenHydraCurves)  →  Storm: UsdGenFeatherStrands", fill=(224, 248, 250), font=f_node)
    draw.text((stack_x + 22, out_y + 44), "Publishes BasisCurves tiles with vertex displayColor, packed featherUV (vec2), featherIridescence, featherRoughness, hairT, furTauP/N", fill=(166, 212, 222), font=f_meta)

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
        ("1. Hero Feather Gallery", "examples/feathers/feather-hero-showcase.usda", (186, 134, 64), [
            "Ops: Scatter → Rachis → Barbs → Style → Stamp",
            "• Barred hawk remige (asymmetric vane, splits)",
            "• Peacock ocellus (eyespot + iridescence=0.95)",
            "• Scalloped blue jay covert (cupped contour)",
            "• Kingfisher 2D imageMap stamped in featherUV",
            "• Ruffled/frayed mottled owl feather + downy fluff",
        ]),
        ("2. Laminated vs Unlaminated Domes", "examples/feathers/feather-laminated-surface.usda", (76, 154, 112), [
            "Ops: Scatter(even) → Rachis → Barbs → Lay → Stamp",
            "• Left dome: UsdGenFeatherLay (upstreamOver,",
            "  layAngle=7°, 6 passes, zero interpenetrations)",
            "• Right dome: same roots without FeatherLay",
            "• Visualizes roof-shingle imbrication vs raw loft",
        ]),
        ("3. Macro Body Plumage Stamping", "examples/feathers/feather-body-stamping.usda", (56, 132, 166), [
            "Ops: Scatter(even) → Rachis(lengthMap) → Barbs",
            "     → Lay → Stamp(blend + surfaceColorMap)",
            "• wing_plumage_map.png stamps coverts, ivory bar,",
            "  cobalt speculum & dark primaries via rootUV",
            "• wing_length_map.png graduates covert → remige",
        ]),
        ("4. Dense Styled & Ruffled Plumage", "examples/feathers/feather-styled-plumage.usda", (168, 114, 62), [
            "Ops: Scatter(even) → Rachis → Barbs(scattered)",
            "     → Lay → Style → Stamp(barred)",
            "• Barb clumping, ruffle, frayed edges, downy fluff",
            "• Per-feather rigid pitch/yaw/roll/scale jitter",
            "• Barred plumage with coherent per-feather HSV",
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

    draw.text((rx + 22, panel_bottom - 34), "Extension: libusdGenFeathers.so  •  Zero edits to libs/core/usdGen", fill=(130, 162, 180), font=f_small)

    out_path = RENDERS_DIR / "operation_stack.png"
    img.save(out_path)
    print(f"Wrote {out_path}")


def capture_usdview(scene_path: Path, out_png: Path, width=1280, height=760):
    """Render a USD scene directly through usdview (Storm HdSt) under Xvfb."""
    capture_usdview_window(scene_path, out_png, width=width, height=height)


def capture_usdview_window(scene_path: Path, out_png: Path, width=1280, height=760):
    """Launch usdview (Storm) under Xvfb and dump its rendered viewport image."""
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
    ap.add_argument("--usdview-gui", action="store_true",
                    help="Capture via usdview --out instead of usdrecord")
    args = ap.parse_args()

    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    generate_textures()
    write_hero_showcase_scene()
    write_laminated_comparison_scene()
    write_body_stamping_scene()
    write_styled_plumage_scene()
    generate_operation_stack_diagram()

    if args.render or not args.generate_only:
        scenes = [
            ("feather-hero-showcase.usda", "feather_hero_showcase.png"),
            ("feather-laminated-surface.usda", "feather_laminated_comparison.png"),
            ("feather-body-stamping.usda", "feather_body_stamping.png"),
            ("feather-styled-plumage.usda", "feather_styled_plumage.png"),
        ]
        for usda, png in scenes:
            fn = capture_usdview_window if args.usdview_gui else capture_usdview
            fn(EXAMPLES_DIR / usda, RENDERS_DIR / png)


if __name__ == "__main__":
    main()
