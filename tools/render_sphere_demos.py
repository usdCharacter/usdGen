#!/usr/bin/env python3
"""Generate and render full 3D sphere demonstrations for usdGenScales and
usdGenFeathers using usdview (Hydra Storm).

Usage:
    python3 tools/render_sphere_demos.py --render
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

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from render_scale_examples import (  # noqa: E402
    build_scale_prototype_mesh,
    camera_matrix,
    compute_smooth_normals,
    fmt_pts,
    fmt_uvs,
    scale_materials,
)


def studio_cyc_backdrop():
    """Dark curved studio cyclorama wall + floor so the 3D sphere pops cleanly."""
    pts = []
    counts = []
    indices = []
    # Floor + curved back wall from z=+2.8 back to z=-2.2 and rising up to y=+3.2
    nx, nz = 16, 18
    for j in range(nz + 1):
        t = j / nz
        if t < 0.45:
            # Flat floor from z = 2.6 to z = -0.6
            u = t / 0.45
            z = 2.6 - u * 3.2
            y = -0.02
        elif t < 0.72:
            # Smooth quarter-cylinder cove curve (radius = 0.85)
            u = (t - 0.45) / 0.27
            ang = u * (math.pi * 0.5)
            z = -0.6 - 0.85 * math.sin(ang)
            y = -0.02 + 0.85 * (1.0 - math.cos(ang))
        else:
            # Vertical back wall rising to y = 3.2
            u = (t - 0.72) / 0.28
            z = -1.45
            y = 0.83 + u * 2.5
        for i in range(nx + 1):
            x = ((i / nx) - 0.5) * 6.5
            pts.append((x, y, z))
    stride = nx + 1
    for j in range(nz):
        for i in range(nx):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            counts.append(4)
            # Facing +Y / +Z toward camera
            indices.extend([a, b, c, d])
    normals = compute_smooth_normals(pts, counts, indices)
    return f'''    def Mesh "StudioCyc" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        rel material:binding = </World/Looks/StudioBackdrop>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [{", ".join(str(c) for c in counts)}]
        int[] faceVertexIndices = [{", ".join(str(i) for i in indices)}]
        point3f[] points = {fmt_pts(pts)}
        normal3f[] normals = {fmt_pts(normals)} (interpolation = "vertex")
    }}'''


def dramatic_studio_lights(sky_asset="../maps/StinsonBeach.hdr"):
    """Sculptural 3-point studio lookdev lighting with strong key/rim modeling."""
    return f'''    def DistantLight "Key" {{
        color3f inputs:color = (1.0, 0.94, 0.84)
        float inputs:intensity = 1.95
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-34, -46, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DistantLight "Rim" {{
        color3f inputs:color = (0.72, 0.88, 1.0)
        float inputs:intensity = 1.55
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-18, 138, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DistantLight "WarmKicker" {{
        color3f inputs:color = (1.0, 0.78, 0.52)
        float inputs:intensity = 0.75
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-22, -142, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DistantLight "Fill" {{
        color3f inputs:color = (0.68, 0.78, 0.96)
        float inputs:intensity = 0.30
        bool inputs:normalize = true
        float3 xformOp:rotateXYZ = (-48, 52, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DomeLight "Sky" {{
        asset inputs:texture:file = @{sky_asset}@
        color3f inputs:color = (0.62, 0.70, 0.84)
        float inputs:intensity = 0.18
    }}'''


def generate_sphere_feather_textures():
    """Generate rich jewel-toned macro plumage color & anatomical length maps for the feather sphere."""
    tex_dir = ROOT / "examples" / "feathers" / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    # 1. Imperial Kingfisher / Peacock-Gold Macro Plumage Map
    # On build_uv_sphere_mesh, j=0 (north pole crown) has rootUV v=0, j=seg_lat (south pole) has v=1.
    # UsdGenImagePayload TopDown maps v=0 -> bottom row (y=h-1) and v=1 -> top row (y=0).
    w, h = 512, 512
    col = Image.new("RGB", (w, h))
    cpx = col.load()
    for y in range(h):
        v = 1.0 - y / (h - 1)  # v=0 at y=h-1 (north pole crown), v=1 at y=0 (south pole base)
        for x in range(w):
            u = x / (w - 1)
            wv = v + 0.03 * math.sin(u * math.pi * 6.0) + 0.018 * math.cos(u * math.pi * 10.0)
            if wv < 0.22:
                # Deep velvet midnight-indigo & sapphire crown feathers
                t = max(0.0, min(1.0, wv / 0.22))
                r = 0.05 + 0.03 * t
                g = 0.10 + 0.22 * t
                b = 0.28 + 0.30 * t
            elif wv < 0.45:
                # Rich royal peacock emerald-teal upper mantle
                t = (wv - 0.22) / 0.23
                r = 0.04 + 0.10 * t
                g = 0.36 + 0.18 * math.sin(t * math.pi)
                b = 0.56 - 0.20 * t
            elif wv < 0.66:
                # Burnished phoenix-gold & warm copper-crimson equatorial collar
                t = (wv - 0.45) / 0.21
                arch = math.sin(t * math.pi)
                r = 0.20 + 0.72 * arch
                g = 0.24 + 0.30 * arch
                b = 0.22 - 0.18 * arch
            elif wv < 0.84:
                # Deep royal sapphire & turquoise lower coverts
                t = (wv - 0.66) / 0.18
                r = 0.10 * (1.0 - t) + 0.04 * t
                g = 0.30 * (1.0 - t) + 0.16 * t
                b = 0.62 * (1.0 - t) + 0.44 * t
            else:
                # Velvet obsidian-navy lower plumes
                t = max(0.0, min(1.0, (wv - 0.84) / 0.16))
                r = 0.04 + 0.04 * t
                g = 0.12 - 0.04 * t
                b = 0.34 - 0.14 * t
            cpx[x, y] = (
                int(max(0.0, min(1.0, r)) * 255),
                int(max(0.0, min(1.0, g)) * 255),
                int(max(0.0, min(1.0, b)) * 255),
            )
    col.save(tex_dir / "sphere_plumage_map.png")

    # 2. Anatomical Length Map (shorter sleek crown feathers -> broad lush equatorial coverts)
    lmap = Image.new("RGB", (256, 256))
    lpx = lmap.load()
    for y in range(256):
        v = 1.0 - y / 255.0  # v=0 north pole -> v=1 south pole
        val = 0.56 + 0.44 * math.sin(min(1.0, v * 1.15) * math.pi * 0.68)
        iv = int(max(0.0, min(1.0, val)) * 255)
        for x in range(256):
            lpx[x, y] = (iv, iv, iv)
    lmap.save(tex_dir / "sphere_length_map.png")


def build_uv_sphere_mesh(name, cx, cy, cz, radius=0.50, seg_lon=40, seg_lat=24,
                         mat="/World/Looks/Skin"):
    """Build a closed smooth UV sphere with non-degenerate pole rings and outward normals."""
    pts = []
    uvs = []
    eps = 0.045
    for j in range(seg_lat + 1):
        v = j / seg_lat
        theta = eps + v * (math.pi - 2.0 * eps)  # 0 = north pole (+Y), pi = south pole (-Y)
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        for i in range(seg_lon + 1):
            u = i / seg_lon
            phi = u * 2.0 * math.pi
            x = cx + radius * sin_t * math.cos(phi)
            y = cy + radius * cos_t
            z = cz + radius * sin_t * math.sin(phi)
            pts.append((x, y, z))
            uvs.append((u, v))

    counts = []
    indices = []
    stride = seg_lon + 1
    for j in range(seg_lat):
        for i in range(seg_lon):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            counts.append(4)
            indices.extend([a, b, c, d])

    normals = []
    for px, py, pz in pts:
        dx, dy, dz = px - cx, py - cy, pz - cz
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        normals.append((dx / d, dy / d, dz / d) if d > 1e-12 else (0.0, 1.0, 0.0))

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


def write_scale_sphere_scene() -> Path:
    sphere = build_uv_sphere_mesh("ScaleSphere", 0.0, 0.52, 0.0, radius=0.50,
                                  seg_lon=40, seg_lat=24, mat="/World/Looks/Skin")
    protos = "\n".join([
        build_scale_prototype_mesh("DiamondScale", "diamond", "/World/Looks/ScaleDragon"),
        build_scale_prototype_mesh("RidgeScute", "scute", "/World/Looks/ScaleDragon"),
    ])
    cam = camera_matrix((0.0, 0.86, 2.30), (0.0, 0.52, 0.0))
    # Inject StudioBackdrop material inside Looks
    looks = scale_materials().replace(
        '        def Material "Plinth" {',
        '''        def Material "StudioBackdrop" {
            token outputs:surface.connect = </World/Looks/StudioBackdrop/Surface.outputs:surface>
            def Shader "Surface" {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.022, 0.026, 0.034)
                float inputs:roughness = 0.92
                token outputs:surface
            }
        }
        def Material "Plinth" {''',
        1,
    )
    usda = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
    doc = "Full 3D sphere clad in non-interpenetrating laminated dragon scales flowing crown-to-base."
)

def Xform "World" {{
{dramatic_studio_lights()}
{looks}
{studio_cyc_backdrop()}
{sphere}
    def Scope "Prototypes" {{
        token visibility = "invisible"
{protos}
    }}
    def Xform "Groom" {{
        def UsdGenDescription "SphereScales" {{
            rel usdGen:surface = </World/ScaleSphere>
            def Scope "Ops" {{
                def UsdGenScaleStamp "Stamp" {{
                    uniform token usdGen:stampMode = "procedural"
                    uniform token usdGen:pattern = "diamond"
                    color3f usdGen:baseColor = (0.10, 0.48, 0.34)
                    color3f usdGen:secondaryColor = (0.04, 0.09, 0.11)
                    color3f usdGen:accentColor = (0.88, 0.72, 0.24)
                    float usdGen:patternFrequency = 5.0
                    float usdGen:patternContrast = 0.88
                    float usdGen:layerShading = 0.16
                    float usdGen:roughness = 0.20
                    float usdGen:roughnessJitter = 0.06
                    float usdGen:metallic = 0.34
                    float usdGen:iridescence = 0.72
                    float usdGen:hueJitter = 0.020
                    float usdGen:saturationJitter = 0.06
                    float usdGen:valueJitter = 0.07
                    int usdGen:seed = 506
                }}
                def UsdGenScaleStyle "Style" {{
                    float usdGen:flare = 3.5
                    float2[] usdGen:flare:knots = [(0, 0.2), (0.5, 0.6), (1, 1.0)]
                    float usdGen:rollWave = 3.0
                    float usdGen:waveFrequency = 4.0
                    float usdGen:pitchJitter = 1.6
                    float usdGen:yawJitter = 2.0
                    float usdGen:rollJitter = 1.8
                    float usdGen:sizeJitter = 0.05
                    float usdGen:edgeWear = 0.28
                    float usdGen:chippedFraction = 0.14
                    int usdGen:seed = 505
                }}
                def UsdGenScaleLay "Lay" {{
                    float usdGen:layAngle = 6.5
                    float usdGen:surfaceOffset = 0.003
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, -1, 0)
                    float usdGen:alignToFlow = 1.0
                    uniform token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:footprintLength = 0.94
                    float usdGen:footprintWidth = 0.50
                    float usdGen:layerThickness = 0.0035
                    float usdGen:maxPitchLift = 18.0
                    int usdGen:iterations = 8
                    int usdGen:seed = 504
                }}
                def UsdGenScaleProfile "Profile" {{
                    float usdGen:sizeScale = 1.0
                    float2[] usdGen:sizeRamp:knots = [(0, 0.72), (0.50, 1.12), (1, 0.80)]
                    vector3f usdGen:aspectRatio = (1.18, 1.0, 0.96)
                    vector3f usdGen:flowDirection = (0, -1, 0)
                    float usdGen:alignToFlow = 1.0
                    float usdGen:pitch = 3.0
                    uniform token usdGen:prototypeMode = "bySize"
                    int usdGen:prototypeCount = 2
                    int usdGen:seed = 503
                }}
                def UsdGenScaleGrow "Grow" {{
                    float usdGen:size = 0.092
                    float usdGen:sizeRandom = 0.06
                    int usdGen:prototypeCount = 2
                    rel usdGen:prototypes = [
                        </World/Prototypes/DiamondScale>,
                        </World/Prototypes/RidgeScute>,
                    ]
                    int usdGen:seed = 502
                }}
                def UsdGenScatter "Scatter" {{
                    uniform token usdGen:distribution = "even"
                    uniform token usdGen:countMode = "surface"
                    float usdGen:density = 680.0
                    int usdGen:seed = 501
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
    out = ROOT / "examples" / "scales" / "scale-sphere.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(usda)
    print(f"Wrote {out}")
    return out


def write_feather_sphere_scene() -> Path:
    sphere = build_uv_sphere_mesh("FeatherSphere", 0.0, 0.52, 0.0, radius=0.50,
                                  seg_lon=40, seg_lat=24, mat="/World/Looks/Skin")
    cam = camera_matrix((0.0, 0.86, 2.34), (0.0, 0.52, 0.0))
    usda = f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
    doc = "Full 3D sphere clad in lush, interlocking, non-interpenetrating jewel-toned feathers flowing crown-to-base with macro plumage stamping, anatomical length graduation, and silky anisotropic shading."
)

def Xform "World" {{
{dramatic_studio_lights()}
    def Scope "Looks" {{
        def Material "StudioBackdrop" {{
            token outputs:surface.connect = </World/Looks/StudioBackdrop/Surface.outputs:surface>
            def Shader "Surface" {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.022, 0.026, 0.034)
                float inputs:roughness = 0.92
                token outputs:surface
            }}
        }}
        def Material "Skin" {{
            token outputs:surface.connect = </World/Looks/Skin/Surface.outputs:surface>
            def Shader "Surface" {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.028, 0.030, 0.038)
                float inputs:roughness = 0.86
                token outputs:surface
            }}
        }}
        def Material "FeatherPlumage" {{
            token outputs:surface.connect = </World/Looks/FeatherPlumage/Surface.outputs:surface>
            def Shader "Surface" {{
                uniform token info:id = "UsdGenFeatherStrands"
                float inputs:specular = 0.52
                float inputs:iridescenceGain = 0.55
                float inputs:iridescenceShift = 0.36
                color3f inputs:iridescenceColor = (0.14, 0.84, 0.72)
                float inputs:translucency = 0.28
                float inputs:diffuseWrap = 0.26
                float inputs:ambientFill = 0.20
                float inputs:selfShadow = 0.52
                token outputs:surface
            }}
        }}
    }}
    def Scope "Maps" {{
        def UsdGenImageMap "SpherePlumageColor" {{
            asset usdGen:map:file = @./textures/sphere_plumage_map.png@
            token usdGen:map:filter = "bilinear"
        }}
        def UsdGenImageMap "SphereFeatherLength" {{
            asset usdGen:map:file = @./textures/sphere_length_map.png@
            token usdGen:map:filter = "bilinear"
        }}
    }}
{studio_cyc_backdrop()}
{sphere}
    def Xform "Groom" {{
        def UsdGenDescription "SphereFeathers" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            rel usdGen:surface = </World/FeatherSphere>
            rel material:binding = </World/Looks/FeatherPlumage>
            def Scope "Ops" {{
                def UsdGenFeatherStamp "Stamp" {{
                    rel usdGen:surfaceColorMap = </World/Maps/SpherePlumageColor>
                    uniform token usdGen:stampMode = "blend"
                    uniform token usdGen:pattern = "scalloped"
                    color3f usdGen:baseColor = (0.16, 0.44, 0.50)
                    color3f usdGen:secondaryColor = (0.02, 0.03, 0.06)
                    color3f usdGen:accentColor = (0.98, 0.72, 0.20)
                    color3f usdGen:rachisColor = (0.05, 0.06, 0.08)
                    color3f usdGen:calamusColor = (0.24, 0.20, 0.18)
                    color3f usdGen:downyColor = (0.08, 0.12, 0.16)
                    float usdGen:surfaceBlend = 0.80
                    float usdGen:patternFrequency = 4.0
                    float usdGen:patternContrast = 0.90
                    float usdGen:iridescence = 0.78
                    float usdGen:rachisRoughness = 0.20
                    float usdGen:barbRoughness = 0.38
                    float usdGen:hueJitter = 0.018
                    float usdGen:saturationJitter = 0.05
                    float usdGen:valueJitter = 0.07
                    int usdGen:seed = 606
                }}
                def UsdGenFeatherStyle "Style" {{
                    float usdGen:barbClump = 0.14
                    float usdGen:ruffle = 0.06
                    float usdGen:fray = 0.08
                    float usdGen:downyFluff = 0.12
                    float usdGen:pitchJitter = 1.6
                    float usdGen:yawJitter = 2.4
                    float usdGen:rollJitter = 2.0
                    int usdGen:seed = 605
                }}
                def UsdGenFeatherLay "Lay" {{
                    float usdGen:layAngle = 5.5
                    float usdGen:surfaceOffset = 0.003
                    float usdGen:conformStrength = 1.0
                    vector3f usdGen:flowDirection = (0, -1, 0)
                    float usdGen:alignToFlow = 0.98
                    uniform token usdGen:overlapOrder = "upstreamOver"
                    float usdGen:layerThickness = 0.0045
                    int usdGen:iterations = 6
                    int usdGen:seed = 604
                }}
                def UsdGenFeatherBarbs "Barbs" {{
                    bool usdGen:keepRachis = true
                    int usdGen:barbsPerSide = 58
                    uniform token usdGen:barbDistribution = "uniform"
                    int usdGen:barbSegments = 6
                    float usdGen:calamusFraction = 0.06
                    float usdGen:downyFraction = 0.07
                    float usdGen:vaneWidth = 0.068
                    float2[] usdGen:vaneProfile:knots = [(0, 0), (0.14, 0.72), (0.42, 1.0), (0.76, 0.96), (0.94, 0.66), (1, 0.06)]
                    float usdGen:barbAngle = 38.0
                    float usdGen:barbCurve = 0.30
                    float usdGen:barbCupping = 0.14
                    float usdGen:barbWidth = 0.0046
                    float usdGen:barbTipTaper = 0.60
                    int usdGen:splitCount = 2
                    float usdGen:splitWidth = 0.025
                    float usdGen:splitDepth = 0.28
                    int usdGen:seed = 603
                }}
                def UsdGenFeatherRachis "Rachis" {{
                    rel usdGen:lengthMap = </World/Maps/SphereFeatherLength>
                    int usdGen:segments = 9
                    float usdGen:length = 0.215
                    float2 usdGen:lengthRandom = (0.92, 1.08)
                    uniform token usdGen:direction = "vector"
                    vector3f usdGen:directionVector = (0, -1, 0)
                    float usdGen:lift = 12.0
                    float usdGen:arch = 14.0
                    float usdGen:rachisWidth = 0.0042
                    int usdGen:seed = 602
                }}
                def UsdGenScatter "Scatter" {{
                    uniform token usdGen:distribution = "even"
                    uniform token usdGen:countMode = "surface"
                    float usdGen:density = 250.0
                    int usdGen:seed = 601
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
    out = ROOT / "examples" / "feathers" / "feather-sphere.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(usda)
    print(f"Wrote {out}")
    return out


def capture_usdview(scene_path: Path, out_png: Path, width=1280, height=760):
    out_png.parent.mkdir(parents=True, exist_ok=True)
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

    generate_sphere_feather_textures()
    scale_usda = write_scale_sphere_scene()
    feather_usda = write_feather_sphere_scene()

    if args.render or not args.generate_only:
        capture_usdview(scale_usda, ROOT / "renders" / "scales" / "scale_sphere.png")
        capture_usdview(feather_usda, ROOT / "renders" / "feathers" / "feather_sphere.png")


if __name__ == "__main__":
    main()
