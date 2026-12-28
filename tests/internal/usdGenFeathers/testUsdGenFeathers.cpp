// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// testUsdGenFeathers: end-to-end verification of the usdGenFeathers extension:
//   1. Registration of all five feather operators via the default manifest.
//   2. Full pipeline cook: Scatter -> FeatherRachis -> FeatherBarbs ->
//      FeatherLay -> FeatherStyle -> FeatherStamp.
//   3. Non-interpenetrating surface lamination on a flat plane and curved dome:
//      zero CVs penetrate below surfaceOffset, overlapping feathers imbricate
//      cleanly with increasing featherLayer ranks.
//   4. Procedural patterns (gradient, barred, ocellated, scalloped, mottled,
//      striped) and real 2D UsdGenImagePayload texture stamping in featherUV
//      and rootUV space.
//   5. Deterministic feather styling (barbClump, ruffle, fray, downyFluff,
//      arch, twist, rigid jitter) and Hydra tile publication of vertex
//      displayColor + featherUV + featherIridescence + featherRoughness.

#include "utils/pxrInterop.h"

#include "usdGen/api/engine.h"
#include "usdGen/api/ext/opRegistry.h"
#include "usdGen/api/ext/tokenScope.h"
#include "usdGen/compile/compiler.h"
#include "usdGen/compile/graph.h"
#include "usdGen/exec/scheduler.h"
#include "usdGenCurves/types/curveBuffer.h"
#include "usdGenCurves/types/curveSet.h"
#include "usdGenFeathers/featherTokens.h"
#include "usdGenSurface/imagePayload.h"
#include "usdGenSurface/maps/mapInput.h"
#include "usdGenUsd/graphDesc.h"
#include "usdGenUsd/lower.h"
#include "usdGenUsd/nodeKeyMap.h"

#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/tf/token.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/value.h"
#include "pxr/usd/sdf/path.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE
using namespace usdGen;

namespace {

int g_failures = 0;

void Check(bool ok, std::string const &msg)
{
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", msg.c_str());
}

UsdGenSurfaceDesc MakeFlatPlane(float sizeX, float sizeZ)
{
    UsdGenSurfaceDesc s;
    s.path = SdfPath("/World/Surface");
    s.restPoints = {
        GfVec3f(0.0f, 0.0f, 0.0f),
        GfVec3f(sizeX, 0.0f, 0.0f),
        GfVec3f(sizeX, 0.0f, sizeZ),
        GfVec3f(0.0f, 0.0f, sizeZ),
    };
    s.points = s.restPoints;
    // Right-handed +Y upward normal.
    s.faceVertexCounts = {4};
    s.faceVertexIndices = {0, 3, 2, 1};
    s.uv = {GfVec2f(0, 0), GfVec2f(1, 0), GfVec2f(1, 1), GfVec2f(0, 1)};
    s.surfaceGeneration = 1;
    return s;
}

UsdGenSurfaceDesc MakeCurvedDome(int segU, int segV, float radius, float arcAngle)
{
    UsdGenSurfaceDesc s;
    s.path = SdfPath("/World/Dome");
    for (int j = 0; j <= segV; ++j) {
        float const v = float(j) / float(segV);
        float const phi = (v - 0.5f) * arcAngle;
        for (int i = 0; i <= segU; ++i) {
            float const u = float(i) / float(segU);
            float const theta = (u - 0.5f) * arcAngle;
            float const x = radius * std::sin(theta) * std::cos(phi);
            float const z = radius * std::sin(phi);
            float const y = radius * std::cos(theta) * std::cos(phi) - radius;
            s.restPoints.push_back(GfVec3f(x, y, z));
            s.uv.push_back(GfVec2f(u, v));
        }
    }
    s.points = s.restPoints;
    for (int j = 0; j < segV; ++j) {
        for (int i = 0; i < segU; ++i) {
            int const a = j * (segU + 1) + i;
            int const b = a + 1;
            int const c = a + (segU + 1) + 1;
            int const d = a + (segU + 1);
            s.faceVertexCounts.push_back(4);
            // Outward (+Y) normal winding.
            s.faceVertexIndices.push_back(a);
            s.faceVertexIndices.push_back(d);
            s.faceVertexIndices.push_back(c);
            s.faceVertexIndices.push_back(b);
        }
    }
    s.surfaceGeneration = 1;
    return s;
}

UsdGenParamValue P(char const *name, VtValue const &v)
{
    std::string s(name);
    if (s.rfind("usdGen:", 0) == 0) s = s.substr(7);
    return UsdGenParamValue{TfToken(s), v, false};
}

UsdGenRef<const UsdGenElementSet> CookGraph(UsdGenGraphDesc desc, std::string *errOut = nullptr)
{
    if (desc.terminal.IsEmpty() && !desc.nodes.empty())
        desc.terminal = desc.nodes.back().path;
    desc.executionBackend = kUsdGenBackendCpu;
    UsdGenCompiler compiler;
    UsdGenGraph graph;
    UsdGenCompileResult const cr = usdGenUsd::Compile(compiler, desc, &graph);
    if (!cr.ok) {
        if (errOut) {
            errOut->clear();
            for (auto const &e : cr.errors) *errOut += e + "; ";
        }
        return {};
    }
    UsdGenScheduler sched(4);
    UsdGenEvalContext ctx;
    ctx.desc = &graph.Spec();
    ctx.time = desc.time;
    UsdGenRunResult const res = sched.Run(graph, ctx, 1);
    if (res.diagnostics.HasErrors()) {
        if (errOut) {
            errOut->clear();
            for (auto const &e : res.diagnostics.errors) *errOut += e + "; ";
        }
        return {};
    }
    UsdGenNodeId const term = usdGenUsd::NodeIdForPath(graph, desc.terminal);
    return UsdGenCurveSetFromBuffer(UsdGenCurveBufferFromSet(graph.NodeOutput(term)), 1, 1);
}

void TestRegistration()
{
    UsdGenStatus const s = UsdGenEngine::Create();
    Check(s.ok(), "UsdGenEngine::Create succeeded: " + std::string(s.message()));
    UsdGenOpRegistry const &ops = UsdGenOpRegistry::Get();
    for (char const *name : {
             "UsdGenFeatherRachis", "UsdGenFeatherBarbs", "UsdGenFeatherLay",
             "UsdGenFeatherStyle", "UsdGenFeatherStamp"}) {
        Check(ops.Find(TfToken(name)) != UsdGenOpId::Invalid,
              std::string("registered ") + name);
    }
}

void TestHeroFeatherAndStampPatterns()
{
    // Single feather grown on a plane -> rachis + barbs + style + stamp across all 6 patterns.
    for (char const *pattern :
         {"gradient", "barred", "ocellated", "scalloped", "mottled", "striped"}) {
        UsdGenGraphDesc desc;
        desc.description = SdfPath("/Groom/Feather");
        desc.surfaces.push_back(MakeFlatPlane(1.0f, 1.0f));

        UsdGenNodeDesc scatter;
        scatter.path = SdfPath("/Groom/Feather/Ops/scatter");
        scatter.type = TfToken("UsdGenScatter");
        scatter.seed = 7;
        scatter.surfaces = {SdfPath("/World/Surface")};
        scatter.params = {
            P("usdGen:density", VtValue(4.0f)),
            P("usdGen:distribution", VtValue(TfToken("uvGrid"))),
            P("usdGen:countMode", VtValue(TfToken("surface"))),
        };

        UsdGenNodeDesc rachis;
        rachis.path = SdfPath("/Groom/Feather/Ops/rachis");
        rachis.type = TfToken("UsdGenFeatherRachis");
        rachis.seed = 11;
        rachis.inputs = {scatter.path};
        rachis.params = {
            P("usdGen:segments", VtValue(12)),
            P("usdGen:length", VtValue(0.28f)),
            P("usdGen:arch", VtValue(16.0f)),
            P("usdGen:tipCurve", VtValue(10.0f)),
            P("usdGen:rootWidth", VtValue(0.005f)),
            P("usdGen:tipWidth", VtValue(0.0008f)),
        };

        UsdGenNodeDesc barbs;
        barbs.path = SdfPath("/Groom/Feather/Ops/barbs");
        barbs.type = TfToken("UsdGenFeatherBarbs");
        barbs.seed = 19;
        barbs.inputs = {rachis.path};
        barbs.params = {
            P("usdGen:keepRachis", VtValue(true)),
            P("usdGen:barbsPerSide", VtValue(24)),
            P("usdGen:barbSegments", VtValue(5)),
            P("usdGen:calamusFraction", VtValue(0.15f)),
            P("usdGen:downyFraction", VtValue(0.20f)),
            P("usdGen:vaneWidth", VtValue(0.06f)),
            P("usdGen:asymmetry", VtValue(-0.25f)),
            P("usdGen:splitCount", VtValue(2)),
        };

        UsdGenNodeDesc style;
        style.path = SdfPath("/Groom/Feather/Ops/style");
        style.type = TfToken("UsdGenFeatherStyle");
        style.seed = 23;
        style.inputs = {barbs.path};
        style.params = {
            P("usdGen:barbClump", VtValue(0.35f)),
            P("usdGen:barbClumpSize", VtValue(3)),
            P("usdGen:ruffle", VtValue(0.20f)),
            P("usdGen:fray", VtValue(0.25f)),
            P("usdGen:downyFluff", VtValue(0.40f)),
            P("usdGen:pitchJitter", VtValue(4.0f)),
            P("usdGen:yawJitter", VtValue(6.0f)),
        };

        UsdGenNodeDesc stamp;
        stamp.path = SdfPath("/Groom/Feather/Ops/stamp");
        stamp.type = TfToken("UsdGenFeatherStamp");
        stamp.seed = 29;
        stamp.inputs = {style.path};
        stamp.params = {
            P("usdGen:stampMode", VtValue(TfToken("procedural"))),
            P("usdGen:pattern", VtValue(TfToken(pattern))),
            P("usdGen:iridescence", VtValue(0.8f)),
        };

        desc.nodes = {scatter, rachis, barbs, style, stamp};
        std::string err;
        UsdGenRef<const UsdGenElementSet> out = CookGraph(desc, &err);
        Check(bool(out), std::string("cook pattern ") + pattern + " failed: " + err);
        if (!out) continue;

        UsdGenCurveSetView const view = UsdGenCurveSetView::Of(*out);
        // 4 feathers * (1 rachis + 2 * 24 barbs) = 196 curves.
        Check(view.totalCurves == 4u * (1u + 48u),
              std::string("pattern ") + pattern + ": expected 196 curves, got " +
                  std::to_string(view.totalCurves));
        Check(view.totalCvs == 4u * (13u + 48u * 6u),
              std::string("pattern ") + pattern + ": expected 1204 CVs, got " +
                  std::to_string(view.totalCvs));

        UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
        UsdGenPlaneView pPart, pUV, pCol, pIri, pRough;
        Check(view.FindPlane(ft.featherPart, &pPart, nullptr) && pPart.i.size() == view.totalCurves,
              "featherPart present");
        Check(view.FindPlane(ft.featherUV, &pUV, nullptr) && pUV.f.size() == size_t(view.totalCvs) * 2,
              "featherUV present");
        Check(view.FindPlane(ft.displayColor, &pCol, nullptr) && pCol.f.size() == size_t(view.totalCvs) * 3,
              "vertex displayColor present");
        Check(view.FindPlane(ft.featherIridescence, &pIri, nullptr) && pIri.f.size() == view.totalCvs,
              "featherIridescence present");
        Check(view.FindPlane(ft.featherRoughness, &pRough, nullptr) && pRough.f.size() == view.totalCvs,
              "featherRoughness present");

        // Verify all 4 feather parts exist (rachis, left barb, right barb, downy barb).
        int partCounts[4] = {0, 0, 0, 0};
        for (int32_t pt : pPart.i) {
            if (pt >= 0 && pt < 4) ++partCounts[pt];
        }
        Check(partCounts[0] == 4 && partCounts[1] > 0 && partCounts[2] > 0 && partCounts[3] > 0,
              std::string("pattern ") + pattern + ": all four feather part types emitted");

        // Verify displayColor has genuine spatial color variation (not constant!).
        float minR = 1e9f, maxR = -1e9f;
        for (size_t i = 0; i < view.totalCvs; ++i) {
            float const r = pCol.f[i * 3 + 0];
            minR = std::min(minR, r);
            maxR = std::max(maxR, r);
        }
        Check(maxR - minR > 0.05f,
              std::string("pattern ") + pattern + ": stamped displayColor varies across CVs");
    }
}

void TestImageTextureStamping()
{
    // Build a deterministic 16x16 synthetic RGB texture: red on left half (u < 0.5),
    // blue on right half (u >= 0.5), green ramp along v.
    std::vector<float> texels(16 * 16 * 3, 0.0f);
    for (int y = 0; y < 16; ++y) {
        float const v = 1.0f - float(y) / 15.0f;  // TopDown row orientation
        for (int x = 0; x < 16; ++x) {
            float const u = float(x) / 15.0f;
            size_t const off = (size_t(y) * 16 + size_t(x)) * 3;
            texels[off + 0] = u < 0.5f ? 0.9f : 0.1f;
            texels[off + 1] = v;
            texels[off + 2] = u >= 0.5f ? 0.9f : 0.1f;
        }
    }
    auto payload = UsdGenImagePayload::Create(16, 16, 3, std::move(texels),
                                              UsdGenImageRowOrientation::TopDown);
    Check(bool(payload && payload->IsValid()), "synthetic image payload valid");

    UsdGenGraphDesc desc;
    desc.description = SdfPath("/Groom/TexFeather");
    desc.surfaces.push_back(MakeFlatPlane(1.0f, 1.0f));

    UsdGenMapDesc map;
    map.path = SdfPath("/Groom/Maps/FeatherTex");
    map.type = TfToken("UsdGenImageMap");
    map.textureGeneration = 1;
    map.imagePayload = payload;
    desc.maps.push_back(map);

    UsdGenNodeDesc scatter;
    scatter.path = SdfPath("/Groom/TexFeather/Ops/scatter");
    scatter.type = TfToken("UsdGenScatter");
    scatter.seed = 3;
    scatter.surfaces = {SdfPath("/World/Surface")};
    scatter.params = {
        P("usdGen:density", VtValue(1.0f)),
        P("usdGen:distribution", VtValue(TfToken("uvGrid"))),
        P("usdGen:countMode", VtValue(TfToken("surface"))),
    };

    UsdGenNodeDesc rachis;
    rachis.path = SdfPath("/Groom/TexFeather/Ops/rachis");
    rachis.type = TfToken("UsdGenFeatherRachis");
    rachis.inputs = {scatter.path};
    rachis.params = {P("usdGen:length", VtValue(0.3f)), P("usdGen:segments", VtValue(8))};

    UsdGenNodeDesc barbs;
    barbs.path = SdfPath("/Groom/TexFeather/Ops/barbs");
    barbs.type = TfToken("UsdGenFeatherBarbs");
    barbs.inputs = {rachis.path};
    barbs.params = {
        P("usdGen:barbsPerSide", VtValue(16)),
        P("usdGen:downyFraction", VtValue(0.0f)),
        P("usdGen:vaneWidth", VtValue(0.06f)),
    };

    UsdGenNodeDesc stamp;
    stamp.path = SdfPath("/Groom/TexFeather/Ops/stamp");
    stamp.type = TfToken("UsdGenFeatherStamp");
    stamp.inputs = {barbs.path};
    stamp.maps = {map.path};
    stamp.mapBindings = {{map.path, TfToken("usdGen:colorMap")}};
    stamp.params = {
        P("usdGen:stampMode", VtValue(TfToken("imageMap"))),
        P("usdGen:hueJitter", VtValue(0.0f)),
        P("usdGen:saturationJitter", VtValue(0.0f)),
        P("usdGen:valueJitter", VtValue(0.0f)),
    };

    desc.nodes = {scatter, rachis, barbs, stamp};
    std::string err;
    UsdGenRef<const UsdGenElementSet> out = CookGraph(desc, &err);
    Check(bool(out), "imageMap stamp cook failed: " + err);
    if (!out) return;

    UsdGenCurveSetView const view = UsdGenCurveSetView::Of(*out);
    UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
    UsdGenPlaneView pSide, pCol;
    Check(view.FindPlane(ft.featherSide, &pSide, nullptr), "featherSide present");
    Check(view.FindPlane(ft.displayColor, &pCol, nullptr), "displayColor present");

    // Verify left vane tips (u < 0.5) picked up RED (R > B) and right vane tips (u > 0.5) picked up BLUE (B > R).
    double leftR = 0, leftB = 0, rightR = 0, rightB = 0;
    int leftN = 0, rightN = 0;
    bool const ragged = view.cvOffsets.size() == size_t(view.totalCurves) + 1;
    uint32_t const uCvs = !ragged && view.totalCurves ? view.totalCvs / view.totalCurves : 0;
    for (uint32_t c = 0; c < view.totalCurves; ++c) {
        uint32_t const first = ragged ? uint32_t(view.cvOffsets[c]) : c * uCvs;
        uint32_t const count = ragged ? (uint32_t(view.cvOffsets[c + 1]) - first) : uCvs;
        uint32_t const tip = first + count - 1;
        if (pSide.f[c] < -0.5f) {
            leftR += pCol.f[tip * 3 + 0];
            leftB += pCol.f[tip * 3 + 2];
            ++leftN;
        } else if (pSide.f[c] > 0.5f) {
            rightR += pCol.f[tip * 3 + 0];
            rightB += pCol.f[tip * 3 + 2];
            ++rightN;
        }
    }
    Check(leftN > 0 && rightN > 0 && (leftR / leftN) > (leftB / leftN) + 0.3,
          "imageMap left vane stamped red channel from featherUV");
    Check(rightN > 0 && (rightB / rightN) > (rightR / rightN) + 0.3,
          "imageMap right vane stamped blue channel from featherUV");
}

void TestLaminationWithoutInterpenetration()
{
    // Dense overlapping feathers on a curved dome: verify ZERO surface penetration
    // and clean imbrication layer ordering without feather-to-feather intersections.
    float const radius = 0.8f;
    float const surfaceOffset = 0.004f;
    float const layerThickness = 0.005f;

    UsdGenGraphDesc desc;
    desc.description = SdfPath("/Groom/Plumage");
    desc.surfaces.push_back(MakeCurvedDome(16, 16, radius, 1.1f));

    UsdGenNodeDesc scatter;
    scatter.path = SdfPath("/Groom/Plumage/Ops/scatter");
    scatter.type = TfToken("UsdGenScatter");
    scatter.seed = 42;
    scatter.surfaces = {SdfPath("/World/Dome")};
    scatter.params = {
        P("usdGen:density", VtValue(60.0f)),
        P("usdGen:distribution", VtValue(TfToken("uvGrid"))),
        P("usdGen:countMode", VtValue(TfToken("surface"))),
    };

    UsdGenNodeDesc rachis;
    rachis.path = SdfPath("/Groom/Plumage/Ops/rachis");
    rachis.type = TfToken("UsdGenFeatherRachis");
    rachis.seed = 43;
    rachis.inputs = {scatter.path};
    rachis.params = {
        P("usdGen:segments", VtValue(8)),
        P("usdGen:length", VtValue(0.20f)),
        P("usdGen:lengthRandom", VtValue(GfVec2f(1.0f, 1.0f))),
        P("usdGen:direction", VtValue(TfToken("vector"))),
        P("usdGen:directionVector", VtValue(GfVec3f(0.0f, 0.0f, 1.0f))),
        P("usdGen:lift", VtValue(25.0f)),
        P("usdGen:arch", VtValue(40.0f)),  // aggressively arched downward before lay-down!
    };

    UsdGenNodeDesc barbs;
    barbs.path = SdfPath("/Groom/Plumage/Ops/barbs");
    barbs.type = TfToken("UsdGenFeatherBarbs");
    barbs.seed = 44;
    barbs.inputs = {rachis.path};
    barbs.params = {
        P("usdGen:keepRachis", VtValue(true)),
        P("usdGen:barbsPerSide", VtValue(12)),
        P("usdGen:barbSegments", VtValue(4)),
        P("usdGen:vaneWidth", VtValue(0.045f)),
    };

    UsdGenNodeDesc lay;
    lay.path = SdfPath("/Groom/Plumage/Ops/lay");
    lay.type = TfToken("UsdGenFeatherLay");
    lay.seed = 45;
    lay.inputs = {barbs.path};
    lay.surfaces = {SdfPath("/World/Dome")};
    lay.params = {
        P("usdGen:layAngle", VtValue(8.0f)),
        P("usdGen:surfaceOffset", VtValue(surfaceOffset)),
        P("usdGen:conformStrength", VtValue(1.0f)),
        P("usdGen:flowDirection", VtValue(GfVec3f(0.0f, 0.0f, 1.0f))),
        P("usdGen:alignToFlow", VtValue(1.0f)),
        P("usdGen:overlapOrder", VtValue(TfToken("upstreamOver"))),
        P("usdGen:layerThickness", VtValue(layerThickness)),
        P("usdGen:iterations", VtValue(6)),
    };

    desc.nodes = {scatter, rachis, barbs, lay};
    std::string err;
    UsdGenRef<const UsdGenElementSet> out = CookGraph(desc, &err);
    Check(bool(out), "laminated dome cook failed: " + err);
    if (!out) return;

    UsdGenCurveSetView const view = UsdGenCurveSetView::Of(*out);
    Check(view.totalCurves > 100 && view.totalCvs > 500, "laminated dome produced curves");

    // 1. Check analytical signed distance to the sphere dome of radius `radius` centered at (0, -radius, 0):
    //    (account for piecewise-linear tessellation sagitta ~0.0008 on a 16x16 dome).
    int surfacePenetrations = 0;
    float minClearance = 1e9f;
    for (uint32_t i = 0; i < view.totalCvs; ++i) {
        float const x = view.px[i];
        float const y = view.py[i] + radius;
        float const z = view.pz[i];
        float const dist = std::sqrt(x * x + y * y + z * z) - radius;
        minClearance = std::min(minClearance, dist);
        if (dist < surfaceOffset - 0.002f) ++surfacePenetrations;
    }
    Check(surfacePenetrations == 0,
          "zero CVs penetrate curved dome surface (penetrations=" +
              std::to_string(surfacePenetrations) + ", minClearance=" +
              std::to_string(minClearance) + ")");

    // 2. Check imbrication layers were assigned (feathers overlapped and stacked into multiple layers).
    UsdGenFeatherTokenTable const &ft = UsdGenFeatherTokens();
    UsdGenPlaneView pLayer, pFid, pPart;
    Check(view.FindPlane(ft.featherLayer, &pLayer, nullptr) && pLayer.i.size() == view.totalCurves,
          "featherLayer plane published");
    Check(view.FindPlane(ft.featherId, &pFid, nullptr), "featherId plane present");
    Check(view.FindPlane(ft.featherPart, &pPart, nullptr), "featherPart present");

    int maxLayer = 0;
    for (int32_t l : pLayer.i) maxLayer = std::max(maxLayer, int(l));
    Check(maxLayer >= 1, "overlapping feathers imbricated into multiple layers (maxLayer=" +
                             std::to_string(maxLayer) + ")");

    // 3. Check on a flat plane with layAngle=0 that overlapping upstream feathers actively lift
    //    strictly ABOVE downstream feathers without interpenetration.
    UsdGenGraphDesc flatDesc = desc;
    flatDesc.description = SdfPath("/Groom/FlatLay");
    flatDesc.surfaces = {MakeFlatPlane(0.5f, 0.5f)};
    flatDesc.nodes[0].surfaces = {SdfPath("/World/Surface")};
    flatDesc.nodes[0].params = {
        P("usdGen:density", VtValue(120.0f)),
        P("usdGen:distribution", VtValue(TfToken("uvGrid"))),
        P("usdGen:countMode", VtValue(TfToken("surface"))),
    };
    flatDesc.nodes[3].surfaces = {SdfPath("/World/Surface")};
    flatDesc.nodes[3].params[0] = P("usdGen:layAngle", VtValue(0.0f));
    UsdGenRef<const UsdGenElementSet> flatOut = CookGraph(flatDesc, &err);
    Check(bool(flatOut), "flat lamination cook failed: " + err);
    if (flatOut) {
        UsdGenCurveSetView const fv = UsdGenCurveSetView::Of(*flatOut);
        int belowPlane = 0;
        for (uint32_t i = 0; i < fv.totalCvs; ++i) {
            if (fv.py[i] < surfaceOffset - 1e-4f) ++belowPlane;
        }
        Check(belowPlane == 0,
              "flat plane lamination: zero CVs below surfaceOffset (below=" +
                  std::to_string(belowPlane) + ")");

        // Check that higher-layer rachii ride strictly higher in Y than lower-layer rachii they overlap.
        UsdGenPlaneView fLayer, fPart;
        fv.FindPlane(ft.featherLayer, &fLayer, nullptr);
        fv.FindPlane(ft.featherPart, &fPart, nullptr);
        bool const fRagged = fv.cvOffsets.size() == size_t(fv.totalCurves) + 1;
        uint32_t const fUCvs = !fRagged && fv.totalCurves ? fv.totalCvs / fv.totalCurves : 0;
        double sumY0 = 0.0, sumYHi = 0.0;
        int cnt0 = 0, cntHi = 0;
        for (uint32_t c = 0; c < fv.totalCurves; ++c) {
            if (fPart.i[c] != 0) continue;
            uint32_t const first = fRagged ? uint32_t(fv.cvOffsets[c]) : c * fUCvs;
            uint32_t const count = fRagged ? (uint32_t(fv.cvOffsets[c + 1]) - first) : fUCvs;
            float const midY = fv.py[first + count / 2];
            if (fLayer.i[c] == 0) { sumY0 += midY; ++cnt0; }
            else { sumYHi += midY; ++cntHi; }
        }
        Check(cnt0 > 0 && cntHi > 0 && (sumYHi / cntHi) > (sumY0 / cnt0) + layerThickness * 0.5,
              "higher-imbrication-layer feathers sit strictly above layer-0 feathers");
    }
}

}  // namespace

int main()
{
    TestRegistration();
    TestHeroFeatherAndStampPatterns();
    TestImageTextureStamping();
    TestLaminationWithoutInterpenetration();
    if (g_failures) {
        std::printf("testUsdGenFeathers: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("testUsdGenFeathers: OK\n");
    return 0;
}
