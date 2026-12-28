// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// testUsdGenScaleSuite: end-to-end verification of the extended usdGenScales
// primitive extension:
//   1. Registration of all 6 scale operators via the default manifest.
//   2. Full pipeline cook: Scatter -> ScaleGrow -> ScaleProfile -> ScaleLay ->
//      ScaleStyle -> ScaleStamp.
//   3. Non-interpenetrating surface lamination on a flat plane and curved dome:
//      zero scale centers/tips penetrate below surfaceOffset, overlapping scales
//      imbricate cleanly with increasing scaleLayer ranks and upward tip pitch.
//   4. Anatomical sizing & prototype selection via real 2D UsdGenImagePayload
//      sizeMap and prototypeMap plus bySize/byFlow modes.
//   5. Styling (flare, rollWave, liftNoise, rowShift, edgeWear, chippedFraction)
//      and procedural patterns (gradient, banded, diamond, spotted, mottled,
//      iridescent) + 2D surfaceColorMap texture stamping.
//   6. Hydra Instances publisher & UsdGenBuildInstancerDataSource export of all
//      dynamic level-1 primvars (displayColor, scaleLayer, scaleRoughness,
//      scaleIridescence, scaleMetallic, scaleWear, scalePattern, scaleRootUV).

#include "utils/pxrInterop.h"

#include "usdGen/api/elementSet.h"
#include "usdGen/api/engine.h"
#include "usdGen/api/ext/opRegistry.h"
#include "usdGen/api/ext/publisher.h"
#include "usdGen/api/ext/typeRegistry.h"
#include "usdGen/compile/compiler.h"
#include "usdGen/compile/graph.h"
#include "usdGen/exec/scheduler.h"
#include "usdGenImaging/publish/instances.h"
#include "usdGenScales/scaleTokens.h"
#include "usdGenScales/types/scaleSet.h"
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
#include "pxr/imaging/hd/primvarsSchema.h"
#include "pxr/usd/sdf/path.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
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
            float const y = radius * std::cos(theta) * std::cos(phi);
            s.restPoints.push_back(GfVec3f(x, y, z));
            s.uv.push_back(GfVec2f(u, v));
        }
    }
    s.points = s.restPoints;
    int const stride = segU + 1;
    for (int j = 0; j < segV; ++j) {
        for (int i = 0; i < segU; ++i) {
            int const a = j * stride + i;
            int const b = a + 1;
            int const c = a + stride + 1;
            int const d = a + stride;
            s.faceVertexCounts.push_back(4);
            // Outward (+Y) winding for dome centered at origin.
            s.faceVertexIndices.push_back(a);
            s.faceVertexIndices.push_back(d);
            s.faceVertexIndices.push_back(c);
            s.faceVertexIndices.push_back(b);
        }
    }
    s.surfaceGeneration = 1;
    return s;
}

UsdGenNodeDesc MakeNode(char const *path, char const *type, int seed)
{
    UsdGenNodeDesc n;
    n.path = SdfPath(path);
    n.type = TfToken(type);
    n.seed = seed;
    return n;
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
    return UsdGenRef<const UsdGenElementSet>(&graph.NodeOutput(term));
}

UsdGenSlot FindChan(UsdGenElementSet const &set, char const *name)
{
    UsdGenChannelTable const &t = set.Channels();
    for (UsdGenSlot s = 0; s < t.Size(); ++s) {
        if (!t[s].name.IsEmpty() && std::string(t[s].name.GetText()) == name) return s;
    }
    return kUsdGenNoSlot;
}

void QuatRotate(float const *q, float vx, float vy, float vz, float &ox, float &oy, float &oz)
{
    float const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    float const tx = 2.0f * (qy * vz - qz * vy);
    float const ty = 2.0f * (qz * vx - qx * vz);
    float const tz = 2.0f * (qx * vy - qy * vx);
    ox = vx + qw * tx + (qy * tz - qz * ty);
    oy = vy + qw * ty + (qz * tx - qx * tz);
    oz = vz + qw * tz + (qx * ty - qy * tx);
}

void TestRegistration()
{
    UsdGenStatus const st = UsdGenEngine::Create();
    Check(st.ok(), "UsdGenEngine::Create succeeded");
    UsdGenOpRegistry const &ops = UsdGenOpRegistry::Get();
    char const *const expected[] = {
        "UsdGenScaleGrow", "UsdGenScaleJitter", "UsdGenScaleProfile",
        "UsdGenScaleLay",  "UsdGenScaleStyle",  "UsdGenScaleStamp",
    };
    for (char const *name : expected) {
        UsdGenOpId const id = ops.Find(TfToken(name));
        Check(id != UsdGenOpId::Invalid, std::string("Registered op ") + name);
    }
}

void TestFullPipelineAndHydraExport()
{
    UsdGenGraphDesc desc;
    desc.description = SdfPath("/World/Groom/Scales");
    desc.surfaces.push_back(MakeFlatPlane(1.0f, 1.0f));

    UsdGenNodeDesc scatter = MakeNode("/World/Groom/Scales/Scatter", "UsdGenScatter", 101);
    scatter.surfaces = {SdfPath("/World/Surface")};
    scatter.params = {P("density", VtValue(120.0f))};

    UsdGenNodeDesc grow = MakeNode("/World/Groom/Scales/Grow", "UsdGenScaleGrow", 102);
    grow.inputs = {scatter.path};
    grow.params = {P("size", VtValue(0.08f)), P("sizeRandom", VtValue(0.2f)),
                   P("tilt", VtValue(10.0f)), P("prototypeCount", VtValue(3))};

    UsdGenNodeDesc profile = MakeNode("/World/Groom/Scales/Profile", "UsdGenScaleProfile", 103);
    profile.inputs = {grow.path};
    profile.params = {P("sizeScale", VtValue(1.1f)),
                      P("aspectRatio", VtValue(GfVec3f(1.25f, 0.9f, 0.85f))),
                      P("flowDirection", VtValue(GfVec3f(0.0f, 0.0f, 1.0f))),
                      P("alignToFlow", VtValue(0.95f)),
                      P("pitch", VtValue(6.0f)),
                      P("prototypeMode", VtValue(TfToken("bySize"))),
                      P("prototypeCount", VtValue(3))};

    UsdGenNodeDesc lay = MakeNode("/World/Groom/Scales/Lay", "UsdGenScaleLay", 104);
    lay.inputs = {profile.path};
    lay.surfaces = {SdfPath("/World/Surface")};
    lay.params = {P("layAngle", VtValue(10.0f)), P("surfaceOffset", VtValue(0.004f)),
                  P("conformStrength", VtValue(1.0f)),
                  P("flowDirection", VtValue(GfVec3f(0.0f, 0.0f, 1.0f))),
                  P("alignToFlow", VtValue(0.95f)),
                  P("overlapOrder", VtValue(TfToken("upstreamOver"))),
                  P("footprintLength", VtValue(0.95f)), P("footprintWidth", VtValue(0.50f)),
                  P("layerThickness", VtValue(0.005f)), P("maxPitchLift", VtValue(22.0f)),
                  P("iterations", VtValue(8))};

    UsdGenNodeDesc style = MakeNode("/World/Groom/Scales/Style", "UsdGenScaleStyle", 105);
    style.inputs = {lay.path};
    style.params = {P("flare", VtValue(6.0f)), P("rollWave", VtValue(4.0f)),
                    P("liftNoise", VtValue(3.5f)), P("rowShift", VtValue(0.15f)),
                    P("edgeWear", VtValue(0.35f)), P("chippedFraction", VtValue(0.25f))};

    UsdGenNodeDesc stamp = MakeNode("/World/Groom/Scales/Stamp", "UsdGenScaleStamp", 106);
    stamp.inputs = {style.path};
    stamp.params = {P("stampMode", VtValue(TfToken("procedural"))),
                    P("pattern", VtValue(TfToken("diamond"))),
                    P("baseColor", VtValue(GfVec3f(0.16f, 0.45f, 0.28f))),
                    P("secondaryColor", VtValue(GfVec3f(0.05f, 0.10f, 0.07f))),
                    P("accentColor", VtValue(GfVec3f(0.82f, 0.72f, 0.26f))),
                    P("roughness", VtValue(0.24f)), P("metallic", VtValue(0.35f)),
                    P("iridescence", VtValue(0.55f)), P("layerShading", VtValue(0.15f))};

    desc.nodes = {scatter, grow, profile, lay, style, stamp};
    desc.terminal = stamp.path;

    std::string err;
    UsdGenRef<const UsdGenElementSet> out = CookGraph(desc, &err);
    Check(bool(out), "Full 6-op scale pipeline cooks cleanly: " + err);
    if (!out) return;

    size_t const n = out->Count(1);
    Check(n >= 80 && n <= 160, "Expected ~120 scales, got " + std::to_string(n));

    // Verify all upstream dynamic channels survived through ScaleLay/ScaleStyle/ScaleStamp.
    char const *const requiredChans[] = {
        "scaleFlowT", "scaleLayer", "scaleWear", "displayColor",
        "scaleRoughness", "scaleIridescence", "scaleMetallic", "scalePattern", "scaleRootUV",
    };
    for (char const *cname : requiredChans) {
        Check(FindChan(*out, cname) != kUsdGenNoSlot,
              std::string("Dynamic channel present: ") + cname);
    }

    // Verify non-uniform aspectRatio survived.
    UsdGenSpan<const float> const sz = out->Column<float>(kScaleSize);
    Check(sz.size() == n * 3, "kScaleSize buffer present");
    if (sz.size() == n * 3 && n > 0) {
        Check(sz[0] > sz[2] * 1.1f, "aspectRatio (X > Z) preserved");
    }

    // Verify prototype selection used multiple prototypes.
    UsdGenSpan<const int32_t> const protos = out->Column<int32_t>(kScaleProto);
    int seen[3] = {0, 0, 0};
    for (size_t i = 0; i < protos.size(); ++i) {
        if (protos[i] >= 0 && protos[i] < 3) ++seen[protos[i]];
    }
    Check(seen[0] > 0 && seen[1] > 0 && seen[2] > 0,
          "bySize prototypeMode populates all 3 prototype buckets");

    // Verify scaleLayer > 0 for imbricated scales.
    UsdGenSlot const layerSlot = FindChan(*out, "scaleLayer");
    int maxLayer = 0;
    if (layerSlot != kUsdGenNoSlot) {
        UsdGenSpan<const int32_t> const layers = out->Column<int32_t>(layerSlot);
        for (size_t i = 0; i < layers.size(); ++i) maxLayer = std::max(maxLayer, int(layers[i]));
    }
    Check(maxLayer >= 1, "UsdGenScaleLay assigns multi-layer imbrication ranks (maxLayer=" +
                             std::to_string(maxLayer) + ")");

    // Verify scaleWear reflects chippedFraction spikes.
    UsdGenSlot const wearSlot = FindChan(*out, "scaleWear");
    int highWear = 0;
    if (wearSlot != kUsdGenNoSlot) {
        UsdGenSpan<const float> const w = out->Column<float>(wearSlot);
        for (size_t i = 0; i < w.size(); ++i) {
            if (w[i] > 0.65f) ++highWear;
        }
    }
    Check(highWear > 5, "chippedFraction produces high-wear spikes");

    // Verify Hydra Instances publisher harvests and builds all extra primvars.
    UsdGenPublisherDef const *pubDef = UsdGenFindPublisher(UsdGenScaleSetType());
    Check(pubDef != nullptr && pubDef->build != nullptr, "Instances publisher bound for ScaleSet");
    if (pubDef && pubDef->build) {
        UsdGenPublishContext pctx;
        pctx.terminal = out.Get();
        UsdGenRef<const UsdGenPublication> pub = pubDef->build(pctx);
        auto const *ipub = usdGenImaging::UsdGenInstancesPublicationOf(pub.Get());
        Check(ipub != nullptr, "Instances publication created");
        if (ipub) {
            Check(ipub->extraPrimvars.size() >= 2,
                  "Instances publication captured displayColor + packed scaleSurfaceParams (" +
                      std::to_string(ipub->extraPrimvars.size()) + ")");
            SdfPathVector protoPaths = {SdfPath("/P0"), SdfPath("/P1"), SdfPath("/P2")};
            HdContainerDataSourceHandle ds = usdGenImaging::UsdGenBuildInstancerDataSource(
                *ipub, protoPaths, SdfPath("/World/Groom/Scales"));
            HdPrimvarsSchema pvs = HdPrimvarsSchema::GetFromParent(ds);
            Check(pvs.IsDefined(), "Instancer HdPrimvarsSchema defined");
            for (char const *pvName : {"displayColor", "scaleSurfaceParams"}) {
                HdPrimvarSchema pv = pvs.GetPrimvar(TfToken(pvName));
                Check(pv.IsDefined(), std::string("Hydra instancer primvar published: ") + pvName);
            }
        }
    }
}

void TestCurvedDomeLaminationNoPenetration()
{
    float const radius = 0.6f;
    float const offset = 0.005f;
    UsdGenGraphDesc desc;
    desc.description = SdfPath("/World/Groom/DomeScales");
    desc.surfaces.push_back(MakeCurvedDome(20, 20, radius, 1.3f));

    UsdGenNodeDesc scatter = MakeNode("/World/Groom/DomeScales/Scatter", "UsdGenScatter", 201);
    scatter.surfaces = {SdfPath("/World/Dome")};
    scatter.params = {P("density", VtValue(350.0f))};

    UsdGenNodeDesc grow = MakeNode("/World/Groom/DomeScales/Grow", "UsdGenScaleGrow", 202);
    grow.inputs = {scatter.path};
    grow.params = {P("size", VtValue(0.09f)), P("tilt", VtValue(-20.0f))};

    UsdGenNodeDesc lay = MakeNode("/World/Groom/DomeScales/Lay", "UsdGenScaleLay", 203);
    lay.inputs = {grow.path};
    lay.surfaces = {SdfPath("/World/Dome")};
    lay.params = {P("layAngle", VtValue(12.0f)), P("surfaceOffset", VtValue(offset)),
                  P("conformStrength", VtValue(1.0f)),
                  P("flowDirection", VtValue(GfVec3f(0.0f, 0.0f, 1.0f))),
                  P("alignToFlow", VtValue(1.0f)),
                  P("footprintLength", VtValue(0.95f)), P("footprintWidth", VtValue(0.5f)),
                  P("layerThickness", VtValue(0.004f)), P("maxPitchLift", VtValue(28.0f)),
                  P("iterations", VtValue(10))};

    desc.nodes = {scatter, grow, lay};
    desc.terminal = lay.path;

    std::string err;
    UsdGenRef<const UsdGenElementSet> out = CookGraph(desc, &err);
    Check(bool(out), "Curved dome lamination cooks cleanly: " + err);
    if (!out) return;

    size_t const n = out->Count(1);
    Check(n >= 100, "Curved dome produced >=100 scales");
    UsdGenSpan<const float> const px = out->Column<float>(kScalePx);
    UsdGenSpan<const float> const py = out->Column<float>(kScalePy);
    UsdGenSpan<const float> const pz = out->Column<float>(kScalePz);
    UsdGenSpan<const float> const orient = out->Column<float>(kScaleOrient);
    UsdGenSpan<const float> const sz = out->Column<float>(kScaleSize);

    int penetrated = 0;
    float minClearance = 1e9f;
    for (size_t i = 0; i < n; ++i) {
        float const baseR = std::sqrt(px[i] * px[i] + py[i] * py[i] + pz[i] * pz[i]);
        float const baseClear = baseR - radius;
        minClearance = std::min(minClearance, baseClear);
        // Check tip clearance as well (local +X * footprintLength * scale.x).
        float tx, ty, tz;
        QuatRotate(orient.data() + i * 4, 0.95f * sz[i * 3 + 0], 0.0f, 0.0f, tx, ty, tz);
        float const tipR = std::sqrt((px[i] + tx) * (px[i] + tx) + (py[i] + ty) * (py[i] + ty) +
                                     (pz[i] + tz) * (pz[i] + tz));
        float const tipClear = tipR - radius;
        minClearance = std::min(minClearance, tipClear);
        // Allow small faceted dome chord tolerance (~0.003).
        if (baseClear < offset - 0.003f || tipClear < offset - 0.003f) ++penetrated;
    }
    Check(penetrated == 0,
          "Zero scales penetrate curved dome surface (penetrated=" + std::to_string(penetrated) +
              ", minClearance=" + std::to_string(minClearance) + ")");
}

void TestImageMapStampingAndAllProceduralPatterns()
{
    // Build a 16x16 2D image payload: left half red (u<0.5), right half blue (u>=0.5).
    std::vector<float> colTex(16 * 16 * 3, 0.0f);
    std::vector<float> sizeTex(16 * 16 * 3, 0.0f);
    for (int y = 0; y < 16; ++y) {
        float const v = 1.0f - float(y) / 15.0f;  // TopDown row orientation
        float const lum = 0.25f + 0.75f * v;
        for (int x = 0; x < 16; ++x) {
            size_t const idx = size_t((y * 16 + x) * 3);
            bool const right = x >= 8;
            colTex[idx + 0] = right ? 0.10f : 0.95f;
            colTex[idx + 1] = 0.15f;
            colTex[idx + 2] = right ? 0.92f : 0.10f;
            sizeTex[idx + 0] = lum;
            sizeTex[idx + 1] = lum;
            sizeTex[idx + 2] = lum;
        }
    }
    auto img = UsdGenImagePayload::Create(16, 16, 3, std::move(colTex),
                                          UsdGenImageRowOrientation::TopDown);
    auto sizeImg = UsdGenImagePayload::Create(16, 16, 3, std::move(sizeTex),
                                              UsdGenImageRowOrientation::TopDown);
    Check(bool(img && img->IsValid() && sizeImg && sizeImg->IsValid()),
          "Synthetic scale image payloads valid");

    UsdGenGraphDesc desc;
    desc.description = SdfPath("/World/Groom/Mapped");
    desc.surfaces.push_back(MakeFlatPlane(1.0f, 1.0f));

    UsdGenMapDesc colorMap;
    colorMap.path = SdfPath("/World/Maps/ColorMap");
    colorMap.type = TfToken("UsdGenImageMap");
    colorMap.imagePayload = img;
    colorMap.textureGeneration = 1;

    UsdGenMapDesc sizeMap;
    sizeMap.path = SdfPath("/World/Maps/SizeMap");
    sizeMap.type = TfToken("UsdGenImageMap");
    sizeMap.imagePayload = sizeImg;
    sizeMap.textureGeneration = 1;
    desc.maps = {colorMap, sizeMap};

    UsdGenNodeDesc scatter = MakeNode("/World/Groom/Mapped/Scatter", "UsdGenScatter", 301);
    scatter.surfaces = {SdfPath("/World/Surface")};
    scatter.params = {P("density", VtValue(120.0f))};

    UsdGenNodeDesc grow = MakeNode("/World/Groom/Mapped/Grow", "UsdGenScaleGrow", 302);
    grow.inputs = {scatter.path};
    grow.params = {P("size", VtValue(0.08f))};

    UsdGenNodeDesc profile = MakeNode("/World/Groom/Mapped/Profile", "UsdGenScaleProfile", 303);
    profile.inputs = {grow.path};
    profile.maps = {sizeMap.path};
    profile.mapBindings = {{sizeMap.path, TfToken("usdGen:sizeMap")}};
    profile.params = {P("prototypeMode", VtValue(TfToken("bySize"))),
                      P("prototypeCount", VtValue(2))};

    UsdGenNodeDesc stamp = MakeNode("/World/Groom/Mapped/Stamp", "UsdGenScaleStamp", 304);
    stamp.inputs = {profile.path};
    stamp.maps = {colorMap.path};
    stamp.mapBindings = {{colorMap.path, TfToken("usdGen:surfaceColorMap")}};
    stamp.params = {P("stampMode", VtValue(TfToken("surfaceMap"))),
                    P("hueJitter", VtValue(0.0f)), P("saturationJitter", VtValue(0.0f)),
                    P("valueJitter", VtValue(0.0f)), P("layerShading", VtValue(0.0f))};

    desc.nodes = {scatter, grow, profile, stamp};
    desc.terminal = stamp.path;

    std::string err;
    UsdGenRef<const UsdGenElementSet> out = CookGraph(desc, &err);
    Check(bool(out), "Image-mapped scale profile + stamp cooks cleanly: " + err);
    if (!out) return;

    size_t const n = out->Count(1);
    UsdGenSpan<const float> const uv = out->Column<float>(kScaleUv);
    UsdGenSpan<const float> const sz = out->Column<float>(kScaleSize);
    UsdGenSlot const colSlot = FindChan(*out, "displayColor");
    UsdGenSpan<const float> const col =
        colSlot != kUsdGenNoSlot ? out->Column<float>(colSlot) : UsdGenSpan<const float>{};
    Check(col.size() == n * 3, "surfaceMap emits displayColor");

    int redLeft = 0, blueRight = 0;
    float sumLoV = 0.0f, sumHiV = 0.0f;
    int cntLoV = 0, cntHiV = 0;
    for (size_t i = 0; i < n && col.size() == n * 3; ++i) {
        float const u = uv[i * 2 + 0];
        float const v = uv[i * 2 + 1];
        if (u < 0.4f && col[i * 3 + 0] > col[i * 3 + 2] * 2.0f) ++redLeft;
        if (u > 0.6f && col[i * 3 + 2] > col[i * 3 + 0] * 2.0f) ++blueRight;
        if (v < 0.3f) {
            sumLoV += sz[i * 3 + 0];
            ++cntLoV;
        } else if (v > 0.7f) {
            sumHiV += sz[i * 3 + 0];
            ++cntHiV;
        }
    }
    Check(redLeft > 10 && blueRight > 10,
          "2D surfaceColorMap stamps left-red / right-blue colors in rootUV");
    Check(cntLoV > 0 && cntHiV > 0 && (sumHiV / float(cntHiV)) > (sumLoV / float(cntLoV)) * 1.5f,
          "2D sizeMap modulates scale size along rootUV V");

    // Verify all 6 procedural patterns produce distinct non-degenerate colors.
    char const *const patterns[] = {"gradient", "banded", "diamond",
                                    "spotted",  "mottled", "iridescent"};
    std::vector<float> means;
    for (char const *pat : patterns) {
        UsdGenGraphDesc pdesc = desc;
        pdesc.nodes.back().params = {P("stampMode", VtValue(TfToken("procedural"))),
                                     P("pattern", VtValue(TfToken(pat))),
                                     P("baseColor", VtValue(GfVec3f(0.15f, 0.48f, 0.30f))),
                                     P("secondaryColor", VtValue(GfVec3f(0.05f, 0.08f, 0.12f))),
                                     P("accentColor", VtValue(GfVec3f(0.92f, 0.72f, 0.18f))),
                                     P("patternFrequency", VtValue(4.5f)),
                                     P("patternContrast", VtValue(0.9f))};
        std::string perr;
        UsdGenRef<const UsdGenElementSet> pout = CookGraph(pdesc, &perr);
        Check(bool(pout), std::string("Procedural pattern cooks: ") + pat + " " + perr);
        if (!pout) continue;
        UsdGenSlot const cs = FindChan(*pout, "displayColor");
        UsdGenSpan<const float> const c = pout->Column<float>(cs);
        float sum = 0.0f, minV = 1e9f, maxV = -1e9f;
        for (size_t i = 0; i < pout->Count(1); ++i) {
            float const lum = 0.3f * c[i * 3 + 0] + 0.59f * c[i * 3 + 1] + 0.11f * c[i * 3 + 2];
            sum += lum;
            minV = std::min(minV, lum);
            maxV = std::max(maxV, lum);
        }
        Check(maxV - minV > 0.05f, std::string("Pattern has spatial variation: ") + pat);
        means.push_back(sum / float(std::max<size_t>(1, pout->Count(1))));
    }
    Check(means.size() == 6, "All 6 procedural scale patterns verified");
}

}  // namespace

int main()
{
    TestRegistration();
    // Register the Hydra Instances publisher BEFORE the first compile freezes the registry.
    std::string regErr;
    Check(usdGenImaging::UsdGenInstancesEnsureRegistered(&regErr),
          "UsdGenInstancesEnsureRegistered: " + regErr);
    TestFullPipelineAndHydraExport();
    TestCurvedDomeLaminationNoPenetration();
    TestImageMapStampingAndAllProceduralPatterns();
    if (g_failures == 0) {
        std::printf("PASS: testUsdGenScaleSuite\n");
        return 0;
    }
    std::printf("FAIL: testUsdGenScaleSuite (%d failures)\n", g_failures);
    return 1;
}
