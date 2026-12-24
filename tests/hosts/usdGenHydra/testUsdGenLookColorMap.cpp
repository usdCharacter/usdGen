// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGen:look:colorMap — a map read at every strand root and multiplied into
// the look, through the real UsdImaging chain and the groom scene index.
//
// The scalp's st is faceVarying, one island per face, so a strand's colour is
// right only if the map is read at that strand's own corner uvs. The texture
// holds its own uv (red = u, green = v, blue constant), which makes every
// strand's expected colour a function of the st its tile publishes.
//
//   * the map colours the strands, root and tip, and multiplies an authored
//     rootColor/tipColor or the two ends of a colour ramp;
//   * filter, wrap, colorSpace, scale and default do what the schema says;
//   * a UsdGenPaintMap and a UsdGenPtexMap work too, as greys here;
//   * "shader" mode and bakeTarget "none" bake nothing;
//   * a map edit recolours without moving a strand, a missing texture is not a
//     missing groom, and a value preview still wins;
//   * strands keep their colours when a deformer moves them;
//   * imported strands read the map where they stand on the scalp.
#include "utils/pxrInterop.h"
#include "usdGenTestUtils/hydraPublishers.h"
#include "usdGenImaging/groomSceneIndexPlugin.h"

#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/imaging/hd/dataSource.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/sdf/types.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/editContext.h"
#include "pxr/usd/usd/prim.h"
#include "pxr/usd/usd/relationship.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usdImaging/usdImaging/sceneIndices.h"
#include "pxr/usdImaging/usdImaging/stageSceneIndex.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int g_failures = 0;
void Check(bool ok, std::string const &what)
{
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
    else std::printf("ok: %s\n", what.c_str());
}

SdfPath const kDescription("/Groom/Fur");
SdfPath const kMap("/Groom/Fur/Maps/tint");
SdfPath const kPaint("/Groom/Fur/Maps/paint");
constexpr float kBlue = 128.0f / 255.0f;

char const *kFixture = R"USDA(#usda 1.0
def Mesh "Scalp"
{
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [4, 4, 4, 4]
    int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7]
    point3f[] points = [(-1, 0, -1), (0, 0, -1), (1, 0, -1), (-1, 0, 0), (0, 0, 0), (1, 0, 0), (-1, 0, 1), (0, 0, 1), (1, 0, 1)]
    texCoord2f[] primvars:st = [
        (0.55, 0.55), (0.95, 0.55), (0.95, 0.95), (0.55, 0.95),
        (0.05, 0.55), (0.45, 0.55), (0.45, 0.95), (0.05, 0.95),
        (0.55, 0.05), (0.95, 0.05), (0.95, 0.45), (0.55, 0.45),
        (0.05, 0.05), (0.45, 0.05), (0.45, 0.45), (0.05, 0.45)] (
        interpolation = "faceVarying"
    )
    # The u of each corner, so a painted tint reads the strand's st[0].
    float[] primvars:usdGen:paint:tint = [
        0.55, 0.95, 0.95, 0.55, 0.05, 0.45, 0.45, 0.05,
        0.55, 0.95, 0.95, 0.55, 0.05, 0.45, 0.45, 0.05] (
        interpolation = "faceVarying"
    )
}

def Scope "Groom"
{
    def UsdGenDescription "Fur" (
        prepend apiSchemas = ["UsdGenLookAPI"]
    )
    {
        rel usdGen:surface = </Scalp>
        rel usdGen:look:colorMap = </Groom/Fur/Maps/tint>

        def Scope "Ops"
        {
            def UsdGenGrow "grow"
            {
                float usdGen:length = 0.25
                int usdGen:segments = 3
            }

            def UsdGenScatter "scatter"
            {
                float usdGen:density = 120
                int usdGen:seed = 41
            }
        }

        def Scope "Maps"
        {
            def UsdGenImageMap "tint"
            {
            }

            def UsdGenPaintMap "paint"
            {
                rel usdGen:paint:surface = </Scalp>
                token usdGen:paint:primvar = "usdGen:paint:tint"
            }
        }
    }
}
)USDA";

/// An uncompressed 256 x 256 TGA holding its own uv: red = u, green = v.
std::string WriteTexture(std::filesystem::path const &path)
{
    std::vector<unsigned char> bytes{0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 24, 0};
    for (int y = 0; y < 256; ++y)        // the first row is the bottom one
        for (int x = 0; x < 256; ++x) {
            bytes.push_back(128);
            bytes.push_back(static_cast<unsigned char>(y));
            bytes.push_back(static_cast<unsigned char>(x));
        }
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<char const *>(bytes.data()), std::streamsize(bytes.size()));
    return path.generic_string();
}

struct Scene {
    UsdStageRefPtr stage;
    UsdImagingSceneIndices indices;
    HdSceneIndexBaseRefPtr groom;
    UsdGenGroomSceneIndex *owner = nullptr;

    void Settle()
    {
        indices.stageSceneIndex->ApplyPendingUpdates();
        owner->Synchronize();
    }
    template <class T>
    void Set(SdfPath const &prim, char const *attribute, T const &value)
    {
        UsdAttribute const attr = stage->GetPrimAtPath(prim).GetAttribute(TfToken(attribute));
        Check(attr && attr.Set(value), std::string("authors ") + attribute);
    }
    void Look(char const *attribute, GfVec3f const &color)
    {
        Set(kDescription, attribute, color);
    }
    void ColorMap(SdfPath const &map)
    {
        stage->GetPrimAtPath(kDescription)
            .GetRelationship(TfToken("usdGen:look:colorMap")).SetTargets({map});
    }
};

Scene Open(UsdStageRefPtr const &stage)
{
    Scene out;
    out.stage = stage;
    UsdImagingCreateSceneIndicesInfo info;
    info.stage = stage;
    out.indices = UsdImagingCreateSceneIndices(info);
    out.groom = UsdGenGroomSceneIndex::New(out.indices.finalSceneIndex);
    out.owner = dynamic_cast<UsdGenGroomSceneIndex *>(out.groom.operator->());
    return out;
}

/// What the tiles publish per strand, in tile order.
struct Strands {
    size_t count = 0;
    std::vector<GfVec3f> points;
    std::vector<GfVec2f> st;
    std::vector<GfVec3f> color, tip;
    bool uniformTip = false;   // hairTipColor is one value per strand
};

Strands Read(Scene const &scene, SdfPath const &description = kDescription)
{
    Strands out;
    SdfPathVector tiles = scene.groom->GetChildPrimPaths(
        description.AppendChild(TfToken("__usdGenRender")));
    std::sort(tiles.begin(), tiles.end());
    for (SdfPath const &tile : tiles) {
        if (tile.GetName().rfind("tile_", 0) != 0) continue;
        HdSceneIndexPrim const prim = scene.groom->GetPrim(tile);
        auto value = [&](HdDataSourceLocator const &at) {
            auto sampled = HdSampledDataSource::Cast(HdContainerDataSource::Get(prim.dataSource, at));
            return sampled ? sampled->GetValue(0.0f) : VtValue();
        };
        auto primvar = [&](char const *name) {
            return value(HdDataSourceLocator(TfToken("primvars"), TfToken(name),
                                             TfToken("primvarValue")));
        };
        size_t const curves = value(HdDataSourceLocator(
            TfToken("basisCurves"), TfToken("topology"), TfToken("curveVertexCounts")))
            .GetWithDefault(VtIntArray()).size();
        out.count += curves;
        for (GfVec3f const &p : primvar("points").GetWithDefault(VtVec3fArray())) out.points.push_back(p);
        for (GfVec2f const &p : primvar("st").GetWithDefault(VtVec2fArray())) out.st.push_back(p);
        for (GfVec3f const &c : primvar("displayColor").GetWithDefault(VtVec3fArray())) out.color.push_back(c);
        VtVec3fArray const tips = primvar("hairTipColor").GetWithDefault(VtVec3fArray());
        TfToken const interpolation = value(HdDataSourceLocator(
            TfToken("primvars"), TfToken("hairTipColor"), TfToken("interpolation")))
            .GetWithDefault(TfToken());
        out.uniformTip = interpolation == TfToken("uniform") && tips.size() == curves;
        for (size_t c = 0; c < curves && !tips.empty(); ++c)
            out.tip.push_back(tips[tips.size() == curves ? c : 0]);
    }
    return out;
}

bool Near(GfVec3f const &a, GfVec3f const &b, float tolerance = 3e-3f)
{
    return std::fabs(a[0] - b[0]) <= tolerance && std::fabs(a[1] - b[1]) <= tolerance &&
        std::fabs(a[2] - b[2]) <= tolerance;
}

GfVec3f Times(GfVec3f const &a, GfVec3f const &b)
{
    return GfVec3f(a[0] * b[0], a[1] * b[1], a[2] * b[2]);
}

/// Every strand's root colour is root * tint(st) and its tip tip * tint(st).
void Expect(Strands const &strands, GfVec3f const &root, GfVec3f const &tip,
            std::function<GfVec3f(GfVec2f const &)> const &tint, std::string const &what)
{
    size_t const n = strands.count;
    bool const sized = n > 100 && strands.st.size() == n && strands.color.size() == n &&
        strands.tip.size() == n && strands.uniformTip;
    size_t wrong = 0;
    for (size_t i = 0; sized && i < n; ++i) {
        GfVec3f const map = tint(strands.st[i]);
        wrong += !Near(strands.color[i], Times(root, map)) || !Near(strands.tip[i], Times(tip, map));
    }
    Check(sized && wrong == 0, what + " (" + std::to_string(sized ? wrong : n) + " of " +
        std::to_string(n) + " strands wrong" +
        (strands.color.empty() ? std::string() : ", first " + TfStringify(strands.color.front())) + ")");
}

/// Every strand carries one constant root and tip colour.
void ExpectPlain(Strands const &strands, GfVec3f const &root, GfVec3f const &tip,
                 std::string const &what)
{
    bool ok = strands.count > 100 && strands.color.size() == strands.count &&
        strands.tip.size() == strands.count && !strands.uniformTip;
    for (GfVec3f const &c : strands.color) ok = ok && Near(c, root);
    for (GfVec3f const &c : strands.tip) ok = ok && Near(c, tip);
    Check(ok, what);
}

float Linear(float srgb)
{
    return srgb <= 0.04045f ? srgb / 12.92f : std::pow((srgb + 0.055f) / 1.055f, 2.4f);
}

GfVec3f const kWhite(1.0f), kRoot(0.8f, 0.4f, 0.2f), kTip(0.5f, 0.9f, 0.6f);
GfVec3f Tint(GfVec2f const &st) { return GfVec3f(st[0], st[1], kBlue); }

UsdStageRefPtr MakeStage(std::string const &texture)
{
    UsdStageRefPtr const stage = UsdStage::CreateInMemory("lookColorMap.usda");
    Check(stage->GetRootLayer()->ImportFromString(kFixture), "the fixture parses");
    stage->GetAttributeAtPath(kMap.AppendProperty(TfToken("usdGen:map:file")))
        .Set(SdfAssetPath(texture));
    return stage;
}

void CheckImage(std::filesystem::path const &folder)
{
    std::string const texture = WriteTexture(folder / "uv.tga");
    UsdStageRefPtr const stage = MakeStage(texture);
    Scene scene = Open(stage);
    if (!scene.owner) { Check(false, "the groom scene index opens"); return; }
    scene.Settle();

    Strands const first = Read(scene);
    Expect(first, kWhite, kWhite, Tint, "with no other look the map is the strand's colour");
    std::set<std::pair<float, float>> distinct;
    for (GfVec3f const &c : first.color) distinct.emplace(c[0], c[1]);
    Check(distinct.size() > first.count / 2, "the map varies from strand to strand");

    scene.Look("usdGen:look:rootColor", kRoot);
    scene.Look("usdGen:look:tipColor", kTip);
    scene.Settle();
    Strands const authored = Read(scene);
    Expect(authored, kRoot, kTip, Tint, "the map multiplies the authored root and tip colours");
    Check(authored.points == first.points, "a look edit moves no strand");

    // The map's own controls.
    auto const linear = [](GfVec2f const &st) {
        return GfVec3f(Linear(st[0]), Linear(st[1]), Linear(kBlue)); };
    scene.Set(kMap, "usdGen:map:colorSpace", TfToken("sRGB"));
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, linear, "colorSpace sRGB is decoded to linear");
    scene.Set(kMap, "usdGen:map:colorSpace", TfToken("raw"));
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, Tint, "colorSpace raw is not");
    scene.Set(kMap, "usdGen:map:colorSpace", TfToken("auto"));
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, linear, "colorSpace auto decodes an 8-bit colour file");
    scene.Set(kMap, "usdGen:map:colorSpace", TfToken("raw"));
    scene.Set(kMap, "usdGen:map:scale", 2.0f);
    scene.Set(kMap, "usdGen:map:offset", 0.1f);
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, [](GfVec2f const &st) {
        return GfVec3f(std::min(1.0f, 2.0f * st[0] + 0.1f), std::min(1.0f, 2.0f * st[1] + 0.1f), 1.0f); },
        "scale and offset apply, and the default clamp ends at one");
    scene.Set(kMap, "usdGen:map:clamp", GfVec2f(0.0f, 0.0f));
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, [](GfVec2f const &st) {
        return GfVec3f(2.0f * st[0] + 0.1f, 2.0f * st[1] + 0.1f, 2.0f * kBlue + 0.1f); },
        "an empty clamp interval is no clamp");
    scene.Set(kMap, "usdGen:map:clamp", GfVec2f(0.0f, 1.0f));
    scene.Set(kMap, "usdGen:map:scale", 1.0f);
    scene.Set(kMap, "usdGen:map:offset", 0.0f);
    scene.Set(kMap, "usdGen:map:filter", TfToken("nearest"));
    scene.Settle();
    Strands const nearest = Read(scene);
    size_t texels = 0;
    for (GfVec3f const &c : nearest.color) {
        float const x = c[0] / kRoot[0] * 255.0f, y = c[1] / kRoot[1] * 255.0f;
        texels += std::fabs(x - std::round(x)) < 1e-3f && std::fabs(y - std::round(y)) < 1e-3f;
    }
    Check(nearest.count && texels == nearest.count, "filter nearest reads whole texels");
    Expect(nearest, kRoot, kTip, Tint, "the nearest ones");
    scene.Set(kMap, "usdGen:map:filter", TfToken("bilinear"));

    // The two ends of a colour ramp are what a tile bakes and its tip carries.
    GfVec3f const start(0.9f, 0.1f, 0.3f), middle(0.0f), end(0.2f, 0.7f, 0.4f);
    scene.Set(kDescription, "usdGen:look:colorRamp:colors", VtVec3fArray{start, middle, end});
    scene.Set(kDescription, "usdGen:look:colorRamp:positions", VtFloatArray{0.0f, 0.5f, 1.0f});
    scene.Settle();
    Expect(Read(scene), start, end, Tint, "the map multiplies the ends of a colour ramp");
    scene.Set(kDescription, "usdGen:look:colorMapMode", TfToken("shader"));
    scene.Settle();
    ExpectPlain(Read(scene), start, end, "a colour ramp bakes its first stop, and shader mode no map");
    scene.Set(kDescription, "usdGen:look:colorMapMode", TfToken("bake"));
    scene.Set(kDescription, "usdGen:look:colorRamp:colors", VtVec3fArray());
    scene.Set(kDescription, "usdGen:look:colorRamp:positions", VtFloatArray());

    scene.Set(kDescription, "usdGen:look:bakeTarget", TfToken("none"));
    scene.Settle();
    Strands const none = Read(scene);
    Check(none.count == first.count && none.color.empty() && !none.uniformTip,
          "bakeTarget none bakes no colour");
    scene.Set(kDescription, "usdGen:look:bakeTarget", TfToken("displayColor"));

    // A painted tint: one value per strand, so a grey.
    scene.ColorMap(kPaint);
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, [](GfVec2f const &st) { return GfVec3f(st[0]); },
           "a UsdGenPaintMap tints by its painted value");
    stage->GetPrimAtPath(SdfPath("/Scalp")).GetAttribute(TfToken("primvars:usdGen:paint:tint"))
        .Set(VtFloatArray(16, 0.25f));
    scene.Settle();
    Strands const repainted = Read(scene);
    Expect(repainted, kRoot, kTip, [](GfVec2f const &) { return GfVec3f(0.25f); },
           "a repaint recolours the strands");
    Check(repainted.points == first.points, "and moves none of them");

    UsdRelationship const painted =
        stage->GetPrimAtPath(kPaint).GetRelationship(TfToken("usdGen:paint:surface"));
    painted.ClearTargets(true);
    scene.Settle();
    Strands const unpainted = Read(scene);
    Expect(unpainted, kRoot, kTip, [](GfVec2f const &) { return GfVec3f(0.0f); },
           "a paint map that names no surface reads usdGen:map:default");
    Check(unpainted.points == first.points, "without failing the cook");
    painted.SetTargets({SdfPath("/Scalp")});

    // The preview shows exactly what it previews, whatever the look.
    scene.ColorMap(kMap);
    UsdPrim const description = stage->GetPrimAtPath(kDescription);
    description.GetRelationship(TfToken("usdGen:preview:source")).SetTargets({kMap});
    scene.Set(kDescription, "usdGen:preview:colorMap", TfToken("rgb"));
    scene.Settle();
    Strands const previewed = Read(scene);
    size_t wrong = 0;
    for (size_t i = 0; i < previewed.color.size() && i < previewed.st.size(); ++i)
        wrong += !Near(previewed.color[i], Tint(previewed.st[i]));
    Check(previewed.color.size() == previewed.count && previewed.count && wrong == 0,
          "a UsdGenImageMap can be previewed, and the preview wins over the look");
    description.GetRelationship(TfToken("usdGen:preview:source")).ClearTargets(true);
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, Tint, "clearing the preview brings the mapped look back");

    // A texture that is not there: every strand reads usdGen:map:default.
    scene.Set(kMap, "usdGen:map:default", 0.5f);
    scene.Set(kMap, "usdGen:map:file", SdfAssetPath((folder / "missing.tga").generic_string()));
    scene.Settle();
    Strands const missing = Read(scene);
    Expect(missing, kRoot, kTip, [](GfVec2f const &) { return GfVec3f(0.5f); },
           "a missing texture reads usdGen:map:default");
    Check(missing.points == first.points, "and the groom still cooks");
    scene.Set(kMap, "usdGen:map:file", SdfAssetPath(texture));
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, Tint, "the texture is picked up when it comes back");

    // An unwrapped scalp has no uv island outside [0, 1]; a repeated one does.
    VtVec2fArray st;
    UsdAttribute const uvs = stage->GetPrimAtPath(SdfPath("/Scalp")).GetAttribute(TfToken("primvars:st"));
    uvs.Get(&st);
    for (GfVec2f &uv : st) uv[0] += 1.0f;
    uvs.Set(st);
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, [](GfVec2f const &uv) { return GfVec3f(1.0f, uv[1], kBlue); },
           "wrap clamp holds the edge texel");
    scene.Set(kMap, "usdGen:map:wrap", TfToken("repeat"));
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, [](GfVec2f const &uv) { return GfVec3f(uv[0] - 1.0f, uv[1], kBlue); },
           "wrap repeat starts over");
}

/// A deformer carries the strands along with a moving scalp: only their points
/// are published again, and each keeps its colour.
void CheckMotion(std::string const &texture)
{
    UsdStageRefPtr const stage = MakeStage(texture);
    UsdPrim const scalp = stage->GetPrimAtPath(SdfPath("/Scalp"));
    scalp.ApplyAPI(TfToken("UsdGenRestAPI"));
    UsdAttribute const attr = scalp.GetAttribute(TfToken("points"));
    VtVec3fArray points;
    attr.Get(&points);
    points[1][1] = 0.2f;   // a deformer needs a scalp that is not flat
    points[4][1] = 0.4f;
    attr.Set(points);
    attr.Set(points, UsdTimeCode(0.0));
    for (GfVec3f &p : points) p = GfVec3f(1.5f * p[0], p[1] + 0.3f * p[0] * p[0], p[2] - 2.0f);
    attr.Set(points, UsdTimeCode(1.0));
    SdfPath const ops = kDescription.AppendChild(TfToken("Ops"));
    stage->DefinePrim(ops.AppendChild(TfToken("deform")), TfToken("UsdGenDeform"));
    // The first child of Ops runs last.
    stage->GetPrimAtPath(ops).SetChildrenReorder(
        {TfToken("deform"), TfToken("grow"), TfToken("scatter")});
    Scene scene = Open(stage);
    if (!scene.owner) { Check(false, "the deforming groom opens"); return; }
    scene.Settle();
    Strands const rest = Read(scene);
    Expect(rest, kWhite, kWhite, Tint, "a deforming groom is coloured at rest");
    for (double const frame : {1.0, 0.0, 1.0}) {
        scene.indices.stageSceneIndex->SetTime(UsdTimeCode(frame));
        scene.Settle();
        Strands const posed = Read(scene);
        Check(posed.count == rest.count && (posed.points != rest.points) == (frame == 1.0),
              "the strands follow the scalp at frame " + TfStringify(frame));
        Expect(posed, kWhite, kWhite, Tint, "and keep their colours");
    }
    scene.Look("usdGen:look:rootColor", kRoot);
    scene.Look("usdGen:look:tipColor", kTip);
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, Tint, "a look edit in the pose recolours them");
    scene.Set(kMap, "usdGen:map:offset", 0.2f);
    scene.Settle();
    Expect(Read(scene), kRoot, kTip, [](GfVec2f const &st) {
        return GfVec3f(std::min(1.0f, st[0] + 0.2f), std::min(1.0f, st[1] + 0.2f), kBlue + 0.2f); },
        "and so does an edit of the map");
}

/// On a subdivision limit surface a strand's st is its place on the face, so its
/// colour is that place in one of the four uv islands.
void CheckLimitSurface(std::string const &texture)
{
    UsdStageRefPtr const stage = MakeStage(texture);
    UsdPrim const scalp = stage->GetPrimAtPath(SdfPath("/Scalp"));
    scalp.ApplyAPI(TfToken("UsdGenRestAPI"));
    scalp.GetAttribute(TfToken("subdivisionScheme")).Set(TfToken("catmullClark"));
    stage->GetPrimAtPath(kDescription.AppendPath(SdfPath("Ops/scatter")))
        .GetAttribute(TfToken("usdGen:subdivisionLevel")).Set(2);
    Scene scene = Open(stage);
    if (!scene.owner) { Check(false, "the limit-surface groom opens"); return; }
    scene.Settle();
    Strands const strands = Read(scene);
    bool const sized = strands.count > 100 && strands.st.size() == strands.count &&
        strands.color.size() == strands.count;
    size_t wrong = 0, used[4] = {};
    GfVec2f const islands[4] = {{0.55f, 0.55f}, {0.05f, 0.55f}, {0.55f, 0.05f}, {0.05f, 0.05f}};
    for (size_t i = 0; sized && i < strands.count; ++i) {
        int face = 0;
        while (face < 4 && !Near(strands.color[i], Tint(islands[face] + strands.st[i] * 0.4f))) ++face;
        if (face < 4) ++used[face];
        else ++wrong;
    }
    Check(sized && wrong == 0 && used[0] && used[1] && used[2] && used[3],
          "limit-surface strands read the map at their place on the face (" +
              std::to_string(wrong) + " of " + std::to_string(strands.count) + " wrong)");
}

/// Strands made elsewhere name the face they stand on. Their colour is the
/// texture under the root, in the scalp's uv set, whatever st they carry.
void CheckImported(std::string const &texture, char const *source, char const *relationship)
{
    std::string const what = std::string(source) + ": ";
    UsdStageRefPtr const stage = MakeStage(texture);
    stage->GetPrimAtPath(SdfPath("/Scalp")).ApplyAPI(TfToken("UsdGenRestAPI"));
    UsdPrim const strands = stage->DefinePrim(SdfPath("/Strands"), TfToken("BasisCurves"));
    strands.ApplyAPI(TfToken("UsdGenCurveAPI"));
    // Off the scalp by a little, over face 0 and face 3.
    VtVec3fArray const points{
        GfVec3f(-0.75f, 0.01f, -0.5f), GfVec3f(-0.75f, 0.2f, -0.5f), GfVec3f(-0.75f, 0.4f, -0.5f),
        GfVec3f(0.5f, 0.01f, 0.25f), GfVec3f(0.5f, 0.2f, 0.25f), GfVec3f(0.5f, 0.4f, 0.25f)};
    auto author = [&](char const *name, SdfValueTypeName const &type, VtValue const &value,
                      char const *interpolation) {
        UsdAttribute const attr = strands.CreateAttribute(TfToken(name), type);
        attr.Set(value);
        if (*interpolation) attr.SetMetadata(TfToken("interpolation"), TfToken(interpolation));
    };
    author("type", SdfValueTypeNames->Token, VtValue(TfToken("linear")), "");
    author("curveVertexCounts", SdfValueTypeNames->IntArray, VtValue(VtIntArray{3, 3}), "");
    author("points", SdfValueTypeNames->Point3fArray, VtValue(points), "");
    author("primvars:rest", SdfValueTypeNames->Point3fArray, VtValue(points), "vertex");
    author("primvars:usdGen:role", SdfValueTypeNames->Token, VtValue(TfToken("hair")), "constant");
    author("primvars:usdGen:curveId", SdfValueTypeNames->UInt64Array,
           VtValue(VtArray<uint64_t>{7, 9}), "uniform");
    author("primvars:skinprim", SdfValueTypeNames->IntArray, VtValue(VtIntArray{0, 3}), "uniform");
    author("primvars:skinprimuv", SdfValueTypeNames->TexCoord2fArray,
           VtValue(VtVec2fArray{GfVec2f(0.25f, 0.5f), GfVec2f(0.5f, 0.25f)}), "uniform");
    SdfPath const ops = kDescription.AppendChild(TfToken("Ops"));
    stage->RemovePrim(ops.AppendChild(TfToken("grow")));
    stage->RemovePrim(ops.AppendChild(TfToken("scatter")));
    stage->DefinePrim(ops.AppendChild(TfToken("source")), TfToken(source))
        .CreateRelationship(TfToken(relationship)).SetTargets({strands.GetPath()});
    Scene scene = Open(stage);
    if (!scene.owner) { Check(false, what + "the groom opens"); return; }
    scene.Settle();
    auto expect = [&](GfVec2f const &first, GfVec2f const &second, char const *message) {
        std::vector<GfVec3f> const colors = Read(scene).color;
        Check(colors.size() == 2 && Near(colors[0], Tint(first)) && Near(colors[1], Tint(second)),
              what + message + (colors.size() == 2 ? " " + TfStringify(colors[0]) + " " +
                                                     TfStringify(colors[1]) : std::string(" (none)")));
    };
    // Corner 0 of a face is its uv island's low corner; x runs along u, z along v.
    expect(GfVec2f(0.65f, 0.75f), GfVec2f(0.25f, 0.15f), "the strands read the texture under their roots");
    UsdAttribute const uvs = stage->GetPrimAtPath(SdfPath("/Scalp")).GetAttribute(TfToken("primvars:st"));
    VtVec2fArray st;
    uvs.Get(&st);
    for (GfVec2f &uv : st) uv = GfVec2f(uv[1], 1.0f - uv[0]);
    uvs.Set(st);
    scene.Settle();
    expect(GfVec2f(0.75f, 0.35f), GfVec2f(0.15f, 0.75f), "and follow an edit of the scalp's uv set");
}

/// The clump example's one-channel tightness map, as a grey tint.
void CheckPtex()
{
    SdfPath const fur("/World/Groom/Fur"), map("/World/Groom/Fur/Maps/clumpTightness");
    UsdStageRefPtr const stage =
        UsdStage::Open(USDGEN_TEST_SOURCE_DIR "/examples/clump-ptex-plane.usda", UsdStage::LoadAll);
    UsdEditContext const session(stage, stage->GetSessionLayer());
    UsdPrim const description = stage->GetPrimAtPath(fur);
    description.ApplyAPI(TfToken("UsdGenLookAPI"));
    description.GetRelationship(TfToken("usdGen:look:colorMap")).SetTargets({map});
    Scene scene = Open(stage);
    if (!scene.owner) { Check(false, "the clump example opens"); return; }
    scene.Settle();
    Strands const tinted = Read(scene, fur);
    std::set<float> greys;
    bool grey = tinted.color.size() == tinted.count && tinted.count > 1000 && tinted.uniformTip;
    for (GfVec3f const &c : tinted.color) {
        grey = grey && c[0] == c[1] && c[1] == c[2] && c[0] >= 0.0f && c[0] <= 1.0f;
        greys.insert(c[0]);
    }
    Check(grey && greys.size() > 4,
          "a one-channel UsdGenPtexMap tints in greys (" + std::to_string(greys.size()) + " of them)");
}

} // namespace

int main()
{
    usdGenTest::EnsureHydraPublishers();
    std::filesystem::path const folder =
        std::filesystem::temp_directory_path() / "testUsdGenLookColorMap";
    std::filesystem::create_directories(folder);
    CheckImage(folder);
    std::string const texture = (folder / "uv.tga").generic_string();
    CheckMotion(texture);
    CheckLimitSurface(texture);
    CheckImported(texture, "UsdGenCurveSource", "usdGen:curves");
    CheckImported(texture, "UsdGenReferenceSource", "usdGen:reference");
    CheckPtex();
    UsdGenGroomSceneIndex::DrainRetired();
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
    std::printf("testUsdGenLookColorMap: %s\n", g_failures ? "FAILED" : "PASS");
    return g_failures ? 1 : 0;
}
