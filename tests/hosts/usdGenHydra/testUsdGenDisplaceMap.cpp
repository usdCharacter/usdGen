// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// rel usdGen:displace:map — a map prim read at every strand root by
// UsdGenDisplace, through the real UsdImaging chain and the groom scene index.
//
// The scalp's st is one island per face, and both maps hold it (the paint its
// u, the texture its u in red and v in green), so how far each strand must
// move is a function of the st its tile publishes:
//
//   d = amount * ((sample - base) * scale + offset), along the root normal.
//
//   * a painted map and a texture both drive the height, with the map's own
//     channel, scale, offset and clamp;
//   * a repaint, an edit of the map and an edit of the relationship recook;
//   * strands keep their height when a deformer moves them, and do not read
//     the map again for it.
#include "utils/pxrInterop.h"
#include "usdGenTestUtils/hydraPublishers.h"
#include "usdGenImaging/groomSceneIndexPlugin.h"

#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/imaging/hd/dataSource.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/usd/attribute.h"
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

SdfPath const kScalp("/Scalp"), kDescription("/Groom/Fur"), kOps("/Groom/Fur/Ops");
SdfPath const kDisplace("/Groom/Fur/Ops/displace");
SdfPath const kPaint("/Groom/Fur/Maps/height"), kTexture("/Groom/Fur/Maps/texture");
constexpr float kAmount = 0.1f;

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
    float[] primvars:usdGen:paint:height = [
        0.55, 0.95, 0.95, 0.55, 0.05, 0.45, 0.45, 0.05,
        0.55, 0.95, 0.95, 0.55, 0.05, 0.45, 0.45, 0.05] (
        interpolation = "faceVarying"
    )
}

def Scope "Groom"
{
    def UsdGenDescription "Fur"
    {
        rel usdGen:surface = </Scalp>

        def Scope "Ops"
        {
            def UsdGenDisplace "displace"
            {
                float usdGen:displace:amount = 0
                float usdGen:displace:base = 0
                rel usdGen:displace:map = </Groom/Fur/Maps/height>
            }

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
            def UsdGenPaintMap "height"
            {
                rel usdGen:paint:surface = </Scalp>
                token usdGen:paint:primvar = "usdGen:paint:height"
            }

            def UsdGenImageMap "texture"
            {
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
            bytes.push_back(0);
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
        if (!attr || !attr.Set(value)) Check(false, std::string("authors ") + attribute);
    }
    void Map(SdfPathVector const &targets)
    {
        stage->GetPrimAtPath(kDisplace)
            .GetRelationship(TfToken("usdGen:displace:map")).SetTargets(targets);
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

/// What the tiles publish, in tile order: per strand its st, and its CVs.
struct Strands {
    std::vector<int> counts;
    std::vector<GfVec2f> st;
    std::vector<GfVec3f> points;
};

Strands Read(Scene const &scene)
{
    Strands out;
    SdfPathVector tiles = scene.groom->GetChildPrimPaths(
        kDescription.AppendChild(TfToken("__usdGenRender")));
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
        for (int n : value(HdDataSourceLocator(TfToken("basisCurves"), TfToken("topology"),
                                               TfToken("curveVertexCounts")))
                         .GetWithDefault(VtIntArray())) out.counts.push_back(n);
        for (GfVec2f const &p : primvar("st").GetWithDefault(VtVec2fArray())) out.st.push_back(p);
        for (GfVec3f const &p : primvar("points").GetWithDefault(VtVec3fArray())) out.points.push_back(p);
    }
    return out;
}

/// Every CV of every strand stands height(st) from where it stood in `flat`,
/// in one direction per strand.
void Expect(Strands const &flat, Strands const &moved,
            std::function<float(GfVec2f const &)> const &height, std::string const &what)
{
    size_t const strands = flat.counts.size();
    size_t wrong = 0;
    float first = 0.0f;
    bool const sized = strands > 100 && moved.counts == flat.counts && flat.st.size() == strands &&
        moved.points.size() == flat.points.size();
    for (size_t c = 0, cv = 0; sized && c < strands; cv += size_t(flat.counts[c]), ++c) {
        // The fixture grows its strands along the surface normal.
        GfVec3f const normal =
            (flat.points[cv + size_t(flat.counts[c]) - 1] - flat.points[cv]).GetNormalized();
        GfVec3f const step = moved.points[cv] - flat.points[cv];
        if (c == 0) first = GfDot(step, normal);
        bool ok = (step - normal * height(flat.st[c])).GetLength() < 1e-4f;
        for (int k = 1; k < flat.counts[c]; ++k)
            ok = ok && (moved.points[cv + size_t(k)] - flat.points[cv + size_t(k)] - step).GetLength() < 1e-5f;
        wrong += !ok;
    }
    Check(sized && wrong == 0, what + " (" + std::to_string(sized ? wrong : strands) + " of " +
        std::to_string(strands) + " strands wrong, the first moved " + std::to_string(first) + ")");
}

UsdStageRefPtr MakeStage(std::string const &texture)
{
    UsdStageRefPtr const stage = UsdStage::CreateInMemory("displaceMap.usda");
    Check(stage->GetRootLayer()->ImportFromString(kFixture), "the fixture parses");
    stage->GetAttributeAtPath(kTexture.AppendProperty(TfToken("usdGen:map:file")))
        .Set(SdfAssetPath(texture));
    return stage;
}

void CheckMaps(std::string const &texture)
{
    UsdStageRefPtr const stage = MakeStage(texture);
    Scene scene = Open(stage);
    if (!scene.owner) { Check(false, "the groom scene index opens"); return; }
    scene.Settle();
    Strands const flat = Read(scene);

    scene.Set(kDisplace, "usdGen:displace:amount", kAmount);
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &st) { return kAmount * st[0]; },
           "a painted map drives the height");
    scene.Set(kDisplace, "usdGen:displace:base", 0.5f);
    scene.Set(kDisplace, "usdGen:displace:scale", 2.0f);
    scene.Set(kDisplace, "usdGen:displace:offset", 0.25f);
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &st) { return kAmount * (2.0f * (st[0] - 0.5f) + 0.25f); },
           "base, scale and offset shape the sample");
    scene.Set(kDisplace, "usdGen:displace:base", 0.0f);
    scene.Set(kDisplace, "usdGen:displace:scale", 1.0f);
    scene.Set(kDisplace, "usdGen:displace:offset", 0.0f);

    // Edits of what the map holds, and of the map.
    UsdAttribute const paint =
        stage->GetPrimAtPath(kScalp).GetAttribute(TfToken("primvars:usdGen:paint:height"));
    VtFloatArray painted;
    paint.Get(&painted);
    paint.Set(VtFloatArray(painted.size(), 0.75f));
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &) { return kAmount * 0.75f; }, "a repaint moves the strands");
    paint.Set(painted);
    scene.Set(kPaint, "usdGen:map:scale", 3.0f);
    scene.Set(kPaint, "usdGen:map:offset", -0.5f);
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &st) {
        return kAmount * std::clamp(3.0f * st[0] - 0.5f, 0.0f, 1.0f); },
        "the map's own scale, offset and clamp apply");
    scene.Set(kPaint, "usdGen:map:scale", 1.0f);
    scene.Set(kPaint, "usdGen:map:offset", 0.0f);

    // Edits of the relationship.
    scene.Map({kTexture});
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &st) { return kAmount * st[0]; },
           "a texture drives it too, read at the scalp's uv");
    scene.Set(kTexture, "usdGen:map:channel", TfToken("g"));
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &st) { return kAmount * st[1]; }, "through the map's channel");
    scene.Map({});
    scene.Set(kDisplace, "usdGen:displace:offset", 0.5f);
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &) { return kAmount * 0.5f; },
           "without a map the sample is zero");
    scene.Set(kDisplace, "usdGen:displace:offset", 0.0f);
    scene.Map({kPaint});
    scene.Settle();
    Expect(flat, Read(scene), [](GfVec2f const &st) { return kAmount * st[0]; }, "the map can come back");
}

/// Displace runs after a deformer here: the scalp moves, the texels do not.
void CheckMotion(std::string const &texture)
{
    UsdStageRefPtr const stage = MakeStage(texture);
    UsdPrim const scalp = stage->GetPrimAtPath(kScalp);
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
    stage->DefinePrim(kOps.AppendChild(TfToken("deform")), TfToken("UsdGenDeform"));
    // The first child of Ops runs last.
    stage->GetPrimAtPath(kOps).SetChildrenReorder(
        {TfToken("displace"), TfToken("deform"), TfToken("grow"), TfToken("scatter")});
    Scene scene = Open(stage);
    if (!scene.owner) { Check(false, "the deforming groom opens"); return; }

    // Where the strands stand, and how far each is moved, at both frames.
    Strands flat[2], moved[2];
    for (float const amount : {0.0f, kAmount})
        for (int const frame : {0, 1}) {
            scene.Set(kDisplace, "usdGen:displace:amount", amount);
            scene.indices.stageSceneIndex->SetTime(UsdTimeCode(double(frame)));
            scene.Settle();
            (amount == 0.0f ? flat : moved)[frame] = Read(scene);
        }
    Check(flat[0].points != flat[1].points, "the strands follow the scalp");
    for (int const frame : {0, 1}) {
        Strands const &a = flat[frame], &b = moved[frame];
        size_t wrong = 0, cv = 0;
        bool const sized = a.counts.size() > 100 && a.counts == b.counts &&
            a.st.size() == a.counts.size() && a.points.size() == b.points.size();
        for (size_t c = 0; sized && c < a.counts.size(); cv += size_t(a.counts[c]), ++c)
            wrong += std::fabs((b.points[cv] - a.points[cv]).GetLength() - kAmount * a.st[c][0]) > 1e-4f;
        Check(sized && wrong == 0, "at frame " + std::to_string(frame) + " each keeps its height (" +
            std::to_string(sized ? wrong : a.counts.size()) + " wrong)");
    }
}

} // namespace

int main()
{
    usdGenTest::EnsureHydraPublishers();
    std::filesystem::path const folder =
        std::filesystem::temp_directory_path() / "testUsdGenDisplaceMap";
    std::filesystem::create_directories(folder);
    std::string const texture = WriteTexture(folder / "uv.tga");
    CheckMaps(texture);
    CheckMotion(texture);
    UsdGenGroomSceneIndex::DrainRetired();
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
    std::printf("testUsdGenDisplaceMap: %s\n", g_failures ? "FAILED" : "PASS");
    return g_failures ? 1 : 0;
}
