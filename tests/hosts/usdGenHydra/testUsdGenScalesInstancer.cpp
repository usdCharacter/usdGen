// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// testUsdGenScalesInstancer (step 14.2): examples/scales-plane.usda through
// the groom scene index. A ScaleSet terminal publishes one instancer prim,
// <description>/__usdGenRender/instances, through the generic Instances
// publisher: its prototypes mirror the ScaleGrow's usdGen:prototypes targets
// (proto_0, proto_1), every scale is in exactly one instanceIndices list, the
// instance primvars have one entry per scale, and a prototypeCount edit
// recooks into new prototype indices.
#include "usdGenImaging/groomSceneIndexPlugin.h"

#include "pxr/base/gf/quath.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/base/vt/array.h"
#include "pxr/imaging/hd/instancedBySchema.h"
#include "pxr/imaging/hd/instancerTopologySchema.h"
#include "pxr/imaging/hd/primvarsSchema.h"
#include "pxr/imaging/hd/tokens.h"
#include "pxr/imaging/hd/visibilitySchema.h"
#include "pxr/imaging/hd/xformSchema.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usdImaging/usdImaging/sceneIndices.h"
#include "pxr/usdImaging/usdImaging/stageSceneIndex.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int failures = 0;

void Check(bool value, std::string const &message)
{
    if (!value) {
        ++failures;
        std::printf("FAIL: %s\n", message.c_str());
    } else {
        std::printf("ok:   %s\n", message.c_str());
    }
}

SdfPath const kRender("/World/Groom/Scales/__usdGenRender");
SdfPath const kInstancer("/World/Groom/Scales/__usdGenRender/instances");
SdfPath const kProto0("/World/Groom/Scales/__usdGenRender/instances/proto_0");
SdfPath const kProto1("/World/Groom/Scales/__usdGenRender/instances/proto_1");
// countMode surface: round(density 400 * area 1).
constexpr size_t kScales = 400;

struct Scene {
    UsdStageRefPtr stage;
    UsdImagingSceneIndices indices;
    HdSceneIndexBaseRefPtr groom;
    UsdGenGroomSceneIndex *owner = nullptr;
    void Sync()
    {
        indices.stageSceneIndex->ApplyPendingUpdates();
        owner->Synchronize();
    }
};

template <class T>
T Value(HdContainerDataSourceHandle const &ds, HdDataSourceLocator const &locator)
{
    HdSampledDataSourceHandle const sampled =
        HdSampledDataSource::Cast(HdContainerDataSource::Get(ds, locator));
    VtValue const v = sampled ? sampled->GetValue(0.0f) : VtValue();
    return v.IsHolding<T>() ? v.UncheckedGet<T>() : T();
}

template <class T>
T Primvar(HdContainerDataSourceHandle const &ds, TfToken const &name)
{
    return Value<T>(ds, HdPrimvarsSchema::GetDefaultLocator().Append(name).Append(TfToken("primvarValue")));
}

std::vector<VtIntArray> InstanceIndices(HdContainerDataSourceHandle const &ds)
{
    std::vector<VtIntArray> out;
    HdIntArrayVectorSchema const indices = HdInstancerTopologySchema::GetFromParent(ds).GetInstanceIndices();
    for (size_t i = 0; i < indices.GetNumElements(); ++i) {
        HdIntArrayDataSourceHandle const one = indices.GetElement(i);
        out.push_back(one ? one->GetTypedValue(0.0f) : VtIntArray());
    }
    return out;
}

bool Contains(SdfPathVector const &paths, SdfPath const &p)
{
    return std::find(paths.begin(), paths.end(), p) != paths.end();
}

}  // namespace

int main()
{
    std::string const path = std::string(USDGEN_SOURCE_DIR) + "/examples/scales-plane.usda";
    Scene scene;
    scene.stage = UsdStage::Open(path);
    if (!scene.stage) {
        std::printf("FAIL: cannot open %s\n", path.c_str());
        return 1;
    }
    UsdImagingCreateSceneIndicesInfo info;
    info.stage = scene.stage;
    scene.indices = UsdImagingCreateSceneIndices(info);
    scene.groom = UsdGenGroomSceneIndex::New(scene.indices.finalSceneIndex);
    scene.owner = dynamic_cast<UsdGenGroomSceneIndex *>(scene.groom.operator->());
    if (!scene.owner) {
        std::printf("FAIL: groom scene index is available\n");
        return 1;
    }
    scene.owner->Synchronize();

    // --- the instancer prim ---------------------------------------------------
    Check(Contains(scene.groom->GetChildPrimPaths(kRender), kInstancer),
          "the render scope lists the instancer");
    HdSceneIndexPrim const instancer = scene.groom->GetPrim(kInstancer);
    Check(instancer.primType == HdPrimTypeTokens->instancer && instancer.dataSource,
          "the ScaleSet terminal publishes an instancer prim");
    SdfPathVector const children = scene.groom->GetChildPrimPaths(kInstancer);
    Check(children == SdfPathVector({kProto0, kProto1}), "the instancer's children are proto_0 and proto_1");
    VtArray<SdfPath> const prototypes = Value<VtArray<SdfPath>>(
        instancer.dataSource, HdInstancerTopologySchema::GetDefaultLocator().Append(TfToken("prototypes")));
    Check(prototypes.size() == 2 && prototypes[0] == kProto0 && prototypes[1] == kProto1,
          "instancerTopology names the two mirrors as prototypes");

    // --- counts ---------------------------------------------------------------
    VtVec3fArray const translations = Primvar<VtVec3fArray>(instancer.dataSource,
                                                            HdInstancerTokens->instanceTranslations);
    VtQuathArray const rotations = Primvar<VtQuathArray>(instancer.dataSource, HdInstancerTokens->instanceRotations);
    VtVec3fArray const scales = Primvar<VtVec3fArray>(instancer.dataSource, HdInstancerTokens->instanceScales);
    Check(translations.size() == kScales, "one translation per scale (" + std::to_string(translations.size()) + ")");
    Check(rotations.size() == kScales && scales.size() == kScales, "one rotation and one scale per scale");

    // --- prototype indices -----------------------------------------------------
    std::vector<VtIntArray> const indices = InstanceIndices(instancer.dataSource);
    Check(indices.size() == 2, "one instanceIndices array per prototype");
    std::vector<int> seen(kScales, 0);
    bool inRange = true;
    for (VtIntArray const &list : indices)
        for (int i : list) {
            if (i < 0 || size_t(i) >= kScales) inRange = false;
            else ++seen[size_t(i)];
        }
    Check(inRange && std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }),
          "every scale is in exactly one prototype's instanceIndices");
    Check(indices.size() == 2 && !indices[0].empty() && !indices[1].empty(),
          "prototypeCount 2 draws both prototypes (" +
              (indices.size() == 2 ? std::to_string(indices[0].size()) + "/" + std::to_string(indices[1].size())
                                   : std::string("-")) + ")");

    // --- values ------------------------------------------------------------------
    bool onPlane = true, unit = true, sized = true;
    for (size_t i = 0; i < translations.size(); ++i) {
        GfVec3f const &p = translations[i];
        onPlane = onPlane && p[0] >= -1e-4f && p[0] <= 1.0001f && std::fabs(p[1]) < 1e-4f &&
                  p[2] >= -1e-4f && p[2] <= 1.0001f;
    }
    for (GfQuath const &q : rotations) unit = unit && std::fabs(float(q.GetLength()) - 1.0f) < 2e-3f;
    for (GfVec3f const &s : scales)
        sized = sized && s[0] == s[1] && s[1] == s[2] && s[0] >= 0.06f * 0.7f * 0.75f - 1e-5f &&
                s[0] <= 0.06f * 1.3f * 1.25f + 1e-5f;
    Check(onPlane, "translations lie on the unit plane");
    Check(unit, "rotations are unit quaternions");
    Check(sized, "scales are uniform, size 0.06 with sizeRandom 0.3 and sizeJitter 0.25");
    Check(Value<bool>(instancer.dataSource, HdXformSchema::GetDefaultLocator().Append(TfToken("resetXformStack"))),
          "the instancer resets the xform stack (description-space translations)");

    // --- the prototype mirrors -------------------------------------------------------
    for (SdfPath const &mirror : {kProto0, kProto1}) {
        HdSceneIndexPrim const proto = scene.groom->GetPrim(mirror);
        VtArray<SdfPath> const by = Value<VtArray<SdfPath>>(
            proto.dataSource, HdInstancedBySchema::GetDefaultLocator().Append(TfToken("paths")));
        HdBoolDataSourceHandle const visibility =
            HdVisibilitySchema::GetFromParent(proto.dataSource).GetVisibility();
        Check(proto.primType == HdPrimTypeTokens->mesh && by.size() == 1 && by[0] == kInstancer &&
                  visibility && visibility->GetTypedValue(0.0f),
              mirror.GetName() + " mirrors its mesh, instanced by the instancer and visible");
    }

    // --- an edit recooks the prototype choice ---------------------------------------------
    UsdAttribute const count =
        scene.stage->GetAttributeAtPath(SdfPath("/World/Groom/Scales/Ops/grow.usdGen:prototypeCount"));
    Check(count && count.Set(1), "prototypeCount 1 authors");
    scene.Sync();
    std::vector<VtIntArray> const one = InstanceIndices(scene.groom->GetPrim(kInstancer).dataSource);
    Check(one.size() == 2 && one[0].size() == kScales && one[1].empty(),
          "prototypeCount 1 puts every scale on proto_0");

    if (failures) std::printf("testUsdGenScalesInstancer: FAILED (%d)\n", failures);
    else std::printf("testUsdGenScalesInstancer: PASS\n");
    return failures ? 1 : 0;
}
