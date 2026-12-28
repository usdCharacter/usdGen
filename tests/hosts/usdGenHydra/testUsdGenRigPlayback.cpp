// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT

// A rig scene index answers one stage time change with notices of its own,
// all before the scene globals advance their frame. A played frame must still
// be cooked once, at the stage's frame.
#include "utils/pxrInterop.h"
#include "usdGenImaging/groomSceneIndexPlugin.h"
#include "usdGenImaging/testHook.h"
#include "usdGen/api/trace.h"

#include "pxr/base/gf/vec3f.h"
#include "pxr/base/vt/array.h"
#include "pxr/imaging/hd/filteringSceneIndex.h"
#include "pxr/imaging/hd/primvarsSchema.h"
#include "pxr/imaging/hd/systemMessages.h"
#include "pxr/imaging/hdsi/sceneGlobalsSceneIndex.h"
#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/usd/attribute.h"
#include "pxr/usd/usd/stage.h"
#include "pxr/usd/usdGeom/mesh.h"
#include "pxr/usd/usdGeom/primvarsAPI.h"
#include "pxr/usdImaging/usdImaging/sceneIndices.h"
#include "pxr/usdImaging/usdImaging/stageSceneIndex.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
int failures = 0;

void Check(bool value, char const *message)
{
    if (!value) ++failures;
    std::printf("%s %s\n", value ? "ok:  " : "FAIL:", message);
}

// Every graph evaluation the engine starts (UsdGenScheduler::_Run), also one a
// later request throws away: a session's stats keep only published cooks. A
// request the execution cache answers evaluates nothing.
std::atomic<uint64_t> evaluations{0};
void TraceBegin(void *, char const *name) noexcept
{
    if (!std::strcmp(name, "_Run")) ++evaluations;
}
void TraceEnd(void *, char const *) noexcept {}
void TraceCounter(void *, char const *, double) noexcept {}
constexpr usdGen::UsdGenTraceSink kTrace{&TraceBegin, &TraceEnd, &TraceCounter, nullptr};

SdfPath const kSkin("/Skin"), kFur("/Fur"), kLean("/Fur/Expressions/lean");
char const *const kLeanSource = "norm([0.02 * $frame, 1.0, 0.0])";

// The strands lean with $frame, so the groom reads the time as well as the
// posed skin.
char const *const kFixture = R"USDA(#usda 1.0
def Mesh "Skin" (prepend apiSchemas = ["UsdGenRestAPI"])
{
    uniform token subdivisionScheme = "none"
}
def UsdGenDescription "Fur"
{
    rel usdGen:surface = </Skin>
    float usdGen:width:default = 0.05
    def Scope "Ops"
    {
        def UsdGenDeform "deform"
        {
        }
        def UsdGenGrow "grow"
        {
            uniform token usdGen:direction = "vector"
            vector3f usdGen:directionVector.connect = </Fur/Expressions/lean.outputs:result>
            float usdGen:length = 2
            int usdGen:segments = 8
        }
        def UsdGenScatter "scatter"
        {
            uniform token usdGen:countMode = "surface"
            uniform token usdGen:distribution = "random"
            float usdGen:density = 10
        }
    }
    def Scope "Expressions"
    {
        def UsdGenExpression "lean"
        {
            custom vector3f outputs:result
            string usdGen:expr:source = ""
        }
    }
}
)USDA";

class RigSceneIndex final : public HdSingleInputFilteringSceneIndexBase {
public:
    explicit RigSceneIndex(HdSceneIndexBaseRefPtr const &input)
        : HdSingleInputFilteringSceneIndexBase(input) {}
    HdSceneIndexPrim GetPrim(SdfPath const &path) const override {
        return _GetInputSceneIndex()->GetPrim(path);
    }
    SdfPathVector GetChildPrimPaths(SdfPath const &path) const override {
        return _GetInputSceneIndex()->GetChildPrimPaths(path);
    }
    // One joint guide goes and another comes with the pose, then the skin the
    // rig deforms is dirtied.
    void Answer() {
        _SendPrimsRemoved({{SdfPath("/Rig/guide_0")}});
        _SendPrimsAdded({{SdfPath("/Rig/guide_1"), TfToken("cone")}});
        _SendPrimsDirtied({{kSkin, HdDataSourceLocatorSet{
            HdPrimvarsSchema::GetPointsLocator()}}});
    }
protected:
    void _PrimsAdded(HdSceneIndexBase const &,
        HdSceneIndexObserver::AddedPrimEntries const &e) override { _SendPrimsAdded(e); }
    void _PrimsRemoved(HdSceneIndexBase const &,
        HdSceneIndexObserver::RemovedPrimEntries const &e) override { _SendPrimsRemoved(e); }
    void _PrimsDirtied(HdSceneIndexBase const &,
        HdSceneIndexObserver::DirtiedPrimEntries const &e) override { _SendPrimsDirtied(e); }
};

// The usdImagingGL chain with the rig in it: stage, rig, scene globals, usdGen.
struct Scene {
    explicit Scene(int renderInstance, char const *lean = kLeanSource)
    {
        stage = UsdStage::CreateInMemory();
        stage->GetRootLayer()->ImportFromString(kFixture);
        SetLean(lean);
        int const n = 24;
        VtIntArray counts(n * n, 4), indices;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                int const a = j * (n + 1) + i;
                for (int v : {a, a + n + 1, a + n + 2, a + 1}) indices.push_back(v);
            }
        auto const pose = [n](double frame) {
            VtVec3fArray points;
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i <= n; ++i)
                    points.push_back(GfVec3f(float(i),
                        float(std::sin(0.4 * i + 0.3 * frame) * std::cos(0.3 * j)), float(j)));
            return points;
        };
        UsdGeomMesh const skin(stage->GetPrimAtPath(kSkin));
        skin.GetFaceVertexCountsAttr().Set(counts);
        skin.GetFaceVertexIndicesAttr().Set(indices);
        for (int frame = 0; frame <= 12; ++frame)
            skin.GetPointsAttr().Set(pose(frame), UsdTimeCode(frame));
        UsdGeomPrimvarsAPI(skin).CreatePrimvar(TfToken("rest"),
            SdfValueTypeNames->Point3fArray, UsdGeomTokens->vertex).Set(pose(0.0));

        UsdImagingCreateSceneIndicesInfo info;
        info.stage = stage;
        indicesOf = UsdImagingCreateSceneIndices(info);
        rig = TfCreateRefPtr(new RigSceneIndex(indicesOf.finalSceneIndex));
        globals = HdsiSceneGlobalsSceneIndex::New(rig);
        groom = UsdGenGroomSceneIndex::New(globals, renderInstance);
        owner = dynamic_cast<UsdGenGroomSceneIndex *>(groom.operator->());
    }
    void SetLean(char const *source) {
        stage->GetPrimAtPath(kLean).GetAttribute(TfToken("usdGen:expr:source"))
            .Set(std::string(source));
    }
    void SetStageTime(double frame) { indicesOf.stageSceneIndex->SetTime(UsdTimeCode(frame)); }
    // `rigDelay` lets the cook of the stage's own notice start before the rig
    // answers, as evaluating a real rig does.
    void Play(double frame, std::chrono::milliseconds rigDelay = {}) {
        SetStageTime(frame);
        std::this_thread::sleep_for(rigDelay);
        rig->Answer();
        globals->SetCurrentFrame(frame);
        owner->Synchronize();
    }
    // Of every published strand and the scalp-shadow cap; 0 without points.
    uint64_t PointsHash() const {
        uint64_t hash = 1469598103934665603ull;
        size_t total = 0;
        for (SdfPath const &tile : groom->GetChildPrimPaths(
                 kFur.AppendChild(TfToken("__usdGenRender")))) {
            auto const points = HdSampledDataSource::Cast(HdContainerDataSource::Get(
                groom->GetPrim(tile).dataSource, HdPrimvarsSchema::GetPointsLocator()
                    .Append(HdPrimvarSchemaTokens->primvarValue)));
            if (!points) continue;
            VtValue const value = points->GetValue(0.0f);
            if (!value.IsHolding<VtVec3fArray>()) continue;
            VtVec3fArray const &array = value.UncheckedGet<VtVec3fArray>();
            total += array.size();
            auto const *bytes = reinterpret_cast<unsigned char const *>(array.cdata());
            for (size_t i = 0; i != array.size() * sizeof(GfVec3f); ++i)
                hash = (hash ^ bytes[i]) * 1099511628211ull;
        }
        return total ? hash : 0;
    }

    UsdStageRefPtr stage;
    UsdImagingSceneIndices indicesOf;
    TfRefPtr<RigSceneIndex> rig;
    HdsiSceneGlobalsSceneIndexRefPtr globals;
    HdSceneIndexBaseRefPtr groom;
    UsdGenGroomSceneIndex *owner = nullptr;
};

uint64_t FreshHash(int renderInstance, double frame, char const *lean = kLeanSource)
{
    Scene fresh(renderInstance, lean);
    fresh.Play(frame);
    return fresh.PointsHash();
}

void CheckFrame()
{
    Scene scene(7401);
    scene.Play(0.0);
    uint64_t const still = scene.PointsHash();
    uint64_t const three = FreshHash(7402, 3.0);
    Check(still && three && still != three, "the strands move with the frame");

    scene.SetStageTime(3.0);
    scene.rig->Answer();
    scene.owner->Synchronize();
    Check(scene.PointsHash() == three,
          "a rig's notices ahead of the scene globals cook at the stage's frame");

    scene.globals->SetCurrentFrame(9.0);
    scene.owner->Synchronize();
    uint64_t const globalsOnly = scene.PointsHash();
    scene.rig->Answer();
    scene.owner->Synchronize();
    Check(globalsOnly != three && scene.PointsHash() == globalsOnly,
          "a frame set by the scene globals alone survives a later rig notice");

    Scene untimed(7403);
    untimed.indicesOf.stageSceneIndex->SetTime(UsdTimeCode::Default());
    untimed.SetStageTime(3.0);
    untimed.owner->Synchronize();
    Check(untimed.PointsHash() == three, "a stage that had no time cooks at its first frame");
}

void CheckOneCookPerFrame(int renderInstance, bool async)
{
    Scene scene(renderInstance);
    if (async) scene.groom->SystemMessage(HdSystemMessageTokens->asyncAllow, nullptr);
    scene.Play(0.0);
    uint64_t const before = evaluations;
    int const frames = 6;
    for (int frame = 1; frame <= frames; ++frame)
        scene.Play(frame, std::chrono::milliseconds(async ? 10 : 0));
    uint64_t const cooks = evaluations - before;
    std::printf("%s: %llu cooks for %d frames\n", async ? "async" : "sync",
                static_cast<unsigned long long>(cooks), frames);
    Check(before > 0 && cooks == uint64_t(frames),
          async ? "a rig frame cooks once in an asynchronous viewer"
                : "a rig frame cooks once in a synchronous viewer");
    uint64_t const last = scene.PointsHash();
    Check(last && last == FreshHash(renderInstance + 1, frames),
          "the last played frame matches a fresh cook of it");
}

// Sharing the running cook is for poses. An edit still replaces it at once.
void CheckExpressionEdit()
{
    Scene scene(7431);
    scene.groom->SystemMessage(HdSystemMessageTokens->asyncAllow, nullptr);
    scene.Play(0.0);
    uint64_t const before = UsdGenImagingTestHook::groomCookCount(*scene.groom);
    scene.SetStageTime(5.0);
    char const *const edited = "norm([0.0, 1.0, 0.05 * $frame])";
    scene.SetLean(edited);
    scene.indicesOf.stageSceneIndex->ApplyPendingUpdates();
    UsdGenImagingTestHook::groomOwnerCommandBarrier(*scene.groom);
    Check(UsdGenImagingTestHook::groomCookCount(*scene.groom) == before + 2,
          "an expression edit does not wait for the running pose");
    scene.globals->SetCurrentFrame(5.0);
    scene.owner->Synchronize();
    uint64_t const shown = scene.PointsHash();
    Check(shown && shown == FreshHash(7432, 5.0, edited),
          "the edited expression is what ends up on screen");
}
} // namespace

int main()
{
    usdGen::UsdGenSetTraceSink(&kTrace);
    CheckFrame();
    CheckOneCookPerFrame(7411, false);
    CheckOneCookPerFrame(7421, true);
    CheckExpressionEdit();
    usdGen::UsdGenSetTraceSink(nullptr);
    std::printf("testUsdGenRigPlayback: %s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
