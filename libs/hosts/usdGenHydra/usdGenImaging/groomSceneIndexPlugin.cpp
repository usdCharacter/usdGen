// Caller-boundary Hydra capture -> per-scene owner -> independent session work.
// One immutable scene snapshot and ordered notices; no application mutex.
#include "usdGenImaging/groomSceneIndexPlugin.h"
#include "usdGenImaging/publish/instances.h"
#include "usdGenUsd/convert/token.h"
#include "usdGenImaging/usdGenDirtyRouter.h"
#include "usdGenHydraCurves/usdGenTilePublisher.h"
#include "usdGenImaging/usdGenGraphDescBuilder.h"
#include "usdGenImaging/usdGenEnable.h"
#include "usdGenImaging/testHook.h"
#include "usdGen/api/sharedCell.h"
#include "usdGenImaging/cleanupQueue.h"
#include "usdGenImaging/rbfAnimation.h"
#include "usdGenUsd/publishPaths.h"
#include "pxr/imaging/hd/extComputationSchema.h"
#include "pxr/imaging/hd/extComputationPrimvarsSchema.h"
#include "pxr/imaging/hd/extentSchema.h"
#include "pxr/imaging/hd/xformSchema.h"
#include "usdGenUsd/debugCodes.h"
#include "usdGen/api/ext/op.h"
#include "usdGen/api/ext/backendDef.h"
#include "usdGen/api/ext/opRegistry.h"
#include "usdGen/api/pipeline.h"
#include "usdGenHydraCurves/furOcclusion.h"
#include "usdGenHydraCurves/publisher.h"
#include "usdGenHydraCurves/register.h"
#include "usdGen/api/parkingWord.h"
#include "pxr/base/trace/trace.h"
#include "pxr/imaging/hd/sceneIndexPluginRegistry.h"
#include "pxr/imaging/hd/filteringSceneIndex.h"
#include "pxr/imaging/hd/sceneGlobalsSchema.h"
#include "pxr/imaging/hd/legacyDisplayStyleSchema.h"
#include "pxr/imaging/hd/materialBindingSchema.h"
#include "pxr/imaging/hd/materialBindingsSchema.h"
#include "pxr/imaging/hd/overlayContainerDataSource.h"
#include "pxr/imaging/hd/primvarSchema.h"
#include "pxr/imaging/hd/primvarsSchema.h"
#include "pxr/imaging/hd/retainedDataSource.h"
#include "pxr/imaging/hd/selectionsSchema.h"
#include "pxr/imaging/hd/visibilitySchema.h"
#include "pxr/imaging/hdsi/extComputationPrimvarPruningSceneIndex.h"
#include "pxr/base/tf/envSetting.h"
#include "pxr/base/tf/refPtr.h"
#include "pxr/base/js/json.h"
#include <sstream>
#include <cstring>
#include "pxr/imaging/hd/systemMessages.h"
#include "pxr/usdImaging/usdImaging/stageSceneIndex.h"
#include "pxr/imaging/hd/tokens.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <cmath>
#include <exception>
#include <map>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_ENV_SETTING(USDGEN_ENABLE, true, "Enable usdGen scene index plugins.");
TF_REGISTRY_FUNCTION(TfType) {
    HdSceneIndexPluginRegistry::Define<UsdGenGroomSceneIndexPlugin>();
}
TF_REGISTRY_FUNCTION(HdSceneIndexPlugin) {
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        HdSceneIndexPluginRegistryTokens->allRenderers.GetString(),
        TfToken("UsdGenGroomSceneIndexPlugin"), nullptr, 0,
        HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
}
HdSceneIndexBaseRefPtr UsdGenGroomSceneIndexPlugin::_AppendSceneIndex(
    std::string const&, HdSceneIndexBaseRefPtr const& input,
    HdContainerDataSourceHandle const& args) {
    auto renderer = args ? HdStringDataSource::Cast(args->Get(
        HdSceneIndexPluginRegistryTokens->rendererDisplayName)) : nullptr;
    std::string const name = renderer ? renderer->GetTypedValue(0) : std::string();
    // The cap is an overlay for Storm, not physical geometry. Suppress its
    // prim, material and notices for other delegates, not just its shading.
    bool const storm = name == "GL" || name == "Storm";
    return UsdGenGroomSceneIndex::New(input, 0, storm, storm);
}
bool UsdGenGroomSceneIndexPlugin::_IsEnabled(HdContainerDataSourceHandle const&) const {
    return TfGetEnvSetting(USDGEN_ENABLE);
}

namespace {
using Pipeline = usdGen::UsdGenExecutionPipeline;
using Session = ::usdGenImaging::UsdGenImagingSession;
// OpenUSD 26.08 introduces pxr::Handle, so a short Handle alias inside the
// PXR namespace becomes ambiguous under MSVC and Clang. Keep this session
// type explicit at the boundary.
using SessionHandle = ::usdGenImaging::UsdGenSessionHandle;
using Key = ::usdGenImaging::UsdGenSessionKey;
using Desc = usdGen::UsdGenGraphDesc;
using CaptureCache = ::usdGenImaging::UsdGenGraphDescCaptureCache;
using Added = HdSceneIndexObserver::AddedPrimEntries;
using Removed = HdSceneIndexObserver::RemovedPrimEntries;
using Dirtied = HdSceneIndexObserver::DirtiedPrimEntries;
using TileMap = std::map<SdfPath, HdContainerDataSourceHandle>;
// A published Instances terminal (scales): its instancer prim and the
// prototype mirrors under it (mirrors[i] shows sources[i]).
struct InstancesShown {
    SdfPath instancer;
    HdContainerDataSourceHandle instancerSource;
    SdfPathVector mirrors, sources;
    uint64_t digest = 0;
};
// The usdGen:prototypes targets the instancer mirrors: the terminal's, else
// the first operator's that authors some.
SdfPathVector PrototypesOf(usdGen::UsdGenGraphDesc const& desc) {
    for (auto const& node : desc.nodes)
        if (node.path == desc.terminal && !node.prototypes.empty()) return node.prototypes;
    for (auto const& node : desc.nodes)
        if (!node.prototypes.empty()) return node.prototypes;
    return {};
}
std::atomic<uint64_t> s_testCommandCapacity{4096};
std::atomic<uint64_t> s_testSequenceCapacity{4096};
// The path of a prim a cook published: through the cooked spec's table, or
// under 'description' when the publication carries none (test hooks).
SdfPath PublishedPath(usdGen::UsdGenPrimRef const& prim, usdGen::UsdGenHostDataRef const &host,
                      SdfPath const& description) {
    if (usdGenUsd::PathTable const* table = usdGenUsd::Paths(host))
        return usdGenUsd::PrimPath(prim, table);
    return prim.node == usdGenUsd::KeyOf(description)
        ? usdGenUsd::PrimPath(prim, description) : SdfPath();
}
SdfPath RenderPath(SdfPath const& description) {
    return description.AppendChild(TfToken("__usdGenRender"));
}
TfToken TypeName(HdSceneIndexPrim const& prim) {
    if (!prim.primType.IsEmpty()) return prim.primType;
    auto type = HdTokenDataSource::Cast(HdContainerDataSource::Get(prim.dataSource,
        HdDataSourceLocator(TfToken("__usdPrimInfo"), TfToken("typeName"))));
    return type ? type->GetTypedValue(0) : TfToken();
}
bool IsGroom(TfToken const& type) {
    return type == TfToken("UsdGenGroom") || type == TfToken("UsdGenDescription");
}
bool IsRenderControl(TfToken const& type) {
    return type == HdPrimTypeTokens->renderBuffer || type == HdPrimTypeTokens->camera;
}

HdContainerDataSourceHandle RenderDataSource() {
    return HdRetainedContainerDataSource::New();
}

SdfPath MaterialPath(SdfPath const& description) {
    return ::usdGenImaging::UsdGenTilePublisher::MaterialPath(description);
}

SdfPath ScalpShadowPath(SdfPath const& description) {
    return ::usdGenImaging::UsdGenTilePublisher::ScalpShadowPath(description);
}

SdfPath ScalpShadowMaterialPath(SdfPath const& description) {
    return ::usdGenImaging::UsdGenTilePublisher::ScalpShadowMaterialPath(description);
}

SdfPath ScalpShadowMaskPath(SdfPath const& description) {
    return ::usdGenImaging::UsdGenTilePublisher::ScalpShadowMaskPath(description);
}

SdfPath ScalpShadowMaskMaterialPath(SdfPath const& description) {
    return ::usdGenImaging::UsdGenTilePublisher::ScalpShadowMaskMaterialPath(description);
}

// The prim-level containers a synthetic tile must inherit from (or have
// masked by) its owning UsdGenDescription, because the scene indices that
// author them sit UPSTREAM of this one and never see the tiles (06 §4.1
// displayStyle row; hdx/selectionTracker.cpp:38-49 reads selections off the
// TERMINAL index, which is downstream of us, so republishing here is enough).
// materialBindings is in the set because the tile's binding is a FUNCTION of
// the inherited displayStyle (see DescriptionOverlay): moving the usdview
// complexity slider has to rebind the tile, not just re-repr it, or the hair
// material stays bound at the wire level and Storm fails to compile it.
// Built at library load, not on first use (no guarded function statics).
HdDataSourceLocatorSet const s_inheritedFromDescriptionLocators{
    HdLegacyDisplayStyleSchema::GetDefaultLocator(),
    HdSelectionsSchema::GetDefaultLocator(),
    HdMaterialBindingsSchema::GetDefaultLocator()};
HdDataSourceLocatorSet const& InheritedFromDescriptionLocators() {
    return s_inheritedFromDescriptionLocators;
}
HdDataSourceLocatorSet const s_universalLocators = HdDataSourceLocatorSet::UniversalSet();
HdDataSourceLocatorSet const s_noLocators;

// refineLevel of a prim-level container, or -1 when it states no opinion.
int RefineLevelOf(HdContainerDataSourceHandle const& container) {
    if (!container) return -1;
    if (HdIntDataSourceHandle const level =
            HdLegacyDisplayStyleSchema::GetFromParent(container).GetRefineLevel())
        return level->GetTypedValue(0);
    return -1;
}

// The all-purpose material the tile publisher bound, or an empty path.
SdfPath BoundMaterialPath(HdContainerDataSourceHandle const& tile) {
    HdMaterialBindingsSchema const bindings =
        HdMaterialBindingsSchema::GetFromParent(tile);
    if (!bindings.IsDefined()) return SdfPath();
    if (HdPathDataSourceHandle const path =
            bindings.GetMaterialBinding().GetPath())
        return path->GetTypedValue(0);
    return SdfPath();
}

// The value-preview material (usdGen:preview:*) a groom's tiles bind, or an
// empty path. Every tile of a description binds the same one, so the first
// answers for all; the prim exists exactly while it is bound.
SdfPath BoundPreviewMaterial(SdfPath const& description, TileMap const& tiles) {
    if (tiles.empty()) return SdfPath();
    SdfPath const bound = BoundMaterialPath(tiles.begin()->second);
    return ::usdGenImaging::UsdGenTilePublisher::IsPreviewMaterialPath(description, bound)
        ? bound : SdfPath();
}

// Null when the description states no opinion the tile has to inherit and the
// tile's own binding stands, so the common case allocates nothing and the tile
// data source is returned unwrapped.
HdContainerDataSourceHandle DescriptionOverlay(
    HdSceneIndexBaseRefPtr const& input, SdfPath const& description,
    SdfPath const& tilePath, HdContainerDataSourceHandle const& tile,
    bool stormMaterialPolicy) {
    if (!input) return nullptr;
    HdContainerDataSourceHandle const desc = input->GetPrim(description).dataSource;
    if (!desc) return nullptr;
    TfToken names[3];
    HdDataSourceBaseHandle values[3];
    size_t count = 0;
    for (TfToken const& name : {HdLegacyDisplayStyleSchema::GetSchemaToken(),
                                HdSelectionsSchema::GetSchemaToken()}) {
        if (HdDataSourceBaseHandle value = desc->Get(name)) {
            names[count] = name;
            values[count] = std::move(value);
            ++count;
        }
    }

    // Complexity parity with an unbound native UsdGeomBasisCurves. The
    // displayStyle above passes through UNCLAMPED, so Storm picks exactly the
    // repr the slider asks for (hdSt/basisCurves.cpp:320-343: 0 = WIRE lines,
    // 1 = RIBBON + HAIR normal, 2 = RIBBON + ROUND, 3 = HALFTUBE + ROUND).
    // The binding is what moves instead:
    //
    //   refineLevel 0  no materialBindings at all. The default hair shader
    //                  reads the ribbon orientation vector inData.Neye, which
    //                  the WIRE repr's curve vertex block does not declare
    //                  (basisCurves.glslfx:1212-1218) -> the material fails to
    //                  COMPILE, not just to shade. An AUTHORED binding is
    //                  hidden here too, because usdGen cannot know that
    //                  someone else's shader survives the wire repr either.
    //   refineLevel 1  the synthetic default binding is hidden, so the tile
    //                  falls back to Storm's flat displayColor shading exactly
    //                  like a native curve at Medium. An AUTHORED binding
    //                  wins from here up: the artist asked for it.
    //   refineLevel 2+ bound, as published.
    //
    // Upstream first: the slider's opinion, else the publication's fallback
    // (2, so a host with no opinion still gets shaded ribbons).
    int effective = RefineLevelOf(desc);
    if (effective < 0) effective = RefineLevelOf(tile);
    bool const authored =
        BoundMaterialPath(tile) !=
        ::usdGenImaging::UsdGenTilePublisher::DefaultMaterialPath(tilePath);
    // These repr restrictions belong to Storm. Applying them to MoonRay
    // discards an otherwise valid material at usdview's default Low setting.
    if (stormMaterialPolicy &&
        (effective == 0 || (effective == 1 && !authored))) {
        // A block, not an empty container: HdOverlayContainerDataSource MERGES
        // two containers of the same name, so an empty one would leave the
        // publisher's binding visible underneath. A block resolves to null
        // (hd/overlayContainerDataSource.cpp:94-97).
        names[count] = HdMaterialBindingsSchema::GetSchemaToken();
        values[count] = HdBlockDataSource::New();
        ++count;
    }

    if (count == 0) return nullptr;
    return HdRetainedContainerDataSource::New(count, names, values);
}

// The locators under which two publications of one tile differ. Containers
// are compared child by child and sampled values by content (VtArray equality
// short-cuts on shared storage), so an unchanged widths or colour array is not
// dirtied even when the publication rebuilt it. Under `primvars`, a primvar
// whose value alone changed dirties primvars/<name>/primvarValue (Hydra keeps
// its cached descriptor); any other change to it, such as its interpolation,
// dirties the whole primvar so the descriptor is read again.
void DiffTileDataSources(HdDataSourceBaseHandle const& a, HdDataSourceBaseHandle const& b,
                         HdDataSourceLocator const& at, HdDataSourceLocatorSet* out) {
    if (a == b) return;
    HdContainerDataSourceHandle const ca = HdContainerDataSource::Cast(a);
    HdContainerDataSourceHandle const cb = HdContainerDataSource::Cast(b);
    if (ca && cb) {
        TfTokenVector names = ca->GetNames();
        for (TfToken const& name : cb->GetNames())
            if (std::find(names.begin(), names.end(), name) == names.end())
                names.push_back(name);
        for (TfToken const& name : names)
            DiffTileDataSources(ca->Get(name), cb->Get(name), at.Append(name), out);
        return;
    }
    HdSampledDataSourceHandle const sa = HdSampledDataSource::Cast(a);
    HdSampledDataSourceHandle const sb = HdSampledDataSource::Cast(b);
    if (sa && sb && sa->GetValue(0.0f) == sb->GetValue(0.0f)) return;
    // Each publication blocks the absent motion primvars with a new block.
    if (HdBlockDataSource::Cast(a) && HdBlockDataSource::Cast(b)) return;
    TfToken const& primvars = HdPrimvarsSchema::GetSchemaToken();
    if (at.GetElementCount() >= 3 && at.GetFirstElement() == primvars &&
        at.GetLastElement() != HdPrimvarSchemaTokens->primvarValue)
        out->insert(HdDataSourceLocator(primvars, at.GetElement(1)));
    else
        out->insert(at);
}

// True when every dirtied locator lies in the scene globals container.
bool OnlySceneGlobals(HdDataSourceLocatorSet const& locators) {
    if (locators.IsEmpty()) return false;
    for (HdDataSourceLocator const& locator : locators)
        if (!locator.HasPrefix(HdSceneGlobalsSchema::GetDefaultLocator())) return false;
    return true;
}

// Whether a dirty can change a prim's resolved visibility.
bool TouchesVisibility(HdDataSourceLocatorSet const& locators) {
    return locators.IsEmpty() ||
        locators.Intersects(HdVisibilitySchema::GetDefaultLocator());
}

// Why a groom is dormant, or null when it is awake. A dormant groom is never
// captured or cooked, and its last-good tiles are held hidden; it still
// attaches its session once when first discovered. It is dormant while its
// Description resolves invisible (the input is flattened, so an invisible
// ancestor counts), or while a UsdGenGroom stands in for a Description it no
// longer has: with no active Description child and no operators of its own
// (on a stage only a Description carries usdGen:operatorOrder, served flat
// at the prim root like every mapped property) there is nothing to cook. A
// deactivated groom or Description needs no rule of its own: UsdImaging
// removes it from the input.
char const* DormantReason(HdSceneIndexBase const& input, HdSceneIndexPrim const& root,
                          SdfPath const& rootPath, SdfPath const& description) {
    if (description == rootPath && TypeName(root) == TfToken("UsdGenGroom") &&
        !HdContainerDataSource::Get(root.dataSource,
            HdDataSourceLocator(TfToken("operatorOrder"))))
        return "no active description";
    HdBoolDataSourceHandle const visibility = HdVisibilitySchema::GetFromParent(
        input.GetPrim(description).dataSource).GetVisibility();
    return visibility && !visibility->GetTypedValue(0.0f) ? "invisible" : nullptr;
}

// Overlaid on a hidden groom's tiles and scalp-shadow cap. The tiles keep the
// visibility they were cooked with, and a dormant groom is not re-cooked just
// to bake a new one.
HdContainerDataSourceHandle const s_hiddenOverlay = HdRetainedContainerDataSource::New(
    HdVisibilitySchema::GetSchemaToken(),
    HdVisibilitySchema::Builder()
        .SetVisibility(HdRetainedTypedSampledDataSource<bool>::New(false))
        .Build());
HdContainerDataSourceHandle const& HiddenOverlay() { return s_hiddenOverlay; }

// Whether an expression or native operator reads the live frame/time.
bool DescReadsTime(Desc const& desc) {
    auto const& registry = usdGen::UsdGenOpRegistry::Get();
    for (auto const& node : desc.nodes) {
        if (!node.enabled && node.expressionBindings.empty()) continue;
        usdGen::UsdGenOpId const id = registry.Find(usdGenUsd::ToToken(node.type));
        if (id != usdGen::UsdGenOpId::Invalid &&
            registry.Record(id).Has(usdGen::kUsdGenOpReadsTime |
                                    usdGen::kUsdGenOpSamplesFrameInputs))
            return true;
    }
    for (auto const& expression : desc.expressions)
        if (expression.source.find("$frame") != std::string::npos ||
            expression.source.find("$time") != std::string::npos)
            return true;
    return false;
}

// The stage dirties animated prims before the scene-globals index advances
// currentFrame. Read its time as well so that first notice is recognized as
// part of playback, rather than an authored edit at the previous frame.
std::optional<double> StageFrame(HdSceneIndexBaseRefPtr const& input) {
    std::set<HdSceneIndexBase const*> visited;
    std::vector<HdSceneIndexBaseRefPtr> stack{input};
    while (!stack.empty()) {
        auto current = std::move(stack.back());
        stack.pop_back();
        if (!current || !visited.insert(current.operator->()).second) continue;
        if (auto const* stage = dynamic_cast<UsdImagingStageSceneIndex const*>(current.operator->())) {
            UsdTimeCode const time = stage->GetTime();
            if (!time.IsDefault() && std::isfinite(time.GetValue())) return time.GetValue();
        }
        if (auto const* filter = dynamic_cast<HdFilteringSceneIndexBase const*>(current.operator->())) {
            auto inputs = filter->GetInputScenes();
            stack.insert(stack.end(), inputs.begin(), inputs.end());
        }
        if (auto const* enclosing = dynamic_cast<HdEncapsulatingSceneIndexBase const*>(current.operator->())) {
            auto inputs = enclosing->GetEncapsulatedScenes();
            stack.insert(stack.end(), inputs.begin(), inputs.end());
        }
    }
    return std::nullopt;
}

bool SameSurfaceCage(
    std::shared_ptr<const usdGen::UsdGenSurfaceCagePayload> const& a,
    std::shared_ptr<const usdGen::UsdGenSurfaceCagePayload> const& b) {
    if (a == b) return true;
    if (!a || !b) return false;
    // Hydra capture allocates a fresh payload even when the authored guide
    // cage is unchanged. Pointer identity is not a structural edit.
    return a->ownerIds == b->ownerIds && a->ownerDensities == b->ownerDensities &&
        a->ownerSeeds == b->ownerSeeds && a->ownerCvCounts == b->ownerCvCounts &&
        a->ownerEdgeBias == b->ownerEdgeBias &&
        a->ownerLengthProfileOffsets == b->ownerLengthProfileOffsets &&
        a->ownerLengthProfile == b->ownerLengthProfile &&
        a->normalizedT == b->normalizedT && a->triangles == b->triangles &&
        a->triangleOwnerIndices == b->triangleOwnerIndices &&
        a->triangleRootCharts == b->triangleRootCharts &&
        a->ownerChartCentroids == b->ownerChartCentroids &&
        a->ownerChartMeanRadii == b->ownerChartMeanRadii;
}

// A pose-only capture may replace an in-flight cook without invalidating its
// structural assumptions. An authored graph or topology edit must retain the
// existing immediate-cancel path. Deliberately ignored value changes are
// sampled points/transforms and params marked animated by the builder.
bool PlaybackCompatible(Desc const& a, Desc const& b) {
    if (a.description != b.description || a.terminal != b.terminal ||
        a.executionBackend != b.executionBackend || a.nodes.size() != b.nodes.size() ||
        a.surfaces.size() != b.surfaces.size() || a.curveSets.size() != b.curveSets.size() ||
        a.maps.size() != b.maps.size() || a.expressions.size() != b.expressions.size() ||
        a.geometries.size() != b.geometries.size() ||
        a.defaultWidth != b.defaultWidth || a.tileTarget != b.tileTarget ||
        a.curveBasis != b.curveBasis || a.timeCodesPerSecond != b.timeCodesPerSecond ||
        a.purpose != b.purpose || a.visibility != b.visibility ||
        a.materialPath != b.materialPath ||
        a.look.rootColor != b.look.rootColor || a.look.tipColor != b.look.tipColor ||
        a.look.rampColors != b.look.rampColors ||
        a.look.rampPositions != b.look.rampPositions ||
        a.look.rampInterpolation != b.look.rampInterpolation ||
        a.look.rampExponent != b.look.rampExponent ||
        a.look.bakeMode != b.look.bakeMode ||
        a.look.bakeTarget != b.look.bakeTarget ||
        a.look.bakePrimvar != b.look.bakePrimvar ||
        a.look.hueJitter != b.look.hueJitter ||
        a.look.valueJitter != b.look.valueJitter ||
        a.look.jitterSeed != b.look.jitterSeed ||
        a.preview.source != b.preview.source ||
        a.preview.colorMap != b.preview.colorMap ||
        a.preview.range != b.preview.range ||
        a.preview.evaluation != b.preview.evaluation ||
        a.preview.shading != b.preview.shading ||
        !a.validationErrors.empty() || !b.validationErrors.empty()) return false;
    // Unchanged density/length maps do not make a surface pose structural.
    // Compare their complete captured identity, including paint and reloads.
    // A gprim an expression samples still requires immediate commits until its
    // pose can be told from an edit.
    if (!a.geometries.empty()) return false;
    for (size_t i = 0; i != a.expressions.size(); ++i) {
        auto const& x = a.expressions[i]; auto const& y = b.expressions[i];
        if (x.path != y.path || x.source != y.source || x.outputs != y.outputs ||
            x.inputs.size() != y.inputs.size()) return false;
        for (size_t j = 0; j != x.inputs.size(); ++j)
            if (x.inputs[j].name != y.inputs[j].name ||
                x.inputs[j].targets != y.inputs[j].targets ||
                x.inputs[j].geometries != y.inputs[j].geometries ||
                x.inputs[j].maps != y.inputs[j].maps) return false;
    }
    for (size_t i = 0; i != a.maps.size(); ++i) {
        auto const& x = a.maps[i]; auto const& y = b.maps[i];
        if (x.path != y.path || x.type != y.type ||
            x.resolvedAssetPath != y.resolvedAssetPath ||
            x.textureGeneration != y.textureGeneration ||
            x.paintSurface != y.paintSurface || x.paintPrimvar != y.paintPrimvar ||
            x.paintInterpolation != y.paintInterpolation || x.paintValues != y.paintValues ||
            x.params.size() != y.params.size()) return false;
        // Immutable decoded pixels use textureGeneration as their identity.
        if (bool(x.imagePayload) != bool(y.imagePayload)) return false;
        for (size_t j = 0; j != x.params.size(); ++j)
            if (x.params[j].name != y.params[j].name ||
                x.params[j].animated != y.params[j].animated ||
                x.params[j].value != y.params[j].value) return false;
    }
    for (size_t i = 0; i != a.nodes.size(); ++i) {
        auto const& x = a.nodes[i]; auto const& y = b.nodes[i];
        if (x.path != y.path || x.type != y.type || x.mode != y.mode ||
            x.enabled != y.enabled || x.seed != y.seed || x.inputs != y.inputs ||
            x.references != y.references || x.curves != y.curves ||
            x.surfaces != y.surfaces || x.maps != y.maps ||
            x.mapBindings.size() != y.mapBindings.size() ||
            x.expressionBindings.size() != y.expressionBindings.size() ||
            x.params.size() != y.params.size() || x.ramps.size() != y.ramps.size()) return false;
        for (size_t j = 0; j != x.expressionBindings.size(); ++j) {
            // destinationShape follows from the native type and the literal.
            auto const& p = x.expressionBindings[j]; auto const& q = y.expressionBindings[j];
            if (p.expression != q.expression || p.output != q.output ||
                p.nativeType != q.nativeType || p.destination != q.destination ||
                p.domain != q.domain || p.literal != q.literal) return false;
        }
        for (size_t j = 0; j != x.params.size(); ++j) {
            auto const& p = x.params[j]; auto const& q = y.params[j];
            if (p.name != q.name || p.animated != q.animated ||
                (!p.animated && p.value != q.value)) return false;
        }
        for (size_t j = 0; j != x.mapBindings.size(); ++j)
            if (x.mapBindings[j].map != y.mapBindings[j].map ||
                x.mapBindings[j].relationship != y.mapBindings[j].relationship) return false;
        for (size_t j = 0; j != x.ramps.size(); ++j)
            if (x.ramps[j].knots != y.ramps[j].knots ||
                x.ramps[j].positions != y.ramps[j].positions ||
                x.ramps[j].colors != y.ramps[j].colors ||
                x.ramps[j].interpolation != y.ramps[j].interpolation) return false;
    }
    for (size_t i = 0; i != a.surfaces.size(); ++i) {
        auto const& x = a.surfaces[i]; auto const& y = b.surfaces[i];
        if (x.path != y.path || x.id != y.id ||
            x.faceVertexCounts != y.faceVertexCounts ||
            x.faceVertexIndices != y.faceVertexIndices ||
            x.points.size() != y.points.size() || x.subsetFaces != y.subsetFaces ||
            x.isSubset != y.isSubset || x.restPoints != y.restPoints ||
            x.restNormals != y.restNormals || x.restNormalDomain != y.restNormalDomain ||
            x.densityMultiplier != y.densityMultiplier ||
            x.subdivisionScheme != y.subdivisionScheme ||
            x.orientation != y.orientation ||
            x.interpolateBoundary != y.interpolateBoundary ||
            x.faceVaryingLinearInterpolation != y.faceVaryingLinearInterpolation ||
            x.triangleSubdivisionRule != y.triangleSubdivisionRule ||
            x.creaseMethod != y.creaseMethod ||
            x.holeIndices != y.holeIndices || x.creaseIndices != y.creaseIndices ||
            x.creaseLengths != y.creaseLengths ||
            x.cornerIndices != y.cornerIndices ||
            x.creaseSharpnesses != y.creaseSharpnesses ||
            x.cornerSharpnesses != y.cornerSharpnesses) return false;
        if (x.uv != y.uv || x.restFromCurrentPoints != y.restFromCurrentPoints ||
            x.velocities != y.velocities) return false;
    }
    for (size_t i = 0; i != a.curveSets.size(); ++i) {
        auto const& x = a.curveSets[i]; auto const& y = b.curveSets[i];
        if (x.path != y.path || x.role != y.role || x.curveRole != y.curveRole ||
            x.type != y.type || x.basis != y.basis || x.wrap != y.wrap ||
            x.widthsInterpolation != y.widthsInterpolation ||
            x.curveVertexCounts != y.curveVertexCounts || x.curveId != y.curveId ||
            x.skinPrim != y.skinPrim || x.points.size() != y.points.size() ||
            x.authoredPlanes.size() != y.authoredPlanes.size() ||
            !SameSurfaceCage(x.surfaceCage, y.surfaceCage) || x.rest != y.rest ||
            x.restFromCurrentPoints != y.restFromCurrentPoints ||
            x.widths != y.widths || x.skinPrimUv != y.skinPrimUv ||
            x.rootFrame != y.rootFrame || x.frozenEpoch != y.frozenEpoch) return false;
        for (size_t j = 0; j != x.authoredPlanes.size(); ++j)
            if (x.authoredPlanes[j].name != y.authoredPlanes[j].name ||
                x.authoredPlanes[j].type != y.authoredPlanes[j].type ||
                x.authoredPlanes[j].domain != y.authoredPlanes[j].domain ||
                x.authoredPlanes[j].arity != y.authoredPlanes[j].arity ||
                x.authoredPlanes[j].floatValues != y.authoredPlanes[j].floatValues ||
                x.authoredPlanes[j].intValues != y.authoredPlanes[j].intValues) return false;
    }
    return true;
}

// A resident rest groom admits surface-point poses only. Changes to guide
// positions or rest-space transforms still rebuild its styling input.
bool AnimationCompatible(Desc const& a, Desc const& b) {
    if (a.xformMatrix != b.xformMatrix) return false;
    for (size_t i=0; i!=a.surfaces.size(); ++i)
        if (a.surfaces[i].worldMatrix != b.surfaces[i].worldMatrix) return false;
    for (size_t i=0; i!=a.curveSets.size(); ++i)
        if (a.curveSets[i].points != b.curveSets[i].points ||
            a.curveSets[i].worldMatrix != b.curveSets[i].worldMatrix) return false;
    for (size_t i=0; i!=a.nodes.size(); ++i)
        for (size_t j=0; j!=a.nodes[i].params.size(); ++j)
            if (a.nodes[i].params[j].value != b.nodes[i].params[j].value) return false;
    return true;
}

// Records actual builder reads, including missing targets and GeomSubset
// parent meshes. No live data-source handle enters the owner catalog.
class RecordingInput final : public HdSceneIndexBase {
public:
    explicit RecordingInput(HdSceneIndexBaseRefPtr input) : input(std::move(input)) {}
    HdSceneIndexPrim GetPrim(SdfPath const& path) const override {
        paths.insert(path);
        return input->GetPrim(path);
    }
    SdfPathVector GetChildPrimPaths(SdfPath const& path) const override {
        paths.insert(path);
        return input->GetChildPrimPaths(path);
    }
    std::shared_ptr<const SdfPathVector> Dependencies(Desc const& desc) const {
        // Some adapter aggregates transport referenced values directly,
        // without a separate GetPrim through this recording facade.
        for (auto const& expression : desc.expressions) {
            paths.insert(expression.path);
            // geoSampler()/ptex() inputs: an edit of any target (or of a gprim
            // found beneath one) re-captures and recooks this groom.
            for (auto const& sampled : expression.inputs) {
                for (auto const& path : sampled.targets) paths.insert(path.GetPrimPath());
                for (auto const& path : sampled.geometries) paths.insert(path);
                for (auto const& path : sampled.maps) paths.insert(path);
            }
        }
        for (auto const& node : desc.nodes) {
            for (auto const& binding : node.expressionBindings) paths.insert(binding.expression.GetPrimPath());
            for (auto const& path : node.references) paths.insert(path.GetPrimPath());
        }
        // The previewed expression, map or operator recolours the strands.
        paths.insert(desc.preview.source.GetPrimPath());
        paths.erase(SdfPath());
        return std::make_shared<const SdfPathVector>(paths.begin(), paths.end());
    }
private:
    HdSceneIndexBaseRefPtr input;
    mutable std::set<SdfPath> paths;
};
}

struct UsdGenGroomSceneIndex::_Ingress {
    struct SourceEntry { SdfPath path; TfToken type; };
    struct Input {
        SdfPath root, description;
        Key key;
        std::shared_ptr<const Desc> desc;
        std::shared_ptr<const SdfPathVector> dependencies;
        std::shared_ptr<const CaptureCache> cache;
        bool authoredRender = false;
        // Dormant (see DormantReason): nothing was captured, so desc, cache
        // and dependencies are empty and the member keeps its previous ones.
        bool dormant = false;
    };
    uint64_t sequence = 0;
    int device = -2;
    double frame = 0;
    // True once this ingress sampled HdsiSceneGlobals currentFrame. A default
    // frame of 0 is a real time, so Apply cannot treat "unset" as zero.
    bool frameObserved = false;
    std::optional<double> stageFrame;
    bool initial = false, failed = false;
    // A pressure-deferred ingress intentionally re-discovers the complete
    // synthetic catalog; it must not take the dependency-only fast path.
    bool forceFullDiscovery = false;
    bool recoverSourceNamespace = false;
    bool sourceFull = false;
    bool fullPopulation = true;
    // Async pass-through: the frontend already forwarded `dirtied` downstream
    // when it arrived (see _PrimsDirtied), so Apply advances the source stamps
    // without recording locators for the drain to send a second time.
    bool dirtiedDelivered = false;
    // Resident animation poses are published with their upstream dirty, on
    // this frontend turn. Only Apply is awaited, never its asynchronous cooks.
    bool synchronousAnimation = false;
    SdfPathVector captureRoots;
    Added added;
    Removed removed;
    Dirtied dirtied;
    std::vector<Input> inputs;
    std::vector<SourceEntry> source;
};

namespace {
// A one-shot latch parked on a word (parkingWord.h).
struct ParkLatch {
    std::atomic<uint32_t> open{0};
    void Open() {
        open.store(1, std::memory_order_release);
        usdGen::UsdGenUnparkAll(open);
    }
    void Wait() {
        while (!open.load(std::memory_order_acquire)) usdGen::UsdGenParkWhileEqual(open, 0);
    }
};
// Test-only gates exercise the final-reference -> cleanup-enqueue gap. They
// allocate no production wait path: a deleter consults them only when armed.
struct TestFinalDeleterGate {
    ParkLatch entered, release;
    std::atomic<bool> claimed{false};
    void Pause() {
        entered.Open();
        release.Wait();
    }
};
struct TestDrainWaitGate {
    ParkLatch entered;
    void Signal() { entered.Open(); }
};
// Leaked cells: a deleter consults them during static destruction too.
std::atomic<::usdGen::UsdGenSharedCell<TestFinalDeleterGate> *> s_testFinalDeleterGate{nullptr};
::usdGen::UsdGenSharedCell<TestFinalDeleterGate> &FinalDeleterGate()
{
    return ::usdGen::UsdGenLazyLeaked(s_testFinalDeleterGate);
}
std::atomic<::usdGen::UsdGenSharedCell<TestDrainWaitGate> *> s_testDrainWaitGate{nullptr};
::usdGen::UsdGenSharedCell<TestDrainWaitGate> &DrainWaitGate()
{
    return ::usdGen::UsdGenLazyLeaked(s_testDrainWaitGate);
}
}

// Constructed after the store: scenes close before store/retirement teardown.
// Every scene has its OWN pipeline on the shared runtime.
struct UsdGenSceneService {
    struct RetirementRecord {
        ParkLatch completion;  // opened once Done; waiters park on it
        std::atomic<bool> pending{true};
        static std::atomic<uint64_t> liveCount;
        RetirementRecord() { liveCount.fetch_add(1, std::memory_order_relaxed); }
        ~RetirementRecord() { Done(); liveCount.fetch_sub(1, std::memory_order_relaxed); }
        void Done() {
            if (pending.exchange(false)) completion.Open();
        }
        void Wait() { completion.Wait(); }
        // Called only with a strong live State after all its work is gone.
        void Disarm() { Done(); }
    };
    struct Entry {
        std::weak_ptr<UsdGenGroomSceneIndex::_State> state;
        std::shared_ptr<RetirementRecord> retirement;
    };
    using Entries = std::vector<Entry>;
    usdGen::UsdGenExecutionRuntime runtime{8};
    // State destruction can wait during Pipeline shutdown, so it runs as a
    // `cleanup` task (concurrently), never inline on the final-reference thread.
    ::usdGenImaging::UsdGenCleanupQueue cleanup;
    // Registered scenes: a copy-on-write vector installed by CAS. Readers
    // (playback status, drains, counts) load it and never wait.
    ::usdGen::UsdGenSharedCell<Entries const> registered{std::make_shared<Entries const>()};
    std::atomic<uint64_t> playbackLifecycle{0}, playbackLive{0};
    UsdGenSceneService() = default;
    ~UsdGenSceneService();
    void Retire(std::function<void()> action) noexcept {
        try { cleanup.Post(std::move(action)); }
        catch (...) { std::terminate(); }
    }
    // Called at the end of the scene-index constructor, while it still holds
    // its State strongly: the State's deleter (and so Erase) cannot run
    // before this returns. The entry retains the record through the
    // final-reference -> cleanup-enqueue gap.
    void Register(Entry entry) {
        ::usdGen::UsdGenCowUpdate(registered, [&](Entries& e) { e.push_back(entry); });
    }
    void Erase(std::shared_ptr<RetirementRecord> record) {
        Remove(record.get());
        // A Drain wait returning now also guarantees a following
        // registry snapshot cannot retain this completed entry.
        record->Done();
    }
    void Remove(RetirementRecord* record) {
        ::usdGen::UsdGenCowUpdateIf(registered, [&](Entries& e) {
            auto const end = std::remove_if(e.begin(), e.end(),
                [&](Entry const& entry) { return entry.retirement.get() == record; });
            if (end == e.end()) return false;
            e.erase(end, e.end());
            return true;
        });
    }
    Entries Snapshot() const {
        auto const current = registered.Load();
        return current ? *current : Entries{};
    }
    void Barrier() { (void)Snapshot(); }
    size_t RetainedStateCount() { return Snapshot().size(); }
    size_t LiveStateCount() {
        auto entries = Snapshot();
        size_t count = 0;
        for (auto const& entry : entries) if (entry.state.lock()) ++count;
        return count;
    }
    static uint64_t RetirementRecordCount() {
        return RetirementRecord::liveCount.load(std::memory_order_acquire);
    }
    void DrainRetired();
};
std::atomic<uint64_t> UsdGenSceneService::RetirementRecord::liveCount{0};
namespace {
std::atomic<UsdGenSceneService*> s_sceneService{nullptr};
UsdGenSceneService& SceneService() {
    (void)::usdGenImaging::UsdGenSessionStore::GetInstance();
    // Intentionally leaked, like the process-lifetime registries in
    // executionRetirement.cpp, so that ~UsdGenSceneService does not run during
    // static destruction.
    //
    // That destructor quiesces through the scheduled actors and through each
    // scene's pipeline. Every one of those steps needs some other thread to
    // execute a posted task, and by the time atexit handlers run on Windows
    // the worker threads are gone: the posted task is never executed (a
    // task put to the registry node and given two seconds with no help was
    // still unexecuted) and the wait for it spins at 100% CPU for as long as
    // the process is allowed to live. A flow graph's wait_for_all only runs
    // the tasks belonging to that graph, so a reply-graph wait -- Snapshot's,
    // and UsdGenExecutionPipeline::Await's -- cannot rescue itself by running
    // the work it is waiting for.
    //
    // Leaking removes the need for that quiesce instead of papering over it:
    // the service now outlives every handle rather than racing them, so the
    // deleter's "service already gone" path is simply never taken, and the OS
    // reclaims the mapping at process death. Scenes torn down while the
    // process is live are unaffected -- they retire through the actors as
    // before, with the workers running.
    return ::usdGen::UsdGenLazyLeaked(s_sceneService);
}
}

struct UsdGenGroomSceneIndex::_State : std::enable_shared_from_this<_State> {
    // All replies which an accepted attachment may need are admitted as one
    // bundle before AttachAsync starts.  A later public command flood can
    // therefore never strand a session attachment or its callback removal.
    struct AttachmentReplies {
        Pipeline::CommandTicket attachAck;
        Pipeline::CommandTicket detachAck;
        Pipeline::CommandTicket unregisterAck;
        Pipeline::CommandTicket sourceAttach;
        Pipeline::CommandTicket sourceDetach;
        Pipeline::CommandTicket sourceRegister;
        Pipeline::CommandTicket sourceUnregister;
        Pipeline::CommandMailbox republish;
        Pipeline::CommandMailbox directProgress;
        explicit operator bool() const noexcept {
            return attachAck && detachAck && unregisterAck && sourceAttach &&
                sourceDetach && republish && directProgress;
        }
    };
    struct Groom {
        uint64_t id = 0, captured = 0;
        // Incremented for every attachment attempt and release.  A key can
        // return to an equal value (A -> B -> A), so key/handle equality is
        // not sufficient to admit delayed store or session callbacks.
        uint64_t attachmentEpoch = 0;
        bool alive = true, authoredRender = false;
        // dormant: the last ingress found the groom hidden or without an
        // active Description, so it is neither captured nor cooked. hidden:
        // its tiles are published invisible. Going dormant hides at once;
        // waking reveals only when the cook that woke it completes, so the
        // tiles never show geometry from before the groom was hidden.
        bool dormant = false, hidden = false;
        SdfPath root, description;
        Key key;
        SessionHandle session;
        int callback = -1, device = -2;
        // A subscription can publish indefinitely.  Its command mailbox owns
        // one durable owner-ingress credit and replaces an undelivered payload
        // with the newest immutable snapshot rather than growing a queue.
        std::shared_ptr<AttachmentReplies> replies;
        double frame = 0;
        std::optional<double> stageFrame;
        std::shared_ptr<const Desc> desc;
        std::shared_ptr<const SdfPathVector> dependencies;
        std::shared_ptr<const CaptureCache> cache;
        std::shared_ptr<const usdGenImaging::UsdGenDirtyRouter> router;
        // Value-only dirt the router resolved since the last cook request;
        // the next Cook posts it with the recaptured descriptor.
        usdGen::UsdGenPendingDirty routed;
        std::shared_ptr<const TileMap> tiles = std::make_shared<const TileMap>();
        // Tiles shown before the current provisional cook. A failed or
        // superseded attempt restores this exact immutable baseline.
        std::shared_ptr<const TileMap> progressBaseline;
        std::shared_ptr<const usdGen::UsdGenScalpShadowPublication> progressScalpBaseline;
        uint64_t progressScalpDigest = 0;
        uint64_t progressEpoch = 0, progressSequence = 0;
        bool progressActive = false;
        bool progressWasHidden = false;
        // This description's own scalp-shadow cap, as the bake published it.
        // Null when the generation carries none. PublishSnapshot sums the caps
        // of every description over the same surface into the one it shows.
        std::shared_ptr<const usdGen::UsdGenScalpShadowPublication> scalpShadow;
        uint64_t scalpDigest = 0;
        // The instancer of an Instances terminal; null for curves.
        std::shared_ptr<const InstancesShown> instances;
        // sessionGeneration is reset when an isolated CUDA session replaces a
        // shared CPU session.  Keeping it separate retains last-good ordinary
        // BasisCurves tiles while unimplemented device publication is rejected.
        int64_t generation = -1;
        int64_t sessionGeneration = -1;
        double publishedFrame = 0;
        // Async playback retains one running cook and one latest requested
        // frame. A frame ingress never repeatedly supersedes the running
        // result; edits and structural changes still use immediate commits.
        uint32_t activeCooks = 0;
        uint64_t deferredCook = 0;
        // An edit that is incompatible with the in-flight descriptor fences
        // both its completion and the session's independent republish relay.
        uint64_t structuralRevision = 0;
        bool structuralPending = false;
        bool playbackFailed = false;
        std::shared_ptr<const ::usdGenImaging::RbfAnimation> animation;
        uint64_t animationPose = 0;
        bool animationNeedsSettle = false, animationSettling = false;
        std::chrono::steady_clock::time_point lastAnimationPose;
    };
    struct View {
        uint64_t id = 0;
        SdfPath root, description;
        std::shared_ptr<const TileMap> tiles;
        int64_t generation;
        double publishedFrame = 0;
        std::shared_ptr<const SdfPathVector> dependencies;
        std::shared_ptr<const CaptureCache> cache;
        double frame = 0;
        // The description's expressions read $frame or $time, so a change of
        // the scene globals' current frame alone changes its result.
        bool readsTime = true;
        // usdGen:look:* carried to the synthetic default material. The tile
        // bakes only rootColor (into displayColor); the tip colour, ramp
        // exponent and jitter reach Storm through the material's parameters,
        // so the View has to carry them to GetPrim().
        usdGen::UsdGenLookDesc look;
        // This description's own cap, as baked.
        std::shared_ptr<const usdGen::UsdGenScalpShadowPublication> scalpRaw;
        bool dormant = false, hidden = false;
        // The cap this description SHOWS and the identity of its contents:
        // the sum of every visible description's cap over the same surface,
        // carried by the first of them only (PublishSnapshot), with its sample
        // mask beside it. The prims are served from here, and nothing else
        // would tell Hydra they changed.
        uint64_t scalpDigest = 0;
        uint32_t activeCooks = 0;
        uint64_t deferredCook = 0;
        bool structuralPending = false, progressActive = false, playbackFailed = false;
        // Shown-cap handles; null until ShowScalpShadows sums the caps.
        HdContainerDataSourceHandle scalpShadow, scalpMask;
        std::shared_ptr<const ::usdGenImaging::RbfAnimation> animation;
        std::shared_ptr<const InstancesShown> instances;
    };
    struct Snapshot {
        std::vector<View> members;
        uint64_t capturedThrough = 0;
        bool captureTrusted = true;
        bool populationInitialized = false;
        uint64_t publicationSerial = 0, outstandingHolds = 0;
        double sceneFrame = 0;
        struct SourceValue {
            TfToken type;
            uint64_t stamp = 0;
            // Everything dirtied after stamp `since`, up to `stamp`. A
            // frontend showing a value stamped `since` or later forwards just
            // these; an older one, or a value re-announced by discovery
            // (universal here), dirties the whole prim.
            uint64_t since = 0;
            HdDataSourceLocatorSet locators = HdDataSourceLocatorSet::UniversalSet();

            // Records the input dirty `dirtied` at `seq`. `shown` is the
            // stamp of this value in the snapshot the frontend displays.
            void Dirty(uint64_t seq, HdDataSourceLocatorSet const& dirtied, uint64_t shown) {
                if (stamp <= shown) {
                    since = stamp;
                    locators = dirtied;
                } else {
                    locators.insert(dirtied);
                }
                stamp = seq;
            }
            // What a frontend showing `shown` must dirty to reach this value.
            HdDataSourceLocatorSet const& DirtySince(uint64_t shown) const {
                return shown >= since ? locators : s_universalLocators;
            }
        };
        std::shared_ptr<const std::map<SdfPath, SourceValue>> source;
        SourceValue rootValue;
        Snapshot()
            : source(std::make_shared<const std::map<SdfPath, SourceValue>>()) {}
    };
    // catalog is owner-written/capture-read. visible is only installed by
    // the serialized Hydra frontend immediately before its matching notice.
    ::usdGen::UsdGenSharedCell<const Snapshot> catalog{std::make_shared<const Snapshot>()};
    ::usdGen::UsdGenSharedCell<const Snapshot> visible{std::make_shared<const Snapshot>()};
    // The owner replaces this single presentation target.  There is no
    // historical notice queue: a stalled async consumer retains at most the
    // newest immutable snapshot and the frontend computes its complete delta
    // from the snapshot it actually displayed.
    ::usdGen::UsdGenSharedCell<const Snapshot> pending;
    HdSceneIndexBasePtr recipient; // initialized before admission; weak
    usdGen::UsdGenExecutionSequenceWindow sequences;
    std::atomic<bool> closing{false};
    std::atomic<bool> quiesced{false};
    std::atomic<bool> asyncAllowed{false};
    bool const progressiveRenderer;
    // An input notice that cannot enter the bounded owner immediately
    // requests one later authoritative namespace/synthetic rescan.  It
    // deliberately has no sequence:
    // no waiter may depend on work that was never admitted.
    std::atomic<bool> deferredFullCapture{false};
    // asyncPoll recovery back-off (see _SystemMessage): the steady-clock
    // tick before which a poll must not retry after a THROWING recovery
    // capture, the consecutive-failure count that sizes the back-off, and
    // a warn-once latch.
    std::atomic<int64_t> pollRecoveryNotBefore{0};
    std::atomic<uint32_t> pollRecoveryFailures{0};
    std::atomic<bool> pollRecoveryWarned{false};
    // Owner-only state below.
    std::map<SdfPath, std::shared_ptr<Groom>> members;
    std::map<SdfPath, uint64_t> events, tombstones;
    uint64_t nextId = 0, completedPrefix = 0;
    std::map<uint64_t, size_t> holds;
    struct Waiter { uint64_t watermark; std::function<void()> done; };
    std::vector<Waiter> waiters;
    bool closeProcessed = false;
    bool captureTrusted = true;
    // Owner-queued input namespace baseline.  It intentionally advances with
    // catalog packets, not frontend delivery, so a held observer cannot make
    // a later recovery diff against a stale external snapshot.
    std::shared_ptr<const std::map<SdfPath, Snapshot::SourceValue>> source =
        std::make_shared<const std::map<SdfPath, Snapshot::SourceValue>>();
    bool sourceKnown = false;
    bool populationInitialized = false;
    uint64_t publicationSerial = 0;
    uint64_t sceneFrameSequence = 0;
    double sceneFrame = 0;
    uint64_t sourceThrough = 0;
    Snapshot::SourceValue rootValue;
    std::atomic<uint64_t> captureCount{0};
    std::atomic<uint64_t> cookCount{0};
    static std::atomic<uint64_t>& ProcessCooks() {
        static std::atomic<uint64_t> count{0};
        return count;
    }
    static std::atomic<uint64_t>& ProcessPublishes() {
        static std::atomic<uint64_t> count{0};
        return count;
    }
    uint64_t captureTrustSequence = 0;
    std::vector<TfWeakPtr<Session>> usedSessions;
    std::unique_ptr<Pipeline> owner; // removed at process shutdown, even if public index survives
    // Destruction must be able to enqueue Close even when ordinary command
    // admission is saturated.  Keep this credit from construction onward.
    Pipeline::CommandTicket closeTicket;
    std::vector<Pipeline::CommandTicket> testHeldCredits;

    explicit _State(usdGen::UsdGenExecutionRuntime& runtime,
                    bool progressive)
        : sequences(s_testSequenceCapacity.load(std::memory_order_acquire)),
          progressiveRenderer(progressive),
          owner(new Pipeline(runtime, 4096,
                             s_testCommandCapacity.load(std::memory_order_acquire))) {
        closeTicket = owner->ReserveCommandTicket();
        if (!closeTicket)
            throw std::runtime_error("usdGen groom owner requires command capacity for shutdown");
    }
    ~_State() { if (owner) owner->Shutdown(); }
    auto SnapshotValue() const { return catalog.Load(); }
    auto VisibleSnapshot() const { return visible.Load(); }
    // The scalp-shadow caps shown, by lattice: what they were built from and
    // the data sources built, so a snapshot whose caps did not change reuses
    // them instead of summing and packing ~10^5 points again. Owner-thread only,
    // like `members`.
    struct ShownCap {
        uint64_t inputs = 0;
        HdContainerDataSourceHandle shadow, mask;
    };
    std::map<std::pair<uint64_t, uint64_t>, ShownCap> shownCaps;

    // One cap per emitting surface. Every description bakes a cap over the
    // surface it grows from, and stacking one translucent cap per description
    // fails twice over: Storm's OIT resolve keeps eight layers per pixel, so a
    // head under nine descriptions loses shadow, and the opaque sample mask
    // that fixes the fringe a strand leaves across shadowed skin needs the
    // TOTAL darkening in one place -- masks from separate caps would union
    // their samples instead of multiplying. Caps that share a lattice are
    // therefore summed (UsdGenMergeScalpShadows) and shown by the first of
    // their descriptions by path, so the prim does not move when another
    // joins; the others show none. A hidden or dormant description's hair is
    // not drawn, so its shadow is left out.
    void ShowScalpShadows(std::vector<View>& members) {
        using Publisher = ::usdGenImaging::UsdGenTilePublisher;
        int const levels = Publisher::ScalpShadowMaskLevels();
        std::map<std::pair<uint64_t, uint64_t>, std::vector<size_t>> groups;
        for (size_t i = 0; i < members.size(); ++i) {
            View const& v = members[i];
            if (!v.scalpRaw || v.scalpRaw->IsEmpty() || v.hidden || v.dormant) continue;
            uint64_t const lattice = v.scalpRaw->latticeKey;
            // A cap with no lattice key cannot be summed; it shows alone.
            groups[lattice ? std::make_pair(lattice, uint64_t(0))
                           : std::make_pair(uint64_t(0), v.id)].push_back(i);
        }
        auto mix = [](uint64_t* h, uint64_t v) {
            *h ^= v + 0x9e3779b97f4a7c15ull + (*h << 6) + (*h >> 2);
            *h ^= *h >> 30; *h *= 0xbf58476d1ce4e5b9ull;
            *h ^= *h >> 27; *h *= 0x94d049bb133111ebull;
            *h ^= *h >> 31;
        };
        auto mixFloat = [&](uint64_t* h, float f) {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            mix(h, bits);
        };
        std::map<std::pair<uint64_t, uint64_t>, ShownCap> next;
        for (auto& group : groups) {
            std::vector<size_t>& indices = group.second;
            std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
                return members[a].description < members[b].description;
            });
            View& owner = members[indices.front()];
            // Everything the shown prims are built from. The digest also
            // stands for the prims' identity in the publication diff.
            uint64_t inputs = 0x6a09e667f3bcc909ull;
            mix(&inputs, uint64_t(levels));
            mix(&inputs, std::hash<std::string>()(owner.description.GetString()));
            mix(&inputs, std::hash<std::string>()(owner.scalpRaw->purpose.GetString()));
            mix(&inputs, std::hash<std::string>()(owner.scalpRaw->visibility.GetString()));
            for (size_t i : indices) {
                mix(&inputs, members[i].scalpRaw->digest);
                GfVec3f const albedo = Publisher::ScalpShadowAlbedo(members[i].look);
                for (int c = 0; c < 3; ++c) mixFloat(&inputs, albedo[c]);
            }
            ShownCap shown;
            auto cached = shownCaps.find(group.first);
            if (cached != shownCaps.end() && cached->second.inputs == inputs) {
                shown = cached->second;
            } else {
                usdGen::UsdGenScalpShadowPublication merged;
                if (indices.size() > 1) {
                    std::vector<usdGen::UsdGenScalpShadowContribution> parts;
                    for (size_t i : indices)
                        parts.push_back({members[i].scalpRaw.get(),
                                         Publisher::ScalpShadowAlbedo(members[i].look)});
                    merged = usdGen::UsdGenMergeScalpShadows(parts);
                } else {
                    merged = *owner.scalpRaw;
                }
                shown.inputs = inputs;
                if (!merged.IsEmpty()) {
                    shown.shadow = Publisher::BuildScalpShadowDataSource(
                        merged, owner.description, owner.generation);
                    if (levels > 1)
                        shown.mask = Publisher::BuildScalpShadowDataSource(
                            merged, owner.description, owner.generation, true,
                            Publisher::ScalpShadowMaskMaterialPath(owner.description));
                }
            }
            owner.scalpShadow = shown.shadow;
            owner.scalpMask = shown.mask;
            owner.scalpDigest = shown.shadow ? inputs : 0;
            next.emplace(group.first, std::move(shown));
        }
        shownCaps.swap(next);
    }
    std::shared_ptr<const Snapshot> PublishSnapshot() {
        auto next = std::make_shared<Snapshot>();
        next->capturedThrough = completedPrefix;
        next->captureTrusted = captureTrusted;
        next->populationInitialized = populationInitialized;
        next->publicationSerial = ++publicationSerial;
        next->sceneFrame = sceneFrame;
        for (auto const& hold : holds) next->outstandingHolds += hold.second;
        next->source = source;
        next->rootValue = rootValue;
        for (auto const& item : members) {
            auto const& g = *item.second;
            next->members.push_back({g.id, g.root, g.description, g.tiles, g.generation,
                                     g.publishedFrame,
                                     g.dependencies, g.cache, g.frame,
                                     !g.desc || DescReadsTime(*g.desc),
                                     g.desc ? g.desc->look : usdGen::UsdGenLookDesc(),
                                     g.scalpShadow, g.dormant, g.hidden, g.scalpDigest,
                                     g.activeCooks, g.deferredCook, g.structuralPending,
                                     g.progressActive, g.playbackFailed});
            next->members.back().animation = g.animation;
            next->members.back().instances = g.instances;
        }
        ShowScalpShadows(next->members);
        auto result = std::shared_ptr<const Snapshot>(std::move(next));
        catalog.Store(result);
        return result;
    }
    void QueuePublication(Added = {}, Removed = {}, Dirtied = {}) {
        // The exchange releases every superseded snapshot (and its TileMap
        // owners) immediately when no reader still holds it.
        pending.Store(PublishSnapshot());
    }
    bool Post(Pipeline::CommandTicket&& ticket, std::function<void()> command,
              std::function<void()> onCancel = {}) {
        return owner->PostCommand(std::move(ticket), std::move(command), std::move(onCancel));
    }
    bool Post(std::function<void()> command) {
        return owner->PostCommand(std::move(command));
    }
    void CheckWaiters() {
        auto it = waiters.begin();
        while (it != waiters.end()) {
            bool ready = (!closing.load() || closeProcessed) && completedPrefix >= it->watermark &&
                (holds.empty() || holds.begin()->first > it->watermark);
            if (!ready) { ++it; continue; }
            auto done = std::move(it->done);
            it = waiters.erase(it);
            done();
        }
    }
    void Hold(uint64_t seq) { ++holds[seq]; }
    void Release(uint64_t seq) {
        auto it = holds.find(seq);
        if (it == holds.end() || it->second == 0) std::terminate();
        if (--it->second == 0) holds.erase(it);
        QueuePublication();
        CheckWaiters();
    }
    void CompleteIngress(uint64_t seq) {
        if (!sequences.Complete(seq)) std::terminate();
        completedPrefix = sequences.CompletedThrough();
        // Every capture at/below this prefix has arrived. Its suppression
        // history is no longer needed by any delayed ingress.
        auto prune = [this](auto& history) {
            for (auto it = history.begin(); it != history.end();)
                if (it->second <= completedPrefix) it = history.erase(it);
                else ++it;
        };
        prune(events);
        prune(tombstones);
        // Catalog reuse is safe only after every earlier capture has been
        // applied. Publication callbacks do not advance this source watermark.
        QueuePublication();
        CheckWaiters();
    }
    void Synchronize() {
        if (quiesced.load()) return;
        auto self = shared_from_this();
        const uint64_t watermark = sequences.LastIssued();
        auto ticket = std::make_shared<Pipeline::CommandTicket>(
            owner->ReserveCommandTicket());
        if (!*ticket)
            throw std::runtime_error("usdGen groom owner saturated before synchronize admission");
        owner->Await([self, watermark, ticket](std::function<void()> done) {
            if (!self->Post(std::move(*ticket), [self, watermark, done] {
                self->waiters.push_back({watermark, done});
                self->CheckWaiters();
            }, [done] { done(); }))
                done();
        });
    }
    bool Current(std::shared_ptr<Groom> const& g) const {
        auto it = members.find(g->root);
        return g->alive && it != members.end() && it->second == g;
    }
    void RememberSession(SessionHandle const& session) {
        TfWeakPtr<Session> candidate = TfCreateWeakPtr(session.operator->());
        bool found = false;
        for (auto it = usedSessions.begin(); it != usedSessions.end();) {
            if (it->IsExpired()) { it = usedSessions.erase(it); continue; }
            if (*it == candidate) found = true;
            ++it;
        }
        if (!found) usedSessions.push_back(std::move(candidate));
    }
    bool NewerEvent(SdfPath const& path, uint64_t seq) const {
        for (auto const& e : events)
            if (e.second > seq && (path.HasPrefix(e.first) || e.first.HasPrefix(path))) return true;
        return false;
    }
    bool RemovedSince(SdfPath const& root, uint64_t seq) const {
        for (auto const& e : tombstones)
            if (root.HasPrefix(e.first) && e.second >= seq) return true;
        return false;
    }
    void Notify(Added const& added, Removed const& removed, Dirtied const& dirtied) {
        if (closing.load()) return;
        // Owner callbacks never enter Hydra observers.  The immutable packet
        // is delivered by the serialized frontend on a synchronous ingress or
        // negotiated asyncPoll boundary.
        QueuePublication(added, removed, dirtied);
    }
    void Detach(SessionHandle session, Key key, uint64_t seq,
                Pipeline::CommandTicket&& sourceTicket,
                Pipeline::CommandTicket&& replyTicket) {
        if (!session) return;
        Hold(seq);
        auto self = shared_from_this();
        auto reply = std::make_shared<Pipeline::CommandTicket>(std::move(replyTicket));
        bool accepted = false;
        try {
            accepted = ::usdGenImaging::UsdGenSessionStore::GetInstance().DetachAsync(
                std::move(sourceTicket), key, session,
                [self, session, seq, reply] {
                    (void)self->Post(std::move(*reply), [self, session, seq] { self->Release(seq); },
                                      [self, seq] { self->Release(seq); });
                });
        } catch (...) { std::terminate(); }
        if (!accepted) Release(seq);
    }
    uint64_t AdvanceAttachmentEpoch(Groom& g) {
        // Wrapping would re-admit a callback from a prior lifetime.  This is
        // an unrecoverable owner-state corruption rather than a safe reset.
        if (g.attachmentEpoch == std::numeric_limits<uint64_t>::max())
            std::terminate();
        return ++g.attachmentEpoch;
    }
    void DropDeferredCook(std::shared_ptr<Groom> const& g) {
        if (!g->deferredCook) return;
        uint64_t const seq = g->deferredCook;
        g->deferredCook = 0;
        Release(seq);
    }
    void ReleaseSession(std::shared_ptr<Groom> const& g, uint64_t seq) {
        // This also invalidates an AttachAsync that has not acquired a
        // session yet.  It deliberately does not clear last-good display.
        AdvanceAttachmentEpoch(*g);
        DropDeferredCook(g);
        // Old callbacks carry their attachment epoch and cannot decrement a
        // replacement session's cook count or schedule its deferred frame.
        g->activeCooks = 0;
        if (g->progressActive) {
            g->tiles = g->progressBaseline;
            if (g->progressWasHidden) g->hidden = true;
            g->scalpShadow = g->progressScalpBaseline;
            g->scalpDigest = g->progressScalpDigest;
            Notify({}, {}, {});
        }
        g->progressBaseline.reset();
        g->progressScalpBaseline = nullptr;
        g->progressActive = false;
        g->progressWasHidden = false;
        g->progressEpoch = g->progressSequence = 0;
        if (g->session) {
            SessionHandle const session = g->session;
            Key const key = g->key;
            int const callback = g->callback;
            g->session = {};
            g->callback = -1;
            auto replies = std::move(g->replies);
            if (!replies) std::terminate();
            // The subscription closure retains its own mailbox handle until
            // the session owner erases it.  Drop the groom's handle now, and
            // retain this local one through the unregister acknowledgement so
            // the durable credit cannot disappear while a callback is live.
            auto mailbox = replies->republish;
            if (callback >= 0) {
                Hold(seq);
                auto self = shared_from_this();
                auto reply = std::make_shared<Pipeline::CommandTicket>(
                    std::move(replies->unregisterAck));
                try {
                    if (!session->UnregisterRepublishCallbackAsync(
                        std::move(replies->sourceUnregister), callback,
                        [self, seq, reply, mailbox] {
                            (void)self->Post(std::move(*reply), [self, seq, mailbox] { self->Release(seq); },
                                              [self, seq] { self->Release(seq); });
                        }))
                        Release(seq);
                } catch (...) { std::terminate(); }
            }
            Detach(session, key, seq, std::move(replies->sourceDetach),
                   std::move(replies->detachAck));
        }
    }
    void Remove(std::shared_ptr<Groom> const& g, uint64_t seq) {
        g->alive = false;
        ReleaseSession(g, seq);
    }
    void Close() {
        if (closing.exchange(true)) return;
        auto self = shared_from_this();
        if (!Post(std::move(closeTicket), [self] {
            try {
                const uint64_t seq = self->sequences.LastIssued();
                for (auto const& item : self->members) self->Remove(item.second, seq);
                self->members.clear();
                self->PublishSnapshot();
                self->closeProcessed = true;
                self->CheckWaiters();
            } catch (...) { std::terminate(); }
        })) {
            // The permanent ticket can only fail after owner shutdown.  There
            // is then no live owner state to mutate; retirement will observe
            // the already-closed state without a second callback attempt.
            closeProcessed = true;
        }
    }
    void Publish(std::shared_ptr<Groom> const& g, SessionHandle const& sourceSession,
                 uint64_t attachmentEpoch,
                 Session::CommitPayload const& payload,
                 bool currentCook = false) {
        if (closing.load() || !Current(g) ||
            !sourceSession || g->session != sourceSession ||
            g->attachmentEpoch != attachmentEpoch ||
            ((g->structuralPending || g->animationNeedsSettle) && !currentCook)) return;
        if (payload.progressEpoch && payload.progressEpoch < g->progressEpoch)
            return;
        if (!payload.published || !payload.generation) {
            if (!g->structuralPending && payload.generation &&
                payload.generation->id > g->sessionGeneration) {
                // A newer attempt can begin previewing before an older
                // successful terminal reaches this owner. The core's failed
                // snapshot still carries that last complete generation.
                auto complete = payload;
                complete.published = true;
                Publish(g, sourceSession, attachmentEpoch, complete, currentCook);
                return;
            }
            if (g->progressActive && payload.progressEpoch == g->progressEpoch) {
                g->tiles = g->progressBaseline;
                if (g->progressWasHidden) g->hidden = true;
                g->scalpShadow = g->progressScalpBaseline;
                g->scalpDigest = g->progressScalpDigest;
                g->progressBaseline.reset();
                g->progressScalpBaseline = nullptr;
                g->progressActive = false;
                g->progressWasHidden = false;
                Notify({}, {}, {});
            }
            g->progressEpoch = (std::max)(g->progressEpoch, payload.progressEpoch);
            return;
        }
        // Fence a terminal attempt before considering the generation id.
        // Progress and terminal notices use separate owner mailboxes, and a
        // late progress delivery must never re-open a completed attempt.
        if (payload.progressEpoch) {
            g->progressEpoch = (std::max)(g->progressEpoch, payload.progressEpoch);
            g->progressActive = false;
        }
        if (
            payload.generation->id <= g->sessionGeneration) return;
        TRACE_SCOPE("usdGen publish tiles to the scene index");
        auto const& generation = *payload.generation;
        if (generation.device) {
            // usdGen has not implemented a stock-Storm GPU-resident
            // BasisCurves handoff.
            // Do not download device geometry or replace the displayed CPU
            // snapshot; the core session already diagnoses this request.
            TF_WARN("usdGen stock-Storm GPU-resident BasisCurves handoff is not implemented");
            return;
        }
        usdGen::UsdGenCurvePublication const& published =
            usdGen::UsdGenCurvePublicationOf(generation);
        auto fresh = std::make_shared<TileMap>();
        const auto render = RenderPath(g->description);
        for (auto const& tile : published.tiles) {
            SdfPath const tilePath = PublishedPath(tile.prim, generation.host, g->description);
            if (!tilePath.HasPrefix(render)) return; // old description namespace
            fresh->emplace(tilePath,
                ::usdGenImaging::UsdGenTilePublisher::BuildTileDataSource(
                    tile, generation.host, generation.id));
        }
        // The scalp-shadow cap lives beside the tiles, not in the TileMap:
        // it is a mesh, and the notice diff treats the two prim types
        // differently.
        std::shared_ptr<const usdGen::UsdGenScalpShadowPublication> freshScalp;
        uint64_t freshScalpDigest = 0;
        if (!published.scalpShadow.IsEmpty() &&
            PublishedPath(published.scalpShadow.prim, generation.host, g->description)
                .HasPrefix(render)) {
            // A copy shares the generation's immutable arrays.
            freshScalp = std::make_shared<const usdGen::UsdGenScalpShadowPublication>(
                published.scalpShadow);
            freshScalpDigest = published.scalpShadow.digest;
        }
        // An Instances terminal (scales): one instancer and its prototype
        // mirrors beside the tiles.
        std::shared_ptr<const InstancesShown> freshInstances;
        if (auto const* instances =
                ::usdGenImaging::UsdGenInstancesPublicationOf(generation.publication.Get())) {
            auto shown = std::make_shared<InstancesShown>();
            shown->instancer = ::usdGenImaging::UsdGenInstancerPath(g->description);
            if (g->desc) shown->sources = PrototypesOf(*g->desc);
            for (size_t i = 0; i < shown->sources.size(); ++i)
                shown->mirrors.push_back(
                    ::usdGenImaging::UsdGenInstancePrototypePath(shown->instancer, i));
            shown->instancerSource = ::usdGenImaging::UsdGenBuildInstancerDataSource(
                *instances, shown->mirrors, g->description);
            uint64_t digest = instances->digest;
            for (SdfPath const& source : shown->sources)
                digest = (digest ^ SdfPath::Hash()(source)) * 0x100000001b3ull;
            shown->digest = digest;
            freshInstances = std::move(shown);
        }
        Added added;
        Removed removed;
        Dirtied dirtied;
        for (auto const& old : *g->tiles)
            if (!fresh->count(old.first)) removed.emplace_back(old.first);
        for (auto const& tile : *fresh) {
            if (!g->tiles->count(tile.first)) added.emplace_back(tile.first, TfToken("basisCurves"));
            else {
                // Missed intermediate publications make their report an
                // invalid diff against THIS scene's displayed baseline.
                HdDataSourceLocatorSet locators;
                if (g->generation + 1 != generation.id) locators.insert(HdDataSourceLocator());
                else for (auto const& report :
                           usdGen::UsdGenCurveDirtyReportOf(payload.report).tiles) {
                    if (PublishedPath(report.prim, generation.host, g->description) != tile.first)
                        continue;
                    for (auto const& loc : ::usdGenImaging::UsdGenTilePublisher::NoticesFor(report).all())
                        locators.insert(loc);
                }
                if (!locators.IsEmpty()) dirtied.emplace_back(tile.first, locators);
            }
        }
        auto router = std::make_shared<usdGenImaging::UsdGenDirtyRouter>();
        if (payload.routing) router->Rebuild(*payload.routing);
        g->router = std::move(router);
        g->sessionGeneration = generation.id;
        g->generation = generation.id;
        g->publishedFrame = generation.frame;
        g->tiles = std::move(fresh);
        // Each binding group plays back on the tile published for it.
        std::vector<usdGen::UsdGenPrimRef> animationPrims;
        if (published.animationBinding)
            for (auto const& group : published.animationBinding->groups)
                for (auto const& tile : published.tiles)
                    if (tile.tile == group.group) { animationPrims.push_back(tile.prim); break; }
        g->animation = progressiveRenderer && published.scalpShadow.IsEmpty() ? ::usdGenImaging::BuildRbfAnimation(
            published.animationBinding, animationPrims, generation.host, published.tiles.empty()
                ? GfMatrix4d(1.0) : published.tiles.front().xformMatrix) : nullptr;
        g->animationNeedsSettle = false;
        g->progressBaseline.reset();
        g->progressScalpBaseline = nullptr;
        g->progressActive = false;
        g->progressWasHidden = false;
        g->scalpShadow = std::move(freshScalp);
        g->scalpDigest = freshScalpDigest;
        g->instances = std::move(freshInstances);
        ProcessPublishes().fetch_add(1, std::memory_order_acq_rel);
        Notify(added, removed, dirtied);
    }
    void PublishProgress(std::shared_ptr<Groom> const& g,
                         SessionHandle const& sourceSession,
                         uint64_t attachmentEpoch,
                         Session::ProgressPayload const& payload,
                         uint64_t cookStructuralRevision) {
        if (closing.load() || !Current(g) || g->dormant || g->animation || !sourceSession ||
            g->session != sourceSession || g->attachmentEpoch != attachmentEpoch ||
            cookStructuralRevision != g->structuralRevision ||
            !payload.epoch || !payload.tiles || payload.tiles->empty() ||
            payload.epoch < g->progressEpoch) return;
        if (payload.epoch != g->progressEpoch) {
            // A newer cook replaces any incomplete attempt. Preserve only
            // the last complete set as its rollback baseline.
            if (g->progressActive) {
                g->tiles = g->progressBaseline;
                if (g->progressWasHidden) g->hidden = true;
                g->scalpShadow = g->progressScalpBaseline;
                g->scalpDigest = g->progressScalpDigest;
            }
            g->progressBaseline = g->tiles;
            g->progressScalpBaseline = g->scalpShadow;
            g->progressScalpDigest = g->scalpDigest;
            g->progressEpoch = payload.epoch;
            g->progressSequence = 0;
            g->progressActive = true;
            g->progressWasHidden = g->hidden;
            if (g->hidden) {
                // A waking groom must reveal only completed tiles. Previous
                // geometry slept through edits and cannot be shown yet.
                g->tiles = std::make_shared<const TileMap>();
                g->scalpShadow = nullptr;
                g->scalpDigest = 0;
                g->hidden = false;
            }
        } else if (!g->progressActive) {
            // Terminal publication or rollback already closed this epoch.
            return;
        }
        if (payload.sequence <= g->progressSequence) return;
        auto fresh = std::make_shared<TileMap>(*g->tiles);
        SdfPath const render = RenderPath(g->description);
        for (auto const& tile : *payload.tiles) {
            if (!tile || tile->epoch != payload.epoch ||
                tile->sequence <= g->progressSequence)
                continue;
            for (auto const& one : usdGen::UsdGenCurvePublicationOf(tile->tile).tiles) {
                if (!PublishedPath(one.prim, tile->host, g->description).HasPrefix(render))
                    continue;
                (*fresh)[PublishedPath(one.prim, tile->host, g->description)] =
                    ::usdGenImaging::UsdGenTilePublisher::BuildTileDataSource(
                        one, tile->host, g->generation + 1);
            }
        }
        g->progressSequence = payload.sequence;
        g->tiles = std::move(fresh);
        ProcessPublishes().fetch_add(1, std::memory_order_acq_rel);
        Notify({}, {}, {});
    }
    // Shows a woken groom's tiles again. No-op while it is dormant.
    void Reveal(std::shared_ptr<Groom> const& g) {
        if (!g->hidden || g->dormant || closing.load() || !Current(g)) return;
        g->hidden = false;
        Notify({}, {}, {});
    }
    void FinishCook(std::shared_ptr<Groom> const& g,
                    SessionHandle const& sourceSession,
                    uint64_t attachmentEpoch, uint64_t seq) {
        if (g->attachmentEpoch == attachmentEpoch && g->session == sourceSession) {
            if (!g->activeCooks) std::terminate();
            --g->activeCooks;
            if (!g->activeCooks) g->animationSettling = false;
            if (!g->activeCooks && g->deferredCook) {
                uint64_t const next = g->deferredCook;
                g->deferredCook = 0;
                Cook(g, next, false, true);
            }
        }
        Release(seq);
    }
    void Cook(std::shared_ptr<Groom> const& g, uint64_t seq,
              bool deferIfBusy = false, bool alreadyHeld = false) {
        // An Attach reply can land after its groom went dormant again.
        if (g->dormant) { if (alreadyHeld) Release(seq); return; }
        if (!g->session || !g->desc || closing.load() || !Current(g)) {
            Reveal(g); if (alreadyHeld) Release(seq); return;
        }
        if (deferIfBusy && g->activeCooks) {
            DropDeferredCook(g);
            if (!alreadyHeld) Hold(seq);
            g->deferredCook = seq;
            TF_DEBUG(USDGEN_INGRESS).Msg(
                "usdGen ingress   defer playback cook %s frame %g (running %u)\n",
                g->description.GetText(), g->frame, g->activeCooks);
            return;
        }
        if (!deferIfBusy) DropDeferredCook(g);
        // A hidden groom that is awake is waiting for exactly this cook.
        bool const reveals = g->hidden;
        cookCount.fetch_add(1, std::memory_order_acq_rel);
        ProcessCooks().fetch_add(1, std::memory_order_acq_rel);
        uint64_t const attachmentEpoch = g->attachmentEpoch;
        uint64_t const structuralRevision = g->structuralRevision;
        uint64_t const animationPose = g->animationPose;
        usdGenUsd::SyncDebugCodes();   // TfDebug state reaches the engine once per commit
        Session::CommitRequest request;
        request.reason = usdGen::UsdGenCommitReason::NoticeBatchEnd;
        request.desc = g->desc;
        request.dirty = std::move(g->routed);
        g->routed = usdGen::UsdGenPendingDirty{};
        request.callerDevice = g->device;
        // This plugin has no implemented stock-Storm device-resident
        // publication handoff. Set this per request (rather than relying on
        // session state) so CUDA authoring fails closed and retains the
        // previous CPU snapshot.
        request.devicePublication = false;
        request.progressive = progressiveRenderer && !g->animation &&
            asyncAllowed.load(std::memory_order_acquire);
        if (!g->session->HasAppDriver()) request.frame = g->frame;
        auto self = shared_from_this();
        auto ticket = std::make_shared<Pipeline::CommandTicket>(
            owner->ReserveCommandTicket());
        if (!*ticket) { Reveal(g); if (alreadyHeld) Release(seq); return; }
        if (!alreadyHeld) Hold(seq);
        ++g->activeCooks;
        bool accepted = false;
        try {
            SessionHandle const sourceSession = g->session;
            Session::ProgressCallback directProgress;
            if (request.progressive && g->replies && g->replies->directProgress) {
                Pipeline::CommandMailbox progressMailbox = g->replies->directProgress;
                directProgress = [self, g, sourceSession, attachmentEpoch,
                                  structuralRevision, progressMailbox](
                    Session::ProgressPayload const& payload) {
                    (void)self->owner->PostLatestCommand(progressMailbox,
                        [self, g, sourceSession, attachmentEpoch,
                         structuralRevision, payload] {
                            self->PublishProgress(g, sourceSession,
                                attachmentEpoch, payload, structuralRevision);
                        });
                };
            }
            accepted = sourceSession->CommitAsync(std::move(request),
                [self, g, sourceSession, attachmentEpoch, structuralRevision, animationPose,
                 seq, ticket, reveals](
                     Session::CommitPayload const& payload, Pipeline::Outcome outcome) {
                    (void)self->Post(std::move(*ticket), [self, g, sourceSession,
                        attachmentEpoch, structuralRevision, animationPose, seq, payload, reveals, outcome] {
                        try {
                            if (g->structuralRevision == structuralRevision && g->animationPose == animationPose) {
                                self->Publish(g, sourceSession, attachmentEpoch, payload, true);
                                if (g->attachmentEpoch == attachmentEpoch && g->session == sourceSession)
                                    g->playbackFailed = outcome != Pipeline::Outcome::Published ||
                                        !payload.generation || payload.generation->device ||
                                        g->sessionGeneration != payload.generation->id;
                                if (payload.published && payload.generation &&
                                    g->sessionGeneration == payload.generation->id)
                                    g->structuralPending = false;
                            }
                            // Whether or not it published: an unchanged
                            // groom keeps tiles that are already current.
                            if (reveals) self->Reveal(g);
                        }
                        catch (...) { g->playbackFailed = true; TF_WARN("usdGen scene publication failed"); }
                            self->FinishCook(g, sourceSession, attachmentEpoch, seq);
                    }, [self, g, sourceSession, attachmentEpoch, seq] {
                        self->FinishCook(g, sourceSession, attachmentEpoch, seq);
                    });
                }, std::move(directProgress));
        } catch (...) { TF_WARN("usdGen scene cook request failed"); }
        if (!accepted) {
            g->playbackFailed = true;
            Reveal(g);
            FinishCook(g, g->session, attachmentEpoch, seq);
            return;
        }
        // Rejected cook admission leaves the descriptor latch intact for the
        // next ingress.  The accepted producer has its reply ticket already.
        g->session->ConsumeNeedsDesc();
    }
    void SettleAnimations() {
        auto const now = std::chrono::steady_clock::now();
        for (auto const& entry : members) {
            auto const& g = entry.second;
            if (!g->animationNeedsSettle || g->activeCooks || g->dormant ||
                g->structuralPending || closing.load() ||
                now - g->lastAnimationPose < std::chrono::milliseconds(350)) continue;
            // Refresh CPU picking/occlusion once interaction is quiet. Retain
            // the current GPU pose until the complete replacement is ready.
            g->animationSettling = true;
            Cook(g, g->captured);
            Notify({}, {}, {});
        }
    }
    void Attach(std::shared_ptr<Groom> const& g, uint64_t seq) {
        auto self = shared_from_this();
        Key const requestedKey = g->key;
        uint64_t const attachmentEpoch = AdvanceAttachmentEpoch(*g);
        auto replies = std::make_shared<AttachmentReplies>();
        replies->attachAck = owner->ReserveCommandTicket();
        replies->detachAck = owner->ReserveCommandTicket();
        replies->unregisterAck = owner->ReserveCommandTicket();
        replies->sourceAttach = ::usdGenImaging::UsdGenSessionStore::GetInstance()
            .ReserveLifecycleCommand();
        replies->sourceDetach = ::usdGenImaging::UsdGenSessionStore::GetInstance()
            .ReserveLifecycleCommand();
        replies->republish = owner->ReserveCommandMailbox();
        replies->directProgress = owner->ReserveCommandMailbox();
        // Every path that gives up on the attachment reveals: no cook is
        // coming to do it, and a later ingress retries the attachment.
        if (!*replies) { Reveal(g); return; }
        Hold(seq);
        bool accepted = false;
        try {
            accepted = ::usdGenImaging::UsdGenSessionStore::GetInstance().AttachAsync(
                std::move(replies->sourceAttach), requestedKey,
                [self, g, requestedKey, attachmentEpoch, seq, replies](SessionHandle session) {
                    (void)self->Post(std::move(replies->attachAck), [self, g, requestedKey, attachmentEpoch, seq, session, replies] {
                        try {
                            if (!session) { self->Reveal(g); self->Release(seq); return; }
                            self->RememberSession(session);
                            if (self->closing.load() || !self->Current(g) ||
                                !(g->key == requestedKey) ||
                                g->attachmentEpoch != attachmentEpoch) {
                                self->Detach(session, requestedKey, seq,
                                             std::move(replies->sourceDetach),
                                             std::move(replies->detachAck));
                                self->Release(seq);
                                return;
                            }
                            g->session = session;
                            g->replies = replies;
                            replies->sourceRegister = session->ReserveLifecycleCommand();
                            replies->sourceUnregister = session->ReserveLifecycleCommand();
                            if (!replies->sourceRegister || !replies->sourceUnregister) {
                                g->replies.reset();
                                g->session = {};
                                self->Detach(session, requestedKey, seq,
                                             std::move(replies->sourceDetach),
                                             std::move(replies->detachAck));
                                self->Reveal(g);
                                self->Release(seq);
                                return;
                            }
                            std::weak_ptr<_State> weak(self);
                            std::weak_ptr<Groom> groom(g);
                            TfWeakPtr<Session> weakSession(session);
                            Pipeline::CommandMailbox mailbox = replies->republish;
                            g->callback = session->RegisterRepublishCallback(
                                std::move(replies->sourceRegister),
                                [weak, groom, weakSession, attachmentEpoch, mailbox](
                                    Session::CommitPayload const& payload) {
                                    auto state = weak.lock();
                                    auto member = groom.lock();
                                    SessionHandle sourceSession =
                                        TfCreateRefPtrFromProtectedWeakPtr(weakSession);
                                    if (!state || !member || !sourceSession ||
                                        state->closing.load()) return;
                                    (void)state->owner->PostLatestCommand(mailbox,
                                        [state, member, sourceSession,
                                         attachmentEpoch, payload] {
                                        state->Publish(member, sourceSession,
                                                       attachmentEpoch, payload);
                                    });
                                });
                            self->Cook(g, seq);
                            self->Release(seq);
                        } catch (...) { std::terminate(); }
                    }, [self, seq] { self->Release(seq); });
                });
        } catch (...) { TF_WARN("usdGen scene attachment request failed"); }
        if (!accepted) { Reveal(g); Release(seq); }
    }
    // Value-only locators go through the groom's router; a structural row,
    // an unrouted usdGen locator or a namespace change falls back to the
    // full recapture alone (the descriptor every cook carries).
    static void RouteDirties(Groom& g, Dirtied const& dirtied, _Ingress const& packet) {
        bool fallback = !g.router || dirtied.empty() || !packet.added.empty() ||
            !packet.removed.empty() || packet.forceFullDiscovery ||
            packet.recoverSourceNamespace;
        usdGen::UsdGenPendingDirty routed;
        if (!fallback) {
            bool unrouted = false;
            g.router->Route(dirtied, &routed, &unrouted);
            fallback = unrouted || routed.structural;
        }
        if (fallback) { g.routed = usdGen::UsdGenPendingDirty{}; return; }
        g.routed.surfaceTopology |= routed.surfaceTopology;
        for (auto const& entry : routed.nodeBits) g.routed.nodeBits[entry.first] |= entry.second;
        for (auto const& entry : routed.surfaceBits) g.routed.surfaceBits[entry.first] |= entry.second;
    }
    void Apply(_Ingress const& packet) {
        const uint64_t seq = packet.sequence;
        if (packet.failed && seq >= captureTrustSequence) {
            captureTrusted = false;
            captureTrustSequence = seq;
        }
        if (closing.load() || packet.failed) { CompleteIngress(seq); return; }
        // Unrelated dirties do not sample the root and must not clobber the
        // last observed scene frame with the ingress default of 0.
        if (seq >= sceneFrameSequence && (packet.stageFrame || packet.frameObserved)) {
            sceneFrame = packet.stageFrame.value_or(packet.frame);
            sceneFrameSequence = seq;
        }
        if (packet.fullPopulation && seq >= captureTrustSequence) {
            captureTrusted = true;
            populationInitialized = true;
            captureTrustSequence = seq;
        }
        Added forwardAdded;
        Removed forwardRemoved;
        Dirtied forwardDirtied;
        for (auto const& e : packet.removed) {
            if (NewerEvent(e.primPath, seq)) continue;
            events[e.primPath] = std::max(events[e.primPath], seq);
            tombstones[e.primPath] = std::max(tombstones[e.primPath], seq);
            for (auto it = members.begin(); it != members.end();) {
                if (it->first.HasPrefix(e.primPath)) {
                    Remove(it->second, seq);
                    it = members.erase(it);
                } else ++it;
            }
            forwardRemoved.push_back(e);
        }
        for (auto const& e : packet.added) {
            if (NewerEvent(e.primPath, seq)) continue;
            events[e.primPath] = std::max(events[e.primPath], seq);
            forwardAdded.push_back(e);
        }
        for (auto const& e : packet.dirtied) {
            if (NewerEvent(e.primPath, seq)) continue;
            events[e.primPath] = std::max(events[e.primPath], seq);
            forwardDirtied.push_back(e);
        }
        if (packet.sourceFull) {
            if (seq < sourceThrough) {
                deferredFullCapture.store(true, std::memory_order_release);
            } else {
                std::map<SdfPath, Snapshot::SourceValue> current;
                for (auto const& entry : packet.source) {
                    auto old = source->find(entry.path);
                    const bool unchanged = old != source->end() && old->second.type == entry.type;
                    // A recovery is the authoritative replacement for notices
                    // that may have been dropped while ingress was full.  Give
                    // every surviving value a new stamp; ordinary full
                    // discovery preserves stable values.
                    current.emplace(entry.path,
                        unchanged && !packet.recoverSourceNamespace ?
                            old->second : Snapshot::SourceValue{entry.type, seq});
                }
                if (packet.recoverSourceNamespace && sourceKnown) {
                    for (auto const& old : *source) {
                        if (current.count(old.first) && current[old.first].type == old.second.type) continue;
                        bool covered = false;
                        for (SdfPath p = old.first.GetParentPath(); !p.IsEmpty(); p = p.GetParentPath()) {
                            auto was = source->find(p);
                            auto now = current.find(p);
                            if (was != source->end() && (now == current.end() || now->second.type != was->second.type))
                                { covered = true; break; }
                        }
                        if (!covered) forwardRemoved.emplace_back(old.first);
                    }
                    for (auto const& now : current) {
                        auto old = source->find(now.first);
                        bool changedAncestor = false;
                        for (SdfPath p = now.first.GetParentPath(); !p.IsEmpty(); p = p.GetParentPath()) {
                            auto was = source->find(p);
                            auto is = current.find(p);
                            if (was != source->end() && (is == current.end() || is->second.type != was->second.type))
                                { changedAncestor = true; break; }
                        }
                        if (old == source->end() || old->second.type != now.second.type || changedAncestor)
                            forwardAdded.emplace_back(now.first, now.second.type);
                    }
                }
                source = std::make_shared<const std::map<SdfPath, Snapshot::SourceValue>>(std::move(current));
                sourceKnown = true; sourceThrough = seq;
                // Root is an implicit namespace value and can never appear
                // as Added/Removed.  A full authoritative capture therefore
                // carries its own root dirty stamp, including initial state.
                rootValue = Snapshot::SourceValue{TfToken(), seq};
            }
        } else if (!forwardAdded.empty() || !forwardRemoved.empty()) {
            if (sourceKnown) {
                auto next = std::make_shared<std::map<SdfPath, Snapshot::SourceValue>>(*source);
                for (auto const& removed : forwardRemoved)
                    for (auto it = next->begin(); it != next->end();)
                        if (it->first.HasPrefix(removed.primPath)) it = next->erase(it); else ++it;
                for (auto const& added : forwardAdded)
                    (*next)[added.primPath] = {added.primType, seq};
                source = std::static_pointer_cast<const std::map<SdfPath, Snapshot::SourceValue>>(next);
            }
            sourceThrough = std::max(sourceThrough, seq);
        }
        // A full traversal establishes namespace, but the same ingress can
        // also carry an ordinary same-type Added notice.  Preserve the
        // recovered stable stamp unless that explicit value event says the
        // path changed.
        if (packet.sourceFull && sourceKnown && !forwardAdded.empty()) {
            auto next = std::make_shared<std::map<SdfPath, Snapshot::SourceValue>>(*source);
            bool changed = false;
            for (auto const& added : forwardAdded) {
                auto it = next->find(added.primPath);
                if (it != next->end()) {
                    it->second = Snapshot::SourceValue{it->second.type, seq};
                    changed = true;
                }
            }
            if (changed)
                source = std::static_pointer_cast<const std::map<SdfPath, Snapshot::SourceValue>>(next);
        }
        if (sourceKnown && !forwardDirtied.empty()) {
            auto next = std::make_shared<std::map<SdfPath, Snapshot::SourceValue>>(*source);
            bool changed = false;
            // The frontend diffs against the snapshot it displays, so keep
            // the input's own locators for it rather than a universal dirty
            // (an animated mesh would otherwise re-sync its topology and
            // every primvar each frame). A stale read of `shown` only makes
            // the locators accumulate longer.
            auto const shown = VisibleSnapshot();
            // A delivered dirty (async pass-through) already reached every
            // downstream observer.  The stamp still advances -- a
            // Description's tiles inherit its displayStyle and selections by
            // that stamp, and those synthetic dirties stay on the drain -- but
            // no locators are left for the drain to forward again.  Dirties
            // recorded earlier and not yet shown are kept (Dirty accumulates).
            for (auto const& dirty : forwardDirtied) {
                HdDataSourceLocatorSet const& locators =
                    packet.dirtiedDelivered ? s_noLocators : dirty.dirtyLocators;
                if (dirty.primPath == SdfPath::AbsoluteRootPath()) {
                    rootValue.Dirty(seq, locators, shown->rootValue.stamp);
                    continue;
                }
                auto it = next->find(dirty.primPath);
                if (it == next->end()) continue;
                auto const was = shown->source->find(dirty.primPath);
                it->second.Dirty(seq, locators,
                                 was == shown->source->end() ? 0 : was->second.stamp);
                changed = true;
            }
            if (changed)
                source = std::static_pointer_cast<const std::map<SdfPath, Snapshot::SourceValue>>(next);
        }
        std::vector<std::shared_ptr<Groom>> startAttach;
        std::vector<std::pair<std::shared_ptr<Groom>, bool>> startCook;
        // A Hydra Added notice can resync an existing groom to a non-groom
        // type without an explicit Removed. Retire roots absent from this
        // authoritative capture, but never overwrite a newer ingress.
        for (auto it = members.begin(); it != members.end();) {
            bool found = std::any_of(packet.inputs.begin(), packet.inputs.end(),
                [&](auto const& input) { return input.root == it->first; });
            bool captured = packet.fullPopulation ||
                std::find(packet.captureRoots.begin(), packet.captureRoots.end(), it->first) !=
                    packet.captureRoots.end();
            if (captured && !found && it->second->captured <= seq && !NewerEvent(it->first, seq)) {
                if (!it->second->authoredRender)
                    forwardRemoved.emplace_back(RenderPath(it->second->description));
                Remove(it->second, seq);
                it = members.erase(it);
            } else ++it;
        }
        for (auto const& input : packet.inputs) {
            if (RemovedSince(input.root, seq) || NewerEvent(input.root, seq)) continue;
            auto it = members.find(input.root);
            if (it != members.end() && it->second->captured > seq) continue;
            if (it != members.end() && it->second->description != input.description) {
                if (!it->second->authoredRender)
                    forwardRemoved.emplace_back(RenderPath(it->second->description));
                Remove(it->second, seq);
                members.erase(it);
                it = members.end();
            }
            std::shared_ptr<Groom> groom;
            if (it == members.end()) {
                groom = std::make_shared<Groom>();
                groom->id = ++nextId;
                groom->root = input.root;
                groom->description = input.description;
                groom->key = input.key;
                groom->authoredRender = input.authoredRender;
                members.emplace(input.root, groom);
                if (!input.authoredRender)
                    forwardAdded.emplace_back(RenderPath(input.description), TfToken("scope"));
                // Adoption attaches the session even when dormant; the
                // attachment's cook then declines (Cook).
                startAttach.push_back(groom);
            } else {
                groom = it->second;
                if (input.dormant) {
                    // Nothing was captured, so the key is incomplete: keep
                    // the session, key and last-good tiles for the wake-up.
                } else if (!(groom->key == input.key)) {
                    // CUDA graphs use renderer-local keys even when their
                    // stock-Storm handoff is not implemented. Retain displayed
                    // CPU tiles while the replacement is rejected; old
                    // callbacks carry their old handle and are rejected.
                    ReleaseSession(groom, seq);
                    groom->key = input.key;
                    groom->sessionGeneration = -1;
                    startAttach.push_back(groom);
                } else if (groom->session) {
                    bool const movedTime = (packet.stageFrame && groom->stageFrame &&
                        *packet.stageFrame != *groom->stageFrame) ||
                        packet.frame != groom->frame;
                    bool const rootGlobalsOnly = !packet.dirtied.empty() &&
                        std::all_of(packet.dirtied.begin(), packet.dirtied.end(),
                            [](auto const& dirty) {
                                return dirty.primPath.IsAbsoluteRootPath() &&
                                    OnlySceneGlobals(dirty.dirtyLocators);
                            });
                    bool const dirtiedGroom = std::any_of(packet.dirtied.begin(),
                        packet.dirtied.end(), [&](auto const& dirty) {
                            return !dirty.primPath.IsAbsoluteRootPath() &&
                                (dirty.primPath.HasPrefix(groom->root) ||
                                 groom->root.HasPrefix(dirty.primPath));
                        });
                    bool const compatible = groom->desc && input.desc &&
                        PlaybackCompatible(*groom->desc, *input.desc);
                    // Stage SetTime already captured the animated inputs and
                    // their matching frame. Its following scene-globals notice
                    // carries no new values and must not cancel that cook.
                    bool const duplicateGlobals = !movedTime && rootGlobalsOnly &&
                        packet.added.empty() && packet.removed.empty() &&
                        !packet.forceFullDiscovery && compatible;
                    // A prim that comes or goes elsewhere is no edit of this
                    // groom: a rig's joint guides do so as the pose changes.
                    // One that adds to an input it lies under, such as a
                    // sampled scope, makes the captures incompatible.
                    auto const concerns = [&](auto const& entry) {
                        SdfPath const& path = entry.primPath;
                        return path.HasPrefix(groom->root) || groom->root.HasPrefix(path) ||
                            !input.dependencies || std::any_of(
                                input.dependencies->begin(), input.dependencies->end(),
                                [&](SdfPath const& dependency) { return dependency.HasPrefix(path); });
                    };
                    // Rig previews change surface points without advancing
                    // time. Let an admitted pose finish and retain only the
                    // newest pending pose, just as during playback; cancelling
                    // on every mouse sample can starve publication indefinitely.
                    bool const temporal = asyncAllowed.load(std::memory_order_acquire) &&
                        !packet.forceFullDiscovery && !packet.recoverSourceNamespace &&
                        !dirtiedGroom && compatible &&
                        std::none_of(packet.added.begin(), packet.added.end(), concerns) &&
                        std::none_of(packet.removed.begin(), packet.removed.end(), concerns);
                    // An expression may read the posed surface, which only a
                    // cook evaluates.
                    bool gpuPose = false;
                    if (!duplicateGlobals && !movedTime && temporal && groom->animation &&
                        groom->desc->expressions.empty() &&
                        !groom->structuralPending && (!groom->activeCooks || groom->animationSettling) &&
                        !groom->deferredCook && AnimationCompatible(*groom->desc, *input.desc)) {
                        auto animation = ::usdGenImaging::PoseRbfAnimation(*groom->animation, *input.desc);
                        if (animation) {
                            groom->animation = std::move(animation);
                            groom->publishedFrame = packet.frame;
                            ++groom->animationPose;
                            groom->animationNeedsSettle = true;
                            groom->lastAnimationPose = std::chrono::steady_clock::now();
                            gpuPose = true;
                        }
                    }
                    if (!duplicateGlobals && !temporal)
                        RouteDirties(*groom, forwardDirtied, packet);
                    if (!duplicateGlobals && !temporal) {
                        ++groom->structuralRevision;
                        groom->structuralPending = true;
                        groom->animationNeedsSettle = false;
                    }
                    if (!duplicateGlobals && !gpuPose) startCook.emplace_back(groom, temporal);
                } else {
                    startAttach.push_back(groom);
                }
            }
            groom->captured = seq;
            groom->dormant = input.dormant;
            if (input.dormant) {
                groom->hidden = true;
            } else {
                groom->desc = input.desc;
                groom->dependencies = input.dependencies;
                groom->cache = input.cache;
            }
            groom->device = packet.device;
            groom->frame = packet.frame;
            groom->stageFrame = packet.stageFrame;
            if (groom->dormant) DropDeferredCook(groom);
        }
        // A recovered source type-change can remove an ancestor of a groom
        // while the groom and its retained synthetic render subtree survive.
        // Hydra treats that ancestor removal as removing all descendants, so
        // explicitly re-add the current synthetic scope/tiles in the same
        // packet.  Do not resurrect authored collisions or members retired
        // above by the authoritative full capture.
        auto addedAlready = [&forwardAdded](SdfPath const& path) {
            return std::any_of(forwardAdded.begin(), forwardAdded.end(),
                [&path](auto const& entry) { return entry.primPath == path; });
        };
        for (auto const& item : members) {
            auto const& groom = *item.second;
            SdfPath const render = RenderPath(groom.description);
            bool covered = std::any_of(forwardRemoved.begin(), forwardRemoved.end(),
                [&render](auto const& entry) { return render.HasPrefix(entry.primPath); });
            if (!covered) continue;
            if (!groom.authoredRender && !addedAlready(render))
                forwardAdded.emplace_back(render, TfToken("scope"));
            for (auto const& tile : *groom.tiles)
                if (!source->count(tile.first) && !addedAlready(tile.first))
                    forwardAdded.emplace_back(tile.first, TfToken("basisCurves"));
        }
        // Source recovery may overlap ordinary accepted entries. Keep the
        // first (source) addition for a path, then order parents before
        // children.  Removal duplication is similarly collapsed.
        Added uniqueAdded;
        std::set<SdfPath> seenAdded, seenRemoved;
        for (auto const& entry : forwardAdded)
            if (seenAdded.insert(entry.primPath).second) uniqueAdded.push_back(entry);
        std::stable_sort(uniqueAdded.begin(), uniqueAdded.end(),
            [](auto const& a, auto const& b) {
                return a.primPath.GetPathElementCount() < b.primPath.GetPathElementCount();
            });
        forwardAdded = std::move(uniqueAdded);
        Removed uniqueRemoved;
        for (auto const& entry : forwardRemoved)
            if (seenRemoved.insert(entry.primPath).second) uniqueRemoved.push_back(entry);
        forwardRemoved = std::move(uniqueRemoved);
        Notify(forwardAdded, forwardRemoved, forwardDirtied);
        for (auto const& groom : startAttach) Attach(groom, seq);
        for (auto const& request : startCook) Cook(request.first, seq, request.second);
        CompleteIngress(seq);
    }
};

UsdGenSceneService::~UsdGenSceneService() {
    // Process shutdown has stopped public scene construction. Snapshot the
    // serial registry before closing states and disarming their records.
    auto entries = Snapshot();
    std::vector<std::shared_ptr<UsdGenGroomSceneIndex::_State>> live;
    std::vector<std::shared_ptr<RetirementRecord>> liveRecords;
    for (auto const& entry : entries) {
        if (auto state = entry.state.lock()) {
            live.push_back(std::move(state));
            liveRecords.push_back(entry.retirement);
        }
        else entry.retirement->Wait(); // includes final-ref -> enqueue gap
    }
    for (auto const& state : live) state->Close();
    for (auto const& state : live) state->Synchronize();
    ::usdGenImaging::UsdGenSessionStore::GetInstance().Drain();
    // Process shutdown only: finish source callback frames before destroying
    // the retirement service captured by a scene state's final deleter.
    std::vector<SessionHandle> sessions;
    for (auto const& state : live) state->owner->InvokeOwner([&] {
        for (auto const& weak : state->usedSessions)
            if (auto session = TfCreateRefPtrFromProtectedWeakPtr(weak))
                sessions.push_back(std::move(session));
    });
    for (auto const& session : sessions) session->Shutdown();
    for (auto const& session : sessions) if (session->Engine()) session->Engine()->Drain();
    for (size_t i = 0; i < live.size(); ++i) {
        auto const& state = live[i];
        state->owner->Shutdown();
        state->owner.reset();
        liveRecords[i]->Disarm();
        state->quiesced.store(true, std::memory_order_release);
    }
    live.clear();
    // Cleanup deletion events erase their registration only after State
    // destruction, on the cleanup lane. Public construction is stopped, so
    // this exclusive shutdown wait prevents member teardown racing a late erase.
    cleanup.Wait();
    sessions.clear();
    Session::DrainRetired();
}
void UsdGenSceneService::DrainRetired() {
    if (Pipeline::IsExecuting()) throw std::logic_error("scene callback cannot drain retirement");
    // The serial registry snapshot is causally after registrations accepted
    // before this external boundary. Later producers remain independent.
    auto entries = Snapshot();
    std::vector<std::shared_ptr<UsdGenGroomSceneIndex::_State>> retired;
    std::vector<std::shared_ptr<RetirementRecord>> records;
    std::set<RetirementRecord*> expired;
    for (auto const& entry : entries) {
        if (auto state = entry.state.lock()) {
            if (state->closing.load()) {
                retired.push_back(std::move(state));
                records.push_back(entry.retirement);
            }
        } else {
            // The State may have lost its last reference before its custom
            // deleter could enqueue cleanup. Its record bridges that gap.
            records.push_back(entry.retirement);
            expired.insert(entry.retirement.get());
        }
    }
    for (auto const& state : retired) state->Synchronize();
    // Release the references captured above before waiting: their final
    // release can be the producer that enqueues retirement cleanup.
    retired.clear();
    // Do not wait for the whole cleanup queue here: a concurrent
    // final-reference producer keeps adding to it, so a global drain races
    // them. Each record instead waits through exactly its State's
    // final-reference -> enqueue -> deletion completion boundary.
    for (auto const& record : records) {
        if (expired.count(record.get()) && record->pending.load(std::memory_order_acquire))
            if (auto gate = DrainWaitGate().Load()) gate->Signal();
        record->Wait();
    }
}

UsdGenGroomSceneIndex::UsdGenGroomSceneIndex(HdSceneIndexBaseRefPtr const& input, int id,
                                         bool publishScalpShadow, bool stormMaterialPolicy)
    : HdSingleInputFilteringSceneIndexBase(input),
      _pruned(HdSiExtComputationPrimvarPruningSceneIndex::New(input)),
      _renderInstanceId(static_cast<uint32_t>(id)),
      _publishScalpShadow(publishScalpShadow),
      _stormMaterialPolicy(stormMaterialPolicy) {
    // The curve and Instances publishers register before this index's first compile.
    (void)usdGenHydra::UsdGenHydraCurvesEnsureRegistered();
    (void)::usdGenImaging::UsdGenInstancesEnsureRegistered();
    static std::atomic<uint64_t> next{uint64_t(1) << 32};
    if (id == 0) _renderInstanceId = next.fetch_add(1);
    auto& service = SceneService();
    auto record = std::make_shared<UsdGenSceneService::RetirementRecord>();
    _state = std::shared_ptr<_State>(new _State(service.runtime, stormMaterialPolicy),
        [&service, record](_State* state) {
        if (state->quiesced.load(std::memory_order_acquire)) {
            // A static public handle may outlive the process service. All
            // pipelines/subscriptions have already been removed externally.
            delete state;
        } else {
            if (auto gate = FinalDeleterGate().Load();
                gate && !gate->claimed.exchange(true)) gate->Pause();
            service.Retire([&service, state, record] {
                delete state;
                service.Erase(record);
            });
        }
    });
    // The accepted serial registration precedes any later external snapshot
    // causally issued by this caller.  It retains the record through the
    // final-reference -> cleanup-enqueue gap.
    service.playbackLive.fetch_add(1, std::memory_order_acq_rel);
    service.playbackLifecycle.fetch_add(1, std::memory_order_acq_rel);
    service.Register(UsdGenSceneService::Entry{_state, record});
}
HdSceneIndexBaseRefPtr UsdGenGroomSceneIndex::New(HdSceneIndexBaseRefPtr const& input, int id) {
    return New(input, id, true);
}
HdSceneIndexBaseRefPtr UsdGenGroomSceneIndex::New(HdSceneIndexBaseRefPtr const& input,
                                               int id, bool publishScalpShadow) {
    return New(input, id, publishScalpShadow, true);
}
HdSceneIndexBaseRefPtr UsdGenGroomSceneIndex::New(HdSceneIndexBaseRefPtr const& input,
                                               int id, bool publishScalpShadow,
                                               bool stormMaterialPolicy) {
    auto index = TfCreateRefPtr(new UsdGenGroomSceneIndex(
        input, id, publishScalpShadow, stormMaterialPolicy));
    index->_state->recipient = TfCreateWeakPtr(index.operator->());
    UsdGenImagingTestHook::_RegisterIndex(index.operator->());
    _Ingress initial;
    initial.initial = true;
    index->_CaptureAndSubmit(std::move(initial));
    return index;
}
UsdGenGroomSceneIndex::~UsdGenGroomSceneIndex() {
    _state->Close();
    SceneService().playbackLive.fetch_sub(1, std::memory_order_acq_rel);
    SceneService().playbackLifecycle.fetch_add(1, std::memory_order_acq_rel);
    if (!_state->quiesced.load()) UsdGenImagingTestHook::_UnregisterIndex(this);
}
void UsdGenGroomSceneIndex::_DrainPublications(bool waitForIngress, bool explicitWait) {
    // HdSceneIndex frontend entry points are serialized by Hydra.  Query
    // methods remain concurrent immutable snapshot reads; do not add an
    // application mutex here.
    if (_dispatching) {
        if (explicitWait)
            throw std::logic_error("Synchronize cannot re-enter from a scene-index notice");
        if (waitForIngress) _deferredSynchronousFlush = true;
        else _deferredPublicationFlush = true;
        return;
    }
    auto live = TfCreateRefPtrFromProtectedWeakPtr(_state->recipient);
    auto *const index = dynamic_cast<UsdGenGroomSceneIndex *>(
        live ? live.operator->() : nullptr);
    if (!index) return;

    _dispatching = true;
    try {
        do {
            if (waitForIngress) {
                TRACE_SCOPE("usdGen wait for capture, cook and publish");
                _state->Synchronize();
            }
            _deferredSynchronousFlush = false;
            _deferredPublicationFlush = false;
            // A poll consumes precisely one newest target.  Snapshot diffing
            // here (rather than retaining owner-side notice history) keeps
            // presentation bounded even when a renderer stops polling.
            auto target = _state->pending.Exchange(nullptr);
            if (target) {
                TRACE_SCOPE("usdGen diff snapshot and notify Hydra");
                auto before = _state->VisibleSnapshot();
                struct Synthetic {
                    TfToken type;
                    uint64_t rootId = 0;
                    int64_t generation = -1;
                    std::shared_ptr<const TileMap> tiles;
                    // Stamp of the owning UsdGenDescription in the source
                    // map.  GetPrim overlays that prim's upstream
                    // displayStyle and selections onto every tile, and the
                    // indices that author them
                    // (HdsiLegacyDisplayStyleOverrideSceneIndex for the
                    // usdview complexity slider,
                    // UsdImagingSelectionSceneIndex for the highlight) sit
                    // upstream of this one and dirty only stage prims. A
                    // change of this stamp is therefore what invalidates the
                    // inherited containers on the tiles.
                    uint64_t descriptionStamp = 0;
                    // Digest of the usdGen:look:* fields the synthetic default
                    // material carries. GetPrim builds that material from the
                    // path plus this look, so a look edit that changes nothing
                    // else would otherwise never be announced: the material is
                    // an Sprim Hydra only learns about from this diff, and the
                    // branch below deliberately leaves path-built prims alone
                    // across a new generation.
                    uint64_t lookDigest = 0;
                    // Digest of the scalp-shadow cap's geometry and depths.
                    // The cap is a mesh built from the View, not from its
                    // path, so like the material it needs its own identity
                    // here or a rebaked cap would never reach Hydra.
                    uint64_t scalpDigest = 0;
                    // ... and the cap itself, so the diff can name exactly
                    // what moved instead of dirtying the prim universally: a
                    // deforming groom rebakes it every frame, and a universal
                    // dirty there costs a full re-sync per frame.
                    HdContainerDataSourceHandle scalp;
                    // The groom is hidden: GetPrim overlays visibility false
                    // on its tiles and cap, so a flip is a visibility dirty.
                    bool hidden = false;
                    std::shared_ptr<const ::usdGenImaging::RbfAnimation> animation;
                    HdContainerDataSourceHandle computation;
                    bool coefficients = false;
                    // 1: an instancer (scalpDigest is its digest); 2: a
                    // prototype mirror of upstream `mirrorOf` at its stamp.
                    int instances = 0;
                    SdfPath mirrorOf;
                    uint64_t mirrorStamp = 0;
                };
                std::map<SdfPath, TfToken> beforeNames, targetNames;
                std::map<SdfPath, Synthetic> beforeSynthetic, targetSynthetic;
                auto collect = [this](std::shared_ptr<const _State::Snapshot> const& snapshot,
                                  std::map<SdfPath, TfToken>& names,
                                  std::map<SdfPath, Synthetic>& synthetic) {
                    for (auto const& source : *snapshot->source)
                        names.emplace(source.first, source.second.type);
                    for (auto const& g : snapshot->members) {
                        // The source map is authoritative for collisions.
                        SdfPath const render = RenderPath(g.description);
                        auto const source = snapshot->source->find(g.description);
                        uint64_t const descStamp =
                            source == snapshot->source->end() ? 0 : source->second.stamp;
                        if (!names.count(render)) {
                            names.emplace(render, TfToken("scope"));
                            synthetic.emplace(render, Synthetic{TfToken("scope"),
                                g.id, g.generation, g.tiles, descStamp});
                        }
                        // The synthetic default material every tile binds
                        // when the description authors none (06 §4.4). It is
                        // an Sprim, so Hydra only ever learns about it from
                        // this diff.
                        SdfPath const material = MaterialPath(g.description);
                        if (!names.count(material)) {
                            names.emplace(material, TfToken("material"));
                            synthetic.emplace(material, Synthetic{TfToken("material"),
                                g.id, g.generation, g.tiles, descStamp,
                                ::usdGenImaging::UsdGenTilePublisher::
                                    DefaultMaterialLookDigest(g.look)});
                        }
                        // The value-preview material, while the tiles bind it.
                        SdfPath const preview = BoundPreviewMaterial(g.description, *g.tiles);
                        if (!preview.IsEmpty() && !names.count(preview)) {
                            names.emplace(preview, TfToken("material"));
                            synthetic.emplace(preview, Synthetic{TfToken("material"),
                                g.id, g.generation, g.tiles, descStamp});
                        }
                        // The scalp-shadow cap, its sample mask and the
                        // materials they bind, present only on the
                        // description that shows its surface's cap.
                        if (_publishScalpShadow && g.scalpShadow) {
                            auto mesh = [&](SdfPath const& path,
                                            HdContainerDataSourceHandle const& ds) {
                                if (names.count(path)) return;
                                names.emplace(path, TfToken("mesh"));
                                synthetic.emplace(path, Synthetic{TfToken("mesh"),
                                    g.id, g.generation, g.tiles, descStamp, 0,
                                    g.scalpDigest, ds, g.hidden});
                            };
                            auto material = [&](SdfPath const& path) {
                                if (names.count(path)) return;
                                names.emplace(path, TfToken("material"));
                                synthetic.emplace(path, Synthetic{
                                    TfToken("material"), g.id, g.generation,
                                    g.tiles, descStamp,
                                    ::usdGenImaging::UsdGenTilePublisher::
                                        DefaultMaterialLookDigest(g.look)});
                            };
                            mesh(ScalpShadowPath(g.description), g.scalpShadow);
                            material(ScalpShadowMaterialPath(g.description));
                            if (g.scalpMask) {
                                mesh(ScalpShadowMaskPath(g.description), g.scalpMask);
                                material(ScalpShadowMaskMaterialPath(g.description));
                            }
                        }
                        for (auto const& tile : *g.tiles) if (!names.count(tile.first)) {
                            names.emplace(tile.first, TfToken("basisCurves"));
                            synthetic.emplace(tile.first, Synthetic{TfToken("basisCurves"),
                                g.id, g.generation, g.tiles, descStamp, 0, 0, nullptr,
                                g.hidden});
                            synthetic[tile.first].animation = g.animation;
                        }
                        if (g.instances) {
                            InstancesShown const& in = *g.instances;
                            if (!names.count(in.instancer)) {
                                names.emplace(in.instancer, HdPrimTypeTokens->instancer);
                                Synthetic value{HdPrimTypeTokens->instancer, g.id, g.generation, g.tiles,
                                                descStamp, 0, in.digest, nullptr, g.hidden};
                                value.instances = 1;
                                synthetic.emplace(in.instancer, std::move(value));
                            }
                            for (size_t i = 0; i < in.mirrors.size(); ++i) {
                                auto const upstream = snapshot->source->find(in.sources[i]);
                                if (upstream == snapshot->source->end() || upstream->second.type.IsEmpty() ||
                                    names.count(in.mirrors[i])) continue;
                                names.emplace(in.mirrors[i], upstream->second.type);
                                Synthetic value{upstream->second.type, g.id, g.generation, g.tiles,
                                                descStamp, 0, 0, nullptr, g.hidden};
                                value.instances = 2;
                                value.mirrorOf = in.sources[i];
                                value.mirrorStamp = upstream->second.stamp;
                                synthetic.emplace(in.mirrors[i], std::move(value));
                            }
                        }
                        if (g.animation) for (auto const& computation : g.animation->computations) {
                            if (names.count(computation.first)) continue;
                            names.emplace(computation.first, TfToken("extComputation"));
                            Synthetic value;
                            value.type = TfToken("extComputation");
                            value.rootId = g.id;
                            value.computation = computation.second;
                            value.coefficients = computation.first == g.animation->coefficientsPath;
                            synthetic.emplace(computation.first, std::move(value));
                        }
                    }
                };
                collect(before, beforeNames, beforeSynthetic);
                collect(target, targetNames, targetSynthetic);
                // Render buffers are renderer control prims, announced on the
                // frontend at creation/removal. Both sides of the deferred
                // diff must use their LIVE namespace: replaying an older
                // snapshot could remove a newly allocated AOV. Keeping them
                // in these maps also re-adds surviving buffers if a deferred
                // ancestor removal requires a subtree resync.
                for (auto* names : {&beforeNames, &targetNames}) {
                    for (auto it = names->begin(); it != names->end();) {
                        if (IsRenderControl(it->second))
                            it = names->erase(it);
                        else ++it;
                    }
                    for (auto const& entry : _renderBuffers)
                        (*names)[entry.first] = entry.second;
                }
                Added added;
                Removed removed;
                Dirtied dirtied;
                std::set<SdfPath> removedPaths;
                for (auto const& old : beforeNames) {
                    if (IsRenderControl(old.second)) continue;
                    auto now = targetNames.find(old.first);
                    const bool oldSource = before->source->count(old.first);
                    const bool nowSource = target->source->count(old.first);
                    if (now == targetNames.end() || now->second != old.second || oldSource != nowSource) {
                        if (old.first != SdfPath::AbsoluteRootPath()) {
                            removed.emplace_back(old.first);
                            removedPaths.insert(old.first);
                        }
                    }
                }
                auto removedAncestor = [&removedPaths](SdfPath const& path) {
                    for (SdfPath parent = path.GetParentPath(); !parent.IsEmpty();
                         parent = parent.GetParentPath())
                        if (removedPaths.count(parent)) return true;
                    return false;
                };
                for (auto const& now : targetNames) {
                    if (now.first == SdfPath::AbsoluteRootPath()) continue;
                    auto old = beforeNames.find(now.first);
                    if (old == beforeNames.end() || old->second != now.second ||
                        removedPaths.count(now.first) || removedAncestor(now.first)) {
                        added.emplace_back(now.first, now.second);
                        continue;
                    }
                    auto targetSource = target->source->find(now.first);
                    auto beforeSource = before->source->find(now.first);
                    if (IsRenderControl(now.second)) continue;
                    if (targetSource != target->source->end() && beforeSource != before->source->end()) {
                        if (targetSource->second.stamp != beforeSource->second.stamp) {
                            HdDataSourceLocatorSet const& locators =
                                targetSource->second.DirtySince(beforeSource->second.stamp);
                            if (!locators.IsEmpty()) dirtied.emplace_back(now.first, locators);
                        }
                    } else {
                        auto const& a = beforeSynthetic[now.first];
                        auto const& b = targetSynthetic[now.first];
                        bool const sameRoot = a.rootId == b.rootId;
                        if (b.instances != 0) {
                            // The instancer and its mirrors are rebuilt whole:
                            // a new digest (or upstream prototype) re-syncs them.
                            if (!sameRoot || a.instances != b.instances || a.scalpDigest != b.scalpDigest ||
                                a.mirrorOf != b.mirrorOf || a.mirrorStamp != b.mirrorStamp) {
                                dirtied.emplace_back(now.first, HdDataSourceLocatorSet::UniversalSet());
                                if (b.instances == 1)
                                    dirtied.emplace_back(now.first, HdDataSourceLocatorSet{
                                        HdPrimvarsSchema::GetDefaultLocator()});
                            } else if (a.hidden != b.hidden) {
                                dirtied.emplace_back(now.first, HdDataSourceLocatorSet{
                                    HdVisibilitySchema::GetDefaultLocator()});
                            }
                            continue;
                        }
                        if (b.type == TfToken("extComputation")) {
                            if (a.computation != b.computation)
                                dirtied.emplace_back(now.first, HdDataSourceLocatorSet{
                                    a.coefficients && b.coefficients && sameRoot
                                        ? HdExtComputationSchema::GetDefaultLocator().Append(TfToken("inputValues"))
                                        : HdExtComputationSchema::GetDefaultLocator()});
                            continue;
                        }
                        if (b.type == TfToken("basisCurves") && a.animation != b.animation) {
                            HdDataSourceLocatorSet locators{
                                HdPrimvarsSchema::GetDefaultLocator().Append(HdTokens->points),
                                HdExtentSchema::GetDefaultLocator(), HdXformSchema::GetDefaultLocator()};
                            if (!a.animation || !b.animation ||
                                a.animation->binding != b.animation->binding)
                                locators.insert(HdExtComputationPrimvarsSchema::GetDefaultLocator());
                            dirtied.emplace_back(now.first, locators);
                        }
                        HdContainerDataSourceHandle beforeTile, targetTile;
                        if (sameRoot && b.type == TfToken("basisCurves") && a.tiles && b.tiles) {
                            auto ia = a.tiles->find(now.first);
                            auto ib = b.tiles->find(now.first);
                            if (ia != a.tiles->end() && ib != b.tiles->end()) {
                                beforeTile = ia->second;
                                targetTile = ib->second;
                            }
                        }
                        if (beforeTile && targetTile) {
                            // A republished tile dirties only what differs, so
                            // a renderer re-syncs (and, for pinned cubic
                            // curves, re-interpolates) just the primvars that
                            // moved, not widths/hairT/colours that did not.
                            if (beforeTile != targetTile) {
                                HdDataSourceLocatorSet changed;
                                DiffTileDataSources(beforeTile, targetTile,
                                                    HdDataSourceLocator(), &changed);
                                if (!changed.IsEmpty())
                                    dirtied.emplace_back(now.first, changed);
                            }
                            if (a.descriptionStamp != b.descriptionStamp)
                                dirtied.emplace_back(now.first,
                                                     InheritedFromDescriptionLocators());
                        } else if (b.type != TfToken("basisCurves")) {
                            // The render scope and the value-preview material
                            // are built from their path alone (GetPrim), so a
                            // new generation leaves them as they were; only a
                            // replaced groom announces them again. The default
                            // hair material also carries the description's
                            // look, so a look edit has to announce it too.
                            if (!sameRoot || a.lookDigest != b.lookDigest) {
                                dirtied.emplace_back(now.first, HdDataSourceLocatorSet::UniversalSet());
                            } else if (b.type == TfToken("mesh") &&
                                       a.scalpDigest != b.scalpDigest) {
                                // The scalp-shadow cap is rebaked whenever the
                                // groom deforms, so it is diffed like a tile
                                // rather than dirtied universally: a universal
                                // dirty here would cost a full mesh re-sync
                                // every frame of playback.
                                HdDataSourceLocatorSet changed;
                                DiffTileDataSources(a.scalp, b.scalp,
                                                    HdDataSourceLocator(), &changed);
                                if (!changed.IsEmpty())
                                    dirtied.emplace_back(now.first, changed);
                            }
                        } else if (!sameRoot || a.generation != b.generation || a.tiles != b.tiles) {
                            dirtied.emplace_back(now.first, HdDataSourceLocatorSet::UniversalSet());
                            // HdSceneIndexAdapterSceneDelegate keeps a prim's
                            // cached primvar descriptors across a universal
                            // dirty and drops them only for an explicit
                            // primvars locator (sceneIndexAdapterSceneDelegate
                            // .cpp PrimsDirtied). Without this a primvar that
                            // appears, or changes interpolation (displayColor
                            // per curve <-> per CV under usdGen:preview or the
                            // look's bakeMode), is read with its old
                            // descriptor.
                            if (b.type == TfToken("basisCurves"))
                                dirtied.emplace_back(now.first, HdDataSourceLocatorSet{
                                    HdPrimvarsSchema::GetDefaultLocator()});
                        }
                        else if (a.descriptionStamp != b.descriptionStamp &&
                                 b.type == TfToken("basisCurves"))
                            // The owning Description changed upstream: the
                            // displayStyle, selections and materialBindings
                            // GetPrim overlays on the tile may have moved with
                            // it. The stamp is a scalar, so dirty all three
                            // inherited containers rather than guess; each is
                            // a cheap state flag (DirtyDisplayStyle /
                            // DirtyMaterialId / the selection tracker) and
                            // never re-uploads geometry.
                            dirtied.emplace_back(now.first,
                                                 InheritedFromDescriptionLocators());
                        // Hiding or revealing a groom moves only the
                        // visibility GetPrim overlays on its geometry. A
                        // replaced root was dirtied universally above.
                        if (sameRoot && a.hidden != b.hidden &&
                            (b.type == TfToken("basisCurves") || b.type == TfToken("mesh")))
                            dirtied.emplace_back(now.first, HdDataSourceLocatorSet{
                                HdVisibilitySchema::GetDefaultLocator()});
                    }
                }
                // Root is never structural, but a root value notice remains
                // observable, with the input's locators when the displayed
                // snapshot allows it (the scene globals' current frame).
                if (before->rootValue.stamp != target->rootValue.stamp) {
                    HdDataSourceLocatorSet const& locators =
                        target->rootValue.DirtySince(before->rootValue.stamp);
                    if (!locators.IsEmpty())
                        dirtied.emplace_back(SdfPath::AbsoluteRootPath(), locators);
                }
                // A removed ancestor already removes its descendants.  Keep
                // the complete set above solely to identify the descendants
                // that must be re-added from the target snapshot.
                Removed collapsedRemoved;
                for (auto const& entry : removed) {
                    bool covered = false;
                    for (SdfPath parent = entry.primPath.GetParentPath(); !parent.IsEmpty();
                         parent = parent.GetParentPath())
                        if (removedPaths.count(parent)) { covered = true; break; }
                    if (!covered) collapsedRemoved.push_back(entry);
                }
                removed = std::move(collapsedRemoved);
                std::stable_sort(added.begin(), added.end(), [](auto const& a, auto const& b) {
                    return a.primPath.GetPathElementCount() < b.primPath.GetPathElementCount();
                });
                _state->visible.Store(target);
                if (TfDebug::IsEnabled(USDGEN_INGRESS))
                    for (auto const& current : target->members) {
                        auto prior = std::find_if(before->members.begin(), before->members.end(),
                            [&](auto const& item) { return item.root == current.root; });
                        if (prior == before->members.end() ||
                            prior->generation != current.generation)
                            TF_DEBUG(USDGEN_INGRESS).Msg(
                                "usdGen present   %s cooked frame %g, latest captured frame %g, generation %lld\n",
                                current.description.GetText(), current.publishedFrame,
                                current.frame, static_cast<long long>(current.generation));
                    }
                try { if (!removed.empty()) index->_SendPrimsRemoved(removed); }
                catch (...) { TF_WARN("usdGen removal observer threw"); }
                try { if (!added.empty()) index->_SendPrimsAdded(added); }
                catch (...) { TF_WARN("usdGen addition observer threw"); }
                try { if (!dirtied.empty()) index->_SendPrimsDirtied(dirtied); }
                catch (...) { TF_WARN("usdGen dirty observer threw"); }
            }
            // An observer can synchronously cause another input ingress.  It
            // cannot wait recursively; its causal flush belongs to this outer
            // frontend turn and remains FIFO after the current packet.
            waitForIngress = _deferredSynchronousFlush;
        } while (waitForIngress || _deferredPublicationFlush);
    } catch (...) {
        _dispatching = false;
        throw;
    }
    _dispatching = false;
}
void UsdGenGroomSceneIndex::Synchronize() {
    // An observer invoked by the drain may release the caller's final public
    // reference.  Keep this frontend object alive until this method returns.
    auto live = TfCreateRefPtrFromProtectedWeakPtr(_state->recipient);
    if (!live) return;
    _DrainPublications(true, true);
    // Retry one authoritative source-namespace and synthetic discovery after
    // pressure deferred an ingress.
    // This external frontend boundary, unlike asyncPoll, may capture/start
    // owner work.
    if (_state->deferredFullCapture.load(std::memory_order_acquire)) {
        _Ingress recovery;
        recovery.forceFullDiscovery = true;
        recovery.recoverSourceNamespace = true;
        _CaptureAndSubmit(std::move(recovery));
        _DrainPublications(true, true);
    }
}
void UsdGenGroomSceneIndex::DrainRetired() { SceneService().DrainRetired(); }

double UsdGenGroomSceneIndex::_FrameClock::Sample(
    std::optional<double> const& stageNow, std::optional<double> const& globalsNow) {
    // The scene globals are sampled at their own notice, so a move of theirs
    // found here is the later one.
    if (globalsNow && (globalsNow != globals || !stageNow)) frame = globalsNow;
    else if (stageNow && stageNow != stage) frame = stageNow;
    stage = stageNow;
    if (globalsNow) globals = globalsNow;
    return frame.value_or(0.0);
}

void UsdGenGroomSceneIndex::_CaptureAndSubmit(_Ingress packet) {
    TRACE_FUNCTION();
    // A synchronous default-mode drain below can re-enter arbitrary client
    // code. Pin the public index for the entire caller-boundary operation.
    auto live = TfCreateRefPtrFromProtectedWeakPtr(_state->recipient);
    if (!live) return;
    auto state = _state;
    if (state->closing.load()) return;
    // Admission precedes sequence allocation and caller-boundary capture.
    // At capacity, record that an authoritative synthetic rescan is owed but
    // never leave a watermark for work that was not admitted.  Recovering
    // complete upstream notice forwarding requires a namespace resync, not
    // eager forwarding against the old synthetic snapshot.
    auto ingressTicket = std::make_shared<Pipeline::CommandTicket>(
        state->owner->ReserveCommandTicket());
    if (!*ingressTicket) {
        state->deferredFullCapture.store(true, std::memory_order_release);
        return;
    }
    packet.sequence = state->sequences.TryIssue();
    if (!packet.sequence) {
        // The reserved command credit is released by its RAII ticket.  Do
        // not consume recovery state or touch caller input without a bounded
        // sequence slot to eventually complete.
        state->deferredFullCapture.store(true, std::memory_order_release);
        return;
    }
    state->captureCount.fetch_add(1, std::memory_order_acq_rel);
    // Consume the pressure latch only after this command owns admission. A
    // later rejection can set it again while this capture runs.
    if (state->deferredFullCapture.exchange(false, std::memory_order_acq_rel)) {
        packet.forceFullDiscovery = true;
        packet.recoverSourceNamespace = true;
    }
    packet.sourceFull = packet.forceFullDiscovery || packet.initial;
    packet.device = usdGen::UsdGenSession::CaptureCallerDevice();
    try {
        // Use only an owner-published complete catalog. An older in-flight
        // capture may establish new external dependencies, so fall back to
        // full discovery until its ingress has been applied.
        auto catalog = state->SnapshotValue();
        std::vector<SdfPath> stack;
        if (!packet.initial && !packet.forceFullDiscovery &&
            packet.added.empty() && packet.removed.empty() &&
            catalog->captureTrusted && catalog->capturedThrough == packet.sequence - 1) {
            packet.fullPopulation = false;
            for (auto const& member : catalog->members) {
                if (member.dormant) {
                    // Edits of a dormant groom's operators, surfaces and
                    // inputs, and frame changes, are no-ops. Only a change
                    // of its Description's resolved visibility can wake it.
                    if (std::any_of(packet.dirtied.begin(), packet.dirtied.end(),
                            [&member](auto const& dirty) {
                                return member.description.HasPrefix(dirty.primPath) &&
                                    TouchesVisibility(dirty.dirtyLocators);
                            }))
                        stack.push_back(member.root);
                    continue;
                }
                bool affected = !member.dependencies;
                for (auto const& dirty : packet.dirtied) {
                    auto const& path = dirty.primPath;
                    // The scene globals on the root carry the current frame.
                    // During playback they change after the stage time has
                    // already dirtied every animated input, so a frame change
                    // on its own only matters to a description that reads
                    // $frame or $time.
                    if (path.IsAbsoluteRootPath() &&
                        OnlySceneGlobals(dirty.dirtyLocators)) {
                        if (member.readsTime) affected = true;
                        if (affected) break;
                        continue;
                    }
                    if (path.HasPrefix(member.root) || member.root.HasPrefix(path)) affected = true;
                    if (member.dependencies) for (auto const& dependency : *member.dependencies)
                        // A dirty on an ancestor can change a resolved input.
                        // A sibling child of a queried metadata container
                        // cannot change that container's own sampled values.
                        if (dependency.HasPrefix(path)) affected = true;
                    if (affected) break;
                }
                if (affected) stack.push_back(member.root);
            }
            packet.captureRoots = stack;
            TF_DEBUG(USDGEN_INGRESS).Msg(
                "usdGen ingress   %zu dirty entries (first %s): %zu of %zu grooms affected\n",
                packet.dirtied.size(),
                packet.dirtied.empty() ? "-" : packet.dirtied.front().primPath.GetText(),
                stack.size(), catalog->members.size());
        } else {
            stack.push_back(SdfPath::AbsoluteRootPath());
            TF_DEBUG(USDGEN_INGRESS).Msg(
                "usdGen ingress   %zu dirty/%zu added/%zu removed entries: full discovery (%s)\n",
                packet.dirtied.size(), packet.added.size(), packet.removed.size(),
                packet.initial ? "initial" :
                packet.forceFullDiscovery ? "forced" :
                !packet.added.empty() || !packet.removed.empty() ? "namespace change" :
                !catalog->captureTrusted ? "catalog untrusted" :
                "an earlier ingress is not applied yet");
        }

        auto input = _GetInputSceneIndex();
        packet.stageFrame = StageFrame(input);
        // GetPrim projects empty primType groom records through __usdPrimInfo.
        // Project corresponding Added records at this caller boundary so
        // frontend notices and queries use the same type.
        if (input) for (auto& added : packet.added) if (added.primType.IsEmpty()) {
            TfToken const projected = TypeName(input->GetPrim(added.primPath));
            if (IsGroom(projected)) added.primType = projected;
        }
        if (input && packet.sourceFull) {
            std::vector<SdfPath> sourceStack{SdfPath::AbsoluteRootPath()};
            while (!sourceStack.empty()) {
                SdfPath path = sourceStack.back(); sourceStack.pop_back();
                HdSceneIndexPrim prim = input->GetPrim(path);
                // The absolute root is a namespace anchor, not an emitted
                // scene prim; every descendant is recorded, including groom
                // internals that the cooking traversal intentionally skips.
                if (path != SdfPath::AbsoluteRootPath()) {
                    TfToken projected = prim.primType;
                    if (projected.IsEmpty()) {
                        TfToken const fallback = TypeName(prim);
                        if (IsGroom(fallback)) projected = fallback;
                    }
                    packet.source.push_back({path, projected});
                    if (packet.initial && IsRenderControl(projected))
                        _renderBuffers[path] = projected;
                }
                auto children = input->GetChildPrimPaths(path);
                sourceStack.insert(sourceStack.end(), children.begin(), children.end());
            }
        }
        // Sample the root currentFrame only when this ingress can change
        // time or must capture grooms. An unrelated dirty used to skip the
        // root entirely; reading it here counts as a groom-root rescan
        // (testUsdGenIncrementalCapture). Scene time with no affected groom
        // still advances the playback fence: StageFrame() does not touch the
        // input, and a scene-globals notice is the one empty-stack case that
        // does read the root.
        bool const sceneGlobalsNotice = std::any_of(packet.dirtied.begin(),
            packet.dirtied.end(), [](auto const& dirty) {
                return dirty.primPath.IsAbsoluteRootPath() &&
                    OnlySceneGlobals(dirty.dirtyLocators);
            });
        bool const sampleRootFrame = !stack.empty() || sceneGlobalsNotice;
        std::optional<double> globalsFrame;
        if (input && sampleRootFrame) {
            auto frame = HdSceneGlobalsSchema::GetFromParent(
                input->GetPrim(SdfPath::AbsoluteRootPath()).dataSource).GetCurrentFrame();
            if (frame) {
                double value = frame->GetTypedValue(0);
                if (std::isfinite(value)) {
                    globalsFrame = value;
                    packet.frameObserved = true;
                }
            }
        }
        // Pairs the captured geometry and native time consumers to one frame.
        packet.frame = _clock.Sample(packet.stageFrame, globalsFrame);
        if (input && !stack.empty()) {
            while (!stack.empty()) {
                const auto path = stack.back(); stack.pop_back();
                const auto prim = input->GetPrim(path);
                if (path != SdfPath::AbsoluteRootPath() && IsGroom(TypeName(prim))) {
                    auto known = std::find_if(catalog->members.begin(), catalog->members.end(),
                        [&](auto const& member) { return member.root == path; });
                    _Ingress::Input captured;
                    captured.root = captured.description = path;
                    captured.key.groomRoot = path;
                    captured.key.renderInstanceId = _renderInstanceId;
                    auto id = HdStringDataSource::Cast(HdContainerDataSource::Get(
                        prim.dataSource, HdDataSourceLocator(TfToken("sessionId"))));
                    if (id) captured.key.sessionId = id->GetTypedValue(0);
                    if (!packet.fullPopulation && known != catalog->members.end()) {
                        // Dirty-only notices cannot change child prim types.
                        // Structural resyncs always take the discovery path.
                        captured.description = known->description;
                    } else if (TypeName(prim) == TfToken("UsdGenGroom")) {
                        for (auto const& child : input->GetChildPrimPaths(path))
                            if (TypeName(input->GetPrim(child)) == TfToken("UsdGenDescription")) {
                                captured.description = child; break;
                            }
                    }
                    auto authored = input->GetPrim(RenderPath(captured.description));
                    captured.authoredRender = authored.dataSource || !authored.primType.IsEmpty();
                    if (char const* const reason =
                            DormantReason(*input, prim, path, captured.description)) {
                        TF_DEBUG(USDGEN_INGRESS).Msg(
                            "usdGen ingress   %s is dormant (%s): capture and cook skipped\n",
                            path.GetText(), reason);
                        captured.dormant = true;
                        packet.inputs.push_back(std::move(captured));
                        continue;
                    }
                    RecordingInput recorder(_pruned);
                    ::usdGenImaging::UsdGenGraphDescBuildOptions options;
                    // Hydra samples are relative to the current stage frame:
                    // keep offset zero, and gate reuse with the absolute
                    // packet frame separately. Passing packet.frame as the
                    // offset here would sample at twice the current frame.
                    // A groom waking from dormancy slept through dirties
                    // this packet does not carry, so it captures in full.
                    if (!packet.fullPopulation && known != catalog->members.end() &&
                        !known->dormant && known->frame == packet.frame) {
                        options.reuseNodes = true;
                        options.previousCache = known->cache;
                        for (auto const& dirty : packet.dirtied)
                            options.dirtyPrimPaths.push_back(dirty.primPath);
                    }
                    auto const captureStart = std::chrono::steady_clock::now();
                    auto result = ::usdGenImaging::CaptureGraphDescFromHydra(
                        recorder, captured.description, options);
                    TF_DEBUG(USDGEN_INGRESS).Msg(
                        "usdGen ingress   capture %s at frame %g: %.2f ms (%s, operator reuse %s)\n",
                        captured.description.GetText(), packet.frame,
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - captureStart).count(),
                        packet.fullPopulation ? "full population" : "dirty notice",
                        options.reuseNodes ? "on" :
                        known == catalog->members.end() ? "off: new groom" :
                        packet.fullPopulation ? "off: full population" :
                        known->dormant ? "off: waking from dormancy" :
                        "off: the frame changed");
                    captured.desc = std::make_shared<const Desc>(std::move(result.desc));
                    // A CUDA graph always has renderer-local session identity,
                    // even though this plugin does not yet hand its device
                    // buffers to stock Storm.
                    // CPU graphs retain existing explicit-session sharing.
                    captured.key.rendererLocal = std::strcmp(usdGen::UsdGenBackendName(
                        captured.desc->executionBackend), "cuda") == 0;
                    captured.cache = std::move(result.cache);
                    captured.dependencies = recorder.Dependencies(*captured.desc);
                    packet.inputs.push_back(std::move(captured));
                    continue; // never adopt nested roots under a groom
                }
                auto children = input->GetChildPrimPaths(path);
                stack.insert(stack.end(), children.begin(), children.end());
            }
        }
    } catch (...) {
        packet.failed = true;
        state->deferredFullCapture.store(true, std::memory_order_release);
        packet.inputs.clear();
        uint64_t const sequence = packet.sequence;
        (void)state->Post(std::move(*ingressTicket),
            [state, packet=std::move(packet)] { state->Apply(packet); },
            [state, sequence] { state->CompleteIngress(sequence); });
        throw;
    }
    uint64_t const sequence = packet.sequence;
    bool const synchronousAnimation = packet.synchronousAnimation;
    auto apply = [state, packet=std::move(packet)] {
        try { state->Apply(packet); }
        catch (...) {
            // Required ownership/hold updates are not transactionally
            // recoverable after an allocation/framework failure yet.
            // Never disguise partial mutation as a completed ingress.
            std::terminate();
        }
    };
    if (synchronousAnimation) {
        TRACE_SCOPE("usdGen publish resident animation with input pose");
        // Use the already admitted command's reply, not Synchronize: that
        // fence also waits for background groom cooks and quiet-time settling.
        state->owner->Await([&](std::function<void()> done) {
            if (!state->Post(std::move(*ingressTicket),
                    [apply=std::move(apply), done] { apply(); done(); },
                    [state, sequence, done] { state->CompleteIngress(sequence); done(); }))
                done();
        });
        _DrainPublications(false);
    } else {
        (void)state->Post(std::move(*ingressTicket), std::move(apply),
            [state, sequence] { state->CompleteIngress(sequence); });
    }
    // Without asyncAllow, the upstream observer call is the only legal
    // frontend delivery point.  Wait through causal attach/cook/publication
    // work, then send from this caller rather than the owner worker.
    if (!state->asyncAllowed.load(std::memory_order_acquire))
        _DrainPublications(true);
}
void UsdGenGroomSceneIndex::_ForwardRenderBufferNotices(
    Added const& added, Removed const& removed) {
    Removed buffersRemoved;
    Added buffersAdded;
    for (auto const& entry : removed) {
        auto it = _renderBuffers.lower_bound(entry.primPath);
        while (it != _renderBuffers.end() && it->first.HasPrefix(entry.primPath)) {
            buffersRemoved.emplace_back(it->first);
            it = _renderBuffers.erase(it);
        }
    }
    for (auto const& entry : added) {
        if (IsRenderControl(entry.primType)) {
            _renderBuffers[entry.primPath] = entry.primType;
            buffersAdded.push_back(entry);
        } else if (_renderBuffers.erase(entry.primPath)) {
            buffersRemoved.emplace_back(entry.primPath);
        }
    }
    // HdxTaskControllerSceneIndex creates color/depth AOVs immediately before
    // rendering. Storm needs the Bprims in its render index before AddPrims
    // returns, including when groom publication is asynchronous or saturated.
    if (!buffersRemoved.empty()) _SendPrimsRemoved(buffersRemoved);
    if (!buffersAdded.empty()) _SendPrimsAdded(buffersAdded);
}
void UsdGenGroomSceneIndex::_PrimsAdded(HdSceneIndexBase const&, Added const& entries) {
    _ForwardRenderBufferNotices(entries, {});
    _Ingress packet; packet.added = entries; _CaptureAndSubmit(std::move(packet));
}
void UsdGenGroomSceneIndex::_PrimsRemoved(HdSceneIndexBase const&, Removed const& entries) {
    _ForwardRenderBufferNotices({}, entries);
    _Ingress packet; packet.removed = entries; _CaptureAndSubmit(std::move(packet));
}
void UsdGenGroomSceneIndex::_PrimsDirtied(HdSceneIndexBase const&, Dirtied const& entries) {
    _Ingress packet;
    Dirtied buffers;
    for (auto const& entry : entries) {
        if (_renderBuffers.count(entry.primPath)) buffers.push_back(entry);
        else packet.dirtied.push_back(entry);
    }
    if (!buffers.empty()) _SendPrimsDirtied(buffers);
    if (packet.dirtied.empty() && !buffers.empty()) return;
    // Async pass-through.  With asynchronous scene processing, notices reach
    // Hydra only when the drain runs, and the drain runs on asyncPoll -- a
    // host timer (usdview: every 100 ms).  Holding upstream dirties until
    // then delays EVERY viewport update behind that timer (edits, animation,
    // selection, rig deformation), groom or not.  A dirty never changes
    // namespace, and GetPrim serves every upstream prim straight from the
    // input, so forwarding it now is exactly what the drain would send later.
    // Non-buffer namespace notices and everything synthetic (tiles, render scopes,
    // materials, the scalp cap) stay on the drain, whose snapshot ordering
    // they depend on; the packet still enters the owner so cooks and
    // dependency tracking see the dirty.
    if (_state->asyncAllowed.load(std::memory_order_acquire) &&
        !_state->closing.load(std::memory_order_acquire) && !entries.empty()) {
        auto const catalog = _state->SnapshotValue();
        for (auto const& member : catalog->members) {
            if (!member.animation || member.dormant) continue;
            for (auto const& dirty : packet.dirtied) {
                auto const& path = dirty.primPath;
                if (path.HasPrefix(member.root) || member.root.HasPrefix(path) ||
                    !member.dependencies || std::any_of(member.dependencies->begin(),
                        member.dependencies->end(), [&](auto const& dependency) {
                            return dependency.HasPrefix(path);
                        })) {
                    packet.synchronousAnimation = true;
                    break;
                }
            }
            if (packet.synchronousAnimation) break;
        }
        // Install the hair snapshot before notifying any observer about the
        // matching rig pose. The drain combines both in the same dirty batch.
        if (!packet.synchronousAnimation) {
            _SendPrimsDirtied(packet.dirtied);
            packet.dirtiedDelivered = true;
        }
    }
    // Also drain unrelated completions without awaiting background work:
    // those that landed before this notice. Draining after the submit would
    // also install this packet's own result whenever the owner finished it
    // first, so an async edit could appear before asyncPoll or not, by race.
    if (_state->asyncAllowed.load(std::memory_order_acquire)) _DrainPublications(false);
    _CaptureAndSubmit(std::move(packet));
}
void UsdGenGroomSceneIndex::_PrimsRenamed(HdSceneIndexBase const& sender,
    HdSceneIndexObserver::RenamedPrimEntries const& entries) {
    _Ingress packet;
    HdSceneIndexObserver::ConvertPrimsRenamedToRemovedAndAdded(sender, entries,
        &packet.removed, &packet.added);
    _ForwardRenderBufferNotices(packet.added, packet.removed);
    _CaptureAndSubmit(std::move(packet));
}

void UsdGenGroomSceneIndex::_SystemMessage(
    TfToken const& messageType, HdDataSourceBaseHandle const&) {
    if (messageType == HdSystemMessageTokens->asyncAllow) {
        _state->asyncAllowed.store(true, std::memory_order_release);
        return;
    }
    if (messageType == HdSystemMessageTokens->asyncPoll &&
        _state->asyncAllowed.load(std::memory_order_acquire)) {
        // Poll never awaits owner work. The engine's temporary observer sees
        // these notices. A quiet GPU preview also schedules its final CPU
        // picking/occlusion refresh on the owner, without recapturing Hydra.
        auto live = TfCreateRefPtrFromProtectedWeakPtr(_state->recipient);
        if (!live) return;
        _DrainPublications(false);
        if (usdGen::UsdGenRbfAnimationEnabled()) {
            auto state = _state;
            state->Post([state] { state->SettleAnimations(); });
        }
        // The one exception: a notice dropped under admission backpressure
        // (deferredFullCapture) is owed an authoritative rescan, and in async
        // mode nothing else would run it until the NEXT external notice --
        // so the last write of a brush drag could stay uncooked until the
        // user touched the stage again.  The poll is the Hydra-thread
        // boundary that keeps arriving without one, so it retries the
        // recovery here.  _CaptureAndSubmit is non-blocking in async mode
        // (it posts; a later poll delivers), and while admission is still
        // saturated it only re-arms the latch, so a stalled owner costs one
        // failed ticket reservation per poll.
        //
        // Threading: this capture reads the INPUT scene index (the UsdImaging
        // stage scene index), which is only safe on the thread that edits
        // the stage and delivers its notices.  asyncPoll is sent from
        // UsdImagingGLEngine::PollForAsynchronousUpdates, which usdview (and
        // every client we support) calls on that same application/main
        // thread; a client polling from another thread must not enable
        // asyncAllowed.
        //
        // Scope: the recovery restamps EVERY source and rescans the whole
        // catalog, re-cooking every groom.  Recovering only the dropped
        // paths is not possible: a latch set by Apply (a full-source packet
        // older than sourceThrough) or by a throwing capture has no path set,
        // and a dropped Added/Removed needs the namespace resync regardless.
        //
        // Back-off: a recovery that THROWS (not one merely refused by
        // admission) waits 50 ms doubling to 2 s before the next poll
        // retries, and warns once until a recovery succeeds.
        int64_t const now = std::chrono::steady_clock::now().time_since_epoch().count();
        if (_state->deferredFullCapture.load(std::memory_order_acquire) &&
            !_state->closing.load(std::memory_order_acquire) &&
            now >= _state->pollRecoveryNotBefore.load(std::memory_order_acquire)) {
            TF_DEBUG(USDGEN_INGRESS).Msg(
                "usdGen ingress   asyncPoll retries a pressure-deferred rescan\n");
            _Ingress recovery;
            recovery.forceFullDiscovery = true;
            recovery.recoverSourceNamespace = true;
            // A failed capture re-arms the latch itself; never let it
            // escape into the engine's poll.
            try {
                _CaptureAndSubmit(std::move(recovery));
                _state->pollRecoveryFailures.store(0, std::memory_order_release);
                _state->pollRecoveryWarned.store(false, std::memory_order_release);
            } catch (...) {
                uint32_t const failures =
                    _state->pollRecoveryFailures.fetch_add(1, std::memory_order_acq_rel) + 1;
                auto const backoff = (std::min)(std::chrono::milliseconds(2000),
                    std::chrono::milliseconds(50) * (int64_t(1) << (std::min<uint32_t>)(failures - 1, 6)));
                _state->pollRecoveryNotBefore.store(
                    now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(backoff).count(),
                    std::memory_order_release);
                if (!_state->pollRecoveryWarned.exchange(true, std::memory_order_acq_rel))
                    TF_WARN("usdGen deferred rescan failed; asyncPoll backs off and retries");
            }
        }
    }
}

HdSceneIndexPrim UsdGenGroomSceneIndex::GetPrim(SdfPath const& path) const {
    auto snapshot = _state->VisibleSnapshot();
    auto input = _GetInputSceneIndex();
    auto authored = input ? input->GetPrim(path) : HdSceneIndexPrim();
    // Authored namespace collisions win, including authored tile paths.
    if (authored.dataSource || !authored.primType.IsEmpty()) {
        if (authored.primType.IsEmpty() && IsGroom(TypeName(authored)))
            authored.primType = TypeName(authored);
        return authored;
    }
    for (auto const& g : snapshot->members) {
        if (path == g.root) return {TfToken("UsdGenGroom"), {}};
        if (g.animation) {
            auto computation = g.animation->computations.find(path);
            if (computation != g.animation->computations.end())
                return {TfToken("extComputation"), computation->second};
        }
        if (path == RenderPath(g.description))
            return {TfToken("scope"), RenderDataSource()};
        if (path == MaterialPath(g.description))
            return {TfToken("material"),
                    ::usdGenImaging::UsdGenTilePublisher::
                        BuildDefaultMaterialDataSource(g.look)};
        bool flat = false;
        if (::usdGenImaging::UsdGenTilePublisher::IsPreviewMaterialPath(
                g.description, path, &flat) &&
            BoundPreviewMaterial(g.description, *g.tiles) == path)
            return {TfToken("material"),
                    ::usdGenImaging::UsdGenTilePublisher::
                        BuildPreviewMaterialDataSource(flat)};
        // The scalp-shadow cap. It carries no primOrigin and takes no
        // DescriptionOverlay: picking passes straight through it to whatever
        // the user authored underneath, and it never highlights.
        if (_publishScalpShadow && g.scalpShadow) {
            using Publisher = ::usdGenImaging::UsdGenTilePublisher;
            int const levels = g.scalpMask ? Publisher::ScalpShadowMaskLevels() : 0;
            auto shown = [&](HdContainerDataSourceHandle const& ds) {
                return HdSceneIndexPrim{TfToken("mesh"), g.hidden
                    ? HdOverlayContainerDataSource::New(HiddenOverlay(), ds) : ds};
            };
            if (path == ScalpShadowPath(g.description)) return shown(g.scalpShadow);
            if (path == ScalpShadowMaterialPath(g.description))
                return {TfToken("material"),
                        Publisher::BuildScalpShadowMaterialDataSource(g.look, levels, false)};
            if (g.scalpMask && path == ScalpShadowMaskPath(g.description))
                return shown(g.scalpMask);
            if (g.scalpMask && path == ScalpShadowMaskMaterialPath(g.description))
                return {TfToken("material"),
                        Publisher::BuildScalpShadowMaterialDataSource(g.look, levels, true)};
        }
        if (g.instances) {
            InstancesShown const& in = *g.instances;
            if (path == in.instancer)
                return {HdPrimTypeTokens->instancer, g.hidden
                    ? HdOverlayContainerDataSource::New(HiddenOverlay(), in.instancerSource)
                    : in.instancerSource};
            for (size_t i = 0; i < in.mirrors.size(); ++i) {
                if (path != in.mirrors[i]) continue;
                // The prototype as upstream serves it, instanced by the
                // instancer and visible (its original may sit hidden).
                HdSceneIndexPrim const source = input ? input->GetPrim(in.sources[i]) : HdSceneIndexPrim();
                if (!source.dataSource) return {};
                return {source.primType, HdOverlayContainerDataSource::New({
                    g.hidden ? HiddenOverlay() : nullptr,
                    ::usdGenImaging::UsdGenBuildPrototypeOverlay(in.instancer, path),
                    source.dataSource})};
            }
        }
        auto tile = g.tiles->find(path);
        if (tile == g.tiles->end()) continue;
        // The synthetic tiles are not in the input scene, so the filters that
        // sit UPSTREAM of this index never reach them:
        //   * HdsiLegacyDisplayStyleOverrideSceneIndex (the usdview
        //     complexity slider, pushed as SetRefineLevelFallback) and
        //   * UsdImagingSelectionSceneIndex (the viewport selection
        //     highlight, stamped as a `selections` vector)
        // both only touch prims of the stage.  Both DO reach the owning
        // UsdGenDescription, which is a real stage prim, so republish its
        // opinion onto every tile of that groom.  Upstream goes FIRST: the
        // slider wins, and the publication's own refineLevel stays as the
        // underlay fallback for a host that offers no opinion at all.  The
        // On Storm only, the same overlay masks material bindings at the
        // two lowest levels to match its native curve repr restrictions.
        // A hidden groom's tiles read invisible over all of it.
        HdContainerDataSourceHandle const upstream = DescriptionOverlay(
            input, g.description, path, tile->second, _stormMaterialPolicy);
        HdContainerDataSourceHandle animation;
        if (g.animation) {
            auto overlay = g.animation->overlays.find(path);
            if (overlay != g.animation->overlays.end())
                animation = overlay->second;
        }
        if (upstream || animation || g.hidden)
            // Resolve all layers together. A nested overlay consumes blocks
            // before they reach the tile (notably points/materialBindings).
            return {TfToken("basisCurves"),
                    HdOverlayContainerDataSource::New({
                        g.hidden ? HiddenOverlay() : nullptr, upstream, animation, tile->second})};
        return {TfToken("basisCurves"), tile->second};
    }
    return {};
}
SdfPathVector UsdGenGroomSceneIndex::GetChildPrimPaths(SdfPath const& path) const {
    auto snapshot = _state->VisibleSnapshot();
    auto input = _GetInputSceneIndex();
    auto result = input ? input->GetChildPrimPaths(path) : SdfPathVector();
    auto append = [&](SdfPath const& child) {
        if (std::find(result.begin(), result.end(), child) == result.end()) result.push_back(child);
    };
    for (auto const& g : snapshot->members) {
        if (path == g.description) append(RenderPath(g.description));
        if (path == RenderPath(g.description)) {
            // Tiles first: callers index the render scope's children
            // positionally to reach "a tile".
            for (auto const& tile : *g.tiles) append(tile.first);
            append(MaterialPath(g.description));
            SdfPath const preview = BoundPreviewMaterial(g.description, *g.tiles);
            if (!preview.IsEmpty()) append(preview);
            if (_publishScalpShadow && g.scalpShadow) {
                append(ScalpShadowPath(g.description));
                append(ScalpShadowMaterialPath(g.description));
                if (g.scalpMask) {
                    append(ScalpShadowMaskPath(g.description));
                    append(ScalpShadowMaskMaterialPath(g.description));
                }
            }
            if (g.instances) append(g.instances->instancer);
        }
        if (g.instances && path == g.instances->instancer)
            for (SdfPath const& mirror : g.instances->mirrors) append(mirror);
        if (g.animation) for (auto const& computation : g.animation->computations)
            if (computation.first.GetParentPath() == path) append(computation.first);
    }
    return result;
}
int64_t UsdGenGroomSceneIndex::_TestPublishedGeneration(SdfPath const& root) const {
    auto snapshot = _state->VisibleSnapshot();
    for (auto const& g : snapshot->members) if (g.root == root) return g.generation;
    return -1;
}
size_t UsdGenGroomSceneIndex::_TestPublishedTileCount(SdfPath const& root) const {
    auto snapshot = _state->VisibleSnapshot();
    for (auto const& g : snapshot->members) if (g.root == root) return g.tiles->size();
    return 0;
}
uint64_t UsdGenGroomSceneIndex::_TestIssuedIngress() const noexcept {
    return _state->sequences.LastIssued();
}
bool UsdGenGroomSceneIndex::_TestHoldOwnerCredit() {
    auto ticket = _state->owner->ReserveCommandTicket();
    if (!ticket) return false;
    _state->testHeldCredits.push_back(std::move(ticket));
    return true;
}
void UsdGenGroomSceneIndex::_TestReleaseOwnerCredit() {
    _state->testHeldCredits.clear();
}
void UsdGenGroomSceneIndex::_TestDrainOwnerWithoutFrontend() const {
    _state->Synchronize();
}
size_t UsdGenGroomSceneIndex::_TestPendingPublicationCount() const {
    return _state->pending.Load() ? 1 : 0;
}
std::weak_ptr<void const> UsdGenGroomSceneIndex::_TestPendingSnapshotWeak() const {
    std::shared_ptr<void const> owner = _state->pending.Load();
    return owner;
}
std::weak_ptr<void const> UsdGenGroomSceneIndex::_TestPendingTileMapWeak(
    SdfPath const& root) const {
    auto pending = _state->pending.Load();
    if (!pending) return {};
    for (auto const& g : pending->members) if (g.root == root) {
        std::shared_ptr<void const> owner = g.tiles;
        return owner;
    }
    return {};
}
int64_t UsdGenGroomSceneIndex::_TestPendingPublishedGeneration(SdfPath const& root) const {
    auto pending = _state->pending.Load();
    if (!pending) return -1;
    for (auto const& g : pending->members) if (g.root == root) return g.generation;
    return -1;
}
uint64_t UsdGenGroomSceneIndex::_TestCaptureCount() const noexcept {
    return _state->captureCount.load(std::memory_order_acquire);
}
uint64_t UsdGenGroomSceneIndex::ProcessCookCount() noexcept {
    return _State::ProcessCooks().load(std::memory_order_acquire);
}
uint64_t UsdGenGroomSceneIndex::ProcessPublishCount() noexcept {
    return _State::ProcessPublishes().load(std::memory_order_acquire);
}
uint64_t UsdGenGroomSceneIndex::_TestCookCount() const noexcept {
    return _state->cookCount.load(std::memory_order_acquire);
}
std::string UsdGenGroomSceneIndex::PlaybackStatusJson(std::string const& selector, double frame) {
    auto reply = [](char const* state, std::string const& error, std::string const& signature = {}) {
        return JsWriteToString(JsValue(JsObject{{"state", JsValue(state)},
            {"ready", JsValue(std::string(state) == "ready")},
            {"error", JsValue(error)}, {"signature", JsValue(signature)}}));
    };
    JsValue parsed = JsParseString(selector);
    if (!parsed.IsObject() || !std::isfinite(frame))
        return reply("unavailable", "Invalid playback selector or frame");
    auto const& object = parsed.GetJsObject();
    auto renderer = object.find("renderer"), rootsValue = object.find("roots");
    if (renderer == object.end() || !renderer->second.IsString() ||
        rootsValue == object.end() || !rootsValue->second.IsArray())
        return reply("unavailable", "Playback selector requires renderer and roots");
    std::string const rendererName = renderer->second.GetString();
    if (rendererName != "GL" && rendererName != "Storm" && rendererName != "HdStormRendererPlugin")
        return reply("unavailable", "Playback publication binding supports the Storm viewer");
    std::set<SdfPath> roots;
    for (auto const& value : rootsValue->second.GetJsArray()) {
        if (!value.IsString() || !SdfPath::IsValidPathString(value.GetString()))
            return reply("unavailable", "Invalid expected groom root");
        SdfPath path(value.GetString());
        if (!path.IsAbsolutePath() || !path.IsPrimPath())
            return reply("unavailable", "Expected groom roots must be absolute prim paths");
        roots.insert(path);
    }
    auto& service = SceneService();
    uint64_t const lifecycle = service.playbackLifecycle.load(std::memory_order_acquire);
    uint64_t const liveCount = service.playbackLive.load(std::memory_order_acquire);
    auto entries = service.registered.Load();
    std::vector<std::shared_ptr<_State>> live, relevant;
    for (auto const& entry : *entries) if (auto state = entry.state.lock()) {
        if (state->closing.load(std::memory_order_acquire)) continue;
        live.push_back(state);
        if (state->progressiveRenderer) relevant.push_back(state);
    }
    if (lifecycle != service.playbackLifecycle.load(std::memory_order_acquire) || live.size() != liveCount)
        return reply("pending", "Scene-index population or lifecycle registration is pending");
    if (relevant.empty()) return reply("unavailable", "No live Storm groom scene index");
    if (relevant.size() != 1) return reply("ambiguous", "Multiple live Storm groom scene indexes cannot be bound to this viewer");
    auto const& state = relevant.front();
    uint64_t const issued = state->sequences.LastIssued();
    auto catalog = state->SnapshotValue(), visible = state->VisibleSnapshot();
    if (!catalog->populationInitialized || !catalog->captureTrusted ||
        state->deferredFullCapture.load(std::memory_order_acquire) || catalog->capturedThrough != issued)
        return reply("pending", "Current groom population and input capture are incomplete");
    std::set<SdfPath> actual;
    for (auto const& groom : catalog->members) actual.insert(groom.root);
    if (actual != roots) return reply("unavailable", "Viewer groom roots do not match the sole Storm scene index");
    if (catalog != visible || catalog->outstandingHolds)
        return reply("pending", "Current groom work or Hydra publication is pending");
    if (catalog->sceneFrame != frame)
        return reply("pending", "Scene index has not captured the requested frame");
    for (auto const& groom : catalog->members) {
        if (groom.dormant) continue;
        if (groom.activeCooks || groom.deferredCook || groom.progressActive)
            return reply("pending", "Current groom cook is incomplete");
        if (groom.playbackFailed || groom.structuralPending || groom.generation < 0)
            return reply("failed", "Current groom request has no complete successful publication");
        if (groom.hidden) return reply("pending", "Current groom visibility publication is pending");
        if (groom.readsTime && groom.publishedFrame != frame)
            return reply("pending", "Time-dependent groom publication belongs to another frame");
    }
    if (issued != state->sequences.LastIssued() ||
        state->deferredFullCapture.load(std::memory_order_acquire) ||
        state->closing.load(std::memory_order_acquire) ||
        catalog != state->SnapshotValue() || visible != state->VisibleSnapshot() ||
        lifecycle != service.playbackLifecycle.load(std::memory_order_acquire))
        return reply("pending", "Publication changed during the readiness snapshot");
    std::ostringstream signature;
    signature.precision(17);
    signature << lifecycle << ':' << state.get() << ':' << catalog->publicationSerial << ':' << issued << ':' << frame;
    return reply("ready", "", signature.str());
}
bool UsdGenGroomSceneIndex::_TestStaleProgressRejected(SdfPath const& root) const {
    bool rejected = false;
    _state->owner->InvokeOwner([&] {
        for (auto const& item : _state->members) {
            auto const& g = item.second;
            if (g->root != root || !g->session || !g->structuralRevision ||
                g->structuralPending) continue;
            auto tile = std::make_shared<usdGen::UsdGenSession::TileProgress>();
            tile->epoch = (std::max)(uint64_t{1}, g->progressEpoch + 1);
            tile->sequence = 1;
            auto one = usdGen::UsdGenNewCurvePublication();
            one->tiles.emplace_back();
            one->tiles.back().prim = usdGen::UsdGenPrimRef{usdGenUsd::KeyOf(g->description),
                                                           usdGen::UsdGenPublishRole::Tile, 0};
            one->groups = 1;
            tile->tile = std::move(one);
            Session::ProgressPayload payload;
            payload.epoch = tile->epoch;
            payload.sequence = tile->sequence;
            payload.tiles = std::make_shared<const std::vector<Session::TileProgressPtr>>(
                std::vector<Session::TileProgressPtr>{tile});
            auto const tiles = g->tiles;
            uint64_t const epoch = g->progressEpoch;
            uint64_t const publishes = _State::ProcessPublishes().load(
                std::memory_order_acquire);
            // This is the queued direct callback from before an edit, replayed
            // after the new terminal has cleared structuralPending.
            _state->PublishProgress(g, g->session, g->attachmentEpoch,
                payload, g->structuralRevision - 1);
            rejected = g->tiles == tiles && g->progressEpoch == epoch &&
                _State::ProcessPublishes().load(std::memory_order_acquire) == publishes;
            break;
        }
    });
    return rejected;
}
void UsdGenGroomSceneIndex::_TestOwnerCommandBarrier() const {
    _state->owner->InvokeOwner([] {});
}
uint64_t UsdGenGroomSceneIndex::_TestSequenceLastIssued() const noexcept {
    return _state->sequences.LastIssued();
}
uint64_t UsdGenGroomSceneIndex::_TestSequenceCompletedThrough() const noexcept {
    return _state->sequences.CompletedThrough();
}
uint64_t UsdGenGroomSceneIndex::_TestSequenceCapacity() const noexcept {
    return _state->sequences.Capacity();
}
size_t UsdGenGroomSceneIndex::_TestEventHistoryCount() const {
    return _state->events.size();
}
size_t UsdGenGroomSceneIndex::_TestTombstoneHistoryCount() const {
    return _state->tombstones.size();
}
size_t UsdGenGroomSceneIndex::_TestUsedSessionWeakCount() const {
    auto value = std::make_shared<size_t>(0);
    _state->owner->InvokeOwner([state=_state, value] { *value = state->usedSessions.size(); });
    return *value;
}
size_t UsdGenGroomSceneIndex::_TestUsedSessionLiveUniqueCount() const {
    auto value = std::make_shared<size_t>(0);
    _state->owner->InvokeOwner([state=_state, value] {
        std::vector<TfWeakPtr<Session>> seen;
        for (auto const& weak : state->usedSessions) {
            if (weak.IsExpired()) continue;
            if (std::find(seen.begin(), seen.end(), weak) == seen.end()) {
                seen.push_back(weak); ++*value;
            }
        }
    });
    return *value;
}
void UsdGenGroomSceneIndex::_TestSetCommandCapacity(uint64_t capacity) {
    if (capacity < 2)
        throw std::invalid_argument("groom test command capacity must retain close and ingress credits");
    s_testCommandCapacity.store(capacity, std::memory_order_release);
}
void UsdGenGroomSceneIndex::_TestSetSequenceCapacity(uint64_t capacity) {
    if (!capacity)
        throw std::invalid_argument("groom test sequence capacity must be nonzero");
    s_testSequenceCapacity.store(capacity, std::memory_order_release);
}
size_t UsdGenGroomSceneIndex::_TestRetainedSceneStateCount() { return SceneService().RetainedStateCount(); }
size_t UsdGenGroomSceneIndex::_TestLiveSceneStateCount() { return SceneService().LiveStateCount(); }
uint64_t UsdGenGroomSceneIndex::_TestRetirementRecordCount() {
    return UsdGenSceneService::RetirementRecordCount();
}
void UsdGenGroomSceneIndex::_TestSceneServiceBarrier() { SceneService().Barrier(); }
void UsdGenGroomSceneIndex::_TestArmFinalDeleterPause() {
    FinalDeleterGate().Store(std::make_shared<TestFinalDeleterGate>());
}
void UsdGenGroomSceneIndex::_TestWaitFinalDeleterPause() {
    if (auto gate = FinalDeleterGate().Load()) gate->entered.Wait();
}
void UsdGenGroomSceneIndex::_TestReleaseFinalDeleterPause() {
    if (auto gate = FinalDeleterGate().Load()) gate->release.Open();
    FinalDeleterGate().Store(nullptr);
}
void UsdGenGroomSceneIndex::_TestArmDrainWait() {
    DrainWaitGate().Store(std::make_shared<TestDrainWaitGate>());
}
void UsdGenGroomSceneIndex::_TestWaitDrainWait() {
    if (auto gate = DrainWaitGate().Load()) gate->entered.Wait();
}
void UsdGenGroomSceneIndex::_TestReleaseDrainWait() {
    DrainWaitGate().Store(nullptr);
}

PXR_NAMESPACE_CLOSE_SCOPE
