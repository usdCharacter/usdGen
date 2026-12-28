// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenImaging/publish/instances.h"

#include "usdGen/api/channel.h"
#include "usdGen/api/elementSet.h"
#include "usdGen/api/engine.h"
#include "usdGen/api/graphSpec.h"
#include "usdGen/api/publishDesc.h"
#include "usdGen/api/ext/registrar.h"
#include "usdGen/api/ext/typeRegistry.h"
#include "usdGenUsd/convert/math.h"
#include "usdGenUsd/lower.h"
#include "usdGenUsd/presentation.h"

#include "pxr/base/gf/quatf.h"
#include "pxr/base/gf/quath.h"
#include "pxr/base/gf/vec3f.h"
#include "pxr/imaging/hd/instancedBySchema.h"
#include "pxr/imaging/hd/instancerTopologySchema.h"
#include "pxr/imaging/hd/primOriginSchema.h"
#include "pxr/imaging/hd/primvarSchema.h"
#include "pxr/imaging/hd/primvarsSchema.h"
#include "pxr/imaging/hd/purposeSchema.h"
#include "pxr/imaging/hd/retainedDataSource.h"
#include "pxr/imaging/hd/tokens.h"
#include "pxr/imaging/hd/visibilitySchema.h"
#include "pxr/imaging/hd/xformSchema.h"

#include <atomic>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace usdGenImaging {

using namespace usdGen;

namespace {

// 0: not registered, 1: a thread is registering, 2: registered.
std::atomic<int> gState{0};

constexpr UsdGenSlot kNoSlot = UsdGenSlot(0xFFFFu);

/// Channel slots by role (see the header).
struct Bindings {
    UsdGenSlot position[3] = {kNoSlot, kNoSlot, kNoSlot};
    UsdGenSlot positionPacked = kNoSlot, orientation = kNoSlot, scale = kNoSlot, proto = kNoSlot,
               id = kNoSlot;
    uint8_t scaleArity = 0;
};

bool IsProtoIndexName(UsdGenToken const &name)
{
    char const *const text = name.GetText();
    return std::strcmp(text, "protoIndex") == 0 || std::strcmp(text, "__protoIndex") == 0;
}

Bindings Bind(UsdGenChannelTable const &table)
{
    Bindings b;
    auto first = [](UsdGenSlot *slot, UsdGenSlot s) {
        if (*slot == kNoSlot) *slot = s;
    };
    for (UsdGenSlot s = 0; s < table.Size(); ++s) {
        UsdGenChannelDesc const &d = table[s];
        if (d.level != 1) continue;
        switch (d.role) {
        case UsdGenChannelRole::Position:
            if (d.scalar != UsdGenScalar::F32) break;
            if (d.arity == 1 && d.component < 3) first(&b.position[d.component], s);
            else if (d.arity == 3) first(&b.positionPacked, s);
            break;
        case UsdGenChannelRole::Frame:
            if (d.scalar == UsdGenScalar::F32 && d.arity == 4) first(&b.orientation, s);
            break;
        case UsdGenChannelRole::Width:
            if (d.scalar == UsdGenScalar::F32 && (d.arity == 3 || d.arity == 1) && b.scale == kNoSlot) {
                b.scale = s;
                b.scaleArity = d.arity;
            }
            break;
        case UsdGenChannelRole::Id:
            if (d.scalar == UsdGenScalar::U64 && d.arity == 1) first(&b.id, s);
            break;
        case UsdGenChannelRole::Other:
            if (d.scalar == UsdGenScalar::I32 && d.arity == 1 && IsProtoIndexName(d.name)) first(&b.proto, s);
            break;
        default:
            break;
        }
    }
    return b;
}

/// The column of `slot` when it holds at least `n` values of T, else empty.
template <class T>
UsdGenSpan<const T> ColumnOf(UsdGenElementSet const &set, UsdGenSlot slot, size_t n)
{
    if (slot == kNoSlot) return {};
    UsdGenSpan<const T> const c = set.Column<T>(slot);
    return c.size() >= n ? c : UsdGenSpan<const T>();
}

struct Fnv {
    uint64_t h = 0xcbf29ce484222325ull;
    void Bytes(void const *data, size_t n)
    {
        auto const *p = static_cast<unsigned char const *>(data);
        for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    }
    template <class T>
    void Arr(VtArray<T> const &a)
    {
        uint64_t const n = a.size();
        Bytes(&n, sizeof(n));
        if (n) Bytes(a.cdata(), a.size() * sizeof(T));
    }
    void Str(std::string const &s)
    {
        uint64_t const n = s.size();
        Bytes(&n, sizeof(n));
        Bytes(s.data(), s.size());
    }
};

UsdGenRef<const UsdGenPublication> Build(UsdGenPublishContext const &ctx)
{
    if (!ctx.terminal) return {};
    UsdGenElementSet const &set = *ctx.terminal;
    UsdGenChannelTable const &table = set.Channels();
    UsdGenRef<UsdGenInstancesPublication> const pub(new UsdGenInstancesPublication(table.Layout().primitive));
    pub->groups = uint32_t(ctx.groups.size());
    size_t const n = set.Count(1);
    Bindings const b = Bind(table);

    UsdGenSpan<const float> const px = ColumnOf<float>(set, b.position[0], n),
                                  py = ColumnOf<float>(set, b.position[1], n),
                                  pz = ColumnOf<float>(set, b.position[2], n),
                                  packed = ColumnOf<float>(set, b.positionPacked, n * 3),
                                  orient = ColumnOf<float>(set, b.orientation, n * 4),
                                  scale = ColumnOf<float>(set, b.scale, n * b.scaleArity);
    UsdGenSpan<const int32_t> const proto = ColumnOf<int32_t>(set, b.proto, n);
    UsdGenSpan<const uint64_t> const ids = ColumnOf<uint64_t>(set, b.id, n);

    pub->translations.resize(n);
    pub->rotations.resize(n);
    pub->scales.resize(n);
    pub->protoIndices.resize(n);
    bool const planar = px.size() && py.size() && pz.size();
    for (size_t i = 0; i < n; ++i) {
        pub->translations[i] = planar ? GfVec3f(px[i], py[i], pz[i])
            : packed.size() ? GfVec3f(packed[i * 3], packed[i * 3 + 1], packed[i * 3 + 2])
                            : GfVec3f(0.0f);
        pub->rotations[i] = orient.size()
            ? GfQuath(GfQuatf(orient[i * 4 + 3], orient[i * 4], orient[i * 4 + 1], orient[i * 4 + 2]))
            : GfQuath::GetIdentity();
        pub->scales[i] = !scale.size() ? GfVec3f(1.0f)
            : b.scaleArity == 3 ? GfVec3f(scale[i * 3], scale[i * 3 + 1], scale[i * 3 + 2])
                                : GfVec3f(scale[i]);
        pub->protoIndices[i] = proto.size() ? proto[i] : 0;
    }
    if (ids.size()) pub->ids.assign(ids.data(), ids.data() + n);

    // Harvest dynamic level-1 channels as instance-interpolated primvars for
    // Hydra/Storm. To stay well within OpenGL/Storm's per-stage SSBO budget
    // (16 vertex storage blocks on software/desktop GL), pack the four scalar
    // scale surface look channels into a single vec4 `scaleSurfaceParams`
    // (roughness, iridescence, metallic, wear) and omit internal intermediate
    // channels (`scaleFlowT`, `scaleLayer`, `scalePattern`, `scaleRootUV`) from
    // the GPU SSBO binding table.
    UsdGenSpan<const float> sRough, sIrid, sMetal, sWear;
    for (UsdGenSlot s = table.StaticCount(); s < table.Size(); ++s) {
        UsdGenChannelDesc const &d = table[s];
        if (d.level != 1 || d.name.IsEmpty() || d.arity == 0) continue;
        TfToken const tok(d.name.GetText());
        if (tok == TfToken("scaleRoughness") && d.scalar == UsdGenScalar::F32 && d.arity == 1) {
            sRough = ColumnOf<float>(set, s, n);
            continue;
        }
        if (tok == TfToken("scaleIridescence") && d.scalar == UsdGenScalar::F32 && d.arity == 1) {
            sIrid = ColumnOf<float>(set, s, n);
            continue;
        }
        if (tok == TfToken("scaleMetallic") && d.scalar == UsdGenScalar::F32 && d.arity == 1) {
            sMetal = ColumnOf<float>(set, s, n);
            continue;
        }
        if (tok == TfToken("scaleWear") && d.scalar == UsdGenScalar::F32 && d.arity == 1) {
            sWear = ColumnOf<float>(set, s, n);
            continue;
        }
        if (tok == TfToken("scaleFlowT") || tok == TfToken("scaleLayer") ||
            tok == TfToken("scalePattern") || tok == TfToken("scaleRootUV")) {
            continue;
        }

        UsdGenInstancesPublication::ExtraPrimvar ep;
        ep.name = tok;
        if (ep.name == TfToken("displayColor")) ep.role = TfToken("color");
        else if (ep.name == TfToken("st")) ep.role = TfToken("textureCoordinate");

        if (d.scalar == UsdGenScalar::F32) {
            UsdGenSpan<const float> const col = ColumnOf<float>(set, s, n * d.arity);
            if (col.size() < n * d.arity) continue;
            if (d.arity == 1) {
                VtFloatArray a(n);
                std::memcpy(a.data(), col.data(), n * sizeof(float));
                ep.bytes = n * sizeof(float);
                ep.values = VtValue::Take(a);
            } else if (d.arity == 2) {
                VtVec2fArray a(n);
                for (size_t i = 0; i < n; ++i) a[i] = GfVec2f(col[i * 2], col[i * 2 + 1]);
                ep.bytes = n * sizeof(GfVec2f);
                ep.values = VtValue::Take(a);
            } else if (d.arity == 3) {
                VtVec3fArray a(n);
                for (size_t i = 0; i < n; ++i) a[i] = GfVec3f(col[i * 3], col[i * 3 + 1], col[i * 3 + 2]);
                ep.bytes = n * sizeof(GfVec3f);
                ep.values = VtValue::Take(a);
            } else if (d.arity == 4) {
                VtVec4fArray a(n);
                for (size_t i = 0; i < n; ++i)
                    a[i] = GfVec4f(col[i * 4], col[i * 4 + 1], col[i * 4 + 2], col[i * 4 + 3]);
                ep.bytes = n * sizeof(GfVec4f);
                ep.values = VtValue::Take(a);
            } else {
                continue;
            }
        } else if (d.scalar == UsdGenScalar::I32 && d.arity == 1) {
            UsdGenSpan<const int32_t> const col = ColumnOf<int32_t>(set, s, n);
            if (col.size() < n) continue;
            VtIntArray a(n);
            std::memcpy(a.data(), col.data(), n * sizeof(int32_t));
            ep.bytes = n * sizeof(int32_t);
            ep.values = VtValue::Take(a);
        } else {
            continue;
        }
        pub->extraPrimvars.push_back(std::move(ep));
    }

    if (!sRough.empty() || !sIrid.empty() || !sMetal.empty() || !sWear.empty()) {
        UsdGenInstancesPublication::ExtraPrimvar packed;
        packed.name = TfToken("scaleSurfaceParams");
        VtVec4fArray a(n);
        for (size_t i = 0; i < n; ++i) {
            float const r = i < sRough.size() ? sRough[i] : 0.28f;
            float const ir = i < sIrid.size() ? sIrid[i] : 0.25f;
            float const m = i < sMetal.size() ? sMetal[i] : 0.08f;
            float const w = i < sWear.size() ? sWear[i] : 0.0f;
            a[i] = GfVec4f(r, ir, m, w);
        }
        packed.bytes = n * sizeof(GfVec4f);
        packed.values = VtValue::Take(a);
        pub->extraPrimvars.push_back(std::move(packed));
    }

    if (ctx.spec) {
        pub->xformMatrix = usdGenUsd::ToHost(ctx.spec->xformMatrix);
        if (usdGenUsd::UsdGenPresentation const *p = usdGenUsd::Presentation(*ctx.spec)) {
            pub->purpose = p->purpose;
            pub->visibility = p->visibility;
        }
    }
    Fnv h;
    h.Arr(pub->translations);
    h.Arr(pub->rotations);
    h.Arr(pub->scales);
    h.Arr(pub->protoIndices);
    h.Arr(pub->ids);
    for (auto const &ep : pub->extraPrimvars) {
        h.Str(ep.name.GetString());
        h.Str(ep.role.GetString());
        if (ep.values.IsHolding<VtFloatArray>()) h.Arr(ep.values.UncheckedGet<VtFloatArray>());
        else if (ep.values.IsHolding<VtVec2fArray>()) h.Arr(ep.values.UncheckedGet<VtVec2fArray>());
        else if (ep.values.IsHolding<VtVec3fArray>()) h.Arr(ep.values.UncheckedGet<VtVec3fArray>());
        else if (ep.values.IsHolding<VtVec4fArray>()) h.Arr(ep.values.UncheckedGet<VtVec4fArray>());
        else if (ep.values.IsHolding<VtIntArray>()) h.Arr(ep.values.UncheckedGet<VtIntArray>());
    }
    h.Bytes(pub->xformMatrix.data(), 16 * sizeof(double));
    h.Str(pub->purpose.GetString());
    h.Str(pub->visibility.GetString());
    pub->digest = h.h;
    return UsdGenRef<const UsdGenPublication>(pub.Get());
}

size_t Bytes(UsdGenPublication const &p)
{
    UsdGenInstancesPublication const *pub = UsdGenInstancesPublicationOf(&p);
    if (!pub) return 0;
    size_t extraBytes = 0;
    for (auto const &ep : pub->extraPrimvars) extraBytes += ep.bytes;
    return sizeof(*pub) + pub->translations.size() * sizeof(GfVec3f) +
           pub->rotations.size() * sizeof(GfQuath) + pub->scales.size() * sizeof(GfVec3f) +
           pub->protoIndices.size() * sizeof(int) + pub->ids.size() * sizeof(uint64_t) +
           extraBytes;
}

void Register(UsdGenRegistrar &r)
{
    UsdGenTypeRegistry const &types = UsdGenTypeRegistry::Get();
    for (uint32_t i = 0; i < types.Count(); ++i) {
        UsdGenTypeId const type = UsdGenTypeId(i);
        UsdGenTypeDef const &def = types.Def(type);
        if (!def.layout || !def.publish || def.publish->kind != UsdGenPublishKind::Instances) continue;
        if (UsdGenFindPublisher(type)) continue;
        UsdGenPublisherDef p;
        p.primitive = type;
        p.build = &Build;
        p.bytes = &Bytes;
        r.RegisterPublisher(p);
    }
}

/// True when every Instances type has this publisher.
bool AllRegistered()
{
    UsdGenTypeRegistry const &types = UsdGenTypeRegistry::Get();
    for (uint32_t i = 0; i < types.Count(); ++i) {
        UsdGenTypeId const type = UsdGenTypeId(i);
        UsdGenTypeDef const &def = types.Def(type);
        if (!def.layout || !def.publish || def.publish->kind != UsdGenPublishKind::Instances) continue;
        UsdGenPublisherDef const *p = UsdGenFindPublisher(type);
        if (!p || p->build != &Build) return false;
    }
    return true;
}

HdSampledDataSourceHandle Sampled(SdfPath const &path)
{
    return HdRetainedTypedSampledDataSource<SdfPath>::New(path);
}

HdContainerDataSourceHandle InstancePrimvar(HdSampledDataSourceHandle const &values,
                                            TfToken const &role = TfToken())
{
    HdPrimvarSchema::Builder b;
    b.SetPrimvarValue(values)
     .SetInterpolation(HdPrimvarSchema::BuildInterpolationDataSource(HdPrimvarSchemaTokens->instance));
    if (!role.IsEmpty()) b.SetRole(HdPrimvarSchema::BuildRoleDataSource(role));
    return b.Build();
}

}  // namespace

UsdGenInstancesPublication::UsdGenInstancesPublication(UsdGenTypeId type) noexcept
    : UsdGenPublication(type)
{
}

bool UsdGenInstancesEnsureRegistered(std::string *error)
{
    for (;;) {
        int state = gState.load(std::memory_order_acquire);
        if (state == 2) return true;
        if (state == 0 && gState.compare_exchange_weak(state, 1, std::memory_order_acq_rel)) break;
        std::this_thread::yield();   // another thread registers (microseconds)
    }
    std::string reason;
    (void)UsdGenEngine::Get();   // the primitives register their types first
    if (!AllRegistered()) {
        if (UsdGenOpRegistry::Get().IsFrozen())
            reason = "the registries are frozen: register the Instances publisher before the first compile";
        else if (!UsdGenRegisterStatic(&Register))
            reason = "the Instances publisher could not register";
        else if (!AllRegistered())
            reason = "an Instances type already has another publisher";
    }
    bool const ok = reason.empty();
    if (!ok && error) *error = reason;
    gState.store(ok ? 2 : 0, std::memory_order_release);
    return ok;
}

UsdGenInstancesPublication const *UsdGenInstancesPublicationOf(UsdGenPublication const *p) noexcept
{
    if (!p) return nullptr;
    UsdGenPublisherDef const *const publisher = UsdGenFindPublisher(p->type);
    return publisher && publisher->build == &Build ? static_cast<UsdGenInstancesPublication const *>(p)
                                                   : nullptr;
}

SdfPath UsdGenInstancerPath(SdfPath const &description)
{
    return description.AppendChild(TfToken("__usdGenRender")).AppendChild(TfToken("instances"));
}

SdfPath UsdGenInstancePrototypePath(SdfPath const &instancer, size_t index)
{
    return instancer.AppendChild(TfToken("proto_" + std::to_string(index)));
}

HdContainerDataSourceHandle UsdGenBuildInstancerDataSource(UsdGenInstancesPublication const &pub,
                                                           SdfPathVector const &prototypes,
                                                           SdfPath const &origin)
{
    std::vector<VtIntArray> indices(prototypes.size());
    for (size_t i = 0; i < pub.protoIndices.size(); ++i) {
        int const proto = pub.protoIndices[i];
        if (proto >= 0 && size_t(proto) < indices.size()) indices[size_t(proto)].push_back(int(i));
    }
    std::vector<HdDataSourceBaseHandle> indexSources;
    for (VtIntArray const &a : indices)
        indexSources.push_back(HdRetainedTypedSampledDataSource<VtIntArray>::New(a));
    HdContainerDataSourceHandle const topology =
        HdInstancerTopologySchema::Builder()
            .SetPrototypes(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
                VtArray<SdfPath>(prototypes.begin(), prototypes.end())))
            .SetInstanceIndices(HdRetainedSmallVectorDataSource::New(indexSources.size(), indexSources.data()))
            .Build();

    std::vector<TfToken> primvarNames = {HdInstancerTokens->instanceTranslations,
                                         HdInstancerTokens->instanceRotations,
                                         HdInstancerTokens->instanceScales};
    std::vector<HdDataSourceBaseHandle> primvarValues = {
        InstancePrimvar(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(pub.translations)),
        InstancePrimvar(HdRetainedTypedSampledDataSource<VtQuathArray>::New(pub.rotations)),
        InstancePrimvar(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(pub.scales))};
    for (auto const &ep : pub.extraPrimvars) {
        if (ep.name.IsEmpty()) continue;
        HdSampledDataSourceHandle ds;
        if (ep.values.IsHolding<VtFloatArray>()) {
            ds = HdRetainedTypedSampledDataSource<VtFloatArray>::New(ep.values.UncheckedGet<VtFloatArray>());
        } else if (ep.values.IsHolding<VtVec2fArray>()) {
            ds = HdRetainedTypedSampledDataSource<VtVec2fArray>::New(ep.values.UncheckedGet<VtVec2fArray>());
        } else if (ep.values.IsHolding<VtVec3fArray>()) {
            ds = HdRetainedTypedSampledDataSource<VtVec3fArray>::New(ep.values.UncheckedGet<VtVec3fArray>());
        } else if (ep.values.IsHolding<VtVec4fArray>()) {
            ds = HdRetainedTypedSampledDataSource<VtVec4fArray>::New(ep.values.UncheckedGet<VtVec4fArray>());
        } else if (ep.values.IsHolding<VtIntArray>()) {
            ds = HdRetainedTypedSampledDataSource<VtIntArray>::New(ep.values.UncheckedGet<VtIntArray>());
        } else {
            continue;
        }
        primvarNames.push_back(ep.name);
        primvarValues.push_back(InstancePrimvar(ds, ep.role));
    }

    std::vector<TfToken> names = {HdInstancerTopologySchema::GetSchemaToken(), HdPrimvarsSchema::GetSchemaToken(),
                                  HdXformSchema::GetSchemaToken(), HdVisibilitySchema::GetSchemaToken()};
    std::vector<HdDataSourceBaseHandle> values = {
        topology,
        HdRetainedContainerDataSource::New(primvarNames.size(), primvarNames.data(), primvarValues.data()),
        // Translations are in description space: the description's world
        // matrix, replacing any inherited chain, as tiles carry it.
        HdXformSchema::Builder()
            .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(pub.xformMatrix))
            .SetResetXformStack(HdRetainedTypedSampledDataSource<bool>::New(true))
            .Build(),
        HdVisibilitySchema::Builder()
            .SetVisibility(HdRetainedTypedSampledDataSource<bool>::New(pub.visibility != TfToken("invisible")))
            .Build()};
    if (!pub.purpose.IsEmpty()) {
        names.push_back(HdPurposeSchema::GetSchemaToken());
        values.push_back(HdPurposeSchema::Builder()
                             .SetPurpose(HdRetainedTypedSampledDataSource<TfToken>::New(pub.purpose))
                             .Build());
    }
    if (!origin.IsEmpty()) {
        TfToken const scenePath = HdPrimOriginSchemaTokens->scenePath;
        HdDataSourceBaseHandle const path = Sampled(origin);
        names.push_back(HdPrimOriginSchema::GetSchemaToken());
        values.push_back(HdRetainedContainerDataSource::New(1, &scenePath, &path));
    }
    return HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
}

HdContainerDataSourceHandle UsdGenBuildPrototypeOverlay(SdfPath const &instancer, SdfPath const &prototype)
{
    TfToken const names[2] = {HdInstancedBySchema::GetSchemaToken(), HdVisibilitySchema::GetSchemaToken()};
    HdDataSourceBaseHandle const values[2] = {
        HdInstancedBySchema::Builder()
            .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(VtArray<SdfPath>(1, instancer)))
            .SetPrototypeRoots(
                HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(VtArray<SdfPath>(1, prototype)))
            .Build(),
        HdVisibilitySchema::Builder().SetVisibility(HdRetainedTypedSampledDataSource<bool>::New(true)).Build()};
    return HdRetainedContainerDataSource::New(2, names, values);
}

}  // namespace usdGenImaging
