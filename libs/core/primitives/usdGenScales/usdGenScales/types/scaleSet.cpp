// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenScales/types/scaleSet.h"

#include "usdGen/api/channel.h"
#include "usdGen/api/publishDesc.h"
#include "usdGen/api/token.h"
#include "usdGen/api/types.h"
#include "usdGen/api/ext/registrar.h"
#include "usdGen/api/ext/tokenScope.h"
#include "usdGen/api/ext/typeRegistry.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace usdGen {

namespace {

/// One per process, published by the registration that registered the type.
struct ScaleSetState {
    UsdGenChannelDesc statics[kScaleSlotCount];
    UsdGenElementLayout layout;
    UsdGenPublishDesc publish;
    UsdGenTypeId type = UsdGenTypeId::Invalid;
};

std::atomic<ScaleSetState *> gScaleSet{nullptr};
UsdGenElementLayout const kNoLayout{};
UsdGenTypeDef ScaleSetDef() noexcept
{
    UsdGenTypeDef def;
    def.name = "UsdGenScaleSet";
    return def;
}

UsdGenChannelDesc Static(char const *name, UsdGenScalar scalar, uint8_t arity, UsdGenChannelRole role,
                         uint8_t component = 0)
{
    UsdGenChannelDesc d;
    d.name = UsdGenInternToken(name);
    d.scalar = scalar;
    d.arity = arity;
    d.level = 1;
    d.role = role;
    d.component = component;
    d.flags = arity > 1 ? uint8_t(kUsdGenChannelPacked) : uint8_t(0);
    return d;
}

/// Groups of ComputeChunksPerTile chunks, ComputeNumTiles of them; when the
/// tile minimum adds groups, the trailing ones take one chunk each.
struct GroupLayout {
    uint32_t chunks = 0, perGroup = 0, groups = 0;
    uint32_t Boundary(uint32_t g) const noexcept
    {
        int64_t const packed = int64_t(g) * int64_t(perGroup);
        int64_t const tail = int64_t(chunks) - int64_t(groups - g);
        return uint32_t(std::min(packed, tail));
    }
    uint16_t GroupOf(uint32_t chunk) const noexcept
    {
        uint32_t lo = 0, hi = groups;
        while (hi - lo > 1) {
            uint32_t const mid = lo + (hi - lo) / 2;
            if (Boundary(mid) <= chunk) lo = mid;
            else hi = mid;
        }
        return uint16_t(lo);
    }
};

GroupLayout Groups(uint32_t chunks, uint32_t groupTarget) noexcept
{
    GroupLayout l;
    l.chunks = chunks;
    if (!chunks) return l;
    int const target = int(std::min<uint32_t>(groupTarget, uint32_t(kUsdGenTileMax)));
    l.perGroup = uint32_t(ComputeChunksPerTile(int(chunks), target));
    l.groups = uint32_t(ComputeNumTiles(int(chunks), target));
    return l;
}

}  // namespace

char const *UsdGenScaleSetTypeName() noexcept
{
    return ScaleSetDef().name;
}

UsdGenTypeId UsdGenRegisterScaleSet(UsdGenRegistrar &r)
{
    if (ScaleSetState const *s = gScaleSet.load(std::memory_order_acquire)) return s->type;
    ScaleSetState *fresh = new ScaleSetState;   // registration; never freed (the registry points at it)
    {
        UsdGenCompileTokenScope scope;
        using S = UsdGenScalar;
        using R = UsdGenChannelRole;
        UsdGenChannelDesc *d = fresh->statics;
        // Position names match the curve and root layouts.
        d[kScalePx] = Static("__px", S::F32, 1, R::Position, 0);
        d[kScalePy] = Static("__py", S::F32, 1, R::Position, 1);
        d[kScalePz] = Static("__pz", S::F32, 1, R::Position, 2);
        d[kScaleId] = Static("__scaleId", S::U64, 1, R::Id);
        d[kScaleOrient] = Static("__orientation", S::F32, 4, R::Frame);
        d[kScaleSize] = Static("__scale", S::F32, 3, R::Width);
        d[kScaleProto] = Static("__protoIndex", S::I32, 1, R::Other);
        d[kScaleUv] = Static("__rootUV", S::F32, 2, R::Uv);
        d[kScaleFace] = Static("__rootPrim", S::I32, 1, R::Other);
        fresh->publish.kind = UsdGenPublishKind::Instances;
        fresh->publish.materialClass = UsdGenInternToken("scales");
    }
    fresh->layout.levels = 1;
    fresh->layout.channels = UsdGenSpan<const UsdGenChannelDesc>(fresh->statics, kScaleSlotCount);
    fresh->layout.partition = &UsdGenScaleSetPartition;
    fresh->layout.groups = &UsdGenScaleSetGroups;
    UsdGenTypeDef def = ScaleSetDef();
    def.layout = &fresh->layout;
    def.publish = &fresh->publish;
    UsdGenTypeId const id = r.RegisterType(def);
    if (id == UsdGenTypeId::Invalid) {
        delete fresh;
        ScaleSetState const *s = gScaleSet.load(std::memory_order_acquire);
        return s ? s->type : UsdGenTypeId::Invalid;
    }
    fresh->type = id;
    fresh->layout.primitive = id;
    ScaleSetState *expected = nullptr;
    gScaleSet.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel, std::memory_order_acquire);
    return id;
}

UsdGenTypeId UsdGenScaleSetType() noexcept
{
    ScaleSetState const *s = gScaleSet.load(std::memory_order_acquire);
    return s ? s->type : UsdGenTypeId::Invalid;
}

UsdGenElementLayout const &UsdGenScaleSetLayout() noexcept
{
    ScaleSetState const *s = gScaleSet.load(std::memory_order_acquire);
    return s ? s->layout : kNoLayout;
}

uint32_t UsdGenScaleSetPartition(uint32_t elements, UsdGenElementSetView const &,
                                 UsdGenPartitionParams const &params, UsdGenSpan<UsdGenChunkRange> out)
{
    uint32_t const size = uint32_t(ClampChunkSize(int(std::min<uint32_t>(params.chunkSize, 1u << 30))));
    uint32_t const chunks = uint32_t(ComputeNumChunks(int(std::min<uint32_t>(elements, 1u << 30)), int(size)));
    GroupLayout const groups = Groups(chunks, params.groupTarget);
    size_t const n = std::min<size_t>(chunks, out.size());
    for (size_t c = 0; c < n; ++c) {
        UsdGenChunkRange r;
        r.first[0] = uint32_t(c) * size;
        r.count[0] = std::min(size, elements - r.first[0]);
        r.live = r.count[0];
        r.group = groups.GroupOf(uint32_t(c));
        out[c] = r;
    }
    return chunks;
}

uint32_t UsdGenScaleSetGroups(uint32_t chunks, UsdGenPartitionParams const &params,
                              UsdGenSpan<UsdGenChunkGroup> out)
{
    GroupLayout const groups = Groups(chunks, params.groupTarget);
    size_t const n = std::min<size_t>(groups.groups, out.size());
    for (size_t g = 0; g < n; ++g) {
        UsdGenChunkGroup group;
        group.id = uint16_t(g);
        group.firstChunk = groups.Boundary(uint32_t(g));
        group.chunkCount = groups.Boundary(uint32_t(g) + 1) - group.firstChunk;
        out[g] = group;
    }
    return groups.groups;
}

bool UsdGenIsScaleSet(UsdGenElementSetView const &set) noexcept
{
    ScaleSetState const *s = gScaleSet.load(std::memory_order_acquire);
    return s && set.channels && &set.channels->Layout() == &s->layout;
}

}  // namespace usdGen
