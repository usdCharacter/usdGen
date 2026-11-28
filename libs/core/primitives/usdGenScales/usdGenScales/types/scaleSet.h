// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// The ScaleSet primitive: one element per scale (position, orientation,
// size, prototype, id), one level. Roots come from usdGenSurface's RootSet
// (ScaleGrow); hosts publish it as instances (PublishKind::Instances).
#pragma once
#include "usdGen/api/elementSet.h"
#include "usdGen/api/ids.h"
#include "usdGen/api/span.h"
#include "usdGenScales/export.h"
#include <cstdint>

namespace usdGen {

class UsdGenRegistrar;

/// Static channels; slot == index, all level 1. Names in parentheses.
enum UsdGenScaleSlot : UsdGenSlot {
    kScalePx, kScalePy, kScalePz,      // F32 Position, components 0..2, planar (__px, __py, __pz)
    kScaleId,                          // U64 Id: the root's id (__scaleId)
    kScaleOrient,                      // F32x4 packed Frame: quaternion i, j, k, real (__orientation)
    kScaleSize,                        // F32x3 packed Width: per-axis scale (__scale)
    kScaleProto,                       // I32 Other: prototype index (__protoIndex)
    kScaleUv,                          // F32x2 packed Uv: root uv passthrough (__rootUV)
    kScaleFace,                        // I32 Other: root face passthrough (__rootPrim)
    kScaleSlotCount
};

/// "UsdGenScaleSet": op ports name the type through this.
USDGEN_SCALES_API char const *UsdGenScaleSetTypeName() noexcept;
/// Registers the layout, partition, groups and publish desc. Idempotent.
USDGEN_SCALES_API UsdGenTypeId UsdGenRegisterScaleSet(UsdGenRegistrar &r);
/// Invalid until UsdGenRegisterScaleSet ran.
USDGEN_SCALES_API UsdGenTypeId UsdGenScaleSetType() noexcept;
/// An empty layout (no channels) until registration.
USDGEN_SCALES_API UsdGenElementLayout const &UsdGenScaleSetLayout() noexcept;

/// Partition hook: ComputeNumChunks over the scales; no sub-items.
USDGEN_SCALES_API uint32_t UsdGenScaleSetPartition(uint32_t elements, UsdGenElementSetView const &set,
                                                   UsdGenPartitionParams const &,
                                                   UsdGenSpan<UsdGenChunkRange> out);
/// Group hook: ComputeNumTiles groups of ComputeChunksPerTile chunks.
USDGEN_SCALES_API uint32_t UsdGenScaleSetGroups(uint32_t chunks, UsdGenPartitionParams const &,
                                                UsdGenSpan<UsdGenChunkGroup> out);

/// True when 'set' has the ScaleSet's static channels (its layout).
USDGEN_SCALES_API bool UsdGenIsScaleSet(UsdGenElementSetView const &set) noexcept;

}  // namespace usdGen
