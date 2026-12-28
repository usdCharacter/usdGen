// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// The generic Instances publisher (step 14): what a primitive whose
// PublishDesc kind is Instances publishes, and the Hydra instancer prim the
// groom scene index builds from it. Channels bind by role, not by type:
//   translate   Position, level 1 (planar components 0..2, or packed x3)
//   orientation Frame x4 packed (quaternion i, j, k, real)
//   scale       Width x3 packed (x1: uniform)
//   protoIndex  the I32 channel named "protoIndex" or "__protoIndex"
//   ids         Id (U64)
// A missing binding publishes its identity (no rotation, scale 1, index 0).
// Prototypes are the targets of the chain's usdGen:prototypes relationship,
// mirrored under the instancer as proto_<index>. A mirror is the target
// prim alone (a gprim such as a Mesh), not its descendants.
#pragma once
#include "usdGenImaging/export.h"
#include "usdGen/api/ext/publisher.h"

#include "pxr/pxr.h"
#include "pxr/base/gf/matrix4d.h"
#include "pxr/base/tf/token.h"
#include "pxr/base/vt/array.h"
#include "pxr/base/vt/types.h"
#include "pxr/imaging/hd/dataSource.h"
#include "pxr/usd/sdf/path.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include "pxr/base/vt/value.h"
#include <vector>

namespace usdGenImaging {

/// One cook's instances. Immutable once built.
class UsdGenInstancesPublication final : public usdGen::UsdGenPublication
{
public:
    struct ExtraPrimvar {
        PXR_NS::TfToken name;
        PXR_NS::TfToken role;
        PXR_NS::VtValue values;
        size_t bytes = 0;
    };

    explicit UsdGenInstancesPublication(usdGen::UsdGenTypeId type) noexcept;
    PXR_NS::VtVec3fArray translations;   // description space
    PXR_NS::VtQuathArray rotations;      // USD's PointInstancer encoding
    PXR_NS::VtVec3fArray scales;
    PXR_NS::VtIntArray protoIndices;
    PXR_NS::VtUInt64Array ids;           // empty without an Id channel
    std::vector<ExtraPrimvar> extraPrimvars;  // dynamic level-1 channels (interpolation=instance)
    PXR_NS::GfMatrix4d xformMatrix{1.0}; // description world matrix
    PXR_NS::TfToken purpose, visibility; // inherited by hand, as tiles do
    uint64_t digest = 0;                 // FNV-1a over everything above
};

/// Registers the publisher for every registered type whose PublishDesc kind
/// is Instances and that has none yet. Before the first compile; false with
/// the reason when the registries are frozen.
USDGEN_HYDRA_API bool UsdGenInstancesEnsureRegistered(std::string *error = nullptr);

/// The instances publication of `p`; null when `p` is null or not one.
USDGEN_HYDRA_API UsdGenInstancesPublication const *
UsdGenInstancesPublicationOf(usdGen::UsdGenPublication const *p) noexcept;

/// <description>/__usdGenRender/instances.
USDGEN_HYDRA_API PXR_NS::SdfPath UsdGenInstancerPath(PXR_NS::SdfPath const &description);
/// <instancer>/proto_<index>: the mirror of the index-th prototype.
USDGEN_HYDRA_API PXR_NS::SdfPath UsdGenInstancePrototypePath(PXR_NS::SdfPath const &instancer,
                                                             size_t index);

/// The instancer prim: instancerTopology (one instanceIndices array per
/// prototype; an index without a prototype draws nothing), the
/// hydra:instance* primvars, the description's world xform with
/// resetXformStack, purpose, visibility and primOrigin.
USDGEN_HYDRA_API PXR_NS::HdContainerDataSourceHandle
UsdGenBuildInstancerDataSource(UsdGenInstancesPublication const &pub,
                               PXR_NS::SdfPathVector const &prototypes,
                               PXR_NS::SdfPath const &origin);

/// Overlay for a prototype mirror: instancedBy the instancer (rooted at the
/// mirror) and visible (the original may sit under an invisible parent).
USDGEN_HYDRA_API PXR_NS::HdContainerDataSourceHandle
UsdGenBuildPrototypeOverlay(PXR_NS::SdfPath const &instancer, PXR_NS::SdfPath const &prototype);

}  // namespace usdGenImaging
