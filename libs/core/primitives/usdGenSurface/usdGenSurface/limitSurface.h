#ifndef USDGEN_LIMIT_SURFACE_H
#define USDGEN_LIMIT_SURFACE_H
#include "usdGen/api/graphSpec.h"
#include "usdGen/api/token.h"
#include "usdGenSurface/surfaceInput.h"
#include "usdGenSurface/export.h"
#include "usdGenMath/math.h"
#include <array>
#include <memory>
#include <string>
#include <vector>
namespace usdGen {
// Subdivision vocabulary (Sdc scheme and tag values). usdGenSurface's
// usdGenRegister interns it; valid for the life of the process.
struct UsdGenSurfaceTokenTable {
    UsdGenToken catmullClark, loop, bilinear, none, edgeOnly, edgeAndCorner, all,
        cornersOnly, cornersPlus1, cornersPlus2, boundaries, uniform, chaikin, smooth;
};
USDGEN_SURFACE_API UsdGenSurfaceTokenTable const &UsdGenSurfaceTokens() noexcept;

// Patch evaluation, not interpolation of a finitely subdivided polygon cage.
// Build accepts any Catmull-Clark polygon topology. Evaluate addresses a quad
// face by its coarse (u,v), which the random per-face Scatter path keeps as
// rootPrim/rootUV; EvaluateCagePoint addresses a point of any face by the
// barycentrics of one of its cage triangles, for roots placed on the cage.
class USDGEN_SURFACE_API UsdGenLimitSurface {
public:
    UsdGenLimitSurface();
    ~UsdGenLimitSurface();
    bool Build(UsdGenSurfaceInputView const&, int isolationLevel, std::string* error);
    // Quad faces only: (u,v) in [0,1]^2 from corner 0, u toward corner 1.
    bool Evaluate(int face, float u, float v, UsdGenVec3f* p,
                  UsdGenVec3f* du, UsdGenVec3f* dv) const;
    // The limit point under a cage point: `corners` are the face-local corner
    // numbers (0..n-1) of a triangle inside face `face`, `bary` the point's
    // barycentrics on it. A quad maps affinely onto its patch; a triangle or
    // n-gon goes through its regular-polygon layout to the per-corner Ptex
    // sub-patch around the nearest corner, so shared edges and corners land
    // on the same limit point from every face. du/dv span that patch with the
    // face's own winding.
    bool EvaluateCagePoint(int face, int const corners[3], UsdGenVec3f const& bary,
                           UsdGenVec3f* p, UsdGenVec3f* du, UsdGenVec3f* dv) const;
    bool IsHole(int face) const;
private:
    struct State;
    std::unique_ptr<State> _state;
};

// Posed vertex-limit evaluator for collision. Unlike Scatter's rest-surface
// helper above, this accepts Catmull-Clark, Loop and bilinear base faces,
// including non-quad Catmull-Clark parameterizations. It owns its topology
// and prepared posed patch points; no Stage or Hydra objects enter the core.
class USDGEN_SURFACE_API UsdGenCollisionLimitSurface {
public:
    UsdGenCollisionLimitSurface();
    ~UsdGenCollisionLimitSurface();
    UsdGenCollisionLimitSurface(UsdGenCollisionLimitSurface&&) noexcept;
    UsdGenCollisionLimitSurface& operator=(UsdGenCollisionLimitSurface&&) noexcept;
    bool Build(UsdGenSurfaceInputView const&, std::string* error);
    bool HasFace(int face) const;
    bool Evaluate(int face, double u, double v, UsdGenVec3d* p,
                  UsdGenVec3d* du, UsdGenVec3d* dv) const;
    /// Cuts `face` into triangles, `rate` segments to a side. `edgeRates` (one
    /// per face edge, optional) cuts the boundary differently, so faces that
    /// agree on a shared edge meet vertex to vertex. A face with sub-faces is
    /// always a fan of `rate` by `rate` quads, 2 * `rate` segments to an edge.
    bool TessellateFace(int face, int rate,
        std::vector<UsdGenVec2d>* uv,
        std::vector<std::array<int, 3>>* facets,
        int const* edgeRates = nullptr) const;
    bool FaceControlBounds(int face, UsdGenVec3d* lo,
                           UsdGenVec3d* hi) const;
    bool FaceIsTriangle(int face) const;
    bool FaceHasSubFaces(int face) const;
private:
    struct State;
    std::unique_ptr<State> _state;
};
// Internal cache keys (usdGen/digest.h): determinism + input sensitivity,
// never golden values, never persisted.
// UsdGenSubdivisionDigest covers the whole subdivision topology:
// scheme/orientation/tags, holes, creases, corners AND faceVertexCounts /
// faceVertexIndices. UsdGenSubdivisionTagsDigest covers everything EXCEPT
// the two face arrays, for callers that already mix those arrays into the
// same key (it must never be the sole topology cover).
USDGEN_SURFACE_API uint64_t UsdGenSubdivisionDigest(UsdGenSurfaceInputView const&);
USDGEN_SURFACE_API uint64_t UsdGenSubdivisionTagsDigest(UsdGenSurfaceInputView const&);
}
#endif
