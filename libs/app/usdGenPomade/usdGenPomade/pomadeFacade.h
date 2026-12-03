// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenPomade/pomadeFacade.h — the Pomade model, committer and bake
// facades the usdGenApp bindings (usdGenApp._usdGenApp) and the C++ tests
// drive. Fallible calls return a UsdGenStatus carrying the reason; the few
// int-returning calls that fail with a negative value (or
// PomadeCommitter_Error) leave the reason in LastError() (StageLastError()
// for the stage half). Control and scalars only: no array crosses per
// element, and no method throws.
#ifndef USDGEN_POMADE_FACADE_H
#define USDGEN_POMADE_FACADE_H

#include "usdGenPomade/api.h"

#include "usdGen/api/status.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

// Status codes some C++ callers still compare against (0 = success).
#define POMADE_OK               0
#define POMADE_ERROR            1  /* bad args / engine error */
#define POMADE_NOT_IMPLEMENTED  2  /* no C++ target on this build */

// CommitterSwap results. PomadeCommitter_Error (reason in LastError()) is
// negative so it never reads as PartialProgress.
#define PomadeCommitter_Swapped 0
#define PomadeCommitter_PartialProgress 1
#define PomadeCommitter_NothingPending 2
#define PomadeCommitter_SkippedGesture 3
#define PomadeCommitter_SkippedStale 4
#define PomadeCommitter_Detached 5
#define PomadeCommitter_Error (-1)

// How a select call combines with what is already selected.
#define POMADE_SELECT_SET     0  /* replace the kinds being set */
#define POMADE_SELECT_ADD     1  /* union */
#define POMADE_SELECT_TOGGLE  2  /* symmetric difference */

namespace usdGenPomade {

class PomadeModel;
class PomadeCommitter;
struct PomadeModelContextImpl;
struct PomadeCommitterContextImpl;
struct PomadeBakeContextImpl;

// Allocation stays in usdGenPomade: a facade made here may be deleted by
// a caller in another module.
#define USDGEN_POMADE_FACADE_ALLOC                                          \
    static void *operator new(std::size_t size);                          \
    static void *operator new(std::size_t size,                           \
                              std::nothrow_t const &tag) noexcept;        \
    static void operator delete(void *p) noexcept;                        \
    static void operator delete(void *p, std::nothrow_t const &tag) noexcept

/// A Pomade model (was PomadeModelContext).
class USDGENPOMADE_API PomadeApi {
public:
    /// Pomade_Create; null when allocation fails. Destroy = destructor.
    static std::unique_ptr<PomadeApi> Create();
    ~PomadeApi();
    PomadeApi(PomadeApi const &) = delete;
    PomadeApi &operator=(PomadeApi const &) = delete;
    USDGEN_POMADE_FACADE_ALLOC;

    PomadeModel &Model() noexcept;
    PomadeModel const &Model() const noexcept;
    /// The calling thread's reason for the last int-returning call that
    /// failed (Publish, the committer's Swap, TakeDiagnostic, CancelCooks).
    static char const *LastError() noexcept;
    /// Same, for the stage half (IsTubeFillSuspended, IsTubePersistent).
    static char const *StageLastError() noexcept;

    // model
    usdGen::UsdGenStatus BuildTestTube(int rings, int ringVerts, float radius,
        float length);
    usdGen::UsdGenStatus MoveCenterRing(int ring, float dx, float dz);
    unsigned long long GetVersion() const;
    int TakeDirty();
    int GetVertexCount() const;
    int GetQuadCount() const;
    usdGen::UsdGenStatus ReadTubePoints(float *outXYZ, int xyzLen);
    int HasCudaMirror() const;
    char const * GetDeviceFallbackReason() const;
    usdGen::UsdGenStatus Undo(unsigned int *outDirty);
    int GetUndoDepth() const;
    unsigned long long GetUndoBytes() const;
    usdGen::UsdGenStatus SetUndoBudget(int maxDepth,
        unsigned long long maxBytes);
    usdGen::UsdGenStatus ClearUndo();
    usdGen::UsdGenStatus BindScalp(float const *points, int pointFloats,
        int const *faceVertexCounts, int faceCount,
        int const *faceVertexIndices, int indexCount);
    usdGen::UsdGenStatus BindScalpSubset(float const *points, int pointFloats,
        int const *faceVertexCounts, int faceCount,
        int const *faceVertexIndices, int indexCount, int const *activeFaces,
        int activeCount);
    usdGen::UsdGenStatus ReadScalpFaceActive(int *out, int maxOut,
        int *outCount);
    int HasScalp() const;
    usdGen::UsdGenStatus Raycast(float const origin[3], float const dir[3],
        int *outHit, int *outFace, float outUV[2], float outP[3],
        float outN[3]);
    usdGen::UsdGenStatus ClosestPoint(float const p[3], int *outHit,
        int *outFace, float outUV[2], float outP[3], float outN[3]);
    usdGen::UsdGenStatus GraphAddNode(int faceId, float u, float v, int *outId);
    usdGen::UsdGenStatus GraphCreateRegion(int const *nodeIds,
        int const *faceIds, float const *uvs, int count, int *outRegionId);
    usdGen::UsdGenStatus GraphMoveNode(int nodeId, int faceId, float u,
        float v);
    usdGen::UsdGenStatus GraphMoveNodes(int const *nodeIds, int const *faceIds,
        float const *uvs, int count);
    usdGen::UsdGenStatus GraphConnect(int a, int b, int *outEdge);
    usdGen::UsdGenStatus GraphSplitEdge(int edgeId, int faceId, float u,
        float v, int *outNode);
    usdGen::UsdGenStatus GraphWeld(int keep, int drop);
    usdGen::UsdGenStatus GraphWeldAll(float radius, int *outWelds);
    usdGen::UsdGenStatus GraphUnweld(int nodeId, int *outIds, int maxOut,
        int *outCount);
    usdGen::UsdGenStatus GraphDeleteEdge(int edgeId);
    usdGen::UsdGenStatus GraphDeleteNode(int nodeId);
    int GraphSnapNode(float const p[3], float radius) const;
    int GraphSnapEdge(float const p[3], float radius) const;
    usdGen::UsdGenStatus GraphGetNode(int nodeId, int *outFaceId,
        float outUV[2], float outP[3]) const;
    usdGen::UsdGenStatus GraphGetEdge(int edgeId, int outNodeIds[2]) const;
    usdGen::UsdGenStatus GraphGetNodeDisplayPosition(int nodeId,
        float outP[3]) const;
    usdGen::UsdGenStatus GraphLinkRegions(int r0, int r1);
    usdGen::UsdGenStatus GraphUnlinkRegions(int r0, int r1);
    usdGen::UsdGenStatus GraphStroke(int const *faceIds, float const *uvs,
        int samples, float snapRadius, float simplifyEps, int *outNodes,
        int maxOut, int *outCount, int *outClosed, int *outWeldedStart,
        int *outWeldedEnd);
    usdGen::UsdGenStatus GraphMirrorX(int *outPairs, int maxPairs,
        int *outCount);
    usdGen::UsdGenStatus SetSnapRadius(float radius);
    float GetSnapRadius() const;
    usdGen::UsdGenStatus SetMirrorX(int on);
    int GetMirrorX() const;
    usdGen::UsdGenStatus Rasterise();
    int RegionAtSurface(int faceId, float u, float v) const;
    unsigned long long GetMapVersion() const;
    usdGen::UsdGenStatus GetGraphCounts(int *outNodes, int *outEdges,
        int *outRegions) const;
    usdGen::UsdGenStatus GetRegionStats(int *outRegions, int *outUncovered,
        int *outIntersected) const;
    usdGen::UsdGenStatus ReadFaceRegions(int *out, int maxOut, int *outCount);
    usdGen::UsdGenStatus ReadFaceRegionIds(int *out, int maxOut, int *outCount);
    usdGen::UsdGenStatus ReadGraphNodes(int *outFaceIds, float *outUV,
        float *outP, int maxNodes, int *outCount);
    usdGen::UsdGenStatus ReadGraphEdges(int *outPairs, int maxEdges,
        int *outCount);
    usdGen::UsdGenStatus ReadRegionColors(float *outRGB, int maxRegions,
        int *outCount);
    usdGen::UsdGenStatus ReadRegionLoops(int *outCounts, int maxRegions,
        int *outIndices, int maxIndices, int *outRegionCount,
        int *outIndexCount);
    usdGen::UsdGenStatus BuildTubeFromRegion(int regionId, int centerCount,
        int ringVerts, float length);
    usdGen::UsdGenStatus MoveCenterCV(int cv, float dx, float dy, float dz);
    usdGen::UsdGenStatus InsertCenterCV(int atIndex);
    usdGen::UsdGenStatus DeleteCenterCV(int index);
    usdGen::UsdGenStatus SetTubeLength(float length);
    usdGen::UsdGenStatus MatchSurface();
    int GetCenterCVCount() const;
    usdGen::UsdGenStatus GetCenterCV(int cv, float outXYZ[3]);
    int GetSectionCount() const;
    usdGen::UsdGenStatus GetSection(int ring, float *outT, float *outUV,
        int uvLen, int *outCount, float *outScale, float *outTwist);
    usdGen::UsdGenStatus MoveSectionRing(int ring, float du, float dv);
    usdGen::UsdGenStatus ScaleSectionRing(int ring, float scale);
    usdGen::UsdGenStatus TwistSectionRing(int ring, float radians);
    usdGen::UsdGenStatus MoveSectionCV(int ring, int slot, float du, float dv);
    usdGen::UsdGenStatus AddSectionRing(float t, int *outRing);
    usdGen::UsdGenStatus RemoveSectionRing(int ring);
    usdGen::UsdGenStatus CopySectionRing(int src, int dst);
    usdGen::UsdGenStatus SetSoftSelection(float center, float radius);
    usdGen::UsdGenStatus GetSoftSelection(float *outCenter, float *outRadius);
    usdGen::UsdGenStatus RelaxCenter(float strength, int iterations);
    usdGen::UsdGenStatus SnapRootToScalp();
    usdGen::UsdGenStatus SetDisplaySegments(int segments);
    int GetDisplaySegments() const;
    usdGen::UsdGenStatus SetTubeRegionId(int regionId);
    int GetTubeRegionId() const;
    usdGen::UsdGenStatus ReadTubeRegionFaces(int *out, int maxOut,
        int *outCount);
    usdGen::UsdGenStatus SetFillParams(float density, int cvCount, int seed,
        float edgeBias, float const *profilePairs, int pairFloats);
    usdGen::UsdGenStatus GetFillParams(float *outDensity, int *outCvCount,
        int *outSeed, float *outEdgeBias, float *outProfile, int maxFloats,
        int *outFloats);
    usdGen::UsdGenStatus SetOutputSettings(int enabled, float densityMultiplier,
        float width);
    usdGen::UsdGenStatus GetOutputSettings(int *outEnabled,
        float *outDensityMultiplier, float *outWidth) const;
    usdGen::UsdGenStatus SetPreviewFraction(float fraction);
    float GetPreviewFraction() const;
    usdGen::UsdGenStatus SetFreezeRoots(int on);
    int GetFreezeRoots() const;
    usdGen::UsdGenStatus RefillGuides(float fraction);
    usdGen::UsdGenStatus GenerateGuides(float fraction);
    usdGen::UsdGenStatus ClearGeneratedCurves();
    usdGen::UsdGenStatus SetGeneratedCurvesVisible(int visible);
    usdGen::UsdGenStatus GetGeneratedCurvesVisible(int *outVisible) const;
    usdGen::UsdGenStatus GetGuideCounts(int *outGuides, int *outCv) const;
    usdGen::UsdGenStatus ReadRefillDrops(int *out, int outCap,
        int *outCount) const;
    const char * GetRefillDropReason(int index) const;
    usdGen::UsdGenStatus ReadGuidePreview(float *outXYZ, int xyzLen,
        int *outCounts, int countsLen, int *outGuideCount);
    usdGen::UsdGenStatus ReadGuideRoots(int *outFaceIds, float *outXYZ,
        float *outRU, int maxRoots, int *outCount);
    usdGen::UsdGenStatus Pick(float const viewProj[16], int w, int h, float x,
        float y, float radiusPx, unsigned int kindMask, int *outHit,
        unsigned int *outKind, int *outIndex, int *outSubIndex,
        float *outDistPx, float *outDepth);
    usdGen::UsdGenStatus SubdivideTube(int tubeId, int count,
        const char *splitMode, int seed, int *outIds, int outCap,
        int *outCount);
    usdGen::UsdGenStatus MergeChildren(int tubeId);
    usdGen::UsdGenStatus MergeSelected(int const *tubeIds, int idCount,
        int *outKept);
    int GetTubeCount() const;
    int GetTubeLevel(int tubeId) const;
    usdGen::UsdGenStatus GetTubeChildren(int tubeId, int *outIds, int outCap,
        int *outCount) const;
    int GetTubeCenterCount(int tubeId) const;
    usdGen::UsdGenStatus GetTubeCenterCV(int tubeId, int cv,
        float *outXYZ) const;
    usdGen::UsdGenStatus GetTubeCenterHandle(int tubeId, int cv,
        float *outXYZ) const;
    usdGen::UsdGenStatus MoveTubeCenterCV(int tubeId, int cv, float dx,
        float dy, float dz);
    usdGen::UsdGenStatus TranslateTube(int tubeId, float dx, float dy,
        float dz);
    usdGen::UsdGenStatus ReadTubeDeltas(int tubeId, float *out, int outCap,
        int *outCount) const;
    usdGen::UsdGenStatus SetLockParents(int tubeId, int on);
    usdGen::UsdGenStatus SetLockChildren(int tubeId, int on);
    usdGen::UsdGenStatus GroupTubes(int const *tubeIds, int idCount,
        int makeTransient, int *outParent);
    usdGen::UsdGenStatus MakePersistent(int tubeId);
    usdGen::UsdGenStatus SculptStroke(int tubeId, const char *brush,
        int const *cvIds, float const *deltas, int cvCount, int preserveLength,
        int mirrorX);
    usdGen::UsdGenStatus ReadSmoothnessScores(float *out, int outCap,
        int *outCount) const;
    usdGen::UsdGenStatus CheckRootIntersections();
    usdGen::UsdGenStatus ReadIntersectedTubes(int *out, int outCap,
        int *outCount) const;
    usdGen::UsdGenStatus ReadTubeIds(int *out, int outCap, int *outCount) const;
    usdGen::UsdGenStatus ReadL1TubeIds(int *out, int outCap,
        int *outCount) const;
    int TubeForRegion(int regionId) const;
    int RegionForTube(int tubeId) const;
    usdGen::UsdGenStatus SyncRegionTubes(int *outRebuilt, int *outRemoved);
    usdGen::UsdGenStatus ImportLockedTube(int parentId, float const *cx,
        float const *cy, float const *cz, int nCv, float const *secT,
        float const *secU, float const *secV, int nSec, int ringVerts,
        int *outTubeId);
    usdGen::UsdGenStatus ImportSweptMesh(int parentId, float const *points,
        int ringCount, int ringVerts, int *outTubeId);
    int GetTubeSectionCount(int tubeId) const;
    usdGen::UsdGenStatus GetTubeSection(int tubeId, int ring, float *outT,
        float *outUV, int uvLen, int *outCount, float *outScale,
        float *outTwist);
    int IsTubeImported(int tubeId) const;
    int GetModelId() const;
    usdGen::UsdGenStatus Activate();
    static usdGen::UsdGenStatus Deactivate();
    int Publish(unsigned int dirtyMask);
    usdGen::UsdGenStatus SetRingDisplay(int mode);
    int GetRingDisplay() const;
    usdGen::UsdGenStatus SetAmplifiedHair(int show);
    int GetAmplifiedHair() const;
    usdGen::UsdGenStatus SetLevelDisplay(int level, int visible, int xray);
    usdGen::UsdGenStatus GetLevelDisplay(int level, int *outVisible,
        int *outXray) const;
    usdGen::UsdGenStatus SetFocusLevel(int level);
    int GetFocusLevel() const;
    usdGen::UsdGenStatus SetActiveCutEnabled(int enabled);
    int GetActiveCutEnabled() const;
    usdGen::UsdGenStatus SetTubeExpanded(int tubeId, int expanded);
    int GetTubeExpanded(int tubeId) const;
    int IsTubeVisible(int tubeId) const;
    usdGen::UsdGenStatus SetDisplayScale(float worldPerPixel);
    usdGen::UsdGenStatus GetDisplayScale(float *outWorldPerPixel) const;
    usdGen::UsdGenStatus SetDisplayPolicy(char const *mode, char const *subMode,
        int focusLevel);
    usdGen::UsdGenStatus GetLevelDraw(int level, float *outXrayOpacity,
        int *outCenters) const;
    usdGen::UsdGenStatus SetGroomPath(char const *path);
    usdGen::UsdGenStatus GetGroomPath(char *out, int cap) const;
    usdGen::UsdGenStatus GetPublishedLevelInfo(int level, int *outFaceCount,
        int *outPointCount, int *outTubeCount) const;
    usdGen::UsdGenStatus SelectClear(unsigned int kindMask);
    usdGen::UsdGenStatus SelectSet(unsigned int kind, const int *ids,
        const int *subIds, const int *subSubIds, int n);
    usdGen::UsdGenStatus SelectAdd(unsigned int kind, const int *ids,
        const int *subIds, const int *subSubIds, int n);
    usdGen::UsdGenStatus SelectToggle(unsigned int kind, const int *ids,
        const int *subIds, const int *subSubIds, int n);
    usdGen::UsdGenStatus SelectRect(const float *viewProj, int w, int h,
        float x0, float y0, float x1, float y1, unsigned int kindMask,
        int mode);
    usdGen::UsdGenStatus SelectPolygon(const float *viewProj, int w, int h,
        const float *xy, int n, unsigned int kindMask, int mode);
    usdGen::UsdGenStatus SetHover(unsigned int kind, int id, int subId,
        int subSubId);
    usdGen::UsdGenStatus GetHover(unsigned int *outKind, int *outId,
        int *outSubId, int *outSubSubId) const;
    usdGen::UsdGenStatus ReadSelection(unsigned int kind, int *outIds,
        int *outSubIds, int *outSubSubIds, int cap, int *outCount) const;
    int GetSelectionCount(unsigned int kindMask) const;
    usdGen::UsdGenStatus GetSelectionBounds(float *outMin, float *outMax) const;
    usdGen::UsdGenStatus PickItem(const float *viewProj, int w, int h, float x,
        float y, float radiusPx, unsigned int kindMask, int *outHit,
        unsigned int *outKind, int *outId, int *outSubId, int *outSubSubId);
    usdGen::UsdGenStatus SetGizmo(int kind, const float *origin,
        const float *frame, float sizeWorld, int activeHandle);
    usdGen::UsdGenStatus SetGizmoEx(int kind, const float *origin,
        const float *frame, float sizeWorld, int activeHandle,
        unsigned int allowedMask);
    usdGen::UsdGenStatus GetGizmo(int *outKind, float *outOrigin,
        float *outFrame, float *outSizeWorld, int *outActiveHandle) const;
    usdGen::UsdGenStatus GetGizmoAllowedMask(unsigned int *outMask) const;
    usdGen::UsdGenStatus SetBrushRing(const float *center, const float *normal,
        float radiusWorld);
    usdGen::UsdGenStatus GetBrushRing(int *outActive, float *outCenter,
        float *outNormal, float *outRadius) const;
    usdGen::UsdGenStatus BeginGesture(const char *label);
    usdGen::UsdGenStatus EndGesture();
    usdGen::UsdGenStatus CancelGesture(unsigned int *outDirty);
    int GetGestureDepth() const;
    usdGen::UsdGenStatus Redo(unsigned int *outDirty);
    int GetRedoDepth() const;
    usdGen::UsdGenStatus GetUndoLabel(int depth, char *out, int cap) const;

    // stage half
    usdGen::UsdGenStatus Hydrate(const char *layerOrStage,
        const char *groomPath, int *outTubeCount, int *outGuideCount,
        int *outImportedCount);
    usdGen::UsdGenStatus HydrateFromLayers(const char *const *layerIdentifiers,
        int layerCount, const char *groomPath, int *outTubeCount,
        int *outGuideCount, int *outImportedCount);
    usdGen::UsdGenStatus InsertTubeCenterCV(int tubeId, int atIndex);
    usdGen::UsdGenStatus DeleteTubeCenterCV(int tubeId, int index);
    usdGen::UsdGenStatus SetTubeLengthFor(int tubeId, float length);
    usdGen::UsdGenStatus MatchTubeSurface(int tubeId);
    usdGen::UsdGenStatus SnapTubeRootToScalp(int tubeId);
    usdGen::UsdGenStatus RelaxTubeCenter(int tubeId, float strength,
        int iterations);
    usdGen::UsdGenStatus MoveTubeSectionRing(int tubeId, int ring, float du,
        float dv);
    usdGen::UsdGenStatus ScaleTubeSectionRing(int tubeId, int ring,
        float scale);
    usdGen::UsdGenStatus TwistTubeSectionRing(int tubeId, int ring,
        float radians);
    usdGen::UsdGenStatus MoveTubeSectionCV(int tubeId, int ring, int slot,
        float du, float dv);
    usdGen::UsdGenStatus AddTubeSectionRing(int tubeId, float t);
    usdGen::UsdGenStatus RemoveTubeSectionRing(int tubeId, int ring);
    usdGen::UsdGenStatus CopyTubeSectionRing(int tubeId, int src, int dst);
    usdGen::UsdGenStatus SetTubeFillParams(int tubeId, float density,
        int cvCount, int seed, float edgeBias, const float *profile,
        int profileCount);
    usdGen::UsdGenStatus GetTubeFillParams(int tubeId, float *outDensity,
        int *outCvCount, int *outSeed, float *outEdgeBias,
        int *outProfileCount);
    int IsTubeFillSuspended(int tubeId) const;
    usdGen::UsdGenStatus GetTubeParent(int tubeId, int *outParent,
        int *outChildIndex) const;
    int IsTubePersistent(int tubeId) const;
    usdGen::UsdGenStatus RemoveTubes(const int *ids, int n);
    usdGen::UsdGenStatus GetTubeSectionFrame(int tubeId, int ring,
        float *outOrigin, float *outFrame, float *outScale, float *outTwist);
    usdGen::UsdGenStatus SculptStrokeShaped(int tubeId, const char *brush,
        const float *viewProj, int w, int h, float x, float y, float radiusPx,
        const float *deltaWorld, float amount, float tCenter, float tRadius,
        int preserveLength, int mirrorX, int *outTouched);
    usdGen::UsdGenStatus SubdivideTubeEdge(int tubeId, const float *worldA,
        const float *worldB, int seed, int *outIds, int outCap, int *outCount);
    usdGen::UsdGenStatus SetLevelDrawMode(int level, int visible, int xray,
        int centersOnly);
    usdGen::UsdGenStatus GetLevelDrawMode(int level, int *outVisible,
        int *outXray, int *outCentersOnly) const;

private:
    PomadeApi();
    PomadeModelContextImpl *_Impl() noexcept { return _impl; }
    PomadeModelContextImpl const *_Impl() const noexcept { return _impl; }

    PomadeModelContextImpl *_impl;
};

/// The USD commit lane of one model (was PomadeCommitterContext).
class USDGENPOMADE_API PomadeCommitterApi {
public:
    /// Pomade_CommitterCreate; *outCc receives the committer on success.
    static usdGen::UsdGenStatus CommitterCreate(
        PomadeApi &model, const char *groomPath, const char *descPath,
        std::unique_ptr<PomadeCommitterApi> *outCc);
    ~PomadeCommitterApi();
    PomadeCommitterApi(PomadeCommitterApi const &) = delete;
    PomadeCommitterApi &operator=(PomadeCommitterApi const &) = delete;
    USDGEN_POMADE_FACADE_ALLOC;

    PomadeCommitter &Committer() noexcept;

    usdGen::UsdGenStatus CommitterEnqueue(int createOp, int setGuides,
        int setRegion, const char *opPath);
    int CommitterSwap(const char *liveIdentifier, int gestureActive);
    int CommitterTakeDiagnostic(char *out, int cap);
    unsigned long long CommitterFailedVersion() const;
    unsigned long long CommitterCommittedVersion() const;
    unsigned long long CommitterPendingVersion() const;
    double CommitterLastSwapMs() const;
    int CommitterPartialMode() const;
    int CommitterCancelCooks();
    usdGen::UsdGenStatus CommitterSetSwapBudgetMs(double ms);
    usdGen::UsdGenStatus CommitterDetach();
    usdGen::UsdGenStatus CommitterReattach();
    usdGen::UsdGenStatus CommitterSetScalpPath(const char *scalpPath);
    usdGen::UsdGenStatus CommitterSetScalpTarget(const char *scalpPath,
        const char *meshPath);

private:
    PomadeCommitterApi();
    PomadeCommitterContextImpl *_Impl() noexcept { return _impl; }
    PomadeCommitterContextImpl const *_Impl() const noexcept { return _impl; }

    PomadeCommitterContextImpl *_impl;
};

/// The region-map bake lane of one model (was PomadeBakeContext).
class USDGENPOMADE_API PomadeBakeApi {
public:
    /// Pomade_BakeCreate; *outBake receives the bake lane on success.
    static usdGen::UsdGenStatus BakeCreate(
        PomadeApi &model, const char *outDir, const char *baseName,
        std::unique_ptr<PomadeBakeApi> *outBake);
    ~PomadeBakeApi();
    PomadeBakeApi(PomadeBakeApi const &) = delete;
    PomadeBakeApi &operator=(PomadeBakeApi const &) = delete;
    USDGEN_POMADE_FACADE_ALLOC;

    usdGen::UsdGenStatus BakeSetOptions(int resOverride, int levelCount);
    usdGen::UsdGenStatus BakeEnqueue();
    int BakeTakeCompleted(unsigned long long *outVersion, char *outPath,
        int pathLen);
    usdGen::UsdGenStatus BakeSwap(unsigned long long mapVersion,
        const char *liveIdentifier, const char *regionMapPath,
        const char *file);
    unsigned long long BakePendingVersion() const;
    unsigned long long BakeCompletedVersion() const;

    // stage half
    usdGen::UsdGenStatus BakeEnqueueLevels();

private:
    PomadeBakeApi();
    PomadeBakeContextImpl *_Impl() noexcept { return _impl; }
    PomadeBakeContextImpl const *_Impl() const noexcept { return _impl; }

    PomadeBakeContextImpl *_impl;
};

#undef USDGEN_POMADE_FACADE_ALLOC

}  // namespace usdGenPomade

#endif  // USDGEN_POMADE_FACADE_H
