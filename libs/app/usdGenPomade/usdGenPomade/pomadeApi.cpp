// usdGenPomade — the PomadeApi, PomadeCommitterApi and PomadeBakeApi facades
// (P0 model + P1 commit + P2 graph/bake).
#include "usdGenPomade/pomadeApiImpl.h"
#include "usdGenPomade/pomadeFacade.h"
#include "usdGenPomade/pomadeBake.h"
#include "usdGenPomade/pomadeCommit.h"
#include "usdGenPomade/pomadeModel.h"
#include "usdGenPomade/pomadeRegistry.h"
#include "usdGenPomade/pomadeTransport.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <new>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

thread_local std::string _tlError;

void _SetError(char const *what)
{
    _tlError = what ? what : "unknown pomade error";
}

using usdGenPomade::PomadeModelContextImpl;
using usdGenPomade::PomadeCommitterContextImpl;
using usdGenPomade::PomadeBakeContextImpl;
using usdGenPomade::PomadeApi;
using usdGenPomade::PomadeBakeApi;
using usdGenPomade::PomadeCommitterApi;

usdGen::UsdGenStatus _Fail(char const *what)
{
    return usdGen::UsdGenStatus::Error(usdGen::UsdGenStatusCode::Failed,
                                       what ? what : "unknown pomade error");
}

usdGen::UsdGenStatus _Unsupported(char const *what)
{
    return usdGen::UsdGenStatus::Error(usdGen::UsdGenStatusCode::Unsupported,
                                       what ? what : "unknown pomade error");
}

// A failure with no message.
usdGen::UsdGenStatus _Silent()
{
    return usdGen::UsdGenStatus::Error(usdGen::UsdGenStatusCode::Failed, {});
}

// Locate (faceId, u, v) on the model's scalp (positions via
// PomadeFacePosition, normals from the face frame). A face outside a bound
// face subset is off the scalp, exactly as a raycast would report it.
bool _Locate(usdGenPomade::PomadeModel &model, int faceId, float u, float v,
             usdGenPomade::PomadeHit *hit)
{
    std::shared_ptr<usdGenPomade::PomadeScalpMesh const> scalp =
        model.GetScalp();
    if (!scalp || !scalp->finalized || !hit) {
        return false;
    }
    if (!usdGenPomade::PomadeScalpFaceActive(*scalp, faceId)) {
        return false;
    }
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    if (!usdGenPomade::PomadeFacePosition(*scalp, faceId, u, v, &px, &py, &pz)) {
        return false;
    }
    hit->hit = true;
    hit->faceId = faceId;
    hit->u = u;
    hit->v = v;
    hit->px = px;
    hit->py = py;
    hit->pz = pz;
    hit->nx = scalp->faceNormals[size_t(faceId) * 3 + 0];
    hit->ny = scalp->faceNormals[size_t(faceId) * 3 + 1];
    hit->nz = scalp->faceNormals[size_t(faceId) * 3 + 2];
    return true;
}

void _WriteHit(usdGenPomade::PomadeHit const &hit, int *outHit, int *outFace,
               float outUV[2], float outP[3], float outN[3])
{
    if (outHit) {
        *outHit = hit.hit ? 1 : 0;
    }
    if (!hit.hit) {
        return;
    }
    if (outFace) {
        *outFace = hit.faceId;
    }
    if (outUV) {
        outUV[0] = hit.u;
        outUV[1] = hit.v;
    }
    if (outP) {
        outP[0] = hit.px;
        outP[1] = hit.py;
        outP[2] = hit.pz;
    }
    if (outN) {
        outN[0] = hit.nx;
        outN[1] = hit.ny;
        outN[2] = hit.nz;
    }
}


/* Turn the three parallel id arrays into selection items of one kind.
 * subIds / subSubIds may be NULL for the kinds that do not use them. */
bool
_CollectItems(unsigned int kind, const int *ids, const int *subIds,
              const int *subSubIds, int n,
              std::vector<usdGenPomade::PomadeSelectionItem> *out)
{
    if (n < 0 || (n > 0 && !ids)) {
        return false;
    }
    if (kind == 0 || (kind & ~uint32_t(usdGenPomade::PomadeSelect_All)) ||
        (kind & (kind - 1)) != 0) {
        return false;  /* exactly one kind per call */
    }
    out->reserve(size_t(n));
    for (int i = 0; i < n; ++i) {
        usdGenPomade::PomadeSelectionItem item;
        item.kind = kind;
        item.id = ids[i];
        item.subId = subIds ? subIds[i] : -1;
        item.subSubId = subSubIds ? subSubIds[i] : -1;
        out->push_back(item);
    }
    return true;
}

usdGen::UsdGenStatus
_ApplySelect(PomadeModelContextImpl *impl,
             usdGenPomade::PomadeSelectMode mode, unsigned int kind,
             const int *ids, const int *subIds, const int *subSubIds, int n,
             char const *who)
{
    std::vector<usdGenPomade::PomadeSelectionItem> items;
    if (!_CollectItems(kind, ids, subIds, subSubIds, n, &items)) {
        return _Fail(who);
    }
    impl->model.SelectionApply(mode, items);
    return {};
}

usdGenPomade::PomadeSelectMode
_SelectModeFrom(int mode)
{
    switch (mode) {
    case POMADE_SELECT_ADD:
        return usdGenPomade::PomadeSelect_Add;
    case POMADE_SELECT_TOGGLE:
        return usdGenPomade::PomadeSelect_Toggle;
    default:
        return usdGenPomade::PomadeSelect_Set;
    }
}

} // namespace

namespace usdGenPomade {

#define USDGEN_POMADE_FACADE_ALLOC_DEFS(Cls)                                   \
    void *Cls::operator new(std::size_t size)                                \
    {                                                                        \
        return ::operator new(size);                                         \
    }                                                                        \
    void *Cls::operator new(std::size_t size,                                \
                            std::nothrow_t const &tag) noexcept              \
    {                                                                        \
        return ::operator new(size, tag);                                    \
    }                                                                        \
    void Cls::operator delete(void *p) noexcept                              \
    {                                                                        \
        ::operator delete(p);                                                \
    }                                                                        \
    void Cls::operator delete(void *p, std::nothrow_t const &tag) noexcept   \
    {                                                                        \
        ::operator delete(p, tag);                                           \
    }

USDGEN_POMADE_FACADE_ALLOC_DEFS(PomadeApi)
USDGEN_POMADE_FACADE_ALLOC_DEFS(PomadeCommitterApi)
USDGEN_POMADE_FACADE_ALLOC_DEFS(PomadeBakeApi)

#undef USDGEN_POMADE_FACADE_ALLOC_DEFS

// -- lifetimes ----------------------------------------------------------------

PomadeApi::PomadeApi() : _impl(new (std::nothrow) PomadeModelContextImpl()) {}

PomadeApi::~PomadeApi()
{
    delete _impl;
}

std::unique_ptr<PomadeApi>
PomadeApi::Create()
{
    std::unique_ptr<PomadeApi> api(new (std::nothrow) PomadeApi());
    if (api && !api->_impl) {
        api.reset();
    }
    return api;
}

PomadeModel &
PomadeApi::Model() noexcept
{
    return _impl->model;
}

PomadeModel const &
PomadeApi::Model() const noexcept
{
    return _impl->model;
}

char const *
PomadeApi::LastError() noexcept
{
    return _tlError.c_str();
}

PomadeCommitterApi::PomadeCommitterApi()
    : _impl(new (std::nothrow) PomadeCommitterContextImpl())
{
}

PomadeCommitterApi::~PomadeCommitterApi()
{
    delete _impl;
}

usdGen::UsdGenStatus
PomadeCommitterApi::CommitterCreate(PomadeApi &model, const char *groomPath,
                                    const char *descPath,
                                    std::unique_ptr<PomadeCommitterApi> *outCc)
{
    try {
        if (!outCc) {
            return _Fail("Pomade_CommitterCreate: null context or out-param");
        }
        PomadeCommitPaths paths;
        if (groomPath && *groomPath) {
            paths.groomPath = SdfPath(groomPath);
        }
        if (descPath && *descPath) {
            paths.descriptionPath = SdfPath(descPath);
        }
        if (paths.groomPath.IsEmpty() ||
            !paths.groomPath.IsAbsolutePath()) {
            return _Fail("Pomade_CommitterCreate: groom path must be absolute");
        }
        std::unique_ptr<PomadeCommitterApi> api(
            new (std::nothrow) PomadeCommitterApi());
        if (!api || !api->_impl) {
            return _Fail("Pomade_CommitterCreate: allocation failed");
        }
        api->_impl->committer.reset(new PomadeCommitter(&model.Model(), paths));
        *outCc = std::move(api);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CommitterCreate: unknown exception");
    }
}

PomadeCommitter &
PomadeCommitterApi::Committer() noexcept
{
    return *_impl->committer;
}

PomadeBakeApi::PomadeBakeApi() : _impl(new (std::nothrow) PomadeBakeContextImpl())
{
}

PomadeBakeApi::~PomadeBakeApi()
{
    delete _impl;
}

usdGen::UsdGenStatus
PomadeBakeApi::BakeCreate(PomadeApi &model, const char *outDir,
                          const char *baseName,
                          std::unique_ptr<PomadeBakeApi> *outBake)
{
    try {
        if (!outDir || !*outDir || !outBake) {
            return _Fail("Pomade_BakeCreate: null argument");
        }
        std::unique_ptr<PomadeBakeApi> api(new (std::nothrow) PomadeBakeApi());
        if (!api || !api->_impl) {
            return _Fail("Pomade_BakeCreate: allocation failed");
        }
        api->_impl->model = &model.Model();
        api->_impl->worker.reset(new PomadeBakeWorker());
        api->_impl->outDir = outDir;
        if (baseName && *baseName) {
            api->_impl->baseName = baseName;
        }
        *outBake = std::move(api);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BakeCreate: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::BuildTestTube(int rings, int ringVerts, float radius, float length)
{
    try {
        usdGenPomade::PomadeTubeShape shape;
        if (rings > 0) {
            shape.rings = rings;
        }
        if (ringVerts > 0) {
            shape.ringVerts = ringVerts;
        }
        if (radius > 0.0f) {
            shape.radius = radius;
        }
        if (length > 0.0f) {
            shape.length = length;
        }
        if (!_Impl()->model.BuildTestTube(shape)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BuildTestTube: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MoveCenterRing(int ring, float dx, float dz)
{
    try {
        if (!_Impl()->model.MoveCenterRing(ring, dx, dz)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MoveCenterRing: unknown exception");
    }
}

unsigned long long
PomadeApi::GetVersion() const
{
    try {
        return _Impl()->model.GetVersion();
    } catch (...) {
        return 0;
    }
}

int
PomadeApi::TakeDirty()
{
    try {
        return int(_Impl()->model.TakeDirty());
    } catch (...) {
        return 0;
    }
}

int
PomadeApi::GetVertexCount() const
{
    try {
        usdGenPomade::PomadeModel::HostTubeMesh const &mesh =
            _Impl()->model.GetHostMesh();
        return int(mesh.positions.size() / 3);
    } catch (...) {
        return 0;
    }
}

int
PomadeApi::GetQuadCount() const
{
    try {
        usdGenPomade::PomadeModel::HostTubeMesh const &mesh =
            _Impl()->model.GetHostMesh();
        return int(mesh.faceVertexCounts.size());
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadTubePoints(float *outXYZ, int xyzLen)
{
    try {
        if (!outXYZ) {
            return _Fail("Pomade_ReadTubePoints: null argument");
        }
        PomadeModelContextImpl *impl = _Impl();
        usdGenPomade::PomadeStagedTubeMesh staged;
        if (!usdGenPomade::PomadeStageTubeMesh(impl->model, &impl->positions,
                                             &impl->normals, &staged)) {
            return _Fail("Pomade_ReadTubePoints: no tube staged");
        }
        int const need = int(staged.points.size()) * 3;
        if (xyzLen < need) {
            return _Fail("Pomade_ReadTubePoints: output too small");
        }
        std::memcpy(outXYZ, staged.points.data(),
                    size_t(need) * sizeof(float));
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadTubePoints: unknown exception");
    }
}

int
PomadeApi::HasCudaMirror() const
{
    try {
        return _Impl()->model.HasCudaMirror() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

char const *
PomadeApi::GetDeviceFallbackReason() const
{
    try {
        return _Impl()->model.DeviceFallbackReason();
    } catch (...) {
        return "";
    }
}

usdGen::UsdGenStatus
PomadeApi::Undo(unsigned int *outDirty)
{
    try {
        uint32_t dirty = 0;
        if (!_Impl()->model.Undo(&dirty)) {
            return _Silent();
        }
        if (outDirty) {
            *outDirty = dirty;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Undo: unknown exception");
    }
}

int
PomadeApi::GetUndoDepth() const
{
    try {
        return _Impl()->model.GetUndoDepth();
    } catch (...) {
        return 0;
    }
}

unsigned long long
PomadeApi::GetUndoBytes() const
{
    try {
        return _Impl()->model.GetUndoBytes();
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetUndoBudget(int maxDepth, unsigned long long maxBytes)
{
    try {
        if (!_Impl()->model.SetUndoBudget(
                maxDepth, uint64_t(maxBytes))) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetUndoBudget: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ClearUndo()
{
    try {
        _Impl()->model.ClearUndo();
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ClearUndo: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeCommitterApi::CommitterEnqueue(int createOp, int setGuides, int setRegion,
    const char *opPath)
{
    try {
        usdGenPomade::PomadeFillPlan plan;
        plan.createInterpOp = createOp != 0;
        plan.setInterpGuides = setGuides != 0;
        plan.setInterpRegion = setRegion != 0;
        if (opPath && *opPath) {
            plan.opPath = SdfPath(opPath);
        }
        _Impl()->committer->EnqueuePlan(plan);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CommitterEnqueue: unknown exception");
    }
}

int
PomadeCommitterApi::CommitterSwap(const char *liveIdentifier, int gestureActive)
{
    try {
        // PomadeCommitter_Error, never POMADE_ERROR: POMADE_ERROR is 1, which
        // is also PomadeCommitter_PartialProgress, so a failed swap used to
        // read as "call again next idle slot" and nobody ever heard of it.
        if (!liveIdentifier) {
            _SetError("Pomade_CommitterSwap: null argument");
            return PomadeCommitter_Error;
        }
        SdfLayerHandle live =
            SdfLayer::Find(std::string(liveIdentifier));
        if (!live) {
            std::string const what =
                "Pomade_CommitterSwap: unknown live layer " +
                std::string(liveIdentifier);
            _SetError(what.c_str());
            return PomadeCommitter_Error;
        }
        return int(_Impl()->committer->SwapIfIdle(
            live, gestureActive != 0));
    } catch (std::exception const &e) {
        _SetError(e.what());
        return PomadeCommitter_Error;
    } catch (...) {
        _SetError("Pomade_CommitterSwap: unknown exception");
        return PomadeCommitter_Error;
    }
}

int
PomadeCommitterApi::CommitterTakeDiagnostic(char *out, int cap)
{
    try {
        std::string const text = _Impl()->committer->TakeDiagnostic();
        if (out && cap > 0) {
            size_t const n = std::min(text.size(), size_t(cap - 1));
            std::memcpy(out, text.data(), n);
            out[n] = '\0';
        }
        return int(std::min(text.size(), size_t(0x7fffffff)));
    } catch (std::exception const &e) {
        _SetError(e.what());
        return -1;
    } catch (...) {
        _SetError("Pomade_CommitterTakeDiagnostic: unknown exception");
        return -1;
    }
}

unsigned long long
PomadeCommitterApi::CommitterFailedVersion() const
{
    try {
        return _Impl()->committer->FailedVersion();
    } catch (...) {
        return 0;
    }
}

unsigned long long
PomadeCommitterApi::CommitterCommittedVersion() const
{
    try {
        return _Impl()->committer->CommittedVersion();
    } catch (...) {
        return 0;
    }
}

unsigned long long
PomadeCommitterApi::CommitterPendingVersion() const
{
    try {
        return _Impl()->committer->PendingVersion();
    } catch (...) {
        return 0;
    }
}

double
PomadeCommitterApi::CommitterLastSwapMs() const
{
    try {
        return _Impl()->committer->LastSwapMs();
    } catch (...) {
        return 0.0;
    }
}

int
PomadeCommitterApi::CommitterPartialMode() const
{
    try {
        return _Impl()->committer->PartialMode() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int
PomadeCommitterApi::CommitterCancelCooks()
{
    try {
        return int(_Impl()->committer->CancelDescriptionCooks());
    } catch (std::exception const &e) {
        _SetError(e.what());
        return -1;
    } catch (...) {
        _SetError("Pomade_CommitterCancelCooks: unknown exception");
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeCommitterApi::CommitterSetSwapBudgetMs(double ms)
{
    try {
        _Impl()->committer->SetSwapBudgetMs(ms);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CommitterSetSwapBudgetMs: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeCommitterApi::CommitterDetach()
{
    try {
        _Impl()->committer->Detach();
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CommitterDetach: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeCommitterApi::CommitterReattach()
{
    try {
        _Impl()->committer->Reattach();
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CommitterReattach: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::BindScalp(float const *points, int pointFloats,
    int const *faceVertexCounts, int faceCount, int const *faceVertexIndices,
    int indexCount)
{
    try {
        if (!points || !faceVertexCounts || !faceVertexIndices ||
            pointFloats <= 0 || faceCount <= 0 || indexCount <= 0) {
            return _Fail("Pomade_BindScalp: null or empty scalp input");
        }
        std::vector<float> pts(points, points + pointFloats);
        std::vector<int> counts(faceVertexCounts,
                                faceVertexCounts + faceCount);
        std::vector<int> indices(faceVertexIndices,
                                 faceVertexIndices + indexCount);
        if (!_Impl()->model.BindScalp(pts, counts, indices)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BindScalp: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::BindScalpSubset(float const *points, int pointFloats,
    int const *faceVertexCounts, int faceCount, int const *faceVertexIndices,
    int indexCount, int const *activeFaces, int activeCount)
{
    try {
        if (!points || !faceVertexCounts || !faceVertexIndices ||
            pointFloats <= 0 || faceCount <= 0 || indexCount <= 0) {
            return _Fail("Pomade_BindScalpSubset: null or empty scalp input");
        }
        // An empty subset is a GeomSubset that names no face: an authoring
        // error, never "the whole mesh" (that is Pomade_BindScalp).
        if (!activeFaces || activeCount <= 0) {
            return _Fail("Pomade_BindScalpSubset: the face subset names no faces");
        }
        std::vector<float> pts(points, points + pointFloats);
        std::vector<int> counts(faceVertexCounts,
                                faceVertexCounts + faceCount);
        std::vector<int> indices(faceVertexIndices,
                                 faceVertexIndices + indexCount);
        std::vector<int> active(activeFaces, activeFaces + activeCount);
        if (!_Impl()->model.BindScalp(pts, counts, indices, active)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BindScalpSubset: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadScalpFaceActive(int *out, int maxOut, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadScalpFaceActive: null argument");
        }
        std::shared_ptr<usdGenPomade::PomadeScalpMesh const> const scalp =
            _Impl()->model.GetScalp();
        if (!scalp || !scalp->finalized) {
            *outCount = 0;
            return {};
        }
        int const faceCount = int(scalp->faceVertexCounts.size());
        *outCount = faceCount;
        if (out) {
            if (maxOut < faceCount) {
                return _Fail("Pomade_ReadScalpFaceActive: output too small");
            }
            for (int f = 0; f < faceCount; ++f) {
                out[f] = usdGenPomade::PomadeScalpFaceActive(*scalp, f) ? 1 : 0;
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadScalpFaceActive: unknown exception");
    }
}

int
PomadeApi::HasScalp() const
{
    try {
        return (_Impl()->model.HasScalp()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::Raycast(float const origin[3], float const dir[3], int *outHit,
    int *outFace, float outUV[2], float outP[3], float outN[3])
{
    try {
        if (!origin || !dir) {
            return _Fail("Pomade_Raycast: null argument");
        }
        _WriteHit(_Impl()->model.Raycast(origin, dir), outHit, outFace,
                  outUV, outP, outN);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Raycast: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ClosestPoint(float const p[3], int *outHit, int *outFace,
    float outUV[2], float outP[3], float outN[3])
{
    try {
        if (!p) {
            return _Fail("Pomade_ClosestPoint: null argument");
        }
        _WriteHit(_Impl()->model.ClosestPoint(p), outHit, outFace, outUV,
                  outP, outN);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ClosestPoint: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphAddNode(int faceId, float u, float v, int *outId)
{
    try {
        if (!outId) {
            return _Fail("Pomade_GraphAddNode: null argument");
        }
        usdGenPomade::PomadeHit hit;
        if (!_Locate(_Impl()->model, faceId, u, v, &hit)) {
            return _Fail("Pomade_GraphAddNode: (face, uv) is off the scalp");
        }
        int const id = _Impl()->model.GraphAddNode(hit);
        if (id < 0) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        *outId = id;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphAddNode: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphCreateRegion(int const *nodeIds, int const *faceIds,
    float const *uvs, int count, int *outRegionId)
{
    try {
        if (!nodeIds || !faceIds || !uvs || count < 3) {
            return _Fail("Pomade_GraphCreateRegion: invalid argument");
        }
        std::vector<int> ids(nodeIds, nodeIds + count);
        std::vector<usdGenPomade::PomadeHit> hits(
            size_t(count), usdGenPomade::PomadeHit{});
        for (int i = 0; i < count; ++i) {
            if (ids[size_t(i)] >= 0) {
                continue;  // Exact stable id: its supplied (face, uv) is ignored.
            }
            if (ids[size_t(i)] != -1 ||
                !_Locate(_Impl()->model, faceIds[i], uvs[i * 2 + 0],
                         uvs[i * 2 + 1], &hits[size_t(i)])) {
                return _Fail("Pomade_GraphCreateRegion: (face, uv) is off the scalp");
            }
        }
        int const regionId = _Impl()->model.GraphCreateRegion(ids, hits);
        if (regionId < 0) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        if (outRegionId) {
            *outRegionId = regionId;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphCreateRegion: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphMoveNode(int nodeId, int faceId, float u, float v)
{
    try {
        usdGenPomade::PomadeHit hit;
        if (!_Locate(_Impl()->model, faceId, u, v, &hit)) {
            return _Fail("Pomade_GraphMoveNode: (face, uv) is off the scalp");
        }
        if (!_Impl()->model.GraphMoveNode(nodeId, hit)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphMoveNode: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphMoveNodes(int const *nodeIds, int const *faceIds,
    float const *uvs, int count)
{
    try {
        if (!nodeIds || !faceIds || !uvs || count <= 0) {
            return _Fail("Pomade_GraphMoveNodes: invalid argument");
        }
        std::vector<int> ids(nodeIds, nodeIds + count);
        std::vector<usdGenPomade::PomadeHit> hits(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            if (!_Locate(_Impl()->model, faceIds[i], uvs[i * 2 + 0],
                         uvs[i * 2 + 1], &hits[size_t(i)])) {
                return _Fail("Pomade_GraphMoveNodes: (face, uv) is off the scalp");
            }
        }
        if (!_Impl()->model.GraphMoveNodes(ids, hits)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphMoveNodes: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphConnect(int a, int b, int *outEdge)
{
    try {
        if (!outEdge) {
            return _Fail("Pomade_GraphConnect: null argument");
        }
        int const id = _Impl()->model.GraphConnect(a, b);
        if (id < 0) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        *outEdge = id;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphConnect: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphSplitEdge(int edgeId, int faceId, float u, float v,
    int *outNode)
{
    try {
        if (!outNode) {
            return _Fail("Pomade_GraphSplitEdge: null argument");
        }
        usdGenPomade::PomadeHit hit;
        if (!_Locate(_Impl()->model, faceId, u, v, &hit)) {
            return _Fail("Pomade_GraphSplitEdge: (face, uv) is off the scalp");
        }
        int const id = _Impl()->model.GraphSplitEdge(edgeId, hit);
        if (id < 0) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        *outNode = id;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphSplitEdge: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphWeld(int keep, int drop)
{
    try {
        if (!_Impl()->model.GraphWeld(keep, drop)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphWeld: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphWeldAll(float radius, int *outWelds)
{
    try {
        if (!outWelds) {
            return _Fail("Pomade_GraphWeldAll: null argument");
        }
        int const welds = _Impl()->model.GraphWeldAll(radius);
        if (welds < 0) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        *outWelds = welds;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphWeldAll: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphUnweld(int nodeId, int *outIds, int maxOut, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_GraphUnweld: null argument");
        }
        std::vector<int> created = _Impl()->model.GraphUnweld(nodeId);
        *outCount = int(created.size());
        if (outIds) {
            for (size_t i = 0;
                 i < created.size() && int(i) < maxOut; ++i) {
                outIds[i] = created[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphUnweld: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphDeleteEdge(int edgeId)
{
    try {
        if (!_Impl()->model.GraphDeleteEdge(edgeId)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphDeleteEdge: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphDeleteNode(int nodeId)
{
    try {
        if (!_Impl()->model.GraphDeleteNode(nodeId)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphDeleteNode: unknown exception");
    }
}

int
PomadeApi::GraphSnapNode(float const p[3], float radius) const
{
    try {
        if (!p) {
            return -1;
        }
        return _Impl()->model.GraphSnapNode(p, radius);
    } catch (...) {
        return -1;
    }
}

int
PomadeApi::GraphSnapEdge(float const p[3], float radius) const
{
    try {
        if (!p) {
            return -1;
        }
        return _Impl()->model.GraphSnapEdge(p, radius);
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphGetNode(int nodeId, int *outFaceId, float outUV[2],
    float outP[3]) const
{
    try {
        if (!outFaceId || !outUV || !outP) {
            return _Fail("Pomade_GraphGetNode: null argument");
        }
        usdGenPomade::PomadeGraphNode node;
        if (!_Impl()->model.GraphGetNode(nodeId, &node)) {
            return _Fail("Pomade_GraphGetNode: unknown node id");
        }
        *outFaceId = node.faceId;
        outUV[0] = node.u;
        outUV[1] = node.v;
        outP[0] = node.p[0];
        outP[1] = node.p[1];
        outP[2] = node.p[2];
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphGetNode: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphGetEdge(int edgeId, int outNodeIds[2]) const
{
    try {
        if (!outNodeIds) {
            return _Fail("Pomade_GraphGetEdge: null argument");
        }
        if (!_Impl()->model.GraphGetEdge(edgeId, outNodeIds)) {
            return _Fail("Pomade_GraphGetEdge: unknown edge id");
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphGetEdge: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphGetNodeDisplayPosition(int nodeId, float outP[3]) const
{
    try {
        if (!outP) {
            return _Fail("Pomade_GraphGetNodeDisplayPosition: null argument");
        }
        if (!_Impl()->model.GraphGetNodeDisplayPosition(nodeId, outP)) {
            return _Fail("Pomade_GraphGetNodeDisplayPosition: unknown node id");
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphGetNodeDisplayPosition: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphLinkRegions(int r0, int r1)
{
    try {
        if (!_Impl()->model.GraphLinkRegions(r0, r1)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphLinkRegions: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphUnlinkRegions(int r0, int r1)
{
    try {
        if (!_Impl()->model.GraphUnlinkRegions(r0, r1)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphUnlinkRegions: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphStroke(int const *faceIds, float const *uvs, int samples,
    float snapRadius, float simplifyEps, int *outNodes, int maxOut,
    int *outCount, int *outClosed, int *outWeldedStart, int *outWeldedEnd)
{
    try {
        if (!faceIds || !uvs || samples < 0 || !outCount) {
            return _Fail("Pomade_GraphStroke: null argument");
        }
        std::vector<usdGenPomade::PomadeHit> hits;
        hits.reserve(size_t(samples));
        for (int i = 0; i < samples; ++i) {
            usdGenPomade::PomadeHit hit;
            if (!_Locate(_Impl()->model, faceIds[i], uvs[i * 2],
                         uvs[i * 2 + 1], &hit)) {
                return _Fail("Pomade_GraphStroke: a sample is off the scalp");
            }
            hits.push_back(hit);
        }
        usdGenPomade::PomadeStrokeResult result =
            _Impl()->model.GraphStroke(hits, snapRadius, simplifyEps);
        *outCount = int(result.nodeIds.size());
        if (outNodes) {
            for (size_t i = 0;
                 i < result.nodeIds.size() && int(i) < maxOut; ++i) {
                outNodes[i] = result.nodeIds[i];
            }
        }
        if (outClosed) {
            *outClosed = result.closedLoop ? 1 : 0;
        }
        if (outWeldedStart) {
            *outWeldedStart = result.weldedStart ? 1 : 0;
        }
        if (outWeldedEnd) {
            *outWeldedEnd = result.weldedEnd ? 1 : 0;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphStroke: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GraphMirrorX(int *outPairs, int maxPairs, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_GraphMirrorX: null argument");
        }
        std::vector<std::pair<int, int>> mapping =
            _Impl()->model.GraphMirrorX();
        *outCount = int(mapping.size());
        if (outPairs) {
            for (size_t i = 0;
                 i < mapping.size() && int(i) < maxPairs; ++i) {
                outPairs[i * 2 + 0] = mapping[i].first;
                outPairs[i * 2 + 1] = mapping[i].second;
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GraphMirrorX: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetSnapRadius(float radius)
{
    try {
        _Impl()->model.SetSnapRadius(radius);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetSnapRadius: unknown exception");
    }
}

float
PomadeApi::GetSnapRadius() const
{
    try {
        return _Impl()->model.GetSnapRadius();
    } catch (...) {
        return 0.0f;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetMirrorX(int on)
{
    try {
        _Impl()->model.SetMirrorX(on != 0);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetMirrorX: unknown exception");
    }
}

int
PomadeApi::GetMirrorX() const
{
    try {
        return (_Impl()->model.GetMirrorX()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::Rasterise()
{
    try {
        if (!_Impl()->model.Rasterise()) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Rasterise: unknown exception");
    }
}

int
PomadeApi::RegionAtSurface(int faceId, float u, float v) const
{
    try {
        return _Impl()->model.RegionAtSurface(faceId, u, v);
    } catch (...) {
        return -1;
    }
}

unsigned long long
PomadeApi::GetMapVersion() const
{
    try {
        return _Impl()->model.GetMapVersion();
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetGraphCounts(int *outNodes, int *outEdges, int *outRegions) const
{
    try {
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        if (outNodes) {
            *outNodes = int(snap.nodes.size());
        }
        if (outEdges) {
            *outEdges = int(snap.edges.size());
        }
        if (outRegions) {
            *outRegions = int(snap.regionLoops.size());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetGraphCounts: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetRegionStats(int *outRegions, int *outUncovered,
    int *outIntersected) const
{
    try {
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        if (outRegions) {
            *outRegions = int(snap.regionLoops.size());
        }
        if (outUncovered) {
            *outUncovered = snap.uncoveredCount;
        }
        if (outIntersected) {
            *outIntersected = snap.intersectedCount;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetRegionStats: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadFaceRegions(int *out, int maxOut, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadFaceRegions: null argument");
        }
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        *outCount = int(snap.faceRegions.size());
        if (out) {
            if (maxOut < int(snap.faceRegions.size())) {
                return _Fail("Pomade_ReadFaceRegions: output too small");
            }
            std::memcpy(out, snap.faceRegions.data(),
                        snap.faceRegions.size() * sizeof(int));
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadFaceRegions: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadFaceRegionIds(int *out, int maxOut, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadFaceRegionIds: null argument");
        }
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        *outCount = int(snap.faceRegionIds.size());
        if (out) {
            if (maxOut < int(snap.faceRegionIds.size())) {
                return _Fail("Pomade_ReadFaceRegionIds: output too small");
            }
            std::memcpy(out, snap.faceRegionIds.data(),
                        snap.faceRegionIds.size() * sizeof(int));
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadFaceRegionIds: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadGraphNodes(int *outFaceIds, float *outUV, float *outP,
    int maxNodes, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadGraphNodes: null argument");
        }
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        *outCount = int(snap.nodes.size());
        if ((outFaceIds || outUV || outP) &&
            maxNodes < int(snap.nodes.size())) {
            return _Fail("Pomade_ReadGraphNodes: output too small");
        }
        for (size_t i = 0; i < snap.nodes.size(); ++i) {
            if (outFaceIds) {
                outFaceIds[i] = snap.nodes[i].faceId;
            }
            if (outUV) {
                outUV[i * 2 + 0] = snap.nodes[i].u;
                outUV[i * 2 + 1] = snap.nodes[i].v;
            }
            if (outP) {
                outP[i * 3 + 0] = snap.nodes[i].p[0];
                outP[i * 3 + 1] = snap.nodes[i].p[1];
                outP[i * 3 + 2] = snap.nodes[i].p[2];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadGraphNodes: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadGraphEdges(int *outPairs, int maxEdges, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadGraphEdges: null argument");
        }
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        *outCount = int(snap.edges.size());
        if (outPairs) {
            if (maxEdges < int(snap.edges.size())) {
                return _Fail("Pomade_ReadGraphEdges: output too small");
            }
            for (size_t i = 0; i < snap.edges.size(); ++i) {
                outPairs[i * 2 + 0] = snap.edges[i].first;
                outPairs[i * 2 + 1] = snap.edges[i].second;
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadGraphEdges: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadRegionColors(float *outRGB, int maxRegions, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadRegionColors: null argument");
        }
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        int const regions = int(snap.regionColors.size() / 3);
        *outCount = regions;
        if (outRGB) {
            if (maxRegions < regions) {
                return _Fail("Pomade_ReadRegionColors: output too small");
            }
            std::memcpy(outRGB, snap.regionColors.data(),
                        snap.regionColors.size() * sizeof(float));
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadRegionColors: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadRegionLoops(int *outCounts, int maxRegions, int *outIndices,
    int maxIndices, int *outRegionCount, int *outIndexCount)
{
    try {
        if (!outRegionCount || !outIndexCount) {
            return _Fail("Pomade_ReadRegionLoops: null argument");
        }
        usdGenPomade::PomadeModel::GraphSnapshot snap =
            _Impl()->model.SnapshotGraph();
        int total = 0;
        for (auto const &loop : snap.regionLoops) {
            total += int(loop.size());
        }
        *outRegionCount = int(snap.regionLoops.size());
        *outIndexCount = total;
        if (outCounts) {
            if (maxRegions < int(snap.regionLoops.size())) {
                return _Fail("Pomade_ReadRegionLoops: counts too small");
            }
            for (size_t r = 0; r < snap.regionLoops.size(); ++r) {
                outCounts[r] = int(snap.regionLoops[r].size());
            }
        }
        if (outIndices) {
            if (maxIndices < total) {
                return _Fail("Pomade_ReadRegionLoops: indices too small");
            }
            int o = 0;
            for (auto const &loop : snap.regionLoops) {
                for (int nid : loop) {
                    outIndices[o++] = nid;
                }
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadRegionLoops: unknown exception");
    }
}

// -- P3 Tube + Fill modes + pick --------------------------------------------

usdGen::UsdGenStatus
PomadeApi::BuildTubeFromRegion(int regionId, int centerCount, int ringVerts,
    float length)
{
    try {
        if (!_Impl()->model.BuildTubeFromRegion(regionId, centerCount,
                                                   ringVerts, length)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BuildTubeFromRegion: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MoveCenterCV(int cv, float dx, float dy, float dz)
{
    try {
        if (!_Impl()->model.MoveCenterCV(cv, dx, dy, dz)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MoveCenterCV: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::InsertCenterCV(int atIndex)
{
    try {
        if (!_Impl()->model.InsertCenterCV(atIndex)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_InsertCenterCV: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::DeleteCenterCV(int index)
{
    try {
        if (!_Impl()->model.DeleteCenterCV(index)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_DeleteCenterCV: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetTubeLength(float length)
{
    try {
        if (!_Impl()->model.SetTubeLength(length)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetTubeLength: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MatchSurface()
{
    try {
        if (!_Impl()->model.MatchSurface()) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MatchSurface: unknown exception");
    }
}

int
PomadeApi::GetCenterCVCount() const
{
    try {
        return _Impl()->model.GetCenterCVCount();
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetCenterCV(int cv, float outXYZ[3])
{
    try {
        if (!outXYZ) {
            return _Fail("Pomade_GetCenterCV: null argument");
        }
        float x = 0, y = 0, z = 0;
        if (!_Impl()->model.GetCenterCV(cv, &x, &y, &z)) {
            return _Fail("Pomade_GetCenterCV: CV out of range");
        }
        outXYZ[0] = x;
        outXYZ[1] = y;
        outXYZ[2] = z;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetCenterCV: unknown exception");
    }
}

int
PomadeApi::GetSectionCount() const
{
    try {
        return _Impl()->model.GetSectionCount();
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetSection(int ring, float *outT, float *outUV, int uvLen,
    int *outCount, float *outScale, float *outTwist)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_GetSection: null argument");
        }
        usdGenPomade::PomadeTubeSection section;
        if (!_Impl()->model.GetSection(ring, &section)) {
            return _Fail("Pomade_GetSection: ring out of range");
        }
        *outCount = int(section.u.size());
        if (outT) {
            *outT = section.t;
        }
        if (outScale) {
            *outScale = section.scale;
        }
        if (outTwist) {
            *outTwist = section.twist;
        }
        if (outUV) {
            if (uvLen < int(section.u.size()) * 2) {
                return _Fail("Pomade_GetSection: output too small");
            }
            for (size_t i = 0; i < section.u.size(); ++i) {
                outUV[i * 2 + 0] = section.u[i];
                outUV[i * 2 + 1] = section.v[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetSection: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MoveSectionRing(int ring, float du, float dv)
{
    try {
        if (!_Impl()->model.MoveSectionRing(ring, du, dv)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MoveSectionRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ScaleSectionRing(int ring, float scale)
{
    try {
        if (!_Impl()->model.ScaleSectionRing(ring, scale)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ScaleSectionRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::TwistSectionRing(int ring, float radians)
{
    try {
        if (!_Impl()->model.TwistSectionRing(ring, radians)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_TwistSectionRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MoveSectionCV(int ring, int slot, float du, float dv)
{
    try {
        if (!_Impl()->model.MoveSectionCV(ring, slot, du, dv)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MoveSectionCV: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::AddSectionRing(float t, int *outRing)
{
    try {
        if (!_Impl()->model.AddSectionRing(t)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        if (outRing) {
            // Inserted rings sort by t; report the new ring count so the
            // caller re-reads census.
            *outRing = _Impl()->model.GetSectionCount();
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_AddSectionRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::RemoveSectionRing(int ring)
{
    try {
        if (!_Impl()->model.RemoveSectionRing(ring)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_RemoveSectionRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::CopySectionRing(int src, int dst)
{
    try {
        if (!_Impl()->model.CopySectionRing(src, dst)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CopySectionRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetSoftSelection(float center, float radius)
{
    try {
        if (!_Impl()->model.SetSoftSelection(center, radius)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetSoftSelection: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetSoftSelection(float *outCenter, float *outRadius)
{
    try {
        _Impl()->model.GetSoftSelection(outCenter, outRadius);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetSoftSelection: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::RelaxCenter(float strength, int iterations)
{
    try {
        if (!_Impl()->model.RelaxCenter(strength, iterations)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_RelaxCenter: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SnapRootToScalp()
{
    try {
        if (!_Impl()->model.SnapRootToScalp()) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SnapRootToScalp: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetDisplaySegments(int segments)
{
    try {
        if (!_Impl()->model.SetDisplaySegments(segments)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetDisplaySegments: unknown exception");
    }
}

int
PomadeApi::GetDisplaySegments() const
{
    try {
        return _Impl()->model.GetDisplaySegments();
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetTubeRegionId(int regionId)
{
    try {
        _Impl()->model.SetTubeRegionId(regionId);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetTubeRegionId: unknown exception");
    }
}

int
PomadeApi::GetTubeRegionId() const
{
    try {
        return _Impl()->model.GetTubeRegionId();
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadTubeRegionFaces(int *out, int maxOut, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadTubeRegionFaces: null argument");
        }
        std::vector<int> faces = _Impl()->model.TubeRegionFaces();
        *outCount = int(faces.size());
        if (out) {
            if (maxOut < int(faces.size())) {
                return _Fail("Pomade_ReadTubeRegionFaces: output too small");
            }
            for (size_t i = 0; i < faces.size(); ++i) {
                out[i] = faces[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadTubeRegionFaces: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetFillParams(float density, int cvCount, int seed, float edgeBias,
    float const *profilePairs, int pairFloats)
{
    try {
        if (pairFloats < 0 || pairFloats % 2 != 0 ||
            (pairFloats > 0 && !profilePairs)) {
            return _Fail("Pomade_SetFillParams: profile holds pairs");
        }
        usdGenPomade::PomadeModel::FillParams params;
        params.density = density;
        params.cvCount = cvCount;
        params.seed = seed;
        params.edgeBias = edgeBias;
        params.lengthProfile.assign(
            profilePairs ? profilePairs : nullptr,
            profilePairs ? profilePairs + pairFloats : nullptr);
        if (!_Impl()->model.SetFillParams(std::move(params))) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetFillParams: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetFillParams(float *outDensity, int *outCvCount, int *outSeed,
    float *outEdgeBias, float *outProfile, int maxFloats, int *outFloats)
{
    try {
        if (!outFloats) {
            return _Fail("Pomade_GetFillParams: null argument");
        }
        usdGenPomade::PomadeModel::FillParams params =
            _Impl()->model.GetFillParams();
        if (outDensity) {
            *outDensity = params.density;
        }
        if (outCvCount) {
            *outCvCount = params.cvCount;
        }
        if (outSeed) {
            *outSeed = params.seed;
        }
        if (outEdgeBias) {
            *outEdgeBias = params.edgeBias;
        }
        *outFloats = int(params.lengthProfile.size());
        if (outProfile) {
            if (maxFloats < int(params.lengthProfile.size())) {
                return _Fail("Pomade_GetFillParams: profile output too small");
            }
            for (size_t i = 0; i < params.lengthProfile.size(); ++i) {
                outProfile[i] = params.lengthProfile[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetFillParams: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetOutputSettings(int enabled, float densityMultiplier, float width)
{
    try {
        if (enabled != 0 && enabled != 1) {
            return _Fail("Pomade_SetOutputSettings: enabled must be 0 or 1");
        }
        usdGenPomade::PomadeModel::OutputSettings settings =
            _Impl()->model.GetOutputSettings();
        settings.enabled = enabled != 0;
        settings.densityMultiplier = densityMultiplier;
        settings.width = width;
        if (!_Impl()->model.SetOutputSettings(settings)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetOutputSettings: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetOutputSettings(int *outEnabled, float *outDensityMultiplier,
    float *outWidth) const
{
    try {
        if (!outEnabled || !outDensityMultiplier || !outWidth) {
            return _Fail("Pomade_GetOutputSettings: null argument");
        }
        usdGenPomade::PomadeModel::OutputSettings const settings =
            _Impl()->model.GetOutputSettings();
        *outEnabled = settings.enabled ? 1 : 0;
        *outDensityMultiplier = settings.densityMultiplier;
        *outWidth = settings.width;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetOutputSettings: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetPreviewFraction(float fraction)
{
    try {
        if (!_Impl()->model.SetPreviewFraction(fraction)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetPreviewFraction: unknown exception");
    }
}

float
PomadeApi::GetPreviewFraction() const
{
    try {
        return _Impl()->model.GetPreviewFraction();
    } catch (...) {
        return 0.0f;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetFreezeRoots(int on)
{
    try {
        _Impl()->model.SetFreezeRoots(on != 0);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetFreezeRoots: unknown exception");
    }
}

int
PomadeApi::GetFreezeRoots() const
{
    try {
        return _Impl()->model.GetFreezeRoots() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::RefillGuides(float fraction)
{
    try {
        if (!_Impl()->model.RefillGuides(fraction)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_RefillGuides: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GenerateGuides(float fraction)
{
    try {
        if (!_Impl()->model.GenerateGuides(fraction)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    }
}

usdGen::UsdGenStatus
PomadeApi::ClearGeneratedCurves()
{
    try {
        return _Impl()->model.ClearGeneratedCurves() ? usdGen::UsdGenStatus() : _Silent();
    } catch (std::exception const &e) {
        return _Fail(e.what());
    }
}

usdGen::UsdGenStatus
PomadeApi::SetGeneratedCurvesVisible(int visible)
{
    return _Impl()->model.SetGeneratedCurvesVisible(visible != 0) ? usdGen::UsdGenStatus() : _Silent();
}

usdGen::UsdGenStatus
PomadeApi::GetGeneratedCurvesVisible(int *outVisible) const
{
    if (!outVisible) {
        return _Fail("Pomade_GetGeneratedCurvesVisible: null argument");
    }
    *outVisible = _Impl()->model.GetGeneratedCurvesVisible() ? 1 : 0;
    return {};
}

usdGen::UsdGenStatus
PomadeApi::GetGuideCounts(int *outGuides, int *outCv) const
{
    try {
        usdGenPomade::PomadeModel::GuidePreview preview =
            _Impl()->model.GetGuidePreview();
        if (outGuides) {
            *outGuides = preview.guideCount;
        }
        if (outCv) {
            *outCv = preview.cvCount;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetGuideCounts: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadRefillDrops(int *out, int outCap, int *outCount) const
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadRefillDrops: null context or count");
        }
        std::vector<std::pair<int, std::string>> const drops =
            _Impl()->model.RefillDrops();
        *outCount = int(drops.size());
        if (out && outCap >= *outCount) {
            for (size_t i = 0; i < drops.size(); ++i) {
                out[i] = drops[i].first;
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadRefillDrops: unknown exception");
    }
}

const char *
PomadeApi::GetRefillDropReason(int index) const
{
    // A copy per thread: the model's list is replaced by the next refill,
    // possibly on another thread, while the caller still reads this one.
    static thread_local std::string reason;
    try {
        reason.clear();
        if (index >= 0) {
            std::vector<std::pair<int, std::string>> const drops =
                _Impl()->model.RefillDrops();
            if (size_t(index) < drops.size()) {
                reason = drops[size_t(index)].second;
            }
        }
        return reason.c_str();
    } catch (...) {
        return "";
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadGuidePreview(float *outXYZ, int xyzLen, int *outCounts,
    int countsLen, int *outGuideCount)
{
    try {
        if (!outGuideCount) {
            return _Fail("Pomade_ReadGuidePreview: null argument");
        }
        usdGenPomade::PomadeModel::GuidePreview preview =
            _Impl()->model.GetGuidePreview();
        *outGuideCount = preview.guideCount;
        if (outXYZ) {
            if (xyzLen < int(preview.points.size())) {
                return _Fail("Pomade_ReadGuidePreview: points too small");
            }
            for (size_t i = 0; i < preview.points.size(); ++i) {
                outXYZ[i] = preview.points[i];
            }
        }
        if (outCounts) {
            if (countsLen < int(preview.counts.size())) {
                return _Fail("Pomade_ReadGuidePreview: counts too small");
            }
            for (size_t i = 0; i < preview.counts.size(); ++i) {
                outCounts[i] = preview.counts[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadGuidePreview: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadGuideRoots(int *outFaceIds, float *outXYZ, float *outRU,
    int maxRoots, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadGuideRoots: null argument");
        }
        // Snapshot the roots under the model's mutex (GetRoots is
        // UI-thread-only by convention; the vector copy is the snapshot).
        std::vector<usdGenPomade::PomadeGuideRoot> roots =
            _Impl()->model.GetRoots();
        *outCount = int(roots.size());
        if ((outFaceIds || outXYZ || outRU) && maxRoots < int(roots.size())) {
            return _Fail("Pomade_ReadGuideRoots: output too small");
        }
        for (size_t i = 0; i < roots.size(); ++i) {
            if (outFaceIds) {
                outFaceIds[i] = roots[i].faceId;
            }
            if (outXYZ) {
                outXYZ[i * 3 + 0] = roots[i].px;
                outXYZ[i * 3 + 1] = roots[i].py;
                outXYZ[i * 3 + 2] = roots[i].pz;
            }
            if (outRU) {
                outRU[i * 2 + 0] = roots[i].ru;
                outRU[i * 2 + 1] = roots[i].rv;
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadGuideRoots: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::Pick(float const viewProj[16], int w, int h, float x, float y,
    float radiusPx, unsigned int kindMask, int *outHit, unsigned int *outKind,
    int *outIndex, int *outSubIndex, float *outDistPx, float *outDepth)
{
    try {
        if (!viewProj || !outHit) {
            return _Fail("Pomade_Pick: null argument");
        }
        usdGenPomade::PomadePickHit hit = _Impl()->model.Pick(
            viewProj, w, h, x, y, radiusPx, uint32_t(kindMask));
        *outHit = hit.hit ? 1 : 0;
        if (!hit.hit) {
            return {};
        }
        if (outKind) {
            *outKind = hit.kind;
        }
        if (outIndex) {
            *outIndex = hit.index;
        }
        if (outSubIndex) {
            *outSubIndex = hit.subIndex;
        }
        if (outDistPx) {
            *outDistPx = hit.distPx;
        }
        if (outDepth) {
            *outDepth = hit.depth;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Pick: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeCommitterApi::CommitterSetScalpPath(const char *scalpPath)
{
    try {
        if (!scalpPath || !*scalpPath) {
            _Impl()->committer->SetScalpPath(SdfPath());
        } else {
            SdfPath const path(scalpPath);
            if (!path.IsAbsolutePath()) {
                return _Fail("Pomade_CommitterSetScalpPath: path must be absolute");
            }
            _Impl()->committer->SetScalpPath(path);
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CommitterSetScalpPath: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeCommitterApi::CommitterSetScalpTarget(const char *scalpPath,
    const char *meshPath)
{
    try {
        if (!scalpPath || !*scalpPath) {
            _Impl()->committer->SetScalpPath(SdfPath());
            return {};
        }
        SdfPath const path(scalpPath);
        SdfPath const mesh =
            (meshPath && *meshPath) ? SdfPath(meshPath) : SdfPath();
        if (!path.IsAbsolutePath() ||
            (!mesh.IsEmpty() && !mesh.IsAbsolutePath())) {
            return _Fail("Pomade_CommitterSetScalpTarget: paths must be absolute");
        }
        // A face GeomSubset is a namespace child of its Mesh (plan/02
        // §2.20 rule 1); anything else would put the rest binding on a
        // prim that does not carry the subset's geometry.
        if (!mesh.IsEmpty() && mesh != path && path.GetParentPath() != mesh) {
            return _Fail(("Pomade_CommitterSetScalpTarget: " + mesh.GetString() +
                       " is not the parent of the subset " + path.GetString())
                          .c_str());
        }
        _Impl()->committer->SetScalpPath(path, mesh);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CommitterSetScalpTarget: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeBakeApi::BakeSetOptions(int resOverride, int levelCount)
{
    try {
        if (levelCount < 1) {
            return _Fail("Pomade_BakeSetOptions: levelCount must be >= 1");
        }
        if (!_Impl()->model->SetOutputPtexResolution(resOverride)) {
            return _Fail(_Impl()->model->GetDiagnostic());
        }
        _Impl()->resOverride = resOverride;
        _Impl()->levelCount = levelCount;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BakeSetOptions: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeBakeApi::BakeEnqueue()
{
    try {
        PomadeBakeContextImpl *impl = _Impl();
        if (!impl->model->HasScalp()) {
            return _Fail("Pomade_BakeEnqueue: no scalp bound");
        }
        usdGenPomade::PomadeBakeInput input;
        input.scalp = impl->model->GetScalp();
        input.graph = impl->model->GetGraph();
        input.levelCount = impl->levelCount;
        input.resOverride = impl->resOverride;
        input.outDir = impl->outDir;
        input.baseName = impl->baseName;
        impl->worker->Enqueue(impl->model->GetMapVersion(), std::move(input));
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BakeEnqueue: unknown exception");
    }
}

int
PomadeBakeApi::BakeTakeCompleted(unsigned long long *outVersion, char *outPath,
    int pathLen)
{
    try {
        uint64_t version = 0;
        std::string path;
        if (!_Impl()->worker->TakeCompleted(&version, &path)) {
            return 0;
        }
        if (outVersion) {
            *outVersion = version;
        }
        if (outPath && pathLen > 0) {
            std::strncpy(outPath, path.c_str(), size_t(pathLen) - 1);
            outPath[pathLen - 1] = '\0';
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeBakeApi::BakeSwap(unsigned long long mapVersion,
    const char *liveIdentifier, const char *regionMapPath, const char *file)
{
    try {
        if (!liveIdentifier || !regionMapPath || !file) {
            return _Fail("Pomade_BakeSwap: null argument");
        }
        SdfLayerHandle live = SdfLayer::Find(std::string(liveIdentifier));
        if (!live) {
            return _Fail("Pomade_BakeSwap: unknown live layer");
        }
        std::string err;
        if (!usdGenPomade::PomadeBakeSwapMapFile(
                live, SdfPath(regionMapPath), file, &err)) {
            return _Fail(err.c_str());
        }
        _Impl()->model->NoteBakedMapFile(uint64_t(mapVersion), file);
        _Impl()->worker->NoteSwapped(uint64_t(mapVersion), file);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BakeSwap: unknown exception");
    }
}

unsigned long long
PomadeBakeApi::BakePendingVersion() const
{
    try {
        return _Impl()->worker->PendingVersion();
    } catch (...) {
        return 0;
    }
}

unsigned long long
PomadeBakeApi::BakeCompletedVersion() const
{
    try {
        return _Impl()->worker->CompletedVersion();
    } catch (...) {
        return 0;
    }
}

// -- P4: hierarchy + sculpt -----------------------------------------------

usdGen::UsdGenStatus
PomadeApi::SubdivideTube(int tubeId, int count, const char *splitMode, int seed,
    int *outIds, int outCap, int *outCount)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_SubdivideTube: null context or count");
        }
        std::vector<int> kids;
        if (!_Impl()->model.SubdivideTube(tubeId, count, splitMode, seed,
                                             &kids)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        *outCount = int(kids.size());
        if (outIds && outCap >= *outCount) {
            for (size_t i = 0; i < kids.size(); ++i) {
                outIds[i] = kids[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SubdivideTube: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MergeChildren(int tubeId)
{
    try {
        if (!_Impl()->model.MergeChildren(tubeId)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MergeChildren: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MergeSelected(int const *tubeIds, int idCount, int *outKept)
{
    try {
        if (!outKept) {
            return _Fail("Pomade_MergeSelected: null context or output");
        }
        if (!tubeIds || idCount <= 0) {
            return _Fail("Pomade_MergeSelected: want tube ids");
        }
        auto ids = std::vector<int>(size_t(idCount), 0);
        for (int i = 0; i < idCount; ++i) {
            ids[size_t(i)] = tubeIds[i];
        }
        if (!_Impl()->model.MergeSelected(ids, outKept)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MergeSelected: unknown exception");
    }
}

int
PomadeApi::GetTubeCount() const
{
    try {
        return _Impl()->model.GetTubeCount();
    } catch (...) {
        return 0;
    }
}

int
PomadeApi::GetTubeLevel(int tubeId) const
{
    try {
        return _Impl()->model.GetTubeLevel(tubeId);
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetTubeChildren(int tubeId, int *outIds, int outCap,
    int *outCount) const
{
    try {
        if (!outCount) {
            return _Fail("Pomade_GetTubeChildren: null context or count");
        }
        std::vector<int> kids = _Impl()->model.GetTubeChildren(tubeId);
        *outCount = int(kids.size());
        if (outIds && outCap >= *outCount) {
            for (size_t i = 0; i < kids.size(); ++i) {
                outIds[i] = kids[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetTubeChildren: unknown exception");
    }
}

int
PomadeApi::GetTubeCenterCount(int tubeId) const
{
    try {
        return _Impl()->model.GetTubeCenterCount(tubeId);
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetTubeCenterCV(int tubeId, int cv, float *outXYZ) const
{
    try {
        if (!outXYZ) {
            return _Fail("Pomade_GetTubeCenterCV: null context or output");
        }
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (!_Impl()->model.GetTubeCenterCV(tubeId, cv, &x, &y, &z)) {
            return _Fail("Pomade_GetTubeCenterCV: unknown tube or CV");
        }
        outXYZ[0] = x;
        outXYZ[1] = y;
        outXYZ[2] = z;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetTubeCenterCV: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetTubeCenterHandle(int tubeId, int cv, float *outXYZ) const
{
    try {
        if (!outXYZ) {
            return _Fail("Pomade_GetTubeCenterHandle: null context or output");
        }
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (!_Impl()->model.GetTubeCenterHandle(tubeId, cv, &x, &y, &z)) {
            return _Fail("Pomade_GetTubeCenterHandle: unknown tube, CV or "
                      "malformed section");
        }
        outXYZ[0] = x;
        outXYZ[1] = y;
        outXYZ[2] = z;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetTubeCenterHandle: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MoveTubeCenterCV(int tubeId, int cv, float dx, float dy, float dz)
{
    try {
        if (!_Impl()->model.MoveTubeCenterCV(tubeId, cv, dx, dy, dz)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MoveTubeCenterCV: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::TranslateTube(int tubeId, float dx, float dy, float dz)
{
    try {
        if (!_Impl()->model.TranslateTube(tubeId, dx, dy, dz)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_TranslateTube: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadTubeDeltas(int tubeId, float *out, int outCap,
    int *outCount) const
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadTubeDeltas: null context or count");
        }
        std::vector<float> flat = _Impl()->model.ReadTubeDeltas(tubeId);
        *outCount = int(flat.size());
        if (out && outCap >= *outCount) {
            for (size_t i = 0; i < flat.size(); ++i) {
                out[i] = flat[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadTubeDeltas: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetLockParents(int tubeId, int on)
{
    try {
        _Impl()->model.SetTubeLockParents(tubeId, on != 0);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetLockParents: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetLockChildren(int tubeId, int on)
{
    try {
        _Impl()->model.SetTubeLockChildren(tubeId, on != 0);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetLockChildren: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GroupTubes(int const *tubeIds, int idCount, int makeTransient,
    int *outParent)
{
    try {
        if (!outParent) {
            return _Fail("Pomade_GroupTubes: null context or output");
        }
        if (!tubeIds || idCount <= 0) {
            return _Fail("Pomade_GroupTubes: want tube ids");
        }
        auto ids = std::vector<int>(size_t(idCount), 0);
        for (int i = 0; i < idCount; ++i) {
            ids[size_t(i)] = tubeIds[i];
        }
        if (!_Impl()->model.GroupTubes(ids, makeTransient != 0,
                                          outParent)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GroupTubes: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::MakePersistent(int tubeId)
{
    try {
        if (!_Impl()->model.MakeTubePersistent(tubeId)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_MakePersistent: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SculptStroke(int tubeId, const char *brush, int const *cvIds,
    float const *deltas, int cvCount, int preserveLength, int mirrorX)
{
    try {
        if (!_Impl()->model.SculptStroke(tubeId, brush, cvIds, deltas,
                                            cvCount, preserveLength != 0,
                                            mirrorX != 0)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SculptStroke: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadSmoothnessScores(float *out, int outCap, int *outCount) const
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadSmoothnessScores: null context or count");
        }
        std::vector<float> scores = _Impl()->model.SmoothnessScores();
        *outCount = int(scores.size());
        if (out && outCap >= *outCount) {
            for (size_t i = 0; i < scores.size(); ++i) {
                out[i] = scores[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadSmoothnessScores: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::CheckRootIntersections()
{
    try {
        if (!_Impl()->model.CheckRootIntersections()) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CheckRootIntersections: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadIntersectedTubes(int *out, int outCap, int *outCount) const
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadIntersectedTubes: null context or count");
        }
        std::vector<int> ids = _Impl()->model.IntersectedTubes();
        *outCount = int(ids.size());
        if (out && outCap >= *outCount) {
            for (size_t i = 0; i < ids.size(); ++i) {
                out[i] = ids[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadIntersectedTubes: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadTubeIds(int *out, int outCap, int *outCount) const
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadTubeIds: null context or count");
        }
        std::vector<int> ids = _Impl()->model.TubeIds();
        *outCount = int(ids.size());
        if (out && outCap >= *outCount) {
            for (size_t i = 0; i < ids.size(); ++i) {
                out[i] = ids[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadTubeIds: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadL1TubeIds(int *out, int outCap, int *outCount) const
{
    try {
        if (!outCount) {
            return _Fail("Pomade_ReadL1TubeIds: null context or count");
        }
        std::vector<int> ids = _Impl()->model.L1TubeIds();
        *outCount = int(ids.size());
        if (out && outCap >= *outCount) {
            for (size_t i = 0; i < ids.size(); ++i) {
                out[i] = ids[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadL1TubeIds: unknown exception");
    }
}

int
PomadeApi::TubeForRegion(int regionId) const
{
    try {
        return _Impl()->model.TubeForRegion(regionId);
    } catch (...) {
        return -1;
    }
}

int
PomadeApi::RegionForTube(int tubeId) const
{
    try {
        return _Impl()->model.RegionForTube(tubeId);
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::SyncRegionTubes(int *outRebuilt, int *outRemoved)
{
    try {
        std::vector<int> rebuilt, removed;
        if (!_Impl()->model.SyncRegionTubes(&rebuilt, &removed)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        if (outRebuilt) {
            *outRebuilt = int(rebuilt.size());
        }
        if (outRemoved) {
            *outRemoved = int(removed.size());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SyncRegionTubes: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ImportLockedTube(int parentId, float const *cx, float const *cy,
    float const *cz, int nCv, float const *secT, float const *secU,
    float const *secV, int nSec, int ringVerts, int *outTubeId)
{
    try {
        if (!_Impl()->model.ImportLockedTube(
                parentId, cx, cy, cz, nCv, secT, secU, secV, nSec, ringVerts,
                outTubeId)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ImportLockedTube: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ImportSweptMesh(int parentId, float const *points, int ringCount,
    int ringVerts, int *outTubeId)
{
    try {
        if (!_Impl()->model.ImportSweptMesh(parentId, points, ringCount,
                                               ringVerts, outTubeId)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ImportSweptMesh: unknown exception");
    }
}

int
PomadeApi::GetTubeSectionCount(int tubeId) const
{
    try {
        return _Impl()->model.GetTubeSectionCount(tubeId);
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetTubeSection(int tubeId, int ring, float *outT, float *outUV,
    int uvLen, int *outCount, float *outScale, float *outTwist)
{
    try {
        if (!outCount) {
            return _Fail("Pomade_GetTubeSection: null argument");
        }
        usdGenPomade::PomadeTubeSection section;
        if (!_Impl()->model.GetTubeSection(tubeId, ring, &section)) {
            return _Fail("Pomade_GetTubeSection: unknown tube or ring");
        }
        *outCount = int(section.u.size());
        if (outT) {
            *outT = section.t;
        }
        if (outScale) {
            *outScale = section.scale;
        }
        if (outTwist) {
            *outTwist = section.twist;
        }
        if (outUV) {
            if (uvLen < int(section.u.size()) * 2) {
                return _Fail("Pomade_GetTubeSection: output too small");
            }
            for (size_t i = 0; i < section.u.size(); ++i) {
                outUV[i * 2 + 0] = section.u[i];
                outUV[i * 2 + 1] = section.v[i];
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetTubeSection: unknown exception");
    }
}

int
PomadeApi::IsTubeImported(int tubeId) const
{
    try {
        return _Impl()->model.IsTubeImported(tubeId) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

/* -- V0 viewport publication (plan/18 §2.1, §2.2) --------------------------- */

int
PomadeApi::GetModelId() const
{
    try {
        return _Impl()->modelId;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::Activate()
{
    try {
        usdGenPomade::PomadeRegistry &registry =
            usdGenPomade::PomadeRegistry::Get();
        if (!registry.SetActive(_Impl()->modelId)) {
            return _Fail("Pomade_Activate: model is not registered");
        }
        /* Publish everything: this is where the test tube goes away and
         * the model's own levels appear. */
        registry.Publish(~0u);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Activate: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::Deactivate()
{
    try {
                usdGenPomade::PomadeRegistry &registry =
            usdGenPomade::PomadeRegistry::Get();
        registry.SetActive(0);
        registry.Publish(~0u);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Deactivate: unknown exception");
    }
}

int
PomadeApi::Publish(unsigned int dirtyMask)
{
    try {
        return usdGenPomade::PomadeRegistry::Get().Publish(
            uint32_t(dirtyMask));
    } catch (std::exception const &e) {
        _SetError(e.what());
        return -1;
    } catch (...) {
        _SetError("Pomade_Publish: unknown exception");
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetRingDisplay(int mode)
{
    try {
        if (!_Impl()->model.SetRingDisplay(mode)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetRingDisplay: unknown exception");
    }
}

int
PomadeApi::GetRingDisplay() const
{
    try {
        return _Impl()->model.GetRingDisplay();
    } catch (...) {
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetAmplifiedHair(int show)
{
    try {
        if (!_Impl()->model.SetAmplifiedHair(show != 0)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetAmplifiedHair: unknown exception");
    }
}

int
PomadeApi::GetAmplifiedHair() const
{
    try {
        return (_Impl()->model.GetAmplifiedHair()) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetLevelDisplay(int level, int visible, int xray)
{
    try {
        if (!_Impl()->model.SetLevelDisplay(level, visible != 0,
                                               xray != 0)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetLevelDisplay: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetLevelDisplay(int level, int *outVisible, int *outXray) const
{
    try {
        usdGenPomade::PomadeModel::LevelDisplay const display =
            _Impl()->model.GetLevelDisplay(level);
        if (outVisible) {
            *outVisible = display.visible ? 1 : 0;
        }
        if (outXray) {
            *outXray = display.xray ? 1 : 0;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetLevelDisplay: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetFocusLevel(int level)
{
    try {
        if (!_Impl()->model.SetFocusLevel(level)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetFocusLevel: unknown exception");
    }
}

int
PomadeApi::GetFocusLevel() const
{
    try {
        return _Impl()->model.GetFocusLevel();
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetActiveCutEnabled(int enabled)
{
    try {
        if (!_Impl()->model.SetActiveCutEnabled(enabled != 0)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetActiveCutEnabled: unknown exception");
    }
}

int
PomadeApi::GetActiveCutEnabled() const
{
    try {
        return _Impl()->model.GetActiveCutEnabled() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetTubeExpanded(int tubeId, int expanded)
{
    try {
        if (!_Impl()->model.SetTubeExpanded(tubeId, expanded != 0)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetTubeExpanded: unknown exception");
    }
}

int
PomadeApi::GetTubeExpanded(int tubeId) const
{
    try {
        return _Impl()->model.GetTubeExpanded(tubeId) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int
PomadeApi::IsTubeVisible(int tubeId) const
{
    try {
        return _Impl()->model.IsTubeVisibleInActiveCut(tubeId) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::SetDisplayScale(float worldPerPixel)
{
    try {
        if (!_Impl()->model.SetDisplayScale(worldPerPixel)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetDisplayScale: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetDisplayScale(float *outWorldPerPixel) const
{
    try {
        if (!outWorldPerPixel) {
            return _Fail("Pomade_GetDisplayScale: null argument");
        }
        *outWorldPerPixel = _Impl()->model.GetDisplayScale();
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetDisplayScale: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetDisplayPolicy(char const *mode, char const *subMode,
    int focusLevel)
{
    try {
        int const displayMode =
            usdGenPomade::PomadeDisplayModeFromNames(mode, subMode);
        if (displayMode < 0) {
            return _Fail("Pomade_SetDisplayPolicy: unknown mode");
        }
        usdGenPomade::PomadeModel &model = _Impl()->model;
        int const maxLevel = std::max(1, model.GetMaxTubeLevel());
        for (int level = 1; level <= maxLevel; ++level) {
            usdGenPomade::PomadeModel::LevelDisplay const draw =
                usdGenPomade::PomadePolicyLevelDisplay(displayMode, level,
                                                     focusLevel);
            if (!model.SetLevelDraw(level, draw)) {
                return _Fail(model.GetDiagnostic());
            }
        }
        if (!model.SetRingDisplay(
                usdGenPomade::PomadePolicyRingDisplay(displayMode))) {
            return _Fail(model.GetDiagnostic());
        }
        if (!model.SetFocusLevel(std::max(0, focusLevel))) {
            return _Fail(model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetDisplayPolicy: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetLevelDraw(int level, float *outXrayOpacity, int *outCenters) const
{
    try {
        usdGenPomade::PomadeModel::LevelDisplay const draw =
            _Impl()->model.GetLevelDisplay(level);
        if (outXrayOpacity) {
            *outXrayOpacity = draw.xray ? draw.xrayOpacity : 0.0f;
        }
        if (outCenters) {
            *outCenters = draw.centers ? 1 : 0;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetLevelDraw: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetGroomPath(char const *path)
{
    try {
        if (!_Impl()->model.SetGroomPath(path ? std::string(path)
                                                 : std::string())) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetGroomPath: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetGroomPath(char *out, int cap) const
{
    try {
        if (!out || cap <= 0) {
            return _Fail("Pomade_GetGroomPath: null argument");
        }
        std::string const path = _Impl()->model.GetGroomPath();
        if (int(path.size()) + 1 > cap) {
            return _Fail("Pomade_GetGroomPath: output too small");
        }
        std::memcpy(out, path.c_str(), path.size() + 1);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetGroomPath: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetPublishedLevelInfo(int level, int *outFaceCount,
    int *outPointCount, int *outTubeCount) const
{
    try {
        if (!usdGenPomade::PomadeRegistry::Get().QueryPublishedLevel(
                level, outFaceCount, outPointCount, outTubeCount)) {
            return _Fail("Pomade_GetPublishedLevelInfo: no attached scene index "
                      "publishes that level");
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetPublishedLevelInfo: unknown exception");
    }
}

/* -- V1: selection, overlays, gestures (plan/18 §2.3-§2.5) --------------- */

usdGen::UsdGenStatus
PomadeApi::SelectClear(unsigned int kindMask)
{
    try {
        _Impl()->model.SelectionClear(kindMask);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SelectClear: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SelectSet(unsigned int kind, const int *ids, const int *subIds,
    const int *subSubIds, int n)
{
    try {
        return _ApplySelect(_Impl(), usdGenPomade::PomadeSelect_Set, kind, ids,
                            subIds, subSubIds, n,
                            "Pomade_SelectSet: null context or bad kind");
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SelectSet: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SelectAdd(unsigned int kind, const int *ids, const int *subIds,
    const int *subSubIds, int n)
{
    try {
        return _ApplySelect(_Impl(), usdGenPomade::PomadeSelect_Add, kind, ids,
                            subIds, subSubIds, n,
                            "Pomade_SelectAdd: null context or bad kind");
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SelectAdd: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SelectToggle(unsigned int kind, const int *ids, const int *subIds,
    const int *subSubIds, int n)
{
    try {
        return _ApplySelect(_Impl(), usdGenPomade::PomadeSelect_Toggle, kind, ids,
                            subIds, subSubIds, n,
                            "Pomade_SelectToggle: null context or bad kind");
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SelectToggle: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SelectRect(const float *viewProj, int w, int h, float x0, float y0,
    float x1, float y1, unsigned int kindMask, int mode)
{
    try {
        if (!viewProj) {
            return _Fail("Pomade_SelectRect: null argument");
        }
        if (!_Impl()->model.SelectRect(viewProj, w, h, x0, y0, x1, y1,
                                          kindMask, _SelectModeFrom(mode))) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SelectRect: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SelectPolygon(const float *viewProj, int w, int h, const float *xy,
    int n, unsigned int kindMask, int mode)
{
    try {
        if (!viewProj || !xy) {
            return _Fail("Pomade_SelectPolygon: null argument");
        }
        if (!_Impl()->model.SelectPolygon(viewProj, w, h, xy, n, kindMask,
                                             _SelectModeFrom(mode))) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SelectPolygon: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetHover(unsigned int kind, int id, int subId, int subSubId)
{
    try {
        usdGenPomade::PomadeSelectionItem item;
        if (kind) {
            if ((kind & ~uint32_t(usdGenPomade::PomadeSelect_All)) ||
                (kind & (kind - 1)) != 0) {
                return _Fail("Pomade_SetHover: hover takes exactly one kind");
            }
            item.kind = kind;
            item.id = id;
            item.subId = subId;
            item.subSubId = subSubId;
        }
        _Impl()->model.SelectionSetHover(item);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetHover: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetHover(unsigned int *outKind, int *outId, int *outSubId,
    int *outSubSubId) const
{
    try {
        usdGenPomade::PomadeSelectionItem const item =
            _Impl()->model.SelectionHover();
        if (outKind) {
            *outKind = item.kind;
        }
        if (outId) {
            *outId = item.id;
        }
        if (outSubId) {
            *outSubId = item.subId;
        }
        if (outSubSubId) {
            *outSubSubId = item.subSubId;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetHover: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::ReadSelection(unsigned int kind, int *outIds, int *outSubIds,
    int *outSubSubIds, int cap, int *outCount) const
{
    try {
        std::vector<usdGenPomade::PomadeSelectionItem> const items =
            _Impl()->model.SelectionItems(kind);
        if (outCount) {
            *outCount = int(items.size());
        }
        bool const wantsArrays = outIds || outSubIds || outSubSubIds;
        if (!wantsArrays) {
            return {};  /* sizing call */
        }
        if (cap < int(items.size())) {
            return _Fail("Pomade_ReadSelection: buffer too small");
        }
        for (size_t i = 0; i < items.size(); ++i) {
            if (outIds) {
                outIds[i] = items[i].id;
            }
            if (outSubIds) {
                outSubIds[i] = items[i].subId;
            }
            if (outSubSubIds) {
                outSubSubIds[i] = items[i].subSubId;
            }
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_ReadSelection: unknown exception");
    }
}

int
PomadeApi::GetSelectionCount(unsigned int kindMask) const
{
    try {
        return int(_Impl()->model.SelectionCount(kindMask));
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetSelectionBounds(float *outMin, float *outMax) const
{
    try {
        if (!outMin || !outMax) {
            return _Fail("Pomade_GetSelectionBounds: null argument");
        }
        if (!_Impl()->model.SelectionBounds(outMin, outMax)) {
            return _Fail("Pomade_GetSelectionBounds: nothing selected has a "
                      "position");
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetSelectionBounds: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::PickItem(const float *viewProj, int w, int h, float x, float y,
    float radiusPx, unsigned int kindMask, int *outHit, unsigned int *outKind,
    int *outId, int *outSubId, int *outSubSubId)
{
    try {
        if (!viewProj || !outHit) {
            return _Fail("Pomade_PickItem: null argument");
        }
        usdGenPomade::PomadePickHit const hit = _Impl()->model.PickItem(
            viewProj, w, h, x, y, radiusPx, uint32_t(kindMask));
        usdGenPomade::PomadeSelectionItem const item =
            _Impl()->model.SelectionItemFromHit(hit);
        *outHit = (hit.hit && item.kind) ? 1 : 0;
        if (!*outHit) {
            return {};
        }
        if (outKind) {
            *outKind = item.kind;
        }
        if (outId) {
            *outId = item.id;
        }
        if (outSubId) {
            *outSubId = item.subId;
        }
        if (outSubSubId) {
            *outSubSubId = item.subSubId;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_PickItem: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetGizmo(int kind, const float *origin, const float *frame,
    float sizeWorld, int activeHandle)
{
    return SetGizmoEx(kind, origin, frame, sizeWorld,
                            activeHandle, usdGenPomade::PomadeGizmoAllHandles);
}

usdGen::UsdGenStatus
PomadeApi::SetGizmoEx(int kind, const float *origin, const float *frame,
    float sizeWorld, int activeHandle, unsigned int allowedMask)
{
    try {
        usdGenPomade::PomadeGizmoRecord record;
        record.kind = kind;
        record.allowedMask = allowedMask;
        if (origin) {
            for (int i = 0; i < 3; ++i) {
                record.origin[i] = origin[i];
            }
        }
        if (frame) {
            for (int i = 0; i < 9; ++i) {
                record.frame[i] = frame[i];
            }
        }
        record.sizeWorld = sizeWorld;
        record.activeHandle = activeHandle;
        if (!_Impl()->model.SetGizmo(record)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetGizmo: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetGizmo(int *outKind, float *outOrigin, float *outFrame,
    float *outSizeWorld, int *outActiveHandle) const
{
    try {
        usdGenPomade::PomadeGizmoRecord const record =
            _Impl()->model.GetGizmo();
        if (outKind) {
            *outKind = record.kind;
        }
        if (outOrigin) {
            for (int i = 0; i < 3; ++i) {
                outOrigin[i] = record.origin[i];
            }
        }
        if (outFrame) {
            for (int i = 0; i < 9; ++i) {
                outFrame[i] = record.frame[i];
            }
        }
        if (outSizeWorld) {
            *outSizeWorld = record.sizeWorld;
        }
        if (outActiveHandle) {
            *outActiveHandle = record.activeHandle;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetGizmo: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetGizmoAllowedMask(unsigned int *outMask) const
{
    try {
        if (!outMask) {
            return _Fail("Pomade_GetGizmoAllowedMask: null argument");
        }
        *outMask = _Impl()->model.GetGizmo().allowedMask;
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetGizmoAllowedMask: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SetBrushRing(const float *center, const float *normal,
    float radiusWorld)
{
    try {
        usdGenPomade::PomadeBrushRingRecord record;
        record.active = radiusWorld > 0.0f;
        if (center) {
            for (int i = 0; i < 3; ++i) {
                record.center[i] = center[i];
            }
        }
        if (normal) {
            for (int i = 0; i < 3; ++i) {
                record.normal[i] = normal[i];
            }
        }
        record.radiusWorld = radiusWorld > 0.0f ? radiusWorld : 0.0f;
        if (!_Impl()->model.SetBrushRing(record)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_SetBrushRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetBrushRing(int *outActive, float *outCenter, float *outNormal,
    float *outRadius) const
{
    try {
        usdGenPomade::PomadeBrushRingRecord const record =
            _Impl()->model.GetBrushRing();
        if (outActive) {
            *outActive = record.active ? 1 : 0;
        }
        if (outCenter) {
            for (int i = 0; i < 3; ++i) {
                outCenter[i] = record.center[i];
            }
        }
        if (outNormal) {
            for (int i = 0; i < 3; ++i) {
                outNormal[i] = record.normal[i];
            }
        }
        if (outRadius) {
            *outRadius = record.radiusWorld;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetBrushRing: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::BeginGesture(const char *label)
{
    try {
        if (!_Impl()->model.BeginGesture(label)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BeginGesture: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::EndGesture()
{
    try {
        if (!_Impl()->model.EndGesture()) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_EndGesture: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::CancelGesture(unsigned int *outDirty)
{
    try {
        uint32_t dirty = 0;
        if (!_Impl()->model.CancelGesture(&dirty)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        if (outDirty) {
            *outDirty = dirty;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_CancelGesture: unknown exception");
    }
}

int
PomadeApi::GetGestureDepth() const
{
    try {
        return _Impl()->model.GetGestureDepth();
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::Redo(unsigned int *outDirty)
{
    try {
        uint32_t dirty = 0;
        if (!_Impl()->model.Redo(&dirty)) {
            return _Fail(_Impl()->model.GetDiagnostic());
        }
        if (outDirty) {
            *outDirty = dirty;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Redo: unknown exception");
    }
}

int
PomadeApi::GetRedoDepth() const
{
    try {
        return _Impl()->model.GetRedoDepth();
    } catch (...) {
        return 0;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetUndoLabel(int depth, char *out, int cap) const
{
    try {
        if (!out || cap <= 0) {
            return _Fail("Pomade_GetUndoLabel: null argument");
        }
        std::string label;
        if (!_Impl()->model.GetUndoLabel(depth, &label)) {
            return _Fail("Pomade_GetUndoLabel: no step at that depth");
        }
        if (int(label.size()) + 1 > cap) {
            return _Fail("Pomade_GetUndoLabel: buffer too small");
        }
        std::memcpy(out, label.c_str(), label.size() + 1);
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetUndoLabel: unknown exception");
    }
}

}  // namespace usdGenPomade
