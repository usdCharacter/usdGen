// usdGenPomade — the PomadeApi, PomadeCommitterApi and PomadeBakeApi facades
// (P0 model + P1 commit + P2 graph/bake) and the C ABI forwarders over them.
#include "usdGenPomade/pomadeApi.h"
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

// A C handle is the facade object itself.
PomadeApi *_Api(PomadeModelContext *ctx)
{
    return reinterpret_cast<PomadeApi *>(ctx);
}

PomadeApi const *_Api(PomadeModelContext const *ctx)
{
    return reinterpret_cast<PomadeApi const *>(ctx);
}

PomadeCommitterApi *_Api(PomadeCommitterContext *cc)
{
    return reinterpret_cast<PomadeCommitterApi *>(cc);
}

PomadeCommitterApi const *_Api(PomadeCommitterContext const *cc)
{
    return reinterpret_cast<PomadeCommitterApi const *>(cc);
}

PomadeBakeApi *_Api(PomadeBakeContext *bake)
{
    return reinterpret_cast<PomadeBakeApi *>(bake);
}

PomadeBakeApi const *_Api(PomadeBakeContext const *bake)
{
    return reinterpret_cast<PomadeBakeApi const *>(bake);
}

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

// A failure with no message: the C ABI leaves the last error as it was.
usdGen::UsdGenStatus _Silent()
{
    return usdGen::UsdGenStatus::Error(usdGen::UsdGenStatusCode::Failed, {});
}

// Facade status to the C ABI status code and Pomade_GetLastError.
int _Code(usdGen::UsdGenStatus const &status)
{
    if (status.ok()) {
        return POMADE_OK;
    }
    std::string_view const message = status.message();
    if (!message.empty()) {
        _tlError.assign(message.data(), message.size());
    }
    return status.code() == usdGen::UsdGenStatusCode::Unsupported
               ? POMADE_NOT_IMPLEMENTED
               : POMADE_ERROR;
}

int _NullFail(char const *what)
{
    _SetError(what);
    return POMADE_ERROR;
}

template <class R>
R _NullFail(char const *what, R result)
{
    _SetError(what);
    return result;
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

uintptr_t
PomadeApi::CtypesHandle() const noexcept
{
    return reinterpret_cast<uintptr_t>(this);
}

PomadeApi *
PomadeApi::FromCtypesHandle(uintptr_t handle) noexcept
{
    return reinterpret_cast<PomadeApi *>(handle);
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

uintptr_t
PomadeCommitterApi::CtypesHandle() const noexcept
{
    return reinterpret_cast<uintptr_t>(this);
}

PomadeCommitterApi *
PomadeCommitterApi::FromCtypesHandle(uintptr_t handle) noexcept
{
    return reinterpret_cast<PomadeCommitterApi *>(handle);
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

uintptr_t
PomadeBakeApi::CtypesHandle() const noexcept
{
    return reinterpret_cast<uintptr_t>(this);
}

PomadeBakeApi *
PomadeBakeApi::FromCtypesHandle(uintptr_t handle) noexcept
{
    return reinterpret_cast<PomadeBakeApi *>(handle);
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

extern "C" {

int
Pomade_Create(PomadeModelContext **outCtx)
{
    try {
        if (!outCtx) {
            _SetError("Pomade_Create: outCtx is null");
            return POMADE_ERROR;
        }
        *outCtx = reinterpret_cast<PomadeModelContext *>(
            PomadeApi::Create().release());
        if (!*outCtx) {
            _SetError("Pomade_Create: allocation failed");
            return POMADE_ERROR;
        }
        return POMADE_OK;
    } catch (std::exception const &e) {
        _SetError(e.what());
        return POMADE_ERROR;
    } catch (...) {
        _SetError("Pomade_Create: unknown exception");
        return POMADE_ERROR;
    }
}

int
Pomade_Destroy(PomadeModelContext *ctx)
{
    delete _Api(ctx);
    return POMADE_OK;
}

int
Pomade_BuildTestTube(PomadeModelContext *ctx, int rings, int ringVerts,
    float radius, float length)
{
    if (!ctx) {
        return _NullFail("Pomade_BuildTestTube: null context");
    }
    return _Code(_Api(ctx)->BuildTestTube(rings, ringVerts, radius, length));
}

int
Pomade_MoveCenterRing(PomadeModelContext *ctx, int ring, float dx, float dz)
{
    if (!ctx) {
        return _NullFail("Pomade_MoveCenterRing: null context");
    }
    return _Code(_Api(ctx)->MoveCenterRing(ring, dx, dz));
}

unsigned long long
Pomade_GetVersion(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetVersion() : 0;
}

int
Pomade_TakeDirty(PomadeModelContext *ctx)
{
    return ctx ? _Api(ctx)->TakeDirty() : 0;
}

int
Pomade_GetVertexCount(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetVertexCount() : 0;
}

int
Pomade_GetQuadCount(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetQuadCount() : 0;
}

int
Pomade_ReadTubePoints(PomadeModelContext *ctx, float *outXYZ, int xyzLen)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadTubePoints: null argument");
    }
    return _Code(_Api(ctx)->ReadTubePoints(outXYZ, xyzLen));
}

int
Pomade_HasCudaMirror(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->HasCudaMirror() : 0;
}

char const *
Pomade_GetDeviceFallbackReason(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetDeviceFallbackReason() : "";
}

int
Pomade_Undo(PomadeModelContext *ctx, unsigned int *outDirty)
{
    if (!ctx) {
        return _NullFail("Pomade_Undo: null context");
    }
    return _Code(_Api(ctx)->Undo(outDirty));
}

int
Pomade_GetUndoDepth(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetUndoDepth() : 0;
}

unsigned long long
Pomade_GetUndoBytes(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetUndoBytes() : 0;
}

int
Pomade_SetUndoBudget(PomadeModelContext *ctx, int maxDepth,
    unsigned long long maxBytes)
{
    if (!ctx) {
        return _NullFail("Pomade_SetUndoBudget: null context");
    }
    return _Code(_Api(ctx)->SetUndoBudget(maxDepth, maxBytes));
}

int
Pomade_ClearUndo(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_ClearUndo: null context");
    }
    return _Code(_Api(ctx)->ClearUndo());
}

int
Pomade_CommitterCreate(PomadeModelContext *modelCtx, const char *groomPath,
                       const char *descPath, PomadeCommitterContext **outCc)
{
    if (!modelCtx || !outCc) {
        return _NullFail("Pomade_CommitterCreate: null context or out-param");
    }
    std::unique_ptr<PomadeCommitterApi> api;
    int const rc = _Code(PomadeCommitterApi::CommitterCreate(
        *_Api(modelCtx), groomPath, descPath, &api));
    if (rc == POMADE_OK) {
        *outCc = reinterpret_cast<PomadeCommitterContext *>(api.release());
    }
    return rc;
}

int
Pomade_CommitterDestroy(PomadeCommitterContext *cc)
{
    delete _Api(cc);
    return POMADE_OK;
}

int
Pomade_CommitterEnqueue(PomadeCommitterContext *cc, int createOp, int setGuides,
    int setRegion, const char *opPath)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterEnqueue: null committer");
    }
    return _Code(_Api(cc)->CommitterEnqueue(createOp, setGuides, setRegion,
        opPath));
}

int
Pomade_CommitterSwap(PomadeCommitterContext *cc, const char *liveIdentifier,
    int gestureActive)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterSwap: null argument", PomadeCommitter_Error);
    }
    return _Api(cc)->CommitterSwap(liveIdentifier, gestureActive);
}

int
Pomade_CommitterTakeDiagnostic(PomadeCommitterContext *cc, char *out, int cap)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterTakeDiagnostic: null committer", -1);
    }
    return _Api(cc)->CommitterTakeDiagnostic(out, cap);
}

unsigned long long
Pomade_CommitterFailedVersion(PomadeCommitterContext const *cc)
{
    return cc ? _Api(cc)->CommitterFailedVersion() : 0;
}

unsigned long long
Pomade_CommitterCommittedVersion(PomadeCommitterContext const *cc)
{
    return cc ? _Api(cc)->CommitterCommittedVersion() : 0;
}

unsigned long long
Pomade_CommitterPendingVersion(PomadeCommitterContext const *cc)
{
    return cc ? _Api(cc)->CommitterPendingVersion() : 0;
}

double
Pomade_CommitterLastSwapMs(PomadeCommitterContext const *cc)
{
    return cc ? _Api(cc)->CommitterLastSwapMs() : 0.0;
}

int
Pomade_CommitterPartialMode(PomadeCommitterContext const *cc)
{
    return cc ? _Api(cc)->CommitterPartialMode() : 0;
}

int
Pomade_CommitterCancelCooks(PomadeCommitterContext *cc)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterCancelCooks: null committer", -1);
    }
    return _Api(cc)->CommitterCancelCooks();
}

int
Pomade_CommitterSetSwapBudgetMs(PomadeCommitterContext *cc, double ms)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterSetSwapBudgetMs: null committer");
    }
    return _Code(_Api(cc)->CommitterSetSwapBudgetMs(ms));
}

int
Pomade_CommitterDetach(PomadeCommitterContext *cc)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterDetach: null committer");
    }
    return _Code(_Api(cc)->CommitterDetach());
}

int
Pomade_CommitterReattach(PomadeCommitterContext *cc)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterReattach: null committer");
    }
    return _Code(_Api(cc)->CommitterReattach());
}

int
Pomade_BindScalp(PomadeModelContext *ctx, float const *points, int pointFloats,
    int const *faceVertexCounts, int faceCount, int const *faceVertexIndices,
    int indexCount)
{
    if (!ctx) {
        return _NullFail("Pomade_BindScalp: null or empty scalp input");
    }
    return _Code(_Api(ctx)->BindScalp(points, pointFloats, faceVertexCounts,
        faceCount, faceVertexIndices, indexCount));
}

int
Pomade_BindScalpSubset(PomadeModelContext *ctx, float const *points,
    int pointFloats, int const *faceVertexCounts, int faceCount,
    int const *faceVertexIndices, int indexCount, int const *activeFaces,
    int activeCount)
{
    if (!ctx) {
        return _NullFail("Pomade_BindScalpSubset: null or empty scalp input");
    }
    return _Code(_Api(ctx)->BindScalpSubset(points, pointFloats,
        faceVertexCounts, faceCount, faceVertexIndices, indexCount, activeFaces,
        activeCount));
}

int
Pomade_ReadScalpFaceActive(PomadeModelContext *ctx, int *out, int maxOut,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadScalpFaceActive: null argument");
    }
    return _Code(_Api(ctx)->ReadScalpFaceActive(out, maxOut, outCount));
}

int
Pomade_HasScalp(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->HasScalp() : 0;
}

int
Pomade_Raycast(PomadeModelContext *ctx, float const origin[3],
    float const dir[3], int *outHit, int *outFace, float outUV[2],
    float outP[3], float outN[3])
{
    if (!ctx) {
        return _NullFail("Pomade_Raycast: null argument");
    }
    return _Code(_Api(ctx)->Raycast(origin, dir, outHit, outFace, outUV, outP,
        outN));
}

int
Pomade_ClosestPoint(PomadeModelContext *ctx, float const p[3], int *outHit,
    int *outFace, float outUV[2], float outP[3], float outN[3])
{
    if (!ctx) {
        return _NullFail("Pomade_ClosestPoint: null argument");
    }
    return _Code(_Api(ctx)->ClosestPoint(p, outHit, outFace, outUV, outP,
        outN));
}

int
Pomade_GraphAddNode(PomadeModelContext *ctx, int faceId, float u, float v,
    int *outId)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphAddNode: null argument");
    }
    return _Code(_Api(ctx)->GraphAddNode(faceId, u, v, outId));
}

int
Pomade_GraphCreateRegion(PomadeModelContext *ctx, int const *nodeIds,
    int const *faceIds, float const *uvs, int count, int *outRegionId)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphCreateRegion: invalid argument");
    }
    return _Code(_Api(ctx)->GraphCreateRegion(nodeIds, faceIds, uvs, count,
        outRegionId));
}

int
Pomade_GraphMoveNode(PomadeModelContext *ctx, int nodeId, int faceId, float u,
    float v)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphMoveNode: null context");
    }
    return _Code(_Api(ctx)->GraphMoveNode(nodeId, faceId, u, v));
}

int
Pomade_GraphMoveNodes(PomadeModelContext *ctx, int const *nodeIds,
    int const *faceIds, float const *uvs, int count)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphMoveNodes: invalid argument");
    }
    return _Code(_Api(ctx)->GraphMoveNodes(nodeIds, faceIds, uvs, count));
}

int
Pomade_GraphConnect(PomadeModelContext *ctx, int a, int b, int *outEdge)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphConnect: null argument");
    }
    return _Code(_Api(ctx)->GraphConnect(a, b, outEdge));
}

int
Pomade_GraphSplitEdge(PomadeModelContext *ctx, int edgeId, int faceId, float u,
    float v, int *outNode)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphSplitEdge: null argument");
    }
    return _Code(_Api(ctx)->GraphSplitEdge(edgeId, faceId, u, v, outNode));
}

int
Pomade_GraphWeld(PomadeModelContext *ctx, int keep, int drop)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphWeld: null context");
    }
    return _Code(_Api(ctx)->GraphWeld(keep, drop));
}

int
Pomade_GraphWeldAll(PomadeModelContext *ctx, float radius, int *outWelds)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphWeldAll: null argument");
    }
    return _Code(_Api(ctx)->GraphWeldAll(radius, outWelds));
}

int
Pomade_GraphUnweld(PomadeModelContext *ctx, int nodeId, int *outIds, int maxOut,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphUnweld: null argument");
    }
    return _Code(_Api(ctx)->GraphUnweld(nodeId, outIds, maxOut, outCount));
}

int
Pomade_GraphDeleteEdge(PomadeModelContext *ctx, int edgeId)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphDeleteEdge: null context");
    }
    return _Code(_Api(ctx)->GraphDeleteEdge(edgeId));
}

int
Pomade_GraphDeleteNode(PomadeModelContext *ctx, int nodeId)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphDeleteNode: null context");
    }
    return _Code(_Api(ctx)->GraphDeleteNode(nodeId));
}

int
Pomade_GraphSnapNode(PomadeModelContext const *ctx, float const p[3],
    float radius)
{
    return ctx ? _Api(ctx)->GraphSnapNode(p, radius) : -1;
}

int
Pomade_GraphSnapEdge(PomadeModelContext const *ctx, float const p[3],
    float radius)
{
    return ctx ? _Api(ctx)->GraphSnapEdge(p, radius) : -1;
}

int
Pomade_GraphGetNode(PomadeModelContext const *ctx, int nodeId, int *outFaceId,
    float outUV[2], float outP[3])
{
    if (!ctx) {
        return _NullFail("Pomade_GraphGetNode: null argument");
    }
    return _Code(_Api(ctx)->GraphGetNode(nodeId, outFaceId, outUV, outP));
}

int
Pomade_GraphGetEdge(PomadeModelContext const *ctx, int edgeId,
    int outNodeIds[2])
{
    if (!ctx) {
        return _NullFail("Pomade_GraphGetEdge: null argument");
    }
    return _Code(_Api(ctx)->GraphGetEdge(edgeId, outNodeIds));
}

int
Pomade_GraphGetNodeDisplayPosition(PomadeModelContext const *ctx, int nodeId,
    float outP[3])
{
    if (!ctx) {
        return _NullFail("Pomade_GraphGetNodeDisplayPosition: null argument");
    }
    return _Code(_Api(ctx)->GraphGetNodeDisplayPosition(nodeId, outP));
}

int
Pomade_GraphLinkRegions(PomadeModelContext *ctx, int r0, int r1)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphLinkRegions: null context");
    }
    return _Code(_Api(ctx)->GraphLinkRegions(r0, r1));
}

int
Pomade_GraphUnlinkRegions(PomadeModelContext *ctx, int r0, int r1)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphUnlinkRegions: null context");
    }
    return _Code(_Api(ctx)->GraphUnlinkRegions(r0, r1));
}

int
Pomade_GraphStroke(PomadeModelContext *ctx, int const *faceIds,
    float const *uvs, int samples, float snapRadius, float simplifyEps,
    int *outNodes, int maxOut, int *outCount, int *outClosed,
    int *outWeldedStart, int *outWeldedEnd)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphStroke: null argument");
    }
    return _Code(_Api(ctx)->GraphStroke(faceIds, uvs, samples, snapRadius,
        simplifyEps, outNodes, maxOut, outCount, outClosed, outWeldedStart,
        outWeldedEnd));
}

int
Pomade_GraphMirrorX(PomadeModelContext *ctx, int *outPairs, int maxPairs,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_GraphMirrorX: null argument");
    }
    return _Code(_Api(ctx)->GraphMirrorX(outPairs, maxPairs, outCount));
}

int
Pomade_SetSnapRadius(PomadeModelContext *ctx, float radius)
{
    if (!ctx) {
        return _NullFail("Pomade_SetSnapRadius: null context");
    }
    return _Code(_Api(ctx)->SetSnapRadius(radius));
}

float
Pomade_GetSnapRadius(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetSnapRadius() : 0.0f;
}

int
Pomade_SetMirrorX(PomadeModelContext *ctx, int on)
{
    if (!ctx) {
        return _NullFail("Pomade_SetMirrorX: null context");
    }
    return _Code(_Api(ctx)->SetMirrorX(on));
}

int
Pomade_GetMirrorX(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetMirrorX() : 0;
}

int
Pomade_Rasterise(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_Rasterise: null context");
    }
    return _Code(_Api(ctx)->Rasterise());
}

int
Pomade_RegionAtSurface(PomadeModelContext const *ctx, int faceId, float u,
    float v)
{
    return ctx ? _Api(ctx)->RegionAtSurface(faceId, u, v) : -1;
}

unsigned long long
Pomade_GetMapVersion(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetMapVersion() : 0;
}

int
Pomade_GetGraphCounts(PomadeModelContext const *ctx, int *outNodes,
    int *outEdges, int *outRegions)
{
    if (!ctx) {
        return _NullFail("Pomade_GetGraphCounts: null context");
    }
    return _Code(_Api(ctx)->GetGraphCounts(outNodes, outEdges, outRegions));
}

int
Pomade_GetRegionStats(PomadeModelContext const *ctx, int *outRegions,
    int *outUncovered, int *outIntersected)
{
    if (!ctx) {
        return _NullFail("Pomade_GetRegionStats: null context");
    }
    return _Code(_Api(ctx)->GetRegionStats(outRegions, outUncovered,
        outIntersected));
}

int
Pomade_ReadFaceRegions(PomadeModelContext *ctx, int *out, int maxOut,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadFaceRegions: null argument");
    }
    return _Code(_Api(ctx)->ReadFaceRegions(out, maxOut, outCount));
}

int
Pomade_ReadFaceRegionIds(PomadeModelContext *ctx, int *out, int maxOut,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadFaceRegionIds: null argument");
    }
    return _Code(_Api(ctx)->ReadFaceRegionIds(out, maxOut, outCount));
}

int
Pomade_ReadGraphNodes(PomadeModelContext *ctx, int *outFaceIds, float *outUV,
    float *outP, int maxNodes, int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadGraphNodes: null argument");
    }
    return _Code(_Api(ctx)->ReadGraphNodes(outFaceIds, outUV, outP, maxNodes,
        outCount));
}

int
Pomade_ReadGraphEdges(PomadeModelContext *ctx, int *outPairs, int maxEdges,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadGraphEdges: null argument");
    }
    return _Code(_Api(ctx)->ReadGraphEdges(outPairs, maxEdges, outCount));
}

int
Pomade_ReadRegionColors(PomadeModelContext *ctx, float *outRGB, int maxRegions,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadRegionColors: null argument");
    }
    return _Code(_Api(ctx)->ReadRegionColors(outRGB, maxRegions, outCount));
}

int
Pomade_ReadRegionLoops(PomadeModelContext *ctx, int *outCounts, int maxRegions,
    int *outIndices, int maxIndices, int *outRegionCount, int *outIndexCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadRegionLoops: null argument");
    }
    return _Code(_Api(ctx)->ReadRegionLoops(outCounts, maxRegions, outIndices,
        maxIndices, outRegionCount, outIndexCount));
}

int
Pomade_BuildTubeFromRegion(PomadeModelContext *ctx, int regionId,
    int centerCount, int ringVerts, float length)
{
    if (!ctx) {
        return _NullFail("Pomade_BuildTubeFromRegion: null context");
    }
    return _Code(_Api(ctx)->BuildTubeFromRegion(regionId, centerCount,
        ringVerts, length));
}

int
Pomade_MoveCenterCV(PomadeModelContext *ctx, int cv, float dx, float dy,
    float dz)
{
    if (!ctx) {
        return _NullFail("Pomade_MoveCenterCV: null context");
    }
    return _Code(_Api(ctx)->MoveCenterCV(cv, dx, dy, dz));
}

int
Pomade_InsertCenterCV(PomadeModelContext *ctx, int atIndex)
{
    if (!ctx) {
        return _NullFail("Pomade_InsertCenterCV: null context");
    }
    return _Code(_Api(ctx)->InsertCenterCV(atIndex));
}

int
Pomade_DeleteCenterCV(PomadeModelContext *ctx, int index)
{
    if (!ctx) {
        return _NullFail("Pomade_DeleteCenterCV: null context");
    }
    return _Code(_Api(ctx)->DeleteCenterCV(index));
}

int
Pomade_SetTubeLength(PomadeModelContext *ctx, float length)
{
    if (!ctx) {
        return _NullFail("Pomade_SetTubeLength: null context");
    }
    return _Code(_Api(ctx)->SetTubeLength(length));
}

int
Pomade_MatchSurface(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_MatchSurface: null context");
    }
    return _Code(_Api(ctx)->MatchSurface());
}

int
Pomade_GetCenterCVCount(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetCenterCVCount() : -1;
}

int
Pomade_GetCenterCV(PomadeModelContext *ctx, int cv, float outXYZ[3])
{
    if (!ctx) {
        return _NullFail("Pomade_GetCenterCV: null argument");
    }
    return _Code(_Api(ctx)->GetCenterCV(cv, outXYZ));
}

int
Pomade_GetSectionCount(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetSectionCount() : -1;
}

int
Pomade_GetSection(PomadeModelContext *ctx, int ring, float *outT, float *outUV,
    int uvLen, int *outCount, float *outScale, float *outTwist)
{
    if (!ctx) {
        return _NullFail("Pomade_GetSection: null argument");
    }
    return _Code(_Api(ctx)->GetSection(ring, outT, outUV, uvLen, outCount,
        outScale, outTwist));
}

int
Pomade_MoveSectionRing(PomadeModelContext *ctx, int ring, float du, float dv)
{
    if (!ctx) {
        return _NullFail("Pomade_MoveSectionRing: null context");
    }
    return _Code(_Api(ctx)->MoveSectionRing(ring, du, dv));
}

int
Pomade_ScaleSectionRing(PomadeModelContext *ctx, int ring, float scale)
{
    if (!ctx) {
        return _NullFail("Pomade_ScaleSectionRing: null context");
    }
    return _Code(_Api(ctx)->ScaleSectionRing(ring, scale));
}

int
Pomade_TwistSectionRing(PomadeModelContext *ctx, int ring, float radians)
{
    if (!ctx) {
        return _NullFail("Pomade_TwistSectionRing: null context");
    }
    return _Code(_Api(ctx)->TwistSectionRing(ring, radians));
}

int
Pomade_MoveSectionCV(PomadeModelContext *ctx, int ring, int slot, float du,
    float dv)
{
    if (!ctx) {
        return _NullFail("Pomade_MoveSectionCV: null context");
    }
    return _Code(_Api(ctx)->MoveSectionCV(ring, slot, du, dv));
}

int
Pomade_AddSectionRing(PomadeModelContext *ctx, float t, int *outRing)
{
    if (!ctx) {
        return _NullFail("Pomade_AddSectionRing: null context");
    }
    return _Code(_Api(ctx)->AddSectionRing(t, outRing));
}

int
Pomade_RemoveSectionRing(PomadeModelContext *ctx, int ring)
{
    if (!ctx) {
        return _NullFail("Pomade_RemoveSectionRing: null context");
    }
    return _Code(_Api(ctx)->RemoveSectionRing(ring));
}

int
Pomade_CopySectionRing(PomadeModelContext *ctx, int src, int dst)
{
    if (!ctx) {
        return _NullFail("Pomade_CopySectionRing: null context");
    }
    return _Code(_Api(ctx)->CopySectionRing(src, dst));
}

int
Pomade_SetSoftSelection(PomadeModelContext *ctx, float center, float radius)
{
    if (!ctx) {
        return _NullFail("Pomade_SetSoftSelection: null context");
    }
    return _Code(_Api(ctx)->SetSoftSelection(center, radius));
}

int
Pomade_GetSoftSelection(PomadeModelContext *ctx, float *outCenter,
    float *outRadius)
{
    if (!ctx) {
        return _NullFail("Pomade_GetSoftSelection: null context");
    }
    return _Code(_Api(ctx)->GetSoftSelection(outCenter, outRadius));
}

int
Pomade_RelaxCenter(PomadeModelContext *ctx, float strength, int iterations)
{
    if (!ctx) {
        return _NullFail("Pomade_RelaxCenter: null context");
    }
    return _Code(_Api(ctx)->RelaxCenter(strength, iterations));
}

int
Pomade_SnapRootToScalp(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_SnapRootToScalp: null context");
    }
    return _Code(_Api(ctx)->SnapRootToScalp());
}

int
Pomade_SetDisplaySegments(PomadeModelContext *ctx, int segments)
{
    if (!ctx) {
        return _NullFail("Pomade_SetDisplaySegments: null context");
    }
    return _Code(_Api(ctx)->SetDisplaySegments(segments));
}

int
Pomade_GetDisplaySegments(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetDisplaySegments() : -1;
}

int
Pomade_SetTubeRegionId(PomadeModelContext *ctx, int regionId)
{
    if (!ctx) {
        return _NullFail("Pomade_SetTubeRegionId: null context");
    }
    return _Code(_Api(ctx)->SetTubeRegionId(regionId));
}

int
Pomade_GetTubeRegionId(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetTubeRegionId() : -1;
}

int
Pomade_ReadTubeRegionFaces(PomadeModelContext *ctx, int *out, int maxOut,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadTubeRegionFaces: null argument");
    }
    return _Code(_Api(ctx)->ReadTubeRegionFaces(out, maxOut, outCount));
}

int
Pomade_SetFillParams(PomadeModelContext *ctx, float density, int cvCount,
    int seed, float edgeBias, float const *profilePairs, int pairFloats)
{
    if (!ctx) {
        return _NullFail("Pomade_SetFillParams: null context");
    }
    return _Code(_Api(ctx)->SetFillParams(density, cvCount, seed, edgeBias,
        profilePairs, pairFloats));
}

int
Pomade_GetFillParams(PomadeModelContext *ctx, float *outDensity,
    int *outCvCount, int *outSeed, float *outEdgeBias, float *outProfile,
    int maxFloats, int *outFloats)
{
    if (!ctx) {
        return _NullFail("Pomade_GetFillParams: null argument");
    }
    return _Code(_Api(ctx)->GetFillParams(outDensity, outCvCount, outSeed,
        outEdgeBias, outProfile, maxFloats, outFloats));
}

int
Pomade_SetOutputSettings(PomadeModelContext *ctx, int enabled,
    float densityMultiplier, float width)
{
    if (!ctx) {
        return _NullFail("Pomade_SetOutputSettings: null context");
    }
    return _Code(_Api(ctx)->SetOutputSettings(enabled, densityMultiplier,
        width));
}

int
Pomade_GetOutputSettings(PomadeModelContext const *ctx, int *outEnabled,
    float *outDensityMultiplier, float *outWidth)
{
    if (!ctx) {
        return _NullFail("Pomade_GetOutputSettings: null argument");
    }
    return _Code(_Api(ctx)->GetOutputSettings(outEnabled, outDensityMultiplier,
        outWidth));
}

int
Pomade_SetPreviewFraction(PomadeModelContext *ctx, float fraction)
{
    if (!ctx) {
        return _NullFail("Pomade_SetPreviewFraction: null context");
    }
    return _Code(_Api(ctx)->SetPreviewFraction(fraction));
}

float
Pomade_GetPreviewFraction(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetPreviewFraction() : 0.0f;
}

int
Pomade_SetFreezeRoots(PomadeModelContext *ctx, int on)
{
    if (!ctx) {
        return _NullFail("Pomade_SetFreezeRoots: null context");
    }
    return _Code(_Api(ctx)->SetFreezeRoots(on));
}

int
Pomade_GetFreezeRoots(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetFreezeRoots() : 0;
}

int
Pomade_RefillGuides(PomadeModelContext *ctx, float fraction)
{
    if (!ctx) {
        return _NullFail("Pomade_RefillGuides: null context");
    }
    return _Code(_Api(ctx)->RefillGuides(fraction));
}

int
Pomade_GenerateGuides(PomadeModelContext *ctx, float fraction)
{
    if (!ctx) {
        return _NullFail("Pomade_GenerateGuides: null context");
    }
    return _Code(_Api(ctx)->GenerateGuides(fraction));
}

int
Pomade_ClearGeneratedCurves(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_ClearGeneratedCurves: null context");
    }
    return _Code(_Api(ctx)->ClearGeneratedCurves());
}

int
Pomade_SetGeneratedCurvesVisible(PomadeModelContext *ctx, int visible)
{
    if (!ctx) {
        return _NullFail("Pomade_SetGeneratedCurvesVisible: null context");
    }
    return _Code(_Api(ctx)->SetGeneratedCurvesVisible(visible));
}

int
Pomade_GetGeneratedCurvesVisible(PomadeModelContext const *ctx, int *outVisible)
{
    if (!ctx) {
        return _NullFail("Pomade_GetGeneratedCurvesVisible: null argument");
    }
    return _Code(_Api(ctx)->GetGeneratedCurvesVisible(outVisible));
}

int
Pomade_GetGuideCounts(PomadeModelContext const *ctx, int *outGuides, int *outCv)
{
    if (!ctx) {
        return _NullFail("Pomade_GetGuideCounts: null context");
    }
    return _Code(_Api(ctx)->GetGuideCounts(outGuides, outCv));
}

int
Pomade_ReadRefillDrops(PomadeModelContext const *ctx, int *out, int outCap,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadRefillDrops: null context or count");
    }
    return _Code(_Api(ctx)->ReadRefillDrops(out, outCap, outCount));
}

const char *
Pomade_GetRefillDropReason(PomadeModelContext const *ctx, int index)
{
    return ctx ? _Api(ctx)->GetRefillDropReason(index) : "";
}

int
Pomade_ReadGuidePreview(PomadeModelContext *ctx, float *outXYZ, int xyzLen,
    int *outCounts, int countsLen, int *outGuideCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadGuidePreview: null argument");
    }
    return _Code(_Api(ctx)->ReadGuidePreview(outXYZ, xyzLen, outCounts,
        countsLen, outGuideCount));
}

int
Pomade_ReadGuideRoots(PomadeModelContext *ctx, int *outFaceIds, float *outXYZ,
    float *outRU, int maxRoots, int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadGuideRoots: null argument");
    }
    return _Code(_Api(ctx)->ReadGuideRoots(outFaceIds, outXYZ, outRU, maxRoots,
        outCount));
}

int
Pomade_Pick(PomadeModelContext *ctx, float const viewProj[16], int w, int h,
    float x, float y, float radiusPx, unsigned int kindMask, int *outHit,
    unsigned int *outKind, int *outIndex, int *outSubIndex, float *outDistPx,
    float *outDepth)
{
    if (!ctx) {
        return _NullFail("Pomade_Pick: null argument");
    }
    return _Code(_Api(ctx)->Pick(viewProj, w, h, x, y, radiusPx, kindMask,
        outHit, outKind, outIndex, outSubIndex, outDistPx, outDepth));
}

int
Pomade_CommitterSetScalpPath(PomadeCommitterContext *cc, const char *scalpPath)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterSetScalpPath: null committer");
    }
    return _Code(_Api(cc)->CommitterSetScalpPath(scalpPath));
}

int
Pomade_CommitterSetScalpTarget(PomadeCommitterContext *cc,
    const char *scalpPath, const char *meshPath)
{
    if (!cc) {
        return _NullFail("Pomade_CommitterSetScalpTarget: null committer");
    }
    return _Code(_Api(cc)->CommitterSetScalpTarget(scalpPath, meshPath));
}

int
Pomade_BakeCreate(PomadeModelContext *modelCtx, const char *outDir,
                  const char *baseName, PomadeBakeContext **outBake)
{
    if (!modelCtx || !outBake) {
        return _NullFail("Pomade_BakeCreate: null argument");
    }
    std::unique_ptr<PomadeBakeApi> api;
    int const rc = _Code(PomadeBakeApi::BakeCreate(*_Api(modelCtx), outDir,
                                                   baseName, &api));
    if (rc == POMADE_OK) {
        *outBake = reinterpret_cast<PomadeBakeContext *>(api.release());
    }
    return rc;
}

int
Pomade_BakeDestroy(PomadeBakeContext *bake)
{
    delete _Api(bake);
    return POMADE_OK;
}

int
Pomade_BakeSetOptions(PomadeBakeContext *bake, int resOverride, int levelCount)
{
    if (!bake) {
        return _NullFail("Pomade_BakeSetOptions: null bake context");
    }
    return _Code(_Api(bake)->BakeSetOptions(resOverride, levelCount));
}

int
Pomade_BakeEnqueue(PomadeBakeContext *bake)
{
    if (!bake) {
        return _NullFail("Pomade_BakeEnqueue: null bake context");
    }
    return _Code(_Api(bake)->BakeEnqueue());
}

int
Pomade_BakeTakeCompleted(PomadeBakeContext *bake,
    unsigned long long *outVersion, char *outPath, int pathLen)
{
    if (!bake) {
        return 0;
    }
    return _Api(bake)->BakeTakeCompleted(outVersion, outPath, pathLen);
}

int
Pomade_BakeSwap(PomadeBakeContext *bake, unsigned long long mapVersion,
    const char *liveIdentifier, const char *regionMapPath, const char *file)
{
    if (!bake) {
        return _NullFail("Pomade_BakeSwap: null argument");
    }
    return _Code(_Api(bake)->BakeSwap(mapVersion, liveIdentifier, regionMapPath,
        file));
}

unsigned long long
Pomade_BakePendingVersion(PomadeBakeContext const *bake)
{
    return bake ? _Api(bake)->BakePendingVersion() : 0;
}

unsigned long long
Pomade_BakeCompletedVersion(PomadeBakeContext const *bake)
{
    return bake ? _Api(bake)->BakeCompletedVersion() : 0;
}

const char *
Pomade_GetLastError(void)
{
    return _tlError.c_str();
}

int
Pomade_SubdivideTube(PomadeModelContext *ctx, int tubeId, int count,
    const char *splitMode, int seed, int *outIds, int outCap, int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_SubdivideTube: null context or count");
    }
    return _Code(_Api(ctx)->SubdivideTube(tubeId, count, splitMode, seed,
        outIds, outCap, outCount));
}

int
Pomade_MergeChildren(PomadeModelContext *ctx, int tubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_MergeChildren: null context");
    }
    return _Code(_Api(ctx)->MergeChildren(tubeId));
}

int
Pomade_MergeSelected(PomadeModelContext *ctx, int const *tubeIds, int idCount,
    int *outKept)
{
    if (!ctx) {
        return _NullFail("Pomade_MergeSelected: null context or output");
    }
    return _Code(_Api(ctx)->MergeSelected(tubeIds, idCount, outKept));
}

int
Pomade_GetTubeCount(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetTubeCount() : 0;
}

int
Pomade_GetTubeLevel(PomadeModelContext const *ctx, int tubeId)
{
    return ctx ? _Api(ctx)->GetTubeLevel(tubeId) : -1;
}

int
Pomade_GetTubeChildren(PomadeModelContext const *ctx, int tubeId, int *outIds,
    int outCap, int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_GetTubeChildren: null context or count");
    }
    return _Code(_Api(ctx)->GetTubeChildren(tubeId, outIds, outCap, outCount));
}

int
Pomade_GetTubeCenterCount(PomadeModelContext const *ctx, int tubeId)
{
    return ctx ? _Api(ctx)->GetTubeCenterCount(tubeId) : -1;
}

int
Pomade_GetTubeCenterCV(PomadeModelContext const *ctx, int tubeId, int cv,
    float *outXYZ)
{
    if (!ctx) {
        return _NullFail("Pomade_GetTubeCenterCV: null context or output");
    }
    return _Code(_Api(ctx)->GetTubeCenterCV(tubeId, cv, outXYZ));
}

int
Pomade_GetTubeCenterHandle(PomadeModelContext const *ctx, int tubeId, int cv,
    float *outXYZ)
{
    if (!ctx) {
        return _NullFail("Pomade_GetTubeCenterHandle: null context or output");
    }
    return _Code(_Api(ctx)->GetTubeCenterHandle(tubeId, cv, outXYZ));
}

int
Pomade_MoveTubeCenterCV(PomadeModelContext *ctx, int tubeId, int cv, float dx,
    float dy, float dz)
{
    if (!ctx) {
        return _NullFail("Pomade_MoveTubeCenterCV: null context");
    }
    return _Code(_Api(ctx)->MoveTubeCenterCV(tubeId, cv, dx, dy, dz));
}

int
Pomade_TranslateTube(PomadeModelContext *ctx, int tubeId, float dx, float dy,
    float dz)
{
    if (!ctx) {
        return _NullFail("Pomade_TranslateTube: null context");
    }
    return _Code(_Api(ctx)->TranslateTube(tubeId, dx, dy, dz));
}

int
Pomade_ReadTubeDeltas(PomadeModelContext const *ctx, int tubeId, float *out,
    int outCap, int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadTubeDeltas: null context or count");
    }
    return _Code(_Api(ctx)->ReadTubeDeltas(tubeId, out, outCap, outCount));
}

int
Pomade_SetLockParents(PomadeModelContext *ctx, int tubeId, int on)
{
    if (!ctx) {
        return _NullFail("Pomade_SetLockParents: null context");
    }
    return _Code(_Api(ctx)->SetLockParents(tubeId, on));
}

int
Pomade_SetLockChildren(PomadeModelContext *ctx, int tubeId, int on)
{
    if (!ctx) {
        return _NullFail("Pomade_SetLockChildren: null context");
    }
    return _Code(_Api(ctx)->SetLockChildren(tubeId, on));
}

int
Pomade_GroupTubes(PomadeModelContext *ctx, int const *tubeIds, int idCount,
    int makeTransient, int *outParent)
{
    if (!ctx) {
        return _NullFail("Pomade_GroupTubes: null context or output");
    }
    return _Code(_Api(ctx)->GroupTubes(tubeIds, idCount, makeTransient,
        outParent));
}

int
Pomade_MakePersistent(PomadeModelContext *ctx, int tubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_MakePersistent: null context");
    }
    return _Code(_Api(ctx)->MakePersistent(tubeId));
}

int
Pomade_SculptStroke(PomadeModelContext *ctx, int tubeId, const char *brush,
    int const *cvIds, float const *deltas, int cvCount, int preserveLength,
    int mirrorX)
{
    if (!ctx) {
        return _NullFail("Pomade_SculptStroke: null context");
    }
    return _Code(_Api(ctx)->SculptStroke(tubeId, brush, cvIds, deltas, cvCount,
        preserveLength, mirrorX));
}

int
Pomade_ReadSmoothnessScores(PomadeModelContext const *ctx, float *out,
    int outCap, int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadSmoothnessScores: null context or count");
    }
    return _Code(_Api(ctx)->ReadSmoothnessScores(out, outCap, outCount));
}

int
Pomade_CheckRootIntersections(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_CheckRootIntersections: null context");
    }
    return _Code(_Api(ctx)->CheckRootIntersections());
}

int
Pomade_ReadIntersectedTubes(PomadeModelContext const *ctx, int *out, int outCap,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadIntersectedTubes: null context or count");
    }
    return _Code(_Api(ctx)->ReadIntersectedTubes(out, outCap, outCount));
}

int
Pomade_ReadTubeIds(PomadeModelContext const *ctx, int *out, int outCap,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadTubeIds: null context or count");
    }
    return _Code(_Api(ctx)->ReadTubeIds(out, outCap, outCount));
}

int
Pomade_ReadL1TubeIds(PomadeModelContext const *ctx, int *out, int outCap,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadL1TubeIds: null context or count");
    }
    return _Code(_Api(ctx)->ReadL1TubeIds(out, outCap, outCount));
}

int
Pomade_TubeForRegion(PomadeModelContext const *ctx, int regionId)
{
    return ctx ? _Api(ctx)->TubeForRegion(regionId) : -1;
}

int
Pomade_RegionForTube(PomadeModelContext const *ctx, int tubeId)
{
    return ctx ? _Api(ctx)->RegionForTube(tubeId) : -1;
}

int
Pomade_SyncRegionTubes(PomadeModelContext *ctx, int *outRebuilt,
    int *outRemoved)
{
    if (!ctx) {
        return _NullFail("Pomade_SyncRegionTubes: null context");
    }
    return _Code(_Api(ctx)->SyncRegionTubes(outRebuilt, outRemoved));
}

int
Pomade_ImportLockedTube(PomadeModelContext *ctx, int parentId, float const *cx,
    float const *cy, float const *cz, int nCv, float const *secT,
    float const *secU, float const *secV, int nSec, int ringVerts,
    int *outTubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_ImportLockedTube: null context");
    }
    return _Code(_Api(ctx)->ImportLockedTube(parentId, cx, cy, cz, nCv, secT,
        secU, secV, nSec, ringVerts, outTubeId));
}

int
Pomade_ImportSweptMesh(PomadeModelContext *ctx, int parentId,
    float const *points, int ringCount, int ringVerts, int *outTubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_ImportSweptMesh: null context");
    }
    return _Code(_Api(ctx)->ImportSweptMesh(parentId, points, ringCount,
        ringVerts, outTubeId));
}

int
Pomade_GetTubeSectionCount(PomadeModelContext const *ctx, int tubeId)
{
    return ctx ? _Api(ctx)->GetTubeSectionCount(tubeId) : -1;
}

int
Pomade_GetTubeSection(PomadeModelContext *ctx, int tubeId, int ring,
    float *outT, float *outUV, int uvLen, int *outCount, float *outScale,
    float *outTwist)
{
    if (!ctx) {
        return _NullFail("Pomade_GetTubeSection: null argument");
    }
    return _Code(_Api(ctx)->GetTubeSection(tubeId, ring, outT, outUV, uvLen,
        outCount, outScale, outTwist));
}

int
Pomade_IsTubeImported(PomadeModelContext const *ctx, int tubeId)
{
    return ctx ? _Api(ctx)->IsTubeImported(tubeId) : 0;
}

int
Pomade_GetModelId(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetModelId() : 0;
}

int
Pomade_Activate(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_Activate: null context");
    }
    return _Code(_Api(ctx)->Activate());
}

int
Pomade_Deactivate(PomadeModelContext *ctx)
{
    (void)ctx;
    return _Code(usdGenPomade::PomadeApi::Deactivate());
}

int
Pomade_Publish(PomadeModelContext *ctx, unsigned int dirtyMask)
{
    if (!ctx) {
        return _NullFail("Pomade_Publish: null context", -1);
    }
    return _Api(ctx)->Publish(dirtyMask);
}

int
Pomade_SetRingDisplay(PomadeModelContext *ctx, int mode)
{
    if (!ctx) {
        return _NullFail("Pomade_SetRingDisplay: null context");
    }
    return _Code(_Api(ctx)->SetRingDisplay(mode));
}

int
Pomade_GetRingDisplay(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetRingDisplay() : -1;
}

int
Pomade_SetAmplifiedHair(PomadeModelContext *ctx, int show)
{
    if (!ctx) {
        return _NullFail("Pomade_SetAmplifiedHair: null context");
    }
    return _Code(_Api(ctx)->SetAmplifiedHair(show));
}

int
Pomade_GetAmplifiedHair(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetAmplifiedHair() : 0;
}

int
Pomade_SetLevelDisplay(PomadeModelContext *ctx, int level, int visible,
    int xray)
{
    if (!ctx) {
        return _NullFail("Pomade_SetLevelDisplay: null context");
    }
    return _Code(_Api(ctx)->SetLevelDisplay(level, visible, xray));
}

int
Pomade_GetLevelDisplay(PomadeModelContext const *ctx, int level,
    int *outVisible, int *outXray)
{
    if (!ctx) {
        return _NullFail("Pomade_GetLevelDisplay: null context");
    }
    return _Code(_Api(ctx)->GetLevelDisplay(level, outVisible, outXray));
}

int
Pomade_SetFocusLevel(PomadeModelContext *ctx, int level)
{
    if (!ctx) {
        return _NullFail("Pomade_SetFocusLevel: null context");
    }
    return _Code(_Api(ctx)->SetFocusLevel(level));
}

int
Pomade_GetFocusLevel(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetFocusLevel() : 0;
}

int
Pomade_SetActiveCutEnabled(PomadeModelContext *ctx, int enabled)
{
    if (!ctx) {
        return _NullFail("Pomade_SetActiveCutEnabled: null context");
    }
    return _Code(_Api(ctx)->SetActiveCutEnabled(enabled));
}

int
Pomade_GetActiveCutEnabled(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetActiveCutEnabled() : 0;
}

int
Pomade_SetTubeExpanded(PomadeModelContext *ctx, int tubeId, int expanded)
{
    if (!ctx) {
        return _NullFail("Pomade_SetTubeExpanded: null context");
    }
    return _Code(_Api(ctx)->SetTubeExpanded(tubeId, expanded));
}

int
Pomade_GetTubeExpanded(PomadeModelContext const *ctx, int tubeId)
{
    return ctx ? _Api(ctx)->GetTubeExpanded(tubeId) : 0;
}

int
Pomade_IsTubeVisible(PomadeModelContext const *ctx, int tubeId)
{
    return ctx ? _Api(ctx)->IsTubeVisible(tubeId) : 0;
}

int
Pomade_SetDisplayScale(PomadeModelContext *ctx, float worldPerPixel)
{
    if (!ctx) {
        return _NullFail("Pomade_SetDisplayScale: null context");
    }
    return _Code(_Api(ctx)->SetDisplayScale(worldPerPixel));
}

int
Pomade_GetDisplayScale(PomadeModelContext const *ctx, float *outWorldPerPixel)
{
    if (!ctx) {
        return _NullFail("Pomade_GetDisplayScale: null argument");
    }
    return _Code(_Api(ctx)->GetDisplayScale(outWorldPerPixel));
}

int
Pomade_SetDisplayPolicy(PomadeModelContext *ctx, char const *mode,
    char const *subMode, int focusLevel)
{
    if (!ctx) {
        return _NullFail("Pomade_SetDisplayPolicy: null context");
    }
    return _Code(_Api(ctx)->SetDisplayPolicy(mode, subMode, focusLevel));
}

int
Pomade_GetLevelDraw(PomadeModelContext const *ctx, int level,
    float *outXrayOpacity, int *outCenters)
{
    if (!ctx) {
        return _NullFail("Pomade_GetLevelDraw: null context");
    }
    return _Code(_Api(ctx)->GetLevelDraw(level, outXrayOpacity, outCenters));
}

int
Pomade_SetGroomPath(PomadeModelContext *ctx, char const *path)
{
    if (!ctx) {
        return _NullFail("Pomade_SetGroomPath: null context");
    }
    return _Code(_Api(ctx)->SetGroomPath(path));
}

int
Pomade_GetGroomPath(PomadeModelContext const *ctx, char *out, int cap)
{
    if (!ctx) {
        return _NullFail("Pomade_GetGroomPath: null argument");
    }
    return _Code(_Api(ctx)->GetGroomPath(out, cap));
}

int
Pomade_GetPublishedLevelInfo(PomadeModelContext const *ctx, int level,
    int *outFaceCount, int *outPointCount, int *outTubeCount)
{
    if (!ctx) {
        return _NullFail("Pomade_GetPublishedLevelInfo: null context");
    }
    return _Code(_Api(ctx)->GetPublishedLevelInfo(level, outFaceCount,
        outPointCount, outTubeCount));
}

int
Pomade_SelectClear(PomadeModelContext *ctx, unsigned int kindMask)
{
    if (!ctx) {
        return _NullFail("Pomade_SelectClear: null context");
    }
    return _Code(_Api(ctx)->SelectClear(kindMask));
}

int
Pomade_SelectSet(PomadeModelContext *ctx, unsigned int kind, const int *ids,
    const int *subIds, const int *subSubIds, int n)
{
    if (!ctx) {
        return _NullFail("Pomade_SelectSet: null context or bad kind");
    }
    return _Code(_Api(ctx)->SelectSet(kind, ids, subIds, subSubIds, n));
}

int
Pomade_SelectAdd(PomadeModelContext *ctx, unsigned int kind, const int *ids,
    const int *subIds, const int *subSubIds, int n)
{
    if (!ctx) {
        return _NullFail("Pomade_SelectAdd: null context or bad kind");
    }
    return _Code(_Api(ctx)->SelectAdd(kind, ids, subIds, subSubIds, n));
}

int
Pomade_SelectToggle(PomadeModelContext *ctx, unsigned int kind, const int *ids,
    const int *subIds, const int *subSubIds, int n)
{
    if (!ctx) {
        return _NullFail("Pomade_SelectToggle: null context or bad kind");
    }
    return _Code(_Api(ctx)->SelectToggle(kind, ids, subIds, subSubIds, n));
}

int
Pomade_SelectRect(PomadeModelContext *ctx, const float *viewProj, int w, int h,
    float x0, float y0, float x1, float y1, unsigned int kindMask, int mode)
{
    if (!ctx) {
        return _NullFail("Pomade_SelectRect: null argument");
    }
    return _Code(_Api(ctx)->SelectRect(viewProj, w, h, x0, y0, x1, y1, kindMask,
        mode));
}

int
Pomade_SelectPolygon(PomadeModelContext *ctx, const float *viewProj, int w,
    int h, const float *xy, int n, unsigned int kindMask, int mode)
{
    if (!ctx) {
        return _NullFail("Pomade_SelectPolygon: null argument");
    }
    return _Code(_Api(ctx)->SelectPolygon(viewProj, w, h, xy, n, kindMask,
        mode));
}

int
Pomade_SetHover(PomadeModelContext *ctx, unsigned int kind, int id, int subId,
    int subSubId)
{
    if (!ctx) {
        return _NullFail("Pomade_SetHover: null context");
    }
    return _Code(_Api(ctx)->SetHover(kind, id, subId, subSubId));
}

int
Pomade_GetHover(PomadeModelContext const *ctx, unsigned int *outKind,
    int *outId, int *outSubId, int *outSubSubId)
{
    if (!ctx) {
        return _NullFail("Pomade_GetHover: null context");
    }
    return _Code(_Api(ctx)->GetHover(outKind, outId, outSubId, outSubSubId));
}

int
Pomade_ReadSelection(PomadeModelContext const *ctx, unsigned int kind,
    int *outIds, int *outSubIds, int *outSubSubIds, int cap, int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_ReadSelection: null context");
    }
    return _Code(_Api(ctx)->ReadSelection(kind, outIds, outSubIds, outSubSubIds,
        cap, outCount));
}

int
Pomade_GetSelectionCount(PomadeModelContext const *ctx, unsigned int kindMask)
{
    return ctx ? _Api(ctx)->GetSelectionCount(kindMask) : 0;
}

int
Pomade_GetSelectionBounds(PomadeModelContext const *ctx, float *outMin,
    float *outMax)
{
    if (!ctx) {
        return _NullFail("Pomade_GetSelectionBounds: null argument");
    }
    return _Code(_Api(ctx)->GetSelectionBounds(outMin, outMax));
}

int
Pomade_PickItem(PomadeModelContext *ctx, const float *viewProj, int w, int h,
    float x, float y, float radiusPx, unsigned int kindMask, int *outHit,
    unsigned int *outKind, int *outId, int *outSubId, int *outSubSubId)
{
    if (!ctx) {
        return _NullFail("Pomade_PickItem: null argument");
    }
    return _Code(_Api(ctx)->PickItem(viewProj, w, h, x, y, radiusPx, kindMask,
        outHit, outKind, outId, outSubId, outSubSubId));
}

int
Pomade_SetGizmo(PomadeModelContext *ctx, int kind, const float *origin,
    const float *frame, float sizeWorld, int activeHandle)
{
    if (!ctx) {
        return _NullFail("Pomade_SetGizmo: null context");
    }
    return _Code(_Api(ctx)->SetGizmo(kind, origin, frame, sizeWorld,
        activeHandle));
}

int
Pomade_SetGizmoEx(PomadeModelContext *ctx, int kind, const float *origin,
    const float *frame, float sizeWorld, int activeHandle,
    unsigned int allowedMask)
{
    if (!ctx) {
        return _NullFail("Pomade_SetGizmo: null context");
    }
    return _Code(_Api(ctx)->SetGizmoEx(kind, origin, frame, sizeWorld,
        activeHandle, allowedMask));
}

int
Pomade_GetGizmo(PomadeModelContext const *ctx, int *outKind, float *outOrigin,
    float *outFrame, float *outSizeWorld, int *outActiveHandle)
{
    if (!ctx) {
        return _NullFail("Pomade_GetGizmo: null context");
    }
    return _Code(_Api(ctx)->GetGizmo(outKind, outOrigin, outFrame, outSizeWorld,
        outActiveHandle));
}

int
Pomade_GetGizmoAllowedMask(PomadeModelContext const *ctx, unsigned int *outMask)
{
    if (!ctx) {
        return _NullFail("Pomade_GetGizmoAllowedMask: null argument");
    }
    return _Code(_Api(ctx)->GetGizmoAllowedMask(outMask));
}

int
Pomade_SetBrushRing(PomadeModelContext *ctx, const float *center,
    const float *normal, float radiusWorld)
{
    if (!ctx) {
        return _NullFail("Pomade_SetBrushRing: null context");
    }
    return _Code(_Api(ctx)->SetBrushRing(center, normal, radiusWorld));
}

int
Pomade_GetBrushRing(PomadeModelContext const *ctx, int *outActive,
    float *outCenter, float *outNormal, float *outRadius)
{
    if (!ctx) {
        return _NullFail("Pomade_GetBrushRing: null context");
    }
    return _Code(_Api(ctx)->GetBrushRing(outActive, outCenter, outNormal,
        outRadius));
}

int
Pomade_BeginGesture(PomadeModelContext *ctx, const char *label)
{
    if (!ctx) {
        return _NullFail("Pomade_BeginGesture: null context");
    }
    return _Code(_Api(ctx)->BeginGesture(label));
}

int
Pomade_EndGesture(PomadeModelContext *ctx)
{
    if (!ctx) {
        return _NullFail("Pomade_EndGesture: null context");
    }
    return _Code(_Api(ctx)->EndGesture());
}

int
Pomade_CancelGesture(PomadeModelContext *ctx, unsigned int *outDirty)
{
    if (!ctx) {
        return _NullFail("Pomade_CancelGesture: null context");
    }
    return _Code(_Api(ctx)->CancelGesture(outDirty));
}

int
Pomade_GetGestureDepth(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetGestureDepth() : 0;
}

int
Pomade_Redo(PomadeModelContext *ctx, unsigned int *outDirty)
{
    if (!ctx) {
        return _NullFail("Pomade_Redo: null context");
    }
    return _Code(_Api(ctx)->Redo(outDirty));
}

int
Pomade_GetRedoDepth(PomadeModelContext const *ctx)
{
    return ctx ? _Api(ctx)->GetRedoDepth() : 0;
}

int
Pomade_GetUndoLabel(PomadeModelContext const *ctx, int depth, char *out,
    int cap)
{
    if (!ctx) {
        return _NullFail("Pomade_GetUndoLabel: null argument");
    }
    return _Code(_Api(ctx)->GetUndoLabel(depth, out, cap));
}

} // extern "C"
