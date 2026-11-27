// usdGenPomade — the stage-contract half of the Pomade facades and the C ABI
// forwarders over them (plan/18 V0b).
#include "usdGenPomade/pomadeApiStage.h"

#include "usdGenPomade/pomadeApiImpl.h"
#include "usdGenPomade/pomadeFacade.h"
#include "usdGenPomade/pomadeBake.h"
#include "usdGenPomade/pomadeCommit.h"
#include "usdGenPomade/pomadeModel.h"
#include "usdGenPomade/pomadeTube.h"

#include "pxr/usd/sdf/layer.h"
#include "pxr/usd/sdf/path.h"
#include "pxr/usd/usd/stage.h"

#include <cmath>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

thread_local std::string _tlStageError;

void _SetError(std::string const &what)
{
    _tlStageError = what.empty() ? "unknown pomade error" : what;
}

using usdGenPomade::PomadeApi;
using usdGenPomade::PomadeBakeApi;

// A C handle is the facade object itself.
PomadeApi *_Api(PomadeModelContext *ctx)
{
    return reinterpret_cast<PomadeApi *>(ctx);
}

PomadeApi const *_Api(PomadeModelContext const *ctx)
{
    return reinterpret_cast<PomadeApi const *>(ctx);
}

PomadeBakeApi *_Api(PomadeBakeContext *bake)
{
    return reinterpret_cast<PomadeBakeApi *>(bake);
}

PomadeBakeApi const *_Api(PomadeBakeContext const *bake)
{
    return reinterpret_cast<PomadeBakeApi const *>(bake);
}

usdGen::UsdGenStatus _Fail(std::string const &what)
{
    return usdGen::UsdGenStatus::Error(
        usdGen::UsdGenStatusCode::Failed,
        what.empty() ? std::string("unknown pomade error") : what);
}

// A failure with no message: the C ABI leaves the last error as it was.
usdGen::UsdGenStatus _Silent()
{
    return usdGen::UsdGenStatus::Error(usdGen::UsdGenStatusCode::Failed, {});
}

// Facade status to the C ABI status code and Pomade_StageGetLastError.
int _Code(usdGen::UsdGenStatus const &status)
{
    if (status.ok()) {
        return POMADE_OK;
    }
    std::string_view const message = status.message();
    if (!message.empty()) {
        _tlStageError.assign(message.data(), message.size());
    }
    return status.code() == usdGen::UsdGenStatusCode::Unsupported
               ? POMADE_NOT_IMPLEMENTED
               : POMADE_ERROR;
}

int _NullFail(std::string const &what)
{
    _SetError(what);
    return POMADE_ERROR;
}

template <class R>
R _NullFail(std::string const &what, R result)
{
    _SetError(what);
    return result;
}

// Every method has the same shape: run the model call, translate false
// into a failure with the model's diagnostic, and never let an exception
// escape.
template <class Fn>
usdGen::UsdGenStatus
_Guard(char const *name, usdGenPomade::PomadeModel &model, Fn &&fn)
{
    try {
        if (!fn(model)) {
            std::string const diagnostic = model.GetDiagnostic();
            return _Fail(diagnostic.empty() ? std::string(name) + ": failed"
                                            : diagnostic);
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail(std::string(name) + ": unknown exception");
    }
}

// The half both hydrate entry points share once they have a stage.
usdGen::UsdGenStatus
_HydrateStage(usdGenPomade::PomadeModelContextImpl *impl,
              UsdStageRefPtr const &stage, SdfPath const &groomPath,
              int *outTubeCount, int *outGuideCount, int *outImportedCount)
{
    usdGenPomade::PomadeHydrateResult const result =
        usdGenPomade::PomadeHydrateModel(stage, groomPath, &impl->model);
    if (!result.ok) {
        return _Fail(result.diagnostic);
    }
    if (outTubeCount) {
        *outTubeCount = int(result.tubeCount);
    }
    if (outGuideCount) {
        *outGuideCount = int(result.guideCount);
    }
    if (outImportedCount) {
        *outImportedCount = int(result.importedTubeCount);
    }
    return {};
}

}  // namespace

namespace usdGenPomade {

usdGen::UsdGenStatus
PomadeApi::Hydrate(const char *layerOrStage, const char *groomPath,
    int *outTubeCount, int *outGuideCount, int *outImportedCount)
{
    try {
        if (!layerOrStage || !groomPath) {
            return _Fail("Pomade_Hydrate: null argument");
        }
        SdfPath const path(groomPath);
        if (path.IsEmpty() || !path.IsAbsolutePath()) {
            return _Fail("Pomade_Hydrate: groom path must be absolute");
        }
        // An identifier of a layer this process already holds (the live
        // sublayer, an anonymous test layer) wins over the file system, so
        // the tool can hydrate from what it just committed.
        UsdStageRefPtr stage;
        if (SdfLayerHandle const layer =
                SdfLayer::Find(std::string(layerOrStage))) {
            stage = UsdStage::Open(layer);
        } else {
            stage = UsdStage::Open(std::string(layerOrStage));
        }
        if (!stage) {
            return _Fail(std::string("Pomade_Hydrate: cannot open ") +
                      layerOrStage);
        }
        return _HydrateStage(_Impl(), stage, path, outTubeCount, outGuideCount,
                             outImportedCount);
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_Hydrate: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::HydrateFromLayers(const char *const *layerIdentifiers,
    int layerCount, const char *groomPath, int *outTubeCount,
    int *outGuideCount, int *outImportedCount)
{
    try {
        if (!layerIdentifiers || layerCount < 1 || !groomPath) {
            return _Fail("Pomade_HydrateFromLayers: null argument or no layers");
        }
        SdfPath const path(groomPath);
        if (path.IsEmpty() || !path.IsAbsolutePath()) {
            return _Fail("Pomade_HydrateFromLayers: groom path must be absolute");
        }
        // Held here for the whole call: an anonymous session layer made
        // below names the others only by identifier, and SdfLayer::Find
        // can only resolve a layer something keeps alive.
        std::vector<SdfLayerRefPtr> layers;
        layers.reserve(size_t(layerCount));
        for (int i = 0; i < layerCount; ++i) {
            char const *id = layerIdentifiers[i];
            if (!id || !*id) {
                return _Fail("Pomade_HydrateFromLayers: empty layer identifier");
            }
            SdfLayerRefPtr layer = SdfLayer::Find(std::string(id));
            if (!layer) {
                layer = SdfLayer::FindOrOpen(std::string(id));
            }
            if (!layer) {
                return _Fail(std::string("Pomade_HydrateFromLayers: cannot open ") +
                          id);
            }
            layers.push_back(layer);
        }
        // The stage usdview shows is its root layer composed under its
        // session layer. A groom saved beside the session's live overlay
        // lives only in the session layer's stack, and the scalp mesh it
        // points at usually lives only in the root layer's, so neither
        // layer alone can hydrate it (SS-03).
        UsdStageRefPtr stage;
        if (layers.size() == 1) {
            stage = UsdStage::Open(layers[0]);
        } else if (layers.size() == 2) {
            stage = UsdStage::Open(layers[0], layers[1]);
        } else {
            SdfLayerRefPtr const session =
                SdfLayer::CreateAnonymous("usdGenPomade-hydrate-session");
            std::vector<std::string> subLayers;
            for (size_t i = 1; i < layers.size(); ++i) {
                subLayers.push_back(layers[i]->GetIdentifier());
            }
            session->SetSubLayerPaths(subLayers);
            stage = UsdStage::Open(layers[0], session);
        }
        if (!stage) {
            return _Fail(std::string("Pomade_HydrateFromLayers: cannot compose ") +
                      layerIdentifiers[0]);
        }
        return _HydrateStage(_Impl(), stage, path, outTubeCount, outGuideCount,
                             outImportedCount);
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_HydrateFromLayers: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::InsertTubeCenterCV(int tubeId, int atIndex)
{
    return _Guard("Pomade_InsertTubeCenterCV", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.InsertTubeCenterCV(tubeId, atIndex);
                  });
}

usdGen::UsdGenStatus
PomadeApi::DeleteTubeCenterCV(int tubeId, int index)
{
    return _Guard("Pomade_DeleteTubeCenterCV", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.DeleteTubeCenterCV(tubeId, index);
                  });
}

usdGen::UsdGenStatus
PomadeApi::SetTubeLengthFor(int tubeId, float length)
{
    return _Guard("Pomade_SetTubeLengthFor", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.SetTubeLengthFor(tubeId, length);
                  });
}

usdGen::UsdGenStatus
PomadeApi::MatchTubeSurface(int tubeId)
{
    return _Guard("Pomade_MatchTubeSurface", _Impl()->model,
        [&](usdGenPomade::PomadeModel &m) { return m.MatchTubeSurface(tubeId); });
}

usdGen::UsdGenStatus
PomadeApi::SnapTubeRootToScalp(int tubeId)
{
    return _Guard("Pomade_SnapTubeRootToScalp", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.SnapTubeRootToScalp(tubeId);
                  });
}

usdGen::UsdGenStatus
PomadeApi::RelaxTubeCenter(int tubeId, float strength, int iterations)
{
    return _Guard("Pomade_RelaxTubeCenter", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.RelaxTubeCenter(tubeId, strength, iterations);
                  });
}

usdGen::UsdGenStatus
PomadeApi::MoveTubeSectionRing(int tubeId, int ring, float du, float dv)
{
    return _Guard("Pomade_MoveTubeSectionRing", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.MoveTubeSectionRing(tubeId, ring, du, dv);
                  });
}

usdGen::UsdGenStatus
PomadeApi::ScaleTubeSectionRing(int tubeId, int ring, float scale)
{
    return _Guard("Pomade_ScaleTubeSectionRing", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.ScaleTubeSectionRing(tubeId, ring, scale);
                  });
}

usdGen::UsdGenStatus
PomadeApi::TwistTubeSectionRing(int tubeId, int ring, float radians)
{
    return _Guard("Pomade_TwistTubeSectionRing", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.TwistTubeSectionRing(tubeId, ring, radians);
                  });
}

usdGen::UsdGenStatus
PomadeApi::MoveTubeSectionCV(int tubeId, int ring, int slot, float du, float dv)
{
    return _Guard("Pomade_MoveTubeSectionCV", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.MoveTubeSectionCV(tubeId, ring, slot, du, dv);
                  });
}

usdGen::UsdGenStatus
PomadeApi::AddTubeSectionRing(int tubeId, float t)
{
    return _Guard("Pomade_AddTubeSectionRing", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.AddTubeSectionRing(tubeId, t);
                  });
}

usdGen::UsdGenStatus
PomadeApi::RemoveTubeSectionRing(int tubeId, int ring)
{
    return _Guard("Pomade_RemoveTubeSectionRing", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.RemoveTubeSectionRing(tubeId, ring);
                  });
}

usdGen::UsdGenStatus
PomadeApi::CopyTubeSectionRing(int tubeId, int src, int dst)
{
    return _Guard("Pomade_CopyTubeSectionRing", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &m) {
                      return m.CopyTubeSectionRing(tubeId, src, dst);
                  });
}

usdGen::UsdGenStatus
PomadeApi::SetTubeFillParams(int tubeId, float density, int cvCount, int seed,
    float edgeBias, const float *profile, int profileCount)
{
    return _Guard("Pomade_SetTubeFillParams", _Impl()->model, [&](usdGenPomade::PomadeModel &m) {
            usdGenPomade::PomadeModel::FillParams params;
            params.density = density;
            params.cvCount = cvCount;
            params.seed = seed;
            params.edgeBias = edgeBias;
            if (profile && profileCount > 0) {
                params.lengthProfile.assign(profile, profile + profileCount);
            }
            return m.SetTubeFillParams(tubeId, std::move(params));
        });
}

usdGen::UsdGenStatus
PomadeApi::GetTubeFillParams(int tubeId, float *outDensity, int *outCvCount,
    int *outSeed, float *outEdgeBias, int *outProfileCount)
{
    return _Guard("Pomade_GetTubeFillParams", _Impl()->model, [&](usdGenPomade::PomadeModel &m) {
            usdGenPomade::PomadeModel::FillParams params;
            if (!m.GetTubeFillParams(tubeId, &params)) {
                return false;
            }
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
            if (outProfileCount) {
                *outProfileCount = int(params.lengthProfile.size());
            }
            return true;
        });
}

int
PomadeApi::IsTubeFillSuspended(int tubeId) const
{
    try {
        return _Impl()->model.IsTubeFillSuspended(tubeId) ? 1 : 0;
    } catch (...) {
        _SetError("Pomade_IsTubeFillSuspended: unknown exception");
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::GetTubeParent(int tubeId, int *outParent, int *outChildIndex) const
{
    try {
        usdGenPomade::PomadeTubeDesc desc;
        if (!_Impl()->model.GetTubeDesc(tubeId, &desc)) {
            return _Fail("Pomade_GetTubeParent: unknown tube");
        }
        if (outParent) {
            *outParent = desc.parentTubeId;
        }
        if (outChildIndex) {
            *outChildIndex = desc.childIndex;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetTubeParent: unknown exception");
    }
}

int
PomadeApi::IsTubePersistent(int tubeId) const
{
    try {
        usdGenPomade::PomadeModel::TubeRecord record;
        if (!_Impl()->model.GetTubeRecord(tubeId, &record)) {
            _SetError("Pomade_IsTubePersistent: unknown tube");
            return -1;
        }
        return record.persistent ? 1 : 0;
    } catch (...) {
        _SetError("Pomade_IsTubePersistent: unknown exception");
        return -1;
    }
}

usdGen::UsdGenStatus
PomadeApi::RemoveTubes(const int *ids, int n)
{
    if (!ids || n <= 0) {
        return _Fail("Pomade_RemoveTubes: no tube ids");
    }
    return _Guard("Pomade_RemoveTubes", _Impl()->model, [&](usdGenPomade::PomadeModel &m) {
        return m.RemoveTubes(std::vector<int>(ids, ids + n), nullptr);
    });
}

usdGen::UsdGenStatus
PomadeBakeApi::BakeEnqueueLevels()
{
    try {
        usdGenPomade::PomadeBakeContextImpl *impl = _Impl();
        if (!impl->model || !impl->model->HasScalp()) {
            return _Fail("Pomade_BakeEnqueueLevels: no scalp bound");
        }
        usdGenPomade::PomadeBakeInput input;
        input.scalp = impl->model->GetScalp();
        input.graph = impl->model->GetGraph();
        input.levelCount = impl->levelCount;
        input.resOverride = impl->resOverride;
        input.outDir = impl->outDir;
        input.baseName = impl->baseName;
        usdGenPomade::PomadeCollectBakeTubes(*impl->model, &input.tubes);
        impl->worker->Enqueue(impl->model->GetMapVersion(), std::move(input));
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_BakeEnqueueLevels: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::GetTubeSectionFrame(int tubeId, int ring, float *outOrigin,
    float *outFrame, float *outScale, float *outTwist)
{
    try {
        usdGenPomade::PomadeTubeDesc desc;
        if (!_Impl()->model.GetTubeDesc(tubeId, &desc)) {
            return _Fail("Pomade_GetTubeSectionFrame: unknown tube");
        }
        if (ring < 0 || ring >= int(desc.sections.size()) ||
            desc.centerX.size() < 2) {
            return _Fail("Pomade_GetTubeSectionFrame: ring out of range");
        }
        // The same three steps the K11 section candidates take
        // (pomadeModel.cpp _BuildPickSetsLocked): K4 frames over the center
        // column, the center point and the nlerped frame at the ring's t,
        // then the ring's own scale and twist.
        std::vector<usdGenPomade::PomadeFrame> frames;
        std::string err;
        if (!usdGenPomade::PomadeTubeFramesCpu(desc, &frames, &err) ||
            frames.empty()) {
            return _Fail(err.empty() ? "Pomade_GetTubeSectionFrame: no frames"
                                  : err);
        }
        usdGenPomade::PomadeTubeSection const &s = desc.sections[size_t(ring)];
        float center[3] = {0.0f, 0.0f, 0.0f};
        usdGenPomade::PomadeEvalCenter(desc.centerX.data(), desc.centerY.data(),
                                     desc.centerZ.data(),
                                     int(desc.centerX.size()), s.t, center);
        usdGenPomade::PomadeFrame fr;
        usdGenPomade::PomadeNlerpFrame(frames.data(), int(frames.size()), s.t,
                                     &fr);
        if (outFrame) {
            outFrame[0] = fr.nx;
            outFrame[1] = fr.ny;
            outFrame[2] = fr.nz;
            outFrame[3] = fr.bx;
            outFrame[4] = fr.by;
            outFrame[5] = fr.bz;
            outFrame[6] = fr.tx;
            outFrame[7] = fr.ty;
            outFrame[8] = fr.tz;
        }
        if (outOrigin) {
            // The ring's centroid, not the center point: an off-centre ring
            // must carry its gizmo with it, and the centroid is what the
            // pick reports a ring by.
            double const ct = std::cos(double(s.twist));
            double const st = std::sin(double(s.twist));
            double mu = 0.0, mv = 0.0;
            size_t const n = s.u.size();
            for (size_t i = 0; i < n; ++i) {
                double const uu = double(s.u[i]) * double(s.scale);
                double const vv = double(s.v[i]) * double(s.scale);
                mu += uu * ct - vv * st;
                mv += uu * st + vv * ct;
            }
            if (n) {
                mu /= double(n);
                mv /= double(n);
            }
            outOrigin[0] = center[0] + fr.nx * float(mu) + fr.bx * float(mv);
            outOrigin[1] = center[1] + fr.ny * float(mu) + fr.by * float(mv);
            outOrigin[2] = center[2] + fr.nz * float(mu) + fr.bz * float(mv);
        }
        if (outScale) {
            *outScale = s.scale;
        }
        if (outTwist) {
            *outTwist = s.twist;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetTubeSectionFrame: unknown exception");
    }
}

usdGen::UsdGenStatus
PomadeApi::SculptStrokeShaped(int tubeId, const char *brush,
    const float *viewProj, int w, int h, float x, float y, float radiusPx,
    const float *deltaWorld, float amount, float tCenter, float tRadius,
    int preserveLength, int mirrorX, int *outTouched)
{
    return _Guard("Pomade_SculptStrokeShaped", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &model) {
                      return model.SculptStrokeShaped(
                          tubeId, brush, viewProj, w, h, x, y, radiusPx,
                          deltaWorld, amount, tCenter, tRadius,
                          preserveLength != 0, mirrorX != 0, outTouched);
                  });
}

usdGen::UsdGenStatus
PomadeApi::SubdivideTubeEdge(int tubeId, const float *worldA,
    const float *worldB, int seed, int *outIds, int outCap, int *outCount)
{
    std::vector<int> kids;
    usdGen::UsdGenStatus const status =
        _Guard("Pomade_SubdivideTubeEdge", _Impl()->model,
               [&](usdGenPomade::PomadeModel &model) {
                   return model.SubdivideTubeAlongEdge(tubeId, worldA, worldB,
                                                       seed, &kids);
               });
    if (!status.ok()) {
        return status;
    }
    if (outCount) {
        *outCount = int(kids.size());
    }
    if (outIds) {
        if (outCap < int(kids.size())) {
            return _Fail("Pomade_SubdivideTubeEdge: output too small");
        }
        for (size_t i = 0; i < kids.size(); ++i) {
            outIds[i] = kids[i];
        }
    }
    return {};
}

usdGen::UsdGenStatus
PomadeApi::SetLevelDrawMode(int level, int visible, int xray, int centersOnly)
{
    return _Guard("Pomade_SetLevelDrawMode", _Impl()->model,
                  [&](usdGenPomade::PomadeModel &model) {
                      return model.SetLevelDrawMode(level, visible != 0,
                                                    xray != 0,
                                                    centersOnly != 0);
                  });
}

usdGen::UsdGenStatus
PomadeApi::GetLevelDrawMode(int level, int *outVisible, int *outXray,
    int *outCentersOnly) const
{
    try {
        if (level < 1) {
            return _Fail("Pomade_GetLevelDrawMode: level must be >= 1");
        }
        usdGenPomade::PomadeModel::LevelDisplay const display =
            _Impl()->model.GetLevelDisplay(level);
        if (outVisible) {
            *outVisible = display.visible ? 1 : 0;
        }
        if (outXray) {
            *outXray = display.xray ? 1 : 0;
        }
        if (outCentersOnly) {
            *outCentersOnly = display.centersOnly ? 1 : 0;
        }
        return {};
    } catch (std::exception const &e) {
        return _Fail(e.what());
    } catch (...) {
        return _Fail("Pomade_GetLevelDrawMode: unknown exception");
    }
}

}  // namespace usdGenPomade

extern "C" {

const char *
Pomade_StageGetLastError(void)
{
    return _tlStageError.c_str();
}

int
Pomade_Hydrate(PomadeModelContext *ctx, const char *layerOrStage,
    const char *groomPath, int *outTubeCount, int *outGuideCount,
    int *outImportedCount)
{
    if (!ctx) {
        return _NullFail("Pomade_Hydrate: null argument");
    }
    return _Code(_Api(ctx)->Hydrate(layerOrStage, groomPath, outTubeCount,
        outGuideCount, outImportedCount));
}

int
Pomade_HydrateFromLayers(PomadeModelContext *ctx,
    const char *const *layerIdentifiers, int layerCount, const char *groomPath,
    int *outTubeCount, int *outGuideCount, int *outImportedCount)
{
    if (!ctx) {
        return _NullFail("Pomade_HydrateFromLayers: null argument or no layers");
    }
    return _Code(_Api(ctx)->HydrateFromLayers(layerIdentifiers, layerCount,
        groomPath, outTubeCount, outGuideCount, outImportedCount));
}

int
Pomade_InsertTubeCenterCV(PomadeModelContext *ctx, int tubeId, int atIndex)
{
    if (!ctx) {
        return _NullFail("Pomade_InsertTubeCenterCV: null context");
    }
    return _Code(_Api(ctx)->InsertTubeCenterCV(tubeId, atIndex));
}

int
Pomade_DeleteTubeCenterCV(PomadeModelContext *ctx, int tubeId, int index)
{
    if (!ctx) {
        return _NullFail("Pomade_DeleteTubeCenterCV: null context");
    }
    return _Code(_Api(ctx)->DeleteTubeCenterCV(tubeId, index));
}

int
Pomade_SetTubeLengthFor(PomadeModelContext *ctx, int tubeId, float length)
{
    if (!ctx) {
        return _NullFail("Pomade_SetTubeLengthFor: null context");
    }
    return _Code(_Api(ctx)->SetTubeLengthFor(tubeId, length));
}

int
Pomade_MatchTubeSurface(PomadeModelContext *ctx, int tubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_MatchTubeSurface: null context");
    }
    return _Code(_Api(ctx)->MatchTubeSurface(tubeId));
}

int
Pomade_SnapTubeRootToScalp(PomadeModelContext *ctx, int tubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_SnapTubeRootToScalp: null context");
    }
    return _Code(_Api(ctx)->SnapTubeRootToScalp(tubeId));
}

int
Pomade_RelaxTubeCenter(PomadeModelContext *ctx, int tubeId, float strength,
    int iterations)
{
    if (!ctx) {
        return _NullFail("Pomade_RelaxTubeCenter: null context");
    }
    return _Code(_Api(ctx)->RelaxTubeCenter(tubeId, strength, iterations));
}

int
Pomade_MoveTubeSectionRing(PomadeModelContext *ctx, int tubeId, int ring,
    float du, float dv)
{
    if (!ctx) {
        return _NullFail("Pomade_MoveTubeSectionRing: null context");
    }
    return _Code(_Api(ctx)->MoveTubeSectionRing(tubeId, ring, du, dv));
}

int
Pomade_ScaleTubeSectionRing(PomadeModelContext *ctx, int tubeId, int ring,
    float scale)
{
    if (!ctx) {
        return _NullFail("Pomade_ScaleTubeSectionRing: null context");
    }
    return _Code(_Api(ctx)->ScaleTubeSectionRing(tubeId, ring, scale));
}

int
Pomade_TwistTubeSectionRing(PomadeModelContext *ctx, int tubeId, int ring,
    float radians)
{
    if (!ctx) {
        return _NullFail("Pomade_TwistTubeSectionRing: null context");
    }
    return _Code(_Api(ctx)->TwistTubeSectionRing(tubeId, ring, radians));
}

int
Pomade_MoveTubeSectionCV(PomadeModelContext *ctx, int tubeId, int ring,
    int slot, float du, float dv)
{
    if (!ctx) {
        return _NullFail("Pomade_MoveTubeSectionCV: null context");
    }
    return _Code(_Api(ctx)->MoveTubeSectionCV(tubeId, ring, slot, du, dv));
}

int
Pomade_AddTubeSectionRing(PomadeModelContext *ctx, int tubeId, float t)
{
    if (!ctx) {
        return _NullFail("Pomade_AddTubeSectionRing: null context");
    }
    return _Code(_Api(ctx)->AddTubeSectionRing(tubeId, t));
}

int
Pomade_RemoveTubeSectionRing(PomadeModelContext *ctx, int tubeId, int ring)
{
    if (!ctx) {
        return _NullFail("Pomade_RemoveTubeSectionRing: null context");
    }
    return _Code(_Api(ctx)->RemoveTubeSectionRing(tubeId, ring));
}

int
Pomade_CopyTubeSectionRing(PomadeModelContext *ctx, int tubeId, int src,
    int dst)
{
    if (!ctx) {
        return _NullFail("Pomade_CopyTubeSectionRing: null context");
    }
    return _Code(_Api(ctx)->CopyTubeSectionRing(tubeId, src, dst));
}

int
Pomade_SetTubeFillParams(PomadeModelContext *ctx, int tubeId, float density,
    int cvCount, int seed, float edgeBias, const float *profile,
    int profileCount)
{
    if (!ctx) {
        return _NullFail("Pomade_SetTubeFillParams: null context");
    }
    return _Code(_Api(ctx)->SetTubeFillParams(tubeId, density, cvCount, seed,
        edgeBias, profile, profileCount));
}

int
Pomade_GetTubeFillParams(PomadeModelContext *ctx, int tubeId, float *outDensity,
    int *outCvCount, int *outSeed, float *outEdgeBias, int *outProfileCount)
{
    if (!ctx) {
        return _NullFail("Pomade_GetTubeFillParams: null context");
    }
    return _Code(_Api(ctx)->GetTubeFillParams(tubeId, outDensity, outCvCount,
        outSeed, outEdgeBias, outProfileCount));
}

int
Pomade_IsTubeFillSuspended(PomadeModelContext const *ctx, int tubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_IsTubeFillSuspended: null context", -1);
    }
    return _Api(ctx)->IsTubeFillSuspended(tubeId);
}

int
Pomade_GetTubeParent(PomadeModelContext const *ctx, int tubeId, int *outParent,
    int *outChildIndex)
{
    if (!ctx) {
        return _NullFail("Pomade_GetTubeParent: null context");
    }
    return _Code(_Api(ctx)->GetTubeParent(tubeId, outParent, outChildIndex));
}

int
Pomade_IsTubePersistent(PomadeModelContext const *ctx, int tubeId)
{
    if (!ctx) {
        return _NullFail("Pomade_IsTubePersistent: null context", -1);
    }
    return _Api(ctx)->IsTubePersistent(tubeId);
}

int
Pomade_RemoveTubes(PomadeModelContext *ctx, const int *ids, int n)
{
    if (!ctx) {
        return _NullFail("Pomade_RemoveTubes: null context");
    }
    return _Code(_Api(ctx)->RemoveTubes(ids, n));
}

int
Pomade_BakeEnqueueLevels(PomadeBakeContext *bake)
{
    if (!bake) {
        return _NullFail("Pomade_BakeEnqueueLevels: null bake context");
    }
    return _Code(_Api(bake)->BakeEnqueueLevels());
}

int
Pomade_GetTubeSectionFrame(PomadeModelContext *ctx, int tubeId, int ring,
    float *outOrigin, float *outFrame, float *outScale, float *outTwist)
{
    if (!ctx) {
        return _NullFail("Pomade_GetTubeSectionFrame: null context");
    }
    return _Code(_Api(ctx)->GetTubeSectionFrame(tubeId, ring, outOrigin,
        outFrame, outScale, outTwist));
}

int
Pomade_SculptStrokeShaped(PomadeModelContext *ctx, int tubeId,
    const char *brush, const float *viewProj, int w, int h, float x, float y,
    float radiusPx, const float *deltaWorld, float amount, float tCenter,
    float tRadius, int preserveLength, int mirrorX, int *outTouched)
{
    if (!ctx) {
        return _NullFail("Pomade_SculptStrokeShaped: null context");
    }
    return _Code(_Api(ctx)->SculptStrokeShaped(tubeId, brush, viewProj, w, h, x,
        y, radiusPx, deltaWorld, amount, tCenter, tRadius, preserveLength,
        mirrorX, outTouched));
}

int
Pomade_SubdivideTubeEdge(PomadeModelContext *ctx, int tubeId,
    const float *worldA, const float *worldB, int seed, int *outIds, int outCap,
    int *outCount)
{
    if (!ctx) {
        return _NullFail("Pomade_SubdivideTubeEdge: null context");
    }
    return _Code(_Api(ctx)->SubdivideTubeEdge(tubeId, worldA, worldB, seed,
        outIds, outCap, outCount));
}

int
Pomade_SetLevelDrawMode(PomadeModelContext *ctx, int level, int visible,
    int xray, int centersOnly)
{
    if (!ctx) {
        return _NullFail("Pomade_SetLevelDrawMode: null context");
    }
    return _Code(_Api(ctx)->SetLevelDrawMode(level, visible, xray,
        centersOnly));
}

int
Pomade_GetLevelDrawMode(PomadeModelContext const *ctx, int level,
    int *outVisible, int *outXray, int *outCentersOnly)
{
    if (!ctx) {
        return _NullFail("Pomade_GetLevelDrawMode: null context");
    }
    return _Code(_Api(ctx)->GetLevelDrawMode(level, outVisible, outXray,
        outCentersOnly));
}

}  // extern "C"
