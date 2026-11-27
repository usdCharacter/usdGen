// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// usdGenApp._usdGenApp bindings for the Pomade stage half (13.3 B2): the
// pomadeApiStage.h methods of PomadeApi, PomadeCommitterApi and
// PomadeBakeApi. Method name = facade name; out-parameters come back as
// return values; a failed UsdGenStatus raises RuntimeError with its text.
// The GIL is released around calls that hydrate, cook, bake or commit.
//
// Committer and bake objects made here are held through a keep-alive
// payload, not nanobind ownership: the payload deletes them with the GIL
// released (their destructors join worker threads) through the facade's
// own operator delete, and holds the model's Python object until then.

#include "usdGenPomade/pomadeApi.h"
#include "usdGenPomade/pomadeApiStage.h"
#include "usdGenPomade/pomadeFacade.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace usdGenApp {

namespace {

using usdGenPomade::PomadeApi;
using usdGenPomade::PomadeBakeApi;
using usdGenPomade::PomadeCommitterApi;
using usdGen::UsdGenStatus;

using FloatsIn = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using IntsIn = nb::ndarray<const int, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Vec3 = std::array<float, 3>;
using Mat4 = std::array<float, 16>;

void
_Check(UsdGenStatus const &status, char const *what)
{
    if (!status.ok()) {
        std::string text(status.message());
        throw std::runtime_error(text.empty() ? std::string(what) + " failed" : text);
    }
}

// An int-coded entry point failed; the facade left its reason in the
// per-file last error.
[[noreturn]] void
_Raise(char const *lastError, char const *what)
{
    throw std::runtime_error(lastError && *lastError ? std::string(lastError)
                                                     : std::string(what) + " failed");
}

template <class F>
auto
_Released(F &&f) -> decltype(f())
{
    nb::gil_scoped_release release;
    return f();
}

template <class T>
nb::ndarray<nb::numpy, T>
_NumpyCopy(T const *src, std::initializer_list<size_t> shape)
{
    size_t n = 1;
    for (size_t s : shape) {
        n *= s;
    }
    T *dst = new T[n ? n : 1];
    for (size_t i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
    nb::capsule owner(dst, [](void *p) noexcept { delete[] static_cast<T *>(p); });
    return nb::ndarray<nb::numpy, T>(dst, shape, owner);
}

// Python object for a facade made here: no nanobind ownership; the
// keep-alive payload deletes it (GIL released) when the object dies.
template <class T>
nb::object
_Own(std::unique_ptr<T> obj, nb::handle model)
{
    struct Holder {
        T *obj;
        PyObject *model;
    };
    nb::object self = nb::cast(obj.get(), nb::rv_policy::reference);
    Holder *holder = new Holder{obj.release(), model.ptr()};
    Py_XINCREF(holder->model);
    nb::keep_alive_cb(self, holder, [](void *p) noexcept {
        Holder *h = static_cast<Holder *>(p);
        {
            nb::gil_scoped_release release;
            delete h->obj;
        }
        Py_XDECREF(h->model);
        delete h;
    });
    return self;
}

template <class T>
nb::object
_FromHandle(uintptr_t handle)
{
    if (!handle) {
        throw nb::value_error("FromCtypesHandle: null handle");
    }
    return nb::cast(T::FromCtypesHandle(handle), nb::rv_policy::reference);
}

char const *
_Opt(std::optional<std::string> const &s)
{
    return s ? s->c_str() : nullptr;
}

template <class F, class... Extra>
void
_Def(nb::handle cls, char const *name, F &&f, Extra const &...extra)
{
    nb::cpp_function_def(std::forward<F>(f), nb::scope(cls), nb::name(name),
                         nb::is_method(), extra...);
}

// pomade.cpp (B1) registers PomadeApi before this runs. Without it the
// stage methods still need a class to land on and a way to make one.
nb::handle
_PomadeApiClass(nb::module_ &m)
{
    nb::handle cls = nb::type<PomadeApi>();
    if (cls.is_valid()) {
        return cls;
    }
    nb::class_<PomadeApi>(m, "PomadeApi")
        .def_static("Create", []() {
            std::unique_ptr<PomadeApi> api = PomadeApi::Create();
            if (!api) {
                throw std::runtime_error("Pomade_Create failed");
            }
            return _Own(std::move(api), nb::handle());
        })
        .def("CtypesHandle", &PomadeApi::CtypesHandle)
        .def_static("FromCtypesHandle", &_FromHandle<PomadeApi>, nb::arg("handle"));
    return nb::type<PomadeApi>();
}

void
_BindStageMethods(nb::handle cls)
{
    using H = std::tuple<int, int, int>;
    _Def(cls, "Hydrate",
         [](PomadeApi &self, std::string const &layerOrStage, std::string const &groomPath) {
             int tubes = 0, guides = 0, imported = 0;
             UsdGenStatus const s = _Released([&] {
                 return self.Hydrate(layerOrStage.c_str(), groomPath.c_str(), &tubes, &guides,
                                     &imported);
             });
             _Check(s, "Hydrate");
             return H(tubes, guides, imported);
         },
         nb::arg("layerOrStage"), nb::arg("groomPath"));
    _Def(cls, "HydrateFromLayers",
         [](PomadeApi &self, std::vector<std::string> const &layers, std::string const &groomPath) {
             std::vector<char const *> ids;
             ids.reserve(layers.size());
             for (std::string const &l : layers) {
                 ids.push_back(l.c_str());
             }
             int tubes = 0, guides = 0, imported = 0;
             UsdGenStatus const s = _Released([&] {
                 return self.HydrateFromLayers(ids.data(), int(ids.size()), groomPath.c_str(),
                                               &tubes, &guides, &imported);
             });
             _Check(s, "HydrateFromLayers");
             return H(tubes, guides, imported);
         },
         nb::arg("layerIdentifiers"), nb::arg("groomPath"));

    // Per-tube center and section edits: status only.
    _Def(cls, "InsertTubeCenterCV", [](PomadeApi &self, int tubeId, int atIndex) {
        _Check(self.InsertTubeCenterCV(tubeId, atIndex), "InsertTubeCenterCV");
    }, nb::arg("tubeId"), nb::arg("atIndex"));
    _Def(cls, "DeleteTubeCenterCV", [](PomadeApi &self, int tubeId, int index) {
        _Check(self.DeleteTubeCenterCV(tubeId, index), "DeleteTubeCenterCV");
    }, nb::arg("tubeId"), nb::arg("index"));
    _Def(cls, "SetTubeLengthFor", [](PomadeApi &self, int tubeId, float length) {
        _Check(self.SetTubeLengthFor(tubeId, length), "SetTubeLengthFor");
    }, nb::arg("tubeId"), nb::arg("length"));
    _Def(cls, "MatchTubeSurface", [](PomadeApi &self, int tubeId) {
        _Check(_Released([&] { return self.MatchTubeSurface(tubeId); }), "MatchTubeSurface");
    }, nb::arg("tubeId"));
    _Def(cls, "SnapTubeRootToScalp", [](PomadeApi &self, int tubeId) {
        _Check(_Released([&] { return self.SnapTubeRootToScalp(tubeId); }),
               "SnapTubeRootToScalp");
    }, nb::arg("tubeId"));
    _Def(cls, "RelaxTubeCenter", [](PomadeApi &self, int tubeId, float strength, int iterations) {
        _Check(_Released([&] { return self.RelaxTubeCenter(tubeId, strength, iterations); }),
               "RelaxTubeCenter");
    }, nb::arg("tubeId"), nb::arg("strength"), nb::arg("iterations"));
    _Def(cls, "MoveTubeSectionRing", [](PomadeApi &self, int tubeId, int ring, float du, float dv) {
        _Check(self.MoveTubeSectionRing(tubeId, ring, du, dv), "MoveTubeSectionRing");
    }, nb::arg("tubeId"), nb::arg("ring"), nb::arg("du"), nb::arg("dv"));
    _Def(cls, "ScaleTubeSectionRing", [](PomadeApi &self, int tubeId, int ring, float scale) {
        _Check(self.ScaleTubeSectionRing(tubeId, ring, scale), "ScaleTubeSectionRing");
    }, nb::arg("tubeId"), nb::arg("ring"), nb::arg("scale"));
    _Def(cls, "TwistTubeSectionRing", [](PomadeApi &self, int tubeId, int ring, float radians) {
        _Check(self.TwistTubeSectionRing(tubeId, ring, radians), "TwistTubeSectionRing");
    }, nb::arg("tubeId"), nb::arg("ring"), nb::arg("radians"));
    _Def(cls, "MoveTubeSectionCV",
         [](PomadeApi &self, int tubeId, int ring, int slot, float du, float dv) {
             _Check(self.MoveTubeSectionCV(tubeId, ring, slot, du, dv), "MoveTubeSectionCV");
         },
         nb::arg("tubeId"), nb::arg("ring"), nb::arg("slot"), nb::arg("du"), nb::arg("dv"));
    _Def(cls, "AddTubeSectionRing", [](PomadeApi &self, int tubeId, float t) {
        _Check(self.AddTubeSectionRing(tubeId, t), "AddTubeSectionRing");
    }, nb::arg("tubeId"), nb::arg("t"));
    _Def(cls, "RemoveTubeSectionRing", [](PomadeApi &self, int tubeId, int ring) {
        _Check(self.RemoveTubeSectionRing(tubeId, ring), "RemoveTubeSectionRing");
    }, nb::arg("tubeId"), nb::arg("ring"));
    _Def(cls, "CopyTubeSectionRing", [](PomadeApi &self, int tubeId, int src, int dst) {
        _Check(self.CopyTubeSectionRing(tubeId, src, dst), "CopyTubeSectionRing");
    }, nb::arg("tubeId"), nb::arg("src"), nb::arg("dst"));

    // Fill.
    _Def(cls, "SetTubeFillParams",
         [](PomadeApi &self, int tubeId, float density, int cvCount, int seed, float edgeBias,
            std::optional<FloatsIn> const &profile) {
             float const *data = profile ? profile->data() : nullptr;
             int const count = profile ? int(profile->shape(0)) : 0;
             _Check(self.SetTubeFillParams(tubeId, density, cvCount, seed, edgeBias, data, count),
                    "SetTubeFillParams");
         },
         nb::arg("tubeId"), nb::arg("density"), nb::arg("cvCount"), nb::arg("seed"),
         nb::arg("edgeBias"), nb::arg("profile") = nb::none());
    _Def(cls, "GetTubeFillParams", [](PomadeApi &self, int tubeId) {
        float density = 0.f, edgeBias = 0.f;
        int cvCount = 0, seed = 0, profileCount = 0;
        _Check(self.GetTubeFillParams(tubeId, &density, &cvCount, &seed, &edgeBias, &profileCount),
               "GetTubeFillParams");
        return std::make_tuple(density, cvCount, seed, edgeBias, profileCount);
    }, nb::arg("tubeId"));
    _Def(cls, "IsTubeFillSuspended", [](PomadeApi const &self, int tubeId) {
        int const r = self.IsTubeFillSuspended(tubeId);
        if (r < 0) {
            _Raise(Pomade_StageGetLastError(), "IsTubeFillSuspended");
        }
        return r;
    }, nb::arg("tubeId"));

    // Hierarchy.
    _Def(cls, "GetTubeParent", [](PomadeApi const &self, int tubeId) {
        int parent = 0, childIndex = 0;
        _Check(self.GetTubeParent(tubeId, &parent, &childIndex), "GetTubeParent");
        return std::make_tuple(parent, childIndex);
    }, nb::arg("tubeId"));
    _Def(cls, "IsTubePersistent", [](PomadeApi const &self, int tubeId) {
        int const r = self.IsTubePersistent(tubeId);
        if (r < 0) {
            _Raise(Pomade_StageGetLastError(), "IsTubePersistent");
        }
        return r;
    }, nb::arg("tubeId"));
    _Def(cls, "RemoveTubes", [](PomadeApi &self, IntsIn const &ids) {
        int const n = int(ids.shape(0));
        int const *data = ids.data();
        _Check(_Released([&] { return self.RemoveTubes(data, n); }), "RemoveTubes");
    }, nb::arg("ids"));

    // Where a section ring sits: (origin[3], frame[3][3] rows u v w, scale, twist).
    _Def(cls, "GetTubeSectionFrame", [](PomadeApi &self, int tubeId, int ring) {
        float origin[3] = {0.f, 0.f, 0.f};
        float frame[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float scale = 1.f, twist = 0.f;
        _Check(self.GetTubeSectionFrame(tubeId, ring, origin, frame, &scale, &twist),
               "GetTubeSectionFrame");
        return std::make_tuple(_NumpyCopy(origin, {3}), _NumpyCopy(frame, {3, 3}), scale, twist);
    }, nb::arg("tubeId"), nb::arg("ring"));

    // Shaped sculpt stroke: returns the CVs moved.
    _Def(cls, "SculptStrokeShaped",
         [](PomadeApi &self, int tubeId, std::string const &brush, Mat4 const &viewProj, int w,
            int h, float x, float y, float radiusPx, Vec3 const &deltaWorld, float amount,
            float tCenter, float tRadius, int preserveLength, int mirrorX) {
             int touched = 0;
             UsdGenStatus const s = _Released([&] {
                 return self.SculptStrokeShaped(tubeId, brush.c_str(), viewProj.data(), w, h, x,
                                                y, radiusPx, deltaWorld.data(), amount, tCenter,
                                                tRadius, preserveLength, mirrorX, &touched);
             });
             _Check(s, "SculptStrokeShaped");
             return touched;
         },
         nb::arg("tubeId"), nb::arg("brush"), nb::arg("viewProj"), nb::arg("w"), nb::arg("h"),
         nb::arg("x"), nb::arg("y"), nb::arg("radiusPx"), nb::arg("deltaWorld"),
         nb::arg("amount"), nb::arg("tCenter"), nb::arg("tRadius"), nb::arg("preserveLength"),
         nb::arg("mirrorX"));

    // Drawn-edge subdivide: the child ids (int32 numpy copy).
    _Def(cls, "SubdivideTubeEdge",
         [](PomadeApi &self, int tubeId, Vec3 const &worldA, Vec3 const &worldB, int seed) {
             int ids[64];
             int count = 0;
             UsdGenStatus const s = _Released([&] {
                 return self.SubdivideTubeEdge(tubeId, worldA.data(), worldB.data(), seed, ids,
                                               int(sizeof(ids) / sizeof(ids[0])), &count);
             });
             _Check(s, "SubdivideTubeEdge");
             return _NumpyCopy(ids, {size_t(count < 0 ? 0 : count)});
         },
         nb::arg("tubeId"), nb::arg("worldA"), nb::arg("worldB"), nb::arg("seed") = 0);

    // Per-level draw mode.
    _Def(cls, "SetLevelDrawMode",
         [](PomadeApi &self, int level, int visible, int xray, int centersOnly) {
             _Check(self.SetLevelDrawMode(level, visible, xray, centersOnly), "SetLevelDrawMode");
         },
         nb::arg("level"), nb::arg("visible"), nb::arg("xray"), nb::arg("centersOnly"));
    _Def(cls, "GetLevelDrawMode", [](PomadeApi const &self, int level) {
        int visible = 0, xray = 0, centersOnly = 0;
        _Check(self.GetLevelDrawMode(level, &visible, &xray, &centersOnly), "GetLevelDrawMode");
        return std::make_tuple(visible, xray, centersOnly);
    }, nb::arg("level"));
}

void
_BindCommitter(nb::module_ &m)
{
    nb::class_<PomadeCommitterApi> cls(m, "PomadeCommitterApi");
    // CommitterSwap codes (PomadeCommitter_*); PomadeCommitter_Error raises.
    cls.attr("Swapped") = int(PomadeCommitter_Swapped);
    cls.attr("PartialProgress") = int(PomadeCommitter_PartialProgress);
    cls.attr("NothingPending") = int(PomadeCommitter_NothingPending);
    cls.attr("SkippedGesture") = int(PomadeCommitter_SkippedGesture);
    cls.attr("SkippedStale") = int(PomadeCommitter_SkippedStale);
    cls.attr("Detached") = int(PomadeCommitter_Detached);

    cls.def_static("CommitterCreate",
        [](nb::handle model, std::string const &groomPath,
           std::optional<std::string> const &descPath) {
            PomadeApi &api = nb::cast<PomadeApi &>(model);
            std::unique_ptr<PomadeCommitterApi> cc;
            _Check(PomadeCommitterApi::CommitterCreate(api, groomPath.c_str(), _Opt(descPath), &cc),
                   "CommitterCreate");
            return _Own(std::move(cc), model);
        },
        nb::arg("model"), nb::arg("groomPath"), nb::arg("descPath") = nb::none());
    cls.def("CtypesHandle", &PomadeCommitterApi::CtypesHandle);
    cls.def_static("FromCtypesHandle", &_FromHandle<PomadeCommitterApi>, nb::arg("handle"));

    cls.def("CommitterEnqueue",
        [](PomadeCommitterApi &self, int createOp, int setGuides, int setRegion,
           std::optional<std::string> const &opPath) {
            UsdGenStatus const s = _Released([&] {
                return self.CommitterEnqueue(createOp, setGuides, setRegion, _Opt(opPath));
            });
            _Check(s, "CommitterEnqueue");
        },
        nb::arg("createOp") = 0, nb::arg("setGuides") = 0, nb::arg("setRegion") = 0,
        nb::arg("opPath") = nb::none());
    cls.def("CommitterSwap",
        [](PomadeCommitterApi &self, std::string const &liveIdentifier, int gestureActive) {
            int const r = _Released(
                [&] { return self.CommitterSwap(liveIdentifier.c_str(), gestureActive); });
            if (r == PomadeCommitter_Error) {
                _Raise(Pomade_GetLastError(), "CommitterSwap");
            }
            return r;
        },
        nb::arg("liveIdentifier"), nb::arg("gestureActive") = 0);
    // Takes (and clears) the last failure text; "" when there is none.
    cls.def("CommitterTakeDiagnostic", [](PomadeCommitterApi &self) {
        std::vector<char> buf(size_t(1) << 16, '\0');
        int const n = self.CommitterTakeDiagnostic(buf.data(), int(buf.size()));
        if (n < 0) {
            _Raise(Pomade_GetLastError(), "CommitterTakeDiagnostic");
        }
        return std::string(buf.data());
    });
    cls.def("CommitterFailedVersion", &PomadeCommitterApi::CommitterFailedVersion);
    cls.def("CommitterCommittedVersion", &PomadeCommitterApi::CommitterCommittedVersion);
    cls.def("CommitterPendingVersion", &PomadeCommitterApi::CommitterPendingVersion);
    cls.def("CommitterLastSwapMs", &PomadeCommitterApi::CommitterLastSwapMs);
    cls.def("CommitterPartialMode", &PomadeCommitterApi::CommitterPartialMode);
    cls.def("CommitterCancelCooks", [](PomadeCommitterApi &self) {
        int const r = _Released([&] { return self.CommitterCancelCooks(); });
        if (r < 0) {
            _Raise(Pomade_GetLastError(), "CommitterCancelCooks");
        }
        return r;
    });
    cls.def("CommitterSetSwapBudgetMs", [](PomadeCommitterApi &self, double ms) {
        _Check(self.CommitterSetSwapBudgetMs(ms), "CommitterSetSwapBudgetMs");
    }, nb::arg("ms"));
    cls.def("CommitterDetach", [](PomadeCommitterApi &self) {
        _Check(_Released([&] { return self.CommitterDetach(); }), "CommitterDetach");
    });
    cls.def("CommitterReattach", [](PomadeCommitterApi &self) {
        _Check(_Released([&] { return self.CommitterReattach(); }), "CommitterReattach");
    });
    cls.def("CommitterSetScalpPath",
        [](PomadeCommitterApi &self, std::optional<std::string> const &scalpPath) {
            _Check(self.CommitterSetScalpPath(_Opt(scalpPath)), "CommitterSetScalpPath");
        },
        nb::arg("scalpPath").none());
    cls.def("CommitterSetScalpTarget",
        [](PomadeCommitterApi &self, std::optional<std::string> const &scalpPath,
           std::optional<std::string> const &meshPath) {
            _Check(self.CommitterSetScalpTarget(_Opt(scalpPath), _Opt(meshPath)),
                   "CommitterSetScalpTarget");
        },
        nb::arg("scalpPath").none(), nb::arg("meshPath") = nb::none());
}

void
_BindBake(nb::module_ &m)
{
    nb::class_<PomadeBakeApi> cls(m, "PomadeBakeApi");
    cls.def_static("BakeCreate",
        [](nb::handle model, std::string const &outDir,
           std::optional<std::string> const &baseName) {
            PomadeApi &api = nb::cast<PomadeApi &>(model);
            std::unique_ptr<PomadeBakeApi> bake;
            _Check(PomadeBakeApi::BakeCreate(api, outDir.c_str(), _Opt(baseName), &bake),
                   "BakeCreate");
            return _Own(std::move(bake), model);
        },
        nb::arg("model"), nb::arg("outDir"), nb::arg("baseName") = nb::none());
    cls.def("CtypesHandle", &PomadeBakeApi::CtypesHandle);
    cls.def_static("FromCtypesHandle", &_FromHandle<PomadeBakeApi>, nb::arg("handle"));

    cls.def("BakeSetOptions", [](PomadeBakeApi &self, int resOverride, int levelCount) {
        _Check(self.BakeSetOptions(resOverride, levelCount), "BakeSetOptions");
    }, nb::arg("resOverride"), nb::arg("levelCount"));
    cls.def("BakeEnqueue", [](PomadeBakeApi &self) {
        _Check(_Released([&] { return self.BakeEnqueue(); }), "BakeEnqueue");
    });
    cls.def("BakeEnqueueLevels", [](PomadeBakeApi &self) {
        _Check(_Released([&] { return self.BakeEnqueueLevels(); }), "BakeEnqueueLevels");
    });
    // (version, path) of the latest finished bake, or None.
    cls.def("BakeTakeCompleted", [](PomadeBakeApi &self) -> nb::object {
        unsigned long long version = 0;
        std::vector<char> path(size_t(1) << 15, '\0');
        if (!self.BakeTakeCompleted(&version, path.data(), int(path.size()))) {
            return nb::none();
        }
        return nb::cast(std::make_tuple(version, std::string(path.data())));
    });
    cls.def("BakeSwap",
        [](PomadeBakeApi &self, unsigned long long mapVersion, std::string const &liveIdentifier,
           std::string const &regionMapPath, std::string const &file) {
            UsdGenStatus const s = _Released([&] {
                return self.BakeSwap(mapVersion, liveIdentifier.c_str(), regionMapPath.c_str(),
                                     file.c_str());
            });
            _Check(s, "BakeSwap");
        },
        nb::arg("mapVersion"), nb::arg("liveIdentifier"), nb::arg("regionMapPath"),
        nb::arg("file"));
    cls.def("BakePendingVersion", &PomadeBakeApi::BakePendingVersion);
    cls.def("BakeCompletedVersion", &PomadeBakeApi::BakeCompletedVersion);
}

}  // namespace

void
BindPomadeStage(nb::module_ &m)
{
    _BindStageMethods(_PomadeApiClass(m));
    _BindCommitter(m);
    _BindBake(m);
}

}  // namespace usdGenApp
