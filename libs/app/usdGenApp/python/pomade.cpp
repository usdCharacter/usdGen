// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// Bindings for usdGenPomade::PomadeApi, the Pomade model facade (step 13.3,
// B1): the pomadeApi.h half of its methods. pomadeStage.cpp (B2) adds the
// pomadeApiStage.h half to the same class.
//
// Python names are the facade's, keyword names its parameters. Out-
// parameters come back as return values (a tuple when there are several,
// None on a pick or ray miss). A failed UsdGenStatus raises RuntimeError
// with the status text; a wrongly sized argument raises ValueError. Arrays
// in are C-contiguous CPU buffers (numpy, ctypes, DLPack), read in place;
// arrays out are numpy arrays the facade writes into directly. Every facade
// call runs without the GIL, as under the ctypes CDLL.

#include "pomade.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;

namespace usdGenApp {

namespace {

using usdGen::UsdGenStatus;
using usdGenPomade::PomadeApi;

template <class T>
using In = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;
template <class T>
using Np = nb::ndarray<nb::numpy, T>;
using Vec2 = std::tuple<float, float>;
using Vec3 = std::tuple<float, float, float>;
using Arr3 = std::array<float, 3>;

// The pomadeLib.py constants: PomadePickKind (pomadeTube.h), the
// POMADE_SELECT_* modes, PomadeGizmoKind (pomadeGizmo.h) and PomadeDirty
// (pomadeModel.h).
enum class PickKind : uint32_t {
    TubeVert = 1u << 0,
    CenterCV = 1u << 1,
    SectionCV = 1u << 2,
    GraphNode = 1u << 3,
    Guide = 1u << 4,
    GraphEdge = 1u << 5,
    Region = 1u << 6,
    SectionRing = 1u << 7,
    Level = 1u << 8,
    All = 0xFFu,
    SelectAll = 0x1FFu,
};
enum class SelectMode : int { Set = 0, Add = 1, Toggle = 2 };
enum class GizmoKind : int {
    NoGizmo = 0,  // "None" is an X11 macro on Linux
    Translate = 1,
    RingTRS = 2,
    NodeTranslate = 3,
    Rotate = 4,
    Scale = 5,
};
enum class Dirty : uint32_t {
    Pending = 0,
    Points = 1u << 0,
    Topology = 1u << 1,
    Graph = 1u << 2,
    Regions = 1u << 3,
    Guides = 1u << 4,
    Display = 1u << 5,
    Selection = 1u << 6,
    Gizmo = 1u << 7,
    Brush = 1u << 8,
    All = 0x1FFu,
};

void Check(UsdGenStatus const &status)
{
    if (!status.ok()) {
        std::string const message(status.message());
        throw std::runtime_error(message.empty() ? "Pomade call failed"
                                                 : message);
    }
}

// One facade call without the GIL.
template <class F>
decltype(auto) Unlocked(F &&f)
{
    nb::gil_scoped_release unlocked;
    return f();
}

template <class... A>
auto St(UsdGenStatus (PomadeApi::*fn)(A...))
{
    return [fn](PomadeApiRef &self, A... a) {
        PomadeApi &api = self.Get();
        Check(Unlocked([&] { return (api.*fn)(a...); }));
    };
}

template <class R, class... A>
auto Plain(R (PomadeApi::*fn)(A...))
{
    return [fn](PomadeApiRef &self, A... a) -> R {
        PomadeApi &api = self.Get();
        return Unlocked([&] { return (api.*fn)(a...); });
    };
}

template <class R, class... A>
auto Plain(R (PomadeApi::*fn)(A...) const)
{
    return [fn](PomadeApiRef &self, A... a) -> R {
        PomadeApi const &api = self.Get();
        return Unlocked([&] { return (api.*fn)(a...); });
    };
}

int Len(size_t n, char const *what)
{
    if (n > size_t(std::numeric_limits<int>::max())) {
        throw std::length_error(std::string(what) + ": too many values");
    }
    return int(n);
}

// n values as rows of 'width'.
int Rows(size_t n, size_t width, char const *what)
{
    if (n % width != 0) {
        throw std::invalid_argument(std::string(what) + ": want a multiple of " +
                                    std::to_string(width) + " values, got " +
                                    std::to_string(n));
    }
    return Len(n / width, what);
}

template <class T>
T const *Exact(In<T> const &a, size_t n, char const *what)
{
    if (a.size() != n) {
        throw std::invalid_argument(std::string(what) + ": want " +
                                    std::to_string(n) + " values, got " +
                                    std::to_string(a.size()));
    }
    return a.data();
}

template <class T>
T const *Opt(std::optional<In<T>> const &a, size_t n, char const *what)
{
    return a ? Exact(*a, n, what) : nullptr;
}

// A buffer the facade fills without the GIL; Array() hands it to numpy,
// which frees it here.
template <class T>
class Buf {
public:
    explicit Buf(size_t n) : _p(new T[n ? n : 1]()), _n(n) {}
    T *data() noexcept { return _p.get(); }
    int cap() const { return Len(_n, "buffer"); }
    Np<T> Array(size_t rows, size_t cols = 0)
    {
        nb::capsule owner(_p.get(), [](void *p) noexcept {
            delete[] static_cast<T *>(p);
        });
        T *p = _p.release();
        size_t const shape[2] = {rows, cols};
        return Np<T>(p, cols ? 2 : 1, shape, owner);
    }

private:
    std::unique_ptr<T[]> _p;
    size_t _n;
};

Vec3 V3(float const p[3]) { return Vec3(p[0], p[1], p[2]); }

// A list read as a count probe (null arrays) and a fill. read(api, out,
// cap, &count) counts rows of 'width' values, or single values when
// 'countsValues' (the result is still shaped in rows). Reads that skip a
// short buffer silently are retried while the list grows between the calls.
template <class T, class F>
Np<T> ProbeRead(PomadeApiRef &self, F read, size_t width = 1,
                bool countsValues = false)
{
    PomadeApi &api = self.Get();
    size_t const unit = countsValues ? 1 : width;
    for (int attempt = 0;; ++attempt) {
        int count = 0;
        Check(Unlocked([&] { return read(api, nullptr, 0, &count); }));
        Buf<T> buf(size_t(count) * unit);
        int filled = 0;
        Check(Unlocked([&] { return read(api, buf.data(), count, &filled); }));
        if (filled <= count) {
            size_t const values = size_t(filled) * unit;
            size_t const rows = size_t(Rows(values, width, "Pomade read"));
            return buf.Array(rows, width > 1 ? width : 0);
        }
        if (attempt == 3) {
            throw std::runtime_error("Pomade read: the list kept growing");
        }
    }
}

// A NUL-terminated string read into a caller buffer.
template <class F>
std::string ReadText(PomadeApiRef &self, F read)
{
    PomadeApi &api = self.Get();
    for (size_t cap = 1024;; cap *= 64) {
        std::unique_ptr<char[]> buf(new char[cap]());
        UsdGenStatus const status =
            Unlocked([&] { return read(api, buf.get(), int(cap)); });
        if (status.ok()) {
            return std::string(buf.get());
        }
        if (cap >= (size_t(1) << 22) ||
            status.message().find("small") == std::string_view::npos) {
            Check(status);
        }
    }
}

// A mutating call that returns ids: one call into a buffer of 'cap'.
template <class F>
Np<int> IdsOnce(PomadeApiRef &self, size_t cap, char const *what, F call)
{
    PomadeApi &api = self.Get();
    Buf<int> buf{cap};
    int count = 0;
    Check(Unlocked([&] { return call(api, buf.data(), buf.cap(), &count); }));
    if (count < 0 || size_t(count) > cap) {
        throw std::runtime_error(std::string(what) + ": " +
                                 std::to_string(count) +
                                 " ids overflow the result buffer");
    }
    return buf.Array(size_t(count));
}

using Hit = std::optional<std::tuple<int, Vec2, Vec3, Vec3>>;

Hit SurfaceHit(int hit, int face, float const uv[2], float const p[3],
               float const n[3])
{
    if (!hit) {
        return std::nullopt;
    }
    return std::make_tuple(face, Vec2(uv[0], uv[1]), V3(p), V3(n));
}

std::tuple<float, Np<float>, float, float>
ReadSection(PomadeApiRef &self, int tubeId, int ring, bool anyTube)
{
    PomadeApi &api = self.Get();
    auto get = [&](float *outT, float *outUV, int uvLen, int *outCount,
                   float *outScale, float *outTwist) {
        return anyTube ? api.GetTubeSection(tubeId, ring, outT, outUV, uvLen,
                                            outCount, outScale, outTwist)
                       : api.GetSection(ring, outT, outUV, uvLen, outCount,
                                        outScale, outTwist);
    };
    int count = 0;
    Check(Unlocked([&] {
        return get(nullptr, nullptr, 0, &count, nullptr, nullptr);
    }));
    Buf<float> uv{size_t(count) * 2};
    float t = 0.0f, scale = 0.0f, twist = 0.0f;
    int filled = 0;
    Check(Unlocked([&] {
        return get(&t, uv.data(), count * 2, &filled, &scale, &twist);
    }));
    if (filled != count) {
        throw std::runtime_error("Pomade section read: the ring changed");
    }
    return std::make_tuple(t, uv.Array(size_t(count), 2), scale, twist);
}

using Select = UsdGenStatus (PomadeApi::*)(unsigned int, int const *,
                                           int const *, int const *, int);

auto SelectItems(Select fn)
{
    return [fn](PomadeApiRef &self, unsigned int kind, In<int> const &ids,
                std::optional<In<int>> const &subIds,
                std::optional<In<int>> const &subSubIds) {
        PomadeApi &api = self.Get();
        int const n = Len(ids.size(), "ids");
        int const *sub = Opt(subIds, ids.size(), "subIds");
        int const *subSub = Opt(subSubIds, ids.size(), "subSubIds");
        Check(Unlocked([&] { return (api.*fn)(kind, ids.data(), sub, subSub, n); }));
    };
}

using PickItemHit = std::optional<std::tuple<unsigned int, int, int, int>>;

uintptr_t HandleValue(nb::handle h)
{
    // An int, or a ctypes.c_void_p (its .value; None when null).
    nb::object v = nb::borrow(h);
    if (!nb::isinstance<nb::int_>(v) && nb::hasattr(v, "value")) {
        v = v.attr("value");
    }
    if (v.is_none()) {
        return 0;
    }
    return nb::cast<uintptr_t>(v);
}

}  // namespace

void BindPomade(nb::module_ &m)
{
    nb::enum_<PickKind>(m, "PickKind", nb::is_flag(), nb::is_arithmetic())
        .value("TubeVert", PickKind::TubeVert)
        .value("CenterCV", PickKind::CenterCV)
        .value("SectionCV", PickKind::SectionCV)
        .value("GraphNode", PickKind::GraphNode)
        .value("Guide", PickKind::Guide)
        .value("GraphEdge", PickKind::GraphEdge)
        .value("Region", PickKind::Region)
        .value("SectionRing", PickKind::SectionRing)
        .value("Level", PickKind::Level)
        .value("All", PickKind::All)
        .value("SelectAll", PickKind::SelectAll);
    nb::enum_<SelectMode>(m, "SelectMode", nb::is_arithmetic())
        .value("Set", SelectMode::Set)
        .value("Add", SelectMode::Add)
        .value("Toggle", SelectMode::Toggle);
    nb::enum_<GizmoKind>(m, "GizmoKind", nb::is_arithmetic())
        .value("None_", GizmoKind::NoGizmo)
        .value("Translate", GizmoKind::Translate)
        .value("RingTRS", GizmoKind::RingTRS)
        .value("NodeTranslate", GizmoKind::NodeTranslate)
        .value("Rotate", GizmoKind::Rotate)
        .value("Scale", GizmoKind::Scale);
    nb::enum_<Dirty>(m, "Dirty", nb::is_flag(), nb::is_arithmetic())
        .value("Pending", Dirty::Pending)
        .value("Points", Dirty::Points)
        .value("Topology", Dirty::Topology)
        .value("Graph", Dirty::Graph)
        .value("Regions", Dirty::Regions)
        .value("Guides", Dirty::Guides)
        .value("Display", Dirty::Display)
        .value("Selection", Dirty::Selection)
        .value("Gizmo", Dirty::Gizmo)
        .value("Brush", Dirty::Brush)
        .value("All", Dirty::All);

    nb::class_<PomadeApiRef> c(m, "PomadeApi",
        "One Pomade model (usdGenPomade::PomadeApi).");

    // -- lifetime and the ctypes bridge (13.4 migration only) ------------
    c.def_static("Create", [] {
        PomadeApiRef ref;
        ref.owned = Unlocked([] { return PomadeApi::Create(); });
        if (!ref.owned) {
            throw std::bad_alloc();
        }
        ref.api = ref.owned.get();
        return ref;
    });
    c.def("Destroy", [](PomadeApiRef &self) {
        // Pomade_Destroy: a borrowed model is only let go.
        self.api = nullptr;
        std::unique_ptr<PomadeApi> owned = std::move(self.owned);
        Unlocked([&] { owned.reset(); });
    });
    c.def_prop_ro("alive", [](PomadeApiRef const &self) {
        return self.api != nullptr;
    });
    c.def("CtypesHandle", [](PomadeApiRef &self) {
        return self.Get().CtypesHandle();
    });
    c.def_static("FromCtypesHandle", [](nb::handle handle) {
        PomadeApiRef ref;
        ref.api = PomadeApi::FromCtypesHandle(HandleValue(handle));
        if (!ref.api) {
            throw std::invalid_argument("FromCtypesHandle: null handle");
        }
        return ref;
    }, "handle"_a);

    // -- model, undo ------------------------------------------------------
    c.def("BuildTestTube", St(&PomadeApi::BuildTestTube),
          "rings"_a, "ringVerts"_a, "radius"_a, "length"_a);
    c.def("MoveCenterRing", St(&PomadeApi::MoveCenterRing),
          "ring"_a, "dx"_a, "dz"_a);
    c.def("GetVersion", Plain(&PomadeApi::GetVersion));
    c.def("TakeDirty", Plain(&PomadeApi::TakeDirty));
    c.def("GetVertexCount", Plain(&PomadeApi::GetVertexCount));
    c.def("GetQuadCount", Plain(&PomadeApi::GetQuadCount));
    c.def("ReadTubePoints", [](PomadeApiRef &self, nb::object out) -> nb::object {
        // (vertexCount, 3) float32; 'out' is a caller buffer to reuse.
        PomadeApi &api = self.Get();
        if (!out.is_none()) {
            auto buf = nb::cast<nb::ndarray<float, nb::c_contig, nb::device::cpu>>(
                out, false);
            float *data = buf.data();
            int const len = Len(buf.size(), "out");
            Check(Unlocked([&] { return api.ReadTubePoints(data, len); }));
            return out;
        }
        int const verts = Unlocked([&] { return api.GetVertexCount(); });
        Buf<float> buf{size_t(verts > 0 ? verts : 0) * 3};
        Check(Unlocked([&] { return api.ReadTubePoints(buf.data(), buf.cap()); }));
        return nb::cast(buf.Array(size_t(verts > 0 ? verts : 0), 3));
    }, "out"_a = nb::none());
    c.def("HasCudaMirror", Plain(&PomadeApi::HasCudaMirror));
    c.def("GetDeviceFallbackReason", [](PomadeApiRef &self) {
        PomadeApi const &api = self.Get();
        char const *reason = api.GetDeviceFallbackReason();
        return std::string(reason ? reason : "");
    });
    c.def("Undo", [](PomadeApiRef &self) {
        PomadeApi &api = self.Get();
        unsigned int dirty = 0;
        Check(Unlocked([&] { return api.Undo(&dirty); }));
        return dirty;
    });
    c.def("GetUndoDepth", Plain(&PomadeApi::GetUndoDepth));
    c.def("GetUndoBytes", Plain(&PomadeApi::GetUndoBytes));
    c.def("SetUndoBudget", St(&PomadeApi::SetUndoBudget),
          "maxDepth"_a, "maxBytes"_a);
    c.def("ClearUndo", St(&PomadeApi::ClearUndo));

    // -- scalp, K1 queries ------------------------------------------------
    c.def("BindScalp", [](PomadeApiRef &self, In<float> const &points,
                          In<int> const &faceVertexCounts,
                          In<int> const &faceVertexIndices) {
        PomadeApi &api = self.Get();
        Rows(points.size(), 3, "points");
        int const pf = Len(points.size(), "points");
        int const fc = Len(faceVertexCounts.size(), "faceVertexCounts");
        int const ic = Len(faceVertexIndices.size(), "faceVertexIndices");
        Check(Unlocked([&] {
            return api.BindScalp(points.data(), pf, faceVertexCounts.data(), fc,
                                 faceVertexIndices.data(), ic);
        }));
    }, "points"_a, "faceVertexCounts"_a, "faceVertexIndices"_a);
    c.def("BindScalpSubset", [](PomadeApiRef &self, In<float> const &points,
                                In<int> const &faceVertexCounts,
                                In<int> const &faceVertexIndices,
                                In<int> const &activeFaces) {
        PomadeApi &api = self.Get();
        Rows(points.size(), 3, "points");
        int const pf = Len(points.size(), "points");
        int const fc = Len(faceVertexCounts.size(), "faceVertexCounts");
        int const ic = Len(faceVertexIndices.size(), "faceVertexIndices");
        int const ac = Len(activeFaces.size(), "activeFaces");
        Check(Unlocked([&] {
            return api.BindScalpSubset(points.data(), pf,
                                       faceVertexCounts.data(), fc,
                                       faceVertexIndices.data(), ic,
                                       activeFaces.data(), ac);
        }));
    }, "points"_a, "faceVertexCounts"_a, "faceVertexIndices"_a,
       "activeFaces"_a);
    c.def("ReadScalpFaceActive", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadScalpFaceActive(o, n, k);
        });
    });
    c.def("HasScalp", Plain(&PomadeApi::HasScalp));
    c.def("Raycast", [](PomadeApiRef &self, Arr3 origin, Arr3 dir) -> Hit {
        PomadeApi &api = self.Get();
        int hit = 0, face = -1;
        float uv[2] = {}, p[3] = {}, n[3] = {};
        Check(Unlocked([&] {
            return api.Raycast(origin.data(), dir.data(), &hit, &face, uv, p, n);
        }));
        return SurfaceHit(hit, face, uv, p, n);
    }, "origin"_a, "dir"_a);
    c.def("ClosestPoint", [](PomadeApiRef &self, Arr3 point) -> Hit {
        PomadeApi &api = self.Get();
        int hit = 0, face = -1;
        float uv[2] = {}, p[3] = {}, n[3] = {};
        Check(Unlocked([&] {
            return api.ClosestPoint(point.data(), &hit, &face, uv, p, n);
        }));
        return SurfaceHit(hit, face, uv, p, n);
    }, "p"_a);

    // -- graph ------------------------------------------------------------
    c.def("GraphAddNode", [](PomadeApiRef &self, int faceId, float u, float v) {
        PomadeApi &api = self.Get();
        int id = -1;
        Check(Unlocked([&] { return api.GraphAddNode(faceId, u, v, &id); }));
        return id;
    }, "faceId"_a, "u"_a, "v"_a);
    c.def("GraphCreateRegion", [](PomadeApiRef &self, In<int> const &nodeIds,
                                  In<int> const &faceIds, In<float> const &uvs) {
        PomadeApi &api = self.Get();
        int const n = Len(nodeIds.size(), "nodeIds");
        int const *faces = Exact(faceIds, nodeIds.size(), "faceIds");
        float const *uv = Exact(uvs, nodeIds.size() * 2, "uvs");
        int region = -1;
        Check(Unlocked([&] {
            return api.GraphCreateRegion(nodeIds.data(), faces, uv, n, &region);
        }));
        return region;
    }, "nodeIds"_a, "faceIds"_a, "uvs"_a);
    c.def("GraphMoveNode", St(&PomadeApi::GraphMoveNode),
          "nodeId"_a, "faceId"_a, "u"_a, "v"_a);
    c.def("GraphMoveNodes", [](PomadeApiRef &self, In<int> const &nodeIds,
                               In<int> const &faceIds, In<float> const &uvs) {
        PomadeApi &api = self.Get();
        int const n = Len(nodeIds.size(), "nodeIds");
        int const *faces = Exact(faceIds, nodeIds.size(), "faceIds");
        float const *uv = Exact(uvs, nodeIds.size() * 2, "uvs");
        Check(Unlocked([&] {
            return api.GraphMoveNodes(nodeIds.data(), faces, uv, n);
        }));
    }, "nodeIds"_a, "faceIds"_a, "uvs"_a);
    c.def("GraphConnect", [](PomadeApiRef &self, int a, int b) {
        PomadeApi &api = self.Get();
        int edge = -1;
        Check(Unlocked([&] { return api.GraphConnect(a, b, &edge); }));
        return edge;
    }, "a"_a, "b"_a);
    c.def("GraphSplitEdge", [](PomadeApiRef &self, int edgeId, int faceId,
                               float u, float v) {
        PomadeApi &api = self.Get();
        int node = -1;
        Check(Unlocked([&] {
            return api.GraphSplitEdge(edgeId, faceId, u, v, &node);
        }));
        return node;
    }, "edgeId"_a, "faceId"_a, "u"_a, "v"_a);
    c.def("GraphWeld", St(&PomadeApi::GraphWeld), "keep"_a, "drop"_a);
    c.def("GraphWeldAll", [](PomadeApiRef &self, float radius) {
        PomadeApi &api = self.Get();
        int welds = 0;
        Check(Unlocked([&] { return api.GraphWeldAll(radius, &welds); }));
        return welds;
    }, "radius"_a);
    c.def("GraphUnweld", [](PomadeApiRef &self, int nodeId) {
        // One new node per extra incident edge at most.
        PomadeApi &api = self.Get();
        int nodes = 0, edges = 0, regions = 0;
        Check(Unlocked([&] { return api.GetGraphCounts(&nodes, &edges, &regions); }));
        return IdsOnce(self, size_t(edges > 0 ? edges : 0) + 16, "GraphUnweld",
            [nodeId](PomadeApi &a, int *o, int cap, int *k) {
                return a.GraphUnweld(nodeId, o, cap, k);
            });
    }, "nodeId"_a);
    c.def("GraphDeleteEdge", St(&PomadeApi::GraphDeleteEdge), "edgeId"_a);
    c.def("GraphDeleteNode", St(&PomadeApi::GraphDeleteNode), "nodeId"_a);
    c.def("GraphSnapNode", [](PomadeApiRef &self, Arr3 p, float radius) {
        PomadeApi const &api = self.Get();
        return Unlocked([&] { return api.GraphSnapNode(p.data(), radius); });
    }, "p"_a, "radius"_a);
    c.def("GraphSnapEdge", [](PomadeApiRef &self, Arr3 p, float radius) {
        PomadeApi const &api = self.Get();
        return Unlocked([&] { return api.GraphSnapEdge(p.data(), radius); });
    }, "p"_a, "radius"_a);
    c.def("GraphGetNode", [](PomadeApiRef &self, int nodeId) {
        PomadeApi const &api = self.Get();
        int face = -1;
        float uv[2] = {}, p[3] = {};
        Check(Unlocked([&] { return api.GraphGetNode(nodeId, &face, uv, p); }));
        return std::make_tuple(face, Vec2(uv[0], uv[1]), V3(p));
    }, "nodeId"_a);
    c.def("GraphGetEdge", [](PomadeApiRef &self, int edgeId) {
        PomadeApi const &api = self.Get();
        int ids[2] = {-1, -1};
        Check(Unlocked([&] { return api.GraphGetEdge(edgeId, ids); }));
        return std::make_tuple(ids[0], ids[1]);
    }, "edgeId"_a);
    c.def("GraphGetNodeDisplayPosition", [](PomadeApiRef &self, int nodeId) {
        PomadeApi const &api = self.Get();
        float p[3] = {};
        Check(Unlocked([&] { return api.GraphGetNodeDisplayPosition(nodeId, p); }));
        return V3(p);
    }, "nodeId"_a);
    c.def("GraphLinkRegions", St(&PomadeApi::GraphLinkRegions), "r0"_a, "r1"_a);
    c.def("GraphUnlinkRegions", St(&PomadeApi::GraphUnlinkRegions),
          "r0"_a, "r1"_a);
    c.def("GraphStroke", [](PomadeApiRef &self, In<int> const &faceIds,
                            In<float> const &uvs, float snapRadius,
                            float simplifyEps) {
        // -> (node ids, closed, weldedStart, weldedEnd)
        PomadeApi &api = self.Get();
        int const samples = Len(faceIds.size(), "faceIds");
        float const *uv = Exact(uvs, faceIds.size() * 2, "uvs");
        Buf<int> nodes(size_t(samples) + 16);
        int count = 0, closed = 0, weldedStart = 0, weldedEnd = 0;
        Check(Unlocked([&] {
            return api.GraphStroke(faceIds.data(), uv, samples, snapRadius,
                                   simplifyEps, nodes.data(), nodes.cap(),
                                   &count, &closed, &weldedStart, &weldedEnd);
        }));
        if (count < 0 || count > nodes.cap()) {
            throw std::runtime_error("GraphStroke: the node chain overflows");
        }
        return std::make_tuple(nodes.Array(size_t(count)), closed != 0,
                               weldedStart != 0, weldedEnd != 0);
    }, "faceIds"_a, "uvs"_a, "snapRadius"_a, "simplifyEps"_a);
    c.def("GraphMirrorX", [](PomadeApiRef &self) {
        // (pairs, 2): (oldId, newId) per mirrored node.
        PomadeApi &api = self.Get();
        int nodes = 0, edges = 0, regions = 0;
        Check(Unlocked([&] { return api.GetGraphCounts(&nodes, &edges, &regions); }));
        size_t const cap = size_t(nodes > 0 ? nodes : 0) + 16;
        Buf<int> pairs{cap * 2};
        int count = 0;
        Check(Unlocked([&] {
            return api.GraphMirrorX(pairs.data(), Len(cap, "pairs"), &count);
        }));
        if (count < 0 || size_t(count) > cap) {
            throw std::runtime_error("GraphMirrorX: the pairs overflow");
        }
        return pairs.Array(size_t(count), 2);
    });
    c.def("SetSnapRadius", St(&PomadeApi::SetSnapRadius), "radius"_a);
    c.def("GetSnapRadius", Plain(&PomadeApi::GetSnapRadius));
    c.def("SetMirrorX", St(&PomadeApi::SetMirrorX), "on"_a);
    c.def("GetMirrorX", Plain(&PomadeApi::GetMirrorX));
    c.def("Rasterise", St(&PomadeApi::Rasterise));
    c.def("RegionAtSurface", Plain(&PomadeApi::RegionAtSurface),
          "faceId"_a, "u"_a, "v"_a);
    c.def("GetMapVersion", Plain(&PomadeApi::GetMapVersion));
    c.def("GetGraphCounts", [](PomadeApiRef &self) {
        PomadeApi const &api = self.Get();
        int nodes = 0, edges = 0, regions = 0;
        Check(Unlocked([&] { return api.GetGraphCounts(&nodes, &edges, &regions); }));
        return std::make_tuple(nodes, edges, regions);
    });
    c.def("GetRegionStats", [](PomadeApiRef &self) {
        PomadeApi const &api = self.Get();
        int regions = 0, uncovered = 0, intersected = 0;
        Check(Unlocked([&] {
            return api.GetRegionStats(&regions, &uncovered, &intersected);
        }));
        return std::make_tuple(regions, uncovered, intersected);
    });
    c.def("ReadFaceRegions", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadFaceRegions(o, n, k);
        });
    });
    c.def("ReadFaceRegionIds", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadFaceRegionIds(o, n, k);
        });
    });
    c.def("ReadGraphNodes", [](PomadeApiRef &self) {
        // -> (faceIds (n,), uv (n, 2), p (n, 3))
        PomadeApi &api = self.Get();
        int count = 0;
        Check(Unlocked([&] {
            return api.ReadGraphNodes(nullptr, nullptr, nullptr, 0, &count);
        }));
        Buf<int> faces{size_t(count)};
        Buf<float> uv{size_t(count) * 2}, p{size_t(count) * 3};
        int filled = 0;
        Check(Unlocked([&] {
            return api.ReadGraphNodes(faces.data(), uv.data(), p.data(), count,
                                      &filled);
        }));
        return std::make_tuple(faces.Array(size_t(filled)),
                               uv.Array(size_t(filled), 2),
                               p.Array(size_t(filled), 3));
    });
    c.def("ReadGraphEdges", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadGraphEdges(o, n, k);
        }, 2);
    });
    c.def("ReadRegionColors", [](PomadeApiRef &self) {
        return ProbeRead<float>(self, [](PomadeApi &a, float *o, int n, int *k) {
            return a.ReadRegionColors(o, n, k);
        }, 3);
    });
    c.def("ReadRegionLoops", [](PomadeApiRef &self) {
        // -> (per-region node counts, flattened stable node ids)
        PomadeApi &api = self.Get();
        int regions = 0, indices = 0;
        Check(Unlocked([&] {
            return api.ReadRegionLoops(nullptr, 0, nullptr, 0, &regions, &indices);
        }));
        Buf<int> counts{size_t(regions)}, ids{size_t(indices)};
        int r = 0, i = 0;
        Check(Unlocked([&] {
            return api.ReadRegionLoops(counts.data(), regions, ids.data(),
                                       indices, &r, &i);
        }));
        return std::make_tuple(counts.Array(size_t(r)), ids.Array(size_t(i)));
    });

    // -- tube 0 (Tube mode) -----------------------------------------------
    c.def("BuildTubeFromRegion", St(&PomadeApi::BuildTubeFromRegion),
          "regionId"_a, "centerCount"_a, "ringVerts"_a, "length"_a);
    c.def("MoveCenterCV", St(&PomadeApi::MoveCenterCV),
          "cv"_a, "dx"_a, "dy"_a, "dz"_a);
    c.def("InsertCenterCV", St(&PomadeApi::InsertCenterCV), "atIndex"_a);
    c.def("DeleteCenterCV", St(&PomadeApi::DeleteCenterCV), "index"_a);
    c.def("SetTubeLength", St(&PomadeApi::SetTubeLength), "length"_a);
    c.def("MatchSurface", St(&PomadeApi::MatchSurface));
    c.def("GetCenterCVCount", Plain(&PomadeApi::GetCenterCVCount));
    c.def("GetCenterCV", [](PomadeApiRef &self, int cv) {
        PomadeApi &api = self.Get();
        float p[3] = {};
        Check(Unlocked([&] { return api.GetCenterCV(cv, p); }));
        return V3(p);
    }, "cv"_a);
    c.def("GetSectionCount", Plain(&PomadeApi::GetSectionCount));
    c.def("GetSection", [](PomadeApiRef &self, int ring) {
        // -> (t, uv (ringVerts, 2), scale, twist)
        return ReadSection(self, 0, ring, false);
    }, "ring"_a);
    c.def("MoveSectionRing", St(&PomadeApi::MoveSectionRing),
          "ring"_a, "du"_a, "dv"_a);
    c.def("ScaleSectionRing", St(&PomadeApi::ScaleSectionRing),
          "ring"_a, "scale"_a);
    c.def("TwistSectionRing", St(&PomadeApi::TwistSectionRing),
          "ring"_a, "radians"_a);
    c.def("MoveSectionCV", St(&PomadeApi::MoveSectionCV),
          "ring"_a, "slot"_a, "du"_a, "dv"_a);
    c.def("AddSectionRing", [](PomadeApiRef &self, float t) {
        PomadeApi &api = self.Get();
        int rings = 0;
        Check(Unlocked([&] { return api.AddSectionRing(t, &rings); }));
        return rings;
    }, "t"_a);
    c.def("RemoveSectionRing", St(&PomadeApi::RemoveSectionRing), "ring"_a);
    c.def("CopySectionRing", St(&PomadeApi::CopySectionRing), "src"_a, "dst"_a);
    c.def("SetSoftSelection", St(&PomadeApi::SetSoftSelection),
          "center"_a, "radius"_a);
    c.def("GetSoftSelection", [](PomadeApiRef &self) {
        PomadeApi &api = self.Get();
        float center = 0.0f, radius = 0.0f;
        Check(Unlocked([&] { return api.GetSoftSelection(&center, &radius); }));
        return std::make_tuple(center, radius);
    });
    c.def("RelaxCenter", St(&PomadeApi::RelaxCenter),
          "strength"_a, "iterations"_a);
    c.def("SnapRootToScalp", St(&PomadeApi::SnapRootToScalp));
    c.def("SetDisplaySegments", St(&PomadeApi::SetDisplaySegments),
          "segments"_a);
    c.def("GetDisplaySegments", Plain(&PomadeApi::GetDisplaySegments));
    c.def("SetTubeRegionId", St(&PomadeApi::SetTubeRegionId), "regionId"_a);
    c.def("GetTubeRegionId", Plain(&PomadeApi::GetTubeRegionId));
    c.def("ReadTubeRegionFaces", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadTubeRegionFaces(o, n, k);
        });
    });

    // -- Fill mode, guides --------------------------------------------------
    c.def("SetFillParams", [](PomadeApiRef &self, float density, int cvCount,
                              int seed, float edgeBias,
                              std::optional<In<float>> const &profilePairs) {
        // profilePairs: flattened (position, value) pairs; None for none.
        PomadeApi &api = self.Get();
        float const *pairs = profilePairs ? profilePairs->data() : nullptr;
        int const floats =
            profilePairs ? Len(profilePairs->size(), "profilePairs") : 0;
        Check(Unlocked([&] {
            return api.SetFillParams(density, cvCount, seed, edgeBias, pairs,
                                     floats);
        }));
    }, "density"_a, "cvCount"_a, "seed"_a, "edgeBias"_a,
       "profilePairs"_a = nb::none());
    c.def("GetFillParams", [](PomadeApiRef &self) {
        // -> (density, cvCount, seed, edgeBias, flattened profile pairs)
        PomadeApi &api = self.Get();
        float density = 0.0f, edgeBias = 0.0f;
        int cvCount = 0, seed = 0, floats = 0;
        Check(Unlocked([&] {
            return api.GetFillParams(&density, &cvCount, &seed, &edgeBias,
                                     nullptr, 0, &floats);
        }));
        Buf<float> profile{size_t(floats)};
        int filled = 0;
        Check(Unlocked([&] {
            return api.GetFillParams(&density, &cvCount, &seed, &edgeBias,
                                     profile.data(), floats, &filled);
        }));
        return std::make_tuple(density, cvCount, seed, edgeBias,
                               profile.Array(size_t(filled)));
    });
    c.def("SetOutputSettings", St(&PomadeApi::SetOutputSettings),
          "enabled"_a, "densityMultiplier"_a, "width"_a);
    c.def("GetOutputSettings", [](PomadeApiRef &self) {
        // -> (enabled, densityMultiplier, width)
        PomadeApi const &api = self.Get();
        int enabled = 0;
        float multiplier = 0.0f, width = 0.0f;
        Check(Unlocked([&] {
            return api.GetOutputSettings(&enabled, &multiplier, &width);
        }));
        return std::make_tuple(enabled, multiplier, width);
    });
    c.def("SetPreviewFraction", St(&PomadeApi::SetPreviewFraction),
          "fraction"_a);
    c.def("GetPreviewFraction", Plain(&PomadeApi::GetPreviewFraction));
    c.def("SetFreezeRoots", St(&PomadeApi::SetFreezeRoots), "on"_a);
    c.def("GetFreezeRoots", Plain(&PomadeApi::GetFreezeRoots));
    c.def("RefillGuides", St(&PomadeApi::RefillGuides), "fraction"_a);
    c.def("GenerateGuides", St(&PomadeApi::GenerateGuides), "fraction"_a);
    c.def("ClearGeneratedCurves", St(&PomadeApi::ClearGeneratedCurves));
    c.def("SetGeneratedCurvesVisible", St(&PomadeApi::SetGeneratedCurvesVisible),
          "visible"_a);
    c.def("GetGeneratedCurvesVisible", [](PomadeApiRef &self) {
        PomadeApi const &api = self.Get();
        int visible = 0;
        Check(Unlocked([&] { return api.GetGeneratedCurvesVisible(&visible); }));
        return visible;
    });
    c.def("GetGuideCounts", [](PomadeApiRef &self) {
        // -> (guides, cv per guide)
        PomadeApi const &api = self.Get();
        int guides = 0, cv = 0;
        Check(Unlocked([&] { return api.GetGuideCounts(&guides, &cv); }));
        return std::make_tuple(guides, cv);
    });
    c.def("ReadRefillDrops", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadRefillDrops(o, n, k);
        });
    });
    c.def("GetRefillDropReason", [](PomadeApiRef &self, int index) {
        PomadeApi const &api = self.Get();
        char const *reason = api.GetRefillDropReason(index);
        return std::string(reason ? reason : "");
    }, "index"_a);
    c.def("ReadGuidePreview", [](PomadeApiRef &self) {
        // -> (points (total cvs, 3), per-guide cv counts)
        PomadeApi &api = self.Get();
        for (int attempt = 0;; ++attempt) {
            int guides = 0;
            Check(Unlocked([&] {
                return api.ReadGuidePreview(nullptr, 0, nullptr, 0, &guides);
            }));
            Buf<int> counts{size_t(guides)};
            int again = 0;
            Check(Unlocked([&] {
                return api.ReadGuidePreview(nullptr, 0, counts.data(), guides,
                                            &again);
            }));
            size_t cvs = 0;
            for (int g = 0; g < guides && again == guides; ++g) {
                cvs += size_t(counts.data()[g] > 0 ? counts.data()[g] : 0);
            }
            Buf<float> points{cvs * 3};
            int last = 0;
            UsdGenStatus const status = Unlocked([&] {
                return api.ReadGuidePreview(points.data(), points.cap(),
                                            counts.data(), guides, &last);
            });
            if (status.ok() && again == guides && last == guides) {
                return std::make_tuple(points.Array(cvs, 3),
                                       counts.Array(size_t(guides)));
            }
            if (attempt == 3) {
                Check(status);
                throw std::runtime_error(
                    "ReadGuidePreview: the guide set kept changing");
            }
        }
    });
    c.def("ReadGuideRoots", [](PomadeApiRef &self) {
        // -> (faceIds (n,), positions (n, 3), root-plane coords (n, 2))
        PomadeApi &api = self.Get();
        int count = 0;
        Check(Unlocked([&] {
            return api.ReadGuideRoots(nullptr, nullptr, nullptr, 0, &count);
        }));
        Buf<int> faces{size_t(count)};
        Buf<float> xyz{size_t(count) * 3}, ru{size_t(count) * 2};
        int filled = 0;
        Check(Unlocked([&] {
            return api.ReadGuideRoots(faces.data(), xyz.data(), ru.data(), count,
                                      &filled);
        }));
        return std::make_tuple(faces.Array(size_t(filled)),
                               xyz.Array(size_t(filled), 3),
                               ru.Array(size_t(filled), 2));
    });

    // -- pick ---------------------------------------------------------------
    c.def("Pick", [](PomadeApiRef &self, In<float> const &viewProj, int w,
                     int h, float x, float y, float radiusPx,
                     unsigned int kindMask)
              -> std::optional<std::tuple<unsigned int, int, int, float, float>> {
        // -> None, or (kind, index, subIndex, distPx, depth)
        PomadeApi &api = self.Get();
        float const *vp = Exact(viewProj, 16, "viewProj");
        int hit = 0, index = -1, subIndex = -1;
        unsigned int kind = 0;
        float dist = 0.0f, depth = 0.0f;
        Check(Unlocked([&] {
            return api.Pick(vp, w, h, x, y, radiusPx, kindMask, &hit, &kind,
                            &index, &subIndex, &dist, &depth);
        }));
        if (!hit) {
            return std::nullopt;
        }
        return std::make_tuple(kind, index, subIndex, dist, depth);
    }, "viewProj"_a, "w"_a, "h"_a, "x"_a, "y"_a, "radiusPx"_a, "kindMask"_a);

    // -- hierarchy, sculpt --------------------------------------------------
    c.def("SubdivideTube", [](PomadeApiRef &self, int tubeId, int count,
                              char const *splitMode, int seed) {
        return IdsOnce(self, size_t(count > 0 ? count : 0) + 64, "SubdivideTube",
            [&](PomadeApi &a, int *o, int cap, int *k) {
                return a.SubdivideTube(tubeId, count, splitMode, seed, o, cap, k);
            });
    }, "tubeId"_a, "count"_a, "splitMode"_a, "seed"_a);
    c.def("MergeChildren", St(&PomadeApi::MergeChildren), "tubeId"_a);
    c.def("MergeSelected", [](PomadeApiRef &self, In<int> const &tubeIds) {
        PomadeApi &api = self.Get();
        int const n = Len(tubeIds.size(), "tubeIds");
        int kept = -1;
        Check(Unlocked([&] { return api.MergeSelected(tubeIds.data(), n, &kept); }));
        return kept;
    }, "tubeIds"_a);
    c.def("GetTubeCount", Plain(&PomadeApi::GetTubeCount));
    c.def("GetTubeLevel", Plain(&PomadeApi::GetTubeLevel), "tubeId"_a);
    c.def("GetTubeChildren", [](PomadeApiRef &self, int tubeId) {
        return ProbeRead<int>(self, [tubeId](PomadeApi &a, int *o, int n, int *k) {
            return a.GetTubeChildren(tubeId, o, n, k);
        });
    }, "tubeId"_a);
    c.def("GetTubeCenterCount", Plain(&PomadeApi::GetTubeCenterCount),
          "tubeId"_a);
    c.def("GetTubeCenterCV", [](PomadeApiRef &self, int tubeId, int cv) {
        PomadeApi const &api = self.Get();
        float p[3] = {};
        Check(Unlocked([&] { return api.GetTubeCenterCV(tubeId, cv, p); }));
        return V3(p);
    }, "tubeId"_a, "cv"_a);
    c.def("GetTubeCenterHandle", [](PomadeApiRef &self, int tubeId, int cv) {
        PomadeApi const &api = self.Get();
        float p[3] = {};
        Check(Unlocked([&] { return api.GetTubeCenterHandle(tubeId, cv, p); }));
        return V3(p);
    }, "tubeId"_a, "cv"_a);
    c.def("MoveTubeCenterCV", St(&PomadeApi::MoveTubeCenterCV),
          "tubeId"_a, "cv"_a, "dx"_a, "dy"_a, "dz"_a);
    c.def("TranslateTube", St(&PomadeApi::TranslateTube),
          "tubeId"_a, "dx"_a, "dy"_a, "dz"_a);
    c.def("ReadTubeDeltas", [](PomadeApiRef &self, int tubeId) {
        // (cvs, 3): du, dv, dw per center CV.
        return ProbeRead<float>(self,
            [tubeId](PomadeApi &a, float *o, int n, int *k) {
                return a.ReadTubeDeltas(tubeId, o, n, k);
            }, 3, true);
    }, "tubeId"_a);
    c.def("SetLockParents", St(&PomadeApi::SetLockParents), "tubeId"_a, "on"_a);
    c.def("SetLockChildren", St(&PomadeApi::SetLockChildren),
          "tubeId"_a, "on"_a);
    c.def("GroupTubes", [](PomadeApiRef &self, In<int> const &tubeIds,
                           int makeTransient) {
        PomadeApi &api = self.Get();
        int const n = Len(tubeIds.size(), "tubeIds");
        int parent = 0;
        Check(Unlocked([&] {
            return api.GroupTubes(tubeIds.data(), n, makeTransient, &parent);
        }));
        return parent;
    }, "tubeIds"_a, "makeTransient"_a);
    c.def("MakePersistent", St(&PomadeApi::MakePersistent), "tubeId"_a);
    c.def("SculptStroke", [](PomadeApiRef &self, int tubeId, char const *brush,
                             In<int> const &cvIds, In<float> const &deltas,
                             int preserveLength, int mirrorX) {
        // deltas: 3 floats per entry of cvIds.
        PomadeApi &api = self.Get();
        int const n = Len(cvIds.size(), "cvIds");
        float const *d = Exact(deltas, cvIds.size() * 3, "deltas");
        Check(Unlocked([&] {
            return api.SculptStroke(tubeId, brush, cvIds.data(), d, n,
                                    preserveLength, mirrorX);
        }));
    }, "tubeId"_a, "brush"_a, "cvIds"_a, "deltas"_a, "preserveLength"_a,
       "mirrorX"_a);
    c.def("ReadSmoothnessScores", [](PomadeApiRef &self) {
        return ProbeRead<float>(self, [](PomadeApi &a, float *o, int n, int *k) {
            return a.ReadSmoothnessScores(o, n, k);
        });
    });
    c.def("CheckRootIntersections", St(&PomadeApi::CheckRootIntersections));
    c.def("ReadIntersectedTubes", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadIntersectedTubes(o, n, k);
        });
    });
    c.def("ReadTubeIds", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadTubeIds(o, n, k);
        });
    });
    c.def("ReadL1TubeIds", [](PomadeApiRef &self) {
        return ProbeRead<int>(self, [](PomadeApi &a, int *o, int n, int *k) {
            return a.ReadL1TubeIds(o, n, k);
        });
    });
    c.def("TubeForRegion", Plain(&PomadeApi::TubeForRegion), "regionId"_a);
    c.def("RegionForTube", Plain(&PomadeApi::RegionForTube), "tubeId"_a);
    c.def("SyncRegionTubes", [](PomadeApiRef &self) {
        // -> (rebuilt, removed)
        PomadeApi &api = self.Get();
        int rebuilt = 0, removed = 0;
        Check(Unlocked([&] { return api.SyncRegionTubes(&rebuilt, &removed); }));
        return std::make_tuple(rebuilt, removed);
    });
    c.def("ImportLockedTube", [](PomadeApiRef &self, int parentId,
                                 In<float> const &cx, In<float> const &cy,
                                 In<float> const &cz, In<float> const &secT,
                                 In<float> const &secU, In<float> const &secV,
                                 int ringVerts) {
        // secU/secV: nSec * ringVerts, row-major.
        PomadeApi &api = self.Get();
        int const nCv = Len(cx.size(), "cx");
        float const *y = Exact(cy, cx.size(), "cy");
        float const *z = Exact(cz, cx.size(), "cz");
        int const nSec = Len(secT.size(), "secT");
        size_t const slots = secT.size() * size_t(ringVerts > 0 ? ringVerts : 0);
        float const *u = Exact(secU, slots, "secU");
        float const *v = Exact(secV, slots, "secV");
        int tube = -1;
        Check(Unlocked([&] {
            return api.ImportLockedTube(parentId, cx.data(), y, z, nCv,
                                        secT.data(), u, v, nSec, ringVerts,
                                        &tube);
        }));
        return tube;
    }, "parentId"_a, "cx"_a, "cy"_a, "cz"_a, "secT"_a, "secU"_a, "secV"_a,
       "ringVerts"_a);
    c.def("ImportSweptMesh", [](PomadeApiRef &self, int parentId,
                                In<float> const &points, int ringCount,
                                int ringVerts) {
        // points: ringCount * ringVerts world points, ring-major.
        PomadeApi &api = self.Get();
        size_t const slots = size_t(ringCount > 0 ? ringCount : 0) *
                             size_t(ringVerts > 0 ? ringVerts : 0);
        float const *p = Exact(points, slots * 3, "points");
        int tube = -1;
        Check(Unlocked([&] {
            return api.ImportSweptMesh(parentId, p, ringCount, ringVerts, &tube);
        }));
        return tube;
    }, "parentId"_a, "points"_a, "ringCount"_a, "ringVerts"_a);
    c.def("GetTubeSectionCount", Plain(&PomadeApi::GetTubeSectionCount),
          "tubeId"_a);
    c.def("GetTubeSection", [](PomadeApiRef &self, int tubeId, int ring) {
        // -> (t, uv (ringVerts, 2), scale, twist)
        return ReadSection(self, tubeId, ring, true);
    }, "tubeId"_a, "ring"_a);
    c.def("IsTubeImported", Plain(&PomadeApi::IsTubeImported), "tubeId"_a);

    // -- viewport publication -------------------------------------------
    c.def("GetModelId", Plain(&PomadeApi::GetModelId));
    c.def("Activate", St(&PomadeApi::Activate));
    c.def_static("Deactivate", [] { Check(Unlocked([] { return PomadeApi::Deactivate(); })); });
    c.def("Publish", Plain(&PomadeApi::Publish), "dirtyMask"_a,
          "Indices that published something, -1 on error.");
    c.def("SetRingDisplay", St(&PomadeApi::SetRingDisplay), "mode"_a);
    c.def("GetRingDisplay", Plain(&PomadeApi::GetRingDisplay));
    c.def("SetAmplifiedHair", St(&PomadeApi::SetAmplifiedHair), "show"_a);
    c.def("GetAmplifiedHair", Plain(&PomadeApi::GetAmplifiedHair));
    c.def("SetLevelDisplay", St(&PomadeApi::SetLevelDisplay),
          "level"_a, "visible"_a, "xray"_a);
    c.def("GetLevelDisplay", [](PomadeApiRef &self, int level) {
        // -> (visible, xray)
        PomadeApi const &api = self.Get();
        int visible = 0, xray = 0;
        Check(Unlocked([&] { return api.GetLevelDisplay(level, &visible, &xray); }));
        return std::make_tuple(visible, xray);
    }, "level"_a);
    c.def("SetFocusLevel", St(&PomadeApi::SetFocusLevel), "level"_a);
    c.def("GetFocusLevel", Plain(&PomadeApi::GetFocusLevel));
    c.def("SetActiveCutEnabled", St(&PomadeApi::SetActiveCutEnabled),
          "enabled"_a);
    c.def("GetActiveCutEnabled", Plain(&PomadeApi::GetActiveCutEnabled));
    c.def("SetTubeExpanded", St(&PomadeApi::SetTubeExpanded),
          "tubeId"_a, "expanded"_a);
    c.def("GetTubeExpanded", Plain(&PomadeApi::GetTubeExpanded), "tubeId"_a);
    c.def("IsTubeVisible", Plain(&PomadeApi::IsTubeVisible), "tubeId"_a);
    c.def("SetDisplayScale", St(&PomadeApi::SetDisplayScale),
          "worldPerPixel"_a);
    c.def("GetDisplayScale", [](PomadeApiRef &self) {
        PomadeApi const &api = self.Get();
        float worldPerPixel = 0.0f;
        Check(Unlocked([&] { return api.GetDisplayScale(&worldPerPixel); }));
        return worldPerPixel;
    });
    c.def("SetDisplayPolicy", St(&PomadeApi::SetDisplayPolicy),
          "mode"_a, "subMode"_a, "focusLevel"_a);
    c.def("GetLevelDraw", [](PomadeApiRef &self, int level) {
        // -> (xrayOpacity, centers)
        PomadeApi const &api = self.Get();
        float xray = 0.0f;
        int centers = 0;
        Check(Unlocked([&] { return api.GetLevelDraw(level, &xray, &centers); }));
        return std::make_tuple(xray, centers);
    }, "level"_a);
    c.def("SetGroomPath", St(&PomadeApi::SetGroomPath), "path"_a);
    c.def("GetGroomPath", [](PomadeApiRef &self) {
        return ReadText(self, [](PomadeApi &a, char *o, int cap) {
            return a.GetGroomPath(o, cap);
        });
    });
    c.def("GetPublishedLevelInfo", [](PomadeApiRef &self, int level) {
        // -> (faceCount, pointCount, tubeCount)
        PomadeApi const &api = self.Get();
        int faces = 0, points = 0, tubes = 0;
        Check(Unlocked([&] {
            return api.GetPublishedLevelInfo(level, &faces, &points, &tubes);
        }));
        return std::make_tuple(faces, points, tubes);
    }, "level"_a);

    // -- selection, hover -----------------------------------------------
    c.def("SelectClear", St(&PomadeApi::SelectClear), "kindMask"_a);
    c.def("SelectSet", SelectItems(&PomadeApi::SelectSet), "kind"_a, "ids"_a,
          "subIds"_a = nb::none(), "subSubIds"_a = nb::none());
    c.def("SelectAdd", SelectItems(&PomadeApi::SelectAdd), "kind"_a, "ids"_a,
          "subIds"_a = nb::none(), "subSubIds"_a = nb::none());
    c.def("SelectToggle", SelectItems(&PomadeApi::SelectToggle), "kind"_a,
          "ids"_a, "subIds"_a = nb::none(), "subSubIds"_a = nb::none());
    c.def("SelectRect", [](PomadeApiRef &self, In<float> const &viewProj,
                           int w, int h, float x0, float y0, float x1, float y1,
                           unsigned int kindMask, int mode) {
        PomadeApi &api = self.Get();
        float const *vp = Exact(viewProj, 16, "viewProj");
        Check(Unlocked([&] {
            return api.SelectRect(vp, w, h, x0, y0, x1, y1, kindMask, mode);
        }));
    }, "viewProj"_a, "w"_a, "h"_a, "x0"_a, "y0"_a, "x1"_a, "y1"_a,
       "kindMask"_a, "mode"_a);
    c.def("SelectPolygon", [](PomadeApiRef &self, In<float> const &viewProj,
                              int w, int h, In<float> const &xy,
                              unsigned int kindMask, int mode) {
        // xy: (x, y) pixel pairs.
        PomadeApi &api = self.Get();
        float const *vp = Exact(viewProj, 16, "viewProj");
        int const n = Rows(xy.size(), 2, "xy");
        Check(Unlocked([&] {
            return api.SelectPolygon(vp, w, h, xy.data(), n, kindMask, mode);
        }));
    }, "viewProj"_a, "w"_a, "h"_a, "xy"_a, "kindMask"_a, "mode"_a);
    c.def("SetHover", St(&PomadeApi::SetHover),
          "kind"_a, "id"_a, "subId"_a, "subSubId"_a);
    c.def("GetHover", [](PomadeApiRef &self) {
        // -> (kind, id, subId, subSubId)
        PomadeApi const &api = self.Get();
        unsigned int kind = 0;
        int id = -1, sub = -1, subSub = -1;
        Check(Unlocked([&] { return api.GetHover(&kind, &id, &sub, &subSub); }));
        return std::make_tuple(kind, id, sub, subSub);
    });
    c.def("ReadSelection", [](PomadeApiRef &self, unsigned int kind) {
        // -> (ids, subIds, subSubIds), ascending
        PomadeApi const &api = self.Get();
        for (int attempt = 0;; ++attempt) {
            int count = 0;
            Check(Unlocked([&] {
                return api.ReadSelection(kind, nullptr, nullptr, nullptr, 0,
                                         &count);
            }));
            Buf<int> ids{size_t(count)}, sub{size_t(count)}, subSub{size_t(count)};
            int filled = 0;
            UsdGenStatus const status = Unlocked([&] {
                return api.ReadSelection(kind, ids.data(), sub.data(),
                                         subSub.data(), count, &filled);
            });
            if (status.ok() && filled == count) {
                return std::make_tuple(ids.Array(size_t(count)),
                                       sub.Array(size_t(count)),
                                       subSub.Array(size_t(count)));
            }
            if (attempt == 3) {
                Check(status);
                throw std::runtime_error("ReadSelection: the selection kept changing");
            }
        }
    }, "kind"_a);
    c.def("GetSelectionCount", Plain(&PomadeApi::GetSelectionCount),
          "kindMask"_a);
    c.def("GetSelectionBounds", [](PomadeApiRef &self) {
        // -> (min, max); RuntimeError when nothing selected has a position.
        PomadeApi const &api = self.Get();
        float lo[3] = {}, hi[3] = {};
        Check(Unlocked([&] { return api.GetSelectionBounds(lo, hi); }));
        return std::make_tuple(V3(lo), V3(hi));
    });
    c.def("PickItem", [](PomadeApiRef &self, In<float> const &viewProj, int w,
                         int h, float x, float y, float radiusPx,
                         unsigned int kindMask) -> PickItemHit {
        // -> None, or (kind, id, subId, subSubId)
        PomadeApi &api = self.Get();
        float const *vp = Exact(viewProj, 16, "viewProj");
        int hit = 0, id = -1, sub = -1, subSub = -1;
        unsigned int kind = 0;
        Check(Unlocked([&] {
            return api.PickItem(vp, w, h, x, y, radiusPx, kindMask, &hit,
                                &kind, &id, &sub, &subSub);
        }));
        if (!hit) {
            return std::nullopt;
        }
        return std::make_tuple(kind, id, sub, subSub);
    }, "viewProj"_a, "w"_a, "h"_a, "x"_a, "y"_a, "radiusPx"_a, "kindMask"_a);

    // -- gizmo, brush ring --------------------------------------------------
    c.def("SetGizmo", [](PomadeApiRef &self, int kind, Arr3 origin,
                         In<float> const &frame, float sizeWorld,
                         int activeHandle) {
        // frame: the u, v, w axes, 3 floats each.
        PomadeApi &api = self.Get();
        float const *f = Exact(frame, 9, "frame");
        Check(Unlocked([&] {
            return api.SetGizmo(kind, origin.data(), f, sizeWorld, activeHandle);
        }));
    }, "kind"_a, "origin"_a, "frame"_a, "sizeWorld"_a, "activeHandle"_a);
    c.def("SetGizmoEx", [](PomadeApiRef &self, int kind, Arr3 origin,
                           In<float> const &frame, float sizeWorld,
                           int activeHandle, unsigned int allowedMask) {
        PomadeApi &api = self.Get();
        float const *f = Exact(frame, 9, "frame");
        Check(Unlocked([&] {
            return api.SetGizmoEx(kind, origin.data(), f, sizeWorld,
                                  activeHandle, allowedMask);
        }));
    }, "kind"_a, "origin"_a, "frame"_a, "sizeWorld"_a, "activeHandle"_a,
       "allowedMask"_a);
    c.def("GetGizmo", [](PomadeApiRef &self) {
        // -> (kind, origin, frame (3, 3), sizeWorld, activeHandle)
        PomadeApi const &api = self.Get();
        int kind = 0, active = -1;
        float origin[3] = {}, size = 0.0f;
        Buf<float> frame{9};
        Check(Unlocked([&] {
            return api.GetGizmo(&kind, origin, frame.data(), &size, &active);
        }));
        return std::make_tuple(kind, V3(origin), frame.Array(3, 3), size, active);
    });
    c.def("GetGizmoAllowedMask", [](PomadeApiRef &self) {
        PomadeApi const &api = self.Get();
        unsigned int mask = 0;
        Check(Unlocked([&] { return api.GetGizmoAllowedMask(&mask); }));
        return mask;
    });
    c.def("SetBrushRing", [](PomadeApiRef &self, std::optional<Arr3> center,
                             std::optional<Arr3> normal, float radiusWorld) {
        // A radius <= 0 clears the ring.
        PomadeApi &api = self.Get();
        Check(Unlocked([&] {
            return api.SetBrushRing(center ? center->data() : nullptr,
                                    normal ? normal->data() : nullptr,
                                    radiusWorld);
        }));
    }, "center"_a.none(), "normal"_a.none(), "radiusWorld"_a);
    c.def("GetBrushRing", [](PomadeApiRef &self) {
        // -> (active, center, normal, radius)
        PomadeApi const &api = self.Get();
        int active = 0;
        float center[3] = {}, normal[3] = {}, radius = 0.0f;
        Check(Unlocked([&] {
            return api.GetBrushRing(&active, center, normal, &radius);
        }));
        return std::make_tuple(active, V3(center), V3(normal), radius);
    });

    // -- gestures, history ----------------------------------------------
    c.def("BeginGesture", St(&PomadeApi::BeginGesture), "label"_a);
    c.def("EndGesture", St(&PomadeApi::EndGesture));
    c.def("CancelGesture", [](PomadeApiRef &self) {
        // -> the dirty bits to publish
        PomadeApi &api = self.Get();
        unsigned int dirty = 0;
        Check(Unlocked([&] { return api.CancelGesture(&dirty); }));
        return dirty;
    });
    c.def("GetGestureDepth", Plain(&PomadeApi::GetGestureDepth));
    c.def("Redo", [](PomadeApiRef &self) {
        PomadeApi &api = self.Get();
        unsigned int dirty = 0;
        Check(Unlocked([&] { return api.Redo(&dirty); }));
        return dirty;
    });
    c.def("GetRedoDepth", Plain(&PomadeApi::GetRedoDepth));
    c.def("GetUndoLabel", [](PomadeApiRef &self, int depth) {
        return ReadText(self, [depth](PomadeApi &a, char *o, int cap) {
            return a.GetUndoLabel(depth, o, cap);
        });
    }, "depth"_a);
}

}  // namespace usdGenApp
