// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// usdGenApp._usdGenApp: brush, overlay, groom-stats and playback-status
// bindings (step 13.3, B3) over usdGenApp/brush/brushFacade.h and
// usdGenApp/playback/playbackStatus.h. Methods keep the facade names;
// out-parameters become return values; negative facade codes raise
// RuntimeError. Arrays in are C-contiguous buffers read in place; arrays
// out are numpy copies, or are written in place into an optional out=.

#include "usdGenApp/brush/brushFacade.h"
#include "usdGenApp/playback/playbackStatus.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace usdGenApp {

namespace {

// usdGenBrushApi.h's mode, falloff and colour-map codes.
enum class BrushMode : int { Set = 0, Add = 1, Smooth = 2, Erase = 3 };
enum class BrushFalloff : int { Constant = 0, Linear = 1, Smooth = 2 };
enum class BrushColorMap : int { Heat = 0, Gray = 1 };

template <class T>
using InArray = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;
template <class T>
using OutArray = nb::ndarray<T, nb::c_contig, nb::device::cpu>;
template <class T>
using NpArray = nb::ndarray<nb::numpy, T, nb::ndim<1>>;

// The Python object owns its facade through this holder: the delete runs
// BrushMesh/BrushStroke's own operator delete in usdGenApp, whereas
// nanobind's take_ownership would free with this module's global delete.
// A holder from FromCtypesHandle does not own (migration only, 13.4).
template <class T>
class Holder {
public:
    Holder() = default;
    Holder(std::unique_ptr<T> p) noexcept : _ptr(p.release()), _owned(true) {}
    Holder(T *p, bool owned) noexcept : _ptr(p), _owned(owned) {}
    Holder(Holder &&o) noexcept : _ptr(o._ptr), _owned(o._owned)
    {
        o._ptr = nullptr;
        o._owned = false;
    }
    Holder &operator=(Holder &&) = delete;
    Holder(Holder const &) = delete;
    Holder &operator=(Holder const &) = delete;
    ~Holder()
    {
        if (_owned) delete _ptr;
    }
    T *get() const noexcept { return _ptr; }
    T *operator->() const
    {
        if (!_ptr) throw std::runtime_error("the brush handle is empty");
        return _ptr;
    }

private:
    T *_ptr = nullptr;
    bool _owned = false;
};

using MeshHolder = Holder<BrushMesh>;
using StrokeHolder = Holder<BrushStroke>;

[[noreturn]] void Fail(char const *what, long long code)
{
    throw std::runtime_error(std::string(what) + " failed (code " +
                             std::to_string(code) + ")");
}

int CountOf(std::size_t n, std::size_t per, char const *what)
{
    if (n % per != 0 || n / per > std::size_t(INT_MAX))
        throw nb::value_error((std::string(what) + ": size " +
                               std::to_string(n) + " is not a multiple of " +
                               std::to_string(per)).c_str());
    return int(n / per);
}

// A numpy array of n zeroed elements owned by a capsule in this module.
template <class T>
NpArray<T> NewArray(std::size_t n, T **data)
{
    T *p = new T[n ? n : 1]();
    nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<T *>(q); });
    *data = p;
    return NpArray<T>(p, {n}, owner);
}

template <class T>
NpArray<T> CopyArray(T const *src, std::size_t n)
{
    T *dst = nullptr;
    NpArray<T> out = NewArray<T>(n, &dst);
    for (std::size_t i = 0; i < n; ++i) dst[i] = src[i];
    return out;
}

// out=None: a new numpy array of n floats; otherwise out itself, which must
// be a writable C-contiguous float32 array of exactly n elements (no
// conversion, so the facade writes the caller's memory).
nb::object OutFloats(nb::handle out, std::size_t n, float **data,
                     char const *what)
{
    if (out.is_none()) return nb::cast(NewArray<float>(n, data));
    OutArray<float> arr;
    if (!nb::try_cast(nb::borrow(out), arr, false))
        throw nb::type_error((std::string(what) +
            ": out must be a writable C-contiguous float32 array").c_str());
    if (arr.size() != n)
        throw nb::value_error((std::string(what) + ": out has " +
            std::to_string(arr.size()) + " elements, expected " +
            std::to_string(n)).c_str());
    *data = arr.data();
    return nb::borrow(out);
}

// numFaces*4*channels floats; channels 0 means the stroke's own.
std::size_t StrokeCornerCount(StrokeHolder const &s, int channels)
{
    int const faces = s->StrokeFaceCount();
    if (faces < 0) Fail("BrushStroke.StrokeFaceCount", faces);
    if (channels == 0) channels = s->StrokeChannels();
    if (channels < 0) Fail("BrushStroke.StrokeChannels", channels);
    return std::size_t(faces) * 4u * std::size_t(channels);
}

void BindMesh(nb::module_ &m)
{
    nb::class_<MeshHolder>(m, "BrushMesh",
        "A world-space quad-mesh snapshot with its pick index.")
        .def_static("MeshCreate",
            [](InArray<double> points, InArray<int> faceVertexIndices) {
                int const np = CountOf(points.size(), 3, "MeshCreate points");
                int const nf = CountOf(faceVertexIndices.size(), 4,
                                       "MeshCreate faceVertexIndices");
                std::unique_ptr<BrushMesh> mesh;
                {
                    nb::gil_scoped_release release;
                    mesh = BrushMesh::MeshCreate(points.data(), np,
                        faceVertexIndices.data(), nf);
                }
                if (!mesh) Fail("BrushMesh.MeshCreate", -1);
                return MeshHolder(std::move(mesh));
            },
            "points"_a, "faceVertexIndices"_a)
        .def_static("MeshCreateMasked",
            [](InArray<double> points, InArray<int> faceVertexIndices,
               std::optional<InArray<int>> maskFaces) {
                int const np = CountOf(points.size(), 3,
                                       "MeshCreateMasked points");
                int const nf = CountOf(faceVertexIndices.size(), 4,
                                       "MeshCreateMasked faceVertexIndices");
                // An empty mask is still a non-null pointer (null: no mask).
                int const none = 0;
                int const *mask = nullptr;
                int count = 0;
                if (maskFaces) {
                    count = CountOf(maskFaces->size(), 1,
                                    "MeshCreateMasked maskFaces");
                    mask = count ? maskFaces->data() : &none;
                }
                std::unique_ptr<BrushMesh> mesh;
                {
                    nb::gil_scoped_release release;
                    mesh = BrushMesh::MeshCreateMasked(points.data(), np,
                        faceVertexIndices.data(), nf, mask, count);
                }
                if (!mesh) Fail("BrushMesh.MeshCreateMasked", -1);
                return MeshHolder(std::move(mesh));
            },
            "points"_a, "faceVertexIndices"_a, "maskFaces"_a.none())
        .def("MeshFaceCount", [](MeshHolder const &self) {
            int const n = self->MeshFaceCount();
            if (n < 0) Fail("BrushMesh.MeshFaceCount", n);
            return n;
        })
        .def("MeshFaceInMask", [](MeshHolder const &self, int face) {
            int const rc = self->MeshFaceInMask(face);
            if (rc < 0) Fail("BrushMesh.MeshFaceInMask", rc);
            return rc == 1;
        }, "face"_a)
        .def("MeshPick",
            [](MeshHolder const &self, std::array<double, 3> rayOrigin,
               std::array<double, 3> rayDir)
                -> std::optional<std::tuple<int, float, float,
                       std::tuple<double, double, double>>> {
                int face = -1;
                float u = 0.0f, v = 0.0f;
                double p[3] = {0.0, 0.0, 0.0};
                int const rc = self->MeshPick(rayOrigin.data(), rayDir.data(),
                                             &face, &u, &v, p);
                if (rc < 0) Fail("BrushMesh.MeshPick", rc);
                if (rc == 0) return std::nullopt;
                return std::make_tuple(face, u, v,
                                       std::make_tuple(p[0], p[1], p[2]));
            },
            "rayOrigin"_a, "rayDir"_a,
            "(face, u, v, (x, y, z)) of the nearest paintable hit, or None.")
        .def("MeshFootprint",
            [](MeshHolder const &self, int face, float u, float v,
               std::optional<std::array<double, 3>> point, float worldRadius) {
                // The facade returns the total; grow once when truncated.
                int cap = 64;
                std::vector<int> faces;
                std::vector<float> us, vs, rs;
                int n = 0;
                for (int attempt = 0; attempt < 2; ++attempt) {
                    faces.assign(std::size_t(cap), 0);
                    us.assign(std::size_t(cap), 0.0f);
                    vs.assign(std::size_t(cap), 0.0f);
                    rs.assign(std::size_t(cap), 0.0f);
                    n = self->MeshFootprint(face, u, v,
                        point ? point->data() : nullptr, worldRadius,
                        faces.data(), us.data(), vs.data(), rs.data(), cap);
                    if (n < 0) Fail("BrushMesh.MeshFootprint", n);
                    if (n <= cap) break;
                    cap = n;
                }
                std::size_t const k = std::size_t(n < cap ? n : cap);
                return std::make_tuple(CopyArray(faces.data(), k),
                                       CopyArray(us.data(), k),
                                       CopyArray(vs.data(), k),
                                       CopyArray(rs.data(), k));
            },
            "face"_a, "u"_a, "v"_a, "point"_a.none(), "worldRadius"_a,
            "(faces, u, v, radiusUV) arrays, the primary face first.")
        .def("MeshFaceEdgeLen", [](MeshHolder const &self, int face) {
            return self->MeshFaceEdgeLen(face);
        }, "face"_a)
        .def("MeshSuggestResolution",
            [](MeshHolder const &self, int budgetTexels) {
                char info[256] = {0};
                int const res = self->MeshSuggestResolution(budgetTexels, info,
                                                           int(sizeof(info)));
                if (res < 0) Fail("BrushMesh.MeshSuggestResolution", res);
                return std::make_tuple(res, std::string(info));
            },
            "budgetTexels"_a)
        // Migration only (13.4, deleted in 13.7): a C handle is the facade
        // object itself. FromCtypesHandle borrows: the handle's creator must
        // keep it alive while the returned object is used.
        .def("CtypesHandle", [](MeshHolder const &self) {
            return reinterpret_cast<std::uintptr_t>(self.operator->());
        })
        .def_static("FromCtypesHandle", [](std::uintptr_t handle) {
            if (!handle) throw nb::value_error("FromCtypesHandle: null handle");
            return MeshHolder(reinterpret_cast<BrushMesh *>(handle), false);
        }, "handle"_a);
}

void BindStroke(nb::module_ &m)
{
    nb::class_<StrokeHolder>(m, "BrushStroke",
        "One paint stroke over a mesh's corner data; keeps its mesh alive.")
        .def_static("StrokeCreate",
            [](MeshHolder const *mesh, int numFaces, int resolution,
               int channels, std::optional<InArray<float>> baseCorners,
               float defaultValue) {
                float const *base = nullptr;
                if (baseCorners) {
                    long long const want = (long long)numFaces * 4 * channels;
                    if (numFaces <= 0 || channels <= 0 ||
                        (long long)baseCorners->size() != want)
                        throw nb::value_error(("StrokeCreate: baseCorners has " +
                            std::to_string(baseCorners->size()) +
                            " floats, expected numFaces*4*channels = " +
                            std::to_string(want)).c_str());
                    base = baseCorners->data();
                }
                std::unique_ptr<BrushStroke> stroke;
                {
                    nb::gil_scoped_release release;
                    stroke = BrushStroke::StrokeCreate(mesh ? mesh->get() : nullptr, numFaces,
                        resolution, channels, base, defaultValue);
                }
                if (!stroke) Fail("BrushStroke.StrokeCreate", -1);
                return StrokeHolder(std::move(stroke));
            },
            "mesh"_a.none(), "numFaces"_a, "resolution"_a, "channels"_a,
            "baseCorners"_a.none() = nb::none(), "defaultValue"_a = 0.0f)
        .def("StrokeDab",
            [](StrokeHolder const &self, int face, float u, float v, float radiusUV,
               float hardness, float strength, float value, int channel,
               int mode, int falloff, bool isMove, float spacing) {
                int const rc = self->StrokeDab(face, u, v, radiusUV, hardness,
                    strength, value, channel, mode, falloff, isMove ? 1 : 0,
                    spacing);
                if (rc < 0) Fail("BrushStroke.StrokeDab", rc);
                return rc;
            },
            "face"_a, "u"_a, "v"_a, "radiusUV"_a, "hardness"_a, "strength"_a,
            "value"_a, "channel"_a, "mode"_a, "falloff"_a, "isMove"_a,
            "spacing"_a, "Stamps applied; a rejected dab raises (-11: masked face).")
        .def("StrokeTakeTouched", [](StrokeHolder const &self) {
            // Touched faces are distinct, so the face count always fits.
            int cap = self->StrokeFaceCount();
            if (cap < 0) Fail("BrushStroke.StrokeFaceCount", cap);
            std::vector<int> faces(std::size_t(cap ? cap : 1), 0);
            int const n = self->StrokeTakeTouched(faces.data(), cap);
            if (n < 0) Fail("BrushStroke.StrokeTakeTouched", n);
            if (n > cap) Fail("BrushStroke.StrokeTakeTouched", n);
            return CopyArray(faces.data(), std::size_t(n));
        })
        .def("StrokeDabCount", [](StrokeHolder const &self) {
            int const n = self->StrokeDabCount();
            if (n < 0) Fail("BrushStroke.StrokeDabCount", n);
            return n;
        })
        .def("StrokeFaceCount", [](StrokeHolder const &self) {
            int const n = self->StrokeFaceCount();
            if (n < 0) Fail("BrushStroke.StrokeFaceCount", n);
            return n;
        })
        .def("StrokeChannels", [](StrokeHolder const &self) {
            int const n = self->StrokeChannels();
            if (n < 0) Fail("BrushStroke.StrokeChannels", n);
            return n;
        })
        .def("StrokeWorkingCorners",
            [](StrokeHolder const &self, nb::handle out) {
                std::size_t const n =
                    StrokeCornerCount(self, 0);
                float *data = nullptr;
                nb::object result =
                    OutFloats(out, n, &data, "StrokeWorkingCorners");
                int const rc = self->StrokeWorkingCorners(data);
                if (rc < 0) Fail("BrushStroke.StrokeWorkingCorners", rc);
                return result;
            },
            "out"_a.none() = nb::none())
        .def("StrokeCommitCorners",
            [](StrokeHolder const &self, nb::handle out) {
                std::size_t const n =
                    StrokeCornerCount(self, 0);
                float *data = nullptr;
                nb::object result =
                    OutFloats(out, n, &data, "StrokeCommitCorners");
                int rc = 0;
                {
                    nb::gil_scoped_release release;
                    rc = self->StrokeCommitCorners(data);
                }
                if (rc < 0) Fail("BrushStroke.StrokeCommitCorners", rc);
                return result;
            },
            "out"_a.none() = nb::none(),
            "Base plus every recorded dab, recomputed (GIL released).")
        .def("StrokeAbort", [](StrokeHolder const &self) { self->StrokeAbort(); })
        .def("StrokePreviewColors",
            [](StrokeHolder const &self, int channel, int colorMap, float lo,
               float hi, nb::handle out) {
                std::size_t const n = StrokeCornerCount(self, 3);
                float *data = nullptr;
                nb::object result =
                    OutFloats(out, n, &data, "StrokePreviewColors");
                int const rc =
                    self->StrokePreviewColors(channel, colorMap, lo, hi, data);
                if (rc < 0) Fail("BrushStroke.StrokePreviewColors", rc);
                return result;
            },
            "channel"_a, "colorMap"_a, "lo"_a, "hi"_a,
            "out"_a.none() = nb::none())
        .def("CtypesHandle", [](StrokeHolder const &self) {
            return reinterpret_cast<std::uintptr_t>(self.operator->());
        })
        .def_static("FromCtypesHandle", [](std::uintptr_t handle) {
            if (!handle) throw nb::value_error("FromCtypesHandle: null handle");
            return StrokeHolder(reinterpret_cast<BrushStroke *>(handle), false);
        }, "handle"_a);
}

void BindPreview(nb::module_ &m)
{
    nb::class_<BrushPreview>(m, "BrushPreview",
        "The viewport overlay and groom observation entry points.")
        .def_static("ApiVersion", &BrushPreview::ApiVersion)
        .def_static("PreviewSet",
            [](std::string const &primPath, InArray<float> rgbFaceVarying) {
                int const count = CountOf(rgbFaceVarying.size(), 3,
                                          "PreviewSet rgbFaceVarying");
                int const rc = BrushPreview::PreviewSet(primPath.c_str(),
                    rgbFaceVarying.data(), count);
                if (rc < 0) Fail("BrushPreview.PreviewSet", rc);
                return rc == 1;
            },
            "primPath"_a, "rgbFaceVarying"_a)
        .def_static("PreviewClear", [](std::string const &primPath) {
            int const rc = BrushPreview::PreviewClear(primPath.c_str());
            if (rc < 0) Fail("BrushPreview.PreviewClear", rc);
            return rc == 1;
        }, "primPath"_a)
        .def_static("PreviewClearAll", [] {
            int const rc = BrushPreview::PreviewClearAll();
            if (rc < 0) Fail("BrushPreview.PreviewClearAll", rc);
            return rc;
        })
        .def_static("PreviewIndexCount", [] {
            int const rc = BrushPreview::PreviewIndexCount();
            if (rc < 0) Fail("BrushPreview.PreviewIndexCount", rc);
            return rc;
        })
        .def_static("GroomCookCount", [] {
            long long const n = BrushPreview::GroomCookCount();
            if (n < 0) Fail("BrushPreview.GroomCookCount", n);
            return n;
        })
        .def_static("GroomPublishCount", [] {
            long long const n = BrushPreview::GroomPublishCount();
            if (n < 0) Fail("BrushPreview.GroomPublishCount", n);
            return n;
        })
        .def_static("GroomCurveStats",
            [](std::string const &groomPath)
                -> std::optional<std::tuple<long long, double>> {
                long long curves = 0;
                double length = 0.0;
                int const rc = BrushPreview::GroomCurveStats(groomPath.c_str(),
                                                             &curves, &length);
                if (rc < 0) Fail("BrushPreview.GroomCurveStats", rc);
                if (rc == 0) return std::nullopt;
                return std::make_tuple(curves, length);
            },
            "groomPath"_a,
            "(curves, totalLength) published for the groom, or None.");
}

void BindPlayback(nb::module_ &m)
{
    nb::class_<PlaybackStatus>(m, "PlaybackStatus",
        "Read-only, nonblocking playback publication snapshot.")
        .def_static("CopyPlaybackStatusJson",
            [](std::string const &selectorJson, double requestedFrame) {
                std::string text;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    // The size can grow between calls; retry a few times.
                    std::size_t need = PlaybackStatus::CopyPlaybackStatusJson(
                        selectorJson.c_str(), requestedFrame, nullptr, 0);
                    for (int attempt = 0; attempt < 4 && need != 0; ++attempt) {
                        std::vector<char> buf(need, '\0');
                        std::size_t const got =
                            PlaybackStatus::CopyPlaybackStatusJson(
                                selectorJson.c_str(), requestedFrame,
                                buf.data(), buf.size());
                        if (got != 0 && got <= buf.size()) {
                            text.assign(buf.data(), got - 1);
                            ok = true;
                            break;
                        }
                        need = got;
                    }
                }
                if (!ok)
                    throw std::runtime_error(
                        "PlaybackStatus.CopyPlaybackStatusJson failed");
                return text;
            },
            "selectorJson"_a, "requestedFrame"_a,
            "The playback status JSON text (GIL released).");
}

}  // namespace

void BindBrush(nb::module_ &m)
{
    nb::enum_<BrushMode>(m, "BrushMode", nb::is_arithmetic())
        .value("Set", BrushMode::Set)
        .value("Add", BrushMode::Add)
        .value("Smooth", BrushMode::Smooth)
        .value("Erase", BrushMode::Erase);
    nb::enum_<BrushFalloff>(m, "BrushFalloff", nb::is_arithmetic())
        .value("Constant", BrushFalloff::Constant)
        .value("Linear", BrushFalloff::Linear)
        .value("Smooth", BrushFalloff::Smooth);
    nb::enum_<BrushColorMap>(m, "BrushColorMap", nb::is_arithmetic())
        .value("Heat", BrushColorMap::Heat)
        .value("Gray", BrushColorMap::Gray);
    BindMesh(m);
    BindStroke(m);
    BindPreview(m);
    BindPlayback(m);
}

}  // namespace usdGenApp
