// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenApp/brush/brushFacade.h — the attribute-brush facades (step 13.2).
// One method per C entry point in usdGenBrushApi.h, named as the C function
// minus "UsdGenBrush_", same arguments minus the handle and the same return
// codes; usdGenBrushApi.h documents the contracts. The C functions are
// one-line forwarders, and a C handle is the facade object itself.
#ifndef USDGEN_APP_BRUSH_FACADE_H
#define USDGEN_APP_BRUSH_FACADE_H

#include "usdGenApp/export.h"

#include <cstddef>
#include <memory>

namespace usdGenApp {

/// A world-space quad-mesh snapshot with its pick index (was void *mesh).
class USDGEN_APP_API BrushMesh {
public:
    /// Null for bad input. Destroy = destructor.
    static std::unique_ptr<BrushMesh> MeshCreate(const double *worldPoints,
        int numPoints, const int *faceVertexIndices, int numFaces);
    static std::unique_ptr<BrushMesh> MeshCreateMasked(
        const double *worldPoints, int numPoints, const int *faceVertexIndices,
        int numFaces, const int *maskFaces, int maskCount);
    ~BrushMesh();
    BrushMesh(BrushMesh const &) = delete;
    BrushMesh &operator=(BrushMesh const &) = delete;
    static void *operator new(std::size_t size);
    static void operator delete(void *p) noexcept;

    int MeshFaceCount() const;
    int MeshFaceInMask(int face) const;
    int MeshPick(const double *rayOrigin3, const double *rayDir3, int *outFace,
        float *outU, float *outV, double *outPoint3) const;
    int MeshFootprint(int face, float u, float v, const double *point3,
        float worldRadius, int *outFaces, float *outU, float *outV,
        float *outRadiusUV, int cap) const;
    float MeshFaceEdgeLen(int face) const;
    int MeshSuggestResolution(int budgetTexels, char *infoBuf,
        int infoLen) const;

private:
    friend class BrushStroke;
    struct Data;
    BrushMesh();
    Data *_data;
};

/// One paint stroke over a mesh's corner data (was void *stroke).
class USDGEN_APP_API BrushStroke {
public:
    /// Null for bad input; mesh may be null. Destroy = destructor.
    static std::unique_ptr<BrushStroke> StrokeCreate(BrushMesh const *mesh,
        int numFaces, int resolution, int channels, const float *baseCorners,
        float defaultValue);
    ~BrushStroke();
    BrushStroke(BrushStroke const &) = delete;
    BrushStroke &operator=(BrushStroke const &) = delete;
    static void *operator new(std::size_t size);
    static void operator delete(void *p) noexcept;

    int StrokeDab(int face, float u, float v, float radiusUV, float hardness,
        float strength, float value, int channel, int mode, int falloff,
        int isMove, float spacing);
    int StrokeTakeTouched(int *outFaces, int cap);
    int StrokeDabCount() const;
    int StrokeFaceCount() const;
    int StrokeChannels() const;
    int StrokeWorkingCorners(float *out);
    int StrokeCommitCorners(float *out);
    void StrokeAbort();
    int StrokePreviewColors(int channel, int colorMap, float lo, float hi,
        float *outRGB);

private:
    struct Data;
    BrushStroke();
    Data *_data;
};

/// The viewport overlay and groom observation entry points (no handle).
class USDGEN_APP_API BrushPreview {
public:
    static int ApiVersion();
    static int PreviewSet(const char *primPath, const float *rgbFaceVarying,
        int count);
    static int PreviewClear(const char *primPath);
    static int PreviewClearAll();
    static int PreviewIndexCount();
    static long long GroomCookCount();
    static long long GroomPublishCount();
    static int GroomCurveStats(const char *groomPath, long long *curves,
        double *totalLength);
};

}  // namespace usdGenApp

#endif  // USDGEN_APP_BRUSH_FACADE_H
