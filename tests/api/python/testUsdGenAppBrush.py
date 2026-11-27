# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""13.3 B3: usdGenApp brush, overlay, groom-stats and playback-status
bindings, in plain python (numpy, no pxr). argv: staged package dir."""

import gc
import json
import os
import sys
import threading

import numpy as np

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL: " + msg)


def raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc as e:
        return str(e) or True
    except Exception as e:  # noqa: BLE001
        check(False, "%s raised %s, expected %s" % (fn, type(e).__name__,
                                                    exc.__name__))
        return None
    check(False, "%s did not raise %s" % (fn, exc.__name__))
    return None


def strip():
    """Two unit quads side by side in z = 0."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                    [0, 1, 0], [1, 1, 0], [2, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int32)
    return pts, faces


def testMesh(app):
    pts, faces = strip()
    mesh = app.BrushMesh.MeshCreate(pts, faces)
    check(mesh.MeshFaceCount() == 2, "MeshFaceCount")
    check(mesh.MeshFaceInMask(0) is True, "unmasked face is paintable")
    raises(RuntimeError, mesh.MeshFaceInMask, 7)

    hit = mesh.MeshPick((0.5, 0.25, 1.0), (0.0, 0.0, -1.0))
    check(hit is not None and hit[0] == 0, "pick hits face 0: %r" % (hit,))
    if hit is not None:
        face, u, v, p = hit
        check(abs(u - 0.5) < 1e-5 and abs(v - 0.25) < 1e-5,
              "pick uv %r" % ((u, v),))
        check(np.allclose(p, (0.5, 0.25, 0.0)), "pick point %r" % (p,))
    check(mesh.MeshPick((5.0, 5.0, 1.0), (0.0, 0.0, -1.0)) is None,
          "pick miss is None")

    fp = mesh.MeshFootprint(0, 0.5, 0.5, None, 0.75)
    check(len(fp) == 4 and all(a.ndim == 1 for a in fp), "footprint arrays")
    fFaces, fU, fV, fR = fp
    check(fFaces.dtype == np.int32 and fU.dtype == np.float32,
          "footprint dtypes")
    check(list(fFaces) == [0, 1], "footprint faces %r" % (list(fFaces),))
    check(abs(fU[0] - 0.5) < 1e-6 and abs(fR[0] - 0.75) < 1e-5,
          "footprint primary %r %r" % (fU[0], fR[0]))
    fp2 = mesh.MeshFootprint(0, 0.5, 0.5, (0.5, 0.5, 0.0), 0.1)
    check(list(fp2[0]) == [0], "footprint with a point")
    raises(RuntimeError, mesh.MeshFootprint, 9, 0.5, 0.5, None, 0.1)

    check(abs(mesh.MeshFaceEdgeLen(0) - 1.0) < 1e-6, "MeshFaceEdgeLen")
    res, info = mesh.MeshSuggestResolution(0)
    check(res == 32 and "px/face" in info, "MeshSuggestResolution %r %r"
          % (res, info))

    raises(RuntimeError, app.BrushMesh.MeshCreate, pts,
           np.array([0, 1, 4, 99], dtype=np.int32))
    raises(ValueError, app.BrushMesh.MeshCreate, pts.ravel()[:-1].copy(), faces)
    raises(TypeError, app.BrushMesh.MeshCreate, "points", faces)

    masked = app.BrushMesh.MeshCreateMasked(pts, faces,
                                            np.array([1], dtype=np.int32))
    check(masked.MeshFaceInMask(0) is False and masked.MeshFaceInMask(1),
          "mask [1]")
    check(masked.MeshPick((0.5, 0.5, 1.0), (0.0, 0.0, -1.0)) is None,
          "masked face pick is a miss")
    none = app.BrushMesh.MeshCreateMasked(pts, faces,
                                          np.zeros(0, dtype=np.int32))
    check(not none.MeshFaceInMask(1), "empty mask masks every face")
    whole = app.BrushMesh.MeshCreateMasked(pts, faces, None)
    check(whole.MeshFaceInMask(0), "mask None is every face")
    return mesh, masked


def testStroke(app, mesh, masked):
    stroke = app.BrushStroke.StrokeCreate(mesh, 2, 8, 1)
    check(stroke.StrokeChannels() == 1 and stroke.StrokeFaceCount() == 2,
          "stroke shape")
    stamps = stroke.StrokeDab(0, 0.5, 0.5, 0.75, 1.0, 1.0, 1.0, 0,
                              app.BrushMode.Set, app.BrushFalloff.Smooth,
                              False, 0.25)
    check(stamps >= 1, "StrokeDab stamps %r" % (stamps,))
    check(stroke.StrokeDabCount() == 1, "StrokeDabCount")
    touched = stroke.StrokeTakeTouched()
    check(touched.dtype == np.int32 and 0 in list(touched),
          "StrokeTakeTouched %r" % (touched,))
    check(len(stroke.StrokeTakeTouched()) == 0, "take clears")

    working = stroke.StrokeWorkingCorners()
    check(working.shape == (8,) and working.dtype == np.float32,
          "working corners shape")
    check(float(working.max()) > 0.0, "the dab changed working corners")
    commit = stroke.StrokeCommitCorners()
    check(np.array_equal(commit, working), "commit replays working exactly")

    out = np.full(8, -1.0, dtype=np.float32)
    back = stroke.StrokeWorkingCorners(out=out)
    check(back is out and np.array_equal(out, working),
          "out= is written in place and returned")
    raises(TypeError, stroke.StrokeWorkingCorners,
           out=np.zeros(8, dtype=np.float64))
    raises(ValueError, stroke.StrokeCommitCorners,
           out=np.zeros(7, dtype=np.float32))
    ro = np.zeros(8, dtype=np.float32)
    ro.setflags(write=False)
    raises(TypeError, stroke.StrokeWorkingCorners, out=ro)

    rgb = stroke.StrokePreviewColors(0, app.BrushColorMap.Heat, 0.0, 1.0)
    check(rgb.shape == (24,) and np.all((rgb >= 0.0) & (rgb <= 1.0)),
          "StrokePreviewColors")
    raises(RuntimeError, stroke.StrokeDab, 0, 0.5, 0.5, 0.1, 1.0, 1.0, 1.0,
           5, 0, 0, False, 0.25)

    # Commit with the GIL released, beside a running Python thread.
    results = []
    worker = threading.Thread(
        target=lambda: results.append(stroke.StrokeCommitCorners()))
    worker.start()
    worker.join()
    check(len(results) == 1 and np.array_equal(results[0], working),
          "commit from a thread")

    stroke.StrokeAbort()
    check(stroke.StrokeDabCount() == 0, "abort forgets dabs")
    check(float(np.abs(stroke.StrokeWorkingCorners()).max()) == 0.0,
          "abort resets to the base")

    base = np.arange(8, dtype=np.float32)
    based = app.BrushStroke.StrokeCreate(None, 2, 4, 1, base, 0.0)
    check(np.array_equal(based.StrokeWorkingCorners(), base),
          "baseCorners read in place")
    raises(ValueError, app.BrushStroke.StrokeCreate, None, 2, 4, 1,
           np.zeros(5, dtype=np.float32))
    raises(RuntimeError, app.BrushStroke.StrokeCreate, None, 2, 3, 1)

    ms = app.BrushStroke.StrokeCreate(masked, 2, 8, 3, None, 0.5)
    msg = raises(RuntimeError, ms.StrokeDab, 0, 0.5, 0.5, 0.5, 1.0, 1.0,
                 1.0, 0, 0, 0, False, 0.25)
    check(msg is not None and "-11" in str(msg),
          "masked dab error carries the code: %r" % (msg,))
    check(ms.StrokeDab(1, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 2, 1, 1, True,
                       0.25) >= 1, "dab on the paintable face")
    return stroke


def testLifetimeAndInterop(app):
    pts, faces = strip()
    mesh = app.BrushMesh.MeshCreate(pts, faces)
    stroke = app.BrushStroke.StrokeCreate(mesh, 2, 4, 1)
    del mesh
    gc.collect()
    check(stroke.StrokeDab(1, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 0, 0, 0, False,
                           0.25) >= 1, "a stroke keeps its mesh alive")

    owner = app.BrushMesh.MeshCreate(pts, faces)
    handle = owner.CtypesHandle()
    check(isinstance(handle, int) and handle != 0, "CtypesHandle")
    borrowed = app.BrushMesh.FromCtypesHandle(handle)
    check(borrowed.CtypesHandle() == handle and borrowed.MeshFaceCount() == 2,
          "FromCtypesHandle round trip")
    s2 = app.BrushStroke.StrokeCreate(borrowed, 2, 4, 1)
    del borrowed
    gc.collect()
    check(owner.MeshFaceCount() == 2, "a borrowed wrapper does not delete")
    sh = s2.CtypesHandle()
    check(app.BrushStroke.FromCtypesHandle(sh).StrokeFaceCount() == 2,
          "stroke FromCtypesHandle")
    raises(ValueError, app.BrushMesh.FromCtypesHandle, 0)


def testPreviewAndPlayback(app):
    P = app.BrushPreview
    check(P.ApiVersion() == 1, "ApiVersion")
    check(P.PreviewIndexCount() == 0, "no preview index in plain python")
    check(P.PreviewSet("/Mesh", np.zeros((8, 3), dtype=np.float32))
          in (True, False), "PreviewSet returns a bool")
    check(P.PreviewSet("Mesh", np.zeros(3, dtype=np.float32)) is False,
          "PreviewSet rejects a relative path")
    raises(ValueError, P.PreviewSet, "/Mesh", np.zeros(4, dtype=np.float32))
    check(P.PreviewClear("/Nothing") is False, "PreviewClear of nothing")
    check(P.PreviewClearAll() >= 0, "PreviewClearAll")
    check(P.GroomCookCount() >= 0 and P.GroomPublishCount() >= 0,
          "groom counters")
    check(P.GroomCurveStats("/Groom") is None, "no published groom")
    raises(RuntimeError, P.GroomCurveStats, "relative/path")

    text = app.PlaybackStatus.CopyPlaybackStatusJson(
        json.dumps({"renderer": "GL", "roots": []}), 1.0)
    try:
        status = json.loads(text)
    except ValueError:
        status = None
    check(isinstance(status, dict), "playback status is a JSON object: %r"
          % (text,))


def main():
    staged = sys.argv[1]
    import usdGenApp
    from usdGenApp import _usdGenApp as app
    where = os.path.normcase(os.path.realpath(os.path.dirname(app.__file__)))
    check(where == os.path.normcase(os.path.realpath(staged)),
          "module from %s, not the staged %s" % (where, staged))
    check(int(app.BrushMode.Smooth) == 2 and int(app.BrushFalloff.Linear) == 1
          and int(app.BrushColorMap.Gray) == 1, "enum values")
    mesh, masked = testMesh(app)
    testStroke(app, mesh, masked)
    testLifetimeAndInterop(app)
    testPreviewAndPlayback(app)
    check(not any(n == "pxr" or n.startswith("pxr.") for n in sys.modules),
          "importing usdGenApp pulled in pxr")
    if FAILS:
        sys.exit(1)
    print("PASS: usdGenApp brush bindings (%s)" % usdGenApp.__version__)


if __name__ == "__main__":
    main()
