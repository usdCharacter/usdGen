# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""13.3 B1: usdGenApp._usdGenApp.PomadeApi in plain python (numpy, no pxr).

A model built in code -- the test tube, then a 4x4 grid scalp with one
graph region, its tube and guides -- driven through the bindings: return
values for out-parameters, numpy arrays out, buffers in, RuntimeError with
the facade's status text, ValueError on a wrongly sized argument, the
gesture/undo stack, selection, gizmo and brush records, and the ctypes
handle bridge (as a plain int)."""

import sys

import numpy as np

failures = []


def check(ok, what):
    print(("ok:   " if ok else "FAIL: ") + what)
    sys.stdout.flush()
    if not ok:
        failures.append(what)


def raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc as e:
        return str(e) or True
    return None


def grid():
    """The 5x5-vertex, 4x4-quad grid in the XZ plane (testUsdGenPomadeTubes)."""
    points = [(float(ix), 0.0, float(iz)) for iz in range(5) for ix in range(5)]
    counts, indices = [], []
    for ix in range(4):
        for iz in range(4):
            v00 = iz * 5 + ix
            counts.append(4)
            indices += [v00, v00 + 5, v00 + 6, v00 + 1]
    return (np.array(points, np.float32), np.array(counts, np.int32),
            np.array(indices, np.int32))


def testTube(app):
    model = app.PomadeApi.Create()
    check(model.alive and model.GetVersion() == 0, "Create: a fresh model")
    check(model.GetVertexCount() == 0, "no tube before the build")
    model.BuildTestTube(0, 0, 0.0, 0.0)
    check(model.GetVersion() == 1 and model.GetVertexCount() == 40
          and model.GetQuadCount() == 32, "BuildTestTube defaults: 40 verts")
    check(model.TakeDirty() & int(app.Dirty.Topology) != 0,
          "the build marks topology dirty")
    msg = raises(RuntimeError, model.MoveCenterRing, 99, 1.0, 0.0)
    check(isinstance(msg, str) and "MoveCenterRing" in msg,
          "a failed status raises RuntimeError: %r" % (msg,))
    model.MoveCenterRing(2, 1.0, 0.0)
    check(model.GetVersion() == 2 and model.TakeDirty() == int(app.Dirty.Points),
          "MoveCenterRing marks exactly points dirty")
    pts = model.ReadTubePoints()
    check(pts.shape == (40, 3) and pts.dtype == np.float32,
          "ReadTubePoints: (40, 3) float32")
    check(np.allclose(pts[0], (0.5, 0.0, 0.0), atol=1e-6)
          and np.allclose(pts[16][:2], (1.5, 2.0), atol=1e-5),
          "staged ring-0 slot-0 and the moved ring-2")
    out = np.zeros((40, 3), np.float32)
    back = model.ReadTubePoints(out)
    check(back is out and np.array_equal(out, pts),
          "ReadTubePoints writes a caller buffer in place")
    check(raises(RuntimeError, model.ReadTubePoints, np.zeros(3, np.float32))
          is not None, "a short caller buffer is a status error")

    # Output settings round trip, undo and redo.
    check(model.GetOutputSettings() == (0, 1.0, np.float32(0.01)),
          "output defaults")
    model.SetOutputSettings(1, 2.5, 0.25)
    check(model.GetOutputSettings() == (1, 2.5, 0.25), "output settings set")
    dirty = model.Undo()
    check(isinstance(dirty, int) and model.GetOutputSettings()[0] == 0
          and model.GetRedoDepth() == 1, "Undo returns its dirty bits")
    model.Redo()
    check(model.GetOutputSettings() == (1, 2.5, 0.25), "Redo restores")

    # Gesture bracket and history labels.
    model.BeginGesture("drag ring")
    check(model.GetGestureDepth() == 1, "BeginGesture opens one bracket")
    model.MoveCenterRing(1, 0.25, 0.0)
    model.MoveCenterRing(1, 0.25, 0.0)
    model.EndGesture()
    check(model.GetUndoLabel(0) == "drag ring", "the drag is one labelled step")
    check(raises(RuntimeError, model.GetUndoLabel, 50) is not None,
          "a missing history step raises")
    model.BeginGesture("cancelled")
    model.MoveCenterRing(1, 5.0, 0.0)
    before = model.GetGestureDepth()
    model.CancelGesture()
    check(before == 1 and model.GetGestureDepth() == 0,
          "CancelGesture closes the bracket")
    check(model.GetUndoBytes() > 0 and model.GetUndoDepth() >= 1,
          "undo stack accounting")
    model.SetUndoBudget(4, 1 << 30)
    model.ClearUndo()
    check(model.GetUndoDepth() == 0, "ClearUndo")

    # Viewport state that needs no index.
    model.SetGroomPath("/Groom/Pomade")
    check(model.GetGroomPath() == "/Groom/Pomade", "groom path round trip")
    model.SetLevelDisplay(1, 1, 0)
    check(model.GetLevelDisplay(1) == (1, 0), "level display round trip")
    model.SetDisplayScale(0.5)
    check(model.GetDisplayScale() == 0.5, "display scale round trip")
    check(raises(RuntimeError, model.SetDisplayPolicy, "nonsense", "", 0)
          is not None, "an unknown display mode raises")
    model.SetDisplayPolicy("tube", "center", 1)
    xray, centers = model.GetLevelDraw(1)
    check(isinstance(xray, float) and centers in (0, 1), "GetLevelDraw")
    check(isinstance(model.GetDeviceFallbackReason(), str),
          "device fallback reason is a str")

    # Gizmo and brush ring records.
    frame = np.eye(3, dtype=np.float32)
    model.SetGizmoEx(int(app.GizmoKind.Rotate), (1.0, 2.0, 3.0), frame, 0.5,
                     -1, 0x7)
    kind, origin, gframe, size, active = model.GetGizmo()
    check(kind == 4 and origin == (1.0, 2.0, 3.0) and gframe.shape == (3, 3)
          and np.array_equal(gframe, frame) and size == 0.5 and active == -1
          and model.GetGizmoAllowedMask() == 0x7, "gizmo round trip")
    check(raises(ValueError, model.SetGizmo, 1, (0.0, 0.0, 0.0),
                 np.zeros(4, np.float32), 1.0, -1) is not None,
          "an 8-float frame is a ValueError")
    model.SetBrushRing((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 0.75)
    active, center, normal, radius = model.GetBrushRing()
    check(active == 1 and center == (0.0, 1.0, 0.0) and radius == 0.75,
          "brush ring round trip")
    model.SetBrushRing(None, None, 0.0)
    check(model.GetBrushRing()[0] == 0, "a zero radius clears the ring")

    # The ctypes bridge (13.4 migration): the handle is an int.
    handle = model.CtypesHandle()
    alias = app.PomadeApi.FromCtypesHandle(handle)
    check(isinstance(handle, int) and handle != 0
          and alias.GetVersion() == model.GetVersion()
          and alias.CtypesHandle() == handle, "FromCtypesHandle borrows")
    check(raises(ValueError, app.PomadeApi.FromCtypesHandle, 0) is not None,
          "a null handle is a ValueError")
    alias.Destroy()
    check(model.alive and model.GetVertexCount() == 40,
          "destroying a borrowed alias leaves the model")
    model.Destroy()
    check(not model.alive
          and raises(RuntimeError, model.GetVersion) is not None,
          "Destroy releases the model; later calls raise")


def testScalp(app):
    model = app.PomadeApi.Create()
    points, counts, indices = grid()
    check(raises(ValueError, model.BindScalp, points.ravel()[:-1], counts,
                 indices) is not None, "points must be xyz triples")
    model.BindScalp(points, counts, indices)
    check(model.HasScalp() == 1, "BindScalp")
    active = model.ReadScalpFaceActive()
    check(active.shape == (16,) and active.dtype == np.int32
          and int(active.sum()) == 16, "every grid face is active")

    hit = model.Raycast([1.5, 2.0, 1.5], [0.0, -1.0, 0.0])
    check(hit is not None and len(hit) == 4 and len(hit[1]) == 2
          and abs(hit[2][1]) < 1e-5 and abs(hit[3][1] - 1.0) < 1e-5,
          "Raycast: (face, uv, p, n) on a hit")
    check(model.Raycast([1.5, 2.0, 1.5], [0.0, 1.0, 0.0]) is None,
          "Raycast: None on a miss")
    check(model.ClosestPoint(np.array([1.5, 0.3, 1.5], np.float32))
          is not None, "ClosestPoint takes a numpy point")

    ids = []
    for x, z in ((1.2, 1.2), (2.8, 1.2), (2.8, 2.8), (1.2, 2.8)):
        face, (u, v), _p, _n = model.Raycast((x, 2.0, z), (0.0, -1.0, 0.0))
        ids.append(model.GraphAddNode(face, u, v))
    check(sorted(set(ids)) == sorted(ids) and min(ids) >= 0,
          "four graph nodes")
    edges = [model.GraphConnect(ids[i], ids[(i + 1) % 4]) for i in range(4)]
    check(min(edges) >= 0 and model.GraphGetEdge(edges[0]) == (ids[0], ids[1]),
          "GraphConnect and GraphGetEdge")
    face, uv, p = model.GraphGetNode(ids[0])
    check(face >= 0 and len(uv) == 2 and abs(p[0] - 1.2) < 1e-4,
          "GraphGetNode")
    check(model.GraphSnapNode((1.2, 0.0, 1.2), 0.1) == ids[0],
          "GraphSnapNode")
    model.Rasterise()
    nodes, edgeCount, regions = model.GetGraphCounts()
    check((nodes, edgeCount) == (4, 4) and regions == 1, "graph census")
    faces, uvs, pos = model.ReadGraphNodes()
    check(faces.shape == (4,) and uvs.shape == (4, 2) and pos.shape == (4, 3),
          "ReadGraphNodes shapes")
    pairs = model.ReadGraphEdges()
    check(pairs.shape == (4, 2) and pairs.dtype == np.int32, "ReadGraphEdges")
    faceRegions = model.ReadFaceRegions()
    check(faceRegions.shape == (16,) and int((faceRegions >= 0).sum()) >= 4,
          "ReadFaceRegions covers the middle faces")
    check(model.ReadFaceRegionIds().shape == (16,), "ReadFaceRegionIds")
    colors = model.ReadRegionColors()
    check(colors.shape == (1, 3), "ReadRegionColors")
    loopCounts, loopIds = model.ReadRegionLoops()
    check(list(loopCounts) == [4] and sorted(loopIds) == sorted(ids),
          "ReadRegionLoops")
    check(model.RegionAtSurface(*model.GraphGetNode(ids[0])[:1],
                                *model.GraphGetNode(ids[0])[1]) in (-1, 0),
          "RegionAtSurface answers")

    model.BuildTubeFromRegion(0, 4, 8, 3.0)
    check(model.GetTubeRegionId() == 0 and model.GetCenterCVCount() == 4,
          "BuildTubeFromRegion")
    check(len(model.GetCenterCV(0)) == 3, "GetCenterCV")
    t, ring, scale, twist = model.GetSection(0)
    check(ring.shape[1] == 2 and ring.shape[0] >= 3
          and isinstance(scale, float), "GetSection")
    check(model.ReadTubeRegionFaces().size > 0, "ReadTubeRegionFaces")
    model.SetFillParams(50.0, 8, 7, 0.0, np.array([0.0, 1.0, 1.0, 1.0],
                                                  np.float32))
    density, cvCount, seed, bias, profile = model.GetFillParams()
    check((density, cvCount, seed) == (50.0, 8, 7) and profile.size == 4,
          "fill params round trip")
    check(raises(RuntimeError, model.SetFillParams, 50.0, 8, 7, 0.0,
                 np.zeros(3, np.float32)) is not None,
          "an odd profile is a status error")
    model.RefillGuides(1.0)
    guides, cv = model.GetGuideCounts()
    gpts, gcounts = model.ReadGuidePreview()
    check(guides > 0 and gcounts.shape == (guides,)
          and gpts.shape == (int(gcounts.sum()), 3), "ReadGuidePreview")
    rfaces, rxyz, rru = model.ReadGuideRoots()
    check(rxyz.shape == (rfaces.shape[0], 3) and rru.shape[1] == 2,
          "ReadGuideRoots")
    tubes = model.ReadTubeIds()
    check(tubes.dtype == np.int32 and 0 in list(tubes)
          and model.GetTubeCount() == tubes.size, "ReadTubeIds")
    check(model.ReadTubeDeltas(0).shape[1] == 3, "ReadTubeDeltas rows")
    check(model.ReadRefillDrops().size == 0
          and model.GetRefillDropReason(0) == "", "no refill drops")

    # Selection: per-kind round trip and hover.
    kind = int(app.PickKind.CenterCV)
    model.SelectSet(kind, np.array([0, 0], np.int32),
                    np.array([1, 2], np.int32))
    sel, sub, subSub = model.ReadSelection(kind)
    check(list(sel) == [0, 0] and list(sub) == [1, 2]
          and model.GetSelectionCount(kind) == 2, "selection round trip")
    check(raises(ValueError, model.SelectAdd, kind, np.array([0], np.int32),
                 np.array([1, 2], np.int32)) is not None,
          "mismatched sub ids are a ValueError")
    lo, hi = model.GetSelectionBounds()
    check(all(a <= b for a, b in zip(lo, hi)), "selection bounds")
    model.SelectClear(0)
    check(model.GetSelectionCount(0) == 0, "SelectClear")
    model.SetHover(kind, 0, 1, -1)
    check(model.GetHover() == (kind, 0, 1, -1), "hover round trip")

    viewProj = np.eye(4, dtype=np.float32)
    got = model.Pick(viewProj, 64, 64, 32.0, 32.0, 4.0, int(app.PickKind.All))
    check(got is None or len(got) == 5, "Pick answers None or a hit")
    got = model.PickItem(viewProj, 64, 64, 32.0, 32.0, 4.0,
                         int(app.PickKind.All))
    check(got is None or len(got) == 4, "PickItem answers None or an item")
    check(raises(ValueError, model.Pick, np.eye(3, dtype=np.float32), 64, 64,
                 32.0, 32.0, 4.0, 0xFF) is not None,
          "viewProj must hold 16 floats")
    model.Destroy()


def main():
    import usdGenApp
    from usdGenApp import _usdGenApp as app

    check(int(app.PickKind.Level) == 1 << 8
          and int(app.PickKind.SelectAll) == 0x1FF
          and int(app.SelectMode.Toggle) == 2
          and int(app.GizmoKind.Scale) == 5
          and int(app.Dirty.All) == 0x1FF, "enums carry pomadeLib's values")
    testTube(app)
    testScalp(app)
    check(not any(n == "pxr" or n.startswith("pxr.") for n in sys.modules),
          "no pxr was imported")
    print("%d failure(s); usdGenApp %s" % (len(failures), usdGenApp.__version__))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
