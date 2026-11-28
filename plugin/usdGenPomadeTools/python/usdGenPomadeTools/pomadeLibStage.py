# usdGenPomadeTools.pomadeLibStage -- the stage-contract half of the
# Pomade model (V0b) over usdGenApp._usdGenApp.
#
# Hydrate, the per-tube forms of the section/center/fill operations, and the
# bake enqueue that carries the hierarchy: PomadeApi and PomadeBakeApi
# methods. The module functions keep their (dll, ctx) spelling so the tool
# loops need no change; a ctx that is no binding object (a test double)
# still goes through `dll` until 13.7.
#
# Qt-free, like every module under this package (plan/08 section 1.2).
from __future__ import annotations

import array
import ctypes
import math

from . import pomadeLib

POMADE_OK = pomadeLib.POMADE_OK
POMADE_ERROR = pomadeLib.POMADE_ERROR


def _model(ctx):
    model = pomadeLib.asModel(ctx)
    if model is None:
        raise TypeError("not a Pomade model: %r" % (ctx,))
    return model


def _call(what, fn, *args):
    """fn(*args); a refusal reads "<what> failed: <reason>", .reason set."""
    try:
        return fn(*args)
    except RuntimeError as exc:
        error = RuntimeError("%s failed: %s" % (what, exc))
        error.reason = str(exc)
    raise error


class StageLibrary:
    """Stage-contract operations over a model (or its ctypes handle)."""

    def __init__(self, library=None):
        self.library = library if library is not None else pomadeLib.Library()
        # 13.4 migration: raw callers of the stage entries rely on these.
        self.library.addBinder(_bindStage)

    # -- errors ------------------------------------------------------------

    def lastError(self):
        """Pomade_StageGetLastError, for callers of the ctypes entries."""
        dll = self.library.dll
        text = dll.Pomade_StageGetLastError()
        return text.decode("utf-8") if text else ""

    # -- hydrate -----------------------------------------------------------

    def hydrate(self, ctx, layerOrStage, groomPath):
        """Hydrate `ctx` from a committed groom.

        `layerOrStage` is an open layer identifier or a file path. Returns
        (tubeCount, guideCount, importedCount).
        """
        return tuple(_call("Pomade_Hydrate", _model(ctx).Hydrate,
                           str(layerOrStage), str(groomPath)))

    def canHydrateFromLayers(self):
        return True

    def hydrateFromLayers(self, ctx, identifiers, groomPath):
        """Hydrate `ctx` from the stage `identifiers` compose.

        identifiers[0] is the root layer and identifiers[1] the session
        layer (further entries become the session layer's sublayers), so
        passing a usdview stage's two layers hydrates exactly what the
        viewport shows. Returns (tubeCount, guideCount, importedCount).
        """
        identifiers = [str(i) for i in identifiers if i]
        if not identifiers:
            raise RuntimeError("Pomade_HydrateFromLayers failed: no layers")
        return tuple(_call("Pomade_HydrateFromLayers",
                           _model(ctx).HydrateFromLayers, identifiers,
                           str(groomPath)))

    # -- per-tube center operations ---------------------------------------

    def insertCenterCV(self, ctx, tubeId, atIndex):
        _call("Pomade_InsertTubeCenterCV", _model(ctx).InsertTubeCenterCV,
              int(tubeId), int(atIndex))

    def deleteCenterCV(self, ctx, tubeId, index):
        _call("Pomade_DeleteTubeCenterCV", _model(ctx).DeleteTubeCenterCV,
              int(tubeId), int(index))

    def setLength(self, ctx, tubeId, length):
        _call("Pomade_SetTubeLengthFor", _model(ctx).SetTubeLengthFor,
              int(tubeId), float(length))

    def matchSurface(self, ctx, tubeId):
        _call("Pomade_MatchTubeSurface", _model(ctx).MatchTubeSurface,
              int(tubeId))

    def snapRootToScalp(self, ctx, tubeId):
        _call("Pomade_SnapTubeRootToScalp", _model(ctx).SnapTubeRootToScalp,
              int(tubeId))

    def relaxCenter(self, ctx, tubeId, strength, iterations):
        _call("Pomade_RelaxTubeCenter", _model(ctx).RelaxTubeCenter,
              int(tubeId), float(strength), int(iterations))

    # -- per-tube section operations --------------------------------------

    def moveSectionRing(self, ctx, tubeId, ring, du, dv):
        _call("Pomade_MoveTubeSectionRing", _model(ctx).MoveTubeSectionRing,
              int(tubeId), int(ring), float(du), float(dv))

    def scaleSectionRing(self, ctx, tubeId, ring, scale):
        _call("Pomade_ScaleTubeSectionRing", _model(ctx).ScaleTubeSectionRing,
              int(tubeId), int(ring), float(scale))

    def twistSectionRing(self, ctx, tubeId, ring, radians):
        _call("Pomade_TwistTubeSectionRing", _model(ctx).TwistTubeSectionRing,
              int(tubeId), int(ring), float(radians))

    def moveSectionCV(self, ctx, tubeId, ring, slot, du, dv):
        _call("Pomade_MoveTubeSectionCV", _model(ctx).MoveTubeSectionCV,
              int(tubeId), int(ring), int(slot), float(du), float(dv))

    def addSectionRing(self, ctx, tubeId, t):
        _call("Pomade_AddTubeSectionRing", _model(ctx).AddTubeSectionRing,
              int(tubeId), float(t))

    def removeSectionRing(self, ctx, tubeId, ring):
        _call("Pomade_RemoveTubeSectionRing",
              _model(ctx).RemoveTubeSectionRing, int(tubeId), int(ring))

    def copySectionRing(self, ctx, tubeId, src, dst):
        _call("Pomade_CopyTubeSectionRing", _model(ctx).CopyTubeSectionRing,
              int(tubeId), int(src), int(dst))

    # -- per-tube fill -----------------------------------------------------

    def setFillParams(self, ctx, tubeId, density, cvCount, seed, edgeBias,
                      lengthProfile=()):
        profile = (array.array("f", [float(v) for v in lengthProfile])
                   if lengthProfile else None)
        _call("Pomade_SetTubeFillParams", _model(ctx).SetTubeFillParams,
              int(tubeId), float(density), int(cvCount), int(seed),
              float(edgeBias), profile)

    def fillParams(self, ctx, tubeId):
        density, cvCount, seed, edgeBias, profileCount = _call(
            "Pomade_GetTubeFillParams", _model(ctx).GetTubeFillParams,
            int(tubeId))
        return {"density": density, "cvCount": cvCount, "seed": seed,
                "edgeBias": edgeBias, "profileCount": profileCount}

    def isFillSuspended(self, ctx, tubeId):
        return _call("Pomade_IsTubeFillSuspended",
                     _model(ctx).IsTubeFillSuspended, int(tubeId)) == 1

    # -- hierarchy reads ---------------------------------------------------

    def tubeParent(self, ctx, tubeId):
        parent, childIndex = _call("Pomade_GetTubeParent",
                                   _model(ctx).GetTubeParent, int(tubeId))
        return parent, childIndex

    def isPersistent(self, ctx, tubeId):
        return _call("Pomade_IsTubePersistent", _model(ctx).IsTubePersistent,
                     int(tubeId)) == 1

    # -- SL-03: whole-tube Delete ------------------------------------------

    def removeTubes(self, ctx, tubeIds):
        """Remove tubes (with their subtrees) as one undo step."""
        dll = None if pomadeLib.asModel(ctx) is not None else self.library.dll
        removeTubes(dll, ctx, tubeIds)

    # -- bake --------------------------------------------------------------

    def bakeEnqueueLevels(self, bake):
        worker = pomadeLib.asBake(bake)
        if worker is None:
            raise TypeError("not a Pomade bake worker: %r" % (bake,))
        _call("Pomade_BakeEnqueueLevels", worker.BakeEnqueueLevels)

    # -- V4: where a section ring sits -------------------------------------

    def sectionFrame(self, ctx, tubeId, ring):
        """The world placement of one section ring, or None.

        {"origin", "u", "v", "w", "scale", "twist"} with the three axes as
        (x, y, z) tuples. None (rather than a raise) when the tube or the
        ring is gone: a gesture asks for this on every move and a ring that
        vanished under an undo is a normal answer, not an error.
        """
        try:
            origin, frame, scale, twist = _model(ctx).GetTubeSectionFrame(
                int(tubeId), int(ring))
        except RuntimeError:
            return None
        axis = [tuple(float(v) for v in row) for row in frame]
        return {"origin": tuple(float(v) for v in origin),
                "u": axis[0], "v": axis[1], "w": axis[2],
                "scale": float(scale), "twist": float(twist)}

    def worldToChart(self, ring, delta):
        """A world delta as the (du, dv) Pomade_MoveTubeSectionRing takes.

        `ring` is a sectionFrame() dict. The tangent component is dropped:
        the chart is the ring plane, and a section CV that left it would no
        longer be on the ring it belongs to (plan/17 section 5.2).
        """
        u, v = ring["u"], ring["v"]
        a = sum(delta[i] * u[i] for i in range(3))
        b = sum(delta[i] * v[i] for i in range(3))
        scale = float(ring["scale"])
        if not abs(scale) > 1e-9:
            return (0.0, 0.0)
        ct = math.cos(float(ring["twist"]))
        st = math.sin(float(ring["twist"]))
        return ((a * ct + b * st) / scale, (-a * st + b * ct) / scale)


def _bindStage(dll):
    """Stage entries on the ctypes library (13.4 migration, gone at 13.7)."""
    cvp = ctypes.c_void_p
    cip = ctypes.POINTER(ctypes.c_int)
    cfp = ctypes.POINTER(ctypes.c_float)
    ccp = ctypes.c_char_p

    dll.Pomade_StageGetLastError.argtypes = []
    dll.Pomade_StageGetLastError.restype = ctypes.c_char_p

    dll.Pomade_Hydrate.argtypes = [cvp, ccp, ccp, cip, cip, cip]
    dll.Pomade_Hydrate.restype = ctypes.c_int
    # Optional: a DLL older than SS-03 lacks it, and hydrate() then
    # falls back to the root layer alone.
    fromLayers = getattr(dll, "Pomade_HydrateFromLayers", None)
    if fromLayers is not None:
        fromLayers.argtypes = [cvp, ctypes.POINTER(ccp), ctypes.c_int,
                               ccp, cip, cip, cip]
        fromLayers.restype = ctypes.c_int

    for name, extra in (
            ("Pomade_InsertTubeCenterCV", [ctypes.c_int]),
            ("Pomade_DeleteTubeCenterCV", [ctypes.c_int]),
            ("Pomade_SetTubeLengthFor", [ctypes.c_float]),
            ("Pomade_MatchTubeSurface", []),
            ("Pomade_SnapTubeRootToScalp", []),
            ("Pomade_RelaxTubeCenter", [ctypes.c_float, ctypes.c_int]),
            ("Pomade_MoveTubeSectionRing",
             [ctypes.c_int, ctypes.c_float, ctypes.c_float]),
            ("Pomade_ScaleTubeSectionRing", [ctypes.c_int, ctypes.c_float]),
            ("Pomade_TwistTubeSectionRing", [ctypes.c_int, ctypes.c_float]),
            ("Pomade_MoveTubeSectionCV",
             [ctypes.c_int, ctypes.c_int, ctypes.c_float,
              ctypes.c_float]),
            ("Pomade_AddTubeSectionRing", [ctypes.c_float]),
            ("Pomade_RemoveTubeSectionRing", [ctypes.c_int]),
            ("Pomade_CopyTubeSectionRing", [ctypes.c_int, ctypes.c_int]),
    ):
        entry = getattr(dll, name)
        entry.argtypes = [cvp, ctypes.c_int] + extra
        entry.restype = ctypes.c_int

    dll.Pomade_SetTubeFillParams.argtypes = [
        cvp, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, cfp, ctypes.c_int]
    dll.Pomade_SetTubeFillParams.restype = ctypes.c_int
    dll.Pomade_GetTubeFillParams.argtypes = [
        cvp, ctypes.c_int, cfp, cip, cip, cfp, cip]
    dll.Pomade_GetTubeFillParams.restype = ctypes.c_int
    dll.Pomade_IsTubeFillSuspended.argtypes = [cvp, ctypes.c_int]
    dll.Pomade_IsTubeFillSuspended.restype = ctypes.c_int
    dll.Pomade_GetTubeParent.argtypes = [cvp, ctypes.c_int, cip, cip]
    dll.Pomade_GetTubeParent.restype = ctypes.c_int
    dll.Pomade_IsTubePersistent.argtypes = [cvp, ctypes.c_int]
    dll.Pomade_IsTubePersistent.restype = ctypes.c_int
    dll.Pomade_BakeEnqueueLevels.argtypes = [cvp]
    dll.Pomade_BakeEnqueueLevels.restype = ctypes.c_int
    dll.Pomade_GetTubeSectionFrame.argtypes = [
        cvp, ctypes.c_int, ctypes.c_int, cfp, cfp, cfp, cfp]
    dll.Pomade_GetTubeSectionFrame.restype = ctypes.c_int
    bindV5(dll)


# -- V5 (plan/18 section 3.6/3.7): the shaped sculpt stroke, the drawn-edge
# subdivide and the per-level draw mode ------------------------------------
#
# Module functions: the tool loops hold the session's model, not a
# StageLibrary. `dll` is read only for a ctx that is no binding object
# (13.4 migration: the loops' test doubles).

def bindV5(dll):
    """Bind the V5 stage entries onto a raw ctypes handle (13.4 migration)."""
    cvp = ctypes.c_void_p
    cip = ctypes.POINTER(ctypes.c_int)
    cfp = ctypes.POINTER(ctypes.c_float)
    dll.Pomade_SculptStrokeShaped.argtypes = [
        cvp, ctypes.c_int, ctypes.c_char_p, cfp, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, cfp, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, cip]
    dll.Pomade_SculptStrokeShaped.restype = ctypes.c_int
    dll.Pomade_SubdivideTubeEdge.argtypes = [
        cvp, ctypes.c_int, cfp, cfp, ctypes.c_int, cip, ctypes.c_int, cip]
    dll.Pomade_SubdivideTubeEdge.restype = ctypes.c_int
    dll.Pomade_SetLevelDrawMode.argtypes = [
        cvp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    dll.Pomade_SetLevelDrawMode.restype = ctypes.c_int
    dll.Pomade_GetLevelDrawMode.argtypes = [cvp, ctypes.c_int, cip, cip, cip]
    dll.Pomade_GetLevelDrawMode.restype = ctypes.c_int
    return dll


def _viewProj(camera):
    """The camera's row-major float[16] as a buffer the bindings read."""
    matrix = getattr(camera, "viewProj", None)
    if matrix is None:
        matrix = camera.viewProjArray()
    return array.array("f", [float(v) for v in matrix])


def sculptStrokeShaped(dll, ctx, tubeId, brush, camera, x, y, radiusPx,
                       deltaWorld, amount=0.0, tCenter=0.5, tRadius=0.0,
                       preserveLength=True, mirrorX=False):
    """One shaped stroke (plan/18 section 7 G13); returns the CVs moved.

    `camera` is a pomadeCamera.PomadeCamera: the loop resolved it once at
    press, and the brush falloff is measured in ITS pixels, which is what
    makes a screen-radius brush mean what the artist sees.
    """
    model = pomadeLib.asModel(ctx)
    if model is not None:
        return int(_call(
            "Pomade_SculptStrokeShaped", model.SculptStrokeShaped,
            int(tubeId), str(brush), list(_viewProj(camera)),
            int(camera.width), int(camera.height), float(x), float(y),
            float(radiusPx), [float(v) for v in deltaWorld], float(amount),
            float(tCenter), float(tRadius), 1 if preserveLength else 0,
            1 if mirrorX else 0))
    delta = (ctypes.c_float * 3)(*[float(v) for v in deltaWorld])
    touched = ctypes.c_int(0)
    status = dll.Pomade_SculptStrokeShaped(
        ctx, int(tubeId), str(brush).encode("ascii"),
        camera.viewProjArray(), int(camera.width), int(camera.height),
        ctypes.c_float(float(x)), ctypes.c_float(float(y)),
        ctypes.c_float(float(radiusPx)), delta, ctypes.c_float(float(amount)),
        ctypes.c_float(float(tCenter)), ctypes.c_float(float(tRadius)),
        1 if preserveLength else 0, 1 if mirrorX else 0,
        ctypes.byref(touched))
    if status != POMADE_OK:
        raise RuntimeError("Pomade_SculptStrokeShaped failed")
    return int(touched.value)


def subdivideTubeEdge(dll, ctx, tubeId, worldA, worldB, seed=0):
    """Split `tubeId` along a drawn edge; returns the two child ids."""
    model = pomadeLib.asModel(ctx)
    if model is not None:
        ids = _call("Pomade_SubdivideTubeEdge", model.SubdivideTubeEdge,
                    int(tubeId), [float(v) for v in worldA],
                    [float(v) for v in worldB], int(seed))
        return [int(i) for i in ids]
    a = (ctypes.c_float * 3)(*[float(v) for v in worldA])
    b = (ctypes.c_float * 3)(*[float(v) for v in worldB])
    out = (ctypes.c_int * 2)()
    got = ctypes.c_int(0)
    if dll.Pomade_SubdivideTubeEdge(ctx, int(tubeId), a, b, int(seed), out, 2,
                                   ctypes.byref(got)) != POMADE_OK:
        raise RuntimeError("Pomade_SubdivideTubeEdge failed")
    return [int(out[i]) for i in range(int(got.value))]


def levelDrawMode(dll, ctx, level):
    """(visible, xray, centersOnly) for `level`, or None."""
    model = pomadeLib.asModel(ctx)
    if model is not None:
        try:
            visible, xray, centers = model.GetLevelDrawMode(int(level))
        except RuntimeError:
            return None
        return (bool(visible), bool(xray), bool(centers))
    visible = ctypes.c_int(1)
    xray = ctypes.c_int(0)
    centers = ctypes.c_int(0)
    if dll.Pomade_GetLevelDrawMode(ctx, int(level), ctypes.byref(visible),
                                  ctypes.byref(xray),
                                  ctypes.byref(centers)) != POMADE_OK:
        return None
    return (bool(visible.value), bool(xray.value), bool(centers.value))


def setLevelDrawMode(dll, ctx, level, visible, xray, centersOnly):
    """Drive the per-level draw mode (the ladder's centers-only rung)."""
    model = pomadeLib.asModel(ctx)
    if model is not None:
        try:
            model.SetLevelDrawMode(int(level), 1 if visible else 0,
                                   1 if xray else 0, 1 if centersOnly else 0)
        except RuntimeError:
            return False
        return True
    return dll.Pomade_SetLevelDrawMode(ctx, int(level), 1 if visible else 0,
                                      1 if xray else 0,
                                      1 if centersOnly else 0) == POMADE_OK


# -- SL-03: whole-tube Delete ------------------------------------------------

def bindRemoveTubes(dll):
    """Bind Pomade_RemoveTubes on a raw ctypes handle (13.4 migration)."""
    dll.Pomade_RemoveTubes.argtypes = [ctypes.c_void_p,
                                      ctypes.POINTER(ctypes.c_int),
                                      ctypes.c_int]
    dll.Pomade_RemoveTubes.restype = ctypes.c_int
    # The refusal reason is read straight after; without a restype ctypes
    # would hand back the pointer as an int.
    dll.Pomade_StageGetLastError.argtypes = []
    dll.Pomade_StageGetLastError.restype = ctypes.c_char_p
    return dll


def removeTubes(dll, ctx, tubeIds):
    """Remove `tubeIds` (with their subtrees); raises with the model's reason.

    One call is one undo step, so a multi-tube Delete undoes in one Ctrl+Z.
    L1 roots (tube 0 included) are refused by the model: filter them first.
    """
    ids = [int(t) for t in tubeIds]
    if not ids:
        raise RuntimeError("Pomade_RemoveTubes failed: no tube ids")
    model = pomadeLib.asModel(ctx)
    if model is not None:
        _call("Pomade_RemoveTubes", model.RemoveTubes, array.array("i", ids))
        return
    bindRemoveTubes(dll)
    ids = (ctypes.c_int * len(ids))(*ids)
    if dll.Pomade_RemoveTubes(ctx, ids, len(ids)) != POMADE_OK:
        reason = dll.Pomade_StageGetLastError()
        raise RuntimeError("Pomade_RemoveTubes failed: %s"
                           % (reason.decode("utf-8") if reason else ""))
