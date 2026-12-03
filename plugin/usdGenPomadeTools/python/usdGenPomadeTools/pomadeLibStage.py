# usdGenPomadeTools.pomadeLibStage -- the stage-contract half of the
# Pomade model (V0b) over usdGenApp._usdGenApp.
#
# Hydrate, the per-tube forms of the section/center/fill operations, and the
# bake enqueue that carries the hierarchy: PomadeApi and PomadeBakeApi
# methods. `ctx` is the PomadeApi (or a test double with its methods).
#
# Qt-free, like every module under this package (plan/08 section 1.2).
from __future__ import annotations

import array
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
    """Stage-contract operations over a model."""

    def __init__(self, library=None):
        self.library = library if library is not None else pomadeLib.Library()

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
        removeTubes(ctx, tubeIds)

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


# -- V5 (plan/18 section 3.6/3.7): the shaped sculpt stroke, the drawn-edge
# subdivide and the per-level draw mode ------------------------------------
#
# Module functions: the tool loops hold the session's model, not a
# StageLibrary.

def _viewProj(camera):
    """The camera's row-major float[16] as a buffer the bindings read."""
    matrix = getattr(camera, "viewProj", None)
    if matrix is None:
        matrix = camera.viewProjArray()
    return array.array("f", [float(v) for v in matrix])


def sculptStrokeShaped(ctx, tubeId, brush, camera, x, y, radiusPx,
                       deltaWorld, amount=0.0, tCenter=0.5, tRadius=0.0,
                       preserveLength=True, mirrorX=False):
    """One shaped stroke (plan/18 section 7 G13); returns the CVs moved.

    `camera` is a pomadeCamera.PomadeCamera: the loop resolved it once at
    press, and the brush falloff is measured in ITS pixels, which is what
    makes a screen-radius brush mean what the artist sees.
    """
    return int(_call(
        "Pomade_SculptStrokeShaped", _model(ctx).SculptStrokeShaped,
        int(tubeId), str(brush), list(_viewProj(camera)),
        int(camera.width), int(camera.height), float(x), float(y),
        float(radiusPx), [float(v) for v in deltaWorld], float(amount),
        float(tCenter), float(tRadius), 1 if preserveLength else 0,
        1 if mirrorX else 0))


def subdivideTubeEdge(ctx, tubeId, worldA, worldB, seed=0):
    """Split `tubeId` along a drawn edge; returns the two child ids."""
    ids = _call("Pomade_SubdivideTubeEdge", _model(ctx).SubdivideTubeEdge,
                int(tubeId), [float(v) for v in worldA],
                [float(v) for v in worldB], int(seed))
    return [int(i) for i in ids]


def levelDrawMode(ctx, level):
    """(visible, xray, centersOnly) for `level`, or None."""
    model = pomadeLib.asModel(ctx)
    if model is None:
        return None
    try:
        visible, xray, centers = model.GetLevelDrawMode(int(level))
    except RuntimeError:
        return None
    return (bool(visible), bool(xray), bool(centers))


def setLevelDrawMode(ctx, level, visible, xray, centersOnly):
    """Drive the per-level draw mode (the ladder's centers-only rung)."""
    model = pomadeLib.asModel(ctx)
    if model is None:
        return False
    try:
        model.SetLevelDrawMode(int(level), 1 if visible else 0,
                               1 if xray else 0, 1 if centersOnly else 0)
    except RuntimeError:
        return False
    return True


# -- SL-03: whole-tube Delete ------------------------------------------------

def removeTubes(ctx, tubeIds):
    """Remove `tubeIds` (with their subtrees); raises with the model's reason.

    One call is one undo step, so a multi-tube Delete undoes in one Ctrl+Z.
    L1 roots (tube 0 included) are refused by the model: filter them first.
    """
    ids = [int(t) for t in tubeIds]
    if not ids:
        raise RuntimeError("Pomade_RemoveTubes failed: no tube ids")
    _call("Pomade_RemoveTubes", _model(ctx).RemoveTubes, array.array("i", ids))
