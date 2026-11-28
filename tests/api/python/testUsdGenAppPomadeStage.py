# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""13.3 B2: smoke test of the Pomade stage, committer and bake bindings in
usdGenApp._usdGenApp. Plain python, no pxr import. argv: braid groom .usda, scratch
dir for bake output."""

import array
import gc
import os
import shutil
import sys
import time

import numpy as np

GROOM = "/PomadeGroom"

STAGE_METHODS = (
    "Hydrate", "HydrateFromLayers", "InsertTubeCenterCV", "DeleteTubeCenterCV",
    "SetTubeLengthFor", "MatchTubeSurface", "SnapTubeRootToScalp",
    "RelaxTubeCenter", "MoveTubeSectionRing", "ScaleTubeSectionRing",
    "TwistTubeSectionRing", "MoveTubeSectionCV", "AddTubeSectionRing",
    "RemoveTubeSectionRing", "CopyTubeSectionRing", "SetTubeFillParams",
    "GetTubeFillParams", "IsTubeFillSuspended", "GetTubeParent",
    "IsTubePersistent", "RemoveTubes", "GetTubeSectionFrame",
    "SculptStrokeShaped", "SubdivideTubeEdge", "SetLevelDrawMode",
    "GetLevelDrawMode", "CtypesHandle", "FromCtypesHandle")
COMMITTER_METHODS = (
    "CommitterCreate", "CommitterEnqueue", "CommitterSwap",
    "CommitterTakeDiagnostic", "CommitterFailedVersion",
    "CommitterCommittedVersion", "CommitterPendingVersion",
    "CommitterLastSwapMs", "CommitterPartialMode", "CommitterCancelCooks",
    "CommitterSetSwapBudgetMs", "CommitterDetach", "CommitterReattach",
    "CommitterSetScalpPath", "CommitterSetScalpTarget", "CtypesHandle",
    "FromCtypesHandle")
BAKE_METHODS = (
    "BakeCreate", "BakeSetOptions", "BakeEnqueue", "BakeEnqueueLevels",
    "BakeTakeCompleted", "BakeSwap", "BakePendingVersion",
    "BakeCompletedVersion", "CtypesHandle", "FromCtypesHandle")

_failures = []


def check(cond, what):
    if not cond:
        _failures.append(what)
        print("FAIL: " + what)


def raises(fn, needle, what):
    """fn() raises RuntimeError whose text contains needle."""
    try:
        fn()
    except RuntimeError as e:
        check(needle in str(e), "%s: message %r lacks %r" % (what, str(e), needle))
        return
    check(False, what + ": did not raise")


def testSurface(m):
    for cls, names in ((m.PomadeApi, STAGE_METHODS),
                       (m.PomadeCommitterApi, COMMITTER_METHODS),
                       (m.PomadeBakeApi, BAKE_METHODS)):
        for name in names:
            check(hasattr(cls, name), "%s.%s is bound" % (cls.__name__, name))
    for name, value in (("Swapped", 0), ("PartialProgress", 1),
                        ("NothingPending", 2), ("SkippedGesture", 3),
                        ("SkippedStale", 4), ("Detached", 5)):
        check(getattr(m.PomadeCommitterApi, name, None) == value,
              "PomadeCommitterApi.%s == %d" % (name, value))


def testModel(m, groomFile):
    api = m.PomadeApi.Create()
    # PomadeApi's FromCtypesHandle borrows (testUsdGenAppPomade): a second
    # object over the same model.
    check(m.PomadeApi.FromCtypesHandle(api.CtypesHandle()).CtypesHandle()
          == api.CtypesHandle(),
          "PomadeApi.FromCtypesHandle addresses the same model")
    try:
        m.PomadeApi.FromCtypesHandle(0)
        check(False, "FromCtypesHandle(0) raises")
    except ValueError:
        pass

    # Errors carry the facade status text.
    raises(lambda: api.GetLevelDrawMode(0), "level must be >= 1",
           "GetLevelDrawMode(0)")
    raises(lambda: api.Hydrate(groomFile + ".missing", GROOM), "cannot open",
           "Hydrate(missing file)")
    raises(lambda: api.GetTubeParent(0), "unknown tube", "GetTubeParent on empty model")

    api.SetLevelDrawMode(2, 1, 1, 1)
    check(api.GetLevelDrawMode(2) == (1, 1, 1), "level draw mode round trip")
    api.SetLevelDrawMode(2, 1, 0, 0)

    counts = api.Hydrate(groomFile, GROOM)
    check(counts == (6, 82, 0), "Hydrate counts %r" % (counts,))
    counts = api.HydrateFromLayers([groomFile], GROOM)
    check(counts == (6, 82, 0), "HydrateFromLayers counts %r" % (counts,))

    check(api.GetTubeParent(0) == (-1, -1), "tube 0 is an L1 root")
    check(api.GetTubeParent(2) == (0, 1), "tube 2 is child 1 of tube 0")
    check(api.IsTubeFillSuspended(0) == 1, "tube 0 fill suspended (has children)")
    check(api.IsTubePersistent(2) == 0, "tube 2 not persistent")
    raises(lambda: api.IsTubePersistent(9999), "unknown tube", "IsTubePersistent(unknown)")

    fill = api.GetTubeFillParams(2)
    check(len(fill) == 5 and fill[1] == 8, "GetTubeFillParams %r" % (fill,))
    api.SetTubeFillParams(2, fill[0], fill[1], fill[2], fill[3],
                          np.array([0.0, 1.0, 1.0, 0.5], np.float32))
    check(api.GetTubeFillParams(2)[4] == 4, "numpy profile reaches the model")
    api.SetTubeFillParams(2, fill[0], fill[1], fill[2], fill[3],
                          array.array("f", [0.0, 1.0]))
    check(api.GetTubeFillParams(2)[4] == 2, "buffer-protocol profile reaches the model")
    api.SetTubeFillParams(2, fill[0], fill[1], fill[2], fill[3])
    check(api.GetTubeFillParams(2)[4] == 0, "profile=None clears it")

    origin, frame, scale, twist = api.GetTubeSectionFrame(2, 0)
    check(origin.dtype == np.float32 and origin.shape == (3,), "frame origin is float32[3]")
    check(frame.shape == (3, 3), "frame axes are float32[3,3]")
    check(np.allclose(np.linalg.norm(frame, axis=1), 1.0, atol=1e-4), "frame axes are unit")
    check(isinstance(scale, float) and isinstance(twist, float), "scale and twist are floats")

    api.MoveTubeSectionRing(2, 0, 0.01, 0.0)
    api.ScaleTubeSectionRing(2, 0, 1.0)
    raises(lambda: api.MoveTubeSectionRing(9999, 0, 0.0, 0.0), "unknown tube",
           "MoveTubeSectionRing(unknown)")

    vp = [1.0 if i % 5 == 0 else 0.0 for i in range(16)]
    touched = api.SculptStrokeShaped(2, "comb", vp, 100, 100, 50.0, 50.0, 1000.0,
                                     (0.0, 0.01, 0.0), 0.01, 0.5, 0.0, 1, 0)
    check(isinstance(touched, int) and touched >= 0, "SculptStrokeShaped -> %r" % (touched,))

    kids = api.SubdivideTubeEdge(2, (origin - 2 * frame[0]).tolist(),
                                 (origin + 2 * frame[0]).tolist(), 3)
    check(kids.dtype == np.int32 and kids.shape == (2,), "SubdivideTubeEdge -> %r" % (kids,))
    for kid in kids:
        check(api.GetTubeParent(int(kid))[0] == 2, "child %d parented to 2" % kid)
    api.RemoveTubes(np.array([int(kids[0])], np.int32))
    raises(lambda: api.GetTubeParent(int(kids[0])), "unknown tube", "removed child is gone")
    raises(lambda: api.RemoveTubes(np.array([0])), "L1 root", "RemoveTubes(L1 root)")
    return api


def testBake(m, api, outDir):
    bake = m.PomadeBakeApi.BakeCreate(api, outDir)
    check(m.PomadeBakeApi.FromCtypesHandle(bake.CtypesHandle()) is bake,
          "PomadeBakeApi.FromCtypesHandle returns the same object")
    raises(lambda: bake.BakeSetOptions(-1, 0), "levelCount", "BakeSetOptions(levelCount 0)")
    check(bake.BakeTakeCompleted() is None, "nothing completed before an enqueue")
    bake.BakeSetOptions(-1, 3)
    bake.BakeEnqueueLevels()
    pending = bake.BakePendingVersion()
    check(pending > 0, "BakeEnqueueLevels set a pending version")
    done = None
    deadline = time.time() + 120.0
    while done is None and time.time() < deadline:
        done = bake.BakeTakeCompleted()
        if done is None:
            time.sleep(0.02)
    check(done is not None, "the bake completed")
    if done is not None:
        version, path = done
        check(version == pending, "completed version %d == pending %d" % (version, pending))
        check(os.path.isfile(path), "baked map %s exists" % path)
        raises(lambda: bake.BakeSwap(version, "anon:missing", "/R", path),
               "unknown live layer", "BakeSwap(unknown layer)")
    check(bake.BakeCompletedVersion() == pending, "BakeCompletedVersion")
    return bake


def testCommitter(m, api):
    C = m.PomadeCommitterApi
    raises(lambda: C.CommitterCreate(api, "relative", None), "absolute",
           "CommitterCreate(relative path)")
    cc = C.CommitterCreate(api, GROOM)
    check(C.FromCtypesHandle(cc.CtypesHandle()) is cc,
          "PomadeCommitterApi.FromCtypesHandle returns the same object")
    check(cc.CommitterCommittedVersion() == 0, "nothing committed yet")
    check(cc.CommitterTakeDiagnostic() == "", "no diagnostic yet")
    raises(lambda: cc.CommitterSwap("anon:missing", 0), "unknown live layer",
           "CommitterSwap(unknown layer)")
    cc.CommitterSetSwapBudgetMs(4.0)
    cc.CommitterSetScalpPath(None)
    cc.CommitterSetScalpTarget("/World/Scalp", None)
    check(cc.CommitterCancelCooks() == 0, "no description, no cooks to cancel")
    cc.CommitterDetach()
    cc.CommitterReattach()
    check(isinstance(cc.CommitterLastSwapMs(), float), "CommitterLastSwapMs is a float")
    check(cc.CommitterPartialMode() in (0, 1), "CommitterPartialMode")
    return cc


def main():
    groomFile, outDir = sys.argv[1], sys.argv[2]
    shutil.rmtree(outDir, ignore_errors=True)
    os.makedirs(outDir)
    from usdGenApp import _usdGenApp as m

    testSurface(m)
    # The module and its non-stage calls stay pxr-free. Opening a stage
    # (Hydrate) is OpenUSD's business: once its libraries load into a live
    # interpreter Tf imports their script modules, so the check runs here.
    probe = m.PomadeApi.Create()
    probe.SetLevelDrawMode(1, 1, 0, 0)
    del probe
    check(not any(n == "pxr" or n.startswith("pxr.") for n in sys.modules),
          "importing and driving the bindings pulled in pxr")
    api = testModel(m, groomFile)
    bake = testBake(m, api, outDir)
    cc = testCommitter(m, api)

    # The committer and bake keep their model alive.
    del api
    gc.collect()
    cc.CommitterEnqueue()
    check(cc.CommitterPendingVersion() > 0, "committer still drives its model")
    check(bake.BakePendingVersion() > 0, "bake still holds its model")
    del cc, bake
    gc.collect()

    if _failures:
        sys.exit(1)
    print("PASS: Pomade stage, committer and bake bindings")


if __name__ == "__main__":
    main()
