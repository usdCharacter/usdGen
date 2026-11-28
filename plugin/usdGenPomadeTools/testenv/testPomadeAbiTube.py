# testPomadeAbiTube -- T3: Tube + Fill modes through the C ABI
# (plan/17 P3 exit).
#
# ABI-level by name since plan/18 V2: this script drives the C ABI
# directly and never touches the viewport, so it is a regression
# test for the model, not a proof that the tool works. The gesture
# proof for this mode is the matching testUsdviewPomade* script.
#
#   testusdview --testScript plugin/usdGenPomadeTools/testenv/testPomadeAbiTube.py \
#               examples/pomade-graph-scalp.usda
#
# with the same PXR_PLUGINPATH_NAME / PYTHONPATH the T2 editor test uses,
# plus the staged usdGenPomadeTools package and the usdGenPomade DLL (via
# USDGENPOMADE_DLL or the build tree). The scalp is the 4x4 quad grid in XZ:
# face f = ix*4 + iz covers x in [ix, ix+1], z in [iz, iz+1], and (x, z) on
# that face is (u = z - iz, v = x - ix).
#
# Proven here (the ABI path; per-kernel semantics stay in
# tests/hosts/usdGenPomade/testUsdGenPomadeTubes.cpp):
#   * a stroked region rasterises and auto-tubes (5 center CVs, >= 2 rings
#     of 8);
#   * center edits move the CV, bump the version, and insert/delete round
#     trips the count;
#   * section twist/scale/per-CV edits read back, and add/remove round
#     trips the ring count;
#   * fill params round-trip, a full refill yields guides x 8 CVs, and the
#     root census matches;
#   * K11 hits a guide CV through the identity projection, misses far
#     away, and the empty kind mask misses everywhere.
import array
import os
import sys

failures = 0

# PomadePickKind (pomadeTube.h): TubeVert=1, CenterCV=2, SectionCV=4,
# GraphNode=8, Guide=16, All=0x1F.
PICK_GUIDE = 16
PICK_ALL = 0x1F


def check(ok, what):
    global failures
    if ok:
        print("ok:   %s" % what)
    else:
        failures += 1
        print("FAIL: %s" % what)


def locate(x, z):
    """(face, u, v) for a scalp position (x, z)."""
    import math
    ix = min(max(int(math.floor(x)), 0), 3)
    iz = min(max(int(math.floor(z)), 0), 3)
    return (ix * 4 + iz, float(z - iz), float(x - ix))


def succeeds(call, *args):
    """True when the binding call returns instead of raising."""
    try:
        call(*args)
    except RuntimeError:
        return False
    return True


def strokeRect(model, corners, snap):
    """Stroke a closed rectangle; returns (rc, chain, closed), rc 0 when the
    stroke was accepted."""
    samples = []
    per = 5
    for k in range(len(corners)):
        x0, z0 = corners[k]
        x1, z1 = corners[(k + 1) % len(corners)]
        for i in range(per):
            t = float(i) / float(per)
            samples.append((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t))
    samples.append(corners[0])
    faces = array.array("i", [0] * len(samples))
    uvs = array.array("f", [0.0] * (2 * len(samples)))
    for i, (x, z) in enumerate(samples):
        face, u, v = locate(x, z)
        faces[i] = face
        uvs[2 * i] = u
        uvs[2 * i + 1] = v
    try:
        nodes, closed, _weldStart, _weldEnd = model.GraphStroke(
            faces, uvs, snap, 0.05)
    except RuntimeError:
        return (1, [], False)
    return (0, [int(n) for n in nodes], bool(closed))


def readSection(model, ring):
    try:
        t, uv, scale, twist = model.GetSection(ring)
    except RuntimeError:
        return (1, 0.0, [], 0, 0.0, 0.0)
    return (0, float(t), [float(x) for x in uv.ravel()], int(uv.shape[0]),
            float(scale), float(twist))


def pick(model, viewProj, x, y, radiusPx, mask):
    """(ok, hit): hit is None on a miss, else (kind, index, sub, dist, depth)."""
    try:
        return True, model.Pick(viewProj, 400, 400, x, y, radiusPx, mask)
    except RuntimeError:
        return False, None


def run(stage):
    global failures
    # Under testusdview the script is exec'd (no __file__) but the staged
    # package is already on PYTHONPATH; the insert only helps direct runs.
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        here = ""
    if here:
        sys.path.insert(0, os.path.normpath(os.path.join(
            here, "..", "python")))
    try:
        from usdGenPomadeTools import pomadeLib
    except ImportError as exc:
        print("FAIL: cannot import usdGenPomadeTools: %s" % exc)
        return 1
    try:
        lib = pomadeLib.Library()
    except OSError as exc:
        print("FAIL: %s" % exc)
        return 1

    scalp = stage.GetPrimAtPath("/Scalp")
    check(scalp, "the stage carries /Scalp")
    if not scalp:
        return 1
    points = scalp.GetAttribute("points").Get()
    counts = scalp.GetAttribute("faceVertexCounts").Get()
    indices = scalp.GetAttribute("faceVertexIndices").Get()
    flat = [float(c) for p in points for c in (p[0], p[1], p[2])]
    pts = array.array("f", flat)
    cnt = array.array("i", [int(c) for c in counts])
    idx = array.array("i", [int(i) for i in indices])

    model = None
    try:
        model = lib.app.PomadeApi.Create()
    except RuntimeError:
        pass
    check(model is not None, "model creates")
    if model is None:
        return 1
    check(succeeds(model.BindScalp, pts, cnt, idx), "scalp binds")

    # One interior region: x in [0, 4], z in [1, 3] (8 faces of roots).
    rc, chain, closed = strokeRect(
        model, [(0.0, 1.0), (4.0, 1.0), (4.0, 3.0), (0.0, 3.0)], 0.1)
    check(rc == 0 and closed, "the region stroke closes")
    check(succeeds(model.Rasterise), "K3 rasterises")
    regions, uncovered, intersected = model.GetRegionStats()
    check(regions == 1, "one region rasterised")

    # -- Tube mode ------------------------------------------------------
    check(succeeds(model.BuildTubeFromRegion, 0, 5, 8, 2.0),
          "auto-tube builds from region 0")
    check(model.GetCenterCVCount() == 5,
          "the tube holds 5 center CVs")
    rings = model.GetSectionCount()
    check(rings >= 2, "the tube holds >= 2 rings (got %d)" % rings)
    check(model.GetTubeRegionId() == 0,
          "the tube is rooted in region 0")

    before = None
    try:
        before = model.GetCenterCV(2)
    except RuntimeError:
        pass
    check(before is not None, "center CV 2 reads")
    v0 = model.GetVersion()
    check(succeeds(model.MoveCenterCV, 2, 0.1, 0.0, 0.2), "center CV 2 moves")
    after = model.GetCenterCV(2)
    check(model.GetVersion() == v0 + 1,
          "the move bumps the version")
    check(abs(after[0] - before[0] - 0.1) < 1e-5
          and abs(after[2] - before[2] - 0.2) < 1e-5,
          "center CV 2 sits at the moved position")
    check(succeeds(model.InsertCenterCV, 2)
          and model.GetCenterCVCount() == 6,
          "insert grows the center to 6")
    check(succeeds(model.DeleteCenterCV, 2)
          and model.GetCenterCVCount() == 5,
          "delete shrinks the center back to 5")
    check(succeeds(model.SetTubeLength, 3.0), "tube length sets")

    rc, t, uv, n, scale, twist = readSection(model, 0)
    check(rc == 0 and n == 8, "ring 0 reads with 8 CVs (got %d)" % n)
    check(succeeds(model.TwistSectionRing, 0, 0.5), "ring 0 twists")
    rc, _, _, _, _, twist2 = readSection(model, 0)
    check(rc == 0 and abs(twist2 - twist - 0.5) < 1e-5,
          "the twist reads back (+0.5)")
    check(succeeds(model.ScaleSectionRing, 0, 1.5), "ring 0 scales")
    rc, _, _, _, scale2, _ = readSection(model, 0)
    check(rc == 0 and abs(scale2 - scale * 1.5) < 1e-5,
          "the scale reads back (x1.5)")
    slotU, slotV = uv[2 * 3], uv[2 * 3 + 1]
    check(succeeds(model.MoveSectionCV, 0, 3, 0.1, -0.2),
          "ring 0 slot 3 moves")
    rc, _, uv2, _, _, _ = readSection(model, 0)
    check(rc == 0 and abs(uv2[2 * 3] - slotU - 0.1) < 1e-5
          and abs(uv2[2 * 3 + 1] - slotV + 0.2) < 1e-5,
          "the section CV reads back moved")
    newRings = -1
    try:
        newRings = model.AddSectionRing(0.33)
    except RuntimeError:
        pass
    check(newRings == rings + 1, "add ring grows to %d" % (rings + 1))
    added = -1
    for r in range(max(newRings, 0)):
        rc, rt, _, _, _, _ = readSection(model, r)
        if rc == 0 and abs(rt - 0.33) < 1e-4:
            added = r
    check(added >= 0, "the added ring sorts by t")
    check(added < 0 or succeeds(model.RemoveSectionRing, added)
          and model.GetSectionCount() == rings,
          "remove shrinks back to %d" % rings)
    check(succeeds(model.SetSoftSelection, 0.5, 0.25),
          "soft selection sets")
    sc, sr = model.GetSoftSelection()
    check(abs(sc - 0.5) < 1e-6 and abs(sr - 0.25) < 1e-6,
          "soft selection reads back")
    check(succeeds(model.SetDisplaySegments, 3)
          and model.GetDisplaySegments() == 3,
          "display segments round-trip")

    # -- Fill mode ------------------------------------------------------
    check(succeeds(model.SetFillParams, 50.0, 8, 11, 0.25), "fill params set")
    density, cvCount, seed, edgeBias, _profile = model.GetFillParams()
    check(abs(density - 50.0) < 1e-6 and cvCount == 8
          and seed == 11 and abs(edgeBias - 0.25) < 1e-6,
          "fill params read back")
    check(succeeds(model.SetPreviewFraction, 0.25)
          and abs(model.GetPreviewFraction() - 0.25) < 1e-6,
          "preview fraction round-trips")
    check(succeeds(model.RefillGuides, 1.0), "full-density refill runs")
    guides, cv = model.GetGuideCounts()
    check(guides > 0 and cv == 8,
          "the refill yields guides x 8 CVs (got %d)" % guides)
    gpoints = None
    got = -1
    try:
        gpoints, gcounts = model.ReadGuidePreview()
        got = len(gcounts)
    except RuntimeError:
        pass
    check(gpoints is not None and got == guides,
          "the guide preview reads %d guides" % guides)
    roots = -1
    try:
        roots = len(model.ReadGuideRoots()[0])
    except RuntimeError:
        pass
    check(roots == guides, "the root census matches (%d)" % guides)

    # -- K11 pick ---------------------------------------------------------
    # Identity projection over a 400x400 view: NDC (x, y) -> pixels
    # ((x/2+1/2)*400, (1-(y/2+1/2))*400). Guide 0 CV 0 is the target.
    viewProj = array.array("f", (1, 0, 0, 0, 0, 1, 0, 0,
                                 0, 0, 1, 0, 0, 0, 0, 1))
    gx, gy = float(gpoints[0][0]), float(gpoints[0][1])
    px = (gx * 0.5 + 0.5) * 400.0
    py = (1.0 - (gy * 0.5 + 0.5)) * 400.0
    ok, hit = pick(model, viewProj, px, py, 5.0, PICK_GUIDE)
    check(ok and hit is not None and hit[0] == PICK_GUIDE,
          "K11 hits guide 0 at its projection")
    ok, hit = pick(model, viewProj, -1000.0, -1000.0, 5.0, PICK_ALL)
    check(ok and hit is None, "K11 misses far from the groom")
    ok, hit = pick(model, viewProj, px, py, 5.0, 0)
    check(ok and hit is None, "K11 with the empty mask misses everywhere")

    model.Destroy()
    print("testPomadeAbiTube: %d failure(s)" % failures)
    return 1 if failures else 0


def testUsdviewInputFunction(appController):
    model = getattr(appController, "_dataModel", appController)
    return run(model.stage)


if __name__ == "__main__":
    # Direct stage run (no usdview): python testPomadeAbiTube.py stage.usda
    from pxr import Usd
    if len(sys.argv) != 2:
        print("usage: testPomadeAbiTube.py <stage.usda>")
        sys.exit(2)
    sys.exit(run(Usd.Stage.Open(sys.argv[1])))
