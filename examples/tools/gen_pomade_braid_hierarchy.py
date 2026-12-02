"""Regenerate examples/pomade-braid-hierarchy.usda from the COMMITTER.

The braid example used to be hand-authored text, which is exactly how the
committer's missing hierarchy stayed hidden (plan/18 §7 G1). This script
drives the real pipeline instead: it builds the model through usdGenApp,
lets PomadeCommitter serialise it into a live layer, and flattens the stage
that carries it. Every UsdGenTube, its nesting, its deltas and the Guides in
the output are bytes the tool wrote.

Run it with the OpenUSD python that usdGen builds against, with the staged
usdGenApp package (<usdgen-build>/python) and OpenUSD's python on
PYTHONPATH:

    $env:PYTHONPATH = "<usdgen-build>\\python;$env:USD\\lib\\python"
    python examples\\tools\\gen_pomade_braid_hierarchy.py
"""
from __future__ import annotations

import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from usdGenApp import _usdGenApp

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))

OUT = os.path.join(_ROOT, "examples", "pomade-braid-hierarchy.usda")
GRID = 4  # a GRID x GRID quad scalp in the XZ plane

HEADER = """
# POMADE BRAID HIERARCHY (plan/17 P4 / plan/18 V0b exit)
#
# COMMITTER OUTPUT. Regenerate with:
#     python examples/tools/gen_pomade_braid_hierarchy.py
# Nothing below /PomadeGroom is hand-authored: PomadeCommitter wrote the tube
# hierarchy (nested prims, childIndex, subdivide:*, deltas, the
# UsdGenTubeHierarchyAPI on the kept on-the-fly parent) and the Guides
# (K8/K9/K10 per leaf tube). PomadeHydrateModel reads this file back into an
# identical model, which is what testUsdGenPomadeCommit asserts.
#
#   PomadeGroom/Tubes/tube0                  L1 tube, rooted in region 0
#   PomadeGroom/Tubes/tube0/tube1, tube2     its two L2 children (k-means)
#   .../tube1/tube17, .../tube1/tube18      two L3 grandchildren
#   PomadeGroom/Tubes/group1                 the kept on-the-fly parent over
#                                           the two L2 children (members +
#                                           persistent)
# Prim names carry the model's stable tube ids (child = parent * 16 + 1 +
# childIndex), which is what lets hydrate re-mint them.
#   PomadeGroom/Guides                one fill per LEAF tube; a subdivided
#                                    parent's own fill is suspended (§2.3)
#   Groom/Hair                       the usdGen description the committer
#                                    filled in with a GuideInterpolate op
#
# View it:   .\\bin\\launch_usdview.ps1 examples\\pomade-braid-hierarchy.usda
"""


def _gridMesh():
    points, counts, indices = [], [], []
    for ix in range(GRID + 1):
        for iz in range(GRID + 1):
            points.extend((float(ix), 0.0, float(iz)))

    def pid(ix, iz):
        return ix * (GRID + 1) + iz

    for ix in range(GRID):
        for iz in range(GRID):
            counts.append(4)
            indices.extend((pid(ix, iz), pid(ix, iz + 1),
                            pid(ix + 1, iz + 1), pid(ix + 1, iz)))
    return points, counts, indices


def _locate(x, z):
    """(faceId, u, v) for a point on the grid, in the PomadeFacePosition
    encoding the graph ABI takes."""
    ix = min(max(int(x), 0), GRID - 1)
    iz = min(max(int(z), 0), GRID - 1)
    return ix * GRID + iz, z - iz, x - ix


def _buildGraph(api):
    """Two adjoining rectangles: region 0 over x in [0, 2], region 1 over
    x in [2, 4], both z in [1, 3]."""
    nodes = []
    for (x, z) in ((0.0, 1.0), (2.0, 1.0), (2.0, 3.0), (0.0, 3.0),
                   (4.0, 1.0), (4.0, 3.0)):
        face, u, v = _locate(x, z)
        nodes.append(api.GraphAddNode(face, u, v))
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (4, 5), (5, 2))
    for a, b in edges:
        api.GraphConnect(nodes[a], nodes[b])
    api.Rasterise()


def _subdivide(api, tubeId, count, seed):
    return [int(i) for i in api.SubdivideTube(tubeId, count, "kmeans", seed)]


def _scaffold(stage, points, counts, indices):
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    camera = UsdGeom.Camera.Define(stage, "/World/Cam")
    camera.AddTransformOp().Set(Gf.Matrix4d(
        0.749, 0.0, -0.663, 0.0,
        -0.166, 0.968, -0.188, 0.0,
        0.641, 0.251, 0.725, 0.0,
        4.6, 3.0, 6.0, 1.0))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Scalp")
    mesh.CreatePointsAttr([Gf.Vec3f(points[i * 3], points[i * 3 + 1],
                                    points[i * 3 + 2])
                           for i in range(len(points) // 3)])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(GRID, 0, GRID)])
    stage.DefinePrim("/Groom", "Scope")
    stage.DefinePrim("/Groom/Hair", "UsdGenDescription")
    stage.DefinePrim("/Groom/Hair/Ops", "Scope")


def main():
    api = _usdGenApp.PomadeApi.Create()
    points, counts, indices = _gridMesh()
    api.BindScalp(np.asarray(points, np.float32), np.asarray(counts, np.int32),
                  np.asarray(indices, np.int32))
    _buildGraph(api)

    # One L1 tube over region 0, then the braid: two L2 children, two L3
    # grandchildren under the first, a sculpted L2 sibling, and a kept
    # on-the-fly parent over the two L2 children.
    api.BuildTubeFromRegion(0, 5, 8, 3.0)
    api.SetFillParams(24.0, 8, 5, 0.0, None)
    kids = _subdivide(api, 0, 2, 3)
    grand = _subdivide(api, kids[0], 2, 7)
    api.MoveTubeCenterCV(kids[1], 3, 0.18, 0.0, 0.10)
    api.MoveTubeCenterCV(grand[1], 4, -0.08, 0.0, 0.12)
    api.SetTubeFillParams(grand[0], 10.0, 6, 11, 0.2)
    group = api.GroupTubes(np.asarray(kids[:2], np.int32), 0)
    api.MakePersistent(group)
    api.Rasterise()

    # The stage the committer writes into: scaffolding in the root layer,
    # the live layer sublayered under it so Flatten folds both together.
    stage = Usd.Stage.CreateInMemory("pomade-braid")
    _scaffold(stage, points, counts, indices)
    live = Sdf.Layer.CreateAnonymous("pomade-braid-live")
    stage.GetRootLayer().subLayerPaths.insert(0, live.identifier)

    committer = _usdGenApp.PomadeCommitterApi.CommitterCreate(
        api, "/PomadeGroom", "/Groom/Hair")
    committer.CommitterSetScalpPath("/World/Scalp")
    committer.CommitterEnqueue(1, 1, 1, "/Groom/Hair/Ops/pomadeInterp")
    want = api.GetVersion()
    for _ in range(20000):
        committer.CommitterSwap(live.identifier, 0)
        if committer.CommitterCommittedVersion() >= want:
            break
    if committer.CommitterCommittedVersion() < want:
        raise RuntimeError("the committer never caught up with the model")

    flat = stage.Flatten()
    flat.documentation = (
        "Pomade V0b: an L1/L2/L3 braid hierarchy and its guides, written by "
        "PomadeCommitter and read back by PomadeHydrateModel.")
    text = flat.ExportToString()
    # Put the explanation under the layer metadata block, where the other
    # examples carry theirs.
    marker = "\n)\n"
    cut = text.index(marker) + len(marker)
    text = text[:cut] + HEADER + text[cut:]
    with open(OUT, "w", newline="\n") as handle:
        handle.write(text)
    print("wrote %s (%d bytes)" % (OUT, len(text)))

    # Prove the shipped file round-trips: hydrate it back into a fresh
    # model. A failure here means the example is not committer output.
    check = _usdGenApp.PomadeApi.Create()
    tubes, guides, imported = check.Hydrate(OUT, "/PomadeGroom")
    print("hydrate: %d tubes, %d guides, %d imported" % (tubes, guides,
                                                         imported))


if __name__ == "__main__":
    main()
