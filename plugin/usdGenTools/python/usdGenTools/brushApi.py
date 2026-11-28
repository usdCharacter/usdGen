# The brush tool's link to the engine: the usdGenApp nanobind module's
# BrushMesh / BrushStroke / BrushPreview classes
# (libs/app/usdGenApp/usdGenApp/brush/brushFacade.h).
#
# The mesh pick, the dab kernel with its footprint spill, the cross-face
# smooth, corner extraction, preview colours and the viewport overlay all run
# in C++ behind facade objects; brushMap / brushPick / brushPreview /
# brushAuthor call through here when the module imports and fall back to
# their pure-Python paths when it does not (the Qt-free T1 suite runs either
# way). A snapshot's faceMask (a GeomSubset binding's parent-mesh faces) goes
# into the mesh (BrushMesh.MeshCreateMasked), so pick, spill and smooth honour
# it natively exactly as the Python twins do.
#
# The module is found as exprApi.py finds it. The module must report
# BrushPreview.ApiVersion() == 1.
#
# Setting USDGEN_BRUSH_NATIVE=0 forces the pure-Python fallback (tests use it
# to exercise both paths in one process via reset()).
#
# Qt-free and pxr-free; numpy is required only by the array helpers.

import os

try:
    from . import exprApi as _exprApi
except ImportError:  # file-path test load
    import exprApi as _exprApi

EXPECTED_API_VERSION = 1

# The binding's enums (BrushMode, BrushFalloff, BrushColorMap) take these.
MODE_CODES = {"set": 0, "add": 1, "smooth": 2, "erase": 3}
FALLOFF_CODES = {"constant": 0, "linear": 1, "smooth": 2}
COLORMAP_CODES = {"heat": 0, "gray": 1}

_state = {"loaded": False, "lib": None, "reason": "", "path": ""}


def load():
    """The usdGenApp module, or None (see reason()). Loads once per process."""
    if _state["loaded"]:
        return _state["lib"]
    _state["loaded"] = True
    if os.environ.get("USDGEN_BRUSH_NATIVE", "1") in ("0", "false", "off"):
        _state["reason"] = "USDGEN_BRUSH_NATIVE=0 forces the Python path"
        return None
    try:
        import numpy  # noqa: F401  (every array helper needs it)
    except ImportError:
        _state["reason"] = "numpy is unavailable"
        return None
    module, description = _exprApi._loadModule()
    if module is None:
        _state["reason"] = "usdGenApp could not be loaded (%s)" % description
        return None
    if not hasattr(module, "BrushMesh") or not hasattr(module, "BrushStroke") \
            or not hasattr(module, "BrushPreview"):
        _state["reason"] = "%s does not export the brush classes" % description
        return None
    version = module.BrushPreview.ApiVersion()
    if version != EXPECTED_API_VERSION:
        _state["reason"] = ("%s speaks brush ABI %d, this plugin speaks %d"
                            % (description, version, EXPECTED_API_VERSION))
        return None
    _state["lib"] = module
    _state["path"] = description
    return module


def available():
    return load() is not None


def reason():
    load()
    return _state["reason"]


def reset(native=None):
    """Forget the load (tests): native False forces the Python path."""
    _state.update({"loaded": False, "lib": None, "reason": "", "path": ""})
    if native is False:
        os.environ["USDGEN_BRUSH_NATIVE"] = "0"
    elif native is True:
        os.environ.pop("USDGEN_BRUSH_NATIVE", None)


# -- mesh wrapper ------------------------------------------------------------

class NativeMesh(object):
    """A C++ BrushMesh over a brushPick.MeshSnapshot (points + quads)."""

    def __init__(self, lib, mesh, faceCount):
        self._lib = lib
        self.mesh = mesh
        self.faceCount = faceCount

    @staticmethod
    def create(points, faces, faceMask=None):
        """NativeMesh or None. points: [(x,y,z)] or (N,3); faces: [(4 ids)].

        faceMask: the paintable parent-mesh face ids (a GeomSubset's), or
        None for every face (BrushMesh.MeshCreateMasked)."""
        lib = load()
        if lib is None:
            return None
        import numpy as np
        try:
            pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64)
                                       .reshape((-1, 3)))
            idx = np.ascontiguousarray(np.asarray(faces, dtype=np.int32)
                                       .reshape((-1, 4)))
            mask = None
            if faceMask is not None:
                ids = sorted(int(f) for f in faceMask)
                mask = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
        except (TypeError, ValueError):
            return None
        if len(idx) == 0 or len(pts) == 0:
            return None
        try:
            if mask is None:
                mesh = lib.BrushMesh.MeshCreate(pts, idx)
            else:
                mesh = lib.BrushMesh.MeshCreateMasked(pts, idx, mask)
        except (RuntimeError, ValueError, TypeError):
            return None
        return NativeMesh(lib, mesh, len(idx))

    def close(self):
        self.mesh = None

    def pick(self, origin, direction):
        """(face, u, v, point) or None."""
        got = self.mesh.MeshPick([float(x) for x in origin],
                                 [float(x) for x in direction])
        if got is None:
            return None
        face, u, v, point = got
        return (int(face), float(u), float(v), tuple(point))

    def footprint(self, face, u, v, point, worldRadius, cap=4096):
        """[(face, u, v, radiusUV)], primary first; [] on error."""
        pt = None
        if point is not None:
            pt = [float(x) for x in point]
        try:
            faces, us, vs, rs = self.mesh.MeshFootprint(
                int(face), float(u), float(v), pt, float(worldRadius))
        except RuntimeError:
            return []
        return [(int(faces[i]), float(us[i]), float(vs[i]), float(rs[i]))
                for i in range(len(faces))]

    def faceEdgeLen(self, face):
        return float(self.mesh.MeshFaceEdgeLen(int(face)))

    def faceInMask(self, face):
        """True when the mask lets a stroke paint `face`."""
        try:
            return bool(self.mesh.MeshFaceInMask(int(face)))
        except RuntimeError:
            return False

    def suggestResolution(self, budgetTexels):
        try:
            res, info = self.mesh.MeshSuggestResolution(int(budgetTexels))
        except RuntimeError:
            return (-1, "")
        return (int(res), info)


def meshFor(snapshot):
    """The snapshot's cached NativeMesh (built lazily), or None."""
    if snapshot is None:
        return None
    try:
        cached = getattr(snapshot, "nativeMesh", None)
    except Exception:
        return None
    if cached is False:  # tried before and failed: do not retry
        return None
    if cached is not None:
        return cached if cached.mesh is not None else None
    if load() is None:
        return None
    try:
        mesh = NativeMesh.create(snapshot.points, snapshot.faces,
                                 getattr(snapshot, "faceMask", None))
    except Exception:
        mesh = None
    try:
        snapshot.nativeMesh = mesh if mesh is not None else False
    except Exception:
        pass
    return mesh


def previewSet(primPath, rgb):
    """Push faceVarying colours ((N,3) float32 array) for primPath."""
    lib = load()
    if lib is None:
        return False
    import numpy as np
    arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.float32)
                               .reshape((-1, 3)))
    try:
        return bool(lib.BrushPreview.PreviewSet(str(primPath), arr))
    except RuntimeError:
        return False


def previewClear(primPath):
    lib = load()
    if lib is None:
        return False
    try:
        return bool(lib.BrushPreview.PreviewClear(str(primPath)))
    except RuntimeError:
        return False


def previewClearAll():
    """Drop every overlay in the process. The count removed (0 unloaded)."""
    lib = load()
    if lib is None:
        return 0
    try:
        return max(0, int(lib.BrushPreview.PreviewClearAll()))
    except RuntimeError:
        return 0


def previewIndexCount():
    lib = load()
    if lib is None:
        return 0
    return int(lib.BrushPreview.PreviewIndexCount())


def groomCookCount():
    """Groom scene-index cooks issued in this process (-1 unloaded)."""
    lib = load()
    if lib is None:
        return -1
    return int(lib.BrushPreview.GroomCookCount())


def groomPublishCount():
    """Groom generations published into a scene index (-1 unloaded)."""
    lib = load()
    if lib is None:
        return -1
    return int(lib.BrushPreview.GroomPublishCount())


def groomCurveStats(groomPath):
    """(curves, totalLength) the groom scene indices publish for the
    description or groom root at `groomPath`, or None when nothing is
    published (or the module is unloaded). totalLength sums every
    strand's control-polygon length, so a length repaint moves it."""
    lib = load()
    if lib is None:
        return None
    try:
        got = lib.BrushPreview.GroomCurveStats(str(groomPath))
    except RuntimeError:
        return None
    if got is None:
        return None
    return (int(got[0]), float(got[1]))