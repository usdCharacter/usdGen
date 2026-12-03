# usdGenPomadeTools.pomadeLib -- Qt-free access to the Pomade model (P0).
#
# The model, committer and bake objects are usdGenApp._usdGenApp's
# PomadeApi, PomadeCommitterApi and PomadeBakeApi (nanobind over the C++
# facades).
#
# BLAS threads are pinned before the package's first "import numpy"
# (plan/08-tools.md section 1.4).
from __future__ import annotations

import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")     # S39: must precede the first "import numpy"

POMADE_OK = 0
POMADE_ERROR = 1
POMADE_NOT_IMPLEMENTED = 2

# PomadePickKind (pomadeTube.h): one enum for what a pick returns and what a
# selection holds. Eight kinds are screen-pickable; a hierarchy level is
# chosen from the breadcrumb and selects every tube at it.
POMADE_PICK_TUBE_VERT = 1 << 0
POMADE_PICK_CENTER_CV = 1 << 1
POMADE_PICK_SECTION_CV = 1 << 2
POMADE_PICK_GRAPH_NODE = 1 << 3
POMADE_PICK_GUIDE = 1 << 4
POMADE_PICK_GRAPH_EDGE = 1 << 5
POMADE_PICK_REGION = 1 << 6
POMADE_PICK_SECTION_RING = 1 << 7
POMADE_PICK_LEVEL = 1 << 8
POMADE_PICK_ALL = 0xFF
POMADE_SELECT_ALL = 0x1FF

# How a select call combines with what is already selected.
POMADE_SELECT_SET = 0
POMADE_SELECT_ADD = 1
POMADE_SELECT_TOGGLE = 2
# Python-only: the C ABI has no subtract yet, so pomadeLoops.selectItems /
# selectBand emulate it. Never pass it to a model Select* method.
POMADE_SELECT_REMOVE = 3

# PomadeGizmoKind (pomadeGizmo.h).
POMADE_GIZMO_NONE = 0
POMADE_GIZMO_TRANSLATE = 1
POMADE_GIZMO_RING_TRS = 2
POMADE_GIZMO_NODE_TRANSLATE = 3
POMADE_GIZMO_ROTATE = 4
POMADE_GIZMO_SCALE = 5

# PomadeDirty (pomadeModel.h): what Publish is asked to republish ON TOP
# of the bits the model already reports pending. 0 -- POMADE_DIRTY_PENDING --
# publishes exactly the model's own pending set, which is what a gesture
# wants: the leaf-exact dirties are why a move stays inside its budget.
# POMADE_DIRTY_ALL is for the cases where something outside the model changed
# (a reattach, a fresh dock).
POMADE_DIRTY_PENDING = 0
POMADE_DIRTY_POINTS = 1 << 0
POMADE_DIRTY_TOPOLOGY = 1 << 1
POMADE_DIRTY_GRAPH = 1 << 2
POMADE_DIRTY_REGIONS = 1 << 3
POMADE_DIRTY_GUIDES = 1 << 4
POMADE_DIRTY_DISPLAY = 1 << 5
POMADE_DIRTY_SELECTION = 1 << 6
POMADE_DIRTY_GIZMO = 1 << 7
POMADE_DIRTY_BRUSH = 1 << 8
POMADE_DIRTY_ALL = 0x1FF

# PomadeCommitterApi.CommitterSwap result codes (pomadeFacade.h).
POMADE_COMMITTER_SWAPPED = 0
POMADE_COMMITTER_PARTIAL = 1
POMADE_COMMITTER_NOTHING_PENDING = 2
POMADE_COMMITTER_SKIPPED_GESTURE = 3
POMADE_COMMITTER_SKIPPED_STALE = 4
POMADE_COMMITTER_DETACHED = 5
# The swap failed (unknown live layer, a throw): the reason is in
# the RuntimeError text. Negative, so it never reads as PARTIAL (SS-05).
POMADE_COMMITTER_ERROR = -1


_app = None


def app():
    """usdGenApp._usdGenApp, imported on first use; OSError when missing."""
    global _app
    if _app is None:
        try:
            from usdGenApp import _usdGenApp as module
        except ImportError:
            module = _importBeside()
            if isinstance(module, Exception):
                raise OSError("usdGenApp._usdGenApp is not importable (%s)"
                              % module) from None
        _app = module
    return _app


def _importBeside():
    """usdGenApp from beside this package (staged or installed), else from
    the build that holds $USDGENPOMADE_DLL (a run from the sources). The
    module, or the ImportError."""
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = [os.path.normpath(os.path.join(here, ".."))]
    override = os.environ.get("USDGENPOMADE_DLL", "")
    if override:
        dirs.append(os.path.join(os.path.dirname(os.path.abspath(override)),
                                 "python"))
    error = ImportError("no usdGenApp package")
    for directory in dirs:
        if not os.path.isdir(os.path.join(directory, "usdGenApp")):
            continue
        if directory not in sys.path:
            sys.path.append(directory)
        try:
            from usdGenApp import _usdGenApp as module
            return module
        except ImportError as exc:
            error = exc
    return error


def _asBinding(obj, cls):
    """`obj` itself: a `cls` binding object or a test double with the
    same methods. None for None."""
    return obj


def asModel(model):
    """`model` (a PomadeApi or a double with its methods), or None."""
    return _asBinding(model, "PomadeApi")


def asCommitter(committer):
    """The PomadeCommitterApi behind `committer`, or None."""
    return _asBinding(committer, "PomadeCommitterApi")


def asBake(bake):
    """The PomadeBakeApi behind `bake`, or None."""
    return _asBinding(bake, "PomadeBakeApi")


class Library:
    """The Pomade binding module (`.app`). Raises OSError when usdGenApp
    is missing."""

    def __init__(self):
        self.app = app()


def readRefillDrops(ctx):
    """[(tubeId, reason)] for every tube the last refill skipped.

    A refill returns 0 while ANY tube filled, so a tube whose rings its
    material chart cannot triangulate loses its guides without an error;
    this is the one place that loss is visible. Empty when every tube
    filled or when nothing is bound.
    """
    model = asModel(ctx)
    read = getattr(model, "ReadRefillDrops", None)
    if read is None:
        return []
    try:
        ids = read()
        return [(int(t), model.GetRefillDropReason(i))
                for i, t in enumerate(ids)]
    except RuntimeError:
        return []
