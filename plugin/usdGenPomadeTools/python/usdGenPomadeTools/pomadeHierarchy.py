# usdGenPomadeTools.pomadeHierarchy -- Qt-free Hierarchy-mode helpers (plan/17 P4).
#
# Pure-python focus/lock/visibility logic plus the status/HUD text builders
# behind Hierarchy mode (plan/17 sections 2.3, 2.4 and 5.4). Everything here
# imports headlessly (no pxr, no Qt); the C++ model owns the tubes, and the
# gizmo UI owns the event filter. Covered by
# testUsdGenPomadeToolsHierarchy.py from day one.
#
# The thin wrappers at the bottom drive the hierarchy kernels (K6/K7/K14)
# through the model binding.
from __future__ import annotations

import array
import math

# Subdivide spinner range (plan/17 section 5.4): 2..8, default 4.
SUBDIVIDE_MIN = 2
SUBDIVIDE_MAX = 8
DEFAULT_SUBDIVIDE_COUNT = 4

# Root-region partition rules (plan/17 section 2.3 step 1).
SPLIT_MODES = ("kmeans", "edge")
DEFAULT_SPLIT_MODE = "kmeans"

# Levels start at 1 and have no depth limit (plan/17 section 5.4).
LEVEL_MIN = 1

# Visibility sentinels (match PomadeToolState defaults: off, show all).
SOLO_OFF = -1
SHOW_ALL_LEVELS = -1


def validateSubdivideCount(count):
    """The subdivide count as an int; raises ValueError outside 2..8."""
    try:
        value = int(count)
    except (TypeError, ValueError):
        raise ValueError("validateSubdivideCount: want an int in 2..8, got "
                         "%r" % (count,))
    if not SUBDIVIDE_MIN <= value <= SUBDIVIDE_MAX:
        raise ValueError("validateSubdivideCount: want 2..8, got %r"
                         % (count,))
    return value


def clampSubdivideCount(count):
    """Clamp a spinner value into 2..8 (never raises)."""
    try:
        value = int(count)
    except (TypeError, ValueError):
        return DEFAULT_SUBDIVIDE_COUNT
    return min(max(value, SUBDIVIDE_MIN), SUBDIVIDE_MAX)


def validateSplitMode(mode):
    """The split mode token; raises ValueError when unknown."""
    if mode not in SPLIT_MODES:
        raise ValueError("validateSplitMode: want one of %r, got %r"
                         % (SPLIT_MODES, mode))
    return mode


def validateLevel(level):
    """A hierarchy level as an int; raises ValueError below L1."""
    try:
        value = int(level)
    except (TypeError, ValueError):
        raise ValueError("validateLevel: want an int >= 1, got %r"
                         % (level,))
    if value < LEVEL_MIN:
        raise ValueError("validateLevel: want >= 1, got %r" % (level,))
    return value


def deriveChildLevel(parentLevel):
    """The level of a subdivided tube's children (parent + 1)."""
    return validateLevel(parentLevel) + 1


def enterLevel(state):
    """Move the editing focus one level down; returns the status line."""
    state.activeLevel = validateLevel(state.activeLevel) + 1
    return "Pomade Hierarchy: entered L%d (parent draws as x-ray)." \
        % state.activeLevel


def exitLevel(state):
    """Move the editing focus one level up (never above L1)."""
    state.activeLevel = max(validateLevel(state.activeLevel) - 1, LEVEL_MIN)
    return "Pomade Hierarchy: exited to L%d." % state.activeLevel


def focusLevel(state, level):
    """Jump the editing focus to `level` (breadcrumb click)."""
    state.activeLevel = validateLevel(level)
    return "Pomade Hierarchy: focused L%d." % state.activeLevel


def setFocusPath(state, names):
    """Record the L1..focus tube-name path; the focus is its depth.

    `names` is innermost-last (("tube_A", "tube_A0") focuses L2). An empty
    path focuses L1 with no names. Returns the status line.
    """
    path = tuple(str(n) for n in names)
    state.focusNames = path
    # This is the legacy name/level helper.  Do not leave an earlier
    # tube-id breadcrumb target attached to a new numeric path.
    state.focusParentId = -1
    state.focusAncestorIds = ()
    state.activeLevel = max(len(path), LEVEL_MIN)
    return "Pomade Hierarchy: %s." % breadcrumb(state)


def setActiveCutFocus(state, parentId, ancestorIds=(), names=(), level=None):
    """Record the UI context for a model-owned per-branch frontier.

    The active cut itself is deliberately *not* mirrored in Python: the
    model is authoritative for which branches are expanded and visible.
    These fields only give the toolbar/HUD a stable breadcrumb and preserve
    the old numeric ``activeLevel`` for level-display styling.
    """
    state.activeCutEnabled = True
    state.focusParentId = int(parentId) if parentId is not None else -1
    state.focusAncestorIds = tuple(int(v) for v in ancestorIds)
    state.focusNames = tuple(str(v) for v in names)
    if level is not None:
        state.activeLevel = validateLevel(level)
    return "Pomade Hierarchy: %s." % breadcrumb(state)


def clearActiveCutFocus(state, level=LEVEL_MIN):
    """Forget the Python breadcrumb context without changing model state."""
    state.focusParentId = -1
    state.focusAncestorIds = ()
    state.focusNames = ()
    state.activeLevel = validateLevel(level)


def frontierLabel(level, childCount=None):
    """The breadcrumb's last, non-link segment: "L2" or "L2 (3 children)".

    It names where the artist is editing -- the children of the focused
    parent -- which is not a place a click can take them, so it is text.
    """
    label = "L%d" % validateLevel(level)
    if childCount is not None:
        count = int(childCount)
        label += " (%d %s)" % (count, "child" if count == 1 else "children")
    return label


def breadcrumbSegments(state, childCount=None):
    """Breadcrumb entries: [(target, label)] root-first.

    Labels carry the focus-path tube names when known, else the bare level
    ("L1 tube_A" vs "L2").  Legacy focus paths bind numeric levels.  An
    active-cut path instead binds stable tube ids, so clicking an ancestor
    never accidentally changes every unrelated branch at that level.  When
    the focus is the children of an entered parent, a frontier segment
    with target None follows the parent ("L2", or "L2 (3 children)" when
    the caller knows `childCount`); it is where the artist is, not a link.
    """
    names = tuple(getattr(state, "focusNames", ()))
    ancestors = tuple(getattr(state, "focusAncestorIds", ()))
    if bool(getattr(state, "activeCutEnabled", False)) and ancestors:
        segments = []
        for level, tubeId in enumerate(ancestors, 1):
            name = names[level - 1] if level - 1 < len(names) else ""
            label = "L%d %s" % (level, name) if name else "L%d Tube %d" % (
                level, int(tubeId))
            segments.append(("tube:%d" % int(tubeId), label))
        parentId = int(getattr(state, "focusParentId", -1))
        if parentId >= 0 and int(ancestors[-1]) == parentId:
            segments.append((None, frontierLabel(
                max(validateLevel(state.activeLevel), len(ancestors) + 1),
                childCount)))
        return segments
    depth = max(validateLevel(state.activeLevel), len(names), LEVEL_MIN)
    segments = []
    for level in range(1, depth + 1):
        name = names[level - 1] if level - 1 < len(names) else ""
        label = "L%d %s" % (level, name) if name else "L%d" % level
        segments.append((level, label))
    return segments


def breadcrumb(state):
    """The one-line level breadcrumb (breadcrumbSegments joined)."""
    return " > ".join(label for _, label in breadcrumbSegments(state))


def _tubeLockRecord(state, tubeId):
    """The per-tube lock record, created on first use (None = inherit)."""
    locks = state.tubeLocks
    key = int(tubeId)
    record = locks.get(key)
    if record is None:
        record = {"lockParents": None, "lockChildren": None}
        locks[key] = record
    return record


def setLockParents(state, on, tubeId=None):
    """Toggle lock-parents globally, or per tube when `tubeId` is given."""
    on = bool(on)
    if tubeId is None:
        state.lockParents = on
        scope = "global"
    else:
        _tubeLockRecord(state, tubeId)["lockParents"] = on
        scope = "tube %d" % int(tubeId)
    return "Pomade Hierarchy: lock parents %s (%s)." \
        % ("on" if on else "off", scope)


def setLockChildren(state, on, tubeId=None):
    """Toggle lock-children globally, or per tube when `tubeId` is given."""
    on = bool(on)
    if tubeId is None:
        state.lockChildren = on
        scope = "global"
    else:
        _tubeLockRecord(state, tubeId)["lockChildren"] = on
        scope = "tube %d" % int(tubeId)
    return "Pomade Hierarchy: lock children %s (%s)." \
        % ("on" if on else "off", scope)


def effectiveLockParents(state, tubeId=None):
    """Whether child edits refresh ancestors for `tubeId` (default off)."""
    if tubeId is not None:
        record = state.tubeLocks.get(int(tubeId))
        if record is not None and record.get("lockParents") is not None:
            return bool(record["lockParents"])
    return bool(state.lockParents)


def effectiveLockChildren(state, tubeId=None):
    """Whether parent edits move descendants rigidly (default off)."""
    if tubeId is not None:
        record = state.tubeLocks.get(int(tubeId))
        if record is not None and record.get("lockChildren") is not None:
            return bool(record["lockChildren"])
    return bool(state.lockChildren)


def levelVisible(level, soloLevel=SOLO_OFF, showMaxLevel=SHOW_ALL_LEVELS,
                 hidden=frozenset()):
    """Whether `level` draws under the Solo / Show<=n / hidden toggles.

    Hidden wins over everything; Solo shows only its level; Show<=n shows
    levels 1..n. Display only (plan/17 section 2.4).
    """
    level = validateLevel(level)
    if level in set(hidden):
        return False
    if int(soloLevel) >= LEVEL_MIN:
        return level == int(soloLevel)
    if int(showMaxLevel) >= LEVEL_MIN:
        return level <= int(showMaxLevel)
    return True


def levelDrawStyle(level, focusLevel, soloLevel=SOLO_OFF,
                   showMaxLevel=SHOW_ALL_LEVELS, hidden=frozenset()):
    """How `level` draws: "full", "x-ray" (non-focused), or "hidden"."""
    if not levelVisible(level, soloLevel, showMaxLevel, hidden):
        return "hidden"
    if validateLevel(level) == validateLevel(focusLevel):
        return "full"
    return "x-ray"


def setSoloLevel(state, level):
    """Solo one level (SOLO_OFF clears); returns the status line."""
    level = int(level)
    if level != SOLO_OFF:
        validateLevel(level)
    state.soloLevel = level
    if level == SOLO_OFF:
        return "Pomade Hierarchy: solo off."
    return "Pomade Hierarchy: solo L%d." % level


def setShowMaxLevel(state, level):
    """Show levels 1..n (SHOW_ALL_LEVELS clears); returns the status line."""
    level = int(level)
    if level != SHOW_ALL_LEVELS:
        validateLevel(level)
    state.showMaxLevel = level
    if level == SHOW_ALL_LEVELS:
        return "Pomade Hierarchy: showing all levels."
    return "Pomade Hierarchy: showing levels <= L%d." % level


def hideLevel(state, level):
    """Hide one level; returns the status line."""
    state.hiddenLevels.add(validateLevel(level))
    return "Pomade Hierarchy: L%d hidden." % validateLevel(level)


def showLevel(state, level):
    """Un-hide one level; returns the status line."""
    state.hiddenLevels.discard(validateLevel(level))
    return "Pomade Hierarchy: L%d shown." % validateLevel(level)


def subdivideStatus(count, splitMode, selected):
    """The one-line Subdivide (Shift+D) status."""
    count = validateSubdivideCount(count)
    splitMode = validateSplitMode(splitMode)
    return ("Subdivide (Shift+D): %d tube(s) x count %d (%s); the groom "
            "looks identical, the parent persists."
            % (len(list(selected)), count, splitMode))


def mergeChildrenStatus(tubeLabel):
    """The one-line Merge-children (Shift+M) status."""
    return ("Merge children (Shift+M): %s takes on its children's "
            "combined shape; undoable." % tubeLabel)


def mergeSelectedStatus(count):
    """The one-line Merge-selected status (siblings fold into one child)."""
    return ("Merge selected: %d sibling(s) fold into one child at the same "
            "level; undoable." % len(list(count)))


def resubdivideConfirm(tubeLabel, oldCount, newCount):
    """The Re-subdivide confirm prompt (child deltas are discarded)."""
    return ("Re-subdivide %s from count %d to count %d? The old children's "
            "sculpt deltas will be discarded."
            % (tubeLabel, validateSubdivideCount(oldCount),
               validateSubdivideCount(newCount)))


def groupStatus(childIds, transient):
    """The one-line Group / on-the-fly-parent status."""
    ids = list(childIds)
    kind = "transient" if transient else "persistent"
    return ("Group: a %s parent tube now moves %d tube(s) together."
            % (kind, len(ids)))


def hierarchyStatus(activeLevel, tubeCount, levelsPresent, soloLevel,
                    showMaxLevel, lockParents, lockChildren,
                    fallbackReason=""):
    """The one-line Hierarchy-mode HUD status (plus the P6 CPU-only
    banner when `fallbackReason` is non-empty)."""
    levels = sorted(validateLevel(v) for v in levelsPresent)
    span = ("L%d-L%d" % (levels[0], levels[-1]) if levels else "no levels")
    locks = []
    if lockParents:
        locks.append("lockP")
    if lockChildren:
        locks.append("lockC")
    line = ("Hierarchy: focus L%d, %d tube(s), %s%s."
            % (validateLevel(activeLevel), int(tubeCount), span,
               (", " + "+".join(locks)) if locks else ""))
    if int(soloLevel) >= LEVEL_MIN:
        line += " Solo L%d." % int(soloLevel)
    elif int(showMaxLevel) >= LEVEL_MIN:
        line += " Showing <= L%d." % int(showMaxLevel)
    if fallbackReason:
        line += " (CPU-only: %s)" % fallbackReason
    return line


def childAnnotation(childIndex, count, seed, splitMode, level):
    """The commit annotations making a child reproducible on hydrate.

    Keys match the example groom: childIndex, subdivide:count/seed/
    splitMode, and the derived level (contract 9).
    """
    return {
        "usdGen:pomade:childIndex": int(childIndex),
        "usdGen:pomade:subdivide:count": validateSubdivideCount(count),
        "usdGen:pomade:subdivide:seed": int(seed),
        "usdGen:pomade:subdivide:splitMode": validateSplitMode(splitMode),
        "usdGen:pomade:level": validateLevel(level),
    }


# Mirrors kPomadeSmoothnessSpike (pomadeCheck.h): 1 - cos(15 deg). A K13
# score at or above this is a spike the HUD warns about.
SMOOTHNESS_SPIKE_THRESHOLD = 0.0340742


def smoothnessWarning(scores, threshold=SMOOTHNESS_SPIKE_THRESHOLD,
                      tubeId=0):
    """The HUD warning for spiking center CVs ("" when all quiet).

    Worded for the artist: the bend in degrees (the score is 1 - cos of
    the bend), the tube it is on and the two tools that fix it.  The
    scores come from ReadSmoothnessScores, which reads tube 0.
    """
    spikes = [(i, float(s)) for i, s in enumerate(scores)
              if float(s) >= float(threshold)]
    if not spikes:
        return ""
    worst = max(spikes, key=lambda kv: kv[1])
    degrees = math.degrees(math.acos(
        max(-1.0, min(1.0, 1.0 - float(threshold)))))
    more = ""
    if len(spikes) > 1:
        more = "; %d more CV%s" % (len(spikes) - 1,
                                   "s" if len(spikes) > 2 else "")
    return ("Kink on tube %d at CV %d (bend > %.0f°%s) — Smooth or Relax "
            "to fix" % (int(tubeId), worst[0], degrees, more))


def intersectionWarning(tubeIds):
    """The HUD warning for root-overlapping tubes ("" when clear)."""
    ids = sorted(set(int(v) for v in tubeIds))
    if not ids:
        return ""
    return ("Roots overlap on %d tube(s): %s."
            % (len(ids), ", ".join("T%d" % v for v in ids)))


def groupParentSpec(childIds, transient=True):
    """The UI/commit spec for an on-the-fly parent (pure data, no USD)."""
    ids = [int(v) for v in childIds]
    if not ids:
        raise ValueError("groupParentSpec: want at least one child tube")
    return {"childIds": ids, "transient": bool(transient)}


# The hierarchy wrappers below call the model binding
# (usdGenApp._usdGenApp.PomadeApi, or a test double with the same methods).
# A refused call raises RuntimeError("Pomade_<X> failed: <reason>").


def _ids(values):
    return array.array("i", [int(v) for v in values])


def _call(name, fn, *args):
    """fn(*args); a refusal reads "<name> failed: <reason>", .reason set."""
    try:
        return fn(*args)
    except RuntimeError as exc:
        error = RuntimeError("%s failed: %s" % (name, exc))
        error.reason = str(exc)
    raise error


def supportsActiveCut(model):
    """Whether `model` exposes the per-branch frontier (active cut) API."""
    return (model is not None and
            all(callable(getattr(model, name, None)) for name in (
                "SetActiveCutEnabled", "SetTubeExpanded",
                "GetTubeExpanded", "IsTubeVisible")))


def setActiveCutEnabled(model, enabled):
    """Enable/disable model-owned per-branch visibility; False if absent."""
    if not supportsActiveCut(model):
        return False
    _call("Pomade_SetActiveCutEnabled", model.SetActiveCutEnabled,
          1 if enabled else 0)
    return True


def getActiveCutEnabled(model):
    entry = getattr(model, "GetActiveCutEnabled", None)
    if entry is None:
        return None
    return bool(entry())


def setTubeExpanded(model, tubeId, expanded):
    """Change one branch in the active cut; False if the model lacks it."""
    if getattr(model, "SetTubeExpanded", None) is None:
        return False
    _call("Pomade_SetTubeExpanded", model.SetTubeExpanded, int(tubeId),
          1 if expanded else 0)
    return True


def getTubeExpanded(model, tubeId):
    entry = getattr(model, "GetTubeExpanded", None)
    if entry is None:
        return None
    return bool(entry(int(tubeId)))


def isTubeVisible(model, tubeId):
    entry = getattr(model, "IsTubeVisible", None)
    if entry is None:
        return None
    return bool(entry(int(tubeId)))


def subdivide(model, tubeId, count, splitMode="kmeans", seed=0):
    """Subdivide `tubeId` into `count` children (K14); returns [childIds]."""
    count = validateSubdivideCount(count)
    splitMode = validateSplitMode(splitMode)
    return [int(v) for v in _call("Pomade_SubdivideTube", model.SubdivideTube,
                                  int(tubeId), count, splitMode, int(seed))]


def mergeChildren(model, tubeId):
    """Merge `tubeId`'s children back into it (K7 last pass + removal)."""
    _call("Pomade_MergeChildren", model.MergeChildren, int(tubeId))


def mergeSelected(model, tubeIds):
    """Fold sibling `tubeIds` into one child; returns the kept tube id."""
    ids = [int(v) for v in tubeIds]
    if not ids:
        raise ValueError("mergeSelected: want at least one tube id")
    return int(_call("Pomade_MergeSelected", model.MergeSelected, _ids(ids)))


def tubeCount(model):
    """The live tube count."""
    return int(model.GetTubeCount())


def tubeLevel(model, tubeId):
    """The hierarchy level of `tubeId`."""
    return int(model.GetTubeLevel(int(tubeId)))


def tubeChildren(model, tubeId):
    """The child tube ids of `tubeId` (empty when childless)."""
    return [int(v) for v in _call("Pomade_GetTubeChildren",
                                  model.GetTubeChildren, int(tubeId))]


def tubeParent(model, tubeId):
    """The owning parent tube id, or None for a root."""
    entry = getattr(model, "GetTubeParent", None) if model is not None \
        else None
    if entry is None:
        return None
    parent, childIndex = _call("Pomade_GetTubeParent", entry, int(tubeId))
    return int(parent) if int(childIndex) >= 0 else None


def tubeAncestorPath(model, tubeId):
    """Root-first owner ids, terminating safely if a corrupt cycle exists."""
    path = []
    current = int(tubeId)
    seen = set()
    while current >= 0 and current not in seen:
        seen.add(current)
        path.append(current)
        parent = tubeParent(model, current)
        if parent is None:
            break
        current = int(parent)
    path.reverse()
    return tuple(path)


def tubeCenterCount(model, tubeId):
    """The center-CV count of `tubeId`."""
    return int(model.GetTubeCenterCount(int(tubeId)))


def tubeCenterCV(model, tubeId, cv):
    """The (x, y, z) center CV `cv` of `tubeId`."""
    p = _call("Pomade_GetTubeCenterCV", model.GetTubeCenterCV, int(tubeId),
              int(cv))
    return (float(p[0]), float(p[1]), float(p[2]))


def tubeCenterHandle(model, tubeId, cv):
    """Displayed center-CV handle; raw authored data stays in tubeCenterCV."""
    p = _call("Pomade_GetTubeCenterHandle", model.GetTubeCenterHandle,
              int(tubeId), int(cv))
    return (float(p[0]), float(p[1]), float(p[2]))


def tubeCenterHandles(model, tubeId):
    """All displayed center-CV handles, root first."""
    return [tubeCenterHandle(model, tubeId, cv)
            for cv in range(tubeCenterCount(model, tubeId))]


def tubeCenters(model, tubeId):
    """All center CVs of `tubeId` as [(x, y, z)]."""
    return [tubeCenterCV(model, tubeId, cv)
            for cv in range(tubeCenterCount(model, tubeId))]


def moveTubeCenterCV(model, tubeId, cv, dx, dy, dz):
    """Move one center CV of `tubeId` (drives K6/K7 unless locked)."""
    _call("Pomade_MoveTubeCenterCV", model.MoveTubeCenterCV, int(tubeId),
          int(cv), float(dx), float(dy), float(dz))


def translateTube(model, tubeId, dx, dy, dz):
    """Translate every center CV in a tube through one K6/K7 update."""
    _call("Pomade_TranslateTube", model.TranslateTube, int(tubeId),
          float(dx), float(dy), float(dz))


def tubeDeltaNorm(model, tubeId):
    """The L2 norm of `tubeId`'s flattened center deltas (0 when unedited)."""
    out = _call("Pomade_ReadTubeDeltas", model.ReadTubeDeltas, int(tubeId))
    out = out.ravel() if hasattr(out, "ravel") else out
    return float(sum(float(v) * float(v) for v in out) ** 0.5)


def setLockParentsEntry(model, tubeId, on):
    """Drive the K7 gate for `tubeId` (-1 = global default)."""
    _call("Pomade_SetLockParents", model.SetLockParents, int(tubeId),
          1 if on else 0)


def setLockChildrenEntry(model, tubeId, on):
    """Drive the K6 gate for `tubeId` (-1 = global default)."""
    _call("Pomade_SetLockChildren", model.SetLockChildren, int(tubeId),
          1 if on else 0)


def groupTubes(model, tubeIds, transient=True):
    """Build a K7 on-the-fly parent over `tubeIds`; returns its tube id."""
    ids = [int(v) for v in tubeIds]
    if not ids:
        raise ValueError("groupTubes: want at least one tube id")
    return int(_call("Pomade_GroupTubes", model.GroupTubes, _ids(ids),
                     1 if transient else 0))


def makePersistent(model, tubeId):
    """Keep a transient on-the-fly parent (UsdGenTubeHierarchyAPI on commit)."""
    _call("Pomade_MakePersistent", model.MakePersistent, int(tubeId))


def readSmoothnessScores(model):
    """K13 per-CV kink scores of tube 0 ([] when no tube is built)."""
    return [float(v) for v in _call("Pomade_ReadSmoothnessScores",
                                    model.ReadSmoothnessScores)]


def checkRootIntersections(model):
    """Run the K12 root-overlap check (post-gesture; caches the flags)."""
    _call("Pomade_CheckRootIntersections", model.CheckRootIntersections)


def readIntersectedTubes(model):
    """Tube ids flagged by the last K12 check, ascending ([] when clear)."""
    return [int(v) for v in _call("Pomade_ReadIntersectedTubes",
                                  model.ReadIntersectedTubes)]
