# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
"""Read native frame readiness; never wait for a cook or mutate the stage."""
import json
import os

from .exprApi import _loadModule

# Largest readiness reply the editor accepts (the old sizing protocol's cap).
_MAX_REPLY_BYTES = 16 * 1024 * 1024


def selector(stage, renderer):
    roots = []
    types = {"UsdGenGroom", "UsdGenDescription"}
    for prim in stage.Traverse():
        if prim.GetTypeName() not in types:
            continue
        parent = prim.GetParent()
        nested = False
        while parent and not parent.IsPseudoRoot():
            if parent.GetTypeName() in types:
                nested = True
                break
            parent = parent.GetParent()
        if not nested:
            roots.append(str(prim.GetPath()))
    return {"renderer": str(renderer.GetCurrentRendererId()), "roots": sorted(roots)}


class FrameStatusApi:
    def __init__(self):
        self._stage = None
        self._roots = None
        self._notice = None
        self._revision = 0
        self.lib = self.copy = None

    def _bind(self):
        self.lib, detail = _loadModule()
        if self.lib is None:
            raise RuntimeError("usdGenApp could not be loaded: %s" % detail)
        try:
            self.copy = self.lib.PlaybackStatus.CopyPlaybackStatusJson
        except AttributeError:
            raise RuntimeError("usdGenApp does not expose frame readiness; rebuild the plugin.")

    def status(self, stage, renderer, frame):
        if renderer is None:
            return {"state": "pending", "error": ""}
        if stage != self._stage:
            if self._notice is not None:
                self._notice.Revoke()
            from pxr import Tf, Usd
            self._stage, self._roots = stage, None
            self._notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged,
                                              self._changed, stage)
        if self._roots is None:
            self._roots = selector(stage, renderer)["roots"]
        rendererId = str(renderer.GetCurrentRendererId())
        disabled = os.environ.get("USDGEN_ENABLE", "1").strip().lower() in ("0", "false")
        if not self._roots or disabled:
            # No generated geometry is expected. Authored edits still fence
            # the framebuffer, and the UI additionally requires a converged
            # draw/presentation at this exact requested time.
            return {"state": "ready", "ready": True, "error": "",
                    "signature": json.dumps(["authored", id(stage), self._revision,
                                             rendererId, frame, disabled])}
        if self.copy is None:
            self._bind()
        request = json.dumps({"renderer": rendererId,
                              "roots": self._roots}, separators=(",", ":"))
        try:
            text = self.copy(request, frame)
        except RuntimeError as exc:
            if "kept growing" in str(exc):
                return {"state": "pending", "error": ""}
            raise
        if not text or len(text) > _MAX_REPLY_BYTES:
            raise RuntimeError("Native frame readiness returned an invalid response size.")
        result = json.loads(text)
        if result.get("state") == "ready" and not result.get("signature"):
            raise RuntimeError("Native readiness has no frame identity.")
        return result

    def _changed(self, notice, sender):
        self._revision += 1
        # Only namespace changes affect root binding; time changes and
        # ordinary parameter edits need no repeated full-stage traversal.
        if notice.GetResyncedPaths():
            self._roots = None
