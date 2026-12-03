// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenApp/playback/playbackStatus.h — the playback-status facade
// (frameStatusApi.py through usdGenApp._usdGenApp.PlaybackStatus).
#ifndef USDGEN_APP_PLAYBACK_STATUS_H
#define USDGEN_APP_PLAYBACK_STATUS_H

#include "usdGenApp/export.h"

#include <cstddef>

namespace usdGenApp {

class USDGEN_APP_API PlaybackStatus {
public:
    /// Read-only, nonblocking playback publication snapshot. Returns the
    /// required bytes including NUL; insufficient capacity writes nothing.
    /// Returns zero on an exception. selectorJson contains renderer and
    /// top-level groom roots.
    static std::size_t CopyPlaybackStatusJson(const char *selectorJson,
                                         double requestedFrame, char *buffer,
                                         std::size_t capacity);
};

}  // namespace usdGenApp

#endif  // USDGEN_APP_PLAYBACK_STATUS_H
