// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenApp/playback/playbackStatus.h — the playback-status C entry point
// (frameStatusApi.py), moved out of usdGenImaging (step 13.1), and its
// facade (13.2).
#ifndef USDGEN_APP_PLAYBACK_STATUS_H
#define USDGEN_APP_PLAYBACK_STATUS_H

#include "usdGenApp/export.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Read-only, nonblocking playback publication snapshot. Returns required bytes
 * including NUL; insufficient capacity writes nothing. Returns zero on an
 * exception. selectorJson contains renderer and top-level groom roots. */
USDGEN_APP_API size_t usdGenImaging_copy_playback_status_json(
    const char* selectorJson, double requestedFrame, char* buffer, size_t capacity);

#ifdef __cplusplus
} /* extern "C" */

namespace usdGenApp {

/// The playback-status facade (step 13.2): the C entry point minus its
/// prefix, same arguments and return.
class USDGEN_APP_API PlaybackStatus {
public:
    static size_t CopyPlaybackStatusJson(const char *selectorJson,
                                         double requestedFrame, char *buffer,
                                         size_t capacity);
};

}  // namespace usdGenApp
#endif

#endif /* USDGEN_APP_PLAYBACK_STATUS_H */
