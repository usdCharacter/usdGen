// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenApp/playback/playbackStatus.h — the playback-status C entry point
// (frameStatusApi.py), moved out of usdGenImaging (step 13.1).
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
#endif

#endif /* USDGEN_APP_PLAYBACK_STATUS_H */
