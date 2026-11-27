// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenApp/playback/playbackStatus.h"

#include "usdGenImaging/groomSceneIndexPlugin.h"

#include <cstring>
#include <string>

PXR_NAMESPACE_USING_DIRECTIVE

namespace usdGenApp {

size_t
PlaybackStatus::CopyPlaybackStatusJson(const char *selectorJson,
                                       double requestedFrame, char *buffer,
                                       size_t capacity)
{
    try {
        std::string const status = UsdGenGroomSceneIndex::PlaybackStatusJson(
            selectorJson ? selectorJson : "", requestedFrame);
        size_t const required = status.size() + 1;
        if (buffer && capacity >= required) std::memcpy(buffer, status.c_str(), required);
        return required;
    } catch (...) { return 0; }
}

}  // namespace usdGenApp

// C linkage from the declaration in playbackStatus.h.
size_t usdGenImaging_copy_playback_status_json(
    const char* selectorJson, double requestedFrame, char* buffer, size_t capacity) {
    return usdGenApp::PlaybackStatus::CopyPlaybackStatusJson(selectorJson, requestedFrame,
                                                             buffer, capacity);
}
