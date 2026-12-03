// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGen/api/serialLane.h"
#include "usdGen/api/parkingWord.h"

namespace usdGen {

// SCHEDULED while a pass is queued or running; DIRTY when a kick arrived
// since the current pass began, so the runner passes again. WAITER while a
// Drain is parked: the runner's final store wakes it.
void UsdGenSerialLane::Kick() noexcept
{
    uint32_t const old = _state.fetch_or(kScheduled | kDirty, std::memory_order_acq_rel);
    if (!(old & kScheduled)) UsdGenTaskScheduler::Process().Post(this);
}

void UsdGenSerialLane::_Run(UsdGenTask *task) noexcept
{
    auto *lane = static_cast<UsdGenSerialLane *>(task);
    lane->_state.fetch_and(~kDirty, std::memory_order_acq_rel);
    for (;;) {
        lane->_passes.fetch_add(1, std::memory_order_relaxed);
        lane->_pass(lane->_user);
        std::atomic<uint32_t> &state = lane->_state;
        uint32_t s = state.load(std::memory_order_acquire);
        while (!(s & kDirty)) {
            if (state.compare_exchange_weak(s, 0, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
                // Keyed by address only: a drained owner may already have
                // freed the lane.
                if (s & kWaiter) UsdGenUnparkAll(state);
                return;
            }
        }
        lane->_state.fetch_and(~kDirty, std::memory_order_acq_rel);  // kicked meanwhile
    }
}

void UsdGenSerialLane::Drain() noexcept
{
    uint32_t s = _state.load(std::memory_order_acquire);
    while (s & kScheduled) {
        if (!(s & kWaiter)) {
            if (!_state.compare_exchange_weak(s, s | kWaiter, std::memory_order_acq_rel,
                                              std::memory_order_acquire))
                continue;
            s |= kWaiter;
        }
        UsdGenParkWhileEqual(_state, s);
        s = _state.load(std::memory_order_acquire);
    }
}

}  // namespace usdGen
