// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#include "usdGenFeathers/featherTokens.h"
#include "usdGen/api/ext/tokenScope.h"

#include <atomic>

namespace usdGen {

namespace {

std::atomic<UsdGenFeatherTokenTable *> gFeatherTokens{nullptr};

UsdGenFeatherTokenTable *MakeFeatherTokens()
{
    auto *t = new UsdGenFeatherTokenTable;
    auto intern = [](char const *text) { return UsdGenInternToken(text); };
    t->featherId = intern("featherId");
    t->featherPart = intern("featherPart");
    t->featherLayer = intern("featherLayer");
    t->featherRachisT = intern("featherRachisT");
    t->featherSide = intern("featherSide");
    t->featherUV = intern("featherUV");
    t->displayColor = intern("displayColor");
    t->featherIridescence = intern("featherIridescence");
    t->featherRoughness = intern("featherRoughness");
    t->lengthMap = intern("usdGen:lengthMap");
    t->colorMap = intern("usdGen:colorMap");
    t->surfaceColorMap = intern("usdGen:surfaceColorMap");
    return t;
}

}  // namespace

UsdGenFeatherTokenTable const &UsdGenFeatherTokens() noexcept
{
    if (UsdGenFeatherTokenTable *t = gFeatherTokens.load(std::memory_order_acquire))
        return *t;
    UsdGenFeatherTokenTable *fresh = MakeFeatherTokens();
    UsdGenFeatherTokenTable *winner = nullptr;
    if (gFeatherTokens.compare_exchange_strong(winner, fresh, std::memory_order_acq_rel,
                                               std::memory_order_acquire))
        return *fresh;
    delete fresh;
    return *winner;
}

}  // namespace usdGen
