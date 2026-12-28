// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenFeathers extension registration: interns feather tokens before the
// registries freeze and registers the five feather operators.
#include "usdGen/api/ext/registrar.h"
#include "usdGenFeathers/export.h"
#include "usdGenFeathers/featherTokens.h"
#include "usdGenFeathers/ops/featherBarbs.h"
#include "usdGenFeathers/ops/featherLay.h"
#include "usdGenFeathers/ops/featherRachis.h"
#include "usdGenFeathers/ops/featherStamp.h"
#include "usdGenFeathers/ops/featherStyle.h"

using namespace usdGen;

extern "C" USDGEN_FEATHERS_API void usdGenRegister_usdGenFeathers(UsdGenRegistrar &r);
extern "C" USDGEN_FEATHERS_API void usdGenRegister(UsdGenRegistrar &r);

extern "C" void usdGenRegister(UsdGenRegistrar &r)
{
    usdGenRegister_usdGenFeathers(r);
}

extern "C" void usdGenRegister_usdGenFeathers(UsdGenRegistrar &r)
{
    (void)UsdGenFeatherTokens();
    UsdGenRegisterFeatherRachisOp(r);
    UsdGenRegisterFeatherBarbsOp(r);
    UsdGenRegisterFeatherLayOp(r);
    UsdGenRegisterFeatherStyleOp(r);
    UsdGenRegisterFeatherStampOp(r);
}
