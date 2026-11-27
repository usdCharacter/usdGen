// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
//
// usdGenApp._usdGenApp.PomadeApi: the Python object over one Pomade model
// facade (step 13.3, B1). Files that bind more PomadeApi methods (B2's
// pomadeStage.cpp) add them to PomadeApiClass() after BindPomade ran.
#ifndef USDGEN_APP_PYTHON_POMADE_H
#define USDGEN_APP_PYTHON_POMADE_H

#include "usdGenPomade/pomadeFacade.h"

#include <nanobind/nanobind.h>

#include <memory>
#include <stdexcept>

namespace usdGenApp {

/// The Python PomadeApi. It owns the facade it made (Create) and borrows
/// one a ctypes caller made (FromCtypesHandle, migration only). Owning goes
/// through std::unique_ptr so the delete runs PomadeApi's own operator
/// delete in usdGenPomade, never nanobind's global one.
struct PomadeApiRef {
    std::unique_ptr<usdGenPomade::PomadeApi> owned;
    usdGenPomade::PomadeApi *api = nullptr;

    usdGenPomade::PomadeApi &Get() const
    {
        if (!api) {
            throw std::runtime_error("PomadeApi: the model was destroyed");
        }
        return *api;
    }
};

void BindPomade(nanobind::module_ &m);

/// The class BindPomade registered.
inline nanobind::class_<PomadeApiRef> PomadeApiClass()
{
    return nanobind::borrow<nanobind::class_<PomadeApiRef>>(
        nanobind::type<PomadeApiRef>());
}

}  // namespace usdGenApp

#endif  // USDGEN_APP_PYTHON_POMADE_H
