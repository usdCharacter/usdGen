// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenApp export macro (step 13.1). Class-level tags export a class's
// vtable and typeinfo too.
#ifndef USDGEN_APP_EXPORT_H
#define USDGEN_APP_EXPORT_H

#if defined(_WIN32)
#  if defined(usdGenApp_EXPORTS)
#    define USDGEN_APP_API __declspec(dllexport)
#  else
#    define USDGEN_APP_API __declspec(dllimport)
#  endif
#else
#  define USDGEN_APP_API __attribute__((visibility("default")))
#endif

#endif  // USDGEN_APP_EXPORT_H
