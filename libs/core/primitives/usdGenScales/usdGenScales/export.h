// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
// usdGenScales export macros. USDGEN_SCALES_API: used by other libraries.
// USDGEN_SCALES_INTERNAL_API: driven only by tests; exported when
// USDGEN_EXPORT_INTERNALS is defined.
#ifndef USDGEN_SCALES_EXPORT_H
#define USDGEN_SCALES_EXPORT_H

#if defined(_WIN32)
#  if defined(usdGenScales_EXPORTS)
#    define USDGEN_SCALES_API __declspec(dllexport)
#  else
#    define USDGEN_SCALES_API __declspec(dllimport)
#  endif
#else
#  define USDGEN_SCALES_API __attribute__((visibility("default")))
#endif

#if defined(USDGEN_EXPORT_INTERNALS)
#  define USDGEN_SCALES_INTERNAL_API USDGEN_SCALES_API
#else
#  define USDGEN_SCALES_INTERNAL_API
#endif

#endif  // USDGEN_SCALES_EXPORT_H
