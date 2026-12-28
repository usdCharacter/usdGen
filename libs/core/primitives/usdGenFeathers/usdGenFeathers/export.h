// Copyright (c) 2026 Nick Burkard
// SPDX-License-Identifier: MIT
#pragma once

#if defined(_WIN32)
#  if defined(usdGenFeathers_EXPORTS)
#    define USDGEN_FEATHERS_API __declspec(dllexport)
#  else
#    define USDGEN_FEATHERS_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define USDGEN_FEATHERS_API __attribute__((visibility("default")))
#else
#  define USDGEN_FEATHERS_API
#endif

#if defined(USDGEN_EXPORT_INTERNALS)
#  define USDGEN_FEATHERS_INTERNAL_API USDGEN_FEATHERS_API
#else
#  define USDGEN_FEATHERS_INTERNAL_API
#endif
