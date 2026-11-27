# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
#
# App layer: usdGenPomade. Included from the root CMakeLists.txt after the hosts.

# ---------------------------------------------------------------------------
# usdGenPomade (SHARED — plan/17 Pomade authoring model + scene index, P0)
#
# PomadeModel, the pomadeApi C ABI, the host-staged transport, the selection
# and overlay state (pomadeSelection.cpp, pomadeGizmo.cpp: plan/18 V1), the
# UsdGenPomadeSceneIndexPlugin/SceneIndex (libs/app/usdGenPomade/usdGenPomade/,
# imaging under imaging/) and the P1 PomadeCommitter (pomadeCommit.cpp, the
# only TU that touches usd, for hydrate and Save groom; gate B-1 stays true
# for usdGen itself). Links usdGen only for the gpu/ primitives
# (DeviceBuffer, execution resources). The CUDA kernel (pomadeKernels.cu)
# joins in cuda.cmake's USDGEN_ENABLE_CUDA branch, next to the usdGenCuda wiring.
# ---------------------------------------------------------------------------
file(GLOB_RECURSE USDGEN_POMADE_SOURCES libs/app/usdGenPomade/*.cpp)
list(FILTER USDGEN_POMADE_SOURCES EXCLUDE REGEX "\\.cu$")
add_library(usdGenPomade SHARED ${USDGEN_POMADE_SOURCES})
target_include_directories(usdGenPomade PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/libs/app/usdGenPomade>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(usdGenPomade
    PUBLIC hd sdf tf gf vt
    PRIVATE usd usdGeom hio usdGenWithPrimitives usdGen_ptex usdGenImaging)
usdgen_hidden_library(usdGenPomade)
