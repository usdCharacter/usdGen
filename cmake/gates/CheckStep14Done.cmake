# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
#
# Step 14 Done check (D22): a second primitive changed no engine file and
# added at most one Hydra adapter folder.
#   1. git diff <base> -- libs/core/usdGen is empty (commits after the base
#      and the working tree). The base is the last engine fix the spike
#      needed (step14Base.txt).
#   2. Every folder under libs/hosts/usdGenHydra/primitives/ names a
#      primitive (<name> <-> libs/core/primitives/usdGen<Name>), so at most
#      one per primitive, and there are at most the base's count plus one.
# Without git or the base commit (a shallow or exported tree) it prints
# "SKIP:" and passes; -DSTRICT=ON (CI) fails instead.
#
#   cmake -DSOURCE_DIR=<repo> [-DSTRICT=ON] -P cmake/gates/CheckStep14Done.cmake

if(NOT SOURCE_DIR)
    message(FATAL_ERROR "step14-done: SOURCE_DIR is required")
endif()
set(_engine "libs/core/usdGen")
set(_adapters "libs/hosts/usdGenHydra/primitives")

macro(_step14_unchecked why)
    if(STRICT)
        message(FATAL_ERROR "step14-done: ${why}")
    endif()
    message(STATUS "SKIP: step14-done: ${why}")
    return()
endmacro()

file(STRINGS "${SOURCE_DIR}/cmake/gates/step14Base.txt" _lines REGEX "^[0-9a-f]+$")
list(LENGTH _lines _n)
if(NOT _n EQUAL 1)
    message(FATAL_ERROR "step14-done: step14Base.txt holds no single commit")
endif()
list(GET _lines 0 _base)

find_program(_git git)
if(NOT _git)
    _step14_unchecked("git not found")
endif()
execute_process(COMMAND "${_git}" -C "${SOURCE_DIR}" cat-file -e "${_base}^{commit}"
    RESULT_VARIABLE _have OUTPUT_QUIET ERROR_QUIET)
if(NOT _have EQUAL 0)
    _step14_unchecked("base ${_base} is not in this clone (fetch the full history)")
endif()

# 1. No engine file changed since the base.
execute_process(COMMAND "${_git}" -C "${SOURCE_DIR}" diff --name-only "${_base}" -- "${_engine}"
    RESULT_VARIABLE _rc OUTPUT_VARIABLE _changed ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "step14-done: git diff failed: ${_err}")
endif()
string(STRIP "${_changed}" _changed)
set(_failed OFF)
if(_changed)
    string(REPLACE "\n" "\n  " _changed "${_changed}")
    message(SEND_ERROR "step14-done: ${_engine} changed since ${_base}:\n  ${_changed}")
    set(_failed ON)
endif()

# 2. Adapter folders: each names a primitive; at most one more than the base.
file(GLOB _entries LIST_DIRECTORIES true "${SOURCE_DIR}/${_adapters}/*")
set(_folders "")
foreach(_e IN LISTS _entries)
    if(IS_DIRECTORY "${_e}")
        get_filename_component(_name "${_e}" NAME)
        list(APPEND _folders "${_name}")
        string(SUBSTRING "${_name}" 0 1 _head)
        string(SUBSTRING "${_name}" 1 -1 _tail)
        string(TOUPPER "${_head}" _head)
        if(NOT IS_DIRECTORY "${SOURCE_DIR}/libs/core/primitives/usdGen${_head}${_tail}")
            message(SEND_ERROR "step14-done: ${_adapters}/${_name} names no primitive "
                "(libs/core/primitives/usdGen${_head}${_tail})")
            set(_failed ON)
        endif()
    endif()
endforeach()
list(LENGTH _folders _now)
execute_process(COMMAND "${_git}" -C "${SOURCE_DIR}" ls-tree -d --name-only "${_base}" "${_adapters}/"
    RESULT_VARIABLE _rc OUTPUT_VARIABLE _was ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "step14-done: git ls-tree failed: ${_err}")
endif()
string(STRIP "${_was}" _was)
set(_then 0)
if(_was)
    string(REPLACE "\n" ";" _was "${_was}")
    list(LENGTH _was _then)
endif()
math(EXPR _limit "${_then} + 1")
if(_now GREATER _limit)
    message(SEND_ERROR "step14-done: ${_now} adapter folders (${_folders}), the base had ${_then}")
    set(_failed ON)
endif()

if(_failed)
    message(FATAL_ERROR "step14-done: FAILED")
endif()
message(STATUS "step14-done: ${_engine} unchanged since ${_base}; adapter folders ${_now} (base ${_then}): ${_folders}")
