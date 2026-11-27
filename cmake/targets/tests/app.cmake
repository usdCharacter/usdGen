# Copyright (c) 2026 Nick Burkard
# SPDX-License-Identifier: MIT
#
# Tests: the usdGenApp Python module. Included from the root CMakeLists.txt inside if(USDGEN_BUILD_TESTS).

if(USDGEN_BUILD_PYTHON)
    # Plain python, no pxr: imports the staged package and its module.
    add_test(NAME testUsdGenAppImport
        COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/api/python/testUsdGenAppImport.py"
            "${PROJECT_VERSION}" "${USDGEN_APP_PYTHON_DIR}")
    # bin/launch_env last: the last prepend lands first on PYTHONPATH, so its
    # sitecustomize is the one Python runs (nanousd scrub; no-op without it).
    usdgen_test_path_list_ops(_usdgen_app_python_env PYTHONPATH path_list_prepend
        "${CMAKE_CURRENT_BINARY_DIR}/python"
        "${CMAKE_CURRENT_SOURCE_DIR}/bin/launch_env")
    set_tests_properties(testUsdGenAppImport PROPERTIES
        LABELS "T1;python;app" TIMEOUT 60
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback"
        ENVIRONMENT_MODIFICATION "${_usdgen_app_python_env}")
    # 13.3 B2: the Pomade stage, committer and bake bindings (no pxr).
    add_test(NAME testUsdGenAppPomadeStage
        COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/api/python/testUsdGenAppPomadeStage.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/examples/pomade-braid-hierarchy.usda"
            "${CMAKE_CURRENT_BINARY_DIR}/Testing/testUsdGenAppPomadeStage")
    set_tests_properties(testUsdGenAppPomadeStage PROPERTIES
        LABELS "T1;python;app;pomade" TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback"
        ENVIRONMENT_MODIFICATION "${_usdgen_app_python_env}")
endif()
