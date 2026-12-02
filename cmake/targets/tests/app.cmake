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
    # The prefix's own pxr (when it has Python) comes before any other: once
    # a test opens a stage, Tf imports the script modules of the libraries
    # it loaded, and a pxr from another OpenUSD (a pip usd-core in the
    # interpreter's site-packages) fails there with a traceback.
    usdgen_test_path_list_ops(_usdgen_app_python_env PYTHONPATH path_list_prepend
        "${USDGEN_TEST_USD_DIR}/lib/python" "${USDGEN_TEST_USD_DIR}/Lib/site-packages"
        "${CMAKE_CURRENT_BINARY_DIR}/python"
        "${CMAKE_CURRENT_SOURCE_DIR}/bin/launch_env")
    # The module's dependencies: usdGenApp/__init__.py opens the OpenUSD
    # dirs it finds on PATH (Windows ignores PATH for them otherwise).
    usdgen_test_path_list_ops(_usdgen_app_runtime_env PATH path_list_prepend
        ${USDGEN_TEST_RUNTIME_DIRS} "$<TARGET_FILE_DIR:usdGenPomade>")
    set_tests_properties(testUsdGenAppImport PROPERTIES
        LABELS "T1;python;app" TIMEOUT 60
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback"
        ENVIRONMENT_MODIFICATION "${_usdgen_app_python_env};${_usdgen_app_runtime_env}")

    # 13.3 B1: the PomadeApi bindings over a model built in code (numpy, no pxr).
    add_test(NAME testUsdGenAppPomade
        COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/api/python/testUsdGenAppPomade.py")
    set_tests_properties(testUsdGenAppPomade PROPERTIES
        LABELS "T1;python;app;pomade" TIMEOUT 120
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback"
        ENVIRONMENT_MODIFICATION "${_usdgen_app_python_env};${_usdgen_app_runtime_env}")

    # 13.3 B2: the Pomade stage, committer and bake bindings (no pxr).
    add_test(NAME testUsdGenAppPomadeStage
        COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/api/python/testUsdGenAppPomadeStage.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/examples/pomade-braid-hierarchy.usda"
            "${CMAKE_CURRENT_BINARY_DIR}/Testing/testUsdGenAppPomadeStage")
    set_tests_properties(testUsdGenAppPomadeStage PROPERTIES
        LABELS "T1;python;app;pomade" TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback"
        ENVIRONMENT_MODIFICATION "${_usdgen_app_python_env};${_usdgen_app_runtime_env}")

    # 13.3 B3: brush, overlay, groom-stats and playback bindings (numpy, no pxr).
    add_test(NAME testUsdGenAppBrush
        COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/api/python/testUsdGenAppBrush.py"
            "${USDGEN_APP_PYTHON_DIR}")
    set_tests_properties(testUsdGenAppBrush PROPERTIES
        LABELS "T1;python;app" TIMEOUT 60
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback"
        ENVIRONMENT_MODIFICATION "${_usdgen_app_python_env};${_usdgen_app_runtime_env}")


    # 13.3 B4: ExprTools and PlaybackStatus bindings (plain python, no pxr).
    add_test(NAME testUsdGenAppExprTools
        COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/api/python/testUsdGenAppExprTools.py")
    set_tests_properties(testUsdGenAppExprTools PROPERTIES
        LABELS "T1;python;app" TIMEOUT 60
        FAIL_REGULAR_EXPRESSION "FAIL:|Traceback"
        ENVIRONMENT_MODIFICATION "${_usdgen_app_python_env};${_usdgen_app_runtime_env}")
endif()
