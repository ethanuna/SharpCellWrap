cmake_minimum_required(VERSION 3.22)
project(SharpCellWrap VERSION 1.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SCW_BUILD_TESTS "Build Catch2 unit and integration test suites" ON)
option(SCW_BUILD_PYTHON "Build nanobind zero-copy Python extension module" OFF)
option(SCW_BUILD_STEP_TOOL "Build optional isolated dynamically-linked OCCT STEP tessellator CLI" OFF)

# ==============================================================================
# 强制数值与精确谓词编译护栏（禁用 FMA 收缩以保护 Geogram/Shewchuk 谓词）
# ==============================================================================
add_library(scw_compile_opts INTERFACE)
if(MSVC)
    target_compile_options(scw_compile_opts INTERFACE
        /fp:precise
        /utf-8
        /EHsc
        /bigobj
        /W3
    )
    target_compile_definitions(scw_compile_opts INTERFACE
        NOMINMAX
        _USE_MATH_DEFINES
        EIGEN_MPL2_ONLY
        GEOGRAM_USE_BUILTIN_DEPS
    )
else()
    target_compile_options(scw_compile_opts INTERFACE
        -ffp-contract=off
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
    target_compile_definitions(scw_compile_opts INTERFACE
        EIGEN_MPL2_ONLY
        GEOGRAM_USE_BUILTIN_DEPS
    )
endif()

# ==============================================================================
# 核心三方依赖（100% 零 GPL/AGPL/LGPL/NC 许可白名单）
# ==============================================================================
include(FetchContent)

# 1. Geogram (BSD-3-Clause) — 强制禁用 AGPL TetGen、NC Triangle 与 Vorpaline
set(GEOGRAM_WITH_TETGEN OFF CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_TRIANGLE OFF CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_VORPALINE OFF CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_GRAPHICS OFF CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_LUA OFF CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_HLBFGS OFF CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_GARGANTUA OFF CACHE BOOL "" FORCE)
set(GEOGRAM_WITH_LEGACY_NUMERICS OFF CACHE BOOL "" FORCE)
set(GEOGRAM_LIB_ONLY ON CACHE BOOL "" FORCE)
set(VORPALINE_BUILD_DYNAMIC OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    geogram
    GIT_REPOSITORY https://github.com/BrunoLevy/geogram.git
    GIT_TAG a768d5a27eaf69f3cdadb7e76bb65ebddadfc792
    GIT_SUBMODULES
        src/lib/geogram/third_party/amgcl
        src/lib/geogram/third_party/libMeshb
        src/lib/geogram/third_party/rply
        src/lib/geogram/third_party/OpenNL
)

# 2. Sandia Verdict (BSD-3-Clause)
set(VERDICT_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    verdict
    URL https://github.com/sandialabs/verdict/archive/220188cf8707dd79119d0c3658afd2b3612dda5b.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

# 3. libigl 头文件子集 (MPL-2.0 文件隔离 + MIT SideFX FastWindingNumberForSoups.h；严禁 copyleft)
FetchContent_Declare(
    libigl_headers
    URL https://github.com/libigl/libigl/archive/fef4d6da6a192c91eed6b269c3e9c420c495907a.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR include
)

FetchContent_MakeAvailable(geogram verdict libigl_headers)

# 编译期许可证硬断言
if(GEOGRAM_WITH_TETGEN OR GEOGRAM_WITH_TRIANGLE OR GEOGRAM_WITH_VORPALINE)
    message(FATAL_ERROR "LICENSE GATE VIOLATION: GEOGRAM_WITH_TETGEN, GEOGRAM_WITH_TRIANGLE, and GEOGRAM_WITH_VORPALINE MUST be OFF.")
endif()

# 4. Eigen3 (MPL-2.0) 与 Intel Embree 4 (Apache-2.0)
find_package(Eigen3 CONFIG REQUIRED)
find_package(embree 4 CONFIG REQUIRED)

# ==============================================================================
# L0: scw_model（纯 C++17 标准库，零三方依赖）
# ==============================================================================
add_library(scw_model STATIC
    src/model/surface_mesh.cpp
    src/model/diagnostics.cpp
)
set_target_properties(scw_model PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(scw_model
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(scw_model PUBLIC scw_compile_opts)

# ==============================================================================
# L1: scw_io（仅依赖 scw_model）
# ==============================================================================
add_library(scw_io STATIC
    src/io/mesh_io.cpp
)
set_target_properties(scw_io PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(scw_io
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(scw_io PUBLIC scw_model)

# ==============================================================================
# L2: scw_core（公开头零三方依赖泄漏；所有三方库严格 PRIVATE 链接）
# ==============================================================================
add_library(scw_core STATIC
    src/core/detail/mincut_solver.cpp
    src/core/detail/remesh_polish.cpp
    src/core/detail/surface_wrapper_impl.cpp
    src/core/interface/surface_wrapper.cpp
)
set_target_properties(scw_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(scw_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${libigl_headers_SOURCE_DIR}/include
        ${geogram_SOURCE_DIR}/src/lib
        ${geogram_BINARY_DIR}/src/lib
        ${verdict_SOURCE_DIR}
        ${verdict_BINARY_DIR}
)
target_link_libraries(scw_core
    PUBLIC
        scw_model
        scw_io
    PRIVATE
        geogram
        verdict
        Eigen3::Eigen
        embree
)

if(WIN32)
    target_link_libraries(scw_core PRIVATE user32 psapi dbghelp advapi32 ws2_32 shell32)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(scw_core PRIVATE Threads::Threads dl m)
endif()

# ==============================================================================
# L3: 无头命令行程序 sharpcellwrap
# ==============================================================================
add_executable(sharpcellwrap src/app/cli_main.cpp)
target_link_libraries(sharpcellwrap PRIVATE scw_core)

# ==============================================================================
# L3: 可选 nanobind (BSD-3) 零拷贝 Python 扩展模块
# ==============================================================================
if(SCW_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE SCW_NB_DIR
        RESULT_VARIABLE SCW_NB_RC
        ERROR_QUIET
    )
    if(SCW_NB_RC EQUAL 0 AND SCW_NB_DIR)
        list(APPEND CMAKE_PREFIX_PATH "${SCW_NB_DIR}")
    endif()
    find_package(nanobind CONFIG QUIET)
    if(NOT nanobind_FOUND)
        FetchContent_Declare(
            nanobind
            GIT_REPOSITORY https://github.com/wjakob/nanobind.git
            GIT_TAG v2.5.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(nanobind)
    endif()
    nanobind_add_module(_core src/python/bindings.cpp)
    target_link_libraries(_core PRIVATE scw_core)
    set_target_properties(_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/sharpcellwrap"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/sharpcellwrap"
    )
    foreach(CFG Release RelWithDebInfo MinSizeRel)
        string(TOUPPER "${CFG}" CFG_UPPER)
        set_target_properties(_core PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY_${CFG_UPPER} "${CMAKE_CURRENT_SOURCE_DIR}/python/sharpcellwrap"
            RUNTIME_OUTPUT_DIRECTORY_${CFG_UPPER} "${CMAKE_CURRENT_SOURCE_DIR}/python/sharpcellwrap"
        )
    endforeach()
endif()

# ==============================================================================
# L3: 可选隔离动态链接 OCCT STEP 离散工具（零 OCP #234 风险）
# ==============================================================================
if(SCW_BUILD_STEP_TOOL)
    add_subdirectory(tools/step_tess)
endif()

# ==============================================================================
# 测试套件（Catch2 BSL-1.0 + CLI 独立自检）
# ==============================================================================
if(SCW_BUILD_TESTS)
    enable_testing()
    find_package(Catch2 3 CONFIG QUIET)
    if(Catch2_FOUND)
        add_executable(scw_unit_tests
            tests/unit/test_model_and_io.cpp
            tests/unit/test_mincut_solver.cpp
            tests/integration/test_wrapper_pipeline.cpp
        )
        target_include_directories(scw_unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(scw_unit_tests PRIVATE scw_core Catch2::Catch2WithMain)
        add_test(NAME SharpCellWrapCore.All.Catch2Suite COMMAND scw_unit_tests)
    else()
        message(STATUS "Catch2 3 未通过 find_package 找到，仅注册 CLI 内置自检。")
    endif()
    add_test(NAME SharpCellWrapApp.Cli.BuiltinSelfTest COMMAND sharpcellwrap --selftest)
endif()
