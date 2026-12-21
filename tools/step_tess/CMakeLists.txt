# 可选隔离动态链接 OpenCASCADE STEP 离散命令行工具（严禁与 MIT 核心库静态链接或同进程混用）
set(OCCT_ROOT "" CACHE PATH "OpenCASCADE 安装根目录（包含 inc/ 与 win64/vc14/lib 或 lib/）")

add_executable(scw_step_tess occt_step_tess.cpp)
if(MSVC)
    target_compile_options(scw_step_tess PRIVATE /utf-8)
endif()
if(OCCT_ROOT)
    target_include_directories(scw_step_tess PRIVATE "${OCCT_ROOT}/inc")
    if(WIN32)
        target_link_directories(scw_step_tess PRIVATE "${OCCT_ROOT}/win64/vc14/lib")
    else()
        target_link_directories(scw_step_tess PRIVATE "${OCCT_ROOT}/lib")
    endif()
else()
    find_package(OpenCASCADE REQUIRED)
    target_include_directories(scw_step_tess PRIVATE ${OpenCASCADE_INCLUDE_DIR})
endif()

target_link_libraries(scw_step_tess PRIVATE
    TKernel
    TKMath
    TKBRep
    TKTopAlgo
    TKMesh
    TKDESTEP
    TKXSBase
    TKCDF
)
