# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Standalone asim-ran build: compiles the required cuBB closure from
# asim-ran's own external/aerial-cuda-accelerated-ran plus the ported
# controller,
# producing the _ran pybind module.
#
#   cmake -B build -GNinja && cmake --build build
#
# The cuBB/MatX setup below keeps the compiled closure's behavior identical
# during the parity phase.
cmake_minimum_required(VERSION 3.22)

project(asim-ran LANGUAGES C CXX CUDA)  # C: nvlog has C sources

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
endif()

# Global CUDA option the ported MatX kernels rely on.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
# cumac.h includes C11 <stdatomic.h> alongside cooperative_groups.h; CUDA
# 12.x libcu++ hard-errors on that mix (CUDA 13 tolerates it).  Pre-defining
# the header guard skips <stdatomic.h> in CUDA units — nothing in the
# closure uses C11 atomics from device code (std::atomic is what's used).
add_compile_definitions($<$<COMPILE_LANGUAGE:CUDA>:_STDATOMIC_H>)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(CUDAToolkit REQUIRED)

# ---- MatX (provides matx::matx) --------------------------------------------
set(MATX_EN_FILEIO ON)
set(BUILD_TESTING OFF) # to turn off enable_testing() in all subdirectories
add_subdirectory(external/MatX EXCLUDE_FROM_ALL)

# ---- nlohmann_json ----------------------------------------------------------
include(FetchContent)
FetchContent_Declare(
    json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.7.3)
FetchContent_MakeAvailable(json)

# ---- HDF5 (vendored: asim-ran's own external/hdf5, static) -----------------
# Built from source so neither the build nor the runtime image depends on a
# system libhdf5.  cuPHY adopts it through the "external hdf5 project" escape
# hatch in its CMake: when HDF5_C_LIBRARIES is already defined it skips its
# own find_package.
set(HDF5_EXTERNALLY_CONFIGURED 1)
set(HDF5_BUILD_CPP_LIB ON)         # asim_lib uses the H5Cpp API
set(HDF5_BUILD_HL_LIB OFF)
set(HDF5_BUILD_EXAMPLES OFF)
set(HDF5_BUILD_TOOLS OFF)
set(HDF5_BUILD_UTILS OFF)
set(HDF5_ENABLE_Z_LIB_SUPPORT ON)  # h5_utils.hpp uses H5Pset_deflate
add_subdirectory(external/hdf5 EXCLUDE_FROM_ALL)

# Static targets from the vendored build; PIC comes from the global setting.
# HDF5_FOUND satisfies cuBB's "already found by the parent" checks.
set(HDF5_FOUND TRUE)
set(HDF5_C_LIBRARIES hdf5-static)
set(HDF5_CXX_LIBRARIES hdf5_cpp-static)
set(HDF5_INCLUDE_DIRS
    ${PROJECT_SOURCE_DIR}/external/hdf5/src
    ${PROJECT_SOURCE_DIR}/external/hdf5/c++/src
    ${PROJECT_BINARY_DIR}/external/hdf5/src)

# ---- cuBB closure: gt_common_libs + cuPHY + cuMAC + pyaerial ---------------
set(ASIM_CUBB_DIR ${PROJECT_SOURCE_DIR}/external/aerial-cuda-accelerated-ran)

# cuMAC consumes ${HDF5_CXX_INCLUDE_DIRS} directly.
set(HDF5_CXX_INCLUDE_DIRS ${HDF5_INCLUDE_DIRS})

set(BUILD_DOCS OFF)
set(ASIM_CUPHY_FP32 ON)
if(ASIM_CUPHY_FP32)
    add_definitions(-DASIM_CUPHY_FP32_ENABLED)
endif()
set(ASIM_CUPHY_SRS_OUTPUT_FP32 ON)

# pyaerial (and our bindings) resolve pybind11 via find_package; point it at
# the pip-installed package from the client image.
if(NOT pybind11_DIR)
    execute_process(COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_DIR
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)

# The cuBB foundation libraries (libyaml, yaml-cpp, fmt, fmtlog, CLI11,
# gsl-lite, Eigen) are system-installed in the client image at the pins from
# cuBB's own container recipe; cuBB's CMake resolves them by name.
set(NVIPC_FMTLOG_ENABLE ON)
add_definitions(-DNVIPC_FMTLOG_ENABLE)

# cuPHY's own CMake reads this variable (set post-project, where it does not
# act as a real toolchain file).  It adds nvlog itself and chanModels from
# testBenches when those targets do not exist yet.
set(CMAKE_TOOLCHAIN_FILE ${ASIM_CUBB_DIR}/cuPHY/cmake/toolchains/native)
add_subdirectory(${ASIM_CUBB_DIR}/cuPHY cuPHY EXCLUDE_FROM_ALL)

# nvipc (linked by cumac), added standalone; its nvlog/yaml/fmtlog deps are
# satisfied by cuPHY's nvlog target and the system libraries above.
add_subdirectory(${ASIM_CUBB_DIR}/cuPHY-CP/gt_common_libs/nvIPC nvipc EXCLUDE_FROM_ALL)

option(ENABLE_CQI_CALC_BY_PERIODIC_CFR "Enable cqi calculation by periodic CFR" OFF)

# fading_chan.cu uses %lu for long long unsigned int — suppress until fixed upstream
if(TARGET chanModels)
    target_compile_options(chanModels PRIVATE -Wno-format)
endif()

# cuMAC's example programs declare a dependency on cuphydriver (part of
# cuPHY-CP, which this closure does not build).  They are excluded from the
# build; a stand-in target satisfies their configure-time declaration.
if(NOT TARGET cuphydriver)
    add_library(cuphydriver INTERFACE)
endif()
add_subdirectory(${ASIM_CUBB_DIR}/cuMAC cuMAC EXCLUDE_FROM_ALL)
add_subdirectory(${ASIM_CUBB_DIR}/pyaerial pyaerial EXCLUDE_FROM_ALL)
# pyaerial's container provides pybind11 headers system-wide; here they come
# from the pip package located by find_package above.
target_link_libraries(pycuphycpp PRIVATE pybind11::headers)

# ---- Build facts header (ASIM_ROOT_DIR, CQI flag) --------------------------
configure_file(${PROJECT_SOURCE_DIR}/include/asim_build.hpp.in
               ${PROJECT_BINARY_DIR}/include/asim_build.hpp)
include_directories(${PROJECT_BINARY_DIR}/include/)

# ---- Controller + bindings -------------------------------------------------
add_subdirectory(src_ran_ctrl)
