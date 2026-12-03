# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)
project(asim_ran_ctrl LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(CUDAToolkit REQUIRED)
if(NOT TARGET pybind11::module)
  # Standalone: provided by the top-level via cuBB's vendored pybind11.
  # Embedded in a superbuild: resolved from that build's pybind11 package.
  find_package(pybind11 REQUIRED)
endif()

# cuBB source location.  The asim-ran top-level CMakeLists sets this to
# asim-ran's own external/aerial-cuda-accelerated-ran; when src_ran_ctrl is
# embedded in a surrounding superbuild instead, fall back to that build's
# cuBB so headers match the already-compiled targets.
if(NOT DEFINED ASIM_CUBB_DIR)
  set(ASIM_CUBB_DIR ${CMAKE_SOURCE_DIR}/external/aerial-cuda-accelerated-ran)
endif()
message(STATUS "asim_ran_ctrl: using cuBB at ${ASIM_CUBB_DIR}")

# Ported support libraries (scoped ran_* target names).
add_subdirectory(support/shared_headers)
add_subdirectory(support/logger)

# asim_lib: cuBB-facing GPU pipelines (verbatim port of src_be/bindings).
add_subdirectory(asim_lib)

# be_ctrl: verbatim port.
# ran_be_ctrl: always build our own be_ctrl copy so the two-argument
# (explicit config path) constructor is available regardless of what a
# surrounding superbuild provides.
add_subdirectory(be_ctrl)

# _ran pybind11 module
add_subdirectory(bindings)
