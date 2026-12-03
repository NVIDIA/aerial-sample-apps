# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(asim_mc LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
enable_testing()

include(FetchContent)
FetchContent_Declare(
  Eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4
  GIT_SHALLOW TRUE)
set(EIGEN_BUILD_TESTING OFF)
set(EIGEN_MPL2_ONLY ON)
set(EIGEN_BUILD_PKGCONFIG OFF)
set(EIGEN_BUILD_DOC OFF)
FetchContent_MakeAvailable(Eigen)

FetchContent_Declare(
  RapidCheck
  GIT_REPOSITORY https://github.com/emil-e/rapidcheck.git
  GIT_TAG 6e8dadfdafa3a74eabb52ead87f8787f72eccd0b)
set(RC_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(RC_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(RapidCheck)

# pybind11 backs the Python interface (python/bindings.cpp) and the example
# scripts in examples/. PYBIND11_FINDPYTHON makes it use CMake's FindPython,
# so Python_EXECUTABLE below names the same interpreter the module is built
# against.
set(PYBIND11_FINDPYTHON ON)
FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG v2.13.6
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(pybind11)

add_library(asim_mc STATIC
  src/aerial_mutual_coupling.cpp
  src/array_wire.cpp
  src/wire.cpp
  src/library_mom.cpp
  src/panel_csv.cpp
)
target_include_directories(asim_mc PUBLIC api PRIVATE src)
target_link_libraries(asim_mc PUBLIC Eigen3::Eigen)
# The static library is linked into the Python extension module, which is a
# shared object, so its objects have to be position-independent.
set_property(TARGET asim_mc PROPERTY POSITION_INDEPENDENT_CODE ON)
set_target_properties(asim_mc PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# tests/ -- ctest entries. One binary per group, one add_test per suite.
add_executable(mom_unit_tests tests/mom_unit_tests.cpp)
target_include_directories(mom_unit_tests PRIVATE src)
target_link_libraries(mom_unit_tests PRIVATE asim_mc)
add_test(NAME library_mom_unit_tests
  COMMAND mom_unit_tests library_mom_unit_tests)
add_test(NAME mom_logger_unit_tests
  COMMAND mom_unit_tests mom_logger_unit_tests)
add_test(NAME mom_api_unit_tests COMMAND mom_unit_tests mom_api_unit_tests)
add_test(NAME mom_bug_tests COMMAND mom_unit_tests mom_bug_tests)
add_test(NAME mom_excitation_compare
  COMMAND mom_unit_tests mom_excitation_compare)
add_test(NAME eep_geometry COMMAND mom_unit_tests eep_geometry)
add_test(NAME unquantised_spacing
  COMMAND mom_unit_tests unquantised_spacing)
add_test(NAME mom_dimension_validation
  COMMAND mom_unit_tests mom_dimension_validation)
add_test(NAME mom_size_stress COMMAND mom_unit_tests mom_size_stress)
# Unconstrained random panels: every trial is either refused with a message or
# yields a finite, reciprocal, powered result. Timing and resident set are
# tracked per trial, so a leak or a pathology shows up as a trend.
add_test(NAME random_panel_fuzz
  COMMAND mom_unit_tests random_panel_fuzz 400 20260910)
set_tests_properties(random_panel_fuzz PROPERTIES LABELS "stress")
set_tests_properties(mom_size_stress PROPERTIES LABELS "stress")

add_executable(property_configuration_tests
  tests/property_configuration_tests.cpp)
target_include_directories(property_configuration_tests PRIVATE src)
target_link_libraries(property_configuration_tests PRIVATE asim_mc rapidcheck)
add_test(NAME property_configuration_tests COMMAND property_configuration_tests)
set_tests_properties(property_configuration_tests PROPERTIES
  ENVIRONMENT "RC_PARAMS=max_success=25 seed=20260911")

add_executable(geometry_tests tests/geometry_tests.cpp)
target_include_directories(geometry_tests PRIVATE src)
target_link_libraries(geometry_tests PRIVATE asim_mc)
add_test(NAME mutual_impedance_reference_tests
  COMMAND geometry_tests mutual_impedance_reference_tests)
add_test(NAME two_wire_case_test COMMAND geometry_tests two_wire_case_test)
add_test(NAME frequency_scaling COMMAND geometry_tests frequency_scaling)
set_tests_properties(frequency_scaling PROPERTIES LABELS "stress")

# Command-line tool: export an asim_em-importable panel CSV.
add_executable(export_panel_csv tools/export_panel_csv.cpp)
target_include_directories(export_panel_csv PRIVATE src)
target_link_libraries(export_panel_csv PRIVATE asim_mc)
# Smoke: the exporter drives the solver end to end and writes out the CSV.
add_test(NAME export_panel_csv_smoke
  COMMAND export_panel_csv
    ${CMAKE_CURRENT_BINARY_DIR}/export_panel_csv_smoke.csv 2 1 single 5 4)

# python/ -- the Python interface. The target is asim_mc_py because the static
# library already owns the name asim_mc; the module itself is imported as
# `asim_mc`, so OUTPUT_NAME has to match the name in PYBIND11_MODULE().
# Built into build/, which examples/panel_common.py adds to sys.path.
pybind11_add_module(asim_mc_py python/bindings.cpp)
set_target_properties(asim_mc_py PROPERTIES OUTPUT_NAME asim_mc)
target_link_libraries(asim_mc_py PRIVATE asim_mc)

# examples/ -- one script per API example, run directly, no build step beyond
# the module above. Edit the constants at the top of a script and rerun.
add_test(NAME python_bindings
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bindings.py)
set_tests_properties(python_bindings PROPERTIES
  ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:asim_mc_py>")

# branch_check is a smoke run (always exits 0).
add_executable(regression_gates tests/regression_gates.cpp)
target_include_directories(regression_gates PRIVATE src)
target_link_libraries(regression_gates PRIVATE asim_mc)
add_test(NAME branch_check COMMAND regression_gates branch_check)

# ---------------------------------------------------------------------------
# GPU is the standard path. The default build compiles the CUDA-accelerated
# active-element-pattern stage and makes compute_mutual_coupling_patterns() run
# on the GPU. Build a CPU-only fallback (the CPU path is also the numerical
# verification reference) with:
#   cmake -S . -B build -DASIM_MC_ENABLE_CUDA=OFF
# A GPU build may need the nvcc location:
#   -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
# ---------------------------------------------------------------------------
option(ASIM_MC_ENABLE_CUDA "Standard GPU build (ON); OFF = CPU-only fallback" ON)
if(ASIM_MC_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
      "ASIM_MC_ENABLE_CUDA is ON (the default, GPU-standard build) but no CUDA "
      "compiler was found. Install CUDA / pass -DCMAKE_CUDA_COMPILER=<nvcc>, or "
      "build the CPU-only fallback with -DASIM_MC_ENABLE_CUDA=OFF.")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  # "native" queries the GPU via a compiled probe at configure time; that
  # probe can't see the device in some container setups even though
  # nvidia-smi does, leaving CMAKE_CUDA_ARCHITECTURES empty. Fall back to
  # Ada (89, e.g. L40S) so the standard GPU build still configures.
  if("${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "" OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "native")
    set(CMAKE_CUDA_ARCHITECTURES 89)
  endif()

  target_sources(asim_mc PRIVATE src/eep_cuda.cu)
  target_compile_definitions(asim_mc PUBLIC ASIM_MC_ENABLE_CUDA)
  target_link_libraries(asim_mc PUBLIC CUDA::cudart)
  set_target_properties(asim_mc PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

  add_test(NAME prove_equivalence COMMAND regression_gates prove_equivalence)
  add_test(NAME mc_equivalence COMMAND regression_gates mc_equivalence)
endif()
