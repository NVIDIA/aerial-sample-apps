# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Ported GPU pipeline library:
#   - scoped target names (ran_asim_lib, ran_asim_hpp) so the copy can build
#     alongside a surrounding superbuild's originals;
#   - cuBB paths taken from ASIM_CUBB_DIR (set by the top-level CMakeLists:
#     asim-ran's own external/cuBB standalone, the superbuild's when embedded);
#   - the install blocks and the dead DRL model copy dropped.

add_library(ran_asim_hpp INTERFACE)
target_link_libraries(ran_asim_hpp INTERFACE matx::matx)
target_include_directories(ran_asim_hpp INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

set(ASIM_SOURCES
    generate_freq_gpu.cu
    generate_layers_gpu.cu
    generate_bmdl_gpu.cu
    prepare_dl_gpu.cu
    generate_bmul_gpu.cu
    prepare_ul.cu
    trace_logging.cpp
    asim_pycuphy_pusch.cu
    asim_pycuphy_csirs.cu
    asim_srs_scheduler.cu
    asim_common_utils.cpp
    cqi.cu
    generate_schedule_gpu.cu
)

add_library(ran_asim_lib
    ${ASIM_SOURCES}
)
set_property(TARGET ran_asim_lib PROPERTY POSITION_INDEPENDENT_CODE ON)
# HDF5 C++ API (H5Cpp.h) is used directly by this library.
target_link_libraries(ran_asim_lib nlohmann_json::nlohmann_json matx::matx
    cuphy_channels cuphy cumac ran_asim_hpp ran_logger pycuphycpp
    ran_shared_headers yaml ${HDF5_CXX_LIBRARIES} ${HDF5_C_LIBRARIES})

target_include_directories(ran_asim_lib PUBLIC
        ${ASIM_CUBB_DIR}/cuPHY/examples/common
        ${ASIM_CUBB_DIR}/cuPHY/src/cuphy
        ${ASIM_CUBB_DIR}/cuPHY/src/cuphy_channels
        ${ASIM_CUBB_DIR}/cuPHY/nvlog/include
        ${ASIM_CUBB_DIR}/cuMAC/src
        ${ASIM_CUBB_DIR}/cuMAC/lib/cumac_msg
        ${ASIM_CUBB_DIR}/cuMAC/examples/tools
        ${ASIM_CUBB_DIR}/pyaerial/pybind11
        ${CMAKE_CURRENT_SOURCE_DIR}/../be_ctrl/include
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_options(ran_asim_lib PUBLIC -DNVIPC_FMTLOG_ENABLE)
# MatX lambdas capturing anonymous-namespace types trigger -Wattributes with CUDA 12.9+
target_compile_options(ran_asim_lib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-attributes>)

# Channel-estimation coefficients loaded at runtime by the cuPHY PUSCH pipeline.
set(COEFFS_IN_FILE ${ASIM_CUBB_DIR}/testVectors/cuPhyChEstCoeffs.h5)
configure_file(${COEFFS_IN_FILE} ${CMAKE_BINARY_DIR}/test_vectors/cuPhyChEstCoeffs.h5 COPYONLY)

# Offline-harness pybind modules: build-only exception (compiled, never
# packaged).  Skipped when a surrounding superbuild already builds its own
# copies under the same module names.
if(NOT TARGET prepare_dl_gpu)
  pybind11_add_module(prepare_dl_gpu prepare_dl_gpu_bindings.cu)
  target_link_libraries(prepare_dl_gpu PRIVATE ran_asim_lib)

  pybind11_add_module(generate_bmul generate_bmul_bindings.cu)
  target_link_libraries(generate_bmul PRIVATE ran_asim_lib)

  pybind11_add_module(prepare_ul prepare_ul_bindings.cu)
  target_link_libraries(prepare_ul PRIVATE ran_asim_lib)

  pybind11_add_module(abstractions abstractions.cu)
  target_link_libraries(abstractions PRIVATE matx::matx)
endif()
