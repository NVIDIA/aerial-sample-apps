# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(BE_CTRL_SRCS
    src/time.cpp
    src/ring_buffer.cpp
    src/ring_buffer_api.cpp
    src/harq_pool.cpp
    src/be_ctrl.cu
    src/srs_utils.cu
    src/be_ctrl_utils.cu
)

set_source_files_properties(src/harq_pool.cpp PROPERTIES LANGUAGE CUDA)

# Named ran_be_ctrl to avoid clashing with a surrounding superbuild's
# 'be_ctrl' target.
add_library(ran_be_ctrl
  ${BE_CTRL_SRCS}
)

# Links asim-ran's own ported support libraries (../asim_lib, ../support);
# cumac comes from the cuBB build.
# hdf5-static is linked directly (not just transitively via cuPHY):
# h5_utils.hpp calls the HDF5 C API from this library.
target_link_libraries(ran_be_ctrl
  ran_asim_lib cumac pybind11::headers
  ${HDF5_C_LIBRARIES}
)

target_include_directories(ran_be_ctrl PUBLIC
  include/
  ${CMAKE_CURRENT_SOURCE_DIR}/../asim_lib
)
