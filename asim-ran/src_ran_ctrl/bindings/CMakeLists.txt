# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# When building inside a surrounding superbuild that already defines a
# '_ran' target.  Use a scoped name and set OUTPUT_NAME so the installed .so
# file is still importable as '_ran'.
if(TARGET _ran)
    set(RAN_TARGET _ran_asim_ran)
else()
    set(RAN_TARGET _ran)
endif()

pybind11_add_module(${RAN_TARGET} ran_bindings.cpp)
set_target_properties(${RAN_TARGET} PROPERTIES OUTPUT_NAME "_ran")

target_link_libraries(${RAN_TARGET} PRIVATE
    ran_be_ctrl
    pybind11::module
    CUDA::cudart
)

target_include_directories(${RAN_TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../be_ctrl/include
)

# Install the extension next to src/ so `import _ran` works from the repo
# root (src_ran_ctrl/.. is the asim-ran root in both standalone and embedded
# layouts).
install(TARGETS ${RAN_TARGET}
        DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/../..)
