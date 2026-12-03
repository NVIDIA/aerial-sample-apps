# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Ported logger library (scoped target name).
add_library(ran_logger lib/logger.cpp)
target_include_directories(ran_logger PUBLIC api)
set_property(TARGET ran_logger PROPERTY POSITION_INDEPENDENT_CODE ON)
