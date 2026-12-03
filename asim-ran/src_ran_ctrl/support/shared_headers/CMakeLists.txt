# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Ported shared headers (scoped target name).
add_library(ran_shared_headers INTERFACE) # header only target
target_include_directories(ran_shared_headers INTERFACE api)
