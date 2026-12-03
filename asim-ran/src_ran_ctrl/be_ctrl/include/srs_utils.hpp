// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "matx.h"
#include "asim.hpp"
#include "cuphy.h"
#include "logger.hpp"
#include <vector>
#include <unordered_map>
#include "be_ctrl_utils.hpp"

namespace aerialsim {

// Power scaling on per-UE basis for SRS signals
auto ASIM_EXPORT srs_power_scaling(
    matx::tensor_t<ChannelsValueType, 4> &mRxSignal,
    const std::vector<cuphyUeSrsPrm_t> &ueSrsPrms,
    cudaStream_t stream = nullptr) -> std::unordered_map<int, float>;

// Handle edge cases for SRS channel estimation
void ASIM_EXPORT handle_srs_channel_edge_cases(
    matx::tensor_t<ChannelsValueType, 5> &data,
    const matx::tensor_t<ChannelsValueType, 3> &tSrsChEst2,
    const int ueIdx_within_cell, const int totalSrsScNum, const int srsPrgSize,
    const int subcarriers, cudaStream_t srsRxCudaStream);

// Add other SRS-related utility functions here as needed

} // namespace aerialsim