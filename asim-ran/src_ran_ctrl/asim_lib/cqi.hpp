// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "asim.hpp"

namespace aerialsim {
constexpr float SINR_CQI_TABLE[15] =
    { // Table based on 5GModel simulation: single layer, 44 PRBs, MMSE-IRC w/o
      // shrinkage equalizer, 10% BLER target
        -5.7456, -2.7627, 1.2773,  5.1605,  6.9945,  8.6601,  10.9361, 12.6731,
        14.3437, 16.3933, 18.0984, 19.8376, 22.2465, 24.0897, 26.2837};

struct csi_data final {
  int cqi{};
  int ri{};
};

[[nodiscard]] std::vector<csi_data> ASIM_EXPORT calculate_CQI_RI(
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels,
    const std::vector<aerialsim::uidType> &UE_list, const cudaStream_t stream);

[[nodiscard]] std::tuple<matx::tensor_t<float, 1>,
                         matx::tensor_t<matx::index_t, 1>>
    ASIM_EXPORT calculate_postEqSinr(
        const aerialsim::Config &config,
        const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
            &associations,
        const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                  aerialsim::CfrType::BE> &channels,
        const std::vector<aerialsim::uidType> &UE_list,
        const cudaStream_t stream);

[[nodiscard]] std::vector<int>
    ASIM_EXPORT SINR_to_CQI(const matx::tensor_t<float, 1> &SINR);
} // namespace aerialsim