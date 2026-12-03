// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "asim.hpp"

namespace aerialsim {

using fd_signal_type = matx::tensor_t<FiltersValueType, 3>;

ASIM_EXPORT
py::dict prepare_ul_py(
    const Config &config, int slot, const py::dict &tx_fd_signal,
    const Associations<cidType, uidType> &associations,
    const Schedule<uidType> &schedule, const Filters<cidType> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB,
                      UL> &beamformers_ul,
    int fs, bool td_channel, bool is_disable, bool disableNoise,
    asimBeamformingMethod_t bf_type);

ASIM_EXPORT
py::dict generate_after_ue_bf_py(
    const Config &config, const Associations<cidType, uidType> &associations,
    const Schedule<uidType> &schedule, const py::dict &tx_fd_signal,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE,
                      UL> &beamformers_ul_ue);

ASIM_EXPORT
std::unordered_map<cidType, fd_signal_type> generate_after_ue_bf(
    const Config &config, const Associations<cidType, uidType> &associations,
    const Schedule<uidType> &schedule,
    const std::unordered_map<cidType, fd_signal_type> &tx_fd_signal,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE,
                      UL> &beamformers_ul_ue,
    cudaStream_t stream = nullptr);

ASIM_EXPORT
std::unordered_map<uidType, fd_signal_type> prepare_tx_tf_pusch(
    const Config &config, const Associations<cidType, uidType> &associations,
    const std::unordered_map<cidType, fd_signal_type> &pusch_tx_fd_signal,
    const Schedule<uidType> &schedule, const Filters<cidType> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const asimBeamformingMethod_t algo, const cudaStream_t &stream);

ASIM_EXPORT
matx::tensor_t<FiltersValueType, 4> prepare_ul(
    const Config &config, const Associations<cidType, uidType> &associations,
    const Schedule<uidType> &schedule, const Filters<cidType> &channels,
    const std::unordered_map<uidType, fd_signal_type> &tx_fd_signal, int fs,
    uint64_t seed, bool td_channel = true, bool is_disable = false,
    bool disableNoise = false, cudaStream_t stream = nullptr);

ASIM_EXPORT
matx::tensor_t<FiltersValueType, 4> apply_gnb_bf(
    const Config &config, const Associations<cidType, uidType> &associations,
    const matx::tensor_t<FiltersValueType, 4> &rx_fd_signal_all,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB,
                      UL> &beamformers_ul,
    const asimBeamformingMethod_t algo, const cudaStream_t &stream);

} // namespace aerialsim