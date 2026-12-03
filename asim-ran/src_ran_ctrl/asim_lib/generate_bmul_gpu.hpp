// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "asim.hpp"

namespace aerialsim {

// Organize resources for bmul gpu
struct bmul_resource {

  struct {
    // channels_assoc_map indirection array
    std::vector<matx::tensor_t<int, 1>> channels_assoc_map;
    std::vector<matx::tensor_t<float, 1>> ue_power_dbm_by_channels;
    ResizableTensorData<matx::tensor_t<int, 2>> total_layers_per_prb_cid;
    matx::tensor_t<int, 3> layers_list_nlayers_prb_cid;
    matx::tensor_t<int, 3> layers_list_offsets_prb_cid;
    matx::tensor_t<int, 3> samples_uid_prb_cid;
  } slot;

  struct {
    // h_all_cids [cid, subcarriers, dl_max_gnb_layers < gnb_panel_el,
    // gnb_panel_el] subcariers = (k_prb, subcarriers_per_prb)
    matx::tensor_t<ChannelsValueType, 4> h_all;
    // [cid, subcarriers, ul_max_gnb_layers < gnb_panel_el, gnb_panel_el]
    matx::tensor_t<ChannelsValueType, 4> w_all;
    // [cid, groups]
    matx::tensor_t<BeamformersValueType::value_type, 2> wnorm_all;
    // [cid, groups, port_layers]
    matx::tensor_t<PortsValueType, 3> p_all;
    matx::tensor_t<ChannelsValueType, 4> hh_all;
    matx::tensor_t<ChannelsValueType, 4> hhinv_all;
    // [cids, subcarriers, gnb_panel_el]
    matx::tensor_t<BeamformersValueType::value_type, 3> layerRxNoiseEnergy_all;
    // [cids, subcarriers, users_per_prb]
    matx::tensor_t<BeamformersValueType::value_type, 3> post_bf_noise_am_all;
    // [cids, nprbs, users_per_prb]
    matx::tensor_t<BeamformersValueType::value_type, 3>
        total_post_bf_noise_am_all;

    // for SVD
    // subcarriers, gnb_panel_el, gnb_panel_el
    matx::tensor_t<ChannelsValueType, 3> U;
    matx::tensor_t<ChannelsValueType, 3> VT;
    matx::tensor_t<ChannelsValueType::value_type, 2> S;
  } temp;

  // constructor
  template <typename beamgroupType>
  bmul_resource(const Config &config,
                const Associations<cidType, uidType> &assoc,
                const Channels<ChannelsValueType, cidType, uidType, CfrType::BE>
                    &channels,
                const Prbs<cidType, uidType> &prbs,
                const beamgroupType &beamgroups, cudaStream_t stream);
};

template <typename beamgroupType>
ASIM_EXPORT void bmul_zf_initialized(
    bmul_resource &res, const Associations<cidType, uidType> &assoc,
    const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, CfrType::BE> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const beamgroupType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr,
    cudaStream_t stream);

template <typename beamgroupType>
ASIM_EXPORT void bmul_zf(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, CfrType::BE> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const beamgroupType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr,
    cudaStream_t stream = nullptr);

template <typename beamgroupType>
ASIM_EXPORT void bmul_zf_python(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, CfrType::BE> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const beamgroupType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr) {

  // Call the main function with stream = nullptr
  bmul_zf(assoc, config, channels, layers, prbs, ports, beamgroups, rho,
          beamformers, ueSnr, nullptr);
};

ASIM_EXPORT
void bmul_svd(const Associations<cidType, uidType> &assoc, const Config &config,
              const Channels<ChannelsValueType, cidType, uidType, BE> &channels,
              const Layers<cidType, uidType, LayersValueType> &layers,
              const Prbs<cidType, uidType> &prbs,
              Beamformers<BeamformersValueType, Associations<cidType, uidType>,
                          gNB, UL> &beamformers_gnb,
              Beamformers<BeamformersValueType, Associations<cidType, uidType>,
                          UE, UL> &beamformers_ue,
              UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
                      ASIM_BF_SVD> &ueSnr,
              cudaStream_t stream = nullptr);

ASIM_EXPORT
void bmul_svd_python(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, BE> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers_gnb,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE, UL>
        &beamformers_ue,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_SVD> &ueSnr);

ASIM_EXPORT
void bmul_no_prec(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, BE> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers_gnb,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE, UL>
        &beamformers_ue,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_SVD> &ueSnr,
    cudaStream_t stream = nullptr);
} // namespace aerialsim