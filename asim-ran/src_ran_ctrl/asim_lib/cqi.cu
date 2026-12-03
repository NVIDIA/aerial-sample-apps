// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cqi.hpp"

namespace aerialsim {
std::vector<csi_data> calculate_CQI_RI(
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels,
    const std::vector<aerialsim::uidType> &UE_list, const cudaStream_t stream) {

  auto [SINR, rank] =
      calculate_postEqSinr(config, associations, channels, UE_list, stream);
  auto cqi = SINR_to_CQI(SINR);

  std::vector<csi_data> csi(UE_list.size());
  for (int i = 0; i < csi.size(); i++) {
    csi[i].cqi = cqi[i];
    csi[i].ri = rank(i);
  }

  return csi;
}

std::tuple<matx::tensor_t<float, 1>, matx::tensor_t<matx::index_t, 1>>
calculate_postEqSinr(
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels,
    const std::vector<aerialsim::uidType> &UE_list, const cudaStream_t stream) {

  enum SINR_MAPPING_METHOD { // candidates for how to map SINR across layers
    minSINR,
    avgSINR,
    avgMiSINR // average mutual infomation
  };

  SINR_MAPPING_METHOD sinr_mapping = SINR_MAPPING_METHOD::avgMiSINR;

  int nUes = UE_list.size();
  int nRx = config.ue_panel_el();
  int nTx = config.gnb_panel_el();
  int interfLayer = 1; // assuming interference users are with 1 layer

  float noise_var_dbm =
      -174 + 10 * log10(config.subcarriers * config.scs) + config.ue_nf;
  float noise_power = pow(10, (noise_var_dbm - 30) / 10);

  float sigma2 = noise_power;

  auto symbol_num = channels.get_symbol_num();

  int nMaxLayer = nTx;
  auto SINR_eff = matx::make_tensor<float, 2>(
      {nUes, nMaxLayer}); // [x, y]: UE x's effective SINR when rank is y

  // specify if layer solution hard-coded for DRL demo
  // int hard_coded_layers = 0;
  // const char *env_var = std::getenv("LAYER_HARDCODED");
  // if (env_var == nullptr) {
  //   THROW_AERIAL_SIM_EXCEPTION(
  //       "This branch is for DRL testing: please specify "
  //       "LAYER_HARDCODED=<0|1|2|3|4>.");
  // }
  // else {
  //   hard_coded_layers = std::stoi(env_var);
  // }

  (SINR_eff = std::numeric_limits<float>::lowest()).run(stream); // in dB

  for (int nLayers = 1; nLayers <= nTx; nLayers++) {

    // for DRL fixed layers
    // if (hard_coded_layers > 0 && hard_coded_layers != nLayers) {
    //   continue;
    // }

    auto combined_H = matx::make_tensor<aerialsim::ChannelsValueType, 5>(
        {nUes, symbol_num, config.subcarriers, nRx, nLayers},
        matx::MATX_ASYNC_DEVICE_MEMORY);

    for (int i = 0; i < nUes; i++) {
      auto uid = UE_list[i];
      auto uidx_associations = associations.get_uidx(uid);
      auto cid = associations.assoc_.parentCidPerUser(uidx_associations);

      auto channel_uid = channels.get(cid, uid);

      auto cid_power =
          (float)pow(10, (config.get_gnb_power_by_cid(cid) - 30) / 10);

      (matx::slice<4>(combined_H, {i, 0, 0, 0, 0},
                      {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                       matx::matxEnd, matx::matxEnd}) =

           sqrtf(cid_power / nLayers) *
           matx::slice<4>(
               channel_uid, {0, 0, 0, 0},
               {matx::matxEnd, matx::matxEnd, matx::matxEnd, nLayers}))
          .run(stream);
    }

    // calculate interf covariance matrix C:
    // sum_{intf} H * H^H
    auto C_subcarrier = matx::make_tensor<aerialsim::ChannelsValueType, 5>(
        {nUes, symbol_num, config.subcarriers, nRx, nRx},
        matx::MATX_ASYNC_DEVICE_MEMORY);
    (C_subcarrier = 0).run(stream);
    for (int i = 0; i < nUes; i++) {
      auto uid = UE_list[i];
      auto uidx_associations = associations.get_uidx(uid);
      auto cid = associations.assoc_.parentCidPerUser(uidx_associations);

      for (int icidx = 0; icidx < associations.get_nTotalCells(); ++icidx) {
        auto icid = associations.get_cid(icidx);
        auto icid_power =
            (float)pow(10, (config.get_gnb_power_by_cid(icid) - 30) / 10);
        if (icid != cid && channels.has_channel(icid, uid)) {
          auto C_subcarrier_uid =
              matx::slice<4>(C_subcarrier, {i, 0, 0, 0, 0},
                             {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                              matx::matxEnd, matx::matxEnd});
          auto H_icid_uid =
              sqrtf(icid_power / nLayers) *
              matx::slice<4>(
                  channels.get(icid, uid), {0, 0, 0, 0},
                  {matx::matxEnd, matx::matxEnd, matx::matxEnd, interfLayer});
          (C_subcarrier_uid =
               C_subcarrier_uid +
               matx::matmul(H_icid_uid, matx::hermitianT(H_icid_uid)))
              .run(stream);
        }
      }
    }

    // ave across 12 subcarriers and 14 symbols within a slot, and then add
    // noise
    int nScPerPrb = 12;
    auto C_prb = matx::make_tensor<aerialsim::ChannelsValueType, 4>(
        {nUes, config.subcarriers / nScPerPrb, nRx, nRx},
        matx::MATX_ASYNC_DEVICE_MEMORY);
    auto C_sc_reshape =
        C_subcarrier.View({nUes, symbol_num, config.subcarriers / nScPerPrb,
                           nScPerPrb, nRx, nRx});
    (C_prb = matx::mean(C_sc_reshape, {1, 3}))
        .run(stream); // ave across nScPerPrb and symbols
    (C_sc_reshape = matx::clone<6>(
         C_prb, {matx::matxKeepDim, symbol_num, matx::matxKeepDim, nScPerPrb,
                 matx::matxKeepDim, matx::matxKeepDim}))
        .run(stream); // broadcast to all subcarriers and symbols within a PRB.
    (C_subcarrier =
         C_subcarrier +
         sigma2 *
             matx::clone<5>(matx::eye<aerialsim::ChannelsValueType>({nRx, nRx}),
                            {nUes, symbol_num, config.subcarriers,
                             matx::matxKeepDim, matx::matxKeepDim}))
        .run(stream);

    // cal: (H^H * C^-1 * H + I)^-1
    auto HC = matx::matmul(matx::hermitianT(combined_H),
                           matx::inv(C_subcarrier)); // LU based inv
    auto HCH = matx::make_tensor<aerialsim::ChannelsValueType, 5>(
        {nUes, symbol_num, config.subcarriers, nLayers, nLayers},
        matx::MATX_ASYNC_DEVICE_MEMORY);
    (HCH = matx::matmul(HC, combined_H)).run(stream);

    auto HCH_I = matx::make_tensor<aerialsim::ChannelsValueType, 5>(
        {nUes, symbol_num, config.subcarriers, nLayers, nLayers},
        matx::MATX_ASYNC_DEVICE_MEMORY);
    (HCH_I = HCH + matx::clone<5>(matx::eye<aerialsim::ChannelsValueType>(
                                      {nLayers, nLayers}),
                                  {nUes, symbol_num, config.subcarriers,
                                   matx::matxKeepDim, matx::matxKeepDim}))
        .run(stream);

    auto HCH_I_inv = matx::make_tensor<aerialsim::ChannelsValueType, 5>(
        {nUes, symbol_num, config.subcarriers, nLayers, nLayers},
        matx::MATX_ASYNC_DEVICE_MEMORY);
    (HCH_I_inv = matx::inv(HCH_I)).run(stream);

    // cal SINR per symbol, sc, and layer : 1 / diag(HCH_I_inv) - 1
    auto SINR_sc = (1.0f / matx::real(matx::diag(HCH_I_inv))) -
                   1.0f; // nUes * symbol_num * subcarriers * nLayers

    // average across symbols and sc
    auto SINR = matx::make_tensor<float, 2>({nUes, nLayers},
                                            matx::MATX_ASYNC_DEVICE_MEMORY);
    (SINR = matx::mean(SINR_sc, {1, 2})).run(stream);

    // map into single SINR value if rank == nLayers
    if (sinr_mapping == SINR_MAPPING_METHOD::avgSINR) {
      (matx::slice<1>(SINR_eff, {0, nLayers - 1},
                      {matx::matxEnd, matx::matxDropDim}) =
           10. * matx::log10(matx::mean(SINR, {1})))
          .run(stream);
    } else if (sinr_mapping == SINR_MAPPING_METHOD::minSINR) {
      (matx::slice<1>(SINR_eff, {0, nLayers - 1},
                      {matx::matxEnd, matx::matxDropDim}) =
           10. * matx::log10(matx::min(SINR, {1})))
          .run(stream);
    } else if (sinr_mapping == SINR_MAPPING_METHOD::avgMiSINR) {
      (matx::slice<1>(SINR_eff, {0, nLayers - 1},
                      {matx::matxEnd, matx::matxDropDim}) =
           10. *
           matx::log10(matx::pow(2.0, matx::mean(matx::log2(1.0 + SINR), {1})) -
                       1.0))
          .run(stream);
    } else {
      THROW_AERIAL_SIM_EXCEPTION("Error method for mapping effective SINR.");
    }
  }

  cudaStreamSynchronize(stream);

  // debug
  //  printf("eff SINR\n");
  //  matx::print(SINR_eff);

  // choosing best rank that providing highest SINR
  auto SINR_final = matx::make_tensor<float, 1>({nUes});
  auto rank = matx::make_tensor<matx::index_t, 1>({nUes});
  (matx::mtie(SINR_final, rank) = matx::argmax(SINR_eff, {1})).run(stream);
  (rank = rank % SINR_eff.Size(1) + 1).run(stream);
  cudaStreamSynchronize(stream);

  // printf("SINR_final\n");
  // matx::print(SINR_final);
  // printf("rank\n");
  // matx::print(rank);

  return {SINR_final, rank};
}

std::vector<int> SINR_to_CQI(const matx::tensor_t<float, 1> &SINR) {
  int nUes = SINR.Size(0);
  std::vector<int> cqi(nUes);
  for (int i = 0; i < nUes; i++) {
    constexpr auto max_cqi = 15;
    cqi[i] = max_cqi;
    for (int cqi_idx = 0; cqi_idx < max_cqi; cqi_idx++) {
      if (SINR(i) < aerialsim::SINR_CQI_TABLE[cqi_idx]) {
        cqi[i] = cqi_idx;
        break;
      }
    }
    // cqi[i] = std::max(cqi[i], 1); // min cqi is 1 in 3GPP, but current DRL
    // model sets the range 0-15
  }

  return cqi;
}

} // namespace aerialsim