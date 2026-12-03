// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "generate_schedule_gpu.h"

namespace cumacScheduler {

void dump_cumac_tv(const std::string TV_name,
                   const cuMacAllAPIs &cumacAllApis) {

  LOG(DEBUG) << "Writing cuMac TV " << TV_name << "...";
  if (!TV_name.empty()) {
    for (int coorCellGrpIdx = 0;
         coorCellGrpIdx < cumacAllApis.cellGrpPrmsGpu.size();
         coorCellGrpIdx++) {
      cumac::cumacCellGrpUeStatus *cellGrpUeStatus =
          cumacAllApis.cellGrpUeStatusGpu[coorCellGrpIdx];
      cumac::cumacCellGrpPrms *cellGrpPrms =
          cumacAllApis.cellGrpPrmsGpu[coorCellGrpIdx];
      cumac::cumacSchdSol *schdSol = cumacAllApis.schdSolGpu[coorCellGrpIdx];
      saveToH5_Asim(TV_name + "_cgrp" + std::to_string(coorCellGrpIdx) + ".h5",
                    cellGrpUeStatus, cellGrpPrms, schdSol);
    }
  }
}

void cuMacUeSort::Setup(const cuMacSetupInfo_t &cuMacSetupInfo,
                        cuMacUeSortApi &cumacApi) {

  const cudaStream_t &strm = cuMacSetupInfo.strm;
  int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

  for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

    cumacApi.mcUeSort[coor_idx]->setup(cumacApi.cellGrpUeStatusGpu[coor_idx],
                                       cumacApi.schdSolGpu[coor_idx],
                                       cumacApi.cellGrpPrmsGpu[coor_idx], strm);
  }

  cudaStreamSynchronize(strm);
}

void cuMacUeSort::Run(const cuMacRunInfo_t &cuMacRunInfo,
                      cuMacUeSortApi &cumacApi,
                      std::vector<std::vector<uint16_t>> &selectedUeList) {

  const cudaStream_t &strm = cuMacRunInfo.strm;

  for (int coor_idx = 0; coor_idx < cumacApi.mcUeSort.size(); coor_idx++) {
    cumacApi.mcUeSort[coor_idx]->run(strm);
  }

  cudaStreamSynchronize(strm);

  // adding top numUeForGrpPerCell UEs of sortedUeList into selectedUeList
  for (int coor_idx = 0; coor_idx < cumacApi.cellGrpPrmsGpu.size();
       coor_idx++) {
    uint32_t nCells = cumacApi.cellGrpPrmsGpu[coor_idx]->nCell;

    uint16_t **sortedUeList = cumacApi.schdSolGpu[coor_idx]->sortedUeList;
    uint16_t numUeForGrpPerCell =
        cumacApi.cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell;
    for (int c = 0; c < nCells; c++) {
      selectedUeList[c].resize(0);

      for (int i = 0; i < numUeForGrpPerCell; i++) {
        if (sortedUeList[c][i] != 65535) {
          selectedUeList[c].emplace_back(sortedUeList[c][i]);
        }
      }
    }
  }
}

void cuMacUeGrp::Setup(const cuMacSetupInfo_t &cuMacSetupInfo,
                       cuMacUeGrpApi &cumacApi) {

  const cudaStream_t &strm = cuMacSetupInfo.strm;
  int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

  for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

    cumacApi.mcUeGrp[coor_idx]->setup(cumacApi.cellGrpUeStatusGpu[coor_idx],
                                      cumacApi.schdSolGpu[coor_idx],
                                      cumacApi.cellGrpPrmsGpu[coor_idx], strm);
  }

  cudaStreamSynchronize(strm);
}

void cuMacUeGrp::Run(const cuMacRunInfo_t &cuMacRunInfo,
                     cuMacUeGrpApi &cumacApi) {

  const cudaStream_t &strm = cuMacRunInfo.strm;

  for (int coor_idx = 0; coor_idx < cumacApi.mcUeGrp.size(); coor_idx++) {
    cumacApi.mcUeGrp[coor_idx]->run(strm);
  }

  cudaStreamSynchronize(strm);
}

// convert cumac results to asim data structures
void layersAdapter(
    aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                      aerialsim::LayersValueType> &layers,
    aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                     aerialsim::PortsValueType> &ports,
    const aerialsim::Schedule<int> &schedule, const cuMacAllAPIs &cumacAllApis,
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment,
    const bool is_DL) {

  const bool cumacMassiveMimoMode = (config.gnb_panel_el() == 64);

  for (int coor_idx = 0; coor_idx < cumacAllApis.schdSolGpu.size();
       coor_idx++) {

    std::vector<std::vector<std::vector<int>>>
        nLayerByUeg; // store # of layer in struct of
                     // [cidx][ueg_idx][uidx_in_ueg], used to determine ports
    nLayerByUeg.resize(associations.get_nTotalCells());
    std::vector<std::vector<std::vector<int>>> scidByUeg;
    scidByUeg.resize(associations.get_nTotalCells());

    std::vector<std::vector<uint8_t>> nTotalLayerByUeg(
        associations.get_nTotalCells()); // store # of total layer of each UEG
                                         // [cidx][ueg_idx]

    auto nCells = cumacAllApis.cellGrpPrmsGpu[coor_idx]->nCell;
    auto setSchdUePerCellTTI_sizePerCell =
        cumacMassiveMimoMode
            ? cumacAllApis.cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell
            : cumacAllApis.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;

    for (int uidx = 0; uidx < nCells * setSchdUePerCellTTI_sizePerCell;
         uidx++) {
      int uidx_global =
          cumacAllApis.schdSolGpu[coor_idx]->setSchdUePerCellTTI[uidx];

      if (uidx_global == 0xFFFF) {
        continue;
      }

      uint32_t searchIndx = [&]() -> uint32_t {
        if (cumacMassiveMimoMode) { // 64TR, cumac sol based on global uidx
          return uidx_global;       // uidx_global
        } else {                    // 4TR, cumac sol based on cellIdx *
          // numUeSchdPerCellTTI + userIdx (same as index for
          // setSchdUePerCellTTI)
          return uidx;
        }
      }();

      int uid = deployment.uids[uidx_global];
      int uidx_associations = associations.get_uidx(uid);
      int cidx = associations.assoc_.parentCidxPerUser(uidx_associations);
      int cid = associations.get_cid(cidx);
      int uidx_in_cidx = associations.get_uidx_in_cidx(cidx, uid);

      int layer_solution =
          cumacAllApis.schdSolGpu[coor_idx]->layerSelSol[searchIndx];

      int scid = cumacAllApis.schdSolGpu[coor_idx]->nSCID[searchIndx];

      if (is_DL) {
        if (config.dl_fixed_ue_layers.enable_fixed_layers) {
          layer_solution = config.dl_fixed_ue_layers.fixed_layers;
        }
      } else {
        if (config.ul_fixed_ue_layers.enable_fixed_layers) {
          layer_solution = config.ul_fixed_ue_layers.fixed_layers;
        }
      }

      THROW_IF_FALSE_MSG(
          schedule[uid](0) < 0 ||
              (layer_solution > 0 && layer_solution <= config.ue_panel_el()),
          " uid " + std::to_string(uid) + " schedule[uid](0) " +
              std::to_string(schedule[uid](0)) + " layer_solution " +
              std::to_string(layer_solution));

      THROW_IF_FALSE_MSG(schedule[uid](0) < 0 || (scid >= 0 && scid <= 1),
                         "schedule[uid](0) " +
                             std::to_string(schedule[uid](0)) + " scid " +
                             std::to_string(scid));

      if (schedule[uid](0) >= 0) {
        layers.nitems_per_user_per_cid[cid](uidx_in_cidx) = layer_solution;
        ports.nitems_per_user_per_cid[cid](uidx_in_cidx) = layer_solution;

        auto ueg_idx = schedule.get_ueg_idx(uid);
        auto uidx_in_ueg = schedule.get_uidx_in_ueg(uid);
        if (nLayerByUeg[cidx].size() < ueg_idx + 1) {
          nLayerByUeg[cidx].resize(ueg_idx + 1);
          nTotalLayerByUeg[cidx].resize(ueg_idx + 1, 0);
          scidByUeg[cidx].resize(ueg_idx + 1);
        }
        if (nLayerByUeg[cidx][ueg_idx].size() < uidx_in_ueg + 1) {
          nLayerByUeg[cidx][ueg_idx].resize(uidx_in_ueg + 1);
          scidByUeg[cidx][ueg_idx].resize(uidx_in_ueg + 1);
        }
        nLayerByUeg[cidx][ueg_idx][uidx_in_ueg] = layer_solution;
        nTotalLayerByUeg[cidx][ueg_idx] += layer_solution;
        scidByUeg[cidx][ueg_idx][uidx_in_ueg] = scid;

        for (int l = 0; l < layer_solution; l++) {
          layers.items_per_user_per_cid[cid](uidx_in_cidx, l) = l;

          constexpr int maxPort = 16;
          THROW_IF_FALSE(layers.items_per_user_per_cid[cid](uidx_in_cidx, l) <
                         maxPort);
        }
      }

      // debug
      // printf("uidx %d, uid %d, cid %d, layer_solution %d \n", uidx, uid,
      // cid, layer_solution);
    }

    // assign unique ports for MU-MIMO users
    constexpr std::array dmrs_port_order{0, 2,  4,  6,  1, 3,  5,  7,
                                         8, 10, 12, 14, 9, 11, 13, 15};

    for (const auto &[cid, uid_map] : ports.users_map) {
      for (const auto &[uid, uidx_in_cidx] : uid_map) {
        if (schedule[uid](0) >= 0) {
          auto cidx = associations.get_cidx(cid);
          auto ueg_idx = schedule.get_ueg_idx(uid);
          auto uidx_in_ueg = schedule.get_uidx_in_ueg(uid);
          auto start_port_scid0 = 0;
          auto start_port_scid1 = 0;

          int scid_this_user = scidByUeg[cidx][ueg_idx][uidx_in_ueg];

          for (int idx = 0; idx < uidx_in_ueg; idx++) {
            auto pre_scid = scidByUeg[cidx][ueg_idx][idx];
            if (pre_scid == 0) {
              start_port_scid0 += nLayerByUeg[cidx][ueg_idx][idx];
            } else {
              start_port_scid1 += nLayerByUeg[cidx][ueg_idx][idx];
            }
          }
          auto nLayer_this_user = nLayerByUeg[cidx][ueg_idx][uidx_in_ueg];
          for (int l = 0; l < nLayer_this_user; l++) {
            if (scid_this_user == 0) {
              THROW_IF_FALSE(start_port_scid0 + l <= 8);
              ports.items_per_user_per_cid[cid](uidx_in_cidx, l) =
                  dmrs_port_order[start_port_scid0 + l];
            } else {
              THROW_IF_FALSE(start_port_scid1 + l + 8 <= 16);
              ports.items_per_user_per_cid[cid](uidx_in_cidx, l) =
                  dmrs_port_order[start_port_scid1 + l + 8];
            }
          }
        }
      }
    }
  }
}

// convert cumac results to asim data structures
void prbAllocAdapter(
    aerialsim::Schedule<int> &schedule, const cuMacAllAPIs &cumacAllApis,
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment) {

  const bool cumacMassiveMimoMode = (config.gnb_panel_el() == 64);

  const uint16_t nPrbsPerGrp =
      config.subcarriers / config.subcarriers_per_prb / config.nprb_group;

  for (int coor_idx = 0; coor_idx < cumacAllApis.cellGrpPrmsGpu.size();
       coor_idx++) {

    auto nCells = cumacAllApis.cellGrpPrmsGpu[coor_idx]->nCell;
    auto setSchdUePerCellTTI_sizePerCell =
        cumacMassiveMimoMode
            ? cumacAllApis.cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell
            : cumacAllApis.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;

    for (int u = 0; u < nCells * setSchdUePerCellTTI_sizePerCell; u++) {
      int uidx_global =
          cumacAllApis.schdSolGpu[coor_idx]->setSchdUePerCellTTI[u];

      if (uidx_global != 0xFFFF) {
        int uid = deployment.uids[uidx_global];

        uint32_t searchIndx = [&]() -> uint32_t {
          if (cumacMassiveMimoMode) { // 64TR, cumac sol based on global uidx
            return uidx_global;       // uidx_global
          } else {                    // 4TR, cumac sol based on cellIdx *
            // numUeSchdPerCellTTI + userIdx (same as index for
            // setSchdUePerCellTTI)
            return u;
          }
        }();

        if (cumacAllApis.schdSolGpu[coor_idx]->allocSol[2 * searchIndx] == -1) {
          schedule[uid](0) = -1;
          schedule[uid](1) = -1;
        } else {
          schedule[uid](0) =
              cumacAllApis.schdSolGpu[coor_idx]->allocSol[2 * searchIndx] *
              nPrbsPerGrp;
          schedule[uid](1) =
              cumacAllApis.schdSolGpu[coor_idx]->allocSol[2 * searchIndx + 1] *
              nPrbsPerGrp;
        }
      }
    }
  }

  //
  // cudaDeviceSynchronize();
  // matx::print(schedule.data);

  // update MU-MIMO info
  int uidx = 0;
  for (int c = 0; c < associations.get_nTotalCells(); c++) {
    std::vector<int> startPrbInUeg;
    std::vector<int> nUesInUeg;
    for (int u = 0; u < associations.uidx_in_cidx[c].size(); u++) {
      if (schedule.data(uidx, 0) >= 0) {

        auto it = std::find(startPrbInUeg.begin(), startPrbInUeg.end(),
                            schedule.data(uidx, 0));
        if (it == startPrbInUeg.end()) { // new UEG
          schedule.ueg_idx(uidx) = startPrbInUeg.size();
          schedule.uidx_in_ueg(uidx) = 0;

          startPrbInUeg.push_back(schedule.data(uidx, 0));
          nUesInUeg.push_back(1);
        } else { // found existing UEG
          int ueg_idx = it - startPrbInUeg.begin();

          schedule.ueg_idx(uidx) = ueg_idx;
          schedule.uidx_in_ueg(uidx) = nUesInUeg[ueg_idx];

          nUesInUeg[ueg_idx] += 1;
        }
      } else {
        schedule.ueg_idx(uidx) = -1;
        schedule.uidx_in_ueg(uidx) = -1;
      }
      // printf("uid %d, uidx %d, ueg_idx %d,  uidx_in_ueg %d \n", uid, uidx,
      // schedule.ueg_idx(uidx), schedule.uidx_in_ueg(uidx));

      THROW_IF_FALSE(schedule.uidx_in_ueg(uidx) < config.dl_max_ue_per_prb);

      uidx++;
    }
  }
}

// convert cumac results to asim data structures
void mcsAdapter(
    aerialsim::Mcss<int, aerialsim::McssValueType> &mcss,
    const aerialsim::Schedule<int> &schedule, const cuMacAllAPIs &cumacAllApis,
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment) {

  const bool cumacMassiveMimoMode = (config.gnb_panel_el() == 64);

  for (int coor_idx = 0; coor_idx < cumacAllApis.cellGrpPrmsGpu.size();
       coor_idx++) {

    auto setSchdUePerCellTTI_sizePerCell =
        cumacMassiveMimoMode
            ? cumacAllApis.cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell
            : cumacAllApis.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
    auto nCells = cumacAllApis.cellGrpPrmsGpu[coor_idx]->nCell;

    for (int uidx = 0; uidx < nCells * setSchdUePerCellTTI_sizePerCell;
         uidx++) {

      int uidx_global =
          cumacAllApis.schdSolGpu[coor_idx]->setSchdUePerCellTTI[uidx];

      uint32_t searchIndx = [&]() -> uint32_t {
        if (cumacMassiveMimoMode) { // 64TR, cumac sol based on uidx_global
          return uidx_global;
        } else { // 4TR, cumac sol based on cellIdx *
          // numUeSchdPerCellTTI + userIdx (same as index for
          // setSchdUePerCellTTI)
          return uidx;
        }
      }();

      if (uidx_global != 65535) {
        int uid = deployment.uids[uidx_global];
        int uidx_associations = associations.get_uidx(uid);
        auto mcs = cumacAllApis.schdSolGpu[coor_idx]->mcsSelSol[searchIndx];
        mcss.data(uidx_associations) = mcs;

        THROW_IF_FALSE_MSG(schedule[uid](0) < 0 || (mcs >= 0 && mcs <= 27),
                           "schedule[uid](0) " +
                               std::to_string(schedule[uid](0)) + " mcs " +
                               std::to_string(mcs));
      }
    }
  }
}

void beamformerAdapter(
    aerialsim::Beamformers<
        aerialsim::BeamformersValueType,
        aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>,
        aerialsim::gNB, aerialsim::DL> &beamformers,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports,
    const aerialsim::Schedule<int> &schedule, const cuMacAllAPIs &cumacAllApis,
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment,
    const cudaStream_t &stream) {

  LOG(INFO) << "Running beamformerAdapter...";

  int coor_idx = 0; // only one coor_idx for now

  auto &bf_cumac_raw =
      cumacAllApis
          .beamformers_dl_gnb[coor_idx]; // [nCell, nPrg, nBsAnt, nLayer]

  int nCells = cumacAllApis.cellGrpPrmsGpu[coor_idx]->nCell;
  int nPrgs = bf_cumac_raw.Size(1);
  int nBsAnt = bf_cumac_raw.Size(2);
  int nMaxLayer = bf_cumac_raw.Size(3);
  THROW_IF_FALSE(nPrgs == config.nprb_group);
  THROW_IF_FALSE(nBsAnt == config.gnb_panel_el());
  THROW_IF_FALSE(nMaxLayer <= config.dl_max_gnb_layers);

  auto bf_cumac =
      matx::slice<4>(bf_cumac_raw, {0, 0, 0, 0},
                     {nCells, matx::matxEnd, matx::matxEnd, matx::matxEnd});

  // printf("bf_cumac\n");
  // matx::print(matx::slice<2>(
  //     bf_cumac, {0, 0, 0, 0},
  //     {matx::matxDropDim, matx::matxDropDim, matx::matxEnd, matx::matxEnd}));

  int prgSize =
      config.subcarriers / config.subcarriers_per_prb / config.nprb_group;
  int totalScNum = nPrgs * prgSize * config.subcarriers_per_prb;

  // beamformers // [nCell, subcarriers, nBsAnt, nLayer]

  auto cumac_bf_extended =
      matx::make_tensor<aerialsim::BeamformersValueType, 4>(
          {nCells, totalScNum, nBsAnt, nMaxLayer});

  // printf("cumac_bf_extended.Shape() %lld %lld %lld %lld \n",
  // cumac_bf_extended.Size(0), cumac_bf_extended.Size(1),
  // cumac_bf_extended.Size(2), cumac_bf_extended.Size(3));

  int num_sc_per_prbg = prgSize * config.subcarriers_per_prb;
  auto bf_prbg_view = cumac_bf_extended.View(
      {nCells, nPrgs, num_sc_per_prbg, nBsAnt, nMaxLayer});

  (bf_prbg_view = matx::clone<5>(
       bf_cumac, {matx::matxKeepDim, matx::matxKeepDim, num_sc_per_prbg,
                  matx::matxKeepDim, matx::matxKeepDim}))
      .run(stream);

  cudaStreamSynchronize(stream);

  // printf("bf_prbg_view.Shape() %lld %lld %lld %lld %lld \n",
  //        bf_prbg_view.Size(0), bf_prbg_view.Size(1), bf_prbg_view.Size(2),
  //        bf_prbg_view.Size(3), bf_prbg_view.Size(4));

  for (int uidx = 0; uidx < associations.assoc_.nTotalAssociatedUsers; uidx++) {
    int uid = associations.assoc_.uids(uidx);
    if (schedule[uid](0) >= 0) {
      auto cid = associations.get_parent_cid_by_uid(uid);
      auto cidx = associations.get_cidx(cid);
      auto nLayer = ports(cid, uid).Size(0);
      auto global_uidx = deployment.uids[uid];
      auto orderInGrpCumac =
          cumacAllApis.schdSolGpu[coor_idx]->ueOrderInGrp[global_uidx];

      printf("uid %d, orderInGrpCumac %d\n", uid, orderInGrpCumac);

      auto start_l = 0;
      for (int uidx_another = 0;
           uidx_another < associations.assoc_.nTotalAssociatedUsers;
           uidx_another++) {
        auto uid_another = associations.assoc_.uids(uidx_another);
        if (uid_another != uid) {
          auto cid_another = associations.get_parent_cid_by_uid(uid_another);
          if (cid_another == cid &&
              schedule[uid_another](0) == schedule[uid](0)) { // same UEG
            auto orderInGrpCumac_another =
                cumacAllApis.schdSolGpu[coor_idx]
                    ->ueOrderInGrp[deployment.uids[uid_another]];
            printf("uid_another %d, orderInGrpCumac_another %d\n", uid_another,
                   orderInGrpCumac_another);
            if (orderInGrpCumac_another < orderInGrpCumac) {
              start_l += ports(cid, uid_another).Size(0);
            }
          }
        }
      }

      // printf("uid %d, cid %d, schedule[uid](0) %d, schedule[uid](1) %d, "
      //        "start_l %d, nLayer %lld\n",
      //        uid, cid, schedule[uid](0), schedule[uid](1), start_l, nLayer);
      // printf("ports(cid, uid)\n");
      // matx::print(ports(cid, uid));

      // remap here
      auto start_sc = schedule[uid](0) * 12;
      auto end_sc = schedule[uid](1) * 12;
      auto bf_slice = matx::slice<3>(
          cumac_bf_extended, {cidx, start_sc, 0, start_l},
          {matx::matxDropDim, end_sc, matx::matxEnd, start_l + nLayer});

      auto beamformers_slice = matx::slice<3>(
          beamformers.data(), {cidx, start_sc, 0, 0},
          {matx::matxDropDim, end_sc, matx::matxEnd, matx::matxEnd});
      (matx::remap<2>(beamformers_slice, ports(cid, uid)) = bf_slice)
          .run(stream);
    }
  }

  cudaStreamSynchronize(stream);

  // printf("beamformers.data()\n");
  // matx::print(matx::slice<2>(
  //     beamformers.data(), {0, 0, 0, 0},
  //     {matx::matxDropDim, matx::matxDropDim, matx::matxEnd, matx::matxEnd}));
}

// display integrated L2 results for debugging before full slot finished
void display_mac_results(
    const int slot,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::Schedule<int> &schedule,
    const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                            aerialsim::LayersValueType> &layers,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports,
    const aerialsim::Mcss<int, aerialsim::McssValueType> &mcss) {

  LOG(DEBUG) << "================= display_mac_results (slot " << slot
             << ") =========================";

  // table header
  std::ostringstream header_oss;
  header_oss << std::setw(6) << "cell" << std::setw(6) << "uid" << std::setw(10)
             << "startPrb" << std::setw(8) << "nPrb" << std::setw(8) << "layer"
             << std::setw(10) << "port" << std::setw(6) << "mcs";
  LOG(DEBUG) << header_oss.str();

  for (int c = 0; c < associations.get_nTotalCells(); c++) {
    auto cid = associations.get_cid(c);
    for (const auto &[uid, uidx_in_cidx] : associations.uidx_in_cidx[c]) {
      auto uidx_associations = associations.get_uidx(uid);
      auto start_prb = schedule[uid](0);
      if (start_prb < 0) {
        continue;
      }
      auto n_prb = schedule[uid](1) - start_prb;
      auto layer = layers.nitems_per_user_per_cid.at(cid)(uidx_in_cidx);
      std::string port_str = "";
      for (int l = 0; l < layer; l++) {
        port_str += std::to_string(
            ports.items_per_user_per_cid.at(cid)(uidx_in_cidx, l));
        if (l < layer - 1) {
          port_str += ",";
        }
      }
      auto mcs = mcss.data(uidx_associations);

      // Data row
      std::ostringstream data_oss;
      data_oss << std::setw(6) << c << std::setw(6) << uid << std::setw(10)
               << start_prb << std::setw(8) << n_prb << std::setw(8) << layer
               << std::setw(10) << port_str << std::setw(6) << mcs;
      LOG(DEBUG) << data_oss.str();
    }
  }
  LOG(DEBUG)
      << "================= end of display_mac_results =================\n";
}

} // namespace cumacScheduler
