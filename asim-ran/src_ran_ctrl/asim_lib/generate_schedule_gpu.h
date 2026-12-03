// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "matx.h"
#include "asim.hpp"
#include "be_ctrl_utils.hpp"

#include <iostream>
#include "stdint.h"
#include <math.h>
#include <random>
#include <chrono>
#include <string>
#include "cuda.h"
#include "cuda_fp16.h"
#include <fstream>
#include "H5Cpp.h"
#include <chrono>
#include <fstream>
#include <math.h>
#include <random>
#include "cuComplex.h"
#include <cuda/std/complex>
#include <cstring>
#include <new>
#include <utility>
#include "logger.hpp"

#include "api.h"
#include "cumac.h"

namespace cumacScheduler {

/**
 * Construct a cuMAC object in zero-filled storage.
 *
 * cuMAC leaves some members uninitialized on the Aerial Sim path (e.g.
 * multiCellScheduler::lightWeight is read by kernelSelect() but only
 * assigned by the non-Asim setup overload). Zero-filling the storage makes
 * those members read as 0, the value the removed setup arguments used to
 * pass. The returned pointer can be released with plain `delete` since the
 * storage comes from ::operator new.
 */
template <typename T, typename... Args> T *new_zeroed(Args &&...args) {
  void *mem = ::operator new(sizeof(T));
  std::memset(mem, 0, sizeof(T));
  return new (mem) T(std::forward<Args>(args)...);
}

struct cuMacInitInfo_t final {
  const aerialsim::DeploymentInformation<aerialsim::cidType, aerialsim::uidType>
      &deployment;
  const uint32_t maxTotalCellsSupported{};
  const uint32_t maxTotalUsersSupported{};
  const uint32_t maxTotalSelectedUsersPerCell{};
  const uint32_t maxCoorCells{};
  const uint32_t maxCoordinatedCellGrps{};
  const uint8_t
      precodingScheme{}; // precoder type: 0 - no precoding, 1 - SVD precoding
  const uint32_t nPrbGrps{};
  const uint8_t numUeSchdPerCellTTI{};
  const bool enableHarq{};
  float *postEqSinr{};
  float *wbSinr{};
  uint16_t *prioWeightActUe{};
  aerialsim::cumac_csi_buffer csiActUe;
  float *srsWbSnr{};
  const std::vector<float> &blerTargetActUe;
  const bool is_DL{};
};

struct cuMacSetupInfo_t final {
  const asimSchedulerMode_t schedulerMode;
  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations;
  const aerialsim::DeploymentInformation<aerialsim::cidType, aerialsim::uidType>
      &depolyment;
  const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                            aerialsim::CfrType::BE> &channels;
  const aerialsim::PreliminaryBeamformers<
      aerialsim::BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>
      &preBeamformers;
  const std::vector<aerialsim::UeTputInfo> &l2_buffer;
  const uint16_t nPrbsPerGrp;
  const std::vector<std::vector<uint16_t>>
      coordinatedCellGrps; // e.g.,  coordinatedCellGrps[0] = [3,4,5] -> cells
                           // 3,4,5 are coordinated
  std::vector<std::vector<uint16_t>>
      selectedUes; // first/second round UE selection for each cell.
                   // selectedUes[global_cidx] = list of global_uidx
  const uint8_t in_DL;
  std::unordered_map<int, HarqData> &failedHarqStatusMap;
  const std::unordered_map<uint32_t, TxData> &tbErrLast_guidx;
  const cudaStream_t strm = 0;
};

struct cuMacRunInfo_t final {
  const asimSchedulerMode_t schedulerMode = CUMAC_SCHEDULER_PF;
  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations;
  const aerialsim::DeploymentInformation<aerialsim::cidType, aerialsim::uidType>
      &depolyment;
  const uint16_t nPrbsPerGrp{};
  const cudaStream_t strm{};
};

class cuMacUeSelectApi { // used for UE selection

public:
  std::vector<cumac::cumacCellGrpUeStatus *>
      cellGrpUeStatusGpu; // given by controller
  std::vector<cumac::cumacSchdSol *> schdSolGpu;
  std::vector<cumac::cumacCellGrpPrms *>
      cellGrpPrmsGpu; // length is number of coordinated cell grps, i.e., ==
                      // coordinatedCellGrps.size()

  std::vector<cumac::mcUeSelHndl_t> mcUeSelGpu;
  std::vector<cumac::multiCellRRUeSel *> mcUeSelRR;

  cuMacUeSelectApi(
      std::vector<cumac::cumacCellGrpUeStatus *> &cellGrpUeStatusGpu,
      std::vector<cumac::cumacSchdSol *> &schdSolGpu,
      std::vector<cumac::cumacCellGrpPrms *> &cellGrpPrmsGpu)
      : cellGrpUeStatusGpu(cellGrpUeStatusGpu), schdSolGpu(schdSolGpu),
        cellGrpPrmsGpu(cellGrpPrmsGpu) {
    for (int i = 0; i < cellGrpPrmsGpu.size(); i++) {
      mcUeSelGpu.push_back(new cumac::multiCellUeSelection(cellGrpPrmsGpu[i]));
      mcUeSelRR.push_back(new cumac::multiCellRRUeSel(cellGrpPrmsGpu[i]));
    }
  };

  ~cuMacUeSelectApi() {
    for (int i = 0; i < mcUeSelGpu.size(); i++) {
      delete mcUeSelGpu[i];
    }
    for (int i = 0; i < mcUeSelRR.size(); i++) {
      delete mcUeSelRR[i];
    }
  }
};

class ASIM_EXPORT cuMacUeSortApi { // used for UE selection

public:
  std::vector<cumac::cumacCellGrpUeStatus *>
      cellGrpUeStatusGpu; // given by controller
  std::vector<cumac::cumacSchdSol *> schdSolGpu;
  std::vector<cumac::cumacCellGrpPrms *>
      cellGrpPrmsGpu; // length is number of coordinated cell grps, i.e., ==
  // coordinatedCellGrps.size()

  std::vector<cumac::multiCellMuUeSort *> mcUeSort;

  cuMacUeSortApi(std::vector<cumac::cumacCellGrpUeStatus *> &cellGrpUeStatusGpu,
                 std::vector<cumac::cumacSchdSol *> &schdSolGpu,
                 std::vector<cumac::cumacCellGrpPrms *> &cellGrpPrmsGpu)
      : cellGrpUeStatusGpu(cellGrpUeStatusGpu), schdSolGpu(schdSolGpu),
        cellGrpPrmsGpu(cellGrpPrmsGpu) {
    for (int i = 0; i < cellGrpPrmsGpu.size(); i++) {
      mcUeSort.push_back(new cumac::multiCellMuUeSort(cellGrpPrmsGpu[i]));
    }
  };

  ~cuMacUeSortApi() {
    for (auto *element : mcUeSort) {
      delete element;
    }
  }
};

class ASIM_EXPORT cuMacUeSort {
protected:
  const aerialsim::Config &config_;

public:
  cuMacUeSort(const aerialsim::Config &config) : config_(config) {}

  void Setup(const cuMacSetupInfo_t &cuMacSetupInfo, cuMacUeSortApi &cumacApi);

  void Run(const cuMacRunInfo_t &cuMacRunInfo, cuMacUeSortApi &cumacApi,
           std::vector<std::vector<uint16_t>> &selectedUeList);

  ~cuMacUeSort() {}
};

class cuMacPrbAllocApi { // used for PRB allocation, possibily also for MCS and
                         // layer

public:
  std::vector<cumac::cumacCellGrpUeStatus *> cellGrpUeStatusGpu;
  std::vector<cumac::cumacSchdSol *> schdSolGpu;
  std::vector<cumac::cumacCellGrpPrms *>
      cellGrpPrmsGpu; // length is number of coordinated cell grps, i.e., ==
                      // coordinatedCellGrps.size()

  std::vector<cumac::mcSchdHndl_t> mcSchPF; // multi-cell GPU scheduler handle
  std::vector<cumac::mcRRSchdHndl_t> mcSchRR;

  cuMacPrbAllocApi(
      std::vector<cumac::cumacCellGrpUeStatus *> &cellGrpUeStatusGpu,
      std::vector<cumac::cumacSchdSol *> &schdSolGpu,
      std::vector<cumac::cumacCellGrpPrms *> &cellGrpPrmsGpu)
      : cellGrpUeStatusGpu(cellGrpUeStatusGpu), schdSolGpu(schdSolGpu),
        cellGrpPrmsGpu(cellGrpPrmsGpu) {
    for (int i = 0; i < cellGrpPrmsGpu.size(); i++) {
      mcSchPF.push_back(
          new_zeroed<cumac::multiCellScheduler>(cellGrpPrmsGpu[i], 1 /*in_Asim*/));
      mcSchRR.push_back(new cumac::multiCellRRScheduler(cellGrpPrmsGpu[i]));
    }
  };

  ~cuMacPrbAllocApi() {
    // free GPU mem allocate /////////////////
    for (int i = 0; i < mcSchPF.size(); i++) {
      delete mcSchPF[i];
    }
    for (int i = 0; i < mcSchRR.size(); i++) {
      delete mcSchRR[i];
    }
  }
};

class cuMacMcsApi { // used for MCS selection

public:
  std::vector<cumac::cumacCellGrpUeStatus *>
      cellGrpUeStatusGpu; // given by controller
  std::vector<cumac::cumacSchdSol *> schdSolGpu;
  std::vector<cumac::cumacCellGrpPrms *>
      cellGrpPrmsGpu; // length is number of coordinated cell grps, i.e., ==
                      // coordinatedCellGrps.size()

  std::vector<cumac::mcsSelLUTHndl_t> mcsSelLUTGpu;

  cuMacMcsApi(std::vector<cumac::cumacCellGrpUeStatus *> &cellGrpUeStatusGpu,
              std::vector<cumac::cumacSchdSol *> &schdSolGpu,
              std::vector<cumac::cumacCellGrpPrms *> &cellGrpPrmsGpu,
              uint16_t maxTotalUsersSupported)
      : cellGrpUeStatusGpu(cellGrpUeStatusGpu), schdSolGpu(schdSolGpu),
        cellGrpPrmsGpu(cellGrpPrmsGpu) {
    for (int i = 0; i < cellGrpPrmsGpu.size(); i++) {
      mcsSelLUTGpu.push_back(
          new cumac::mcsSelectionLUT(cellGrpPrmsGpu[i], 0 /*strm*/));
    }
  };

  ~cuMacMcsApi() {
    // free GPU mem allocate /////////////////
    for (int i = 0; i < mcsSelLUTGpu.size(); i++) {
      delete mcsSelLUTGpu[i];
    }
  }
};

class cuMacLayerSelApi { // used for layer selection

public:
  std::vector<cumac::cumacCellGrpUeStatus *>
      cellGrpUeStatusGpu; // given by controller
  std::vector<cumac::cumacSchdSol *> schdSolGpu;
  std::vector<cumac::cumacCellGrpPrms *>
      cellGrpPrmsGpu; // length is number of coordinated cell grps, i.e., ==
                      // coordinatedCellGrps.size()

  std::vector<cumac::mcLayerSelHndl_t> layerSelGpu;

  cuMacLayerSelApi(
      std::vector<cumac::cumacCellGrpUeStatus *> &cellGrpUeStatusGpu,
      std::vector<cumac::cumacSchdSol *> &schdSolGpu,
      std::vector<cumac::cumacCellGrpPrms *> &cellGrpPrmsGpu)
      : cellGrpUeStatusGpu(cellGrpUeStatusGpu), schdSolGpu(schdSolGpu),
        cellGrpPrmsGpu(cellGrpPrmsGpu) {
    for (int i = 0; i < cellGrpPrmsGpu.size(); i++) {
      layerSelGpu.push_back(new cumac::multiCellLayerSel(cellGrpPrmsGpu[i], 1 /*in_Asim*/));
    }
  };

  ~cuMacLayerSelApi() {
    // free GPU mem allocate /////////////////
    for (int i = 0; i < layerSelGpu.size(); i++) {
      delete layerSelGpu[i];
    }
  }
};

// used for unit test
static void setupCumacPrbAlloc(const aerialsim::Config &config,
                               cuMacPrbAllocApi &cuMacApi,
                               const cuMacSetupInfo_t &cuMacSetupInfo) {
  const asimSchedulerMode_t &schedulerMode = cuMacSetupInfo.schedulerMode;
  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations = cuMacSetupInfo.associations;
  const aerialsim::DeploymentInformation<aerialsim::cidType, aerialsim::uidType>
      &deployment = cuMacSetupInfo.depolyment;
  const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                            aerialsim::CfrType::BE> &channels =
      cuMacSetupInfo.channels;
  const aerialsim::PreliminaryBeamformers<
      aerialsim::BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>
      &preBeamformers = cuMacSetupInfo.preBeamformers;
  const std::vector<std::vector<uint16_t>> &selectedUes =
      cuMacSetupInfo.selectedUes;
  const uint16_t &nPrbsPerGrp = cuMacSetupInfo.nPrbsPerGrp;
  const uint16_t nPrbGrp =
      config.subcarriers / config.subcarriers_per_prb / nPrbsPerGrp;
  const cudaStream_t &strm = cuMacSetupInfo.strm;
  const std::vector<aerialsim::UeTputInfo> &l2_buffer =
      cuMacSetupInfo.l2_buffer;
  const uint8_t in_DL = cuMacSetupInfo.in_DL;

  uint8_t enableHarq =
      in_DL == 1 ? config.dl_harq_enabled : config.ul_harq_enabled;

  int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

  const bool cumacMassiveMimoMode = (config.gnb_panel_el() == 64);

  for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

    int nCells = cuMacSetupInfo.coordinatedCellGrps[coor_idx]
                     .size(); // total number of coordinated cells
    int nActiveUe =
        associations.get_nTotalUsers(); // total number of active UEs in all
                                        // coordinated cells
    int numUeSchdPerCellTTI =
        cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
    int nUes = nCells * numUeSchdPerCellTTI;
    int numUeForGrpPerCell =
        cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell;
    for (int c = 0; c < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         c++) {
      cuMacApi.cellGrpPrmsGpu[coor_idx]->cellId[c] =
          c; // cidxs for coordinated cells, need 0-based index
    }

    /* Update newDataActUe here */
    if (enableHarq) {
      for (int ueIdx = 0; ueIdx < associations.assoc_.nTotalAssociatedUsers;
           ueIdx++) {
        int uid = associations.get_uid(ueIdx);
        int uidx_global = deployment.get_uidx(uid);
        cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] =
            1; /* new data/initial transmission */
        if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
            cuMacSetupInfo.failedHarqStatusMap.end()) {
          /* 0 - retransmission */
          cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] = 0;
        }
      }
    }

    // read cell assocation convert to cuMAC data //
    // cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->cellAssoc, cellAssoc,
    // assocSize, cudaMemcpyHostToDevice, strm); in cuMAC we save
    // cellAssoc[assocCellIdx * nUe + ueIdx] = 1; 0 otherwise clear cell
    // association
    memset(cuMacApi.cellGrpPrmsGpu[coor_idx]->cellAssoc, 0,
           sizeof(uint8_t) * nCells * nUes);
    int ueIdx_in_coorGrp = 0;
    for (int c = 0; c < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         c++) {
      int cidx_global = cuMacSetupInfo.coordinatedCellGrps[coor_idx][c];
      for (int u_in_c = 0; u_in_c < selectedUes[cidx_global].size(); u_in_c++) {
        cuMacApi.cellGrpPrmsGpu[coor_idx]
            ->cellAssoc[c * nUes + c * numUeSchdPerCellTTI + u_in_c] = 1;
        ueIdx_in_coorGrp++;
      }
    }

    // all UEs' association, can directly copy from Associations. // not used
    // for prb allocation
    // cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->cellAssocActUe,
    // associations.assoc_.cellAssocIndicator.Data(), sizeof(uint8_t) * nCells *
    // nActiveUe, cudaMemcpyDefault, strm);

    /*--------------------  channels  -------*/

    auto setSchdUePerCellTTI_sizePerCell = [&]() {
      if (cumacMassiveMimoMode) {
        return numUeForGrpPerCell;
      } else {
        return numUeSchdPerCellTTI;
      }
    }();

    int uidx_in_cell_grp = 0;
    memset(cuMacApi.schdSolGpu[coor_idx]->setSchdUePerCellTTI, 0xFFFF,
           sizeof(uint16_t) *
               cuMacSetupInfo.coordinatedCellGrps[coor_idx].size() *
               setSchdUePerCellTTI_sizePerCell);
    for (uint cellIdx = 0;
         cellIdx < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         cellIdx++) {
      int cidx_global = cuMacSetupInfo.coordinatedCellGrps[coor_idx][cellIdx];
      int cid = associations.get_cid(cidx_global);

      for (int userIdx = 0; userIdx < selectedUes[cidx_global].size();
           userIdx++) {

        int uidx_global = selectedUes[cidx_global][userIdx];
        int uid = deployment.uids[uidx_global];

        cuMacApi.schdSolGpu[coor_idx]
            ->setSchdUePerCellTTI[cellIdx * setSchdUePerCellTTI_sizePerCell +
                                  userIdx] = uidx_global;

        auto U = preBeamformers.get_prebeamformers_U(
            cid, uid); // U for detMat_asim (rx_ant x rx_ant) (subchannel
                       // had Hermitian for srsEstChan for UL)
        auto V = preBeamformers.get_prebeamformers_V(
            cid, uid); // V for prdMat_asim (tx_ant x tx_ant)
        auto sinVal = preBeamformers.get_singular_values(cid, uid);
        auto [tx_ant, rx_ant] = [in_DL, &config]() {
          if (in_DL) {
            return std::make_pair(config.gnb_panel_el(), config.ue_panel_el());
          } else {
            return std::make_pair(config.ue_panel_el(), config.gnb_panel_el());
          }
        }();
        cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->prdMat_asim +
                            (cellIdx * numUeSchdPerCellTTI + userIdx) *
                                nPrbGrp * tx_ant * tx_ant,
                        (cuComplex *)V.Data(),
                        sizeof(cuComplex) * nPrbGrp * tx_ant * tx_ant,
                        cudaMemcpyDefault);
        cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->detMat_asim +
                            (cellIdx * numUeSchdPerCellTTI + userIdx) *
                                nPrbGrp * rx_ant * rx_ant,
                        (cuComplex *)U.Data(),
                        sizeof(cuComplex) * nPrbGrp * rx_ant * rx_ant,
                        cudaMemcpyDefault);
        cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->sinVal_asim +
                            (cellIdx * numUeSchdPerCellTTI + userIdx) *
                                nPrbGrp * config.ue_panel_el(),
                        sinVal.Data(),
                        sizeof(float) * nPrbGrp * config.ue_panel_el(),
                        cudaMemcpyDefault);

        cuMacApi.cellGrpUeStatusGpu[coor_idx]
            ->avgRates[cellIdx * numUeSchdPerCellTTI + userIdx] =
            std::max(0.01f, l2_buffer.at(uidx_global).ulAvgTput);
        if (enableHarq) {
          // Need to fill up allocSolLastTx and prgMsk
          if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
              cuMacSetupInfo.failedHarqStatusMap.end()) {
            uint32_t searchIndx = cellIdx * numUeSchdPerCellTTI + userIdx;
            int16_t startPrgIdx =
                cuMacSetupInfo.failedHarqStatusMap.at(uidx_global).allocSol[0];
            int16_t endPrgIdx =
                cuMacSetupInfo.failedHarqStatusMap.at(uidx_global).allocSol[1];

            cuMacApi.cellGrpUeStatusGpu[coor_idx]
                ->allocSolLastTx[2 * searchIndx] = startPrgIdx;
            cuMacApi.cellGrpUeStatusGpu[coor_idx]
                ->allocSolLastTx[2 * searchIndx + 1] = endPrgIdx;

            for (int i = startPrgIdx; i < endPrgIdx; i++) {
              cuMacApi.cellGrpPrmsGpu[coor_idx]->prgMsk[cellIdx][i] =
                  0; /* unavailable */
            }
          }
        }
        uidx_in_cell_grp++;
      }
    }

    // each UE has channels to all cells;
    for (uint cellIdx = 0;
         cellIdx < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         cellIdx++) {
      int cidx_global = cuMacSetupInfo.coordinatedCellGrps[coor_idx][cellIdx];
      int cid = associations.get_cid(cidx_global);

      for (int uidx_in_cell_grp = 0; uidx_in_cell_grp < nUes;
           uidx_in_cell_grp++) {

        auto uidx_global =
            cuMacApi.schdSolGpu[coor_idx]->setSchdUePerCellTTI
                [cellIdx * setSchdUePerCellTTI_sizePerCell + uidx_in_cell_grp];

        if (uidx_global != 0xFFFF) {

          int uid = deployment.uids[uidx_global];

          auto chn = channels.get_subchannel(cid, uid, in_DL);

          cudaMemcpyAsync(
              cuMacApi.cellGrpPrmsGpu[coor_idx]->srsEstChan[cellIdx] +
                  uidx_in_cell_grp * nPrbGrp * config.gnb_panel_el() *
                      config.ue_panel_el(),
              (cuComplex *)chn.Data(),
              sizeof(cuComplex) * nPrbGrp * config.gnb_panel_el() *
                  config.ue_panel_el(),
              cudaMemcpyDefault);
        }
      }
    }

    // update cuMacApi.cellGrpPrmsGpu
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nUe = nUes;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nCell = nCells;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nPrbGrp = nPrbGrp;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe = nActiveUe;

    // debug
    cudaStreamSynchronize(strm);

    // setup scheduler
    if (schedulerMode == CUMAC_SCHEDULER_PF) {
#ifdef DEBUG_BE
      printf("Setup cuMac PF...\n");
#endif
#ifdef DEBUG_BE_DETAIL
      printArray("UL PRB Alloc newDataActUe",
                 cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe,
                 cuMacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe);
      printArray("UL PRB Alloc allocSolLastTx",
                 cuMacApi.cellGrpUeStatusGpu[coor_idx]->allocSolLastTx,
                 2 * cuMacApi.cellGrpPrmsGpu[coor_idx]->nUe);
#endif
      cuMacApi.mcSchPF[coor_idx]->setup(
          cuMacApi.cellGrpUeStatusGpu[coor_idx], cuMacApi.schdSolGpu[coor_idx],
          cuMacApi.cellGrpPrmsGpu[coor_idx], 0 /*1 is column major*/,
          0 /*half precision*/, strm);
      cudaStreamSynchronize(strm);

    } else if (schedulerMode == CUMAC_SCHEDULER_RR) {
#ifdef DEBUG_BE
      printf("Setup cuMac RR...\n");
#endif

      cuMacApi.mcSchRR[coor_idx]->setup(
          cuMacApi.cellGrpUeStatusGpu[coor_idx], cuMacApi.schdSolGpu[coor_idx],
          cuMacApi.cellGrpPrmsGpu[coor_idx], strm);
      cudaStreamSynchronize(strm);
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "schedulerMode" + std::to_string(schedulerMode) + " not supported! " +
          __FILE__ + ":" + std::to_string(__LINE__));
    }
  }
}

// used for unit test
static void runCumacPrbAlloc(aerialsim::Schedule<int> &schedule,
                             cuMacPrbAllocApi &cuMacApi,
                             cuMacRunInfo_t cuMacRunInfo) {

  MATX_NVTX_START("cuMacPrbAlloc::runCumacPrbAlloc", matx::MATX_NVTX_LOG_USER);

  const asimSchedulerMode_t &schedulerMode = cuMacRunInfo.schedulerMode;
  const cudaStream_t &strm = cuMacRunInfo.strm;

  int nCoorCellGrps = cuMacApi.mcSchPF.size();

  for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {
    if (schedulerMode == CUMAC_SCHEDULER_PF) {
#ifdef DEBUG_BE
      printf("Run cuMac PF...\n");
#endif

#ifdef DEBUG_BE_DETAIL
      //{
      //    for(uint16_t cellIndex = 0 ; cellIndex <
      //    cuMacApi.cellGrpPrmsGpu[coor_idx]->nCell; cellIndex++)
      //    {
      //        printf("\nCellIndex = %u\n",cellIndex);
      //        printArray("UL PRG
      //        MSK",cuMacApi.cellGrpPrmsGpu[coor_idx]->prgMsk[cellIndex],cuMacApi.cellGrpPrmsGpu[coor_idx]->nPrbGrp);
      //        printf("\n\n");
      //    }
      //}
#endif

      // run GPU multi-cell scheduler
      cuMacApi.mcSchPF[coor_idx]->run(strm);
      cudaStreamSynchronize(strm);

      // cuMacApi.mcSchPF->debugLog();
    } else if (schedulerMode == CUMAC_SCHEDULER_RR) {
#ifdef DEBUG_BE
      printf("Run cuMac RR...\n");
#endif

      // run GPU multi-cell scheduler
      cuMacApi.mcSchRR[coor_idx]->run(strm);
      cudaStreamSynchronize(strm);

      // cuMacApi.mcSchRR->debugLog();
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "schedulerMode" + std::to_string(schedulerMode) + " not supported! " +
          __FILE__ + ":" + std::to_string(__LINE__));
    }
#ifdef DEBUG_BE_DETAIL
    printArray("UL PRB Alloc allocSol", cuMacApi.schdSolGpu[coor_idx]->allocSol,
               2 * cuMacApi.cellGrpPrmsGpu[coor_idx]->nUe);
#endif
  }
}

static void setupCumacUeSelect(const aerialsim::Config &config,
                               cuMacUeSelectApi &cuMacApi,
                               const cuMacSetupInfo_t &cuMacSetupInfo) {
#ifdef DEBUG_BE
// printf("Setup cuMac UE selection...\n");
#endif

  const asimSchedulerMode_t &schedulerMode = cuMacSetupInfo.schedulerMode;
  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations = cuMacSetupInfo.associations;
  const aerialsim::DeploymentInformation<aerialsim::cidType, aerialsim::uidType>
      &deployment = cuMacSetupInfo.depolyment;
  const std::vector<aerialsim::UeTputInfo> &l2_buffer =
      cuMacSetupInfo.l2_buffer;
  const uint16_t &nPrbsPerGrp = cuMacSetupInfo.nPrbsPerGrp;
  const uint16_t nPrbGrp =
      config.subcarriers / config.subcarriers_per_prb / nPrbsPerGrp;
  const cudaStream_t &strm = cuMacSetupInfo.strm;

  uint8_t enableHarq = cuMacSetupInfo.in_DL == 1 ? config.dl_harq_enabled
                                                 : config.ul_harq_enabled;

  int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

  for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

    int nCells = cuMacSetupInfo.coordinatedCellGrps[coor_idx]
                     .size(); // total number of coordinated cells
    int nActiveUe =
        associations.get_nTotalUsers(); // total number of active UEs in all
                                        // coordinated cells
    for (int c = 0; c < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         c++) {
      cuMacApi.cellGrpPrmsGpu[coor_idx]->cellId[c] =
          c; // cidxs for coordinated cells, need 0-based index
      auto cell_id = cuMacSetupInfo.coordinatedCellGrps[coor_idx][c];
      auto tRow =
          matx::slice<1>(associations.assoc_.cellAssocIndicator, {cell_id, 0},
                         {matx::matxDropDim, matx::matxEnd});
      cudaMemcpyAsync(
          cuMacApi.cellGrpPrmsGpu[coor_idx]->cellAssocActUe + (c * nActiveUe),
          tRow.Data(), sizeof(uint8_t) * nActiveUe, cudaMemcpyDefault, strm);
    }

    for (int ueIdx = 0; ueIdx < associations.assoc_.nTotalAssociatedUsers;
         ueIdx++) {
      int uid = associations.get_uid(ueIdx);
      int uidx_global = deployment.get_uidx(uid); // uid - 1000;
      /*cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->postEqSinr +
         uidx_global*nPrbGrp*config.ue_panel_el(),
                      l2_buffer.get(uidx_global).postEqSinr.data(),
         sizeof(float) * nPrbGrp*config.ue_panel_el(), cudaMemcpyDefault,
         strm);*/
      cuMacApi.cellGrpUeStatusGpu[coor_idx]->avgRatesActUe[uidx_global] =
          cuMacSetupInfo.in_DL == 1
              ? std::max(0.01f, l2_buffer.at(uidx_global).dlAvgTput)
              : std::max(0.01f, l2_buffer.at(uidx_global).ulAvgTput);
      if (enableHarq) {
        cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] =
            1; /* new data/initial transmission */
        if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
            cuMacSetupInfo.failedHarqStatusMap.end()) {
          /* 0 - retransmission */
          cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] = 0;
        }
      }
    }

    // update cuMacApi.cellGrpPrmsGpu
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nUe = 0; // not used
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nCell = nCells;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nPrbGrp = nPrbGrp;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe = nActiveUe;

    // setup scheduler
    if (schedulerMode == CUMAC_SCHEDULER_PF) {
#ifdef DEBUG_BE
// printf("Setup cuMac GPU UE selection...\n");
#endif
#ifdef DEBUG_BE_DETAIL
      printArray("UL UESelect newDataActUe",
                 cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe,
                 cuMacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe);
#endif
      cuMacApi.mcUeSelGpu[coor_idx]->setup(
          cuMacApi.cellGrpUeStatusGpu[coor_idx], cuMacApi.schdSolGpu[coor_idx],
          cuMacApi.cellGrpPrmsGpu[coor_idx], strm);

      cudaStreamSynchronize(strm);
#ifdef DEBUG_BE
      CUDA_CHECK_LAST_ERROR();
      printf("GPU UE selection completed \n");
#endif
    } else if (schedulerMode == CUMAC_SCHEDULER_RR) {
#ifdef DEBUG_BE_DETAIL
      printf("\nSetup cuMac RR UE selection...");
#endif

      cuMacApi.mcUeSelRR[coor_idx]->setup(
          cuMacApi.cellGrpUeStatusGpu[coor_idx], cuMacApi.schdSolGpu[coor_idx],
          cuMacApi.cellGrpPrmsGpu[coor_idx], strm);
      cudaStreamSynchronize(strm);
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "schedulerMode" + std::to_string(schedulerMode) + " not supported! " +
          __FILE__ + ":" + std::to_string(__LINE__));
    }
  }
}

static void
runCumacUeSelect(cuMacUeSelectApi &cuMacApi, cuMacRunInfo_t cuMacRunInfo,
                 const cuMacSetupInfo_t &cuMacSetupInfo,
                 std::vector<std::vector<uint16_t>> &selectedUeList) {

  const asimSchedulerMode_t &schedulerMode = cuMacRunInfo.schedulerMode;
  const cudaStream_t &strm = cuMacRunInfo.strm;

  if (schedulerMode == CUMAC_SCHEDULER_PF) {
#ifdef DEBUG_BE
// printf("Run cuMac PF UE selection...\n");
#endif

    for (int coor_idx = 0; coor_idx < cuMacApi.mcUeSelGpu.size(); coor_idx++)
      cuMacApi.mcUeSelGpu[coor_idx]->run(strm);

    cudaStreamSynchronize(strm);

  } else if (schedulerMode == CUMAC_SCHEDULER_RR) {
#ifdef DEBUG_BE_DETAIL
    printf("\nRun cuMac RR UE selection...");
#endif
    for (int coor_idx = 0; coor_idx < cuMacApi.mcUeSelRR.size(); coor_idx++)
      cuMacApi.mcUeSelRR[coor_idx]->run(strm);

    cudaStreamSynchronize(strm);
  } else {
    THROW_AERIAL_SIM_EXCEPTION("schedulerMode" + std::to_string(schedulerMode) +
                               " not supported! " + __FILE__ + ":" +
                               std::to_string(__LINE__));
  }

  for (int coor_idx = 0; coor_idx < cuMacSetupInfo.coordinatedCellGrps.size();
       coor_idx++) {
    uint32_t nCells = cuMacApi.cellGrpPrmsGpu[coor_idx]->nCell;
    uint16_t *ueList = cuMacApi.schdSolGpu[coor_idx]->setSchdUePerCellTTI;
    uint16_t numUeSchdPerCellTTI =
        cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
#ifdef DEBUG_BE_DETAIL
    printArray("UL UESelect setSchdUePerCellTTI",
               cuMacApi.schdSolGpu[coor_idx]->setSchdUePerCellTTI,
               nCells * numUeSchdPerCellTTI);
#endif

    // ue selection module is only for 4TR, so only use numUeSchdPerCellTTI for
    // setSchdUePerCellTTI
    THROW_IF_FALSE(cuMacApi.cellGrpPrmsGpu[coor_idx]->nBsAnt == 4);

    for (int c = 0; c < nCells; c++) {
      selectedUeList[c].resize(0);

      for (int i = 0; i < numUeSchdPerCellTTI; i++) {
        if (ueList[c * numUeSchdPerCellTTI + i] != 65535) {
          selectedUeList[c].emplace_back(ueList[c * numUeSchdPerCellTTI + i]);
        }
      }
    }
  }
#ifdef DEBUG_BE
  printf("cuMac GPU UE selection run completed. \n");
#endif
}

static void
setupCumacMcs(const aerialsim::Config &config, cuMacMcsApi &cuMacApi,
              const cuMacSetupInfo_t &cuMacSetupInfo,
              const aerialsim::Schedule<int> &schedule,
              const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                                      aerialsim::LayersValueType> &layers,
              uint8_t lbMcs = 0, uint8_t ubMcs = 27) {
#ifdef DEBUG_BE
// printf("Setup cuMac MCS selection...\n");
#endif

  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations = cuMacSetupInfo.associations;
  const aerialsim::DeploymentInformation<aerialsim::cidType, aerialsim::uidType>
      &deployment = cuMacSetupInfo.depolyment;
  const std::vector<std::vector<uint16_t>> &selectedUes =
      cuMacSetupInfo.selectedUes;
  const uint16_t &nPrbsPerGrp = cuMacSetupInfo.nPrbsPerGrp;
  const uint16_t nPrbGrp =
      config.subcarriers / config.subcarriers_per_prb / nPrbsPerGrp;
  const cudaStream_t &strm = cuMacSetupInfo.strm;
  const uint8_t in_DL = cuMacSetupInfo.in_DL;

  uint8_t enableHarq =
      in_DL == 1 ? config.dl_harq_enabled : config.ul_harq_enabled;

  int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

  const bool cumacMassiveMimoMode = (config.gnb_panel_el() == 64);

  for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

    int nCells = cuMacSetupInfo.coordinatedCellGrps[coor_idx]
                     .size(); // total number of coordinated cells
    int nActiveUe =
        associations.get_nTotalUsers(); // total number of active UEs in all
                                        // coordinated cells

    /* Update newDataActUe here */
    if (enableHarq) {
      for (int ueIdx = 0; ueIdx < associations.assoc_.nTotalAssociatedUsers;
           ueIdx++) {
        int uid = associations.get_uid(ueIdx);
        int uidx_global = deployment.get_uidx(uid);
        cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] =
            1; /* new data/initial transmission */
        if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
            cuMacSetupInfo.failedHarqStatusMap.end()) {
          /* 0 - retransmission */
          cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] = 0;
        }
      }
    }

    int numUeSchdPerCellTTI =
        cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
    int numUeForGrpPerCell =
        cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell;

    auto setSchdUePerCellTTI_sizePerCell = [&]() {
      if (cumacMassiveMimoMode) {
        return numUeForGrpPerCell;
      } else {
        return numUeSchdPerCellTTI;
      }
    }();

    memset(cuMacApi.schdSolGpu[coor_idx]->setSchdUePerCellTTI, 0xFFFF,
           sizeof(uint16_t) *
               cuMacSetupInfo.coordinatedCellGrps[coor_idx].size() *
               setSchdUePerCellTTI_sizePerCell);

    for (int c = 0; c < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         c++) {
      int cidx_global =
          cuMacSetupInfo.coordinatedCellGrps[coor_idx][c]; // cidx in all cells

      for (int userIdx = 0; userIdx < selectedUes[cidx_global].size();
           userIdx++) {

        int uidx_global = selectedUes[cidx_global][userIdx];
        int uid = deployment.uids[uidx_global];

        int uidx_associations = associations.get_uidx(uid);
        int cidx = associations.assoc_.parentCidxPerUser(uidx_associations);
        int cid = associations.get_cid(cidx);
        int uidx_in_cidx = associations.get_uidx_in_cidx(cidx, uid);
        int prbScheduled = 1;

        cuMacApi.schdSolGpu[coor_idx]
            ->setSchdUePerCellTTI[c * setSchdUePerCellTTI_sizePerCell +
                                  userIdx] = uidx_global;

        if (schedule[uid](0) >= 0) {
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx)] =
              schedule[uid](0) / nPrbsPerGrp;
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx) + 1] =
              schedule[uid](1) / nPrbsPerGrp;
        } else {
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx)] = -1;
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx) + 1] = -1;
          prbScheduled = 0;
#ifdef DEBUG_BE_DETAIL
          printf("\nUL No PRB scheduled for uidx_global = %d\n", uidx_global);
#endif
        }

        // Update tbErrLast
        if (cuMacSetupInfo.tbErrLast_guidx.find(uidx_global) !=
            cuMacSetupInfo.tbErrLast_guidx.end()) {
          TxData txData = cuMacSetupInfo.tbErrLast_guidx.at(uidx_global);
          /* check if the last Tx was a re-tx */
          if (prbScheduled != 0) {
            if (txData.lastTxType == TX_TYPE_RE_TX) {
              cuMacApi.cellGrpUeStatusGpu[coor_idx]
                  ->tbErrLast[c * numUeSchdPerCellTTI + userIdx] = -1;
            } else {
              if (txData.lastTxStatus != TX_STATUS_INVALID) {
                cuMacApi.cellGrpUeStatusGpu[coor_idx]
                    ->tbErrLast[c * numUeSchdPerCellTTI + userIdx] =
                    txData.lastTxStatus;
              } else {
                cuMacApi.cellGrpUeStatusGpu[coor_idx]
                    ->tbErrLast[c * numUeSchdPerCellTTI + userIdx] = -1;
              }
            }
#ifdef DEBUG_BE_DETAIL
            printf("\nUL tbErrLast updated for rnti = %u uidx_global = %d "
                   "tbErrLast[%d] = %d lastTxStatus = %u\n",
                   uid, uidx_global, c * numUeSchdPerCellTTI + userIdx,
                   cuMacApi.cellGrpUeStatusGpu[coor_idx]
                       ->tbErrLast[c * numUeSchdPerCellTTI + userIdx],
                   txData.lastTxStatus);
#endif
          }
        }
        if (enableHarq) {
          // update mcsSelSolLastTx
          if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
              cuMacSetupInfo.failedHarqStatusMap.end()) {
            cuMacApi.cellGrpUeStatusGpu[coor_idx]
                ->mcsSelSolLastTx[c * numUeSchdPerCellTTI + userIdx] =
                cuMacSetupInfo.failedHarqStatusMap.at(uidx_global).mcsSol;
          }
        }

        if (layers.nitems_per_user_per_cid.at(cid)(uidx_in_cidx) != 0) {
          cuMacApi.schdSolGpu[coor_idx]
              ->layerSelSol[c * numUeSchdPerCellTTI + userIdx] =
              layers.nitems_per_user_per_cid.at(cid)(uidx_in_cidx);
        } else {
          cuMacApi.schdSolGpu[coor_idx]
              ->layerSelSol[c * numUeSchdPerCellTTI + userIdx] = 0xFF;
        }
      }

      for (int invalid_user = selectedUes[cidx_global].size();
           invalid_user < numUeSchdPerCellTTI; invalid_user++) {
        cuMacApi.schdSolGpu[coor_idx]
            ->allocSol[2 * (c * numUeSchdPerCellTTI + invalid_user)] = -1;
        cuMacApi.schdSolGpu[coor_idx]
            ->allocSol[2 * (c * numUeSchdPerCellTTI + invalid_user) + 1] = -1;
        cuMacApi.schdSolGpu[coor_idx]
            ->layerSelSol[c * numUeSchdPerCellTTI + invalid_user] = 0xFF;
      }
    }

    // postEqSinr pointer is directly given from BE controller.

    // update cuMacApi.cellGrpPrmsGpu
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nUe =
        nCells * cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nCell = nCells;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nPrbGrp = nPrbGrp;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe = nActiveUe;

    // setup scheduler
#ifdef DEBUG_BE
// printf("Setup cuMac GPU MCS selection...\n");
#endif

    cuMacApi.mcsSelLUTGpu[coor_idx]->setup(
        cuMacApi.cellGrpUeStatusGpu[coor_idx], cuMacApi.schdSolGpu[coor_idx],
        cuMacApi.cellGrpPrmsGpu[coor_idx], strm);

    cudaStreamSynchronize(strm);
#ifdef DEBUG_BE
    printf("Setup cuMac GPU MCS selection completed \n");
#endif
  }

  CUDA_CHECK_LAST_ERROR();
}

static void runCumacMcs(cuMacMcsApi &cuMacApi, cuMacRunInfo_t cuMacRunInfo) {

  const cudaStream_t &strm = cuMacRunInfo.strm;

  for (int coor_idx = 0; coor_idx < cuMacApi.mcsSelLUTGpu.size(); coor_idx++) {
    cuMacApi.mcsSelLUTGpu[coor_idx]->run(strm);
  }

  CUDA_CHECK_LAST_ERROR();

  cudaStreamSynchronize(strm);
#ifdef DEBUG_BE_DETAIL
  // For multiple corrdinated cells, use a loop
  printArray("UL MCS selection mcsSelSol", cuMacApi.schdSolGpu[0]->mcsSelSol,
             cuMacApi.cellGrpPrmsGpu[0]->nUe);
  printf("\ncuMac GPU UL MCS selection run completed\n");
#endif
}

static void setupCumacLayerSel(const aerialsim::Config &config,
                               cuMacLayerSelApi &cuMacApi,
                               const cuMacSetupInfo_t &cuMacSetupInfo,
                               const aerialsim::Schedule<int> &schedule) {
#ifdef DEBUG_BE
// printf("Setup cuMac layer selection...\n");
#endif

  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations = cuMacSetupInfo.associations;
  const aerialsim::PreliminaryBeamformers<
      aerialsim::BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>
      &preBeamformers = cuMacSetupInfo.preBeamformers;
  const aerialsim::DeploymentInformation<aerialsim::cidType, aerialsim::uidType>
      &deployment = cuMacSetupInfo.depolyment;
  const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                            aerialsim::CfrType::BE> &channels =
      cuMacSetupInfo.channels;
  [[maybe_unused]] const std::vector<aerialsim::UeTputInfo> &l2_buffer =
      cuMacSetupInfo.l2_buffer;
  const std::vector<std::vector<uint16_t>> &selectedUes =
      cuMacSetupInfo.selectedUes;
  const uint16_t &nPrbsPerGrp = cuMacSetupInfo.nPrbsPerGrp;
  const uint16_t nPrbGrp =
      config.subcarriers / config.subcarriers_per_prb / nPrbsPerGrp;
  const cudaStream_t &strm = cuMacSetupInfo.strm;
  const uint8_t in_DL = cuMacSetupInfo.in_DL;

  uint8_t enableHarq =
      in_DL == 1 ? config.dl_harq_enabled : config.ul_harq_enabled;

  int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

  const bool cumacMassiveMimoMode = (config.gnb_panel_el() == 64);

  for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

    int nCells = cuMacSetupInfo.coordinatedCellGrps[coor_idx]
                     .size(); // total number of coordinated cells
    int nActiveUe =
        associations.get_nTotalUsers(); // total number of active UEs in all
                                        // coordinated cells
    int numUeSchdPerCellTTI =
        cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
    int numUeForGrpPerCell =
        cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell;

    /* Update newDataActUe here */
    if (enableHarq) {
      for (int ueIdx = 0; ueIdx < associations.assoc_.nTotalAssociatedUsers;
           ueIdx++) {
        int uid = associations.get_uid(ueIdx);
        int uidx_global = deployment.get_uidx(uid);
        cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] =
            1; /* new data/initial transmission */
        if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
            cuMacSetupInfo.failedHarqStatusMap.end()) {
          /* 0 - retransmission */
          cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] = 0;
        }
      }
    }

    auto setSchdUePerCellTTI_sizePerCell = [&]() {
      if (cumacMassiveMimoMode) {
        return numUeForGrpPerCell;
      } else {
        return numUeSchdPerCellTTI;
      }
    }();
    memset(cuMacApi.schdSolGpu[coor_idx]->setSchdUePerCellTTI, 0xFFFF,
           sizeof(uint16_t) *
               cuMacSetupInfo.coordinatedCellGrps[coor_idx].size() *
               setSchdUePerCellTTI_sizePerCell);

    for (int c = 0; c < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         c++) {
      int cidx_global =
          cuMacSetupInfo.coordinatedCellGrps[coor_idx][c]; // cidx in all cells
      int cid = associations.get_cid(cidx_global);

      for (int userIdx = 0; userIdx < selectedUes[cidx_global].size();
           userIdx++) {

        int uidx_global = selectedUes[cidx_global][userIdx];
        int uid = deployment.uids[uidx_global]; // uidx_global + 1000;

        cuMacApi.schdSolGpu[coor_idx]
            ->setSchdUePerCellTTI[c * setSchdUePerCellTTI_sizePerCell +
                                  userIdx] = uidx_global;

        if (schedule[uid](0) >= 0) {
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx)] =
              schedule[uid](0) / nPrbsPerGrp;
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx) + 1] =
              schedule[uid](1) / nPrbsPerGrp;
        } else {
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx)] = -1;
          cuMacApi.schdSolGpu[coor_idx]
              ->allocSol[2 * (c * numUeSchdPerCellTTI + userIdx) + 1] = -1;
        }

        auto sinVal = preBeamformers.get_singular_values(cid, uid);
        cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->sinVal_asim +
                            (c * numUeSchdPerCellTTI + userIdx) * nPrbGrp *
                                config.ue_panel_el(),
                        sinVal.Data(),
                        sizeof(float) * nPrbGrp * config.ue_panel_el(),
                        cudaMemcpyDefault);
        if (enableHarq) {
          // Update layerSelSolLastTx
          if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
              cuMacSetupInfo.failedHarqStatusMap.end()) {
            cuMacApi.cellGrpUeStatusGpu[coor_idx]
                ->layerSelSolLastTx[c * numUeSchdPerCellTTI + userIdx] =
                cuMacSetupInfo.failedHarqStatusMap.at(uidx_global).layerSol;
          }
        }
      }

      for (int invalid_user = selectedUes[cidx_global].size();
           invalid_user < numUeSchdPerCellTTI; invalid_user++) {
        cuMacApi.schdSolGpu[coor_idx]
            ->allocSol[2 * (c * numUeSchdPerCellTTI + invalid_user)] = -1;
        cuMacApi.schdSolGpu[coor_idx]
            ->allocSol[2 * (c * numUeSchdPerCellTTI + invalid_user) + 1] = -1;
      }
    }

    // each UE has channels to all cells;
    for (uint cellIdx = 0;
         cellIdx < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
         cellIdx++) {
      int cidx_global = cuMacSetupInfo.coordinatedCellGrps[coor_idx][cellIdx];
      int cid = associations.get_cid(cidx_global);

      auto ueNum = nCells * setSchdUePerCellTTI_sizePerCell;
      for (int uidx_in_cell_grp = 0; uidx_in_cell_grp < ueNum;
           uidx_in_cell_grp++) {
        int uidx_global =
            cuMacApi.schdSolGpu[coor_idx]->setSchdUePerCellTTI
                [cellIdx * setSchdUePerCellTTI_sizePerCell + uidx_in_cell_grp];
        int uid = deployment.uids[uidx_global];

        if (uidx_global != 0xFFFF) {

          auto chn = channels.get_subchannel(cid, uid, in_DL);

          cudaMemcpyAsync(
              cuMacApi.cellGrpPrmsGpu[coor_idx]->srsEstChan[cellIdx] +
                  uidx_in_cell_grp * nPrbGrp * config.gnb_panel_el() *
                      config.ue_panel_el(),
              (cuComplex *)chn.Data(),
              sizeof(cuComplex) * nPrbGrp * config.gnb_panel_el() *
                  config.ue_panel_el(),
              cudaMemcpyDefault);
        }
      }
    }

    CUDA_CHECK_LAST_ERROR();

    // update cuMacApi.cellGrpPrmsGpu
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nUe =
        nCells * cuMacApi.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nCell = nCells;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nPrbGrp = nPrbGrp;
    cuMacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe = nActiveUe;

    // setup scheduler

#ifdef DEBUG_BE
// printf("Setup cuMac GPU layer selection...\n");
#endif

    const uint8_t ri_based_layer_selection = []() constexpr->uint8_t {
      return ENABLE_CQI_CALC_BY_PERIODIC_CFR ? 1 : 0;
    }
    ();

    cuMacApi.layerSelGpu[coor_idx]->setup(
        cuMacApi.cellGrpUeStatusGpu[coor_idx], cuMacApi.schdSolGpu[coor_idx],
        cuMacApi.cellGrpPrmsGpu[coor_idx], ri_based_layer_selection, strm);

    cudaStreamSynchronize(strm);
#ifdef DEBUG_BE
    printf("Setup GPU layer selection completed \n");
#endif

#ifdef DEBUG_BE_DETAIL
    printArray("UL Layer selection newDataActUe",
               cuMacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe,
               cuMacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe);
    printArray("UL Layer selection layerSelSolLastTx",
               cuMacApi.cellGrpUeStatusGpu[coor_idx]->layerSelSolLastTx,
               cuMacApi.cellGrpPrmsGpu[coor_idx]->nUe);
#endif
  }
}

static void runCumacLayerSel(cuMacLayerSelApi &cuMacApi,
                             cuMacRunInfo_t cuMacRunInfo) {

  const cudaStream_t &strm = cuMacRunInfo.strm;

#ifdef DEBUG_BE
// printf("Run cuMac GPU layer selection...\n");
#endif

  for (int coor_idx = 0; coor_idx < cuMacApi.layerSelGpu.size(); coor_idx++) {
    cuMacApi.layerSelGpu[coor_idx]->run(strm);
  }

  cudaStreamSynchronize(strm);
#ifdef DEBUG_BE_DETAIL
  printArray("UL Layer selection run layerSelSol",
             cuMacApi.schdSolGpu[0]->layerSelSol,
             cuMacApi.cellGrpPrmsGpu[0]->nUe);
  printf("\ncuMac GPU UL layer selection run completed\n");
#endif
}

template <bool unit_test> class cuMacPrbAlloc {
protected:
  cuMacPrbAllocApi &api_;
  const aerialsim::Config &config_;

public:
  cuMacPrbAlloc(const aerialsim::Config &config, cuMacPrbAllocApi &cumacApi)
      : config_(config), api_(cumacApi) {}
  void Setup(const cuMacSetupInfo_t &cuMacSetupInfo) {
    if (unit_test)
      setupCumacPrbAlloc(config_, api_, cuMacSetupInfo);
    else {
      for (int coor_idx = 0; coor_idx < api_.mcSchPF.size(); coor_idx++) {

        const asimSchedulerMode_t &schedulerMode = cuMacSetupInfo.schedulerMode;
        const uint8_t in_DL = cuMacSetupInfo.in_DL;
        uint8_t enableHarq =
            in_DL == 1 ? config_.dl_harq_enabled : config_.ul_harq_enabled;
        const cudaStream_t &strm = cuMacSetupInfo.strm;

        if (schedulerMode == CUMAC_SCHEDULER_PF) {
#ifdef DEBUG_BE
          printf("Setup cuMac GPU...\n");
#endif
#ifdef DEBUG_BE_DETAIL
          printArray("UL PRB Alloc newDataActUe",
                     api_.cellGrpUeStatusGpu[coor_idx]->newDataActUe,
                     api_.cellGrpPrmsGpu[coor_idx]->nActiveUe);
          printArray("UL PRB Alloc allocSolLastTx",
                     api_.cellGrpUeStatusGpu[coor_idx]->allocSolLastTx,
                     2 * api_.cellGrpPrmsGpu[coor_idx]->nUe);
#endif

          api_.mcSchPF[coor_idx]->setup(
              api_.cellGrpUeStatusGpu[coor_idx], api_.schdSolGpu[coor_idx],
              api_.cellGrpPrmsGpu[coor_idx], 0 /*1 is column major*/,
              0 /*half precision*/, strm);
          cudaStreamSynchronize(strm);
        } else if (schedulerMode == CUMAC_SCHEDULER_RR) {
#ifdef DEBUG_BE
          printf("Setup cuMac RR scheduler...\n");
#endif

          api_.mcSchRR[coor_idx]->setup(
              api_.cellGrpUeStatusGpu[coor_idx], api_.schdSolGpu[coor_idx],
              api_.cellGrpPrmsGpu[coor_idx], strm);
        } else {
          THROW_AERIAL_SIM_EXCEPTION(
              "schedulerMode" + std::to_string(schedulerMode) +
              " not supported! " + __FILE__ + ":" + std::to_string(__LINE__));
        }
      }
    }
  }

  void Run(aerialsim::Schedule<int> &schedule,
           const cuMacRunInfo_t &cuMacRunInfo) {
    runCumacPrbAlloc(schedule, api_, cuMacRunInfo);
  }

  ~cuMacPrbAlloc() {}
};

template <bool unit_test> class cuMacUeSelect {
protected:
  const aerialsim::Config &config_;

public:
  cuMacUeSelect(const aerialsim::Config &config) : config_(config) {}

  void Setup(const cuMacSetupInfo_t &cuMacSetupInfo,
             cuMacUeSelectApi &cumacApi) {
    if (unit_test) { // setup ue selection spefice fields
      setupCumacUeSelect(config_, cumacApi, cuMacSetupInfo);
    } else {
      // setup scheduler
      const asimSchedulerMode_t &schedulerMode = cuMacSetupInfo.schedulerMode;
      const cudaStream_t &strm = cuMacSetupInfo.strm;
      uint8_t enableHarq = cuMacSetupInfo.in_DL == 1 ? config_.dl_harq_enabled
                                                     : config_.ul_harq_enabled;
      int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

      for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {
        if (schedulerMode == CUMAC_SCHEDULER_PF) {
#ifdef DEBUG_BE
// printf("Setup cuMac GPU UE selection...\n");
#endif
#ifdef DEBUG_BE_DETAIL
          printArray("UL UESelect newDataActUe",
                     cumacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe,
                     cumacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe);
#endif
          cumacApi.mcUeSelGpu[coor_idx]->setup(
              cumacApi.cellGrpUeStatusGpu[coor_idx],
              cumacApi.schdSolGpu[coor_idx], cumacApi.cellGrpPrmsGpu[coor_idx],
              strm);

          cudaStreamSynchronize(strm);
#ifdef DEBUG_BE
          printf("GPU UE selection completed \n");
#endif
        } else if (schedulerMode == CUMAC_SCHEDULER_RR) {
#ifdef DEBUG_BE_DETAIL
          printf("\nSetup cuMac RR UE selection...");
#endif

          cumacApi.mcUeSelRR[coor_idx]->setup(
              cumacApi.cellGrpUeStatusGpu[coor_idx],
              cumacApi.schdSolGpu[coor_idx], cumacApi.cellGrpPrmsGpu[coor_idx],
              strm);
        } else {
          THROW_AERIAL_SIM_EXCEPTION(
              "schedulerMode" + std::to_string(schedulerMode) +
              " not supported! " + __FILE__ + ":" + std::to_string(__LINE__));
        }
      }
    }
  }

  void Run(const cuMacRunInfo_t &cuMacRunInfo, cuMacUeSelectApi &cumacApi,
           const cuMacSetupInfo_t &cuMacSetupInfo,
           std::vector<std::vector<uint16_t>> &selectedUeList) {
    runCumacUeSelect(cumacApi, cuMacRunInfo, cuMacSetupInfo, selectedUeList);
  }

  ~cuMacUeSelect() {}
};

class ASIM_EXPORT cuMacUeGrpApi { // used for UE selection

public:
  std::vector<cumac::cumacCellGrpUeStatus *>
      cellGrpUeStatusGpu; // given by controller
  std::vector<cumac::cumacSchdSol *> schdSolGpu;
  std::vector<cumac::cumacCellGrpPrms *>
      cellGrpPrmsGpu; // length is number of coordinated cell grps, i.e., ==
  // coordinatedCellGrps.size()

  std::vector<cumac::multiCellMuUeGrp *> mcUeGrp;

  cuMacUeGrpApi(std::vector<cumac::cumacCellGrpUeStatus *> &cellGrpUeStatusGpu,
                std::vector<cumac::cumacSchdSol *> &schdSolGpu,
                std::vector<cumac::cumacCellGrpPrms *> &cellGrpPrmsGpu)
      : cellGrpUeStatusGpu(cellGrpUeStatusGpu), schdSolGpu(schdSolGpu),
        cellGrpPrmsGpu(cellGrpPrmsGpu) {
    for (int i = 0; i < cellGrpPrmsGpu.size(); i++) {
      mcUeGrp.push_back(new cumac::multiCellMuUeGrp(cellGrpPrmsGpu[i]));
    }
  };

  ~cuMacUeGrpApi() {
    for (int i = 0; i < mcUeGrp.size(); i++) {
      delete mcUeGrp[i];
    }
  }
};

class ASIM_EXPORT cuMacUeGrp {
protected:
  const aerialsim::Config &config_;

public:
  cuMacUeGrp(const aerialsim::Config &config) : config_(config) {}

  void Setup(const cuMacSetupInfo_t &cuMacSetupInfo, cuMacUeGrpApi &cumacApi);

  void Run(const cuMacRunInfo_t &cuMacRunInfo, cuMacUeGrpApi &cumacApi);

  ~cuMacUeGrp() {}
};

template <bool unit_test> class cuMacMcs {
protected:
  const aerialsim::Config &config_;

public:
  cuMacMcs(const aerialsim::Config &config, cuMacMcsApi &cumacApi)
      : config_(config) {}

  void Setup(const cuMacSetupInfo_t &cuMacSetupInfo, cuMacMcsApi &cumacApi,
             const aerialsim::Schedule<int> &schedule,
             const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                                     aerialsim::LayersValueType> &layers,
             uint8_t lbMcs = 0, uint8_t ubMcs = 27) {
    if (unit_test)
      setupCumacMcs(config_, cumacApi, cuMacSetupInfo, schedule, layers, lbMcs,
                    ubMcs);
    else {
      const std::vector<std::vector<uint16_t>> &selectedUes =
          cuMacSetupInfo.selectedUes;
      const cudaStream_t &strm = cuMacSetupInfo.strm;

      const bool cumacMassiveMimoMode = (config_.gnb_panel_el() == 64);

      for (int coor_idx = 0; coor_idx < cumacApi.mcsSelLUTGpu.size();
           coor_idx++) {
        int numUeSchdPerCellTTI =
            cumacApi.cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
        for (int c = 0; c < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
             c++) {
          int cidx_global =
              cuMacSetupInfo
                  .coordinatedCellGrps[coor_idx][c]; // cidx in all cells
          for (int userIdx = 0; userIdx < selectedUes[cidx_global].size();
               userIdx++) {

            uint32_t searchIndx = [&]() -> uint32_t {
              if (cumacMassiveMimoMode) { // 64TR, cumac sol based on
                // global_uidx
                return selectedUes[cidx_global][userIdx];
              } else { // 4TR, cumac sol based on cellIdx *
                // numUeSchdPerCellTTI + userIdx
                return c * numUeSchdPerCellTTI + userIdx;
              }
            }();

            int uidx_global = selectedUes[cidx_global][userIdx];
            /* populate tbErrLast */
            if (cuMacSetupInfo.tbErrLast_guidx.find(uidx_global) !=
                cuMacSetupInfo.tbErrLast_guidx.end()) {
              TxData txData = cuMacSetupInfo.tbErrLast_guidx.at(uidx_global);
              /* Only if PRBs are allocated */
              if ((cumacApi.schdSolGpu[coor_idx]->allocSol[2 * searchIndx] !=
                   -1)) {
                /* check if the last Tx was a re-tx */
                if (txData.lastTxType == TX_TYPE_RE_TX) {
                  cumacApi.cellGrpUeStatusGpu[coor_idx]->tbErrLast[searchIndx] =
                      -1;
                } else {
                  if (txData.lastTxStatus != TX_STATUS_INVALID) {
                    cumacApi.cellGrpUeStatusGpu[coor_idx]
                        ->tbErrLast[searchIndx] = txData.lastTxStatus;
                  } else {
                    cumacApi.cellGrpUeStatusGpu[coor_idx]
                        ->tbErrLast[searchIndx] = -1;
                  }
                }
#ifdef DEBUG_BE_DETAIL
                printf("\nUL tbErrLast updated for rnti = %u uidx_global = %d "
                       "tbErrLast[%d] = %d lastTxStatus = %u lastTxType = %u\n",
                       cuMacSetupInfo.depolyment.uids[uidx_global], uidx_global,
                       c * numUeSchdPerCellTTI + userIdx,
                       cumacApi.cellGrpUeStatusGpu[coor_idx]
                           ->tbErrLast[c * numUeSchdPerCellTTI + userIdx],
                       txData.lastTxStatus, txData.lastTxType);
#endif
              }
            }
          }
        }
#ifdef DEBUG_BE_DETAIL
        printArray("UL MCS selection tbErrLast",
                   cumacApi.cellGrpUeStatusGpu[coor_idx]->tbErrLast,
                   cumacApi.cellGrpPrmsGpu[coor_idx]->nUe);
        printArray("UL MCS selection newDataActUe",
                   cumacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe,
                   cumacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe);
        printArray("UL MCS selection mcsSelSolLastTx",
                   cumacApi.cellGrpUeStatusGpu[coor_idx]->mcsSelSolLastTx,
                   cumacApi.cellGrpPrmsGpu[coor_idx]->nUe);
#endif

#ifdef DEBUG_BE
// printf("Setup cuMac GPU MCS selection...\n");
#endif

        cumacApi.mcsSelLUTGpu[coor_idx]->setup(
            cumacApi.cellGrpUeStatusGpu[coor_idx],
            cumacApi.schdSolGpu[coor_idx], cumacApi.cellGrpPrmsGpu[coor_idx],
            strm);
      }
      cudaStreamSynchronize(strm);
#ifdef DEBUG_BE
      printf("Setup cuMac GPU MCS selection completed \n");
#endif
    }
  }

  void Run(const cuMacRunInfo_t &cuMacRunInfo, cuMacMcsApi &cumacApi) {
    runCumacMcs(cumacApi, cuMacRunInfo);
  }

  ~cuMacMcs() {}
};

template <bool unit_test> class cuMacLayerSel {
protected:
  const aerialsim::Config &config_;

public:
  cuMacLayerSel(const aerialsim::Config &config, cuMacLayerSelApi &cumacApi)
      : config_(config) {}

  // used for unit test
  void Setup(const cuMacSetupInfo_t &cuMacSetupInfo, cuMacLayerSelApi &cumacApi,
             const aerialsim::Schedule<int> &schedule) {
    if (unit_test)
      setupCumacLayerSel(config_, cumacApi, cuMacSetupInfo, schedule);
    else {
      const cudaStream_t &strm = cuMacSetupInfo.strm;
      const uint8_t in_DL = cuMacSetupInfo.in_DL;
      uint8_t enableHarq = cuMacSetupInfo.in_DL == 1 ? config_.dl_harq_enabled
                                                     : config_.ul_harq_enabled;

#ifdef DEBUG_BE
// printf("Setup cuMac GPU layer selection...\n");
#endif

      for (int coor_idx = 0; coor_idx < cumacApi.layerSelGpu.size();
           coor_idx++) {
#ifdef DEBUG_BE_DETAIL
        printArray("UL Layer selection newDataActUe",
                   cumacApi.cellGrpUeStatusGpu[coor_idx]->newDataActUe,
                   cumacApi.cellGrpPrmsGpu[coor_idx]->nActiveUe);
        printArray("UL Layer selection layerSelSolLastTx",
                   cumacApi.cellGrpUeStatusGpu[coor_idx]->layerSelSolLastTx,
                   cumacApi.cellGrpPrmsGpu[coor_idx]->nUe);
#endif

        const uint8_t ri_based_layer_selection = []() constexpr->uint8_t {
          return ENABLE_CQI_CALC_BY_PERIODIC_CFR ? 1 : 0;
        }
        ();

        cumacApi.layerSelGpu[coor_idx]->setup(
            cumacApi.cellGrpUeStatusGpu[coor_idx],
            cumacApi.schdSolGpu[coor_idx], cumacApi.cellGrpPrmsGpu[coor_idx],
            ri_based_layer_selection, strm);

        cudaStreamSynchronize(strm);
      }
    }
  }

  void Run(const cuMacRunInfo_t &cuMacRunInfo, cuMacLayerSelApi &cumacApi) {
    runCumacLayerSel(cumacApi, cuMacRunInfo);
  }

  ~cuMacLayerSel() {}
};

class cuMacAllAPIs {

public:
  std::vector<cumac::cumacCellGrpUeStatus *>
      cellGrpUeStatusGpu; // given by controller
  std::vector<cumac::cumacSchdSol *> schdSolGpu;
  std::vector<cumac::cumacCellGrpPrms *>
      cellGrpPrmsGpu; // length is number of coordinated cell grps, i.e., ==
                      // coordinatedCellGrps.size()

  const cumacScheduler::cuMacInitInfo_t cuMacInitInfo_;

  std::vector<std::unique_ptr<cumac::multiCellBeamform>> mcBeamform;

  // cumacCellGrpUeStatus
  std::vector<matx::tensor_t<uint8_t, 1>> muMimoInd;
  std::vector<matx::tensor_t<uint16_t, 2>> sortedUeList;
  std::vector<matx::tensor_t<uint16_t *, 1>> sortedUeListInnerPtrs;
  std::vector<matx::tensor_t<uint8_t, 1>> nSCID;
  std::vector<matx::tensor_t<uint8_t, 1>> layerSelUegLastTx;
  std::vector<matx::tensor_t<float, 1>> beamformGainCurrTx;
  std::vector<matx::tensor_t<float, 1>> beamformGainLastTx;
  std::vector<matx::tensor_t<float, 1>> bfGainPrgCurrTx;
  std::vector<matx::tensor_t<aerialsim::BeamformersValueType, 4>>
      beamformers_dl_gnb; // DL gnb 64TR

  // cumacCellGrpUeStatus
  std::vector<matx::tensor_t<float, 1>> ueTxPow;

  // cumacCellGrpPrms
  std::vector<matx::tensor_t<float, 1>> bsTxPow;
  std::vector<matx::tensor_t<int32_t, 2>> srsUeMap;
  std::vector<matx::tensor_t<int32_t *, 1>> srsUeMapInnerPtrs;
  std::vector<matx::tensor_t<float, 3>> sinVal; // for 64TR
  std::vector<matx::tensor_t<float, 1>> blerTargetActUe;

  // cumacSchdSol
  std::vector<matx::tensor_t<uint16_t, 1>> ueOrderInGrp;
  std::vector<matx::tensor_t<uint16_t, 1>> numUeInGrp;
  std::vector<matx::tensor_t<uint16_t, 1>> ueId;
  std::vector<matx::tensor_t<int16_t, 1>> subbandId;

  // init values:
  float RSRP_INIT = -1000.0;
  uint8_t LAYER_SEL_UEG_LAST_INIT = 0xFF;
  float BEAMFORMING_GAIN_INIT = -100.0;
  uint16_t UE_ORDER_IN_GRP_INIT = 0xFFFF;
  uint16_t UE_ID_INIT = 0xFFFF;
  int16_t SUBBAND_ID_INIT = -1;

  // reset buffers to init values for batch boundary etc.
  void reset_buffer_values() {
    for (int coor_idx = 0; coor_idx < srsUeMap.size(); coor_idx++) {
      (srsUeMap[coor_idx] = -1).run();
    }
    for (int coor_idx = 0; coor_idx < beamformGainCurrTx.size(); coor_idx++) {
      (beamformGainCurrTx[coor_idx] = BEAMFORMING_GAIN_INIT).run();
    }
    for (int coor_idx = 0; coor_idx < beamformGainLastTx.size(); coor_idx++) {
      (beamformGainLastTx[coor_idx] = BEAMFORMING_GAIN_INIT).run();
    }
    for (int coor_idx = 0; coor_idx < bfGainPrgCurrTx.size(); coor_idx++) {
      (bfGainPrgCurrTx[coor_idx] = BEAMFORMING_GAIN_INIT).run();
    }
  }

  void reset_buffer_by_uidx(const uint16_t uidx, const uint32_t nPrbGrps) {
    for (int coor_idx = 0; coor_idx < beamformGainCurrTx.size(); coor_idx++) {
      beamformGainCurrTx[coor_idx](uidx) = BEAMFORMING_GAIN_INIT;
    }
    for (int coor_idx = 0; coor_idx < beamformGainLastTx.size(); coor_idx++) {
      beamformGainLastTx[coor_idx](uidx) = BEAMFORMING_GAIN_INIT;
    }
    for (int coor_idx = 0; coor_idx < bfGainPrgCurrTx.size(); coor_idx++) {
      for (int prgIdx = 0; prgIdx < nPrbGrps; prgIdx++) {
        bfGainPrgCurrTx[coor_idx](uidx * nPrbGrps + prgIdx) =
            BEAMFORMING_GAIN_INIT;
      }
    }
  }

  cuMacAllAPIs(const aerialsim::Config &config,
               const cumacScheduler::cuMacInitInfo_t cuMacInitInfo)
      : cuMacInitInfo_(cuMacInitInfo) {
#ifdef DEBUG_BE
// printf("Init cuMac UL APIs...\n");
#endif

    const auto &deployment = cuMacInitInfo.deployment;

    const uint32_t &maxTotalCellsSupported =
        cuMacInitInfo.maxTotalCellsSupported;
    const uint32_t &maxTotalUsersSupported =
        cuMacInitInfo.maxTotalUsersSupported;
    const uint32_t &maxTotalSelectedUsersPerCell =
        cuMacInitInfo.maxTotalSelectedUsersPerCell;
    // const uint32_t & maxTotalUsersPerCellSupported =
    // cuMacInitInfo.maxTotalUsersPerCellSupported;
    const uint32_t &maxCoorCells = cuMacInitInfo.maxCoorCells;
    const uint32_t &nPrbGrps = cuMacInitInfo.nPrbGrps;
    const uint8_t &precodingScheme = cuMacInitInfo.precodingScheme;

    const int &nCoorCellGrps = cuMacInitInfo.maxCoordinatedCellGrps;
    uint8_t schedulerType = 1; // 0: single-cell scheduling

    // initialize parameters /////////////////////////////////////
    float W = config.scs * 12 *
              int(config.subcarriers / config.subcarriers_per_prb / nPrbGrps);
    float Pt_Rbg = -1;    // not used, total UE pt
    float Pt_rbgAnt = -1; // not used
    uint8_t receiverScheme = 1;
    uint8_t allocType = 1;
    float betaCoeff = 1.0; // default

    // initialize sizes /////////////////////////////////////////

    // need this until cumac can directly read asim channels:
    uint32_t hSizePerCell = sizeof(cuComplex) * nPrbGrps *
                            maxTotalSelectedUsersPerCell * maxCoorCells *
                            config.gnb_panel_el() * config.ue_panel_el();
    uint32_t prdMatSizePerCell = sizeof(cuComplex) *
                                 maxTotalSelectedUsersPerCell * nPrbGrps *
                                 config.gnb_panel_el() * config.gnb_panel_el();
    uint32_t cidSize = sizeof(uint16_t) * maxCoorCells;
    // cumac needs size of cellAssoc to be order of nCells*nUe where
    // nUe=nCells*numSelectedUePerCell
    uint32_t assocSizeSelected = sizeof(uint8_t) * maxTotalCellsSupported *
                                 maxTotalSelectedUsersPerCell *
                                 maxTotalCellsSupported;
    uint32_t assocSizeConnected =
        sizeof(uint8_t) * maxTotalCellsSupported * maxTotalUsersSupported;
    uint32_t arSize = sizeof(float) * maxTotalUsersSupported;
    uint32_t tbeSize = sizeof(int8_t) * maxTotalUsersSupported;
    uint32_t prdSize = sizeof(cuComplex) * nPrbGrps * maxTotalUsersSupported *
                       maxTotalCellsSupported * config.gnb_panel_el() *
                       config.gnb_panel_el();
    uint32_t allocSolSize = 0;
    uint32_t pfMetricSize = 0;
    uint32_t pfIdSize = 0;

    if (allocType == 1) {
      allocSolSize = sizeof(int16_t) * 2 * maxTotalUsersSupported;
    } else {
      allocSolSize = sizeof(int16_t) * maxTotalCellsSupported * nPrbGrps;
    }

    if (schedulerType == 0) { // single-cell scheduling
#ifdef DEBUG_BE
      printf("Single-cell scheduler, Type-%d allocate\n", allocType);
#endif
      if (allocType) {
        uint16_t pfSize = nPrbGrps * cuMacInitInfo.numUeSchdPerCellTTI;
        uint16_t pow2N = 2;

        while (pow2N < pfSize) {
          pow2N = pow2N << 1;
        }

        pfMetricSize = sizeof(float) * pow2N;
        pfIdSize = sizeof(uint16_t) * pow2N;
      } else {
        pfMetricSize = 0;
        pfIdSize = 0;
      }
    } else {
#ifdef DEBUG_BE
      printf("Multi-cell scheduler, Type-%d allocate\n", allocType);
#endif
      if (allocType) {
        uint16_t pfSize = nPrbGrps * cuMacInitInfo.numUeSchdPerCellTTI;
        uint16_t pow2N = 2;

        while (pow2N < pfSize) {
          pow2N = pow2N << 1;
        }

        pfMetricSize = sizeof(float) * maxTotalCellsSupported * pow2N;
        pfIdSize = sizeof(uint16_t) * maxTotalCellsSupported * pow2N;
      } else {
        pfMetricSize = 0;
        pfIdSize = 0;
      }
    }

    for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

      // create API structures /////////////////////////////////
      cellGrpUeStatusGpu.push_back(new cumac::cumacCellGrpUeStatus);
      schdSolGpu.push_back(new cumac::cumacSchdSol);
      cellGrpPrmsGpu.push_back(new cumac::cumacCellGrpPrms);
      // The DL/HARQ flags are cellGrpPrms fields (cached by the scheduler
      // constructors), so they must be set before any scheduler is built.
      cellGrpPrmsGpu[coor_idx]->dlSchInd = cuMacInitInfo.is_DL ? 1 : 0;
      cellGrpPrmsGpu[coor_idx]->harqEnabledInd = cuMacInitInfo.enableHarq ? 1 : 0;

      // create cuMAC simulation parameter structure ///////////

      // GPU mem allocate ///////////////////////////////////////
      ueTxPow.push_back(matx::make_tensor<float, 1>({maxTotalUsersSupported}));
      for (int uidx = 0; uidx < deployment.uids.size(); uidx++) {
        auto uid = deployment.uids[uidx];
        ueTxPow[coor_idx](uidx) =
            pow(10, (config.get_ue_power_by_uid(uid) - 30) / 10);
      }
      cellGrpUeStatusGpu[coor_idx]->ueTxPow = ueTxPow[coor_idx].Data();

      cudaMallocManaged((void **)&cellGrpUeStatusGpu[coor_idx]->avgRatesActUe,
                        arSize);
      cudaMallocManaged((void **)&cellGrpUeStatusGpu[coor_idx]->avgRates,
                        arSize);
      cudaMallocManaged((void **)&cellGrpUeStatusGpu[coor_idx]->tbErrLast,
                        tbeSize);
      cudaMemset((void *)cellGrpUeStatusGpu[coor_idx]->tbErrLast, -1, tbeSize);
      if (cuMacInitInfo.enableHarq) {
        uint32_t newDataActUeSize = sizeof(int8_t) * maxTotalUsersSupported;
        cudaMallocManaged((void **)&cellGrpUeStatusGpu[coor_idx]->newDataActUe,
                          newDataActUeSize); // set by be controller
        cudaMemset(
            (void *)cellGrpUeStatusGpu[coor_idx]->newDataActUe, -1,
            newDataActUeSize); //-1 indicates an invalid element in cumac api.h

        // allocate allocSolLastTx for reTX UEs
        uint32_t allocSolLastTxSize =
            2 * sizeof(int16_t) * maxTotalUsersSupported;
        cudaMallocManaged(
            (void **)&cellGrpUeStatusGpu[coor_idx]->allocSolLastTx,
            allocSolLastTxSize);
        cudaMemset((void *)cellGrpUeStatusGpu[coor_idx]->allocSolLastTx, -1,
                   allocSolLastTxSize); /* Init */
        // allocate prgMsk and initialize
        uint32_t prgMskCellSize = sizeof(uint8_t *) * maxCoorCells;
        cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->prgMsk,
                          prgMskCellSize);
        for (int cellIdx = 0; cellIdx < maxCoorCells; cellIdx++) {
          uint32_t prgMskPrgSize = sizeof(uint8_t) * nPrbGrps;
          cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->prgMsk[cellIdx],
                            prgMskPrgSize);
          cudaMemset(
              (void *)cellGrpPrmsGpu[coor_idx]->prgMsk[cellIdx], 1,
              prgMskPrgSize); /* Init : making all PRG index as available = 1 */
        }

        // allocate layerSelSolLastTx for reTX UEs
        uint32_t layerSelSolLastTx = sizeof(uint8_t) * maxTotalUsersSupported;
        cudaMallocManaged(
            (void **)&cellGrpUeStatusGpu[coor_idx]->layerSelSolLastTx,
            layerSelSolLastTx);
        cudaMemset((void *)cellGrpUeStatusGpu[coor_idx]->layerSelSolLastTx,
                   0xFF, layerSelSolLastTx); /* Init */

        // allocate mcsSelSolLastTx for reTX UEs
        uint32_t mcsSelSolLastTxSize =
            2 * sizeof(int16_t) * maxTotalUsersSupported;
        cudaMallocManaged(
            (void **)&cellGrpUeStatusGpu[coor_idx]->mcsSelSolLastTx,
            mcsSelSolLastTxSize);
        cudaMemset((void *)cellGrpUeStatusGpu[coor_idx]->mcsSelSolLastTx, -1,
                   mcsSelSolLastTxSize); /* Init */
      } else {
        cellGrpUeStatusGpu[coor_idx]->newDataActUe = nullptr;
        cellGrpUeStatusGpu[coor_idx]->allocSolLastTx = nullptr;
        cellGrpPrmsGpu[coor_idx]->prgMsk = nullptr;
        cellGrpUeStatusGpu[coor_idx]->layerSelSolLastTx = nullptr;
        cellGrpUeStatusGpu[coor_idx]->mcsSelSolLastTx = nullptr;
      }

      cudaMallocManaged((void **)&schdSolGpu[coor_idx]->allocSol, allocSolSize);
      cudaMallocManaged((void **)&schdSolGpu[coor_idx]->layerSelSol,
                        sizeof(uint8_t) * maxTotalSelectedUsersPerCell *
                            maxCoorCells);
      cudaMallocManaged((void **)&schdSolGpu[coor_idx]->mcsSelSol,
                        sizeof(int16_t) * maxTotalSelectedUsersPerCell *
                            maxCoorCells);

      muMimoInd.push_back(
          matx::make_tensor<uint8_t, 1>({maxTotalUsersSupported}));
      schdSolGpu[coor_idx]->muMimoInd = muMimoInd[coor_idx].Data();

      sortedUeList.push_back(matx::make_tensor<uint16_t, 2>(
          {maxCoorCells, maxTotalUsersSupported}));
      sortedUeListInnerPtrs.push_back(
          matx::tensor_t<uint16_t *, 1>({maxCoorCells}));
      schdSolGpu[coor_idx]->sortedUeList =
          sortedUeListInnerPtrs[coor_idx].Data();
      for (int cellIdx = 0; cellIdx < maxCoorCells; ++cellIdx) {
        auto sortedUeList_cidx =
            matx::slice<1>(sortedUeList[coor_idx], {cellIdx, 0},
                           {matx::matxDropDim, matx::matxEnd});
        schdSolGpu[coor_idx]->sortedUeList[cellIdx] = sortedUeList_cidx.Data();
      }

      nSCID.push_back(matx::make_tensor<uint8_t, 1>({maxTotalUsersSupported}));
      schdSolGpu[coor_idx]->nSCID = nSCID[coor_idx].Data();

      cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->cellId, cidSize);
      cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->cellAssoc,
                        assocSizeSelected);
      cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->cellAssocActUe,
                        assocSizeConnected);

      // for safety, allocate with maxTotalUsersSupported, which may be larger
      // than deployment.uids.size()
      blerTargetActUe.push_back(
          matx::make_tensor<float, 1>({maxTotalUsersSupported}));
      THROW_IF_FALSE(cuMacInitInfo.blerTargetActUe.size() <=
                     maxTotalUsersSupported);
      for (int uidx = 0; uidx < blerTargetActUe[coor_idx].Size(0); uidx++) {
        blerTargetActUe[coor_idx](uidx) = 0.1; // default value
      }
      for (int uidx = 0; uidx < cuMacInitInfo.blerTargetActUe.size(); uidx++) {
        blerTargetActUe[coor_idx](uidx) =
            cuMacInitInfo.blerTargetActUe.at(uidx); // user-defined value
      }
      cellGrpPrmsGpu[coor_idx]->blerTargetActUe =
          blerTargetActUe[coor_idx].Data();

      bsTxPow.push_back(matx::make_tensor<float, 1>({maxCoorCells}));
      for (int cidx = 0; cidx < deployment.cids.size(); cidx++) {
        auto cid = deployment.cids[cidx];
        bsTxPow[coor_idx](cidx) =
            pow(10, (config.get_gnb_power_by_cid(cid) - 30) / 10);
      }
      cellGrpPrmsGpu[coor_idx]->bsTxPow = bsTxPow[coor_idx].Data();

      cellGrpPrmsGpu[coor_idx]->srsWbSnr = cuMacInitInfo.srsWbSnr;

      srsUeMap.push_back(
          matx::tensor_t<int32_t, 2>({maxCoorCells, maxTotalUsersSupported}));
      (srsUeMap[coor_idx] = -1).run();

      srsUeMapInnerPtrs.push_back(matx::tensor_t<int32_t *, 1>({maxCoorCells}));
      cellGrpPrmsGpu[coor_idx]->srsUeMap = srsUeMapInnerPtrs[coor_idx].Data();
      for (int cellIdx = 0; cellIdx < maxCoorCells; ++cellIdx) {
        auto srsUeMap_cidx = matx::slice<1>(srsUeMap[coor_idx], {cellIdx, 0},
                                            {matx::matxDropDim, matx::matxEnd});
        cellGrpPrmsGpu[coor_idx]->srsUeMap[cellIdx] = srsUeMap_cidx.Data();
      }

      // PRB allocation does not use postEqSinr and wbSinr actually
      // cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->postEqSinr,
      // postEqSinrSize); // set by be controller
      cellGrpPrmsGpu[coor_idx]->postEqSinr = cuMacInitInfo.postEqSinr;

      // cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->wbSinr,
      // wbSinrSize); // set by be controller
      cellGrpPrmsGpu[coor_idx]->wbSinr = cuMacInitInfo.wbSinr;

      cellGrpUeStatusGpu[coor_idx]->prioWeightActUe =
          cuMacInitInfo.prioWeightActUe;
      cellGrpUeStatusGpu[coor_idx]->cqiActUe =
          cuMacInitInfo.csiActUe.cqiActUe.Data();
      cellGrpUeStatusGpu[coor_idx]->riActUe =
          cuMacInitInfo.csiActUe.riActUe.Data();
      cellGrpUeStatusGpu[coor_idx]->pmiActUe =
          cuMacInitInfo.csiActUe.pmiActUe.Data();

      auto setSchdUePerCellTTI_size_per_cell =
          std::max(static_cast<int>(cuMacInitInfo.numUeSchdPerCellTTI),
                   asim_constants::numUeForGrpPerCell);
      cudaMallocManaged((void **)&schdSolGpu[coor_idx]->setSchdUePerCellTTI,
                        sizeof(int16_t) * setSchdUePerCellTTI_size_per_cell *
                            maxCoorCells);
      if (allocType) {
        cudaMallocManaged((void **)&schdSolGpu[coor_idx]->pfMetricArr,
                          pfMetricSize);
        cudaMallocManaged((void **)&schdSolGpu[coor_idx]->pfIdArr, pfIdSize);
      } else {
        schdSolGpu[coor_idx]->pfMetricArr = nullptr;
        schdSolGpu[coor_idx]->pfIdArr = nullptr;
      }

      cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->prdMat_asim,
                        sizeof(cuComplex *) * maxCoorCells * prdMatSizePerCell);
      cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->detMat_asim,
                        sizeof(cuComplex *) * maxCoorCells * prdMatSizePerCell);

      cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->srsEstChan,
                        sizeof(cuComplex *) * maxCoorCells);
      for (int c = 0; c < maxCoorCells; c++) {
        cudaMallocManaged((void **)&cellGrpPrmsGpu[coor_idx]->srsEstChan[c],
                          hSizePerCell);
      }

      cudaMallocManaged(
          (void **)&cellGrpPrmsGpu[coor_idx]->sinVal_asim, // for 4T4R
          sizeof(float) * maxTotalSelectedUsersPerCell * maxCoorCells *
              nPrbGrps * config.ue_panel_el());

      // for 64TR
      sinVal.push_back(matx::make_tensor<float, 3>(
          {maxTotalUsersSupported, nPrbGrps, config.ue_panel_el()}));
      cellGrpPrmsGpu[coor_idx]->sinVal = sinVal[coor_idx].Data();

      cellGrpPrmsGpu[coor_idx]->estH_fr = nullptr;
      cellGrpPrmsGpu[coor_idx]->estH_fr_actUe = nullptr;
      cellGrpPrmsGpu[coor_idx]->estH_fr_perUeBuffer = nullptr; // not used

      if (config.gnb_panel_el() == 64 && cuMacInitInfo.is_DL &&
          asim_constants::enable_cumac_bf) {
        beamformGainCurrTx.push_back(
            matx::make_tensor<float, 1>({maxTotalUsersSupported}));
        (beamformGainCurrTx[coor_idx] = BEAMFORMING_GAIN_INIT).run();
        cellGrpUeStatusGpu[coor_idx]->beamformGainCurrTx =
            beamformGainCurrTx[coor_idx].Data();

        beamformGainLastTx.push_back(
            matx::make_tensor<float, 1>({maxTotalUsersSupported}));
        (beamformGainLastTx[coor_idx] = BEAMFORMING_GAIN_INIT).run();
        cellGrpUeStatusGpu[coor_idx]->beamformGainLastTx =
            beamformGainLastTx[coor_idx].Data();

        bfGainPrgCurrTx.push_back(
            matx::make_tensor<float, 1>({maxTotalUsersSupported * nPrbGrps}));
        (bfGainPrgCurrTx[coor_idx] = BEAMFORMING_GAIN_INIT).run();
        cellGrpUeStatusGpu[coor_idx]->bfGainPrgCurrTx =
            bfGainPrgCurrTx[coor_idx].Data();

        beamformers_dl_gnb.push_back(
            matx::make_tensor<aerialsim::BeamformersValueType, 4>(
                {maxCoorCells, nPrbGrps, config.gnb_panel_el(),
                 cumac::maxNumLayerPerGrpDL_}));
        cellGrpPrmsGpu[coor_idx]->prdMat =
            (cuComplex *)beamformers_dl_gnb[coor_idx].Data();
      }

      ueOrderInGrp.push_back(
          matx::make_tensor<uint16_t, 1>({maxTotalUsersSupported}));
      (ueOrderInGrp[coor_idx] = UE_ORDER_IN_GRP_INIT).run();
      schdSolGpu[coor_idx]->ueOrderInGrp = ueOrderInGrp[coor_idx].Data();

      cudaMallocManaged((void **)&schdSolGpu[coor_idx]->muGrpList,
                        sizeof(cumac::multiCellMuGrpList));
      numUeInGrp.push_back(matx::make_tensor<uint16_t, 1>(
          {cumac::maxNumCoorCells_ * cumac::maxNumUegPerCell_}));
      (numUeInGrp[coor_idx] = 0xFFFF).run();
      schdSolGpu[coor_idx]->muGrpList->numUeInGrp = numUeInGrp[coor_idx].Data();
      ueId.push_back(matx::make_tensor<uint16_t, 1>(
          {cumac::maxNumCoorCells_ * cumac::maxNumUegPerCell_ *
           cumac::maxNumLayerPerGrpDL_}));
      (ueId[coor_idx] = UE_ID_INIT).run();
      schdSolGpu[coor_idx]->muGrpList->ueId = ueId[coor_idx].Data();
      subbandId.push_back(matx::make_tensor<int16_t, 1>(
          {cumac::maxNumCoorCells_ * cumac::maxNumUegPerCell_}));
      (subbandId[coor_idx] = SUBBAND_ID_INIT).run();
      schdSolGpu[coor_idx]->muGrpList->subbandId = subbandId[coor_idx].Data();

      // set constant parameters
      // GPU
      cellGrpPrmsGpu[coor_idx]->nActiveUe = maxTotalUsersSupported;
      cellGrpPrmsGpu[coor_idx]->nMaxActUePerCell = maxTotalUsersSupported;
      cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI =
          cuMacInitInfo.numUeSchdPerCellTTI;
      cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell =
          asim_constants::numUeForGrpPerCell;
      cellGrpPrmsGpu[coor_idx]->nBsAnt = config.gnb_panel_el();
      cellGrpPrmsGpu[coor_idx]->nUeAnt = config.ue_panel_el();
      cellGrpPrmsGpu[coor_idx]->W = W;
      cellGrpPrmsGpu[coor_idx]->sigmaSqrd =
          pow(asim_constants::AFTER_SCALING_SIGMA_CONST(), 2);
      cellGrpPrmsGpu[coor_idx]->Pt_Rbg = Pt_Rbg;
      cellGrpPrmsGpu[coor_idx]->Pt_rbgAnt = Pt_rbgAnt;
      cellGrpPrmsGpu[coor_idx]->precodingScheme = precodingScheme;
      cellGrpPrmsGpu[coor_idx]->receiverScheme = receiverScheme;
      cellGrpPrmsGpu[coor_idx]->allocType = allocType;
      cellGrpPrmsGpu[coor_idx]->betaCoeff = betaCoeff;
      cellGrpPrmsGpu[coor_idx]->nPrbGrp = nPrbGrps;
      cellGrpPrmsGpu[coor_idx]->sinValThr = asim_constants::sinValThr;
      cellGrpPrmsGpu[coor_idx]->dlSchInd = cuMacInitInfo.is_DL ? 1 : 0;
      cellGrpPrmsGpu[coor_idx]->harqEnabledInd =
          cuMacInitInfo.enableHarq ? 1 : 0;
      cellGrpPrmsGpu[coor_idx]->mcsSelCqi =
          ENABLE_CQI_CALC_BY_PERIODIC_CFR
              ? 1
              : 0; // turn on when study CQI based OLLA
                   // 0: use wideband SINR for MCS selection

      cellGrpPrmsGpu[coor_idx]->srsSnrThr =
          cuMacInitInfo.is_DL ? config.dl_srs_snr_thr : config.ul_srs_snr_thr;
      cellGrpPrmsGpu[coor_idx]->chanCorrThr = cuMacInitInfo.is_DL
                                                  ? config.dl_chan_corr_thr
                                                  : config.ul_chan_corr_thr;

      if (asim_constants::enable_cumac_bf && cuMacInitInfo.is_DL &&
          config.gnb_panel_el() == 64) {
        mcBeamform.push_back(std::make_unique<cumac::multiCellBeamform>(
            cellGrpPrmsGpu[coor_idx]));
      }

      CUDA_CHECK_LAST_ERROR();
    }
  }

  // setup for ue selection or ue sorting
  void setup_phase1(const aerialsim::Config &config,
                    const cuMacSetupInfo_t &cuMacSetupInfo) {
#ifdef DEBUG_BE
// printf("Setup cuMac UE selection - phase-1\n");
#endif
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations = cuMacSetupInfo.associations;
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment =
        cuMacSetupInfo.depolyment;
    const std::vector<aerialsim::UeTputInfo> &l2_buffer =
        cuMacSetupInfo.l2_buffer;
    const uint16_t &nPrbsPerGrp = cuMacSetupInfo.nPrbsPerGrp;
    const uint16_t nPrbGrp =
        config.subcarriers / config.subcarriers_per_prb / nPrbsPerGrp;
    const cudaStream_t &strm = cuMacSetupInfo.strm;

    int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

    for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

      int nCells = cuMacSetupInfo.coordinatedCellGrps[coor_idx]
                       .size(); // total number of coordinated cells
      int nActiveUe =
          associations.get_nTotalUsers(); // total number of active UEs in all
                                          // coordinated cells

      for (int c = 0; c < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
           c++) {
        cellGrpPrmsGpu[coor_idx]->cellId[c] =
            c; // cidxs for coordinated cells, need 0-based index
        auto cell_id = cuMacSetupInfo.coordinatedCellGrps[coor_idx][c];
        auto tRow =
            matx::slice<1>(associations.assoc_.cellAssocIndicator, {cell_id, 0},
                           {matx::matxDropDim, matx::matxEnd});
        cudaMemcpyAsync(
            cellGrpPrmsGpu[coor_idx]->cellAssocActUe + (c * nActiveUe),
            tRow.Data(), sizeof(uint8_t) * nActiveUe, cudaMemcpyDefault, strm);
      }

      for (int ueIdx = 0; ueIdx < associations.assoc_.nTotalAssociatedUsers;
           ueIdx++) {
        int uid = associations.get_uid(ueIdx);
        int uidx_global = deployment.get_uidx(uid); // uid - 1000;
        cellGrpUeStatusGpu[coor_idx]->avgRatesActUe[uidx_global] =
            cuMacSetupInfo.in_DL == 1
                ? std::max(0.01f, l2_buffer.at(uidx_global).dlAvgTput)
                : std::max(0.01f, l2_buffer.at(uidx_global).ulAvgTput);

        const bool harq_flag = cuMacSetupInfo.in_DL == 1
                                   ? config.dl_harq_enabled
                                   : config.ul_harq_enabled;
        if (harq_flag) {
          cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] =
              1; /* new data/initial transmission */
          if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
              cuMacSetupInfo.failedHarqStatusMap.end()) {
            /* 0 - retransmission */
            cellGrpUeStatusGpu[coor_idx]->newDataActUe[uidx_global] = 0;
#ifdef DEBUG_BE_DETAIL
            printf("\nReTx for ueId = %d uidx_global = %d\n", uid, uidx_global);
#endif
          }
        }
      }

      // update cuMacApi.cellGrpPrmsGpu
      cellGrpPrmsGpu[coor_idx]->nUe =
          nCells * cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
      cellGrpPrmsGpu[coor_idx]->nCell = nCells;
      cellGrpPrmsGpu[coor_idx]->nPrbGrp = nPrbGrp;
      cellGrpPrmsGpu[coor_idx]->nActiveUe = nActiveUe;
    }
  }

  // setup for prb, layers, mcs (with known selected UEs)
  void setup_phase2(const aerialsim::Config &config,
                    const cuMacSetupInfo_t &cuMacSetupInfo) {
    const auto stream = cuMacSetupInfo.strm;
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations = cuMacSetupInfo.associations;
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment =
        cuMacSetupInfo.depolyment;
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels =
        cuMacSetupInfo.channels;
    const aerialsim::PreliminaryBeamformers<
        aerialsim::BeamformersValueType,
        aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>
        &preBeamformers = cuMacSetupInfo.preBeamformers;
    // const std::vector<std::vector<uint16_t>> & selectedUes =
    // cuMacSetupInfo.selectedUes;
    const uint16_t &nPrbsPerGrp = cuMacSetupInfo.nPrbsPerGrp;
    const uint16_t nPrbGrp =
        config.subcarriers / config.subcarriers_per_prb / nPrbsPerGrp;
    // const cudaStream_t & strm = cuMacSetupInfo.strm;
    const std::vector<aerialsim::UeTputInfo> &l2_buffer =
        cuMacSetupInfo.l2_buffer;
    const uint8_t in_DL = cuMacSetupInfo.in_DL;

    const bool cumacMassiveMimoMode = (config.gnb_panel_el() == 64);

    int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

    for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

      int nCells = cuMacSetupInfo.coordinatedCellGrps[coor_idx]
                       .size(); // total number of coordinated cells
      int nActiveUe =
          associations.get_nTotalUsers(); // total number of active UEs in all
                                          // coordinated cells
      int numUeSchdPerCellTTI = cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
      int nUes = nCells * numUeSchdPerCellTTI;
      int numUeForGrpPerCell = cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell;

      // read cell assocation convert to cuMAC data //
      // cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->cellAssoc,
      // cellAssoc, assocSize, cudaMemcpyHostToDevice, strm); in cuMAC we save
      // cellAssoc[assocCellIdx * nUe + ueIdx] = 1; 0 otherwise clear cell
      // association
      if (!cumacMassiveMimoMode) {
        memset(cellGrpPrmsGpu[coor_idx]->cellAssoc, 0,
               sizeof(uint8_t) * nCells * nUes);
        uint16_t *ueList = schdSolGpu[coor_idx]->setSchdUePerCellTTI;
        for (int c = 0; c < nCells; c++) {
          for (int i = 0; i < numUeSchdPerCellTTI; i++) {
            if (ueList[c * numUeSchdPerCellTTI + i] != 65535) {
              cellGrpPrmsGpu[coor_idx]
                  ->cellAssoc[c * nUes + c * numUeSchdPerCellTTI + i] =
                  1; // this is not used for 64TR
            }
          }
        }
      }

      // all UEs' association, can directly copy from Associations. // not used
      // for prb allocation
      // cudaMemcpyAsync(cuMacApi.cellGrpPrmsGpu[coor_idx]->cellAssocActUe,
      // associations.assoc_.cellAssocIndicator.Data(), sizeof(uint8_t) * nCells
      // * nActiveUe, cudaMemcpyDefault, strm);

      /*--------------------  channels  -------*/
      for (uint cellIdx = 0;
           cellIdx < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
           cellIdx++) {
        int cidx_global = cuMacSetupInfo.coordinatedCellGrps[coor_idx][cellIdx];
        int cid = associations.get_cid(cidx_global);

        auto ues_per_cell_for_chn =
            cumacMassiveMimoMode ? numUeForGrpPerCell : numUeSchdPerCellTTI;
        for (int userIdx = 0; userIdx < ues_per_cell_for_chn; userIdx++) {

          uint16_t uidx_global = [&]() -> uint16_t {
            if (cumacMassiveMimoMode) { // 64TR, cumac uses sortedUeList
              if (userIdx < cellGrpPrmsGpu[coor_idx]->nActiveUe) {
                return schdSolGpu[coor_idx]->sortedUeList[cellIdx][userIdx];
              } else {
                return 0xFFFF;
              }
            } else {
              return schdSolGpu[coor_idx] // 4TR, cumac uses ueSection
                  ->setSchdUePerCellTTI[cellIdx * numUeSchdPerCellTTI +
                                        userIdx];
            }
          }();

          if (uidx_global != 65535) {
            int uid = deployment.uids[uidx_global];

            auto U = preBeamformers.get_prebeamformers_U(
                cid, uid); // U for detMat_asim (rx_ant x rx_ant) (subchannel
                           // had Hermitian for srsEstChan for UL)
            auto V = preBeamformers.get_prebeamformers_V(
                cid, uid); // V for prdMat_asim (tx_ant x tx_ant)
            auto sinVal = preBeamformers.get_singular_values(cid, uid);
            auto [tx_ant, rx_ant] = [in_DL, &config]() {
              if (in_DL) {
                return std::make_pair(config.gnb_panel_el(),
                                      config.ue_panel_el());
              } else {
                return std::make_pair(config.ue_panel_el(),
                                      config.gnb_panel_el());
              }
            }();
            if (!cumacMassiveMimoMode) { // not used for 64TR
              cudaMemcpyAsync(cellGrpPrmsGpu[coor_idx]->prdMat_asim +
                                  (cellIdx * numUeSchdPerCellTTI + userIdx) *
                                      nPrbGrp * tx_ant * tx_ant,
                              (cuComplex *)V.Data(),
                              sizeof(cuComplex) * nPrbGrp * tx_ant * tx_ant,
                              cudaMemcpyDefault, stream);
              cudaMemcpyAsync(cellGrpPrmsGpu[coor_idx]->detMat_asim +
                                  (cellIdx * numUeSchdPerCellTTI + userIdx) *
                                      nPrbGrp * rx_ant * rx_ant,
                              (cuComplex *)U.Data(),
                              sizeof(cuComplex) * nPrbGrp * rx_ant * rx_ant,
                              cudaMemcpyDefault, stream);
            }
            if (cumacMassiveMimoMode) {
              cudaMemcpyAsync(cellGrpPrmsGpu[coor_idx]->sinVal +
                                  uidx_global * nPrbGrp * config.ue_panel_el(),
                              sinVal.Data(),
                              sizeof(float) * nPrbGrp * config.ue_panel_el(),
                              cudaMemcpyDefault, stream);
            } else {
              cudaMemcpyAsync(cellGrpPrmsGpu[coor_idx]->sinVal_asim +
                                  (cellIdx * numUeSchdPerCellTTI + userIdx) *
                                      nPrbGrp * config.ue_panel_el(),
                              sinVal.Data(),
                              sizeof(float) * nPrbGrp * config.ue_panel_el(),
                              cudaMemcpyDefault, stream);
            }

            if (!cumacMassiveMimoMode) { // not used for 64TR
              cellGrpUeStatusGpu[coor_idx]
                  ->avgRates[cellIdx * numUeSchdPerCellTTI + userIdx] =
                  in_DL == 1
                      ? std::max(0.01f, l2_buffer.at(uidx_global).dlAvgTput)
                      : std::max(0.01f, l2_buffer.at(uidx_global).ulAvgTput);
            }

            const bool harq_flag =
                in_DL == 1 ? config.dl_harq_enabled : config.ul_harq_enabled;
            if (harq_flag) {
              // Need to fill up allocSolLastTx and prgMsk

              uint32_t searchIndx = [&]() -> uint32_t {
                if (cumacMassiveMimoMode) { // 64TR, cumac sol based on
                                            // global_uidx
                  return schdSolGpu[coor_idx]->sortedUeList[cellIdx][userIdx];
                } else { // 4TR, cumac sol based on cellIdx *
                         // numUeSchdPerCellTTI + userIdx
                  return cellIdx * numUeSchdPerCellTTI + userIdx;
                }
              }();

              if (cuMacSetupInfo.failedHarqStatusMap.find(uidx_global) !=
                  cuMacSetupInfo.failedHarqStatusMap.end()) {
                int16_t startPrgIdx =
                    cuMacSetupInfo.failedHarqStatusMap.at(uidx_global)
                        .allocSol[0];
                int16_t endPrgIdx =
                    cuMacSetupInfo.failedHarqStatusMap.at(uidx_global)
                        .allocSol[1];

                cellGrpUeStatusGpu[coor_idx]->allocSolLastTx[2 * searchIndx] =
                    startPrgIdx;
                cellGrpUeStatusGpu[coor_idx]
                    ->allocSolLastTx[2 * searchIndx + 1] = endPrgIdx;

                for (int i = startPrgIdx; i < endPrgIdx; i++) {
                  cellGrpPrmsGpu[coor_idx]->prgMsk[cellIdx][i] =
                      0; /* unavailable */
                }

                cellGrpUeStatusGpu[coor_idx]->layerSelSolLastTx[searchIndx] =
                    cuMacSetupInfo.failedHarqStatusMap.at(uidx_global).layerSol;
                cellGrpUeStatusGpu[coor_idx]->mcsSelSolLastTx[searchIndx] =
                    cuMacSetupInfo.failedHarqStatusMap.at(uidx_global).mcsSol;
              }
            }
          }
        }
      }

      // reset srsUeMap for clarity
      for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
        cudaMemsetAsync((void *)cellGrpPrmsGpu[coor_idx]->srsUeMap[cellIdx], -1,
                        sizeof(int) * nActiveUe, stream);
      }
      cudaStreamSynchronize(stream);

      // each UE has channels to all cells;
      for (uint cellIdx = 0;
           cellIdx < cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
           cellIdx++) {
        int cidx_global = cuMacSetupInfo.coordinatedCellGrps[coor_idx][cellIdx];
        int cid = associations.get_cid(cidx_global);

        for (uint SecondCellIdx = 0;
             SecondCellIdx <
             cuMacSetupInfo.coordinatedCellGrps[coor_idx].size();
             SecondCellIdx++) {

          auto ues_per_cell_for_chn =
              cumacMassiveMimoMode ? numUeForGrpPerCell : numUeSchdPerCellTTI;
          for (int userIdx = 0; userIdx < ues_per_cell_for_chn; userIdx++) {

            auto uidx_in_cell_grp =
                SecondCellIdx * ues_per_cell_for_chn + userIdx;

            uint16_t uidx_global = [&]() -> uint16_t {
              if (cumacMassiveMimoMode) { // 64TR, cumac uses sortedUeList
                if (userIdx < cellGrpPrmsGpu[coor_idx]->nActiveUe) {
                  return schdSolGpu[coor_idx]
                      ->sortedUeList[SecondCellIdx][userIdx];
                } else {
                  return 0xFFFF;
                }
              } else {
                return schdSolGpu[coor_idx] // 4TR, cumac uses ueSection
                    ->setSchdUePerCellTTI[SecondCellIdx * numUeSchdPerCellTTI +
                                          userIdx];
              }
            }();

            if (uidx_global != 0xFFFF) {
              int uid = deployment.uids[uidx_global];

              auto chn = channels.get_subchannel(cid, uid, in_DL);

              // to be compatible with both 64TR and 4TR cuMAC
              // for 64TR, it's using srsUeMap;
              // for 4TR, it's filling zeros if no channel
              if (config.MAC_CSI == aerialsim::Config::CSI_enum::CFR ||
                  channels.is_from_srs_channel(cid, uid)) {
                cellGrpPrmsGpu[coor_idx]->srsUeMap[cellIdx][uidx_global] =
                    uidx_in_cell_grp;
              } else {
                cellGrpPrmsGpu[coor_idx]->srsUeMap[cellIdx][uidx_global] = -1;
              }

              cudaMemcpyAsync(cellGrpPrmsGpu[coor_idx]->srsEstChan[cellIdx] +
                                  uidx_in_cell_grp * nPrbGrp *
                                      config.gnb_panel_el() *
                                      config.ue_panel_el(),
                              (cuComplex *)chn.Data(),
                              sizeof(cuComplex) * nPrbGrp *
                                  config.gnb_panel_el() * config.ue_panel_el(),
                              cudaMemcpyDefault, stream);
            }
          }
        }
      }
    }
  }

  void resetCumacULHarqData(const cuMacSetupInfo_t &cuMacSetupInfo) {
    const auto stream = cuMacSetupInfo.strm;
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
    int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

    for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

      const bool cumacMassiveMimoMode =
          (cellGrpPrmsGpu[coor_idx]->nBsAnt == 64);
      uint16_t nUe = cumacMassiveMimoMode ? cellGrpPrmsGpu[coor_idx]->nActiveUe
                                          : cellGrpPrmsGpu[coor_idx]->nUe;

      uint16_t nCell = cellGrpPrmsGpu[coor_idx]->nCell;
      uint16_t nPrbGrp = cellGrpPrmsGpu[coor_idx]->nPrbGrp;
#ifdef DEBUG_BE_DETAIL
      printf("\nresetCumacULHarqData nUe = %u nCell = %u nPrbGrp = %u\n", nUe,
             nCell, nPrbGrp);
#endif
      // allocate allocSolLastTx for reTX UEs
      uint32_t allocSolLastTxSize = 2 * sizeof(int16_t) * nUe;
      cudaMemsetAsync((void *)cellGrpUeStatusGpu[coor_idx]->allocSolLastTx, -1,
                      allocSolLastTxSize, stream); /* Init */

      // allocate prgMsk and initialize
      uint32_t prgMskPrgSize = sizeof(uint8_t) * nPrbGrp;

      for (int cellIdx = 0; cellIdx < nCell; cellIdx++) {
        cudaMemsetAsync(
            (void *)cellGrpPrmsGpu[coor_idx]->prgMsk[cellIdx], 1, prgMskPrgSize,
            stream); /* Init : making all PRG index as available = 1 */
      }

      // allocate layerSelSolLastTx for reTX UEs
      uint32_t layerSelSolLastTx = sizeof(uint8_t) * nUe;
      cudaMemsetAsync((void *)cellGrpUeStatusGpu[coor_idx]->layerSelSolLastTx,
                      0xFF, layerSelSolLastTx, stream); /* Init */

      // allocate mcsSelSolLastTx for reTX UEs
      uint32_t mcsSelSolLastTxSize = 2 * sizeof(int16_t) * nUe;
      cudaMemsetAsync((void *)cellGrpUeStatusGpu[coor_idx]->mcsSelSolLastTx, -1,
                      mcsSelSolLastTxSize, stream); /* Init */
    }

    cudaStreamSynchronize(stream);
  }

  ~cuMacAllAPIs() {
    for (int i = 0; i < cellGrpUeStatusGpu.size(); i++) {
      cudaFree(cellGrpUeStatusGpu[i]->avgRatesActUe);
      cudaFree(cellGrpUeStatusGpu[i]->avgRates);
      cudaFree(cellGrpUeStatusGpu[i]->tbErrLast);
      cudaFree(cellGrpUeStatusGpu[i]->newDataActUe);
      cudaFree(cellGrpUeStatusGpu[i]->allocSolLastTx);
      cudaFree(cellGrpUeStatusGpu[i]->layerSelSolLastTx);
      cudaFree(cellGrpUeStatusGpu[i]->mcsSelSolLastTx);
      cudaFree(schdSolGpu[i]->allocSol);
      cudaFree(schdSolGpu[i]->mcsSelSol);
      cudaFree(schdSolGpu[i]->layerSelSol);
      cudaFree(schdSolGpu[i]->setSchdUePerCellTTI);
      cudaFree(schdSolGpu[i]->muGrpList);
      cudaFree(cellGrpPrmsGpu[i]->estH_fr);
      cudaFree(cellGrpPrmsGpu[i]->cellId);
      cudaFree(cellGrpPrmsGpu[i]->cellAssoc);
      cudaFree(cellGrpPrmsGpu[i]->cellAssocActUe);
      // cudaFree(cellGrpPrmsGpu[i]->postEqSinr);
      cudaFree(cellGrpPrmsGpu[i]->estH_fr);
      cudaFree(cellGrpPrmsGpu[i]->estH_fr_actUe);
      cudaFree(cellGrpPrmsGpu[i]->prdMat);
      cudaFree(cellGrpPrmsGpu[i]->estH_fr_perUeBuffer);
      for (int c = 0; c < cuMacInitInfo_.maxCoorCells; c++) {
        cudaFree(cellGrpPrmsGpu[i]->srsEstChan[c]);
        if (cellGrpPrmsGpu[i]->prgMsk != nullptr) {
          cudaFree(cellGrpPrmsGpu[i]->prgMsk[c]);
        }
      }
      cudaFree(cellGrpPrmsGpu[i]->srsEstChan);
      cudaFree(cellGrpPrmsGpu[i]->prgMsk);
      cudaFree(cellGrpPrmsGpu[i]->sinVal_asim);
      cudaFree(cellGrpPrmsGpu[i]->prdMat_asim);
      cudaFree(cellGrpPrmsGpu[i]->detMat_asim);

      cudaFree(schdSolGpu[i]->pfMetricArr);
      cudaFree(schdSolGpu[i]->pfIdArr);

      // destroy API structures /////////////////////////////////
      delete cellGrpUeStatusGpu[i];
      delete schdSolGpu[i];
      delete cellGrpPrmsGpu[i];
    }
  }
};

ASIM_EXPORT void layersAdapter(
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
    const bool is_DL);

ASIM_EXPORT void prbAllocAdapter(
    aerialsim::Schedule<int> &schedule, const cuMacAllAPIs &cumacAllApis,
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment);

ASIM_EXPORT void mcsAdapter(
    aerialsim::Mcss<int, aerialsim::McssValueType> &mcss,
    const aerialsim::Schedule<int> &schedule, const cuMacAllAPIs &cumacAllApis,
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::DeploymentInformation<aerialsim::cidType,
                                           aerialsim::uidType> &deployment);

ASIM_EXPORT void beamformerAdapter(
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
    const cudaStream_t &stream);

ASIM_EXPORT void dump_cumac_tv(const std::string TV_name,
                               const cuMacAllAPIs &cumacAllApis);

ASIM_EXPORT void display_mac_results(
    const int slot,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::Schedule<int> &schedule,
    const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                            aerialsim::LayersValueType> &layers,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports,
    const aerialsim::Mcss<int, aerialsim::McssValueType> &mcss);
} // namespace cumacScheduler
