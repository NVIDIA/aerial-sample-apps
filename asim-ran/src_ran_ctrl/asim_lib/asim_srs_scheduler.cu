// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "asim_srs_scheduler.hpp"

namespace cumacSrsScheduler {

srsSchedulerApi::srsSchedulerApi(
    const srsSchedulerInitInfo_t srsSchedulerInitInfo)
    : srsSchedulerInitInfo_(srsSchedulerInitInfo) {

  const uint32_t maxTotalCellsSupported =
      srsSchedulerInitInfo.maxTotalCellsSupported;
  const uint32_t maxTotalUsersSupported =
      srsSchedulerInitInfo.maxTotalUsersSupported;

  // allocate memory for cumacSrsCellGrpUeStatus
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsTxPwrMax,
                    sizeof(decltype(*srsCellGrpUeStatus.srsTxPwrMax)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsCellGrpUeStatus.newDataActUe,
                    sizeof(decltype(*srsCellGrpUeStatus.newDataActUe)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsLastTxCounter,
                    sizeof(decltype(*srsCellGrpUeStatus.srsLastTxCounter)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsNumAntPorts,
                    sizeof(decltype(*srsCellGrpUeStatus.srsNumAntPorts)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsResourceType,
                    sizeof(decltype(*srsCellGrpUeStatus.srsResourceType)) *
                        maxTotalUsersSupported);
  for (int ueIdx = 0; ueIdx < maxTotalUsersSupported; ueIdx++) {
    srsCellGrpUeStatus.srsLastTxCounter[ueIdx] = 0;
  }
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsWbSnr,
                    sizeof(decltype(*srsCellGrpUeStatus.srsWbSnr)) *
                        maxTotalUsersSupported);
  for (int ueIdx = 0; ueIdx < maxTotalUsersSupported; ueIdx++) {
    srsCellGrpUeStatus.srsWbSnr[ueIdx] = -100.0;
  }
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsWbSnrThreshold,
                    sizeof(decltype(*srsCellGrpUeStatus.srsWbSnrThreshold)) *
                        maxTotalUsersSupported);
  cudaMallocManaged(
      (void **)&srsCellGrpUeStatus.srsWidebandSignalEnergy,
      sizeof(decltype(*srsCellGrpUeStatus.srsWidebandSignalEnergy)) *
          maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsPwr0,
                    sizeof(decltype(*srsCellGrpUeStatus.srsPwr0)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsCellGrpUeStatus.srsPwrAlpha,
                    sizeof(decltype(*srsCellGrpUeStatus.srsPwrAlpha)) *
                        maxTotalUsersSupported);
  cudaMallocManaged(
      (void **)&srsCellGrpUeStatus.srsTpcAccumulationFlag,
      sizeof(decltype(*srsCellGrpUeStatus.srsTpcAccumulationFlag)) *
          maxTotalUsersSupported);
  cudaMallocManaged(
      (void **)&srsCellGrpUeStatus.srsPowerControlAdjustmentState,
      sizeof(decltype(*srsCellGrpUeStatus.srsPowerControlAdjustmentState)) *
          maxTotalUsersSupported);
  cudaMallocManaged(
      (void **)&srsCellGrpUeStatus.srsPowerHeadroomReport,
      sizeof(decltype(*srsCellGrpUeStatus.srsPowerHeadroomReport)) *
          maxTotalUsersSupported);

  // allocate memory for cumacSrsCellGrpPrms
  cudaMallocManaged((void **)&srsCellGrpPrms.cellId,
                    sizeof(decltype(*srsCellGrpPrms.cellId)) *
                        maxTotalCellsSupported);
  cudaMallocManaged((void **)&srsCellGrpPrms.cellAssocActUe,
                    sizeof(decltype(*srsCellGrpPrms.cellAssocActUe)) *
                        maxTotalUsersSupported * maxTotalCellsSupported);

  // allocate memory for cumacSrsSchdSol
  cudaMallocManaged((void **)&srsSchdSol.nSrsScheduledUePerCell,
                    sizeof(decltype(*srsSchdSol.nSrsScheduledUePerCell)) *
                        maxTotalCellsSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsTxUe,
                    sizeof(decltype(*srsSchdSol.srsTxUe)) *
                        maxTotalUsersSupported * maxTotalCellsSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsRxCell,
                    sizeof(decltype(*srsSchdSol.srsRxCell)) *
                        maxTotalUsersSupported);

  // allocate memory for cumacSrsSchdSol
  cudaMallocManaged((void **)&srsSchdSol.srsNumSymb,
                    sizeof(decltype(*srsSchdSol.srsNumSymb)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsTimeStart,
                    sizeof(decltype(*srsSchdSol.srsTimeStart)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsNumRep,
                    sizeof(decltype(*srsSchdSol.srsNumRep)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsConfigIndex,
                    sizeof(decltype(*srsSchdSol.srsConfigIndex)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsBwIndex,
                    sizeof(decltype(*srsSchdSol.srsBwIndex)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsCombSize,
                    sizeof(decltype(*srsSchdSol.srsCombSize)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsCombOffset,
                    sizeof(decltype(*srsSchdSol.srsCombOffset)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsFreqStart,
                    sizeof(decltype(*srsSchdSol.srsFreqStart)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsFreqShift,
                    sizeof(decltype(*srsSchdSol.srsFreqShift)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsFreqHopping,
                    sizeof(decltype(*srsSchdSol.srsFreqHopping)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsSequenceId,
                    sizeof(decltype(*srsSchdSol.srsSequenceId)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsGroupOrSequenceHopping,
                    sizeof(decltype(*srsSchdSol.srsGroupOrSequenceHopping)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsCyclicShift,
                    sizeof(decltype(*srsSchdSol.srsCyclicShift)) *
                        maxTotalUsersSupported);
  cudaMallocManaged((void **)&srsSchdSol.srsTxPwr,
                    sizeof(decltype(*srsSchdSol.srsTxPwr)) *
                        maxTotalUsersSupported);
}

srsSchedulerApi::~srsSchedulerApi() {
  cudaFree(srsCellGrpUeStatus.srsTxPwrMax);
  cudaFree(srsCellGrpUeStatus.newDataActUe);
  cudaFree(srsCellGrpUeStatus.srsLastTxCounter);
  cudaFree(srsCellGrpUeStatus.srsNumAntPorts);
  cudaFree(srsCellGrpUeStatus.srsResourceType);
  cudaFree(srsCellGrpUeStatus.srsWbSnr);
  cudaFree(srsCellGrpUeStatus.srsWbSnrThreshold);
  cudaFree(srsCellGrpUeStatus.srsWidebandSignalEnergy);
  cudaFree(srsCellGrpUeStatus.srsPwr0);
  cudaFree(srsCellGrpUeStatus.srsPwrAlpha);
  cudaFree(srsCellGrpUeStatus.srsTpcAccumulationFlag);
  cudaFree(srsCellGrpUeStatus.srsPowerControlAdjustmentState);
  cudaFree(srsCellGrpUeStatus.srsPowerHeadroomReport);

  cudaFree(srsCellGrpPrms.cellId);
  cudaFree(srsCellGrpPrms.cellAssocActUe);

  cudaFree(srsSchdSol.nSrsScheduledUePerCell);
  cudaFree(srsSchdSol.srsTxUe);
  cudaFree(srsSchdSol.srsRxCell);

  cudaFree(srsSchdSol.srsNumSymb);
  cudaFree(srsSchdSol.srsTimeStart);
  cudaFree(srsSchdSol.srsNumRep);
  cudaFree(srsSchdSol.srsConfigIndex);
  cudaFree(srsSchdSol.srsBwIndex);
  cudaFree(srsSchdSol.srsCombSize);
  cudaFree(srsSchdSol.srsCombOffset);
  cudaFree(srsSchdSol.srsFreqStart);
  cudaFree(srsSchdSol.srsFreqShift);
  cudaFree(srsSchdSol.srsFreqHopping);
  cudaFree(srsSchdSol.srsSequenceId);
  cudaFree(srsSchdSol.srsGroupOrSequenceHopping);
  cudaFree(srsSchdSol.srsCyclicShift);
  cudaFree(srsSchdSol.srsTxPwr);
}

void srsScheduler::setupSrsScheduler(
    const aerialsim::Config &config, srsSchedulerApi &srsApi,
    const srsSchedulerSetupInfo_t &srsSchedulerSetupInfo) {
  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations = srsSchedulerSetupInfo.associations;
  const cumacScheduler::cuMacAllAPIs *cumacAllApis =
      srsSchedulerSetupInfo.cumacAllApis;
  const cudaStream_t strm = srsSchedulerSetupInfo.strm;

  // update srsApi.srsCellGrpPrms
  auto nActiveUe = associations.get_nTotalUsers();
  srsApi.srsCellGrpPrms.nMaxActUePerCell =
      srsSchedulerSetupInfo.nMaxActUePerCell;
  srsApi.srsCellGrpPrms.nActiveUe = nActiveUe;
  srsApi.srsCellGrpPrms.nCell = srsSchedulerSetupInfo.coordinatedCells.size();
  // only 4 symbols for SRS when massive MIMO
  //(Up to 16 UEs. Save memory and reduce EMSolver stress)
  srsApi.srsCellGrpPrms.nSymbsPerSlot =
      (config.gnb_panel_el() == 64) ? 4 : config.symbols;
  srsApi.srsCellGrpPrms.nBsAnt = config.gnb_panel_el();
  srsApi.srsCellGrpPrms.srsSchedulingSel =
      0; // 0-Round-robin scheduling; 1-more advanced scheduling only valid or
         // 64TR

  for (int c = 0; c < srsSchedulerSetupInfo.coordinatedCells.size(); c++) {
    srsApi.srsCellGrpPrms.cellId[c] =
        c; // cidxs for coordinated cells, need 0-based index
    auto cell_id_global = srsSchedulerSetupInfo.coordinatedCells[c];
    auto tRow =
        matx::slice<1>(associations.assoc_.cellAssocIndicator,
                       {cell_id_global, 0}, {matx::matxDropDim, matx::matxEnd});
    cudaMemcpyAsync(srsApi.srsCellGrpPrms.cellAssocActUe + (c * nActiveUe),
                    tRow.Data(), sizeof(uint8_t) * nActiveUe, cudaMemcpyDefault,
                    strm);
  }

  // update srsApi.srsCellGrpUeStatus
  for (int ueIdx = 0; ueIdx < associations.get_nTotalUsers(); ueIdx++) {
    srsApi.srsCellGrpUeStatus.srsTxPwrMax[ueIdx] =
        1.0; // not used, power is injected at channel emulator
    srsApi.srsCellGrpUeStatus.srsNumAntPorts[ueIdx] = config.ue_panel_el();
    srsApi.srsCellGrpUeStatus.srsResourceType[ueIdx] = 0; // aperiodic
  }

  // launch
  LOG(DEBUG) << "Setup SRS Scheduler";
  constexpr int coorCellGrpIdx =
      0; // Assuming all cells are coordiated in each DU.
  srsApi.srsScheduler->setup(&srsApi.srsCellGrpUeStatus, &srsApi.srsCellGrpPrms,
                             cumacAllApis->schdSolGpu[coorCellGrpIdx],
                             &srsApi.srsSchdSol, strm);

  cudaStreamSynchronize(strm);

  // debug
  LOG(DEBUG) << "nMaxActUePerCell: " << srsApi.srsCellGrpPrms.nMaxActUePerCell
             << ", nActiveUe: " << srsApi.srsCellGrpPrms.nActiveUe
             << ", nCells: " << srsApi.srsCellGrpPrms.nCell;
  for (int c = 0; c < srsApi.srsCellGrpPrms.nCell; c++) {
    for (int u = 0; u < srsApi.srsCellGrpPrms.nActiveUe; u++) {
      LOG(DEBUG)
          << "cellIdx: " << c << ". ueIdx: " << u << ", cellAssocActUe: "
          << static_cast<int>(
                 srsApi.srsCellGrpPrms
                     .cellAssocActUe[c * srsApi.srsCellGrpPrms.nActiveUe + u]);
    }
  }
}

void srsScheduler::runSrsScheduler(
    srsSchedulerApi &srsApi, const srsSchedulerRunInfo_t &srsSchedulerRunInfo) {

  const cudaStream_t strm = srsSchedulerRunInfo.strm;

  LOG(DEBUG) << "Run SRS Scheduler";
  srsApi.srsScheduler->run(strm);

  cudaStreamSynchronize(strm);
}
} // namespace cumacSrsScheduler