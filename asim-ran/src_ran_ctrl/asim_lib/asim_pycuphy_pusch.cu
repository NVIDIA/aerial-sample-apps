// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "asim.hpp"
#include "logger.hpp"
#include "yaml.hpp"
#include "asim_common_utils.hpp"
#include "asim_pycuphy_pusch.hpp"
#include "pycuphy_util.hpp"

namespace asim_cuphy {
PycuphyPuschPipeline::PycuphyPuschPipeline(
    const cudaStream_t &puschCudaStream, const std::vector<int> &phyCellId,
    uint16_t nRxAnt, PuschPycuchyChEstParams &puschPycuchyChEstParams)
    : m_puschCudaStream(puschCudaStream), m_LinearAlloc(200000000) {
  LOG(DEBUG) << "!!! PycuphyPuschPipeline constructor called !!!";
  getPuschChestParams(puschPycuchyChEstParams);
  // Debug print
  displayPuschChestParams(puschPycuchyChEstParams);
  initPuschStatParams(puschPycuchyChEstParams);
  m_puschStatPrms.nMaxCells = phyCellId.size();
  m_puschStatPrms.nMaxCellsPerSlot = phyCellId.size();
  m_cellStatPrmVec.resize(m_puschStatPrms.nMaxCells);
  m_puschCellStatPrmVec.resize(m_puschStatPrms.nMaxCells);
  for (uint32_t cellIdx = 0; cellIdx < m_puschStatPrms.nMaxCells; cellIdx++) {
    m_cellStatPrmVec[cellIdx].phyCellId = phyCellId[cellIdx];
    m_cellStatPrmVec[cellIdx].nRxAnt = nRxAnt;
    m_cellStatPrmVec[cellIdx].nRxAntSrs = 0;
    m_cellStatPrmVec[cellIdx].nTxAnt = 4;
    m_cellStatPrmVec[cellIdx].nPrbUlBwp = 273;
    m_cellStatPrmVec[cellIdx].nPrbDlBwp = 273;
    m_cellStatPrmVec[cellIdx].mu = 1;

    m_puschCellStatPrmVec[cellIdx].nCsirsPorts = 4;
    m_puschCellStatPrmVec[cellIdx].N1 = 2;
    m_puschCellStatPrmVec[cellIdx].N2 = 1;
    m_puschCellStatPrmVec[cellIdx].csiReportingBand = 0;
    m_puschCellStatPrmVec[cellIdx].codebookType = 0;
    m_puschCellStatPrmVec[cellIdx].codebookMode = 1;
    m_puschCellStatPrmVec[cellIdx].isCqi = 0;
    m_puschCellStatPrmVec[cellIdx].isLi = 0;

    // FAPIv3 method for computing CSI-P2 size:
    m_puschCellStatPrmVec[cellIdx].nCsi2Maps =
        0; // number of maps used to compute CSI-P2 size
    m_puschCellStatPrmVec[cellIdx].pCsi2MapBuffer =
        nullptr; // pointer to GPU buffer containing all CSI-P2 maps
    m_puschCellStatPrmVec[cellIdx].pCsi2MapPrm =
        nullptr; // pointer to GPU buffer contaiing CSI-P2 map paramaters

    m_cellStatPrmVec[cellIdx].pPuschCellStatPrms =
        &m_puschCellStatPrmVec[cellIdx];
    m_cellStatPrmVec[cellIdx].pPucchCellStatPrms = nullptr;
  }
  m_puschStatPrms.pCellStatPrms = m_cellStatPrmVec.data();

  m_dbgPrm.pOutFileName = nullptr;
  m_dbgPrm.descrmOn = 1;
  m_dbgPrm.enableApiLogging = 0;
  m_dbgPrm.forcedNumCsi2Bits = 0;
  m_puschStatPrms.pDbg = &m_dbgPrm;
  m_puschStatPrms.nMaxLdpcHetConfigs = 64;

  CUDA_CHECK_EXCEPTION(cudaEventCreate(&m_subSlotCompletedEvent));
  CUDA_CHECK_EXCEPTION(cudaEventCreate(&m_waitCompletedSubSlotEvent));
  CUDA_CHECK_EXCEPTION(cudaEventCreate(&m_waitCompletedFullSlotEvent));
  m_puschStatPrms.subSlotCompletedEvent = m_subSlotCompletedEvent;
  m_puschStatPrms.waitCompletedSubSlotEvent = m_waitCompletedSubSlotEvent;
  m_puschStatPrms.waitCompletedFullSlotEvent = m_waitCompletedFullSlotEvent;

  std::vector<uint32_t> symStats(OFDM_SYMBOLS_PER_SLOT, SYM_RX_DONE);
  m_bSymRxStatus = cuphy::buffer<uint32_t, cuphy::device_alloc>(symStats);
  m_puschStatPrms.pSymRxStatus =
      static_cast<uint32_t const *>(m_bSymRxStatus.addr());

  m_pycuphyPpuschParams.setStatPrms(m_puschStatPrms);
  // m_pycuphyPpuschParams.printStatPrms();

  m_bHarqBufferPtrs =
      cuphy::buffer<uint8_t *, cuphy::pinned_alloc>(MAX_N_TBS_SUPPORTED);
}

PycuphyPuschPipeline::~PycuphyPuschPipeline() {
  LOG(DEBUG) << "!!! PycuphyPuschPipeline destructor called !!!";
  cleanup();
}

void PycuphyPuschPipeline::cleanup() {
  MATX_NVTX_START("cleanup", matx::MATX_NVTX_LOG_USER);
  for (int ue_group_id = 0; ue_group_id < m_UeGrpPrms.size(); ue_group_id++) {
    cuphyPuschUeGrpPrm_t &uegrp = m_UeGrpPrms[ue_group_id];
    if (uegrp.pDmrsDynPrm != nullptr) {
      // LOG(DEBUG) << "Freeing cuphyPuschDmrsPrm_t for ue_group_id " <<
      // ue_group_id;
      delete uegrp.pDmrsDynPrm;
      uegrp.pDmrsDynPrm = nullptr;
    }
    if (uegrp.pUePrmIdxs) {
      // LOG(DEBUG) << "Freeing pUePrmIdxs for ue_group_id "
      //         << ue_group_id << " and nUes " <<
      //         m_UeGrpPrms[ue_group_id].nUes;
      delete[] uegrp.pUePrmIdxs;
      uegrp.pUePrmIdxs = nullptr;
    }
  }
}

void PycuphyPuschPipeline::debugDump(uint32_t slot) {
  std::string dumpFileName = fmt::format("PyAerialChEst_{}.h5", slot);
  H5DebugDump debugDump(dumpFileName);
  m_pycuphyPuschChnlEst->debugDump(debugDump, m_UeGrpPrms.size(),
                                   m_puschCudaStream);
  m_pycuphyNoiseIntfEst->debugDump(debugDump, m_puschCudaStream);
  m_pycuPhyRsrpEst->debugDump(debugDump, m_puschCudaStream);
}

// Setup dyn params Phase 1
void PycuphyPuschPipeline::setupPyAerialPuschDynParamsPhase1(
    const aerialsim::Config &config, const getCuphyPdschApi &asimPdschApi,
    const std::vector<cuphyPuschDmrsPrm_t> &dmrsPrmVec) {
  MATX_NVTX_START("setupPyAerialPuschDynParamsPhase1",
                  matx::MATX_NVTX_LOG_USER);
  m_puschDynPrms.phase1Stream = m_puschCudaStream;
  m_puschDynPrms.phase2Stream = m_puschCudaStream;
  m_puschDynPrms.setupPhase = PUSCH_SETUP_PHASE_1;
  m_puschDynPrms.procModeBmsk = 0;
  m_puschDynPrms.waitTimeOutPreEarlyHarqUs = 0;  // in us NOT USED in AODT
  m_puschDynPrms.waitTimeOutPostEarlyHarqUs = 0; // in us NOT USED in AODT

  int nCells = asimPdschApi.nCells;
  m_CellPrms.resize(nCells);
  for (int cell_id = 0; cell_id < nCells; cell_id++) {
    m_CellPrms[cell_id].cellPrmStatIdx = cell_id;
    m_CellPrms[cell_id].cellPrmDynIdx = cell_id;
    m_CellPrms[cell_id].slotNum = 0;
  }

  uint16_t nUeGrps = asimPdschApi.ueGrpPara.size();
  m_UeGrpPrms.resize(nUeGrps);
  for (int ue_group_id = 0; ue_group_id < nUeGrps; ue_group_id++) {
    auto ue_grp_params = asimPdschApi.ueGrpPara[ue_group_id];
    int cellPrmIdx = ue_grp_params.cellPrmIdx;
    m_UeGrpPrms[ue_group_id].pCellPrm = &m_CellPrms[cellPrmIdx];
    m_UeGrpPrms[ue_group_id].pDmrsDynPrm = new cuphyPuschDmrsPrm_t;
    // LOG(DEBUG) << "Allocating cuphyPuschDmrsPrm_t for ue_group_id " <<
    // ue_group_id;
    m_UeGrpPrms[ue_group_id].pDmrsDynPrm->dmrsAddlnPos =
        dmrsPrmVec[ue_group_id].dmrsAddlnPos;
    m_UeGrpPrms[ue_group_id].pDmrsDynPrm->dmrsMaxLen =
        dmrsPrmVec[ue_group_id].dmrsMaxLen;
    m_UeGrpPrms[ue_group_id].pDmrsDynPrm->nDmrsCdmGrpsNoData =
        dmrsPrmVec[ue_group_id].nDmrsCdmGrpsNoData;
    // cuPHY keeps PUSCH DMRS scrambling per UE group, so take it from the
    // group's first UE; in our setup all UEs in a cell carry the same one.
    m_UeGrpPrms[ue_group_id].pDmrsDynPrm->dmrsScrmId =
        asimPdschApi.uePara[ue_grp_params.uePrmIdxs[0]].dlDmrsScramblingId;

    LOG(DEBUG)
        << "ue_group_id " << ue_group_id << " dmrsAddlnPos "
        << static_cast<int>(m_UeGrpPrms[ue_group_id].pDmrsDynPrm->dmrsAddlnPos)
        << " dmrsMaxLen "
        << static_cast<int>(m_UeGrpPrms[ue_group_id].pDmrsDynPrm->dmrsMaxLen)
        << " nDmrsCdmGrpsNoData "
        << static_cast<int>(
               m_UeGrpPrms[ue_group_id].pDmrsDynPrm->nDmrsCdmGrpsNoData);

    m_UeGrpPrms[ue_group_id].startPrb = ue_grp_params.startPrb;
    m_UeGrpPrms[ue_group_id].nPrb = ue_grp_params.nPrb;
    m_UeGrpPrms[ue_group_id].prgSize = ue_grp_params.prgSize;

    m_UeGrpPrms[ue_group_id].nUplinkStreams = 0; // init
    m_UeGrpPrms[ue_group_id].puschStartSym = ue_grp_params.pdschStartSym;
    m_UeGrpPrms[ue_group_id].nPuschSym = ue_grp_params.nPdschSym;
    m_UeGrpPrms[ue_group_id].dmrsSymLocBmsk = ue_grp_params.dmrsSymLocBmsk;
    m_UeGrpPrms[ue_group_id].rssiSymLocBmsk =
        ue_grp_params.dmrsSymLocBmsk; // Using the same bit mask??

    m_UeGrpPrms[ue_group_id].nUes = ue_grp_params.uePrmIdxs.size();
    m_UeGrpPrms[ue_group_id].pUePrmIdxs =
        new uint16_t[m_UeGrpPrms[ue_group_id].nUes];
    // LOG(DEBUG) << "Allocating pUePrmIdxs for ue_group_id "
    //             << ue_group_id << " and nUes " <<
    //             m_UeGrpPrms[ue_group_id].nUes;
    for (int idx = 0; idx < m_UeGrpPrms[ue_group_id].nUes; idx++) {
      m_UeGrpPrms[ue_group_id].pUePrmIdxs[idx] = ue_grp_params.uePrmIdxs[idx];
    }
  }

  uint16_t nUes = asimPdschApi.uePara.size();
  m_UePrms.resize(nUes);
  for (uint16_t ue_id = 0; ue_id < nUes; ue_id++) {
    auto ue_params = asimPdschApi.uePara[ue_id];
    auto cw_params = asimPdschApi.cwPara[ue_id];

    m_UePrms[ue_id].pduBitmap = 1;
    m_UePrms[ue_id].pUeGrpPrm = &m_UeGrpPrms[ue_params.ueGrpPrmIdx];
    m_UePrms[ue_id].ueGrpIdx = ue_params.ueGrpPrmIdx;

    m_UePrms[ue_id].enableTfPrcd = 0;
    m_UePrms[ue_id].puschIdentity =
        ue_params.rnti
        << 15 + (m_UePrms[ue_id]
                     .pUeGrpPrm->pCellPrm
                     ->cellPrmDynIdx); // 38.211 section 6.3.1.1 Scrambling
    // LOG(DEBUG) << "cell id " <<
    // m_UePrms[ue_id].pUeGrpPrm->pCellPrm->cellPrmDynIdx
    //             <<" rnti " << ue_params.rnti
    //             <<" puschIdentity " << m_UePrms[ue_id].puschIdentity;
    m_UePrms[ue_id].groupOrSequenceHopping = 0;
    m_UePrms[ue_id].N_symb_slot = 14;
    m_UePrms[ue_id].N_slot_frame = 20;
    m_UePrms[ue_id].lowPaprGroupNumber = 0;
    m_UePrms[ue_id].lowPaprSequenceNumber = 0;

    m_UePrms[ue_id].scid = ue_params.scid;
    ;
    m_UePrms[ue_id].dmrsPortBmsk = ue_params.dmrsPortBmsk;
    ;

    m_UePrms[ue_id].mcsTableIndex = cw_params.mcsTableIndex;
    m_UePrms[ue_id].mcsIndex = cw_params.mcsIndex;

    m_UePrms[ue_id].targetCodeRate = cw_params.targetCodeRate;
    m_UePrms[ue_id].qamModOrder = cw_params.qamModOrder;
    m_UePrms[ue_id].TBSize = cw_params.tbSize;

    m_UePrms[ue_id].rv = 0; // To be updated later in HARQ handling
    m_UePrms[ue_id].rnti = ue_params.rnti;
    m_UePrms[ue_id].dataScramId = ue_params.dataScramId;
    m_UePrms[ue_id].nUeLayers = ue_params.nUeLayers;
    m_UePrms[ue_id].ndi = 1;           // To be updated later in HARQ handling
    m_UePrms[ue_id].harqProcessId = 0; // To be updated later in HARQ handling

    m_UePrms[ue_id].i_lbrm = 1;
    m_UePrms[ue_id].maxLayers = 8;
    m_UePrms[ue_id].maxQm = 8;
    m_UePrms[ue_id].n_PRB_LBRM = 273;

    m_UePrms[ue_id].pUciPrms = nullptr;
    m_UePrms[ue_id].debug_d_derateCbsIndices = nullptr;

    if (config.gnb_panel_el() == 4) { // 4T4R, full streams are applied for L1
      m_UeGrpPrms[ue_params.ueGrpPrmIdx].nUplinkStreams = 4;
    } else if (config.gnb_panel_el() ==
               64) { // 64T64R, after BF, # streams == # layers for L1
      m_UeGrpPrms[ue_params.ueGrpPrmIdx].nUplinkStreams +=
          m_UePrms[ue_id].nUeLayers;
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "Error: L1 nUplinkStreams not defined for gNb ant == " +
          std::to_string(config.gnb_panel_el()) +
          ". This will be related to BF strategy. \n");
    }
  }

  m_cellGrpDynParams.nCells = nCells;
  m_cellGrpDynParams.pCellPrms = m_CellPrms.data();
  m_cellGrpDynParams.nUeGrps = nUeGrps;
  m_cellGrpDynParams.pUeGrpPrms = m_UeGrpPrms.data();
  m_cellGrpDynParams.nUes = nUes;
  m_cellGrpDynParams.pUePrms = m_UePrms.data();

  m_puschDynPrms.pCellGrpDynPrm = &m_cellGrpDynParams;

  // pDataOut
  m_puschDataOut.h_harqBufferSizeInBytes =
      m_puschDataOutBuffers.harqBufferSizeInBytes.addr();
  m_puschDataOut.isEarlyHarqPresent = 0;
  m_puschDataOut.isFrontLoadedDmrsPresent = 0;
  m_puschDataOut.isEarlyHarqPresentCellMask = 0;

  /// PUSCH processing results
  m_puschDataOut.pDataRx = nullptr;
  m_puschDataOut.pCbCrcs = m_puschDataOutBuffers.bCbCrcs.addr();
  m_puschDataOut.pTbCrcs = m_puschDataOutBuffers.bTbCrcs.addr();
  m_puschDataOut.pTbPayloads = m_puschDataOutBuffers.bTbPayloads.addr();

  /// UCI processing results
  m_puschDataOut.pUciPayloads = nullptr;
  m_puschDataOut.pUciCrcFlags = nullptr;
  m_puschDataOut.pNumCsi2Bits = nullptr;

  m_puschDataOut.pStartOffsetsCbCrc =
      m_puschDataOutBuffers.bStartOffsetsCbCrc.addr();
  m_puschDataOut.pStartOffsetsTbCrc =
      m_puschDataOutBuffers.bStartOffsetsTbCrc.addr();
  m_puschDataOut.pStartOffsetsTbPayload =
      m_puschDataOutBuffers.bStartOffsetsTbPayload.addr();
  m_puschDataOut.pUciOnPuschOutOffsets = nullptr;

  m_puschDataOut.pTaEsts = m_puschDataOutBuffers.bTaEsts.addr();
  m_puschDataOut.pRssi = m_puschDataOutBuffers.bRssi.addr();
  m_puschDataOut.pRsrp = m_puschDataOutBuffers.bRsrp.addr();
  m_puschDataOut.pNoiseVarPreEq = m_puschDataOutBuffers.bNoiseVarPreEq.addr();
  m_puschDataOut.pNoiseVarPostEq = m_puschDataOutBuffers.bNoiseVarPostEq.addr();
  m_puschDataOut.pSinrPreEq = m_puschDataOutBuffers.bSinrPreEq.addr();
  m_puschDataOut.pSinrPostEq = m_puschDataOutBuffers.bSinrPostEq.addr();
  m_puschDataOut.pCfoHz = m_puschDataOutBuffers.bCfoHz.addr();

  m_puschDataOut.HarqDetectionStatus =
      m_puschDataOutBuffers.bHarqDetectionStatus.addr();
  m_puschDataOut.CsiP1DetectionStatus =
      m_puschDataOutBuffers.bCsiP1DetectionStatus.addr();
  m_puschDataOut.CsiP2DetectionStatus =
      m_puschDataOutBuffers.bCsiP2DetectionStatus.addr();

  m_puschDataOut.pPreEarlyHarqWaitKernelStatusGpu = nullptr;
  m_puschDataOut.pPostEarlyHarqWaitKernelStatusGpu = nullptr;

  memsetPyCuphytPuschDataOutBuffers();

  m_puschDynPrms.pDataOut = &m_puschDataOut;

  // pDataInOut
  m_puschDataInOut.pHarqBuffersInOut = m_bHarqBufferPtrs.addr();
  m_puschDynPrms.pDataInOut = &m_puschDataInOut;

  m_puschDynPrms.cpuCopyOn = 1;

  // status parameters
  m_puschDynPrms.pStatusOut = &m_puschStatusOutput;

  // Debug configuration
  m_puschDynDbgPrms.enableApiLogging = 0;
  m_puschDynPrms.pDbg = &m_puschDynDbgPrms;

  m_pycuphyPpuschParams.setDynPrms(m_puschDynPrms);
  LOG(DEBUG) << "After PHASE 1";
  // m_pycuphyPpuschParams.printDynPrms();
}

void PycuphyPuschPipeline::buildPuschRxInputData(
    const matx::tensor_t<complex, 4> &mRxSignal,
    std::vector<cudaStream_t> &streams_) {
  MATX_NVTX_START("buildPuschRxInputData", matx::MATX_NVTX_LOG_USER);
  int nCells = mRxSignal.Size(0);
  // setup dataIn tensor_ref and convert to CUPHY_C_16F
  m_LinearAlloc.reset();
  m_dataIn.resize(nCells);
  m_DataRx.resize(nCells);
  for (int c_idx = 0; c_idx < nCells; c_idx++) {
    // LOG(DEBUG) << "mRxSignal.Size(3) " << mRxSignal.Size(3)
    //             << " mRxSignal.Size(2) " << mRxSignal.Size(2)
    //             << " mRxSignal.Size(1) " << mRxSignal.Size(1);
    m_dataIn[c_idx].desc().set(
        static_cast<cuphyDataType_t>(asim_constants::CUPHY_RX_SINGAL_TYPE),
        mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        tensor_flags::align_tight);

    m_LinearAlloc.alloc(m_dataIn[c_idx]);

    tensor_device input_tensor = tensor_device(
        mRxSignal.Data() +
            c_idx * mRxSignal.Size(1) * mRxSignal.Size(2) * mRxSignal.Size(3),
        CUPHY_C_32F, mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    tensor_device new_tensor = tensor_device(
        m_dataIn[c_idx].addr(),
        static_cast<cuphyDataType_t>(asim_constants::CUPHY_RX_SINGAL_TYPE),
        mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    new_tensor.convert(input_tensor, streams_[c_idx]);

    // Convert cuphy::tensor_ref (dataIn) to cuphyTensorPrm_t (dataRx)
    m_DataRx[c_idx].desc = m_dataIn[c_idx].desc().handle();
    m_DataRx[c_idx].pAddr = m_dataIn[c_idx].addr();
  }

  // Is it required ??
  for (int c_idx = 0; c_idx < nCells; c_idx++) {
    cudaStreamSynchronize(streams_[c_idx]);
  }

  // pDataIn
  m_puschDatIn.pTDataRx = m_DataRx.data();
  m_puschDynPrms.pDataIn = &m_puschDatIn;
}

void PycuphyPuschPipeline::buildPuschRxInputData(
    std::vector<cuphyTensorPrm_t> &tPrmDataRxVec) {
  // pDataIn
  m_puschDatIn.pTDataRx = tPrmDataRxVec.data();
  m_puschDynPrms.pDataIn = &m_puschDatIn;
}

cuphyPuschUePrm_t *PycuphyPuschPipeline::getCuphyPuschUePrm() {
  MATX_NVTX_START("getCuphyPuschUePrm", matx::MATX_NVTX_LOG_USER);
  if (m_puschDynPrms.pCellGrpDynPrm == nullptr) {
    LOG(ERROR) << "pCellGrpDynPrm is null";
    THROW_AERIAL_SIM_EXCEPTION("Error: pCellGrpDynPrm is null\n");
  }
  return m_puschDynPrms.pCellGrpDynPrm->pUePrms;
}

void PycuphyPuschPipeline::runEstimator() {
  MATX_NVTX_START("runEstimator", matx::MATX_NVTX_LOG_USER);
  // Channel Estimator
  if (!m_pycuphyPuschChnlEst) {
    LOG(DEBUG) << "Creating pycuphy::ChannelEstimator";
    m_pycuphyPuschChnlEst = std::make_unique<pycuphy::ChannelEstimator>(
        m_pycuphyPpuschParams, m_puschCudaStream);
  }
  // m_pycuphyPpuschParams.printDynPrms();
  LOG(DEBUG) << "Calling pycuphy::ChannelEstimator::estimate";
  m_pycuphyPuschChnlEst->estimate(m_pycuphyPpuschParams);
  cudaStreamSynchronize(m_puschCudaStream);
}

void PycuphyPuschPipeline::update_channel_estimates(
    const std::vector<cuphy::tensor_device> &new_channels) {
  // Here we only copy the cpu params. The descriptor is copied from cpu to
  // gpu during the setup of noise and interference estimation parameters.
  cuphyPuschRxUeGrpPrms_t *pPuschRxUeGrpPrmsCpu =
      m_pycuphyPpuschParams.getPuschRxUeGrpPrmsCpuPtr();
  for (int i = 0; i < m_pycuphyPpuschParams.getNumUeGrps(); ++i) {
    pycuphy::copyTensorData(new_channels[i], pPuschRxUeGrpPrmsCpu[i].tInfoHEst);
  }

  cudaStreamSynchronize(m_puschCudaStream);
}

// Noise Estimator
void PycuphyPuschPipeline::runNoiseEstimator() {
  MATX_NVTX_START("runNoiseEstimator", matx::MATX_NVTX_LOG_USER);
  if (!m_pycuphyNoiseIntfEst) {
    m_pycuphyNoiseIntfEst =
        std::make_unique<pycuphy::NoiseIntfEstimator>(m_puschCudaStream);
  }
  m_pycuphyNoiseIntfEst->estimate(m_pycuphyPpuschParams);
  cudaStreamSynchronize(m_puschCudaStream);
}
// Channel equalizer
void PycuphyPuschPipeline::runEqualizer() {
  MATX_NVTX_START("runEqualizer", matx::MATX_NVTX_LOG_USER);
  if (!m_pycuphyPuschChnlEq) {
    m_pycuphyPuschChnlEq =
        std::make_unique<pycuphy::ChannelEqualizer>(m_puschCudaStream);
  }
  m_pycuphyPuschChnlEq->equalize(m_pycuphyPpuschParams);
  cudaStreamSynchronize(m_puschCudaStream);
}

// Channel CFo TA estimator
void PycuphyPuschPipeline::runCfoTaEstimator() {
  MATX_NVTX_START("runCfoTaEstimator", matx::MATX_NVTX_LOG_USER);
  if (!m_pycuPhyCfoTaEst) {
    m_pycuPhyCfoTaEst =
        std::make_unique<pycuphy::CfoTaEstimator>(m_puschCudaStream);
  }
  m_pycuPhyCfoTaEst->estimate(m_pycuphyPpuschParams);
  cudaStreamSynchronize(m_puschCudaStream);
}

// derate matcher
void PycuphyPuschPipeline::runDeRateMatcher() {
  MATX_NVTX_START("runDeRateMatcher", matx::MATX_NVTX_LOG_USER);
  if (!m_pycuPhyLdpcDerateMatch) {
    m_pycuPhyLdpcDerateMatch =
        std::make_unique<pycuphy::LdpcDerateMatch>(true, m_puschCudaStream);
  }
  void **deRmOutput = reinterpret_cast<void **>(
      m_pycuphyPpuschParams.m_puschDynPrms.pDataInOut->pHarqBuffersInOut);
  m_pycuPhyLdpcDerateMatch->derateMatch(m_pycuphyPuschChnlEq->getLlr(),
                                        deRmOutput, m_pycuphyPpuschParams);
}

// LDPC Decoder
void *PycuphyPuschPipeline::runLDPCDecoder() {
  MATX_NVTX_START("runLDPCDecoder", matx::MATX_NVTX_LOG_USER);
  if (!m_pycuPhyLDPCdecoder) {
    m_pycuPhyLDPCdecoder =
        std::make_unique<pycuphy::LdpcDecoder>(m_puschCudaStream);
  }

  void **deRmOutput = reinterpret_cast<void **>(
      m_pycuphyPpuschParams.m_puschDynPrms.pDataInOut->pHarqBuffersInOut);
  m_pycuPhyLDPCOutput =
      m_pycuPhyLDPCdecoder->decode(deRmOutput, m_pycuphyPpuschParams);
  return m_pycuPhyLDPCOutput;
}

// CRC Checker
void PycuphyPuschPipeline::runCrcChecker() {
  MATX_NVTX_START("runCrcChecker", matx::MATX_NVTX_LOG_USER);
  if (!m_pycuPhyCrcChecker) {
    m_pycuPhyCrcChecker =
        std::make_unique<pycuphy::CrcChecker>(m_puschCudaStream);
  }
  m_pycuPhyCrcChecker->checkCrc(m_pycuPhyLDPCOutput, m_pycuphyPpuschParams);
}

// RSRP Estimator
void PycuphyPuschPipeline::runRsrpEstimator() {
  MATX_NVTX_START("runRsrpEstimator", matx::MATX_NVTX_LOG_USER);
  if (!m_pycuPhyRsrpEst) {
    m_pycuPhyRsrpEst =
        std::make_unique<pycuphy::RsrpEstimator>(m_puschCudaStream);
  }
  m_pycuPhyRsrpEst->estimate(m_pycuphyPpuschParams);
  cudaStreamSynchronize(m_puschCudaStream);
}

void PycuphyPuschPipeline::displayPuschChestParams(
    PuschPycuchyChEstParams &puschPycuchyChEstParams) {
  LOG(DEBUG) << "********* PUSCH CONFIG CHEST PARAMS ************";
  LOG(DEBUG) << "enableCfoCorrection "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableCfoCorrection);
  LOG(DEBUG) << "enableToEstimation "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableToEstimation);
  LOG(DEBUG) << "enablePuschTdi "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enablePuschTdi);
  LOG(DEBUG) << "enableDftSOfdm "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableDftSOfdm);
  LOG(DEBUG) << "enableMassiveMIMO "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableMassiveMIMO);
  LOG(DEBUG) << "ldpcEarlyTermination "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.ldpcEarlyTermination);
  LOG(DEBUG) << "ldpcUseHalf "
             << static_cast<unsigned int>(puschPycuchyChEstParams.ldpcUseHalf);
  LOG(DEBUG) << "ldpcAlgoIndex "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.ldpcAlgoIndex);

  if (puschPycuchyChEstParams.ldpcFlags == CUPHY_LDPC_DECODE_DEFAULT) {
    LOG(DEBUG) << "ldpcFlags CUPHY_LDPC_DECODE_DEFAULT";
  }
  if (puschPycuchyChEstParams.ldpcFlags & CUPHY_LDPC_DECODE_EARLY_TERM) {
    LOG(DEBUG) << "ldpcFlags CUPHY_LDPC_DECODE_EARLY_TERM";
  }
  if (puschPycuchyChEstParams.ldpcFlags & CUPHY_LDPC_DECODE_CHOOSE_THROUGHPUT) {
    LOG(DEBUG) << "ldpcFlags CUPHY_LDPC_DECODE_CHOOSE_THROUGHPUT";
  }
  if (puschPycuchyChEstParams.ldpcFlags &
      CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS) {
    LOG(DEBUG) << "ldpcFlags CUPHY_LDPC_DECODE_WRITE_SOFT_OUTPUTS";
  }

  switch (puschPycuchyChEstParams.ldpcKernelLaunch) {
  case PUSCH_RX_ENABLE_DRIVER_LDPC_LAUNCH:
    LOG(DEBUG) << "ldpcKernelLaunch PUSCH_RX_ENABLE_DRIVER_LDPC_LAUNCH";
    break;
  case PUSCH_RX_LDPC_STREAM_POOL:
    LOG(DEBUG) << "ldpcKernelLaunch PUSCH_RX_LDPC_STREAM_POOL";
    break;
  case PUSCH_RX_LDPC_STREAM_SEQUENTIAL:
    LOG(DEBUG) << "ldpcKernelLaunch PUSCH_RX_LDPC_STREAM_SEQUENTIAL";
    break;
  case PUSCH_RX_ENABLE_LDPC_DEC_SINGLE_STREAM_OPT:
    LOG(DEBUG) << "ldpcKernelLaunch PUSCH_RX_ENABLE_LDPC_DEC_SINGLE_STREAM_OPT";
    break;
  default: {
    LOG(ERROR) << "ldpcKernelLaunch is INVALID "
               << puschPycuchyChEstParams.ldpcKernelLaunch;
    THROW_AERIAL_SIM_EXCEPTION(
        "Error: ldpcKernelLaunch is INVALID " +
        std::to_string(puschPycuchyChEstParams.ldpcKernelLaunch) +
        " in config_pusch_chest.json\n");
  }
  }

  switch (puschPycuchyChEstParams.ldpcMaxNumItrAlgo) {
  case LDPC_MAX_NUM_ITR_ALGO_TYPE_FIXED:
    LOG(DEBUG) << "ldpcMaxNumItrAlgo LDPC_MAX_NUM_ITR_ALGO_TYPE_FIXED";
    break;
  case LDPC_MAX_NUM_ITR_ALGO_TYPE_LUT:
    LOG(DEBUG) << "ldpcMaxNumItrAlgo LDPC_MAX_NUM_ITR_ALGO_TYPE_LUT";
    break;
  default: {
    LOG(ERROR) << "ldpcMaxNumItrAlgo is INVALID "
               << puschPycuchyChEstParams.ldpcMaxNumItrAlgo;
    THROW_AERIAL_SIM_EXCEPTION(
        "Error: ldpcMaxNumItrAlgo is INVALID " +
        std::to_string(puschPycuchyChEstParams.ldpcMaxNumItrAlgo) +
        " in config_pusch_chest.json\n");
  }
  }

  LOG(DEBUG) << "fixedMaxNumLdpcItrs "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.fixedMaxNumLdpcItrs);
  LOG(DEBUG) << "ldpcClampValue " << puschPycuchyChEstParams.ldpcClampValue;
  LOG(DEBUG) << "polarDcdrListSz "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.polarDcdrListSz);

  switch (puschPycuchyChEstParams.chEstAlgo) {
  case PUSCH_CH_EST_ALGO_TYPE_LEGACY_MMSE:
    LOG(DEBUG) << "chEstAlgo PUSCH_CH_EST_ALGO_TYPE_LEGACY_MMSE";
    break;
  case PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST:
    LOG(DEBUG)
        << "chEstAlgo PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST";
    break;
  case PUSCH_CH_EST_ALGO_TYPE_RKHS:
    LOG(DEBUG) << "chEstAlgo PUSCH_CH_EST_ALGO_TYPE_RKHS";
    break;
  case PUSCH_CH_EST_ALGO_TYPE_LS_ONLY:
    LOG(DEBUG) << "chEstAlgo PUSCH_CH_EST_ALGO_TYPE_LS_ONLY";
    break;
  default: {
    LOG(ERROR) << "chEstAlgo is INVALID " << puschPycuchyChEstParams.chEstAlgo;
    THROW_AERIAL_SIM_EXCEPTION(
        "Error: chEstAlgo is INVALID " +
        std::to_string(puschPycuchyChEstParams.chEstAlgo) +
        " in config_pusch_chest.json\n");
  }
  }

  switch (puschPycuchyChEstParams.eqCoeffAlgo) {
  case PUSCH_EQ_ALGO_TYPE_RZF:
    LOG(DEBUG) << "eqCoeffAlgo PUSCH_EQ_ALGO_TYPE_RZF";
    break;
  case PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE:
    LOG(DEBUG) << "eqCoeffAlgo PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE";
    break;
  case PUSCH_EQ_ALGO_TYPE_MMSE_IRC:
    LOG(DEBUG) << "eqCoeffAlgo PUSCH_EQ_ALGO_TYPE_MMSE_IRC";
    break;
  case PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW:
    LOG(DEBUG) << "eqCoeffAlgo PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW";
    break;
  case PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS:
    LOG(DEBUG) << "eqCoeffAlgo PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS";
    break;
  case PUSCH_EQ_ALGO_MAX_TYPES:
    LOG(DEBUG) << "eqCoeffAlgo PUSCH_EQ_ALGO_MAX_TYPES";
    break;
  default: {
    LOG(ERROR) << "eqCoeffAlgo is INVALID "
               << puschPycuchyChEstParams.eqCoeffAlgo;
    THROW_AERIAL_SIM_EXCEPTION(
        "Error: eqCoeffAlgo is INVALID " +
        std::to_string(puschPycuchyChEstParams.eqCoeffAlgo) +
        " in config_pusch_chest.json\n");
  }
  }
  LOG(DEBUG) << "enablePerPrgChEst  "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enablePerPrgChEst);
  LOG(DEBUG) << "enableRssiMeasurement  "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableRssiMeasurement);
  LOG(DEBUG) << "enableSinrMeasurement "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableSinrMeasurement);
  LOG(DEBUG) << "enableCsiP2Fapiv3 "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableCsiP2Fapiv3);
  LOG(DEBUG) << "stream_priority " << puschPycuchyChEstParams.stream_priority;
  LOG(DEBUG) << "nMaxCellsPerSlot "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.nMaxCellsPerSlot);
  LOG(DEBUG) << "nMaxTbs " << puschPycuchyChEstParams.nMaxTbs;
  LOG(DEBUG) << "nMaxCbsPerTb " << puschPycuchyChEstParams.nMaxCbsPerTb;
  LOG(DEBUG) << "nMaxTotCbs " << puschPycuchyChEstParams.nMaxTotCbs;
  LOG(DEBUG) << "nMaxRx " << puschPycuchyChEstParams.nMaxRx;
  LOG(DEBUG) << "nMaxPrb " << puschPycuchyChEstParams.nMaxPrb;
  LOG(DEBUG) << "enableDeviceGraphLaunch "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableDeviceGraphLaunch);
  LOG(DEBUG) << "enableEarlyHarq "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.enableEarlyHarq);
  LOG(DEBUG) << "earlyHarqProcNodePriority "
             << puschPycuchyChEstParams.earlyHarqProcNodePriority;
  LOG(DEBUG) << "chEstDuration "
             << static_cast<unsigned int>(
                    puschPycuchyChEstParams.chEstDuration);
  LOG(DEBUG) << "*************************************************";
}

// Read from config_pusch_chest.yaml
void PycuphyPuschPipeline::getPuschChestParams(
    PuschPycuchyChEstParams &puschPycuchyChEstParams) {

  // Init with all default values first
  puschPycuchyChEstParams = PuschPycuchyChEstParams();
  // Overwrite from the config file
  const std::string puschChestConfigFile(
      ASIM_ROOT_DIR "/src_ran_ctrl/cuphy_params/config_pusch_chest.yaml");
  yaml::file_parser cfg_fp(puschChestConfigFile.c_str());
  yaml::document cfg_doc = cfg_fp.next_document();
  yaml::node cfg_node = cfg_doc.root();
  uint32_t temp;

  assignIfExists(cfg_node, "enableCfoCorrection",
                 puschPycuchyChEstParams.enableCfoCorrection);
  assignIfExists(cfg_node, "enableToEstimation",
                 puschPycuchyChEstParams.enableToEstimation);
  assignIfExists(cfg_node, "enablePuschTdi",
                 puschPycuchyChEstParams.enablePuschTdi);
  assignIfExists(cfg_node, "enableDftSOfdm",
                 puschPycuchyChEstParams.enableDftSOfdm);
  assignIfExists(cfg_node, "enableMassiveMIMO",
                 puschPycuchyChEstParams.enableMassiveMIMO);
  assignIfExists(cfg_node, "ldpcEarlyTermination",
                 puschPycuchyChEstParams.ldpcEarlyTermination);
  assignIfExists(cfg_node, "ldpcUseHalf", puschPycuchyChEstParams.ldpcUseHalf);
  assignIfExists(cfg_node, "ldpcAlgoIndex",
                 puschPycuchyChEstParams.ldpcAlgoIndex);
  assignIfExists(cfg_node, "ldpcFlags", puschPycuchyChEstParams.ldpcFlags);
  assignIfExists(cfg_node, "ldpcKernelLaunch", temp);
  switch (temp) {
  case 1:
    puschPycuchyChEstParams.ldpcKernelLaunch =
        PUSCH_RX_ENABLE_DRIVER_LDPC_LAUNCH;
    break;
  case 2:
    puschPycuchyChEstParams.ldpcKernelLaunch = PUSCH_RX_LDPC_STREAM_POOL;
    break;
  case 4:
    puschPycuchyChEstParams.ldpcKernelLaunch = PUSCH_RX_LDPC_STREAM_SEQUENTIAL;
    break;
  case 8:
    puschPycuchyChEstParams.ldpcKernelLaunch =
        PUSCH_RX_ENABLE_LDPC_DEC_SINGLE_STREAM_OPT;
    break;
  default: {
    LOG(ERROR) << "ldpcKernelLaunch is INVALID " << temp;
    THROW_AERIAL_SIM_EXCEPTION("Error: ldpcKernelLaunch is INVALID " +
                               std::to_string(temp) +
                               " in config_pusch_chest.json\n");
  }
  }
  assignIfExists(cfg_node, "ldpcMaxNumItrAlgo", temp);
  switch (temp) {
  case 0:
    puschPycuchyChEstParams.ldpcMaxNumItrAlgo =
        LDPC_MAX_NUM_ITR_ALGO_TYPE_FIXED;
    break;
  case 1:
    puschPycuchyChEstParams.ldpcMaxNumItrAlgo = LDPC_MAX_NUM_ITR_ALGO_TYPE_LUT;
    break;
  default:
    LOG(ERROR) << "ldpcMaxNumItrAlgo is INVALID " << temp;
    THROW_AERIAL_SIM_EXCEPTION("Error: ldpcMaxNumItrAlgo is INVALID " +
                               std::to_string(temp) +
                               " in config_pusch_chest.json\n");
    break;
  }
  assignIfExists(cfg_node, "fixedMaxNumLdpcItrs",
                 puschPycuchyChEstParams.fixedMaxNumLdpcItrs);
  assignIfExists(cfg_node, "ldpcClampValue",
                 puschPycuchyChEstParams.ldpcClampValue);
  assignIfExists(cfg_node, "polarDcdrListSz",
                 puschPycuchyChEstParams.polarDcdrListSz);
  assignIfExists(cfg_node, "chEstAlgo", temp);
  switch (temp) {
  case 0:
    puschPycuchyChEstParams.chEstAlgo = PUSCH_CH_EST_ALGO_TYPE_LEGACY_MMSE;
    break;
  case 1:
    puschPycuchyChEstParams.chEstAlgo =
        PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST;
    break;
  case 2:
    puschPycuchyChEstParams.chEstAlgo = PUSCH_CH_EST_ALGO_TYPE_RKHS;
    break;
  case 3:
    puschPycuchyChEstParams.chEstAlgo = PUSCH_CH_EST_ALGO_TYPE_LS_ONLY;
    break;
  default: {
    LOG(ERROR) << "chEstAlgo is INVALID " << temp;
    THROW_AERIAL_SIM_EXCEPTION("Error: chEstAlgo is INVALID " +
                               std::to_string(temp) +
                               " in config_pusch_chest.json\n");
  }
  }
  assignIfExists(cfg_node, "eqCoeffAlgo", temp);
  switch (temp) {
  case 0:
    puschPycuchyChEstParams.eqCoeffAlgo = PUSCH_EQ_ALGO_TYPE_RZF;
    break;
  case 1:
    puschPycuchyChEstParams.eqCoeffAlgo = PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE;
    break;
  case 2:
    puschPycuchyChEstParams.eqCoeffAlgo = PUSCH_EQ_ALGO_TYPE_MMSE_IRC;
    break;
  case 3:
    puschPycuchyChEstParams.eqCoeffAlgo =
        PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW;
    break;
  case 4:
    puschPycuchyChEstParams.eqCoeffAlgo =
        PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS;
    break;
  default: {
    LOG(ERROR) << "eqCoeffAlgo is INVALID " << temp;
    THROW_AERIAL_SIM_EXCEPTION("Error: eqCoeffAlgo is INVALID " +
                               std::to_string(temp) +
                               " in config_pusch_chest.json\n");
  }
  }
  assignIfExists(cfg_node, "enablePerPrgChEst",
                 puschPycuchyChEstParams.enablePerPrgChEst);
  assignIfExists(cfg_node, "enableRssiMeasurement",
                 puschPycuchyChEstParams.enableRssiMeasurement);
  assignIfExists(cfg_node, "enableSinrMeasurement",
                 puschPycuchyChEstParams.enableSinrMeasurement);
  assignIfExists(cfg_node, "enableCsiP2Fapiv3",
                 puschPycuchyChEstParams.enableCsiP2Fapiv3);
  assignIfExists(cfg_node, "stream_priority",
                 puschPycuchyChEstParams.stream_priority);
  assignIfExists(cfg_node, "nMaxCellsPerSlot",
                 puschPycuchyChEstParams.nMaxCellsPerSlot);
  assignIfExists(cfg_node, "nMaxTbs", puschPycuchyChEstParams.nMaxTbs);
  assignIfExists(cfg_node, "nMaxTbPerNode",
                 puschPycuchyChEstParams.nMaxTbPerNode);
  assignIfExists(cfg_node, "nMaxCbsPerTb",
                 puschPycuchyChEstParams.nMaxCbsPerTb);
  assignIfExists(cfg_node, "nMaxTotCbs", puschPycuchyChEstParams.nMaxTotCbs);
  assignIfExists(cfg_node, "nMaxRx", puschPycuchyChEstParams.nMaxRx);
  assignIfExists(cfg_node, "nMaxPrb", puschPycuchyChEstParams.nMaxPrb);
  assignIfExists(cfg_node, "enableDeviceGraphLaunch",
                 puschPycuchyChEstParams.enableDeviceGraphLaunch);
  assignIfExists(cfg_node, "enableEarlyHarq",
                 puschPycuchyChEstParams.enableEarlyHarq);
  assignIfExists(cfg_node, "earlyHarqProcNodePriority",
                 puschPycuchyChEstParams.earlyHarqProcNodePriority);
  assignIfExists(cfg_node, "chEstDuration",
                 puschPycuchyChEstParams.chEstDuration);
}

void PycuphyPuschPipeline::initPuschStatParams(
    const PuschPycuchyChEstParams &puschPycuchyChEstParams) {
  hdf5hpp::hdf5_file fInput{};
  try {
    const auto path = asim_cuphy::path_to_channel_estimation_coefficients(
        puschPycuchyChEstParams.chEstDuration);
    fInput = hdf5hpp::hdf5_file::open(path.c_str());
  } catch (const std::exception &e) {
    LOG(ERROR) << "An error occurred while opening the HDF5 file: " << e.what()
               << "\n";
  } catch (...) {
    LOG(ERROR) << "An unknown error occurred while opening the HDF5 file.";
  }

  // API logging
  m_dbgPrm.enableApiLogging = 0;

  // GPU memory footprint tracking
  m_puschTracker.pMemoryFootprint = nullptr;
  m_puschStatPrms.pOutInfo = &m_puschTracker;

  asim_cuphy::h5DatasetToTensorDevice(fInput, "WFreq", CUPHY_R_32F, m_WFreq,
                                      m_PrmWFreq, m_puschStatPrms.pWFreq,
                                      m_puschCudaStream);
  asim_cuphy::h5DatasetToTensorDevice(fInput, "WFreq4", CUPHY_R_32F, m_WFreq4,
                                      m_PrmWFreq4, m_puschStatPrms.pWFreq4,
                                      m_puschCudaStream);
  asim_cuphy::h5DatasetToTensorDevice(
      fInput, "WFreqSmall", CUPHY_R_32F, m_WFreqSmall, m_PrmWFreqSmall,
      m_puschStatPrms.pWFreqSmall, m_puschCudaStream);
  asim_cuphy::h5DatasetToTensorDevice(
      fInput, "ShiftSeq", CUPHY_C_16F, m_ShiftSeq, m_PrmShiftSeq,
      m_puschStatPrms.pShiftSeq, m_puschCudaStream);
  asim_cuphy::h5DatasetToTensorDevice(
      fInput, "ShiftSeq4", CUPHY_C_16F, m_ShiftSeq4, m_PrmShiftSeq4,
      m_puschStatPrms.pShiftSeq4, m_puschCudaStream);
  asim_cuphy::h5DatasetToTensorDevice(
      fInput, "UnShiftSeq", CUPHY_C_16F, m_UnShiftSeq, m_PrmUnShiftSeq,
      m_puschStatPrms.pUnShiftSeq, m_puschCudaStream);
  asim_cuphy::h5DatasetToTensorDevice(
      fInput, "UnShiftSeq4", CUPHY_C_16F, m_UnShiftSeq4, m_PrmUnShiftSeq4,
      m_puschStatPrms.pUnShiftSeq4, m_puschCudaStream);

  m_puschStatPrms.enableCfoCorrection =
      puschPycuchyChEstParams.enableCfoCorrection;
  m_puschStatPrms.enableToEstimation =
      puschPycuchyChEstParams.enableToEstimation;
  m_puschStatPrms.enablePuschTdi = puschPycuchyChEstParams.enablePuschTdi;
  m_puschStatPrms.enableDftSOfdm = puschPycuchyChEstParams.enableDftSOfdm;
  m_puschStatPrms.enableTbSizeCheck = 1; // Always enable
  m_puschStatPrms.enableMassiveMIMO = puschPycuchyChEstParams.enableMassiveMIMO;
  m_puschStatPrms.ldpcEarlyTermination =
      puschPycuchyChEstParams.ldpcEarlyTermination;
  m_puschStatPrms.ldpcUseHalf = puschPycuchyChEstParams.ldpcUseHalf;
  m_puschStatPrms.ldpcAlgoIndex = puschPycuchyChEstParams.ldpcAlgoIndex;
  m_puschStatPrms.ldpcFlags = puschPycuchyChEstParams.ldpcFlags;
  m_puschStatPrms.ldpcKernelLaunch = puschPycuchyChEstParams.ldpcKernelLaunch;
  m_puschStatPrms.ldpcMaxNumItrAlgo = puschPycuchyChEstParams.ldpcMaxNumItrAlgo;
  m_puschStatPrms.fixedMaxNumLdpcItrs =
      puschPycuchyChEstParams.fixedMaxNumLdpcItrs;
  m_puschStatPrms.ldpcClampValue = puschPycuchyChEstParams.ldpcClampValue;
  m_puschStatPrms.polarDcdrListSz = puschPycuchyChEstParams.polarDcdrListSz;
  m_puschStatPrms.chEstAlgo = puschPycuchyChEstParams.chEstAlgo;
  LOG(DEBUG) << "pusch chEstAlgo : " << m_puschStatPrms.chEstAlgo;

  // RKHS paramaters
  if (m_puschStatPrms.chEstAlgo == PUSCH_CH_EST_ALGO_TYPE_RKHS) {
#if 0
            m_puschStatPrms.pPuschRkhsPrms              = &m_puschRkhsPrms;
            cuphy::cuphyHDF5_struct rkhsPrmsCfg         = cuphy::get_HDF5_struct(fInput, "rkhsPrms");
            m_puschRkhsPrms.nZpSizes                    = rkhsPrmsCfg.get_value_as<uint8_t>("nZpSizes");
            m_puschRkhsPrms.nPrbSizes                   = rkhsPrmsCfg.get_value_as<uint16_t>("nPrbSizes");
            // TBD
#endif
    LOG(ERROR) << "RKHS ALOG NOT SUPPORTED";
    THROW_AERIAL_SIM_EXCEPTION("Error: RKHS ALOG NOT SUPPORTED. \n");
  } else {
    m_puschStatPrms.pPuschRkhsPrms = nullptr;
  }

  m_puschStatPrms.eqCoeffAlgo = puschPycuchyChEstParams.eqCoeffAlgo;
  m_puschStatPrms.enablePerPrgChEst = puschPycuchyChEstParams.enablePerPrgChEst;
  m_puschStatPrms.enableRssiMeasurement =
      puschPycuchyChEstParams.enableRssiMeasurement;
  m_puschStatPrms.enableSinrMeasurement =
      puschPycuchyChEstParams.enableSinrMeasurement;
  m_puschStatPrms.enableCsiP2Fapiv3 = puschPycuchyChEstParams.enableCsiP2Fapiv3;
  m_puschStatPrms.stream_priority = puschPycuchyChEstParams.stream_priority;
  m_puschStatPrms.nMaxCellsPerSlot = puschPycuchyChEstParams.nMaxCellsPerSlot;
  m_puschStatPrms.nMaxTbs = puschPycuchyChEstParams.nMaxTbs;
  m_puschStatPrms.nMaxTbPerNode = puschPycuchyChEstParams.nMaxTbPerNode;
  m_puschStatPrms.nMaxCbsPerTb = puschPycuchyChEstParams.nMaxCbsPerTb;
  m_puschStatPrms.nMaxTotCbs = puschPycuchyChEstParams.nMaxTotCbs;
  m_puschStatPrms.nMaxRx = puschPycuchyChEstParams.nMaxRx;
  m_puschStatPrms.nMaxPrb = puschPycuchyChEstParams.nMaxPrb;
  m_puschStatPrms.enableDeviceGraphLaunch =
      puschPycuchyChEstParams.enableDeviceGraphLaunch;
  m_puschStatPrms.enableEarlyHarq = puschPycuchyChEstParams.enableEarlyHarq;
  m_puschStatPrms.earlyHarqProcNodePriority =
      puschPycuchyChEstParams.earlyHarqProcNodePriority;

  initPyCuphyPuschDataOutBuffers();
}

void PycuphyPuschPipeline::initPyCuphyPuschDataOutBuffers() {
  m_puschDataOutBuffers.harqBufferSizeInBytes =
      cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bCbCrcs = cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_CUPHY_PUSCH_MAX_CB_PER_TB *
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bTbCrcs = cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bTbPayloads =
      cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_CUPHY_PUSCH_MAX_BYTES_PER_TB * 24 *
          ASIM_PYCUPHY_CUPHY_PUSCH_MAX_MIMO);
  m_puschDataOutBuffers.bStartOffsetsCbCrc =
      cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bStartOffsetsTbCrc =
      cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bStartOffsetsTbPayload =
      cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bTaEsts = cuphy::buffer<float, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bRssi = cuphy::buffer<float, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bRsrp = cuphy::buffer<float, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bNoiseVarPreEq =
      cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bNoiseVarPostEq =
      cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bSinrPreEq = cuphy::buffer<float, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bSinrPostEq = cuphy::buffer<float, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bCfoHz = cuphy::buffer<float, cuphy::pinned_alloc>(
      ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);

  m_puschDataOutBuffers.bHarqDetectionStatus =
      cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bCsiP1DetectionStatus =
      cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
  m_puschDataOutBuffers.bCsiP2DetectionStatus =
      cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE);
}

void PycuphyPuschPipeline::memsetPyCuphytPuschDataOutBuffers() {
  cudaMemsetAsync(m_puschDataOutBuffers.bTbCrcs.addr(), -1,
                  m_puschDataOutBuffers.bTbCrcs.size() * sizeof(uint32_t),
                  m_puschCudaStream);
  cudaMemsetAsync(m_puschDataOutBuffers.bCbCrcs.addr(), -1,
                  m_puschDataOutBuffers.bCbCrcs.size() * sizeof(uint32_t),
                  m_puschCudaStream);
}

void PycuphyPuschPipeline::setupPyAerialPuschDynParamsPhase2(
    std::vector<uint8_t *> &harqBuffersInOut) {
  m_puschDynPrms.setupPhase = PUSCH_SETUP_PHASE_2;

  for (uint32_t tbIdx = 0; tbIdx < m_puschDataOut.totNumTbs; tbIdx++) {
    m_puschDataInOut.pHarqBuffersInOut[tbIdx] = harqBuffersInOut[tbIdx];
  }

  m_pycuphyPpuschParams.setDynPrms(m_puschDynPrms);
  // LOG(DEBUG) << "After PHASE 2";
  // m_pycuphyPpuschParams.printDynPrms();
  // m_pycuphyPpuschParams.printPerPuschTbParams("Pyaerial PHASE2");
}

void PycuphyPuschPipeline::printSlotResults(
    const char *dir, const uint32_t batch, const uint32_t slot,
    asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const cuphyPuschDataOut_t *&pCuphyPuschDataOut,
    const std::vector<uint32_t> &cids_be_ui_mapping,
    const std::vector<uint32_t> &uids_be_ui_mapping) {
  MATX_NVTX_START("printSlotResults", matx::MATX_NVTX_LOG_USER);
  LOG(INFO) << "========================================= " << dir
            << " results (batch " << batch << ", slot " << slot
            << ") ======================================";

  LOG(INFO) << "cell idx    grp idx   ue id    startPrb     nPrb    MCS   "
               "layer     RV   sinrPreEq    sinrPostEq     CRC";

  for (int u_idx = 0; u_idx < asimPdschCuphyApi.uePara.size(); u_idx++) {
    const int ueGrp_idx = asimPdschCuphyApi.uePara[u_idx].ueGrpPrmIdx;
    // re-interpret the SINR reported by cuphy
    const float sinrPostEq = pCuphyPuschDataOut->pSinrPostEq[u_idx];
    const uint32_t offsetsTbCrc = pCuphyPuschDataOut->pStartOffsetsTbCrc[u_idx];

    const auto result = fmt::format(
        "{:4}      {:4}      {:4}       {:4}        {:4}    {:4}   {:4}    "
        "{:4}   {:6.2f}       {:6.2f}        {:4}",
        cids_be_ui_mapping[associations.get_parent_cid_by_uid(
            asimPdschCuphyApi.uePara[u_idx].rnti)],
        ueGrp_idx, uids_be_ui_mapping[asimPdschCuphyApi.uePara[u_idx].rnti],
        asimPdschCuphyApi.ueGrpPara[ueGrp_idx].startPrb,
        asimPdschCuphyApi.ueGrpPara[ueGrp_idx].nPrb,
        m_UePrms[u_idx]
            .mcsIndex, // pdsch uePara is the same order of pusch uePara (may
                       // not same cell, ueg, for MU-MIMO)
        m_UePrms[u_idx].nUeLayers, m_UePrms[u_idx].rv,
        pCuphyPuschDataOut->pSinrPreEq[u_idx], sinrPostEq,
        pCuphyPuschDataOut->pTbCrcs[offsetsTbCrc]);

    LOG(INFO) << result;
  }

  LOG(INFO) << "==============================================================="
               "================================================";
  LOG(INFO) << "Note: sinrPostEq is capped at 40 dB and floored at -10 dB. ";
}
} // namespace asim_cuphy
