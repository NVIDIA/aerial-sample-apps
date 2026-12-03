// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cuphy.hpp"
#include "asim_cuphy_pdsch.hpp"

#include "pycuphy_channel_est.hpp"
#include "pycuphy_noise_intf_est.hpp"
#include "pycuphy_channel_eq.hpp"
#include "pycuphy_cfo_ta_est.hpp"
#include "pycuphy_ldpc.hpp"
#include "pycuphy_crc_check.hpp"
#include "pycuphy_rsrp.hpp"

#include "pycuphy_util.hpp"

#define ASIM_PYCUPHY_PUSCH_DATA_OUT_BUFFER_MAX_UE 384
// See PHY_PUSCH_MAX_BYTES_PER_TB in aerial_sdk (aka cuBB)
#define ASIM_PYCUPHY_CUPHY_PUSCH_MAX_BYTES_PER_TB 311386
// see CUPHY_PUSCH_MAX_MIMO in aerial_sdk (aka cuBB)
#define ASIM_PYCUPHY_CUPHY_PUSCH_MAX_MIMO 16
// see PHY_PUSCH_MAX_CB_PER_TB in aerial_sdk (aka cuBB)
#define ASIM_PYCUPHY_CUPHY_PUSCH_MAX_CB_PER_TB 148

using namespace cuphy;
using namespace pycuphy;

namespace asim_cuphy {
using complex = aerialsim::ChannelsValueType;

static constexpr uint32_t LINEAR_ALLOC_PAD_BYTES = 128;

struct PuschPycuchyChEstParams {
  uint8_t enableCfoCorrection = 0;
  uint8_t enableToEstimation = 0;
  uint8_t enablePuschTdi = 1;
  uint8_t enableDftSOfdm = 0;
  uint8_t enableMassiveMIMO = 1;
  uint8_t ldpcEarlyTermination = 0;
  uint8_t ldpcUseHalf = 1;
  uint8_t ldpcAlgoIndex = 0;
  uint32_t ldpcFlags = CUPHY_LDPC_DECODE_CHOOSE_THROUGHPUT;
  cuphyPuschLdpcKernelLaunch_t ldpcKernelLaunch =
      PUSCH_RX_ENABLE_DRIVER_LDPC_LAUNCH;
  cuphyLdpcMaxItrAlgoType_t ldpcMaxNumItrAlgo =
      LDPC_MAX_NUM_ITR_ALGO_TYPE_FIXED;
  uint8_t fixedMaxNumLdpcItrs = 10;
  float ldpcClampValue = 128;
  uint8_t polarDcdrListSz = 8;
  cuphyPuschChEstAlgoType_t chEstAlgo =
      PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST;
  cuphyPuschEqCoefAlgoType_t eqCoeffAlgo =
      PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW;
  uint8_t enablePerPrgChEst = 0;
  uint8_t enableRssiMeasurement = 1;
  uint8_t enableSinrMeasurement = 1;
  uint8_t enableCsiP2Fapiv3 = 0;
  int stream_priority = 0; // PUSCH_STREAM_PRIORITY;
  uint16_t nMaxCellsPerSlot = 1;
  uint32_t nMaxTbs = 0;
  uint8_t nMaxTbPerNode = 32; // sizes the LDPC decode descriptors; must be > 0
  uint32_t nMaxCbsPerTb = 0;
  uint32_t nMaxTotCbs = 0;
  uint32_t nMaxRx = 16;
  uint32_t nMaxPrb = 273;
  uint8_t enableDeviceGraphLaunch = 0;
  uint8_t enableEarlyHarq = 0;
  int32_t earlyHarqProcNodePriority = 0;
  uint8_t chEstDuration = 2; // Default to 2 us. other configuration is 1 us
};

struct PyCuphyPuschDataOutBuffers {
  cuphy::buffer<uint32_t, cuphy::pinned_alloc> harqBufferSizeInBytes;
  cuphy::buffer<uint32_t, cuphy::pinned_alloc> bCbCrcs;
  cuphy::buffer<uint32_t, cuphy::pinned_alloc> bTbCrcs;
  cuphy::buffer<uint8_t, cuphy::pinned_alloc> bTbPayloads;
  cuphy::buffer<uint32_t, cuphy::pinned_alloc> bStartOffsetsCbCrc;
  cuphy::buffer<uint32_t, cuphy::pinned_alloc> bStartOffsetsTbCrc;
  cuphy::buffer<uint32_t, cuphy::pinned_alloc> bStartOffsetsTbPayload;
  cuphy::buffer<float, cuphy::pinned_alloc> bTaEsts;
  cuphy::buffer<float, cuphy::pinned_alloc> bRssi;
  cuphy::buffer<float, cuphy::pinned_alloc> bRsrp;
  cuphy::buffer<float, cuphy::pinned_alloc> bNoiseVarPreEq;
  cuphy::buffer<float, cuphy::pinned_alloc> bNoiseVarPostEq;
  cuphy::buffer<float, cuphy::pinned_alloc> bSinrPreEq;
  cuphy::buffer<float, cuphy::pinned_alloc> bSinrPostEq;
  cuphy::buffer<float, cuphy::pinned_alloc> bCfoHz;
  cuphy::buffer<uint8_t, cuphy::pinned_alloc> bHarqDetectionStatus;
  cuphy::buffer<uint8_t, cuphy::pinned_alloc> bCsiP1DetectionStatus;
  cuphy::buffer<uint8_t, cuphy::pinned_alloc> bCsiP2DetectionStatus;
};

class ASIM_EXPORT PycuphyPuschPipeline final {
public:
  PycuphyPuschPipeline(const cudaStream_t &puschCudaStream,
                       const std::vector<int> &phyCellId, uint16_t nRxAnt,
                       PuschPycuchyChEstParams &puschPycuchyChEstParams);

  ~PycuphyPuschPipeline();

  // Setup dynamic parameters to do setup for PHASE 1
  //  Used to build input data from h5 for unit tests
  void buildPuschRxInputData(std::vector<cuphyTensorPrm_t> &tPrmDataRxVec);
  void buildPuschRxInputData(const matx::tensor_t<complex, 4> &mRxSignal,
                             std::vector<cudaStream_t> &streams_);

  void setupPyAerialPuschDynParamsPhase1(
      const aerialsim::Config &config, const getCuphyPdschApi &asimPdschApi,
      const std::vector<cuphyPuschDmrsPrm_t> &dmrsPrmVec);
  // Setup dynamic parameters to do setup for PHASE 2
  void
  setupPyAerialPuschDynParamsPhase2(std::vector<uint8_t *> &harqBuffersInOut);

  // Accessors
  const cuphyPuschDataOut_t *getCuphyPuschDataOut() { return &m_puschDataOut; }
  cuphyPuschUePrm_t *getCuphyPuschUePrm();

  // Logging slot results

  void printSlotResults(
      const char *dir, const uint32_t batch, const uint32_t slot,
      asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      const cuphyPuschDataOut_t *&pCuphyPuschDataOut,
      const std::vector<uint32_t> &cids_be_ui_mapping,
      const std::vector<uint32_t> &uids_be_ui_mapping);

  // Channel Estimator
  void runEstimator();
  // Access channel estimates
  const std::vector<cuphy::tensor_ref> &getPuschcuPhyChChEst() const {
    return m_pycuphyPuschChnlEst->getChEst();
  }
  const std::vector<cuphy::tensor_ref> &getPuschcuPhyChLsChEst() const {
    return m_pycuphyPuschChnlEst->getLsChEst();
  }
  const std::vector<cuphy::tensor_ref> &getPuschcuPhyChDmrsDelayMean() const {
    return m_pycuphyPuschChnlEst->getDmrsDelayMean();
  }

  // Update channel estimates (e.g. using ML estimates)
  void update_channel_estimates(
      const std::vector<cuphy::tensor_device> &new_channels);

  // Noise Estimator
  void runNoiseEstimator();
  // Access noise estimates
  const cuphy::tensor_ref &getPuschNoiseVarPreEq() const {
    return m_pycuphyNoiseIntfEst->getInfoNoiseVarPreEq();
  };
  const cuphy::tensor_ref &getPuschNoiseIntfEstInterCtaSyncCnt() const {
    return m_pycuphyNoiseIntfEst->getInfoNoiseIntfEstInterCtaSyncCnt();
  }
  const std::vector<cuphy::tensor_ref> &getPuschLwInv() const {
    return m_pycuphyNoiseIntfEst->getInfoLwInv();
  }

  // Channel equalizer
  void runEqualizer();
  // Access the equalizer result
  const std::vector<cuphy::tensor_ref> &getPuschChEqCoef() const {
    return m_pycuphyPuschChnlEq->getChEqCoef();
  };
  const std::vector<cuphy::tensor_ref> &getPuschReeDiagInv() const {
    return m_pycuphyPuschChnlEq->getReeDiagInv();
  }
  const std::vector<cuphy::tensor_ref> &getPuschDataEq() const {
    return m_pycuphyPuschChnlEq->getDataEq();
  }
  const std::vector<cuphy::tensor_ref> &getPuschLlr() const {
    return m_pycuphyPuschChnlEq->getLlr();
  }
  const std::vector<cuphy::tensor_ref> &getPuschLlrCdm1() const {
    return m_pycuphyPuschChnlEq->getLlrCdm1();
  }

  // CfoTA estimator
  void runCfoTaEstimator();
  // results
  const std::vector<cuphy::tensor_ref> &getpycuPhyTCfoEstVec() const {
    return m_pycuPhyCfoTaEst->getCfoEst();
  }
  const cuphy::tensor_ref &getpycuPhytCfoHz() const {
    return m_pycuPhyCfoTaEst->getCfoHz();
  }
  const cuphy::tensor_ref &getpycuPhytTaEst() const {
    return m_pycuPhyCfoTaEst->getTaEst();
  }
  const cuphy::tensor_ref &getpycuPhytCfoPhaseRot() const {
    return m_pycuPhyCfoTaEst->getCfoPhaseRot();
  }
  const cuphy::tensor_ref &getpycuPhytTaPhaseRot() const {
    return m_pycuPhyCfoTaEst->getTaPhaseRot();
  }

  // derate matcher
  void runDeRateMatcher();

  // LDPC Decoder
  void *runLDPCDecoder();

  // CRC Checker
  void runCrcChecker();

  // RSRP Estimator
  void runRsrpEstimator();
  // RSRP Estimator results
  const cuphy::tensor_ref &getpycuPhyRsrp() const {
    return m_pycuPhyRsrpEst->getRsrp();
  }
  const cuphy::tensor_ref &getpycuPhyNoiseIntVarPostEq() const {
    return m_pycuPhyRsrpEst->getNoiseIntVarPostEq();
  }
  const cuphy::tensor_ref &getpycuPhySinrPreEq() const {
    return m_pycuPhyRsrpEst->getSinrPreEq();
  }
  const cuphy::tensor_ref &getpycuPhySinrPostEq() const {
    return m_pycuPhyRsrpEst->getSinrPostEq();
  }

  static void
  getPuschChestParams(PuschPycuchyChEstParams &puschPycuchyChEstParams);

  const cuphyPuschStatPrms_t &getPuschStatPrms() const {
    return m_puschStatPrms;
  }

  void debugDump(uint32_t slot);

  void cleanup();

private:
  void
  displayPuschChestParams(PuschPycuchyChEstParams &puschPycuchyChEstParams);

  void
  initPuschStatParams(const PuschPycuchyChEstParams &puschPycuchyChEstParams);
  void initPyCuphyPuschDataOutBuffers();
  void memsetPyCuphytPuschDataOutBuffers();

  // members
  cudaStream_t m_puschCudaStream;
  cuphyTracker_t m_puschTracker;
  cuphy::tensor_device m_WFreq, m_WFreq4, m_WFreqSmall, m_ShiftSeq,
      m_UnShiftSeq, m_ShiftSeq4, m_UnShiftSeq4;
  cuphyTensorPrm_t m_PrmWFreq, m_PrmWFreq4, m_PrmWFreqSmall, m_PrmShiftSeq,
      m_PrmUnShiftSeq, m_PrmShiftSeq4, m_PrmUnShiftSeq4;
  cuphyPuschRkhsPrms_t m_puschRkhsPrms;
  std::vector<cuphyCellStatPrm_t> m_cellStatPrmVec;
  std::vector<cuphyPuschCellStatPrm_t> m_puschCellStatPrmVec;
  cuphyPuschStatDbgPrms_t m_dbgPrm;
  std::string m_bOutputFileName;
  cudaEvent_t m_subSlotCompletedEvent;
  cudaEvent_t m_waitCompletedSubSlotEvent;
  cudaEvent_t m_waitCompletedFullSlotEvent;
  cuphy::buffer<uint32_t, cuphy::device_alloc> m_bSymRxStatus;
  cuphyPuschStatPrms_t m_puschStatPrms{};

  // dynamic param members
  std::vector<cuphyPuschCellDynPrm_t> m_CellPrms;
  std::vector<cuphyPuschUeGrpPrm_t> m_UeGrpPrms;
  std::vector<cuphyPuschUePrm_t> m_UePrms;

  cuphy::linear_alloc<LINEAR_ALLOC_PAD_BYTES, cuphy::device_alloc>
      m_LinearAlloc;
  std::vector<cuphy::tensor_ref> m_dataIn;

  std::vector<cuphyTensorPrm_t> m_DataRx;
  cuphyPuschDataIn_t m_puschDatIn;

  PyCuphyPuschDataOutBuffers m_puschDataOutBuffers;
  cuphyPuschDataOut_t m_puschDataOut;

  cuphy::buffer<uint8_t *, cuphy::pinned_alloc> m_bHarqBufferPtrs;
  cuphyPuschDataInOut_t m_puschDataInOut;
  cuphyPuschStatusOut_t m_puschStatusOutput;

  cuphyPuschDynDbgPrms_t m_puschDynDbgPrms;

  cuphyPuschCellGrpDynPrm_t m_cellGrpDynParams;
  cuphyPuschDynPrms_t m_puschDynPrms;

  pycuphy::PuschParams m_pycuphyPpuschParams;

  // Channel estimator
  std::unique_ptr<pycuphy::ChannelEstimator> m_pycuphyPuschChnlEst;

  // Noise estimator
  std::unique_ptr<pycuphy::NoiseIntfEstimator> m_pycuphyNoiseIntfEst;

  // Channel equalizer
  std::unique_ptr<pycuphy::ChannelEqualizer> m_pycuphyPuschChnlEq;

  // CfoTA estimator
  std::unique_ptr<pycuphy::CfoTaEstimator> m_pycuPhyCfoTaEst;

  // LDPC de rate matcher
  std::unique_ptr<pycuphy::LdpcDerateMatch> m_pycuPhyLdpcDerateMatch;

  // LDPC Decoder
  std::unique_ptr<pycuphy::LdpcDecoder> m_pycuPhyLDPCdecoder;
  // LDPC Decoder output address on device
  void *m_pycuPhyLDPCOutput;

  // CRC Checker
  std::unique_ptr<pycuphy::CrcChecker> m_pycuPhyCrcChecker;

  // RSRP Estimator
  std::unique_ptr<pycuphy::RsrpEstimator> m_pycuPhyRsrpEst;
};
} // namespace asim_cuphy
