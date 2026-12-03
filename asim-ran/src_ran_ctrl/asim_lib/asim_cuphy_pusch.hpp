// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <mutex>
#include <memory>
#include <queue>
#include <condition_variable>
#include <bitset>
#include <map>
#include <tuple>
#include "hdf5hpp.hpp"

#pragma once

#include "cuphy_api.h"
#include "cuphy.hpp"
#include "cuphy_internal.h"
#include "cuphy_channels.hpp"
// #include "pusch_rx.hpp"
#include "asim.hpp"
#include "asim_common_utils.hpp"

#define ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE 384
// See PHY_PUSCH_MAX_BYTES_PER_TB in aerial_sdk (aka cuBB)
#define ASIM_CUPHY_PUSCH_MAX_BYTES_PER_TB 311386
// see CUPHY_PUSCH_MAX_MIMO in aerial_sdk (aka cuBB)
#define ASIM_CUPHY_PUSCH_MAX_MIMO 16
// see PHY_PUSCH_MAX_CB_PER_TB in aerial_sdk (aka cuBB)
#define ASIM_CUPHY_PUSCH_MAX_CB_PER_TB 148

namespace asim_cuphy {

using complex = aerialsim::ChannelsValueType;

struct puschUeGrpPara {
  int cellPrmIdx;
  uint16_t startPrb;
  uint16_t nPrb;
  uint16_t prgSize;
  uint16_t dmrsSymLocBmsk;
  uint16_t rssiSymLocBmsk;
  uint8_t puschStartSym;
  uint8_t nPuschSym;
  uint16_t ulDmrsScramblingId;
  std::vector<uint16_t> uePrmIdxs;
  uint8_t dmrsAddlnPos;    // seems not deprecated (used in pusch but not pdsch)
  uint8_t dmrsMaxLen;      //
  uint16_t nUplinkStreams; // number of UL streams for cuPHY. May be less than
                           // rxAnt if BF applied
};

struct puschUePara {
  int ueGrpPrmIdx;
  uint8_t scid;
  uint16_t dmrsPortBmsk;
  uint16_t targetCodeRate;
  uint8_t qamModOrder;
  uint8_t mcsIndex; // not used in cuphy
  uint32_t TBSize;  // in byte
  uint8_t rv;
  uint16_t rnti;
  uint16_t dataScramId;
  uint8_t nUeLayers;
  uint8_t ndi;
  uint8_t harqProcessId;
  uint8_t maxLayers;

  uint8_t uciOnPusch = 0;               // not supported
  uint8_t debug_d_derateCbsIndices = 0; // not supported
};

struct puschDataInOut {
  std::vector<uint8_t *> harqBuffersInOut;
};

struct puschDataOut {
  uint32_t totNumTbs;
  uint32_t totNumCbs;
  uint32_t totNumPayloadBytes;
  uint32_t totNumUciSegs;
};

struct getCuphyPuschApi {
  int nCells;
  std::vector<puschUeGrpPara> ueGrpPara;
  std::vector<puschUePara> uePara;
  std::vector<cuphy::tensor_ref> dataIn;
  puschDataInOut dataInOut;
  puschDataOut dataOut; // data out is handled in static api

  uint8_t enableApiLogging;
};

struct _puschDataOutBuffers {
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

template <typename T>
inline cuphy::tensor_device statPrmsTensorFromNumpy(
    const py::array &py_array, cuphyDataType_t convertToType,
    cuphy::tensor_flags tensorDescFlags = cuphy::tensor_flags::align_default,
    cudaStream_t cuStream = 0) {
  py::array_t<T, py::array::f_style | py::array::forcecast> array = py_array;
  py::buffer_info buf = array.request();

  cuphy::tensor_pinned h_array_tensor;
  cuphy::tensor_device d_array_tensor;

  cuphyDataType_t tempType = convertToType;
  if (convertToType == CUPHY_C_16F)
    tempType = CUPHY_C_32F;

  int rank = buf.ndim;
  switch (rank) {

  case 2:
    h_array_tensor =
        cuphy::tensor_device(buf.ptr, tempType, buf.shape[0], buf.shape[1],
                             cuphy::tensor_flags::align_tight);
    d_array_tensor = cuphy::tensor_device(convertToType, buf.shape[0],
                                          buf.shape[1], tensorDescFlags);
    break;

  case 3:
    h_array_tensor =
        cuphy::tensor_device(buf.ptr, tempType, buf.shape[0], buf.shape[1],
                             buf.shape[2], cuphy::tensor_flags::align_tight);
    d_array_tensor =
        cuphy::tensor_device(convertToType, buf.shape[0], buf.shape[1],
                             buf.shape[2], tensorDescFlags);
    break;

  default:
    THROW_AERIAL_SIM_EXCEPTION(
        "Dimesion error for channel estimation filters or sequences!");
    break;
  }

  d_array_tensor.convert(h_array_tensor, cuStream); // checked
  CUDA_CHECK(cudaStreamSynchronize(cuStream));

  return d_array_tensor;
}

static cuphyPuschStatPrms_t getPuschStatPrmsFromPython(
    const py::object &statPrms, cuphy::tensor_device &WFreqTensor,
    cuphy::tensor_device &WFreq4Tensor, cuphy::tensor_device &WFreqSmallTensor,
    cuphy::tensor_device &shiftSeqTensor,
    cuphy::tensor_device &unshiftSeqTensor,
    cuphy::tensor_device &shiftSeq4Tensor,
    cuphy::tensor_device &unshiftSeq4Tensor,
    std::vector<cuphyCellStatPrm_t> &vCellStatPrms,
    std::string &debug_file_name, cuphyPuschStatPrms_t &puschStatPrms,
    cudaStream_t cuStream) {

  // GPU memory footprint tracking
  // puschTracker.pMemoryFootprint = nullptr;
  // puschStatPrms.pOutInfo        = &puschTracker;

  puschStatPrms.enableMassiveMIMO = 1;
  puschStatPrms.enableCfoCorrection =
      statPrms.attr("enableCfoCorrection").cast<uint8_t>();
  puschStatPrms.enableToEstimation =
      statPrms.attr("enableToEstimation").cast<uint8_t>();
  puschStatPrms.enablePuschTdi =
      statPrms.attr("enablePuschTdi").cast<uint8_t>();
  puschStatPrms.enableDftSOfdm =
      statPrms.attr("enableDftSOfdm").cast<uint8_t>();
  puschStatPrms.enableTbSizeCheck =
      statPrms.attr("enableTbSizeCheck").cast<uint8_t>();
  puschStatPrms.stream_priority = statPrms.attr("stream_priority").cast<int>();
  puschStatPrms.ldpcEarlyTermination =
      statPrms.attr("ldpcEarlyTermination").cast<uint8_t>();
  puschStatPrms.ldpcUseHalf = statPrms.attr("ldpcUseHalf").cast<uint8_t>();
  puschStatPrms.ldpcAlgoIndex = statPrms.attr("ldpcAlgoIndex").cast<uint8_t>();
  puschStatPrms.ldpcFlags = statPrms.attr("ldpcFlags").cast<uint32_t>();
  puschStatPrms.ldpcKernelLaunch = static_cast<cuphyPuschLdpcKernelLaunch_t>(
      statPrms.attr("ldpcKernelLaunch").cast<uint32_t>());
  puschStatPrms.ldpcMaxNumItrAlgo =
      cuphyLdpcMaxItrAlgoType_t::LDPC_MAX_NUM_ITR_ALGO_TYPE_FIXED,
  puschStatPrms.fixedMaxNumLdpcItrs = 10;
  puschStatPrms.ldpcClampValue = statPrms.attr("ldpcClampValue").cast<float>();
  puschStatPrms.enablePerPrgChEst =
      statPrms.attr("enablePerPrgChEst").cast<uint8_t>();
  puschStatPrms.enableRssiMeasurement =
      statPrms.attr("enableRssiMeasurement").cast<uint8_t>();
  puschStatPrms.enableSinrMeasurement =
      statPrms.attr("enableSinrMeasurement").cast<uint8_t>();
  puschStatPrms.nMaxCells = statPrms.attr("nMaxCells").cast<uint16_t>();
  puschStatPrms.nMaxCellsPerSlot =
      statPrms.attr("nMaxCellsPerSlot").cast<uint16_t>();
  puschStatPrms.nMaxTbs = statPrms.attr("nMaxTbs").cast<uint32_t>();
  puschStatPrms.nMaxTbPerNode = statPrms.attr("nMaxTbPerNode").cast<uint8_t>();
  puschStatPrms.nMaxCbsPerTb = statPrms.attr("nMaxCbsPerTb").cast<uint32_t>();
  puschStatPrms.nMaxTotCbs = statPrms.attr("nMaxTotCbs").cast<uint32_t>();
  puschStatPrms.nMaxRx = statPrms.attr("nMaxRx").cast<uint32_t>();
  puschStatPrms.nMaxPrb = statPrms.attr("nMaxPrb").cast<uint32_t>();
  puschStatPrms.nMaxLdpcHetConfigs = 64;
  puschStatPrms.polarDcdrListSz = 8;
  puschStatPrms.eqCoeffAlgo = static_cast<cuphyPuschEqCoefAlgoType_t>(
      py::tuple(statPrms.attr("eqCoeffAlgo").attr("value"))[0].cast<int>());
  puschStatPrms.chEstAlgo = static_cast<cuphyPuschChEstAlgoType_t>(
      py::tuple(statPrms.attr("chEstAlgo").attr("value"))[0].cast<int>());
  puschStatPrms.enableEarlyHarq = 0;
  puschStatPrms.enableDeviceGraphLaunch = 0;
  puschStatPrms.earlyHarqProcNodePriority = 0;
  puschStatPrms.pSymRxStatus = nullptr;
  puschStatPrms.enableCsiP2Fapiv3 = 0;
  puschStatPrms.pPuschRkhsPrms = nullptr;

  CUDA_CHECK_EXCEPTION(cudaEventCreate(&puschStatPrms.subSlotCompletedEvent));
  CUDA_CHECK_EXCEPTION(
      cudaEventCreate(&puschStatPrms.waitCompletedSubSlotEvent));
  CUDA_CHECK_EXCEPTION(
      cudaEventCreate(&puschStatPrms.waitCompletedFullSlotEvent));

  // // For now, it is assumed all Rx symbols are ready in dataset, hence
  // symStats initialized with 1 std::vector<uint32_t>
  // symStats(OFDM_SYMBOLS_PER_SLOT, SYM_RX_DONE); bSymRxStatus =
  // std::move(cuphy::buffer<uint32_t, cuphy::device_alloc>(symStats));
  // puschStatPrms.pSymRxStatus = static_cast<uint32_t
  // const*>(bSymRxStatus.addr());

  // tDataRx.resize(puschStatPrms.nMaxCells);
  // tRefTDataRx.resize(puschStatPrms.nMaxCells);

  puschStatPrms.pWFreq = new cuphyTensorPrm_t;
  puschStatPrms.pWFreq4 = new cuphyTensorPrm_t;
  puschStatPrms.pWFreqSmall = new cuphyTensorPrm_t;
  puschStatPrms.pShiftSeq = new cuphyTensorPrm_t;
  puschStatPrms.pUnShiftSeq = new cuphyTensorPrm_t;
  puschStatPrms.pShiftSeq4 = new cuphyTensorPrm_t;
  puschStatPrms.pUnShiftSeq4 = new cuphyTensorPrm_t;

  py::array WFreq = statPrms.attr("WFreq");
  py::array WFreq4 = statPrms.attr("WFreq4");
  py::array WFreqSmall = statPrms.attr("WFreqSmall");
  py::array shiftSeq = statPrms.attr("ShiftSeq");
  py::array unshiftSeq = statPrms.attr("UnShiftSeq");
  py::array shiftSeq4 = statPrms.attr("ShiftSeq4");
  py::array unshiftSeq4 = statPrms.attr("UnShiftSeq4");

  WFreqTensor = statPrmsTensorFromNumpy<float>(
      WFreq, CUPHY_R_32F, cuphy::tensor_flags::align_tight, cuStream);
  WFreq4Tensor = statPrmsTensorFromNumpy<float>(
      WFreq4, CUPHY_R_32F, cuphy::tensor_flags::align_tight, cuStream);
  WFreqSmallTensor = statPrmsTensorFromNumpy<float>(
      WFreqSmall, CUPHY_R_32F, cuphy::tensor_flags::align_tight, cuStream);

  puschStatPrms.pWFreq->desc = WFreqTensor.desc().handle();
  puschStatPrms.pWFreq->pAddr = WFreqTensor.addr();

  puschStatPrms.pWFreq4->desc = WFreq4Tensor.desc().handle();
  puschStatPrms.pWFreq4->pAddr = WFreq4Tensor.addr();

  puschStatPrms.pWFreqSmall->desc = WFreqSmallTensor.desc().handle();
  puschStatPrms.pWFreqSmall->pAddr = WFreqSmallTensor.addr();

  shiftSeqTensor = statPrmsTensorFromNumpy<std::complex<float>>(
      shiftSeq, CUPHY_C_16F, cuphy::tensor_flags::align_tight, cuStream);
  unshiftSeqTensor = statPrmsTensorFromNumpy<std::complex<float>>(
      unshiftSeq, CUPHY_C_16F, cuphy::tensor_flags::align_tight, cuStream);
  shiftSeq4Tensor = statPrmsTensorFromNumpy<std::complex<float>>(
      shiftSeq4, CUPHY_C_16F, cuphy::tensor_flags::align_tight, cuStream);
  unshiftSeq4Tensor = statPrmsTensorFromNumpy<std::complex<float>>(
      unshiftSeq4, CUPHY_C_16F, cuphy::tensor_flags::align_tight, cuStream);

  puschStatPrms.pShiftSeq->desc = shiftSeqTensor.desc().handle();
  puschStatPrms.pShiftSeq->pAddr = shiftSeqTensor.addr();

  puschStatPrms.pUnShiftSeq->desc = unshiftSeqTensor.desc().handle();
  puschStatPrms.pUnShiftSeq->pAddr = unshiftSeqTensor.addr();

  puschStatPrms.pShiftSeq4->desc = shiftSeq4Tensor.desc().handle();
  puschStatPrms.pShiftSeq4->pAddr = shiftSeq4Tensor.addr();

  puschStatPrms.pUnShiftSeq4->desc = unshiftSeq4Tensor.desc().handle();
  puschStatPrms.pUnShiftSeq4->pAddr = unshiftSeq4Tensor.addr();

  // CellStatPrms
  const py::list cellStatPrm = statPrms.attr("cellStatPrms");
  uint16_t nCells = cellStatPrm.size();

  // cuphyCellStatPrm_t* pCellStatPrms   = new cuphyCellStatPrm_t[nCells];
  vCellStatPrms.resize(nCells);
  puschStatPrms.pCellStatPrms = vCellStatPrms.data();

  auto &pCellStatPrms = puschStatPrms.pCellStatPrms;

  for (int cell_id = 0; cell_id < nCells; cell_id++) {

    const py::object cell_static_params = cellStatPrm[cell_id];

    pCellStatPrms[cell_id].phyCellId =
        cell_static_params.attr("phyCellId").cast<uint16_t>();
    pCellStatPrms[cell_id].nRxAnt =
        cell_static_params.attr("nRxAnt").cast<uint16_t>();
    pCellStatPrms[cell_id].nTxAnt =
        cell_static_params.attr("nTxAnt").cast<uint16_t>();
    pCellStatPrms[cell_id].nPrbUlBwp =
        cell_static_params.attr("nPrbUlBwp").cast<uint16_t>();
    pCellStatPrms[cell_id].nPrbDlBwp =
        cell_static_params.attr("nPrbDlBwp").cast<uint16_t>();
    pCellStatPrms[cell_id].mu = cell_static_params.attr("mu").cast<uint8_t>();
    if (pCellStatPrms[cell_id].mu > 1) {
      THROW_AERIAL_SIM_EXCEPTION("Unsupported numerology value!");
    }

    pCellStatPrms[cell_id].pPuschCellStatPrms = new cuphyPuschCellStatPrm_t;
    try { // TODO: UCI is not supported
      const py::object puschCellStatPrms =
          cell_static_params.attr("puschCellStatPrms");

      pCellStatPrms[cell_id].pPuschCellStatPrms->nCsirsPorts =
          puschCellStatPrms.attr("nCsirsPorts").cast<uint8_t>();
      pCellStatPrms[cell_id].pPuschCellStatPrms->N1 =
          puschCellStatPrms.attr("N1").cast<uint8_t>();
      pCellStatPrms[cell_id].pPuschCellStatPrms->N2 =
          puschCellStatPrms.attr("N2").cast<uint8_t>();
      pCellStatPrms[cell_id].pPuschCellStatPrms->csiReportingBand =
          puschCellStatPrms.attr("csiReportingBand").cast<uint8_t>();
      pCellStatPrms[cell_id].pPuschCellStatPrms->codebookType =
          puschCellStatPrms.attr("codebookType").cast<uint8_t>();
      pCellStatPrms[cell_id].pPuschCellStatPrms->codebookMode =
          puschCellStatPrms.attr("codebookMode").cast<uint8_t>();
      pCellStatPrms[cell_id].pPuschCellStatPrms->isCqi =
          puschCellStatPrms.attr("isCqi").cast<uint8_t>();
      pCellStatPrms[cell_id].pPuschCellStatPrms->isLi =
          puschCellStatPrms.attr("isLi").cast<uint8_t>();
      pCellStatPrms[cell_id].pPucchCellStatPrms = nullptr;
      // FAPIv3 method for computing CSI-P2 size:
      pCellStatPrms[cell_id].pPuschCellStatPrms->nCsi2Maps =
          0; // number of maps used to compute CSI-P2 size
      pCellStatPrms[cell_id].pPuschCellStatPrms->pCsi2MapBuffer =
          nullptr; // pointer to GPU buffer containing all CSI-P2 maps
      pCellStatPrms[cell_id].pPuschCellStatPrms->pCsi2MapPrm =
          nullptr; // pointer to GPU buffer contaiing CSI-P2 map paramaters
    } catch (...) {
      pCellStatPrms[cell_id].pPuschCellStatPrms->nCsirsPorts = 4;
      pCellStatPrms[cell_id].pPuschCellStatPrms->N1 = 2;
      pCellStatPrms[cell_id].pPuschCellStatPrms->N2 = 1;
      pCellStatPrms[cell_id].pPuschCellStatPrms->csiReportingBand = 0;
      pCellStatPrms[cell_id].pPuschCellStatPrms->codebookType = 0;
      pCellStatPrms[cell_id].pPuschCellStatPrms->codebookMode = 1;
      pCellStatPrms[cell_id].pPuschCellStatPrms->isCqi = 0;
      pCellStatPrms[cell_id].pPuschCellStatPrms->isLi = 0;
      pCellStatPrms[cell_id].pPucchCellStatPrms = nullptr;
      // FAPIv3 method for computing CSI-P2 size:
      pCellStatPrms[cell_id].pPuschCellStatPrms->nCsi2Maps =
          0; // number of maps used to compute CSI-P2 size
      pCellStatPrms[cell_id].pPuschCellStatPrms->pCsi2MapBuffer =
          nullptr; // pointer to GPU buffer containing all CSI-P2 maps
      pCellStatPrms[cell_id].pPuschCellStatPrms->pCsi2MapPrm =
          nullptr; // pointer to GPU buffer contaiing CSI-P2 map paramaters
    }
  }

  // Next, dbg prms.
  if (std::string(py::str(statPrms.attr("dbg"))) == "None") {
    puschStatPrms.pDbg = nullptr;
  } else {
    puschStatPrms.pDbg = new cuphyPuschStatDbgPrms_t;
    py::object dbg = statPrms.attr("dbg");
    puschStatPrms.pDbg->descrmOn = dbg.attr("descrmOn").cast<uint8_t>();
    puschStatPrms.pDbg->enableApiLogging =
        dbg.attr("enableApiLogging").cast<uint8_t>();
    puschStatPrms.pDbg->forcedNumCsi2Bits = 0;

    if (std::string(py::str(dbg.attr("outFileName"))) == "None") {
      puschStatPrms.pDbg->pOutFileName = nullptr;
    } else {
      debug_file_name = std::string(py::str(dbg.attr("outFileName")));
      puschStatPrms.pDbg->pOutFileName = debug_file_name.c_str();
    }
  }

  return puschStatPrms;
}

static cuphyPuschStatPrms_t getPuschStatPrmsFromPython(
    const py::object &statPrms,
    const std::tuple<cuphy::tensor_device &, cuphy::tensor_device &,
                     cuphy::tensor_device &, cuphy::tensor_device &,
                     cuphy::tensor_device &, cuphy::tensor_device &,
                     cuphy::tensor_device &> &tensors,
    std::vector<cuphyCellStatPrm_t> &vCellStatPrms,
    std::string &debug_file_name, cuphyPuschStatPrms_t &puschStatPrms,
    cudaStream_t cuStream) {

  auto &[WFreqTensor, WFreq4Tensor, WFreqSmallTensor, shiftSeqTensor,
         unshiftSeqTensor, shiftSeq4Tensor, unshiftSeq4Tensor] = tensors;

  return getPuschStatPrmsFromPython(
      statPrms, WFreqTensor, WFreq4Tensor, WFreqSmallTensor, shiftSeqTensor,
      unshiftSeqTensor, shiftSeq4Tensor, unshiftSeq4Tensor, vCellStatPrms,
      debug_file_name, puschStatPrms, cuStream);
}

// forward declarations

class PuschPipeline;
static cuphyPuschStatPrms_t
getPuschStatPrmsFromPython(const py::object &statPrms, PuschPipeline &pipeline,
                           cudaStream_t cuStream);

class PuschPipeline {

public:
  PuschPipeline() : m_LinearAlloc(200000000) {
    initializePuschStatsRx(puschStatPrms);
    initializePuschCellGrpRx(cellGrpDynParams);
  }

  ~PuschPipeline() { destroyPuschRx(); };

  void createPuschRx(const py::object &statPrms, cudaStream_t cuStream);
  void createPuschRx(cudaStream_t cuStream);
  void setupPuschRx(getCuphyPuschApi &puschDynPrmsDesc,
                    cuphyPuschSetupPhase_t puschSetupPhase,
                    cudaStream_t cuStream);
  void runPuschRx(cudaStream_t cuStream);
  void destroyPuschRx();
  void writeDbgBufSynch(cudaStream_t cuStream);
  void initPuschDataOutBuffers();
  void printcuPhyPuschStatPrms(const cuphyPuschStatPrms_t &statPrms);
  void printcuPhyPuschDynPrms(const cuphyPuschDynPrms_t &dynPrms);
  void memsetPuschDataOutBuffers(cudaStream_t cuStream);

  void set_pusch_dyn_para_ul_gnb(const aerialsim::Config &config,
                                 const getCuphyPdschApi asimPdschApi,
                                 const matx::tensor_t<complex, 4> &mRxSignal,
                                 std::vector<cudaStream_t> &streams_);
  void set_pusch_dyn_para_dl_ue(
      const aerialsim::Config &config,
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      const getCuphyPdschApi asimPdschApi,
      const matx::tensor_t<complex, 4> &mRxSignal,
      std::vector<cudaStream_t> &streams_);

  void reset_buffer() { m_LinearAlloc.reset(); };

  getCuphyPuschApi asimPuschCuphyApi;
  _puschDataOutBuffers puschDataOutBuffers;

  friend cuphyPuschStatPrms_t
  getPuschStatPrmsFromPython(const py::object &statPrms,
                             PuschPipeline &pipeline, cudaStream_t cuStream);

  auto &getPuschStatPrms() { return puschStatPrms; }
  // Accessors
  const cuphyPuschDataOut_t *getCuphyPuschDataOut() { return &puschDataOut; }

protected:
  std::string debug_file_name;
  std::vector<cuphyCellStatPrm_t> vCellStatPrms;

  std::tuple<cuphy::tensor_device &, cuphy::tensor_device &,
             cuphy::tensor_device &, cuphy::tensor_device &,
             cuphy::tensor_device &, cuphy::tensor_device &,
             cuphy::tensor_device &>
  getPuschStatTensors() {
    return std::forward_as_tuple(WFreqTensor, WFreq4Tensor, WFreqSmallTensor,
                                 shiftSeqTensor, unshiftSeqTensor,
                                 shiftSeq4Tensor, unshiftSeq4Tensor);
  }

public:
  cuphyPuschDynPrms_t puschDynParams{};

private:
  // corresponds to destroyPuschRx
  static void initializePuschStatsRx(cuphyPuschStatPrms_t &prms) {
    prms.pWFreq = nullptr;
    prms.pWFreq4 = nullptr;
    prms.pWFreqSmall = nullptr;
    prms.pShiftSeq = nullptr;
    prms.pUnShiftSeq = nullptr;
    prms.pShiftSeq4 = nullptr;
    prms.pUnShiftSeq4 = nullptr;
    prms.pDbg = nullptr;
    prms.nMaxCells = 0;
  }

  static void initializePuschCellGrpRx(cuphyPuschCellGrpDynPrm_t &prms) {
    prms.pCellPrms = nullptr;
    prms.pUeGrpPrms = nullptr;
    prms.pUePrms = nullptr;
  }

  std::unique_ptr<cuphyPuschRxHndl_t> puschHandle;

  cuphyPuschStatPrms_t puschStatPrms{};
  cuphyPuschCellGrpDynPrm_t cellGrpDynParams{};
  cuphyPuschDataIn_t puschDataIn{};
  std::vector<cuphyTensorPrm_t> tDataRx;
  cuphyPuschStatusOut_t puschStatusOutput{};

  cuphyTracker_t puschTracker{};

  std::vector<cuphy::tensor_ref> tRefTDataRx;

  cuphy::tensor_device WFreqTensor;
  cuphy::tensor_device WFreq4Tensor;
  cuphy::tensor_device WFreqSmallTensor;

  cuphy::tensor_device shiftSeqTensor;
  cuphy::tensor_device unshiftSeqTensor;
  cuphy::tensor_device shiftSeq4Tensor;
  cuphy::tensor_device unshiftSeq4Tensor;

  cuphyPuschDataOut_t puschDataOut{};
  cuphyPuschDataInOut_t puschDataInOut{};

  cuphy::buffer<uint8_t *, cuphy::pinned_alloc> bHarqBufferPtrs = std::move(
      cuphy::buffer<uint8_t *, cuphy::pinned_alloc>(MAX_N_TBS_SUPPORTED));

  static constexpr uint32_t LINEAR_ALLOC_PAD_BYTES = 128;
  cuphy::linear_alloc<LINEAR_ALLOC_PAD_BYTES, cuphy::device_alloc>
      m_LinearAlloc;

  cuphy::buffer<uint32_t, cuphy::device_alloc> bSymRxStatus;

  std::unique_ptr<hdf5hpp::hdf5_file> debugFile;
};

static cuphyPuschStatPrms_t
getPuschStatPrmsFromPython(const py::object &statPrms, PuschPipeline &pipeline,
                           cudaStream_t cuStream) {
  auto tensors = pipeline.getPuschStatTensors();
  auto &puschStatPrms = pipeline.puschStatPrms;
  return getPuschStatPrmsFromPython(statPrms, tensors, pipeline.vCellStatPrms,
                                    pipeline.debug_file_name, puschStatPrms,
                                    cuStream);
}

// helper to transform API format to cuphy pusch style
// dl UE side, use virtual cell
inline void PuschPipeline::set_pusch_dyn_para_dl_ue(
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const getCuphyPdschApi asimPdschApi,
    const matx::tensor_t<complex, 4> &mRxSignal,
    std::vector<cudaStream_t> &streams_) {

  asimPuschCuphyApi.nCells = associations.get_nvirtual_cell();
  asimPuschCuphyApi.ueGrpPara.resize(
      asimPdschApi.uePara.size()); // ueGrp # == DL user number
  asimPuschCuphyApi.uePara.resize(asimPdschApi.uePara.size());

  if (puschStatPrms.nMaxCells < asimPuschCuphyApi.nCells) {
    THROW_AERIAL_SIM_EXCEPTION(
        "cuPHY pipelie setup error: puschStatPrms.nMaxCells < "
        "asimPuschCuphyApi.nCells");
  }

  asimPuschCuphyApi.enableApiLogging = 0; // dyn api logging

  for (int u_idx = 0; u_idx < asimPuschCuphyApi.uePara.size(); u_idx++) {

    auto &puschUePara = asimPuschCuphyApi.uePara[u_idx];

    puschUePara.ueGrpPrmIdx = u_idx; // asimPdschApi.uePara[u_idx].ueGrpPrmIdx;
    puschUePara.scid = asimPdschApi.uePara[u_idx].scid;
    puschUePara.dmrsPortBmsk = asimPdschApi.uePara[u_idx].dmrsPortBmsk;
    puschUePara.targetCodeRate = asimPdschApi.cwPara[u_idx].targetCodeRate;
    puschUePara.qamModOrder = asimPdschApi.cwPara[u_idx].qamModOrder;
    puschUePara.mcsIndex =
        asimPdschApi.cwPara[u_idx].mcsIndex; // mcs index not used in pusch
    puschUePara.TBSize = asimPdschApi.cwPara[u_idx].tbSize;
    puschUePara.rv = asimPdschApi.cwPara[u_idx].rv;
    puschUePara.rnti = asimPdschApi.uePara[u_idx].rnti;
    puschUePara.dataScramId = asimPdschApi.uePara[u_idx].dataScramId;
    puschUePara.nUeLayers = asimPdschApi.uePara[u_idx].nUeLayers;
    puschUePara.ndi = 1;           // NEW tx
    puschUePara.harqProcessId = 0; // hard coded for now
    puschUePara.maxLayers = 4;

    // set ue grp parameter for this ue
    int ueGrp_idx = u_idx; // one ue in one ueg
    int ueGrp_idx_in_pdsch = asimPdschApi.uePara[u_idx].ueGrpPrmIdx;

    auto &puschUeGrpPara = asimPuschCuphyApi.ueGrpPara[ueGrp_idx];

    puschUeGrpPara.cellPrmIdx = asimPdschApi.uePara[u_idx].virtual_cidx;
    puschUeGrpPara.startPrb =
        asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].startPrb;
    puschUeGrpPara.nPrb = asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].nPrb;
    puschUeGrpPara.prgSize = asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].prgSize;
    puschUeGrpPara.dmrsSymLocBmsk =
        asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].dmrsSymLocBmsk;
    puschUeGrpPara.rssiSymLocBmsk =
        asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].dmrsSymLocBmsk;
    puschUeGrpPara.puschStartSym =
        asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].pdschStartSym;
    puschUeGrpPara.nPuschSym =
        asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].nPdschSym;
    // cuPHY keeps PUSCH DMRS scrambling per UE group, so take it from the
    // group's first UE; in our setup all UEs in a cell carry the same one.
    puschUeGrpPara.ulDmrsScramblingId =
        asimPdschApi.uePara[asimPdschApi.ueGrpPara[ueGrp_idx_in_pdsch].uePrmIdxs[0]]
            .dlDmrsScramblingId;
    puschUeGrpPara.dmrsAddlnPos = 1;
    puschUeGrpPara.dmrsMaxLen = 2;

    // UE side takes all streams
    puschUeGrpPara.nUplinkStreams = config.ue_panel_el();

    if (puschUeGrpPara.dmrsSymLocBmsk != 0b00110000001100) {
      THROW_AERIAL_SIM_EXCEPTION(
          "Error: dmrsAddlnPos ( == 1) and dmrsMaxLen (== 2) are hard-coded "
          "for dmrsSymLocBmsk == 0b00110000001100 \n");
    }
    puschUeGrpPara.uePrmIdxs = {(uint16_t)u_idx};
  }

  // setup dataIn tensor_ref and convert to CUPHY_C_16F
  asimPuschCuphyApi.dataIn.resize(asimPuschCuphyApi.nCells); // tensor_ref type
  for (int c_idx = 0; c_idx < asimPuschCuphyApi.nCells; c_idx++) {
    asimPuschCuphyApi.dataIn[c_idx].desc().set(
        static_cast<cuphyDataType_t>(asim_constants::CUPHY_RX_SINGAL_TYPE),
        mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    m_LinearAlloc.alloc(asimPuschCuphyApi.dataIn[c_idx]);

    cuphy::tensor_device input_tensor = cuphy::tensor_device(
        mRxSignal.Data() +
            c_idx * mRxSignal.Size(1) * mRxSignal.Size(2) * mRxSignal.Size(3),
        CUPHY_C_32F, mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    cuphy::tensor_device new_tensor = cuphy::tensor_device(
        asimPuschCuphyApi.dataIn[c_idx].addr(),
        static_cast<cuphyDataType_t>(asim_constants::CUPHY_RX_SINGAL_TYPE),
        mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    new_tensor.convert(input_tensor, streams_[c_idx]);

    // debug
    /*
    typed_tensor<CUPHY_C_16F, pinned_alloc> h_xtf_tensor(new_tensor.layout());
    h_xtf_tensor.convert(new_tensor, streams_[c_idx]);
    CUDA_CHECK(cudaStreamSynchronize(streams_[c_idx]));

    printf("shape: %d, %d, %d \n", mRxSignal.Size(3), mRxSignal.Size(2),
    mRxSignal.Size(1));

    for (int freq_idx = 0; freq_idx < 10; freq_idx++){
        for (int symbol_id = 0; symbol_id < 4; symbol_id++){
            for (int layer_id = 0; layer_id < 2; layer_id++){
        // int symbol_id = 2;
        // int layer_id = 1;
        __half2 gpu_symbol = h_xtf_tensor(freq_idx, symbol_id, layer_id);
        printf("Rx xtf [%d, %d, %d]: %f + 1j * %f \n", freq_idx, symbol_id,
    layer_id, (float)gpu_symbol.x, (float)gpu_symbol.y);
            }
        }
    }
    */
  }

  for (int c_idx = 0; c_idx < asimPuschCuphyApi.nCells; c_idx++) {
    cudaStreamSynchronize(streams_[c_idx]);
  }
}

// helper to transform API format to cuphy pusch style
// reserve for UL GNB side
inline void PuschPipeline::set_pusch_dyn_para_ul_gnb(
    const aerialsim::Config &config, const getCuphyPdschApi asimPdschApi,
    const matx::tensor_t<complex, 4> &mRxSignal,
    std::vector<cudaStream_t> &streams_) {
  // SU-MIMO only
  asimPuschCuphyApi.nCells = asimPdschApi.nCells;
  asimPuschCuphyApi.ueGrpPara.resize(asimPdschApi.ueGrpPara.size());
  asimPuschCuphyApi.uePara.resize(asimPdschApi.uePara.size());

  asimPuschCuphyApi.enableApiLogging = 0; // dyn api logging

  for (int ueGrp_idx = 0; ueGrp_idx < asimPuschCuphyApi.ueGrpPara.size();
       ueGrp_idx++) {

    auto &puschUeGrpPara = asimPuschCuphyApi.ueGrpPara[ueGrp_idx];

    puschUeGrpPara.cellPrmIdx = asimPdschApi.ueGrpPara[ueGrp_idx].cellPrmIdx;
    puschUeGrpPara.startPrb = asimPdschApi.ueGrpPara[ueGrp_idx].startPrb;
    puschUeGrpPara.nPrb = asimPdschApi.ueGrpPara[ueGrp_idx].nPrb;
    puschUeGrpPara.prgSize = asimPdschApi.ueGrpPara[ueGrp_idx].prgSize;
    puschUeGrpPara.dmrsSymLocBmsk =
        asimPdschApi.ueGrpPara[ueGrp_idx].dmrsSymLocBmsk;
    puschUeGrpPara.rssiSymLocBmsk =
        asimPdschApi.ueGrpPara[ueGrp_idx].dmrsSymLocBmsk;
    puschUeGrpPara.puschStartSym =
        asimPdschApi.ueGrpPara[ueGrp_idx].pdschStartSym;
    puschUeGrpPara.nPuschSym = asimPdschApi.ueGrpPara[ueGrp_idx].nPdschSym;
    // cuPHY keeps PUSCH DMRS scrambling per UE group, so take it from the
    // group's first UE; in our setup all UEs in a cell carry the same one.
    puschUeGrpPara.ulDmrsScramblingId =
        asimPdschApi.uePara[asimPdschApi.ueGrpPara[ueGrp_idx].uePrmIdxs[0]]
            .dlDmrsScramblingId;
    puschUeGrpPara.dmrsAddlnPos = 1;
    puschUeGrpPara.dmrsMaxLen = 2;
    puschUeGrpPara.nUplinkStreams = 0; // init
    if (puschUeGrpPara.dmrsSymLocBmsk != 0b00110000001100) {
      THROW_AERIAL_SIM_EXCEPTION(
          "Error: dmrsAddlnPos ( == 1) and dmrsMaxLen (== 2) are hard-coded "
          "for dmrsSymLocBmsk == 0b00110000001100 \n");
    }
    puschUeGrpPara.uePrmIdxs = asimPdschApi.ueGrpPara[ueGrp_idx].uePrmIdxs;
  }

  for (int u_idx = 0; u_idx < asimPuschCuphyApi.uePara.size(); u_idx++) {

    auto &puschUePara = asimPuschCuphyApi.uePara[u_idx];

    puschUePara.ueGrpPrmIdx = asimPdschApi.uePara[u_idx].ueGrpPrmIdx;
    puschUePara.scid = asimPdschApi.uePara[u_idx].scid;
    puschUePara.dmrsPortBmsk = asimPdschApi.uePara[u_idx].dmrsPortBmsk;
    puschUePara.targetCodeRate = asimPdschApi.cwPara[u_idx].targetCodeRate;
    puschUePara.qamModOrder = asimPdschApi.cwPara[u_idx].qamModOrder;
    puschUePara.mcsIndex =
        asimPdschApi.cwPara[u_idx].mcsIndex; // mcs index not used in pusch
    puschUePara.TBSize = asimPdschApi.cwPara[u_idx].tbSize;
    puschUePara.rv = asimPdschApi.cwPara[u_idx].rv;
    puschUePara.rnti = asimPdschApi.uePara[u_idx].rnti;
    puschUePara.dataScramId = asimPdschApi.uePara[u_idx].dataScramId;
    puschUePara.nUeLayers = asimPdschApi.uePara[u_idx].nUeLayers;
    puschUePara.ndi = 0;           // hard coded for now
    puschUePara.harqProcessId = 0; // hard coded for now
    puschUePara.maxLayers = 8;

    if (config.gnb_panel_el() == 4) { // 4T4R, full streams are applied for L1
      asimPuschCuphyApi.ueGrpPara[puschUePara.ueGrpPrmIdx].nUplinkStreams = 4;
    } else if (config.gnb_panel_el() ==
               64) { // 64T64R, after BF, # streams == # layers for L1
      asimPuschCuphyApi.ueGrpPara[puschUePara.ueGrpPrmIdx].nUplinkStreams +=
          puschUePara.nUeLayers;
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "Error: L1 nUplinkStreams not defined for gnb ant == " +
          std::to_string(config.gnb_panel_el()) +
          ". This will be related to BF strategy. \n");
    }
  }

  // setup dataIn tensor_ref and convert to CUPHY_C_16F
  asimPuschCuphyApi.dataIn.resize(asimPuschCuphyApi.nCells); // tensor_ref type
  for (int c_idx = 0; c_idx < asimPuschCuphyApi.nCells; c_idx++) {
    asimPuschCuphyApi.dataIn[c_idx].desc().set(
        static_cast<cuphyDataType_t>(asim_constants::CUPHY_RX_SINGAL_TYPE),
        mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    m_LinearAlloc.alloc(asimPuschCuphyApi.dataIn[c_idx]);

    cuphy::tensor_device input_tensor = cuphy::tensor_device(
        mRxSignal.Data() +
            c_idx * mRxSignal.Size(1) * mRxSignal.Size(2) * mRxSignal.Size(3),
        CUPHY_C_32F, mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    cuphy::tensor_device new_tensor = cuphy::tensor_device(
        asimPuschCuphyApi.dataIn[c_idx].addr(),
        static_cast<cuphyDataType_t>(asim_constants::CUPHY_RX_SINGAL_TYPE),
        mRxSignal.Size(3), mRxSignal.Size(2), mRxSignal.Size(1),
        cuphy::tensor_flags::align_tight);
    new_tensor.convert(input_tensor, streams_[c_idx]);

    // debug
    /*
    typed_tensor<CUPHY_C_16F, pinned_alloc> h_xtf_tensor(new_tensor.layout());
    h_xtf_tensor.convert(new_tensor, streams_[c_idx]);
    CUDA_CHECK(cudaStreamSynchronize(streams_[c_idx]));

    printf("shape: %d, %d, %d \n", mRxSignal.Size(3), mRxSignal.Size(2),
    mRxSignal.Size(1));

    for (int freq_idx = 0; freq_idx < 10; freq_idx++){
        for (int symbol_id = 0; symbol_id < 4; symbol_id++){
            for (int layer_id = 0; layer_id < 2; layer_id++){
        // int symbol_id = 2;
        // int layer_id = 1;
        __half2 gpu_symbol = h_xtf_tensor(freq_idx, symbol_id, layer_id);
        printf("Rx xtf [%d, %d, %d]: %f + 1j * %f \n", freq_idx, symbol_id,
    layer_id, (float)gpu_symbol.x, (float)gpu_symbol.y);
            }
        }
    }
    */
  }

  for (int c_idx = 0; c_idx < asimPuschCuphyApi.nCells; c_idx++) {
    cudaStreamSynchronize(streams_[c_idx]);
  }
}

inline void
PuschPipeline::printcuPhyPuschStatPrms(const cuphyPuschStatPrms_t &statPrms) {

  int nCells = statPrms.nMaxCells;
  printf("======================================\n");
  printf(">>>>cuPHY PUSCH static parameters:\n");
  printf("======================================\n");

  // Parameters common across all cells.
  printf("enableCfoCorrection:        %4d\n", statPrms.enableCfoCorrection);
  printf("enableToEstimation:         %4d\n", statPrms.enableToEstimation);
  printf("enablePuschTdi:             %4d\n", statPrms.enablePuschTdi);
  printf("chEstAlgo:                  %4d\n", statPrms.chEstAlgo);
  printf("enableDftSOfdm:             %4d\n", statPrms.enableDftSOfdm);
  printf("enableTbSizeCheck:          %4d\n", statPrms.enableTbSizeCheck);
  printf("enableMassiveMIMO:               %4d\n", statPrms.enableMassiveMIMO);
  printf("ldpcEarlyTermination:       %4u\n", statPrms.ldpcEarlyTermination);
  printf("ldpcUseHalf:                %4d\n", statPrms.ldpcUseHalf);
  printf("ldpcAlgoIndex:              %4d\n", statPrms.ldpcAlgoIndex);
  printf("ldpcFlags:                  %4d\n", statPrms.ldpcFlags);
  printf("ldpcKernelLaunch:           %4u\n", statPrms.ldpcKernelLaunch);
  printf("ldpcMaxNumItrAlgo:          %4d\n", statPrms.ldpcMaxNumItrAlgo);
  printf("fixedMaxNumLdpcItrs:        %4d\n", statPrms.fixedMaxNumLdpcItrs);
  printf("ldpcClampValue:             %4f\n", statPrms.ldpcClampValue);
  printf("nMaxLdpcHetConfigs:         %4d\n", statPrms.nMaxLdpcHetConfigs);
  printf("polarDcdrListSz:            %4d\n", statPrms.polarDcdrListSz);
  printf("eqCoeffAlgo:                %4u\n", statPrms.eqCoeffAlgo);
  printf("enablePerPrgChEst:          %4d\n", statPrms.enablePerPrgChEst);
  printf("enableRssiMeasurement:      %4d\n", statPrms.enableRssiMeasurement);
  printf("enableSinrMeasurement:      %4d\n", statPrms.enableSinrMeasurement);
  printf("stream_priority:            %4d\n", statPrms.stream_priority);
  printf("nMaxCells:                  %4d\n", statPrms.nMaxCells);
  printf("nMaxCellsPerSlot:           %4u\n", statPrms.nMaxCellsPerSlot);
  printf("nMaxTbs:                    %4d\n", statPrms.nMaxTbs);
  printf("nMaxCbsPerTb:               %4d\n", statPrms.nMaxCbsPerTb);
  printf("nMaxTotCbs:                 %4d\n", statPrms.nMaxTotCbs);
  printf("nMaxRx:                     %4u\n", statPrms.nMaxRx);
  printf("enableEarlyHarq:            %4u\n", statPrms.enableEarlyHarq);
  printf("enableDeviceGraphLaunch:    %4u\n", statPrms.enableDeviceGraphLaunch);
  printf("earlyHarqProcNodePriority:  %4u\n",
         statPrms.earlyHarqProcNodePriority);

  // Cell specific parameters.
  printf("PUSCH static parameters for %d cells\n", nCells);
  cuphyCellStatPrm_t *cellStatPrms = statPrms.pCellStatPrms;
  cuphyPuschStatDbgPrms_t *cellDbgPrms = statPrms.pDbg;
  for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
    printf("  ------------------------------------\n");
    printf("  Cell %d\n", cellIdx);
    printf("  ------------------------------------\n");
    printf("  phyCellId:      %4d\n", cellStatPrms[cellIdx].phyCellId);
    printf("  nRxAnt:         %4d\n", cellStatPrms[cellIdx].nRxAnt);
    printf("  nRxAntSrs:      %4d\n", cellStatPrms[cellIdx].nRxAntSrs);
    printf("  nTxAnt:         %4d\n", cellStatPrms[cellIdx].nTxAnt);
    printf("  nPrbUlBwp:      %4d\n", cellStatPrms[cellIdx].nPrbUlBwp);
    printf("  nPrbDlBwp:      %4d\n", cellStatPrms[cellIdx].nPrbDlBwp);
    printf("  mu:             %4d\n", cellStatPrms[cellIdx].mu);
  }

  // Debug parameters.
  if (cellDbgPrms) {
    printf("\nDBG:\n");
    printf("pOutFileName:      %s\n", cellDbgPrms->pOutFileName);
    printf("descrmOn:          %d\n", cellDbgPrms->descrmOn);
    printf("enableApiLogging:  %d\n", cellDbgPrms->enableApiLogging);
  }
  printf("======================================\n\n");
}

inline void
PuschPipeline::printcuPhyPuschDynPrms(const cuphyPuschDynPrms_t &dynPrms) {
  printf("======================================\n");
  printf("cuPHY PUSCH dynamic parameters:\n");
  printf("======================================\n");
  printf("phase1Stream:               %ld\n", (uint64_t)dynPrms.phase1Stream);
  printf("phase2Stream:               %ld\n", (uint64_t)dynPrms.phase2Stream);
  printf("setupPhase:                 %d\n", dynPrms.setupPhase);
  printf("procModeBmsk:               %lx\n", dynPrms.procModeBmsk);
  printf("waitTimeOutPreEarlyHarqUs:  %d\n", dynPrms.waitTimeOutPreEarlyHarqUs);
  printf("waitTimeOutPostEarlyHarqUs: %d\n",
         dynPrms.waitTimeOutPostEarlyHarqUs);

  const cuphyPuschCellGrpDynPrm_t *pCellGrpDynPrm = dynPrms.pCellGrpDynPrm;
  printf("PUSCH cell group dynamic parameters for %d cells\n",
         pCellGrpDynPrm->nCells);
  for (uint16_t i = 0; i < pCellGrpDynPrm->nCells; i++) {
    printf("  ------------------------------------\n");
    printf("  Cell %d\n", i);
    printf("  ------------------------------------\n");

    cuphyPuschCellDynPrm_t *pCellDynPrm = &pCellGrpDynPrm->pCellPrms[i];
    printf("  pCellPrms:              %p\n", pCellDynPrm);
    printf("  cellPrmStatIdx:         %d\n", pCellDynPrm->cellPrmStatIdx);
    printf("  cellPrmDynIdx:          %d\n", pCellDynPrm->cellPrmDynIdx);
    printf("  slotNum:                %d\n", pCellDynPrm->slotNum);
  }

  printf("PUSCH cell group dynamic parameters for %d UE groups\n",
         pCellGrpDynPrm->nUeGrps);

  for (uint16_t i = 0; i < pCellGrpDynPrm->nUeGrps; i++) {
    printf("  ------------------------------------\n");
    printf("  UE group %d\n", i);
    printf("  ------------------------------------\n");

    const cuphyPuschUeGrpPrm_t *pUeGrpDynPrm = &pCellGrpDynPrm->pUeGrpPrms[i];
    printf("  pUeGrpPrms:             %p\n", pUeGrpDynPrm);
    printf("  pUeGrpDynPrm->pCellPrm: %p\n", pUeGrpDynPrm->pCellPrm);
    printf("  pDmrsDynPrm:            %p\n", pUeGrpDynPrm->pDmrsDynPrm);
    printf("  startPrb:               %d\n", pUeGrpDynPrm->startPrb);
    printf("  nPrb:                   %d\n", pUeGrpDynPrm->nPrb);
    printf("  prgSize:                %d\n", pUeGrpDynPrm->prgSize);
    printf("  nUplinkStreams:         %d\n", pUeGrpDynPrm->nUplinkStreams);
    printf("  puschStartSym:          %d\n", pUeGrpDynPrm->puschStartSym);
    printf("  nPuschSym:              %d\n", pUeGrpDynPrm->nPuschSym);
    printf("  dmrsSymLocBmsk:         %d\n", pUeGrpDynPrm->dmrsSymLocBmsk);
    printf("  rssiSymLocBmsk:         %d\n", pUeGrpDynPrm->rssiSymLocBmsk);
    printf("  nUes:                   %d\n", pUeGrpDynPrm->nUes);

    for (uint16_t j = 0; j < pUeGrpDynPrm->nUes; j++) {
      printf("  pUePrmIdxs:             %d\n", pUeGrpDynPrm->pUePrmIdxs[j]);
    }

    const cuphyPuschDmrsPrm_t *pDmrsDynPrm = pUeGrpDynPrm->pDmrsDynPrm;
    if (pDmrsDynPrm != nullptr) {
      printf("  dmrsAddlnPos:           %d\n", pDmrsDynPrm->dmrsAddlnPos);
      printf("  dmrsMaxLen:             %d\n", pDmrsDynPrm->dmrsMaxLen);
      printf("  nDmrsCdmGrpsNoData:     %d\n", pDmrsDynPrm->nDmrsCdmGrpsNoData);
      printf("  dmrsScrmId:             %d\n", pDmrsDynPrm->dmrsScrmId);
    }
  }

  // Print information for all UEs
  int numUes = pCellGrpDynPrm->nUes;
  printf("PUSCH cell group dynamic parameters for %d UEs\n", numUes);

  for (uint16_t i = 0; i < pCellGrpDynPrm->nUes; i++) {
    printf("  ------------------------------------\n");
    printf("  UE %d\n", i);
    printf("  ------------------------------------\n");

    const cuphyPuschUePrm_t *pUeDynPrm = &pCellGrpDynPrm->pUePrms[i];
    printf("  pUePrms:                %p\n", pUeDynPrm);
    printf("  pUePrms->pUeGrpPrm:     %p\n", pUeDynPrm->pUeGrpPrm);
    printf("  pduBitmap:              %x\n", pUeDynPrm->pduBitmap);
    printf("  ueGrpIdx:               %d\n", pUeDynPrm->ueGrpIdx);
    printf("  enableTfPrcd:           %d\n", pUeDynPrm->enableTfPrcd);
    printf("  puschIdentity:          %d\n", pUeDynPrm->puschIdentity);
    printf("  groupOrSequenceHopping: %d\n", pUeDynPrm->groupOrSequenceHopping);
    printf("  N_symb_slot:            %d\n", pUeDynPrm->N_symb_slot);
    printf("  N_slot_frame:           %d\n", pUeDynPrm->N_slot_frame);
    printf("  lowPaprGroupNumber:     %d\n", pUeDynPrm->lowPaprGroupNumber);
    printf("  lowPaprSequenceNumber:  %d\n", pUeDynPrm->lowPaprSequenceNumber);
    printf("  scid:                   %d\n", pUeDynPrm->scid);
    printf("  dmrsPortBmsk:           %d\n", pUeDynPrm->dmrsPortBmsk);
    printf("  mcsTableIndex:          %d\n", pUeDynPrm->mcsTableIndex);
    printf("  mcsIndex:               %d\n", pUeDynPrm->mcsIndex);
    printf("  targetCodeRate:         %d\n", pUeDynPrm->targetCodeRate);
    printf("  qamModOrder:            %d\n", pUeDynPrm->qamModOrder);
    printf("  TBSize:                 %d\n", pUeDynPrm->TBSize);
    printf("  rv:                     %d\n", pUeDynPrm->rv);
    printf("  rnti:                   %d\n", pUeDynPrm->rnti);
    printf("  dataScramId:            %d\n", pUeDynPrm->dataScramId);
    printf("  nUeLayers:              %d\n", pUeDynPrm->nUeLayers);
    printf("  ndi:                    %d\n", pUeDynPrm->ndi);
    printf("  harqProcessId:          %d\n", pUeDynPrm->harqProcessId);
    printf("  i_lbrm:                 %d\n", pUeDynPrm->i_lbrm);
    printf("  maxLayers:              %d\n", pUeDynPrm->maxLayers);
    printf("  maxQm:                  %d\n", pUeDynPrm->maxQm);
    printf("  n_PRB_LBRM:             %d\n", pUeDynPrm->n_PRB_LBRM);

    if (pUeDynPrm->pUciPrms != nullptr) {
      const cuphyUciOnPuschPrm_t *pUci = pUeDynPrm->pUciPrms;
      printf("  pUciPrms:              %p\n", pUci);
      printf("  nBitsHarq:             %d\n", pUci->nBitsHarq);
      printf("  nBitsCsi1:             %d\n", pUci->nBitsCsi1);
      printf("  alphaScaling:          %d\n", pUci->alphaScaling);
      printf("  betaOffsetHarqAck:     %d\n", pUci->betaOffsetHarqAck);
      printf("  betaOffsetCsi1:        %d\n", pUci->betaOffsetCsi1);
      printf("  betaOffsetCsi2:        %d\n", pUci->betaOffsetCsi2);
      printf("  rankBitOffset:         %d\n", pUci->rankBitOffset);
      printf("  nRanksBits:            %d\n", pUci->nRanksBits);
      printf("  nCsiReports:           %d\n", pUci->nCsiReports);
    }
  }
  printf("======================================\n\n");
}

inline void PuschPipeline::initPuschDataOutBuffers() {

  puschDataOutBuffers.harqBufferSizeInBytes =
      std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bCbCrcs =
      std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_CUPHY_PUSCH_MAX_CB_PER_TB * ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bTbCrcs =
      std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bTbPayloads =
      std::move(cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_CUPHY_PUSCH_MAX_BYTES_PER_TB * 24 * ASIM_CUPHY_PUSCH_MAX_MIMO));
  puschDataOutBuffers.bStartOffsetsCbCrc =
      std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bStartOffsetsTbCrc =
      std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bStartOffsetsTbPayload =
      std::move(cuphy::buffer<uint32_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bTaEsts =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bRssi =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bRsrp =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bNoiseVarPreEq =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bNoiseVarPostEq =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bSinrPreEq =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bSinrPostEq =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bCfoHz =
      std::move(cuphy::buffer<float, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));

  puschDataOutBuffers.bHarqDetectionStatus =
      std::move(cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bCsiP1DetectionStatus =
      std::move(cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
  puschDataOutBuffers.bCsiP2DetectionStatus =
      std::move(cuphy::buffer<uint8_t, cuphy::pinned_alloc>(
          ASIM_PUSCH_DATA_OUT_BUFFER_MAX_UE));
}

inline void PuschPipeline::memsetPuschDataOutBuffers(cudaStream_t cuStream) {
  cudaMemsetAsync(puschDataOutBuffers.bTbCrcs.addr(), -1,
                  puschDataOutBuffers.bTbCrcs.size() * sizeof(uint32_t),
                  cuStream);
  cudaMemsetAsync(puschDataOutBuffers.bCbCrcs.addr(), -1,
                  puschDataOutBuffers.bCbCrcs.size() * sizeof(uint32_t),
                  cuStream);
}

inline void PuschPipeline::createPuschRx(cudaStream_t cuStream) {

  // GPU memory footprint tracking
  puschTracker.pMemoryFootprint = nullptr;
  puschStatPrms.pOutInfo = &puschTracker;

  // For now, it is assumed all Rx symbols are ready in dataset, hence symStats
  // initialized with 1
  std::vector<uint32_t> symStats(OFDM_SYMBOLS_PER_SLOT, SYM_RX_DONE);
  bSymRxStatus =
      std::move(cuphy::buffer<uint32_t, cuphy::device_alloc>(symStats));
  puschStatPrms.pSymRxStatus =
      static_cast<uint32_t const *>(bSymRxStatus.addr());

  tDataRx.resize(puschStatPrms.nMaxCells);
  tRefTDataRx.resize(puschStatPrms.nMaxCells);

  // CellStatPrms
  const uint16_t nCells = vCellStatPrms.size();

  // Next, dbg prms.
  if (puschStatPrms.pDbg) {
    if (puschStatPrms.pDbg->pOutFileName) {
      debugFile.reset(new hdf5hpp::hdf5_file(
          hdf5hpp::hdf5_file::create(debug_file_name.c_str())));
    }
  }

  // Create pipeline.
  puschHandle = std::make_unique<cuphyPuschRxHndl_t>();
  cuphyStatus_t status =
      cuphyCreatePuschRx(puschHandle.get(), &puschStatPrms, cuStream);
  if (status != CUPHY_STATUS_SUCCESS) {
    THROW_AERIAL_SIM_EXCEPTION("Error! cuphyCreatePuschRx(): " +
                               std::string(cuphyGetErrorString(status)));
  }
  // printcuPhyPuschStatPrms(puschStatPrms);
  //  Allocate dynamic memory.
  puschDynParams.pCellGrpDynPrm = &cellGrpDynParams;
  cellGrpDynParams.pCellPrms = new cuphyPuschCellDynPrm_t[nCells];
  cellGrpDynParams.pUeGrpPrms =
      new cuphyPuschUeGrpPrm_t[MAX_N_USER_GROUPS_SUPPORTED];

  for (int i = 0; i < MAX_N_USER_GROUPS_SUPPORTED; i++) {
    cellGrpDynParams.pUeGrpPrms[i].pUePrmIdxs =
        new uint16_t[CUPHY_PUSCH_RX_MAX_N_UE_PER_UE_GROUP];
    cellGrpDynParams.pUeGrpPrms[i].pDmrsDynPrm = new cuphyPuschDmrsPrm_t;
  }

  cellGrpDynParams.pUePrms =
      new cuphyPuschUePrm_t[MAX_N_USER_GROUPS_SUPPORTED *
                            CUPHY_PUSCH_RX_MAX_N_UE_PER_UE_GROUP];

  for (int i = 0;
       i < MAX_N_USER_GROUPS_SUPPORTED * CUPHY_PUSCH_RX_MAX_N_UE_PER_UE_GROUP;
       i++) {
    cellGrpDynParams.pUePrms[i].pUciPrms = nullptr;
    cellGrpDynParams.pUePrms[i].debug_d_derateCbsIndices = nullptr;
  }

  puschDynParams.pDbg = new cuphyPuschDynDbgPrms_t;

  puschDataIn.pTDataRx = &tDataRx[0];
  puschDynParams.pDataIn = &puschDataIn;
  puschDynParams.pDataOut = &puschDataOut;
  puschDynParams.pDataInOut = &puschDataInOut;
  puschDataInOut.pHarqBuffersInOut = bHarqBufferPtrs.addr();
  // status parameters
  puschDynParams.pStatusOut = &puschStatusOutput;

  // init output buffers
  initPuschDataOutBuffers();
}

inline void PuschPipeline::createPuschRx(const py::object &statPrms,
                                         cudaStream_t cuStream) {

  puschStatPrms = getPuschStatPrmsFromPython(statPrms, *this, cuStream);
  PuschPipeline::createPuschRx(cuStream);
}

inline void PuschPipeline::setupPuschRx(getCuphyPuschApi &puschDynPrmsDesc,
                                        cuphyPuschSetupPhase_t puschSetupPhase,
                                        cudaStream_t cuStream) {

  puschDynParams.procModeBmsk = 0;
  puschDynParams.cpuCopyOn = 1;

  puschDynParams.setupPhase = puschSetupPhase;

  if (puschDynParams.setupPhase == PUSCH_SETUP_PHASE_1) {

    // both streams are setup during phase-1 itself
    puschDynParams.phase1Stream = cuStream;
    puschDynParams.phase2Stream = cuStream;
    uint16_t nCells = puschDynPrmsDesc.nCells;

    cellGrpDynParams.nCells = nCells;
    for (int cell_id = 0; cell_id < nCells; cell_id++) {

      cellGrpDynParams.pCellPrms[cell_id].cellPrmStatIdx = cell_id;
      cellGrpDynParams.pCellPrms[cell_id].cellPrmDynIdx = cell_id;
      cellGrpDynParams.pCellPrms[cell_id].slotNum = 0;
    }

    // ueGrpPrms
    uint16_t nUeGrps = puschDynPrmsDesc.ueGrpPara.size();
    cellGrpDynParams.nUeGrps = nUeGrps;

    for (int ue_group_id = 0; ue_group_id < nUeGrps; ue_group_id++) {
      puschUeGrpPara ue_grp_params = puschDynPrmsDesc.ueGrpPara[ue_group_id];

      int cellPrmIdx = ue_grp_params.cellPrmIdx;
      cellGrpDynParams.pUeGrpPrms[ue_group_id].pCellPrm =
          &cellGrpDynParams.pCellPrms[cellPrmIdx];
      cellGrpDynParams.pUeGrpPrms[ue_group_id].startPrb =
          ue_grp_params.startPrb;
      cellGrpDynParams.pUeGrpPrms[ue_group_id].nPrb = ue_grp_params.nPrb;
      cellGrpDynParams.pUeGrpPrms[ue_group_id].prgSize = ue_grp_params.prgSize;
      cellGrpDynParams.pUeGrpPrms[ue_group_id].puschStartSym =
          ue_grp_params.puschStartSym;
      cellGrpDynParams.pUeGrpPrms[ue_group_id].nPuschSym =
          ue_grp_params.nPuschSym;
      cellGrpDynParams.pUeGrpPrms[ue_group_id].dmrsSymLocBmsk =
          ue_grp_params.dmrsSymLocBmsk;
      cellGrpDynParams.pUeGrpPrms[ue_group_id].rssiSymLocBmsk =
          ue_grp_params.rssiSymLocBmsk;

      cellGrpDynParams.pUeGrpPrms[ue_group_id].nUplinkStreams =
          ue_grp_params.nUplinkStreams;

      // pUePrmIdxs
      std::vector<uint16_t> uePrmIdxs = ue_grp_params.uePrmIdxs;
      uint16_t nUes = uePrmIdxs.size();
      cellGrpDynParams.pUeGrpPrms[ue_group_id].nUes = nUes;

      for (int idx = 0; idx < nUes; idx++) {
        cellGrpDynParams.pUeGrpPrms[ue_group_id].pUePrmIdxs[idx] =
            uePrmIdxs[idx];
      }

      // DMRS
      cuphyPuschDmrsPrm_t *pDmrsDynPrm =
          cellGrpDynParams.pUeGrpPrms[ue_group_id].pDmrsDynPrm;
      pDmrsDynPrm->nDmrsCdmGrpsNoData = 2;
      pDmrsDynPrm->dmrsScrmId = ue_grp_params.ulDmrsScramblingId;

      pDmrsDynPrm->dmrsAddlnPos = ue_grp_params.dmrsAddlnPos;
      pDmrsDynPrm->dmrsMaxLen = ue_grp_params.dmrsMaxLen;
    }

    // uePrms
    uint16_t nUes = puschDynPrmsDesc.uePara.size();
    cellGrpDynParams.nUes = nUes;

    for (int ue_id = 0; ue_id < nUes; ue_id++) {
      puschUePara ue_params = puschDynPrmsDesc.uePara[ue_id];

      cellGrpDynParams.pUePrms[ue_id].pduBitmap = 1; // data exists
      uint16_t ueGrpIdx = ue_params.ueGrpPrmIdx;
      cellGrpDynParams.pUePrms[ue_id].ueGrpIdx = ueGrpIdx;
      cellGrpDynParams.pUePrms[ue_id].pUeGrpPrm =
          &cellGrpDynParams.pUeGrpPrms[ueGrpIdx];
      cellGrpDynParams.pUePrms[ue_id].scid = ue_params.scid;
      cellGrpDynParams.pUePrms[ue_id].dmrsPortBmsk = ue_params.dmrsPortBmsk;
      cellGrpDynParams.pUePrms[ue_id].mcsTableIndex =
          0; // ue_params.attr("mcsTableIndex").cast<uint8_t>(); // not used
      cellGrpDynParams.pUePrms[ue_id].mcsIndex =
          0; // ue_params.attr("mcsIndex").cast<uint8_t>(); // not used
      cellGrpDynParams.pUePrms[ue_id].targetCodeRate = ue_params.targetCodeRate;
      cellGrpDynParams.pUePrms[ue_id].qamModOrder = ue_params.qamModOrder;
      cellGrpDynParams.pUePrms[ue_id].TBSize =
          ue_params.TBSize; // for verification purpose
      cellGrpDynParams.pUePrms[ue_id].rv = ue_params.rv;
      cellGrpDynParams.pUePrms[ue_id].rnti = ue_params.rnti;
      cellGrpDynParams.pUePrms[ue_id].dataScramId = ue_params.dataScramId;
      cellGrpDynParams.pUePrms[ue_id].nUeLayers = ue_params.nUeLayers;
      cellGrpDynParams.pUePrms[ue_id].ndi = ue_params.ndi;
      cellGrpDynParams.pUePrms[ue_id].harqProcessId = ue_params.harqProcessId;
      cellGrpDynParams.pUePrms[ue_id].i_lbrm = 1;
      cellGrpDynParams.pUePrms[ue_id].maxLayers = ue_params.maxLayers;
      cellGrpDynParams.pUePrms[ue_id].maxQm = 8;
      cellGrpDynParams.pUePrms[ue_id].n_PRB_LBRM = 273;
      cellGrpDynParams.pUePrms[ue_id].enableTfPrcd = 0;

      try {
        if (ue_params.uciOnPusch) {
          THROW_AERIAL_SIM_EXCEPTION(
              "Fatal error: uciOnPusch is not supported yet... \n");

          // py::object uciOnPusch           = ue_params.attr("uciOnPusch");

          // cuphyUciOnPuschPrm_t* pUCI      =
          // cellGrpDynParams.pUePrms[ue_id].pUciPrms;

          // pUCI->nBitsHarq                 =
          // uciOnPusch.attr("nBitsHarq").cast<uint16_t>(); pUCI->nBitsCsi1 =
          // uciOnPusch.attr("nBitsCsi1").cast<uint16_t>(); pUCI->alphaScaling
          // = uciOnPusch.attr("alphaScaling").cast<uint8_t>();
          // pUCI->betaOffsetHarqAck         =
          // uciOnPusch.attr("betaOffsetHarqAck").cast<uint8_t>();
          // pUCI->betaOffsetCsi1            =
          // uciOnPusch.attr("betaOffsetCsi1").cast<uint8_t>();
          // pUCI->betaOffsetCsi2            =
          // uciOnPusch.attr("betaOffsetCsi2").cast<uint8_t>();
          // pUCI->rankBitOffset             =
          // uciOnPusch.attr("nBitsCsi1").cast<uint8_t>(); pUCI->nRanksBits =
          // uciOnPusch.attr("nRanksBits").cast<uint8_t>(); pUCI->nCsiReports =
          // uciOnPusch.attr("nCsiReports").cast<uint8_t>();
        } else {
          cellGrpDynParams.pUePrms[ue_id].pUciPrms = nullptr;
        }
      } catch (...) {
        THROW_AERIAL_SIM_EXCEPTION("Bug handling UCI setup... \n");
      }

      try {
        if (ue_params.debug_d_derateCbsIndices) {
          THROW_AERIAL_SIM_EXCEPTION(
              "Fatal error: PUSCH debug_d_derateCbsIndices is not supported "
              "yet... \n");
        } else {
          cellGrpDynParams.pUePrms[ue_id].debug_d_derateCbsIndices = nullptr;
        }
      } catch (...) {
        THROW_AERIAL_SIM_EXCEPTION(
            "Bug handling debug_d_derateCbsIndices setup... \n");
      }
    }

    // dbg prms
    try {
      puschDynParams.pDbg->enableApiLogging = puschDynPrmsDesc.enableApiLogging;
    } catch (...) {
      printf("Couldn't read dyn_dbg_prms");
      puschDynParams.pDbg->enableApiLogging = 0;
    }

    // data in
    for (int cell_id = 0; cell_id < nCells; cell_id++) {

      tRefTDataRx[cell_id] = puschDynPrmsDesc.dataIn[cell_id];

      CUDA_CHECK(cudaStreamSynchronize(cuStream));
      puschDynParams.pDataIn->pTDataRx[cell_id].desc =
          tRefTDataRx[cell_id].desc().handle();
      puschDynParams.pDataIn->pTDataRx[cell_id].pAddr =
          tRefTDataRx[cell_id].addr();
    }

    // data out
    puschDataOut.pDataRx = nullptr;
    puschDataOut.pCbCrcs = puschDataOutBuffers.bCbCrcs.addr();
    puschDataOut.pTbCrcs = puschDataOutBuffers.bTbCrcs.addr();
    puschDataOut.pTbPayloads = puschDataOutBuffers.bTbPayloads.addr();
    puschDataOut.h_harqBufferSizeInBytes =
        puschDataOutBuffers.harqBufferSizeInBytes.addr();
    puschDataOut.pUciPayloads =
        nullptr; // pointerFromNumpyArray<uint8_t>(dataOut.attr("uciPayloads"));
    puschDataOut.pUciCrcFlags =
        nullptr; // pointerFromNumpyArray<uint8_t>(dataOut.attr("uciCrcFlags"));
    // puschDataOut.pUciDTXs                   = nullptr;
    puschDataOut.pNumCsi2Bits =
        nullptr; // pointerFromNumpyArray<uint16_t>(dataOut.attr("numCsi2Bits"));
    puschDataOut.pStartOffsetsCbCrc =
        puschDataOutBuffers.bStartOffsetsCbCrc.addr();
    puschDataOut.pStartOffsetsTbCrc =
        puschDataOutBuffers.bStartOffsetsTbCrc.addr();
    puschDataOut.pStartOffsetsTbPayload =
        puschDataOutBuffers.bStartOffsetsTbPayload.addr();
    puschDataOut.pUciOnPuschOutOffsets = nullptr;
    puschDataOut.pTaEsts = puschDataOutBuffers.bTaEsts.addr();
    puschDataOut.pRssi = puschDataOutBuffers.bRssi.addr();
    puschDataOut.pRsrp = puschDataOutBuffers.bRsrp.addr();
    puschDataOut.pNoiseVarPreEq = puschDataOutBuffers.bNoiseVarPreEq.addr();
    puschDataOut.pNoiseVarPostEq = puschDataOutBuffers.bNoiseVarPostEq.addr();
    puschDataOut.pSinrPreEq = puschDataOutBuffers.bSinrPreEq.addr();
    puschDataOut.pSinrPostEq = puschDataOutBuffers.bSinrPostEq.addr();
    puschDataOut.pCfoHz = puschDataOutBuffers.bCfoHz.addr();

    puschDataOut.HarqDetectionStatus =
        puschDataOutBuffers.bHarqDetectionStatus.addr();
    puschDataOut.CsiP1DetectionStatus =
        puschDataOutBuffers.bCsiP1DetectionStatus.addr();
    puschDataOut.CsiP2DetectionStatus =
        puschDataOutBuffers.bCsiP2DetectionStatus.addr();

    puschDataOut.pPreEarlyHarqWaitKernelStatusGpu = nullptr;
    puschDataOut.pPostEarlyHarqWaitKernelStatusGpu = nullptr;

    memsetPuschDataOutBuffers(cuStream);

    // If we need UCI output in the future, should have
    // a function after run() to return those value to python.

    // Setup pipeline for slot 0 - phase 1
    puschDynParams.setupPhase = PUSCH_SETUP_PHASE_1;
    cuphyStatus_t status =
        cuphySetupPuschRx(*puschHandle.get(), &puschDynParams, nullptr);
    if (status != CUPHY_STATUS_SUCCESS) {
      THROW_AERIAL_SIM_EXCEPTION("Error! cuphySetupPuschRx(): " +
                                 std::string(cuphyGetErrorString(status)));
    }

    CUDA_CHECK(cudaStreamSynchronize(cuStream));

    // debug
    // for (int k = 0; k < 5; k++){
    //     printf("puschDataOutBuffers.bTbCrcs  %d \n",
    //     puschDataOut.pTbCrcs[k]); printf("puschDataOut.pCbCrcs[k]  %d \n",
    //     puschDataOut.pCbCrcs[k]);
    // }

    puschDynPrmsDesc.dataOut.totNumTbs = puschDataOut.totNumTbs;
    puschDynPrmsDesc.dataOut.totNumCbs = puschDataOut.totNumCbs;
    puschDynPrmsDesc.dataOut.totNumPayloadBytes =
        puschDataOut.totNumPayloadBytes;
    puschDynPrmsDesc.dataOut.totNumUciSegs = puschDataOut.totNumUciSegs;

    // printf("puschDataOut.totNumTbs  %d %d \n", puschDataOut.totNumTbs,
    // puschDynPrmsDesc.dataOut.totNumTbs); for (int k = 0; k <
    // puschDataOut.totNumTbs; k++)
    //     printf("puschDataOut.h_harqBufferSizeInBytes %d   ",
    //     puschDataOut.h_harqBufferSizeInBytes[k]);

    return;
    // Finish PUSCH_SETUP_PHASE_1.
  }

  // PUSCH_SETUP_PHASE_2.
  // Allocate HARQ buffers based on the calculated requirements from setupPhase
  // 1
  for (int k = 0; k < puschDataOut.totNumTbs; k++) {
    try {
      std::vector<uint8_t *> harqBuffersInOut =
          puschDynPrmsDesc.dataInOut.harqBuffersInOut;
      uint8_t *harqBuffers = harqBuffersInOut[k];
      puschDataInOut.pHarqBuffersInOut[k] = harqBuffers;
    } catch (...) {
      printf(
          "Warning: Cannot read harqBuffersInOut, set harqBuffers to 0... \n");
      uint8_t *harqBuffers;
      harqBuffers = static_cast<uint8_t *>(m_LinearAlloc.alloc(
          puschDataOut.h_harqBufferSizeInBytes[k] * sizeof(uint8_t)));
      printf("h_harqBufferSizeInBytes[k]: %d \n",
             puschDataOut.h_harqBufferSizeInBytes[k]);
      CUDA_CHECK(cudaMemsetAsync(
          harqBuffers, 0,
          puschDataOut.h_harqBufferSizeInBytes[k] * sizeof(uint8_t), cuStream));

      puschDataInOut.pHarqBuffersInOut[k] = harqBuffers;
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(cuStream));

  puschDynParams.setupPhase = PUSCH_SETUP_PHASE_2;
  cuphyStatus_t status =
      cuphySetupPuschRx(*puschHandle.get(), &puschDynParams, nullptr);
  if (status != CUPHY_STATUS_SUCCESS) {
    writeDbgBufSynch(cuStream);
    THROW_AERIAL_SIM_EXCEPTION("Error! cuphySetupPuschRx(): " +
                               std::string(cuphyGetErrorString(status)));
  }
  // printcuPhyPuschDynPrms(puschDynParams);
  CUDA_CHECK(cudaStreamSynchronize(cuStream));
}

inline void PuschPipeline::runPuschRx(cudaStream_t cuStream) {

  cuphyStatus_t status = cuphyRunPuschRx(
      *puschHandle.get(), cuphyPuschRunPhase_t::PUSCH_RUN_ALL_PHASES);
  if (status != CUPHY_STATUS_SUCCESS) {
    THROW_AERIAL_SIM_EXCEPTION("Error! cuphyRunPuschRx(): " +
                               std::string(cuphyGetErrorString(status)));
  }
}

inline void PuschPipeline::writeDbgBufSynch(cudaStream_t cuStream) {

  CUDA_CHECK(cudaStreamSynchronize(cuStream));

  cuphyStatus_t status = cuphyWriteDbgBufSynch(*puschHandle.get(), cuStream);

  if (status != CUPHY_STATUS_SUCCESS) {
    THROW_AERIAL_SIM_EXCEPTION("Error! cuphyWriteDbgBufSynch(): " +
                               std::string(cuphyGetErrorString(status)));
  }
}

inline void PuschPipeline::destroyPuschRx() {

  if (puschHandle) {
    // Free dynamically allocated memory.

    // Static parameters.
    if (puschStatPrms.pWFreq)
      delete puschStatPrms.pWFreq;
    if (puschStatPrms.pWFreq4)
      delete puschStatPrms.pWFreq4;
    if (puschStatPrms.pWFreqSmall)
      delete puschStatPrms.pWFreqSmall;
    if (puschStatPrms.pShiftSeq)
      delete puschStatPrms.pShiftSeq;
    if (puschStatPrms.pUnShiftSeq)
      delete puschStatPrms.pUnShiftSeq;
    if (puschStatPrms.pShiftSeq4)
      delete puschStatPrms.pShiftSeq4;
    if (puschStatPrms.pUnShiftSeq4)
      delete puschStatPrms.pUnShiftSeq4;

    if (puschStatPrms.pDbg)
      delete puschStatPrms.pDbg;

    for (int i = 0; i < puschStatPrms.nMaxCells; i++) {
      delete puschStatPrms.pCellStatPrms[i].pPuschCellStatPrms;
    }
    // delete[] puschStatPrms.pCellStatPrms;

    // Dynamic parameters.
    delete[] cellGrpDynParams.pCellPrms;

    if (cellGrpDynParams.pUeGrpPrms) {
      for (int i = 0; i < MAX_N_USER_GROUPS_SUPPORTED; i++) {

        delete[] cellGrpDynParams.pUeGrpPrms[i].pUePrmIdxs;
        delete cellGrpDynParams.pUeGrpPrms[i].pDmrsDynPrm;
      }
      delete[] cellGrpDynParams.pUeGrpPrms;
    }

    if (cellGrpDynParams.pUePrms) {
      for (int i = 0; i < MAX_N_USER_GROUPS_SUPPORTED *
                              CUPHY_PUSCH_RX_MAX_N_UE_PER_UE_GROUP;
           i++) {
        if (cellGrpDynParams.pUePrms[i].pUciPrms)
          delete cellGrpDynParams.pUePrms[i].pUciPrms;
        if (cellGrpDynParams.pUePrms[i].debug_d_derateCbsIndices)
          delete cellGrpDynParams.pUePrms[i].debug_d_derateCbsIndices;
      }
      delete[] cellGrpDynParams.pUePrms;
    }

    // Destroy the PUSCH Rx handle.

    // JW: Currently we are using the creation of the unique_ptr to guard.
    // Ideally the constructor and struct would be initialize properly all the
    // time.
    if (puschDynParams.pDbg)
      delete puschDynParams.pDbg;

    cuphyStatus_t status = cuphyDestroyPuschRx(*puschHandle.get());
    if (status != CUPHY_STATUS_SUCCESS) {
      THROW_AERIAL_SIM_EXCEPTION("Error! cuphyDestroyPuschRx(): " +
                                 std::string(cuphyGetErrorString(status)));
    }
  }
}

} // namespace asim_cuphy
