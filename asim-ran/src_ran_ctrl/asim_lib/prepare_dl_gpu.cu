// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "matx.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cuda_profiler_api.h>
#include <map>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <unordered_map>

#include "prepare_dl_gpu.h"

namespace aerialsim {

template <int RANK>
int PrepareDl::dump_tensor(std::string ofile,
                           matx::tensor_t<complex, RANK> &tensor) {
  using namespace py::literals;

  // dump python object

  auto pb = std::make_unique<matx::detail::MatXPybind>();
  auto np = py::module_::import("numpy");

  std::cout << "writing tensor to " << ofile.c_str() << std::endl;
  auto np_ten = pb->TensorViewToNumpy(tensor);

  aerialsim::pickle::dump(np_ten, ofile);

  return 0;
}

// void PrepareDl::print_assoc(const aerialsim::Associations<aerialsim::cidType,
// aerialsim::uidType> & associations){
//   associations.print_assoc();

// }

void PrepareDl::be_ctrl_print_results(
    const char *dir, const uint32_t batch, const uint32_t slot,
    asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
    asim_cuphy::getCuphyPuschApi &asimPuschCuphyApi,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    asim_cuphy::_puschDataOutBuffers &dataOut,
    const std::vector<uint32_t> &cids_be_ui_mapping,
    const std::vector<uint32_t> &uids_be_ui_mapping) {

  LOG(INFO) << "========================================= " << dir
            << " results (batch " << batch << ", slot " << slot
            << ") ========================================";

  LOG(INFO) << "cell idx    grp idx   ue id    startPrb     nPrb    MCS   "
               "layer     RV   sinrPreEq    sinrPostEq     CRC";

  for (int u_idx = 0; u_idx < asimPdschCuphyApi.uePara.size(); u_idx++) {

    int ueGrp_idx = asimPdschCuphyApi.uePara[u_idx].ueGrpPrmIdx;

    // re-interpret the SINR reported by cuphy
    float sinrPostEq = dataOut.bSinrPostEq[u_idx];

    char result[250];
    sprintf(result,
            "%4d      %4d      %4d       %4d        %4d    %4d   %4d    %4d   "
            "%6.2f       %6.2f        %4d",
            cids_be_ui_mapping[associations.get_parent_cid_by_uid(
                asimPdschCuphyApi.uePara[u_idx].rnti)],
            ueGrp_idx, uids_be_ui_mapping[asimPdschCuphyApi.uePara[u_idx].rnti],
            asimPdschCuphyApi.ueGrpPara[ueGrp_idx].startPrb,
            asimPdschCuphyApi.ueGrpPara[ueGrp_idx].nPrb,
            asimPuschCuphyApi.uePara[u_idx]
                .mcsIndex, // pdsch uePara is the same order of pusch uePara
                           // (may not same cell, ueg, for MU-MIMO)
            asimPuschCuphyApi.uePara[u_idx].nUeLayers,
            asimPuschCuphyApi.uePara[u_idx].rv, dataOut.bSinrPreEq[u_idx],
            sinrPostEq, dataOut.bTbCrcs[u_idx]);

    LOG(INFO) << result;
  }

  LOG(INFO) << "==============================================================="
               "================================================";
  LOG(INFO) << "Note: sinrPostEq is capped at 40 dB and floored at -10 dB. ";
}

void PrepareDl::print_results(
    asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
    asim_cuphy::getCuphyPuschApi &asimPuschCuphyApi,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    asim_cuphy::_puschDataOutBuffers &dataOut, uint16_t cuphyRxAnt) {

  auto &sinrs = sinrs_[0];

  printf("==============================================  results  "
         "=================================================\n");

  printf("cell idx    grp idx   rnti     startPrb     nPrb    MCS   layer      "
         "RV   SINR    sinrPostEq     CRC\n");

  for (int u_idx = 0; u_idx < asimPdschCuphyApi.uePara.size(); u_idx++) {

    int ueGrp_idx = asimPdschCuphyApi.uePara[u_idx].ueGrpPrmIdx;

    // re-interpret the SINR reported by cuphy
    float sinrPostEq = dataOut.bSinrPostEq[u_idx];
    float diff =
        10.0 * log10(cuphyRxAnt / asimPuschCuphyApi.uePara[u_idx].nUeLayers);
    sinrPostEq = sinrPostEq - diff;

    printf(
        "%4d      %4d       %4d      %4d        %4d    %4d   %4d    %4d   "
        "%6.2f    %6.2f     %4d\n",
        associations.get_parent_cid_by_uid(
            asimPdschCuphyApi.uePara[u_idx].rnti),
        ueGrp_idx, asimPdschCuphyApi.uePara[u_idx].rnti,
        asimPdschCuphyApi.ueGrpPara[ueGrp_idx].startPrb,
        asimPdschCuphyApi.ueGrpPara[ueGrp_idx].nPrb,
        asimPuschCuphyApi.uePara[u_idx]
            .mcsIndex, // pdsch uePara is the same order of pusch uePara (may
                       // not same cell, ueg, for MU-MIMO)
        asimPuschCuphyApi.uePara[u_idx].nUeLayers,
        asimPuschCuphyApi.uePara[u_idx].rv,
        sinrs.avg(associations.get_uidx(asimPdschCuphyApi.uePara[u_idx].rnti)),
        sinrPostEq, dataOut.bTbCrcs[u_idx]);
  }

  printf("====================================================================="
         "====================================\n");
}

void PrepareDl::be_ctrl_init(const Config &cfg, uint32_t filterSize,
                             std::vector<int> &cids,
                             uint32_t maxTotalCellsSupported,
                             uint32_t maxTotalUsersSupported,
                             uint32_t maxTotalUsersPerCellSupported,
                             uint32_t maxNChannels,
                             uint32_t maxNChannelsInterf) {
  config_ = cfg;
  maxTotalUsersSupported_ = maxTotalUsersSupported;
  int nCells = cids.size();
  streams_.resize(nCells * config_.dl_max_ue_per_prb);
  streamEvents_.resize(nCells * config_.dl_max_ue_per_prb);
  for (int i = 0; i < nCells * config_.dl_max_ue_per_prb; i++) {
    cudaStreamCreate(&streams_[i]);
    cudaEventCreateWithFlags(&streamEvents_[i], cudaEventDisableTiming);
  }

  // bmdl
  bmdl.init(nCells, maxNChannels, config_.subcarriers, config_.gnb_panel_el(),
            config_.dl_max_gnb_layers, config_.ue_panel_el(),
            config_.dl_max_ue_layers, config_.dl_max_ue_per_prb, config_.bw,
            config_.ue_nf, streams_);

  // cuphy
  int cell_ids[ASIM_PDSCH_MAX_CELL_NUM]; // physical cell id doesn't really
                                         // matter for cuphy. Assume 41, 42, ...
  for (int i = 0; i < ASIM_PDSCH_MAX_CELL_NUM; i++) {
    cell_ids[i] = 41 + i;
  }

  const auto numPrbs = config_.subcarriers / config_.subcarriers_per_prb;
  cuphy_pdsch_pipeline.createPdschTx(cell_ids, config_.dl_max_gnb_layers,
                                     numPrbs);
  cuphy_pusch_pipeline.createPuschRx(streams_[0]);

  output_data_tensor_prm.resize(nCells);
  CUDA_CHECK(cudaMalloc((void **)&dOutputDataPtr_,
                        cuphy::get_element_size(CUPHY_C_16F) *
                            config_.subcarriers * 14 *
                            config_.max_dmrs_ports() * nCells));
  matxAlloc((void **)&hOutputDataPtr_,
            cuphy::get_element_size(CUPHY_C_32F) * config_.subcarriers * 14 *
                config_.max_dmrs_ports() * nCells,
            MATX_HOST_MALLOC_MEMORY);
  matxAlloc((void **)&dTxSignalsBeforeSVDPtr_,
            sizeof(complex) * config_.subcarriers * 14 *
                config_.dl_max_gnb_layers * nCells,
            MATX_MANAGED_MEMORY);
  for (int cell_idx = 0; cell_idx < nCells; cell_idx++) {
    output_data_tensor_prm[cell_idx].desc =
        cuphy::tensor_desc(CUPHY_C_16F, config_.subcarriers, 14,
                           config_.max_dmrs_ports(),
                           cuphy::tensor_flags::align_tight)
            .handle();
    output_data_tensor_prm[cell_idx].pAddr =
        dOutputDataPtr_ +
        config_.subcarriers * 14 * config_.max_dmrs_ports() * cell_idx;
  }

  uint32_t txSignalsTensorSize =
      nCells * config_.subcarriers * config_.symbols *
      config_.max_dmrs_ports() *
      config_.dl_max_ue_per_prb; // * config_.dl_max_ue_per_prb for MU-MIMO
                                 // prepare_dl
  matxAlloc((void **)&dTxSignalsPtr_,
            sizeof(complex) * txSignalsTensorSize, // mem also used for RxSignal
            MATX_MANAGED_MEMORY);
  uint32_t btxFdSignalTensorSize =
      nCells * config_.subcarriers * config_.gnb_panel_el() * config_.symbols;
  matxAlloc((void **)&dBtxFdSignalPtr_, sizeof(complex) * btxFdSignalTensorSize,
            MATX_MANAGED_MEMORY);
  uint32_t rxTdSignalTensorSize =
      nCells * config_.symbols * config_.ue_panel_el() *
      (config_.fft_size + config_.cp) * config_.dl_max_ue_per_prb;
  matxAlloc((void **)&dRxTdSignalPtr_, sizeof(complex) * rxTdSignalTensorSize,
            MATX_MANAGED_MEMORY);
  tempBufferCellOffset_ = std::max(
      config_.symbols * config_.ue_panel_el() * config_.gnb_panel_el() *
          (config_.fft_size + config_.cp + filterSize - 1),
      (uint32_t)config_.subcarriers * config_.gnb_panel_el() *
          config_.gnb_panel_el());
  uint32_t tempResTensorSize =
      nCells * tempBufferCellOffset_ * config_.dl_max_ue_per_prb;
  matxAlloc((void **)&dTempBufferPtr_, sizeof(complex) * tempResTensorSize,
            MATX_DEVICE_MEMORY);
  uint32_t txTdSignalTensorSize =
      nCells * config_.symbols * config_.gnb_panel_el() *
      (config_.fft_size + config_.cp) * config_.dl_max_ue_per_prb;
  matxAlloc((void **)&dTxTdSignalPtr_, sizeof(complex) * txTdSignalTensorSize,
            MATX_MANAGED_MEMORY);
  uint32_t subFramesTensorSize = nCells * config_.symbols *
                                 config_.gnb_panel_el() * (config_.fft_size) *
                                 config_.dl_max_ue_per_prb;
  matxAlloc((void **)&dSubFramesPtr_, sizeof(complex) * subFramesTensorSize,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTempBufferPtr1_, sizeof(complex) * tempResTensorSize,
            MATX_MANAGED_MEMORY);
  cudaEventCreateWithFlags(&matMulEndEvent_, cudaEventDisableTiming);
}

void PrepareDl::init(
    const Config &cfg, // const cuphyPuschStatPrms_t & puschStatPrms,
    uint32_t filterSize, std::vector<int> &cids,
    uint32_t maxTotalCellsSupported, uint32_t maxTotalUsersSupported,
    uint32_t maxTotalUsersPerCellSupported, uint32_t maxNChannels,
    uint32_t maxNChannelsInterf) {
  MATX_NVTX_START("init", MATX_NVTX_LOG_USER);

  cleanUp();

  // init constants
  config_ = cfg;
  maxTotalUsersSupported_ = maxTotalUsersSupported;

  // create Cuda streams_
  int nCells = cids.size();
  streams_.resize(nCells * config_.dl_max_ue_per_prb);
  streamEvents_.resize(nCells * config_.dl_max_ue_per_prb);
  for (int i = 0; i < nCells * config_.dl_max_ue_per_prb; i++) {
    cudaStreamCreate(&streams_[i]);
    cudaEventCreateWithFlags(&streamEvents_[i], cudaEventDisableTiming);
  }

  cudaEventCreateWithFlags(&matMulEndEvent_, cudaEventDisableTiming);

  // init generate frequency
  initGenFreqTd(maxTotalCellsSupported * maxTotalUsersSupported,
                config_.gnb_panel_nh, config_.gnb_panel_nv, config_.ue_panel_nh,
                config_.ue_panel_nv, config_.cp, config_.fft_size,
                config_.subcarriers, filterSize, config_.symbols,
                maxTotalUsersSupported, nCells);

  // // init associations
  // associations.init(maxTotalCellsSupported, maxTotalUsersSupported);
  layers_.emplace_back(config_, cids, maxTotalUsersPerCellSupported);
  ports_.emplace_back(config_, cids, maxTotalUsersPerCellSupported);

  // disable cuMAC till cuMAC updated
  // cumacScheduler::cuMacInitInfo_t cuMacInitInfo = {maxTotalCellsSupported,
  // maxTotalUsersSupported, maxTotalUsersPerCellSupported,
  // maxTotalCellsSupported, MAX_PRB_GRPS}; scheduler =
  // std::make_unique<cumacScheduler::cuMacScheduler>(config_, cuMacInitInfo );

  // layers
  initGenerateLayers(maxTotalUsersPerCellSupported * maxTotalCellsSupported *
                         config_.subcarriers,
                     config_.subcarriers, config_.ue_panel_el(),
                     config_.gnb_panel_el(), maxTotalUsersSupported,
                     maxTotalCellsSupported,
                     1); // one stream

  // bmdl
  bmdl.init(nCells, maxNChannels, config_.subcarriers, config_.gnb_panel_el(),
            config_.dl_max_gnb_layers, config_.ue_panel_el(),
            config_.dl_max_ue_layers, config_.dl_max_ue_per_prb, config_.bw,
            config_.ue_nf, streams_);

  // cuphy
  int cell_ids[ASIM_PDSCH_MAX_CELL_NUM]; // physical cell id doesn't really
                                         // matter for cuphy. Assume 41, 42, ...
  for (int i = 0; i < ASIM_PDSCH_MAX_CELL_NUM; i++) {
    cell_ids[i] = 41 + i;
  }

  const auto numPrbs = config_.subcarriers / config_.subcarriers_per_prb;
  cuphy_pdsch_pipeline.createPdschTx(cell_ids, config_.dl_max_gnb_layers,
                                     numPrbs);
  cuphy_pusch_pipeline.createPuschRx(streams_[0]);

  output_data_tensor_prm.resize(nCells);
  CUDA_CHECK(cudaMalloc((void **)&dOutputDataPtr_,
                        cuphy::get_element_size(CUPHY_C_16F) *
                            config_.subcarriers * 14 *
                            config_.max_dmrs_ports() * nCells));
  matxAlloc((void **)&hOutputDataPtr_,
            cuphy::get_element_size(CUPHY_C_32F) * config_.subcarriers * 14 *
                config_.max_dmrs_ports() * nCells,
            MATX_HOST_MALLOC_MEMORY);
  matxAlloc((void **)&dTxSignalsBeforeSVDPtr_,
            sizeof(complex) * config_.subcarriers * 14 *
                config_.dl_max_gnb_layers * nCells,
            MATX_MANAGED_MEMORY);
  for (int cell_idx = 0; cell_idx < nCells; cell_idx++) {
    output_data_tensor_prm[cell_idx].desc =
        cuphy::tensor_desc(CUPHY_C_16F, config_.subcarriers, 14,
                           config_.max_dmrs_ports(),
                           cuphy::tensor_flags::align_tight)
            .handle();
    output_data_tensor_prm[cell_idx].pAddr =
        dOutputDataPtr_ +
        config_.subcarriers * 14 * config_.max_dmrs_ports() * cell_idx;
  }

  ////////////////////

  uint32_t demodulateResultSize =
      nCells * config_.subcarriers * config_.symbols * config_.ue_panel_el();

  uint32_t snrsSize =
      maxTotalUsersSupported * (config_.subcarriers / SUBCARRIERS_PER_PRB);

  uint32_t tdSignalTensorSize = nCells * config_.symbols *
                                config_.ue_panel_el() *
                                (config_.fft_size + config_.cp);

  uint32_t txSignalsTensorSize =
      nCells * config_.subcarriers * config_.symbols *
      config_.max_dmrs_ports() *
      config_.dl_max_ue_per_prb; // * config_.dl_max_ue_per_prb for MU-MIMO
                                 // prepare_dl

  //   uint32_t beamformersDlTensorSize =
  //       nCells *  config_.subcarriers * config_.gnb_panel_el() *
  //       config_.gnb_panel_el();

  uint32_t channelTensorSize =
      maxNChannelsInterf * config_.ue_panel_el() * config_.gnb_panel_el();

  uint32_t btxFdSignalTensorSize =
      nCells * config_.subcarriers * config_.gnb_panel_el() * config_.symbols;

  uint32_t subFramesTensorSize = nCells * config_.symbols *
                                 config_.gnb_panel_el() * (config_.fft_size) *
                                 config_.dl_max_ue_per_prb;

  uint32_t txTdSignalTensorSize =
      nCells * config_.symbols * config_.gnb_panel_el() *
      (config_.fft_size + config_.cp) * config_.dl_max_ue_per_prb;

  uint32_t rxTdSignalTensorSize =
      nCells * config_.symbols * config_.ue_panel_el() *
      (config_.fft_size + config_.cp) * config_.dl_max_ue_per_prb;

  mcssStreamOffset_ = maxTotalUsersSupported;

  beamformersCellOffset_ =
      config_.subcarriers * config_.gnb_panel_el() * config_.gnb_panel_el();
  tempBufferCellOffset_ = std::max(
      config_.symbols * config_.ue_panel_el() * config_.gnb_panel_el() *
          (config_.fft_size + config_.cp + filterSize - 1),
      (uint32_t)config_.subcarriers * config_.gnb_panel_el() *
          config_.gnb_panel_el());
  uint32_t tempResTensorSize =
      nCells * tempBufferCellOffset_ * config_.dl_max_ue_per_prb;

  /// *** Memory allocation *** ///
  matxAlloc((void **)&dSubFramesPtr_, sizeof(complex) * subFramesTensorSize,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTxTdSignalPtr_, sizeof(complex) * txTdSignalTensorSize,
            MATX_MANAGED_MEMORY);
  matxAlloc((void **)&dRxTdSignalPtr_, sizeof(complex) * rxTdSignalTensorSize,
            MATX_MANAGED_MEMORY);
  matxAlloc((void **)&dTempBufferPtr_, sizeof(complex) * tempResTensorSize,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTempBufferPtr1_, sizeof(complex) * tempResTensorSize,
            MATX_MANAGED_MEMORY);
  matxAlloc((void **)&dTempBufferPtr2_, sizeof(complex) * tempResTensorSize,
            MATX_DEVICE_MEMORY);

  matxAlloc((void **)&dTxSignalsPtr_,
            sizeof(complex) * txSignalsTensorSize, // mem also used for RxSignal
            MATX_MANAGED_MEMORY);

  matxAlloc((void **)&dBtxFdSignalPtr_, sizeof(complex) * btxFdSignalTensorSize,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dSignalPowerPtr_,
            maxTotalUsersSupported * config_.subcarriers * sizeof(float) *
                config_.ue_panel_el(),
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dInterfPowerPtr_,
            maxTotalUsersSupported * config_.subcarriers * sizeof(float) *
                config_.ue_panel_el(),
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dSinrsPtr_, sizeof(float) * snrsSize, MATX_DEVICE_MEMORY);

  CUDA_CHECK_LAST_ERROR();
}

void PrepareDl::setup(uint32_t nCells) {
  // zero out the structure
  nvtxEventAttributes_t eventAttrib = {0};

  // set version and size
  eventAttrib.version = NVTX_VERSION;
  eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;

  // set the attributes; 0 is the default for all attributes.

  eventAttrib.colorType = NVTX_COLOR_ARGB;
  eventAttrib.color = NVTX_COLOR_GREEN;
  eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
  eventAttrib.message.ascii = "setup";

  nvtxRangePushEx(&eventAttrib);

  // Create and cache plan for matmul // not very necessary considering running
  // many slots
  auto mTxSignals = matx::make_tensor<complex, 3>(
      dTxSignalsPtr_, {nCells * config_.subcarriers, config_.symbols,
                       config_.dl_max_gnb_layers});

  auto b = mTxSignals.Permute({0, 2, 1});

  auto mBeamformersDl = matx::make_tensor<complex, 3>(
      {nCells * config_.subcarriers, config_.gnb_panel_el(),
       config_.dl_max_gnb_layers},
      MATX_ASYNC_DEVICE_MEMORY);

  auto mBtxFdSignal = matx::make_tensor<complex, 3>(
      dBtxFdSignalPtr_,
      {nCells * config_.subcarriers, config_.gnb_panel_el(), config_.symbols});

  (mBtxFdSignal = matmul(mBeamformersDl, b)).run(streams_[0]);

  auto mTxTdSignalC = matx::make_tensor<complex, 3>(
      dRxTdSignalPtr_, {nCells * config_.ue_panel_el(), config_.symbols,
                        (config_.fft_size + config_.cp)});

  auto mTempResC = make_tensor<complex, 3>(
      dTempBufferPtr_,
      {nCells * config_.ue_panel_el(), config_.symbols, (config_.fft_size)});

  auto slice =
      mTxTdSignalC.Slice<3>({0, 0, config_.cp}, {matxEnd, matxEnd, matxEnd});

  (mTempResC = fft(slice)).run(streams_[0]);
  // Create and cache plan for ifft and fft
  for (int i = 0; i < nCells; i++) {

    auto mSubFrames = matx::make_tensor<complex, 3>(
        dTempBufferPtr1_ + i * tempBufferCellOffset_,
        {config_.gnb_panel_el(), config_.symbols, config_.fft_size});

    auto mTemp = matx::make_tensor<complex, 3>(
        dTempBufferPtr_ + i * tempBufferCellOffset_,
        {config_.gnb_panel_el(), config_.symbols, (config_.fft_size)});

    (mSubFrames = ifft(mTemp)).run(streams_[i]);
    cudaEventRecord(streamEvents_[i], streams_[i]);
    cudaStreamWaitEvent(streams_[0], streamEvents_[i]);
  }

  CUDA_CHECK_LAST_ERROR();
  nvtxRangePop();
}

aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                    aerialsim::CfrType::BE> &
PrepareDl::prerun(const std::vector<int> &cids_filter,
                  const std::vector<std::vector<int>> &uids_filter,
                  const std::vector<int> &uids, uint32_t filterSize) {
  MATX_NVTX_START("runGenFreqTd", MATX_NVTX_LOG_USER);

  runGenFreqTd(cids_filter, uids_filter, filterSize, cids_filter.size());

  return channels_[0];
}

void PrepareDl::prepare_dl_chanemu(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &updated_associations,
    const FiltersType filters, const aerialsim::Schedule<int> &schedule,
    aerialsim::Beamformers<
        aerialsim::BeamformersValueType,
        aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, gNB,
        DL> &beamformers,
    const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                            aerialsim::LayersValueType> &layers,
    const int filterSize, const asimBeamformingMethod_t bf_type,
    const bool disableInt, const bool disableNoise, const bool copyXtfToCpu) {

  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);

  auto mTxSignals = matx::make_tensor<complex, 4>(
      dTxSignalsPtr_,
      {static_cast<int>(updated_associations.get_nActiveCells()),
       config_.subcarriers, config_.symbols, config_.max_dmrs_ports()});
  auto mBtxFdSignal = matx::make_tensor<complex, 4>(
      dBtxFdSignalPtr_,
      {updated_associations.get_nActiveCells(), config_.subcarriers,
       config_.symbols, config_.gnb_panel_el()});
  auto mRxTdSignal = matx::make_tensor<complex, 4>(
      dRxTdSignalPtr_,
      {updated_associations.get_nvirtual_cell(), config_.ue_panel_el(),
       config_.symbols, (config_.fft_size + config_.cp)});
  auto mRxSignal = matx::make_tensor<complex, 4>(
      dTxSignalsPtr_,
      {updated_associations.get_nvirtual_cell(), config_.subcarriers,
       config_.symbols, config_.ue_panel_el()});

#ifdef MATX_NVTX_FLAGS
  auto nvtx_loop = std::make_unique<matx::NvtxEvent>(
      "", "PREPARE DL: associationsLoop", MATX_NVTX_LOG_USER);
#endif

  applyBFgNB(mBtxFdSignal, updated_associations, beamformers, mTxSignals);

  for (int c = 0; c < updated_associations.get_nvirtual_cell(); c++) {
    (matx::slice<3>(
         mRxTdSignal, {c, 0, 0, 0},
         {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd}) = 0)
        .run(streams_[c]);
  }

  int u = 0;
  int active_cidx = 0; // in corner case that some cells has no users:
                       // beamformers, cuphy, preprare dl's consecutive cell
                       // indices are corresponding to active cells
  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {

    uint32_t cid = updated_associations.get_cid(c);

    for (int u_in_c = 0; u_in_c < updated_associations.uidx_in_cidx[c].size();
         u_in_c++) {

      if (updated_associations.assoc_.activeIndicator(u)) {

        uint32_t uid = updated_associations.get_uid(u);

        uint32_t virtual_cidx = updated_associations.virtual_cidx[u];

        uint32_t start = schedule[uid](0) * SUBCARRIERS_PER_PRB;
        uint32_t end = schedule[uid](1) * SUBCARRIERS_PER_PRB;

        int filter_cidx = filters.get_cidx(cid);
        int filter_uidx = filters.get_uidx(filter_cidx, uid);

        float tx_power_dbm = config_.get_gnb_power_by_cid(cid);

        if (bf_type == ASIM_BF_SVD || bf_type == ASIM_BF_NO_PREC) {
          auto thisUserLayers =
              matx::make_tensor<aerialsim::LayersValueType, 1>(
                  {config_.ue_panel_el()}, MATX_ASYNC_DEVICE_MEMORY,
                  streams_[virtual_cidx]);
          (thisUserLayers = range<0, 1, int>({config_.ue_panel_el()}, 0, 1))
              .run(streams_[virtual_cidx]);
          auto thisUserFilter = filters.get_filter(filter_cidx, filter_uidx);
          modulateAndConvGpuList(mRxTdSignal, mBtxFdSignal, thisUserLayers,
                                 thisUserFilter, filterSize, start, end,
                                 active_cidx, virtual_cidx, tx_power_dbm);
        } else if (bf_type == ASIM_BF_ZF) {
          auto thisUserLayers = layers.layers_per_user(cid, u_in_c);
          auto thisUserFilter = filters.get_filter(filter_cidx, filter_uidx);
          modulateAndConvGpuList(mRxTdSignal, mBtxFdSignal, thisUserLayers,
                                 thisUserFilter, filterSize, start, end,
                                 active_cidx, virtual_cidx, tx_power_dbm);
        } else {
          THROW_AERIAL_SIM_EXCEPTION("Beamforming type not supported!");
        }
      }
      u++;
    }
    if (updated_associations.assoc_.nActiveUsersInCell(c) > 0)
      active_cidx++;
  }

#ifdef MATX_NVTX_FLAGS
  nvtx_loop.reset();

  auto nvtx_inter_loop = std::make_unique<matx::NvtxEvent>(
      "", "PREPARE DL: interferers_Loop", MATX_NVTX_LOG_USER);
#endif

  // prepare the interference power, for possible skipping the calculation of
  // interference
  float noise_var_dbm =
      -174.0 + 10.0 * log10(config_.fft_size * config_.scs) + config_.ue_nf;
  float noise_pwr = pow(10.0, (noise_var_dbm - 30) / 10);
  auto int_pwr_d = matx::make_tensor<float, 2>(
      {static_cast<int>(updated_associations.get_nTotalCells()),
       maxTotalUsersSupported_},
      MATX_ASYNC_DEVICE_MEMORY);
  auto int_pwr_h = matx::make_tensor<float, 2>(
      {static_cast<int>(updated_associations.get_nTotalCells()),
       maxTotalUsersSupported_});
  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {
    uint32_t cid = updated_associations.get_cid(c);
    auto cir = filters.get_filter(filters.get_cidx(cid));
    auto mNorms = matx::make_tensor<float, 2>({cir.Size(0), cir.Size(6)},
                                              MATX_ASYNC_DEVICE_MEMORY);
    (mNorms = abs2(cir.Slice<2>(
         {0, 0, 0, 0, 0, 0, 0}, // filters [uidx, s, k1, k2, k3, k4, fs]   only
                                // use symbol 0 and 0_0_0_0 link
         {matxEnd, matxDropDim, matxDropDim, matxDropDim, matxDropDim,
          matxDropDim, matxEnd})))
        .run(streams_[c]);
    (int_pwr_d.Slice<1>({c, 0}, {matxDropDim, cir.Size(0)}) =
         sum(mNorms, {1}) *
         pow(10.0, (config_.get_gnb_power_by_cid(cid) - 30) / 10) /
         config_.gnb_panel_el())
        .run(streams_[c]);
  }

  cudaEventRecord(streamEvents_[0], streams_[0]);
  for (int i = 0; i < streams_.size(); i++) {
    cudaStreamWaitEvent(streams_[i], streamEvents_[0]);
  }

  (int_pwr_h = int_pwr_d).run(streams_[0]);
  cudaStreamSynchronize(streams_[0]);

#ifdef DEBUG_MODE
  cudaDeviceSynchronize();
  printf("-----> int_std \n");
  print(int_pwr_h);
#endif

  if (!disableInt) {
    u = 0;
    for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {

      for (int u_in_c = 0; u_in_c < updated_associations.uidx_in_cidx[c].size();
           u_in_c++) {

        if (!updated_associations.assoc_.activeIndicator(u)) {
          u++;
          continue;
        }

        uint32_t uid = updated_associations.get_uid(u);

        uint32_t virtual_cidx = updated_associations.virtual_cidx[u];

        int active_icidx = 0;
        for (int ic = 0; ic < updated_associations.get_nTotalCells(); ic++) {

          if (updated_associations.assoc_.nActiveUsersInCell(ic) == 0) {
            continue;
          } else if (c == ic) {
            active_icidx++;
            continue;
          }

          int cidx_in_filter =
              filters.get_cidx(updated_associations.get_cid(ic));
          int iuidx = filters.get_uidx(cidx_in_filter, uid);

          float tx_power_dbm =
              config_.get_gnb_power_by_cid(updated_associations.get_cid(ic));

          // skip calculating interference if the power is very small
          const float threshold_coef = 0.1;
          if (iuidx == -1 || // skip if iuidx not have channel with cidx
              int_pwr_h(ic, iuidx) * config_.gnb_panel_el() <
                  threshold_coef * noise_pwr // skip calculating interference if
                                             // the power is very small
          ) {
            // printf("----> skip icid %d  ic %d   uid %d  iuidx %d: %f \n",
            // associations.cids[ic], ic, uid, iuidx, int_pwr_h(ic, iuidx) );
            active_icidx++;
            continue;
          }

          uint32_t start = schedule[uid](0) * SUBCARRIERS_PER_PRB;
          uint32_t end = schedule[uid](1) * SUBCARRIERS_PER_PRB;

          if (bf_type == ASIM_BF_SVD || bf_type == ASIM_BF_NO_PREC) {
            auto thisUserLayers =
                matx::make_tensor<aerialsim::LayersValueType, 1>(
                    {config_.ue_panel_el()}, MATX_ASYNC_DEVICE_MEMORY,
                    streams_[virtual_cidx]);
            (thisUserLayers =
                 matx::range<0, 1, int>({config_.ue_panel_el()}, 0, 1))
                .run(streams_[virtual_cidx]);
            auto thisUserFilter = filters.get_filter(cidx_in_filter, iuidx);
            modulateAndConvGpuList(mRxTdSignal, mBtxFdSignal, thisUserLayers,
                                   thisUserFilter, filterSize, start, end,
                                   active_icidx, virtual_cidx, tx_power_dbm);
          } else if (bf_type == ASIM_BF_ZF) {

            auto thisUserLayers =
                layers.layers_per_user(updated_associations.get_cid(c), u_in_c);
            auto thisUserFilter = filters.get_filter(cidx_in_filter, iuidx);
            modulateAndConvGpuList(mRxTdSignal, mBtxFdSignal, thisUserLayers,
                                   thisUserFilter, filterSize, start, end,
                                   active_icidx, virtual_cidx, tx_power_dbm);
          } else {
            THROW_AERIAL_SIM_EXCEPTION("Beamforming type not supported!");
          }
          active_icidx++;
        }
        u++;
      }
    }
  }

#ifdef MATX_NVTX_FLAGS
  nvtx_inter_loop.reset();

  auto nvtx_demodulate = std::make_unique<matx::NvtxEvent>(
      "", "PREPARE DL: demodulate", MATX_NVTX_LOG_USER);
#endif

  demodulateGpuBatch(mRxSignal, mRxTdSignal, updated_associations,
                     disableNoise);
  cudaEventRecord(streamEvents_[0], streams_[0]);
  for (int i = 0; i < streams_.size(); i++) {
    cudaStreamWaitEvent(streams_[i], streamEvents_[0]);
  }

#ifdef MATX_NVTX_FLAGS
  nvtx_demodulate.reset();
#endif
#ifdef DEBUG_MODE
  printf("------------------complete channel emulator ------------------ \n");
#endif
  /*** END PREPARE DL ***/ //

  syncCells(updated_associations);

  if (copyXtfToCpu) { // dTxSignalsPtr_ will be overwritten, save a copy if
                      // validation needed
    auto mRxSignal_view = mRxSignal.View(
        {static_cast<int>(updated_associations.get_nActiveCells()) *
             config_.subcarriers,
         config_.symbols, config_.ue_panel_el(), 1});
    auto mRxSignalBeforeSVD = matx::make_tensor<complex, 4>(
        dTxSignalsBeforeSVDPtr_,
        {static_cast<int>(updated_associations.get_nActiveCells()) *
             config_.subcarriers,
         config_.symbols, config_.ue_panel_el(), 1});
    (mRxSignalBeforeSVD = mRxSignal_view).run(streams_[0]);
  }

#if 0 // disable Rx BF (especially with IRC)

    if (bf_type == ASIM_BF_SVD){

      auto mRxSignal_view = mRxSignal.View({static_cast<int>(updated_associations.get_nActiveCells()) * config_.subcarriers, config_.symbols, config_.ue_panel_el(), 1});

      auto mBeamformersUe = beamformersUe_[0].data().View({static_cast<int>(updated_associations.get_nActiveCells()) * config_.subcarriers, config_.ue_panel_el(), config_.dl_max_ue_layers});

      // matx::io::write_mat(mBeamformersUe, "mBeamformersUe.mat", "data");

      auto mBeamformersUeHerm = matx::make_tensor<complex, 4>(
        {static_cast<int>(updated_associations.get_nActiveCells()) * config_.subcarriers, config_.symbols, config_.dl_max_ue_layers , config_.ue_panel_el()}, MATX_ASYNC_DEVICE_MEMORY);

      auto mRxS = matx::make_tensor<complex, 4>(
        {static_cast<int>(updated_associations.get_nActiveCells()) * config_.subcarriers, config_.symbols, config_.dl_max_ue_layers, 1}, MATX_ASYNC_DEVICE_MEMORY);

      (mBeamformersUeHerm.Slice<3>({0, 0, 0, 0}, {matxEnd, matxDropDim, matxEnd, matxEnd}) = hermitianT(mBeamformersUe)).run(streams_[0]);

      (mBeamformersUeHerm = repmat(mBeamformersUeHerm.Slice<4>({0, 0, 0, 0}, {matxEnd, 1, matxEnd, matxEnd}), {1, config_.symbols, 1, 1})).run(streams_[0]);

      (mRxS = matmul(mBeamformersUeHerm, mRxSignal_view)).run(streams_[0]);

      // then assign to new mRxSignal
      (mRxSignal_view = 0).run(streams_[0]);
      (mRxSignal_view = mRxS).run(streams_[0]);


    }
#endif
}

aerialsim::Associations<aerialsim::cidType, aerialsim::uidType> PrepareDl::run(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const std::vector<int> &cids_filter,
    const std::vector<std::vector<int>> &uids_filter,
    const std::vector<int> &uids, uint32_t slot, uint32_t filterSize,
    const aerialsim::Schedule<int> &schedule_from_python,
    asimBeamformingMethod_t bf_type, const std::string &svd_algo,
    uint32_t svd_iterations, bool disableNoise, bool disableInt,
    bool copyXtfToCpu, asimSchedulerMode_t schedulerMode, bool is_mu,
    bfGrpLevel_t bfGrpLevel) {

  // init schedule by associations
  schedule_.clear(); // only keep one slot
  schedule_.emplace_back(associations, streams_[0]);

  switch (schedulerMode) {
  case PYTHON_SCHEDULER:
    (schedule_[0].data.Slice<2>({0, 0}, {schedule_from_python.data.Size(0),
                                         matxEnd}) = schedule_from_python.data)
        .run(streams_[0]);
    (schedule_[0].ueg_idx = schedule_from_python.ueg_idx).run(streams_[0]);
    (schedule_[0].uidx_in_ueg = schedule_from_python.uidx_in_ueg)
        .run(streams_[0]);
    schedule_[0].user_idx_map = schedule_from_python.user_idx_map;
    break;

  case RANDOM_SCHEDULER:
    if (is_mu)
      runRandomSchedule(channels_[0], schedule_[0], associations, ASIM_MU_MIMO);
    else
      runRandomSchedule(channels_[0], schedule_[0], associations, ASIM_SU_MIMO);
    break;

  default:
    THROW_AERIAL_SIM_EXCEPTION("Scheduler not supported.");
  }

  // reset associations based on scheduled users: remove users in associations
  // that is not scheduled.
  cudaStreamSynchronize(streams_[0]);
  Associations<cidType, uidType> updated_associations(associations,
                                                      schedule_[0]);

  // debug
  updated_associations.Print();

#ifdef DEBUG_MODE
  printf("------------------ complete schedule ------------------ \n");
#endif

  // layers
  auto mCidIndices = matx::make_tensor<uint32_t, 2>(
      {static_cast<int>(updated_associations.get_nActiveCells()), 2});
  int user_offset = 0;
  int cidx_offset = 0;
  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {
    int active_user_num = updated_associations.assoc_.nActiveUsersInCell(c);
    if (active_user_num > 0) {
      mCidIndices(cidx_offset, 0) = user_offset; // first UE index in the cell
      mCidIndices(cidx_offset, 1) =
          user_offset + active_user_num; // last UE index in the cell
      user_offset += active_user_num;
      cidx_offset++;
    }
  }

  auto mPrbTensor = make_tensor<int, 3>(
      {static_cast<int>(updated_associations.get_nTotalCells()),
       config_.subcarriers / SUBCARRIERS_PER_PRB, config_.dl_max_ue_per_prb});
  (mPrbTensor = -1).run(streams_[0]);
  cudaStreamSynchronize(streams_[0]);

  int nUsersPreviousCells = 0;
  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {
    for (int k_prb = 0; k_prb < config_.subcarriers / SUBCARRIERS_PER_PRB;
         k_prb++) {
      int u_in_prb = 0;
      for (int u_in_c = 0; u_in_c < updated_associations.uidx_in_cidx[c].size();
           u_in_c++) {
        int uidx = nUsersPreviousCells + u_in_c;
        int uid = updated_associations.get_uid(uidx);
        if (schedule_[0].data(uidx, 0) >= 0 &&
            k_prb >= schedule_[0].data(uidx, 0) &&
            k_prb < schedule_[0].data(uidx, 1)) {
          mPrbTensor(c, k_prb, u_in_prb) = uid;
          u_in_prb++;
        }
      }
    }
    nUsersPreviousCells += updated_associations.uidx_in_cidx[c].size();
  }

  // schedule in updated_associations order for scheduled users, may use a small
  // kernel for this?
  auto mSchedule_for_layers = matx::make_tensor<int, 2>(
      {static_cast<int>(updated_associations.get_nTotalUsers()), 2});
  auto mNUsersInPrb = make_tensor<uint32_t, 1>(
      {static_cast<int>(updated_associations.get_nTotalUsers())});
  auto mChCidUidx_for_layers = matx::make_tensor<int, 2>(
      {static_cast<int>(updated_associations.get_nTotalUsers()), 2});
  auto mUidxInTotal2UidxInActive = matx::make_tensor<int, 1>(
      {static_cast<int>(updated_associations.get_nTotalUsers())});
  int total_scheduled_prbs = 0;
  int uidx_for_layers = 0;

  for (int uidx = 0; uidx < updated_associations.get_nTotalUsers(); uidx++) {
    int cid = updated_associations.assoc_.parentCidPerUser(uidx);
    int cidx = updated_associations.assoc_.parentCidxPerUser(uidx);

    if (updated_associations.assoc_.activeIndicator(uidx)) {
      int uid = updated_associations.get_uid(uidx);

      mChCidUidx_for_layers(uidx_for_layers, 0) = cidx;
      mChCidUidx_for_layers(uidx_for_layers, 1) =
          channels_[0].user_idx_map[cid][uid];

      mUidxInTotal2UidxInActive(uidx) = uidx_for_layers;

      total_scheduled_prbs += schedule_[0][uid](1) - schedule_[0][uid](0);

      mSchedule_for_layers(uidx_for_layers, 0) = schedule_[0][uid](0);
      mSchedule_for_layers(uidx_for_layers, 1) = schedule_[0][uid](1);

      int nPrb = 0;
      for (int i = 0; i < config_.dl_max_ue_per_prb; i++) {
        if (mPrbTensor(cidx, schedule_[0][uid](0), i) >= 0) {
          nPrb++;
        }
      }
      mNUsersInPrb(uidx_for_layers) = nPrb;
      uidx_for_layers++;
    } else {
      mUidxInTotal2UidxInActive(uidx) = -1;
    }
  }

  auto mChGenerateLayers = matx::make_tensor<aerialsim::ChannelsValueType, 3>(
      gen_layers_ptrs.dHPtr_, {total_scheduled_prbs * SUBCARRIERS_PER_PRB,
                               config_.ue_panel_el(), config_.gnb_panel_el()});
  auto mUMap = matx::make_tensor<uint32_t, 1>(
      gen_layers_ptrs.dUMapPtr_, {total_scheduled_prbs * SUBCARRIERS_PER_PRB});
  auto mUserChannelIndices = matx::make_tensor<uint32_t, 2>(
      gen_layers_ptrs.dUserChannelIndicesPtr_,
      {static_cast<int>(updated_associations.get_nTotalUsers()), 2});

  constexpr int maxCells = 12;
  if (maxCells < updated_associations.get_nTotalCells()) {
    THROW_AERIAL_SIM_EXCEPTION(
        "Error: maxCells for data_ch < updated_associations.get_nTotalCells()");
  }
  std::array<matx::tensor_t<aerialsim::ChannelsValueType, 5>, maxCells> data_ch;

  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {
    int cid = updated_associations.get_cid(c);
    data_ch[c].Shallow(channels_[0].data.at(cid));
  }
  CUDA_CHECK_LAST_ERROR();

#ifdef DEBUG_MODE
  printf("Finish prepare setupLayers. \n");
  printf("mSchedule_for_layers ==> \n");
  print(mSchedule_for_layers);
  printf("total_scheduled_prbs  %d \n", total_scheduled_prbs);
  printf("mChCidUidx_for_layers ==> \n");
  print(mChCidUidx_for_layers);
#endif

  setupLayers(mChGenerateLayers, mUMap, mUserChannelIndices,     // out
              updated_associations.assoc_, mSchedule_for_layers, // in
              data_ch, mChCidUidx_for_layers)
      .run(streams_[0]);

  CUDA_CHECK_LAST_ERROR();

  syncCells(updated_associations);

#ifdef DEBUG_MODE
  printf("Finish setupLayers. \n");
  // printf("mUMap \n");
  // print(mUMap);
  // printf("mUserChannelIndices \n");
  // print(mUserChannelIndices);
  // printf("mPrbTensor \n");
  // print(mPrbTensor);
  // printf("mNUsersInPrb \n");
  // print(mNUsersInPrb);
#endif

#ifdef MATX_NVTX_FLAGS
  auto nvtx_gen_layers = std::make_unique<matx::NvtxEvent>(
      "", "runGenerateLayers", MATX_NVTX_LOG_USER);
#endif

  runGenerateLayers(mSchedule_for_layers, mNUsersInPrb, mCidIndices,
                    total_scheduled_prbs * SUBCARRIERS_PER_PRB,
                    updated_associations.get_nTotalCells(),
                    updated_associations.get_nTotalUsers(), config_.subcarriers,
                    10, // !!! float condThreshold
                    0); // stream 0
#ifdef MATX_NVTX_FLAGS
  nvtx_gen_layers.reset();
#endif

  // form Layers and Ports: prior condition is mSelectedLayers and mPorts
  // already in updated_associations users order
  layers_[0].update_users_map_and_reset_data(updated_associations, streams_[0]);
  ports_[0].reset_data(streams_[0]);
  std::array<matx::tensor_t<aerialsim::LayersValueType, 2>, maxCells>
      userLayers;
  std::array<matx::tensor_t<aerialsim::LayersValueType, 1>, maxCells>
      userNLayer;
  std::array<matx::tensor_t<aerialsim::PortsValueType, 2>, maxCells> userPorts;

  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {
    int cid = updated_associations.get_cid(c);
    userLayers[c].Shallow(layers_[0].items_per_user_per_cid[cid]);
    userNLayer[c].Shallow(layers_[0].nitems_per_user_per_cid[cid]);
    userPorts[c].Shallow(ports_[0].items_per_user_per_cid[cid]);
  }

  auto mSelectedLayers = matx::make_tensor<uint32_t, 1>(
      gen_layers_ptrs.dSelectedLayersPtr_,
      {static_cast<int>(updated_associations.get_nTotalUsers())});
  auto mPorts = matx::make_tensor<int32_t, 2>(
      gen_layers_ptrs.dPortsPtr_,
      {static_cast<int>(updated_associations.get_nTotalUsers()),
       config_.dl_max_gnb_layers});
  getUserLayers(userLayers, userNLayer, // output
                updated_associations.assoc_, mSelectedLayers,
                mUidxInTotal2UidxInActive // input
                )
      .run(streams_[0]);
  getUserPorts(userPorts, // output
               updated_associations.assoc_, mPorts,
               mUidxInTotal2UidxInActive // input
               )
      .run(streams_[0]);

  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {
    int cid = updated_associations.get_cid(c);
    (ports_[0].nitems_per_user_per_cid[cid] =
         layers_[0].nitems_per_user_per_cid[cid])
        .run(streams_[0]); // ports # == layer #
  }

#ifdef DEBUG_MODE
  layers_[0].print();
  ports_[0].print();
  printf("------------------ complete layers ------------------ \n");
#endif

  // bmdl
  beamformers_.clear();
  beamformers_.emplace_back(config_, updated_associations);

  if (bf_type == ASIM_BF_SVD) {
    beamformersUe_.clear();
    beamformersUe_.emplace_back(config_, updated_associations);
  }

  cudaDeviceSynchronize();

  auto mChCidUidx_for_bmdl = mChCidUidx_for_layers;

#ifdef MATX_NVTX_FLAGS
  auto nvtx_bmdl_setup =
      std::make_unique<matx::NvtxEvent>("", "bmdl setup", MATX_NVTX_LOG_USER);
#endif
  bmdl.setup(layers_[0], ports_[0], channels_[0], mChCidUidx_for_layers,
             mPrbTensor, updated_associations, bf_type);
#ifdef MATX_NVTX_FLAGS
  nvtx_bmdl_setup.reset();
#endif

#ifdef MATX_NVTX_FLAGS
  auto nvtx_bmdl_run =
      std::make_unique<matx::NvtxEvent>("", "bmdl run", MATX_NVTX_LOG_USER);
#endif

  if (bf_type == ASIM_BF_SVD) {
    bmdl.runSVD(updated_associations, beamformers_[0], beamformersUe_[0],
                config_.get_gnb_power(), svd_algo, svd_iterations);
  } else if (bf_type == ASIM_BF_ZF) {
    float noise_var_dbm = -174 + 10 * log10(config_.bw) + config_.gnb_nf;
    float noise_pwr_mw_sc = pow(10, noise_var_dbm / 10) / config_.subcarriers;
    float rho = noise_pwr_mw_sc;

    if (bfGrpLevel == bfGrpLevel_t::SUBCARRIER_LEVEL) {
      aerialsim::BeamformingScLevelGroups<
          aerialsim::cidType,
          Associations<aerialsim::cidType, aerialsim::uidType>>
          beamgroups(config_, updated_associations);
      bmdl.runZF(config_, updated_associations, beamgroups, rho,
                 bfPwrAllc_t::WATER_FILLING, beamformers_[0]);
    } else if (bfGrpLevel == bfGrpLevel_t::PRBG_LEVEL) {
      aerialsim::BeamformingPrbgLevelGroups<
          aerialsim::cidType,
          Associations<aerialsim::cidType, aerialsim::uidType>>
          beamgroups(config_, updated_associations, 4);
      bmdl.runZF(config_, updated_associations, beamgroups, rho,
                 bfPwrAllc_t::WATER_FILLING, beamformers_[0]);
    } else if (bfGrpLevel == bfGrpLevel_t::UEG_LEVEL) {
      aerialsim::BeamformingUegLevelGroups<
          aerialsim::cidType,
          Associations<aerialsim::cidType, aerialsim::uidType>>
          beamgroups(config_, updated_associations, schedule_[0]);
      bmdl.runZF(config_, updated_associations, beamgroups, rho,
                 bfPwrAllc_t::WATER_FILLING, beamformers_[0]);
    }
  } else if (bf_type == ASIM_BF_NO_PREC) {

    aerialsim::Prbs<aerialsim::cidType, int> prbs =
        makePrbs(config_, updated_associations, schedule_[0]);
    bmdl.runNoPrec(config_, updated_associations, beamformers_[0], prbs,
                   layers_[0]);
  } else {
    THROW_AERIAL_SIM_EXCEPTION("Beamforming type not supported!");
  }
#ifdef MATX_NVTX_FLAGS
  nvtx_bmdl_run.reset();
#endif

  CUDA_CHECK_LAST_ERROR();

  cudaDeviceSynchronize();

#ifdef DEBUG_MODE
  printf("------------------ complete bmdl ------------------ \n");
#endif

  CUDA_CHECK_LAST_ERROR();

  sinrs_.clear();
  sinrs_.emplace_back(aerialsim::Sinrs<int, aerialsim::SinrsValueType>(
      config_, updated_associations)); // need to deal with multi-slots

  mcss_.clear();
  mcss_.emplace_back(aerialsim::Mcss<int, aerialsim::McssValueType>(
      config_, updated_associations,
      streams_[0])); // need to deal with multi-slots

  bool is_svd = (bf_type == ASIM_BF_SVD);
  runSinrAndMcs(updated_associations, channels_[0], layers_[0], schedule_[0],
                ports_[0], beamformers_[0], slot, filterSize, is_svd);

#ifdef DEBUG_MODE
  printf("------------------ complete sinrs and mcs ------------------ \n");
  print(sinrs_[0].avg);
  print(mcss_[0].data);
#endif

  // ------ start pdsch cuphy -----------

  cudaDeviceSynchronize();
  uint16_t nPrbsPerGrp =
      config_.subcarriers / config_.subcarriers_per_prb / config_.nprb_group;
  cuphy_pdsch_pipeline.set_pdsch_dyn_para(updated_associations, schedule_[0],
                                          layers_[0], ports_[0], mcss_[0],
                                          nPrbsPerGrp);

  dTbBufferPtr_.resize(cuphy_pdsch_pipeline.asimPdschCuphyApi.nCells);

  m_LinearAlloc.reset(); // tb buffer mem reset for every slot
  for (int c = 0; c < cuphy_pdsch_pipeline.asimPdschCuphyApi.nCells; c++) {
    dTbBufferPtr_[c] = static_cast<uint8_t *>(m_LinearAlloc.alloc(
        sizeof(uint8_t) *
        cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[c]));

    // generate random tb into dTbBufferPtr_[c];
    auto randTbDataView = make_tensor<float, 1>(
        {cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[c]},
        MATX_ASYNC_DEVICE_MEMORY);
    const uint64_t seed = slot * maxCells + c;
    (randTbDataView = random<float, 1>(
         {cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[c]}, UNIFORM,
         seed))
        .run(streams_[c]);
    auto temp = make_tensor<uint8_t, 1>(
        dTbBufferPtr_[c],
        {cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[c]});
    (temp = as_uint8(floor(randTbDataView * 256))).run(streams_[c]);

    cuphy_pdsch_pipeline.asimPdschCuphyApi.tbInputPtr[c] = dTbBufferPtr_[c];
    cuphy_pdsch_pipeline.asimPdschCuphyApi.outputTensorPrm[c] =
        output_data_tensor_prm[c];

    cudaMemsetAsync(output_data_tensor_prm[c].pAddr, 0,
                    cuphy::get_element_size(CUPHY_C_16F) * config_.subcarriers *
                        14 * config_.max_dmrs_ports(),
                    streams_[c]);

    // debug
    // printf("dTbBufferPtr_  c %d  \n", c);
    // auto tb_tmp_h = make_tensor<uint8_t, 1>({10});
    // (tb_tmp_h = temp.Slice<1>({0}, {10})).run();
    // cudaDeviceSynchronize();
    // print(tb_tmp_h);
  }
  cudaDeviceSynchronize();

  cuphy_pdsch_pipeline.setupPdschTx(
      streams_[0],
      cuphy_pdsch_pipeline.asimPdschCuphyApi); // reuse prepare_dl stream
  cudaDeviceSynchronize();

  cuphy_pdsch_pipeline.runPdschTx();

#ifdef DEBUG_MODE
  printf("------------------ complete cuphy pdsch ------------------ \n");
#endif

  // ------ end pdsch cuphy -----------

  // convert device tensor from CUPHY_C_16F to CUPHY_C_32F, and pass to
  // prepare_dl
  cudaDeviceSynchronize();

  cuphy::tensor_device
      deviceTensor_C_16F[updated_associations.get_nActiveCells()];
  cuphy::tensor_device
      deviceTensor_C_32F[updated_associations.get_nActiveCells()];

  auto xtf1 = matx::make_tensor<complex, 4>(
      {static_cast<int>(updated_associations.get_nActiveCells()),
       config_.max_dmrs_ports(), config_.symbols, config_.subcarriers},
      matx::MATX_ASYNC_DEVICE_MEMORY); // reverse order

  for (int c = 0; c < updated_associations.get_nActiveCells(); c++) {
    deviceTensor_C_16F[c] = cuphy::tensor_device(
        (void *)(dOutputDataPtr_ + config_.subcarriers * config_.symbols *
                                       config_.max_dmrs_ports() * c),
        CUPHY_C_16F, config_.subcarriers, config_.symbols,
        config_.max_dmrs_ports(), cuphy::tensor_flags::align_tight);

    deviceTensor_C_32F[c] = cuphy::tensor_device(
        (void *)(xtf1.Data() + config_.subcarriers * config_.symbols *
                                   config_.max_dmrs_ports() * c),
        CUPHY_C_32F, config_.subcarriers, config_.symbols,
        config_.max_dmrs_ports(), cuphy::tensor_flags::align_tight);

    deviceTensor_C_32F[c].convert(deviceTensor_C_16F[c], streams_[c]);
  }

  cudaDeviceSynchronize();
  CUDA_CHECK_LAST_ERROR();

  // permutate xtf layout needed for prepare_dl (cuphy is col major, MatX and
  // python is row major)
  auto mTxSignals = matx::make_tensor<complex, 4>(
      dTxSignalsPtr_,
      {static_cast<int>(updated_associations.get_nActiveCells()),
       config_.subcarriers, config_.symbols, config_.max_dmrs_ports()});

  (mTxSignals = xtf1.Permute({0, 3, 2, 1})).run(streams_[0]);

  cudaDeviceSynchronize();

  // need to copy here, dTxSignalsPtr_ will be overwritten later
  if (copyXtfToCpu) {
    cudaMemcpyAsync(hOutputDataPtr_, dTxSignalsPtr_,
                    sizeof(complex) * updated_associations.get_nTotalCells() *
                        config_.symbols * config_.max_dmrs_ports() *
                        config_.subcarriers,
                    cudaMemcpyDeviceToHost, streams_[0]);
  }

  /*** PREPARE DL ***/ //

  // input and output are both held in the pointer dTxSignalsPtr_:  auto
  // mRxSignal = matx::make_tensor<complex, 4>(dTxSignalsPtr_,
  // {updated_associations.get_nvirtual_cell(),  config_.subcarriers,
  // config_.symbols, config_.ue_panel_el()});
  prepare_dl_chanemu(updated_associations, filters_[0], schedule_[0],
                     beamformers_[0], layers_[0], filterSize, bf_type,
                     disableInt, disableNoise, copyXtfToCpu);

  /*** cuPHY PUSCH ***/
  cuphy_pusch_pipeline.reset_buffer();

  // need to permute mRxSignal for cuphy, can I avoid this?
  auto mRxSignal1 = matx::make_tensor<complex, 4>(
      dTxSignalsPtr_,
      {static_cast<int>(updated_associations.get_nvirtual_cell()),
       config_.subcarriers, config_.symbols, config_.ue_panel_el()});
  auto mRxSignal2 = matx::make_tensor<complex, 4>(
      {static_cast<int>(updated_associations.get_nvirtual_cell()),
       config_.ue_panel_el(), config_.symbols, config_.subcarriers},
      MATX_ASYNC_DEVICE_MEMORY);

  (mRxSignal2 = mRxSignal1.Permute({0, 3, 2, 1})).run(streams_[0]);
  (mRxSignal2 = mRxSignal2 * 1000.f).run(streams_[0]);

  syncCells(updated_associations);

  // ------ start pusch cuphy -----------
  cuphy_pusch_pipeline.set_pusch_dyn_para_dl_ue(
      config_, updated_associations, cuphy_pdsch_pipeline.asimPdschCuphyApi,
      mRxSignal2, streams_);

  // phase 1 setup
  cuphy_pusch_pipeline.setupPuschRx(cuphy_pusch_pipeline.asimPuschCuphyApi,
                                    PUSCH_SETUP_PHASE_1, streams_[0]);
  cudaDeviceSynchronize();

  // harq buffer
  // now use the same buffer as tb buffer, need new buffer bucket when enable
  // harq
  uint32_t totNumTbs = cuphy_pusch_pipeline.asimPuschCuphyApi.dataOut.totNumTbs;
  cuphy_pusch_pipeline.asimPuschCuphyApi.dataInOut.harqBuffersInOut.resize(
      totNumTbs);

  std::vector<matx::tensor_t<uint8_t, 1>> harqBufferTensors(totNumTbs);
  for (int tb_idx = 0; tb_idx < totNumTbs; tb_idx++) {
    uint32_t harqBufferSize =
        cuphy_pusch_pipeline.puschDataOutBuffers.harqBufferSizeInBytes[tb_idx];

    // this buffer is reset every slot: need new buffer bucket when enable harq
    harqBufferTensors[tb_idx].Shallow(matx::make_tensor<uint8_t, 1>(
        {harqBufferSize}, matx::MATX_ASYNC_DEVICE_MEMORY));
    uint8_t *harqBuffers = harqBufferTensors[tb_idx].Data();

    // printf("h_harqBufferSizeInBytes[k]: %d  %p \n", harqBufferSize,
    // harqBuffers);
    CUDA_CHECK(cudaMemsetAsync(harqBuffers, 0, harqBufferSize * sizeof(uint8_t),
                               streams_[0]));

    cuphy_pusch_pipeline.asimPuschCuphyApi.dataInOut.harqBuffersInOut[tb_idx] =
        harqBuffers;
  }
  CUDA_CHECK(cudaStreamSynchronize(streams_[0]));

  // phase 2 setup
  cuphy_pusch_pipeline.setupPuschRx(cuphy_pusch_pipeline.asimPuschCuphyApi,
                                    PUSCH_SETUP_PHASE_2, streams_[0]);
  CUDA_CHECK(cudaStreamSynchronize(streams_[0]));

  cuphy_pusch_pipeline.runPuschRx(streams_[0]);
  CUDA_CHECK(cudaStreamSynchronize(streams_[0]));

  cudaDeviceSynchronize();
  CUDA_CHECK_LAST_ERROR();

#ifdef DEBUG_MODE
  printf("------------------ complete cuphy pusch ------------------ \n");
#endif

  // print results
  print_results(
      cuphy_pdsch_pipeline.asimPdschCuphyApi,
      cuphy_pusch_pipeline.asimPuschCuphyApi, updated_associations,
      cuphy_pusch_pipeline.puschDataOutBuffers,
      (*cuphy_pusch_pipeline.getPuschStatPrms().pCellStatPrms).nRxAnt);
  CUDA_CHECK_LAST_ERROR();

  return std::move(updated_associations);
}

void PrepareDl::prepareTB(std::vector<uint8_t *> &tbBuffer, uint32_t slot) {
  // Special function to generate TBs which are filled with all 1s
  dTbBufferPtr_.resize(cuphy_pdsch_pipeline.asimPdschCuphyApi.nCells);

  m_LinearAlloc.reset(); // tb buffer mem reset for every slot

#if 0
    for (int c = 0; c < cuphy_pdsch_pipeline.asimPdschCuphyApi.nCells; c++){
      dTbBufferPtr_[c] = static_cast<uint8_t*>(m_LinearAlloc.alloc(sizeof(uint8_t) * cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[c]));
      cudaMemset (dTbBufferPtr_[c], 1, (sizeof(uint8_t) * cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[c]));

      cudaMemset(output_data_tensor_prm[c].pAddr, 0, cuphy::get_element_size(CUPHY_C_16F) * config_.subcarriers * 14 * config_.max_dmrs_ports());

      cuphy_pdsch_pipeline.asimPdschCuphyApi.tbInputPtr[c] = dTbBufferPtr_[c];
      cuphy_pdsch_pipeline.asimPdschCuphyApi.outputTensorPrm[c] = output_data_tensor_prm[c];
    }
#else
  for (int c = 0; c < cuphy_pdsch_pipeline.asimPdschCuphyApi.nCells; c++) {
    dTbBufferPtr_[c] = static_cast<uint8_t *>(m_LinearAlloc.alloc(
        sizeof(uint8_t) *
        cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[c]));
    cuphy_pdsch_pipeline.asimPdschCuphyApi.tbInputPtr[c] = dTbBufferPtr_[c];
    cuphy_pdsch_pipeline.asimPdschCuphyApi.outputTensorPrm[c] =
        output_data_tensor_prm[c];
    cudaMemsetAsync(output_data_tensor_prm[c].pAddr, 0,
                    cuphy::get_element_size(CUPHY_C_16F) * config_.subcarriers *
                        14 * config_.max_dmrs_ports(),
                    streams_[c]);
  }

  uint32_t c = 0;
  uint32_t tbOffset = 0;
  for (int ueIdx = 0;
       ueIdx < cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara.size(); ueIdx++) {
    uint32_t g_global =
        cuphy_pdsch_pipeline.asimPdschCuphyApi.uePara[ueIdx].ueGrpPrmIdx;
    if (c !=
        cuphy_pdsch_pipeline.asimPdschCuphyApi.ueGrpPara[g_global].cellPrmIdx) {
      tbOffset = 0;
      c = cuphy_pdsch_pipeline.asimPdschCuphyApi.ueGrpPara[g_global].cellPrmIdx;
    }
    cudaError_t result =
        cudaMemcpy(dTbBufferPtr_[c] + tbOffset, tbBuffer[ueIdx],
                   cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[ueIdx].tbSize,
                   cudaMemcpyDeviceToDevice);
    if (result != cudaSuccess) {
      printf("\ncudaMemcpy fails in prepareTB: cell=%d tbOffset=%d, ueIdx=%d "
             "tbSize=%d",
             c, tbOffset, ueIdx,
             cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[ueIdx].tbSize);
      CUDA_CHECK_LAST_ERROR();
    }
    // printf("\nprepareTB : cell=%d tbOffset=%d",c,tbOffset);
    tbOffset += cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[ueIdx].tbSize;
  }
#endif
  cudaDeviceSynchronize();
}

void PrepareDl::runRandomSchedule(
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels,
    aerialsim::Schedule<int> &schedule,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    asimMultiUserType_t is_multi_user) {

  if (ASIM_SU_MIMO == is_multi_user)
    RandomScheduler<ASIM_SU_MIMO, decltype(schedule.data),
                    decltype(schedule.ueg_idx), decltype(schedule.uidx_in_ueg)>(
        schedule.data, schedule.ueg_idx, schedule.uidx_in_ueg,
        associations.assoc_)
        .Run(streams_[0]);
  else if (ASIM_MU_MIMO == is_multi_user) {
    RandomScheduler<ASIM_MU_MIMO, decltype(schedule.data),
                    decltype(schedule.ueg_idx), decltype(schedule.uidx_in_ueg)>(
        schedule.data, schedule.ueg_idx, schedule.uidx_in_ueg,
        associations.assoc_)
        .Run(streams_[0]);
  }
}

template <typename BeamformersType>
void PrepareDl::runSinrAndMcs(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                        aerialsim::CfrType::BE> &channels,
    const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                            aerialsim::LayersValueType> &layers,
    const aerialsim::Schedule<int> &schedule,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports,
    const BeamformersType &beamformers, uint32_t slot, uint32_t filterSize,
    bool is_svd) {

  auto &sinrs = sinrs_[0];
  auto &mcss = mcss_[0];

#ifdef MATX_NVTX_FLAGS
  auto nvtx_power_loop = std::make_unique<matx::NvtxEvent>(
      "", "GENERATE SINRS PRB DL: signalPower_Loop", MATX_NVTX_LOG_USER);
#endif

  int nScSum = 0;
  int nPrbSum = 0;

  int u = 0;
  int active_cidx = 0;
  for (int c = 0; c < associations.get_nTotalCells(); c++) {
    for (int u_in_c = 0; u_in_c < associations.uidx_in_cidx[c].size();
         u_in_c++) {

      if (!associations.assoc_.activeIndicator(u)) {
        u++;
        continue;
      }

      int cid = associations.assoc_.parentCidPerUser(u);
      int uid = associations.get_uid(u);

      float pPerScSignal =
          pow(10.0, (config_.get_gnb_power_by_cid(cid) - 30) / 10.0) /
          config_.subcarriers;

      uint32_t startPrb = schedule[uid](0);

      uint32_t endPrb = schedule[uid](1);

      int start = startPrb * SUBCARRIERS_PER_PRB;
      uint32_t end = endPrb * SUBCARRIERS_PER_PRB;

      uint32_t nSc = (end - start);

      auto mBeamformers =
          matx::slice<3>(beamformers.data(), {active_cidx, start, 0, 0},
                         {matxDropDim, end, config_.gnb_panel_el(),
                          config_.dl_max_gnb_layers});

      auto mW = matx::make_tensor<complex, 3>(
          dTempBufferPtr2_ + c * tempBufferCellOffset_,
          {nSc, config_.dl_max_ue_layers, config_.ue_panel_el()});

      auto mH = matx::make_tensor<complex, 3>(
          channels.get(cid, uid, 0, start).Data(),
          {nSc, config_.ue_panel_el(), config_.gnb_panel_el()});

      uint32_t nPorts =
          ports.nports_per_user(cid)(u_in_c); // N ports == N layers
      auto mPorts = ports.ports_per_user(cid, u_in_c);

      auto mF = mBeamformers;

      auto mHF = matx::make_tensor<complex, 3>(
          dTempBufferPtr1_ + c * tempBufferCellOffset_,
          {nSc, config_.ue_panel_el(), config_.dl_max_gnb_layers});

      auto mHFT = matx::make_tensor<complex, 3>(
          dTempBufferPtr2_ + c * tempBufferCellOffset_,
          {nSc, config_.dl_max_gnb_layers, config_.ue_panel_el()});

      auto mWHF = matx::make_tensor<complex, 3>(
          dTempBufferPtr_ + c * tempBufferCellOffset_,
          {nSc, nPorts, config_.dl_max_gnb_layers});

      auto mS = matx::make_tensor<complex, 3>(
          dTempBufferPtr_ + c * tempBufferCellOffset_,
          {nSc, config_.dl_max_ue_layers, config_.dl_max_ue_layers});

      (mHF = matmul(mH, mF)).run(streams_[c]);

      if (is_svd == true) // SVD bf
      {
        auto mBeamformersUe =
            matx::slice<3>(beamformersUe_[0].data(), {active_cidx, start, 0, 0},
                           {matxDropDim, end, config_.ue_panel_el(),
                            config_.dl_max_ue_layers});
        (mW = hermitianT(mBeamformersUe)).run(streams_[c]);
        auto temp = slice<3>(mW, {0, 0, 0}, {matxEnd, nPorts, matxEnd});
        (mWHF = matmul(temp, mHF)).run(streams_[c]); // 0 2  1

      } else {

        (mWHF = remap<1>(mHF, layers.layers_per_user(cid, u_in_c)))
            .run(streams_[c]);
        ; // extract rows from layers
      }

      (mWHF = abs2(mWHF)).run(streams_[c]);

      auto mInterf = matx::make_tensor<float, 2>(
          dInterfPowerPtr_ + nPrbSum * config_.ue_panel_el(),
          {(endPrb - startPrb), nPorts});
      (mInterf = 0).run(streams_[c]);

      auto mPower = matx::make_tensor<float, 3>(
          (float *)(dTempBufferPtr2_ + c * tempBufferCellOffset_),
          {nSc, nPorts, config_.dl_max_gnb_layers});

      (mPower = mWHF.RealView()).run(streams_[c]);

      auto mSDiag = matx::make_tensor<float, 2>(
          (float *)(dTempBufferPtr1_ + c * tempBufferCellOffset_),
          {nSc, nPorts});

      (mSDiag = diag(remap<2>(mPower, mPorts))).run(streams_[c]);

      auto mSDiagPrb = matx::make_tensor<float, 3>(
          (float *)(dTempBufferPtr1_ + c * tempBufferCellOffset_),
          {(endPrb - startPrb), SUBCARRIERS_PER_PRB, nPorts});
      auto mSDiagPrbSum = matx::make_tensor<float, 2>(
          dSignalPowerPtr_ + nPrbSum * config_.ue_panel_el(),
          {(endPrb - startPrb), nPorts});

      (mSDiagPrbSum = matx::sum(mSDiagPrb * pPerScSignal, {1}))
          .run(streams_[c]);

      // intra-UE, inter-layer interference
      auto mPower2 =
          mPower.View({static_cast<int>(endPrb - startPrb), SUBCARRIERS_PER_PRB,
                       static_cast<int>(nPorts), config_.dl_max_gnb_layers});
      (mInterf = matx::sum(mPower2 * pPerScSignal, {1, 3})).run(streams_[c]);

      (mInterf = mInterf - mSDiagPrbSum).run(streams_[c]);

      nScSum += nSc;
      nPrbSum += (endPrb - startPrb);
      u++;
    }
    if (associations.assoc_.nActiveUsersInCell(c) > 0)
      active_cidx++;
  }

#ifdef MATX_NVTX_FLAGS
  nvtx_power_loop.reset();
#endif

// Interferers
#ifdef MATX_NVTX_FLAGS
  auto nvtx_interfere_loop = std::make_unique<matx::NvtxEvent>(
      "", "GENERATE SINRS AND MCS PRB DL: interferersPower_Loop",
      MATX_NVTX_LOG_USER);
#endif

  nScSum = 0;
  nPrbSum = 0;
  u = 0;

  // float totalPrbs = static_cast<float>( config_.subcarriers /
  // SUBCARRIERS_PER_PRB);
  float noiseVarDbm = -174.0 + 10.0 * log10(config_.bw) + config_.ue_nf;
  float noiseStd = sqrt(pow(10.0, (noiseVarDbm - 30) / 10.0));

  // interference:
  active_cidx = 0;
  for (int c = 0; c < associations.get_nTotalCells(); c++) {
    for (int u_in_c = 0; u_in_c < associations.uidx_in_cidx[c].size();
         u_in_c++) {

      if (!associations.assoc_.activeIndicator(u)) {
        u++;
        continue;
      }

      int cid = associations.assoc_.parentCidPerUser(u);
      int uid = associations.get_uid(u);

      int uNLayers = layers.nlayers_per_user(cid)(u_in_c);

      uint32_t startPrb = schedule[uid](0);

      uint32_t endPrb = schedule[uid](1);

      uint32_t start = startPrb * SUBCARRIERS_PER_PRB;
      uint32_t end = endPrb * SUBCARRIERS_PER_PRB;

      uint32_t nSc = (end - start);

      auto mInterfDiagPrbSum = matx::make_tensor<float, 2>(
          dInterfPowerPtr_ + nPrbSum * config_.ue_panel_el(),
          {(endPrb - startPrb), uNLayers});
      int active_icidx = -1;
      for (int ci = 0; ci < associations.get_nTotalCells();
           ci++) { // interference cell
        if (associations.assoc_.nActiveUsersInCell(ci) == 0) {
          continue;
        } else
          active_icidx++;

        int icid = associations.get_cid(ci);
        if (icid == cid)
          continue;

        if (channels.user_idx_map[icid].find(uid) ==
            channels.user_idx_map[icid].end())
          continue;

        float pPerScInterf =
            pow(10.0, (config_.get_gnb_power_by_cid(icid) - 30) / 10.0) /
            config_.subcarriers;

        auto mBeamformers =
            matx::slice<3>(beamformers.data(), {active_icidx, start, 0, 0},
                           {matxDropDim, end, config_.gnb_panel_el(),
                            config_.dl_max_gnb_layers});

        auto mW = matx::make_tensor<complex, 3>(
            dTempBufferPtr2_ + c * tempBufferCellOffset_,
            {nSc, config_.dl_max_ue_layers, config_.ue_panel_el()});

        auto mH = matx::make_tensor<complex, 3>(
            channels.get(icid, uid, 0, start).Data(),
            {nSc, config_.ue_panel_el(), config_.gnb_panel_el()});

        auto mHF = matx::make_tensor<complex, 3>(
            dTempBufferPtr1_ + c * tempBufferCellOffset_,
            {nSc, config_.ue_panel_el(), config_.dl_max_gnb_layers});

        auto mHFT = matx::make_tensor<complex, 3>(
            dTempBufferPtr2_ + c * tempBufferCellOffset_,
            {nSc, config_.dl_max_gnb_layers, config_.ue_panel_el()});

        auto mWHF = matx::make_tensor<complex, 3>(
            dTempBufferPtr_ + c * tempBufferCellOffset_,
            {nSc, uNLayers, config_.dl_max_gnb_layers});
        // auto mWHF =  matx::make_tensor<complex, 3>({nSc, uNLayers,
        // config_.dl_max_gnb_layers}, MATX_ASYNC_DEVICE_MEMORY);

        auto mWHFT = matx::make_tensor<complex, 3>(
            dTempBufferPtr2_ + c * tempBufferCellOffset_,
            {nSc, config_.dl_max_gnb_layers, uNLayers});

        auto mS1 = matx::make_tensor<complex, 3>(dTempBufferPtr1_ +
                                                     c * tempBufferCellOffset_,
                                                 {nSc, uNLayers, uNLayers});
        // auto mS1 = matx::make_tensor<complex, 3>({nSc, uNLayers, uNLayers},
        // MATX_ASYNC_DEVICE_MEMORY);

        (mHF = matmul(mH, mBeamformers)).run(streams_[c]);

        if (is_svd == true) // SVD bf
        {
          auto mBeamformersUe = matx::slice<3>(
              beamformersUe_[0].data(), {active_cidx, start, 0, 0},
              {matxDropDim, end, config_.ue_panel_el(),
               config_.dl_max_ue_layers});
          (mW = hermitianT(mBeamformersUe)).run(streams_[c]);
          (mWHF = matmul(mW.Slice<3>({0, 0, 0}, {matxEnd, uNLayers, matxEnd}),
                         mHF))
              .run(streams_[c]); // 0 2  1

        } else {
          (mWHF = remap<1>(mHF, layers.layers_per_user(cid, u_in_c)))
              .run(streams_[c]); // extract rows from layers
        }

        (mWHFT = hermitianT(mWHF)).run(streams_[c]);

        (mS1 = matmul(mWHF, mWHFT)).run(streams_[c]);

        auto mSReal = matx::make_tensor<float, 3>(
            (float *)(dTempBufferPtr2_ + c * tempBufferCellOffset_),
            {nSc, uNLayers, uNLayers});

        (mSReal = mS1.RealView()).run(streams_[c]);

        auto mSDiag = matx::make_tensor<float, 2>(
            (float *)(dTempBufferPtr1_ + c * tempBufferCellOffset_),
            {nSc, uNLayers});
        (mSDiag = diag(mSReal)).run(streams_[c]);
        auto mSDiagPrb = matx::make_tensor<float, 3>(
            (float *)(dTempBufferPtr1_ + c * tempBufferCellOffset_),
            {(endPrb - startPrb), SUBCARRIERS_PER_PRB, uNLayers});
        auto mSDiagPrbSumTemp = matx::make_tensor<float, 2>(
            (float *)(dTempBufferPtr2_ + c * tempBufferCellOffset_),
            {(endPrb - startPrb), uNLayers});

        (mSDiagPrbSumTemp = matx::sum(mSDiagPrb * pPerScInterf, {1}))
            .run(streams_[c]);

        (mInterfDiagPrbSum = mInterfDiagPrbSum + mSDiagPrbSumTemp)
            .run(streams_[c]);
        nScSum += nSc;
      }

      auto mSDiagPrbSumSignal = matx::make_tensor<float, 2>(
          dSignalPowerPtr_ + nPrbSum * config_.ue_panel_el(),
          {(endPrb - startPrb), uNLayers});

      auto mSinrs = matx::make_tensor<float, 1>(dSinrsPtr_ + nPrbSum,
                                                {(endPrb - startPrb)});
      auto mSinrsTemp = matx::make_tensor<float, 1>(
          (float *)(dTempBufferPtr_ + c * tempBufferCellOffset_),
          {(endPrb - startPrb)});
      auto mRsnrs = matx::slice<0>(
          sinrs.avg, {u}, {matx::matxDropDim}); // avg sinr results holder
      auto mMcss = matx::slice<0>(mcss.data, {u},
                                  {matx::matxDropDim}); // mcs results holder

      (mInterfDiagPrbSum = mInterfDiagPrbSum + pow(noiseStd, 2.0))
          .run(streams_[c]);
      (mInterfDiagPrbSum = mSDiagPrbSumSignal / mInterfDiagPrbSum)
          .run(streams_[c]);

      (mSinrs = min(mInterfDiagPrbSum, {1})).run(streams_[c]);

      (mSinrs = 10.0 * matx::log10(mSinrs)).run(streams_[c]);
      (mSinrsTemp = matx::pow(10.0, mSinrs / 10.0)).run(streams_[c]);
      (mRsnrs = matx::sum(mSinrsTemp)).run(streams_[c]);
      (mRsnrs = 10.0 * log10(mRsnrs / (endPrb - startPrb))).run(streams_[c]);
      (generatePrbMcs(mMcss, mRsnrs, uNLayers)).run(streams_[c]);

      // save the results to Sinrs class
      (sinrs.data.Slice<1>({u, startPrb}, {matxDropDim, endPrb}) = mSinrs)
          .run(streams_[c]);

      nPrbSum += (endPrb - startPrb);
      u++;
    }
    if (associations.assoc_.nActiveUsersInCell(c) > 0)
      active_cidx++;
  }

  for (int i = 0; i < associations.get_nTotalCells(); i++) {
    cudaEventRecord(streamEvents_[i], streams_[i]);
    cudaStreamWaitEvent(streams_[0], streamEvents_[i]);
  }

#ifdef MATX_NVTX_FLAGS
  nvtx_interfere_loop.reset();
#endif
}

void PrepareDl::cleanUp() {

  CUDA_CHECK_LAST_ERROR();

  cleanUpTd();

  cleanUpGenerateLayers();

  for (int i = 0; i < streams_.size(); i++) {
    cudaStreamSynchronize(streams_[i]);
    move_destroyed_stream(streams_[i]);
    cudaStreamDestroy(streams_[i]);
  }

  streams_.clear();

  // destroyCumac(cuMacApi);

  for (int i = 0; i < streamEvents_.size(); i++) {
    cudaEventDestroy(streamEvents_[i]);
  }
  streamEvents_.clear();

  matxFree(dTxTdSignalPtr_);
  dTxTdSignalPtr_ = nullptr;
  matxFree(dRxTdSignalPtr_);
  dRxTdSignalPtr_ = nullptr;
  matxFree(dSubFramesPtr_);
  dSubFramesPtr_ = nullptr;
  matxFree(dTempBufferPtr_);
  dTempBufferPtr_ = nullptr;
  matxFree(dTempBufferPtr1_);
  dTempBufferPtr1_ = nullptr;
  matxFree(dTxSignalsPtr_);
  dTxSignalsPtr_ = nullptr;
  matxFree(dTxSignalsBeforeSVDPtr_);
  dTxSignalsBeforeSVDPtr_ = nullptr;
  matxFree(dBtxFdSignalPtr_);
  dBtxFdSignalPtr_ = nullptr;

  if (matMulEndEvent_ != 0)
    cudaEventDestroy(matMulEndEvent_);
  matMulEndEvent_ = 0;
  CUDA_CHECK_LAST_ERROR();

  matxFree(dSinrsPtr_);
  dSinrsPtr_ = nullptr;

  matxFree(dSignalPowerPtr_);
  dSignalPowerPtr_ = nullptr;

  matxFree(dInterfPowerPtr_);
  dInterfPowerPtr_ = nullptr;

  // cuphy related
  cudaFree(dOutputDataPtr_);
  matxFree(hOutputDataPtr_);
}

void PrepareDl::syncCells(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations) {
  for (int i = 0; i < associations.get_nTotalCells(); i++) {
    cudaStreamSynchronize(streams_[i]);
  }
}

std::vector<uint32_t> PrepareDl::getRateMatchingOutput(int cell) {
  if (cell >= streams_.size()) {
    THROW_AERIAL_SIM_EXCEPTION("cell (" + std::to_string(cell) +
                               ") >= streams.size (" +
                               std::to_string(streams_.size()) + ")");
  }
  return cuphy_pdsch_pipeline.getRateMatchingOutput(streams_[cell]);
}

std::vector<uint8_t> PrepareDl::getTbInput(int cell) {
  if (cell >= streams_.size()) {
    THROW_AERIAL_SIM_EXCEPTION("cell (" + std::to_string(cell) +
                               ") >= streams.size (" +
                               std::to_string(streams_.size()) + ")");
  }
  const auto num = cuphy_pdsch_pipeline.asimPdschCuphyApi.tbSizePerCell[cell];
  std::vector<uint8_t> h_tb(num);
  CUDA_CHECK(cudaMemcpyAsync(
      h_tb.data(), cuphy_pdsch_pipeline.asimPdschCuphyApi.tbInputPtr[cell],
      num * sizeof(uint8_t), cudaMemcpyDeviceToHost, streams_[cell]));
  return h_tb;
}

pybind11::array_t<std::complex<float>> PrepareDl::getXtf(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations) {

  cudaDeviceSynchronize();

  // // dTxSignalsPtr_ is already in row major and permutated.
  // use matx syntax
  auto xtfTensor = matx::make_tensor<complex, 4>( // cuComplex
      (complex *)hOutputDataPtr_,
      {static_cast<int>(associations.get_nTotalCells()), config_.subcarriers,
       config_.symbols, config_.max_dmrs_ports()});

  auto pb = std::make_unique<matx::detail::MatXPybind>();

  auto np_ten = pb->TensorViewToNumpy(xtfTensor);

  return np_ten;
}

pybind11::array_t<std::complex<float>> PrepareDl::getOutputSignals(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    bool is_svd) {

  cudaDeviceSynchronize();

  tensor_t<complex, 4> mRxSignal;
  if (is_svd) {
    make_tensor(mRxSignal, dTxSignalsBeforeSVDPtr_,
                {static_cast<int>(associations.get_nTotalCells()),
                 config_.subcarriers, config_.symbols, config_.ue_panel_el()});
  } else {
    make_tensor(mRxSignal, dTxSignalsPtr_,
                {static_cast<int>(associations.get_nvirtual_cell()),
                 config_.subcarriers, config_.symbols, config_.ue_panel_el()});
  }

  auto pb = std::make_unique<matx::detail::MatXPybind>();

  auto np_ten = pb->TensorViewToNumpy(mRxSignal);
  return np_ten;
}

pybind11::array_t<std::complex<float>> PrepareDl::getRxSignalAfterSvdBf(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations) {

  auto mRxSignal = matx::make_tensor<complex, 4>(
      dTxSignalsPtr_,
      {static_cast<int>(associations.get_nvirtual_cell()), config_.subcarriers,
       config_.symbols, config_.ue_panel_el()});

  auto pb = std::make_unique<matx::detail::MatXPybind>();

  auto np_ten = pb->TensorViewToNumpy(mRxSignal);
  return np_ten;
}

void PrepareDl::demodulateGpuBatch(
    matx::tensor_t<complex, 4> &mRxSignal, // output
    matx::tensor_t<complex, 4> &mRxTdSignal,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    bool disableNoise) {

  float noise_var_dbm =
      -174.0 + 10.0 * log10(config_.fft_size * config_.scs) + config_.ue_nf;
  float noise_std = sqrt(pow(10.0, (noise_var_dbm - 30) / 10));

  int virtual_cell_num = associations.get_nvirtual_cell();

  for (int i = 0; i < virtual_cell_num; i++) {
    cudaEventRecord(streamEvents_[i], streams_[i]);
    cudaStreamWaitEvent(streams_[0], streamEvents_[i]);
  }

  auto mRxTdSignalC =
      mRxTdSignal.View({virtual_cell_num * config_.ue_panel_el(),
                        config_.symbols, (config_.fft_size + config_.cp)});
  auto mTempRes1 = make_tensor<complex, 4>(
      dTempBufferPtr1_, {virtual_cell_num, config_.ue_panel_el(),
                         config_.symbols, (config_.fft_size)});
  auto mTempRes = make_tensor<complex, 4>(
      dTempBufferPtr_, {virtual_cell_num, config_.ue_panel_el(),
                        config_.symbols, (config_.fft_size)});
  auto mTempResC = make_tensor<complex, 3>(
      dTempBufferPtr_, {virtual_cell_num * config_.ue_panel_el(),
                        config_.symbols, (config_.fft_size)});
  auto mNoise = make_tensor<complex, 4>(
      dTempBufferPtr_, {virtual_cell_num, config_.ue_panel_el(),
                        config_.symbols, (config_.fft_size + config_.cp)});

  float f = noise_std * M_SQRT1_2;

  if (disableNoise) {
    complex ones(0.0, 0.0);
    (mNoise = ones).run(streams_[0]);
  } else {
    (mNoise =
         random<complex, 4>({virtual_cell_num, config_.ue_panel_el(),
                             config_.symbols, (config_.fft_size + config_.cp)},
                            NORMAL, seed_.gen()))
        .run(streams_[0]);
  }

  (mRxTdSignal = mRxTdSignal + (mNoise * f)).run(streams_[0]);

  float norm = 1.0f / static_cast<float>(config_.fft_size);
  (mRxSignal = 0).run(streams_[0]);

  auto slice =
      mRxTdSignalC.Slice<3>({0, 0, config_.cp}, {matxEnd, matxEnd, matxEnd});

  (mTempResC = fft(slice)).run(streams_[0]);

  (mTempRes1 = fftshift1D(mTempRes * norm)).run(streams_[0]);

  auto src = mTempRes1.Slice<4>(
      {0, 0, 0, ((config_.fft_size - config_.subcarriers) / 2)},
      {matxEnd, matxEnd, matxEnd,
       ((config_.fft_size + config_.subcarriers) / 2)});
  (mRxSignal = src.Permute({0, 3, 2, 1})).run(streams_[0]);

  CUDA_CHECK_LAST_ERROR();
}

void PrepareDl::modulateAndConvGpuList(
    matx::tensor_t<complex, 4> &mRxTdSignal,  //  output
    matx::tensor_t<complex, 4> &mBtxFdSignal, // beamformed xtf
    matx::tensor_t<aerialsim::LayersValueType, 1> &userLayers,
    matx::tensor_t<aerialsim::FiltersValueType, 6> &filter, int filterSize,
    uint32_t start, uint32_t end, uint32_t cellIdInterf, uint32_t cellId,
    float tx_power_dbm) {

  auto mTxTdSignal = make_tensor<complex, 3>(
      dTxTdSignalPtr_ + cellId * config_.symbols * config_.gnb_panel_el() *
                            (config_.fft_size + config_.cp),
      {config_.gnb_panel_el(), config_.symbols, config_.fft_size + config_.cp});

  auto mSubFrames = matx::make_tensor<complex, 3>(
      dSubFramesPtr_ +
          cellId * config_.gnb_panel_el() * config_.symbols * config_.fft_size,
      {config_.gnb_panel_el(), config_.symbols, config_.fft_size});

  auto mTemp = matx::make_tensor<complex, 3>(
      dTempBufferPtr1_ + cellId * tempBufferCellOffset_,
      {config_.gnb_panel_el(), config_.symbols, (config_.fft_size)});

  auto tr = matx::make_tensor<complex, 3>(
      dTempBufferPtr1_ + cellId * tempBufferCellOffset_,
      {config_.ue_panel_el(), config_.symbols,
       (config_.fft_size + config_.cp)});

  auto mBtxFdSignal_cell = matx::slice<3>(
      mBtxFdSignal, {cellIdInterf, 0, 0, 0},
      {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});

  auto mcirs_tmp_copy = matx::make_tensor<complex, 6>(
      {config_.gnb_panel_nh, config_.gnb_panel_nv, config_.ue_panel_nh,
       config_.ue_panel_nv, config_.symbols, filterSize},
      MATX_ASYNC_DEVICE_MEMORY);
  (mcirs_tmp_copy = filter.Permute({1, 2, 3, 4, 0, 5})).run(streams_[cellId]);
  auto mcirs =
      mcirs_tmp_copy.View({config_.gnb_panel_el(), config_.ue_panel_el(),
                           config_.symbols, filterSize});

  // zero padding used to take fast_path for cufft.
  // Since fft_size (signal_size + filter_size - 1) = 8479
  // According to cufft we can get the fast-path if the size is made up of the
  // product of powers of primes If we pad by 1, 8480 = 2^5 x 5^1 x 53^1
  constexpr int zero_pad = 1;
  auto mcirs_pad = matx::concat(
      3, mcirs,
      matx::zeros<complex>({config_.gnb_panel_el(), config_.ue_panel_el(),
                            config_.symbols, zero_pad}));

  auto tempRes = matx::make_tensor<complex, 4>(
      {config_.gnb_panel_el(), config_.ue_panel_el(), config_.symbols,
       (config_.fft_size + config_.cp + filterSize - 1 + zero_pad)},
      matx::MATX_ASYNC_DEVICE_MEMORY, streams_[cellId]);

  auto mRxTdSignal_cell = matx::slice<3>(
      mRxTdSignal, {cellId, 0, 0, 0},
      {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});

  auto idx = userLayers; // rank 1, e.g, [0,2]

#ifdef DEBUG_MODE
                         // printf("userLayers in modulateAndConvGpuList: \n");
                         // auto idx_tmp = matx::make_tensor<uint32_t,
                         // 1>({idx.Size(0)}); (idx_tmp = idx).run();
                         // print(idx_tmp);
#endif

  // Modulate
  nvtxRangePushA("modulateGpu");

  // To achieve E[|g*x[n]|^2] = 1
  float factor = sqrt(static_cast<float>(config_.gnb_panel_el())) *
                 static_cast<float>(config_.fft_size) /
                 sqrt(static_cast<float>(config_.subcarriers));

  (mSubFrames = 0).run(streams_[cellId]);
  (tempRes = 0).run(streams_[cellId]);
  (mTxTdSignal = 0).run(streams_[cellId]);
  (tr = 0).run(streams_[cellId]);

  auto src0 = mBtxFdSignal_cell.Permute({2, 1, 0}).Slice<3>(
      {0, 0, start}, {matxEnd, matxEnd, end});
  auto dst0 = mSubFrames.Slice<3>(
      {0, 0, (config_.fft_size - config_.subcarriers) / 2 + start},
      {matxEnd, matxEnd, (config_.fft_size - config_.subcarriers) / 2 + end});

  (dst0 = src0).run(streams_[cellId]);

  (mTemp = ifftshift1D(mSubFrames)).run(streams_[cellId]);

  (mSubFrames = ifft(mTemp)).run(streams_[cellId]);

  auto src = mSubFrames.Slice<3>({0, 0, config_.fft_size - config_.cp},
                                 {matxEnd, matxEnd, config_.fft_size});
  auto dst = mTxTdSignal.Slice<3>({0, 0, 0}, {matxEnd, matxEnd, config_.cp});
  (dst = src).run(streams_[cellId]);
  auto src1 =
      mSubFrames.Slice<3>({0, 0, 0}, {matxEnd, matxEnd, config_.fft_size});
  auto dst1 = mTxTdSignal.Slice<3>(
      {0, 0, config_.cp}, {matxEnd, matxEnd, config_.fft_size + config_.cp});
  (dst1 = src1).run(streams_[cellId]);
  (mTxTdSignal = mTxTdSignal * factor).run(streams_[cellId]);
  nvtxRangePop();
  // End Modulate
  // Convolution
  nvtxRangePush("mtConvGpu");

  const float elSqrtPow =
      sqrt(pow(10, (tx_power_dbm - 30) / 10) / config_.gnb_panel_el());

  auto clonedSignal = mTxTdSignal.Clone<4>(
      {matxKeepDim, idx.Size(0), matxKeepDim, matxKeepDim});

  ((remap<1>(tempRes, idx)) =
       matx::conv1d(remap<1>(mcirs_pad * elSqrtPow, idx), clonedSignal,
                    matx::matxConvCorrMode_t::MATX_C_MODE_FULL,
                    matx::matxConvCorrMethod_t::MATX_C_METHOD_FFT))
      .run(streams_[cellId]);

  // matx::conv1d_impl((remap<1>(tempRes, idx)), remap<1>(mcirs, idx),
  // clonedSignal,
  //              matx::matxConvCorrMode_t::MATX_C_MODE_FULL, streams_[cellId]);

  auto t = tempRes.Slice<4>(
      {0, 0, 0, 0}, {matxEnd, matxEnd, matxEnd, config_.fft_size + config_.cp});

  auto perm = t.Permute({1, 2, 3, 0});

  auto dst3 = remap<0>(mRxTdSignal_cell, idx);

  matx::sum_impl(remap<0>(tr, idx), remap<0>(perm, idx), streams_[cellId]);

  (dst3 = dst3 + remap<0>(tr, idx)).run(streams_[cellId]);

  nvtxRangePop();
  // End Convolution
  CUDA_CHECK_LAST_ERROR();
}

template <typename BeamformersType>
void PrepareDl::applyBFgNB(
    matx::tensor_t<complex, 4> mBtxFdSignal, // output, beamformed xtf signal
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    BeamformersType &beamformers,
    matx::tensor_t<complex, 4> &mTxSignals // input xtf signal
) {

  nvtxRangePush("apply beamformers gnb");

  auto b = mTxSignals
               .View({static_cast<int>(associations.get_nActiveCells()) *
                          config_.subcarriers,
                      config_.symbols, config_.max_dmrs_ports()})
               .Permute({0, 2, 1});

  auto mBeamformersDl = beamformers.data().View(
      {static_cast<int>(associations.get_nActiveCells()) * config_.subcarriers,
       config_.gnb_panel_el(), config_.max_dmrs_ports()});

  auto mBtxFdSignal_tmp = matx::make_tensor<complex, 3>(
      dTempBufferPtr_, {associations.get_nActiveCells() * config_.subcarriers,
                        config_.gnb_panel_el(), config_.symbols});

  (mBtxFdSignal_tmp = matmul(mBeamformersDl, b)).run(streams_[0]);

  (mBtxFdSignal.View(
       {static_cast<int>(associations.get_nActiveCells()) * config_.subcarriers,
        config_.symbols, config_.gnb_panel_el()}) =
       mBtxFdSignal_tmp.Permute({0, 2, 1}))
      .run(streams_[0]);

  cudaEventRecord(matMulEndEvent_, streams_[0]);
  for (int i = 0; i < streams_.size(); i++)
    cudaStreamWaitEvent(streams_[i], matMulEndEvent_);

  nvtxRangePop();
  CUDA_CHECK_LAST_ERROR();
}

void PrepareDl::loadInput(const FiltersType &filter) {
  filters_.clear(); // only keep one slot filters
  filters_.emplace_back(filter);

  // Don't think this is necessary since import_numpy in filters should be in
  // managed memory cudaDeviceSynchronize();

  CUDA_CHECK_LAST_ERROR();
}

void PrepareDl::loadInput(const std::vector<int> &cids_filter,
                          const std::vector<std::vector<int>> &uids_filter,
                          const py::dict &gpuFilters, const int fs) {

  loadInput(Filters<int>(config_, gpuFilters, cids_filter, uids_filter, fs));
}

py::dict PrepareDl::getSelectedLayers() { return layers_[0].toPython(); }
py::dict PrepareDl::getPorts() { return ports_[0].toPython(); }
std::vector<uint32_t> &PrepareDl::getMaxPorts(uint32_t stream) {
  cudaMemcpyAsync(maxPortsVector_[stream].data(),
                  gen_layers_ptrs.dMaxPortsPtr_ +
                      stream * gen_layers_ptrs.maxPortsStreamOffset_,
                  sizeof(uint32_t) * maxPortsVector_[stream].size(),
                  cudaMemcpyDeviceToHost, streams_[stream]);
  cudaStreamSynchronize(streams_[stream]);
  return maxPortsVector_[stream];
}

pybind11::array_t<int> PrepareDl::getSchedule() {

  auto pb = std::make_unique<matx::detail::MatXPybind>();

  auto np_ten = pb->TensorViewToNumpy(schedule_[0].data);
  return np_ten;
}

const pybind11::array_t<matx::detail::matx_convert_complex_type<
    PrepareDl::BeamformersTypeGNB::value_type>>
PrepareDl::getBeamformers() {
  return beamformers_[0].toPython();
}

const pybind11::array_t<matx::detail::matx_convert_complex_type<
    PrepareDl::BeamformersTypeUE::value_type>>
PrepareDl::getBeamformersUe() {
  return beamformersUe_[0].toPython();
  ;
}

std::vector<std::vector<std::complex<float>>> &PrepareDl::getV() {
  cudaDeviceSynchronize();
  return bmdl.getV();
}

std::vector<std::vector<std::complex<float>>> &PrepareDl::getU() {
  cudaDeviceSynchronize();
  return bmdl.getU();
}

std::vector<std::vector<float>> &PrepareDl::getS() {
  cudaDeviceSynchronize();
  return bmdl.getS();
}

std::vector<std::vector<float>> &PrepareDl::getUeSnrs() {
  cudaDeviceSynchronize();
  return bmdl.getUeSnrs();
}

std::vector<std::vector<float>> &PrepareDl::getUeSnrsSVD() {
  cudaDeviceSynchronize();
  return bmdl.getUeSnrsSVD();
}

} // namespace aerialsim
