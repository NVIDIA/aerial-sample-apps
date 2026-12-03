// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef __ASIM_CUPHY_SRS_HPP__
#define __ASIM_CUPHY_SRS_HPP__

#include "cuphy.h"
#include "cuphy_api.h"
#include "cuphy.hpp"
#include "cuphy_internal.h"
#include "cuphy_channels.hpp"
#include "asim.hpp"
#include "hdf5hpp.hpp"
#include "asim_common_utils.hpp"
#include "pycuphy_srs_chest.hpp"
#include "logger.hpp"

namespace asim_cuphy {
////////////////////////////////////////////////////////////////////////
// asim_cuphy::SrsTxPipeline
// Class to manage SRS Tx pipeline
// Calls cuPHY/UEsim SRS Tx
// Generates SRS TF grid at UE
class SrsTxPipeline {
public:
  SrsTxPipeline(const uint16_t nMaxSrsUes, const uint16_t nSlotsPerFrame)
      : srsTxTracker({.pMemoryFootprint = nullptr}),
        srsTxStatPrms({.nMaxSrsUes = nMaxSrsUes,
                       .nSlotsPerFrame = nSlotsPerFrame,
                       .nSymbsPerSlot = 14,
                       .pOutInfo = &srsTxTracker}),
        cuphySrsTx(srsTxStatPrms) {}

  void setup(cuphySrsTxDynPrms_t &srsTxDynPrms) {
    cuphySrsTx.setup(srsTxDynPrms);
  }

  void run() { cuphySrsTx.run(); }

private:
  cuphyTracker_t srsTxTracker{};
  cuphySrsTxStatPrms_t srsTxStatPrms{};

  cuphy::srs_tx cuphySrsTx;
};

// SRS Rx pipeline
class SrsRxPipeline {
public:
  SrsRxPipeline(uint8_t chEstDuration,
                const aerialsim::Config::SRS_ch_est_enum chEstAlgoType,
                const cudaStream_t &srsRxCudaStream);
  ~SrsRxPipeline();
  void initSrsChEstFilters(uint8_t chEstDuration);
  std::unique_ptr<pycuphy::SrsChannelEstimator> &getSrsChannelEstimator() {
    return m_pycuphy_srs_chnl_est;
  }

private:
  cuphySrsFilterPrms_t m_srsFilterPrms{};

  // rkhs filters
  cuphySrsRkhsPrms_t m_srsRkhsPrms{};
  cuphy::buffer<cuphyRkhsGridPrms_t, cuphy::pinned_alloc> cpuBufferRkhsGridPrms;
  cuphy::tensor_device eigenVecTable[NUM_RKHS_GRIDS];
  cuphy::tensor_device eigenValueTable[NUM_RKHS_GRIDS];
  cuphy::tensor_device eigenCorrTable[NUM_RKHS_GRIDS];
  cuphy::tensor_device secondStageTwiddleFactorsTable;
  cuphy::tensor_device secondStageFourierPermTable;

  cuphySrsChEstAlgoType_t m_chEstAlgoType{};
  std::unique_ptr<pycuphy::SrsChannelEstimator> m_pycuphy_srs_chnl_est;
  cudaStream_t m_srsRxCudaStream{};

  cuphy::tensor_device tPrmFocc_table;
  cuphy::tensor_device tPrmFocc_comb2_table;
  cuphy::tensor_device tPrmFocc_comb4_table;
  cuphy::tensor_device tPrmW_comb2_nPorts1_wide;
  cuphy::tensor_device tPrmW_comb2_nPorts2_wide;
  cuphy::tensor_device tPrmW_comb2_nPorts4_wide;
  cuphy::tensor_device tPrmW_comb2_nPorts8_wide;
  cuphy::tensor_device tPrmW_comb4_nPorts1_wide;
  cuphy::tensor_device tPrmW_comb4_nPorts2_wide;
  cuphy::tensor_device tPrmW_comb4_nPorts4_wide;
  cuphy::tensor_device tPrmW_comb4_nPorts6_wide;
  cuphy::tensor_device tPrmW_comb4_nPorts12_wide;
  cuphy::tensor_device tPrmW_comb2_nPorts1_narrow;
  cuphy::tensor_device tPrmW_comb2_nPorts2_narrow;
  cuphy::tensor_device tPrmW_comb2_nPorts8_narrow;
  cuphy::tensor_device tPrmW_comb2_nPorts4_narrow;
  cuphy::tensor_device tPrmW_comb4_nPorts1_narrow;
  cuphy::tensor_device tPrmW_comb4_nPorts2_narrow;
  cuphy::tensor_device tPrmW_comb4_nPorts4_narrow;
  cuphy::tensor_device tPrmW_comb4_nPorts6_narrow;
  cuphy::tensor_device tPrmW_comb4_nPorts12_narrow;
};

inline SrsRxPipeline::SrsRxPipeline(
    const uint8_t chEstDuration,
    const aerialsim::Config::SRS_ch_est_enum chEstAlgoType,
    const cudaStream_t &srsRxCudaStream)
    : m_srsRxCudaStream(srsRxCudaStream) {
  /* to initialize m_srsFilterPrms */
  initSrsChEstFilters(chEstDuration);

  uint8_t enableDelayOffsetCorrection = 1; // Hard-code to enable delay
                                           // offset correction (todo: to
                                           // add into API)
  uint8_t chEstToL2NormalizationAlgo = 0;  // Only used for FAPI
  float chEstToL2ConstantScaler = 0;       // Only used for FAPI

  if (chEstAlgoType == aerialsim::Config::SRS_ch_est_enum::MMSE) {
    m_chEstAlgoType = SRS_CH_EST_ALGO_TYPE_MMSE;
  } else if (chEstAlgoType == aerialsim::Config::SRS_ch_est_enum::RKHS) {
    m_chEstAlgoType = SRS_CH_EST_ALGO_TYPE_RKHS;
  } else if (chEstAlgoType == aerialsim::Config::SRS_ch_est_enum::ML) {
    m_chEstAlgoType = SRS_CH_EST_ALGO_TYPE_MMSE; // L1 won't be used
  } else {
    THROW_AERIAL_SIM_EXCEPTION("Unknown SRS channel estimation algorithm.");
  }

  m_pycuphy_srs_chnl_est = std::make_unique<pycuphy::SrsChannelEstimator>(
      m_srsFilterPrms, m_srsRkhsPrms, m_chEstAlgoType,
      chEstToL2NormalizationAlgo, chEstToL2ConstantScaler,
      enableDelayOffsetCorrection, m_srsRxCudaStream);
}
inline SrsRxPipeline::~SrsRxPipeline() { m_pycuphy_srs_chnl_est = nullptr; }

inline void SrsRxPipeline::initSrsChEstFilters(uint8_t chEstDuration) {
  hdf5hpp::hdf5_file fInput{};
  try {
    const auto path =
        asim_cuphy::path_to_channel_estimation_coefficients(chEstDuration);
    fInput = hdf5hpp::hdf5_file::open(path.c_str());
  } catch (const std::exception &e) {
    LOG(ERROR) << "An error occurred while opening the HDF5 file: " << e.what()
               << "\n";
  } catch (...) {
    LOG(ERROR) << "An unknown error occurred while opening the HDF5 file.";
  }

  tPrmFocc_table = cuphy::tensor_from_dataset(
      fInput.open_dataset("focc_table"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmFocc_comb2_table = cuphy::tensor_from_dataset(
      fInput.open_dataset("focc_table_comb2"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmFocc_comb4_table = cuphy::tensor_from_dataset(
      fInput.open_dataset("focc_table_comb4"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts1_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts1_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts2_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts2_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts4_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts4_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts8_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts8_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts1_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts1_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts2_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts2_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts4_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts4_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts6_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts6_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts12_wide = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts12_wide"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts1_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts1_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts2_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts2_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts4_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts4_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb2_nPorts8_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb2_nPorts8_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts1_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts1_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts2_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts2_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts4_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts4_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts6_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts6_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);
  tPrmW_comb4_nPorts12_narrow = cuphy::tensor_from_dataset(
      fInput.open_dataset("W_comb4_nPorts12_narrow"), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);

  cudaStreamSynchronize(m_srsRxCudaStream);

  m_srsFilterPrms.tPrmFocc_table.desc = tPrmFocc_table.desc().handle();
  m_srsFilterPrms.tPrmFocc_table.pAddr = tPrmFocc_table.addr();
  m_srsFilterPrms.tPrmFocc_comb2_table.desc =
      tPrmFocc_comb2_table.desc().handle();
  m_srsFilterPrms.tPrmFocc_comb2_table.pAddr = tPrmFocc_comb2_table.addr();
  m_srsFilterPrms.tPrmFocc_comb4_table.desc =
      tPrmFocc_comb4_table.desc().handle();
  m_srsFilterPrms.tPrmFocc_comb4_table.pAddr = tPrmFocc_comb4_table.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts1_wide.desc =
      tPrmW_comb2_nPorts1_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts1_wide.pAddr =
      tPrmW_comb2_nPorts1_wide.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts2_wide.desc =
      tPrmW_comb2_nPorts2_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts2_wide.pAddr =
      tPrmW_comb2_nPorts2_wide.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts4_wide.desc =
      tPrmW_comb2_nPorts4_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts4_wide.pAddr =
      tPrmW_comb2_nPorts4_wide.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts8_wide.desc =
      tPrmW_comb2_nPorts8_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts8_wide.pAddr =
      tPrmW_comb2_nPorts8_wide.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts1_wide.desc =
      tPrmW_comb4_nPorts1_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts1_wide.pAddr =
      tPrmW_comb4_nPorts1_wide.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts2_wide.desc =
      tPrmW_comb4_nPorts2_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts2_wide.pAddr =
      tPrmW_comb4_nPorts2_wide.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts4_wide.desc =
      tPrmW_comb4_nPorts4_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts4_wide.pAddr =
      tPrmW_comb4_nPorts4_wide.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts6_wide.desc =
      tPrmW_comb4_nPorts6_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts6_wide.pAddr =
      tPrmW_comb4_nPorts6_wide.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts12_wide.desc =
      tPrmW_comb4_nPorts12_wide.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts12_wide.pAddr =
      tPrmW_comb4_nPorts12_wide.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts1_narrow.desc =
      tPrmW_comb2_nPorts1_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts1_narrow.pAddr =
      tPrmW_comb2_nPorts1_narrow.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts2_narrow.desc =
      tPrmW_comb2_nPorts2_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts2_narrow.pAddr =
      tPrmW_comb2_nPorts2_narrow.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts8_narrow.desc =
      tPrmW_comb2_nPorts8_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts8_narrow.pAddr =
      tPrmW_comb2_nPorts8_narrow.addr();
  m_srsFilterPrms.tPrmW_comb2_nPorts4_narrow.desc =
      tPrmW_comb2_nPorts4_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb2_nPorts4_narrow.pAddr =
      tPrmW_comb2_nPorts4_narrow.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts1_narrow.desc =
      tPrmW_comb4_nPorts1_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts1_narrow.pAddr =
      tPrmW_comb4_nPorts1_narrow.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts2_narrow.desc =
      tPrmW_comb4_nPorts2_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts2_narrow.pAddr =
      tPrmW_comb4_nPorts2_narrow.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts4_narrow.desc =
      tPrmW_comb4_nPorts4_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts4_narrow.pAddr =
      tPrmW_comb4_nPorts4_narrow.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts6_narrow.desc =
      tPrmW_comb4_nPorts6_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts6_narrow.pAddr =
      tPrmW_comb4_nPorts6_narrow.addr();
  m_srsFilterPrms.tPrmW_comb4_nPorts12_narrow.desc =
      tPrmW_comb4_nPorts12_narrow.desc().handle();
  m_srsFilterPrms.tPrmW_comb4_nPorts12_narrow.pAddr =
      tPrmW_comb4_nPorts12_narrow.addr();
  m_srsFilterPrms.noisEstDebias_comb2_nPorts1 =
      fInput
          .open_dataset(
              "srsNoiseEstDebiasPrms")[0]["noisEstDebias_comb2_nPorts1"]
          .as<float>();
  m_srsFilterPrms.noisEstDebias_comb2_nPorts2 =
      fInput
          .open_dataset(
              "srsNoiseEstDebiasPrms")[0]["noisEstDebias_comb2_nPorts2"]
          .as<float>();
  m_srsFilterPrms.noisEstDebias_comb2_nPorts4 =
      fInput
          .open_dataset(
              "srsNoiseEstDebiasPrms")[0]["noisEstDebias_comb2_nPorts4"]
          .as<float>();
  m_srsFilterPrms.noisEstDebias_comb4_nPorts1 =
      fInput
          .open_dataset(
              "srsNoiseEstDebiasPrms")[0]["noisEstDebias_comb4_nPorts1"]
          .as<float>();
  m_srsFilterPrms.noisEstDebias_comb4_nPorts2 =
      fInput
          .open_dataset(
              "srsNoiseEstDebiasPrms")[0]["noisEstDebias_comb4_nPorts2"]
          .as<float>();
  m_srsFilterPrms.noisEstDebias_comb4_nPorts4 =
      fInput
          .open_dataset(
              "srsNoiseEstDebiasPrms")[0]["noisEstDebias_comb4_nPorts4"]
          .as<float>();

  // RKHS filters
  cpuBufferRkhsGridPrms =
      cuphy::buffer<cuphyRkhsGridPrms_t, cuphy::pinned_alloc>(NUM_RKHS_GRIDS);
  m_srsRkhsPrms.pRkhsGridPrms = cpuBufferRkhsGridPrms.addr();
  m_srsRkhsPrms.nGridSizes = NUM_RKHS_GRIDS;

  for (int i = 0; i < m_srsRkhsPrms.nGridSizes; i++) {
    m_srsRkhsPrms.pRkhsGridPrms[i].nEigs =
        fInput.open_dataset("rkhsGridPrms")[i]["nEigs"].as<uint8_t>();
    m_srsRkhsPrms.pRkhsGridPrms[i].gridSize =
        fInput.open_dataset("rkhsGridPrms")[i]["gridSize"].as<uint16_t>();
    m_srsRkhsPrms.pRkhsGridPrms[i].zpGridSize =
        fInput.open_dataset("rkhsGridPrms")[i]["zpGridSize"].as<uint16_t>();
  }

  for (int gridIdx = 0; gridIdx < NUM_RKHS_GRIDS; ++gridIdx) {
    std::string str1 = "srsRkhs_eigenVecs_grid";
    std::string str2 = std::to_string(gridIdx);
    std::string str3 = str1 + str2;

    eigenVecTable[gridIdx] = cuphy::tensor_from_dataset(
        fInput.open_dataset(str3.c_str()), CUPHY_R_16F,
        cuphy::tensor_flags::align_tight, m_srsRxCudaStream);

    cpuBufferRkhsGridPrms[gridIdx].eigenVecs.desc =
        eigenVecTable[gridIdx].desc().handle();
    cpuBufferRkhsGridPrms[gridIdx].eigenVecs.pAddr =
        eigenVecTable[gridIdx].addr();

    str1 = "srsRkhs_eigValues_grid";
    str3 = str1 + str2;

    eigenValueTable[gridIdx] = cuphy::tensor_from_dataset(
        fInput.open_dataset(str3.c_str()), CUPHY_R_16F,
        cuphy::tensor_flags::align_tight, m_srsRxCudaStream);

    cpuBufferRkhsGridPrms[gridIdx].eigenValues.desc =
        eigenValueTable[gridIdx].desc().handle();
    cpuBufferRkhsGridPrms[gridIdx].eigenValues.pAddr =
        eigenValueTable[gridIdx].addr();

    str1 = "srsRkhs_eigenCorr_grid";
    str3 = str1 + str2;

    eigenCorrTable[gridIdx] = cuphy::tensor_from_dataset(
        fInput.open_dataset(str3.c_str()), CUPHY_C_16F,
        cuphy::tensor_flags::align_tight, m_srsRxCudaStream);

    cpuBufferRkhsGridPrms[gridIdx].eigenCorr.desc =
        eigenCorrTable[gridIdx].desc().handle();
    cpuBufferRkhsGridPrms[gridIdx].eigenCorr.pAddr =
        eigenCorrTable[gridIdx].addr();
  }

  std::string str = "srsRkhs_secondStageTwiddleFactors_grid2";

  secondStageTwiddleFactorsTable = cuphy::tensor_from_dataset(
      fInput.open_dataset(str.c_str()), CUPHY_C_16F,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);

  cpuBufferRkhsGridPrms[2].secondStageTwiddleFactors.desc =
      secondStageTwiddleFactorsTable.desc().handle();
  cpuBufferRkhsGridPrms[2].secondStageTwiddleFactors.pAddr =
      secondStageTwiddleFactorsTable.addr();

  str = "srsRkhs_secondStageFourierPerm_grid2";

  secondStageFourierPermTable = cuphy::tensor_from_dataset(
      fInput.open_dataset(str.c_str()), CUPHY_R_8U,
      cuphy::tensor_flags::align_tight, m_srsRxCudaStream);

  cpuBufferRkhsGridPrms[2].secondStageFourierPerm.desc =
      secondStageFourierPermTable.desc().handle();
  cpuBufferRkhsGridPrms[2].secondStageFourierPerm.pAddr =
      secondStageFourierPermTable.addr();

  fInput.close();

  cudaStreamSynchronize(m_srsRxCudaStream);
}
} // namespace asim_cuphy

#endif
