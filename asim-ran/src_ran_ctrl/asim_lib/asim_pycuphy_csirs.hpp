// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "matx.h"
#include "logger.hpp"
#include "cuphy.hpp"
#include "cuphy_hdf5.hpp"
#include "pycuphy_csirs_tx.hpp"

namespace asim_cuphy {

struct CsiRsTxConfigParam {
  cuphyCsirsRrcDynPrm_t csiRsRrcDynParam;
  cuphyPmWOneLayer_t m_csirs_precoding_matrix;
};
// Per Cell CSI RS config
struct CsiRsTxConfigParamPerCell {
  std::vector<CsiRsTxConfigParam> csiRsConfigPerCell;
  int num_REs{0};
  int ports{0};
};

class ASIM_EXPORT PycuphyCsiRSTxPipeline final {
public:
  PycuphyCsiRSTxPipeline(
      const cudaStream_t csiRsTxCudaStream,
      const std::vector<cuphyCellStatPrm_t> &cellStatPrmVecIn,
      uint16_t nMaxCellsPerSlot);
  void buildCsiRsTxDynParams(
      const std::vector<CsiRsTxConfigParamPerCell> &csiRsTxConfigList);
  void runCsiRxTx();

  const std::vector<cuphy::tensor_device> &getDataTxTensor() const {
    return m_data_tx_tensor;
  }

private:
  cudaStream_t m_csiRsTxCudaStream;
  cuphyTracker_t m_puschTracker;
  std::vector<cuphyCellStatPrm_t> m_cellStatPrmVec;
  // Static params
  cuphyCsirsStatPrms_t m_csirsStatPrms;
  // Dynamic params
  std::vector<cuphyCsirsRrcDynPrm_t> m_rrc_params;
  std::vector<cuphyCsirsCellDynPrm_t> m_cell_params;
  std::vector<cuphyCsirsDataOut_t> m_output_data;
  std::vector<cuphyTensorPrm_t> m_output_tensorPrm;
  std::vector<matx::tensor_t<__half2, 3>> m_matx_output_buff;
  std::vector<cuphy::tensor_device> m_data_tx_tensor;
  uint16_t m_nPrecodingMatrices{0}; /*!< number of precoding matrices */
  std::vector<cuphyPmWOneLayer_t> m_csirs_precoding_matrix;
  cuphyCsirsDynPrms_t m_csirsDynPrms;

  std::unique_ptr<pycuphy::CsiRsTx> m_pycuphyCsiRsTx;
};
} // namespace asim_cuphy