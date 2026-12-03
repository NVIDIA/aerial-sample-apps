// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "asim_pycuphy_csirs.hpp"

namespace asim_cuphy {
PycuphyCsiRSTxPipeline::PycuphyCsiRSTxPipeline(
    const cudaStream_t csiRsTxCudaStream,
    const std::vector<cuphyCellStatPrm_t> &cellStatPrmVecIn,
    uint16_t nMaxCellsPerSlot) {
  m_csiRsTxCudaStream = csiRsTxCudaStream;
  // GPU memory footprint tracking
  m_puschTracker.pMemoryFootprint = nullptr;
  m_csirsStatPrms.pOutInfo = &m_puschTracker;
  m_csirsStatPrms.nCells = cellStatPrmVecIn.size();
  m_cellStatPrmVec.resize(m_csirsStatPrms.nCells);
  for (uint32_t cellIdx = 0; cellIdx < m_csirsStatPrms.nCells; cellIdx++) {
    m_cellStatPrmVec[cellIdx].phyCellId = cellStatPrmVecIn[cellIdx].phyCellId;
    m_cellStatPrmVec[cellIdx].nRxAnt = cellStatPrmVecIn[cellIdx].nRxAnt;
    m_cellStatPrmVec[cellIdx].nRxAntSrs = cellStatPrmVecIn[cellIdx].nRxAntSrs;
    m_cellStatPrmVec[cellIdx].nTxAnt = cellStatPrmVecIn[cellIdx].nTxAnt;
    m_cellStatPrmVec[cellIdx].nPrbUlBwp = cellStatPrmVecIn[cellIdx].nPrbUlBwp;
    m_cellStatPrmVec[cellIdx].nPrbDlBwp = cellStatPrmVecIn[cellIdx].nPrbDlBwp;
    m_cellStatPrmVec[cellIdx].mu = cellStatPrmVecIn[cellIdx].mu;

    m_cellStatPrmVec[cellIdx].pPuschCellStatPrms = nullptr;
    m_cellStatPrmVec[cellIdx].pPucchCellStatPrms = nullptr;
  }
  m_csirsStatPrms.pCellStatPrms = m_cellStatPrmVec.data();
  m_csirsStatPrms.nMaxCellsPerSlot = nMaxCellsPerSlot;
  m_pycuphyCsiRsTx = std::make_unique<pycuphy::CsiRsTx>(&m_csirsStatPrms);
  // Dynamic param init
  m_csirs_precoding_matrix.reserve(m_csirsStatPrms.nCells *
                                   CUPHY_CSIRS_MAX_NUM_PARAMS);
  m_cell_params.reserve(m_csirsStatPrms.nCells);
  m_output_data.reserve(m_csirsStatPrms.nCells);
  m_output_tensorPrm.reserve(m_csirsStatPrms.nCells);
  m_matx_output_buff.reserve(m_csirsStatPrms.nCells);
  m_data_tx_tensor.reserve(m_csirsStatPrms.nCells);
}
void PycuphyCsiRSTxPipeline::buildCsiRsTxDynParams(
    const std::vector<CsiRsTxConfigParamPerCell> &csiRsTxConfigList) {
  uint32_t cellIdx = 0;
  uint32_t rrcParamIdx = 0;
  uint32_t csiRsPreCodedIdx = 0;

  m_output_tensorPrm.resize(m_csirsStatPrms.nCells);
  m_matx_output_buff.resize(m_csirsStatPrms.nCells);
  m_data_tx_tensor.resize(m_csirsStatPrms.nCells);
  m_csirsDynPrms.pDataOut = m_output_data.data();
  m_csirsDynPrms.pDataOut->pTDataTx = m_output_tensorPrm.data();

  uint32_t rrcParams_size = 0;
  for (const CsiRsTxConfigParamPerCell &csiRsConfig : csiRsTxConfigList) {
    auto numRrcParamPerCell = csiRsConfig.csiRsConfigPerCell.size();
    m_cell_params[cellIdx].rrcParamsOffset = rrcParamIdx;
    m_cell_params[cellIdx].nRrcParams = numRrcParamPerCell;
    m_cell_params[cellIdx].slotBufferIdx = cellIdx;
    m_cell_params[cellIdx].cellPrmStatIdx = cellIdx;
    rrcParams_size += numRrcParamPerCell;
    m_rrc_params.resize(rrcParams_size);
    LOG(DEBUG) << "rrcParams_size " << rrcParams_size << " numRrcParamPerCell "
               << numRrcParamPerCell << " m_rrc_params.size() "
               << m_rrc_params.size();
    for (int i = 0; i < numRrcParamPerCell; i++) {
      m_rrc_params[rrcParamIdx].startRb =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.startRb;
      m_rrc_params[rrcParamIdx].nRb =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.nRb;
      m_rrc_params[rrcParamIdx].freqDomain =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.freqDomain;
      m_rrc_params[rrcParamIdx].row =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.row;
      m_rrc_params[rrcParamIdx].symbL0 =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.symbL0;
      m_rrc_params[rrcParamIdx].symbL1 =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.symbL1;
      m_rrc_params[rrcParamIdx].freqDensity =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.freqDensity;
      m_rrc_params[rrcParamIdx].scrambId =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.scrambId;
      m_rrc_params[rrcParamIdx].idxSlotInFrame =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.idxSlotInFrame;
      m_rrc_params[rrcParamIdx].csiType =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.csiType;
      m_rrc_params[rrcParamIdx].cdmType =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.cdmType;
      m_rrc_params[rrcParamIdx].beta =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.beta;
      m_rrc_params[rrcParamIdx].enablePrcdBf =
          csiRsConfig.csiRsConfigPerCell[i].csiRsRrcDynParam.enablePrcdBf;
      m_rrc_params[rrcParamIdx].pmwPrmIdx = 0xFFFF;
      if (m_rrc_params[rrcParamIdx].enablePrcdBf) {
        m_csirs_precoding_matrix[csiRsPreCodedIdx].nPorts =
            csiRsConfig.csiRsConfigPerCell[i].m_csirs_precoding_matrix.nPorts;
        for (uint8_t idx = 0;
             idx < m_csirs_precoding_matrix[csiRsPreCodedIdx].nPorts; idx++) {
          m_csirs_precoding_matrix[csiRsPreCodedIdx].matrix[idx] =
              csiRsConfig.csiRsConfigPerCell[i]
                  .m_csirs_precoding_matrix.matrix[idx];
        }
        m_rrc_params[rrcParamIdx].pmwPrmIdx = csiRsPreCodedIdx;
        csiRsPreCodedIdx++;
      }
      rrcParamIdx++;
    }
    // Update pDataOut
    int num_REs = csiRsConfig.num_REs;
    int ports = csiRsConfig.ports;

    m_matx_output_buff[cellIdx].Shallow(
        matx::make_tensor<__half2, 3>({num_REs, OFDM_SYMBOLS_PER_SLOT, ports},
                                      matx::MATX_ASYNC_DEVICE_MEMORY));

    m_data_tx_tensor[cellIdx] = cuphy::tensor_device(
        m_matx_output_buff[cellIdx].Data(), CUPHY_C_16F, num_REs,
        OFDM_SYMBOLS_PER_SLOT, ports, cuphy::tensor_flags::align_tight);
    m_csirsDynPrms.pDataOut->pTDataTx[cellIdx].desc =
        m_data_tx_tensor[cellIdx].desc().handle();
    m_csirsDynPrms.pDataOut->pTDataTx[cellIdx].pAddr =
        m_data_tx_tensor[cellIdx].addr();

    cellIdx++;
  }
}

void PycuphyCsiRSTxPipeline::runCsiRxTx() {
  m_csirsDynPrms.cuStream = m_csiRsTxCudaStream;
  m_csirsDynPrms.pRrcDynPrm = m_rrc_params.data();
  m_csirsDynPrms.nCells =
      m_csirsStatPrms.nCells; // Is this OK? Or we need to pass nCells
  m_csirsDynPrms.pCellParam = m_cell_params.data();
  // Supporting only CSIRS_PROC_MODE_STREAMS
  m_csirsDynPrms.procModeBmsk = CSIRS_PROC_MODE_STREAMS;
  m_csirsDynPrms.chan_graph = nullptr;
  m_csirsDynPrms.nPrecodingMatrices = m_nPrecodingMatrices;
  m_csirsDynPrms.pPmwParams = m_csirs_precoding_matrix.data();
  // Debug print
  // pycuphy::printCsiRsDynPrms(m_csirsDynPrms);
  auto status = m_pycuphyCsiRsTx->run(&m_csirsDynPrms);
  if (status != CUPHY_STATUS_SUCCESS) {
    LOG(ERROR) << "CsiRsTx run failed with status " << status;
  }
  cudaStreamSynchronize(m_csirsDynPrms.cuStream);
}
} // namespace asim_cuphy