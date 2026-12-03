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

#ifndef ASIM_CUPHY_PDSCH_CPP
#define ASIM_CUPHY_PDSCH_CPP

#include "cuphy_api.h"
#include "cuphy.hpp"
#include "cuphy_internal.h"
#include "cuphy_channels.hpp"
#include "pdsch_tx.hpp"
#include "asim.hpp"
#include "asim.h"
#include "logger.hpp"

#define ASIM_PDSCH_MAX_CELL_NUM 12

namespace asim_cuphy {

inline uint32_t TBS_table[93] = {
    24,   32,   40,   48,   56,   64,   72,   80,   88,   96,   104,  112,
    120,  128,  136,  144,  152,  160,  168,  176,  184,  192,  208,  224,
    240,  256,  272,  288,  304,  320,  336,  352,  368,  384,  408,  432,
    456,  480,  504,  528,  552,  576,  608,  640,  672,  704,  736,  768,
    808,  848,  888,  928,  984,  1032, 1064, 1128, 1160, 1192, 1224, 1256,
    1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800, 1864, 1928,
    2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728, 2792,
    2856, 2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824};

/**
 * @brief Compute target code rate for downlink based on the appropriate
 *        Modulation and Coding Scheme (MCS) table Id and index.
 * @param[in] mcs_table_index: MCS table Id. Values  [0, 3);
 * tb_pars.mcsTableIndex starts from 1.
 * @param[in] mcs_index: MCS index within the mcs_table_index table.
 * @return code rate
 */
inline uint16_t derive_pdsch_target_code_rate(uint32_t mcs_table_index,
                                              uint32_t mcs_index) {

  float pdsch_code_rate_mcs_table[3][29] = {
      /* MCS index Table 1 for PDSCH */
      {120, 157, 193, 251, 308, 379, 449, 526, 602, 679, /* end of Qm=2 */
       340, 378, 434, 490, 553, 616, 658,                /* end of Qm=4 */
       438, 466, 517, 567, 616, 666, 719, 772, 822, 873,
       910, 948}, /* end of Qm=6 */

      /* MCS index Table 2 for PDSCH */
      {120,   193, 308, 449, 602,                       /* end of Qm=2 */
       378,   434, 490, 553, 616, 658,                  /* end of Qm=4 */
       466,   517, 567, 616, 666, 719, 772,   822, 873, /* end of Qm=6 */
       682.5, 711, 754, 797, 841, 885, 916.5, 948},     /* end of Qm=8 */

      /* MCS index Table 3 for PDSCH */
      {30,  40,  50,  64,  78,  99,  120, 157,
       193, 251, 308, 379, 449, 526, 602,      /* end of Qm=2 */
       340, 378, 434, 490, 553, 616,           /* end of Qm=4 */
       438, 466, 517, 567, 616, 666, 719, 772} /* end of Qm=6 */
  };

  if ((mcs_table_index >= 3) || (mcs_index >= 29)) {
    THROW_AERIAL_SIM_EXCEPTION("Invalid MCS index. mcs_table_index: " +
                               std::to_string(mcs_table_index) +
                               ", mcs_index: " + std::to_string(mcs_index));
  }
  return (pdsch_code_rate_mcs_table[mcs_table_index][mcs_index] * 10);
}

/**
 * @brief Compute modulation order Qm for downlink based on the appropriate
 *        Modulation and Coding Scheme (MCS) table Id and index.
 * @param[in] mcs_table_index: MCS table Id. Values  [0, 3);
 * tb_pars.mcsTableIndex starts from 1.
 * @param[in] mcs_index: MCS index within the mcs_table_index table.
 * @return modulation order
 */
inline int derive_pdsch_modulation_order(uint32_t mcs_table_index,
                                         uint32_t mcs_index) {

  /* MCS index Tables 1 to 3 for PDSCH */
  uint32_t pdsch_qm_mcs_table[3][29] = {
      {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4,
       4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6},
      {2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6,
       6, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 0},
      {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
       4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6}};
  if ((mcs_table_index >= 3) || (mcs_index >= 29)) {
    THROW_AERIAL_SIM_EXCEPTION("Invalid MCS index.");
  }
  return pdsch_qm_mcs_table[mcs_table_index][mcs_index];
}

// tb size in bits
inline uint32_t tb_size(uint8_t mod_order, float code_rate, uint8_t num_dmrs,
                        uint16_t num_prb, uint8_t num_symbols,
                        uint8_t num_layers) {

  // Compute number of info bits
  int Nre =
      num_prb * (num_symbols - num_dmrs) * 12; // Overhead parameter N_oh = 0.
  float Ninfo = Nre * code_rate * mod_order * num_layers;
  uint32_t Ninfo_prime;

  uint32_t tbSize = 0;

  if (Ninfo <= 3824) {
    // For "small" sizes, look up TBS in a table. First round the
    // number of information bits.
    uint32_t n = std::max(3, int(floor(log2(Ninfo)) - 6));
    Ninfo_prime = std::max(24, int(pow(2, n) * floor(Ninfo / pow(2, n))));

    // Pick smallest TB from TBS_table which is larger than or equal to
    // Ninfo_prime
    for (int j = 0; j < 93; j++) {
      if (Ninfo_prime <= TBS_table[j]) {
        tbSize = TBS_table[j];
        break;
      }
    }
  } else {
    // For "large" sizes, compute TBS. First round the number of
    // information bits to a power of two.
    uint32_t n = floor(log2(static_cast<float>(Ninfo - 24))) - 5;
    Ninfo_prime = std::max(
        3840, int(pow(2, n) * round((double(Ninfo - 24.0) / pow(2, n)))));
    // printf("nre %d n %d, ninfo %d Ninfo_prime %d\n", Nre, n, Ninfo,
    // Ninfo_prime); Next, compute the number of code words. For large code
    // rates, use base-graph 1. For small code rate use base-graph 2.

    if (code_rate < 0.25) {
      uint32_t C =
          div_round_up((Ninfo_prime + 24), static_cast<uint32_t>(3816));
      tbSize = 8 * C * div_round_up((Ninfo_prime + 24), (8 * C)) - 24;
    } else {
      if (Ninfo_prime > 8424) {
        uint32_t C =
            div_round_up((Ninfo_prime + 24), static_cast<uint32_t>(8424));
        tbSize = 8 * C * div_round_up((Ninfo_prime + 24), (8 * C)) - 24;
      } else {
        uint32_t C = 1;
        tbSize = 8 * C * div_round_up((Ninfo_prime + 24), (8 * C)) - 24;
      }
    }
  }

  return tbSize;
}

struct pdschUeGrpPara {
  int cellPrmIdx;
  uint16_t startPrb;
  uint16_t nPrb;
  uint16_t prgSize;
  uint16_t dmrsSymLocBmsk;
  uint8_t pdschStartSym;
  uint8_t nPdschSym;
  std::vector<uint16_t> uePrmIdxs;
};

struct pdschUePara {
  int ueGrpPrmIdx;
  uint8_t scid;
  uint8_t nUeLayers;
  uint16_t dmrsPortBmsk;
  uint16_t rnti;
  uint16_t dataScramId;
  uint16_t dlDmrsScramblingId;
  std::vector<uint16_t> cwIdxs;
  int virtual_cidx;
};

struct pdschCwPara {
  int uePrmIdx;
  uint8_t mcsTableIndex; // Solely used in optional TB size checking
  uint8_t mcsIndex;      // Solely used in optional TB size checking
  uint16_t
      targetCodeRate;  // use targetCodeRate and qamModOrer for everything else
  uint8_t qamModOrder; // use targetCodeRate and qamModOrer for everything else
  uint8_t rv;
  uint32_t tbStartOffset;
  uint32_t tbSize; // in byte
};

struct getCuphyPdschApi {
  int nCells;
  std::vector<pdschUeGrpPara> ueGrpPara;
  std::vector<pdschUePara> uePara;
  std::vector<pdschCwPara> cwPara;
  std::vector<uint32_t> tbSizePerCell;
  std::vector<uint8_t *> tbInputPtr;
  std::vector<cuphyTensorPrm_t> outputTensorPrm;
};

class PdschPipeline {
public:
  PdschPipeline()
      : tbInputPtr(std::vector<uint8_t *>(PDSCH_MAX_CELLS_PER_CELL_GROUP)) {}

  ~PdschPipeline() { destroyPdschTx(); };

  void createPdschTx(const int *cell_ids, const int nTxAnt, int numPrbs);
  void set_pdsch_dyn_para(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      const aerialsim::Schedule<int> &schedule,
      const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                              aerialsim::LayersValueType> &layers,
      const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                             aerialsim::PortsValueType> &ports,
      const aerialsim::Mcss<int, aerialsim::McssValueType> &mcss,
      const uint16_t prgSize);
  void setupPdschTx(cudaStream_t cuStream, const getCuphyPdschApi dynPrms);
  void runPdschTx();
  void destroyPdschTx();
  std::vector<uint32_t> getRateMatchingOutput(cudaStream_t stream) {
    PdschTx *pdsch_tx = static_cast<PdschTx *>(*pdschHandle.get());
    return pdsch_tx->getHostOutputRateMatching(stream);
  }

  getCuphyPdschApi asimPdschCuphyApi;

private:
  std::unique_ptr<cuphyPdschTxHndl_t> pdschHandle;

  cuphyPdschStatPrms_t pdschStatPrms{};
  cuphyTracker_t pdschTracker{};
  cuphyPdschDynPrms_t pdschDynParams{};
  cuphyPdschCellGrpDynPrm_t pdschCellGrpDynPrms{};
  cuphyPdschDataIn_t pdschDataIn{};
  cuphyPdschDataIn_t tbCrcDataIn{};
  // std::vector<cuphy::tensor_device> dataTxTensor;
  std::vector<uint8_t *> tbInputPtr;
};

inline void print_pdsch_dynamic_cell_group(
    const cuphyPdschCellGrpDynPrm_t *cell_group_params) {
  if (cell_group_params == nullptr)
    return;

  // Print information for all cells
  int n_cells = cell_group_params->nCells;
  printf("PDSCH cell group dynamic parameters for %d cells\n", n_cells);

  cuphyPdschCellDynPrm_t *pdsch_cell_dynamic_params =
      cell_group_params->pCellPrms;

  for (int cell_id = 0; cell_id < n_cells; cell_id++) {
    printf("------------------------------------\n");
    printf("Cell %d\n", cell_id);
    printf("------------------------------------\n");

    printf("cellPrmStatIdx:  %4d\n",
           pdsch_cell_dynamic_params[cell_id].cellPrmStatIdx);
    printf("cellPrmDynIdx:   %4d\n",
           pdsch_cell_dynamic_params[cell_id].cellPrmDynIdx);

    printf("slotNum:         %4d\n",
           pdsch_cell_dynamic_params[cell_id].slotNum);
    printf("nCsiRsPrms:      %4d\n",
           pdsch_cell_dynamic_params[cell_id].nCsiRsPrms);
    printf("csiRsPrmsOffset: %4d\n",
           pdsch_cell_dynamic_params[cell_id].csiRsPrmsOffset);
    printf("testModel:       %4d\n",
           pdsch_cell_dynamic_params[cell_id].testModel);

    // NB: pdschStartSym, nPdschSym and dmrsSymLocBmsk may be provided in UE
    // group instead. If so, the values here will be 0.
    printf("pdschStartSym:   %4d\n",
           pdsch_cell_dynamic_params[cell_id].pdschStartSym);
    printf("nPdschSym:       %4d\n",
           pdsch_cell_dynamic_params[cell_id].nPdschSym);
    printf("dmrsSymLocBmsk:  %4d\n",
           pdsch_cell_dynamic_params[cell_id].dmrsSymLocBmsk);
    printf("\n");
  }

  // Print information for all UE groups
  int n_ue_groups = cell_group_params->nUeGrps;
  printf("PDSCH cell group dynamic parameters for %d UE groups\n", n_ue_groups);
  cuphyPdschUeGrpPrm_t *pdsch_ue_group_dynamic_params =
      cell_group_params->pUeGrpPrms;

  for (int ue_group_id = 0; ue_group_id < n_ue_groups; ue_group_id++) {
    printf("------------------------------------\n");
    printf("UE group %d\n", ue_group_id);
    printf("------------------------------------\n");

    printf("resourceAlloc:   %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].resourceAlloc);
    uint32_t *rbBitmap = reinterpret_cast<uint32_t *>(
        pdsch_ue_group_dynamic_params[ue_group_id].rbBitmap);
    for (int i = 0;
         i < MAX_RBMASK_UINT32_ELEMENTS &&
         (pdsch_ue_group_dynamic_params[ue_group_id].resourceAlloc == 0);
         i++) {
      printf(" 0x%X\n", rbBitmap[i]);
    }
    printf("startPrb:        %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].startPrb);
    printf("nPrb:            %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].nPrb);

    // NB: pdschStartSym, nPdschSym and dmrsSymLocBmsk may be provided in the
    // cell instead, and thus be common across all UE groups. If so, the values
    // here will be 0.
    printf("pdschStartSym:   %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].pdschStartSym);
    printf("nPdschSym:       %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].nPdschSym);
    printf("dmrsSymLocBmsk:  %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].dmrsSymLocBmsk);

    printf("nUes:            %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].nUes);

    // Indices to pUePrms array
    printf("pUePrmIdxs:      {");
    for (int i = 0; i < pdsch_ue_group_dynamic_params[ue_group_id].nUes; i++) {
      if (i != 0)
        printf(", ");
      printf("%d", pdsch_ue_group_dynamic_params[ue_group_id].pUePrmIdxs[i]);
    }
    printf("}\n");

    // pDmrsDynPrm -> pointer to DMRS info
    printf("nDmrsCdmGrpsNoData:  %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id]
               .pDmrsDynPrm->nDmrsCdmGrpsNoData);
    // pCellPrm -> pointer to parent group's dynamic params.
    printf("UE group's parent static cell Idx:    %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].pCellPrm->cellPrmStatIdx);
    printf("UE group's parent dynamic cell Idx:   %4d\n",
           pdsch_ue_group_dynamic_params[ue_group_id].pCellPrm->cellPrmDynIdx);

    printf("\n");
  }
  printf("\n");

  // Print information for all UEs
  int n_ues = cell_group_params->nUes;
  printf("PDSCH cell group dynamic parameters for %d UEs\n", n_ues);

  cuphyPdschUePrm_t *pdsch_ue_dynamic_params = cell_group_params->pUePrms;

  for (int ue_id = 0; ue_id < n_ues; ue_id++) {
    printf("------------------------------------\n");
    printf("UE %d\n", ue_id);
    printf("------------------------------------\n");

    printf("scid:         %4d\n", pdsch_ue_dynamic_params[ue_id].scid);
    printf("nUeLayers:    %4d\n", pdsch_ue_dynamic_params[ue_id].nUeLayers);
    printf("dmrsPortBmsk: 0x%08x\n",
           pdsch_ue_dynamic_params[ue_id].dmrsPortBmsk);
    printf("refPoint:     %4d\n", pdsch_ue_dynamic_params[ue_id].refPoint);
    printf("BWPStart:     %4d\n", pdsch_ue_dynamic_params[ue_id].BWPStart);
    printf("beta_drms:     %f\n", pdsch_ue_dynamic_params[ue_id].beta_dmrs);
    printf("beta_qam:      %f\n", pdsch_ue_dynamic_params[ue_id].beta_qam);
    printf("rnti:         %4d\n", pdsch_ue_dynamic_params[ue_id].rnti);
    printf("dataScramId:  %4d\n", pdsch_ue_dynamic_params[ue_id].dataScramId);

    printf("nCw:          %4d\n", pdsch_ue_dynamic_params[ue_id].nCw);

    // Indices to pCwPrms array
    printf("pCwIdxs: {");
    for (int i = 0; i < pdsch_ue_dynamic_params[ue_id].nCw; i++) {
      if (i != 0)
        printf(", ");
      printf("%d", pdsch_ue_dynamic_params[ue_id].pCwIdxs[i]);
    }
    printf("}\n");

    // Precoding parameters
    printf("enablePrcdBf: %4d\n", pdsch_ue_dynamic_params[ue_id].enablePrcdBf);
    printf("pmwPrmIdx:    %4d\n", pdsch_ue_dynamic_params[ue_id].pmwPrmIdx);

    // Add pointer to parent UE group
    bool found = false;
    int ue_group_id = 0;
    while ((!found) && (ue_group_id < n_ue_groups)) {
      if (pdsch_ue_dynamic_params[ue_id].pUeGrpPrm ==
          &pdsch_ue_group_dynamic_params[ue_group_id]) {
        found = true;
      }
      ue_group_id += 1;
    }
    printf("parent UE group: %4d\n", found ? (ue_group_id - 1) : -1);
  }
  printf("\n");

  // Print information for all CWs
  int n_cws = cell_group_params->nCws;
  printf("PDSCH cell group dynamic parameters for %d CWs\n", n_cws);

  cuphyPdschCwPrm_t *pdsch_cw_dynamic_params = cell_group_params->pCwPrms;

  for (int cw_id = 0; cw_id < n_cws; cw_id++) {
    printf("------------------------------------\n");
    printf("CW %d\n", cw_id);
    printf("------------------------------------\n");

    printf("mcsTableIndex:         %4d\n",
           pdsch_cw_dynamic_params[cw_id].mcsTableIndex);
    printf("mcsIndex:              %4d\n",
           pdsch_cw_dynamic_params[cw_id].mcsIndex);
    printf("targetCodeRate:        %4d\n",
           pdsch_cw_dynamic_params[cw_id].targetCodeRate);
    printf("qamModOrder:           %4d\n",
           pdsch_cw_dynamic_params[cw_id].qamModOrder);
    printf("rv:                    %4d\n", pdsch_cw_dynamic_params[cw_id].rv);
    printf("tbStartOffset:         %4d\n",
           pdsch_cw_dynamic_params[cw_id].tbStartOffset);
    printf("tbSize:                %4d\n",
           pdsch_cw_dynamic_params[cw_id].tbSize);

    printf("n_PRB_LBRM:            %4d\n",
           pdsch_cw_dynamic_params[cw_id].n_PRB_LBRM);
    printf("maxLayers:             %4d\n",
           pdsch_cw_dynamic_params[cw_id].maxLayers);
    printf("maxQm:                 %4d\n",
           pdsch_cw_dynamic_params[cw_id].maxQm);

    // FIXME pointer to parent UE
    bool found = false;
    int ue_id = 0;
    while ((!found) && (ue_id < n_ues)) {
      if (pdsch_cw_dynamic_params[cw_id].pUePrm ==
          &pdsch_ue_dynamic_params[ue_id]) {
        found = true;
      }
      ue_id += 1;
    }
    printf("parent UE:             %4d\n", found ? (ue_id - 1) : -1);
  }
  printf("\n");

  // Print information for all CSI-RS
  int n_csi_rs = cell_group_params->nCsiRsPrms;
  printf("PDSCH cell group dynamic parameters for %d CSI-RS params\n",
         n_csi_rs);

  _cuphyCsirsRrcDynPrm *pdsch_csi_rs_dynamic_params =
      cell_group_params->pCsiRsPrms;

  for (int csirs_idx = 0; csirs_idx < n_csi_rs; csirs_idx++) {
    printf("------------------------------------\n");
    printf("CSI RS %d\n", csirs_idx);
    printf("------------------------------------\n");

    printf("startRb:               %4d\n",
           pdsch_csi_rs_dynamic_params[csirs_idx].startRb);
    printf("nRb:                   %4d\n",
           pdsch_csi_rs_dynamic_params[csirs_idx].nRb);
    printf("freqDomain:            %4d\n",
           pdsch_csi_rs_dynamic_params[csirs_idx].freqDomain);
    printf("row:                   %4d\n",
           pdsch_csi_rs_dynamic_params[csirs_idx].row);
    printf("symbL0:                %4d\n",
           pdsch_csi_rs_dynamic_params[csirs_idx].symbL0);
    printf("symbL1:                %4d\n",
           pdsch_csi_rs_dynamic_params[csirs_idx].symbL1);
    printf("freqDensity:           %4d\n",
           pdsch_csi_rs_dynamic_params[csirs_idx].freqDensity);
  }
  printf("\n");

  // Print precoding information
  int n_precoding_matrices = cell_group_params->nPrecodingMatrices;
  printf("PDSCH cell group dynamic parameters for %d precoding params\n",
         n_precoding_matrices);

  cuphyPmW_t *pdsch_pmw_dynamic_params = cell_group_params->pPmwPrms;
  for (int precoding_idx = 0; precoding_idx < n_precoding_matrices;
       precoding_idx++) {
    printf("------------------------------------\n");
    printf("Precoding matrix %d\n", precoding_idx);
    printf("------------------------------------\n");

    uint8_t n_ports = pdsch_pmw_dynamic_params[precoding_idx].nPorts;
    printf("nPorts:                 %4d\n", n_ports);
    printf("matrix:\n");
    // max. rows printed even if not relevant; these extra rows should contain
    // {0, 0}
    for (int layer_idx = 0; layer_idx < MAX_DL_LAYERS_PER_TB;
         layer_idx++) { // Not all layers used
      for (int port_idx = 0; port_idx < n_ports; port_idx++) {
        __half2 val = pdsch_pmw_dynamic_params[precoding_idx]
                          .matrix[layer_idx * n_ports + port_idx];
        printf("{%5.5f, %5.5f} ", float(val.x), float(val.y));
      }
      printf("\n");
    }
    printf("\n");
  }
  printf("\n");
}

inline void
print_getCuphyPdschApi(const asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi) {
  LOG(DEBUG) << "\n============ getCuphyPdschApi =============";
  LOG(DEBUG) << "nCells " << asimPdschCuphyApi.nCells;
  for (int i = 0; i < asimPdschCuphyApi.ueGrpPara.size(); i++) {
    LOG(DEBUG) << "\tueGrpPara[" << i << "]:";
    LOG(DEBUG) << "\t\tstartPrb         "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.ueGrpPara[i].startPrb);
    LOG(DEBUG) << "\t\tnPrb             "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.ueGrpPara[i].nPrb);
    LOG(DEBUG) << "\t\tprgSize          "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.ueGrpPara[i].prgSize);
    LOG(DEBUG) << "\t\tdmrsSymLocBmsk   "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.ueGrpPara[i].dmrsSymLocBmsk);
    LOG(DEBUG) << "\t\tpdschStartSym    "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.ueGrpPara[i].pdschStartSym);
    LOG(DEBUG) << "\t\tnPdschSym        "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.ueGrpPara[i].nPdschSym);
    LOG(DEBUG) << "\t\tuePrmIdxs";
    for (int j = 0; j < asimPdschCuphyApi.ueGrpPara[i].uePrmIdxs.size(); j++) {
      LOG(DEBUG) << "\t\t\t"
                 << static_cast<unsigned int>(
                        asimPdschCuphyApi.ueGrpPara[i].uePrmIdxs[j]);
    }
  }
  for (int i = 0; i < asimPdschCuphyApi.uePara.size(); i++) {
    LOG(DEBUG) << "\tuePara[" << i << "]:";
    LOG(DEBUG) << "\t\tueGrpPrmIdx  "
               << asimPdschCuphyApi.uePara[i].ueGrpPrmIdx;
    LOG(DEBUG) << "\t\tscid "
               << static_cast<unsigned int>(asimPdschCuphyApi.uePara[i].scid);
    LOG(DEBUG) << "\t\tnUeLayers    "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.uePara[i].nUeLayers);
    LOG(DEBUG) << "\t\tdmrsPortBmsk "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.uePara[i].dmrsPortBmsk);
    LOG(DEBUG) << "\t\trnti "
               << static_cast<unsigned int>(asimPdschCuphyApi.uePara[i].rnti);
    LOG(DEBUG) << "\t\tdlDmrsScramblingId "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.uePara[i].dlDmrsScramblingId);
    LOG(DEBUG) << "\t\tdataScramId  "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.uePara[i].dataScramId);
    LOG(DEBUG) << "\t\tcwIdxs :";
    for (int j = 0; j < asimPdschCuphyApi.uePara[i].cwIdxs.size(); j++) {
      LOG(DEBUG) << "\t\t\t"
                 << static_cast<unsigned int>(
                        asimPdschCuphyApi.uePara[i].cwIdxs[j]);
    }
    LOG(DEBUG) << "\t\tvirtual_cidx "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.uePara[i].virtual_cidx);
  }
  for (int i = 0; i < asimPdschCuphyApi.cwPara.size(); i++) {
    LOG(DEBUG) << "\tcwPara[" << i << "]:";
    LOG(DEBUG) << "\t\tuePrmIdx         "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.cwPara[i].uePrmIdx);
    LOG(DEBUG) << "\t\tmcsTableIndex    "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.cwPara[i].mcsTableIndex);
    LOG(DEBUG) << "\t\tmcsIndex         "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.cwPara[i].mcsIndex);
    LOG(DEBUG) << "\t\ttargetCodeRate   "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.cwPara[i].targetCodeRate);
    LOG(DEBUG) << "\t\tqamModOrder      "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.cwPara[i].qamModOrder);
    LOG(DEBUG) << "\t\trv               "
               << static_cast<unsigned int>(asimPdschCuphyApi.cwPara[i].rv);
    LOG(DEBUG) << "\t\ttbStartOffset    "
               << static_cast<unsigned int>(
                      asimPdschCuphyApi.cwPara[i].tbStartOffset);
    LOG(DEBUG) << "\t\ttbSize           "
               << static_cast<unsigned int>(asimPdschCuphyApi.cwPara[i].tbSize);
  }
  LOG(DEBUG) << "===========================================\n";
}

inline void PdschPipeline::createPdschTx(const int *cell_ids, const int nTxAnt,
                                         const int numPrbs) {

  // Set cuphyPdschStatPrms_t first.
  int nCells = ASIM_PDSCH_MAX_CELL_NUM;

  pdschStatPrms.nCells = nCells; /*!< number of supported cells. TODO May rename
                                    to nMaxCells to be consistent with PUSCH. */
  pdschStatPrms.read_TB_CRC = false;
  pdschStatPrms.full_slot_processing = true;
  pdschStatPrms.stream_priority = 0;
  pdschStatPrms.nMaxCellsPerSlot =
      nCells; /*!< Maximum number of cells supported. nCells <= nMaxCellsPerSlot
                 and nMaxCellsPerSlot <= PDSCH_MAX_CELLS_PER_CELL_GROUP. If 0,
                 compile-time constant PDSCH_MAX_CELLS_PER_CELL_GROUP is used.
               */
  pdschStatPrms.nMaxUesPerCellGroup = 0;
  pdschStatPrms.nMaxCBsPerTB = 0;
  pdschStatPrms.nMaxPrb = numPrbs;

  pdschTracker.pMemoryFootprint = nullptr;
  pdschStatPrms.pOutInfo = &pdschTracker;

  pdschStatPrms.pCellStatPrms = new cuphyCellStatPrm_t[nCells];
  pdschStatPrms.pDbg = new cuphyPdschDbgPrms_t[nCells];

  for (int cell_idx = 0; cell_idx < nCells; cell_idx++) {

    pdschStatPrms.pCellStatPrms[cell_idx].phyCellId = cell_ids[cell_idx];
    pdschStatPrms.pCellStatPrms[cell_idx].nRxAnt = 4;
    pdschStatPrms.pCellStatPrms[cell_idx].nTxAnt = nTxAnt;
    pdschStatPrms.pCellStatPrms[cell_idx].nPrbUlBwp = numPrbs;
    pdschStatPrms.pCellStatPrms[cell_idx].nPrbDlBwp = numPrbs;
    pdschStatPrms.pCellStatPrms[cell_idx].mu = 1;
    if (pdschStatPrms.pCellStatPrms[cell_idx].mu > 1) {
      THROW_AERIAL_SIM_EXCEPTION("Unsupported numerology value!");
    }

    pdschStatPrms.pDbg[cell_idx].pCfgFileName =
        nullptr; /*!< name of HDF5 file that drives the DL pipeline. No file, if
                    null. */
    pdschStatPrms.pDbg[cell_idx].checkTbSize = 1;
    pdschStatPrms.pDbg[cell_idx].refCheck = 0;

    if (asim_constants::ASIM_PDSCH_PRINT_CONFIG()) {
      printf("cell_static_pars: cell_id = %d. (max nCell is %d)\n", cell_idx,
             nCells);
      printf("---------------------\n");
      printf("phyCellId:      %4d\n",
             pdschStatPrms.pCellStatPrms[cell_idx].phyCellId);
      printf("nRxAnt:         %4d\n",
             pdschStatPrms.pCellStatPrms[cell_idx].nRxAnt);
      printf("nTxAnt:         %4d\n",
             pdschStatPrms.pCellStatPrms[cell_idx].nTxAnt);
      printf("nPrbUlBwp:      %4d\n",
             pdschStatPrms.pCellStatPrms[cell_idx].nPrbUlBwp);
      printf("nPrbDlBwp:      %4d\n",
             pdschStatPrms.pCellStatPrms[cell_idx].nPrbDlBwp);
      printf("mu:             %4d\n", pdschStatPrms.pCellStatPrms[cell_idx].mu);
      printf("---------------------\n");
    }
  }

  ///////////////////

  // Create pipeline. Use later
  pdschHandle = std::make_unique<cuphyPdschTxHndl_t>();
  cuphyStatus_t status = cuphyCreatePdschTx(pdschHandle.get(), &pdschStatPrms);
  if (status != CUPHY_STATUS_SUCCESS) {
    THROW_AERIAL_SIM_EXCEPTION("Error! cuphyCreatePdschTx(): " +
                               std::string(cuphyGetErrorString(status)));
  }

  // Allocate memory for dynamic parameters. Note: Only one cell group here.
  pdschDynParams.pCellGrpDynPrm = &pdschCellGrpDynPrms;

  pdschCellGrpDynPrms.pCellPrms = new cuphyPdschCellDynPrm_t[nCells];
  pdschCellGrpDynPrms.pUeGrpPrms =
      new cuphyPdschUeGrpPrm_t[PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP];
  pdschCellGrpDynPrms.pUePrms =
      new cuphyPdschUePrm_t[PDSCH_MAX_UES_PER_CELL_GROUP];
  pdschCellGrpDynPrms.pCwPrms =
      new cuphyPdschCwPrm_t[PDSCH_MAX_CWS_PER_CELL_GROUP];
  pdschCellGrpDynPrms.pPmwPrms = new cuphyPmW_t[PDSCH_MAX_UES_PER_CELL_GROUP];

  for (int i = 0; i < PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP; i++) {
    pdschCellGrpDynPrms.pUeGrpPrms[i].rbBitmap =
        new uint8_t[MAX_RBMASK_BYTE_SIZE];
    pdschCellGrpDynPrms.pUeGrpPrms[i].pUePrmIdxs =
        new uint16_t[PDSCH_MAX_UES_PER_CELL_GROUP];
    pdschCellGrpDynPrms.pUeGrpPrms[i].pDmrsDynPrm = new cuphyPdschDmrsPrm_t[1];
  }

  for (int i = 0; i < PDSCH_MAX_UES_PER_CELL_GROUP; i++) {
    pdschCellGrpDynPrms.pUePrms[i].pCwIdxs = new uint16_t[2];
  }

  pdschDynParams.pDataOut = new cuphyPdschDataOut_t;
  pdschDynParams.pDataOut->pTDataTx =
      new cuphyTensorPrm_t[PDSCH_MAX_CELLS_PER_CELL_GROUP];
  pdschDynParams.pStatusInfo = new cuphyPdschStatusOut_t;
};

// stream, d_txTensorMem, ueGrp, layers, RNTI_list, tbInput_list, MCS_list, SCID_list, \
//                       dataScId_list, dmrsPort_list, rv_list, allocation_list
// helper to transform API format to cuphy style
inline void PdschPipeline::set_pdsch_dyn_para(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const aerialsim::Schedule<int> &schedule,
    const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                            aerialsim::LayersValueType> &layers,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports,
    const aerialsim::Mcss<int, aerialsim::McssValueType> &mcss,
    const uint16_t prgSize) {

  int nCells = associations.get_nActiveCells();

  if (nCells > ASIM_PDSCH_MAX_CELL_NUM) {
    THROW_AERIAL_SIM_EXCEPTION(
        "Number of Cells larger than pre-defined maximum in pdsch pipeline (" +
        std::to_string(ASIM_PDSCH_MAX_CELL_NUM) + ")!");
  }

  asimPdschCuphyApi.nCells = nCells;

  std::vector<std::vector<std::vector<uint32_t>>> ueGrp(
      nCells); // [cell,ueGrp,ues]

  int nUeGrp = 0;
  int nUe = 0;

  std::vector<int> cids(nCells);
  std::vector<std::vector<std::vector<uint32_t>>> uidx_in_cidx(
      nCells); // [cidx, ueGrp, ue] -> uidx_in_cidx
  std::vector<std::vector<std::vector<uint32_t>>> uidx_in_associations(
      nCells); // [cidx, ueGrp, ue] -> uidx_in_associations

  {
    int u_in_a = 0;
    int c = 0;
    for (int asso_cidx = 0; asso_cidx < associations.get_nTotalCells();
         asso_cidx++) {
      if (associations.assoc_.nActiveUsersInCell(asso_cidx) > 0) {

        cids[c] = associations.get_cid(asso_cidx);

        ueGrp[c].reserve(associations.assoc_.nActiveUsersInCell(
            asso_cidx)); // UEG # is at most nUE, when SU-MIMO
        uidx_in_cidx[c].reserve(
            associations.assoc_.nActiveUsersInCell(asso_cidx));
        uidx_in_associations[c].reserve(
            associations.assoc_.nActiveUsersInCell(asso_cidx));

        for (int u_in_c = 0;
             u_in_c < associations.uidx_in_cidx[asso_cidx].size(); u_in_c++) {
          if (associations.assoc_.activeIndicator(u_in_a)) {

            uint32_t uid_this = associations.get_uid(u_in_a);

            int ueg_idx = schedule.get_ueg_idx(uid_this);
            int uidx_in_ueg = schedule.get_uidx_in_ueg(uid_this);

            if (ueGrp[c].size() < ueg_idx + 1) {
              ueGrp[c].resize(ueg_idx + 1);
              uidx_in_cidx[c].resize(ueg_idx + 1);
              uidx_in_associations[c].resize(ueg_idx + 1);
            }

            if (ueGrp[c][ueg_idx].size() < uidx_in_ueg + 1) {
              ueGrp[c][ueg_idx].resize(uidx_in_ueg + 1);
              uidx_in_cidx[c][ueg_idx].resize(uidx_in_ueg + 1);
              uidx_in_associations[c][ueg_idx].resize(uidx_in_ueg + 1);
            }

            ueGrp[c][ueg_idx][uidx_in_ueg] = uid_this;
            uidx_in_cidx[c][ueg_idx][uidx_in_ueg] = u_in_c;
            uidx_in_associations[c][ueg_idx][uidx_in_ueg] = u_in_a;

            nUe++;
          }
          u_in_a++;
        }
        c++;
      } else {
        u_in_a += associations.uidx_in_cidx[asso_cidx].size();
      }
    }
  }

  for (int c = 0; c < ueGrp.size(); c++) {
    nUeGrp += ueGrp[c].size();
  }

  if (0) {
    for (int i = 0; i < ueGrp.size(); i++) {
      for (int j = 0; j < ueGrp[i].size(); j++) {
        for (int k = 0; k < ueGrp[i][j].size(); k++) {
          printf("ueGrp: c_ind, g_ind, u_idx, uid: %d, %d, %d, %d \n", i, j, k,
                 ueGrp[i][j][k]);
        }
      }
    }
  }

  asimPdschCuphyApi.ueGrpPara.resize(nUeGrp);
  asimPdschCuphyApi.uePara.resize(nUe);
  asimPdschCuphyApi.cwPara.resize(nUe); // 1 cw per UE
  asimPdschCuphyApi.tbSizePerCell.resize(nCells);
  asimPdschCuphyApi.tbInputPtr.resize(nCells);
  asimPdschCuphyApi.outputTensorPrm.resize(nCells);

  // set para
  uint16_t g_global = 0;
  uint16_t u_global = 0;
  for (int c_idx = 0; c_idx < ueGrp.size(); c_idx++) {
    int cid = cids[c_idx];
    uint32_t tbSizePerCell = 0;
    uint32_t tb_offset = 0;
    for (int ueGrp_idx = 0; ueGrp_idx < ueGrp[c_idx].size(); ueGrp_idx++) {
      // ueGrp para
      std::vector<uint32_t> uids_in_this_grp = ueGrp[c_idx][ueGrp_idx];
      int uid_this = ueGrp[c_idx][ueGrp_idx][0]; // for schedule

      asimPdschCuphyApi.ueGrpPara[g_global].cellPrmIdx = c_idx;
      asimPdschCuphyApi.ueGrpPara[g_global].startPrb = schedule[uid_this](0);
      asimPdschCuphyApi.ueGrpPara[g_global].nPrb =
          schedule[uid_this](1) - schedule[uid_this](0);
      asimPdschCuphyApi.ueGrpPara[g_global].prgSize = prgSize;
      asimPdschCuphyApi.ueGrpPara[g_global].dmrsSymLocBmsk =
          0b00110000001100; // note: it's reverse of symbol position
      asimPdschCuphyApi.ueGrpPara[g_global].pdschStartSym = 2;
      asimPdschCuphyApi.ueGrpPara[g_global].nPdschSym = 12;
      asimPdschCuphyApi.ueGrpPara[g_global].uePrmIdxs.resize(
          uids_in_this_grp.size());

      for (int u_idx = 0; u_idx < uids_in_this_grp.size(); u_idx++) {

        asimPdschCuphyApi.ueGrpPara[g_global].uePrmIdxs[u_idx] =
            u_global; // ues in this group

        // ue para
        asimPdschCuphyApi.uePara[u_global].ueGrpPrmIdx = g_global;

        uint8_t nl =
            layers.nlayers_per_user(cid)(uidx_in_cidx[c_idx][ueGrp_idx][u_idx]);

        asimPdschCuphyApi.uePara[u_global].nUeLayers = nl;
        asimPdschCuphyApi.uePara[u_global].scid = 0;

        auto n_port_index =
            ports.ports_per_user(cid, uidx_in_cidx[c_idx][ueGrp_idx][u_idx]);

        THROW_IF_FALSE(
            asimPdschCuphyApi.ueGrpPara[g_global].dmrsSymLocBmsk ==
            0b00110000001100); // dmrs type 2 has 12 orthogonal ports, check the
                               // logic of max port index and scid when changing
                               // dmrs positions
        uint16_t dmrs_port_bitmask = 0;
        for (int i = 0; i < nl; i++) {
          dmrs_port_bitmask |= (1 << (n_port_index(i) % 8));
          if (n_port_index(i) > 7)
            asimPdschCuphyApi.uePara[u_global].scid = 1;
        }

        asimPdschCuphyApi.uePara[u_global].dmrsPortBmsk = dmrs_port_bitmask;
        asimPdschCuphyApi.uePara[u_global].rnti =
            ueGrp[c_idx][ueGrp_idx][u_idx];
        asimPdschCuphyApi.uePara[u_global].dataScramId =
            41 + c_idx; // set it different for different cells
        // Per-UE parameter (as in DMRS-DownlinkConfig).  All UEs in a
        // cell share the same value here — which the PUSCH side also
        // relies on, since cuPHY keeps PUSCH DMRS scrambling per UE group.
        asimPdschCuphyApi.uePara[u_global].dlDmrsScramblingId = 41 + c_idx;

        asimPdschCuphyApi.uePara[u_global].cwIdxs.resize(
            1); // 1 codeword per UE
        asimPdschCuphyApi.uePara[u_global].cwIdxs[0] = u_global;

        int uid_index_in_associations =
            uidx_in_associations[c_idx][ueGrp_idx][u_idx];
        asimPdschCuphyApi.uePara[u_global].virtual_cidx =
            associations.virtual_cidx[uid_index_in_associations];

        if (0) {
          printf("virtual_cidx: c_ind, g_ind, u_idx, uid: %d, %d, %d, %d \n",
                 c_idx, ueGrp_idx, u_idx,
                 associations.virtual_cidx[uid_index_in_associations]);
          printf("UE dmrsPortBmsk: u_global, dmrsPortBmsk: %d, %d \n", u_global,
                 asimPdschCuphyApi.uePara[u_global].dmrsPortBmsk);
        }

        // cw para
        asimPdschCuphyApi.cwPara[u_global].uePrmIdx = u_global;
        asimPdschCuphyApi.cwPara[u_global].mcsTableIndex =
            1; // hard-code MCS table 2.

        uint8_t mcs_this_ue = mcss(uid_index_in_associations);
        uint16_t targetCodeRate =
            derive_pdsch_target_code_rate(1 /*MCS table 2*/, mcs_this_ue);
        uint8_t qamModOrder = derive_pdsch_modulation_order(1, mcs_this_ue);

        asimPdschCuphyApi.cwPara[u_global].mcsIndex = mcs_this_ue;
        asimPdschCuphyApi.cwPara[u_global].targetCodeRate = targetCodeRate;
        asimPdschCuphyApi.cwPara[u_global].qamModOrder = qamModOrder;
        asimPdschCuphyApi.cwPara[u_global].rv = 0; // hard-code rv 0
        asimPdschCuphyApi.cwPara[u_global].tbSize =
            tb_size(qamModOrder, targetCodeRate / (1024.0f * 10),
                    4, // dmrs num
                    asimPdschCuphyApi.ueGrpPara[g_global].nPrb,
                    12, // sym num
                    nl) /
            8;
        asimPdschCuphyApi.cwPara[u_global].tbStartOffset = tb_offset;
        tb_offset += asimPdschCuphyApi.cwPara[u_global].tbSize;
        tbSizePerCell += asimPdschCuphyApi.cwPara[u_global].tbSize;

        u_global++;
      }
      g_global++;
    }
    asimPdschCuphyApi.tbSizePerCell[c_idx] = tbSizePerCell;
  }
}

inline void
PdschPipeline::setupPdschTx(cudaStream_t cuStream,
                            const getCuphyPdschApi pdschDynParamDesc) {

  pdschDynParams.cuStream = cuStream;
  pdschDynParams.procModeBmsk = 0;

  int nCells = pdschDynParamDesc.nCells;

  // cell dyn parameters
  pdschCellGrpDynPrms.nCells = nCells;
  for (int cell_id = 0; cell_id < nCells; cell_id++) {

    pdschCellGrpDynPrms.pCellPrms[cell_id].nCsiRsPrms = 0;
    pdschCellGrpDynPrms.pCellPrms[cell_id].csiRsPrmsOffset = 0;
    pdschCellGrpDynPrms.pCellPrms[cell_id].cellPrmStatIdx = cell_id;
    pdschCellGrpDynPrms.pCellPrms[cell_id].cellPrmDynIdx = cell_id;
    pdschCellGrpDynPrms.pCellPrms[cell_id].slotNum = 0;
    pdschCellGrpDynPrms.pCellPrms[cell_id].testModel = 0;

    pdschCellGrpDynPrms.pCellPrms[cell_id].pdschStartSym = 0;  // deprecated
    pdschCellGrpDynPrms.pCellPrms[cell_id].nPdschSym = 0;      // deprecated
    pdschCellGrpDynPrms.pCellPrms[cell_id].dmrsSymLocBmsk = 0; // deprecated
  }

  // ueGrpPrms
  uint16_t nUeGrps = pdschDynParamDesc.ueGrpPara.size();
  pdschCellGrpDynPrms.nUeGrps = nUeGrps;

  for (int ue_group_id = 0; ue_group_id < nUeGrps; ue_group_id++) {
    pdschUeGrpPara ue_grp_params = pdschDynParamDesc.ueGrpPara[ue_group_id];

    int cellPrmIdx =
        ue_grp_params
            .cellPrmIdx; // ue_grp_params.attr("cellPrmIdx").cast<int>();
    pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].pCellPrm =
        &pdschCellGrpDynPrms.pCellPrms[cellPrmIdx];
    pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].resourceAlloc =
        1; // type 0 allocation

    if (pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].resourceAlloc) {
      pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].startPrb =
          ue_grp_params
              .startPrb; // ue_grp_params.attr("rbStart").cast<uint16_t>();
      pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].nPrb =
          ue_grp_params.nPrb; // ue_grp_params.attr("rbSize").cast<uint16_t>();
    } else {
      // const py::list rbBitmap = ue_grp_params.attr("rbBitmap");
      //  for (int idx = 0; idx < rbBitmap.size(); idx++) {
      //     pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].rbBitmap[idx] =
      //     rbBitmap[idx].cast<uint8_t>();
      //  }
      THROW_AERIAL_SIM_EXCEPTION("Non-consecutive PRB allocation not enabled!");
    }

    pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].pdschStartSym =
        ue_grp_params
            .pdschStartSym; // ue_grp_params.attr("StartSymbolIndex").cast<uint8_t>();
    pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].nPdschSym =
        ue_grp_params
            .nPdschSym; // ue_grp_params.attr("NrOfSymbols").cast<uint8_t>();
    pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].dmrsSymLocBmsk =
        ue_grp_params
            .dmrsSymLocBmsk; // ue_grp_params.attr("dlDmrsSymbPos").cast<uint16_t>();

    // pUePrmIdxs
    std::vector<uint16_t> uePrmIdxs = ue_grp_params.uePrmIdxs;
    uint16_t nUes = uePrmIdxs.size();
    pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].nUes = nUes;
    for (int idx = 0; idx < nUes; idx++) {
      pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].pUePrmIdxs[idx] =
          uePrmIdxs[idx];
    }

    // dmrs
    cuphyPdschDmrsPrm_t *pDmrsDynPrm =
        pdschCellGrpDynPrms.pUeGrpPrms[ue_group_id].pDmrsDynPrm;

    pDmrsDynPrm->nDmrsCdmGrpsNoData =
        2; // ue_grp_params.attr("numDmrsCdmGrpsNoData").cast<uint8_t>();
  }

  // uePrms
  uint16_t nUes = pdschDynParamDesc.uePara.size();
  pdschCellGrpDynPrms.nUes = nUes;
  for (int ue_id = 0; ue_id < nUes; ue_id++) {
    pdschUePara ue_params = pdschDynParamDesc.uePara[ue_id];

    int ueGrpPrmIdx =
        ue_params.ueGrpPrmIdx; // ue_params.attr("ueGrpPrmIdx").cast<int>();
    pdschCellGrpDynPrms.pUePrms[ue_id].pUeGrpPrm =
        &pdschCellGrpDynPrms.pUeGrpPrms[ueGrpPrmIdx];
    pdschCellGrpDynPrms.pUePrms[ue_id].scid =
        ue_params.scid; // ue_params.attr("SCID").cast<uint8_t>();
    pdschCellGrpDynPrms.pUePrms[ue_id].nUeLayers =
        ue_params.nUeLayers; // ue_params.attr("nrOfLayers").cast<uint8_t>();
    pdschCellGrpDynPrms.pUePrms[ue_id].dmrsPortBmsk =
        ue_params
            .dmrsPortBmsk; // ue_params.attr("dmrsPortBmsk").cast<uint16_t>();
    pdschCellGrpDynPrms.pUePrms[ue_id].dmrsScrmId =
        ue_params.dlDmrsScramblingId;
    pdschCellGrpDynPrms.pUePrms[ue_id].BWPStart = 0;
    pdschCellGrpDynPrms.pUePrms[ue_id].refPoint = 0;
    pdschCellGrpDynPrms.pUePrms[ue_id].beta_dmrs = 1.0;
    pdschCellGrpDynPrms.pUePrms[ue_id].beta_qam = 1.0;
    pdschCellGrpDynPrms.pUePrms[ue_id].rnti =
        ue_params.rnti; // ue_params.attr("RNTI").cast<uint16_t>();
    pdschCellGrpDynPrms.pUePrms[ue_id].dataScramId =
        ue_params
            .dataScramId; // ue_params.attr("dataScramblingId").cast<uint16_t>();
    pdschCellGrpDynPrms.pUePrms[ue_id].enablePrcdBf = 0;

    if (pdschCellGrpDynPrms.pUePrms[ue_id].enablePrcdBf)
      THROW_AERIAL_SIM_EXCEPTION("pmwPrmIdx not implemented! \n");
    else
      pdschCellGrpDynPrms.pUePrms[ue_id].pmwPrmIdx = 0;

    // cwIdxs
    std::vector<uint16_t> cwIdxs = ue_params.cwIdxs;
    uint8_t nCw = cwIdxs.size();
    pdschCellGrpDynPrms.pUePrms[ue_id].nCw = nCw;

    for (int cw_idx = 0; cw_idx < nCw; cw_idx++) {
      pdschCellGrpDynPrms.pUePrms[ue_id].pCwIdxs[cw_idx] = cwIdxs[cw_idx];
    }
  }

  // cwPrms
  uint16_t nCws = pdschDynParamDesc.cwPara.size();
  pdschCellGrpDynPrms.nCws = nCws;
  for (int cw_idx = 0; cw_idx < nCws; cw_idx++) {
    pdschCwPara cw_params = pdschDynParamDesc.cwPara[cw_idx];

    int uePrmIdx = cw_params.uePrmIdx;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].pUePrm =
        &pdschCellGrpDynPrms.pUePrms[uePrmIdx];
    pdschCellGrpDynPrms.pCwPrms[cw_idx].targetCodeRate =
        cw_params.targetCodeRate;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].qamModOrder = cw_params.qamModOrder;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].rv = cw_params.rv;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].tbStartOffset = cw_params.tbStartOffset;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].tbSize = cw_params.tbSize;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].n_PRB_LBRM = 273;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].maxLayers = 4;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].maxQm = 8;
    pdschCellGrpDynPrms.pCwPrms[cw_idx].mcsTableIndex =
        cw_params.mcsTableIndex; // Solely used in optional TB size checking
    pdschCellGrpDynPrms.pCwPrms[cw_idx].mcsIndex =
        cw_params.mcsIndex; // Solely used in optional TB size checking
  }

  // no csi rs
  pdschCellGrpDynPrms.nCsiRsPrms = 0;
  pdschCellGrpDynPrms.nPrecodingMatrices = 0;

  // data in
  for (int cell_idx = 0; cell_idx < nCells; cell_idx++) {
    tbInputPtr[cell_idx] = pdschDynParamDesc.tbInputPtr[cell_idx];
  }

  pdschDataIn = {tbInputPtr.data(), cuphyPdschDataIn_t::GPU_BUFFER};
  pdschDynParams.pDataIn = &pdschDataIn;

  // data out
  for (int cell_idx = 0; cell_idx < nCells; cell_idx++) {
    // dataTxTensor[cell_id]  =  cuphy::tensor_device((void*)pAddr, type, dim0,
    // dim1, dim2, cuphy::tensor_flags::align_tight);
    // pdschDynParams.pDataOut->pTDataTx[cell_idx].desc  =
    // dataTxTensor[cell_id].desc().handle();
    // pdschDynParams.pDataOut->pTDataTx[cell_idx].pAddr =
    // dataTxTensor[cell_id].addr();
    pdschDynParams.pDataOut->pTDataTx[cell_idx] =
        pdschDynParamDesc.outputTensorPrm[cell_idx];
  }

  if (asim_constants::ASIM_PDSCH_PRINT_CONFIG()) {
    print_pdsch_dynamic_cell_group(pdschDynParams.pCellGrpDynPrm);
  }

  cudaDeviceSynchronize();

  // Setup pipeline.
  cuphyStatus_t status =
      cuphySetupPdschTx(*pdschHandle.get(), &pdschDynParams, nullptr);
  if (status != CUPHY_STATUS_SUCCESS) {
    THROW_AERIAL_SIM_EXCEPTION("Error! cuphySetupPdschTx(): " +
                               std::string(cuphyGetErrorString(status)));
  }
};

inline void PdschPipeline::runPdschTx() {

  cuphyPdschProcMode_t pdschProcMode =
      static_cast<cuphyPdschProcMode_t>((uint32_t)PDSCH_PROC_MODE_NO_GRAPHS |
                                        (uint32_t)PDSCH_INTER_CELL_BATCHING);

  cuphyStatus_t status = cuphyRunPdschTx(*pdschHandle.get(), pdschProcMode);
  if (status != CUPHY_STATUS_SUCCESS) {
    THROW_AERIAL_SIM_EXCEPTION("Error! cuphyRunPdschTx(): " +
                               std::string(cuphyGetErrorString(status)));
  }
}

inline void PdschPipeline::destroyPdschTx() {

  if (pdschHandle) {

    // Clean up, release allocated memory. Note: Only one cell group here.
    delete[] pdschStatPrms.pCellStatPrms;
    delete[] pdschStatPrms.pDbg;

    if (pdschCellGrpDynPrms.pUeGrpPrms) {
      for (int i = 0; i < PDSCH_MAX_UE_GROUPS_PER_CELL_GROUP; i++) {
        if (pdschCellGrpDynPrms.pUeGrpPrms[i].rbBitmap)
          delete[] pdschCellGrpDynPrms.pUeGrpPrms[i].rbBitmap;
        if (pdschCellGrpDynPrms.pUeGrpPrms[i].pUePrmIdxs)
          delete[] pdschCellGrpDynPrms.pUeGrpPrms[i].pUePrmIdxs;
        if (pdschCellGrpDynPrms.pUeGrpPrms[i].pDmrsDynPrm)
          delete[] pdschCellGrpDynPrms.pUeGrpPrms[i].pDmrsDynPrm;
      }
    }

    if (pdschCellGrpDynPrms.pUePrms) {
      for (int i = 0; i < PDSCH_MAX_UES_PER_CELL_GROUP; i++) {
        if (pdschCellGrpDynPrms.pUePrms[i].pCwIdxs)
          delete[] pdschCellGrpDynPrms.pUePrms[i].pCwIdxs;
      }
    }

    if (pdschCellGrpDynPrms.pCellPrms)
      delete[] pdschCellGrpDynPrms.pCellPrms;
    if (pdschCellGrpDynPrms.pUeGrpPrms)
      delete[] pdschCellGrpDynPrms.pUeGrpPrms;
    if (pdschCellGrpDynPrms.pUePrms)
      delete[] pdschCellGrpDynPrms.pUePrms;
    if (pdschCellGrpDynPrms.pCwPrms)
      delete[] pdschCellGrpDynPrms.pCwPrms;
    if (pdschCellGrpDynPrms.pPmwPrms)
      delete[] pdschCellGrpDynPrms.pPmwPrms;

    if (pdschDynParams.pDataOut->pTDataTx)
      delete[] pdschDynParams.pDataOut->pTDataTx;
    if (pdschDynParams.pStatusInfo)
      delete pdschDynParams.pStatusInfo;
    if (pdschDynParams.pDataOut)
      delete pdschDynParams.pDataOut;

    cuphyStatus_t status = cuphyDestroyPdschTx(*pdschHandle.get());
    if (status != CUPHY_STATUS_SUCCESS) {
      THROW_AERIAL_SIM_EXCEPTION("Error! cuphyDestroyPdschTx(): " +
                                 std::string(cuphyGetErrorString(status)));
    }
  }
}

} // namespace asim_cuphy

#endif
