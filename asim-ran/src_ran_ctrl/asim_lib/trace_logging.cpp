// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "trace_logging.hpp"

void ASIM_EXPORT static_config(json &j, int nCells) {
  j = {{"Cell_Configs",
        {"TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5",
         "TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5",
         "TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5",
         "TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5",
         "TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5",
         "TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5",
         "TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5",
         "TVnr_DLMIX_7072_gNB_FAPI_s0.h5", "TVnr_DLMIX_7072_gNB_FAPI_s0.h5"}},
       {"numCellsActive", nCells},
       {"ue_profile",
        {{"dl",
          {{"pduBitmap", 0},
           {"BWPSize", "dlGridSize"},
           {"BWPStart", 0},
           {"SubCarrierSpacing", "mu"},
           {"CyclicPrefix", 0},
           {"NrOfCodeWords", 1},
           {"rvIndex", 0},
           {"dataScramblingId", "phyCellId"},
           {"transmission", 0},
           {"refPoint", 0},
           {"dlDmrsScrmablingId", "phyCellId"},
           {"scid", 0},
           {"numDmrsCdmGrpsNoData", {2, 2, 2, 2}},
           {"resourceAlloc", 1},
           {"rbBitmap",
            {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
             255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
             255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1,   0}},
           {"VRBtoPRBMapping", 0},
           {"powerControlOffset", 8},
           {"powerControlOffsetSS", 1}}},
         {"ul",
          {{"pduBitmap", 1},
           {"BWPSize", "ulGridSize"},
           {"BWPStart", 0},
           {"SubCarrierSpacing", "mu"},
           {"CyclicPrefix", 0},
           {"dataScramblingId", "phyCellId"},
           {"dmrsConfigType", 0},
           {"ulDmrsScramblingId", "phyCellId"},
           {"puschIdentity", 0},
           {"scid", 0},
           {"numDmrsCdmGrpsNoData", {2, 2, 2, 2}},
           {"resourceAlloc", 1},
           {"rbBitmap",
            {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
             255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
             255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1,   0}},
           {"VRBtoPRBMapping", 0},
           {"FrequencyHopping", 0},
           {"txDirectCurrentLocation", 0},
           {"uplinkFrequencyShift7p5khz", 0},
           {"rvIndex", 0},
           {"harqProcessID", 0},
           {"newDataIndicator", 1},
           {"numCb", 0},
           {"cbPresentAndPosition", 0}}}}}};
}

void ASIM_EXPORT
trace_logging(json &j, const int slot, const std::string direction,
              const asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi) {
  // Update JSON for the given slot

  std::string slotName = "Slot " + std::to_string(slot);

  if (slot == 0) {
    static_config(j, asimPdschCuphyApi.nCells);
  }

  for (int u_idx = 0; u_idx < asimPdschCuphyApi.uePara.size(); u_idx++) {
    int ueGrp_idx = asimPdschCuphyApi.uePara[u_idx].ueGrpPrmIdx;
    std::string cell_id =
        std::to_string(asimPdschCuphyApi.ueGrpPara[ueGrp_idx].cellPrmIdx);

    j["slot_pattern"][slotName][cell_id]["Direction"] = direction;

    uint16_t startPrb = asimPdschCuphyApi.ueGrpPara[ueGrp_idx].startPrb;
    uint16_t nPrb = asimPdschCuphyApi.ueGrpPara[ueGrp_idx].nPrb;
    j["slot_pattern"][slotName][cell_id]["PRB"].push_back(
        {startPrb, startPrb + nPrb - 1});

    j["slot_pattern"][slotName][cell_id]["rnti"].push_back(
        asimPdschCuphyApi.uePara[u_idx].rnti);
    j["slot_pattern"][slotName][cell_id]["Beams"].push_back(
        asimPdschCuphyApi.uePara[u_idx].rnti);
    j["slot_pattern"][slotName][cell_id]["Layer"].push_back(
        asimPdschCuphyApi.uePara[u_idx].nUeLayers);
    j["slot_pattern"][slotName][cell_id]["nrOfSymbols"].push_back(
        asimPdschCuphyApi.ueGrpPara[ueGrp_idx].nPdschSym);
    j["slot_pattern"][slotName][cell_id]["MCS table"].push_back(2); // Table 2
    j["slot_pattern"][slotName][cell_id]["MCS"].push_back(
        asimPdschCuphyApi.cwPara[u_idx].mcsIndex);
    j["slot_pattern"][slotName][cell_id]["dmrsPortBmsk"].push_back(
        asimPdschCuphyApi.uePara[u_idx].dmrsPortBmsk);
    j["slot_pattern"][slotName][cell_id]["dmrsSymLocBmsk"].push_back(
        asimPdschCuphyApi.ueGrpPara[ueGrp_idx].dmrsSymLocBmsk);
  }
}

void ASIM_EXPORT telemetry_logging(
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    std::vector<aerialsim::telemetryData> &telemetry, int batch_id, int slot_id,
    bool is_DL, asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
    const cuphyPuschDataOut_t *pCuphyPuschDataOut,
    const std::vector<uint32_t> &cids_be_ui_mapping,
    const std::vector<uint32_t> &uids_be_ui_mapping) {
  for (int u_idx = 0; u_idx < asimPdschCuphyApi.uePara.size(); u_idx++) {
    int ueGrp_idx = asimPdschCuphyApi.uePara[u_idx].ueGrpPrmIdx;

    aerialsim::telemetryData data;
    data.batch_id = batch_id;
    data.slot_id = slot_id;
    data.link = is_DL ? "DL" : "UL";
    data.cell_id = cids_be_ui_mapping[associations.get_parent_cid_by_uid(
        asimPdschCuphyApi.uePara[u_idx].rnti)];
    data.ue_id = uids_be_ui_mapping[asimPdschCuphyApi.uePara[u_idx].rnti];
    data.startPrb = asimPdschCuphyApi.ueGrpPara[ueGrp_idx].startPrb;
    data.nPrb = asimPdschCuphyApi.ueGrpPara[ueGrp_idx].nPrb;
    data.mcs = asimPdschCuphyApi.cwPara[u_idx].mcsIndex;
    data.layers = asimPdschCuphyApi.uePara[u_idx].nUeLayers;
    data.tb_size = asimPdschCuphyApi.cwPara[u_idx].tbSize; // in byte
    data.rv = asimPdschCuphyApi.cwPara[u_idx].rv;
    uint32_t offsetsTbCrc = pCuphyPuschDataOut->pStartOffsetsTbCrc[u_idx];
    uint32_t crc = pCuphyPuschDataOut->pTbCrcs[offsetsTbCrc];

    data.outcome = !crc;
    data.scs = config.scs;
    data.preEqSinr = pCuphyPuschDataOut->pSinrPreEq[u_idx];
    data.postEqSinr = pCuphyPuschDataOut->pSinrPostEq[u_idx];

    telemetry.push_back(data);
  }
}
