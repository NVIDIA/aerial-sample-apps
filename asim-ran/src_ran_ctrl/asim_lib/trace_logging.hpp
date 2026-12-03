// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef TRACE_LOGGING_HPP
#define TRACE_LOGGING_HPP

#include "matx.h"
#include "asim.hpp"
#include "asim_cuphy_pdsch.hpp"
#include "asim_cuphy_pusch.hpp"
#include "asim_cuphy_srs.hpp"
#include "shared_types.hpp"

#include <fstream>
#include "nlohmann/json.hpp"
#include <vector>
#include <string>

using json = nlohmann::json;

void ASIM_EXPORT static_config(json &j, int nCells);

void ASIM_EXPORT
trace_logging(json &j, const int slot, const std::string direction,
              const asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi);
void ASIM_EXPORT telemetry_logging(
    const aerialsim::Config &config,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    std::vector<aerialsim::telemetryData> &telemetry, int batch_id, int slot_id,
    bool is_DL, asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
    const cuphyPuschDataOut_t *pCuphyPuschDataOut,
    const std::vector<uint32_t> &cids_be_ui_mapping,
    const std::vector<uint32_t> &uids_be_ui_mapping);

#endif
