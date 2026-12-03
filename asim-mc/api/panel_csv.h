// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// panel_csv.h -- writer for the antenna-panel CSV format consumed by
// asim_em's importer (src_py/aodt/fetcher/antenna_prim.py). Emits the
// "[Antenna panel parameters]" header plus one "[Antenna k] ... [End
// Antenna k]" block per element, with rows in theta-major order
// (phi fastest), matching compute_single_EEP()'s angle layout.
#pragma once

#include <string>
#include <vector>

#include "aerial_mc_api.h"

namespace emsolver {

// Writes a panel-description CSV (importable by asim_em) describing `panel`
// and the per-element patterns in `patterns` (typically the result of
// compute_mutual_coupling_patterns). The format stores each angle grid as
// start/end/count, so thetas and phis must be uniformly spaced; a
// non-uniform grid is rejected rather than silently re-gridded by the
// reader. Throws std::invalid_argument / std::runtime_error on malformed
// input or I/O failure.
//
// Units: panel.antenna_spacing_* are centimeters (asim_mc convention) and are
// written as millimeters; roll angles / thetas / phis are radians and written
// as degrees; frequency is written in Hz.
void write_panel_csv(const std::string &path, const AntennaPanel &panel,
                     const std::vector<AntennaPattern> &patterns);

} // namespace emsolver
