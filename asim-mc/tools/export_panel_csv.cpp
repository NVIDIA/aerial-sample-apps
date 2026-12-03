// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// export_panel_csv -- build a demo AntennaPanel, run the MoM mutual-coupling
// solver, and write an asim_em-importable panel CSV.
//
// Usage: export_panel_csv [out.csv] [Ny] [Nz] [single|dual] [n_theta] [n_phi]

#include <cmath>
#include <iostream>
#include <string>

#include "aerial_mc_api.h"
#include "panel_csv.h"
#include "mom_logger.h"

using namespace emsolver;

int main(int argc, char **argv) {
  const std::string out = argc > 1 ? argv[1] : "panel_export.csv";
  const int Ny = argc > 2 ? std::stoi(argv[2]) : 4; // horizontal elements
  const int Nz = argc > 3 ? std::stoi(argv[3]) : 2; // vertical elements
  const bool dual = argc > 4 ? (std::string(argv[4]) == "dual") : false;
  const int Nth = argc > 5 ? std::stoi(argv[5]) : 91;  // elevation samples
  const int Nph = argc > 6 ? std::stoi(argv[6]) : 180; // azimuth samples

  AntennaPanel panel;
  panel.panel_name = "asim_mc_export";
  panel.frequencies = {3.6e9f};
  panel.reference_freq = 3.6e9;
  panel.thetas.resize(Nth);
  for (int i = 0; i < Nth; ++i)
    panel.thetas[i] = static_cast<float>(M_PI * i / (Nth - 1)); // 0..pi
  panel.phis.resize(Nph);
  for (int i = 0; i < Nph; ++i)
    panel.phis[i] = static_cast<float>(2.0 * M_PI * i / (Nph - 1)); // 0..2pi
  panel.num_loc_antenna_horz = Ny;
  panel.num_loc_antenna_vert = Nz;
  panel.antenna_spacing_horz = 5.0; // cm
  panel.antenna_spacing_vert = 5.0; // cm
  panel.antenna_roll_angle_first_polz = 0.0;
  panel.antenna_roll_angle_second_polz = M_PI / 2.0;
  panel.dual_polarized = dual;

  const auto patterns = compute_mutual_coupling_patterns(panel);
  write_panel_csv(out, panel, patterns);

  MOM_LOG_INFO() << "Wrote " << patterns.size() << " element patterns to "
                 << out << "  (" << Ny << "x" << Nz
                 << (dual ? " dual" : " single") << ", " << Nth << " thetas x "
                 << Nph << " phis)";
  return 0;
}
