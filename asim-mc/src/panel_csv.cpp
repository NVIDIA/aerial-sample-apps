// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "panel_csv.h"

#include "mom_constants.h"

#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace emsolver {
namespace {
constexpr double kRad2Deg = 180.0 / M_PI;
} // namespace

void write_panel_csv(const std::string &path, const AntennaPanel &panel,
                     const std::vector<AntennaPattern> &patterns) {
  const int n_theta = static_cast<int>(panel.thetas.size());
  const int n_phi = static_cast<int>(panel.phis.size());
  if (n_theta < 2 || n_phi < 2) {
    throw std::invalid_argument(
        "write_panel_csv: panel needs >= 2 thetas and >= 2 phis");
  }
  if (panel.frequencies.empty()) {
    throw std::invalid_argument("write_panel_csv: panel needs >= 1 frequency");
  }
  // The CSV stores a grid as start/end/count; a non-uniform grid would be
  // re-gridded by the reader, silently misaligning every amplitude sample.
  // Same relative tolerance as ArrayWire's grid validation.
  for (const std::vector<float> *grid : {&panel.thetas, &panel.phis}) {
    const double step0 =
        static_cast<double>((*grid)[1]) - static_cast<double>((*grid)[0]);
    for (size_t i = 1; i + 1 < grid->size(); ++i) {
      const double step =
          static_cast<double>((*grid)[i + 1]) - static_cast<double>((*grid)[i]);
      if (std::abs(step - step0) >
          mom_constants::Panel::kUniformGridRelTol * std::abs(step0)) {
        throw std::invalid_argument(
            "write_panel_csv: panel angle grids must be uniformly spaced "
            "(the CSV format stores start, end and count)");
      }
    }
  }

  std::ofstream f(path);
  if (!f.is_open()) {
    throw std::runtime_error("write_panel_csv: cannot open '" + path + "'");
  }
  // Set precision before the header: the reader rebuilds angle grids from
  // the printed endpoints, so the endpoints need enough digits to
  // reconstruct the solver's grid.
  f << std::setprecision(9);

  const double theta0 = panel.thetas.front() * kRad2Deg;
  const double theta1 = panel.thetas.back() * kRad2Deg;
  const double phi0 = panel.phis.front() * kRad2Deg;
  const double phi1 = panel.phis.back() * kRad2Deg;

  // ---- [Antenna panel parameters] section ------------------------------
  f << "[Antenna panel parameters]\n";
  f << "#Antenna spacings are in millimeters, roll angles are in degrees\n";
  f << "HorizontalElements " << panel.num_loc_antenna_horz << "\n";
  f << "VerticalElements " << panel.num_loc_antenna_vert << "\n";
  f << "DualPolarized " << (panel.dual_polarized ? "True" : "False") << "\n";
  // asim_mc stores spacing in centimeters; the CSV format expects millimeters.
  f << "HorizontalSpacing " << (panel.antenna_spacing_horz * 10.0) << "\n";
  f << "VerticalSpacing " << (panel.antenna_spacing_vert * 10.0) << "\n";
  f << "RollAngleFirstPolarization "
    << (panel.antenna_roll_angle_first_polz * kRad2Deg) << "\n";
  f << "RollAngleSecondPolarization "
    << (panel.antenna_roll_angle_second_polz * kRad2Deg) << "\n";
  f << "#Theta and phi are in degrees, frequencies are in Hz, fields are in "
       "linear scale\n";
  f << "Thetas " << theta0 << " " << theta1 << " " << n_theta << "\n";
  f << "Phis " << phi0 << " " << phi1 << " " << n_phi << "\n";
  f << "Frequencies 1\n";
  f << "\n"; // blank line terminates the metadata section

  // ---- per-element [Antenna k] blocks ----------------------------------
  const long long freq_hz =
      static_cast<long long>(std::llround(panel.frequencies[0]));
  const int n_ang = n_theta * n_phi;

  for (size_t a = 0; a < patterns.size(); ++a) {
    const AntennaPattern &pat = patterns[a];
    const bool has_th = !pat.ampls_theta.empty() &&
                        static_cast<int>(pat.ampls_theta[0].size()) >= n_ang;
    const bool has_ph = !pat.ampls_phi.empty() &&
                        static_cast<int>(pat.ampls_phi[0].size()) >= n_ang;

    f << "[Antenna " << (a + 1) << "]\n";
    f << "Frequency " << freq_hz << "\n";
    f << "Theta,Phi,EThetaReal,EThetaImag,EPhiReal,EPhiImag\n";
    for (int it = 0; it < n_theta; ++it) {
      for (int ip = 0; ip < n_phi; ++ip) {
        const int idx = it * n_phi + ip; // theta-major, phi fastest
        const std::complex<float> et =
            has_th ? pat.ampls_theta[0][idx] : std::complex<float>(0.f, 0.f);
        const std::complex<float> ep =
            has_ph ? pat.ampls_phi[0][idx] : std::complex<float>(0.f, 0.f);
        f << it << "," << ip << "," << et.real() << "," << et.imag() << ","
          << ep.real() << "," << ep.imag() << "\n";
      }
    }
    f << "[End Antenna " << (a + 1) << "]\n";
  }
}

} // namespace emsolver
