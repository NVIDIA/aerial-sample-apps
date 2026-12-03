// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// aerial_mc_api.h -- standalone API for the antenna mutual-coupling (MoM)
// module with a compatibility-preserving public data layout.
//
// The AntennaPanel / AntennaPattern definitions below preserve the layout
// required by callers that construct panels for this module. If the shared
// data structures evolve, update this layout deliberately.
#pragma once

#include <complex>
#include <string>
#include <vector>

namespace emsolver {

using d_complex_h = std::complex<float>; // host-side twin of cuda d_complex

struct AntennaPattern {
  int pattern_type{};
  std::vector<std::vector<d_complex_h>> ampls_theta{}; // 2D: [freq][ampls]
  std::vector<std::vector<d_complex_h>> ampls_phi{};
};

struct AntennaPanel {
  std::string panel_name{};
  std::vector<std::string> antenna_names{};
  std::vector<int> antenna_pattern_indices;
  std::vector<float> frequencies{}; // exactly one frequency is supported
  std::vector<float> thetas{};
  std::vector<float> phis{};
  double reference_freq{};
  bool dual_polarized{};
  int num_loc_antenna_horz{};
  int num_loc_antenna_vert{};
  double antenna_spacing_horz{};
  double antenna_spacing_vert{};
  double antenna_roll_angle_first_polz{};
  double antenna_roll_angle_second_polz{};
};

// Standard entry point: Method-of-moments active-element patterns for the
// panel's wire-dipole array (single- and dual-polarized). The active-element-
// pattern stage runs on the GPU when the library is built with CUDA (the
// default); a CPU-only fallback build (-DASIM_MC_ENABLE_CUDA=OFF) computes it
// on the CPU. The output is identical either way. Throws std::invalid_argument
// when configured finite wire segments have positive physical overlap. Exact
// endpoint contact remains accepted for compatibility with reference cases.
[[nodiscard]] std::vector<AntennaPattern>
compute_mutual_coupling_patterns(const AntennaPanel &panel);

// CPU reference implementation (always available, in every build). Serves as
// the numerical reference used to verify the GPU path, and is the code that
// backs compute_mutual_coupling_patterns() in a CPU-only fallback build.
[[nodiscard]] std::vector<AntennaPattern>
compute_mutual_coupling_patterns_cpu(const AntennaPanel &panel);

} // namespace emsolver
