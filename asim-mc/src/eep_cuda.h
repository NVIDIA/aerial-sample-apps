// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// eep_cuda.h -- host-safe interface to the CUDA EEP computation; mutual-Z
// assembly and Q^{-1} stay on the CPU. Exposes no CUDA types.
#pragma once

#include <complex>
#include <vector>

namespace eep_cuda {

// All arrays are caller-owned host memory. Layout mirrors ArrayWire members.
struct EepInputs {
  int n_elements =
      0; // total array elements (2*n_horizontal*n_vertical for dual-pol)
  int n_horizontal = 0; // horizontal elements (fast index)
  int n_vertical = 0;   // vertical elements
  int n_theta = 0;      // elevation samples
  int n_phi = 0;        // azimuth samples
  bool dual_polarized = false;
  double k = 0.0;          // wavenumber
  double dtheta_rad = 0.0; // elevation step
  double dphi_rad = 0.0;   // azimuth step

  // row-major: q_inv[n*n_elements + e] = Q^{-1}(n,e)
  const std::complex<double> *q_inv = nullptr;
  const double *g_theta = nullptr;    // [n_theta] isolated element pattern
  const double *theta_axis = nullptr; // [n_theta] (rad)
  const double *phi_axis = nullptr;   // [n_phi]   (rad)
  // [2*n_elements] element centres {y,z} (m) in the polarization local frame.
  const double *element_pos_m = nullptr;
};

// Normalized EEP amplitude per excited element e and angle, as stored by
// ArrayWire::embedded_element_patterns():
// out_ampl[e * (n_theta*n_phi) + (th*n_phi + ph)].
// Throws std::runtime_error on any CUDA failure.
void embedded_element_patterns_cuda(const EepInputs &in,
                                    std::vector<double> &out_ampl);

} // namespace eep_cuda
