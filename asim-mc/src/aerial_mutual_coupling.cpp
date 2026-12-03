// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "aerial_mc_api.h"

#include <vector>
#include "array_wire.h"

namespace emsolver {

// CPU reference implementation (always available).
__attribute__((visibility("default"))) std::vector<emsolver::AntennaPattern>
compute_mutual_coupling_patterns_cpu(const emsolver::AntennaPanel &panel) {
  array_wire::ArrayWire array_halfwave(panel, 0);
  if (panel.dual_polarized) {
    array_halfwave
        .mutual_impedance_matrix_dual_pol(); // mutual impedance, dual pol
  } else {
    array_halfwave.mutual_impedance_matrix(); // mutual impedance, single pol
  }
  array_halfwave.embedded_element_patterns();
  return array_halfwave.get_antenna_patterns();
}

// Standard entry point: GPU when built with CUDA (default), CPU otherwise.
__attribute__((visibility("default"))) std::vector<emsolver::AntennaPattern>
compute_mutual_coupling_patterns(const emsolver::AntennaPanel &panel) {
#ifdef ASIM_MC_ENABLE_CUDA
  array_wire::ArrayWire array_halfwave(panel, 0);
  if (panel.dual_polarized) {
    array_halfwave.mutual_impedance_matrix_dual_pol(); // CPU/Eigen
  } else {
    array_halfwave.mutual_impedance_matrix(); // CPU/Eigen
  }
  array_halfwave.embedded_element_patterns_gpu();
  return array_halfwave.get_antenna_patterns();
#else
  return compute_mutual_coupling_patterns_cpu(panel);
#endif
}
} // namespace emsolver
