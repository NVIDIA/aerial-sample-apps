// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ARRAY_WIRE_H
#define ARRAY_WIRE_H

#include "aerial_mc_api.h"

#include <cmath>
#include <vector>
#include <complex>
#include <iostream>
#include <fstream>
#include <iomanip>
#include "library_mom.h"
#include "wire.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace array_wire {

// Returns true when two finite tilted wire centerlines violate the conductor
// contact limit. Coordinates and dimensions use wavelength-normalized units.
[[nodiscard]] bool wires_overlap(double dx_lambda, double dy_lambda,
                                 double dz_lambda, double alpha_0_deg,
                                 double alpha_1_deg, double wire_length_lambda,
                                 double wire_radius_lambda);

class ArrayWire final {
public:
  // n_current_override > 0 replaces the MoM sample count
  // (mom_constants::Integration::kCurrentSamples rule); 0 keeps it.
  ArrayWire(const emsolver::AntennaPanel &panel, int n_current_override);
  // wire_spec and the wires point into this object.
  ArrayWire(const ArrayWire &) = delete;
  ArrayWire &operator=(const ArrayWire &) = delete;

  [[nodiscard]] std::vector<double> get_displacement(int idx0, int idx1) const;
  [[nodiscard]] double get_roll_rad(int idx0, int idx1) const;
  void place_wires(double delta_x_m, double delta_y_m, double delta_z_m);
  void place_wires_dual_pol(double delta_x_m, double delta_y_m,
                            double delta_z_m);
  // Whole panel (single polarization).
  void mutual_impedance_matrix();
  // One polarization block: rows [start_idx0, end_idx0), cols [start_idx1,
  // end_idx1).
  void mutual_impedance_matrix(int start_idx0, int end_idx0, int start_idx1,
                               int end_idx1);
  // Mutual impedance of one ordered pair, no matrix writes.
  // mutual_impedance_matrix() calls this for its two source rows and
  // replicates the rest.
  [[nodiscard]] std::complex<double> mutual_impedance_pair(int idx0, int idx1);
  void mutual_impedance_matrix_dual_pol();
  void mutual_impedance_closed_form();
  [[nodiscard]] Eigen::MatrixXcd get_mutual_impedance_matrix() const;
  void embedded_element_patterns();
#ifdef ASIM_MC_ENABLE_CUDA
  // GPU twin of embedded_element_patterns(); numerically equivalent (see
  // eep_cuda.h).
  void embedded_element_patterns_gpu();
#endif

  // Overrides one wire's roll angle in place, no repositioning (a single-pol
  // panel otherwise forces every element to roll_first_pol_rad).
  void set_wire_roll_deg(int idx, double roll_deg) {
    wires[idx].set_roll_rad(roll_deg * M_PI / 180.0);
  }

  [[nodiscard]] std::vector<emsolver::AntennaPattern>
  get_antenna_patterns() const;

  // Element centres in their own polarization's local frame, flat {y,z} per
  // element, as the EEP phase table uses them. The EEP is exported per
  // polarization in that frame; the consumer rotates using the roll angles
  // carried in the panel metadata. Shared by the CPU and CUDA paths so the two
  // cannot disagree, and public so a test can observe the real geometry
  // instead of duplicating the arithmetic.
  [[nodiscard]] std::vector<double> local_element_positions_m() const;

private:
  void validate_wire_pair(int first, int second) const;
  // True when the two indices are the two polarizations of one lattice
  // position: a crossed pair, co-located by design.
  [[nodiscard]] bool is_colocated_cross_polar_pair(int first,
                                                   int second) const;

  std::vector<emsolver::AntennaPattern> eep_patterns;
  const Medium medium;
  const double &freq_hz, &wavelength_m, &k, &eta; // views into medium
  // Wire Properties
  double length_m, half_length_m, radius_m, far_field_distance_m;
  double horz_spacing_m, vert_spacing_m, crosspol_offset_m;
  int n_phi; // Number of azimuth angles
  Eigen::ArrayXd phi_axis;
  double dphi_rad;
  double phi_max_rad;
  int n_theta; // Number of elevation angles
  Eigen::ArrayXd theta_axis;
  double dtheta_rad;
  double theta_max_rad;
  Eigen::ArrayXd z_full_domain_m;
  double z_full_domain_step_m;
  int n_horizontal;     // Elements along y-axis
  int n_vertical;       // Elements along z-axis
  int n_elements;       // Total elements
  int n_current_samples; // MoM current samples per wire
  double roll_first_pol_rad;
  double roll_second_pol_rad;
  bool dual_polarized;

  Eigen::ArrayXd horizontal_index; // Coefficients along horizontal direction
  Eigen::ArrayXd vertical_index;   // Coefficients along vertical direction
  Eigen::VectorXcd weights; // Beamforming weights; Vector, not Array, because a
                            // Hermitian dot product is needed
  wire::WireSpec wire_spec; // shared by every wire; they point at it
  std::vector<wire::Wire> wires;
  Eigen::MatrixXcd z_mutual;    // Mutual impedance matrix
  Eigen::MatrixXcd z_generator; // Generator Impedance
  Eigen::MatrixXcd q_matrix;    // Transformation matrix
  Eigen::VectorXcd in_prime;    // Current computed in array antennas
  Eigen::VectorXcd eep_total;   // Total pattern of array
};
} // namespace array_wire
#endif
