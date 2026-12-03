// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <complex>

#include <unistd.h>
#include <cstdio>
#include <deque>

#include <unistd.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "aerial_mc_api.h"
#include "array_wire.h"
#include "library_mom.h"
#include "mom_logger.h"
#include "panel_csv.h"
#include "wire.h"

using mom_constants::Dipole;
using mom_constants::Physics;

/*
 * library_mom_unit_tests: library_mom.h helpers (sine_cosine_integrals,
 * linspace, quadrature, rotate_plane, Toeplitz builders, near-field parity).
 */
namespace library_mom_unit_tests_ns {

namespace {
constexpr double kTolerance = 1e-10;

bool near(double lhs, double rhs) { return std::abs(lhs - rhs) <= kTolerance; }

bool near(std::complex<double> lhs, std::complex<double> rhs) {
  return std::abs(lhs - rhs) <= kTolerance;
}

bool test_sici_scalar_and_vector() {
  double si = 0.0;
  double ci = 0.0;
  library_mom::sine_cosine_integrals(1.0, si, ci);
  if (!near(si, 0.946083070367183)) {
    return false;
  }
  if (!near(ci, 0.337403922900968)) {
    return false;
  }

  const std::vector<double> input = {-1.0, 0.0, 1.0};
  std::vector<double> sis;
  std::vector<double> cis;
  library_mom::sine_cosine_integrals(input, sis, cis);
  return sis.size() == input.size() && cis.size() == input.size() &&
         near(sis[0], -sis[2]) && near(cis[0], cis[2]) && near(sis[1], 0.0) &&
         near(cis[1], -1e6);
}

bool test_linspace() {
  const std::vector<double> values = library_mom::linspace(-1.0, 1.0, 5);
  const std::vector<double> expected = {-1.0, -0.5, 0.0, 0.5, 1.0};
  if (values.size() != expected.size()) {
    return false;
  }
  for (size_t i = 0; i < values.size(); ++i) {
    if (!near(values[i], expected[i])) {
      return false;
    }
  }
  return true;
}

bool test_legendre_gauss_integrates_quadratic() {
  std::vector<double> nodes(4);
  std::vector<double> weights(4);
  library_mom::legendre_gauss_weights(0.0f, 1.0f, nodes, weights);

  double weight_sum = 0.0;
  double quadratic_integral = 0.0;
  for (size_t i = 0; i < nodes.size(); ++i) {
    weight_sum += weights[i];
    quadratic_integral += weights[i] * nodes[i] * nodes[i];
  }
  return near(weight_sum, 1.0) && near(quadratic_integral, 1.0 / 3.0);
}

bool test_rotate_plane() {
  double x = 1.0;
  double y = 0.0;
  library_mom::rotate_plane(x, y, M_PI / 2.0);
  return near(x, 0.0) && near(y, -1.0);
}

bool test_vector_toeplitz() {
  using Complex = std::complex<double>;
  std::vector<std::vector<Complex>> matrix(3, std::vector<Complex>(4));
  const std::vector<Complex> first_row = {
      {1.0, 0.0}, {2.0, 1.0}, {3.0, 2.0}, {4.0, 3.0}};
  library_mom::create_toeplitz(3, 4, matrix, first_row);
  const Complex expected[3][4] = {
      {{1.0, 0.0}, {2.0, 1.0}, {3.0, 2.0}, {4.0, 3.0}},
      {{2.0, 1.0}, {1.0, 0.0}, {2.0, 1.0}, {3.0, 2.0}},
      {{3.0, 2.0}, {2.0, 1.0}, {1.0, 0.0}, {2.0, 1.0}},
  };
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 4; ++col) {
      if (!near(matrix[row][col], expected[row][col])) {
        return false;
      }
    }
  }
  return true;
}

bool test_eigen_toeplitz() {
  using Complex = std::complex<double>;
  Eigen::MatrixXcd matrix(3, 4);
  Eigen::MatrixXcd first_row(4, 1);
  first_row << Complex(1.0, 0.0), Complex(2.0, 1.0), Complex(3.0, 2.0),
      Complex(4.0, 3.0);
  library_mom::create_toeplitz(3, 4, matrix, first_row);
  return near(matrix(0, 3), Complex(4.0, 3.0)) &&
         near(matrix(1, 0), Complex(2.0, 1.0)) &&
         near(matrix(2, 2), Complex(1.0, 0.0));
}

bool test_cylindrical_field_scalar_vector_parity() {
  const double k = 2.0;
  const double eta = 120.0;
  const double dz = 0.25;
  const double rho = 0.4;
  const double z_ev = 0.1;
  const double z_mid = 0.0;
  const double z_prev = -0.2;
  const double z_post = 0.2;
  /* far-range pair geometry, same as radial_parity_at */
  const double pair_h = 0.0;
  const double pair_rho = 10.0;
  std::complex<double> scalar;
  library_mom::e_z_near_field_halfwave(scalar,    // Ez
                                       k,         // k
                                       eta,       // eta
                                       dz,        // dz
                                       rho,       // rho
                                       z_ev,      // z_ev
                                       z_mid,     // z_mid
                                       z_prev,    // z_prev
                                       z_post,    // z_post
                                       pair_h,    // pair_h
                                       pair_rho); // pair_rho

  Eigen::ArrayXcd vector(1);
  Eigen::ArrayXd z_values(1);
  z_values(0) = z_ev;
  const Eigen::ArrayXd rho_values = Eigen::ArrayXd::Constant(1, rho);
  library_mom::e_z_near_field_halfwave(vector,     // Ez
                                       k,          // k
                                       eta,        // eta
                                       dz,         // dz
                                       rho_values, // rho
                                       z_values,   // z_ev
                                       z_mid,      // z_mid
                                       z_prev,     // z_prev
                                       z_post,     // z_post
                                       pair_h,     // pair_h
                                       pair_rho);  // pair_rho
  return vector.size() == 1 && near(scalar, vector(0));
}

bool radial_parity_at(const double zm, const double zn) {
  const double k = 2.0;
  /* Not free space: catches eta not read from the caller. */
  const double eta = 120.0;
  const double delta_l = 0.25;
  const double ym_value = 0.4;
  const double yn = 0.0;
  const double dy = 0.05;
  const double dz = 0.25;
  // Far-range pair geometry (well past the 0.1*lambda close-range threshold at
  // k=2.0, lambda=pi): reproduces the eps=epsh=1e-6 this test used before
  // e_rho_near_field_halfwave derived them internally. Only scalar/array parity
  // is under test here, not the regularization formula itself.
  const double pair_h = 0.0;
  const double pair_rho = 10.0;
  std::complex<double> scalar;
  library_mom::e_rho_near_field_halfwave(scalar,    // Erho
                                         k,         // k
                                         eta,       // eta
                                         delta_l,   // Delta_L
                                         ym_value,  // ym
                                         zm,        // zm
                                         yn,        // yn
                                         dy,        // dy
                                         zn,        // zn
                                         dz,        // dz
                                         pair_h,    // pair_h
                                         pair_rho); // pair_rho

  Eigen::ArrayXcd vector(1);
  Eigen::ArrayXd ym(1);
  ym(0) = ym_value;
  library_mom::e_rho_near_field_halfwave(vector,    // Erho
                                         k,         // k
                                         eta,       // eta
                                         delta_l,   // Delta_L
                                         ym,        // ym
                                         zm,        // zm
                                         yn,        // yn
                                         dy,        // dy
                                         zn,        // zn
                                         dz,        // dz
                                         pair_h,    // pair_h
                                         pair_rho); // pair_rho
  return vector.size() == 1 && near(scalar, vector(0));
}

/* Both signs of zm - zn: scalar overload takes abs, array overload signed. */
bool test_radial_field_scalar_vector_parity() {
  return radial_parity_at(0.1, 0.0) && radial_parity_at(0.0, 0.1);
}

bool test_sici_argument_regimes() {
  double si = 0.0;
  double ci = 0.0;
  // 4 <= x < 8 rational branch; literature values (DLMF 6.2).
  library_mom::sine_cosine_integrals(5.0, si, ci);
  if (!near(si, 1.5499312449446740) || !near(ci, -0.1900297496566439)) {
    return false;
  }
  // x >= 8 branch.
  library_mom::sine_cosine_integrals(10.0, si, ci);
  if (!near(si, 1.6583475942188740) || !near(ci, -0.0454564330044554)) {
    return false;
  }
  // Large-argument branch: first-order asymptotics bound the residue.
  const double x_large = 2.0e9;
  library_mom::sine_cosine_integrals(x_large, si, ci);
  return std::abs(si - M_PI * 0.5) <= 1.0 / x_large &&
         std::abs(ci) <= 1.0 / x_large;
}

bool test_near_field_regularization_regimes() {
  using mom_constants::NearField;
  const double lambda_m = 1.0;
  double eps = 0.0;
  double epsh = 0.0;
  double epsz = 0.0;

  // Outside the close-range limit in both coordinates: the defaults.
  library_mom::near_field_regularization(0.5 * lambda_m, 0.5 * lambda_m,
                                         lambda_m, eps, epsh, epsz);
  if (!near(eps, NearField::kRadialEpsilon) ||
      !near(epsh, NearField::kRadialHeightEpsilon) ||
      !near(epsz, NearField::kZEpsilon)) {
    return false;
  }
  // Radially close but axially far: still the defaults.
  library_mom::near_field_regularization(0.5 * lambda_m, 0.02 * lambda_m,
                                         lambda_m, eps, epsh, epsz);
  if (!near(eps, NearField::kRadialEpsilon)) {
    return false;
  }
  // Close range, radial offset above the transition: exponential decay.
  library_mom::near_field_regularization(0.0, 0.08 * lambda_m, lambda_m, eps,
                                         epsh, epsz);
  const double expected_radial =
      NearField::kRadialOffset +
      NearField::kRadialDecayCoefficient *
          std::exp(-NearField::kRadialDecayRate * 0.08);
  if (!near(eps, expected_radial) ||
      !near(epsh, NearField::kCloseRangeHeightEpsilon) ||
      !near(epsz, NearField::kCloseRangeZEpsilon)) {
    return false;
  }
  // Close range at or below the transition: the radial floor.
  library_mom::near_field_regularization(0.0, 0.02 * lambda_m, lambda_m, eps,
                                         epsh, epsz);
  return near(eps, NearField::kRadialOffset + NearField::kRadialFloor);
}

bool test_radial_field_per_point_zm_parity() {
  const double k = 2.0;
  const double eta = 120.0;
  const double delta_l = 0.25;
  const double yn = 0.0;
  const double dy = 0.05;
  const double zn = 0.0;
  const double dz = 0.25;
  // Far-range pair geometry, same as the scalar-zm parity test.
  const double pair_h = 0.0;
  const double pair_rho = 10.0;

  // zm == zn is the zero-axial-offset regularizer edge; both overloads must
  // treat it as positive, identically.
  const double zm_values[3] = {0.1, 0.0, -0.05};
  const double ym_values[3] = {0.4, 0.5, 0.6};
  Eigen::ArrayXd ym(3);
  Eigen::ArrayXd zm(3);
  for (int i = 0; i < 3; ++i) {
    ym(i) = ym_values[i];
    zm(i) = zm_values[i];
  }

  Eigen::ArrayXcd vector;
  library_mom::e_rho_near_field_halfwave(vector, k, eta, delta_l, ym, zm, yn,
                                         dy, zn, dz, pair_h, pair_rho);
  if (vector.size() != 3) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    std::complex<double> scalar;
    library_mom::e_rho_near_field_halfwave(scalar, k, eta, delta_l,
                                           ym_values[i], zm_values[i], yn, dy,
                                           zn, dz, pair_h, pair_rho);
    if (std::abs(scalar - vector(i)) >
        1e-9 * std::max(1.0, std::abs(scalar))) {
      return false;
    }
  }
  return true;
}
} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  struct Test {
    const char *name;
    bool (*run)();
  };
  const Test tests[] = {
      {"sine_cosine_integrals scalar and vector parity",
       test_sici_scalar_and_vector},
      {"linspace endpoints and spacing", test_linspace},
      {"legendre_gauss_weights integrates a quadratic",
       test_legendre_gauss_integrates_quadratic},
      {"rotate_plane follows library convention", test_rotate_plane},
      {"vector create_toeplitz builds expected matrix", test_vector_toeplitz},
      {"Eigen create_toeplitz builds expected matrix", test_eigen_toeplitz},
      {"cylindrical field scalar/vector parity",
       test_cylindrical_field_scalar_vector_parity},
      {"radial field scalar/vector parity",
       test_radial_field_scalar_vector_parity},
      {"sine_cosine_integrals argument regimes", test_sici_argument_regimes},
      {"near_field_regularization regime selection",
       test_near_field_regularization_regimes},
      {"radial field per-point-zm scalar parity",
       test_radial_field_per_point_zm_parity},
  };

  int failures = 0;
  for (const Test &test : tests) {
    const bool passed = test.run();
    MOM_LOG_INFO() << (passed ? "PASS " : "FAIL ") << test.name;
    failures += passed ? 0 : 1;
  }
  return failures == 0 ? 0 : 1;
}

} // namespace library_mom_unit_tests_ns

/*
 * mom_api_unit_tests: public API contract.
 */
namespace mom_api_unit_tests_ns {

namespace {
using emsolver::AntennaPanel;
using emsolver::AntennaPattern;

AntennaPanel make_panel(int horizontal, int vertical, bool dual = false) {
  emsolver::AntennaPanel panel;
  panel.panel_name = "unit-test";
  panel.frequencies = {3.6e9f};
  panel.thetas = {0.0f, 1.0f, 2.0f};
  panel.phis = {0.0f, 1.0f};
  panel.dual_polarized = dual;
  panel.antenna_roll_angle_first_polz = 0.0;
  panel.antenna_roll_angle_second_polz = M_PI_2;
  panel.num_loc_antenna_horz = horizontal;
  panel.num_loc_antenna_vert = vertical;
  panel.antenna_spacing_horz = 2.0;
  panel.antenna_spacing_vert = 5.0;
  return panel;
}

bool test_wire_constructor_and_self_solve() {
  const Medium medium(3.6e9);
  const Eigen::ArrayXd theta = Eigen::ArrayXd::LinSpaced(8, 0.0, M_PI);
  wire::WireSpec spec;
  spec.medium = &medium;
  spec.n_segments = 5;
  spec.theta_axis = &theta;
  spec.radius_m = Dipole::kRadiusLambda * medium.wavelength_m;
  spec.length_m = Dipole::kLengthLambda * medium.wavelength_m;
  spec.self_excitation = wire::ExcitationType::DeltaGap;
  spec.feed_voltage_v = 1.0;
  spec.far_field_distance_m = 10.0;
  spec.frill_impedance_ohm = 75.0;
  wire::Wire wire(&spec);
  const double expected_dz = 0.5 * Physics::kSpeedOfLight / 3.6e9 / 5.0;
  const std::complex<double> z_self = wire.get_self_impedance();
  return std::abs(wire.get_segment_step_m() - expected_dz) < 1e-15 &&
         std::isfinite(z_self.real()) && std::isfinite(z_self.imag()) &&
         std::abs(wire.get_feed_current()) > 0.0;
}

bool test_array_spacing_and_current_override() {
  array_wire::ArrayWire array(make_panel(2, 2), 5);
  const std::vector<double> horizontal = array.get_displacement(0, 1);
  const std::vector<double> vertical = array.get_displacement(0, 2);
  // Elements sit exactly where the panel asked: make_panel uses 2 cm and 5 cm.
  // These were rounded up to a whole segment step until the quantiser was
  // removed; asserting the requested value is what keeps it removed.
  const double expected_horizontal = 0.02;
  const double expected_vertical = 0.05;
  return horizontal.size() == 3 &&
         vertical.size() == 3 &&
         std::abs(vertical[2] - expected_vertical) < 1e-12 &&
         std::abs(horizontal[1] - expected_horizontal) < 1e-12;
}

bool same_impedance(std::complex<double> lhs, std::complex<double> rhs) {
  return std::abs(lhs - rhs) <=
         1e-10 * std::max(1.0, std::max(std::abs(lhs), std::abs(rhs)));
}

/* Pins Toeplitz replication indexing, not physics. */
bool test_toeplitz_replication_indexing() {
  array_wire::ArrayWire array(make_panel(4, 4), 9);
  array.mutual_impedance_matrix();
  const Eigen::MatrixXcd impedance = array.get_mutual_impedance_matrix();

  const bool horizontal = same_impedance(impedance(0, 1), impedance(4, 5)) &&
                          same_impedance(impedance(0, 1), impedance(8, 9));
  const bool vertical = same_impedance(impedance(0, 4), impedance(1, 5)) &&
                        same_impedance(impedance(0, 4), impedance(2, 6));
  const bool diagonal = same_impedance(impedance(0, 5), impedance(1, 6)) &&
                        same_impedance(impedance(0, 5), impedance(4, 9));
  const bool reciprocal = same_impedance(impedance(0, 5), impedance(5, 0));
  return impedance.rows() == 16 && impedance.cols() == 16 && horizontal &&
         vertical && diagonal && reciprocal;
}

bool test_dual_polarization_orientation() {
  array_wire::ArrayWire array(make_panel(1, 1, true), 5);
  return std::abs(array.get_roll_rad(0, 1) - M_PI / 2.0) < 1e-12;
}

bool test_array_output_shape() {
  const AntennaPanel panel = make_panel(1, 1);
  const std::vector<AntennaPattern> patterns =
      emsolver::compute_mutual_coupling_patterns_cpu(panel);
  return patterns.size() == 1 && patterns[0].ampls_theta.size() == 1 &&
         patterns[0].ampls_phi.size() == 1 &&
         patterns[0].ampls_theta[0].size() == 6 &&
         patterns[0].ampls_phi[0].size() == 6;
}

bool test_dual_array_output_shape() {
  const AntennaPanel panel = make_panel(1, 1, true);
  const std::vector<AntennaPattern> patterns =
      emsolver::compute_mutual_coupling_patterns_cpu(panel);
  return patterns.size() == 2 && patterns[0].ampls_theta[0].size() == 6 &&
         patterns[1].ampls_theta[0].size() == 6;
}

bool test_panel_csv_serialization() {
  const std::string path = "/tmp/asim_mc_panel_csv_unit_test.csv";
  AntennaPattern pattern;
  pattern.ampls_theta.resize(1);
  pattern.ampls_phi.resize(1);
  pattern.ampls_theta[0].assign(6, {1.0f, 2.0f});
  pattern.ampls_phi[0].assign(6, {3.0f, 4.0f});
  emsolver::write_panel_csv(path, make_panel(1, 1), {pattern});

  std::ifstream input(path);
  std::stringstream contents;
  contents << input.rdbuf();
  std::remove(path.c_str());
  const std::string text = contents.str();
  return text.find("[Antenna panel parameters]") != std::string::npos &&
         text.find("[Antenna 1]") != std::string::npos &&
         text.find("Theta,Phi,EThetaReal,EThetaImag,EPhiReal,EPhiImag") !=
             std::string::npos &&
         text.find("[End Antenna 1]") != std::string::npos;
}

bool test_panel_csv_rejects_invalid_grid() {
  AntennaPanel panel = make_panel(1, 1);
  panel.phis.resize(1);
  try {
    emsolver::write_panel_csv("/tmp/asim_mc_invalid.csv", panel, {});
  } catch (const std::invalid_argument &) {
    return true;
  }
  std::remove("/tmp/asim_mc_invalid.csv");
  return false;
}

bool test_panel_csv_rejects_undersized_theta_grid() {
  AntennaPanel panel = make_panel(1, 1);
  panel.thetas.resize(1);
  try {
    emsolver::write_panel_csv("/tmp/asim_mc_invalid_theta.csv", panel, {});
  } catch (const std::invalid_argument &) {
    return true;
  }
  std::remove("/tmp/asim_mc_invalid_theta.csv");
  return false;
}

bool test_panel_csv_rejects_empty_frequency_list() {
  AntennaPanel panel = make_panel(1, 1);
  panel.frequencies.clear();
  try {
    emsolver::write_panel_csv("/tmp/asim_mc_invalid_freq.csv", panel, {});
  } catch (const std::invalid_argument &) {
    return true;
  }
  std::remove("/tmp/asim_mc_invalid_freq.csv");
  return false;
}

bool test_panel_csv_unwritable_path_throws() {
  try {
    // /proc cannot host new entries; the open must fail with runtime_error.
    emsolver::write_panel_csv("/proc/asim_mc_unwritable/panel.csv",
                              make_panel(1, 1), {});
  } catch (const std::runtime_error &) {
    return true;
  }
  return false;
}

bool test_panel_csv_layout_units_and_ordering() {
  const std::string path = "/tmp/asim_mc_panel_csv_layout_test.csv";
  AntennaPanel panel = make_panel(1, 1);
  panel.thetas = {0.0f, static_cast<float>(M_PI_2), static_cast<float>(M_PI)};
  panel.phis = {0.0f, static_cast<float>(M_PI)};
  AntennaPattern pattern;
  pattern.ampls_theta.resize(1);
  pattern.ampls_phi.resize(1);
  for (int i = 0; i < 6; ++i) {
    pattern.ampls_theta[0].emplace_back(static_cast<float>(i + 1), 0.0f);
    pattern.ampls_phi[0].emplace_back(static_cast<float>(10 + i), 0.0f);
  }
  // Second block carries no pattern rows: the writer zero-fills it.
  emsolver::write_panel_csv(path, panel, {pattern, AntennaPattern()});

  std::ifstream input(path);
  std::string line;
  std::vector<std::string> lines;
  while (std::getline(input, line)) {
    lines.push_back(line);
  }
  std::remove(path.c_str());

  const auto find_index = [&lines](const std::string &prefix) -> int {
    for (size_t i = 0; i < lines.size(); ++i) {
      if (lines[i].compare(0, prefix.size(), prefix) == 0) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  // Header: metadata and unit conversions (cm -> mm, rad -> deg).
  if (find_index("[Antenna panel parameters]") < 0 ||
      find_index("Frequencies 1") < 0) {
    return false;
  }
  const int spacing_h = find_index("HorizontalSpacing ");
  const int spacing_v = find_index("VerticalSpacing ");
  const int roll0 = find_index("RollAngleFirstPolarization ");
  const int roll1 = find_index("RollAngleSecondPolarization ");
  const int thetas_line = find_index("Thetas ");
  const int phis_line = find_index("Phis ");
  if (spacing_h < 0 || lines[spacing_h].substr(18) != "20" || spacing_v < 0 ||
      lines[spacing_v].substr(16) != "50" || roll0 < 0 ||
      lines[roll0].substr(27) != "0" || roll1 < 0 ||
      std::abs(std::stod(lines[roll1].substr(28)) - 90.0) > 1e-6 ||
      thetas_line < 0 || phis_line < 0) {
    return false;
  }
  {
    double theta_start = 0.0, theta_end = 0.0, phi_start = 0.0, phi_end = 0.0;
    int n_theta = 0, n_phi = 0;
    std::istringstream theta_stream(lines[thetas_line].substr(7));
    std::istringstream phi_stream(lines[phis_line].substr(5));
    theta_stream >> theta_start >> theta_end >> n_theta;
    phi_stream >> phi_start >> phi_end >> n_phi;
    if (std::abs(theta_start - 0.0) > 1e-3 ||
        std::abs(theta_end - 180.0) > 1e-3 || n_theta != 3 ||
        std::abs(phi_start - 0.0) > 1e-3 || std::abs(phi_end - 180.0) > 1e-3 ||
        n_phi != 2) {
      return false;
    }
  }

  // [Antenna 1]: theta-major rows, phi fastest, amplitudes in order.
  const int block1 = find_index("[Antenna 1]");
  if (block1 < 0 ||
      lines[block1 + 1].compare(0, 20, "Frequency 3600000000") != 0 ||
      lines[block1 + 2] !=
          "Theta,Phi,EThetaReal,EThetaImag,EPhiReal,EPhiImag") {
    return false;
  }
  for (int i = 0; i < 6; ++i) {
    const std::string &row = lines[block1 + 3 + i];
    // Parse the row rather than exact-match it, to stay robust on float
    // spelling.
    std::istringstream cells(row);
    int it = -1, ip = -1;
    double et_re = -1.0, et_im = -1.0, ep_re = -1.0, ep_im = -1.0;
    char comma;
    cells >> it >> comma >> ip >> comma >> et_re >> comma >> et_im >> comma >>
        ep_re >> comma >> ep_im;
    if (it != i / 2 || ip != i % 2 || std::abs(et_re - (i + 1)) > 1e-6 ||
        et_im != 0.0 || std::abs(ep_re - (10 + i)) > 1e-6 || ep_im != 0.0) {
      return false;
    }
  }
  if (lines[block1 + 9] != "[End Antenna 1]") {
    return false;
  }

  // [Antenna 2] must be all zeros (empty rows are zero-filled).
  const int block2 = find_index("[Antenna 2]");
  for (int i = 0; i < 6; ++i) {
    if (lines[block2 + 3 + i].find(",0,0,0,0") == std::string::npos) {
      return false;
    }
  }
  return lines[block2 + 9] == "[End Antenna 2]";
}

bool test_panel_csv_rejects_nonuniform_grid() {
  for (const bool on_thetas : {true, false}) {
    AntennaPanel panel = make_panel(1, 1);
    std::vector<float> &grid = on_thetas ? panel.thetas : panel.phis;
    grid = {0.0f, 0.5f, 1.5f, 1.6f}; // last step far off the others
    const char *path =
        on_thetas ? "/tmp/asim_mc_nonuniform_theta.csv"
                  : "/tmp/asim_mc_nonuniform_phi.csv";
    bool rejected = false;
    try {
      emsolver::write_panel_csv(path, panel, {});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    std::remove(path);
    if (!rejected) {
      return false;
    }
  }
  return true;
}

bool test_panel_csv_grid_roundtrip() {
  const std::string path = "/tmp/asim_mc_panel_csv_roundtrip_test.csv";
  AntennaPanel panel = make_panel(1, 1);
  // Non-commensurate endpoints: a low-precision header print shows up as a
  // reconstructed-grid error around 2e-6 rad for this theta grid.
  panel.thetas = {0.0f, 0.7f, 1.4f, 2.1f};
  panel.phis = {0.1f, 1.1f, 2.1f, 3.1f};
  AntennaPattern pattern;
  pattern.ampls_theta.resize(1);
  pattern.ampls_phi.resize(1);
  pattern.ampls_theta[0].assign(16, {1.0f, 0.0f});
  pattern.ampls_phi[0].assign(16, {0.0f, 1.0f});
  emsolver::write_panel_csv(path, panel, {pattern});

  std::ifstream input(path);
  std::string line;
  std::vector<std::string> lines;
  while (std::getline(input, line)) {
    lines.push_back(line);
  }
  std::remove(path.c_str());

  // Emulate the AODT importer: degrees endpoint, linspace, back to radians.
  const auto roundtrip_matches = [&lines](const std::string &prefix,
                                          const std::vector<float> &grid) {
    for (const std::string &candidate : lines) {
      if (candidate.compare(0, prefix.size(), prefix) != 0) {
        continue;
      }
      double start_deg = 0.0;
      double end_deg = 0.0;
      int count = 0;
      std::istringstream parts(candidate.substr(prefix.size()));
      parts >> start_deg >> end_deg >> count;
      if (count != static_cast<int>(grid.size())) {
        return false;
      }
      for (int i = 0; i < count; ++i) {
        const double rebuilt_deg =
            start_deg + (end_deg - start_deg) * i / (count - 1);
        const double rebuilt_rad = rebuilt_deg * M_PI / 180.0;
        if (std::abs(rebuilt_rad - static_cast<double>(grid[i])) > 1e-6) {
          return false;
        }
      }
      return true;
    }
    return false;
  };

  return roundtrip_matches("Thetas ", panel.thetas) &&
         roundtrip_matches("Phis ", panel.phis);
}
} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  struct Test {
    const char *name;
    bool (*run)();
  };
  const Test tests[] = {
      {"Wire constructor and self solve", test_wire_constructor_and_self_solve},
      {"Array spacing and current override",
       test_array_spacing_and_current_override},
      {"Toeplitz replication indexing", test_toeplitz_replication_indexing},
      {"Dual polarization orientation", test_dual_polarization_orientation},
      {"Single array output shape", test_array_output_shape},
      {"Dual array output shape", test_dual_array_output_shape},
      {"Panel CSV serialization", test_panel_csv_serialization},
      {"Panel CSV rejects invalid grid", test_panel_csv_rejects_invalid_grid},
      {"Panel CSV rejects undersized theta grid",
       test_panel_csv_rejects_undersized_theta_grid},
      {"Panel CSV rejects empty frequency list",
       test_panel_csv_rejects_empty_frequency_list},
      {"Panel CSV unwritable path throws",
       test_panel_csv_unwritable_path_throws},
      {"Panel CSV layout, units and row ordering",
       test_panel_csv_layout_units_and_ordering},
      {"Panel CSV rejects non-uniform angle grids",
       test_panel_csv_rejects_nonuniform_grid},
      {"Panel CSV grid survives exporter-importer round trip",
       test_panel_csv_grid_roundtrip},
  };

  int failures = 0;
  for (const Test &test : tests) {
    const bool passed = test.run();
    MOM_LOG_INFO() << (passed ? "PASS " : "FAIL ") << test.name;
    failures += passed ? 0 : 1;
  }
  return failures == 0 ? 0 : 1;
}

} // namespace mom_api_unit_tests_ns

/*
 * mom_bug_tests: MoM edge-case regressions. B1, B2, B10 corrected; B4-B6, B9
 * document pending behavior; B12 pins the self impedance to the converged
 * values of this discretization.
 */
namespace mom_bug_tests_ns {

namespace {

using Complex = std::complex<double>;

constexpr double kC = 299792458.0;
constexpr double kFreq = 3.6e9;
constexpr int kNCurrent = 35;
constexpr int kUnknowns = kNCurrent - 1;
constexpr int kAngles = 19;

double lambda_for(const double freq) { return kC / freq; }

double max_abs_diff(const Eigen::VectorXcd &a, const Eigen::VectorXcd &b) {
  if (a.size() != b.size())
    return std::numeric_limits<double>::infinity();
  double out = 0.0;
  for (int i = 0; i < a.size(); ++i)
    out = std::max(out, std::abs(a(i) - b(i)));
  return out;
}

double max_abs_diff(const Eigen::MatrixXcd &a, const Eigen::MatrixXcd &b) {
  if (a.rows() != b.rows() || a.cols() != b.cols())
    return std::numeric_limits<double>::infinity();
  double out = 0.0;
  for (int row = 0; row < a.rows(); ++row)
    for (int col = 0; col < a.cols(); ++col)
      out = std::max(out, std::abs(a(row, col) - b(row, col)));
  return out;
}

bool close_complex(const Complex &a, const Complex &b,
                   const double tolerance = 1e-8) {
  return std::abs(a - b) <=
         tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

const Medium kMedium(kFreq);
const Eigen::ArrayXd kTheta = Eigen::ArrayXd::LinSpaced(kAngles, 0.0, M_PI);

wire::Wire make_wire(
    wire::ExcitationType self_excitation = wire::ExcitationType::DeltaGap,
    double feed_voltage_v = 1.0, double roll_rad = 0.0) {
  // Wires keep a pointer to their spec; park each one here for the process
  // lifetime (deque: push_back never moves earlier elements).
  static std::deque<wire::WireSpec> specs;
  wire::WireSpec spec;
  spec.medium = &kMedium;
  spec.n_segments = kNCurrent;
  spec.theta_axis = &kTheta;
  spec.radius_m = Dipole::kRadiusLambda * kMedium.wavelength_m;
  spec.length_m = Dipole::kLengthLambda * kMedium.wavelength_m;
  spec.self_excitation = self_excitation;
  spec.feed_voltage_v = feed_voltage_v;
  spec.far_field_distance_m = 10.0;
  spec.frill_impedance_ohm = 75.0;
  specs.push_back(spec);
  wire::Wire wire(&specs.back());
  if (roll_rad != 0.0) {
    const double origin_m = 0.0;
    wire.place(origin_m,
               origin_m,
               origin_m,
               roll_rad);
  }
  return wire;
}

Eigen::VectorXcd rhs_for(wire::Wire &wire, const double rho, const double h) {
  Eigen::VectorXcd rhs(kUnknowns);
  rhs.setZero();
  const double tilt_rad = 0.0;
  wire.right_hand_side(rhs,
                       wire::ExcitationType::PlaneWave,
                       Complex(1.0, 0.0),
                       rho,
                       h,
                       tilt_rad);
  return rhs;
}

emsolver::AntennaPanel make_pair_panel(const double freq_hz,
                                       const double spacing_cm,
                                       const int n_theta = 19) {
  emsolver::AntennaPanel panel;
  panel.frequencies = {static_cast<float>(freq_hz)};
  panel.reference_freq = freq_hz;
  panel.thetas.resize(n_theta);
  for (int i = 0; i < n_theta; ++i)
    panel.thetas[i] = static_cast<float>(M_PI * i / (n_theta - 1.0));
  panel.phis = {0.0f, static_cast<float>(M_PI_2), static_cast<float>(M_PI),
                static_cast<float>(1.5 * M_PI)};
  panel.num_loc_antenna_horz = 2;
  panel.num_loc_antenna_vert = 1;
  panel.antenna_spacing_horz = spacing_cm;
  panel.antenna_spacing_vert = 5.0;
  panel.antenna_roll_angle_first_polz = 0.0;
  panel.antenna_roll_angle_second_polz = M_PI_2;
  panel.dual_polarized = false;
  return panel;
}

bool b1_rhs_depends_on_triangle_position() {
  wire::Wire wire = make_wire();
  const double L = 0.5 * lambda_for(kFreq);
  const Eigen::VectorXcd rhs = rhs_for(wire, 0.25 * L, 0.0);
  double spread = 0.0;
  for (int i = 1; i < rhs.size(); ++i)
    spread = std::max(spread, std::abs(rhs(i) - rhs(0)));
  return spread > 1e-8;
}

bool b2_rhs_depends_on_vertical_separation() {
  wire::Wire wire = make_wire();
  const double L = 0.5 * lambda_for(kFreq);
  const Eigen::VectorXcd rhs_at_zero = rhs_for(wire, 0.25 * L, 0.0);
  const Eigen::VectorXcd rhs_at_height = rhs_for(wire, 0.25 * L, 0.4 * L);
  return max_abs_diff(rhs_at_zero, rhs_at_height) > 1e-8;
}

Eigen::MatrixXcd
coefficients_for_excitation(wire::ExcitationType excitation_type) {
  wire::Wire wire = make_wire();
  const double L = 0.5 * lambda_for(kFreq);
  Eigen::MatrixXcd coefficients;
  Complex z11;
  const double tilt_rad = 0.7;
  wire.solve_current(z11,
                     coefficients,
                     0.25 * L,
                     0.1 * L,
                     tilt_rad,
                     excitation_type,
                     wire::ImpedanceMode::Mutual,
                     Complex(1.0, 0.0));
  return coefficients;
}

bool b4_mom_honors_excitation_type() {
  const Eigen::MatrixXcd delta_gap =
      coefficients_for_excitation(wire::ExcitationType::DeltaGap);
  const Eigen::MatrixXcd induced_field =
      coefficients_for_excitation(wire::ExcitationType::PlaneWave);
  return max_abs_diff(delta_gap, induced_field) > 1e-8;
}

bool b5_self_current_scales_with_vin() {
  const wire::Wire vin_one = make_wire(wire::ExcitationType::DeltaGap, 1.0);
  const wire::Wire vin_two = make_wire(wire::ExcitationType::DeltaGap, 2.0);
  return std::abs(vin_one.get_feed_current()) > 1e-12 &&
         close_complex(vin_two.get_feed_current(),
                       2.0 * vin_one.get_feed_current());
}

bool b6_self_excitation_type_changes_solution() {
  const wire::Wire delta_gap = make_wire(wire::ExcitationType::DeltaGap, 1.0);
  const wire::Wire magnetic_frill =
      make_wire(wire::ExcitationType::MagneticFrill, 1.0);
  return !close_complex(delta_gap.get_feed_current(),
                        magnetic_frill.get_feed_current()) ||
         !close_complex(delta_gap.get_self_impedance(),
                        magnetic_frill.get_self_impedance());
}

bool b7_last_triangle_support_stays_inside_wire() {
  const wire::Wire wire = make_wire();
  const int last_triangle = kUnknowns - 1;
  const Eigen::ArrayXd &segment_centres_m = wire.get_segment_centres_m();
  const double dz = wire.get_segment_step_m();
  const double half_length =
      0.5 * Dipole::kLengthLambda * kMedium.wavelength_m;
  const double first_half_start =
      segment_centres_m(1 + last_triangle) - 0.5 * dz;
  const double second_half_start =
      segment_centres_m(1 + last_triangle + 1) - 0.5 * dz;
  const double second_half_end = second_half_start + dz;
  return first_half_start >= -half_length - 1e-12 &&
         second_half_end <= half_length + 1e-12;
}

bool b9_rejects_non_positive_array_dimensions() {
  const emsolver::AntennaPanel invalid = make_pair_panel(kFreq, 5.0);
  emsolver::AntennaPanel panel = invalid;
  panel.num_loc_antenna_horz = 0;
  try {
    array_wire::ArrayWire array(panel, 0);
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

bool b10_degenerate_theta_grid_is_rejected() {
  // Two samples put every quadrature abscissa on a zero of sin(theta): the
  // mutual terms come out exactly zero and the radiated power negative.
  try {
    array_wire::ArrayWire array(make_pair_panel(kFreq, 5.0, 2), 0);
    array.mutual_impedance_matrix();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

bool b10_three_theta_samples_have_finite_mutual_z() {
  array_wire::ArrayWire array(make_pair_panel(kFreq, 5.0, 3), 0);
  array.mutual_impedance_matrix();
  const Complex mutual_z = array.get_mutual_impedance_matrix()(0, 1);
  return std::isfinite(mutual_z.real()) && std::isfinite(mutual_z.imag()) &&
         std::abs(mutual_z) > 0.0 && std::abs(mutual_z) < 1e6;
}

/* Self impedance of the production wire (N = Integration::kCurrentSamples).
   Reference: the N -> infinity limit of this discretization, from a
   z_inf + a/N + b/N^2 fit over N = 51..301 (see tools/self_impedance_sweep.py):
   R_rad 78.5 ohm, Im Z11 43.1 ohm. R_rad = 2 P_rad / |I_feed|^2 from the far
   field is within 1.2% at N = 35; Re(2V/I) lags it by 6-7% because the delta
   gap is one segment wide (the two must agree as N -> infinity). */
constexpr double kConvergedRadiationResistance_ohm = 78.5;
constexpr double kConvergedReactance_ohm = 43.1;
constexpr double kRadiationResistanceTol = 0.02;
constexpr double kReactanceTol = 0.015;
constexpr double kFeedResistanceLagMax = 0.08;

bool b12_self_impedance_matches_converged_values() {
  const Eigen::ArrayXd theta = Eigen::ArrayXd::LinSpaced(721, 0.0, M_PI);
  wire::WireSpec spec;
  spec.medium = &kMedium;
  spec.n_segments = mom_constants::Integration::kCurrentSamples;
  spec.theta_axis = &theta;
  spec.radius_m = Dipole::kRadiusLambda * kMedium.wavelength_m;
  spec.length_m = Dipole::kLengthLambda * kMedium.wavelength_m;
  spec.self_excitation = wire::ExcitationType::DeltaGap;
  spec.feed_voltage_v = mom_constants::Panel::kFeedVoltage_v;
  spec.far_field_distance_m = mom_constants::Panel::kFarFieldDistance_m;
  spec.frill_impedance_ohm = mom_constants::Panel::kGeneratorImpedance_ohm;
  wire::Wire wire(&spec);

  const Eigen::ArrayXcd e = wire.e_theta_near_field_from_current();
  double integral = 0.0;
  for (int t = 0; t + 1 < theta.size(); ++t) {
    integral += 0.5 * (std::norm(e(t)) * std::sin(theta(t)) +
                       std::norm(e(t + 1)) * std::sin(theta(t + 1))) *
                (theta(t + 1) - theta(t));
  }
  const double r_ff = spec.far_field_distance_m;
  const double p_rad = M_PI * r_ff * r_ff / kMedium.eta * integral;
  const double r_rad = 2.0 * p_rad / std::norm(wire.get_feed_current());
  const Complex z11 = wire.get_self_impedance();
  const double lag = (r_rad - z11.real()) / r_rad;
  MOM_LOG_INFO() << "  Z11 = " << z11.real() << " + j" << z11.imag()
                 << " ohm, R_rad = " << r_rad << " ohm, feed lag = " << lag;
  return std::abs(r_rad - kConvergedRadiationResistance_ohm) /
                 kConvergedRadiationResistance_ohm <
             kRadiationResistanceTol &&
         std::abs(z11.imag() - kConvergedReactance_ohm) /
                 kConvergedReactance_ohm <
             kReactanceTol &&
         lag > 0.0 && lag < kFeedResistanceLagMax;
}

struct TestCase {
  const char *id;
  const char *description;
  std::function<bool()> run;
};

} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  const std::vector<TestCase> tests = {
      {"B1",
       "regression: RHS varies with testing-triangle position",
       b1_rhs_depends_on_triangle_position},
      {"B2",
       "regression: RHS varies with vertical separation",
       b2_rhs_depends_on_vertical_separation},
      {"B4",
       "solve_current honors excitation_type for nonzero alpha",
       b4_mom_honors_excitation_type},
      {"B5",
       "self current scales with feed voltage",
       b5_self_current_scales_with_vin},
      {"B6",
       "self excitation type changes solution",
       b6_self_excitation_type_changes_solution},
      {"B7",
       "audit check: last triangle stays inside wire",
       b7_last_triangle_support_stays_inside_wire},
      {"B9",
       "non-positive array dimensions are rejected",
       b9_rejects_non_positive_array_dimensions},
      {"B10",
       "regression: a two-sample theta grid is rejected",
       b10_degenerate_theta_grid_is_rejected},
      {"B10b", "three theta samples yield a finite, non-zero mutual Z",
       b10_three_theta_samples_have_finite_mutual_z},
      {"B12",
       "self impedance: R_rad and Im Z11 at converged values, 2V/I lag bounded",
       b12_self_impedance_matches_converged_values},
  };

  int failures = 0;
  for (const TestCase &test : tests) {
    try {
      const bool passed = test.run();
      MOM_LOG_INFO() << test.id << " " << (passed ? "PASS" : "FAIL") << " "
                     << test.description;
      failures += passed ? 0 : 1;
    } catch (const std::exception &error) {
      MOM_LOG_INFO() << test.id << " ERROR " << test.description << ": "
                     << error.what();
      ++failures;
    }
  }
  MOM_LOG_INFO() << "summary: " << (tests.size() - failures) << "/"
                 << tests.size() << " expected-behavior tests pass";
  return failures == 0 ? 0 : 1;
}

} // namespace mom_bug_tests_ns

/*
 * mom_excitation_compare: delta-gap vs cylindrical sources, tilted dispatch,
 * coincident mutual-vs-self limit.
 */
namespace mom_excitation_compare_ns {

namespace {
using wire::Wire;
using Complex = std::complex<double>;

constexpr int kNz = 17;
constexpr double kFrequency = 3.6e9;
constexpr double kTol = 1e-10;
constexpr double kCoincidentTol = 3e-2; // relative shape residual, self vs coincident mutual

const Medium kMedium(kFrequency);
const Eigen::ArrayXd kTheta = Eigen::ArrayXd::LinSpaced(8, 0.0, M_PI);

using wire::ExcitationType;
using wire::ImpedanceMode;

Wire make_wire() {
  static wire::WireSpec spec; // wires point at it; same values every call
  spec.medium = &kMedium;
  spec.n_segments = kNz;
  spec.theta_axis = &kTheta;
  spec.radius_m = Dipole::kRadiusLambda * kMedium.wavelength_m;
  spec.length_m = Dipole::kLengthLambda * kMedium.wavelength_m;
  spec.self_excitation = ExcitationType::DeltaGap;
  spec.feed_voltage_v = 1.0;
  spec.far_field_distance_m = 10.0;
  spec.frill_impedance_ohm = 75.0;
  return Wire(&spec);
}

/* Mutual geometry shared by every right-hand side and solve below. */
constexpr double kRadialDistance_m = 0.12;
constexpr double kAxialOffset_m = 0.08;

Eigen::VectorXcd rhs_for(Wire &wire, ExcitationType excitation_type,
                         double alpha, Complex I10 = Complex(1.0, 0.0)) {
  Eigen::VectorXcd rhs(kNz - 1);
  rhs.setZero();
  wire.right_hand_side(rhs,
                       excitation_type,
                       I10,
                       kRadialDistance_m,
                       kAxialOffset_m,
                       alpha);
  return rhs;
}

bool close(const Eigen::VectorXcd &lhs, const Eigen::VectorXcd &rhs) {
  return (lhs - rhs).norm() <=
         kTol * std::max(1.0, std::max(lhs.norm(), rhs.norm()));
}

bool has_nonzero(const Eigen::VectorXcd &value) { return value.norm() > kTol; }

bool test_sources_are_distinct() {
  Wire wire = make_wire();
  const Eigen::VectorXcd delta_gap =
      rhs_for(wire, ExcitationType::DeltaGap, 0.35);
  const Eigen::VectorXcd cylindrical =
      rhs_for(wire, ExcitationType::PlaneWave, 0.35);

  const bool distinct = !close(delta_gap, cylindrical);
  const bool delta_gap_local =
      delta_gap.size() > 0 && has_nonzero(delta_gap) && cylindrical.size() > 0;
  return distinct && delta_gap_local;
}

bool test_self_selector_is_not_mutual_selector() {
  Wire wire = make_wire();
  const Eigen::VectorXcd self_source =
      rhs_for(wire, ExcitationType::DeltaGap, 0.0);
  const Eigen::VectorXcd mutual_source =
      rhs_for(wire, ExcitationType::PlaneWave, 0.0);
  return !close(self_source, mutual_source);
}

Eigen::VectorXcd solve_with(Wire &wire, double alpha,
                            ExcitationType excitation_type) {
  Eigen::MatrixXcd coefficients;
  const Complex source_current(1.0, 0.0);
  Complex impedance;
  Eigen::VectorXcd current(kNz - 1);
  current.setZero();
  wire.solve_current(impedance,
                     coefficients,
                     kRadialDistance_m,
                     kAxialOffset_m,
                     alpha,
                     excitation_type,
                     ImpedanceMode::Mutual,
                     source_current);
  return coefficients;
}

/* Relative shape residual after fitting one complex scale, independent of
   the excitation's absolute level. */
double normalized_residual(const Eigen::VectorXcd &reference,
                           const Eigen::VectorXcd &candidate) {
  const Complex scale = reference.dot(candidate) / reference.dot(reference);
  return (candidate - scale * reference).norm() / candidate.norm();
}

bool test_coincident_mutual_matches_self_limit() {
  const double radius = Dipole::kRadiusLambda * (Physics::kSpeedOfLight / kFrequency);
  const Complex source_current(1.0, 0.0);
  Wire wire = make_wire();
  Eigen::MatrixXcd self_coefficients;
  Eigen::MatrixXcd mutual_coefficients;
  Complex self_impedance;
  Complex mutual_impedance;

  const double axial_offset_m = 0.0;
  const double tilt_rad = 0.0;
  wire.solve_current(self_impedance,
                     self_coefficients,
                     radius,
                     axial_offset_m,
                     tilt_rad,
                     ExcitationType::DeltaGap,
                     ImpedanceMode::Mutual,
                     source_current);
  wire.solve_current(mutual_impedance,
                     mutual_coefficients,
                     radius,
                     axial_offset_m,
                     tilt_rad,
                     ExcitationType::PlaneWave,
                     ImpedanceMode::Mutual,
                     source_current);

  const double residual = normalized_residual(self_coefficients.col(0),
                                              mutual_coefficients.col(0));
  MOM_LOG_INFO() << "coincident normalized residual: " << residual;
  return residual <= kCoincidentTol;
}

/* Guards faa32f8: tilted branch no longer hardcodes PlaneWave excitation. */
bool test_tilted_mutual_path_honors_excitation_type() {
  Wire wire = make_wire();
  const Eigen::VectorXcd requested_zero =
      solve_with(wire, 0.35, ExcitationType::DeltaGap);
  const Eigen::VectorXcd requested_three =
      solve_with(wire, 0.35, ExcitationType::PlaneWave);
  return !close(requested_zero, requested_three);
}

} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  struct Test {
    const char *name;
    bool (*run)();
  };

  const Test tests[] = {
      {"type 0 and type 3 build distinct source vectors",
       test_sources_are_distinct},
      {"self selector type 0 differs from mutual selector type 3",
       test_self_selector_is_not_mutual_selector},
      {"tilted mutual dispatch honors requested excitation type",
       test_tilted_mutual_path_honors_excitation_type},
      {"coincident mutual excitation approaches self excitation",
       test_coincident_mutual_matches_self_limit},
  };

  int failures = 0;
  for (const Test &test : tests) {
    const bool passed = test.run();
    MOM_LOG_INFO() << (passed ? "PASS " : "FAIL ") << test.name;
    failures += passed ? 0 : 1;
  }

  MOM_LOG_INFO() << "summary: " << (sizeof(tests) / sizeof(tests[0]) - failures)
                 << "/" << sizeof(tests) / sizeof(tests[0]) << " passed";
  return failures == 0 ? 0 : 1;
}

} // namespace mom_excitation_compare_ns

/*
 * eep_geometry: the element geometry the EEP phase table uses. The array
 * factor must place each element at a rigid rotation, by its own
 * polarization's roll, of the centre place_wires() gave it. The shipped code
 * rotated the two lattice pitches and the two element indices separately and
 * multiplied the results, which is not a rotation of anything: a square
 * lattice at 45 degrees collapsed onto a line.
 */
namespace eep_geometry_ns {

namespace {

constexpr double kFreqHz = 3.0e9;
constexpr int kGrid = 4;
constexpr double kPitchLambda = 0.55;
// Rotation must be reproduced exactly; this only absorbs the trig round-off.
constexpr double kRotationTol_m = 1e-12;

emsolver::AntennaPanel make_panel(double roll_first_deg, double roll_second_deg,
                                  bool dual) {
  const double wavelength_cm = 299792458.0 / kFreqHz * 100.0;
  emsolver::AntennaPanel panel;
  panel.frequencies = {static_cast<float>(kFreqHz)};
  panel.reference_freq = kFreqHz;
  panel.thetas.resize(19);
  for (int i = 0; i < 19; ++i)
    panel.thetas[i] = static_cast<float>(M_PI * i / 18.0);
  panel.phis.resize(19);
  for (int i = 0; i < 19; ++i)
    panel.phis[i] = static_cast<float>(2 * M_PI * i / 18.0);
  panel.num_loc_antenna_horz = kGrid;
  panel.num_loc_antenna_vert = kGrid;
  panel.antenna_spacing_horz = kPitchLambda * wavelength_cm;
  panel.antenna_spacing_vert = kPitchLambda * wavelength_cm;
  panel.antenna_roll_angle_first_polz = roll_first_deg * M_PI / 180.0;
  panel.antenna_roll_angle_second_polz = roll_second_deg * M_PI / 180.0;
  panel.dual_polarized = dual;
  return panel;
}

/* A square lattice at 45 degrees is the sharpest check: the old code computed
   |D cos45 - H sin45|, exactly zero when D == H, so all 16 elements landed on
   y = 0 and only 7 distinct positions survived. */
bool distinct_positions_at_45_deg() {
  array_wire::ArrayWire array(make_panel(45.0, 90.0, false), 0);
  const std::vector<double> positions = array.local_element_positions_m();
  std::set<std::pair<long long, long long>> unique_positions;
  for (int i = 0; i < kGrid * kGrid; ++i) {
    unique_positions.insert({llround(positions[2 * i] * 1e12),
                             llround(positions[2 * i + 1] * 1e12)});
  }
  if (unique_positions.size() != static_cast<size_t>(kGrid * kGrid)) {
    MOM_LOG_ERROR() << "  45 deg square lattice has "
                    << unique_positions.size() << " distinct element positions,"
                    << " expected " << kGrid * kGrid;
    return false;
  }
  return true;
}

// Every element, every roll: a rigid rotation of the placed centre.
bool positions_are_a_rigid_rotation() {
  bool ok = true;
  for (const double roll_deg : {0.0, 30.0, 45.0, 90.0}) {
    array_wire::ArrayWire array(make_panel(roll_deg, 90.0, false), 0);
    const std::vector<double> positions = array.local_element_positions_m();
    const double c = cos(roll_deg * M_PI / 180.0);
    const double s = sin(roll_deg * M_PI / 180.0);
    for (int i = 0; i < kGrid * kGrid; ++i) {
      // Placed centres, relative to element 0 to cancel the panel origin.
      const std::vector<double> placed = array.get_displacement(0, i);
      const double expected_y = placed[1] * c + placed[2] * s;
      const double expected_z = -placed[1] * s + placed[2] * c;
      const double got_y = positions[2 * i] - positions[0];
      const double got_z = positions[2 * i + 1] - positions[1];
      if (std::abs(got_y - expected_y) > kRotationTol_m ||
          std::abs(got_z - expected_z) > kRotationTol_m) {
        MOM_LOG_ERROR() << "  roll " << roll_deg << " deg, element " << i
                        << ": expected (" << expected_y << ", " << expected_z
                        << ") m, got (" << got_y << ", " << got_z << ") m";
        ok = false;
      }
    }
  }
  return ok;
}

/* Roll 0 is the case the old code got right; pin it so any future change is
   caught. The lattice is centred, so the four columns sit at -1.5, -0.5, +0.5
   and +1.5 pitches. The pitch is the segment-quantised one (geometry source A
   in ArrayWire::local_element_positions_m) -- if that switch is moved to B,
   these numbers become the raw 0.55 lambda instead. */
bool roll_zero_positions_are_pinned() {
  array_wire::ArrayWire array(make_panel(0.0, 90.0, false), 0);
  const std::vector<double> positions = array.local_element_positions_m();
  const double pitch_m = positions[2 * 1] - positions[2 * 0]; // adjacent cols
  const double wavelength_m = 299792458.0 / kFreqHz;
  const double pitch_lambda = pitch_m / wavelength_m;
  // The requested 0.55 lambda, exactly. This read 0.5511811023622047 while
  // spacing was rounded up to a whole segment step.
  constexpr double kExpectedPitchLambda = 0.55;
  if (std::abs(pitch_lambda - kExpectedPitchLambda) > 1e-12) {
    MOM_LOG_ERROR() << "  roll 0 column pitch " << pitch_lambda
                    << " lambda, expected " << kExpectedPitchLambda;
    return false;
  }
  bool ok = true;
  for (int i = 0; i < kGrid * kGrid; ++i) {
    const int row = i / kGrid, col = i % kGrid;
    const double expected_y = (col - (kGrid - 1) / 2.0) * pitch_m;
    const double expected_z = (row - (kGrid - 1) / 2.0) * pitch_m;
    if (std::abs(positions[2 * i] - expected_y) > kRotationTol_m ||
        std::abs(positions[2 * i + 1] - expected_z) > kRotationTol_m) {
      MOM_LOG_ERROR() << "  roll 0, element " << i << ": expected ("
                      << expected_y << ", " << expected_z << ") m, got ("
                      << positions[2 * i] << ", " << positions[2 * i + 1]
                      << ") m";
      ok = false;
    }
  }
  return ok;
}

/* Dual-pol: the two blocks carry different rolls, so they sit in different
   local frames. With rolls 0 and 90 the second block's y is the first's z. */
bool dual_pol_blocks_use_their_own_roll() {
  array_wire::ArrayWire array(make_panel(0.0, 90.0, true), 0);
  const std::vector<double> positions = array.local_element_positions_m();
  const int per_pol = kGrid * kGrid;
  bool ok = true;
  for (int i = 0; i < per_pol; ++i) {
    // rotate_plane(y, z, 90 deg): y' = z, z' = -y.
    const double first_y = positions[2 * i], first_z = positions[2 * i + 1];
    const double second_y = positions[2 * (i + per_pol)];
    const double second_z = positions[2 * (i + per_pol) + 1];
    if (std::abs(second_y - first_z) > kRotationTol_m ||
        std::abs(second_z + first_y) > kRotationTol_m) {
      MOM_LOG_ERROR() << "  dual-pol element " << i << ": pol1 (" << first_y
                      << ", " << first_z << ") m, pol2 (" << second_y << ", "
                      << second_z << ") m; pol2 should be pol1 rotated 90 deg";
      ok = false;
    }
  }
  return ok;
}

struct Check {
  const char *id;
  const char *description;
  bool (*run)();
};

} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  const Check checks[] = {
      {"G1", "45 deg square lattice keeps 16 distinct element positions",
       distinct_positions_at_45_deg},
      {"G2", "phase-table geometry is a rigid rotation of the placed centre",
       positions_are_a_rigid_rotation},
      {"G3", "roll 0 element positions match pinned values",
       roll_zero_positions_are_pinned},
      {"G4", "dual-pol blocks rotate by their own roll",
       dual_pol_blocks_use_their_own_roll},
  };
  int failures = 0;
  for (const Check &check : checks) {
    const bool passed = check.run();
    MOM_LOG_INFO() << check.id << " " << (passed ? "PASS" : "FAIL") << " "
                   << check.description;
    failures += passed ? 0 : 1;
  }
  const int total = static_cast<int>(sizeof(checks) / sizeof(checks[0]));
  MOM_LOG_INFO() << "summary: " << (total - failures) << "/" << total
                 << " passed";
  return failures == 0 ? 0 : 1;
}

} // namespace eep_geometry_ns

/*
 * mom_dimension_validation: array dimension and wire-overlap validation.
 */
namespace mom_dimension_validation_ns {

namespace {

emsolver::AntennaPanel make_panel(const int num_horz, const int num_vert) {
  emsolver::AntennaPanel panel;
  panel.frequencies = {3.6e9f};
  panel.reference_freq = 3.6e9;
  // Three samples: a two-sample grid puts every quadrature abscissa on a zero
  // of sin(theta) and is refused by the solver.
  panel.thetas = {0.0f, 1.57079632679489661923f, 3.14159265358979323846f};
  panel.phis = {0.0f, 1.57079632679489661923f};
  panel.num_loc_antenna_horz = num_horz;
  panel.num_loc_antenna_vert = num_vert;
  panel.antenna_spacing_horz = 5.0;
  panel.antenna_spacing_vert = 5.0;
  panel.dual_polarized = false;
  return panel;
}

bool rejects_invalid_dimensions(const int num_horz, const int num_vert) {
  try {
    array_wire::ArrayWire array(make_panel(num_horz, num_vert), 0);
  } catch (const std::invalid_argument &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

bool rejects_overlapping_vertical_wires() {
  emsolver::AntennaPanel panel = make_panel(1, 2);
  const double wavelength_cm = 299792458.0 / 3.6e9 * 100.0;
  panel.antenna_spacing_vert = 0.3 * wavelength_cm;
  try {
    static_cast<void>(emsolver::compute_mutual_coupling_patterns_cpu(panel));
  } catch (const std::invalid_argument &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

bool accepts_touching_vertical_wires() {
  emsolver::AntennaPanel panel = make_panel(1, 2);
  const double wavelength_cm = 299792458.0 / 3.6e9 * 100.0;
  panel.antenna_spacing_vert = 0.5 * wavelength_cm;
  try {
    array_wire::ArrayWire solver(panel, 0);
    solver.mutual_impedance_matrix();
  } catch (...) {
    return false;
  }
  return true;
}

bool rejects_overlapping_horizontal_wires() {
  emsolver::AntennaPanel panel = make_panel(2, 1);
  const double wavelength_cm = 299792458.0 / 3.6e9 * 100.0;
  panel.dual_polarized = true;
  panel.antenna_roll_angle_first_polz = 0.0;
  panel.antenna_roll_angle_second_polz = M_PI_2;
  panel.antenna_spacing_horz = 0.3 * wavelength_cm;
  try {
    static_cast<void>(emsolver::compute_mutual_coupling_patterns_cpu(panel));
  } catch (const std::invalid_argument &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  const bool zero_rejected = rejects_invalid_dimensions(0, 1);
  if (!zero_rejected) {
    MOM_LOG_ERROR() << "FAIL invalid array dimensions were accepted";
    return 1;
  }
  MOM_LOG_INFO() << "PASS invalid array dimensions are rejected";

  const bool overlap_rejected = rejects_overlapping_vertical_wires();
  if (!overlap_rejected) {
    MOM_LOG_ERROR() << "FAIL overlapping vertical wires were accepted";
    return 1;
  }
  MOM_LOG_INFO() << "PASS overlapping vertical wires are rejected";

  const bool contact_accepted = accepts_touching_vertical_wires();
  if (!contact_accepted) {
    MOM_LOG_ERROR() << "FAIL touching vertical wires were rejected";
    return 1;
  }
  MOM_LOG_INFO() << "PASS touching vertical wires are accepted";

  const bool horizontal_overlap_rejected =
      rejects_overlapping_horizontal_wires();
  if (!horizontal_overlap_rejected) {
    MOM_LOG_ERROR() << "FAIL overlapping horizontal wires were accepted";
    return 1;
  }
  MOM_LOG_INFO() << "PASS overlapping horizontal wires are rejected";
  return 0;
}

} // namespace mom_dimension_validation_ns

/*
 * unquantised_spacing: element spacing used to be rounded up to a whole MoM
 * segment step. That biased every panel outwards by up to one step while the
 * exported CSV still reported the requested value, and a request a hair above
 * a step multiple jumped a whole step. The rounding was removed after an audit
 * showed it protected nothing.
 *
 * The risk in removing it is the opposite one: the rounding aligned the two
 * wires' segment grids, and without it a caller can land a pitch anywhere,
 * including just off a multiple, on a sub-step fraction, or on the awkward
 * values the old ceil() used to swallow. If any of that ever excites a
 * singularity in the kernel it will show up here first.
 *
 * Q1 elements sit exactly where the caller asked, no outward bias.
 * Q2 the mutual impedance is smooth as the pitch crosses a step boundary.
 * Q3 finite and passive across a fine pitch sweep, multiples or not.
 */
namespace unquantised_spacing_ns {

namespace {

constexpr double kFreq = 3.6e9;
constexpr double kWavelengthCm = 100.0 * Physics::kSpeedOfLight / kFreq;

emsolver::AntennaPanel pair_panel(double pitch_lambda) {
  emsolver::AntennaPanel panel;
  panel.frequencies = {static_cast<float>(kFreq)};
  panel.reference_freq = kFreq;
  panel.thetas.resize(19);
  for (int i = 0; i < 19; ++i)
    panel.thetas[i] = static_cast<float>(M_PI * i / 18.0);
  panel.phis.resize(19);
  for (int i = 0; i < 19; ++i)
    panel.phis[i] = static_cast<float>(2.0 * M_PI * i / 18.0);
  panel.num_loc_antenna_horz = 2;
  panel.num_loc_antenna_vert = 1;
  panel.antenna_spacing_horz = pitch_lambda * kWavelengthCm;
  panel.antenna_spacing_vert = 0.6 * kWavelengthCm;
  panel.antenna_roll_angle_first_polz = 0.0;
  panel.antenna_roll_angle_second_polz = M_PI_2;
  panel.dual_polarized = false;
  return panel;
}

// Q1: realized pitch equals the requested pitch, to the last bit that a
// centimetre-to-metre conversion can carry.
bool q1_placement_is_exact() {
  const double wavelength_m = Physics::kSpeedOfLight / kFreq;
  // Deliberately awkward: fractions of a segment step at the shipped sample
  // count, values just above a step multiple, and round numbers.
  for (const double pitch : {0.5, 0.500001, 0.507, 0.55, 0.6004, 0.75, 1.0}) {
    array_wire::ArrayWire array(pair_panel(pitch), 0);
    const double realized =
        array.get_displacement(0, 1)[1] / wavelength_m;
    if (std::abs(realized - pitch) > 1e-9) {
      MOM_LOG_ERROR() << "  Q1 requested " << pitch << " lambda, realized "
                      << realized << " lambda";
      return false;
    }
  }
  return true;
}

// Q2: no discontinuity where a segment boundary used to be. The old ceil()
// snapped a whole interval onto one value; if anything in the kernel is
// sensitive to landing off-grid, the curve breaks here.
bool q2_smooth_across_a_step_boundary() {
  const int samples = 41;
  const double step_lambda =
      0.5 / static_cast<double>(mom_constants::Integration::kCurrentSamples);
  // Sweep a full step either side of an exact multiple of the old grid.
  const double centre = 70.0 * step_lambda;
  std::vector<double> magnitude;
  magnitude.reserve(samples);
  for (int i = 0; i < samples; ++i) {
    const double pitch =
        centre + step_lambda * (2.0 * i / (samples - 1.0) - 1.0);
    array_wire::ArrayWire array(pair_panel(pitch), 0);
    magnitude.push_back(std::abs(array.mutual_impedance_pair(0, 1)));
  }
  // Second difference: a jump or a spike dwarfs the smooth curvature.
  double worst = 0.0;
  for (size_t i = 1; i + 1 < magnitude.size(); ++i) {
    worst = std::max(worst, std::abs(magnitude[i + 1] - 2.0 * magnitude[i] +
                                     magnitude[i - 1]));
  }
  if (worst > 1e-2) {
    MOM_LOG_ERROR() << "  Q2 worst second difference " << worst
                    << " ohm across the old step boundary";
    return false;
  }
  return true;
}

// Q3: finite and passive across a fine sweep, on and off the old grid.
bool q3_finite_and_passive_across_the_sweep() {
  for (int i = 0; i <= 60; ++i) {
    const double pitch = 0.05 + 0.025 * i; // 0.05 .. 1.55 lambda
    array_wire::ArrayWire array(pair_panel(pitch), 0);
    array.mutual_impedance_matrix();
    const Eigen::MatrixXcd z = array.get_mutual_impedance_matrix();
    for (int k = 0; k < z.size(); ++k) {
      if (!std::isfinite(z.data()[k].real()) ||
          !std::isfinite(z.data()[k].imag())) {
        MOM_LOG_ERROR() << "  Q3 non-finite Z at pitch " << pitch;
        return false;
      }
    }
    const Eigen::MatrixXd resistance = (0.5 * (z + z.adjoint())).real();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(resistance);
    if (solver.eigenvalues().minCoeff() <= 0.0) {
      MOM_LOG_ERROR() << "  Q3 non-passive at pitch " << pitch
                      << ", min eigenvalue " << solver.eigenvalues().minCoeff();
      return false;
    }
  }
  return true;
}

} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  struct Case {
    const char *id;
    const char *description;
    bool (*run)();
  };
  const Case cases[] = {
      {"Q1", "elements sit exactly where the caller asked",
       q1_placement_is_exact},
      {"Q2", "mutual Z is smooth across an old segment boundary",
       q2_smooth_across_a_step_boundary},
      {"Q3", "finite and passive across a fine pitch sweep",
       q3_finite_and_passive_across_the_sweep},
  };
  int failures = 0;
  for (const Case &item : cases) {
    const bool passed = item.run();
    MOM_LOG_INFO() << item.id << (passed ? " PASS " : " FAIL ")
                   << item.description;
    failures += passed ? 0 : 1;
  }
  MOM_LOG_INFO() << "summary: " << (3 - failures) << "/3 passed";
  return failures == 0 ? 0 : 1;
}

} // namespace unquantised_spacing_ns

/*
 * mom_size_stress: 16x16 single, 8x4 dual, pair independence from panel size.
 */
namespace mom_size_stress_ns {

namespace {
using emsolver::AntennaPanel;
using emsolver::AntennaPattern;

AntennaPanel make_panel(int horizontal, int vertical, bool dual) {
  emsolver::AntennaPanel panel;
  panel.panel_name = "size-stress";
  panel.frequencies = {3.6e9f};
  panel.thetas = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
  panel.phis = {0.0f, 1.0f, 2.0f, 3.0f};
  panel.dual_polarized = dual;
  panel.antenna_roll_angle_first_polz = 0.0;
  panel.antenna_roll_angle_second_polz = M_PI_2;
  panel.num_loc_antenna_horz = horizontal;
  panel.num_loc_antenna_vert = vertical;
  panel.antenna_spacing_horz = 5.0;
  panel.antenna_spacing_vert = 5.0;
  return panel;
}

bool finite_matrix(const Eigen::MatrixXcd &matrix) {
  for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
    for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
      if (!std::isfinite(matrix(row, col).real()) ||
          !std::isfinite(matrix(row, col).imag())) {
        return false;
      }
    }
  }
  return true;
}

/* Verifies Toeplitz replication indexing, not physical symmetry. */
bool toeplitz_replication_is_symmetric(const Eigen::MatrixXcd &matrix) {
  const double scale = std::max(1.0, matrix.norm());
  return (matrix - matrix.transpose()).norm() <= 1e-10 * scale;
}

bool same_impedance(std::complex<double> lhs, std::complex<double> rhs) {
  return std::abs(lhs - rhs) <=
         1e-10 * std::max(1.0, std::max(std::abs(lhs), std::abs(rhs)));
}

bool finite_patterns(const std::vector<AntennaPattern> &patterns,
                     std::size_t expected_elements,
                     std::size_t expected_angles) {
  if (patterns.size() != expected_elements) {
    return false;
  }
  for (const AntennaPattern &pattern : patterns) {
    if (pattern.ampls_theta.size() != 1 || pattern.ampls_phi.size() != 1 ||
        pattern.ampls_theta[0].size() != expected_angles ||
        pattern.ampls_phi[0].size() != expected_angles) {
      return false;
    }
    for (const std::complex<float> value : pattern.ampls_theta[0]) {
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        return false;
      }
    }
  }
  return true;
}

bool test_large_single_panel() {
  array_wire::ArrayWire large(make_panel(16, 16, false), 9);
  large.mutual_impedance_matrix();
  const Eigen::MatrixXcd impedance = large.get_mutual_impedance_matrix();
  if (impedance.rows() != 256 || impedance.cols() != 256 ||
      !finite_matrix(impedance) ||
      !toeplitz_replication_is_symmetric(impedance)) {
    return false;
  }

  large.embedded_element_patterns();
  return finite_patterns(large.get_antenna_patterns(), 256, 20);
}

bool test_pair_is_independent_of_panel_size() {
  array_wire::ArrayWire small(make_panel(2, 1, false), 9);
  array_wire::ArrayWire large(make_panel(16, 16, false), 9);
  small.mutual_impedance_matrix();
  large.mutual_impedance_matrix();
  return same_impedance(small.get_mutual_impedance_matrix()(0, 1),
                        large.get_mutual_impedance_matrix()(0, 1));
}

/* Sweep the panel knobs a user can turn and demand a meaningful EEP set from
   every combination: right element count, finite values, non-zero radiated
   power per element, a reciprocal impedance matrix, and a peak that does not
   collapse. Catches shape-dependent breakage the fixed-panel tests miss. */
struct SweepCase {
  int horizontal;
  int vertical;
  bool dual;
  double spacing_horz_cm;
  double spacing_vert_cm;
  double frequency_hz;
};

AntennaPanel make_sweep_panel(const SweepCase &c) {
  AntennaPanel panel = make_panel(c.horizontal, c.vertical, c.dual);
  panel.panel_name = "config-sweep";
  panel.frequencies = {static_cast<float>(c.frequency_hz)};
  panel.reference_freq = c.frequency_hz;
  panel.thetas.resize(19);
  for (int i = 0; i < 19; ++i)
    panel.thetas[i] = static_cast<float>(M_PI * i / 18.0);
  panel.phis.resize(12);
  for (int i = 0; i < 12; ++i)
    panel.phis[i] = static_cast<float>(2.0 * M_PI * i / 11.0);
  panel.antenna_spacing_horz = c.spacing_horz_cm;
  panel.antenna_spacing_vert = c.spacing_vert_cm;
  return panel;
}

bool matrix_is_reciprocal(const Eigen::MatrixXcd &z) {
  const double scale = std::max(1.0, z.cwiseAbs().maxCoeff());
  for (Eigen::Index r = 0; r < z.rows(); ++r)
    for (Eigen::Index c = r + 1; c < z.cols(); ++c)
      if (std::abs(z(r, c) - z(c, r)) > 1e-9 * scale)
        return false;
  return true;
}

bool patterns_carry_power(const std::vector<AntennaPattern> &patterns) {
  for (const AntennaPattern &pattern : patterns) {
    double peak = 0.0;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < pattern.ampls_theta[0].size(); ++i) {
      const double t = std::norm(pattern.ampls_theta[0][i]);
      const double p = std::norm(pattern.ampls_phi[0][i]);
      sum_sq += t + p;
      peak = std::max(peak, std::sqrt(t + p));
    }
    if (!(peak > 1e-6) || !(sum_sq > 1e-12))
      return false;
  }
  return true;
}

/* Passivity: a reciprocal lossless network has a positive semi-definite
   resistance matrix. Catches sign and coupling errors that a CPU-vs-GPU
   comparison cannot see, because both paths would share them. */
bool resistance_is_positive_semidefinite(const Eigen::MatrixXcd &z) {
  const Eigen::MatrixXd r = (0.5 * (z + z.adjoint())).real();
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(r);
  if (solver.info() != Eigen::Success)
    return false;
  const double scale = std::max(1.0, r.cwiseAbs().maxCoeff());
  return solver.eigenvalues().minCoeff() > -1e-9 * scale;
}

/* An isolated element has nothing to couple to. */
bool test_single_element_panel_is_uncoupled() {
  AntennaPanel panel = make_sweep_panel({1, 1, false, 5.0, 5.0, 3.6e9});
  array_wire::ArrayWire array(panel, 0);
  array.mutual_impedance_matrix();
  const Eigen::MatrixXcd z = array.get_mutual_impedance_matrix();
  array.embedded_element_patterns();
  const std::vector<AntennaPattern> patterns = array.get_antenna_patterns();
  return z.rows() == 1 && z.cols() == 1 && finite_matrix(z) &&
         std::abs(z(0, 0)) > 1.0 &&
         finite_patterns(patterns, 1, panel.thetas.size() * panel.phis.size());
}

/* Coupling weakens as the elements move apart; the diagonal does not move,
   it is the element's own self impedance. */
bool test_coupling_decays_with_separation() {
  double previous = std::numeric_limits<double>::infinity();
  std::complex<double> self_impedance;
  bool first = true;
  for (const double spacing_cm : {6.0, 9.0, 15.0, 30.0}) {
    array_wire::ArrayWire array(
        make_sweep_panel({2, 1, false, spacing_cm, 5.0, 3.6e9}), 0);
    array.mutual_impedance_matrix();
    const Eigen::MatrixXcd z = array.get_mutual_impedance_matrix();
    const double coupling = std::abs(z(0, 1));
    if (!(coupling < previous))
      return false;
    previous = coupling;
    if (first) {
      self_impedance = z(0, 0);
      first = false;
    } else if (std::abs(z(0, 0) - self_impedance) >
               1e-9 * std::abs(self_impedance)) {
      return false;
    }
  }
  return true;
}

/* Every malformed panel a caller can hand the public API must be rejected
   with a message, never abort and never return silent garbage. */
bool test_malformed_panels_are_rejected() {
  const double nan_value = std::numeric_limits<double>::quiet_NaN();
  const double inf_value = std::numeric_limits<double>::infinity();
  struct Case {
    const char *name;
    void (*corrupt)(AntennaPanel &);
  };
  static double s_nan = nan_value;
  static double s_inf = inf_value;
  const Case cases[] = {
      {"empty frequencies", [](AntennaPanel &p) { p.frequencies.clear(); }},
      {"zero frequency", [](AntennaPanel &p) { p.frequencies = {0.0f}; }},
      {"negative frequency",
       [](AntennaPanel &p) { p.frequencies = {-3.6e9f}; }},
      {"NaN frequency",
       [](AntennaPanel &p) { p.frequencies = {static_cast<float>(s_nan)}; }},
      {"infinite frequency",
       [](AntennaPanel &p) { p.frequencies = {static_cast<float>(s_inf)}; }},
      {"NaN in thetas",
       [](AntennaPanel &p) { p.thetas[1] = static_cast<float>(s_nan); }},
      {"NaN in phis",
       [](AntennaPanel &p) { p.phis[1] = static_cast<float>(s_nan); }},
      {"one theta sample", [](AntennaPanel &p) { p.thetas.resize(1); }},
      {"one phi sample", [](AntennaPanel &p) { p.phis.resize(1); }},
      {"non-uniform thetas", [](AntennaPanel &p) { p.thetas[1] *= 0.5f; }},
      {"zero horizontal elements",
       [](AntennaPanel &p) { p.num_loc_antenna_horz = 0; }},
      {"negative vertical elements",
       [](AntennaPanel &p) { p.num_loc_antenna_vert = -2; }},
      {"dual-pol rolls 6 degrees apart",
       [](AntennaPanel &p) {
         p.dual_polarized = true;
         p.antenna_roll_angle_second_polz = 0.1;
       }},
      {"interpenetrating wires",
       [](AntennaPanel &p) { p.antenna_spacing_vert = 1.0; }},
      {"frequency below the supported band",
       [](AntennaPanel &p) { p.frequencies = {0.4e9f}; }},
      {"frequency above the supported band",
       [](AntennaPanel &p) { p.frequencies = {6.1e9f}; }},
  };
  int failures = 0;
  for (const Case &c : cases) {
    AntennaPanel panel = make_sweep_panel({2, 2, false, 5.0, 5.0, 3.6e9});
    c.corrupt(panel);
    bool rejected = false;
    try {
      array_wire::ArrayWire array(panel, 0);
      array.mutual_impedance_matrix();
      array.embedded_element_patterns();
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected) {
      MOM_LOG_ERROR() << "  malformed panel accepted: " << c.name;
      ++failures;
    }
  }
  return failures == 0;
}

bool test_panel_configuration_sweep() {
  const SweepCase cases[] = {
      // shape, at a spacing legal for every one of them
      {2, 2, false, 5.0, 5.0, 3.6e9},   {3, 2, false, 5.0, 5.0, 3.6e9},
      {2, 4, false, 5.0, 5.0, 3.6e9},   {4, 3, false, 5.0, 5.0, 3.6e9},
      {1, 1, false, 5.0, 5.0, 3.6e9},   {1, 5, false, 5.0, 5.0, 3.6e9},
      {5, 1, false, 5.0, 5.0, 3.6e9},   {2, 2, true, 5.0, 5.0, 3.6e9},
      {3, 2, true, 5.0, 5.0, 3.6e9},    {2, 4, true, 5.0, 5.0, 3.6e9},
      // spacing: dense, sparse, and asymmetric between the two axes
      {2, 2, false, 2.5, 5.0, 3.6e9},   {2, 2, false, 12.0, 12.0, 3.6e9},
      {2, 2, false, 2.5, 12.0, 3.6e9},  {2, 2, true, 3.0, 9.0, 3.6e9},
      {4, 1, false, 1.5, 5.0, 3.6e9},   // dense horizontal, single row
      // dual pol: the second polarization lies along y, so a tight horizontal
      // pitch is collinear for it and must be rejected
      {2, 2, true, 3.0, 9.0, 3.6e9},    {2, 1, true, 2.0, 5.0, 3.6e9},
      // wavelength: same lattices at the band edges
      {2, 2, false, 5.0, 5.0, 6.0e9},   {3, 2, true, 5.0, 5.0, 6.0e9},
      {2, 4, false, 2.5, 12.0, 6.0e9},  {2, 2, false, 5.0, 20.0, 1.0e9},
      {4, 1, false, 5.0, 5.0, 1.0e9},   // single row: any horizontal spacing
      // vertically too tight for the wire length: must be rejected, not NaN
      {2, 2, false, 5.0, 2.5, 3.6e9},   {2, 2, false, 5.0, 5.0, 1.0e9},
      {1, 2, true, 5.0, 3.0, 3.6e9},
  };
  int failures = 0;
  for (const SweepCase &c : cases) {
    const AntennaPanel panel = make_sweep_panel(c);
    const int elements = c.horizontal * c.vertical * (c.dual ? 2 : 1);
    /* Collinear pairs must be separated by more than the wire length;
       broadside pairs are legal at any spacing. First-polarization wires lie
       along z, so a vertical stack is their collinear direction. Second-
       polarization wires are rolled 90 deg and lie along y, so a horizontal
       stack is theirs. */
    const double wavelength_cm =
        1e2 * mom_constants::Physics::kSpeedOfLight / c.frequency_hz;
    const double min_collinear_cm =
        mom_constants::Dipole::kLengthLambda * wavelength_cm;
    const bool vertical_ok =
        c.vertical == 1 || c.spacing_vert_cm > min_collinear_cm;
    const bool horizontal_ok =
        !c.dual || c.horizontal == 1 || c.spacing_horz_cm > min_collinear_cm;
    const bool expect_legal = vertical_ok && horizontal_ok;
    std::string rejection;
    bool ok = false;
    try {
      array_wire::ArrayWire array(panel, 0);
      if (c.dual)
        array.mutual_impedance_matrix_dual_pol();
      else
        array.mutual_impedance_matrix();
      const Eigen::MatrixXcd z = array.get_mutual_impedance_matrix();
      array.embedded_element_patterns();
      const std::vector<AntennaPattern> patterns = array.get_antenna_patterns();
      ok = expect_legal && z.rows() == elements && z.cols() == elements &&
           finite_matrix(z) && matrix_is_reciprocal(z) &&
           finite_patterns(patterns, static_cast<std::size_t>(elements),
                           panel.thetas.size() * panel.phis.size()) &&
           patterns_carry_power(patterns) &&
           resistance_is_positive_semidefinite(z);
    } catch (const std::invalid_argument &e) {
      rejection = e.what();
      ok = !expect_legal;
    }
    if (!ok) {
      MOM_LOG_ERROR() << "  config sweep failed: " << c.horizontal << "x"
                      << c.vertical << (c.dual ? " dual" : " single")
                      << " spacing " << c.spacing_horz_cm << "x"
                      << c.spacing_vert_cm << " cm at "
                      << c.frequency_hz / 1e9 << " GHz, expected "
                      << (expect_legal ? "a valid panel" : "a rejection")
                      << (rejection.empty() ? "" : ", got: " + rejection);
      ++failures;
    }
  }
  return failures == 0;
}

bool test_large_dual_panel() {
  array_wire::ArrayWire array(make_panel(8, 4, true), 9);
  array.mutual_impedance_matrix_dual_pol();
  const Eigen::MatrixXcd impedance = array.get_mutual_impedance_matrix();
  return impedance.rows() == 64 && impedance.cols() == 64 &&
         finite_matrix(impedance) &&
         toeplitz_replication_is_symmetric(impedance);
}
} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  struct Test {
    const char *name;
    bool (*run)();
  };
  const Test tests[] = {
      {"16x16 single matrix and EEP remain finite", test_large_single_panel},
      {"pair impedance is independent of panel size",
       test_pair_is_independent_of_panel_size},
      {"8x4 dual matrix remains finite and symmetric", test_large_dual_panel},
      {"panel configuration sweep yields meaningful EEPs",
       test_panel_configuration_sweep},
      {"single-element panel is uncoupled",
       test_single_element_panel_is_uncoupled},
      {"coupling decays with element separation",
       test_coupling_decays_with_separation},
      {"malformed panels are rejected", test_malformed_panels_are_rejected},
  };

  int failures = 0;
  for (const Test &test : tests) {
    const bool passed = test.run();
    MOM_LOG_INFO() << (passed ? "PASS " : "FAIL ") << test.name;
    failures += passed ? 0 : 1;
  }
  return failures == 0 ? 0 : 1;
}

} // namespace mom_size_stress_ns

/*
 * bitwise_dump: prints every MoM intermediate at full precision; the
 * refactor gate diffs this output byte-for-byte. Not a ctest entry.
 */
namespace bitwise_dump_ns {

void dump(const Eigen::VectorXcd &v) {
  for (int i = 0; i < v.size(); ++i)
    std::printf("%.17g %.17g\n", v(i).real(), v(i).imag());
}

int run(int /*argc*/, char ** /*argv*/) {
  const Medium medium(3.6e9);
  const Eigen::ArrayXd theta = Eigen::ArrayXd::LinSpaced(91, 0.0, M_PI);
  wire::WireSpec spec;
  spec.medium = &medium;
  spec.n_segments = 35;
  spec.theta_axis = &theta;
  spec.radius_m = Dipole::kRadiusLambda * medium.wavelength_m;
  spec.length_m = Dipole::kLengthLambda * medium.wavelength_m;
  spec.self_excitation = wire::ExcitationType::DeltaGap;
  spec.feed_voltage_v = 1.0;
  spec.far_field_distance_m = 10.0;
  spec.frill_impedance_ohm = 75.0;
  wire::Wire wire(&spec);
  const int n = spec.n_segments - 1;

  std::printf("# self impedance row\n");
  dump(wire.self_impedance_row());

  const std::complex<double> source_current(1.0, 0.0);
  const struct {
    const char *name;
    wire::ExcitationType type;
  } sources[] = {{"delta_gap", wire::ExcitationType::DeltaGap},
                 {"magnetic_frill", wire::ExcitationType::MagneticFrill},
                 {"plane_wave", wire::ExcitationType::PlaneWave}};
  for (const auto &src : sources) {
    std::printf("# rhs %s\n", src.name);
    Eigen::VectorXcd rhs(n);
    rhs.setZero();
    wire.right_hand_side(rhs, src.type, source_current, 0.02, 0.01, 0.3);
    dump(rhs);
  }

  std::printf("# self impedance, feed current\n");
  std::printf("%.17g %.17g\n", wire.get_self_impedance().real(),
              wire.get_self_impedance().imag());
  std::printf("%.17g %.17g\n", wire.get_feed_current().real(),
              wire.get_feed_current().imag());

  std::printf("# radiation pattern\n");
  const Eigen::ArrayXd pattern = wire.radiation_pattern();
  for (int i = 0; i < pattern.size(); ++i)
    std::printf("%.17g\n", pattern(i));

  std::printf("# 2x2 dual-pol mutual impedance matrix\n");
  emsolver::AntennaPanel panel;
  panel.frequencies = {3.6e9f};
  panel.reference_freq = 3.6e9;
  panel.thetas.resize(91);
  for (int i = 0; i < 91; ++i)
    panel.thetas[i] = static_cast<float>(M_PI * i / 90.0);
  panel.phis = {0.0f, static_cast<float>(M_PI_2), static_cast<float>(M_PI),
                static_cast<float>(1.5 * M_PI)};
  panel.num_loc_antenna_horz = 2;
  panel.num_loc_antenna_vert = 2;
  panel.antenna_spacing_horz = 5.0;
  panel.antenna_spacing_vert = 5.0;
  panel.antenna_roll_angle_first_polz = 0.0;
  panel.antenna_roll_angle_second_polz = M_PI_2;
  panel.dual_polarized = true;
  array_wire::ArrayWire array(panel, 0);
  array.mutual_impedance_matrix_dual_pol();
  const Eigen::MatrixXcd z = array.get_mutual_impedance_matrix();
  for (int r = 0; r < z.rows(); ++r)
    for (int c = 0; c < z.cols(); ++c)
      std::printf("%.17g %.17g\n", z(r, c).real(), z(r, c).imag());
  return 0;
}

} // namespace bitwise_dump_ns


/*
 * random_panel_fuzz: draws panels from a deliberately hostile domain --
 * spacings negative, zero, tiny or enormous; rolls over the full circle;
 * element counts including zero and negative; frequencies in band, out of
 * band on both sides, zero, negative, NaN and infinite; angle grids down to
 * one sample. Every trial must
 * end in one of two states and nothing else:
 *
 *   rejected  - std::invalid_argument, the panel is refused with a message
 *   accepted  - a finite, reciprocal, passive impedance matrix and finite
 *               element patterns that carry power
 *
 * A crash, a hang, an unexpected exception type, or a finite-looking result
 * that is silently zero or NaN is a failure. Per trial the wall time and the
 * resident set size are recorded, so a leak or a pathological case shows up as
 * a trend rather than as a single number.
 *
 * Usage: mom_unit_tests random_panel_fuzz [trials=400] [seed]
 */
namespace random_panel_fuzz_ns {

namespace {

using emsolver::AntennaPanel;
using emsolver::AntennaPattern;

// Resident pages of this process, in KiB; 0 when /proc is unavailable.
long resident_kib() {
  std::ifstream statm("/proc/self/statm");
  long total_pages = 0;
  long resident_pages = 0;
  if (!(statm >> total_pages >> resident_pages))
    return 0;
  return resident_pages * (sysconf(_SC_PAGESIZE) / 1024);
}

double draw_spacing_cm(std::mt19937_64 &rng) {
  std::uniform_int_distribution<int> kind(0, 9);
  std::uniform_real_distribution<double> ordinary(0.1, 40.0);
  std::uniform_real_distribution<double> huge_value(1e3, 1e9);
  switch (kind(rng)) {
  case 0:
    return 0.0;
  case 1:
    return -ordinary(rng);
  case 2:
    return huge_value(rng);
  case 3:
    return 1e-9 * ordinary(rng);
  default:
    return ordinary(rng);
  }
}

double draw_frequency_hz(std::mt19937_64 &rng) {
  std::uniform_int_distribution<int> kind(0, 11);
  std::uniform_real_distribution<double> in_band(
      mom_constants::Panel::kMinFrequencyHz,
      mom_constants::Panel::kMaxFrequencyHz);
  std::uniform_real_distribution<double> above_band(
      mom_constants::Panel::kMaxFrequencyHz, 100.0e9);
  std::uniform_real_distribution<double> below_band(
      1.0e6, mom_constants::Panel::kMinFrequencyHz);
  switch (kind(rng)) {
  case 0:
    return 0.0;
  case 1:
    return -in_band(rng);
  case 2:
    return std::numeric_limits<double>::quiet_NaN();
  case 3:
    return std::numeric_limits<double>::infinity();
  case 4:
    return above_band(rng);
  case 5:
    return below_band(rng);
  default:
    return in_band(rng);
  }
}

AntennaPanel draw_panel(std::mt19937_64 &rng) {
  std::uniform_int_distribution<int> elements(-2, 6);
  std::uniform_int_distribution<int> samples(1, 24);
  std::uniform_real_distribution<double> roll_deg(-180.0, 180.0);
  std::bernoulli_distribution dual(0.5);
  std::bernoulli_distribution ragged_grid(0.1);

  AntennaPanel panel;
  panel.panel_name = "fuzz";
  const double frequency_hz = draw_frequency_hz(rng);
  panel.frequencies = {static_cast<float>(frequency_hz)};
  panel.reference_freq = frequency_hz;
  const int n_theta = samples(rng);
  const int n_phi = samples(rng);
  panel.thetas.resize(n_theta);
  for (int i = 0; i < n_theta; ++i)
    panel.thetas[i] =
        static_cast<float>(n_theta > 1 ? M_PI * i / (n_theta - 1.0) : 0.0);
  panel.phis.resize(n_phi);
  for (int i = 0; i < n_phi; ++i)
    panel.phis[i] =
        static_cast<float>(n_phi > 1 ? 2.0 * M_PI * i / (n_phi - 1.0) : 0.0);
  if (ragged_grid(rng) && n_theta > 2)
    panel.thetas[1] *= 0.5f;  // deliberately non-uniform
  panel.num_loc_antenna_horz = elements(rng);
  panel.num_loc_antenna_vert = elements(rng);
  panel.antenna_spacing_horz = draw_spacing_cm(rng);
  panel.antenna_spacing_vert = draw_spacing_cm(rng);
  panel.antenna_roll_angle_first_polz = roll_deg(rng) * M_PI / 180.0;
  panel.antenna_roll_angle_second_polz = roll_deg(rng) * M_PI / 180.0;
  panel.dual_polarized = dual(rng);
  return panel;
}

bool matrix_is_reciprocal(const Eigen::MatrixXcd &z) {
  const double scale = std::max(1.0, z.cwiseAbs().maxCoeff());
  for (Eigen::Index r = 0; r < z.rows(); ++r)
    for (Eigen::Index c = r + 1; c < z.cols(); ++c)
      if (std::abs(z(r, c) - z(c, r)) > 1e-9 * scale)
        return false;
  return true;
}

bool matrix_is_finite(const Eigen::MatrixXcd &z) {
  for (Eigen::Index r = 0; r < z.rows(); ++r)
    for (Eigen::Index c = 0; c < z.cols(); ++c)
      if (!std::isfinite(z(r, c).real()) || !std::isfinite(z(r, c).imag()))
        return false;
  return true;
}

/* Every wire of a panel is the same wire; the diagonal is its self impedance
   and must not vary from element to element. */
bool diagonal_is_uniform(const Eigen::MatrixXcd &z) {
  for (Eigen::Index i = 1; i < z.rows(); ++i)
    if (std::abs(z(i, i) - z(0, 0)) > 1e-9 * std::abs(z(0, 0)))
      return false;
  return true;
}

/* A half-wave dipole pair in this band sits in the tens of ohms. Six orders
   above that is the signature of a singular kernel, not a coupling. */
bool magnitudes_are_physical(const Eigen::MatrixXcd &z) {
  return z.cwiseAbs().maxCoeff() < 1.0e5;
}

/* A reciprocal lossless network has a positive semi-definite resistance
   matrix. Shared by both backends, so no CPU-GPU comparison can see a
   violation. */
bool resistance_is_positive_semidefinite(const Eigen::MatrixXcd &z) {
  const Eigen::MatrixXd r = (0.5 * (z + z.adjoint())).real();
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(r);
  if (solver.info() != Eigen::Success)
    return false;
  const double scale = std::max(1.0, r.cwiseAbs().maxCoeff());
  return solver.eigenvalues().minCoeff() > -1e-9 * scale;
}

/* The matrix fill replicates a generating set over the lattice; the pair
   routine integrates the pair directly. Same quantity, two code paths. */
bool toeplitz_matches_direct_pair(array_wire::ArrayWire &array,
                                  const Eigen::MatrixXcd &z, int elements,
                                  std::string &why) {
  for (int j = 1; j < elements; ++j) {
    const std::complex<double> direct = array.mutual_impedance_pair(0, j);
    const double scale = std::max(1.0, std::abs(direct));
    if (std::abs(direct - z(0, j)) > 1e-9 * scale) {
      why = "Z(0," + std::to_string(j) + ") replicated " +
            std::to_string(z(0, j).real()) + " vs direct " +
            std::to_string(direct.real());
      return false;
    }
  }
  return true;
}

bool patterns_are_valid(const std::vector<AntennaPattern> &patterns,
                        std::size_t expected_elements,
                        std::size_t expected_angles, std::string &why) {
  if (patterns.size() != expected_elements) {
    why = "element count " + std::to_string(patterns.size()) + " != " +
          std::to_string(expected_elements);
    return false;
  }
  for (std::size_t k = 0; k < patterns.size(); ++k) {
    const AntennaPattern &pattern = patterns[k];
    if (pattern.ampls_theta.size() != 1 ||
        pattern.ampls_theta[0].size() != expected_angles) {
      why = "element " + std::to_string(k) + " has the wrong angle count";
      return false;
    }
    double peak = 0.0;
    for (const std::complex<float> value : pattern.ampls_theta[0]) {
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        why = "element " + std::to_string(k) + " has a non-finite sample";
        return false;
      }
      peak = std::max(peak, static_cast<double>(std::abs(value)));
    }
    if (!(peak > 0.0)) {
      why = "element " + std::to_string(k) + " radiates nothing";
      return false;
    }
  }
  return true;
}

} // namespace

int run(int argc, char **argv) {
  const int trials = argc > 1 ? std::atoi(argv[1]) : 400;
  const uint64_t seed =
      argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20260910ULL;
  // No single panel of this domain is heavy; anything far above the median is
  // a pathology, so the budget is generous and absolute.
  const double per_trial_budget_s = 20.0;
  const long leak_budget_kib = 64 * 1024;

  std::mt19937_64 rng(seed);
  int rejected = 0;
  int accepted = 0;
  int failures = 0;
  std::vector<double> seconds;
  seconds.reserve(trials);
  const long resident_at_start = resident_kib();
  long resident_after_warmup = resident_at_start;

  for (int trial = 1; trial <= trials; ++trial) {
    const AntennaPanel panel = draw_panel(rng);
    const auto started = std::chrono::steady_clock::now();
    std::string failure;
    try {
      array_wire::ArrayWire array(panel, 0);
      if (panel.dual_polarized)
        array.mutual_impedance_matrix_dual_pol();
      else
        array.mutual_impedance_matrix();
      const Eigen::MatrixXcd z = array.get_mutual_impedance_matrix();
      array.embedded_element_patterns();
      const std::vector<AntennaPattern> patterns = array.get_antenna_patterns();
      const std::size_t elements = static_cast<std::size_t>(
          panel.num_loc_antenna_horz * panel.num_loc_antenna_vert *
          (panel.dual_polarized ? 2 : 1));
      std::string why;
      if (!matrix_is_finite(z))
        failure = "accepted panel has a non-finite impedance matrix";
      else if (!matrix_is_reciprocal(z))
        failure = "accepted panel has a non-reciprocal impedance matrix";
      else if (!diagonal_is_uniform(z))
        failure = "accepted panel has a non-uniform self impedance";
      else if (!magnitudes_are_physical(z))
        failure = "accepted panel has an impedance above 1e5 ohm";
      else if (!resistance_is_positive_semidefinite(z))
        failure = "accepted panel has a non-passive resistance matrix";
      else if (!toeplitz_matches_direct_pair(array, z,
                                             static_cast<int>(elements), why))
        failure = "replicated and direct mutual impedance disagree: " + why;
      else if (!patterns_are_valid(patterns, elements,
                                   panel.thetas.size() * panel.phis.size(),
                                   why))
        failure = "accepted panel has invalid patterns: " + why;
      ++accepted;
    } catch (const std::invalid_argument &) {
      ++rejected;  // the documented way to refuse a panel
    } catch (const std::exception &e) {
      failure = std::string("unexpected exception type: ") + e.what();
    } catch (...) {
      failure = "unexpected non-standard exception";
    }
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
            .count();
    seconds.push_back(elapsed_s);
    if (elapsed_s > per_trial_budget_s)
      failure = "trial took " + std::to_string(elapsed_s) + " s";
    if (!failure.empty()) {
      MOM_LOG_ERROR() << "  trial " << trial << ": " << failure << " ["
                      << panel.num_loc_antenna_horz << "x"
                      << panel.num_loc_antenna_vert
                      << (panel.dual_polarized ? " dual" : " single")
                      << ", spacing " << panel.antenna_spacing_horz << "x"
                      << panel.antenna_spacing_vert << " cm, f "
                      << panel.frequencies[0] << " Hz, rolls "
                      << panel.antenna_roll_angle_first_polz * 180.0 / M_PI
                      << "/" << panel.antenna_roll_angle_second_polz * 180.0 /
                                    M_PI
                      << " deg, grid " << panel.thetas.size() << "x"
                      << panel.phis.size() << "]";
      ++failures;
    }
    if (trial == std::min(20, trials))
      resident_after_warmup = resident_kib();
  }

  std::vector<double> sorted = seconds;
  std::sort(sorted.begin(), sorted.end());
  const double median_s = sorted[sorted.size() / 2];
  const double p95_s = sorted[(sorted.size() * 95) / 100];
  const long resident_at_end = resident_kib();
  const long growth_kib = resident_at_end - resident_after_warmup;

  MOM_LOG_INFO() << "  " << trials << " trials, seed " << seed << ": "
                 << accepted << " accepted, " << rejected << " rejected";
  MOM_LOG_INFO() << "  time per trial: median " << median_s << " s, p95 "
                 << p95_s << " s, max " << sorted.back() << " s";
  MOM_LOG_INFO() << "  resident: " << resident_at_start << " KiB at start, "
                 << resident_at_end << " KiB at end, " << growth_kib
                 << " KiB after warmup";
  if (growth_kib > leak_budget_kib) {
    MOM_LOG_ERROR() << "  resident grew " << growth_kib
                    << " KiB after warmup, budget " << leak_budget_kib
                    << " KiB";
    ++failures;
  }
  if (accepted == 0 || rejected == 0) {
    MOM_LOG_ERROR() << "  the domain no longer covers both outcomes";
    ++failures;
  }
  MOM_LOG_INFO() << (failures == 0 ? "PASS " : "FAIL ")
                 << "random panel fuzz";
  return failures == 0 ? 0 : 1;
}

} // namespace random_panel_fuzz_ns

/*
 * mom_logger_unit_tests: mom_logger.h level parsing and sink routing.
 * Runs in its own process; run() pins ASIM_MC_LOG_LEVEL before the first
 * message so the caching in mom_log::current_level() is deterministic.
 */
namespace mom_logger_unit_tests_ns {

namespace {

bool test_parse_level_values() {
  using mom_log::Level;
  using mom_log::parse_level;
  return parse_level("debug") == Level::Debug &&
         parse_level("DEBUG") == Level::Debug &&
         parse_level("info") == Level::Info &&
         parse_level("Error") == Level::Error &&
         parse_level(nullptr) == Level::Info;
}

bool test_parse_level_unknown_value_warns() {
  std::ostringstream capture;
  std::streambuf *old = std::cerr.rdbuf(capture.rdbuf());
  const mom_log::Level level = mom_log::parse_level("bogus");
  std::cerr.rdbuf(old);
  return level == mom_log::Level::Info &&
         capture.str().find("unrecognized ASIM_MC_LOG_LEVEL=\"bogus\"") !=
             std::string::npos;
}

bool test_message_filtering_and_sinks() {
  std::ostringstream out;
  std::ostringstream err;
  std::streambuf *old_out = std::cout.rdbuf(out.rdbuf());
  std::streambuf *old_err = std::cerr.rdbuf(err.rdbuf());
  { MOM_LOG_DEBUG() << "hidden_debug_sentinel"; }
  { MOM_LOG_INFO() << "info_sentinel"; }
  { MOM_LOG_ERROR() << "error_sentinel"; }
  std::cout.rdbuf(old_out);
  std::cerr.rdbuf(old_err);
  const std::string out_text = out.str();
  const std::string err_text = err.str();
  return out_text.find("hidden_debug_sentinel") == std::string::npos &&
         out_text.find("[INFO] info_sentinel") != std::string::npos &&
         err_text.find("[ERROR] error_sentinel") != std::string::npos &&
         out_text.find("error_sentinel") == std::string::npos;
}
} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  setenv("ASIM_MC_LOG_LEVEL", "info", 1);
  struct Test {
    const char *name;
    bool (*run)();
  };
  const Test tests[] = {
      {"parse_level handles names case-insensitively",
       test_parse_level_values},
      {"parse_level warns and defaults on an unknown value",
       test_parse_level_unknown_value_warns},
      {"messages filter by level and route to the right sink",
       test_message_filtering_and_sinks},
  };

  int failures = 0;
  for (const Test &test : tests) {
    const bool passed = test.run();
    MOM_LOG_INFO() << (passed ? "PASS " : "FAIL ") << test.name;
    failures += passed ? 0 : 1;
  }
  return failures == 0 ? 0 : 1;
}

} // namespace mom_logger_unit_tests_ns

int main(int argc, char **argv) {
  if (argc < 2) {
    MOM_LOG_ERROR() << "usage: " << argv[0]
                    << " <library_mom_unit_tests|mom_api_unit_tests|"
                       "mom_bug_tests|mom_excitation_compare|"
                       "mom_dimension_validation|eep_geometry|unquantised_spacing|"
                       "mom_size_stress|mom_logger_unit_tests|"
                       "bitwise_dump|random_panel_fuzz> "
                       "[test args...]";
    return 2;
  }

  const std::string name = argv[1];
  std::vector<char *> sub_argv;
  sub_argv.push_back(argv[0]);
  for (int i = 2; i < argc; ++i)
    sub_argv.push_back(argv[i]);
  const int sub_argc = static_cast<int>(sub_argv.size());

  if (name == "library_mom_unit_tests")
    return library_mom_unit_tests_ns::run(sub_argc, sub_argv.data());
  if (name == "mom_logger_unit_tests")
    return mom_logger_unit_tests_ns::run(sub_argc, sub_argv.data());
  if (name == "mom_api_unit_tests")
    return mom_api_unit_tests_ns::run(sub_argc, sub_argv.data());
  if (name == "mom_bug_tests")
    return mom_bug_tests_ns::run(sub_argc, sub_argv.data());
  if (name == "mom_excitation_compare")
    return mom_excitation_compare_ns::run(sub_argc, sub_argv.data());
  if (name == "eep_geometry")
    return eep_geometry_ns::run(sub_argc, sub_argv.data());
  if (name == "mom_dimension_validation")
    return mom_dimension_validation_ns::run(sub_argc, sub_argv.data());
  if (name == "unquantised_spacing")
    return unquantised_spacing_ns::run(sub_argc, sub_argv.data());
  if (name == "mom_size_stress")
    return mom_size_stress_ns::run(sub_argc, sub_argv.data());
  if (name == "random_panel_fuzz")
    return random_panel_fuzz_ns::run(sub_argc, sub_argv.data());
  if (name == "bitwise_dump")
    return bitwise_dump_ns::run(sub_argc, sub_argv.data());

  MOM_LOG_ERROR() << "unknown test: " << name;
  return 2;
}
