// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <rapidcheck.h>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <functional>
#include <limits>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "aerial_mc_api.h"
#include "array_wire.h"
#include "mom_constants.h"

namespace {

using emsolver::AntennaPanel;
using emsolver::AntennaPattern;

constexpr double kPi = 3.14159265358979323846;
bool show_errors = false;
std::set<std::string> validation_errors;

AntennaPanel panel(int horizontal = 1, int vertical = 1,
                   bool dual = false) {
  AntennaPanel value;
  value.panel_name = "property";
  value.frequencies = {3.6e9f};
  value.reference_freq = 3.6e9;
  value.thetas = {0.0f, static_cast<float>(kPi / 2.0),
                  static_cast<float>(kPi)};
  value.phis = {0.0f, static_cast<float>(2.0 * kPi)};
  value.num_loc_antenna_horz = horizontal;
  value.num_loc_antenna_vert = vertical;
  value.antenna_spacing_horz = 5.0;
  value.antenna_spacing_vert = 5.0;
  value.antenna_roll_angle_first_polz = 0.0;
  value.antenna_roll_angle_second_polz = kPi / 2.0;
  value.dual_polarized = dual;
  return value;
}

template <typename Mutator>
bool rejects(Mutator mutate) {
  AntennaPanel value = panel();
  mutate(value);
  try {
    (void)emsolver::compute_mutual_coupling_patterns_cpu(value);
  } catch (const std::invalid_argument &error) {
    if (show_errors)
      validation_errors.insert(error.what());
    return std::string(error.what()).size() > 0;
  }
  return false;
}

bool finite(std::complex<float> value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

Eigen::MatrixXcd impedance(const AntennaPanel &value) {
  array_wire::ArrayWire array(value, 0);
  if (value.dual_polarized)
    array.mutual_impedance_matrix_dual_pol();
  else
    array.mutual_impedance_matrix();
  return array.get_mutual_impedance_matrix();
}

std::string capture_logs(const std::function<void()> &run) {
  std::ostringstream output;
  std::ostringstream errors;
  std::streambuf *old_output = std::cout.rdbuf(output.rdbuf());
  std::streambuf *old_errors = std::cerr.rdbuf(errors.rdbuf());
  try {
    run();
  } catch (...) {
    std::cout.rdbuf(old_output);
    std::cerr.rdbuf(old_errors);
    throw;
  }
  std::cout.rdbuf(old_output);
  std::cerr.rdbuf(old_errors);
  return output.str() + errors.str();
}

bool valid_patterns(const std::vector<AntennaPattern> &patterns,
                    std::size_t elements, std::size_t angles) {
  if (patterns.size() != elements)
    return false;
  for (const auto &pattern : patterns) {
    if (pattern.ampls_theta.size() != 1 || pattern.ampls_phi.size() != 1 ||
        pattern.ampls_theta[0].size() != angles ||
        pattern.ampls_phi[0].size() != angles)
      return false;
    double power = 0.0;
    for (std::size_t index = 0; index < angles; ++index) {
      if (!finite(pattern.ampls_theta[0][index]) ||
          !finite(pattern.ampls_phi[0][index]))
        return false;
      power += std::norm(pattern.ampls_theta[0][index]) +
               std::norm(pattern.ampls_phi[0][index]);
    }
    if (!(power > 0.0))
      return false;
  }
  return true;
}

bool valid_matrix(const Eigen::MatrixXcd &matrix, int elements) {
  if (matrix.rows() != elements || matrix.cols() != elements)
    return false;
  const double scale = std::max(1.0, matrix.cwiseAbs().maxCoeff());
  for (int row = 0; row < elements; ++row) {
    if (!std::isfinite(matrix(row, row).real()) ||
        !std::isfinite(matrix(row, row).imag()))
      return false;
    if (row > 0 && std::abs(matrix(row, row) - matrix(0, 0)) > 1e-9 * scale)
      return false;
    for (int col = 0; col < elements; ++col) {
      if (!std::isfinite(matrix(row, col).real()) ||
          !std::isfinite(matrix(row, col).imag()) ||
          std::abs(matrix(row, col) - matrix(col, row)) > 1e-9 * scale)
        return false;
    }
  }
  const Eigen::MatrixXd resistance =
      (0.5 * (matrix + matrix.adjoint())).real();
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(resistance);
  return solver.info() == Eigen::Success &&
         solver.eigenvalues().minCoeff() > -1e-9 * scale;
}

template <typename Property>
bool check(const std::string &name, Property property) {
  return rc::check(name, std::move(property));
}

} // namespace

int main(int argc, char **argv) {
  setenv("ASIM_MC_LOG_LEVEL", "debug", 1);
  if (argc > 1 && std::string(argv[1]) == "--show-errors")
    show_errors = true;
  bool passed = true;

  passed &= check("Angular resolution: reject finer than 0.5 degrees", [] {
    const int start_deg = *rc::gen::inRange(0, 121);
    for (const bool theta : {true, false}) {
      for (const double step_deg : {0.25, 0.499, 0.5, 0.501, 1.0}) {
        AntennaPanel value = panel();
        auto &grid = theta ? value.thetas : value.phis;
        grid.resize(3);
        for (int i = 0; i < 3; ++i)
          grid[i] = static_cast<float>((start_deg + i * step_deg) * kPi / 180.0);
        bool accepted = true;
        try {
          array_wire::ArrayWire array(value, 0);
        } catch (const std::invalid_argument &error) {
          accepted = false;
          if (show_errors)
            validation_errors.insert(error.what());
          RC_ASSERT(std::string(error.what()).find(
                        theta ? "panel.thetas" : "panel.phis") != std::string::npos);
          RC_ASSERT(std::string(error.what()).find("0.5 degrees") != std::string::npos);
        }
        RC_ASSERT(accepted == (step_deg >= 0.5));
      }
    }
  });

  passed &= check("multiple frequencies are rejected", [] {
    RC_ASSERT(rejects([](AntennaPanel &value) {
      value.frequencies = {1.0e9f, 2.0e9f};
    }));
  });

  passed &= check("valid configuration logs validation progress", [] {
    const std::string logs = capture_logs([] {
      (void)emsolver::compute_mutual_coupling_patterns_cpu(panel());
    });
    RC_ASSERT(logs.find("[DEBUG] Configuration frequency validation: passed") !=
              std::string::npos);
    RC_ASSERT(logs.find("[INFO] Configuration accepted:") !=
              std::string::npos);
  });

  passed &= check("invalid configuration logs rejection reason", [] {
    const std::string logs = capture_logs([] {
      try {
        AntennaPanel value = panel();
        value.frequencies = {0.0f};
        (void)emsolver::compute_mutual_coupling_patterns_cpu(value);
      } catch (const std::invalid_argument &) {
      }
    });
    RC_ASSERT(logs.find("[ERROR] Configuration rejected:") !=
              std::string::npos);
    RC_ASSERT(logs.find("must be finite and positive") != std::string::npos);
  });

  passed &= check("frequency domain is enforced", [] {
    const float frequency = *rc::gen::element(
        0.0f, -1.0f, 0.499e9f, 6.001e9f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN());
    RC_ASSERT(rejects(
        [frequency](AntennaPanel &value) { value.frequencies = {frequency}; }));
  });

  passed &= check("frequency band endpoints succeed", [] {
    const float frequency = *rc::gen::element(0.5e9f, 6.0e9f);
    AntennaPanel value = panel();
    value.frequencies = {frequency};
    RC_ASSERT(!emsolver::compute_mutual_coupling_patterns_cpu(value).empty());
  });

  passed &= check("non-positive dimensions are rejected", [] {
    const int count = *rc::gen::inRange(-4, 1);
    const bool horizontal = *rc::gen::arbitrary<bool>();
    RC_ASSERT(rejects([count, horizontal](AntennaPanel &value) {
      if (horizontal)
        value.num_loc_antenna_horz = count;
      else
        value.num_loc_antenna_vert = count;
    }));
  });

  passed &= check("invalid spacings are rejected", [] {
    const double spacing = *rc::gen::element(
        -1.0, -1e-12, std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN());
    const bool horizontal = *rc::gen::arbitrary<bool>();
    RC_ASSERT(rejects([spacing, horizontal](AntennaPanel &value) {
      if (horizontal)
        value.antenna_spacing_horz = spacing;
      else
        value.antenna_spacing_vert = spacing;
    }));
  });

  passed &= check("undersized angle grids are rejected", [] {
    const bool theta = *rc::gen::arbitrary<bool>();
    RC_ASSERT(rejects([theta](AntennaPanel &value) {
      if (theta)
        value.thetas.resize(*rc::gen::inRange<std::size_t>(0, 3));
      else
        value.phis.resize(*rc::gen::inRange<std::size_t>(0, 2));
    }));
  });

  passed &= check("non-finite and non-uniform grids are rejected", [] {
    const bool theta = *rc::gen::arbitrary<bool>();
    const bool non_finite = *rc::gen::arbitrary<bool>();
    RC_ASSERT(rejects([theta, non_finite](AntennaPanel &value) {
      std::vector<float> &grid = theta ? value.thetas : value.phis;
      if (non_finite)
        grid[1] = std::numeric_limits<float>::quiet_NaN();
      else {
        grid.push_back(grid.back() + 0.1f);
      }
    }));
  });

  passed &= check("dual polarization validates both rolls", [] {
    const double second = *rc::gen::element(
        0.0, 0.1, std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN());
    RC_ASSERT(rejects([second](AntennaPanel &value) {
      value.dual_polarized = true;
      value.antenna_roll_angle_second_polz = second;
    }));
  });

  passed &= check("single polarization ignores the unused second roll", [] {
    AntennaPanel first = panel();
    AntennaPanel second = first;
    second.antenna_roll_angle_second_polz =
        *rc::gen::element(-1e100, 1e100,
                          std::numeric_limits<double>::quiet_NaN());
    const auto left = emsolver::compute_mutual_coupling_patterns_cpu(first);
    const auto right = emsolver::compute_mutual_coupling_patterns_cpu(second);
    RC_ASSERT(left[0].ampls_theta == right[0].ampls_theta);
  });

  passed &= check("thirty degree dual roll separation is the boundary", [] {
    const double delta = *rc::gen::element(-1e-6, 0.0, 1e-6);
    AntennaPanel value = panel(1, 1, true);
    value.antenna_roll_angle_second_polz = kPi / 6.0 + delta;
    bool accepted = true;
    try {
      (void)emsolver::compute_mutual_coupling_patterns_cpu(value);
    } catch (const std::invalid_argument &error) {
      if (show_errors)
        validation_errors.insert(error.what());
      accepted = false;
    }
    RC_ASSERT(accepted == (delta >= 0.0));
  });

  passed &= check("minimum distinct lattice pitch is enforced", [] {
    const double delta = *rc::gen::element(-1e-6, 0.0, 1e-6);
    AntennaPanel value = panel(2, 1, false);
    const double wavelength_cm =
        100.0 * mom_constants::Physics::kSpeedOfLight / value.frequencies[0];
    value.antenna_spacing_horz =
        (mom_constants::Dipole::kMinLatticePitchLambda + delta) *
        wavelength_cm;
    bool accepted = true;
    try {
      (void)impedance(value);
    } catch (const std::invalid_argument &error) {
      if (show_errors)
        validation_errors.insert(error.what());
      accepted = false;
    }
    RC_ASSERT(accepted == (delta >= 0.0));
  });

  passed &= check("collinear endpoint contact is accepted without overlap", [] {
    const double delta = *rc::gen::element(-1e-6, 0.0, 1e-6);
    AntennaPanel value = panel(1, 2, false);
    const double wavelength_cm =
        100.0 * mom_constants::Physics::kSpeedOfLight / value.frequencies[0];
    value.antenna_spacing_vert =
        (mom_constants::Dipole::kLengthLambda + delta) * wavelength_cm;
    bool accepted = true;
    try {
      (void)impedance(value);
    } catch (const std::invalid_argument &error) {
      if (show_errors)
        validation_errors.insert(error.what());
      accepted = false;
    }
    RC_ASSERT(accepted == (delta >= 0.0));
  });

  passed &= check("valid panels preserve output and matrix invariants", [] {
    const int horizontal = *rc::gen::inRange(1, 3);
    const int vertical = *rc::gen::inRange(1, 3);
    const bool dual = *rc::gen::arbitrary<bool>();
    AntennaPanel value = panel(horizontal, vertical, dual);
    const double wavelength_cm =
        100.0 * mom_constants::Physics::kSpeedOfLight / value.frequencies[0];
    value.antenna_spacing_horz = 0.75 * wavelength_cm;
    value.antenna_spacing_vert = 0.75 * wavelength_cm;

    array_wire::ArrayWire array(value, 0);
    if (dual)
      array.mutual_impedance_matrix_dual_pol();
    else
      array.mutual_impedance_matrix();
    const Eigen::MatrixXcd matrix = array.get_mutual_impedance_matrix();
    array.embedded_element_patterns();
    const int elements = horizontal * vertical * (dual ? 2 : 1);
    RC_ASSERT(valid_matrix(matrix, elements));
    RC_ASSERT(valid_patterns(array.get_antenna_patterns(), elements,
                             value.thetas.size() * value.phis.size()));
  });

  passed &= check("metadata does not affect solver output", [] {
    AntennaPanel first = panel();
    AntennaPanel second = first;
    second.panel_name = *rc::gen::arbitrary<std::string>();
    second.antenna_names = {*rc::gen::arbitrary<std::string>()};
    second.antenna_pattern_indices = {*rc::gen::arbitrary<int>()};
    const auto left = emsolver::compute_mutual_coupling_patterns_cpu(first);
    const auto right = emsolver::compute_mutual_coupling_patterns_cpu(second);
    RC_ASSERT(left[0].ampls_theta == right[0].ampls_theta);
    RC_ASSERT(left[0].ampls_phi == right[0].ampls_phi);
  });

  passed &= check("angular sampling does not change impedance", [] {
    AntennaPanel coarse = panel(2, 1, false);
    AntennaPanel fine = coarse;
    fine.thetas = {0.0f, static_cast<float>(kPi / 4.0),
                   static_cast<float>(kPi / 2.0),
                   static_cast<float>(3.0 * kPi / 4.0),
                   static_cast<float>(kPi)};
    fine.phis = {0.0f, static_cast<float>(kPi),
                 static_cast<float>(2.0 * kPi)};
    RC_ASSERT(impedance(coarse).isApprox(impedance(fine), 1e-12));
  });

  passed &= check("single element result is independent of spacing", [] {
    AntennaPanel first = panel();
    AntennaPanel second = first;
    second.antenna_spacing_horz =
        static_cast<double>(*rc::gen::inRange(0, 1000001));
    second.antenna_spacing_vert =
        static_cast<double>(*rc::gen::inRange(0, 1000001));
    const auto left = emsolver::compute_mutual_coupling_patterns_cpu(first);
    const auto right = emsolver::compute_mutual_coupling_patterns_cpu(second);
    RC_ASSERT(left[0].ampls_theta == right[0].ampls_theta);
    RC_ASSERT(left[0].ampls_phi == right[0].ampls_phi);
  });

  passed &= check("CPU computation is deterministic", [] {
    const AntennaPanel value = panel();
    const auto first = emsolver::compute_mutual_coupling_patterns_cpu(value);
    const auto second = emsolver::compute_mutual_coupling_patterns_cpu(value);
    RC_ASSERT(first[0].ampls_theta == second[0].ampls_theta);
    RC_ASSERT(first[0].ampls_phi == second[0].ampls_phi);
  });

  if (show_errors) {
    std::cout << "\nCaught configuration errors:\n";
    for (const std::string &error : validation_errors)
      std::cout << "- " << error << '\n';
  }

  return passed ? 0 : 1;
}
