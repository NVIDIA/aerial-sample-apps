// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// geometry_tests <mutual_impedance_reference_tests [case-id | --json <path>]
//                 | two_wire_case_test | dump_case_matrix>

#include "aerial_mc_api.h"
#include "array_wire.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mom_logger.h"

/* ---- shared case matrix, panel builder, two-wire harness ---- */

namespace mc_cases {

using Complex = std::complex<double>;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSpeedOfLight = 299792458.0;
// Runtime, not constexpr: frequency_scaling sweeps them. Geometry is defined in
// wavelengths, so every case must pass at any frequency.
inline double kFrequencyHz = 3.6e9;
inline double kWavelength = kSpeedOfLight / kFrequencyHz;
inline void set_frequency_hz(double f) {
  // AntennaPanel::frequencies is float; the solver derives its wavelength from
  // that rounded value, so the test must too or realized-vs-requested geometry
  // misses by ~1e-8 at frequencies float cannot represent (e.g. 4.5e9).
  kFrequencyHz = static_cast<float>(f);
  kWavelength = kSpeedOfLight / kFrequencyHz;
}

constexpr int kCurrentSamples = 50;
constexpr int kThetaSamples = 181;

using mom_constants::Dipole;
/* Threshold 3*radius: trips exact contact, clears the cross-pol x offset. */
constexpr double kContactMarginLambda = Dipole::kRadiusLambda;

/* Shared by harness, fixture test and python merger. */
constexpr double kMomRelativeTolerance = 0.06;
constexpr double kZeroAbsoluteToleranceOhm = 0.5;
constexpr double kZeroReferenceThresholdOhm = 1.0e-12;
constexpr double kGeometryToleranceLambda = 1.0e-10;

constexpr int kMinimumAngleDeg = -90;
constexpr int kMaximumAngleDeg = 90;

enum class SweepAxis { Horizontal, Vertical };

struct PanelLayout {
  const char *name;
  int horizontal_count;
  int vertical_count;
  bool dual_polarized;
  int first_index;
  int second_index;
};

struct SlideGrid {
  double start_lambda;
  double end_lambda;
  double step_lambda;
};

struct McCase {
  const char *id;
  const char *name;
  PanelLayout layout;
  SweepAxis sweep_axis;
  double fixed_horizontal_lambda;
  double fixed_vertical_lambda;
  int alpha_0_deg;
  int alpha_1_deg;
  SlideGrid slides;
  double report_step_lambda;
  bool check_closed_form;
};

extern const PanelLayout kLayout2x1Single;
extern const PanelLayout kLayout1x2Single;
extern const PanelLayout kLayout2x2Single;
extern const PanelLayout kLayout2x1Dual;
extern const PanelLayout kLayout1x2Dual;
extern const PanelLayout kLayout2x2Dual;

struct SweepFamily {
  const char *key;
  const char *title;
  PanelLayout layout;
  SweepAxis sweep_axis;
  double fixed_horizontal_lambda;
  double fixed_vertical_lambda;
  SlideGrid slides;
};

[[nodiscard]] const std::vector<McCase> &case_matrix();
[[nodiscard]] std::optional<McCase> find_case(const std::string &id);
[[nodiscard]] const std::vector<SweepFamily> &sweep_families();
[[nodiscard]] std::optional<SweepFamily>
find_sweep_family(const std::string &key);

/* Empty for single-polarized cases. */
[[nodiscard]] std::string family_key_of(const McCase &instance);

[[nodiscard]] std::vector<double> slide_positions(const SlideGrid &grid);
[[nodiscard]] std::vector<double>
report_slide_positions(const McCase &instance);

[[nodiscard]] double expected_depth_lambda(const PanelLayout &layout);
[[nodiscard]] double horizontal_lambda_at(const McCase &instance,
                                          double slide_lambda);
[[nodiscard]] double vertical_lambda_at(const McCase &instance,
                                        double slide_lambda);

enum class ErrorMetric { Relative, AbsoluteOhm, NotComparable };

struct Comparison {
  ErrorMetric metric{ErrorMetric::NotComparable};
  double error{};
  double tolerance{};
  double tolerance_usage_percent{};
  bool passed{};
};

/* Reference below kZeroReferenceThresholdOhm is judged in absolute ohms.
   Only relative_tolerance is overridable. No per-case override. */
[[nodiscard]] Comparison
compare_to_reference(Complex implementation, Complex reference,
                     double relative_tolerance = kMomRelativeTolerance);

} // namespace mc_cases

namespace mc_cases {

const PanelLayout kLayout2x1Single{"2x1_single", 2, 1, false, 0, 1};
const PanelLayout kLayout1x2Single{"1x2_single", 1, 2, false, 0, 1};
const PanelLayout kLayout2x2Single{"2x2_single", 2, 2, false, 0, 3};
const PanelLayout kLayout2x1Dual{"2x1_dual", 2, 1, true, 0, 3};
const PanelLayout kLayout1x2Dual{"1x2_dual", 1, 2, true, 0, 3};
const PanelLayout kLayout2x2Dual{"2x2_dual", 2, 2, true, 0, 7};

namespace {

constexpr SlideGrid kHorizontalSlides{0.05, 1.0, 0.05};
constexpr SlideGrid kVerticalSlides{0.55, 1.5, 0.05};

} // namespace

const std::vector<McCase> &case_matrix() {
  static const std::vector<McCase> matrix{
      {"T01", "parallel_0deg_H0_slide", kLayout2x1Single, SweepAxis::Horizontal,
       0.0, 0.0, 0, 0, kHorizontalSlides, 0.01, true},
      {"T02", "collinear_0deg_V0_slide", kLayout1x2Single, SweepAxis::Vertical,
       0.0, 0.0, 0, 0, kVerticalSlides, 0.05, true},
      {"T03", "echelon_0deg_Hplus_slide", kLayout2x2Single,
       SweepAxis::Horizontal, 0.0, 0.5, 0, 0, kHorizontalSlides, 0.05, true},
      {"T04", "echelon_0deg_Vplus_slide", kLayout2x2Single, SweepAxis::Vertical,
       0.5, 0.0, 0, 0, kVerticalSlides, 0.05, true},
      {"T09", "orthogonal_90deg_H0_slide", kLayout2x1Dual,
       SweepAxis::Horizontal, 0.0, 0.0, 0, 90, kHorizontalSlides, 0.05, false},
      {"T10", "orthogonal_90deg_V0_slide", kLayout1x2Dual, SweepAxis::Vertical,
       0.0, 0.0, 0, 90, kVerticalSlides, 0.05, false},
      {"T11", "orthogonal_90deg_Hplus_slide", kLayout2x2Dual,
       SweepAxis::Horizontal, 0.0, 0.5, 0, 90, kHorizontalSlides, 0.05, false},
      {"T12", "orthogonal_90deg_Vplus_slide", kLayout2x2Dual,
       SweepAxis::Vertical, 0.5, 0.0, 0, 90, kVerticalSlides, 0.05, false},
      {"T13", "crossed_tilted_minus45_plus45_Hplus_slide", kLayout2x2Dual,
       SweepAxis::Horizontal, 0.0, 0.5, -45, 45, kHorizontalSlides, 0.05,
       false},
      {"T14", "crossed_tilted_minus45_plus45_Vplus_slide", kLayout2x2Dual,
       SweepAxis::Vertical, 0.5, 0.0, -45, 45, kVerticalSlides, 0.05, false},
      {"T15", "oblique_0_plus45_Hplus_slide", kLayout2x2Dual,
       SweepAxis::Horizontal, 0.0, 0.5, 0, 45, kHorizontalSlides, 0.05, false},
      {"T16", "oblique_0_plus45_Vplus_slide", kLayout2x2Dual,
       SweepAxis::Vertical, 0.5, 0.0, 0, 45, kVerticalSlides, 0.05, false},
  };
  return matrix;
}

std::optional<McCase> find_case(const std::string &id) {
  const auto &matrix = case_matrix();
  const auto match =
      std::find_if(matrix.begin(), matrix.end(),
                   [&id](const McCase &entry) { return entry.id == id; });
  if (match == matrix.end()) {
    return std::nullopt;
  }
  return *match;
}

const std::vector<SweepFamily> &sweep_families() {
  static const std::vector<SweepFamily> families{
      {"h0", "Horizontal slide, fixed vertical spacing 0 lambda",
       kLayout2x1Dual, SweepAxis::Horizontal, 0.0, 0.0, kHorizontalSlides},
      {"hp", "Horizontal slide, fixed vertical spacing 0.5 lambda",
       kLayout2x2Dual, SweepAxis::Horizontal, 0.0, 0.5, kHorizontalSlides},
      {"v0", "Vertical slide, fixed horizontal spacing 0 lambda",
       kLayout1x2Dual, SweepAxis::Vertical, 0.0, 0.0, kVerticalSlides},
      {"vp", "Vertical slide, fixed horizontal spacing 0.5 lambda",
       kLayout2x2Dual, SweepAxis::Vertical, 0.5, 0.0, kVerticalSlides},
  };
  return families;
}

std::optional<SweepFamily> find_sweep_family(const std::string &key) {
  const auto &families = sweep_families();
  const auto match = std::find_if(
      families.begin(), families.end(),
      [&key](const SweepFamily &entry) { return entry.key == key; });
  if (match == families.end()) {
    return std::nullopt;
  }
  return *match;
}

std::string family_key_of(const McCase &instance) {
  if (!instance.layout.dual_polarized) {
    return {};
  }
  for (const SweepFamily &family : sweep_families()) {
    const bool same_layout =
        family.layout.horizontal_count == instance.layout.horizontal_count &&
        family.layout.vertical_count == instance.layout.vertical_count &&
        family.layout.dual_polarized == instance.layout.dual_polarized &&
        family.layout.first_index == instance.layout.first_index &&
        family.layout.second_index == instance.layout.second_index;
    const bool same_sweep =
        family.sweep_axis == instance.sweep_axis &&
        family.fixed_horizontal_lambda == instance.fixed_horizontal_lambda &&
        family.fixed_vertical_lambda == instance.fixed_vertical_lambda;
    if (same_layout && same_sweep) {
      return family.key;
    }
  }
  return {};
}

std::vector<double> slide_positions(const SlideGrid &grid) {
  if (grid.step_lambda <= 0.0) {
    throw std::invalid_argument("slide step must be positive");
  }
  if (grid.end_lambda < grid.start_lambda) {
    throw std::invalid_argument("slide range must be ordered");
  }
  std::vector<double> positions;
  const double epsilon = grid.step_lambda * 1.0e-9;
  for (std::size_t index = 0;; ++index) {
    const double position =
        grid.start_lambda + static_cast<double>(index) * grid.step_lambda;
    if (position > grid.end_lambda + epsilon) {
      break;
    }
    positions.push_back(position);
  }
  if (positions.empty()) {
    throw std::invalid_argument("slide range contains no points");
  }
  return positions;
}

std::vector<double> report_slide_positions(const McCase &instance) {
  return slide_positions({instance.slides.start_lambda,
                          instance.slides.end_lambda,
                          instance.report_step_lambda});
}

double expected_depth_lambda(const PanelLayout &layout) {
  return layout.dual_polarized ? Dipole::kCrossPolarizationDepthLambda : 0.0;
}

double horizontal_lambda_at(const McCase &instance, double slide_lambda) {
  return instance.sweep_axis == SweepAxis::Horizontal
             ? slide_lambda
             : instance.fixed_horizontal_lambda;
}

double vertical_lambda_at(const McCase &instance, double slide_lambda) {
  return instance.sweep_axis == SweepAxis::Vertical
             ? slide_lambda
             : instance.fixed_vertical_lambda;
}

Comparison compare_to_reference(Complex implementation, Complex reference,
                                double relative_tolerance) {
  Comparison comparison;
  const bool implementation_finite = std::isfinite(implementation.real()) &&
                                     std::isfinite(implementation.imag());
  const bool reference_finite =
      std::isfinite(reference.real()) && std::isfinite(reference.imag());
  if (!implementation_finite || !reference_finite) {
    comparison.metric = ErrorMetric::NotComparable;
    comparison.error = std::numeric_limits<double>::quiet_NaN();
    comparison.tolerance = std::numeric_limits<double>::quiet_NaN();
    comparison.tolerance_usage_percent =
        std::numeric_limits<double>::quiet_NaN();
    comparison.passed = false;
    return comparison;
  }

  const double absolute_error = std::abs(implementation - reference);
  if (std::abs(reference) < kZeroReferenceThresholdOhm) {
    comparison.metric = ErrorMetric::AbsoluteOhm;
    comparison.error = absolute_error;
    comparison.tolerance = kZeroAbsoluteToleranceOhm;
  } else {
    comparison.metric = ErrorMetric::Relative;
    comparison.error = absolute_error / std::abs(reference);
    comparison.tolerance = relative_tolerance;
  }
  comparison.tolerance_usage_percent =
      comparison.error / comparison.tolerance * 100.0;
  comparison.passed = comparison.error <= comparison.tolerance;
  return comparison;
}

} // namespace mc_cases

namespace mc_cases {

[[nodiscard]] emsolver::AntennaPanel
make_panel(const PanelLayout &layout, int alpha_0_deg, int alpha_1_deg,
           double horizontal_lambda, double vertical_lambda);

[[nodiscard]] emsolver::AntennaPanel make_panel(const McCase &instance,
                                                double slide_lambda);

struct PairDisplacement {
  double dx_lambda;
  double dy_lambda;
  double dz_lambda;
};

[[nodiscard]] PairDisplacement
pair_displacement(const array_wire::ArrayWire &solver,
                  const PanelLayout &layout);

/* Checks every pair in the panel, not only the measured one. */
[[nodiscard]] bool panel_pair_too_close(const array_wire::ArrayWire &solver,
                                        const PanelLayout &layout,
                                        int alpha_0_deg, int alpha_1_deg,
                                        double margin_lambda);

[[nodiscard]] bool geometry_matches(const array_wire::ArrayWire &solver,
                                    const McCase &instance,
                                    double slide_lambda);

[[nodiscard]] Complex solve_pair(array_wire::ArrayWire &solver,
                                 const PanelLayout &layout);

} // namespace mc_cases

namespace mc_cases {

emsolver::AntennaPanel make_panel(const PanelLayout &layout, int alpha_0_deg,
                                  int alpha_1_deg, double horizontal_lambda,
                                  double vertical_lambda) {
  emsolver::AntennaPanel panel;
  panel.frequencies = {static_cast<float>(kFrequencyHz)};
  panel.reference_freq = kFrequencyHz;
  panel.thetas.resize(kThetaSamples);
  for (int index = 0; index < kThetaSamples; ++index) {
    panel.thetas[index] = static_cast<float>(kPi * index / (kThetaSamples - 1));
  }
  panel.phis = {0.0f, static_cast<float>(0.5 * kPi)};
  panel.num_loc_antenna_horz = layout.horizontal_count;
  panel.num_loc_antenna_vert = layout.vertical_count;
  /* 1 - 1e-12 keeps ceil() quantization off the next step. */
  panel.antenna_spacing_horz =
      horizontal_lambda * kWavelength * 100.0 * (1.0 - 1.0e-12);
  panel.antenna_spacing_vert =
      vertical_lambda * kWavelength * 100.0 * (1.0 - 1.0e-12);
  panel.antenna_roll_angle_first_polz = alpha_0_deg * kPi / 180.0;
  panel.antenna_roll_angle_second_polz = alpha_1_deg * kPi / 180.0;
  panel.dual_polarized = layout.dual_polarized;
  return panel;
}

emsolver::AntennaPanel make_panel(const McCase &instance, double slide_lambda) {
  return make_panel(instance.layout, instance.alpha_0_deg, instance.alpha_1_deg,
                    horizontal_lambda_at(instance, slide_lambda),
                    vertical_lambda_at(instance, slide_lambda));
}

PairDisplacement pair_displacement(const array_wire::ArrayWire &solver,
                                   const PanelLayout &layout) {
  const std::vector<double> delta =
      solver.get_displacement(layout.first_index, layout.second_index);
  return {delta[0] / kWavelength, delta[1] / kWavelength,
          delta[2] / kWavelength};
}

bool panel_pair_too_close(const array_wire::ArrayWire &solver,
                          const PanelLayout &layout, int alpha_0_deg,
                          int alpha_1_deg, double margin_lambda) {
  const int sites = layout.horizontal_count * layout.vertical_count;
  const int elements = layout.dual_polarized ? 2 * sites : sites;
  for (int first = 0; first < elements; ++first) {
    for (int second = first + 1; second < elements; ++second) {
      const std::vector<double> delta = solver.get_displacement(first, second);
      const double first_deg = (layout.dual_polarized && first >= sites)
                                   ? static_cast<double>(alpha_1_deg)
                                   : static_cast<double>(alpha_0_deg);
      const double second_deg = (layout.dual_polarized && second >= sites)
                                    ? static_cast<double>(alpha_1_deg)
                                    : static_cast<double>(alpha_0_deg);
      if (array_wire::wires_overlap(delta[0] / kWavelength,
                                    delta[1] / kWavelength,
                                    delta[2] / kWavelength,
                                    first_deg,
                                    second_deg,
                                    Dipole::kLengthLambda + margin_lambda,
                                    Dipole::kRadiusLambda + 0.5 * margin_lambda)) {
        return true;
      }
    }
  }
  return false;
}

bool geometry_matches(const array_wire::ArrayWire &solver,
                      const McCase &instance, double slide_lambda) {
  const PairDisplacement actual = pair_displacement(solver, instance.layout);
  return std::abs(actual.dx_lambda - expected_depth_lambda(instance.layout)) <=
             kGeometryToleranceLambda &&
         std::abs(actual.dy_lambda -
                  horizontal_lambda_at(instance, slide_lambda)) <=
             kGeometryToleranceLambda &&
         std::abs(actual.dz_lambda -
                  vertical_lambda_at(instance, slide_lambda)) <=
             kGeometryToleranceLambda;
}

Complex solve_pair(array_wire::ArrayWire &solver, const PanelLayout &layout) {
  if (layout.dual_polarized) {
    const int sites_per_polarization =
        layout.horizontal_count * layout.vertical_count;
    const int first_pol_start = 0;
    solver.mutual_impedance_matrix(first_pol_start,
                                   sites_per_polarization,
                                   sites_per_polarization,
                                   2 * sites_per_polarization);
  } else {
    solver.mutual_impedance_matrix();
  }
  return solver.get_mutual_impedance_matrix()(layout.first_index,
                                              layout.second_index);
}

} // namespace mc_cases

namespace two_wire {

using mc_cases::SweepAxis;

struct TwoWireResult {
  mc_cases::Complex value;
  bool finite;
  double dx_lambda;
  double dy_lambda;
  double dz_lambda;
};

[[nodiscard]] emsolver::AntennaPanel
make_two_wire_panel(SweepAxis axis, double spacing_lambda, int alpha_0_deg);

[[nodiscard]] TwoWireResult
solve_two_wire(SweepAxis axis, double spacing_lambda, int alpha_0_deg,
               int alpha_1_deg, int current_samples);

} // namespace two_wire

namespace two_wire {

emsolver::AntennaPanel make_two_wire_panel(SweepAxis axis,
                                           double spacing_lambda,
                                           int alpha_0_deg) {
  emsolver::AntennaPanel panel;
  panel.frequencies = {static_cast<float>(mc_cases::kFrequencyHz)};
  panel.reference_freq = mc_cases::kFrequencyHz;
  panel.thetas.resize(mc_cases::kThetaSamples);
  for (int index = 0; index < mc_cases::kThetaSamples; ++index) {
    panel.thetas[index] = static_cast<float>(
        mc_cases::kPi * index / (mc_cases::kThetaSamples - 1));
  }
  panel.phis = {0.0f, static_cast<float>(0.5 * mc_cases::kPi)};
  panel.num_loc_antenna_horz = axis == SweepAxis::Horizontal ? 2 : 1;
  panel.num_loc_antenna_vert = axis == SweepAxis::Vertical ? 2 : 1;
  panel.antenna_spacing_horz =
      (axis == SweepAxis::Horizontal ? spacing_lambda : 0.0) *
      mc_cases::kWavelength * 100.0 * (1.0 - 1.0e-12);
  panel.antenna_spacing_vert =
      (axis == SweepAxis::Vertical ? spacing_lambda : 0.0) *
      mc_cases::kWavelength * 100.0 * (1.0 - 1.0e-12);
  panel.antenna_roll_angle_first_polz = alpha_0_deg * mc_cases::kPi / 180.0;
  /* Element 1 angle set later via set_wire_roll_deg. */
  panel.antenna_roll_angle_second_polz = 0.0;
  panel.dual_polarized = false;
  return panel;
}

TwoWireResult solve_two_wire(SweepAxis axis, double spacing_lambda,
                             int alpha_0_deg, int alpha_1_deg,
                             int current_samples) {
  array_wire::ArrayWire solver(
      make_two_wire_panel(axis, spacing_lambda, alpha_0_deg),
      current_samples);
  solver.set_wire_roll_deg(1, static_cast<double>(alpha_1_deg));

  const std::vector<double> displacement = solver.get_displacement(0, 1);
  const mc_cases::Complex value = solver.mutual_impedance_pair(0, 1);
  const bool finite =
      std::isfinite(value.real()) && std::isfinite(value.imag());
  return {value, finite, displacement[0] / mc_cases::kWavelength,
          displacement[1] / mc_cases::kWavelength,
          displacement[2] / mc_cases::kWavelength};
}

} // namespace two_wire


/*
 * mutual_impedance_reference_tests: sliding-curve checks vs NEC2C fixtures
 * (T01 vs in-tree closed form). Curves are generated, never hand-edited:
 *   python3 tools/local_nec_reference/generate_nec_table.py \
 *       --build-dir build-cpu --nec <nec2c> --check
 */
namespace mutual_impedance_reference_tests_ns {

namespace {

using emsolver::AntennaPanel;
using Complex = std::complex<double>;

using mc_cases::kContactMarginLambda;
using mc_cases::kFrequencyHz;
using mc_cases::kGeometryToleranceLambda;
using mc_cases::kMomRelativeTolerance;
using mc_cases::kWavelength;
using mom_constants::Dipole;
using mc_cases::kZeroAbsoluteToleranceOhm;
using mc_cases::SweepAxis;
constexpr int kNCurrent = mc_cases::kCurrentSamples;
constexpr int kNTheta = mc_cases::kThetaSamples;
constexpr double kClosedFormRelativeTolerance = 0.005;

struct ReferencePoint {
  double slide_lambda;
  Complex impedance_ohm;
};

using Curve = std::array<ReferencePoint, 20>;

constexpr Curve kT01ParallelH0{{
    {0.05, {71.61, 24.25}},   {0.10, {67.29, 7.53}},
    {0.15, {60.39, -7.09}},   {0.20, {51.36, -19.16}},
    {0.25, {40.76, -28.33}},  {0.30, {29.24, -34.41}},
    {0.35, {17.49, -37.39}},  {0.40, {6.21, -37.40}},
    {0.45, {-3.97, -34.76}},  {0.50, {-12.52, -29.91}},
    {0.55, {-19.05, -23.40}}, {0.60, {-23.30, -15.86}},
    {0.65, {-25.20, -7.94}},  {0.70, {-24.85, -0.25}},
    {0.75, {-22.48, 6.63}},   {0.80, {-18.48, 12.25}},
    {0.85, {-13.31, 16.28}},  {0.90, {-7.48, 18.53}},
    {0.95, {-1.54, 18.98}},   {1.00, {4.01, 17.73}},
}};

constexpr Curve kT02CollinearV0{{
    {0.55, {20.278204436553, 2.545799530829}},
    {0.60, {14.669312653457, -4.004395690944}},
    {0.65, {9.706896014489, -7.066825600454}},
    {0.70, {5.482462126974, -8.144719062144}},
    {0.75, {2.046961267518, -7.965171212810}},
    {0.80, {-0.588693882183, -6.989121981140}},
    {0.85, {-2.450938092813, -5.549960944809}},
    {0.90, {-3.598966566152, -3.902757621375}},
    {0.95, {-4.118630882405, -2.244224438599}},
    {1.00, {-4.115306129455, -0.721775295893}},
    {1.05, {-3.706051241863, 0.561198617893}},
    {1.10, {-3.011975328948, 1.541563282634}},
    {1.15, {-2.150829580266, 2.191954207199}},
    {1.20, {-1.230561154000, 2.515903391172}},
    {1.25, {-0.344054359042, 2.542191227643}},
    {1.30, {0.434677503301, 2.318641351122}},
    {1.35, {1.052719135298, 1.905650814881}},
    {1.40, {1.478883491863, 1.369803010199}},
    {1.45, {1.702838940641, 0.777915432394}},
    {1.50, {1.732923111253, 0.191841056110}},
}};

constexpr Curve kT03EchelonHPlus{{
    {0.05, {25.668057545410, 11.152907890191}},
    {0.10, {23.517505107701, 3.129644595329}},
    {0.15, {20.112726872409, -3.616443495897}},
    {0.20, {15.707709026739, -8.879072690003}},
    {0.25, {10.628889961659, -12.519324705514}},
    {0.30, {5.248966644050, -14.484474828972}},
    {0.35, {-0.042852538340, -14.817169806402}},
    {0.40, {-4.871689049162, -13.656485959201}},
    {0.45, {-8.906337467247, -11.230627736956}},
    {0.50, {-11.884770786028, -7.841817163427}},
    {0.55, {-13.633640503951, -3.844582580235}},
    {0.60, {-14.080361220001, 0.380572567921}},
    {0.65, {-13.256709613320, 4.455852016932}},
    {0.70, {-11.293808982409, 8.034625292990}},
    {0.75, {-8.409259605259, 10.827243307499}},
    {0.80, {-4.887070798770, 12.621971103835}},
    {0.85, {-1.052897916522, 13.299366178215}},
    {0.90, {2.753872037990, 12.838899027248}},
    {0.95, {6.208750063741, 11.317102970317}},
    {1.00, {9.028906506819, 8.897747337750}},
}};

constexpr Curve kT04EchelonVPlus{{
    {0.55, {-11.231811035162, -5.335877016330}},
    {0.60, {-10.406171520005, -3.082376131923}},
    {0.65, {-9.418555457437, -1.111330565147}},
    {0.70, {-8.290270686221, 0.556379631369}},
    {0.75, {-7.052186967608, 1.907891782919}},
    {0.80, {-5.742997455236, 2.938238513811}},
    {0.85, {-4.406896840499, 3.650798986001}},
    {0.90, {-3.090845801020, 4.057854097983}},
    {0.95, {-1.841607883643, 4.180862149811}},
    {1.00, {-0.702817914127, 4.050195154111}},
    {1.05, {0.287681080150, 3.704235831144}},
    {1.10, {1.100314604711, 3.187811546615}},
    {1.15, {1.715261158894, 2.550148028406}},
    {1.20, {2.123666278546, 1.842360546066}},
    {1.25, {2.327902714042, 1.114793771809}},
    {1.30, {2.341109831331, 0.414365894342}},
    {1.35, {2.186021914645, -0.217869575419}},
    {1.40, {1.893185558189, -0.748762274217}},
    {1.45, {1.498715736736, -1.154556321657}},
    {1.50, {1.041741842117, -1.421738770176}},
}};

constexpr Curve kT09OrthogonalH0{{
    {0.05, {0.0, 0.0}}, {0.10, {0.0, 0.0}}, {0.15, {0.0, 0.0}},
    {0.20, {0.0, 0.0}}, {0.25, {0.0, 0.0}}, {0.30, {0.0, 0.0}},
    {0.35, {0.0, 0.0}}, {0.40, {0.0, 0.0}}, {0.45, {0.0, 0.0}},
    {0.50, {0.0, 0.0}}, {0.55, {0.0, 0.0}}, {0.60, {0.0, 0.0}},
    {0.65, {0.0, 0.0}}, {0.70, {0.0, 0.0}}, {0.75, {0.0, 0.0}},
    {0.80, {0.0, 0.0}}, {0.85, {0.0, 0.0}}, {0.90, {0.0, 0.0}},
    {0.95, {0.0, 0.0}}, {1.00, {0.0, 0.0}},
}};

constexpr Curve kT10OrthogonalV0{{
    {0.55, {0.0, 0.0}}, {0.60, {0.0, 0.0}}, {0.65, {0.0, 0.0}},
    {0.70, {0.0, 0.0}}, {0.75, {0.0, 0.0}}, {0.80, {0.0, 0.0}},
    {0.85, {0.0, 0.0}}, {0.90, {0.0, 0.0}}, {0.95, {0.0, 0.0}},
    {1.00, {0.0, 0.0}}, {1.05, {0.0, 0.0}}, {1.10, {0.0, 0.0}},
    {1.15, {0.0, 0.0}}, {1.20, {0.0, 0.0}}, {1.25, {0.0, 0.0}},
    {1.30, {0.0, 0.0}}, {1.35, {0.0, 0.0}}, {1.40, {0.0, 0.0}},
    {1.45, {0.0, 0.0}}, {1.50, {0.0, 0.0}},
}};

constexpr Curve kT11OrthogonalHPlus{{
    {0.05, {-2.971450350461, -2.254435942057}},
    {0.10, {-5.793321980384, -4.139619929789}},
    {0.15, {-8.325098601646, -5.355387436001}},
    {0.20, {-10.443782097237, -5.726074359586}},
    {0.25, {-12.051178167381, -5.227582598658}},
    {0.30, {-13.079531842609, -3.975458946429}},
    {0.35, {-13.495150032004, -2.178673582299}},
    {0.40, {-13.299790617610, -0.081952817134}},
    {0.45, {-12.529753296989, 2.079346775701}},
    {0.50, {-11.252758279675, 4.103824157246}},
    {0.55, {-9.562900451547, 5.833485703157}},
    {0.60, {-7.574001022797, 7.155612106727}},
    {0.65, {-5.411914698044, 8.001589468069}},
    {0.70, {-3.206267112908, 8.344302154321}},
    {0.75, {-1.082227101616, 8.194461043868}},
    {0.80, {0.847192964041, 7.595726265918}},
    {0.85, {2.487780407184, 6.618661334861}},
    {0.90, {3.769087985939, 5.353900978188}},
    {0.95, {4.647730560313, 3.904562544544}},
    {1.00, {5.108674877146, 2.378430498229}},
}};

constexpr Curve kT12OrthogonalVPlus{{
    {0.55, {-9.563095904756, 5.833192207259}},
    {0.60, {-7.574419417692, 7.155205688483}},
    {0.65, {-5.412576836579, 8.001247397612}},
    {0.70, {-3.207172771449, 8.344181713881}},
    {0.75, {-1.083325681118, 8.194635486998}},
    {0.80, {0.846017607150, 7.596157031528}},
    {0.85, {2.486622962993, 6.619282552110}},
    {0.90, {3.768056203005, 5.354607282910}},
    {0.95, {4.646898258625, 3.905250391369}},
    {1.00, {5.108070825071, 2.379009110925}},
    {1.05, {5.164178323156, 0.880787412128}},
    {1.10, {4.852966240965, -0.494320671505}},
    {1.15, {4.233206635831, -1.666853709770}},
    {1.20, {3.379374164072, -2.577375028459}},
    {1.25, {2.375513136051, -3.189232206743}},
    {1.30, {1.308808093601, -3.489526565158}},
    {1.35, {0.263289559182, -3.488339646709}},
    {1.40, {-0.685874271870, -3.216375637752}},
    {1.45, {-1.477092795285, -2.721261261228}},
    {1.50, {-2.065792861439, -2.062849324020}},
}};

constexpr Curve kT13ObliqueHPlus{{
    {0.05, {14.709296207317, 12.226919614882}},
    {0.10, {13.904482243333, 10.630088503713}},
    {0.15, {12.626703531437, 8.425054021321}},
    {0.20, {10.966010742905, 6.039294433845}},
    {0.25, {9.038150233944, 3.817719770238}},
    {0.30, {6.975290926151, 1.993972478200}},
    {0.35, {4.915505208402, 0.695833067511}},
    {0.40, {2.991886356507, -0.038664467423}},
    {0.45, {1.322210644026, -0.242358718488}},
    {0.50, {0.000000000000, 0.000000000000}},
    {0.55, {-0.912282939035, 0.569728019142}},
    {0.60, {-1.387362694907, 1.330694203709}},
    {0.65, {-1.434309104460, 2.144013189835}},
    {0.70, {-1.096645617523, 2.880747192513}},
    {0.75, {-0.447632255360, 3.432330655892}},
    {0.80, {0.416850983442, 3.718452984146}},
    {0.85, {1.387147598991, 3.692083694589}},
    {0.90, {2.349634099279, 3.341530370649}},
    {0.95, {3.196617985262, 2.689460829043}},
    {1.00, {3.835518917097, 1.789107101042}},
}};

constexpr Curve kT14ObliqueVPlus{{
    {0.55, {0.912282939035, -0.569728019142}},
    {0.60, {1.387362694907, -1.330694203709}},
    {0.65, {1.434309104460, -2.144013189835}},
    {0.70, {1.096645617523, -2.880747192513}},
    {0.75, {0.447632255360, -3.432330655891}},
    {0.80, {-0.416850983442, -3.718452984146}},
    {0.85, {-1.387147598990, -3.692083694589}},
    {0.90, {-2.349634099279, -3.341530370649}},
    {0.95, {-3.196617985262, -2.689460829043}},
    {1.00, {-3.835518917097, -1.789107101041}},
    {1.05, {-4.196492242153, -0.718038281641}},
    {1.10, {-4.237937690636, 0.429952511221}},
    {1.15, {-3.949343665879, 1.554033662951}},
    {1.20, {-3.351386073812, 2.555870944101}},
    {1.25, {-2.493296242674, 3.348651817021}},
    {1.30, {-1.447794867380, 3.864838237404}},
    {1.35, {-0.304051773167, 4.062002914667}},
    {1.40, {0.840670232169, 3.926292148894}},
    {1.45, {1.889904715533, 3.473250375679}},
    {1.50, {2.756616715802, 2.745995413214}},
}};

constexpr Curve kT15Oblique045HPlus{{
    {0.05, {13.796955229300, -6.620990894246}},
    {0.10, {10.024327502794, -10.195066828766}},
    {0.15, {5.703200820339, -12.877690209783}},
    {0.20, {1.104143777426, -14.413037336563}},
    {0.25, {-3.477839183192, -14.689559710028}},
    {0.30, {-7.745155897240, -13.720330894889}},
    {0.35, {-11.419944672168, -11.623038567005}},
    {0.40, {-14.265074565548, -8.599193906824}},
    {0.45, {-16.102133027827, -4.912364184645}},
    {0.50, {-16.824941376733, -0.865391623000}},
    {0.55, {-16.407496611788, 3.223102089996}},
    {0.60, {-14.905689102629, 7.042176627593}},
    {0.65, {-12.452652598376, 10.310854518448}},
    {0.70, {-9.248105656117, 12.797869125460}},
    {0.75, {-5.542556887992, 14.337480844173}},
    {0.80, {-1.617723750359, 14.840206630324}},
    {0.85, {2.235107581207, 14.297839061704}},
    {0.90, {5.737359752366, 12.782238463868}},
    {0.95, {8.645051258997, 10.437394973177}},
    {1.00, {10.766392487170, 7.466581715837}},
}};

constexpr Curve kT16Oblique045VPlus{{
    {0.55, {-15.193372582622, 1.958983002676}},
    {0.60, {-13.188662889789, 4.355137042549}},
    {0.65, {-10.909980294237, 6.248353587969}},
    {0.70, {-8.468511969118, 7.594431686162}},
    {0.75, {-5.980674363785, 8.379919995888}},
    {0.80, {-3.561129917800, 8.620960791262}},
    {0.85, {-1.316098818595, 8.360826033102}},
    {0.90, {0.662643328406, 7.666072133464}},
    {0.95, {2.302657272165, 6.621602193603}},
    {1.00, {3.554367619383, 5.324797335250}},
    {1.05, {4.392976379743, 3.879225170189}},
    {1.10, {4.818743814244, 2.388142715360}},
    {1.15, {4.855614326892, 0.948373196570}},
    {1.20, {4.548370140636, -0.355120061632}},
    {1.25, {3.958580750281, -1.453693950493}},
    {1.30, {3.159634140633, -2.298201195262}},
    {1.35, {2.231242877770, -2.860686016046}},
    {1.40, {1.253830170097, -3.134599797564}},
    {1.45, {0.303188394837, -3.133574931861}},
    {1.50, {-0.554230474908, -2.888910165081}},
}};

struct CurveSpec {
  mc_cases::McCase instance;
  const Curve *reference;
  const char *id;
  const char *name;
  SweepAxis sweep_axis;
  double fixed_horizontal_lambda;
  double fixed_vertical_lambda;
  int ny;
  int nz;
  bool dual;
  double first_pol_angle_deg;
  double second_pol_angle_deg;
  int first_index;
  int second_index;
  bool check_closed_form;
};

AntennaPanel make_panel(const CurveSpec &spec, double slide_lambda) {
  return mc_cases::make_panel(spec.instance, slide_lambda);
}

double relative_error(Complex actual, Complex expected) {
  return std::abs(actual - expected) / std::abs(expected);
}

struct WorstError {
  double value = -1.0;
  double slide_lambda = 0.0;
  Complex expected{};
  Complex actual{};
};

void record_worst(WorstError &worst, double error, const ReferencePoint &point,
                  Complex actual) {
  if (error > worst.value) {
    worst.value = error;
    worst.slide_lambda = point.slide_lambda;
    worst.expected = point.impedance_ohm;
    worst.actual = actual;
  }
}

bool geometry_matches(const array_wire::ArrayWire &solver,
                      const CurveSpec &spec, double slide_lambda) {
  return mc_cases::geometry_matches(solver, spec.instance, slide_lambda);
}

bool panel_pair_too_close(const array_wire::ArrayWire &solver,
                          const CurveSpec &spec, double margin_lambda) {
  return mc_cases::panel_pair_too_close(
      solver, spec.instance.layout, spec.instance.alpha_0_deg,
      spec.instance.alpha_1_deg, margin_lambda);
}

void print_worst(const CurveSpec &spec, const char *implementation,
                 const char *scale, const WorstError &worst, double tolerance) {
  MOM_LOG_INFO() << std::fixed << std::setprecision(6) << "  " << spec.id << ' '
                 << implementation << " worst " << scale
                 << " error=" << worst.value
                 << " at slide=" << worst.slide_lambda << " lambda expected=("
                 << worst.expected.real() << ", " << worst.expected.imag()
                 << ") ohm actual=(" << worst.actual.real() << ", "
                 << worst.actual.imag() << ") ohm tolerance=" << tolerance;
}

bool validate_curve(const CurveSpec &spec) {
  bool geometry_ok = true;
  bool finite_ok = true;
  bool mom_ok = true;
  bool closed_form_ok = true;
  WorstError worst_mom;
  WorstError worst_closed_form;
  int skipped = 0;
  int touching = 0;
  int evaluated = 0;
  double first_legal_slide = 0.0;

  for (const ReferencePoint &point : *spec.reference) {
    array_wire::ArrayWire solver(make_panel(spec, point.slide_lambda),
                                  kNCurrent);
    if (!geometry_matches(solver, spec, point.slide_lambda)) {
      geometry_ok = false;
      continue;
    }
    if (panel_pair_too_close(solver, spec, 0.0)) {
      ++skipped;
      continue;
    }
    if (panel_pair_too_close(solver, spec, kContactMarginLambda)) {
      ++touching;
    }
    if (evaluated == 0) {
      first_legal_slide = point.slide_lambda;
    }
    ++evaluated;

    if (spec.dual) {
      const int sites_per_polarization = spec.ny * spec.nz;
      const int first_pol_start = 0;
      solver.mutual_impedance_matrix(first_pol_start,
                                     sites_per_polarization,
                                     sites_per_polarization,
                                     2 * sites_per_polarization);
    } else {
      solver.mutual_impedance_matrix();
    }
    const Complex mom = solver.get_mutual_impedance_matrix()(spec.first_index,
                                                             spec.second_index);
    if (!std::isfinite(mom.real()) || !std::isfinite(mom.imag())) {
      MOM_LOG_INFO() << "  " << spec.id
                     << " MoM non-finite at slide=" << point.slide_lambda
                     << " lambda";
      finite_ok = false;
      continue;
    }

    const mc_cases::Comparison comparison = mc_cases::compare_to_reference(
        mom, point.impedance_ohm, mc_cases::kMomRelativeTolerance);
    record_worst(worst_mom, comparison.error, point, mom);
    mom_ok = mom_ok && comparison.passed;

    if (spec.check_closed_form) {
      solver.mutual_impedance_closed_form();
      const Complex closed_form = solver.get_mutual_impedance_matrix()(
          spec.first_index, spec.second_index);
      if (!std::isfinite(closed_form.real()) ||
          !std::isfinite(closed_form.imag())) {
        MOM_LOG_INFO() << "  " << spec.id << " closed-form non-finite at slide="
                       << point.slide_lambda << " lambda";
        finite_ok = false;
        continue;
      }
      const double closed_form_error =
          relative_error(closed_form, point.impedance_ohm);
      record_worst(worst_closed_form, closed_form_error, point, closed_form);
      closed_form_ok =
          closed_form_ok && closed_form_error <= kClosedFormRelativeTolerance;
    }
  }

  if (skipped > 0) {
    MOM_LOG_INFO() << std::fixed << std::setprecision(2) << "  " << spec.id
                   << " skipped " << skipped
                   << " unphysical sweep points (wires overlap or touch); "
                      "evaluated "
                   << evaluated << " from slide=" << first_legal_slide
                   << " lambda";
  }
  if (touching > 0) {
    MOM_LOG_INFO() << "  " << spec.id << " note: " << touching
                   << " evaluated points have a pair in end-to-end contact "
                      "(permitted by validate_wire_pair, not interpenetrating)";
  }
  if (evaluated == 0) {
    MOM_LOG_INFO() << "  " << spec.id
                   << " has no physically realizable sweep point";
    return false;
  }
  if (!geometry_ok) {
    MOM_LOG_INFO() << "  " << spec.id
                   << " geometry does not match reference coordinates";
  }
  if (!finite_ok) {
    MOM_LOG_INFO() << "  " << spec.id << " produced a non-finite impedance";
  }
  /* Self-compare only to read off the metric for the report label. */
  const mc_cases::Comparison front_comparison = mc_cases::compare_to_reference(
      spec.reference->front().impedance_ohm,
      spec.reference->front().impedance_ohm, mc_cases::kMomRelativeTolerance);
  const bool absolute_metric =
      front_comparison.metric == mc_cases::ErrorMetric::AbsoluteOhm;
  print_worst(spec, "MoM", absolute_metric ? "absolute" : "relative", worst_mom,
              front_comparison.tolerance);
  if (spec.check_closed_form) {
    print_worst(spec, "closed-form", "relative", worst_closed_form,
                kClosedFormRelativeTolerance);
  }
  return geometry_ok && finite_ok && mom_ok && closed_form_ok;
}

const Curve *reference_curve(const std::string &id) {
  static const std::map<std::string, const Curve *> curves{
      {"T01", &kT01ParallelH0},      {"T02", &kT02CollinearV0},
      {"T03", &kT03EchelonHPlus},    {"T04", &kT04EchelonVPlus},
      {"T09", &kT09OrthogonalH0},    {"T10", &kT10OrthogonalV0},
      {"T11", &kT11OrthogonalHPlus}, {"T12", &kT12OrthogonalVPlus},
      {"T13", &kT13ObliqueHPlus},    {"T14", &kT14ObliqueVPlus},
      {"T15", &kT15Oblique045HPlus}, {"T16", &kT16Oblique045VPlus},
  };
  const auto match = curves.find(id);
  return match == curves.end() ? nullptr : match->second;
}

const std::vector<CurveSpec> &tests() {
  static const std::vector<CurveSpec> specs = [] {
    std::vector<CurveSpec> built;
    for (const mc_cases::McCase &entry : mc_cases::case_matrix()) {
      const Curve *curve = reference_curve(entry.id);
      if (curve == nullptr) {
        throw std::runtime_error(std::string("no fixture curve for case ") +
                                 entry.id);
      }
      built.push_back(
          {entry, curve, entry.id, entry.name, entry.sweep_axis,
           entry.fixed_horizontal_lambda, entry.fixed_vertical_lambda,
           entry.layout.horizontal_count, entry.layout.vertical_count,
           entry.layout.dual_polarized, static_cast<double>(entry.alpha_0_deg),
           static_cast<double>(entry.alpha_1_deg), entry.layout.first_index,
           entry.layout.second_index, entry.check_closed_form});
    }
    return built;
  }();
  return specs;
}

void write_json_complex(std::ostream &out, const Complex &value) {
  if (std::isfinite(value.real()) && std::isfinite(value.imag())) {
    out << "{\"re\":" << value.real() << ",\"im\":" << value.imag() << '}';
  } else {
    out << "null";
  }
}

void write_json_number(std::ostream &out, double value) {
  if (std::isfinite(value)) {
    out << value;
  } else {
    out << "null";
  }
}

bool is_t01(const CurveSpec &spec) { return std::string(spec.id) == "T01"; }

std::vector<double> report_slides(const CurveSpec &spec) {
  return mc_cases::report_slide_positions(spec.instance);
}

const char *reference_kind(const CurveSpec &spec) {
  return is_t01(spec) ? "In-tree closed form (mutual_impedance_closed_form)"
                      : "Literature reference";
}

bool export_json(const std::string &path) {
  std::ofstream out(path);
  if (!out) {
    MOM_LOG_ERROR() << "cannot open JSON output: " << path;
    return false;
  }

  out << std::setprecision(15);
  out << "{\n  \"metadata\":{\"frequency_hz\":" << kFrequencyHz
      << ",\"n_current\":" << kNCurrent << ",\"theta_samples\":" << kNTheta
      << ",\"mom_relative_tolerance\":" << kMomRelativeTolerance
      << ",\"zero_absolute_tolerance_ohm\":" << kZeroAbsoluteToleranceOhm
      << ",\"closed_form_relative_tolerance\":" << kClosedFormRelativeTolerance
      << "},\n  \"tests\":[\n";

  for (std::size_t test_index = 0; test_index < tests().size(); ++test_index) {
    const CurveSpec &spec = tests()[test_index];
    const bool use_closed_form_reference = is_t01(spec);
    const std::vector<double> slides = report_slides(spec);
    bool passed = true;

    if (test_index != 0) {
      out << ",\n";
    }
    out << "    {\"id\":\"" << spec.id << "\",\"name\":\"" << spec.name
        << "\",\"first_pol_angle_deg\":" << spec.first_pol_angle_deg
        << ",\"second_pol_angle_deg\":" << spec.second_pol_angle_deg
        << ",\"delta_alpha_deg\":"
        << std::abs(spec.second_pol_angle_deg - spec.first_pol_angle_deg)
        << ",\"reference_kind\":\"" << reference_kind(spec)
        << "\",\"closed_form_checked\":"
        << (spec.check_closed_form ? "true" : "false")
        << ",\"geometry\":{\"sweep_axis\":\""
        << (spec.sweep_axis == SweepAxis::Horizontal ? "horizontal"
                                                     : "vertical")
        << "\",\"fixed_horizontal_lambda\":" << spec.fixed_horizontal_lambda
        << ",\"fixed_vertical_lambda\":" << spec.fixed_vertical_lambda
        << ",\"ny\":" << spec.ny << ",\"nz\":" << spec.nz
        << ",\"dual\":" << (spec.dual ? "true" : "false")
        << ",\"first_index\":" << spec.first_index
        << ",\"second_index\":" << spec.second_index
        << ",\"wire_length_lambda\":0.5"
        << ",\"cross_pol_x_offset_lambda\":" << (spec.dual ? 0.01 : 0.0)
        << "},\"points\":[\n";

    for (std::size_t point_index = 0; point_index < slides.size();
         ++point_index) {
      const double slide_lambda = slides[point_index];
      array_wire::ArrayWire solver(make_panel(spec, slide_lambda), kNCurrent);
      const bool geometry_ok = geometry_matches(solver, spec, slide_lambda);
      passed = passed && geometry_ok;

      if (spec.dual) {
        const int sites_per_polarization = spec.ny * spec.nz;
        const int first_pol_start = 0;
        solver.mutual_impedance_matrix(first_pol_start,
                                       sites_per_polarization,
                                       sites_per_polarization,
                                       2 * sites_per_polarization);
      } else {
        solver.mutual_impedance_matrix();
      }

      const Complex mom = solver.get_mutual_impedance_matrix()(
          spec.first_index, spec.second_index);
      const bool mom_finite =
          std::isfinite(mom.real()) && std::isfinite(mom.imag());

      Complex closed_form{std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::quiet_NaN()};
      double closed_form_error = std::numeric_limits<double>::quiet_NaN();
      bool closed_form_finite = false;
      if (spec.check_closed_form) {
        solver.mutual_impedance_closed_form();
        closed_form = solver.get_mutual_impedance_matrix()(spec.first_index,
                                                           spec.second_index);
        closed_form_finite = std::isfinite(closed_form.real()) &&
                             std::isfinite(closed_form.imag());
      }

      Complex reference;
      if (use_closed_form_reference) {
        reference = closed_form;
        if (closed_form_finite) {
          closed_form_error = 0.0;
        }
        passed = passed && closed_form_finite;
      } else {
        reference = (*spec.reference)[point_index].impedance_ohm;
        if (spec.check_closed_form && closed_form_finite) {
          closed_form_error = relative_error(closed_form, reference);
        }
        if (spec.check_closed_form) {
          passed = passed && closed_form_finite &&
                   closed_form_error <= kClosedFormRelativeTolerance;
        }
      }

      const bool reference_finite =
          std::isfinite(reference.real()) && std::isfinite(reference.imag());
      const mc_cases::Comparison comparison = mc_cases::compare_to_reference(
          mom, reference, mc_cases::kMomRelativeTolerance);
      const double mom_error = comparison.error;
      /* Same skip criterion as validate_curve. */
      const bool skipped = panel_pair_too_close(solver, spec, 0.0);
      passed = passed && (skipped || comparison.passed);

      if (point_index != 0) {
        out << ",\n";
      }
      out << "      {\"slide_lambda\":" << slide_lambda << ",\"reference\":";
      write_json_complex(out, reference);
      out << ",\"mom\":";
      write_json_complex(out, mom);
      out << ",\"closed_form\":";
      write_json_complex(out, closed_form);
      out << ",\"mom_error\":";
      write_json_number(out, mom_error);
      out << ",\"closed_form_error\":";
      write_json_number(out, closed_form_error);
      out << ",\"geometry_ok\":" << (geometry_ok ? "true" : "false")
          << ",\"skipped\":" << (skipped ? "true" : "false")
          << ",\"error_metric\":\""
          << (comparison.metric == mc_cases::ErrorMetric::AbsoluteOhm
                  ? "absolute_ohm"
                  : "relative")
          << "\",\"tolerance_usage_percent\":";
      write_json_number(out, comparison.tolerance_usage_percent);
      out << '}';
    }

    out << "\n    ],\"passed\":" << (passed ? "true" : "false") << '}';
  }
  out << "\n  ]\n}\n";
  return out.good();
}

} // namespace

int run(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "--json") {
    return export_json(argv[2]) ? 0 : 2;
  }
  const std::string selected = argc > 1 ? argv[1] : "";
  int failures = 0;
  int executed = 0;
  for (const CurveSpec &test : tests()) {
    if (!selected.empty() && selected != test.id) {
      continue;
    }
    ++executed;
    const bool passed = validate_curve(test);
    MOM_LOG_INFO() << (passed ? "PASS " : "FAIL ") << test.id << ' '
                   << test.name;
    failures += passed ? 0 : 1;
  }

  if (executed == 0) {
    MOM_LOG_INFO() << "unknown test id: " << selected;
    return 2;
  }
  MOM_LOG_INFO() << "summary: " << (executed - failures) << '/' << executed
                 << " passed";
  return failures == 0 ? 0 : 1;
}

} // namespace mutual_impedance_reference_tests_ns

/*
 * frequency_scaling: the fixture cases are defined in wavelengths, so the
 * solver must reproduce them at any frequency. Runs the full T01..T16 set at
 * 1..6 GHz; a failure at one frequency means a constant fixed in metres leaked.
 */
namespace frequency_scaling_ns {

int run(int /*argc*/, char **argv) {
  const double frequencies_hz[] = {1.0e9, 2.0e9, 3.0e9, 3.6e9, 4.5e9, 6.0e9};
  int failures = 0;
  for (const double f : frequencies_hz) {
    mc_cases::set_frequency_hz(f);
    MOM_LOG_INFO() << "== " << f / 1e9 << " GHz";
    const int rc = mutual_impedance_reference_tests_ns::run(1, argv);
    failures += rc == 0 ? 0 : 1;
  }
  mc_cases::set_frequency_hz(3.6e9);
  MOM_LOG_INFO() << "frequency_scaling: " << failures << " failing frequencies";
  return failures == 0 ? 0 : 1;
}

} // namespace frequency_scaling_ns

/*
 * two_wire_case_test: Z[0,1] independent of other wires in the panel
 * (mutual_impedance_pair reads only wires[idx0], wires[idx1]), plus reciprocity
 * and reflection invariance of the two-wire system.
 */
namespace two_wire_case_test_ns {

namespace {

bool expect_true(bool condition, const std::string &label) {
  if (condition) {
    return true;
  }
  MOM_LOG_ERROR() << label << ": expected true";
  return false;
}

bool expect_near(double actual, double expected, double tolerance,
                 const std::string &label) {
  if (std::abs(actual - expected) <= tolerance) {
    return true;
  }
  MOM_LOG_ERROR() << label << ": expected " << expected << " +/- " << tolerance
                  << ", got " << actual;
  return false;
}

std::complex<double> padded_mutual_z(two_wire::SweepAxis axis,
                                     double spacing_lambda, int alpha_0_deg,
                                     int alpha_1_deg, int extra_elements,
                                     int current_samples) {
  emsolver::AntennaPanel panel =
      two_wire::make_two_wire_panel(axis, spacing_lambda, alpha_0_deg);
  if (axis == two_wire::SweepAxis::Horizontal) {
    panel.num_loc_antenna_horz += extra_elements;
  } else {
    panel.num_loc_antenna_vert += extra_elements;
  }
  array_wire::ArrayWire solver(panel, current_samples);
  solver.set_wire_roll_deg(1, static_cast<double>(alpha_1_deg));
  return solver.mutual_impedance_pair(0, 1);
}

bool test_padding_does_not_change_the_measured_pair() {
  bool passed = true;
  const struct {
    two_wire::SweepAxis axis;
    double spacing;
    int alpha_0;
    int alpha_1;
  } cases[] = {
      {two_wire::SweepAxis::Horizontal, 0.5, 0, 90},
      {two_wire::SweepAxis::Horizontal, 0.5, 15, -75},
      {two_wire::SweepAxis::Vertical, 0.8, -45, 45},
      {two_wire::SweepAxis::Vertical, 0.6, 0, 0},
      {two_wire::SweepAxis::Horizontal, 0.3, 20, -50},
  };
  for (const auto &spec : cases) {
    const two_wire::TwoWireResult baseline = two_wire::solve_two_wire(
        spec.axis, spec.spacing, spec.alpha_0, spec.alpha_1, 50);
    for (int extra : {1, 2, 6}) {
      const std::complex<double> padded =
          padded_mutual_z(spec.axis, spec.spacing, spec.alpha_0, spec.alpha_1,
                          extra, 50);
      const std::string label =
          "axis=" +
          std::string(spec.axis == two_wire::SweepAxis::Horizontal ? "h"
                                                                   : "v") +
          " spacing=" + std::to_string(spec.spacing) + " alpha=(" +
          std::to_string(spec.alpha_0) + "," + std::to_string(spec.alpha_1) +
          ") +" + std::to_string(extra) + " unmeasured wires";
      passed &= expect_near(padded.real(), baseline.value.real(), 1.0e-10,
                            label + " real");
      passed &= expect_near(padded.imag(), baseline.value.imag(), 1.0e-10,
                            label + " imag");
    }
  }
  return passed;
}

bool test_dx_is_always_zero() {
  bool passed = true;
  /* 0.4 is the smallest spacing clearing wires_overlap for (10, -30) deg. */
  for (double spacing : {0.4, 0.9, 1.4}) {
    for (auto axis : {two_wire::SweepAxis::Horizontal,
                      two_wire::SweepAxis::Vertical}) {
      const two_wire::TwoWireResult result =
          two_wire::solve_two_wire(axis, spacing, 10, -30, 50);
      passed &= expect_near(result.dx_lambda, 0.0, 1.0e-10,
                            "dx at spacing=" + std::to_string(spacing));
    }
  }
  return passed;
}

bool test_angle_override_actually_changes_the_result() {
  const auto same = two_wire::solve_two_wire(
      two_wire::SweepAxis::Horizontal, 0.5, 0, 0, 50);
  const auto different = two_wire::solve_two_wire(
      two_wire::SweepAxis::Horizontal, 0.5, 0, 60, 50);
  return expect_true(
      std::abs(same.value - different.value) > 1.0,
      "overriding element 1's angle must change the measured impedance");
}

bool test_zero_spacing_with_differing_angles_is_unrealizable() {
  const double co_located_lambda = 0.0;
  const double alpha_0_deg = 20.0;
  const double alpha_1_deg = -50.0;
  const bool overlaps =
      array_wire::wires_overlap(co_located_lambda,
                                co_located_lambda,
                                co_located_lambda,
                                alpha_0_deg,
                                alpha_1_deg,
                                mom_constants::Dipole::kLengthLambda,
                                mom_constants::Dipole::kRadiusLambda);
  return expect_true(
      overlaps, "co-located, differing angles must be flagged as overlapping");
}

std::complex<double> ordered_mutual_z(two_wire::SweepAxis axis,
                                      double spacing_lambda, int alpha_0_deg,
                                      int alpha_1_deg, int driven,
                                      int current_samples) {
  array_wire::ArrayWire solver(
      two_wire::make_two_wire_panel(axis, spacing_lambda, alpha_0_deg),
      current_samples);
  solver.set_wire_roll_deg(0, static_cast<double>(alpha_0_deg));
  solver.set_wire_roll_deg(1, static_cast<double>(alpha_1_deg));
  return driven == 0 ? solver.mutual_impedance_pair(0, 1)
                     : solver.mutual_impedance_pair(1, 0);
}

/*
 * Reciprocity Z(0,1) == Z(1,0). Caught the e_rho_near_field_halfwave prefactor
 * (30 vs eta/4pi) defect. Tolerance 5e-3 sits above the shipped-settings
 * residual
 * (~1e-3, quadrature + asymmetric regularizers) and below every pre-fix gap.
 */
bool test_reciprocity_of_the_measured_pair() {
  bool passed = true;
  const double tolerance = 5.0e-3;
  const struct {
    two_wire::SweepAxis axis;
    double spacing;
    int alpha_0;
    int alpha_1;
    double gap_with_the_defect;
  } cases[] = {
      {two_wire::SweepAxis::Horizontal, 0.25, 30, 60, 2.47e-2},
      {two_wire::SweepAxis::Horizontal, 0.25, 15, 40, 1.17e-2},
      {two_wire::SweepAxis::Vertical, 0.25, 45, 75, 1.52e-2},
      {two_wire::SweepAxis::Horizontal, 0.45, 10, 65, 1.28e-2},
      {two_wire::SweepAxis::Horizontal, 0.45, 45, 75, 1.37e-2},
  };
  /* 0.15 lambda excluded: close-range regularizer residual 2.4e-2 alone. */
  for (const auto &spec : cases) {
    const std::complex<double> forward = ordered_mutual_z(
        spec.axis, spec.spacing, spec.alpha_0, spec.alpha_1, 0, 50);
    const std::complex<double> reverse = ordered_mutual_z(
        spec.axis, spec.spacing, spec.alpha_0, spec.alpha_1, 1, 50);
    const std::string label =
        "reciprocity axis=" +
        std::string(spec.axis == two_wire::SweepAxis::Horizontal ? "h" : "v") +
        " spacing=" + std::to_string(spec.spacing) + " alpha=(" +
        std::to_string(spec.alpha_0) + "," + std::to_string(spec.alpha_1) +
        "), pre-fix gap was " + std::to_string(spec.gap_with_the_defect);
    passed &=
        expect_near(std::abs(forward - reverse), 0.0, tolerance, label);
  }
  return passed;
}

/*
 * Reflection about the 45 deg line of the y-z plane:
 *   Z_h(a0, a1) == Z_v(90 - a0, 90 - a1)   (90 - a taken literally)
 * With reciprocity: h(a0,a1), h(a1,a0), v(90-a0,90-a1), v(90-a1,90-a0)
 * collapse to one value. Pairs must be asymmetric and not sum to 90.
 */
bool test_four_way_reflection_invariance() {
  bool passed = true;
  const double tolerance = 5.0e-3;
  /* Reflection leg is a relabeling of the same integral: exact. */
  const double reflection_tolerance = 1.0e-6;
  const struct {
    double spacing;
    int alpha_0;
    int alpha_1;
    double spread_with_the_defect;
  } cases[] = {
      {0.25, 30, 60, 2.47e-2},
      {0.25, 15, 40, 1.17e-2},
      {0.45, 10, 65, 1.28e-2},
      {0.25, 45, 75, 3.90e-2},
      {0.45, 30, 60, 1.22e-2},
  };
  /* Every pre-fix spread >= 2x tolerance: 5/5 fail with the defect restored. */
  for (const auto &spec : cases) {
    const std::string label =
        "invariance spacing=" + std::to_string(spec.spacing) + " alpha=(" +
        std::to_string(spec.alpha_0) + "," + std::to_string(spec.alpha_1) +
        "), pre-fix spread was " + std::to_string(spec.spread_with_the_defect);
    const std::complex<double> legs[4] = {
        two_wire::solve_two_wire(two_wire::SweepAxis::Horizontal, spec.spacing,
                                 spec.alpha_0, spec.alpha_1, 50)
            .value,
        two_wire::solve_two_wire(two_wire::SweepAxis::Horizontal, spec.spacing,
                                 spec.alpha_1, spec.alpha_0, 50)
            .value,
        two_wire::solve_two_wire(two_wire::SweepAxis::Vertical, spec.spacing,
                                 90 - spec.alpha_0, 90 - spec.alpha_1, 50)
            .value,
        two_wire::solve_two_wire(two_wire::SweepAxis::Vertical, spec.spacing,
                                 90 - spec.alpha_1, 90 - spec.alpha_0, 50)
            .value,
    };
    double spread = 0.0;
    for (const auto &first : legs) {
      for (const auto &second : legs) {
        spread = std::max(spread, std::abs(first - second));
      }
    }
    passed &= expect_near(spread, 0.0, tolerance, label + " four-way spread");
    passed &= expect_near(std::abs(legs[0] - legs[2]), 0.0,
                          reflection_tolerance, label + " reflection leg");
    passed &= expect_near(std::abs(legs[1] - legs[3]), 0.0,
                          reflection_tolerance,
                          label + " reflection leg (exchanged)");
  }
  return passed;
}

bool test_geometry_matches_the_requested_spacing() {
  bool passed = true;
  const auto horizontal = two_wire::solve_two_wire(
      two_wire::SweepAxis::Horizontal, 0.65, 0, 30, 50);
  passed &= expect_near(horizontal.dy_lambda, 0.65, 1.0e-10, "horizontal dy");
  passed &= expect_near(horizontal.dz_lambda, 0.0, 1.0e-10, "horizontal dz");
  const auto vertical = two_wire::solve_two_wire(
      two_wire::SweepAxis::Vertical, 0.65, 0, 30, 50);
  passed &= expect_near(vertical.dz_lambda, 0.65, 1.0e-10, "vertical dz");
  passed &= expect_near(vertical.dy_lambda, 0.0, 1.0e-10, "vertical dy");
  return passed;
}

} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  bool passed = true;
  passed &= test_padding_does_not_change_the_measured_pair();
  passed &= test_zero_spacing_with_differing_angles_is_unrealizable();
  passed &= test_dx_is_always_zero();
  passed &= test_angle_override_actually_changes_the_result();
  passed &= test_geometry_matches_the_requested_spacing();
  passed &= test_reciprocity_of_the_measured_pair();
  passed &= test_four_way_reflection_invariance();

  if (!passed) {
    return 1;
  }
  MOM_LOG_INFO() << "Two-wire case tests: PASS";
  return 0;
}

} // namespace two_wire_case_test_ns

/* dump_case_matrix: shared case matrix as JSON for the python reference
   generators. `geometry_tests dump_case_matrix > matrix.json` */
namespace dump_case_matrix_ns {

namespace {

const char *axis_name(mc_cases::SweepAxis axis) {
  return axis == mc_cases::SweepAxis::Horizontal ? "horizontal" : "vertical";
}

void write_layout(std::ostream &output, const mc_cases::PanelLayout &layout) {
  output << "{\"name\":\"" << layout.name
         << "\",\"horizontal_count\":" << layout.horizontal_count
         << ",\"vertical_count\":" << layout.vertical_count
         << ",\"dual_polarized\":" << (layout.dual_polarized ? "true" : "false")
         << ",\"first_index\":" << layout.first_index
         << ",\"second_index\":" << layout.second_index << '}';
}

void write_slides(std::ostream &output, const mc_cases::SlideGrid &grid) {
  output << "{\"start_lambda\":" << grid.start_lambda
         << ",\"end_lambda\":" << grid.end_lambda
         << ",\"step_lambda\":" << grid.step_lambda << '}';
}

} // namespace

int run(int /*argc*/, char ** /*argv*/) {
  std::ostream &output = std::cout;
  output << std::setprecision(15);
  output << "{\"constants\":{\"frequency_hz\":" << mc_cases::kFrequencyHz
         << ",\"wavelength_m\":" << mc_cases::kWavelength
         << ",\"wire_length_lambda\":" << mom_constants::Dipole::kLengthLambda
         << ",\"wire_radius_lambda\":" << mom_constants::Dipole::kRadiusLambda
         << ",\"cross_polarization_depth_lambda\":"
         << mom_constants::Dipole::kCrossPolarizationDepthLambda
         << ",\"current_samples\":" << mc_cases::kCurrentSamples
         << ",\"mom_relative_tolerance\":" << mc_cases::kMomRelativeTolerance
         << ",\"zero_absolute_tolerance_ohm\":"
         << mc_cases::kZeroAbsoluteToleranceOhm
         << ",\"zero_reference_threshold_ohm\":"
         << mc_cases::kZeroReferenceThresholdOhm
         << ",\"minimum_angle_deg\":" << mc_cases::kMinimumAngleDeg
         << ",\"maximum_angle_deg\":" << mc_cases::kMaximumAngleDeg
         << "},\"cases\":[";

  bool first = true;
  for (const mc_cases::McCase &instance : mc_cases::case_matrix()) {
    if (!first) {
      output << ',';
    }
    first = false;
    output << "{\"id\":\"" << instance.id << "\",\"name\":\"" << instance.name
           << "\",\"layout\":";
    write_layout(output, instance.layout);
    output << ",\"sweep_axis\":\"" << axis_name(instance.sweep_axis)
           << "\",\"fixed_horizontal_lambda\":"
           << instance.fixed_horizontal_lambda
           << ",\"fixed_vertical_lambda\":" << instance.fixed_vertical_lambda
           << ",\"alpha_0_deg\":" << instance.alpha_0_deg
           << ",\"alpha_1_deg\":" << instance.alpha_1_deg << ",\"slides\":";
    write_slides(output, instance.slides);
    output << ",\"report_step_lambda\":" << instance.report_step_lambda
           << ",\"check_closed_form\":"
           << (instance.check_closed_form ? "true" : "false")
           << ",\"family_key\":\"" << mc_cases::family_key_of(instance)
           << "\"}";
  }

  output << "],\"families\":[";
  first = true;
  for (const mc_cases::SweepFamily &family : mc_cases::sweep_families()) {
    if (!first) {
      output << ',';
    }
    first = false;
    output << "{\"key\":\"" << family.key << "\",\"title\":\"" << family.title
           << "\",\"layout\":";
    write_layout(output, family.layout);
    output << ",\"sweep_axis\":\"" << axis_name(family.sweep_axis)
           << "\",\"fixed_horizontal_lambda\":"
           << family.fixed_horizontal_lambda
           << ",\"fixed_vertical_lambda\":" << family.fixed_vertical_lambda
           << ",\"slides\":";
    write_slides(output, family.slides);
    output << '}';
  }
  output << "]}\n";
  return 0;
}

} // namespace dump_case_matrix_ns

int main(int argc, char **argv) {
  /* Optional leading --freq-hz <hz>: run any subcommand off the 3.6 GHz
     default, so the engine-only matrix can be swept from the shell. */
  if (argc >= 3 && std::string(argv[1]) == "--freq-hz") {
    mc_cases::set_frequency_hz(std::stod(argv[2]));
    argv[2] = argv[0];
    argv += 2;
    argc -= 2;
  }
  if (argc < 2) {
    MOM_LOG_ERROR() << "usage: " << argv[0]
                    << " [--freq-hz <hz>] <mutual_impedance_reference_tests|"
                       "two_wire_case_test|dump_case_matrix|frequency_scaling> "
                       "[test args...]";
    return 2;
  }

  const std::string name = argv[1];
  std::vector<char *> sub_argv;
  sub_argv.push_back(argv[0]);
  for (int i = 2; i < argc; ++i)
    sub_argv.push_back(argv[i]);
  const int sub_argc = static_cast<int>(sub_argv.size());

  if (name == "mutual_impedance_reference_tests")
    return mutual_impedance_reference_tests_ns::run(sub_argc, sub_argv.data());
  if (name == "two_wire_case_test")
    return two_wire_case_test_ns::run(sub_argc, sub_argv.data());
  if (name == "dump_case_matrix")
    return dump_case_matrix_ns::run(sub_argc, sub_argv.data());
  if (name == "frequency_scaling")
    return frequency_scaling_ns::run(sub_argc, sub_argv.data());

  MOM_LOG_ERROR() << "unknown test: " << name;
  return 2;
}
