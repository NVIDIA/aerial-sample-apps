// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "array_wire.h"
#include "aerial_mc_api.h"
#include "mom_logger.h"
#include "mom_constants.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef ASIM_MC_ENABLE_CUDA
#include "eep_cuda.h"
#endif

#define q(n, t, v, l2ez, half_length_m)                                        \
  (std::max(((v) + (n) * (l2ez) / 2 + (t) * (half_length_m)),                  \
            mom_constants::Integration::kCoordinateFloor))
#define p(m, t, rho, l2ey, half_length_m)                                      \
  (std::max(((rho) + (m) * (l2ey) / 2 + (t) * (half_length_m)),                \
            mom_constants::Integration::kCoordinateFloor))
#define d_kron(x) ((x) == 0 ? 1 : 0) // Kronecker Delta

constexpr double radians = M_PI / 180.0;
using mom_constants::ClosedForm;
using mom_constants::Dipole;
using mom_constants::Panel;
using mom_constants::Physics;
constexpr std::complex<double> kImaginaryUnit = Physics::kImaginaryUnit;

namespace {

// Wire axis for roll angle a: the solver rotates the reference frame, so the
// axis is u(-a). Snapping removes the cos(pi/2) residue.
constexpr double kRhoFloorFraction = 1e-12;
// Segment parameter range for the closest-approach search, and the cosine
// range the wire-axis dot product is clamped to.
constexpr double kParameterMin = 0.0;
constexpr double kParameterMax = 1.0;
constexpr double kCosineMin = -1.0;
constexpr double kCosineMax = 1.0;

Eigen::Vector3d wire_axis(const double angle) {
  const auto snap = [](const double v) {
    return std::abs(v) < 1e-12 ? 0.0 : v;
  };
  return Eigen::Vector3d(0.0, snap(-std::sin(angle)), snap(std::cos(angle)));
}

double segment_distance_squared(const Eigen::Vector3d &first_start,
                                const Eigen::Vector3d &first_end,
                                const Eigen::Vector3d &second_start,
                                const Eigen::Vector3d &second_end) {
  const Eigen::Vector3d first_direction = first_end - first_start;
  const Eigen::Vector3d second_direction = second_end - second_start;
  const Eigen::Vector3d relative_start = first_start - second_start;
  const double first_length_squared = first_direction.squaredNorm();
  const double second_length_squared = second_direction.squaredNorm();
  const double second_projection = second_direction.dot(relative_start);
  const double epsilon = std::numeric_limits<double>::epsilon();
  double first_parameter = 0.0;
  double second_parameter = 0.0;

  if (first_length_squared <= epsilon && second_length_squared <= epsilon) {
    return relative_start.squaredNorm();
  }
  if (first_length_squared <= epsilon) {
    second_parameter = std::clamp(second_projection / second_length_squared,
                                  kParameterMin,
                                  kParameterMax);
  } else {
    const double first_projection = first_direction.dot(relative_start);
    if (second_length_squared <= epsilon) {
      first_parameter = std::clamp(-first_projection / first_length_squared,
                                   kParameterMin,
                                   kParameterMax);
    } else {
      const double direction_dot = first_direction.dot(second_direction);
      const double denominator = first_length_squared * second_length_squared -
                                 direction_dot * direction_dot;
      if (denominator > epsilon) {
        first_parameter =
            std::clamp((direction_dot * second_projection -
                        first_projection * second_length_squared) /
                           denominator,
                       kParameterMin, kParameterMax);
      }
      second_parameter = (direction_dot * first_parameter + second_projection) /
                         second_length_squared;
      if (second_parameter < 0.0) {
        second_parameter = 0.0;
        first_parameter = std::clamp(-first_projection / first_length_squared,
                                     kParameterMin,
                                     kParameterMax);
      } else if (second_parameter > 1.0) {
        second_parameter = 1.0;
        first_parameter = std::clamp((direction_dot - first_projection) /
                                         first_length_squared,
                                     kParameterMin, kParameterMax);
      }
    }
  }

  const Eigen::Vector3d closest_offset = relative_start +
                                         first_parameter * first_direction -
                                         second_parameter * second_direction;
  return closest_offset.squaredNorm();
}

} // namespace

namespace array_wire {

bool wires_overlap(double dx_lambda, double dy_lambda, double dz_lambda,
                   double alpha_0_deg, double alpha_1_deg,
                   double wire_length_lambda, double wire_radius_lambda) {
  const double half_length =
      std::max(0.0, 0.5 * wire_length_lambda - wire_radius_lambda);
  const double alpha_0 = alpha_0_deg * radians;
  const double alpha_1 = alpha_1_deg * radians;
  const Eigen::Vector3d first_axis(0.0, std::sin(alpha_0), std::cos(alpha_0));
  const Eigen::Vector3d second_axis(0.0, std::sin(alpha_1), std::cos(alpha_1));
  const Eigen::Vector3d first_start = -half_length * first_axis;
  const Eigen::Vector3d first_end = half_length * first_axis;
  const Eigen::Vector3d second_center(dx_lambda, dy_lambda, dz_lambda);
  const Eigen::Vector3d second_start =
      second_center - half_length * second_axis;
  const Eigen::Vector3d second_end = second_center + half_length * second_axis;
  const double distance = std::sqrt(segment_distance_squared(first_start,
                                                            first_end,
                                                            second_start,
                                                            second_end));
  return distance <
         2.0 * wire_radius_lambda - Panel::kContactToleranceLambda;
}

namespace {
[[noreturn]] void reject_configuration(const std::string &message) {
  MOM_LOG_ERROR() << "Configuration rejected: " << message;
  throw std::invalid_argument(message);
}

double first_frequency(const emsolver::AntennaPanel &panel) {
  if (panel.frequencies.empty()) {
    reject_configuration(
        "array_wire: panel.frequencies must contain at least one frequency");
  }
  if (panel.frequencies.size() != 1) {
    reject_configuration(
        "array_wire: exactly one frequency is supported per computation");
  }
  const double freq_hz = panel.frequencies[0];
  // Everything downstream divides by the frequency; a non-positive or
  // non-finite value reaches Eigen as a negative or NaN array size.
  if (!std::isfinite(freq_hz) || freq_hz <= 0.0) {
    reject_configuration(
        "array_wire: panel.frequencies[0] must be finite and positive, got " +
        std::to_string(freq_hz));
  }
  if (freq_hz < Panel::kMinFrequencyHz || freq_hz > Panel::kMaxFrequencyHz) {
    reject_configuration(
        "array_wire: panel.frequencies[0] is outside the supported band of " +
        std::to_string(Panel::kMinFrequencyHz / 1e9) + " to " +
        std::to_string(Panel::kMaxFrequencyHz / 1e9) + " GHz, got " +
        std::to_string(freq_hz / 1e9) + " GHz");
  }
  MOM_LOG_DEBUG() << "Configuration frequency validation: passed, "
                  << freq_hz / 1e9 << " GHz";
  return freq_hz;
}

void require_spacing(const double spacing_cm, const char *name) {
  // A spacing is a centre-to-centre distance. Negative used to be accepted and
  // silently answered as the mirrored lattice, which hides a sign error in the
  // caller rather than reporting it.
  if (!std::isfinite(spacing_cm) || spacing_cm < 0.0) {
    reject_configuration(std::string("array_wire: panel.") + name +
                         " must be finite and non-negative, got " +
                         std::to_string(spacing_cm));
  }
}

void require_finite_scalar(const double value, const char *name) {
  // A non-finite spacing or roll propagates silently: every wire position
  // becomes NaN, the impedance matrix comes back all-NaN, and the caller gets
  // a pattern of zeros rather than an error.
  if (!std::isfinite(value)) {
    reject_configuration(std::string("array_wire: panel.") + name +
                         " must be finite");
  }
}

void require_finite_grid(const std::vector<float> &angles_rad,
                         const char *name) {
  for (const float angle_rad : angles_rad) {
    if (!std::isfinite(angle_rad)) {
      reject_configuration(std::string("array_wire: panel.") + name +
                           " must be finite");
    }
  }
}

// Called after size, finite-value and uniformity checks.
void require_angular_resolution(const std::vector<float> &angles,
                                const char *name) {
  const double first = angles.front();
  const double last = angles.back();
  const double intervals = static_cast<double>(angles.size() - 1);
  const double step = std::abs(last - first) / intervals;
  // Average over the span to avoid float jitter between adjacent samples.
  // Allow endpoint representation error at exactly 0.5 degrees.
  const double tolerance = std::numeric_limits<float>::epsilon() *
                           std::max(std::abs(first), std::abs(last)) / intervals;
  if (step == 0.0 || step + tolerance < Panel::kMinAngularStep_rad) {
    reject_configuration(std::string("array_wire: panel.") + name +
                         " angular step must be at least 0.5 degrees, got " +
                         std::to_string(step / radians) + " degrees");
  }
  MOM_LOG_DEBUG() << "Configuration " << name
                  << " resolution validation: passed, " << step / radians
                  << " degrees (minimum 0.5 degrees)";
}
} // namespace

array_wire::ArrayWire::ArrayWire(const emsolver::AntennaPanel &panel,
                                 int n_current_override)
    : medium(first_frequency(panel)), freq_hz(medium.freq_hz),
      wavelength_m(medium.wavelength_m), k(medium.k), eta(medium.eta) {
  if (panel.thetas.size() < 3) {
    reject_configuration(
        "array_wire: panel.thetas needs >= 3 elevation samples; with two "
        "samples every abscissa of the reaction and radiated-power integrals "
        "is a zero of sin(theta), so the mutual terms vanish and the radiated "
        "power comes out zero or negative");
  }
  require_finite_grid(panel.thetas, "thetas");
  {
    // dtheta_rad is derived from the first two samples and reused everywhere.
    // panel.thetas is float, so a uniform grid still jitters per step; the
    // tolerance sits well above that and well below a real non-uniform grid.
    const double step0 = panel.thetas[1] - panel.thetas[0];
    for (size_t i = 1; i + 1 < panel.thetas.size(); ++i) {
      const double step = panel.thetas[i + 1] - panel.thetas[i];
      if (abs(step - step0) > Panel::kUniformGridRelTol * abs(step0)) {
        reject_configuration(
            "array_wire: panel.thetas must be uniformly spaced (dtheta_rad "
            "assumes a constant step)");
      }
    }
  }
  require_angular_resolution(panel.thetas, "thetas");
  if (panel.phis.size() < 2) {
    reject_configuration("array_wire: panel.phis needs >= 2 azimuth "
                         "samples (used for dphi_rad)");
  }
  require_finite_grid(panel.phis, "phis");
  require_spacing(panel.antenna_spacing_horz, "antenna_spacing_horz");
  require_spacing(panel.antenna_spacing_vert, "antenna_spacing_vert");
  require_finite_scalar(panel.antenna_roll_angle_first_polz,
                        "antenna_roll_angle_first_polz");
  if (panel.dual_polarized) {
    require_finite_scalar(panel.antenna_roll_angle_second_polz,
                          "antenna_roll_angle_second_polz");
  }
  {
    // Same uniform-step requirement as thetas above.
    const double step0 = panel.phis[1] - panel.phis[0];
    for (size_t i = 1; i + 1 < panel.phis.size(); ++i) {
      const double step = panel.phis[i + 1] - panel.phis[i];
      if (abs(step - step0) > Panel::kUniformGridRelTol * abs(step0)) {
        reject_configuration(
            "array_wire: panel.phis must be uniformly spaced (dphi_rad assumes "
            "a constant step)");
      }
    }
  }
  require_angular_resolution(panel.phis, "phis");
  if (panel.num_loc_antenna_horz <= 0 || panel.num_loc_antenna_vert <= 0) {
    reject_configuration("array_wire: antenna dimensions must be positive");
  }
  MOM_LOG_DEBUG() << "Configuration angle-grid validation: passed, "
                  << panel.thetas.size() << " theta x " << panel.phis.size()
                  << " phi";
  MOM_LOG_DEBUG() << "Configuration spacing validation: passed, "
                  << panel.antenna_spacing_horz << " x "
                  << panel.antenna_spacing_vert << " cm";
  MOM_LOG_DEBUG() << "Configuration dimension validation: passed, "
                  << panel.num_loc_antenna_horz << " x "
                  << panel.num_loc_antenna_vert;
  length_m = Dipole::kLengthLambda * wavelength_m;
  half_length_m = 0.5 * length_m;
  radius_m = Dipole::kRadiusLambda * wavelength_m;
  far_field_distance_m = Panel::kFarFieldDistance_m;
  n_theta = static_cast<int>(panel.thetas.size());
  theta_axis.resize(n_theta);
  for (int i = 0; i < n_theta; i++) {
    theta_axis(i) = panel.thetas[i];
  }
  dtheta_rad = theta_axis(1) - theta_axis(0);
  n_phi = static_cast<int>(panel.phis.size());
  phi_axis.resize(n_phi);
  for (int i = 0; i < n_phi; i++) {
    phi_axis(i) = panel.phis[i];
  }
  dphi_rad = phi_axis(1) - phi_axis(0);
  theta_max_rad = M_PI_2;
  phi_max_rad = 0;
  // Roll angles are counter-clockwise.
  roll_first_pol_rad =
      panel.antenna_roll_angle_first_polz;
  roll_second_pol_rad =
      panel.antenna_roll_angle_second_polz;
  dual_polarized = panel.dual_polarized;
  if (dual_polarized) {
    // Modulo pi: a dipole axis repeats every 180 degrees. Tolerance keeps
    // exactly 30 legal (0 and 150 folds one ULP below M_PI / 6).
    double separation = std::fmod(
        std::abs(roll_first_pol_rad - roll_second_pol_rad), M_PI);
    separation = std::min(separation, M_PI - separation);
    if (separation < Panel::kMinPolarizationSeparation_rad -
                         Panel::kRollSeparationTolerance_rad) {
      reject_configuration(
          "array_wire: dual_polarized panel needs its two roll angles at "
          "least 30 degrees apart (modulo 180); got " +
          std::to_string(roll_first_pol_rad * 180.0 / M_PI) + " and " +
          std::to_string(roll_second_pol_rad * 180.0 / M_PI) +
          " degrees, " + std::to_string(separation * 180.0 / M_PI) +
          " degrees apart");
    }
  }
  MOM_LOG_DEBUG() << "Configuration polarization validation: passed, "
                  << (dual_polarized ? "dual" : "single");
  MOM_LOG_INFO() << "Configuration accepted: "
                 << panel.num_loc_antenna_horz << "x"
                 << panel.num_loc_antenna_vert
                 << (dual_polarized ? " dual" : " single") << ", "
                 << freq_hz / 1e9 << " GHz, grid " << panel.thetas.size()
                 << "x" << panel.phis.size();
  z_full_domain_m = Eigen::ArrayXd::LinSpaced(
      mom_constants::Integration::kReactionSamples, -half_length_m, half_length_m);
  z_full_domain_step_m = length_m / (mom_constants::Integration::kReactionSamples - 1.0);

  n_horizontal = panel.num_loc_antenna_horz;
  n_vertical = panel.num_loc_antenna_vert;
  n_elements = n_vertical * n_horizontal;
  if (dual_polarized) {
    n_elements = n_elements * 2;
  }
  using mom_constants::Integration;
  /* The wire is kLengthLambda long at every frequency, so a fixed sample count
     is already a fixed density per wavelength. Scaling it by frequency made the
     discretization, and with it the impedance matrix, frequency dependent for a
     geometry defined purely in wavelengths. */
  n_current_samples = Integration::kCurrentSamples;
  if (n_current_override > 0) {
    n_current_samples = n_current_override;
  }

  horz_spacing_m = panel.antenna_spacing_horz / Panel::kCentimetresPerMetre;
  vert_spacing_m = panel.antenna_spacing_vert / Panel::kCentimetresPerMetre;
  crosspol_offset_m = Dipole::kCrossPolarizationDepthLambda * wavelength_m;
  vertical_index.resize(n_vertical); // z direction
  vertical_index.setLinSpaced(n_vertical, 1, n_vertical);
  vertical_index = vertical_index - (double)(n_vertical + 1) / 2.0;
  horizontal_index.resize(n_horizontal); // y direction
  horizontal_index.setLinSpaced(n_horizontal, 1, n_horizontal);
  horizontal_index = horizontal_index - (double)(n_horizontal + 1) / 2.0;
  weights.resize(n_elements);
  wire_spec.medium = &medium;
  wire_spec.n_segments = n_current_samples;
  wire_spec.theta_axis = &theta_axis;
  wire_spec.radius_m = radius_m;
  wire_spec.length_m = length_m;
  wire_spec.self_excitation = wire::ExcitationType::DeltaGap;
  wire_spec.feed_voltage_v = Panel::kFeedVoltage_v;
  wire_spec.far_field_distance_m = far_field_distance_m;
  wire_spec.frill_impedance_ohm = Panel::kGeneratorImpedance_ohm;
  wires.emplace_back(&wire_spec);
  for (int i = 0; i < n_elements - 1; ++i) {
    wires.emplace_back(wires[0]);
  }

  if (dual_polarized) {
    place_wires_dual_pol(crosspol_offset_m, horz_spacing_m, vert_spacing_m);
  } else {
    place_wires(crosspol_offset_m, horz_spacing_m, vert_spacing_m);
  }

  z_mutual.resize(n_elements, n_elements);
  z_mutual.setZero();
  z_generator.resize(n_elements, n_elements);
  z_generator.setIdentity();
  z_generator = z_generator * Panel::kGeneratorImpedance_ohm;
  in_prime.resize(n_elements);
  eep_patterns.resize(n_elements);
  for (int i = 0; i < n_elements; i++) // [frequency][angle]
  {
    eep_patterns[i].ampls_phi.resize(1);
    for (auto &innerVec : eep_patterns[i].ampls_phi) {
      innerVec.resize(n_phi *
                      n_theta);
    }
    eep_patterns[i].ampls_theta.resize(1);
    for (auto &innerVec : eep_patterns[i].ampls_theta) {
      innerVec.resize(n_phi *
                      n_theta);
    }
  }
  eep_total.resize(n_phi * n_theta);
}

std::vector<double> array_wire::ArrayWire::get_displacement(int idx0,
                                                            int idx1) const {
  return wires[idx0].get_distance(wires[idx1]);
}

std::vector<double> array_wire::ArrayWire::local_element_positions_m() const {
  /* The EEP is exported per polarization in that polarization's own frame:
     the element pattern is computed for a z_local-directed dipole and E_phi is
     left at zero, and the consumer rotates using the roll angles carried in
     the panel metadata. The element centres must therefore be carried into the
     same frame, which is a rigid rotation of the placed position about x by
     the block's roll. Rotating the y and z pitches separately from the element
     indices, as this used to, is not a rotation: for a square lattice at 45
     degrees it collapsed a 4x4 grid onto 7 points of a line. */
  std::vector<double> positions(2 * (size_t)n_elements);
  const int half_arr = n_elements / 2;
  for (int n = 0; n < n_elements; ++n) {
    const bool second_pol = dual_polarized && n >= half_arr;
    const double roll = second_pol ? roll_second_pol_rad : roll_first_pol_rad;
    /* ---- SOURCE OF THE ELEMENT GEOMETRY: pending decision, one-line switch.
       A (active): the placed centre, i.e. the segment-quantised lattice. The
           pattern and the coupling then describe one identical array.
       B: the requested spacing, unquantised. The EEP then describes the panel
           as the caller specified it and the quantisation stays confined to
           the impedance stage.
       Which is canonical is not settled. The quantisation is inherited from
       the original extraction (87af145) with no comment or doc stating its
       purpose; the working hypothesis is that it keeps the MoM kernel off a
       singular quadrature point, which would make it a numerical device and B
       the right answer. Switch by swapping which pair is assigned below. */
    const double y_source = wires[n].get_position_m()[1]; // A
    const double z_source = wires[n].get_position_m()[2]; // A
    // const int idx = second_pol ? n - half_arr : n;                     // B
    // const int row = idx / n_horizontal, col = idx % n_horizontal;      // B
    // const double y_source = horizontal_index(col) * horz_spacing_m;    // B
    // const double z_source = vertical_index(row) * vert_spacing_m;      // B
    /* ---- end geometry source ---- */

    double y_local = y_source, z_local = z_source;
    library_mom::rotate_plane(y_local, z_local, roll);
    positions[2 * (size_t)n + 0] = y_local;
    positions[2 * (size_t)n + 1] = z_local;
  }
  return positions;
}

bool array_wire::ArrayWire::is_colocated_cross_polar_pair(int first,
                                                          int second) const {
  if (!dual_polarized)
    return false;
  // Elements are stored polarization-major: [0, positions) is the first
  // polarization, [positions, 2 * positions) the second.
  return std::abs(first - second) == n_horizontal * n_vertical;
}

void array_wire::ArrayWire::validate_wire_pair(int first, int second) const {
  if (!is_colocated_cross_polar_pair(first, second)) {
    const std::vector<double> offset = wires[first].get_distance(wires[second]);
    const double pitch_lambda =
        std::sqrt(offset[0] * offset[0] + offset[1] * offset[1] +
                  offset[2] * offset[2]) /
        wavelength_m;
    if (pitch_lambda < Dipole::kMinLatticePitchLambda) {
      reject_configuration(
          "array_wire: antenna elements " + std::to_string(first) + " and " +
          std::to_string(second) + " are " + std::to_string(pitch_lambda) +
          " wavelengths apart, below the minimum lattice pitch of " +
          std::to_string(Dipole::kMinLatticePitchLambda) + " wavelengths");
    }
  }
  // Centerlines shortened by one radius at each end: surface contact is
  // legal, positive conductor overlap is not.
  const std::vector<double> displacement =
      wires[first].get_distance(wires[second]);
  const double first_alpha_deg = wires[first].get_roll_rad() / radians;
  const double second_alpha_deg = wires[second].get_roll_rad() / radians;
  const bool overlap = wires_overlap(displacement[0] / wavelength_m,
                                     displacement[1] / wavelength_m,
                                     displacement[2] / wavelength_m,
                                     first_alpha_deg,
                                     second_alpha_deg,
                                     length_m / wavelength_m,
                                     radius_m / wavelength_m);
  if (overlap) {
    reject_configuration("array_wire: antenna wire segments " +
                         std::to_string(first) + " and " +
                         std::to_string(second) + " overlap");
  }
}

double array_wire::ArrayWire::get_roll_rad(int idx0, int idx1) const {
  return wires[idx0].get_relative_roll_rad(wires[idx1]);
}

void array_wire::ArrayWire::place_wires(double delta_x_m, double delta_y_m,
                                        double delta_z_m) {
  /* Elements sit where the caller asked. Spacing used to be rounded up to a
     whole MoM segment step, which biased every panel outwards by up to one
     step (a 5 cm request at 3.6 GHz was built at 5.1155 cm) while the exported
     CSV still reported the requested value. The rounding protected nothing:
     Wire::get_segment_step_m() had no consumer but the rounding itself, and
     the mutual kernel is independent of the segment count at fixed geometry. */
  const double step_z = delta_z_m;
  const double step_x = delta_x_m;
  const double step_y = delta_y_m;
  for (int i = 0; i < n_elements; i++) {
    int row = i / n_horizontal;       // lexicographic ordering
    int col = i - row * n_horizontal;
    wires[i].place((-(n_horizontal - 1) / 2) * step_x,
                   (horizontal_index(col)) * step_y,
                   (vertical_index(row)) * step_z,
                   roll_first_pol_rad);
  }
}

void array_wire::ArrayWire::place_wires_dual_pol(double delta_x_m,
                                                 double delta_y_m,
                                                 double delta_z_m) {
  // Elements sit where the caller asked; see place_wires.
  const double step_z = delta_z_m;
  const double step_x = delta_x_m;
  const double step_y = delta_y_m;

  for (int i = 0; i < n_elements / 2; i++) {
    int row = i / n_horizontal;
    int col = i % n_horizontal;

    const double first_pol_x_m = 0.0 * step_x;
    const double second_pol_x_m = 1.0 * step_x;
    wires[i].place(first_pol_x_m,
                   (horizontal_index(col)) * step_y,
                   (vertical_index(row)) * step_z,
                   roll_first_pol_rad);
    wires[i + n_elements / 2].place(second_pol_x_m,
                                    (horizontal_index(col)) * step_y,
                                    (vertical_index(row)) * step_z,
                                    roll_second_pol_rad);
  }
}

Eigen::MatrixXcd array_wire::ArrayWire::get_mutual_impedance_matrix() const {
  return z_mutual;
}

std::complex<double> array_wire::ArrayWire::mutual_impedance_pair(int idx0,
                                                                  int idx1) {
  // Z(idx0, idx1): idx0 drives, idx1 is the passive element.
  if (idx0 == idx1)
    return wires[idx0].get_self_impedance();
  validate_wire_pair(idx0, idx1);
  {
    {
      const double a1 = wires[idx0].get_roll_rad();
      const double a2 = wires[idx1].get_roll_rad();
      const Eigen::Vector3d u1 = wire_axis(a1);
      const Eigen::Vector3d u2 = wire_axis(a2);

      std::vector<double> deltas = get_displacement(idx0, idx1);
      const Eigen::Vector3d d(deltas[0], deltas[1], deltas[2]);

      const double u1_dot_u2 = std::clamp(u1.dot(u2), kCosineMin, kCosineMax);
      double h = d.dot(u1);
      const Eigen::Vector3d d_perp = d - h * u1;
      double rho = d_perp.norm();

      std::complex<double> I1_0 = wires[idx0].get_feed_current();

      double yn = 0, zn = 0, dyn = 0;

      // Field point at parameter t on the passive wire: r(t) = d + t*u2.
      const Eigen::Vector3d u2_perp = u2 - u1_dot_u2 * u1;
      Eigen::ArrayXd zfd_vert = h + z_full_domain_m * u1_dot_u2;
      const Eigen::ArrayXd rp_x = d_perp.x() + z_full_domain_m * u2_perp.x();
      const Eigen::ArrayXd rp_y = d_perp.y() + z_full_domain_m * u2_perp.y();
      const Eigen::ArrayXd rp_z = d_perp.z() + z_full_domain_m * u2_perp.z();
      Eigen::ArrayXd ym =
          (rp_x.square() + rp_y.square() + rp_z.square()).sqrt();

      Eigen::ArrayXcd Ez(mom_constants::Integration::kReactionSamples),
          Ey(mom_constants::Integration::kReactionSamples);
      Ez.setZero();
      Ey.setZero();
      library_mom::e_z_near_field_halfwave(Ez,       // Ez
                                           k,        // k
                                           eta,      // eta
                                           half_length_m, // dz
                                           ym,       // rho
                                           zfd_vert, // z_ev
                                           zn,       // z_mid
                                           -half_length_m, // z_prev
                                           half_length_m, // z_post
                                           h,        // pair_h
                                           rho);     // pair_rho
      // Per-point axial coordinate (same zfd_vert as the axial term): a frozen
      // centre-to-centre h manufactures a 1/rho pole for tilted pairs.
      library_mom::e_rho_near_field_halfwave(Ey,       // Erho
                                             k,        // k
                                             eta,      // eta
                                             half_length_m, // Delta_L
                                             ym,       // ym
                                             zfd_vert, // zm
                                             yn,       // yn
                                             dyn,      // dy
                                             zn,       // zn
                                             half_length_m, // dz
                                             h,        // pair_h
                                             rho);     // pair_rho

      // E . u2 = E_z*(u1.u2) + E_rho*(rperp(t).u2 / rho(t)).
      const double rho_floor = kRhoFloorFraction * wavelength_m;
      const Eigen::ArrayXd proj =
          (rp_x * u2.x() + rp_y * u2.y() + rp_z * u2.z()) / ym.max(rho_floor);
      Eigen::ArrayXcd E_inc = (Ez * u1_dot_u2 + Ey * proj) * I1_0;

      // Induced-EMF reaction integral against the assumed half-wave sinusoid,
      // s(0) = sin(k*length_m/2) = 1 at the feed; the terminal current cancels
      // analytically. Valid for resonant half-wave dipoles (length_m = 0.5 *
      // wavelength_m).
      const Eigen::ArrayXd s_assumed = (k * (half_length_m - z_full_domain_m.abs())).sin();
      return -((E_inc / I1_0) * s_assumed).sum() * z_full_domain_step_m;
    }
  }
}

void array_wire::ArrayWire::mutual_impedance_matrix() {
  const int first_row = 0;
  const int first_col = 0;
  mutual_impedance_matrix(first_row,
                          n_elements,
                          first_col,
                          n_elements);
}

void array_wire::ArrayWire::mutual_impedance_matrix(int start_idx0,
                                                    int end_idx0,
                                                    int start_idx1,
                                                    int end_idx1) {
  /* Block-Toeplitz fill: n = p % n_horizontal fast, m = p / n_horizontal slow,
     Z depends only on (dm, dn). Cross-polar Z is odd in dn, so rows p = 0 and p
     = n_horizontal - 1 both serve as sources; dm < 0 comes from reciprocity
     Z(-dm,-dn) == Z(dm,dn). */
  const int rows = end_idx0 - start_idx0;
  const int cols = end_idx1 - start_idx1;

  // (dm, dn) indexes one polarization lattice, so each range must stay inside
  // one polarization block; mutual_impedance_matrix_dual_pol() splits a
  // dual-pol panel into blocks.
  const int block = n_horizontal * n_vertical;
  if (rows > block || cols > block ||
      start_idx0 / block != (end_idx0 - 1) / block ||
      start_idx1 / block != (end_idx1 - 1) / block) {
    reject_configuration(
        "array_wire::mutual_impedance_matrix: block spans more than one "
        "polarization; "
        "use mutual_impedance_matrix_dual_pol() for a dual-polarized panel");
  }

  // Generating set G[dm][dn + n_horizontal - 1], dm in [0, n_vertical), dn in
  // (-n_horizontal, n_horizontal).
  const std::complex<double> zero(0.0, 0.0);
  std::vector<std::vector<std::complex<double>>> G(
      n_vertical,
      std::vector<std::complex<double>>(2 * n_horizontal - 1, zero));
  const int sources[2] = {0, n_horizontal - 1};
  const int n_sources = (n_horizontal > 1) ? 2 : 1;
  for (int s = 0; s < n_sources; ++s) {
    const int p = sources[s];
    for (int q = 0; q < cols; ++q) {
      const int dm = q / n_horizontal -
                     p / n_horizontal; // p / n_horizontal == 0 for both sources
      const int dn = q % n_horizontal - p % n_horizontal;
      G[dm][dn + n_horizontal - 1] =
          mutual_impedance_pair(start_idx0 + p, start_idx1 + q);
    }
  }

  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      int dm = c / n_horizontal - r / n_horizontal;
      int dn = c % n_horizontal - r % n_horizontal;
      if (dm < 0) { // reciprocity: Z(-dm, -dn) == Z(dm, dn)
        dm = -dm;
        dn = -dn;
      }
      z_mutual(start_idx0 + r, start_idx1 + c) = G[dm][dn + n_horizontal - 1];
    }
  }
}

void array_wire::ArrayWire::mutual_impedance_matrix_dual_pol() {
  // Dual-pol Z in three blocks; block 1,0 follows from reciprocity.
  const int Nhalf = n_elements / 2;

  const int first = 0;
  // block 0,0
  mutual_impedance_matrix(first,
                          Nhalf,
                          first,
                          Nhalf);

  // block 1,1
  mutual_impedance_matrix(Nhalf,
                          n_elements,
                          Nhalf,
                          n_elements);

  // block 0,1
  mutual_impedance_matrix(first,
                          Nhalf,
                          Nhalf,
                          n_elements);

  // Block 1,0: reciprocity makes it the transpose of block 0,1, not a copy.
  z_mutual.block(Nhalf, 0, Nhalf, Nhalf) =
      z_mutual.block(0, Nhalf, Nhalf, Nhalf).transpose();
}

// Closed-form Z(idx0, idx1), idx0 active. Parallel/collinear/echelon: Balanis,
// Antenna Theory 8.6, p. 472-473. Skew: "Simple Formula and Its Exact Analytic
// Solution of Mutual Impedance for Nonplanar-Skew Dipoles".
void array_wire::ArrayWire::mutual_impedance_closed_form() {
  for (int idx0 = 0; idx0 < n_elements; idx0++) {
    for (int idx1 = idx0; idx1 < n_elements; idx1++) {
      if (idx0 == idx1)
        z_mutual(idx0, idx1) = wires[idx0].get_self_impedance();
      else {
        double R21i, X21i;
        std::vector<double> deltas = get_displacement(idx0, idx1);
        // Balanis forms take unsigned separations.
        for (double &d : deltas)
          d = abs(d);
        double rho = sqrt(deltas[1] * deltas[1] +
                          deltas[0] * deltas[0]);
        double v = deltas[2];
        double a1 = wires[idx0].get_roll_rad();
        library_mom::rotate_plane(deltas[1], deltas[2],
                                  -a1); // clockwise rotation
        deltas[1] = abs(deltas[1]);
        deltas[2] = abs(deltas[2]);

        v = deltas[2];
        rho = sqrt(deltas[1] * deltas[1] +
                   deltas[0] * deltas[0]);
        double delta_alpha = get_roll_rad(idx0, idx1);

        //  1->Parallel
        if (delta_alpha < ClosedForm::kParallelTilt_rad &&
            v < ClosedForm::kParallelOffsetLambda * wavelength_m) {
          double s2 = sqrt(rho * rho + length_m * length_m);
          double Si_1, Ci_1, Si_2, Ci_2, Si_3, Ci_3;
          library_mom::sine_cosine_integrals(k * rho, Si_1, Ci_1);
          library_mom::sine_cosine_integrals(k * (s2 + length_m), Si_2, Ci_2);
          library_mom::sine_cosine_integrals(k * (s2 - length_m), Si_3, Ci_3);
          double R21m = library_mom::near_field_prefactor(eta) * (2.0 * Ci_1 - Ci_2 - Ci_3);
          double X21m = library_mom::near_field_prefactor(eta) * (-2.0 * Si_1 + Si_2 + Si_3);
          R21i = R21m / (sin(k * half_length_m) * sin(k * half_length_m));
          X21i = X21m / (sin(k * half_length_m) * sin(k * half_length_m));
          // 2->Co-linear: needs rho == 0 and h > length_m; positive rho is
          // echelon.
        } else if (delta_alpha < ClosedForm::kParallelTilt_rad && rho == 0.0 &&
                   v > length_m) {
          double h = v;
          double v0 = k * h;
          double v1 = 2.0 * k * (h + length_m);
          double v2 = 2.0 * k * (h - length_m);
          double v3 = ((h * h) - (length_m * length_m)) / (h * h);
          double Si0, Ci0, Si1, Ci1, Si2, Ci2;
          library_mom::sine_cosine_integrals(2 * v0, Si0, Ci0);
          library_mom::sine_cosine_integrals(v1, Si1, Ci1);
          library_mom::sine_cosine_integrals(v2, Si2, Ci2);
          double R21m = (eta / (8.0 * M_PI)) *
                        (-cos(v0) * (-2.0 * Ci0 + Ci2 + Ci1 - log(v3)) +
                         sin(v0) * (2.0 * Si0 - Si2 - Si1));
          double X21m = (eta / (8.0 * M_PI)) *
                        (-cos(v0) * (2.0 * Si0 - Si2 - Si1) +
                         sin(v0) * (2.0 * Ci0 - Ci2 - Ci1 - log(v3)));
          R21i = R21m / (sin(k * half_length_m) * sin(k * half_length_m));
          X21i = X21m / (sin(k * half_length_m) * sin(k * half_length_m));
          // 3->Echelon, also covers positive-rho pairs with h <= length_m.
        } else if (delta_alpha < ClosedForm::kParallelTilt_rad) {
          double w0 = k * v;
          double w1 = k * (sqrt(rho * rho + v * v) + v);
          double w1p = k * (sqrt(rho * rho + v * v) - v);
          double w2 = k * (sqrt(rho * rho + (v - length_m) * (v - length_m)) +
                           (v - length_m));
          double w2p = k * (sqrt(rho * rho + (v - length_m) * (v - length_m)) -
                            (v - length_m));
          double w3 = k * (sqrt(rho * rho + (v + length_m) * (v + length_m)) +
                           (v + length_m));
          double w3p = k * (sqrt(rho * rho + (v + length_m) * (v + length_m)) -
                            (v + length_m));
          double Si1, Ci1, Si2, Ci2, Si3, Ci3;
          double Sp1, Cp1, Sp2, Cp2, Sp3, Cp3;
          library_mom::sine_cosine_integrals(w1, Si1, Ci1);
          library_mom::sine_cosine_integrals(w1p, Sp1, Cp1);
          library_mom::sine_cosine_integrals(w2, Si2, Ci2);
          library_mom::sine_cosine_integrals(w2p, Sp2, Cp2);
          library_mom::sine_cosine_integrals(w3, Si3, Ci3);
          library_mom::sine_cosine_integrals(w3p, Sp3, Cp3);
          double R21m =
              (eta / (8 * M_PI)) *
              (-cos(w0) * (-2 * Ci1 - 2 * Cp1 + Ci2 + Cp2 + Ci3 + Cp3) +
               sin(w0) * (2 * Si1 - 2 * Sp1 - Si2 + Sp2 - Si3 + Sp3));

          double X21m =
              (eta / (8 * M_PI)) *
              (-cos(w0) * (2 * Si1 + 2 * Sp1 - Si2 - Sp2 - Si3 - Sp3) +
               sin(w0) * (2 * Ci1 - 2 * Cp1 - Ci2 + Cp2 - Ci3 + Cp3));

          R21i = R21m / (sin(k * half_length_m) * sin(k * half_length_m));
          X21i = X21m / (sin(k * half_length_m) * sin(k * half_length_m));
        } else {
          // 4->General (skew)
          double l2ez = length_m * cos(delta_alpha);
          double l2ey = -length_m * sin(delta_alpha);
          double Z21_re = 0.0, Z21_im = 0.0;
          double t1, t2;
          for (int t = -1; t < 2; t++) {
            t1 = (1 + 2 * cos(k * half_length_m)) * d_kron(t) - 1;
            for (int n = -1; n < 2; n++) {
              for (int s1 = 0; s1 < 2; s1++) {
                double q_n_t = q(n, t, v, l2ez, half_length_m);
                double q_o_t = q(0, t, v, l2ez, half_length_m);
                double w0 =
                    std::max(k * sqrt(rho * rho + q_n_t * q_n_t) +
                                 pow(-1, s1) * k * q_n_t,
                             mom_constants::Integration::kCoordinateFloor);
                double w1 =
                    std::max(k * sqrt(rho * rho + q_o_t * q_o_t) +
                                 pow(-1, s1) * k * q_o_t,
                             mom_constants::Integration::kCoordinateFloor);
                double Si0, Ci0, Si1, Ci1;
                library_mom::sine_cosine_integrals(w0, Si0, Ci0);
                library_mom::sine_cosine_integrals(w1, Si1, Ci1);
                t2 = cos(k * q_n_t) * (Ci0 - Ci1) +
                     pow(-1, s1) * sin(k * q_n_t) * (Si0 - Si1);
                Z21_re += t1 * t2;
                t2 = cos(k * q_n_t) * (Si0 - Si1) -
                     pow(-1, s1) * sin(k * q_n_t) * (Ci0 - Ci1);
                Z21_im += t1 * t2;
              }
            }
          }
          Z21_re =
              -library_mom::near_field_prefactor(eta) / 2.0 * Z21_re / (sin(k * half_length_m) * sin(k * l2ez * 0.5));
          Z21_im =
              -library_mom::near_field_prefactor(eta) / 2.0 * Z21_im / (sin(k * half_length_m) * sin(k * l2ez * 0.5));
          std::complex<double> Z21z(Z21_re, -Z21_im);
          Z21_re = 0.0;
          Z21_im = 0.0;
          for (int t = -1; t < 2; t++) {
            for (int m = -1; m < 2; m++) {
              for (int u = 0; u < 2; u++) {
                for (int s1 = 0; s1 < 2; s1++) {
                  double q_o_t = q(0, t, v, l2ez, half_length_m);
                  double p_m_o = p(m, 0, rho, l2ey, half_length_m);
                  double p_o_o = p(0, 0, rho, l2ey, half_length_m);
                  double w0 = std::max(
                      k * sqrt(q_o_t * q_o_t + p_m_o * p_m_o) +
                          pow(-1, u) * k * p_m_o + pow(-1, s1) * k * q_o_t,
                      mom_constants::Integration::kCoordinateFloor);
                  double w1 = std::max(
                      k * sqrt(q_o_t * q_o_t + p_o_o * p_o_o) +
                          pow(-1, u) * k * p_o_o + pow(-1, s1) * k * q_o_t,
                      mom_constants::Integration::kCoordinateFloor);
                  double Si0, Ci0, Si1, Ci1;
                  library_mom::sine_cosine_integrals(w0, Si0, Ci0);
                  library_mom::sine_cosine_integrals(w1, Si1, Ci1);
                  t1 = (1 + 2 * cos(k * half_length_m)) * d_kron(t) - 1;
                  // real part
                  t2 = (pow(-1, u) * pow(-1, s1) *
                        cos(k * (p_m_o + (pow(-1, u) * pow(-1, s1) * q_o_t))) *
                        (Ci0 - Ci1)) +
                       (pow(-1, s1) *
                        sin(k * (p_m_o + (pow(-1, u) * pow(-1, s1)) * q_o_t)) *
                        (Si0 - Si1));
                  Z21_re += t1 * t2;
                  // imaginary part
                  t2 = (pow(-1, u) * pow(-1, s1) *
                        cos(k * (p_m_o + (pow(-1, u) * pow(-1, s1)) * q_o_t)) *
                        (Si0 - Si1)) -
                       (pow(-1, s1) *
                        sin(k * (p_m_o + (pow(-1, u) * pow(-1, s1) * q_o_t))) *
                        (Ci0 - Ci1));
                  Z21_im += -t1 * t2;
                }
              }
            }
          }
          Z21_re =
              -library_mom::near_field_prefactor(eta) / 2.0 * Z21_re / (sin(k * half_length_m) * sin(k * l2ey * 0.5));
          Z21_im =
              -library_mom::near_field_prefactor(eta) / 2.0 * Z21_im / (sin(k * half_length_m) * sin(k * l2ey * 0.5));
          std::complex<double> Z21y(Z21_re, Z21_im);

          R21i = real(Z21y + Z21z);
          X21i = imag(Z21y + Z21z);
        }
        z_mutual(idx0, idx1).real(R21i);
        z_mutual(idx0, idx1).imag(X21i);
      }
      z_mutual(idx1, idx0) = z_mutual(idx0, idx1);
    }
  }
}

std::vector<emsolver::AntennaPattern>
array_wire::ArrayWire::get_antenna_patterns() const {
  return eep_patterns;
}

void array_wire::ArrayWire::embedded_element_patterns() {
  // EEP from the mutual coupling matrix. Kelley, "Analysis of Phased Array
  // Antenna Radiation Pattern Including Mutual Coupling"; Warnick, "Phased
  // Arrays for Radio Astronomy, Remote Sensing, and Satellite Communications".
  Eigen::ArrayXd g_theta = wires[0].radiation_pattern();
  g_theta = g_theta * (eta * 0.5 / M_PI);

  q_matrix.resize(n_elements, n_elements);
  q_matrix.setZero();
  q_matrix = z_generator + z_mutual;
  Eigen::MatrixXcd q_inv =
      q_matrix.inverse();
  const int n_angles_tot = n_phi * n_theta;
  Eigen::ArrayXcd eep_internal(n_angles_tot);
  eep_internal.setZero();

  // Phase table exp(kImaginaryUnit*beamforming_function) depends on (angle,
  // element) only; built once, term-for-term as beamforming_function(),
  // O(n_elements * N_angles).
  const int half_arr = n_elements / 2;
  // Array factor phase is k * (r_hat . r_element), with r_element the placed
  // position carried into the polarization's local frame.
  const std::vector<double> element_pos = local_element_positions_m();
  // Row-major: one angle's n_elements phases are contiguous.
  Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic,
                Eigen::RowMajor>
      phase_table(n_angles_tot, n_elements);
  for (int phi_idx = 0; phi_idx < n_phi; ++phi_idx) {
    const double sin_phi = sin(phi_axis(phi_idx));
    for (int th_idx = 0; th_idx < n_theta; ++th_idx) {
      const double thi = theta_axis(th_idx);
      const double sin_th = sin(thi), cos_th = cos(thi);
      std::complex<double> *row_ptr =
          &phase_table(th_idx * n_phi + phi_idx, 0);
      for (int n = 0; n < n_elements; ++n) {
        const double *position = &element_pos[2 * (size_t)n];
        row_ptr[n] = exp(kImaginaryUnit *
                         (k * (position[0] * sin_th * sin_phi +
                               position[1] * cos_th)));
      }
    }
  }

  // A(angle, exc) = sum_n phase(angle, n) * q_inv(n, exc): one matrix product
  // per polarization block (cross-pol terms are identically zero).
  Eigen::MatrixXcd array_factor(n_angles_tot, n_elements);
  if (dual_polarized) {
    const int rest = n_elements - half_arr;
    array_factor.leftCols(half_arr).noalias() =
        phase_table.leftCols(half_arr) *
        q_inv.topLeftCorner(half_arr, half_arr);
    array_factor.rightCols(rest).noalias() =
        phase_table.rightCols(rest) * q_inv.bottomRightCorner(rest, rest);
  } else {
    array_factor.noalias() = phase_table * q_inv;
  }

  for (int exc_element = 0; exc_element < n_elements;
       exc_element++) {
    eep_internal.setZero();
    double p_rad = 0;
    // in_prime = q_inv * e_{Exc} = column Exc of q_inv.
    in_prime = q_inv.col(exc_element);

    for (int phi_idx = 0; phi_idx < n_phi;
         phi_idx++) {
      for (int th_idx = 0; th_idx < n_theta;
           th_idx++) {
        double thi = theta_axis(th_idx);
        int solid_angle_idx = th_idx * n_phi + phi_idx;

        eep_internal(solid_angle_idx) =
            array_factor(solid_angle_idx, exc_element);

        eep_internal(solid_angle_idx) =
            eep_internal(solid_angle_idx) * g_theta(th_idx);
        eep_internal(solid_angle_idx) = abs(eep_internal(solid_angle_idx)) *
                                        abs(eep_internal(solid_angle_idx));
        // power density integrated over the unit sphere
        p_rad = p_rad + real(eep_internal(solid_angle_idx)) * sin(thi);
      }
    }
    p_rad = p_rad * dtheta_rad * dphi_rad;
    if (p_rad > 0.0) {
      eep_internal = (eep_internal) / (p_rad / (4.0 * M_PI));
      eep_internal = eep_internal.cwiseSqrt();
    } else {
      // Zeroed EEP is finite; downstream checks pass on the guard.
      MOM_LOG_ERROR()
          << "array_wire::embedded_element_patterns: radiated power is "
          << p_rad << " for element " << exc_element
          << "; EEP zeroed. A finite pattern here is the guard, not a "
             "computed result.";
      eep_internal.setZero();
    }

    int row = 0;
    int col = 0;
    int idx_save = 0;
    if (dual_polarized) {
      if (exc_element >= n_elements / 2) {
        row = (exc_element - n_elements / 2) / n_horizontal;
        col = (exc_element - n_elements / 2) % n_horizontal;
        idx_save = (row * 2) + col * (n_vertical * 2) + 1;
      } else {
        row = (exc_element) / n_horizontal;
        col = (exc_element) % n_horizontal;
        idx_save = (row * 2) + col * (n_vertical * 2);
      }

    } else {
      row = (exc_element) / n_horizontal;
      col = (exc_element) % n_horizontal;
      idx_save = row + col * n_vertical;
    }
    for (int i = 0; i < n_phi * n_theta; ++i) {
      eep_patterns[idx_save].ampls_theta[0][i] =
          emsolver::d_complex_h(0.0f, (real(eep_internal(i))));
    }
  }
}

#ifdef ASIM_MC_ENABLE_CUDA
void array_wire::ArrayWire::embedded_element_patterns_gpu() {
  // GPU twin of embedded_element_patterns(): same CPU-side linear algebra, only
  // the O(n_elements^2 * N_angles) angle loop runs on CUDA (eep_cuda).
  Eigen::ArrayXd g_theta = wires[0].radiation_pattern();
  g_theta = g_theta * (eta * 0.5 / M_PI);

  Eigen::MatrixXcd q_mat = z_generator + z_mutual;
  Eigen::MatrixXcd q_inv = q_mat.inverse();

  // Row-major q_inv[n*n_elements + e] = q_inv(n,e).
  std::vector<std::complex<double>> qinv((size_t)n_elements * n_elements);
  for (int n = 0; n < n_elements; ++n)
    for (int e = 0; e < n_elements; ++e)
      qinv[(size_t)n * n_elements + e] = q_inv(n, e);

  std::vector<double> gt(n_theta), th(n_theta), ph(n_phi);
  for (int i = 0; i < n_theta; ++i) {
    gt[i] = g_theta(i);
    th[i] = theta_axis(i);
  }
  for (int i = 0; i < n_phi; ++i)
    ph[i] = phi_axis(i);
  const std::vector<double> pos = local_element_positions_m();

  eep_cuda::EepInputs in;
  in.n_elements = n_elements;
  in.n_horizontal = n_horizontal;
  in.n_vertical = n_vertical;
  in.n_theta = n_theta;
  in.n_phi = n_phi;
  in.dual_polarized = dual_polarized;
  in.k = k;
  in.dtheta_rad = dtheta_rad;
  in.dphi_rad = dphi_rad;
  in.q_inv = qinv.data();
  in.g_theta = gt.data();
  in.theta_axis = th.data();
  in.phi_axis = ph.data();
  in.element_pos_m = pos.data();

  std::vector<double> out;
  eep_cuda::embedded_element_patterns_cuda(in, out);

  // Store using the same idx_save mapping as embedded_element_patterns().
  const int n_ang = n_phi * n_theta;
  for (int exc_element = 0; exc_element < n_elements; ++exc_element) {
    int row = 0, col = 0, idx_save = 0;
    if (dual_polarized) {
      if (exc_element >= n_elements / 2) {
        row = (exc_element - n_elements / 2) / n_horizontal;
        col = (exc_element - n_elements / 2) % n_horizontal;
        idx_save = (row * 2) + col * (n_vertical * 2) + 1;
      } else {
        row = exc_element / n_horizontal;
        col = exc_element % n_horizontal;
        idx_save = (row * 2) + col * (n_vertical * 2);
      }
    } else {
      row = exc_element / n_horizontal;
      col = exc_element % n_horizontal;
      idx_save = row + col * n_vertical;
    }
    for (int i = 0; i < n_ang; ++i) {
      eep_patterns[idx_save].ampls_theta[0][i] = emsolver::d_complex_h(
          0.0f, (float)out[(size_t)exc_element * n_ang + i]);
    }
  }
}
#endif // ASIM_MC_ENABLE_CUDA

} // namespace array_wire
