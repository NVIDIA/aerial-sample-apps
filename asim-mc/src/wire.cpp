// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wire.h"
#include "library_mom.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include "mom_logger.h"
namespace wire {
using mom_constants::Integration;
using mom_constants::Physics;
constexpr std::complex<double> kImaginaryUnit = Physics::kImaginaryUnit;
constexpr int n_gauss = Integration::kGaussPointsPerTriangle;
constexpr int n_overlap_samples = Integration::kOverlapSamples;
Wire::Wire(const WireSpec *spec)
    : spec(spec), k(spec->medium->k), eta(spec->medium->eta) {
  half_length_m = 0.5 * spec->length_m;

  // Magnetic frill, computed unconditionally: excitation_type is independent
  // of self_excitation, so any wire may be asked for a frill right-hand side.
  frill_radius_ratio = exp(spec->frill_impedance_ohm * 2 * M_PI / eta);
  frill_outer_radius_m = frill_radius_ratio * spec->radius_m;
  build_segments();
  build_quadrature();
  current_coefficients.resize(n_unknowns, 1);
  solve_self_current();
}

void Wire::build_segments() {
  const int n_segments = spec->n_segments;
  n_unknowns = n_segments - 1;
  // n_unknowns, not n_segments: feed_index indexes jn_coeffs.
  feed_index = n_unknowns / 2;
  segment_step_m = spec->length_m / n_segments;
  segment_centres_m.resize(n_segments + 2);

  segment_centres_m(0) = -half_length_m;
  for (int i = 0; i < n_segments; ++i) {
    segment_centres_m(i + 1) =
        -half_length_m + (i + 0.5) * segment_step_m;
  }
  segment_centres_m(n_segments + 1) = +half_length_m;
}

void Wire::build_quadrature() {
  gauss_points.resize(n_gauss);
  gauss_weights.resize(n_gauss);

  const double unit_interval_start = 0.0;
  const double unit_interval_end = 1.0;
  library_mom::legendre_gauss_weights(unit_interval_start,
                                      unit_interval_end,
                                      gauss_points,
                                      gauss_weights);
  for (int i = 0; i < n_gauss; i++) {
    gauss_points[i] = gauss_points[i] * segment_step_m;
    gauss_weights[i] = gauss_weights[i] * segment_step_m;
  }

  overlap_step_m = segment_step_m / n_overlap_samples;
  overlap_points_m.resize(n_overlap_samples);
  overlap_points_m.setLinSpaced(n_overlap_samples, 0.5 * overlap_step_m,
                                segment_step_m - 0.5 * overlap_step_m);
  triangle_samples.resize(2, std::vector<double>(n_gauss));
  triangle_overlap_samples.resize(2, std::vector<double>(n_overlap_samples));
  triangle_basis();
  triangle_basis_overlap();
}

void Wire::solve_self_current() {
  const double self_axial_offset_m = 0.0;
  const double self_tilt_rad = 0.0;
  const std::complex<double> no_source_current_a = 0.0;
  solve_current(self_impedance_ohm,
                current_coefficients,
                spec->radius_m,
                self_axial_offset_m,
                self_tilt_rad,
                spec->self_excitation,
                ImpedanceMode::Self,
                no_source_current_a);
}

double Wire::get_segment_step_m() const noexcept { return segment_step_m; }
const Eigen::ArrayXd &Wire::get_segment_centres_m() const noexcept {
  return segment_centres_m;
}

double Wire::get_roll_rad() const noexcept { return roll_rad; }

void Wire::set_roll_rad(double roll_rad) noexcept { this->roll_rad = roll_rad; }

std::complex<double> Wire::get_feed_current() const noexcept {
  return feed_current_a;
}
std::complex<double> Wire::get_self_impedance() const noexcept {
  return self_impedance_ohm;
}

double Wire::get_relative_roll_rad(const Wire &wire2) const noexcept {
  return abs(roll_rad - wire2.roll_rad);
}
std::vector<double> Wire::get_distance(const Wire &wire2) const noexcept {
  // Signed offset of wire2 relative to this wire: cross-polar Z is odd in the
  // separation. Callers wanting a magnitude take abs() themselves.
  std::vector<double> dist_vector(3);
  for (int i = 0; i < 3; ++i) {
    dist_vector[i] = wire2.position_m[i] - position_m[i];
  }
  return dist_vector;
}

const std::vector<double> &Wire::get_position_m() const noexcept {
  return position_m;
}

void Wire::place(double x0_m, double y0_m, double z0_m, double roll_rad) {
  position_m[0] = x0_m;
  position_m[1] = y0_m;
  position_m[2] = z0_m;
  this->roll_rad = roll_rad;
}
void Wire::triangle_basis_overlap() {
  for (int i = 0; i < overlap_points_m.size(); ++i) {
    triangle_overlap_samples[0][i] =
        overlap_points_m[i] / segment_step_m;
    triangle_overlap_samples[1][i] =
        (segment_step_m - overlap_points_m[i]) / segment_step_m;
  }
}

void Wire::triangle_basis() {
  for (int i = 0; i < n_gauss; ++i) {
    triangle_samples[0][i] =
        gauss_points[i] / segment_step_m;
    triangle_samples[1][i] = (segment_step_m - gauss_points[i]) / segment_step_m;
  }
}
std::pair<std::complex<double>, std::complex<double>>
Wire::triangle_analytic_terms(double l, double d) const {
  /* Analytic self-term of the overlapping-interval integral, Gibson, Method of
     Moments in Electromagnetics, sec 4.5.2. l: axial sample, d: radial
     distance. A segment's own self-term cannot depend on the wire's roll. */
  const double dz = segment_step_m;
  double l_diff = l - dz;
  double num = l + sqrt(d * d + l * l);
  double denom = l_diff + sqrt(d * d + l_diff * l_diff);
  double logterm = log(num / (denom));

  // (4.83)
  const std::complex<double> S1 = (1 / dz) * sqrt(d * d + l_diff * l_diff) -
                                  (1 / dz) * sqrt(d * d + l * l) +
                                  (l / dz) * logterm;

  // (4.85)
  const std::complex<double> S2 =
      (1 / dz / dz) * (logterm - kImaginaryUnit * k * dz);
  return {S1, S2};
}

std::complex<double> Wire::frill_excitation(double z_ev, double z_n,
                                            int ascending) {
  /* Magnetic-frill source term. z_ev: testing point, z_n: source point,
     ascending: 0 increasing ramp, 1 decreasing ramp. */
  const double dz = segment_step_m;
  const double axial_gap = z_ev - z_n;
  const double radius_m = spec->radius_m;
  double r1 = sqrt(axial_gap * axial_gap + radius_m * radius_m);
  double r2 = sqrt(axial_gap * axial_gap +
                   frill_outer_radius_m * frill_outer_radius_m);
  // Driven by the gap voltage, same as the delta-gap kernel.
  std::complex<double> ez =
      spec->feed_voltage_v / (2.0 * log(frill_outer_radius_m / radius_m)) *
      (exp(-kImaginaryUnit * k * r1) / r1 - exp(-kImaginaryUnit * k * r2) / r2);
  if (ascending == 0) {
    ez = ez * z_ev / dz;
  } else {
    ez = ez * (dz - z_ev) / dz;
  }
  return ez;
}

void Wire::right_hand_side(Eigen::VectorXcd &e_incident,
                           ExcitationType excitation_type,
                           std::complex<double> source_current_a,
                           double radial_distance_m, double axial_offset_m,
                           double tilt_rad) {
  switch (excitation_type) {
  case ExcitationType::DeltaGap:
    rhs_delta_gap(e_incident);
    return;
  case ExcitationType::MagneticFrill:
    rhs_magnetic_frill(e_incident);
    return;
  case ExcitationType::PlaneWave:
    rhs_plane_wave(e_incident,
                   radial_distance_m,
                   axial_offset_m,
                   tilt_rad,
                   source_current_a);
    return;
  }
  MOM_LOG_ERROR() << "Invalid excitation";
}

void Wire::rhs_delta_gap(Eigen::VectorXcd &e_incident) {
  const double dz = segment_step_m;
  accumulate_right_hand_side(e_incident, [&](int m_tri, int im) {
    std::complex<double> integral_value(0, 0);
    if (m_tri + im == feed_index) {
      for (int i_gm = 0; i_gm < n_gauss; i_gm++) {
        integral_value += gauss_weights[i_gm] * triangle_samples[im][i_gm] *
                          (spec->feed_voltage_v / dz);
      }
    }
    return integral_value;
  });
}

void Wire::rhs_magnetic_frill(Eigen::VectorXcd &e_incident) {
  const double frill_source_z = 0.0;
  accumulate_right_hand_side(e_incident, [&](int m_tri, int im) {
    std::complex<double> integral_value(0, 0);
    if (m_tri + im == feed_index) {
      for (int i_gm = 0; i_gm < n_gauss; i_gm++) {
        integral_value +=
            gauss_weights[i_gm] *
            frill_excitation(gauss_points[i_gm], frill_source_z, im);
      }
    }
    return integral_value;
  });
}

void Wire::rhs_plane_wave(Eigen::VectorXcd &e_incident,
                          double radial_distance_m, double axial_offset_m,
                          double tilt_rad,
                          std::complex<double> source_current_a) {
  const double dz = segment_step_m;
  std::vector<double> gauss_points_int(n_gauss);
  std::vector<double> gauss_weights_int(n_gauss);
  library_mom::legendre_gauss_weights(
      Integration::kQuadratureLowerFraction * dz,
      dz,
      gauss_points_int,
      gauss_weights_int);
  accumulate_right_hand_side(e_incident, [&](int m_tri, int im) {
    const double zm_start = segment_start_m(m_tri + im, axial_offset_m);
    std::complex<double> integral_value(0, 0);
    for (int i = 0; i < n_gauss; i++) {
      const std::complex<double> f_xi =
          tilted_wave_excitation(gauss_points_int[i],
                                 im,
                                 tilt_rad,
                                 radial_distance_m,
                                 zm_start,
                                 source_current_a,
                                 axial_offset_m);
      integral_value += gauss_weights_int[i] * f_xi;
    }
    return integral_value;
  });
}

std::complex<double> Wire::tilted_wave_excitation(
    double lm, int side_m, double tilt_rad, double rho, double zbase,
    std::complex<double> source_current_a, double pair_h) {
  /* Tilted-wire field sample on one triangle half. lm: axial sample, side_m:
     0 increasing / 1 decreasing ramp, tilt_rad: mutual tilt, rho: radial
     distance, zbase: global axial start (carries h), pair_h: regularization. */
  // KNOWN DEFECT, left in place: ym should be rho(t) and the radial projection
  // the per-sample rho_hat.u2. Correcting it exposes the unregularized dy = 0
  // axis crossing (rho(t) -> 0 in e_rho_near_field_halfwave), so the old form
  // stays.
  const double dz = segment_step_m;
  double zm = zbase + lm;
  double ym = lm;
  // Source wire centred on its own axis: mid point, radial offset and
  // transverse shift are all zero.
  const double on_axis = 0.0;
  std::complex<double> ez, ey, el;
  library_mom::e_z_near_field_halfwave(ez,     // Ez
                                       k,      // k
                                       eta,    // eta
                                       half_length_m, // dz
                                       rho,    // rho
                                       zm,     // z_ev
                                       on_axis, // z_mid
                                       -half_length_m, // z_prev
                                       half_length_m, // z_post
                                       pair_h, // pair_h
                                       rho);   // pair_rho
  library_mom::e_rho_near_field_halfwave(ey,     // Erho
                                         k,      // k
                                         eta,    // eta
                                         half_length_m, // Delta_L
                                         ym,     // ym
                                         zm,     // zm
                                         on_axis, // yn
                                         on_axis, // dy
                                         on_axis, // zn
                                         half_length_m, // dz
                                         pair_h, // pair_h
                                         rho);   // pair_rho
  el = (ez * cos(tilt_rad) - ey * sin(tilt_rad));
  // kernels already include the -j*eta/(4*pi) prefactor (Jordan & Balmain
  // 10-72 / 10-73)
  el = el * source_current_a;
  const double t = (side_m == 0) ? lm / dz : (dz - lm) / dz;
  el = el * t;
  return el;
}
void Wire::overlap_segment_term(std::complex<double> &acc, int side,
                                double sign) const {
  for (int i_gm = 0; i_gm < n_overlap_samples; i_gm++) {
    const auto [S1, S2] =
        triangle_analytic_terms(overlap_points_m[i_gm], spec->radius_m);
    acc += (k * k * triangle_overlap_samples[side][i_gm] * S1 + sign * S2) *
           overlap_step_m;
  }
}

std::complex<double> Wire::coupling_segment_term(const double *z_test,
                                                 const double *z_exp, int im,
                                                 int in, double sign) const {
  const double dz = segment_step_m;
  const double epsj = mom_constants::GreenFunction::kWireEpsilonLambda *
                      spec->medium->wavelength_m;
  const double d = spec->radius_m;
  std::complex<double> sv = 0.0, ss = 0.0;
  for (int i_gm = 0; i_gm < n_gauss; i_gm++) {
    for (int i_gn = 0; i_gn < n_gauss; i_gn++) {
      double dsq = static_cast<double>(d) * static_cast<double>(d);
      double dzsq = (z_test[i_gm] - static_cast<double>(z_exp[i_gn])) *
                    (z_test[i_gm] - static_cast<double>(z_exp[i_gn]));
      double r = sqrt(dzsq + dsq);
      std::complex<double> expterm =
          exp(-(kImaginaryUnit) * (std::complex<double>)(k * r));
      expterm = expterm / (r + epsj);
      sv = sv +
           static_cast<std::complex<double>>(
               (gauss_weights[i_gm]) * (triangle_samples[im][i_gm]) *
               (gauss_weights[i_gn]) * (triangle_samples[in][i_gn])) *
               (expterm);
      ss = ss + static_cast<std::complex<double>>(gauss_weights[i_gm] *
                                                  gauss_weights[i_gn]) *
                    static_cast<std::complex<double>>(1) /
                    (static_cast<std::complex<double>>(dz) *
                     static_cast<std::complex<double>>(dz)) *
                    (expterm);
    }
  }
  return static_cast<std::complex<double>>(k * k) * sv + sign * ss;
}

Eigen::VectorXcd Wire::self_impedance_row() const {
  /* MoM impedance matrix (NOT the mutual-coupling Z): gives the current
     expansion coefficients along one wire. Self block only: radial distance
     = radius, no axial offset, no tilt; testing triangle 0. */
  const double no_offset_m = 0.0;
  const int ms[2] = {0, 1};
  std::vector<double> zms(2);
  for (int i = 0; i < 2; ++i) {
    zms[i] = segment_start_m(ms[i], no_offset_m);
  }
  int ns[2] = {0};
  std::vector<double> zns(2);
  Eigen::VectorXcd row(n_unknowns);
  for (int n_tri = 0; n_tri < n_unknowns; n_tri++) {
    std::complex<double> zmn_large(0, 0);
    ns[0] = n_tri;
    ns[1] = n_tri + 1;
    for (int i = 0; i < 2; ++i) {
      zns[i] = segment_start_m(ns[i], no_offset_m);
    }
    for (int im = 0; im < 2; ++im) {
      std::vector<double> zm(n_gauss);
      for (int i = 0; i < n_gauss; i++) {
        zm[i] = zms[im] + gauss_points[i];
      }
      for (int in = 0; in < 2; ++in) {
        std::vector<double> zn(n_gauss);
        for (int i = 0; i < n_gauss; i++) {
          zn[i] = zns[in] + gauss_points[i];
        }
        // Derivative signs of the two ramps: like halves add, unlike subtract.
        const double sign = (im == in) ? -1.0 : 1.0;
        if (ms[im] == ns[in]) {
          const int side = (im == in) ? 0 : 1;
          overlap_segment_term(zmn_large, side, sign);
        } else {
          zmn_large = zmn_large +
                      coupling_segment_term(zm.data(), zn.data(), im, in, sign);
        }
      }
    }

    zmn_large = zmn_large / (std::complex<double>)(4.0 * M_PI);
    row(n_tri) = zmn_large;
  }
  return row;
}

void Wire::solve_current(std::complex<double> &z11_out,
                         Eigen::MatrixXcd &jn_coeffs, double radial_distance_m,
                         double axial_offset_m, double tilt_rad,
                         ExcitationType excitation_type,
                         ImpedanceMode impedance_mode,
                         std::complex<double> source_current_a) {
  /* Induced current along the wire by MoM. radial_distance_m: radius or wire
     spacing, axial_offset_m: centre-to-centre axial offset, tilt_rad: mutual
     skew, excitation_type: see right_hand_side, ImpedanceMode::Self stores
     current_coefficients. */
  Eigen::VectorXcd e_incident(n_unknowns);
  Eigen::MatrixXcd zmn(n_unknowns, n_unknowns);
  e_incident.setZero();

  // Z22*I2 = -Z21*I1: the matrix is this wire's own block (d = radius,
  // h = 0, no tilt) for every geometry; the right-hand side carries the
  // mutual geometry (radial_distance_m, axial_offset_m, tilt_rad).
  library_mom::create_toeplitz(n_unknowns,
                               n_unknowns,
                               zmn,
                               self_impedance_row());
  right_hand_side(e_incident,
                  excitation_type,
                  source_current_a,
                  radial_distance_m,
                  axial_offset_m,
                  tilt_rad);

  jn_coeffs = zmn.colPivHouseholderQr().solve(e_incident);
  // Feed current = average of the two triangle coefficients meeting there:
  // Z = V / I(feed) = 2*V / (Jn(feed) + Jn(feed-1)).
  z11_out = (std::complex<double>)2.0 * spec->feed_voltage_v /
            (jn_coeffs(feed_index) + jn_coeffs(feed_index - 1));

  if (impedance_mode == ImpedanceMode::Self) {
    current_coefficients = jn_coeffs;
    self_impedance_ohm = z11_out;
    feed_current_a = jn_coeffs(feed_index);
  }
}

std::complex<double> Wire::e_theta_near_field_infinitesimal_dipole(
    double theta, double r, double dl, std::complex<double> dI) {
  double kr_sq = k * r * k * r;
  std::complex<double> T1 =
      ((std::complex<double>)1 +
       ((std::complex<double>)1 / (kImaginaryUnit * k * r)) + 1 / kr_sq);
  std::complex<double> e_theta;

  e_theta =
      T1 * dI * exp(-kImaginaryUnit * (std::complex<double>)(k * r)) *
      kImaginaryUnit *
      (std::complex<double>)(sin(theta) * (dl)*k * eta / (4.0 * M_PI * r));

  return e_theta;
}

Eigen::ArrayXcd Wire::e_theta_near_field_from_current() {
  // Near-field E_theta: infinitesimal dipoles carrying the MoM current.
  const Eigen::ArrayXd &theta = *spec->theta_axis;
  const double far_field_distance_m = spec->far_field_distance_m;
  Eigen::ArrayXcd e_total(theta.size());
  e_total.setZero();
  for (int i = 0; i < n_unknowns; i++) {
    const double z_pos = segment_centres_m(i + 1) + 0.5 * segment_step_m;
    const std::complex<double> dI = current_coefficients(i);
    for (int angles = 0; angles < theta.size(); angles++) {
      
      const double dR =
          sqrt(pow((far_field_distance_m * sin(theta(angles))), 2) +
               pow((far_field_distance_m * cos(theta(angles)) - z_pos), 2));

      e_total[angles] =
          e_total[angles] + e_theta_near_field_infinitesimal_dipole(
                                theta(angles),
                                dR,
                                segment_step_m,
                                dI);
    }
  }
  return e_total;
}

Eigen::ArrayXd Wire::radiation_pattern() {
  Eigen::ArrayXd pattern = e_theta_near_field_from_current().cwiseAbs();
  const double pattern_max = pattern.maxCoeff();
  if (pattern_max > 0.0) {
    pattern = pattern / pattern_max;
  } else {
    MOM_LOG_ERROR() << "Wire::radiation_pattern: field pattern peak is "
                    << pattern_max << "; skipping normalization.";
  }
  return pattern;
}
} // namespace wire
