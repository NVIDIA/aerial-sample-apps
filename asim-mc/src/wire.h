// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef WIRE_H
#define WIRE_H

#include <cmath>
#include <vector>
#include <complex>
#include <utility>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "mom_constants.h"

// Propagation medium, derived once from the frequency. Owned by ArrayWire;
// every Wire points at it.
struct Medium {
  double freq_hz;
  double wavelength_m;
  double k;   // rad/m
  double eta; // ohm
  explicit Medium(double frequency_hz)
      : freq_hz(frequency_hz),
        wavelength_m(mom_constants::Physics::kSpeedOfLight / frequency_hz),
        k(2 * M_PI / wavelength_m),
        eta(1 / (mom_constants::Physics::kVacuumPermittivity *
                 mom_constants::Physics::kSpeedOfLight)) {}
};

namespace wire {

// Right-hand-side source model. Values are the historical selector codes.
enum class ExcitationType { DeltaGap = 0, MagneticFrill = 1, PlaneWave = 3 };

// Self: store the solved current on the wire; Mutual: solve only.
enum class ImpedanceMode { Self, Mutual };

// Wire construction parameters. The Wire keeps a pointer to its WireSpec, so
// the spec, its medium and theta_axis are caller-owned and must outlive the
// Wire. theta_axis: panel elevation grid (rad) the element pattern is
// evaluated on.
struct WireSpec {
  const Medium *medium;
  int n_segments; // unknowns = n_segments - 1
  const Eigen::ArrayXd *theta_axis;
  double radius_m;
  double length_m;
  ExcitationType self_excitation;
  double feed_voltage_v;
  double far_field_distance_m;
  double frill_impedance_ohm; // frill coax characteristic impedance
};

class Wire final {
public:
  explicit Wire(const WireSpec *spec);

  [[nodiscard]] double get_segment_step_m() const noexcept;

  [[nodiscard]] const Eigen::ArrayXd &get_segment_centres_m() const noexcept;

  [[nodiscard]] double get_roll_rad() const noexcept;

  // Overrides the roll angle without moving the wire; place() sets both.
  void set_roll_rad(double roll_rad) noexcept;

  [[nodiscard]] std::complex<double> get_feed_current() const noexcept;

  [[nodiscard]] std::complex<double> get_self_impedance() const noexcept;

  [[nodiscard]] std::vector<double>
  get_distance(const Wire &wire2) const noexcept;

  // Centre position (m) as placed, {x, y, z}. The array factor needs the
  // realized position, not a reconstruction from spacings and indices.
  [[nodiscard]] const std::vector<double> &get_position_m() const noexcept;

  [[nodiscard]] double get_relative_roll_rad(const Wire &wire2) const noexcept;

  // Sets centre position (m) and roll angle (rad).
  void place(double x0_m, double y0_m, double z0_m, double roll_rad);

  // First row of this wire's own MoM impedance matrix (NOT the mutual-coupling
  // Z); the matrix is Toeplitz, so the row is the whole self block.
  [[nodiscard]] Eigen::VectorXcd self_impedance_row() const;

  // Gibson 4.5.2 analytic self-terms {S1 (4.83), S2 (4.85)}.
  [[nodiscard]] std::pair<std::complex<double>, std::complex<double>>
  triangle_analytic_terms(double l, double d) const;
  void triangle_basis();

  void triangle_basis_overlap();

  // Dispatches once on excitation_type to one of the rhs_* below. The
  // geometry arguments are read only by PlaneWave.
  void right_hand_side(Eigen::VectorXcd &e_incident,
                       ExcitationType excitation_type,
                       std::complex<double> source_current_a,
                       double radial_distance_m, double axial_offset_m,
                       double tilt_rad);
  void rhs_delta_gap(Eigen::VectorXcd &e_incident);
  void rhs_magnetic_frill(Eigen::VectorXcd &e_incident);
  void rhs_plane_wave(Eigen::VectorXcd &e_incident, double radial_distance_m,
                      double axial_offset_m, double tilt_rad,
                      std::complex<double> source_current_a);

  [[nodiscard]] std::complex<double> frill_excitation(double z_ev, double z_n,
                                                      int ascending);

  [[nodiscard]] std::complex<double>
  tilted_wave_excitation(double lm, int side_m, double tilt_rad, double rho,
                         double zbase, std::complex<double> source_current_a,
                         double pair_h);

  void solve_current(std::complex<double> &z11_out,
                     Eigen::MatrixXcd &jn_coeffs, double radial_distance_m,
                     double axial_offset_m, double tilt_rad,
                     ExcitationType excitation_type,
                     ImpedanceMode impedance_mode,
                     std::complex<double> source_current_a);
  // Electric fields
  [[nodiscard]] std::complex<double>
  e_theta_near_field_infinitesimal_dipole(double theta, double r, double dl,
                                          std::complex<double> dI);

  [[nodiscard]] Eigen::ArrayXcd e_theta_near_field_from_current();

  // Normalized |E_theta| on theta_axis from the MoM current (Stutzman 2-8).
  [[nodiscard]] Eigen::ArrayXd radiation_pattern();

private:
  // Global start of the triangle half that begins at segment `index`, shifted
  // by the testing wire's axial offset (0 for expansion halves).
  [[nodiscard]] double segment_start_m(int index, double offset_m) const {
    return segment_centres_m(1 + index) - 0.5 * segment_step_m + offset_m;
  }
  // Shared right-hand-side skeleton: half_term(m_tri, im) is the tested field
  // integral over half im of triangle m_tri; the -j k / eta factor follows.
  template <typename HalfTerm>
  void accumulate_right_hand_side(Eigen::VectorXcd &e_incident,
                                  HalfTerm half_term) const {
    for (int m_tri = 0; m_tri < n_unknowns; m_tri++) {
      for (int im = 0; im < 2; ++im) {
        e_incident(m_tri) += half_term(m_tri, im);
      }
      e_incident(m_tri) = -mom_constants::Physics::kImaginaryUnit *
                          (std::complex<double>)(k / eta) * e_incident(m_tri);
    }
  }
  // Self-row pieces. Overlapping testing/expansion halves use the analytic
  // Gibson 4.5.2 terms, accumulated straight into acc (summation order is part
  // of the bitwise contract); disjoint halves return the Gauss-Gauss term.
  void overlap_segment_term(std::complex<double> &acc, int side,
                            double sign) const;
  [[nodiscard]] std::complex<double>
  coupling_segment_term(const double *z_test, const double *z_exp, int im,
                        int in, double sign) const;
  // Constructor helpers, in call order.
  void build_segments();   // segment_step_m, segment_centres_m, feed_index
  void build_quadrature(); // Gauss nodes/weights and triangle samples
  void solve_self_current(); // solves the self problem, stores its current

  const WireSpec *spec;          // caller-owned construction parameters
  const double &k, &eta;         // views into *spec->medium
  double half_length_m;
  double roll_rad = 0.0;
  double frill_outer_radius_m, frill_radius_ratio;
  std::vector<double> position_m{0.0, 0.0, 0.0};
  int n_unknowns;
  int feed_index; // midpoint index
  double segment_step_m; // sampling step along the wire
  double overlap_step_m; // step size, fundamental interval
  Eigen::ArrayXd segment_centres_m;
  std::vector<double> gauss_points, gauss_weights;
  std::vector<std::vector<double>> triangle_samples, triangle_overlap_samples;
  Eigen::ArrayXd overlap_points_m;
  std::complex<double> feed_current_a, self_impedance_ohm;
  Eigen::MatrixXcd current_coefficients; // current distribution along the wire
  std::complex<double> scaling;
};

} // namespace wire
#endif // WIRE_H
