// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef LIBRARY_MOM_H
#define LIBRARY_MOM_H

#include <cmath>
#include <vector>
#include <complex>
#include <Eigen/Geometry>

namespace library_mom {
// Sine and cosine integrals Si(x), Ci(x).
void sine_cosine_integrals(double x, double &si, double &ci);

void sine_cosine_integrals(const std::vector<double> &x,
                           std::vector<double> &si, std::vector<double> &ci);

std::vector<double> linspace(double start, double end, int num_points);

// Legendre-Gauss quadrature on [a, b]; order set by gauss_points.size() - 1.
void legendre_gauss_weights(double a, double b,
                            std::vector<double> &gauss_points,
                            std::vector<double> &gauss_weights);

void create_toeplitz(int rows, int cols,
                     std::vector<std::vector<std::complex<double>>> &matrix,
                     const std::vector<std::complex<double>> &first_row);

void create_toeplitz(int rows, int cols, Eigen::MatrixXcd &matrix,
                     const Eigen::MatrixXcd &first_row);

// Counter-clockwise plane rotation.
void rotate_plane(double &x, double &y, double angle_rad);

// Prefactor shared by both halves of the sinusoidal-dipole near field,
// E = -j * eta/(4*pi) * [...]; eta stays a caller-owned medium parameter so
// the axial and radial halves can never disagree.
[[nodiscard]] constexpr double near_field_prefactor(const double eta) noexcept {
  return eta / (4.0 * M_PI);
}

// Near-field axial (z) component, single value. pair_h/pair_rho: wire-pair
// centre-to-centre separation, used only to pick the regularization regime.
void e_z_near_field_halfwave(std::complex<double> &Ez, double k, double eta,
                             double dz, double rho, double z_ev, double z_mid,
                             double z_prev, double z_post, double pair_h,
                             double pair_rho);

// Near-field axial (z) component, array of values.
void e_z_near_field_halfwave(Eigen::ArrayXcd &Ez, double k, double eta,
                             double dz, const Eigen::ArrayXd &rho,
                             const Eigen::ArrayXd &z_ev, double z_mid,
                             double z_prev, double z_post, double pair_h,
                             double pair_rho);

// Regularization epsilons from the wire-pair centre-to-centre separation
// (pair_h, pair_rho) and wavelength; single source for both field halves.
void near_field_regularization(double pair_h, double pair_rho,
                               double wavelength_m, double &eps_radial,
                               double &eps_radial_h, double &eps_axial);

// Near-field radial component, single value. Same eta as
// e_z_near_field_halfwave; pair_h/pair_rho pick the regularization regime
// only, not the field point.
void e_rho_near_field_halfwave(std::complex<double> &Erho, double k,
                               double eta, double Delta_L, double ym,
                               double zm, double yn, double dy, double zn,
                               double dz, double pair_h, double pair_rho);

// Near-field radial component, array of values, scalar axial offset zm.
void e_rho_near_field_halfwave(Eigen::ArrayXcd &Erho, double k, double eta,
                               double Delta_L, const Eigen::ArrayXd &ym,
                               double zm, double yn, double dy, double zn,
                               double dz, double pair_h, double pair_rho);

// Same with a PER-POINT axial coordinate zm: for a tilted pair the axial
// coordinate varies along the passive wire, and freezing it manufactures a
// 1/rho pole (the bracket cancels only for |z| > Delta_L).
void e_rho_near_field_halfwave(Eigen::ArrayXcd &Erho, double k, double eta,
                               double Delta_L, const Eigen::ArrayXd &ym,
                               const Eigen::ArrayXd &zm, double yn, double dy,
                               double zn, double dz, double pair_h,
                               double pair_rho);
} // namespace library_mom
#endif
