// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include "library_mom.h"
#include "mom_constants.h"

constexpr std::complex<double> kImaginaryUnit =
    mom_constants::Physics::kImaginaryUnit;

namespace library_mom {
std::vector<double> linspace(double start, double end, int num_points) {
  std::vector<double> values(num_points);
  double step = (end - start) / (num_points - 1);
  for (int i = 0; i < num_points; ++i) {
    values[i] = start + i * step;
  }
  return values;
}

void legendre_gauss_weights(double a, double b,
                            std::vector<double> &gauss_points,
                            std::vector<double> &gauss_weights) {
  // Legendre-Gauss nodes/weights on [a, b]; order = gauss_points.size() - 1,
  // set by the caller pre-sizing gauss_points/gauss_weights.
  int Nin = int(gauss_points.size()) - 1;
  double start = -1, stop = 1; // canonical [-1, 1] interval
  std::vector<double> xu = linspace(start, stop, (Nin + 1));

  std::vector<double> y((Nin + 1)); // initial guess for the nodes
  for (int i = 0; i < Nin + 1; ++i) {
    y[i] = cos((2 * i + 1) * M_PI / (2 * Nin + 2)) +
           (0.27 / (Nin + 1)) * sin(M_PI * xu[i] * Nin / (Nin + 2));
  }

  std::vector<double> dPn((Nin + 1));
  double max_abs_diff_dec = 2.0;
  const double epsilon = mom_constants::Integration::kLegendreGaussConvergence;

  // Newton-Raphson on the Legendre recursion until nodes move < epsilon.
  while (max_abs_diff_dec > epsilon) {
    max_abs_diff_dec = 0.0;

    for (int i = 0; i < (Nin + 1); ++i) {
      double Pn = y[i];
      double Pn1 = 1;

      for (int k = 2; k < (Nin + 1) + 1; ++k) {
        double Pn2 = Pn1;
        Pn1 = Pn;
        Pn = ((2.0 * k - 1) * y[i] * Pn1 - (k - 1) * Pn2) / k;
      }
      dPn[i] = (Nin + 2) * (+Pn1 - y[i] * Pn) / (+1.0 - y[i] * y[i]);
      max_abs_diff_dec = std::max(max_abs_diff_dec, std::abs(-Pn / dPn[i]));
      y[i] = y[i] - Pn / dPn[i];
    }
  }
  std::vector<double> x((Nin + 1)),
      w((Nin + 1));
  for (int i = 0; i < (Nin + 1); i++) {
    gauss_points[i] = (b - a) / 2 * y[i] + (b + a) / 2; // map [-1, 1] -> [a, b]
    gauss_weights[i] = ((b - a) / ((1 - y[i] * y[i]) * dPn[i] * dPn[i])) *
                (double)(Nin + 2) / (Nin + 1) * (double)(Nin + 2) / (Nin + 1);
  }
}

void rotate_plane(double &x, double &y, double angle_rad) {
  // Counter-clockwise rotation about the normal axis.
  double x1, y1;
  x1 = x * cos(angle_rad) + y * sin(angle_rad);
  y1 = -x * sin(angle_rad) + y * cos(angle_rad);

  x = x1;
  y = y1;
}

// Toeplitz from first row: matrix[row][col] = first_row[|row - col|].
void create_toeplitz(int rows, int cols,
                     std::vector<std::vector<std::complex<double>>> &matrix,
                     const std::vector<std::complex<double>> &first_row) {
  for (int col = 0; col < cols; ++col) {
    matrix[0][col] = first_row[col];
  }

  for (int row = 1; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      if (row > col) {
        matrix[row][col] = matrix[0][row - col];
      } else {
        matrix[row][col] = matrix[0][col - row];
      }
    }
  }
}

// Eigen overload of the above.
void create_toeplitz(int rows, int cols, Eigen::MatrixXcd &matrix,
                     const Eigen::MatrixXcd &first_row) {
  for (int col = 0; col < cols; ++col) {
    matrix(0, col) = first_row(col);
  }

  for (int row = 1; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      if (row > col) {
        matrix(row, col) = matrix(0, row - col);
      } else {
        matrix(row, col) = matrix(0, col - row);
      }
    }
  }
}

void sine_cosine_integrals(const std::vector<double> &x,
                           std::vector<double> &si, std::vector<double> &ci) {
  if (si.size() != x.size()) {
    si.resize(x.size());
  }
  if (ci.size() != x.size()) {
    ci.resize(x.size());
  }
  for (size_t i = 0; i < x.size(); i++) {
    sine_cosine_integrals(x[i], si[i], ci[i]);
  }
}

void sine_cosine_integrals(double x, double &si, double &ci) {
  double x_int = x;
  int sg = 0;
  double z = 0.0;
  double c = 0.0;
  double s = 0.0;
  si = 0.0;
  ci = 0.0;

  if (x_int < 0.0) {
    sg = -1;
    x_int = -x_int;
  } else {
    sg = 0;
  }
  if (x_int == 0.0) {
    si = 0.0;
    ci = -mom_constants::SiCi::kAsymptoticCutoff;
    return;
  }
  if (x_int > mom_constants::SiCi::kLargeArgument) {
    si = (M_PI * 0.5) - cos(x_int) / x_int;
    ci = sin(x_int) / x_int;
    return;
  }
  if (x_int < 4.0) {
    double sn = 0.0;
    double sd = 0.0;
    double cn = 0.0;
    double cd = 0.0;

    z = x_int * x_int;
    sn = -8.39167827910303881427E-11;
    sn = sn * z + 4.62591714427012837309E-8;
    sn = sn * z - 9.75759303843632795789E-6;
    sn = sn * z + 9.76945438170435310816E-4;
    sn = sn * z - 4.13470316229406538752E-2;
    sn = sn * z + 1.00000000000000000302E0;
    sd = 2.03269266195951942049E-12;
    sd = sd * z + 1.27997891179943299903E-9;
    sd = sd * z + 4.41827842801218905784E-7;
    sd = sd * z + 9.96412122043875552487E-5;
    sd = sd * z + 1.42085239326149893930E-2;
    sd = sd * z + 9.99999999999999996984E-1;
    s = x_int * sn / sd;
    cn = 2.02524002389102268789E-11;
    cn = cn * z - 1.35249504915790756375E-8;
    cn = cn * z + 3.59325051419993077021E-6;
    cn = cn * z - 4.74007206873407909465E-4;
    cn = cn * z + 2.89159652607555242092E-2;
    cn = cn * z - 1.00000000000000000080E0;
    cd = 4.07746040061880559506E-12;
    cd = cd * z + 3.06780997581887812692E-9;
    cd = cd * z + 1.23210355685883423679E-6;
    cd = cd * z + 3.17442024775032769882E-4;
    cd = cd * z + 5.10028056236446052392E-2;
    cd = cd * z + 4.00000000000000000080E0;
    c = z * cn / cd;

    if (sg != 0) {
      s = -s;
    }
    si = s;
    ci = mom_constants::Physics::kEulerGamma + log(x_int) + c;
    return;
  }

  s = sin(x_int);
  c = cos(x_int);
  z = 1.0 / (x_int * x_int);

  double f = 0.0;
  double fn = 0.0;
  double fd = 0.0;
  double gn = 0.0;
  double gd = 0.0;
  double g = 0.0;
  if (x_int < mom_constants::SiCi::kSeriesLimit) {
    fn = 4.23612862892216586994E0;
    fn = fn * z + 5.45937717161812843388E0;
    fn = fn * z + 1.62083287701538329132E0;
    fn = fn * z + 1.67006611831323023771E-1;
    fn = fn * z + 6.81020132472518137426E-3;
    fn = fn * z + 1.08936580650328664411E-4;
    fn = fn * z + 5.48900223421373614008E-7;
    fd = 1.00000000000000000000E0;
    fd = fd * z + 8.16496634205391016773E0;
    fd = fd * z + 7.30828822505564552187E0;
    fd = fd * z + 1.86792257950184183883E0;
    fd = fd * z + 1.78792052963149907262E-1;
    fd = fd * z + 7.01710668322789753610E-3;
    fd = fd * z + 1.10034357153915731354E-4;
    fd = fd * z + 5.48900252756255700982E-7;
    f = fn / (x_int * fd);
    gn = 8.71001698973114191777E-2;
    gn = gn * z + 6.11379109952219284151E-1;
    gn = gn * z + 3.97180296392337498885E-1;
    gn = gn * z + 7.48527737628469092119E-2;
    gn = gn * z + 5.38868681462177273157E-3;
    gn = gn * z + 1.61999794598934024525E-4;
    gn = gn * z + 1.97963874140963632189E-6;
    gn = gn * z + 7.82579040744090311069E-9;
    gd = 1.00000000000000000000E0;
    gd = gd * z + 1.64402202413355338886E0;
    gd = gd * z + 6.66296701268987968381E-1;
    gd = gd * z + 9.88771761277688796203E-2;
    gd = gd * z + 6.22396345441768420760E-3;
    gd = gd * z + 1.73221081474177119497E-4;
    gd = gd * z + 2.02659182086343991969E-6;
    gd = gd * z + 7.82579218933534490868E-9;
    g = (z * gn) / gd;
  } else {
    fn = 4.55880873470465315206E-1;
    fn = fn * z + 7.13715274100146711374E-1;
    fn = fn * z + 1.60300158222319456320E-1;
    fn = fn * z + 1.16064229408124407915E-2;
    fn = fn * z + 3.49556442447859055605E-4;
    fn = fn * z + 4.86215430826454749482E-6;
    fn = fn * z + 3.20092790091004902806E-8;
    fn = fn * z + 9.41779576128512936592E-11;
    fn = fn * z + 9.70507110881952024631E-14;
    fd = 1.00000000000000000000E0;
    fd = fd * z + 9.17463611873684053703E-1;
    fd = fd * z + 1.78685545332074536321E-1;
    fd = fd * z + 1.22253594771971293032E-2;
    fd = fd * z + 3.58696481881851580297E-4;
    fd = fd * z + 4.92435064317881464393E-6;
    fd = fd * z + 3.21956939101046018377E-8;
    fd = fd * z + 9.43720590350276732376E-11;
    fd = fd * z + 9.70507110881952025725E-14;
    f = fn / (x_int * fd);
    gn = 6.97359953443276214934E-1;
    gn = gn * z + 3.30410979305632063225E-1;
    gn = gn * z + 3.84878767649974295920E-2;
    gn = gn * z + 1.71718239052347903558E-3;
    gn = gn * z + 3.48941165502279436777E-5;
    gn = gn * z + 3.47131167084116673800E-7;
    gn = gn * z + 1.70404452782044526189E-9;
    gn = gn * z + 3.85945925430276600453E-12;
    gn = gn * z + 3.14040098946363334640E-15;
    gd = 1.00000000000000000000E0;
    gd = gd * z + 1.68548898811011640017E0;
    gd = gd * z + 4.87852258695304967486E-1;
    gd = gd * z + 4.67913194259625806320E-2;
    gd = gd * z + 1.90284426674399523638E-3;
    gd = gd * z + 3.68475504442561108162E-5;
    gd = gd * z + 3.57043223443740838771E-7;
    gd = gd * z + 1.72693748966316146736E-9;
    gd = gd * z + 3.87830166023954706752E-12;
    gd = gd * z + 3.14040098946363335242E-15;
    g = (z * gn) / gd;
  }

  si = (M_PI * 0.5) - f * c - g * s;
  if (sg != 0) {
    si = -si;
  }
  ci = f * s - g * c;
}

void near_field_regularization(double pair_h, double pair_rho,
                               double wavelength_m, double &eps_radial,
                               double &eps_radial_h, double &eps_axial) {
  const double dh = std::abs(pair_h) / wavelength_m;
  const double dy = pair_rho / wavelength_m;
  if (dy < mom_constants::NearField::kCloseRangeLimit &&
      dh < mom_constants::NearField::kCloseRangeLimit) {
    const double T1 = mom_constants::NearField::kRadialOffset;
    double T3 = 0;
    if (dy > mom_constants::NearField::kRadialTransition) {
      T3 = mom_constants::NearField::kRadialDecayCoefficient *
           exp(-mom_constants::NearField::kRadialDecayRate * dy);
    } else {
      T3 = mom_constants::NearField::kRadialFloor;
    }
    eps_radial = T1 + T3;
    eps_radial_h = mom_constants::NearField::kCloseRangeHeightEpsilon;
    eps_axial = mom_constants::NearField::kCloseRangeZEpsilon;
  } else {
    eps_axial = mom_constants::NearField::kZEpsilon;
    eps_radial_h = mom_constants::NearField::kRadialHeightEpsilon;
    eps_radial = mom_constants::NearField::kRadialEpsilon;
  }
}

void e_rho_near_field_halfwave(std::complex<double> &Erho, double k, double eta,
                 double Delta_L, double ym, double zm,
                 double yn, double dy, double zn,
                 double dz, double pair_h,
                 double pair_rho) {

  /* Radial component of the sinusoidal-dipole near field. Delta_L/dz: half
     length, (ym, zm): field point, (yn, zn): source offset, dy: step along y.
   */
  double eps, epsh, eps_axial_unused;
  const double wavelength_m = 2.0 * M_PI / k;
  near_field_regularization(pair_h,
                            pair_rho,
                            wavelength_m,
                            eps,
                            epsh,
                            eps_axial_unused);
  // SIGNED axial offset: E_rho of a centre-fed dipole is odd in it; the
  // regularizer follows the sign so |h| >= epsh.
  const double h_raw = zm - zn;
  const double h = h_raw + (h_raw < 0.0 ? -epsh : epsh);
  const double d = std::abs(ym - yn) + eps;
  // Source wire centred at the origin, vertically oriented.
  const double R1n = sqrt(
      pow(d + dy, 2) +
      pow(h + dz, 2)); // distance from the BOTTOM end
  const double r = sqrt(pow(d, 2) + pow(h, 2));
  const double R2n =
      sqrt(pow(d - dy, 2) +
           pow(h - dz, 2)); // distance from the TOP end
  std::complex<double> T1 =
      exp(-kImaginaryUnit * k * R1n) / R1n * (h + Delta_L);
  std::complex<double> T3 =
      -2 * cos(k * dz) * exp(-kImaginaryUnit * k * r) / r * h;
  std::complex<double> T2 =
      exp(-kImaginaryUnit * k * R2n) / R2n * (h - Delta_L);
  Erho = (std::complex<double>)(near_field_prefactor(eta)) * kImaginaryUnit *
         (T1 + T2 + T3) / std::abs(d);
}

void e_rho_near_field_halfwave(Eigen::ArrayXcd &Erho, double k, double eta,
                 double Delta_L, const Eigen::ArrayXd &ym, double zm,
                 double yn, double dy, double zn, double dz,
                 double pair_h, double pair_rho) {
  /* Radial component of the sinusoidal-dipole near field. Delta_L/dz: half
     length, (ym, zm): field point, (yn, zn): source offset, dy: step along y.
   */
  double eps, epsh, eps_axial_unused;
  const double wavelength_m = 2.0 * M_PI / k;
  near_field_regularization(pair_h,
                            pair_rho,
                            wavelength_m,
                            eps,
                            epsh,
                            eps_axial_unused);

  // SIGNED axial offset: E_rho of a centre-fed dipole is odd in it; the
  // regularizer follows the sign so |h| >= epsh.
  const double h_raw = zm - zn;
  const double h = h_raw + (h_raw < 0.0 ? -epsh : epsh);
  const Eigen::ArrayXd d = abs(ym - yn) + eps; // horizontal distance
  Eigen::ArrayXd R1n = sqrt(
      pow(d + dy, 2) +
      pow(h + dz, 2)); // distance from the BOTTOM end
  Eigen::ArrayXd r = sqrt(pow(d, 2) + pow(h, 2));
  Eigen::ArrayXd R2n =
      sqrt(pow(d - dy, 2) +
           pow(h - dz, 2)); // distance from the TOP end

  Eigen::ArrayXcd T1 =
      (exp(-kImaginaryUnit * k * R1n) / R1n) * (h + Delta_L);
  Eigen::ArrayXcd T3 =
      -2 * cos(k * dz) * (exp(-kImaginaryUnit * k * r) / r) * h;
  Eigen::ArrayXcd T2 = (exp(-kImaginaryUnit * k * R2n) / R2n) * (h - Delta_L);

  Erho = (std::complex<double>)(near_field_prefactor(eta)) * kImaginaryUnit *
         (T1 + T2 + T3) / d;
}

void e_rho_near_field_halfwave(Eigen::ArrayXcd &Erho, double k, double eta,
                 double Delta_L, const Eigen::ArrayXd &ym,
                 const Eigen::ArrayXd &zm, double yn, double dy, double zn,
                 double dz, double pair_h, double pair_rho) {
  /* Radial component with a per-point axial coordinate zm (a frozen zm
     manufactures a 1/rho pole for tilted pairs); args as the overload above. */
  double eps, epsh, eps_axial_unused;
  const double wavelength_m = 2.0 * M_PI / k;
  near_field_regularization(pair_h,
                            pair_rho,
                            wavelength_m,
                            eps,
                            epsh,
                            eps_axial_unused);
  // SIGNED axial offset per point, same convention as the scalar overload
  // (h_raw == 0 counts as positive).
  const Eigen::ArrayXd h_raw = zm - zn;
  const Eigen::ArrayXd h = (h_raw < 0.0).select(h_raw - epsh, h_raw + epsh);
  const Eigen::ArrayXd d = abs(ym - yn) + eps; // horizontal distance

  Eigen::ArrayXd R1n = sqrt(pow(d + dy, 2) + pow(h + dz, 2)); // from BOTTOM
  Eigen::ArrayXd r = sqrt(pow(d, 2) + pow(h, 2));
  Eigen::ArrayXd R2n = sqrt(pow(d - dy, 2) + pow(h - dz, 2)); // from TOP

  Eigen::ArrayXcd T1 = (exp(-kImaginaryUnit * k * R1n) / R1n) * (h + Delta_L);
  Eigen::ArrayXcd T3 =
      -2 * cos(k * dz) * (exp(-kImaginaryUnit * k * r) / r) * h;
  Eigen::ArrayXcd T2 = (exp(-kImaginaryUnit * k * R2n) / R2n) * (h - Delta_L);

  Erho = (std::complex<double>)(near_field_prefactor(eta)) * kImaginaryUnit *
         (T1 + T2 + T3) / d;
}

void e_z_near_field_halfwave(std::complex<double> &Ez, double k,
                       double eta, double dz, double rho,
                       double z_ev, double z_mid,
                       double z_prev, double z_post,
                       double pair_h, double pair_rho) {
  /* Axial E of a sinusoidal half-wave dipole, Jordan & Balmain eq. 10-72; to be
     multiplied by the peak current. rho: radial distance, z_ev: field point,
     z_mid/z_prev/z_post: source centre and ends. */
  double eps_radial_unused, eps_radial_h_unused, eps;
  const double wavelength_m = 2.0 * M_PI / k;
  near_field_regularization(pair_h,
                            pair_rho,
                            wavelength_m,
                            eps_radial_unused,
                            eps_radial_h_unused,
                            eps);
  const double h1 = std::abs(z_ev - z_prev) + eps;
  const double h2 = std::abs(z_ev - z_post) + eps;
  const std::complex<double> R_pre = sqrt(rho * rho + h1 * h1);
  const std::complex<double> R_post = sqrt(rho * rho + (h2) * (h2));
  const std::complex<double> Rn =
      sqrt(rho * rho + (z_ev - z_mid) * (z_ev - z_mid));
  std::complex<double> T1 = exp(-kImaginaryUnit * k * R_pre) / R_pre;
  std::complex<double> T2 = exp(-kImaginaryUnit * k * R_post) / R_post;
  std::complex<double> T3 =
      2 * cos(k * dz) * exp(-kImaginaryUnit * k * Rn) / Rn;

  Ez = -kImaginaryUnit * (T1 + T2 - T3) *
       (std::complex<double>)(near_field_prefactor(eta));
}

void e_z_near_field_halfwave(Eigen::ArrayXcd &Ez, double k, double eta,
                             double dz, const Eigen::ArrayXd &rho,
                             const Eigen::ArrayXd &z_ev, double z_mid,
                             double z_prev, double z_post, double pair_h,
                             double pair_rho) {
  /* Axial E of a sinusoidal half-wave dipole, Jordan & Balmain eq. 10-72; to be
     multiplied by the peak current. rho: radial distance, z_ev: field point,
     z_mid/z_prev/z_post: source centre and ends. */
  double eps_radial_unused, eps_radial_h_unused, eps;
  const double wavelength_m = 2.0 * M_PI / k;
  near_field_regularization(pair_h,
                            pair_rho,
                            wavelength_m,
                            eps_radial_unused,
                            eps_radial_h_unused,
                            eps);
  const Eigen::ArrayXd h1 = abs(z_ev - z_prev) + eps;
  const Eigen::ArrayXd h2 = abs(z_ev - z_post) + eps;
  Eigen::ArrayXd R_pre = sqrt(rho * rho + pow(h1, 2));
  Eigen::ArrayXd R_post = sqrt(rho * rho + pow(h2, 2));
  Eigen::ArrayXd Rn = sqrt(rho * rho + pow((z_ev - z_mid), 2));
  Eigen::ArrayXcd T1 = Eigen::exp(-kImaginaryUnit * k * R_pre);
  for (int i = 0; i < T1.size(); i++) {
    T1(i) = T1(i) / (std::complex<double>)R_pre(i);
  }
  Eigen::ArrayXcd T2 = exp(-kImaginaryUnit * k * R_post) / R_post;
  Eigen::ArrayXcd T3 = 2 * cos(k * dz) * exp(-kImaginaryUnit * k * Rn) / Rn;
  Ez = -kImaginaryUnit * (T1 + T2 - T3) *
       (std::complex<double>)(near_field_prefactor(eta));
}
} // namespace library_mom
