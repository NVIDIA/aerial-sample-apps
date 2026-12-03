// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// regression_gates <gate> [args...]
//   branch_check      [n_separations=12] [n_theta=91]   smoke only, always 0
//   prove_equivalence                                   CUDA build only
//   mc_equivalence    [num_trials=200] [seed]           CUDA build only

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "aerial_mc_api.h"
#include "array_wire.h"
#include "mom_logger.h"

using namespace emsolver;

/*
 * branch_check: numeric Z12 vs array_wire::mutual_impedance_closed_form() on
 * all four branches (parallel, collinear, echelon, skew) plus mesh convergence
 * rel(2N) <= rel(N). Skew rows are NOT a reference:
 * mutual_impedance_closed_form normalises by sin(k*L*cos(delta_alpha)/2), which
 * is ~1e-16 at delta_alpha = 90 deg.
 */
namespace branch_check_ns {

constexpr double kC = 299792458.0;
constexpr double kFreqHz = 3.6e9;
constexpr double kRadians = M_PI / 180.0;

enum class Geom { Parallel, Collinear, Echelon, Skew };

const char *geom_name(Geom g) {
  switch (g) {
  case Geom::Parallel:
    return "parallel  (Ny=2, Nz=1, single pol)";
  case Geom::Collinear:
    return "collinear (Ny=1, Nz=2, single pol)";
  case Geom::Echelon:
    return "echelon   (Ny=2, Nz=2, single pol, pair 0-3)";
  case Geom::Skew:
    return "skew      (Ny=2, Nz=1, DUAL pol, pair 0-3)";
  }
  return "?";
}

void geom_pair(Geom g, int &i0, int &i1) {
  i0 = 0;
  i1 = (g == Geom::Echelon || g == Geom::Skew) ? 3 : 1;
}

AntennaPanel make_panel(Geom g, double sep_cm, int n_theta) {
  AntennaPanel p;
  p.frequencies = {static_cast<float>(kFreqHz)};
  p.reference_freq = kFreqHz;
  p.thetas.resize(n_theta);
  for (int i = 0; i < n_theta; ++i)
    p.thetas[i] = static_cast<float>(M_PI * i / (n_theta - 1));
  p.phis = {0.0f, static_cast<float>(M_PI_2), static_cast<float>(M_PI),
            static_cast<float>(1.5 * M_PI)};
  p.antenna_roll_angle_first_polz = 0.0;
  p.antenna_roll_angle_second_polz = M_PI_2;
  p.dual_polarized = false;

  switch (g) {
  case Geom::Parallel:
    p.num_loc_antenna_horz = 2;
    p.num_loc_antenna_vert = 1;
    p.antenna_spacing_horz = sep_cm;
    p.antenna_spacing_vert = 5.0;
    break;
  case Geom::Collinear:
    p.num_loc_antenna_horz = 1;
    p.num_loc_antenna_vert = 2;
    p.antenna_spacing_horz = 5.0;
    p.antenna_spacing_vert = sep_cm;
    break;
  case Geom::Echelon:
    p.num_loc_antenna_horz = 2;
    p.num_loc_antenna_vert = 2;
    p.antenna_spacing_horz = 4.0;
    p.antenna_spacing_vert = sep_cm;
    break;
  case Geom::Skew:
    p.num_loc_antenna_horz = 2;
    p.num_loc_antenna_vert = 1;
    p.antenna_spacing_horz = sep_cm;
    p.antenna_spacing_vert = 5.0;
    p.dual_polarized = true;
    break;
  }
  return p;
}

/* Collinear pairs need centre separation > 0.5 lambda wire length. */
double sweep_near(Geom g) { return g == Geom::Parallel ? 0.15 : 0.51; }

int select_branch(double delta_alpha, double rho, double v,
                  double wavelength_m) {
  using mom_constants::ClosedForm;
  if (delta_alpha < ClosedForm::kParallelTilt_rad &&
      v < ClosedForm::kParallelOffsetLambda * wavelength_m)
    return 1;
  if (delta_alpha < ClosedForm::kParallelTilt_rad &&
      rho < ClosedForm::kCollinearRhoLambda * wavelength_m)
    return 2;
  if (delta_alpha < ClosedForm::kParallelTilt_rad)
    return 3;
  return 4;
}

const char *branch_name(int b) {
  switch (b) {
  case 1:
    return "parallel";
  case 2:
    return "collinear";
  case 3:
    return "echelon";
  case 4:
    return "skew";
  }
  return "?";
}

struct Realized {
  double rho = 0.0, v = 0.0, alpha_deg = 0.0;
  int branch = 0;
};

std::complex<double> closed_form(const AntennaPanel &panel, Geom g,
                                 Realized &r) {
  array_wire::ArrayWire A(panel, 0);
  int i0, i1;
  geom_pair(g, i0, i1);
  const std::vector<double> d = A.get_displacement(i0, i1);
  const double wavelength_m = kC / kFreqHz;
  r.rho = std::sqrt(d[0] * d[0] + d[1] * d[1]);
  r.v = d[2];
  r.alpha_deg = A.get_roll_rad(i0, i1) / kRadians;
  r.branch = select_branch(A.get_roll_rad(i0, i1), r.rho, r.v, wavelength_m);
  A.mutual_impedance_closed_form();
  return A.get_mutual_impedance_matrix()(i0, i1);
}

std::complex<double> numeric(const AntennaPanel &panel, Geom g,
                             int n_current_override = 0) {
  array_wire::ArrayWire A(panel, n_current_override);
  if (panel.dual_polarized)
    A.mutual_impedance_matrix_dual_pol();
  else
    A.mutual_impedance_matrix();
  int i0, i1;
  geom_pair(g, i0, i1);
  return A.get_mutual_impedance_matrix()(i0, i1);
}

double rel_err(std::complex<double> num, std::complex<double> ref) {
  const double den = std::abs(ref);
  if (den == 0.0)
    return INFINITY;
  return std::abs(num - ref) / den;
}

int run(int argc, char **argv) {
  const int n_sep = argc > 1 ? std::atoi(argv[1]) : 12;
  const int n_theta = argc > 2 ? std::atoi(argv[2]) : 91;
  const double wavelength_m = kC / kFreqHz;

  MOM_LOG_INFO() << "Closed-form validation across all four "
                    "mutual_impedance_closed_form branches";
  MOM_LOG_INFO() << std::fixed << std::setprecision(2)
                 << "f = " << kFreqHz / 1e9
                 << " GHz, lambda = " << std::setprecision(4) << wavelength_m
                 << " m, n_theta = " << n_theta
                 << ", n_current_samples = shipped default";
  MOM_LOG_INFO() << "Only the parallel branch had been checked before this.";

  const std::vector<Geom> geoms = {Geom::Parallel, Geom::Collinear,
                                   Geom::Echelon, Geom::Skew};

  for (const Geom g : geoms) {
    std::printf("\n================================================\n");
    std::printf("%s\n", geom_name(g));
    std::printf("================================================\n");
    std::printf("  sep/lam | rho/lam  v/lam  alpha  branch    | numeric Z12    "
                "        | closed form            | rel\n");
    std::printf("  --------+-----------------------------------+---------------"
                "--------+------------------------+--------\n");

    double sum_rel = 0.0;
    int n_ok = 0;
    for (int i = 0; i < n_sep; ++i) {
      const double near = sweep_near(g);
      const double req = near + (2.0 - near) * i / (n_sep - 1.0);
      const AntennaPanel panel =
          make_panel(g, req * wavelength_m * 100.0, n_theta);
      Realized r;
      const std::complex<double> zc = closed_form(panel, g, r);
      const std::complex<double> zn = numeric(panel, g);
      const double e = rel_err(zn, zc);
      if (std::isfinite(e)) {
        sum_rel += e;
        ++n_ok;
      }
      std::printf("  %6.3f  | %6.3f %6.3f %6.1f  %-9s | (%9.4f,%9.4fj) | "
                  "(%9.4f,%9.4fj) | %7.4f\n",
                  req, r.rho / wavelength_m, r.v / wavelength_m, r.alpha_deg,
                  branch_name(r.branch), zn.real(), zn.imag(), zc.real(),
                  zc.imag(), e);
    }
    if (n_ok)
      MOM_LOG_INFO() << std::fixed << std::setprecision(4)
                     << "  mean relative error: " << sum_rel / n_ok << "  over "
                     << n_ok << " points";
  }

  std::printf("\n\n================================================\n");
  std::printf("Mesh convergence per branch:  rel(2N) <= rel(N)?\n");
  std::printf("================================================\n");
  const std::vector<int> ladder = {15, 25, 35, 51, 101, 201};
  const std::vector<double> sep_lam = {0.51, 0.51, 0.51, 0.51};

  for (size_t gi = 0; gi < geoms.size(); ++gi) {
    const Geom g = geoms[gi];
    const AntennaPanel panel =
        make_panel(g, sep_lam[gi] * wavelength_m * 100.0, n_theta);
    Realized r;
    const std::complex<double> zc = closed_form(panel, g, r);
    std::printf("\n%s   sep = %.2f lambda, branch = %s\n", geom_name(g),
                sep_lam[gi], branch_name(r.branch));
    std::printf("  closed form (%9.4f,%9.4fj)\n", zc.real(), zc.imag());
    std::printf("  N     | numeric Z12                 | rel      | trend\n");
    std::printf("  ------+-----------------------------+----------+-------\n");
    double prev = -1.0;
    bool monotone = true;
    for (const int N : ladder) {
      const std::complex<double> zn = numeric(panel, g, N);
      const double e = rel_err(zn, zc);
      const char *trend = "-";
      if (prev >= 0.0) {
        if (e <= prev + 1e-12)
          trend = "down";
        else {
          trend = "UP";
          monotone = false;
        }
      }
      std::printf("  %-5d | (%11.4f,%11.4fj) | %8.4f | %s\n", N, zn.real(),
                  zn.imag(), e, trend);
      prev = e;
    }
    MOM_LOG_INFO() << "  verdict: "
                   << (monotone ? "CONVERGENT (error never grows)"
                                : "NOT CONVERGENT (error grows under "
                                  "refinement)");
  }

  MOM_LOG_INFO() << "Note: place_wires() quantizes spacing up to a multiple of "
                    "the wire segment length, so realized rho/v differ from "
                    "the requested separation.";
  return 0;
}

}

/*
 * prove_equivalence: CPU vs CUDA compute_mutual_coupling_patterns, every
 * output value bit-identical over fixed panel configs.
 */
namespace prove_equivalence_ns {

AntennaPanel make_panel(int Ny, int Nz, bool dual, int Nth, int Nph) {
  AntennaPanel p;
  p.frequencies = {3.6e9f};
  p.reference_freq = 3.6e9;
  p.thetas.resize(Nth);
  for (int i = 0; i < Nth; ++i)
    p.thetas[i] = static_cast<float>(M_PI * i / (Nth - 1));
  p.phis.resize(Nph);
  for (int i = 0; i < Nph; ++i)
    p.phis[i] = static_cast<float>(2.0 * M_PI * i / (Nph - 1));
  p.num_loc_antenna_horz = Ny;
  p.num_loc_antenna_vert = Nz;
  p.antenna_spacing_horz = 5.0;
  p.antenna_spacing_vert = 5.0;
  p.antenna_roll_angle_first_polz = 0.0;
  p.antenna_roll_angle_second_polz = M_PI / 2.0;
  p.dual_polarized = dual;
  return p;
}

double max_diff(const std::vector<AntennaPattern> &a,
                const std::vector<AntennaPattern> &b, size_t &n_vals,
                size_t &n_diff, bool &shape_ok) {
  n_vals = 0;
  n_diff = 0;
  shape_ok = (a.size() == b.size());
  if (!shape_ok)
    return INFINITY;
  double md = 0.0;
  auto scan = [&](const std::vector<std::vector<d_complex_h>> &x,
                  const std::vector<std::vector<d_complex_h>> &y) {
    if (x.size() != y.size()) {
      shape_ok = false;
      return;
    }
    for (size_t f = 0; f < x.size(); ++f) {
      if (x[f].size() != y[f].size()) {
        shape_ok = false;
        return;
      }
      for (size_t i = 0; i < x[f].size(); ++i) {
        const double dr =
            std::fabs((double)x[f][i].real() - (double)y[f][i].real());
        const double di =
            std::fabs((double)x[f][i].imag() - (double)y[f][i].imag());
        const double d = dr > di ? dr : di;
        if (d > 0.0)
          ++n_diff;
        if (d > md)
          md = d;
        n_vals += 2;
      }
    }
  };
  for (size_t e = 0; e < a.size(); ++e) {
    scan(a[e].ampls_theta, b[e].ampls_theta);
    scan(a[e].ampls_phi, b[e].ampls_phi);
  }
  return md;
}

int run(int /*argc*/, char ** /*argv*/) {
  struct Cfg {
    int Ny, Nz;
    bool dual;
    int Nth, Nph;
    const char *note;
  };
  const std::vector<Cfg> cfgs = {
      {4, 2, false, 37, 72, "single, Ny>Nz (block-Toeplitz)"},
      {2, 4, false, 37, 72, "single, Ny<Nz"},
      {3, 3, false, 37, 72, "single, square"},
      {8, 1, false, 37, 72, "single, Nz=1 (plain Toeplitz path)"},
      {1, 6, false, 37, 72, "single, Ny=1"},
      {2, 2, true, 37, 72, "dual-pol"},
      {4, 3, true, 25, 48, "dual-pol, Ny>Nz"},
      {8, 4, true, 19, 36, "dual-pol, 8x4 (two grids)"},
  };

  MOM_LOG_INFO() << "Full MC-simulation equivalence: CPU vs CUDA";
  std::printf("%-34s %-5s %-8s %-8s %-10s %s\n", "config", "N", "vals",
              "n_diff", "maxDiff", "result");
  bool all_pass = true;
  for (const auto &c : cfgs) {
    AntennaPanel panel = make_panel(c.Ny, c.Nz, c.dual, c.Nth, c.Nph);
    const int N = c.Ny * c.Nz * (c.dual ? 2 : 1);

    std::vector<AntennaPattern> cpu =
        compute_mutual_coupling_patterns_cpu(panel);
    std::vector<AntennaPattern> gpu = compute_mutual_coupling_patterns(panel);

    size_t n_vals = 0, n_diff = 0;
    bool shape_ok = true;
    const double md = max_diff(cpu, gpu, n_vals, n_diff, shape_ok);
    const bool pass = shape_ok && md == 0.0;
    all_pass &= pass;
    std::printf("%-34s %-5d %-8zu %-8zu %-10.3e %s\n", c.note, N, n_vals,
                n_diff, md, pass ? "IDENTICAL" : "MISMATCH");
  }
  MOM_LOG_INFO() << (all_pass
                         ? "PROOF: CUDA output is bit-identical to CPU for "
                           "all configurations."
                         : "FAIL: at least one configuration differs.");
  return all_pass ? 0 : 1;
}

}

/*
 * mc_equivalence: same check on random panels (size, pol, spacing, rolls,
 * frequency, angle grid).
 */
namespace mc_equivalence_ns {

double max_diff(const std::vector<AntennaPattern> &a,
                const std::vector<AntennaPattern> &b, size_t &n_vals,
                size_t &n_diff, bool &shape_ok) {
  n_vals = 0;
  n_diff = 0;
  shape_ok = (a.size() == b.size());
  if (!shape_ok)
    return INFINITY;
  double md = 0.0;
  auto scan = [&](const std::vector<std::vector<d_complex_h>> &x,
                  const std::vector<std::vector<d_complex_h>> &y) {
    if (x.size() != y.size()) {
      shape_ok = false;
      return;
    }
    for (size_t f = 0; f < x.size(); ++f) {
      if (x[f].size() != y[f].size()) {
        shape_ok = false;
        return;
      }
      for (size_t i = 0; i < x[f].size(); ++i) {
        const double dr =
            std::fabs((double)x[f][i].real() - (double)y[f][i].real());
        const double di =
            std::fabs((double)x[f][i].imag() - (double)y[f][i].imag());
        const double d = dr > di ? dr : di;
        if (d > 0.0)
          ++n_diff;
        if (d > md)
          md = d;
        n_vals += 2;
      }
    }
  };
  for (size_t e = 0; e < a.size(); ++e) {
    scan(a[e].ampls_theta, b[e].ampls_theta);
    scan(a[e].ampls_phi, b[e].ampls_phi);
  }
  return md;
}

int run(int argc, char **argv) {
  const int trials = argc > 1 ? std::atoi(argv[1]) : 200;
  const uint64_t seed =
      argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20260722ULL;

  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> dNy(1, 6), dNz(1, 4), dNth(3, 24),
      dNph(4, 40);
  std::uniform_real_distribution<double> dSp(2.0, 8.0), dRoll(0.0, M_PI),
      dFreqGHz(2.0, 6.0);
  /* Second roll = first + offset in [30, 150] deg: array_wire rejects
   * dual-pol rolls closer than 30 deg mod 180. */
  std::uniform_real_distribution<double> dRollOffset(M_PI / 6.0,
                                                     5.0 * M_PI / 6.0);
  std::bernoulli_distribution dDual(0.5);

  MOM_LOG_INFO() << "Monte Carlo CPU-vs-GPU equivalence: " << trials
                 << " random panels (seed " << seed << ")";

  size_t tot_vals = 0, tot_diff = 0;
  int mismatches = 0;
  double global_max = 0.0;

  for (int t = 1; t <= trials; ++t) {
    const int Ny = dNy(rng), Nz = dNz(rng);
    const bool dual = dDual(rng);
    const int Nth = dNth(rng), Nph = dNph(rng);
    const double sh = dSp(rng), sv = dSp(rng);
    const double r1 = dRoll(rng), r2 = r1 + dRollOffset(rng),
                 fghz = dFreqGHz(rng);

    AntennaPanel p;
    p.frequencies = {static_cast<float>(fghz * 1e9)};
    p.reference_freq = fghz * 1e9;
    p.thetas.resize(Nth);
    for (int i = 0; i < Nth; ++i)
      p.thetas[i] = static_cast<float>(M_PI * i / (Nth - 1));
    p.phis.resize(Nph);
    for (int i = 0; i < Nph; ++i)
      p.phis[i] = static_cast<float>(2.0 * M_PI * i / (Nph - 1));
    p.num_loc_antenna_horz = Ny;
    p.num_loc_antenna_vert = Nz;
    p.antenna_spacing_horz = sh;
    p.antenna_spacing_vert = sv;
    p.antenna_roll_angle_first_polz = r1;
    p.antenna_roll_angle_second_polz = r2;
    p.dual_polarized = dual;

    const std::vector<AntennaPattern> ref =
        compute_mutual_coupling_patterns_cpu(p);
    const std::vector<AntennaPattern> std_ =
        compute_mutual_coupling_patterns(p);

    size_t nv = 0, nd = 0;
    bool shape_ok = true;
    const double md = max_diff(ref, std_, nv, nd, shape_ok);
    const bool ok = shape_ok && md == 0.0;

    tot_vals += nv;
    tot_diff += nd;
    if (!ok)
      ++mismatches;
    if (md > global_max)
      global_max = md;

    const int N = Ny * Nz * (dual ? 2 : 1);
    std::printf("[%3d] %dx%d %-6s Nth=%2d Nph=%2d f=%.2fGHz spc=(%.1f,%.1f)cm "
                "N=%-3d vals=%-8zu maxDiff=%.1e %s\n",
                t, Ny, Nz, dual ? "dual" : "single", Nth, Nph, fghz, sh, sv, N,
                nv, md, ok ? "OK" : "FAIL");
  }

  MOM_LOG_INFO() << std::scientific << std::setprecision(3) << "Summary: "
                 << trials << " trials, " << tot_vals << " values compared, "
                 << tot_diff << " differing, " << mismatches
                 << " trial(s) with any difference, global maxAbs="
                 << global_max;
  MOM_LOG_INFO() << (mismatches == 0 ? "RESULT: ALL EQUIVALENT (CPU reference "
                                       "== standard GPU path)"
                                     : "RESULT: MISMATCH");
  return mismatches == 0 ? 0 : 1;
}

}

int main(int argc, char **argv) {
  if (argc < 2) {
    MOM_LOG_ERROR() << "usage: " << argv[0]
                    << " <branch_check|prove_equivalence|mc_equivalence> "
                       "[gate args...]";
    return 2;
  }

  const std::string gate = argv[1];
  std::vector<char *> sub_argv;
  sub_argv.push_back(argv[0]);
  for (int i = 2; i < argc; ++i)
    sub_argv.push_back(argv[i]);
  const int sub_argc = static_cast<int>(sub_argv.size());

  if (gate == "branch_check")
    return branch_check_ns::run(sub_argc, sub_argv.data());
#ifdef ASIM_MC_ENABLE_CUDA
  if (gate == "prove_equivalence")
    return prove_equivalence_ns::run(sub_argc, sub_argv.data());
  if (gate == "mc_equivalence")
    return mc_equivalence_ns::run(sub_argc, sub_argv.data());
#endif

  MOM_LOG_ERROR() << "unknown gate: " << gate;
  return 2;
}
