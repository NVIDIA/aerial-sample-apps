// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <complex>

// Every named number of the MoM solver. Values are pinned: the refactor gate
// compares outputs byte-for-byte, so a constant here may be renamed but not
// re-expressed (1e-2 and 0.01 are the same double; 1.0/100 need not be).
namespace mom_constants {

class Physics final {
public:
  static constexpr double kSpeedOfLight = 299792458.0; // m/s
  // Vacuum permittivity (F/m), textbook 4-digit value; deliberately not CODATA.
  static constexpr double kVacuumPermittivity = 8.854e-12;
  static constexpr std::complex<double> kImaginaryUnit{0.0, 1.0};
  static constexpr double kEulerGamma = 0.57721566490153286061;
};

// The one element geometry the solver models, in wavelengths.
class Dipole final {
public:
  static constexpr double kLengthLambda = 0.5;
  static constexpr double kRadiusLambda = 1e-5;
  // x offset between the two polarizations of a dual-pol panel.
  static constexpr double kCrossPolarizationDepthLambda = 0.01;
  /* Smallest centre-to-centre spacing between two distinct lattice positions,
     in wavelengths. Spacing is quantised up to whole segment steps, so a
     requested pitch near zero realises as one step and puts a whole row of
     elements inside a couple of basis functions. Those panels are not
     representable by this method: their resistance matrix stays non-passive
     however fine the discretisation gets (a 6x6 dual panel with one axis
     collapsed is still at -3.5 ohm minimum eigenvalue at 251 samples per
     wire). The crossed pair of a single position is exempt, being co-located
     by design at kCrossPolarizationDepthLambda. The reference fixtures sweep
     down to 0.05 wavelengths and are unaffected. */
  static constexpr double kMinLatticePitchLambda = 0.02;
};
static_assert(Dipole::kLengthLambda == 0.5,
              "field kernels and closed form assume a half-wave dipole");

// Quadrature and sampling.
class Integration final {
public:
  static constexpr int kGaussPointsPerTriangle = 15;
  static constexpr int kOverlapSamples = 20;
  /* MoM current samples per wire, at every frequency. The wire is half a
     wavelength long, so this is a density of 2 * kCurrentSamples samples per
     wavelength. It is the count the reference case matrix is validated at.
     Passivity sets the floor. A 6x6 dual-polarized panel at the ordinary
     0.5 wavelength pitch has a non-passive resistance matrix below 63 samples
     whenever the two polarizations sit less than about 60 degrees apart, and
     a dual panel at a tenth of that pitch needs 111. Raising it is cheap: an
     8x8 dual panel costs 0.40 s to build at 50 and 0.74 s at 127. Panels that
     stay non-passive at any count are refused instead, by
     Dipole::kMinLatticePitchLambda. */
  static constexpr int kCurrentSamples = 127;
  /* Quadrature points along the wire for the reaction integral of
     mutual_impedance_pair. This is a property of the solver, not of the
     requested output: it used to be taken from panel.thetas.size(), which made
     the mutual impedance depend on how finely the caller sampled the pattern
     (Z12 moved 29% between a 3-point and a converged theta grid). The case
     matrix has always been generated at 181, and Z12 is converged there to
     about 1e-5 relative. */
  static constexpr int kReactionSamples = 181;
  // Newton-Raphson stop for the Legendre-Gauss nodes.
  static constexpr double kLegendreGaussConvergence = 1e-16;
  static constexpr double kQuadratureLowerFraction = 1e-4;
  static constexpr double kCoordinateFloor = 1e-4;
};

// Green-function integration regularization.
class GreenFunction final {
public:
  /* Near-field softening of the thin-wire kernel, in wavelengths. It damps the
     delta-gap reactance, which does not converge with segment count on its own.
     Historically 5e-5 metres, which made the solver frequency dependent for a
     geometry defined in wavelengths; this value reproduces that metre figure at
     the 3.6 GHz reference and holds it constant elsewhere. */
  static constexpr double kWireEpsilonLambda =
      5e-5 * 3.6e9 / Physics::kSpeedOfLight;
};

// Near-field electric-field regularization.
class NearField final {
public:
  // Default values used outside the close-range branch.
  static constexpr double kZEpsilon = 1e-6;
  static constexpr double kRadialEpsilon = 1e-6;
  static constexpr double kRadialHeightEpsilon = 1e-6;

  // Close-range selector in normalized spacing coordinates.
  static constexpr double kCloseRangeLimit = 0.1;
  static constexpr double kRadialTransition = 0.05;

  // Close-range radial regularization selected by near_field_regularization.
  static constexpr double kRadialOffset = 1e-3;
  static constexpr double kRadialDecayCoefficient = 0.8e-3;
  static constexpr double kRadialDecayRate = 22.0;
  static constexpr double kRadialFloor = 2e-2;

  // Close-range height regularization selected by near_field_regularization.
  static constexpr double kCloseRangeZEpsilon = 1e-6;
  static constexpr double kCloseRangeHeightEpsilon = 1e-4;
};

// Branch selectors of ArrayWire::mutual_impedance_closed_form.
class ClosedForm final {
public:
  static constexpr double kParallelTilt_rad = M_PI / 180.0; // 1 degree
  static constexpr double kParallelOffsetLambda = 1e-2;
  static constexpr double kCollinearRhoLambda = 5e-2;
};

// Panel-level source, geometry and validation settings.
class Panel final {
public:
  static constexpr double kMinPolarizationSeparation_rad = M_PI / 6.0;
  static constexpr double kRollSeparationTolerance_rad = 1e-9;
  /* Slack on the surface-contact test, in wavelengths. Element positions are
     centred on the panel and then differenced, so a lattice pitch that is
     exactly one wire length lands an ULP either side of it depending on the
     element count: a 4xN panel at 0.5 wavelength pitch realises 0.5 for N =
     2, 3, 5, 6 and 0.49999999999999994 for N = 4, 7, 8. Without slack the
     second group is refused as overlapping while the first is accepted, which
     is float noise deciding geometry. Well above that noise, far below the
     2e-5 wavelength contact threshold it relaxes. */
  static constexpr double kContactToleranceLambda = 1e-12;
  static constexpr double kUniformGridRelTol = 1e-4;
  static constexpr double kMinAngularStep_rad = 0.5 * M_PI / 180.0;
  // Supported band. Outside it the half-wave lattice, the segment count rule
  // and the near-field regularizers have never been exercised, so a panel is
  // refused rather than answered with an unvalidated number.
  static constexpr double kMinFrequencyHz = 0.5e9;
  static constexpr double kMaxFrequencyHz = 6.0e9;
  // Every element is fed through the same source: 1 V behind 75 ohm (also the
  // frill coax impedance), pattern sampled at 10 m.
  static constexpr double kGeneratorImpedance_ohm = 75.0;
  static constexpr double kFeedVoltage_v = 1.0;
  static constexpr double kFarFieldDistance_m = 10.0;
  static constexpr double kCentimetresPerMetre = 100.0;
};

// Sine/cosine integral (Cephes) argument regimes.
class SiCi final {
public:
  static constexpr double kAsymptoticCutoff = 1e6; // Ci(0) = -cutoff
  static constexpr double kLargeArgument = 1e9;
  static constexpr double kSeriesLimit = 8.0;
};

class Cuda final {
public:
  static constexpr int kThreadsPerBlock = 256;
};

} // namespace mom_constants
