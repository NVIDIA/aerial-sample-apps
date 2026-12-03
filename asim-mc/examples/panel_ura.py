#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""URA (Uniform Rectangular Array): a lattice of elements, as a CSV.

Columns across and rows up, each axis with its own pitch. Everything is a
knob: the two counts, the two pitches, and whether each position carries one
dipole or a crossed pair.

The two axes are not interchangeable, and that is the thing worth playing
with. A dipole stands along z and is half a wavelength long:

    across the rows (horizontal)   neighbours are parallel     floor 0.02 lambda
    up the columns  (vertical)     neighbours are collinear    floor 0.5 lambda
    --dual-polarized               a collinear pair either way floor 0.5 lambda

So the horizontal pitch is the one with room to move. Tighten it alone and
watch the patterns change while the panel stays legal.

This is also the example that writes the CSV AODT imports, through the
standard entry point (the GPU path in a CUDA build). See README section 7.

For a single row or column, see panel_ula.py.

Run:
    python3 examples/panel_ura.py
    python3 tools/visualize_panel.py examples/output/ura_4x2_single_h0p25_v0p50lam.csv

    python3 examples/panel_ura.py --horizontal 8 --vertical 4
    python3 examples/panel_ura.py --spacing-h-lambda 0.1
    python3 examples/panel_ura.py --dual-polarized --spacing-h-lambda 0.5
    python3 examples/panel_ura.py --cpu --verbose
"""
import argparse
import logging
import math
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT / "build"))

import asim_mc  # noqa: E402

SPEED_OF_LIGHT_M_S = 299792458.0

N_THETA, N_PHI = 91, 180
FREQUENCY_HZ = 3.6e9
DEFAULT_HORIZONTAL, DEFAULT_VERTICAL = 4, 2
DEFAULT_SPACING_H_LAMBDA = 0.25
DEFAULT_SPACING_V_LAMBDA = 0.5
ROLL_FIRST_DEG, ROLL_SECOND_DEG = 0.0, 90.0
OUTPUT_DIR = REPO_ROOT / "examples" / "output"
TOTAL_STEPS = 4

# Parallel neighbours may almost touch; collinear ones are end-to-end dipoles.
FLOOR_PARALLEL_LAMBDA = 0.02
FLOOR_COLLINEAR_LAMBDA = 0.5


def step(index, title):
    """Section header, so the log reads as a sequence of stages."""
    logging.info("--- Step %d/%d  %s %s", index, TOTAL_STEPS, title,
                 "-" * max(3, 44 - len(title)))


def field(name, value):
    """One configuration or result line inside a step."""
    logging.info("      %-14s %s", name, value)


def check(passed, description):
    """One pass/fail line. Returns the verdict so callers can collect it."""
    logging.log(logging.INFO if passed else logging.ERROR, "      [%s] %s",
                "PASS" if passed else "FAIL", description)
    return passed


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizontal", type=int, default=DEFAULT_HORIZONTAL,
                    help="columns across (default: %(default)s)")
    ap.add_argument("--vertical", type=int, default=DEFAULT_VERTICAL,
                    help="rows up (default: %(default)s)")
    ap.add_argument("--spacing-h-lambda", type=float,
                    default=DEFAULT_SPACING_H_LAMBDA,
                    help="horizontal pitch in wavelengths (default: "
                         "%(default)s); parallel neighbours, floor 0.02")
    ap.add_argument("--spacing-v-lambda", type=float,
                    default=DEFAULT_SPACING_V_LAMBDA,
                    help="vertical pitch in wavelengths (default: "
                         "%(default)s); collinear neighbours, floor 0.5")
    ap.add_argument("--dual-polarized", action="store_true",
                    help="a crossed pair at every position, two elements each")
    ap.add_argument("--cpu", action="store_true",
                    help="use the CPU reference instead of the standard entry "
                         "point (which is the GPU path in a CUDA build)")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="log the per-step detail as well as the stages")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(levelname)s] %(message)s")

    step(1, "Configure URA")
    if args.horizontal < 1 or args.vertical < 1:
        raise SystemExit(f"--horizontal {args.horizontal} --vertical "
                         f"{args.vertical} invalid: both need at least 1")
    positions = args.horizontal * args.vertical
    floor_h = (FLOOR_COLLINEAR_LAMBDA if args.dual_polarized
               else FLOOR_PARALLEL_LAMBDA)

    wavelength_cm = 100.0 * SPEED_OF_LIGHT_M_S / FREQUENCY_HZ
    spacing_h_cm = args.spacing_h_lambda * wavelength_cm
    spacing_v_cm = args.spacing_v_lambda * wavelength_cm
    field("array", f"{args.horizontal}x{args.vertical} URA, "
                   f"{positions} positions")
    field("polarization", "dual, crossed pairs" if args.dual_polarized
                          else "single")
    field("frequency", f"{FREQUENCY_HZ / 1e9:.3f} GHz")
    field("pitch h", f"{args.spacing_h_lambda:.3f} lambda "
                     f"({spacing_h_cm:.3f} cm), floor {floor_h:g}")
    field("pitch v", f"{args.spacing_v_lambda:.3f} lambda "
                     f"({spacing_v_cm:.3f} cm), floor "
                     f"{FLOOR_COLLINEAR_LAMBDA:g}")
    field("grid", f"{N_THETA} theta x {N_PHI} phi")
    logging.debug("      %-14s %.4f cm", "wavelength", wavelength_cm)
    logging.debug("      %-14s %.4f x %.4f mm", "pitch mm", spacing_h_cm * 10,
                  spacing_v_cm * 10)
    if args.dual_polarized:
        logging.debug("      %-14s %.0f deg and %.0f deg", "rolls",
                      ROLL_FIRST_DEG, ROLL_SECOND_DEG)

    panel = asim_mc.AntennaPanel()
    panel.panel_name = f"asim_mc_ura_{args.horizontal}x{args.vertical}"
    panel.frequencies = [FREQUENCY_HZ]
    panel.reference_freq = FREQUENCY_HZ
    panel.thetas = [math.pi * i / (N_THETA - 1) for i in range(N_THETA)]
    panel.phis = [2.0 * math.pi * i / (N_PHI - 1) for i in range(N_PHI)]
    panel.num_loc_antenna_horz = args.horizontal
    panel.num_loc_antenna_vert = args.vertical
    panel.antenna_spacing_horz = spacing_h_cm
    panel.antenna_spacing_vert = spacing_v_cm
    panel.antenna_roll_angle_first_polz = math.radians(ROLL_FIRST_DEG)
    panel.antenna_roll_angle_second_polz = math.radians(ROLL_SECOND_DEG)
    panel.dual_polarized = args.dual_polarized
    logging.debug("      %-14s %.1f .. %.1f deg", "thetas", 0.0, 180.0)
    logging.debug("      %-14s %.1f .. %.1f deg", "phis", 0.0, 360.0)

    # Refuse an impossible pitch here rather than letting the solver discover
    # the overlap, so the message names the axis that set the floor.
    if args.horizontal > 1 and args.spacing_h_lambda < floor_h:
        check(False, f"horizontal pitch {args.spacing_h_lambda:g} >= "
                     f"{floor_h:g} lambda")
        raise SystemExit(f"--spacing-h-lambda {args.spacing_h_lambda} is below "
                         f"the {floor_h:g} lambda floor for this lattice")
    if args.vertical > 1 and args.spacing_v_lambda < FLOOR_COLLINEAR_LAMBDA:
        check(False, f"vertical pitch {args.spacing_v_lambda:g} >= "
                     f"{FLOOR_COLLINEAR_LAMBDA:g} lambda")
        raise SystemExit(f"--spacing-v-lambda {args.spacing_v_lambda} is below "
                         f"the {FLOOR_COLLINEAR_LAMBDA:g} lambda floor for "
                         f"collinear neighbours")

    step(2, "Solve")
    solve = (asim_mc.compute_mutual_coupling_patterns_cpu if args.cpu
             else asim_mc.compute_mutual_coupling_patterns)
    field("entry point", "compute_mutual_coupling_patterns_cpu" if args.cpu
                         else "compute_mutual_coupling_patterns (GPU when "
                              "built with CUDA)")
    try:
        patterns = solve(panel)
    except ValueError as error:
        logging.error("      solver refused the panel: %s", error)
        raise SystemExit(
            f"pitch {args.spacing_h_lambda} x {args.spacing_v_lambda} "
            f"wavelengths is below the floor for this lattice "
            f"({floor_h:g} horizontal, {FLOOR_COLLINEAR_LAMBDA:g} vertical)")
    field("returned", f"{len(patterns)} element patterns")

    step(3, "Check")
    expected = positions * (2 if args.dual_polarized else 1)
    passed = check(len(patterns) == expected,
                   f"element count is {expected}"
                   + (f" ({positions} positions x 2 polarizations)"
                      if args.dual_polarized else ""))
    finite = all(np.isfinite(pattern.ampls_theta).all()
                 and np.isfinite(pattern.ampls_phi).all()
                 for pattern in patterns)
    passed = check(finite, "every pattern sample is finite") and passed
    logging.debug("      %-14s index = %srow * %d + col", "ordering",
                  f"pol * {positions} + " if args.dual_polarized else "",
                  args.horizontal)
    if not passed:
        raise SystemExit("checks failed, not writing a CSV")

    step(4, "Write CSV")
    h_tag = f"{args.spacing_h_lambda:.2f}".replace(".", "p")
    v_tag = f"{args.spacing_v_lambda:.2f}".replace(".", "p")
    pol = "dual" if args.dual_polarized else "single"
    out_path = (OUTPUT_DIR / f"ura_{args.horizontal}x{args.vertical}_{pol}"
                             f"_h{h_tag}_v{v_tag}lam.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    asim_mc.write_panel_csv(str(out_path), panel, patterns)
    field("format", "AODT panel file, one [Antenna k] block per element")
    field("path", out_path.relative_to(REPO_ROOT))
    field("size", f"{out_path.stat().st_size / 1024:.0f} KiB")
    logging.debug("      %-14s %s", "absolute", out_path)
    field("next", f"python3 tools/visualize_panel.py "
                  f"{out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
