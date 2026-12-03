#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ULA (Uniform Linear Array): N elements in a row or a column, as a CSV.

One line of equally spaced dipoles. Everything about it is a knob: how many
elements, which axis they run along, the pitch, and whether each position
carries one dipole or a crossed pair.

The axis decides how tight the array may be, because it decides how the
neighbours sit relative to each other:

    --axis horizontal, single-pol   neighbours are parallel      floor 0.02 lambda
    --axis vertical,   single-pol   neighbours are collinear     floor 0.5 lambda
    --dual-polarized                a collinear pair either way  floor 0.5 lambda

A dipole is half a wavelength long, so collinear elements laid end to end
cannot close below 0.5; ask for less and the solver refuses the panel.

For a rectangular lattice, see panel_ura.py.

Run:
    python3 examples/panel_ula.py
    python3 tools/visualize_panel.py examples/output/ula_h4_0p25lam.csv

    python3 examples/panel_ula.py --elements 8 --spacing-lambda 0.1
    python3 examples/panel_ula.py --axis vertical --spacing-lambda 0.5
    python3 examples/panel_ula.py --dual-polarized --spacing-lambda 0.5
    python3 examples/panel_ula.py --verbose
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
DEFAULT_ELEMENTS = 4
DEFAULT_AXIS = "horizontal"
DEFAULT_SPACING_LAMBDA = 0.25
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


def geometry_of(axis, dual):
    """How the neighbours sit, and the pitch floor that follows from it."""
    if dual:
        return "crossed pairs, a collinear pair on the axis", \
               FLOOR_COLLINEAR_LAMBDA
    if axis == "vertical":
        return "collinear, dipoles end to end", FLOOR_COLLINEAR_LAMBDA
    return "parallel, dipoles side by side", FLOOR_PARALLEL_LAMBDA


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elements", type=int, default=DEFAULT_ELEMENTS,
                    help="number of positions in the line (default: %(default)s)")
    ap.add_argument("--axis", choices=("horizontal", "vertical"),
                    default=DEFAULT_AXIS,
                    help="which way the line runs (default: %(default)s)")
    ap.add_argument("--spacing-lambda", type=float,
                    default=DEFAULT_SPACING_LAMBDA,
                    help="pitch in wavelengths (default: %(default)s)")
    ap.add_argument("--dual-polarized", action="store_true",
                    help="a crossed pair at every position, two elements each")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="log the per-step detail as well as the stages")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(levelname)s] %(message)s")

    step(1, "Configure ULA")
    if args.elements < 1:
        raise SystemExit(f"--elements {args.elements} invalid: need at least 1")
    horizontal = args.elements if args.axis == "horizontal" else 1
    vertical = args.elements if args.axis == "vertical" else 1
    arrangement, floor_lambda = geometry_of(args.axis, args.dual_polarized)

    wavelength_cm = 100.0 * SPEED_OF_LIGHT_M_S / FREQUENCY_HZ
    spacing_cm = args.spacing_lambda * wavelength_cm
    field("array", f"{args.elements}-element ULA along the {args.axis} axis")
    field("lattice", f"{horizontal}x{vertical} "
                     f"{'dual' if args.dual_polarized else 'single'}-pol")
    field("frequency", f"{FREQUENCY_HZ / 1e9:.3f} GHz")
    field("pitch", f"{args.spacing_lambda:.3f} lambda ({spacing_cm:.3f} cm)")
    field("neighbours", arrangement)
    field("floor", f"{floor_lambda:g} lambda for this arrangement")
    field("grid", f"{N_THETA} theta x {N_PHI} phi")
    logging.debug("      %-14s %.4f cm", "wavelength", wavelength_cm)
    if args.dual_polarized:
        logging.debug("      %-14s %.0f deg and %.0f deg", "rolls",
                      ROLL_FIRST_DEG, ROLL_SECOND_DEG)

    panel = asim_mc.AntennaPanel()
    panel.panel_name = f"asim_mc_ula_{args.elements}_{args.axis}"
    panel.frequencies = [FREQUENCY_HZ]
    panel.reference_freq = FREQUENCY_HZ
    panel.thetas = [math.pi * i / (N_THETA - 1) for i in range(N_THETA)]
    panel.phis = [2.0 * math.pi * i / (N_PHI - 1) for i in range(N_PHI)]
    panel.num_loc_antenna_horz = horizontal
    panel.num_loc_antenna_vert = vertical
    panel.antenna_spacing_horz = spacing_cm
    panel.antenna_spacing_vert = spacing_cm
    panel.antenna_roll_angle_first_polz = math.radians(ROLL_FIRST_DEG)
    panel.antenna_roll_angle_second_polz = math.radians(ROLL_SECOND_DEG)
    panel.dual_polarized = args.dual_polarized
    logging.debug("      %-14s %.1f .. %.1f deg", "thetas", 0.0, 180.0)
    logging.debug("      %-14s %.1f .. %.1f deg", "phis", 0.0, 360.0)

    # Refuse an impossible pitch here rather than letting the solver discover
    # the overlap, so the message names the arrangement that set the floor.
    if args.elements > 1 and args.spacing_lambda < floor_lambda:
        check(False, f"pitch {args.spacing_lambda:g} >= {floor_lambda:g} "
                     f"lambda floor")
        raise SystemExit(
            f"--spacing-lambda {args.spacing_lambda} is below the "
            f"{floor_lambda:g} lambda floor for {arrangement}")

    step(2, "Solve")
    field("entry point", "compute_mutual_coupling_patterns_cpu")
    try:
        patterns = asim_mc.compute_mutual_coupling_patterns_cpu(panel)
    except ValueError as error:
        logging.error("      solver refused the panel: %s", error)
        raise SystemExit(
            f"--spacing-lambda {args.spacing_lambda} is below the "
            f"{floor_lambda:g} lambda floor for {arrangement}")
    field("returned", f"{len(patterns)} element patterns")

    step(3, "Check")
    expected = args.elements * (2 if args.dual_polarized else 1)
    passed = check(len(patterns) == expected, f"element count is {expected}")
    finite = all(np.isfinite(pattern.ampls_theta).all()
                 and np.isfinite(pattern.ampls_phi).all()
                 for pattern in patterns)
    passed = check(finite, "every pattern sample is finite") and passed
    if args.dual_polarized:
        logging.debug("      %-14s polarization-major: [0,%d) is pol 1, "
                      "[%d,%d) is pol 2", "ordering", args.elements,
                      args.elements, expected)
    for index, pattern in enumerate(patterns):
        logging.debug("      %-14s element %d: %s complex64", "shape", index,
                      pattern.ampls_theta.shape)
    if not passed:
        raise SystemExit("checks failed, not writing a CSV")

    step(4, "Write CSV")
    tag = f"{args.spacing_lambda:.2f}".replace(".", "p")
    pol = "dual" if args.dual_polarized else ""
    stem = (f"ula_{args.axis[0]}{args.elements}"
            f"{'_' + pol if pol else ''}_{tag}lam")
    out_path = OUTPUT_DIR / f"{stem}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    asim_mc.write_panel_csv(str(out_path), panel, patterns)
    field("path", out_path.relative_to(REPO_ROOT))
    field("size", f"{out_path.stat().st_size / 1024:.0f} KiB")
    logging.debug("      %-14s %s", "absolute", out_path)
    field("next", f"python3 tools/visualize_panel.py "
                  f"{out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
