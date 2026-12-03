#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks for the Python interface (python/bindings.cpp).

Registered with ctest as `python_bindings`, with PYTHONPATH pointing at the
built module. Grids are deliberately tiny: this covers the binding layer
(field round-trips, array shape and dtype, element counts, error mapping, CSV
writing), not the physics, which the C++ suites cover.

Each case logs one section and one line per assertion, so a failure names the
check that failed rather than a bare traceback. -v adds the detail behind each
assertion.

Run:
    ctest --test-dir build -R python_bindings
    ctest --test-dir build -R python_bindings -V      # per-check detail
    PYTHONPATH=build python3 tests/test_bindings.py --verbose
"""
import argparse
import logging
import math
import pathlib
import tempfile

import numpy as np

import asim_mc

FREQUENCY_HZ = 3.6e9
N_THETA, N_PHI = 11, 12


class CheckFailed(AssertionError):
    """One named check did not hold."""


def section(index, total, title):
    """Section header, one per test case."""
    logging.info("--- Case %d/%d  %s %s", index, total, title,
                 "-" * max(3, 44 - len(title)))


def check(passed, description):
    """Log a pass/fail line and stop the case on failure."""
    if passed:
        logging.info("      [PASS] %s", description)
        return
    logging.error("      [FAIL] %s", description)
    raise CheckFailed(description)


def make_panel(horizontal, vertical, dual, spacing_cm=5.0):
    panel = asim_mc.AntennaPanel()
    panel.panel_name = "test_panel"
    panel.frequencies = [FREQUENCY_HZ]
    panel.reference_freq = FREQUENCY_HZ
    panel.thetas = [math.pi * i / (N_THETA - 1) for i in range(N_THETA)]
    panel.phis = [2.0 * math.pi * i / (N_PHI - 1) for i in range(N_PHI)]
    panel.num_loc_antenna_horz = horizontal
    panel.num_loc_antenna_vert = vertical
    panel.antenna_spacing_horz = spacing_cm
    panel.antenna_spacing_vert = spacing_cm
    panel.antenna_roll_angle_first_polz = 0.0
    panel.antenna_roll_angle_second_polz = math.pi / 2.0
    panel.dual_polarized = dual
    logging.debug("      built %dx%d %s panel, %.1f cm pitch", horizontal,
                  vertical, "dual" if dual else "single", spacing_cm)
    return panel


def test_panel_fields_round_trip():
    """Every AntennaPanel field reads back what was assigned."""
    panel = make_panel(2, 1, dual=False)
    check(panel.panel_name == "test_panel", "panel_name round-trips")
    check(panel.frequencies == [FREQUENCY_HZ], "frequencies round-trips")
    check(len(panel.thetas) == N_THETA, f"thetas holds {N_THETA} samples")
    check(len(panel.phis) == N_PHI, f"phis holds {N_PHI} samples")
    check(panel.num_loc_antenna_horz == 2, "num_loc_antenna_horz round-trips")
    check(panel.antenna_spacing_horz == 5.0, "antenna_spacing_horz round-trips")
    check(panel.dual_polarized is False, "dual_polarized round-trips as bool")


def test_single_pol_shapes():
    """Patterns arrive as finite complex64 arrays of the right shape."""
    patterns = asim_mc.compute_mutual_coupling_patterns_cpu(
        make_panel(2, 1, dual=False))
    check(len(patterns) == 2, "a 2x1 panel returns 2 elements")

    for index, pattern in enumerate(patterns):
        for name in ("ampls_theta", "ampls_phi"):
            field = getattr(pattern, name)
            logging.debug("      element %d %s: %s %s", index, name,
                          field.shape, field.dtype)
            check(isinstance(field, np.ndarray),
                  f"element {index} {name} is a numpy array")
            check(field.dtype == np.complex64,
                  f"element {index} {name} is complex64")
            check(field.shape == (1, N_THETA * N_PHI),
                  f"element {index} {name} is [1, {N_THETA * N_PHI}]")
            check(np.isfinite(field).all(),
                  f"element {index} {name} is finite")

    check(np.abs(patterns[0].ampls_theta).max() > 0.0,
          "element 0 carries non-zero power")


def test_dual_pol_element_count():
    """A dual-polarized panel returns two elements per position."""
    patterns = asim_mc.compute_mutual_coupling_patterns_cpu(
        make_panel(2, 2, dual=True))
    logging.debug("      ordering is polarization-major: [0,4) pol 1, "
                  "[4,8) pol 2")
    check(len(patterns) == 8, "a 2x2 dual panel returns 8 elements")


def test_standard_entry_point_agrees_with_cpu():
    """The standard entry point matches the CPU reference.

    In a CPU-only build this compares the CPU path against itself, which is
    still the documented behaviour of compute_mutual_coupling_patterns().
    """
    panel = make_panel(2, 1, dual=False)
    standard = asim_mc.compute_mutual_coupling_patterns(panel)
    cpu = asim_mc.compute_mutual_coupling_patterns_cpu(panel)
    check(len(standard) == len(cpu), "both entry points return equal counts")
    for index, (a, b) in enumerate(zip(standard, cpu)):
        delta = np.abs(a.ampls_theta - b.ampls_theta).max()
        logging.debug("      element %d max |delta| = %.3e", index, delta)
        check(np.allclose(a.ampls_theta, b.ampls_theta, rtol=1e-4, atol=1e-6),
              f"element {index} agrees within 1e-4")


def test_overlapping_wires_raise_value_error():
    """std::invalid_argument surfaces as a Python ValueError.

    Vertically stacked dipoles 1 cm apart at 3.6 GHz: the elements are about
    4.16 cm long, so they cannot be placed that close. The binding must raise,
    not abort the interpreter.
    """
    try:
        asim_mc.compute_mutual_coupling_patterns_cpu(
            make_panel(1, 2, dual=False, spacing_cm=1.0))
    except ValueError as error:
        logging.debug("      raised: %s", error)
        check(True, "overlapping elements raise ValueError")
        return
    check(False, "overlapping elements raise ValueError")


def test_write_panel_csv():
    """write_panel_csv emits one block per element in the AODT format."""
    panel = make_panel(2, 1, dual=False)
    patterns = asim_mc.compute_mutual_coupling_patterns_cpu(panel)

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = str(pathlib.Path(tmp_dir) / "panel.csv")
        asim_mc.write_panel_csv(out_path, panel, patterns)
        text = pathlib.Path(out_path).read_text()
        logging.debug("      wrote %d bytes to a temporary file", len(text))

    check(text.startswith("[Antenna panel parameters]"),
          "file starts with the panel header")
    check("HorizontalElements 2" in text, "header carries the lattice")
    check("DualPolarized False" in text, "header carries the polarization")
    # Spacing is written in mm, from 5.0 cm.
    check("HorizontalSpacing 50" in text, "spacing is converted cm -> mm")
    # One [Antenna k] ... [End Antenna k] block per element. Counting the end
    # markers avoids also matching the [Antenna panel parameters] header.
    check(text.count("[End Antenna ") == len(patterns),
          f"file holds {len(patterns)} element blocks")


def test_write_panel_csv_content():
    """Units and ordering: Hz frequency, mm spacing, degree angles,
    theta-major rows (phi fastest)."""
    panel = make_panel(1, 1, dual=False)
    patterns = asim_mc.compute_mutual_coupling_patterns_cpu(panel)

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = str(pathlib.Path(tmp_dir) / "panel.csv")
        asim_mc.write_panel_csv(out_path, panel, patterns)
        text = pathlib.Path(out_path).read_text()

    check("Frequencies 1\n" in text, "header declares one frequency")
    check("Frequency 3600000000\n" in text, "frequency is written in Hz")
    check("HorizontalSpacing 50\n" in text, "spacing is converted cm -> mm")
    roll_line = next(line for line in text.splitlines()
                     if line.startswith("RollAngleSecondPolarization "))
    check(abs(float(roll_line.split()[1]) - 90.0) < 1e-6,
          "roll angle is converted rad -> deg")
    rows = [line for line in text.splitlines() if line and line[0].isdigit()]
    check(rows[0].startswith("0,0,") and rows[1].startswith("0,1,")
          and rows[N_PHI].startswith("1,0,"),
          "rows are theta-major with phi fastest")


def test_write_panel_csv_error_mapping():
    """std::invalid_argument maps to ValueError, std::runtime_error to
    RuntimeError through the binding."""
    bad_grid = make_panel(1, 1, dual=False)
    bad_grid.thetas = [0.0]
    try:
        asim_mc.write_panel_csv("/tmp/asim_mc_bad_grid.csv", bad_grid, [])
    except ValueError as error:
        logging.debug("      raised: %s", error)
        check(True, "undersized grid raises ValueError")
    else:
        check(False, "undersized grid raises ValueError")

    with tempfile.TemporaryDirectory() as tmp_dir:
        blocked = pathlib.Path(tmp_dir) / "blocking_file"
        blocked.touch()
        # The parent of the target path is a file: the stream open fails.
        bogus = str(blocked / "panel.csv")
        try:
            asim_mc.write_panel_csv(bogus, make_panel(1, 1, dual=False), [])
        except RuntimeError as error:
            logging.debug("      raised: %s", error)
            check(True, "unwritable path raises RuntimeError")
        else:
            check(False, "unwritable path raises RuntimeError")


def test_write_panel_csv_aodt_roundtrip():
    """Emulate the AODT importer: rebuild the angle grids from the header
    endpoints (degrees, start/end/count) and check they reproduce the
    panel's radian grids, and that row counts match n_theta * n_phi."""
    panel = make_panel(2, 1, dual=False)
    # Non-integer-degree steps: exposes a low-precision header print.
    panel.thetas = [0.0, 0.7, 1.4, 2.1]
    panel.phis = [0.1, 1.1, 2.1, 3.1]
    patterns = asim_mc.compute_mutual_coupling_patterns_cpu(panel)

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = str(pathlib.Path(tmp_dir) / "panel.csv")
        asim_mc.write_panel_csv(out_path, panel, patterns)
        text = pathlib.Path(out_path).read_text()

    def header_grid(name):
        line = next(l for l in text.splitlines() if l.startswith(name + " "))
        _, start, end, count = line.split()
        # Importer: deg2rad(linspace(start, end, count)).
        return np.deg2rad(np.linspace(float(start), float(end), int(count)))

    for name, grid in (("Thetas", panel.thetas), ("Phis", panel.phis)):
        rebuilt = header_grid(name)
        logging.debug("      %s rebuilt grid max err %.3e rad", name,
                      np.abs(rebuilt - np.array(grid)).max())
        check(rebuilt.shape == (len(grid),),
              f"{name} header carries {len(grid)} samples")
        check(np.allclose(rebuilt, np.array(grid), atol=1e-6, rtol=0.0),
              f"{name} grid reconstructed within 1e-6 rad")

    rows = [l for l in text.splitlines() if l and l[0].isdigit()]
    expected = len(patterns) * len(panel.thetas) * len(panel.phis)
    check(len(rows) == expected,
          f"{len(patterns)} blocks of {len(panel.thetas) * len(panel.phis)} "
          "rows, as the importer's element-count check requires")
    check(text.count(f"Frequency 3600000000\n") == len(patterns),
          "every block carries the panel frequency in Hz")


CASES = (test_panel_fields_round_trip,
         test_single_pol_shapes,
         test_dual_pol_element_count,
         test_standard_entry_point_agrees_with_cpu,
         test_overlapping_wires_raise_value_error,
         test_write_panel_csv,
         test_write_panel_csv_content,
         test_write_panel_csv_error_mapping,
         test_write_panel_csv_aodt_roundtrip)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true",
                   help="log the detail behind each check")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(levelname)s] %(message)s")

    failures = []
    for index, case in enumerate(CASES, start=1):
        section(index, len(CASES), case.__name__)
        logging.debug("      %s", (case.__doc__ or "").strip().splitlines()[0])
        try:
            case()
        except CheckFailed as error:
            failures.append(f"{case.__name__}: {error}")

    logging.info("--- Summary %s", "-" * 49)
    logging.info("      %d/%d cases passed", len(CASES) - len(failures),
                 len(CASES))
    if failures:
        for failure in failures:
            logging.error("      failed: %s", failure)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
