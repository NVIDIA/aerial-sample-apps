#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw a panel's element layout in the y-z plane, seen from +x.

Reads the header of a panel CSV written by write_panel_csv and renders each
dipole as a short segment at its lattice position, tilted by its roll angle.
Geometry only: no pattern data is read.

Run:
  python3 tools/plot_panel_layout.py examples/output/panel_2x2_dual.csv
  python3 tools/plot_panel_layout.py <csv> --out-dir documentation/assets/verification
"""
import argparse
import logging
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_OUT_DIR = os.path.join("examples", "output")
WIRE_LENGTH_LAMBDA = 0.5
SPEED_OF_LIGHT_M_S = 299792458.0


def read_header(path):
    """Panel geometry from the CSV header. Spacings arrive in mm."""
    fields = {}
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[Antenna ") and line[9:10].isdigit():
                break
            parts = line.split()
            if len(parts) >= 2:
                fields[parts[0]] = parts[1:]
    return fields


def panel_geometry(path):
    f = read_header(path)
    try:
        n_horz = int(f["HorizontalElements"][0])
        n_vert = int(f["VerticalElements"][0])
        dual = f["DualPolarized"][0].lower() == "true"
        spacing_y_mm = float(f["HorizontalSpacing"][0])
        spacing_z_mm = float(f["VerticalSpacing"][0])
        roll_a_deg = float(f["RollAngleFirstPolarization"][0])
        roll_b_deg = float(f["RollAngleSecondPolarization"][0])
    except KeyError as missing:
        raise SystemExit(f"{path}: header is missing {missing}")
    return n_horz, n_vert, dual, spacing_y_mm, spacing_z_mm, roll_a_deg, roll_b_deg


def dipole_segment(y_mm, z_mm, roll_deg, half_len_mm):
    """End points of a dipole centred at (y, z), rolled about the panel normal.

    Roll 0 is a vertical element, along z.
    """
    angle = math.radians(roll_deg)
    dy = half_len_mm * math.sin(angle)
    dz = half_len_mm * math.cos(angle)
    return (y_mm - dy, y_mm + dy), (z_mm - dz, z_mm + dz)


def plot(path, out_dir, wire_length_mm=None):
    n_horz, n_vert, dual, sy, sz, roll_a, roll_b = panel_geometry(path)

    # Element length is fixed at half a wavelength; without a frequency in the
    # header, fall back to a readable fraction of the lattice pitch.
    if wire_length_mm is None:
        wire_length_mm = 0.6 * min(sy, sz) if min(sy, sz) > 0 else 1.0
    half_len = 0.5 * wire_length_mm

    # Centre the lattice on the origin, the same convention the solver uses.
    ys = [(col - (n_horz - 1) / 2.0) * sy for col in range(n_horz)]
    zs = [(row - (n_vert - 1) / 2.0) * sz for row in range(n_vert)]

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.set_facecolor("#f2fbf4")

    polarizations = [(roll_a, "#1a7f37", "pol 1")]
    if dual:
        polarizations.append((roll_b, "#7a2f8f", "pol 2"))

    labelled = set()
    for roll, colour, label in polarizations:
        for z in zs:
            for y in ys:
                seg_y, seg_z = dipole_segment(y, z, roll, half_len)
                ax.plot(seg_y, seg_z, color=colour, linewidth=3,
                        solid_capstyle="round",
                        label=label if label not in labelled else None)
                labelled.add(label)
        ax.plot([y for z in zs for y in ys], [z for z in zs for y in ys],
                linestyle="none", marker="o", markersize=3, color=colour)

    margin = max(sy, sz) * 0.7 + half_len
    ax.set_xlim(min(ys) - margin, max(ys) + margin)
    ax.set_ylim(min(zs) - margin, max(zs) + margin)
    ax.set_aspect("equal")
    ax.grid(True, color="#bfe3c8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#8fcfa1", linewidth=1.0)
    ax.axvline(0, color="#8fcfa1", linewidth=1.0)
    ax.set_xlabel("y (mm), horizontal")
    ax.set_ylabel("z (mm), vertical")
    kind = "dual-polarized" if dual else "single-polarized"
    ax.set_title(f"{n_horz}×{n_vert} {kind} panel, seen from +x\n"
                 f"spacing {sy:g} × {sz:g} mm", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{stem}_layout.svg")
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    rel = os.path.relpath(out_path)
    shown = out_path if rel.startswith("..") else rel
    field("lattice", f"{n_horz}x{n_vert} {kind}, {sy:g} x {sz:g} mm spacing")
    field("Plot", f"{shown}  ({os.path.getsize(out_path) / 1024:.0f} KiB)")
    logging.debug("      %-14s %s", "absolute", os.path.abspath(out_path))
    return out_path


TOTAL_STEPS = 2


def step(index, title):
    """Section header, so the log reads as a sequence of stages."""
    logging.info("--- Step %d/%d  %s %s", index, TOTAL_STEPS, title,
                 "-" * max(3, 44 - len(title)))


def field(name, value):
    """One configuration or result line inside a step."""
    logging.info("      %-14s %s", name, value)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="directory for the SVG (default: examples/output/)")
    ap.add_argument("--wire-length-mm", type=float, default=None,
                    help="drawn dipole length; default scales with the pitch")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="log the per-step detail as well as the stages")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(levelname)s] %(message)s")

    step(1, "Read panel CSV")
    field("source", os.path.relpath(args.csv))

    step(2, "Render layout")
    plot(args.csv, args.out_dir, args.wire_length_mm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
