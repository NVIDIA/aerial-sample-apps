#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static SVG plots of antenna-panel element patterns.

Reads a panel CSV in the asim_em format (as produced by `export_panel_csv` /
emsolver::write_panel_csv) and writes two SVG files to examples/output/:

    <stem>_cuts.svg   one figure, two polar plots: directivity (dBi) vs theta in
                      the plane phi / phi+180 (left, --phi-cut-deg, default 0)
                      and vs phi at fixed theta (right, --theta-cut-deg,
                      default 90)
    <stem>_3d.svg     every element's pattern as a 3D lobe at its position

Directivity is 4*pi*|E|^2 / integral(|E|^2 sin(theta) dtheta dphi) per element,
computed on the CSV grid. One curve per element (legend), or one element with
--element K.

Run:
    python3 tools/visualize_panel.py PANEL.csv [--out-dir DIR] [--element K]
        [--phi-cut-deg 0] [--theta-cut-deg 90] [--floor-db -30] [--db]
        [--stride N] [--gain-scale S] [--pol 0|1] [--pol-offset F] [--open]
"""
import argparse
import logging
import os
import re
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# --------------------------------------------------------------------------- #
#  CSV parsing (self-contained; mirrors the asim_em panel-CSV layout)
# --------------------------------------------------------------------------- #
def _num(s):
    return float(s.strip())


def parse_panel_csv(path):
    """Return (meta, thetas[rad], phis[rad], elements).

    elements: list of dicts {name, et:(nth,nph) complex, ep:(nth,nph) complex}.
    Rows are theta-major (phi fastest), matching ArrayWire::embedded_element_patterns().
    """
    with open(path) as fh:
        lines = fh.readlines()

    meta = {
        "num_horz": 1, "num_vert": 1, "dual": False,
        "spacing_horz_mm": 0.0, "spacing_vert_mm": 0.0,
        "roll1_deg": 0.0, "roll2_deg": 90.0,
    }
    thetas = phis = None
    key_map = {
        "horizontalelements": ("num_horz", int),
        "verticalelements": ("num_vert", int),
        "dualpolarized": ("dual", lambda v: v.strip().lower() == "true"),
        "horizontalspacing": ("spacing_horz_mm", float),
        "verticalspacing": ("spacing_vert_mm", float),
        "rollanglefirstpolarization": ("roll1_deg", float),
        "rollanglesecondpolarization": ("roll2_deg", float),
    }

    def parse_angles(parts):  # ["Thetas", start_deg, end_deg, count]
        start, end, count = float(parts[1]), float(parts[2]), int(parts[3])
        return np.deg2rad(np.linspace(start, end, count))

    # ---- pass 1: metadata ----
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        low = s.lower()
        if low.startswith("[antenna panel parameters]"):
            continue
        if low.startswith("[antenna") or low.startswith("frequency"):
            break
        parts = s.replace(",", " ").split()
        low0 = parts[0].lower()
        if low0 == "thetas":
            thetas = parse_angles(parts)
        elif low0 == "phis":
            phis = parse_angles(parts)
        elif low0 in key_map:
            attr, conv = key_map[low0]
            meta[attr] = conv(parts[1])

    if thetas is None or phis is None:
        raise ValueError("CSV missing Thetas/Phis metadata")
    n_th, n_ph, n_ang = len(thetas), len(phis), len(thetas) * len(phis)

    # ---- pass 2: per-element data blocks ----
    elements = []
    cur = None
    for line in lines:
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if re.match(r"\[antenna\s+(\d+)\]", low):
            cur = {"name": s.strip("[]"), "vals": []}
            continue
        if low.startswith("[end antenna"):
            if cur is not None:
                arr = np.asarray(cur["vals"], dtype=float)  # (n_ang, 4)
                if arr.shape[0] != n_ang:
                    raise ValueError(
                        f"{cur['name']}: {arr.shape[0]} rows != {n_ang}")
                et = (arr[:, 0] + 1j * arr[:, 1]).reshape(n_th, n_ph)
                ep = (arr[:, 2] + 1j * arr[:, 3]).reshape(n_th, n_ph)
                elements.append({"name": cur["name"], "et": et, "ep": ep})
                cur = None
            continue
        if cur is None or low.startswith("frequency") or low.startswith("theta,"):
            continue
        # data row: Theta,Phi,EThetaReal,EThetaImag,EPhiReal,EPhiImag
        p = s.split(",")
        cur["vals"].append((_num(p[2]), _num(p[3]), _num(p[4]), _num(p[5])))

    if not elements:
        raise ValueError("No [Antenna k] blocks found")
    return meta, thetas, phis, elements


# --------------------------------------------------------------------------- #
#  Geometry: element index -> (row, col, pol); inverse of asim_mc idx_save.
# --------------------------------------------------------------------------- #
def element_rowcolpol(k, num_vert, dual):
    if dual:
        pol = k % 2
        q = k // 2
        col = q // num_vert
        row = q % num_vert
    else:
        pol, col, row = 0, k // num_vert, k % num_vert
    return row, col, pol


def magnitude(el):
    """Total field magnitude sqrt(|Et|^2 + |Ep|^2) over the (theta,phi) grid."""
    return np.sqrt(np.abs(el["et"]) ** 2 + np.abs(el["ep"]) ** 2)


def lobe_xyz(mag, thetas, phis, use_db, floor_db):
    """Return normalized radius r(theta,phi) in [0,1] and unit-sphere dirs."""
    r = mag.copy()
    peak = r.max() if r.max() > 0 else 1.0
    r = r / peak
    if use_db:
        with np.errstate(divide="ignore"):
            rdb = 20.0 * np.log10(np.maximum(r, 1e-12))
        r = np.clip((rdb - floor_db) / (0.0 - floor_db), 0.0, 1.0)
    TH, PH = np.meshgrid(thetas, phis, indexing="ij")
    return r, np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)


def effective_stride(args, n_elements, n_theta, n_phi, budget=400000):
    """Angular mesh stride. An explicit --stride > 0 wins; otherwise auto-pick
    so the total rendered surface points stay near `budget` -- i.e. full
    resolution for small panels, gentle downsampling only for large ones."""
    if args.stride and args.stride > 0:
        return args.stride
    total = max(1, n_elements) * max(1, n_theta) * max(1, n_phi)
    return max(1, int(np.ceil(np.sqrt(total / float(budget)))))


def _layout_common(meta, pol_offset=0.0):
    Ny, Nz, dual = meta["num_horz"], meta["num_vert"], meta["dual"]
    sh = meta["spacing_horz_mm"] or 50.0
    sv = meta["spacing_vert_mm"] or 50.0
    spacing = max(min(sh, sv), 1e-6)
    centers = {}  # k -> (x, y, z, row, col, pol)
    n_el = Ny * Nz * (2 if dual else 1)
    # Dual-pol elements are physically co-located (crossed dipoles at the same
    # point); pol_offset (fraction of spacing) only shifts them along x for
    # visual separation, and defaults to 0 (aligned/co-located).
    for k in range(n_el):
        row, col, pol = element_rowcolpol(k, Nz, dual)
        centers[k] = (pol * pol_offset * spacing, col * sh, row * sv, row, col, pol)
    cy = np.mean([c[1] for c in centers.values()])
    cz = np.mean([c[2] for c in centers.values()])
    return Ny, Nz, dual, sh, sv, spacing, centers, cy, cz


# --------------------------------------------------------------------------- #
#  Directivity and polar cuts
# --------------------------------------------------------------------------- #
def directivity_dbi(el, thetas, phis):
    """4*pi*U / P_rad on the grid, U = |E|^2 (common factors cancel)."""
    u = magnitude(el) ** 2
    TH = thetas[:, None]
    integrand = u * np.sin(TH)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    p_rad = trapezoid(trapezoid(integrand, phis, axis=1), thetas, axis=0)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.maximum(4.0 * np.pi * u / p_rad, 1e-30))


def _nearest(grid, value):
    return int(np.argmin(np.abs(grid - value)))


TOTAL_STEPS = 4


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


def _log_saved(path):
    rel = os.path.relpath(path)
    shown = path if rel.startswith("..") else rel
    size_kib = os.path.getsize(path) / 1024
    field("Plot", f"{shown}  ({size_kib:.0f} KiB)")


def _polar_axes(ax, title, floor_db, top_db):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(floor_db, top_db)
    ax.set_rticks(np.arange(np.ceil(floor_db / 10) * 10, top_db + 1e-9, 10))
    ax.set_rlabel_position(22.5)
    ax.grid(True, linestyle="--", linewidth=0.6)
    ax.set_title(title, pad=16, fontsize=10)


def render_cuts(meta, thetas, phis, elements, args, stem):
    """One figure, two polar plots: vertical cut (left), horizontal cut (right)."""
    Ny, Nz, dual = meta["num_horz"], meta["num_vert"], meta["dual"]
    sel = list(range(len(elements))) if args.element is None else [args.element]
    d = {k: directivity_dbi(elements[k], thetas, phis) for k in sel}
    top = np.ceil(max(np.nanmax(v) for v in d.values()) / 5.0) * 5.0 + 5.0
    tag = f"Panel {Ny}x{Nz} {'dual' if dual else 'single'}-pol"
    phi_cut = np.deg2rad(args.phi_cut_deg)
    i0 = _nearest(phis, phi_cut % (2 * np.pi))
    i180 = _nearest(phis, (phi_cut + np.pi) % (2 * np.pi))
    i90 = _nearest(thetas, np.deg2rad(args.theta_cut_deg))

    fig, (axv, axh) = plt.subplots(1, 2, figsize=(15, 7),
                                   subplot_kw={"projection": "polar"})
    fig.suptitle(f"{tag}: element directivity cuts (dBi)", fontsize=12)
    _polar_axes(axv, f"Fig 1a - vertical cut: theta at phi = "
                     f"{np.rad2deg(phis[i0]):.0f} deg (right) / "
                     f"{np.rad2deg(phis[i180]):.0f} deg (left)", args.floor_db, top)
    _polar_axes(axh, f"Fig 1b - horizontal cut: phi at theta = "
                     f"{np.rad2deg(thetas[i90]):.0f} deg", args.floor_db, top)
    for k in sel:
        row, col, pol = element_rowcolpol(k, Nz, dual)
        label = f"el {k} r{row} c{col}" + (f" p{pol}" if dual else "")
        ang = np.concatenate([thetas, 2 * np.pi - thetas[::-1]])
        val = np.concatenate([d[k][:, i0], d[k][::-1, i180]])
        axv.plot(ang, np.maximum(val, args.floor_db), linewidth=1.2, label=label)
        axh.plot(phis, np.maximum(d[k][i90, :], args.floor_db), linewidth=1.2)
    axv.set_xlabel("angle = theta (deg), 0 = +z wire axis", fontsize=9, labelpad=12)
    axh.set_xlabel("angle = phi (deg), azimuth from +x", fontsize=9, labelpad=12)
    fig.legend(loc="center right", bbox_to_anchor=(1.0, 0.5), fontsize=8,
               title="element r=row c=col")
    fig.subplots_adjust(left=0.03, right=0.86, top=0.86, wspace=0.25)
    out = os.path.join(args.out_dir, f"{stem}_cuts.svg")
    fig.savefig(out, bbox_inches="tight"); plt.close(fig); _log_saved(out)


# --------------------------------------------------------------------------- #
#  3D lobes (static SVG)
# --------------------------------------------------------------------------- #
def render_3d(meta, thetas, phis, elements, args, stem):

    Ny, Nz, dual, sh, sv, spacing, centers, cy, cz = _layout_common(meta, args.pol_offset)
    # A single element is drawn bigger by default so it is legible alone, but
    # an explicit --gain-scale always wins rather than being silently dropped.
    gain_scale = args.gain_scale
    if gain_scale is None:
        gain_scale = 1.5 if args.element is not None else 0.45
    lobe = gain_scale * spacing
    sel = list(range(len(elements))) if args.element is None else [args.element]
    st = effective_stride(args, len(sel), len(thetas), len(phis))
    try:
        cmap = matplotlib.colormaps["viridis"]
    except Exception:
        cmap = plt.cm.get_cmap("viridis")

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    for k in sel:
        if args.pol is not None and dual and centers[k][5] != args.pol:
            continue
        r, ux, uy, uz = lobe_xyz(magnitude(elements[k]), thetas, phis, args.db,
                                 args.floor_db)
        cx, cyk, czk, row, col, pol = centers[k]
        X = cx + lobe * r * ux
        Y = (cyk - cy) + lobe * r * uy
        Z = (czk - cz) + lobe * r * uz
        # surface rasterized inside the SVG (axes, labels, title stay vector);
        # a fully vector surface is ~6 MB per panel.
        ax.plot_surface(X[::st, ::st], Y[::st, ::st], Z[::st, ::st],
                        facecolors=cmap(r[::st, ::st]), linewidth=0,
                        antialiased=False, shade=False, rasterized=True)
        ax.scatter([cx], [cyk - cy], [czk - cz], color="red", s=10)
    ax.set_title(f"Fig 2 - Panel {Ny}x{Nz} {'dual' if dual else 'single'}-pol: "
                 f"normalized |E| lobes at element positions")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y horiz (mm)")
    ax.set_zlabel("z vert (mm)")
    try:
        ax.set_box_aspect((1, max(Ny, 1), max(Nz, 1)))
    except Exception:
        pass
    out = os.path.join(args.out_dir, f"{stem}_3d.svg")
    fig.savefig(out, bbox_inches="tight", dpi=150); plt.close(fig); _log_saved(out)
    return out


DEFAULT_OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "output")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="directory for the SVGs (default: examples/output/)")
    ap.add_argument("--stride", type=int, default=0,
                    help="3D mesh stride; 0 = auto (full res for small panels)")
    ap.add_argument("--element", type=int, default=None,
                    help="plot only element K (0-based)")
    ap.add_argument("--db", action="store_true",
                    help="3D lobe radius in dB instead of linear")
    ap.add_argument("--floor-db", type=float, default=-30.0,
                    help="polar cut floor (dBi)")
    ap.add_argument("--phi-cut-deg", type=float, default=0.0,
                    help="azimuth of the vertical cut plane (deg); the plane "
                         "phi and phi+180 is plotted (default 0)")
    ap.add_argument("--theta-cut-deg", type=float, default=90.0,
                    help="elevation of the horizontal cut (deg, 0 = +z wire "
                         "axis; default 90)")
    ap.add_argument("--gain-scale", type=float, default=None,
                    help="3D lobe size, fraction of element spacing "
                         "(default: 0.45, or 1.5 when --element selects one)")
    ap.add_argument("--pol-offset", type=float, default=0.0,
                    help="x-separation between the two polarizations as a "
                         "fraction of spacing (0 = co-located, physically "
                         "correct; e.g. 0.3 to visually separate them)")
    ap.add_argument("--pol", type=int, default=None,
                    help="3D: show a single polarization: 0 or 1")
    ap.add_argument("--open", action="store_true",
                    help="open the 3D SVG in a browser when done")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="log the per-step detail as well as the stages")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(levelname)s] %(message)s")
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.csv))[0]

    step(1, "Read panel CSV")
    field("source", os.path.relpath(args.csv))
    meta, thetas, phis, elements = parse_panel_csv(args.csv)
    field("lattice", f"{meta['num_horz']}x{meta['num_vert']} "
                     f"{'dual' if meta['dual'] else 'single'}-pol, "
                     f"{len(elements)} elements")
    field("grid", f"{len(thetas)} theta x {len(phis)} phi")
    field("spacing", f"{meta['spacing_horz_mm']:g} x "
                     f"{meta['spacing_vert_mm']:g} mm")
    logging.debug("      %-14s %s", "absolute", os.path.abspath(args.csv))

    step(2, "Validate arguments")
    if args.element is not None and not 0 <= args.element < len(elements):
        check(False, f"--element {args.element} is within 0..{len(elements) - 1}")
        raise SystemExit(f"--element {args.element} out of range: "
                         f"panel has {len(elements)} elements, 0..{len(elements) - 1}")
    if args.pol is not None:
        if args.pol not in (0, 1):
            check(False, f"--pol {args.pol} is 0 or 1")
            raise SystemExit(f"--pol {args.pol} invalid: must be 0 or 1")
        if not meta["dual"]:
            check(False, "--pol requires a dual-polarized panel")
            raise SystemExit("--pol only applies to a dual-polarized panel; "
                             f"{stem} is single-polarized")
    if args.stride is not None and args.stride < 0:
        check(False, f"--stride {args.stride} is >= 0")
        raise SystemExit(f"--stride {args.stride} invalid: must be >= 0 (0 = auto)")
    if args.stride and args.stride >= max(len(thetas), len(phis)):
        check(False, f"--stride {args.stride} is finer than the grid")
        raise SystemExit(f"--stride {args.stride} too coarse for a "
                         f"{len(thetas)}x{len(phis)} grid: would render nothing")
    peak_dbi = max(np.nanmax(directivity_dbi(el, thetas, phis)) for el in elements)
    logging.debug("      %-14s %.2f dBi", "peak", peak_dbi)
    if args.floor_db >= peak_dbi:
        check(False, f"--floor-db {args.floor_db} is below the peak "
                     f"{peak_dbi:.1f} dBi")
        raise SystemExit(f"--floor-db {args.floor_db} is at or above the panel's "
                         f"peak directivity {peak_dbi:.1f} dBi; every cut would "
                         "sit below the floor")
    check(True, f"arguments are consistent with a "
                f"{len(thetas)}x{len(phis)} grid, peak {peak_dbi:.1f} dBi")

    step(3, "Render polar cuts")
    field("phi cut", f"{args.phi_cut_deg:g} deg plane, directivity vs theta")
    field("theta cut", f"{args.theta_cut_deg:g} deg, directivity vs phi")
    field("floor", f"{args.floor_db:g} dBi")
    render_cuts(meta, thetas, phis, elements, args, stem)

    step(4, "Render 3D lobes")
    field("elements", "all" if args.element is None
                      else f"element {args.element} only")
    field("radius", "dB" if args.db else "linear")
    out3d = render_3d(meta, thetas, phis, elements, args, stem)
    if args.open:
        field("opening", "3D SVG in the default browser")
        webbrowser.open("file://" + os.path.abspath(out3d))


if __name__ == "__main__":
    main()
