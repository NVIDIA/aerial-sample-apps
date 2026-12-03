# Changelog

This file details the notable new features, changes, fixes, and limitations of each release of asim_mc. Each release lists the platform version it was validated with. For platform changes, see the release notes for [Aerial Omniverse Digital Twin][aodt].

[aodt]: https://docs.nvidia.com/aerial/aodt/release-notes

## Release 1.0.0 (December 2026)

Initial release. Validated with:

- Aerial Omniverse Digital Twin 1.6.0

### New Features

- **Mutual coupling for wire-antenna arrays.** asim_mc computes what each element of an antenna panel radiates once its neighbours are accounted for. It solves the coupled currents on all elements with the Method of Moments (MoM) and returns one Active Element Pattern (AEP) per element, instead of one isolated pattern for every element.
- **GPU and CPU paths.** In a CUDA build, `compute_mutual_coupling_patterns` runs on the GPU. `compute_mutual_coupling_patterns_cpu` is always available and is the numerical reference. A CPU-only build is selected with `-DASIM_MC_ENABLE_CUDA=OFF`.
- **C++ and Python interface.** The C++ API is in `api/aerial_mc_api.h`. The Python module `asim_mc` exposes `AntennaPanel`, `AntennaPattern`, both compute functions, and `write_panel_csv`.
- **Panel files for AODT.** The `export_panel_csv` tool (C++) and `write_panel_csv` (C++ and Python) write a panel CSV. AODT reads it as `panel_file` in the simulation YAML, with the RU set to `aerial_gnb_panel_type: 1`.
- **Single and dual-polarized panels.** A panel is a uniform array of half-wave dipoles with a set element count, spacing, and polarization. `examples/panel_ula.py` and `examples/panel_ura.py` build a line array and a rectangular array.
- **Panel visualization.** `tools/visualize_panel.py` writes static SVG figures: polar directivity cuts and 3D lobes. The figures show the coupled pattern of each element.
- **Input validation.** asim_mc refuses a bad frequency, non-finite or negative spacing, non-finite roll angles, a non-positive element count, overlapping wire segments, and an angle grid that is non-uniform or too coarse.
- **Test suite.** `ctest` runs 17 tests in a CPU-only build and 19 with CUDA. They cover reference impedances, two-wire cases, frequency scaling, malformed input, random-panel fuzzing, Python bindings, and CPU-versus-GPU equivalence.

### Known Issues and Limitations

- **One element type.** Only the half-wave dipole is supported. Patch elements and horns are out of scope.
- **Frequency.** The supported band is 0.5 to 6 GHz. A panel has exactly one frequency.
- **Environment.** The model is free space. It has no ground plane, no dielectric, and no finite-array edge treatment beyond what the geometry itself produces.
- **Element spacing.** Vertically stacked elements need centres at least 0.5 wavelengths apart. The two polarizations of one position overlap in volume, so they are held apart in depth. A panel that violates this is refused.
- **Angle grids.** The theta and phi grids must be uniform. The CSV writer rejects non-uniform grids and writes grid endpoints at 9 significant digits.
- **AODT panel files.** The block count in a panel file must equal Nh x Nv x (2 if dual-polarized), with one common frequency. AODT rejects a panel file passed through `antenna_names`.
- **Verification scope.** The CPU-versus-GPU checks show that both paths agree. They do not show that the physics is right.
- **Python versions.** The Python module is tested with Python 3.8, 3.9, and 3.10. Newer versions are untested but not refused. The examples need numpy 1.24.4 or newer and matplotlib 3.7.5 or newer.
- **Build.** CMake fetches Eigen, pybind11, and RapidCheck at configure time, so the first configure needs network access. The Python module is built for the first `python3` on `PATH` and must be imported with that interpreter.
