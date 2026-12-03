# asim_mc: mutual coupling in wire-antenna arrays

## Table of contents

- [2. Concept](#2-concept)
- [3. Quick start](#3-quick-start)
- [4. Visualize](#4-visualize)
- [5. Examples](#5-examples)
- [6. Library Usage](#6-library-usage)
- [7. Mutual coupling in AODT](#7-mutual-coupling-in-aodt)
- [8. References](#8-references)
- [Appendix: Verification](#appendix-verification)

## 1. Abstract

`asim_mc` computes what each element of an antenna array actually radiates
once neighbouring elements are accounted for, instead of assuming every
element radiates an identical, isolated pattern. It solves the coupled
currents on all elements from Maxwell's equations, by the Method of Moments (MoM), and
returns one Active Element Pattern (AEP) per element, ready to combine into a
real, finite-array beam.

See [4. Visualize](#4-visualize) to plot an exported panel and compare the
coupled patterns against the ideal isolated one.

## 2. Concept

What most system-level tools assume:

- One isolated antenna pattern, multiplied by an Array Factor (AF).
- That is closed-form and cheap, and wrong for a real panel.

What a real panel does:

- Put antennas close together and they stop being independent.
- The field radiated by one element drives current on its neighbours.
- Those neighbours re-radiate it.
- Every element sits in the electromagnetic presence of every other, each
  acting as a passive load on the rest.

The consequence:

- No element radiates the ideal isolated pattern any more.
- They do not all deviate the same way. An element at the centre of a panel
  sees a different environment than one at the edge, so it radiates a
  different pattern.

This library computes what each element actually radiates in situ: its
Embedded Element Pattern (EEP), the pattern of one element driven while every
other element sits terminated on the panel. Also called the Active Element
Pattern (AEP). The two name the same quantity, and EEP is the term used
everywhere below.

One element type is supported: the half-wave dipole. Every element on every
panel here is a linear dipole 0.5 λ long at the panel frequency. The element
is not a parameter, so what varies from panel to panel is the lattice, the
spacing, the polarization and the frequency. Patch elements and horns are out
of scope. The rest of the limits are in [A.1 Model limits](#a1-model-limits).

### 2.1 The method

A full-wave numerical solution: the currents on the elements are solved from
Maxwell's equations, not inferred from a pattern model.

Each element is modelled as a thin wire dipole. The thin-wire electric field
integral equation is discretized with triangular basis functions and solved by
**MoM**, giving:

1. **The mutual impedance matrix, Z.** Elements are numbered 1 to N over the
   panel lattice:

   ```
           elem 1   elem 2   elem 3    ...   elem N
   elem 1 [ Z_11     Z_12     Z_13     ...   Z_1N  ]
   elem 2 [ Z_21     Z_22     Z_23     ...   Z_2N  ]
   elem 3 [ Z_31     Z_32     Z_33     ...   Z_3N  ]
     ...  [  ...      ...      ...     ...    ...  ]
   elem N [ Z_N1     Z_N2     Z_N3     ...   Z_NN  ]
   ```

   - The diagonal, Z_11 to Z_NN, holds the self impedances: what each element
     presents on its own.
   - Any off-diagonal Z_mn is the mutual impedance between element m and
     element n: how current on n drives voltage on m.
   - The matrix is symmetric, Z_mn equals Z_nm, because the coupling is
     reciprocal.

2. **Active element patterns.** The impedance matrix combined with the generator
   loading gives each element's in-situ pattern over a requested `(θ, φ)`
   grid. These are the per-element patterns that replace the single ideal one.

Both single-polarized and dual-polarized (crossed-dipole) panels are supported.

## 3. Quick start

Build, then run the test suite. See [5. Examples](#5-examples) for runnable
example tasks.

**Every command in this README runs from the repository root.** The paths in
them (`build/`, `examples/`, `tools/`) are relative to it, so a shell sitting
in a subdirectory will not find them. To be sure:

```bash
cd "$(git rev-parse --show-toplevel)"
```

The example scripts themselves resolve their own location, so their output
always lands in `examples/output/` whatever the working directory was. It is
only the command paths that need the root.

### 3.1 Build

Standard build is GPU-accelerated and requires CUDA:

```bash
cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j
```

CUDA architecture defaults to `native`. Override with e.g.
`-DCMAKE_CUDA_ARCHITECTURES=120`. `-DCMAKE_CUDA_COMPILER=` can be
omitted if `nvcc` is on `PATH`.

CPU-only fallback, no CUDA required (enough for everything else in this
Quick start):

```bash
cmake -S . -B build -DASIM_MC_ENABLE_CUDA=OFF
cmake --build build -j
```

The build produces the Python module alongside the C++ targets:

```
build/asim_mc.cpython-<ver>-<platform>.so   # import asim_mc
```

`PYBIND11_FINDPYTHON` (set in `CMakeLists.txt`) makes CMake's `FindPython`
pick whichever `python3` is first on `PATH` at configure time; the module is
built against that interpreter's ABI, so the `python3` used for every command
below has to be the same one, or the `import asim_mc` in
[6. Library Usage](#6-library-usage) fails. Tested: Python 3.8.20, 3.9.25 and
3.10.12, each a full CPU-only build and `ctest --test-dir build` (17/17,
including the `python_bindings` test). pybind11 v2.13.6 (pinned above)
requires 3.7+, so anything older fails at the `cmake -S` step above rather
than building something broken. Newer than 3.10 is untested, not refused.

Nothing is installed. The example scripts add `build/` to `sys.path`
themselves; anywhere else, use `PYTHONPATH=build`. `numpy` is needed to run
the examples, `matplotlib` additionally to plot them; see
[4. Visualize](#4-visualize) for the one-time setup.

### 3.2 Run the test suite

```bash
ctest --test-dir build
```

Expected result: `100% tests passed, 0 tests failed out of 17` in a CPU-only
build, out of 19 in a CUDA build (the two extra entries are the GPU/CPU
equivalence gates).

## 4. Visualize

One-time setup:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "numpy>=1.24.4" "matplotlib>=3.7.5"
```

Floors, not exact pins: `pip install numpy matplotlib` with no constraint
resolves to a different numpy major per interpreter (numpy dropped 3.8
support at 2.0), so the version actually used depends on which Python built
the module. Tested combinations, same three interpreters as
[3.1 Build](#31-build): numpy 1.24.4/2.0.2/2.2.6 against `test_bindings.py`,
and matplotlib 3.7.5/3.9.4/3.10.9 against `tools/visualize_panel.py`. The
floor pair (numpy 1.24.4, matplotlib 3.7.5) was also verified on the two
newer interpreters, so it is the safe lower bound everywhere, not just on
3.8.

Per-example plot commands are paired with their run commands in
[5. Examples](#5-examples) below. General form:

```bash
python3 tools/visualize_panel.py <csv>
```

Writes two static SVGs to `examples/output/`:

| File | Content |
|---|---|
| `<stem>_cuts.svg` | one figure, two polar plots: directivity (dBi) vs θ in the plane `--phi-cut-deg` / +180 (default 0, right / left half), and vs φ at `--theta-cut-deg` (default 90). One curve per element |
| `<stem>_3d.svg` | every element's normalized pattern as a lobe at its panel position |

Arguments:

| Argument | Default | Meaning |
|---|---|---|
| `<csv>` | required | the panel CSV to plot |
| `--out-dir DIR` | `examples/output/` | directory for the SVGs |
| `--element K` | all | plot only element K, 0-based. Out of range is refused |
| `--phi-cut-deg D` | 0 | azimuth of the vertical cut plane, degrees. The plane φ and φ+180 is plotted |
| `--theta-cut-deg D` | 90 | elevation of the horizontal cut, degrees. 0 is the +z wire axis |
| `--floor-db D` | -30 | polar cut floor, dBi, and the 3D dB lobe floor when `--db` is set. Must sit below the panel's peak directivity |
| `--db` | off | 3D lobe radius in dB instead of linear, floored at `--floor-db` |
| `--stride N` | 0 | 3D mesh stride. 0 is auto, full resolution for small panels. A stride at or above the grid size is refused rather than rendering nothing |
| `--pol 0\|1` | both | 3D only, dual-polarized panels only: show a single polarization. Refused on a single-polarized panel or an out-of-range value |
| `--pol-offset F` | 0 | x-separation between the two polarizations as a fraction of spacing. 0 is co-located and physically correct, raise it only to separate them visually |
| `--gain-scale F` | 0.45, or 1.5 with `--element` | 3D lobe size, fraction of element spacing |
| `--open` | off | open the 3D SVG in a browser when done |

## 5. Examples

Two scripts, one per array shape. Both take every setting as an argument.
Each one names the file it wrote and prints the plot command for it, so
there is no path to know in advance.

### 5.a ULA (Uniform Linear Array), a row or a column

`panel_ula.py` builds one line of equally spaced dipoles and writes its CSV.

| Knob | Default | Meaning |
|---|---|---|
| `--elements N` | 4 | positions in the line |
| `--axis horizontal\|vertical` | `horizontal` | which way the line runs |
| `--spacing-lambda S` | 0.25 | pitch in wavelengths |
| `--dual-polarized` | off | a crossed pair at every position, two elements each |

Every knob at once:

```bash
python3 examples/panel_ula.py \
    --elements 8 \
    --axis horizontal \
    --spacing-lambda 0.5 \
    --dual-polarized
```

Plot what it wrote:

```bash
python3 tools/visualize_panel.py examples/output/ula_h8_dual_0p50lam.csv
```

### 5.b URA (Uniform Rectangular Array), a rectangular lattice

`panel_ura.py` builds a lattice with a pitch per axis, and writes the CSV AODT
imports.

| Knob | Default | Meaning |
|---|---|---|
| `--horizontal N` | 4 | columns across |
| `--vertical N` | 2 | rows up |
| `--spacing-h-lambda S` | 0.25 | horizontal pitch in wavelengths |
| `--spacing-v-lambda S` | 0.5 | vertical pitch in wavelengths |
| `--dual-polarized` | off | a crossed pair at every position, two elements each |
| `--cpu` | off | CPU reference instead of the standard entry point |

Every knob at once:

```bash
python3 examples/panel_ura.py \
    --horizontal 4 \
    --vertical 2 \
    --spacing-h-lambda 0.5 \
    --spacing-v-lambda 0.5 \
    --dual-polarized \
    --cpu
```

Plot what it wrote:

```bash
python3 tools/visualize_panel.py examples/output/ura_4x2_dual_h0p50_v0p50lam.csv
```

Pitch has a floor: parallel elements side by side go down to 0.02 λ, collinear
ones end to end cannot close below 0.5 λ, and a crossed pair puts a collinear
pair on both axes. Below the floor the script says so and stops.

## 6. Library Usage

The API (application programming interface) is the same set of calls from
Python and C++. Python is the documented path and the one the examples use.

```python
import asim_mc

panel = asim_mc.AntennaPanel()      # geometry + theta/phi grids + frequency
panel.frequencies = [3.6e9]         # Hz, exactly one frequency
panel.reference_freq = 3.6e9
panel.thetas = [...]                # radians, 0..pi, at least 2 samples
panel.phis = [...]                  # radians, 0..2*pi, at least 2 samples
panel.num_loc_antenna_horz = 4
panel.num_loc_antenna_vert = 2
panel.antenna_spacing_horz = 5.0    # cm
panel.antenna_spacing_vert = 5.0    # cm
panel.antenna_roll_angle_first_polz = 0.0    # radians
panel.antenna_roll_angle_second_polz = 1.5707963   # radians
panel.dual_polarized = False

eeps = asim_mc.compute_mutual_coupling_patterns(panel)
```

One `AntennaPattern` per element, holding that element's EEP
over the `(θ, φ)` grid in `ampls_theta` / `ampls_phi`, laid out θ-major
(φ fastest). From Python those two are `complex64` numpy arrays of shape
`[n_freq, n_theta * n_phi]`, so a cut is a slice of a reshaped grid rather
than index arithmetic:

```python
grid = eeps[0].ampls_theta[0].reshape(n_theta, n_phi)
theta_cut = abs(grid[:, 0])         # phi = 0, theta swept
```

Two things to know on the Python side:

- `ampls_theta` / `ampls_phi` are copies, not views. The C++ storage is a
  vector of vectors, so the rows are not contiguous and no view is possible.
  Read each one once and keep it if you need it repeatedly.
- The list-valued panel fields (`frequencies`, `thetas`, `phis`,
  `antenna_names`, `antenna_pattern_indices`) are converted by value in both
  directions. Assign a whole sequence; `panel.thetas.append(x)` mutates a copy
  and does not reach the panel.

Elements come back polarization-major: for a dual-polarized panel with `N`
positions, `eeps[0:N]` is the first polarization and `eeps[N:2N]` the second,
so the two halves of one crossed pair are `N` apart. Within a polarization the
lattice is row-major, column fastest:

```
index = pol * N + row * horizontal + col        N = horizontal * vertical
```

For a 2x2 dual-polarized panel (`N = 4`, eight elements):

| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| polarization | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 2 |
| row | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 1 |
| column | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 1 |

Element 0 and element 4 are the crossed pair at row 0, column 0: same
position, two polarizations. The rule is set by `place_wires_dual_pol()` and
`is_colocated_cross_polar_pair()` in `src/array_wire.cpp`, and the exported
CSV uses this same order (see [7.1 Export a Panel CSV](#71-export-a-panel-csv)).

Each polarization is reported in its own local frame, rotated by that
polarization's roll angle (see A.3), so the two halves of a crossed pair
look alike and are told apart by their roll angle, not by the shape of the
lobe. Comparing two elements to decide which polarization they belong to does
not work; use the index rule.

`compute_mutual_coupling_patterns()` is the standard entry point, GPU in a CUDA
build, CPU in a fallback build. `compute_mutual_coupling_patterns_cpu()` is
always available and returns the CPU result. A configuration whose wire
segments physically overlap raises `ValueError`.

The same API in C++, for callers linking `libasim_mc.a` directly:

```cpp
#include "aerial_mc_api.h"

emsolver::AntennaPanel panel;   // same fields, same units as above
std::vector<emsolver::AntennaPattern> eeps =
    emsolver::compute_mutual_coupling_patterns(panel);
```

## 7. Mutual coupling in AODT

AODT, the Aerial Omniverse Digital Twin, is NVIDIA's Radio Access Network
(RAN) system simulator. Export the panel this library computes, then point a
Radio Unit (RU) at it: AODT uses those per-element patterns wherever it would
have used its own built-in element pattern.

### 7.1 Export a Panel CSV

```bash
# out.csv, Ny (horizontal), Nz (vertical), single|dual, n_theta, n_phi
./build/export_panel_csv                          # default: panel_export.csv, 4x2 single, 91x180
./build/export_panel_csv panel.csv 8 4 dual 181 360
```

Unlike the example scripts, this tool writes to the path it is given, relative
to the current directory, so both of the lines above drop a CSV in the
repository root.

Emits the panel-file format AODT imports.
`python3 examples/panel_ura.py` writes one to `examples/output/` through the
same `write_panel_csv()` call. See [5. Examples](#5-examples) below for worked
examples with full output.

The angle grids are always uniform, since the solver cannot produce anything
else, so the CSV's `start end count` header matches what AODT's reader rebuilds
with a `linspace`. The writer also rejects a non-uniform grid outright, in case
it is ever called on data that did not come from the solver. Grid endpoints are
written at 9 significant digits, so the radian grid AODT rebuilds from the
degree endpoints matches the grid the amplitudes were computed on to within
1e-6 rad.

### 7.2 Declare the panel in the simulation

AODT describes a scene in YAML:

- Panels.
- Radio Units (RUs).
- User Equipment (UE).
- Materials.

A panel is normally built from one of AODT's built-in element patterns
replicated on a lattice. The CSV this repository exports replaces
that: one file carries the lattice, the spacing, the roll angles, the
frequency and one EEP per element, and AODT uses those EEPs wherever it would
have used the built-in element pattern.

1. Export the panel and put the CSV where the simulation configuration can
   reach it. Paths in the YAML are relative to the directory AODT is launched
   from.

   ```bash
   ./build/export_panel_csv panel_4x2.csv 4 2 single 181 360
   ```

2. Declare it in the `Panels` block of `simulation.yaml` with `panel_file`.
   Such a panel takes everything from the CSV. Do not add an `update` entry
   for its id, and do not combine `panel_file` with `antenna_names`.

   ```yaml
   sim:
     Panels:
       add:
         - id: 1
           panel_file: panels/panel_4x2.csv
         - id: 2
       update:
         - ids: [2]
           attributes:
             antenna_names: [halfwave_dipole]
             dual_polarized: false
             num_loc_antenna_horz: 4
             num_loc_antenna_vert: 2
             antenna_spacing_horz_mm: 50.0
             antenna_spacing_vert_mm: 50.0
             antenna_roll_angle_first_polz_degree: 0.0
             antenna_roll_angle_second_polz_degree: 90.0
             reference_freq_mhz: 3600.0
   ```

3. Point an RU at the panel by id. Nothing else in the configuration
   changes, and the simulation is launched the usual way.

   ```yaml
   sim:
     RUs:
       update:
         - ids: [1]
           attributes:
             aerial_gnb_panel_type: 1
   ```

4. What AODT checks when it reads the file, and rejects otherwise: the number
   of `[Antenna k]` blocks equals `HorizontalElements x VerticalElements x
   (2 if dual)`, all blocks carry the same `Frequency`, and the file starts
   with `[Antenna panel parameters]`. A panel file passed through
   `antenna_names` instead of `panel_file` is rejected: that key imports a
   single element pattern, not a panel.

Units across the three boundaries, so nothing is converted twice:

| Quantity | `AntennaPanel` (this API) | panel CSV | AODT YAML |
|---|---|---|---|
| element spacing | cm | mm (`HorizontalSpacing`) | mm (`antenna_spacing_*_mm`) |
| roll angles | rad | deg (`RollAngle*Polarization`) | deg (`*_polz_degree`) |
| frequency | Hz (`frequencies`, `reference_freq`) | Hz (`Frequency`, e.g. `3600000000` for 3.6 GHz) | MHz, the importer sets `reference_freq_mhz` = `Frequency` / 1e6 |
| θ, φ | rad (`thetas`, `phis`) | deg (`Thetas 0 180 181`) | rad, taken from the CSV header |
| fields | linear complex `E_theta`, `E_phi` per (θ, φ) | same, `EThetaReal,EThetaImag,EPhiReal,EPhiImag` | same |

Element order in the CSV is the API's own order, unchanged: polarization-major,
and row-major over positions within a polarization. The two halves of one
crossed pair are `N` blocks apart, with `N` the number of lattice positions.

## 8. References

Theory bibliography, textbooks and papers behind the model, is in
[`documentation/REFERENCES.md`](documentation/REFERENCES.md).

## Appendix: Verification

Reference sources, plots and test-tree layout behind the checks summarized in
the main sections above.

### A.1 Model limits

**The element.** Always the same one: a linear, half-wave dipole, length 0.5 λ
at the panel frequency. There is no other element type, and the element is not
a parameter.

**The frequency.** 0.5 to 6 GHz. Since the element is half a wavelength long,
its physical size changes with frequency, and so does every spacing below,
which is why spacings are given in wavelengths.

**Spacing.** Two wires cannot occupy the same space, and what that costs
depends on how they sit relative to each other:

- Stacked end to end, along their own axis: two vertically polarized elements
  one above the other are collinear, so their centres cannot be closer than
  one element length, 0.5 λ. Any less and the wires run through each other.
- Side by side, across their axis: two elements at the same height can sit much
  closer than 0.5 λ, because nothing is in the way.
- Crossed polarizations: two elements with different roll angles sweep through
  each other's volume, so they overlap long before their centres get close.
  This is why the two polarizations of one position are held apart in depth
  rather than being truly co-located.

A panel that violates this is refused. Exact endpoint contact stays legal, and
so does the crossed pair of a single lattice position.

**The environment.** Free space, nothing else:

- No ground plane.
- No dielectric.
- No finite-array edge treatment beyond what the geometry itself produces.

**Cross-polarization.** A rolled element still radiates a component on the
other polarization, and that coupling is computed rather than assumed to be
zero.

**Angular resolution.** The θ and φ grids are inputs:
ask for the sampling the downstream use needs and the patterns are returned on
exactly that grid.

**Dual polarization.** Supported end to end, including the export.

Malformed input gets a message instead of an unvalidated number. That covers a
frequency out of band, zero, negative or absent; a non-finite or negative
spacing; a non-finite roll angle; a non-positive element count; and an angle
grid that is non-uniform, non-finite, or too coarse to integrate.

### A.2 Making it tractable for large panels

Two things keep large arrays cheap to run:

- **Lattice structure.** A uniformly spaced panel has a mutual-impedance matrix
  that is block-Toeplitz: the coupling between two elements depends only on
  their separation, not their absolute position. One row determines the whole
  matrix, so the expensive integral evaluation scales with the number of
  distinct separations rather than with the number of element pairs.
- **GPU kernels.** The angular pattern stage, the outer product of every
  element against every `(θ, φ)` sample, which dominates cost for fine
  grids, runs on CUDA. No specific GPU is required. `CMAKE_CUDA_ARCHITECTURES`
  defaults to `native` (see [3.1 Build](#31-build)), so the build targets
  whatever device it's compiled on. Speedup over the CPU path scales with the
  device: an 8×4 dual-polarized panel at 181×360 evaluated about 486× faster,
  bit-identical to CPU.

The impedance assembly itself runs on CPU/Eigen in both builds, so the two paths
differ in speed, not in result.

### A.3 Polarization and the local reference frame

Every element is the same half-wave dipole. What makes one element vertically
polarized and another horizontally polarized is its **roll angle**: the dipole
is rotated about the panel normal. A dual-polarized position carries two of
them, crossed.

Two frames are in play, and consumers of the output need both:

- **The panel frame** is shared. Element positions and the coupling between
  them live here, because coupling depends on where the wires actually are
  relative to each other.
- **The local frame** belongs to one element, rolled with it. Each element's
  pattern is reported here, not in the panel frame.

So the patterns come out **per polarization, each in its own rotated frame**.
An element is not handed to you pre-aligned with the panel axes: to place its
pattern in the panel frame, rotate it by that polarization's roll angle. The
exported CSV carries those angles for exactly this reason.

One consequence catches people out. In its own local
frame the dipole lies along the local z axis, so the field sits entirely in the
θ component and the φ component is zero. That is the frame convention, not a
missing cross-polar term. Cross-polar **coupling**, how a vertical element
loads a horizontal one, is computed in the panel frame where it belongs.

What the model does and does not cover, and what it refuses outright, is in
[A.1 Model limits](#a1-model-limits).

### A.4 Reference sources

Every curve is checked against an independently-sourced value, never against
another run of this library's own code. The anchor case (parallel dipoles)
comes from a published literature table. Every other configuration is
checked against an independent, third-party electromagnetics solver that
shares no code with this library, and that solver is itself validated
against the same published literature table before it's trusted for the
geometries no textbook covers (collinear, echelon, orthogonal, crossed,
oblique).

### A.5 Sliding curves

Each case below slides one element (B) past a fixed one (A) and tracks the
resulting mutual impedance, solid is the independent reference, dashed is
the production solver. The two track each other across the whole slide range,
so the whole curve shape matches and not only a few sampled points. Mutual
impedance between two coupled dipoles
is a physically well-understood oscillatory, decaying function of
separation, and every curve traces that expected shape. Four cases cover the
basic ways two elements in a panel can sit relative to each other: side by
side, end to end, and offset diagonally in each direction.

#### A.5.1 Parallel

- Elements: 2 horizontal, 1 vertical (side by side)
- B slides along the horizontal axis, A fixed
- Reference: in-tree closed form

![T01 parallel: geometry and Re/Im(Z) sliding curve](documentation/assets/verification/t01_sliding_curve.svg)

#### A.5.2 Collinear

- Elements: 1 horizontal, 2 vertical (end to end, shared axis)
- B slides along the vertical axis, A fixed
- Reference: independent literature source

![T02 collinear: geometry and Re/Im(Z) sliding curve](documentation/assets/verification/t02_sliding_curve.svg)

#### A.5.3 Echelon, horizontal slide

- Elements offset diagonally: 0.5λ fixed vertical offset
- B slides along the horizontal axis, A fixed
- Reference: independent literature source

![T03 echelon (horizontal slide): geometry and Re/Im(Z) sliding curve](documentation/assets/verification/t03_sliding_curve.svg)

#### A.5.4 Echelon, vertical slide

- Elements offset diagonally: 0.5λ fixed horizontal offset
- B slides along the vertical axis, A fixed
- Reference: independent literature source

![T04 echelon (vertical slide): geometry and Re/Im(Z) sliding curve](documentation/assets/verification/t04_sliding_curve.svg)

### A.6 Unit tests

```bash
ctest --test-dir build            # everything below
```

| test | what it covers |
|---|---|
| `library_mom_unit_tests` | core solver unit checks |
| `mom_logger_unit_tests` | logger level parsing and sink routing |
| `mom_api_unit_tests` | public API contract |
| `mom_bug_tests` | regressions for fixed defects |
| `mom_excitation_compare` | excitation-mode consistency |
| `mom_dimension_validation` | input-shape validation |
| `eep_geometry` | element geometry the pattern stage uses |
| `unquantised_spacing` | elements sit where the caller asked, and stay well behaved off the old segment grid |
| `mom_size_stress` | large-panel stress |
| `random_panel_fuzz` | randomized panels from a deliberately hostile domain |
| `property_configuration_tests` | property-based (rapidcheck) checks that invalid panel configurations are refused with a named error |
| `mutual_impedance_reference_tests` | sliding-curve checks against the reference tables, A.4-A.5 |
| `two_wire_case_test` | two-wire, arbitrary-angle harness |
| `frequency_scaling` | the whole reference matrix re-run across 1-6 GHz |
| `export_panel_csv_smoke` | `export_panel_csv` drives the solver end to end and writes the CSV |
| `python_bindings` | Python interface: field round-trips, array shape and dtype, error mapping, CSV writing (`tests/test_bindings.py`) |

Most tests build a small geometry, run it through the production solver, and
compare the result against a value sourced independently of this codebase.
Some tests fix one configuration, such as the bug regressions and the API
contracts. Others sweep a parameter, element spacing, excitation type or panel
size, and check every point of the sweep against its tolerance rather than
only the endpoints.

Regression gates, all in `tests/regression_gates.cpp`, registered with ctest
(CPU-only unless noted):

```bash
ctest --test-dir build -R branch_check       # numeric vs closed-form, four array geometries (smoke-run, no pass/fail of its own)
ctest --test-dir build -R prove_equivalence  # CPU vs GPU, 8 configs, bit-identical (CUDA build only)
ctest --test-dir build -R mc_equivalence     # CPU vs GPU, randomized panels (CUDA build only)
```

The CPU-vs-GPU gates prove the two build paths agree. They say nothing about
whether the physics is right, and a defect present in both is invisible to
them, which is what the other gates cover.

If `libcudart` is not on the loader path, prefix with
`LD_LIBRARY_PATH=/usr/local/cuda/lib64`.

### A.7 Glossary

- **AEP**, Active Element Pattern: another name for the EEP.
- **AF**, Array Factor: the term in classical array theory that combines one
  isolated element pattern with element positions and weights. This library
  replaces the "one element pattern for all" assumption AF relies on.
- **AODT**, Aerial Omniverse Digital Twin: NVIDIA's RAN system simulator, the
  consumer of the exported panel file.
- **EEP**, Embedded Element Pattern: the pattern of one element driven while
  every other element on the panel sits terminated. What this library computes.
- **MoM**, Method of Moments: the numerical technique this library solves with,
  discretize the thin-wire integral equation and solve for currents.
- **RAN**, Radio Access Network.
- **RU**, Radio Unit.
- **UE**, User Equipment.