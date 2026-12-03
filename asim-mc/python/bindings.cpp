// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// bindings.cpp -- pybind11 module `asim_mc`, the Python interface to the
// public API in api/aerial_mc_api.h and api/panel_csv.h.
//
// Built by the `asim_mc_py` CMake target into build/asim_mc*.so:
//   cmake --build build --target asim_mc_py
//   PYTHONPATH=build python3 -c "import asim_mc"
#include <complex>
#include <stdexcept>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "aerial_mc_api.h"
#include "panel_csv.h"

namespace py = pybind11;
using emsolver::AntennaPanel;
using emsolver::AntennaPattern;
using emsolver::d_complex_h;

namespace {

// One AntennaPattern field ([freq][sample] on the C++ side) as a rectangular
// complex64 array of shape [n_freq, n_theta * n_phi]. The C++ storage is a
// vector of vectors, so the rows are not contiguous and the array is a copy,
// not a view.
py::array_t<std::complex<float>>
to_array(const std::vector<std::vector<d_complex_h>> &rows) {
  const py::ssize_t n_freq = static_cast<py::ssize_t>(rows.size());
  const py::ssize_t n_samples =
      n_freq > 0 ? static_cast<py::ssize_t>(rows[0].size()) : 0;
  for (const auto &row : rows)
    if (static_cast<py::ssize_t>(row.size()) != n_samples)
      throw std::runtime_error(
          "pattern rows differ in length; cannot form a rectangular array");

  py::array_t<std::complex<float>> out({n_freq, n_samples});
  auto view = out.mutable_unchecked<2>();
  for (py::ssize_t f = 0; f < n_freq; ++f)
    for (py::ssize_t s = 0; s < n_samples; ++s)
      view(f, s) = rows[static_cast<size_t>(f)][static_cast<size_t>(s)];
  return out;
}

} // namespace

PYBIND11_MODULE(asim_mc, m) {
  m.doc() =
      "Method-of-moments active element patterns for wire-dipole panels.\n"
      "\n"
      "Build a panel, solve it, read the per-element patterns:\n"
      "\n"
      "    import asim_mc\n"
      "    panel = asim_mc.AntennaPanel()\n"
      "    panel.frequencies = [3.6e9]\n"
      "    panel.reference_freq = 3.6e9\n"
      "    panel.thetas = [...]           # radians, at least 2 samples\n"
      "    panel.phis = [...]             # radians, at least 2 samples\n"
      "    panel.num_loc_antenna_horz = 4\n"
      "    panel.num_loc_antenna_vert = 2\n"
      "    panel.antenna_spacing_horz = 5.0   # cm\n"
      "    panel.antenna_spacing_vert = 5.0   # cm\n"
      "    patterns = asim_mc.compute_mutual_coupling_patterns(panel)\n"
      "\n"
      "The list-valued panel fields (frequencies, thetas, phis,\n"
      "antenna_names, antenna_pattern_indices) are converted by value in both\n"
      "directions: assign a whole sequence. Mutating what a read returns\n"
      "(panel.thetas.append(x)) changes a copy and does not reach the panel.";

  py::class_<AntennaPanel>(m, "AntennaPanel",
                           "Panel geometry, angle grids and frequency. Units: "
                           "spacings in cm, roll angles and angle grids in "
                           "radians, frequencies in Hz.")
      .def(py::init<>())
      .def_readwrite("panel_name", &AntennaPanel::panel_name)
      .def_readwrite("antenna_names", &AntennaPanel::antenna_names)
      .def_readwrite("antenna_pattern_indices",
                     &AntennaPanel::antenna_pattern_indices)
      .def_readwrite("frequencies", &AntennaPanel::frequencies,
                     "Hz. Exactly one frequency is supported.")
      .def_readwrite("thetas", &AntennaPanel::thetas, "radians")
      .def_readwrite("phis", &AntennaPanel::phis, "radians")
      .def_readwrite("reference_freq", &AntennaPanel::reference_freq, "Hz")
      .def_readwrite("dual_polarized", &AntennaPanel::dual_polarized)
      .def_readwrite("num_loc_antenna_horz", &AntennaPanel::num_loc_antenna_horz)
      .def_readwrite("num_loc_antenna_vert", &AntennaPanel::num_loc_antenna_vert)
      .def_readwrite("antenna_spacing_horz", &AntennaPanel::antenna_spacing_horz,
                     "cm")
      .def_readwrite("antenna_spacing_vert", &AntennaPanel::antenna_spacing_vert,
                     "cm")
      .def_readwrite("antenna_roll_angle_first_polz",
                     &AntennaPanel::antenna_roll_angle_first_polz, "radians")
      .def_readwrite("antenna_roll_angle_second_polz",
                     &AntennaPanel::antenna_roll_angle_second_polz, "radians");

  py::class_<AntennaPattern>(
      m, "AntennaPattern",
      "One element's active element pattern over the panel's (theta, phi) "
      "grid, laid out theta-major (phi fastest).")
      .def(py::init<>())
      .def_readwrite("pattern_type", &AntennaPattern::pattern_type)
      .def_property_readonly(
          "ampls_theta",
          [](const AntennaPattern &p) { return to_array(p.ampls_theta); },
          "complex64 array of shape [n_freq, n_theta * n_phi] (a copy)")
      .def_property_readonly(
          "ampls_phi",
          [](const AntennaPattern &p) { return to_array(p.ampls_phi); },
          "complex64 array of shape [n_freq, n_theta * n_phi] (a copy)");

  m.def("compute_mutual_coupling_patterns",
        &emsolver::compute_mutual_coupling_patterns, py::arg("panel"),
        py::call_guard<py::gil_scoped_release>(),
        "Standard entry point: one active element pattern per element. Runs "
        "on the GPU in a CUDA build (the default), on the CPU in a "
        "-DASIM_MC_ENABLE_CUDA=OFF build; the output is identical either way. "
        "Raises ValueError when configured wire segments physically overlap.");

  m.def("compute_mutual_coupling_patterns_cpu",
        &emsolver::compute_mutual_coupling_patterns_cpu, py::arg("panel"),
        py::call_guard<py::gil_scoped_release>(),
        "CPU reference implementation, available in every build. This is the "
        "numerical reference the GPU path is verified against.");

  m.def("write_panel_csv", &emsolver::write_panel_csv, py::arg("path"),
        py::arg("panel"), py::arg("patterns"),
        py::call_guard<py::gil_scoped_release>(),
        "Write the asim_em / AODT-importable panel CSV describing `panel` and "
        "its per-element `patterns`. Spacings are written as mm and angles as "
        "degrees; see README section 7.");
}
