// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include "prepare_dl_gpu.h"

namespace aerialsim {

PYBIND11_MODULE(prepare_dl_gpu, m) {
  m.doc() = "pybind11 MatX port of prepare_dl functions";
  pybind11::class_<PrepareDl>(m, "PrepareDl")
      .def(py::init<const py::object &,
                    uint64_t>()) // currently using uint64_t to pass stream from
                                 // python
      .def("cleanUp", &PrepareDl::cleanUp, "Clean-up for GPU prepare_dl")
      .def("init", &PrepareDl::init, "Init for GPU pepare_dl")
      .def("be_ctrl_init", &PrepareDl::be_ctrl_init,
           "Init for GPU pepare_dl in BE_Ctrl")
      .def("setup", &PrepareDl::setup, "Setup for GPU prepare_dl")
      .def("syncCells", &PrepareDl::syncCells,
           "Synch CUDA streams for all cells")
      .def("getOutputSignals", &PrepareDl::getOutputSignals,
           "Returns output signal vector")
      .def("getRxSignalAfterSvdBf", &PrepareDl::getRxSignalAfterSvdBf,
           "Returns rx signal with SVD BF applied at UE")
      .def(
          "loadInput",
          py::overload_cast<const std::vector<int> &,
                            const std::vector<std::vector<int>> &,
                            const py::dict &, const int>(&PrepareDl::loadInput),
          "Load input into GPU memory")
      .def("getFreqChannels", &PrepareDl::getFreqChannels,
           "Copy channels to CPU")
      .def("getAssociations", &PrepareDl::getAssociations,
           "Copy associations to CPU")
      .def("getSchedule", &PrepareDl::getSchedule, "Returns schedule")
      .def("getSinrss", &PrepareDl::getSinrss, "Returns Sinrss")
      .def("getMcss", &PrepareDl::getMcss, "Returns mcss")
      .def("getXtf", &PrepareDl::getXtf, "Returns xtf")
      .def("getTbInput", &PrepareDl::getTbInput,
           "Returns input transport block")
      .def("getRateMatchingOutput", &PrepareDl::getRateMatchingOutput,
           "Returns rate matching output")
      .def("getSelectedLayers", &PrepareDl::getSelectedLayers,
           "Returns selectedLayers")
      .def("getPorts", &PrepareDl::getPorts, "Returns ports")
      .def("getMaxPorts", &PrepareDl::getMaxPorts, "Returns maxPorts")
      .def("getBeamformers", &PrepareDl::getBeamformers,
           "Returns gnb beamformers")
      .def("getBeamformersUe", &PrepareDl::getBeamformersUe,
           "Returns ud beamformers")
      .def("getV", &PrepareDl::getV, " ")
      .def("getU", &PrepareDl::getU, " ")
      .def("getS", &PrepareDl::getS, " ")
      .def("getUeSnrs", &PrepareDl::getUeSnrs, "Returns ue snrs")
      .def("getUeSnrsSVD", &PrepareDl::getUeSnrsSVD, "Returns ue snrs")
      .def("prerun", &PrepareDl::prerun,
           "Temporary placeholder for stuff to run before Run")
      // Use explicit lambda to bypass pybind11 list_caster for
      // std::vector<Channels<cuda::std::complex<float>,...>>, which triggers
      // an ADL ambiguity between pybind11::detail::forward_like and
      // cuda::std::__4::forward_like in pybind11 v2.9.1.
      .def(
          "getChannels",
          [](PrepareDl &self) {
            py::list result;
            for (const auto &ch : self.getChannels()) {
              result.append(py::cast(ch, py::return_value_policy::copy));
            }
            return result;
          },
          "getChannels object from prepareDL")
      .def("run", &PrepareDl::run, "Run function");
  py::class_<asim_cuphy::PuschPipeline>(m, "PuschPipeline").def(py::init<>());
}
} // namespace aerialsim