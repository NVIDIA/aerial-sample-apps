// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "asim.hpp"

using namespace aerialsim;

PYBIND11_MODULE(abstractions, m) {
  m.doc() = "pybind11 abstractions for AerialSim python abstractions";

  py::class_<aerialsim::Schedule<uidType>>(m, "MatXSchedule")
      .def(py::init<const py::dict &, const py::object &, const py::object &,
                    const py::object &>())
      .def(py::init());
  // Channels
  py::class_<
      aerialsim::Channels<ChannelsValueType, cidType, uidType, CfrType::BE>>(
      m, "MatXChannels")
      .def(py::init<Config, py::dict &, const py::dict &, const bool,
                    const bool>())
      .def(
          "toPython",
          &Channels<ChannelsValueType, cidType, uidType, CfrType::BE>::toPython)
      .def("dump", &aerialsim::Channels<ChannelsValueType, cidType, uidType,
                                        CfrType::BE>::dump);
  py::class_<aerialsim::Config>(m, "MatXConfig")
      .def(py::init<std::string, const std::vector<cidType> &,
                    const std::vector<uidType> &>())
      .def_readwrite("fft_size", &aerialsim::Config::fft_size)
      .def("set_homogeneous_gnb_power_from_json",
           &aerialsim::Config::set_homogeneous_gnb_power_from_json)
      .def("set_homogeneous_ue_power_from_json",
           &aerialsim::Config::set_homogeneous_ue_power_from_json);
  py::class_<aerialsim::Layers<cidType, uidType, LayersValueType>>(m,
                                                                   "MatXLayers")
      .def(py::init<const py::dict &, const py::dict &, const py::dict &>())
      .def("nlayers_per_user",
           &aerialsim::Layers<cidType, uidType,
                              LayersValueType>::nlayers_per_user)
      .def("toPython",
           &aerialsim::Layers<cidType, uidType, LayersValueType>::toPython);
  py::class_<aerialsim::Ports<cidType, uidType, LayersValueType>>(m,
                                                                  "MatXPorts")
      .def(py::init<const py::dict &, const py::dict &, const py::dict &>());
  py::class_<aerialsim::Prbs<cidType, PrbValueType>>(m, "MatXPrbs")
      .def(py::init<const py::array &, const py::array &, const py::dict &>())
      .def("__call__", [](aerialsim::Prbs<cidType, PrbValueType> &self,
                          int cidx) { return self(cidx); })
      .def("nusers_cid", &aerialsim::Prbs<cidType, PrbValueType>::nusers_cid);
  py::class_<aerialsim::PreliminaryBeamformers<
      BeamformersValueType, aerialsim::Associations<cidType, uidType>>>(
      m, "MatXPreBeamformers")
      .def(py::init())
      .def(py::init<Config, py::dict &, py::dict &, py::dict &,
                    const py::dict &>())
      .def(py::init<Config,
                    const aerialsim::Associations<aerialsim::cidType,
                                                  aerialsim::uidType> &,
                    const aerialsim::Channels<aerialsim::ChannelsValueType, int,
                                              int, aerialsim::CfrType::BE> &,
                    const std::vector<int> &, const int, const bool>())
      .def("toPython",
           &aerialsim::PreliminaryBeamformers<
               BeamformersValueType,
               aerialsim::Associations<cidType, uidType>>::toPython);
  py::class_<aerialsim::Beamformers<BeamformersValueType,
                                    aerialsim::Associations<cidType, uidType>,
                                    gNB, DL>>(m, "MatXBeamformers")
      .def(py::init<const aerialsim::Config &,
                    const aerialsim::Associations<cidType, uidType> &>())
      .def("toPython",
           &aerialsim::Beamformers<BeamformersValueType,
                                   aerialsim::Associations<cidType, uidType>,
                                   gNB, DL>::toPython)
      .def("assign",
           [](aerialsim::Beamformers<BeamformersValueType,
                                     aerialsim::Associations<cidType, uidType>,
                                     gNB, DL> &self,
              const py::object &matx_beamformer) { self = matx_beamformer; });
  py::class_<aerialsim::Beamformers<BeamformersValueType,
                                    aerialsim::Associations<cidType, uidType>,
                                    gNB, UL>>(m, "MatXBeamformersUL")
      .def(py::init<const aerialsim::Config &,
                    const aerialsim::Associations<cidType, uidType> &>())
      .def("toPython",
           &aerialsim::Beamformers<BeamformersValueType,
                                   aerialsim::Associations<cidType, uidType>,
                                   gNB, UL>::toPython)
      .def("assign",
           [](aerialsim::Beamformers<BeamformersValueType,
                                     aerialsim::Associations<cidType, uidType>,
                                     gNB, UL> &self,
              const py::object &matx_beamformer) { self = matx_beamformer; });
  py::class_<aerialsim::Beamformers<
      BeamformersValueType, aerialsim::Associations<cidType, uidType>, UE, DL>>(
      m, "MatXBeamformersUE")
      .def(py::init<const aerialsim::Config &,
                    const aerialsim::Associations<cidType, uidType> &>())
      .def("toPython",
           &aerialsim::Beamformers<BeamformersValueType,
                                   aerialsim::Associations<cidType, uidType>,
                                   UE, DL>::toPython)
      .def("assign",
           [](aerialsim::Beamformers<BeamformersValueType,
                                     aerialsim::Associations<cidType, uidType>,
                                     UE, DL> &self,
              const py::object &matx_beamformer) { self = matx_beamformer; });
  py::class_<aerialsim::Beamformers<
      BeamformersValueType, aerialsim::Associations<cidType, uidType>, UE, UL>>(
      m, "MatXBeamformersUEUL")
      .def(py::init<const aerialsim::Config &,
                    const aerialsim::Associations<cidType, uidType> &>())
      .def("toPython",
           &aerialsim::Beamformers<BeamformersValueType,
                                   aerialsim::Associations<cidType, uidType>,
                                   UE, UL>::toPython)
      .def("assign",
           [](aerialsim::Beamformers<BeamformersValueType,
                                     aerialsim::Associations<cidType, uidType>,
                                     UE, UL> &self,
              const py::object &matx_beamformer) { self = matx_beamformer; });
  py::class_<aerialsim::BeamformingScLevelGroups<
      cidType, aerialsim::Associations<cidType, uidType>>>(
      m, "MatXBeamformingScLevelGroups")
      .def(py::init<const aerialsim::Config &,
                    const aerialsim::Associations<cidType, uidType> &>());
  py::class_<aerialsim::BeamformingPrbgLevelGroups<
      cidType, aerialsim::Associations<cidType, uidType>>>(
      m, "MatXBeamformingPrbgLevelGroups")
      .def(py::init<const aerialsim::Config &,
                    const aerialsim::Associations<cidType, uidType> &, int>());
  py::class_<aerialsim::BeamformingUegLevelGroups<
      cidType, aerialsim::Associations<cidType, uidType>>>(
      m, "MatXBeamformingUegLevelGroups")
      .def(py::init<const aerialsim::Config &,
                    const aerialsim::Associations<cidType, uidType> &,
                    const Schedule<uidType> &>());
  py::class_<aerialsim::UserSnr<cidType, UserSnrValueType,
                                Associations<cidType, uidType>, ASIM_BF_ZF>>(
      m, "MatXUserSnr")
      .def(py::init<const Config &, const Associations<cidType, uidType> &>())
      .def("toPython", &aerialsim::UserSnr<cidType, UserSnrValueType,
                                           Associations<cidType, uidType>,
                                           ASIM_BF_ZF>::toPython);
  py::class_<aerialsim::UserSnr<cidType, UserSnrValueType,
                                Associations<cidType, uidType>, ASIM_BF_SVD>>(
      m, "MatXUserSnrSVD")
      .def(py::init<const Config &, const Associations<cidType, uidType> &>())
      .def("toPython", &aerialsim::UserSnr<cidType, UserSnrValueType,
                                           Associations<cidType, uidType>,
                                           ASIM_BF_SVD>::toPython);
  py::class_<aerialsim::Associations<cidType, uidType>>(m, "MatXAssociations")
      .def(py::init<const aerialsim::DeploymentInformation<cidType, uidType> &,
                    std::vector<std::map<aerialsim::uidType,
                                         typename aerialsim::Associations<
                                             cidType, uidType>::index_type>>>())
      .def(py::init<const aerialsim::DeploymentInformation<cidType, uidType> &,
                    const Config &,
                    const aerialsim::Channels<aerialsim::ChannelsValueType, int,
                                              int, aerialsim::CfrType::BE> &,
                    std::vector<uidType> &>())
      .def(py::init<const aerialsim::Associations<cidType, uidType> &,
                    Schedule<uidType> &>())
      .def("toPython", &aerialsim::Associations<cidType, uidType>::toPython);
  py::class_<aerialsim::Filters<cidType>>(m, "MatXFilters")
      .def(py::init<const Config &, const py::dict &, const std::vector<int> &,
                    const std::vector<std::vector<int>> &, const int>())
      .def("__call__", [](aerialsim::Filters<cidType> &self, int cidx,
                          int uidx) { return self.get_filter(cidx, uidx); });
  py::class_<aerialsim::DeploymentInformation<cidType, uidType>>(
      m, "MatXDeploymentInformation")
      .def(
          py::init<const std::vector<cidType> &, const std::vector<uidType>>());
  py::enum_<asimSchedulerMode_t>(m, "asimSchedulerMode")
      .value("PYTHON_SCHEDULER", asimSchedulerMode_t::PYTHON_SCHEDULER)
      .value("RANDOM_SCHEDULER", asimSchedulerMode_t::RANDOM_SCHEDULER)
      .value("CUMAC_SCHEDULER_PF", asimSchedulerMode_t::CUMAC_SCHEDULER_PF)
      .value("CUMAC_SCHEDULER_RR", asimSchedulerMode_t::CUMAC_SCHEDULER_RR)
      .export_values();
  py::enum_<asimBeamformingMethod_t>(m, "asimBeamformingMethod")
      .value("ASIM_BF_ZF", asimBeamformingMethod_t::ASIM_BF_ZF)
      .value("ASIM_BF_SVD", asimBeamformingMethod_t::ASIM_BF_SVD)
      .value("ASIM_BF_NO_PREC", asimBeamformingMethod_t::ASIM_BF_NO_PREC)
      .export_values();
  py::enum_<bfGrpLevel_t>(m, "asimBfGrpLevel")
      .value("SUBCARRIER_LEVEL", bfGrpLevel_t::SUBCARRIER_LEVEL)
      .value("PRBG_LEVEL", bfGrpLevel_t::PRBG_LEVEL)
      .value("UEG_LEVEL", bfGrpLevel_t::UEG_LEVEL)
      .export_values();
}
