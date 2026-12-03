// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Ported RAN controller bindings.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/numpy.h>
#include "fmt/format.h"
#include "be_ctrl.hpp"

namespace py = pybind11;
namespace as = aerialsim;
using cf = cuda::std::complex<float>;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

namespace {

[[nodiscard]] auto sort_ue_indices(std::vector<std::vector<uint32_t>> &rxi) {
    for (auto &inner_vec : rxi) {
        std::sort(inner_vec.begin(), inner_vec.end());
    }
    return rxi;
}

// Accepts per-RU GPU pointers as plain int64 (CuPy arr.data.ptr values).
[[nodiscard]] auto convert_cfrs_to_matx_tensors(
    as::BECtrl &self,
    const std::vector<int64_t> &d_cfrs,
    const std::vector<std::vector<uint32_t>> &rxi,
    int32_t symbols_per_slot,
    int32_t ue_ants,
    int32_t gnb_ants,
    bool separate_tensor_copy)
{
    std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> cfrs;
    const auto num_gnbs = d_cfrs.size();
    cfrs.reserve(num_gnbs);
    auto region = self.DeviceRegion();

    for (size_t i = 0; i < num_gnbs; i++) {
        auto *ptr = reinterpret_cast<cf *>(d_cfrs[i]);
        if (separate_tensor_copy) {
            cfrs.push_back(matx::make_tensor<aerialsim::ChannelsValueType>(
                {static_cast<int32_t>(rxi.at(i).size()), symbols_per_slot,
                 self.be_config.fft_size, ue_ants, gnb_ants}));
            const size_t elements = static_cast<size_t>(rxi.at(i).size()) *
                                    symbols_per_slot * self.be_config.fft_size *
                                    ue_ants * gnb_ants;
            cudaMemcpyAsync(cfrs[i].Data(), ptr,
                            elements * sizeof(aerialsim::ChannelsValueType),
                            cudaMemcpyDefault, self.getStream());
        } else {
            cfrs.push_back(region.make_boundary_tensor<aerialsim::ChannelsValueType>(
                ptr, {static_cast<int32_t>(rxi.at(i).size()), symbols_per_slot,
                      self.be_config.fft_size, ue_ants, gnb_ants}));
        }
    }
    cudaStreamSynchronize(self.getStream());
    return cfrs;
}

[[nodiscard]] auto convert_tau_mins_to_matx_tensors(
    as::BECtrl &self,
    const std::vector<int64_t> &d_all_tau_mins,
    const std::vector<std::vector<uint32_t>> &rxi)
{
    std::vector<matx::tensor_t<float, 1>> all_tau_mins;
    const auto num_gnbs = d_all_tau_mins.size();
    all_tau_mins.reserve(num_gnbs);
    auto region = self.DeviceRegion();

    for (size_t i = 0; i < num_gnbs; i++) {
        auto *ptr = reinterpret_cast<float *>(d_all_tau_mins[i]);
        all_tau_mins.push_back(region.make_boundary_tensor<float>(
            ptr, {static_cast<int32_t>(rxi.at(i).size())}));
    }
    return all_tau_mins;
}

// Holder for a vector of CFR matx tensors passed between apply_time_advance
// and schedule/run_phy_and_chan_emulation (ported verbatim).
class cfr_tensor_vector_holder {
public:
    cfr_tensor_vector_holder() = default;
    cfr_tensor_vector_holder(
        std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> v)
        : tensors(std::move(v)) {}
    std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> tensors;
};

// Convert a Python list[list[int]] to std::vector<vector<uint32_t>>.
std::vector<std::vector<uint32_t>>
py_list_to_2d_vec(const py::list &outer) {
    std::vector<std::vector<uint32_t>> result;
    result.reserve(outer.size());
    for (const auto &inner : outer) {
        py::list inner_list = inner.cast<py::list>();
        std::vector<uint32_t> row;
        row.reserve(inner_list.size());
        for (const auto &item : inner_list)
            row.push_back(item.cast<uint32_t>());
        result.push_back(std::move(row));
    }
    return result;
}

} // namespace

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------

PYBIND11_MODULE(_ran, m) {
    // Output record types are py::module_local() so they do not clash with
    // any other loaded module.
    py::class_<as::telemetryData>(m, "TelemetryData", py::module_local())
        .def_readonly("batch_id",   &as::telemetryData::batch_id)
        .def_readonly("slot_id",    &as::telemetryData::slot_id)
        .def_readonly("link",       &as::telemetryData::link)
        .def_readonly("cell_id",    &as::telemetryData::cell_id)
        .def_readonly("ue_id",      &as::telemetryData::ue_id)
        .def_readonly("startPrb",   &as::telemetryData::startPrb)
        .def_readonly("nPrb",       &as::telemetryData::nPrb)
        .def_readonly("mcs",        &as::telemetryData::mcs)
        .def_readonly("layers",     &as::telemetryData::layers)
        .def_readonly("tb_size",    &as::telemetryData::tb_size)
        .def_readonly("rv",         &as::telemetryData::rv)
        .def_readonly("outcome",    &as::telemetryData::outcome)
        .def_readonly("scs",        &as::telemetryData::scs)
        .def_readonly("preEqSinr",  &as::telemetryData::preEqSinr)
        .def_readonly("postEqSinr", &as::telemetryData::postEqSinr);

    py::class_<as::csiReport>(m, "CSIReport", py::module_local())
        .def_readonly("batch_id", &as::csiReport::batch_id)
        .def_readonly("slot_id",  &as::csiReport::slot_id)
        .def_readonly("cell_id",  &as::csiReport::cell_id)
        .def_readonly("ue_id",    &as::csiReport::ue_id)
        .def_readonly("cqi",      &as::csiReport::cqi)
        .def_readonly("ri",       &as::csiReport::ri);

    py::class_<as::ranConfigDb>(m, "RanConfigDb", py::module_local())
        .def_readonly("tdd_pattern",         &as::ranConfigDb::tdd_pattern)
        .def_readonly("srs_slots",           &as::ranConfigDb::srs_slots)
        .def_readonly("pusch_slots",         &as::ranConfigDb::pusch_slots)
        .def_readonly("dl_harq_enabled",     &as::ranConfigDb::dl_harq_enabled)
        .def_readonly("ul_harq_enabled",     &as::ranConfigDb::ul_harq_enabled)
        .def_readonly("beamforming_csi",     &as::ranConfigDb::beamforming_csi)
        .def_readonly("mac_csi",             &as::ranConfigDb::mac_csi)
        .def_readonly("pusch_channel_est",   &as::ranConfigDb::pusch_channel_est)
        .def_readonly("srs_channel_est",     &as::ranConfigDb::srs_channel_est)
        .def_readonly("scheduler_mode",      &as::ranConfigDb::scheduler_mode)
        .def_readonly("mu_mimo_enabled",     &as::ranConfigDb::mu_mimo_enabled)
        .def_readonly("dl_srs_snr_thr",      &as::ranConfigDb::dl_srs_snr_thr)
        .def_readonly("ul_srs_snr_thr",      &as::ranConfigDb::ul_srs_snr_thr)
        .def_readonly("dl_chan_corr_thr",    &as::ranConfigDb::dl_chan_corr_thr)
        .def_readonly("ul_chan_corr_thr",    &as::ranConfigDb::ul_chan_corr_thr)
        .def_readonly("beamforming_enabled", &as::ranConfigDb::beamforming_enabled)
        .def_readonly("bf_grp_level",        &as::ranConfigDb::bf_grp_level);

    py::enum_<as::Config::CSI_enum>(m, "CSIEnum")
        .value("CFR", as::Config::CSI_enum::CFR)
        .value("SRS", as::Config::CSI_enum::SRS)
        .export_values();

    // RANSettings — Python-facing view of FeConfig.
    py::class_<as::FeConfig>(m, "RANSettings", "RAN settings")
        .def(py::init<>())
        // Factory (not aggregate init): enable_training is not part of the
        // Python API — training mode is unsupported and the FeConfig field
        // keeps its default (false).
        .def(py::init([](uint32_t num_tx, uint32_t num_rx, uint32_t num_batch,
                         uint32_t num_slots, float subcarrier_spacing,
                         float frequency_center, std::vector<float> gnb_power,
                         uint32_t gnb_bw, std::vector<float> ue_power,
                         int32_t gnb_panel_nh, int32_t gnb_panel_nv,
                         int32_t ue_panel_nh, int32_t ue_panel_nv,
                         int32_t fft_size, uint32_t samples_per_slot,
                         std::vector<std::vector<uint16_t>> du_ru_assoc,
                         std::vector<uint32_t> ru_id_mapping,
                         std::vector<uint32_t> ue_id_mapping,
                         std::vector<uint32_t> du_id_mapping,
                         std::vector<float> bler_target, bool dual_polarized_rx,
                         bool dual_polarized_tx,
                         uint32_t max_num_paths_per_ant_pair) {
               as::FeConfig c{};
               c.numTx = num_tx;
               c.numRx = num_rx;
               c.numBatch = num_batch;
               c.numSlots = num_slots;
               c.subcarrierSpacing = subcarrier_spacing;
               c.frequencyCenter = frequency_center;
               c.gnbPower = std::move(gnb_power);
               c.gnbBw = gnb_bw;
               c.uePower = std::move(ue_power);
               c.gnb_panel_nh = gnb_panel_nh;
               c.gnb_panel_nv = gnb_panel_nv;
               c.ue_panel_nh = ue_panel_nh;
               c.ue_panel_nv = ue_panel_nv;
               c.fftSize = fft_size;
               c.samples_per_slot = samples_per_slot;
               c.duRuAssoc = std::move(du_ru_assoc);
               c.cids_be_ui_mapping = std::move(ru_id_mapping);
               c.uids_be_ui_mapping = std::move(ue_id_mapping);
               c.duids_be_ui_mapping = std::move(du_id_mapping);
               c.bler_target = std::move(bler_target);
               c.dual_polarized_rx = dual_polarized_rx;
               c.dual_polarized_tx = dual_polarized_tx;
               c.max_num_paths_per_ant_pair = max_num_paths_per_ant_pair;
               return c;
             }),
             py::arg("num_tx"), py::arg("num_rx"), py::arg("num_batch"),
             py::arg("num_slots"), py::arg("subcarrier_spacing"),
             py::arg("frequency_center"), py::arg("gnb_power"), py::arg("gnb_bw"),
             py::arg("ue_power"), py::arg("gnb_panel_nh"), py::arg("gnb_panel_nv"),
             py::arg("ue_panel_nh"), py::arg("ue_panel_nv"), py::arg("fft_size"),
             py::arg("samples_per_slot"),
             py::arg("du_ru_assoc"), py::arg("ru_id_mapping"),
             py::arg("ue_id_mapping"), py::arg("du_id_mapping"),
             py::arg("bler_target"), py::arg("dual_polarized_rx"),
             py::arg("dual_polarized_tx"), py::arg("max_num_paths_per_ant_pair"))
        .def_readwrite("num_tx",           &as::FeConfig::numTx)
        .def_readwrite("num_rx",           &as::FeConfig::numRx)
        .def_readwrite("num_batch",        &as::FeConfig::numBatch)
        .def_readwrite("num_slots",        &as::FeConfig::numSlots)
        .def_readwrite("subcarrier_spacing", &as::FeConfig::subcarrierSpacing)
        .def_readwrite("frequency_center", &as::FeConfig::frequencyCenter)
        .def_readwrite("gnb_power",        &as::FeConfig::gnbPower)
        .def_readwrite("gnb_bw",           &as::FeConfig::gnbBw)
        .def_readwrite("ue_power",         &as::FeConfig::uePower)
        .def_readwrite("gnb_panel_nh",     &as::FeConfig::gnb_panel_nh)
        .def_readwrite("gnb_panel_nv",     &as::FeConfig::gnb_panel_nv)
        .def_readwrite("ue_panel_nh",      &as::FeConfig::ue_panel_nh)
        .def_readwrite("ue_panel_nv",      &as::FeConfig::ue_panel_nv)
        .def_readwrite("fft_size",         &as::FeConfig::fftSize)
        .def_readwrite("samples_per_slot", &as::FeConfig::samples_per_slot)
        .def_readwrite("du_ru_assoc",      &as::FeConfig::duRuAssoc)
        .def_readwrite("ru_id_mapping",    &as::FeConfig::cids_be_ui_mapping)
        .def_readwrite("ue_id_mapping",    &as::FeConfig::uids_be_ui_mapping)
        .def_readwrite("du_id_mapping",    &as::FeConfig::duids_be_ui_mapping)
        .def_readwrite("bler_target",      &as::FeConfig::bler_target)
        .def_readwrite("dual_polarized_rx",  &as::FeConfig::dual_polarized_rx)
        .def_readwrite("dual_polarized_tx",  &as::FeConfig::dual_polarized_tx)
        .def_readwrite("max_num_paths_per_ant_pair",
                       &as::FeConfig::max_num_paths_per_ant_pair)
        .def("__repr__", [](const as::FeConfig &c) {
            return fmt::format(
                "<RANSettings(num_tx={}, num_rx={}, fft_size={}, "
                "samples_per_slot={})>",
                c.numTx, c.numRx, c.fftSize, c.samples_per_slot);
        })
        .def("__eq__", [](const as::FeConfig &a, const as::FeConfig &b) {
            return a.numTx == b.numTx && a.numRx == b.numRx &&
                   a.numBatch == b.numBatch && a.numSlots == b.numSlots &&
                   a.subcarrierSpacing == b.subcarrierSpacing &&
                   a.frequencyCenter == b.frequencyCenter &&
                   a.gnbPower == b.gnbPower && a.gnbBw == b.gnbBw &&
                   a.uePower == b.uePower &&
                   a.gnb_panel_nh == b.gnb_panel_nh &&
                   a.gnb_panel_nv == b.gnb_panel_nv &&
                   a.ue_panel_nh == b.ue_panel_nh &&
                   a.ue_panel_nv == b.ue_panel_nv &&
                   a.fftSize == b.fftSize &&
                   a.samples_per_slot == b.samples_per_slot &&
                   a.duRuAssoc == b.duRuAssoc &&
                   a.cids_be_ui_mapping == b.cids_be_ui_mapping &&
                   a.uids_be_ui_mapping == b.uids_be_ui_mapping &&
                   a.duids_be_ui_mapping == b.duids_be_ui_mapping &&
                   a.bler_target == b.bler_target &&
                   a.dual_polarized_rx == b.dual_polarized_rx &&
                   a.dual_polarized_tx == b.dual_polarized_tx &&
                   a.max_num_paths_per_ant_pair == b.max_num_paths_per_ant_pair;
        })
        .def(py::pickle(
            [](const as::FeConfig &c) {
                return py::make_tuple(
                    c.numTx, c.numRx, c.numBatch, c.numSlots,
                    c.subcarrierSpacing, c.frequencyCenter,
                    c.gnbPower, c.gnbBw, c.uePower,
                    c.gnb_panel_nh, c.gnb_panel_nv,
                    c.ue_panel_nh, c.ue_panel_nv,
                    c.fftSize, c.samples_per_slot,
                    c.duRuAssoc, c.cids_be_ui_mapping, c.uids_be_ui_mapping,
                    c.duids_be_ui_mapping, c.bler_target,
                    c.dual_polarized_rx, c.dual_polarized_tx,
                    c.max_num_paths_per_ant_pair);
            },
            [](py::tuple t) {
                as::FeConfig c{};
                c.numTx                   = t[0].cast<uint32_t>();
                c.numRx                   = t[1].cast<uint32_t>();
                c.numBatch                = t[2].cast<uint32_t>();
                c.numSlots                = t[3].cast<uint32_t>();
                c.subcarrierSpacing       = t[4].cast<float>();
                c.frequencyCenter         = t[5].cast<float>();
                c.gnbPower                = t[6].cast<std::vector<float>>();
                c.gnbBw                   = t[7].cast<uint32_t>();
                c.uePower                 = t[8].cast<std::vector<float>>();
                c.gnb_panel_nh            = t[9].cast<int>();
                c.gnb_panel_nv            = t[10].cast<int>();
                c.ue_panel_nh             = t[11].cast<int>();
                c.ue_panel_nv             = t[12].cast<int>();
                c.fftSize                 = t[13].cast<int>();
                c.samples_per_slot        = t[14].cast<int>();
                c.duRuAssoc               = t[15].cast<std::vector<std::vector<uint16_t>>>();
                c.cids_be_ui_mapping      = t[16].cast<std::vector<uint32_t>>();
                c.uids_be_ui_mapping      = t[17].cast<std::vector<uint32_t>>();
                c.duids_be_ui_mapping     = t[18].cast<std::vector<uint32_t>>();
                c.bler_target             = t[19].cast<std::vector<float>>();
                c.dual_polarized_rx       = t[20].cast<bool>();
                c.dual_polarized_tx       = t[21].cast<bool>();
                c.max_num_paths_per_ant_pair = t[22].cast<uint32_t>();
                return c;
            }));

    // CFRTensors: opaque holder passed between apply_time_advance and
    // schedule / run_phy_and_chan_emulation (ported verbatim).
    py::class_<cfr_tensor_vector_holder>(m, "CFRTensors").def(py::init<>());

    // RANController
    py::class_<as::BECtrl>(m, "RANController", "RAN controller (BECtrl wrapper)")
        .def(py::init([](const as::FeConfig &settings,
                         const std::string &ctrl_config_path) {
            try {
                auto ctrl = std::make_unique<as::BECtrl>(settings, ctrl_config_path);
                ctrl->setup();
                return ctrl;
            } catch (const as::AerialSimException &e) {
                throw std::runtime_error(e.what());
            }
        }), py::arg("settings"), py::arg("ctrl_config_path"))

        .def("set_batch_slot",
             [](as::BECtrl &self, uint32_t batch, uint32_t slot) {
                 self.setBatch(batch);
                 self.setSlot(slot);
             }, py::arg("batch"), py::arg("slot"))

        .def("periodic_cfr_update_required",
             &as::BECtrl::periodicCfrUpdateRequired)
        .def("use_single_antenna_pair_for_periodic_cfrs",
             &as::BECtrl::use_single_antenna_pair_for_periodic_cfrs)
        .def("get_num_ue",                  &as::BECtrl::getNumUe)
        .def("get_total_associated_users",  &as::BECtrl::getTotalAssociatedUsers)
        .def("get_ran_config_db",           &as::BECtrl::getRanConfigDb)
        .def("get_ran_gpu_id",              &as::BECtrl::getRanGpuId)
        .def("get_fft_size",
             [](const as::BECtrl &self) { return self.be_config.fft_size; })
        .def("get_gnb_panel_el",
             [](const as::BECtrl &self) { return self.be_config.gnb_panel_el(); })
        .def("get_ue_panel_el",
             [](const as::BECtrl &self) { return self.be_config.ue_panel_el(); })
        .def("get_mac_csi",
             [](as::BECtrl &self) { return self.be_config.MAC_CSI; })

        .def_readonly("telemetry",   &as::BECtrl::telemetry)
        .def_readonly("csi_report",  &as::BECtrl::csi_report)
        .def("clear_telemetry",
             [](as::BECtrl &self) { self.telemetry.clear(); })
        .def("clear_csi_report",
             [](as::BECtrl &self) { self.csi_report.clear(); })

        .def("telemetry_logging",
             [](as::BECtrl &self) -> std::tuple<int32_t, std::string> {
                 try {
                     self.telemetryLogging();
                     return {0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {-1, e.what()};
                 }
             })

        .def("dump_trace",
             [](as::BECtrl &self,
                const std::string &filename) -> std::tuple<int32_t, std::string> {
                 try {
                     self.dump_trace(filename);
                     return {0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {-1, e.what()};
                 }
             }, py::arg("filename"))

        .def("batch_boundary_cleanup",
             [](as::BECtrl &self) -> std::tuple<int32_t, std::string> {
                 try {
                     self.batchBoundaryCleanup();
                     return {0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {-1, e.what()};
                 }
             })

        // d_cfrs: list[int] (CuPy .data.ptr values);
        // selected_ues: list[list[int]].
        .def("init_cell_association",
             [](as::BECtrl &self,
                const std::vector<int64_t> &d_cfrs,
                const py::list &selected_ues,
                int32_t symbols_per_slot,
                int32_t ue_ants,
                int32_t gnb_ants) -> std::tuple<int32_t, std::string> {
                 try {
                     auto rxi = py_list_to_2d_vec(selected_ues);
                     auto cfrs = convert_cfrs_to_matx_tensors(
                         self, d_cfrs, rxi, symbols_per_slot, ue_ants, gnb_ants,
                         /*separate_tensor_copy=*/false);
                     self.initCellAssociation(cfrs);
                     return {0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {-1, e.what()};
                 }
             }, py::arg("d_cfrs"), py::arg("selected_ues"),
                py::arg("symbols_per_slot"), py::arg("ue_ants"), py::arg("gnb_ants"))

        .def("periodic_association",
             [](as::BECtrl &self,
                const std::vector<int64_t> &d_cfrs,
                const py::list &selected_ues,
                int32_t symbols_per_slot,
                int32_t ue_ants,
                int32_t gnb_ants)
                 -> std::tuple<std::vector<std::vector<uint32_t>>, int32_t, std::string> {
                 try {
                     auto rxi = py_list_to_2d_vec(selected_ues);
                     auto cfrs = convert_cfrs_to_matx_tensors(
                         self, d_cfrs, rxi, symbols_per_slot, ue_ants, gnb_ants,
                         /*separate_tensor_copy=*/false);
                     self.periodicAssociation(cfrs, rxi);
                     auto res = sort_ue_indices(rxi);
                     return {res, 0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {{}, -1, e.what()};
                 }
             }, py::arg("d_cfrs"), py::arg("selected_ues"),
                py::arg("symbols_per_slot"), py::arg("ue_ants"), py::arg("gnb_ants"))

        .def("periodic_cqi_update",
             [](as::BECtrl &self,
                const std::vector<int64_t> &d_cfrs,
                const py::list &selected_ues,
                int32_t symbols_per_slot,
                int32_t ue_ants,
                int32_t gnb_ants) -> std::tuple<int32_t, std::string> {
                 try {
                     auto rxi = py_list_to_2d_vec(selected_ues);
                     auto cfrs = convert_cfrs_to_matx_tensors(
                         self, d_cfrs, rxi, symbols_per_slot, ue_ants, gnb_ants,
                         /*separate_tensor_copy=*/false);
                     self.run_periodic_cqi_update(cfrs, rxi);
                     return {0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {-1, e.what()};
                 }
             }, py::arg("d_cfrs"), py::arg("selected_ues"),
                py::arg("symbols_per_slot"), py::arg("ue_ants"), py::arg("gnb_ants"))

        .def("ue_selection",
             [](as::BECtrl &self, uint32_t num_rus)
                 -> std::tuple<std::vector<std::vector<uint32_t>>, int32_t, std::string> {
                 try {
                     std::vector<std::vector<uint32_t>> rxi(num_rus);
                     self.ueSelection(rxi);
                     auto res = sort_ue_indices(rxi);
                     return {res, 0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {{}, -1, e.what()};
                 }
             }, py::arg("num_rus"))

        .def("ue_list_for_periodic_cfr_update",
             [](as::BECtrl &self, uint32_t num_rus)
                 -> std::tuple<std::vector<std::vector<uint32_t>>, int32_t, std::string> {
                 try {
                     std::vector<std::vector<uint32_t>> rxi(num_rus);
                     self.ueListForPeriodicCfrUpdate(rxi);
                     auto res = sort_ue_indices(rxi);
                     return {res, 0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {{}, -1, e.what()};
                 }
             }, py::arg("num_rus"))

        .def("schedule",
             [](as::BECtrl &self,
                cfr_tensor_vector_holder &cfr_tensors,
                const py::list &candidate_ues,
                int32_t symbols_per_slot)
                 -> std::tuple<std::vector<std::vector<uint32_t>>, int32_t, std::string> {
                 try {
                     auto rxi = py_list_to_2d_vec(candidate_ues);
                     const bool is_14_symbol = (symbols_per_slot == 14);
                     auto scheduled = self.schedule(cfr_tensors.tensors, rxi, is_14_symbol);
                     auto res = sort_ue_indices(scheduled);
                     return {res, 0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {{}, -1, e.what()};
                 }
             }, py::arg("cfr_tensors"), py::arg("candidate_ues"),
                py::arg("symbols_per_slot"))

        .def("run_phy_and_chan_emulation",
             [](as::BECtrl &self,
                cfr_tensor_vector_holder &cfr_tensors,
                const py::list &scheduled_ues) -> std::tuple<int32_t, std::string> {
                 try {
                     auto rxi = py_list_to_2d_vec(scheduled_ues);
                     self.runPhyAndChanEmu(cfr_tensors.tensors, rxi);
                     return {0, ""};
                 } catch (const as::AerialSimException &e) {
                     return {-1, e.what()};
                 }
             }, py::arg("cfr_tensors"), py::arg("scheduled_ues"))

        .def("apply_time_advance",
             [](as::BECtrl &self,
                const std::vector<int64_t> &d_tau_mins,
                const std::vector<int64_t> &d_cfrs,
                const py::list &selected_ues,
                int32_t symbols_per_slot,
                int32_t ue_ants,
                int32_t gnb_ants,
                bool separate_tensor_copy) {
                 try {
                     auto rxi = py_list_to_2d_vec(selected_ues);
                     auto cfrs = convert_cfrs_to_matx_tensors(
                         self, d_cfrs, rxi, symbols_per_slot, ue_ants, gnb_ants,
                         separate_tensor_copy);
                     auto tau_mins = convert_tau_mins_to_matx_tensors(
                         self, d_tau_mins, rxi);
                     self.applyTADelay(tau_mins, cfrs, rxi);
                     return std::make_tuple(
                         cfr_tensor_vector_holder(std::move(cfrs)), 0,
                         std::string(""));
                 } catch (const as::AerialSimException &e) {
                     return std::make_tuple(cfr_tensor_vector_holder(), -1,
                                            std::string(e.what()));
                 }
             }, py::arg("d_tau_mins"), py::arg("d_cfrs"), py::arg("selected_ues"),
                py::arg("symbols_per_slot"), py::arg("ue_ants"), py::arg("gnb_ants"),
                py::arg("separate_tensor_copy"));
}
