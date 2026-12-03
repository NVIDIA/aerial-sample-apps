// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "be_ctrl.hpp"
#define _USE_MATH_DEFINES
#include <cmath>
#include <cassert>
#include <algorithm>
#include <hdf5.h>
#include "be_ctrl_utils.hpp"
#include "h5_utils.hpp"
#include "cqi.hpp"
#include "generate_bmul_gpu.hpp"
#include <fstream>
#include <sstream>
#include <thread>
#include <future>
#include "srs_utils.hpp"

using namespace aerialsim;

namespace aerialsim {

void print_mem_usage(const std::string &log_prefix) {
  size_t free_byte = 0;
  size_t total_byte = 0;

  auto cuda_status = cudaMemGetInfo(&free_byte, &total_byte);

  if (cudaSuccess != cuda_status) {
    LOG(ERROR) << "Error: cudaMemGetInfo fails, "
               << cudaGetErrorString(cuda_status);
    return;
  }
  const auto free_db = static_cast<double>(free_byte);
  const auto total_db = static_cast<double>(total_byte);
  const auto used_db = total_db - free_db;
  const auto perc = (total_db == 0) ? 0.0 : (100.0 * used_db) / total_db;
  LOG(DEBUG) << log_prefix << " GPU memory usage (in GB): "
             << used_db / (1024.0 * 1024.0 * 1024.0) << "/"
             << total_db / (1024.0 * 1024.0 * 1024.0) << " (" << std::fixed
             << std::setprecision(1) << perc << "%)";
}

void logGPUMemUsage(const std::string &log_prefix,
                    const BEDeviceRegion::devices &dev) {

  if (dev.fe_device == dev.be_device) {
    print_mem_usage(log_prefix);
  } else {
    cudaSetDevice(dev.be_device);
    print_mem_usage(log_prefix + " RAN GPU");

    // fe_device should be set at last to reset to FE device
    cudaSetDevice(dev.fe_device);
    print_mem_usage(log_prefix + " EM GPU");
  }
}

struct cudaMemoryInfo final {
  size_t free_byte{};    // Free memory in bytes
  size_t total_byte{};   // Total memory in bytes
  int32_t status{};      // Whether the query was successful
  std::string error_msg; // Error message, if any
};

struct guardMemoryInfo final {
  size_t free_byte{};  // Effective free memory used by the guard
  size_t total_byte{}; // Total memory used by the guard
};

[[nodiscard]] size_t GetOSMemAvailableBytes() {
  std::ifstream meminfo("/proc/meminfo");
  if (!meminfo.is_open()) {
    LOG(WARNING) << "Failed to open /proc/meminfo for MemAvailable query";
    return 0;
  }

  // Parse one line at a time so short lines cannot desync stream extraction.
  std::string line;
  while (std::getline(meminfo, line)) {
    std::istringstream iss(line);
    std::string key;
    if (!(iss >> key) || key != "MemAvailable:") {
      continue;
    }

    size_t value_kb = 0;
    if (!(iss >> value_kb)) {
      LOG(WARNING) << "Malformed MemAvailable entry in /proc/meminfo: " << line;
      return 0;
    }

    std::string unit;
    if ((iss >> unit) && unit != "kB") {
      LOG(WARNING) << "Unexpected MemAvailable unit '" << unit
                   << "' in /proc/meminfo (expected kB); assuming kB";
    }
    return value_kb * static_cast<size_t>(1024);
  }

  LOG(WARNING) << "Failed to find MemAvailable in /proc/meminfo";
  return 0;
}

[[nodiscard]] cudaMemoryInfo GetCudaMemoryInfo() {
  size_t free_byte = 0;
  size_t total_byte = 0;

  cudaDeviceSynchronize();
  auto cuda_status = cudaMemGetInfo(&free_byte, &total_byte);

  if (cudaSuccess != cuda_status) {
    LOG(ERROR) << "CUDA Error: Failed to retrieve memory info, "
               << cudaGetErrorString(cuda_status);

    // Return error information
    return {0, 0, -1,
            "CUDA Error: " + std::string(cudaGetErrorString(cuda_status))};
  }

  // Return success with free and total memory
  return {free_byte, total_byte, 0, ""};
}

[[nodiscard]] guardMemoryInfo GetGuardMemoryInfo(const size_t cuda_free_byte,
                                                 const size_t cuda_total_byte) {
  int device = 0;
  auto cuda_status = cudaGetDevice(&device);
  if (cudaSuccess != cuda_status) {
    LOG(WARNING)
        << "CUDA Error: Failed to query CUDA device for available memory, "
        << cudaGetErrorString(cuda_status)
        << ". Falling back to cudaMemGetInfo memory values.";
    return {cuda_free_byte, cuda_total_byte};
  }

  cudaDeviceProp device_prop{};
  cuda_status = cudaGetDeviceProperties(&device_prop, device);
  if (cudaSuccess != cuda_status) {
    LOG(WARNING) << "CUDA Error: Failed to query device properties for "
                    "available memory, "
                 << cudaGetErrorString(cuda_status)
                 << ". Falling back to cudaMemGetInfo memory values.";
    return {cuda_free_byte, cuda_total_byte};
  }

  // In some systems (e.g., DGX Spark), GPU and CPU share the same memory.
  // We need to query the available memory from the OS.
  // The device_prop.integrated is 1 if the memory is shared, 0 otherwise.
  // Case 1: non-shared memory.Use cudaMemGetInfo.
  // Case 2: Shared memory. Query OS MemAvailable to avoid overestimation.
  if (device_prop.integrated == 0) {
    return {cuda_free_byte, cuda_total_byte};
  }

  // In theory, `device_prop.integrated == 1` means the memory is shared.
  const auto mem_available_byte = GetOSMemAvailableBytes();
  if (mem_available_byte == 0) {
    LOG(WARNING) << "Integrated CUDA device detected, but OS MemAvailable "
                    "could not be read. Falling back to cudaMemGetInfo memory "
                    "values.";
    return {cuda_free_byte, cuda_total_byte};
  }

  LOG(DEBUG) << "Integrated CUDA device detected, query OS shared available "
                "memory (MemAvailable) : "
             << mem_available_byte / (1024.0 * 1024.0 * 1024.0) << " GB";

  // For integrated memory, the available memory is the free memory:
  // which is the sum of the free memory and the cached memory.
  const auto effective_free_byte =
      std::min(cuda_total_byte, std::max(cuda_free_byte, mem_available_byte));
  return {effective_free_byte, cuda_total_byte};
}

// Estimate the memory usage for key components in RAN based on empirical data
// before simulation starts. This function is called after the EM and BeCtrl
// components are constructed. If the estimated memory usage exceeds 95% of the
// total available memory, the simulation will be stopped with an error.
void checkEmpiricalMemUsage(const Config &be_config,
                            const TDDPattern &tddPattern, const uint32_t numRu,
                            const uint32_t numUe,
                            const uint32_t samples_per_slot,
                            const bool dual_polarized_rx,
                            const bool dual_polarized_tx,
                            const uint32_t max_num_paths_per_ant_pair,
                            const size_t free_byte, const size_t total_byte) {
  constexpr float nBytesInGB = 1024 * 1024 * 1024;

  float estimatedRanMemSize = 0; // Estimated memory usage in GB

  constexpr float PrepareDl_constructor = 0.2;
  estimatedRanMemSize += PrepareDl_constructor;

  // Memory usage for PDSCH per cell (DL and UL combined)
  constexpr float pdsch_per_cell = 0.6 * 2; // 0.6 GB per DL or UL
  estimatedRanMemSize += pdsch_per_cell * numRu;

  // Memory usage for PUSCH per cell in DL
  float pusch_per_cell_dl = 0.01 / 32 * be_config.ue_panel_el() *
                            be_config.dl_max_ue_per_prb; // per cell
  estimatedRanMemSize += 0.55 + pusch_per_cell_dl * numRu;

  // Fixed memory usage for PyAerial PUSCH processing
  if (tddPattern.get_UL_slot_num_per_frame() >
      0) { // most pyaerial_pusch is created by unique pointer
    constexpr float pyaerial_pusch_ul =
        4.0; // 4 GB, not dependent on the number of cells
    estimatedRanMemSize += pyaerial_pusch_ul;
  }

  // Memory usage for Channel Emulator per cell per GNB antenna
  constexpr float chanemu_per_cell_per_gnbant =
      0.005; // 0.005 GB per cell per GNB antenna
  uint32_t srs_ue = 0;
  if (tddPattern.get_SRS_slot_num_per_frame() > 0) {
    constexpr auto srs_ues_per_symbol = 4;
    constexpr auto srs_symbols_massive_mimo = 4;
    constexpr auto srs_symbols_4t4r = 14;
    srs_ue = be_config.gnb_panel_el() == 64
                 ? srs_ues_per_symbol * srs_symbols_massive_mimo
                 : srs_ues_per_symbol * srs_symbols_4t4r;
    srs_ue = std::min(srs_ue, numUe);
  }

  estimatedRanMemSize +=
      chanemu_per_cell_per_gnbant * numRu * be_config.gnb_panel_el() *
      std::max(static_cast<uint32_t>(be_config.dl_max_ue_per_prb), srs_ue);

  // Memory usage for EM run-time (d_temp_cir)
  float em_runtime =
      be_config.gnb_panel_el() * be_config.ue_panel_el() *
      max_num_paths_per_ant_pair *
      8 * // EM uses fft_size = 8 at the minimum for CFR calculations
      sizeof(std::complex<float>) * 4 /*complex4*/ / nBytesInGB;
  if (dual_polarized_rx) { // mem based on ant elements
    em_runtime /= 2;
  }
  if (dual_polarized_tx) {
    em_runtime /= 2;
  }
  estimatedRanMemSize += em_runtime;

  LOG(DEBUG) << "Estimated EM runtime memory: " << em_runtime << " GB";

  // CFR size of one RU-UE link over a slot
  const float cfr_per_link =
      static_cast<float>(be_config.fft_size) * be_config.gnb_panel_el() *
      be_config.ue_panel_el() * samples_per_slot * sizeof(std::complex<float>) /
      nBytesInGB;
  const uint32_t max_scheduled_ues = static_cast<uint32_t>(std::max(
      be_config.ul_max_scheduled_ues, be_config.dl_max_scheduled_ues));

  // UEs per cell whose channel is fetched for a slot.
  // MAC CSI = CFR: fetched before scheduling, for the selected UEs (the
  // MU-MIMO grouping candidates in 64T64R).
  // MAC CSI = SRS: fetched after scheduling, for the scheduled UEs.
  // SRS slot: the SRS UEs.
  const bool mac_csi_cfr = be_config.MAC_CSI == Config::CSI_enum::CFR;
  const uint32_t ues_per_cell =
      std::max({mac_csi_cfr && be_config.gnb_panel_el() == 64
                    ? static_cast<uint32_t>(asim_constants::numUeForGrpPerCell)
                    : max_scheduled_ues,
                srs_ue});
  // Every RU needs the channel of these UEs of all cells.
  const uint32_t ues_per_ru = std::min(numUe, numRu * ues_per_cell);
  const float num_links = static_cast<float>(numRu) * ues_per_ru;

  // CFRs of a slot. MAC CSI = CFR keeps a second copy for the scheduler.
  const float cfrs = num_links * cfr_per_link;
  const float cfrs_scheduling = mac_csi_cfr ? 2 * cfrs : cfrs;

  // CIR buffers of a slot (values: complex per element pair, delays: float
  // per location pair). Released once the CFRs are built.
  const float element_pairs =
      static_cast<float>(be_config.gnb_panel_el()) * be_config.ue_panel_el();
  const float location_pairs = element_pairs / (dual_polarized_rx ? 2 : 1) /
                               (dual_polarized_tx ? 2 : 1);
  const float cirs = num_links * samples_per_slot * max_num_paths_per_ant_pair *
                     (element_pairs * sizeof(std::complex<float>) +
                      location_pairs * sizeof(float)) /
                     nBytesInGB;

  // Peak of the two phases: CFR build (CIRs + CFRs) and scheduling.
  const float channel_mem = std::max(cfrs + cirs, cfrs_scheduling);
  estimatedRanMemSize += channel_mem;
  LOG(DEBUG) << "Estimated channel memory: " << channel_mem << " GB ("
             << ues_per_ru << " UEs per RU, CFRs " << cfrs << " GB x"
             << (mac_csi_cfr ? 2 : 1) << ", CIRs " << cirs << " GB)";

  // Memory usage for beamformers used in a slot
  const float beamformers_ru =
      numRu * be_config.subcarriers * be_config.gnb_panel_el() *
      std::max(be_config.dl_max_gnb_layers, be_config.ul_max_gnb_layers) *
      sizeof(std::complex<float>) / nBytesInGB;
  estimatedRanMemSize += beamformers_ru;

  // Additional memory usage if CSI-based beamforming or SRS is enabled
  if (be_config.MAC_CSI == Config::CSI_enum::SRS ||
      be_config.beamformers_CSI == Config::CSI_enum::SRS) {
    const int srs_slot_num_per_frame = tddPattern.get_SRS_slot_num_per_frame();
    constexpr int max_frames_in_srs_history =
        40 / 20; // Maximum frames in SRS history (20 ms history for 2 frames)
    const int srs_slot_in_srs_history =
        srs_slot_num_per_frame * max_frames_in_srs_history;

    const int max_ues_per_cell_per_srs_slot = std::min(
        static_cast<uint32_t>(14 * 4), numUe); // Max UEs per cell per SRS slot
    const float channel_size_per_slot =
        numRu * max_ues_per_cell_per_srs_slot * be_config.gnb_panel_el() *
        be_config.ue_panel_el() * be_config.subcarriers *
        sizeof(std::complex<float>) / nBytesInGB;

    estimatedRanMemSize += channel_size_per_slot * srs_slot_in_srs_history;
  }

  LOG(INFO) << "Estimated GPU memory usage by RAN: " << estimatedRanMemSize
            << " GB (" << numRu << " RU, " << numUe << " UE, "
            << be_config.ue_panel_el() << "x" << be_config.gnb_panel_el()
            << " antennas"
            << ")";

  const auto guard_mem_info = GetGuardMemoryInfo(free_byte, total_byte);
  const auto free_db = static_cast<double>(guard_mem_info.free_byte);
  const auto total_db = static_cast<double>(guard_mem_info.total_byte);
  const auto used_db = total_db - free_db;
  const auto perc = (total_db == 0) ? 0.0 : (100.0 * used_db) / total_db;

  const auto bytes_in_gb = 1024 * 1024 * 1024;
  const float est_total = estimatedRanMemSize + used_db / bytes_in_gb;
  LOG(INFO) << "Estimated total GPU memory usage: " << est_total << " GB";

  // Check if estimated usage exceeds memory thresholds
  if (est_total > (0.90 * guard_mem_info.total_byte / bytes_in_gb)) {
    std::ostringstream oss_est_total;
    oss_est_total << std::fixed << std::setprecision(2) << est_total;
    std::ostringstream oss_total_available;
    oss_total_available << std::fixed << std::setprecision(2)
                        << total_db / bytes_in_gb;
    const std::string memoryErrorMsg =
        "Memory Error: Estimated memory usage (" + oss_est_total.str() +
        " GB) exceeds 90% of total GPU memory (" + oss_total_available.str() +
        " GB). Simulation cannot proceed. Consider reducing the network "
        "reducing the number of RUs, UEs, and antenna elements, changing to "
        "dual polarized antennas, or upgrading to "
        "a higher-capacity device. On a GPU shared with the AODT server, "
        "also limit the EM solver memory with "
        "set_em_solver_footprint(vram_budget_bytes=...) in the scenario.";
    LOG(ERROR) << memoryErrorMsg;
    THROW_AERIAL_SIM_EXCEPTION(memoryErrorMsg);
    return;
  }
}

// output: std::vector<std::vector<std::array<int, 3>>>
// [cell_idx, ueg_idx] -> [start_prb, end_prb, n_layers]
auto derive_ueg_prbs_and_layers(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const asim_cuphy::getCuphyPdschApi &asimPdschApi,
    const aerialsim::Schedule<int> &schedule, const bool is_dl) {

  const int cell_total = associations.get_nvirtual_cell();

  //[cell_idx, prg_idx] -> [start_prb, end_prb, ueg_layers]
  std::vector<std::vector<aerialsim::uegPrbsAndLayers>> ueg_prbs_and_layers(
      cell_total);

  const int nUeGrps = asimPdschApi.ueGrpPara.size();
  std::vector<int> ueg_idx_in_cidx(cell_total, 0);
  for (int g_global = 0; g_global < nUeGrps; g_global++) {

    const int nUesInThisGrp = asimPdschApi.ueGrpPara[g_global].uePrmIdxs.size();
    for (int uidx_in_ueg = 0; uidx_in_ueg < nUesInThisGrp; uidx_in_ueg++) {
      auto u_global = asimPdschApi.ueGrpPara[g_global]
                          .uePrmIdxs[uidx_in_ueg]; // u_global in cuphy
      auto uid = asimPdschApi.uePara[u_global].rnti;
      auto uidx_associations = associations.get_uidx(uid);
      auto layers_this_ue = asimPdschApi.uePara[u_global].nUeLayers;

      // DL: virtual_cidx is the virtual cell index (due to MU-MIMO)
      // UL: virtual_cidx is the physical cell index (in active cells)
      const auto virtual_cidx =
          is_dl ? associations.virtual_cidx[uidx_associations]
                : asimPdschApi.ueGrpPara[g_global].cellPrmIdx;

      THROW_IF_FALSE(virtual_cidx < cell_total);

      if (ueg_prbs_and_layers[virtual_cidx].size() <
          ueg_idx_in_cidx[virtual_cidx] + 1) {
        ueg_prbs_and_layers[virtual_cidx].resize(ueg_idx_in_cidx[virtual_cidx] +
                                                 1);
      }

      if (ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
                  .start_prb == 0 &&
          ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
                  .end_prb == 0) { // UEG hasn't counted

        ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
            .virtual_cidx = virtual_cidx;
        ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
            .ueg_idx_in_cidx = ueg_idx_in_cidx[virtual_cidx];
        ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
            .start_prb = schedule[uid](0);
        ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
            .end_prb = schedule[uid](1);
        ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
            .n_layers += layers_this_ue;

      } else { // UEG already exists, only add layers
        ueg_prbs_and_layers[virtual_cidx][ueg_idx_in_cidx[virtual_cidx]]
            .n_layers += layers_this_ue;
      }

      if (is_dl) {
        ueg_idx_in_cidx[virtual_cidx] += 1; // DL: each UE is one "UEG" at rx
      } else {
        if (uidx_in_ueg == nUesInThisGrp - 1) {
          ueg_idx_in_cidx[virtual_cidx] += 1; // UL: only increase ueg_idx
                                              // when finishing an actual UEG
        }
      }
    }
  }

  // debug
  // for (int cidx = 0; cidx < ueg_prbs_and_layers.size(); cidx++) {
  //   for (int gidx = 0; gidx < ueg_prbs_and_layers[cidx].size(); gidx++) {
  //     LOG(DEBUG) << "cidx: " << cidx << ", gidx: " << gidx
  //                << ", start_prb: " <<
  //                ueg_prbs_and_layers[cidx][gidx].start_prb
  //                << ", end_prb: " << ueg_prbs_and_layers[cidx][gidx].end_prb
  //                << ", n_layers: " <<
  //                ueg_prbs_and_layers[cidx][gidx].n_layers;
  //   }
  // }

  return ueg_prbs_and_layers;
}

/**
 * Scales the received signal power for each UE group (UEG) to maintain
 * numerical stability
 *
 * @param mRxSignal Input/output tensor containing received signal samples to be
 * scaled
 * @param ueg_prbs_and_layers Vector of vectors containing PRB and layer
 * information, where:
 *                       - The outer vector index (cidx) represents each
 * cell
 *                       - The inner vector index (gidx) represents each
 * UE group within that cell
 * @param is_beamformed_to_layers Whether signal is beamformed to layers (true)
 * or antennas (false)
 * @param stream CUDA stream for execution
 * @return Vector of scaling factors applied to each UEG
 *      - The outer vector index (cidx) represents each cell
 *      - The inner vector index (gidx) represents each UE group within that
 * cell
 */
std::vector<std::vector<float>> rx_power_scaling_by_ueg(
    matx::tensor_t<aerialsim::ChannelsValueType, 4> &mRxSignal,
    const std::vector<std::vector<uegPrbsAndLayers>> &ueg_prbs_and_layers,
    const bool is_beamformed_to_layers, cudaStream_t stream) {

  std::vector<std::vector<float>> scale_factor_all(ueg_prbs_and_layers.size());
  for (int cidx = 0; cidx < ueg_prbs_and_layers.size(); cidx++) {
    scale_factor_all[cidx].resize(ueg_prbs_and_layers[cidx].size());
  }

  int n_ant = mRxSignal.Size(1);
  int n_symbol = mRxSignal.Size(2);

  for (int cidx = 0; cidx < ueg_prbs_and_layers.size(); cidx++) {
    for (int gidx = 0; gidx < ueg_prbs_and_layers[cidx].size(); gidx++) {

      THROW_IF_FALSE(ueg_prbs_and_layers[cidx][gidx].virtual_cidx == cidx);
      THROW_IF_FALSE(ueg_prbs_and_layers[cidx][gidx].ueg_idx_in_cidx == gidx);

      auto start_prb = ueg_prbs_and_layers[cidx][gidx].start_prb;
      auto end_prb = ueg_prbs_and_layers[cidx][gidx].end_prb;
      auto n_subcarriers = (end_prb - start_prb) * 12;
      auto n_ueg_layers = ueg_prbs_and_layers[cidx][gidx].n_layers;

      // In the case of beamformed to layers, such as UL with beamforming, the
      // number of layers to scale is the number of layers in the UEG,
      // otherwise, it is the number of all antennas
      auto n_layers_to_scale = is_beamformed_to_layers ? n_ueg_layers : n_ant;

      // this is virtual cidx
      auto REs = matx::slice<3>(
          mRxSignal, {cidx, 0 /*ant*/, 0 /*symbol*/, start_prb * 12},
          {matx::matxDropDim, n_layers_to_scale, matx::matxEnd, end_prb * 12});

      THROW_IF_FALSE(REs.Size(2) == n_subcarriers);
      THROW_IF_FALSE(n_layers_to_scale <= mRxSignal.Size(1));

      auto target_ave_exp = -7; // target average exponent instructed by cuPHY
      auto scale_factor =
          scale_tensor_to_target_ave_exp(REs, stream, target_ave_exp);

      scale_factor_all[cidx][gidx] = scale_factor;
    }
  }

  return scale_factor_all;
}

} // namespace aerialsim

template <typename InputType>
class ExtractExponent : public matx::BaseOp<ExtractExponent<InputType>> {
  typename matx::detail::base_type<InputType>::type input_;

public:
  // dummy type to signal this is a matxop
  using matxop = bool;
  using value_type = int;
  ExtractExponent(const InputType &input) : input_(input) {}

  __MATX_HOST__ __MATX_DEVICE__ inline int
  operator()(matx::index_t x0, matx::index_t x1, matx::index_t x2,
             matx::index_t x3, matx::index_t x4) const {

    int exponent;
    if (x4 == 0) {
      frexpf(input_(x0, x1, x2, x3).real(), &exponent);
    } else {
      frexpf(input_(x0, x1, x2, x3).imag(), &exponent);
    }

    // may consider only rank 4 and return average of real and imag, to improve
    // performance

    return exponent;
  }

  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(uint32_t i) const {
    if (i < InputType::Rank())
      return input_.Size(i);
    else
      return 2;
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return InputType::Rank() + 1;
  }
};

static inline std::vector<float> convert_to_dbm(std::vector<float> power) {
  std::vector<float> dbm(power.size());
  for (int i = 0; i < power.size(); i++) {
    dbm[i] = (10 * log10(power[i]) + 30);
  }
  return dbm;
}

void BECtrl::printBeUiMapping() const noexcept {

  LOG(DEBUG) << "TX Id mapping between UI and BE is as follows";
  for (uint32_t i = 0; i < cids_be_ui_mapping.size(); i++) {
    LOG(DEBUG) << "Cell-id=" << i
               << " in BE maps to TX-Id=" << cids_be_ui_mapping[i] << " on UI";
  }

  LOG(DEBUG) << "RX Id mapping between UI and BE is as follows";
  for (uint32_t i = 0; i < uids_be_ui_mapping.size(); i++) {
    LOG(DEBUG) << "UE-id/rnti=" << i
               << " in BE maps to RX-Id=" << uids_be_ui_mapping[i] << " on UI";
  }

  LOG(DEBUG) << "DU Id mapping between UI and BE is as follows";
  for (uint32_t i = 0; i < duids_be_ui_mapping.size(); i++) {
    LOG(DEBUG) << "DU-id=" << i
               << " in BE maps to DU-Id=" << duids_be_ui_mapping[i] << " on UI";
  }
}

void be_ctrl_log_callback(const std::string &level,
                          const std::string &message) {
  if (level.find("ERROR") != std::string::npos) {
    LOG(ERROR) << message;
  } else if (level.find("WARN") != std::string::npos) {
    LOG(WARNING) << message;
  } else if (level.find("DEBUG") != std::string::npos) {
    LOG(DEBUG) << message;
  } else {
    LOG(WARNING) << "unknown trainer log level " << level;
  }
}

BECtrl::BECtrl(const FeConfig &feConfig, const std::string &ctrl_config_path) {
  MATX_NVTX_START("BECtrl::BECtrl", matx::MATX_NVTX_LOG_USER);
  const char *ASIM_BE_GPU = getenv("ASIM_BE_GPU");

  auto error = cudaGetDevice(&originalDevice);
  THROW_IF_FALSE(error == cudaSuccess);

  BEDevice = ASIM_BE_GPU ? std::atoi(ASIM_BE_GPU) : originalDevice;

  if (DeviceRegion().same) {

  } else {
    error = cudaDeviceEnablePeerAccess(BEDevice, 0);
    THROW_IF_FALSE(error == cudaSuccess);

    auto region = DeviceRegion();

    // Enable peer access from GPU i to GPU 0
    error = cudaDeviceEnablePeerAccess(originalDevice, 0);
    THROW_IF_FALSE(error == cudaSuccess);

    int canAccessPeer = 0;
    // Assuming two GPUs: 0 and 1
    error =
        cudaDeviceCanAccessPeer(&canAccessPeer, originalDevice, getRanGpuId());
    THROW_IF_FALSE(error == cudaSuccess);

    if (canAccessPeer) {
      printf("GPU 0 can access GPU %d's memory\n", getRanGpuId());
    } else {
      printf("GPU 0 cannot access GPU %d's memory\n", getRanGpuId());
    }

    error = cudaDeviceCanAccessPeer(&canAccessPeer, BEDevice, originalDevice);
    THROW_IF_FALSE(error == cudaSuccess);

    if (canAccessPeer) {
      printf("GPU %d can access GPU 0's memory\n", BEDevice);
    } else {
      printf("GPU %d cannot access GPU 0's memory\n", BEDevice);
    }
  }

  auto region = DeviceRegion();

  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

  char a[4] = "DL_";
  char b[4] = "UL_";
  dlHpMgr = std::make_unique<HarqPoolManager>(a, stream);
  ulHpMgr = std::make_unique<HarqPoolManager>(b, stream);

  cudaStreamSynchronize(stream);

  cids.resize(feConfig.numTx);
  uint32_t itr = 0;
  for (auto &i : cids)
    i = itr++;

  ueIds.resize(feConfig.numRx);
  itr = 0;
  for (auto &i : ueIds)
    i = itr++;

  // Convert vectors to unordered_maps for be_config
  std::unordered_map<cidType, float> gnb_power_map;
  std::unordered_map<uidType, float> ue_power_map;

  auto gnb_power_dbm = convert_to_dbm(feConfig.gnbPower);
  auto ue_power_dbm = convert_to_dbm(feConfig.uePower);

  for (size_t i = 0; i < cids.size(); ++i) {
    gnb_power_map[cids[i]] = gnb_power_dbm[i];
  }

  for (size_t i = 0; i < ueIds.size(); ++i) {
    ue_power_map[ueIds[i]] = ue_power_dbm[i];
  }

  const std::string &config_file = ctrl_config_path;
  be_config = Config(config_file, gnb_power_map, ue_power_map);

  if (be_config.pusch_channel_estimation == Config::PUSCH_ch_est_enum::ML ||
      be_config.srs_channel_estimation == Config::SRS_ch_est_enum::ML) {
    THROW_AERIAL_SIM_EXCEPTION("ML channel estimation is not supported.");
  }

  this->slotsPerDuration = feConfig.numSlots;
  this->numUe = feConfig.numRx;
  this->numRu = feConfig.numTx;
  this->numDu = feConfig.duRuAssoc.size();
  this->gnbBw = feConfig.gnbBw;
  this->subcarriers = 3276; // fix this
  this->duRuAssoc = feConfig.duRuAssoc;
  this->cids_be_ui_mapping = feConfig.cids_be_ui_mapping;
  this->uids_be_ui_mapping = feConfig.uids_be_ui_mapping;
  this->duids_be_ui_mapping = feConfig.duids_be_ui_mapping;
  this->enable_training = feConfig.enable_training;

  // overwrite be_config:
  be_config.fc = feConfig.frequencyCenter;
  be_config.scs = feConfig.subcarrierSpacing;
  be_config.bw = feConfig.gnbBw;
  be_config.gnb_panel_nh = feConfig.gnb_panel_nh;
  be_config.gnb_panel_nv = feConfig.gnb_panel_nv;
  be_config.ue_panel_nh = feConfig.ue_panel_nh;
  be_config.ue_panel_nv = feConfig.ue_panel_nv;
  be_config.fft_size = feConfig.fftSize;

  if (is_invalid(be_config.subcarriers))
    be_config.subcarriers = 3276;
  if (is_invalid(be_config.subcarriers_per_prb))
    be_config.subcarriers_per_prb = 12;
  if (is_invalid(be_config.symbols))
    be_config.symbols = 14;
  if (is_invalid(be_config.nprb_group))
    be_config.nprb_group = 68;
  if (is_invalid(be_config.dmrs))
    be_config.dmrs = {2, 3, 10, 11};
  if (is_invalid(be_config.dl_max_gnb_layers))
    be_config.dl_max_gnb_layers = massiveMimoMode() ? 16 : 4;
  if (is_invalid(be_config.dl_max_ue_layers))
    be_config.dl_max_ue_layers = 4;
  if (is_invalid(be_config.ul_max_gnb_layers))
    be_config.ul_max_gnb_layers =
        massiveMimoMode()
            ? 8
            : 4; // cuphy supports up to 8 layers, see
                 // arrDmrsPorts[MAX_N_LAYERS_PUSCH] in expandFrontEndParameters
  if (is_invalid(be_config.ul_max_ue_layers))
    be_config.ul_max_ue_layers = 4;
  if (is_invalid(be_config.dl_max_ue_per_prb))
    be_config.dl_max_ue_per_prb = massiveMimoMode() ? 8 : 1;
  if (is_invalid(be_config.ul_max_ue_per_prb))
    be_config.ul_max_ue_per_prb = massiveMimoMode() ? 8 : 1;
  if (is_invalid(be_config.scheduler_mode))
    be_config.scheduler_mode = "PF";

  blerTargetActUe.resize(numUe, 0.1);
  blerTargetActUeUl.resize(numUe, 0.1);
  for (int i = 0; i < numUe; i++) {
    THROW_IF_FALSE(feConfig.bler_target.at(i) >= 0 &&
                   feConfig.bler_target.at(i) <= 1);
    blerTargetActUe[i] = feConfig.bler_target.at(i);
    blerTargetActUeUl[i] = feConfig.bler_target.at(i);
  }

  auto cuda_mem_info = GetCudaMemoryInfo();
  if (cuda_mem_info.status != 0) {
    THROW_AERIAL_SIM_EXCEPTION(cuda_mem_info.error_msg);
    return;
  }
  checkEmpiricalMemUsage(be_config, tddPattern, numRu, numUe,
                         feConfig.samples_per_slot, feConfig.dual_polarized_rx,
                         feConfig.dual_polarized_tx,
                         feConfig.max_num_paths_per_ant_pair,
                         cuda_mem_info.free_byte, cuda_mem_info.total_byte);
}

BECtrl::~BECtrl() {
  ueHarqCtxt.clear();

  dlHpMgr.reset(); // explicitly destroy dlHpMgr before stream destruction
  ulHpMgr.reset(); // explicitly destroy ulHpMgr before stream destruction

  cellAssociation.reset();
  if (pycuphy_pusch_pipeline_stream) {
    cudaStreamDestroy(pycuphy_pusch_pipeline_stream);
  }
  if (cuphy_srs_rx_pipeline_stream) {
    cudaStreamDestroy(cuphy_srs_rx_pipeline_stream);
  }

  cudaStreamSynchronize(stream);
  move_destroyed_stream(stream); // workaround for matx inv cache plane
  cudaStreamDestroy(stream);
  if (cumac_drl_stream) {
    cudaStreamDestroy(cumac_drl_stream);
  }
}

void BECtrl::setup() {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  auto region = DeviceRegion();

  std::string pattern =
      be_config.tdd_patterns[std::to_string(be_config.simulation_pattern)];
  tddPattern.setPattern(pattern, enable_training);

  if (be_config.scheduler_mode == "PF") {
    schedulerMode = CUMAC_SCHEDULER_PF;
  } else if (be_config.scheduler_mode == "RR") {
    schedulerMode = CUMAC_SCHEDULER_RR;
  } else {
    throw std::runtime_error("schedulerMode not supported.");
  }

  if (be_config.srs_channel_estimation == Config::SRS_ch_est_enum::RKHS &&
      (!massiveMimoMode())) {
    THROW_AERIAL_SIM_EXCEPTION("SRS RKHS estimation is only supported for "
                               "massive MIMO (64T64R at RU)");
  }

  if (massiveMimoMode() && be_config.scheduler_mode != "PF") {
    THROW_AERIAL_SIM_EXCEPTION(
        "Only PF scheduler supported for massive MIMO (64T64R at RU)");
  }

  bf_type = massiveMimoMode() ? ASIM_BF_ZF : ASIM_BF_NO_PREC;

  if (bf_type == ASIM_BF_SVD) {
    cuMacPrecodingScheme = 1; // 0 - no precoding, 1 - SVD precoding
  } else {
    cuMacPrecodingScheme = 0;
  }

  asim_cuphy::PuschPycuchyChEstParams puschEstParamsTemp;
  asim_cuphy::PycuphyPuschPipeline::getPuschChestParams(puschEstParamsTemp);

  std::string gnb_power_str = "[";
  auto gnb_count = 0;
  auto total_gnbs = cids.size();
  for (auto &cid : cids) {
    char power_str[16];
    float power = be_config.get_gnb_power_by_cid(cid);
    if (gnb_count == total_gnbs - 1) {
      snprintf(power_str, sizeof(power_str), "%.1f", power);
    } else {
      snprintf(power_str, sizeof(power_str), "%.1f, ", power);
    }
    gnb_power_str += power_str;
    gnb_count++;
  }
  gnb_power_str += "] dBm";
  std::string ue_power_str = "[";
  auto cnt = 0;
  auto total_ues = ueIds.size();
  for (auto &uid : ueIds) {
    float power = be_config.get_ue_power_by_uid(uid);
    char power_str[16];
    if (cnt == 5) {
      ue_power_str += "...";
      break;
    }
    if (cnt == std::min(5, static_cast<int>(total_ues)) - 1) {
      // Last element to show - no comma
      snprintf(power_str, sizeof(power_str), "%.1f", power);
    } else {
      snprintf(power_str, sizeof(power_str), "%.1f, ", power);
    }
    ue_power_str += power_str;
    cnt++;
  }
  ue_power_str += "] dBm (" + std::to_string(total_ues) + " UEs)";

  LOG(INFO) << "===================================================";
  tddPattern.printPattern();
  LOG(INFO) << "gNB power      " << gnb_power_str;
  LOG(INFO) << "UE power       " << ue_power_str;
  LOG(INFO) << "gNB antennas   " << be_config.gnb_panel_el();
  LOG(INFO) << "UE antennas    " << be_config.ue_panel_el();
  LOG(INFO) << "DL HARQ        " << be_config.dl_harq();
  LOG(INFO) << "UL HARQ        " << be_config.ul_harq();
  LOG(INFO) << "Beamformers CSI      "
            << be_config.csi_type_to_string(be_config.beamformers_CSI);
  LOG(INFO) << "MAC CSI              "
            << be_config.csi_type_to_string(be_config.MAC_CSI);
  LOG(INFO) << "PUSCH Channel Estimation    "
            << be_config.pusch_ch_est_type_to_string(
                   be_config.pusch_channel_estimation);
  LOG(INFO) << "SRS Channel Estimation      "
            << be_config.enumToString(be_config.srs_channel_estimation,
                                      be_config.srsChEstEnumMap);
  LOG(INFO) << "Channel Estimation Duration(us) - DL "
            << static_cast<int>(be_config.pusch_channel_est_duration);
  LOG(INFO) << "Channel Estimation Duration(us) - UL "
            << static_cast<int>(puschEstParamsTemp.chEstDuration);
  LOG(INFO) << "scheduler mode " << be_config.scheduler_mode;
  LOG(INFO) << "MCS selection mode      "
            << be_config.mcs_mode_to_string(be_config.MCS_MODE);
  LOG(INFO) << "SRS SNR threshold for MU-MIMO feasibility - DL          "
            << be_config.dl_srs_snr_thr << " dB";
  LOG(INFO) << "SRS SNR threshold for MU-MIMO feasibility - UL          "
            << be_config.ul_srs_snr_thr << " dB";
  LOG(INFO) << "Channel correlation threshold for MU-MIMO grouping - DL "
            << be_config.dl_chan_corr_thr;
  LOG(INFO) << "Channel correlation threshold for MU-MIMO grouping - UL "
            << be_config.ul_chan_corr_thr;
  LOG(INFO) << "Enable DL fixed UE layers   "
            << be_config.dl_fixed_ue_layers.enable_fixed_layers;
  if (be_config.dl_fixed_ue_layers.enable_fixed_layers) {
    LOG(INFO) << "DL fixed UE layers:   "
              << be_config.dl_fixed_ue_layers.fixed_layers;
  }
  LOG(INFO) << "Enable UL fixed UE layers   "
            << be_config.ul_fixed_ue_layers.enable_fixed_layers;
  if (be_config.ul_fixed_ue_layers.enable_fixed_layers) {
    LOG(INFO) << "UL fixed UE layers:   "
              << be_config.ul_fixed_ue_layers.fixed_layers;
  }
  if (massiveMimoMode()) {
    THROW_IF_FALSE(bf_type == ASIM_BF_ZF);
    LOG(INFO) << "Beamforming enabled: "
              << be_config.bf_grp_level_type_to_string(be_config.bf_grp_level);
  } else {
    LOG(INFO) << "Beamforming not enabled for 4T4R";
  }
  LOG(INFO) << "===================================================";

  printBeUiMapping();

  ueHarqCtxt.resize(numUe);
  cellUeAssoc.resize(numRu);

  this->ueTputInfo.resize(numUe);
  this->selectedUeList.resize(numRu);
  for (uint32_t k = 0; k < numRu; k++)
    this->selectedUeList[k].resize(0);

  std::vector<int> phyCellId;
  phyCellId.resize(numRu);
  uint32_t itr = 0;
  for (auto &i : phyCellId)
    i = 40 + itr++;

  deploy =
      std::make_unique<DeploymentInformation<cidType, uidType>>(cids, ueIds);

  const auto [cuphyCellNum, cuphyCellIds] =
      [this, &phyCellId]() -> std::pair<int, std::vector<int>> {
    if (massiveMimoMode()) {
      // when MU-MIMO enabled, using L1 PUSCH at UE requires additional virtual
      // cells
      auto cell_num = numRu * be_config.dl_max_ue_per_prb;
      std::vector<int> cell_ids(cell_num);
      for (int i = 0; i < cell_ids.size(); i++) {
        for (int j = 0; j < be_config.dl_max_ue_per_prb; j++) {
          cell_ids[i] = phyCellId[i / be_config.dl_max_ue_per_prb];
        }
      }
      return {cell_num, cell_ids};
    } else {
      return {numRu, phyCellId};
    }
  }();
  py_cuphy_stats_prm py_cuphy_stats_prm_dl("DL", cuphyCellNum, cuphyCellIds,
                                           be_config.ue_panel_nh *
                                               be_config.ue_panel_nv);

  prepareDL = std::make_unique<PrepareDl>(py_cuphy_stats_prm_dl.cuphy_stats_prm,
                                          (uint64_t)stream);
  int maxSupportedUsersPerCell = be_config.dl_max_scheduled_ues;
  int maxNChannels = maxSupportedUsersPerCell * numRu * be_config.subcarriers;
  int maxNChannelsInterf =
      maxSupportedUsersPerCell * numRu * numRu * be_config.subcarriers;
  prepareDL->be_ctrl_init(be_config, 4096, cids, numRu, numUe,
                          maxSupportedUsersPerCell, // maxSupportedUsersPerCell
                          maxNChannels,             // maxNChannels
                          maxNChannelsInterf);

  uint32_t postEqSinrSize =
      numUe * be_config.nprb_group * be_config.ue_panel_el();
  postEqSinrArr.Shallow(matx::make_tensor<float, 1>({postEqSinrSize}));

  uint32_t wbSinrArrSize = numUe * be_config.ue_panel_el();
  wbSinrArr.Shallow(matx::make_tensor<float, 1>({wbSinrArrSize}));
  for (int idx = 0; idx < numUe * be_config.ue_panel_el(); idx++) {
    // wbSinr[uIdx*nUeAnt + 0] entries should be initialized to 0.3491. But for
    // the rest wbSinr[uIdx*nUeAnt + layerIdx], layerIdx = 1, …, nUeAnt-1 assign
    // to 0
    if (idx % be_config.ue_panel_el() == 0)
      wbSinrArr(idx) = MCS0_SINR; // only set SINR
    else
      wbSinrArr(idx) = 0;
  }

  prioWeightActUe.Shallow(matx::make_tensor<uint16_t, 1>({numUe}));
  (prioWeightActUe = 0).run(stream);
  csiActUe.create(numUe, stream);

  // for now, all cells are coordinated
  coordinatedCellGrps.resize(1);

  // --------------------  UL -------------------------------------
  uint32_t postEqSinrSizeUl =
      numUe * be_config.nprb_group * be_config.ue_panel_el();
  postEqSinrArrUl.Shallow(matx::make_tensor<float, 1>({postEqSinrSizeUl}));

  uint32_t wbSinrArrSizeUl = numUe * be_config.ue_panel_el();
  wbSinrArrUl.Shallow(matx::make_tensor<float, 1>({wbSinrArrSizeUl}));
  for (int idx = 0; idx < numUe * be_config.ue_panel_el(); idx++) {
    // wbSinr[uIdx*nUeAnt + 0] entries should be initialized to 0.3491. But for
    // the rest wbSinr[uIdx*nUeAnt + layerIdx], layerIdx = 1, …, nUeAnt-1 assign
    // to 0
    if (idx % be_config.ue_panel_el() == 0)
      wbSinrArrUl(idx) = MCS0_SINR; // only set SINR
    else
      wbSinrArrUl(idx) = 0;
  }

  THROW_IF_FALSE(postEqSinrSizeUl == postEqSinrSize);

  (postEqSinrArr = MCS0_SINR).run(stream);
  (postEqSinrArrUl = MCS0_SINR).run(stream);

  prioWeightActUeUl.Shallow(matx::make_tensor<uint16_t, 1>({numUe}));
  (prioWeightActUeUl = 0).run(stream);
  csiActUeUl.create(numUe, stream);

  int cell_ids[ASIM_PDSCH_MAX_CELL_NUM];
  for (int i = 0; i < ASIM_PDSCH_MAX_CELL_NUM; i++) {
    cell_ids[i] = cids[i];
  }

  cuphy_pdsch_pipeline_ul.createPdschTx(cell_ids, be_config.ue_panel_el(),
                                        be_config.subcarriers /
                                            be_config.subcarriers_per_prb);

  cudaStreamCreateWithFlags(&pycuphy_pusch_pipeline_stream,
                            cudaStreamNonBlocking);
  asim_cuphy::PuschPycuchyChEstParams puschEstParams;
  // note: puschEstParams does not take effect here, puschEstParams will be
  // initialized in PycuphyPuschPipeline constructor by config_pusch_chest.yaml

  pycuphy_pusch_pipeline = std::make_unique<asim_cuphy::PycuphyPuschPipeline>(
      pycuphy_pusch_pipeline_stream, phyCellId, be_config.getL1PuschRxAntNum(),
      puschEstParams);

  cudaStreamSynchronize(pycuphy_pusch_pipeline_stream);

  const auto enablePerPrgChEstDl =
      prepareDL->cuphy_pusch_pipeline.getPuschStatPrms().enablePerPrgChEst;
  const auto enablePerPrgChEstUl =
      pycuphy_pusch_pipeline->getPuschStatPrms().enablePerPrgChEst;

  // check if enablePerPrgChEst is enabled for PRBG level beamforming
  if (bf_type != ASIM_BF_NO_PREC &&
      be_config.bf_grp_level == Config::bf_group_level_enum::PRBG &&
      (enablePerPrgChEstDl == 0 || enablePerPrgChEstUl == 0)) {
    LOG(WARNING) << "Recommended to set enablePerPrgChEst to 1 for PRBG level "
                    "beamforming.";
  }

  //------------------  init SRS tx/rx----------------------------------------
  cudaStreamCreateWithFlags(&cuphy_srs_rx_pipeline_stream,
                            cudaStreamNonBlocking);

  uint16_t nMaxSrsUes = std::min(4 * 14 * numRu, numUe);
  uint16_t nSlotsPerFrame = 10 * static_cast<uint16_t>(be_config.scs / 15000);
  cuphy_srs_tx_pipeline_ul_ptr =
      std::make_unique<asim_cuphy::SrsTxPipeline>(nMaxSrsUes, nSlotsPerFrame);
  cuphy_srs_rx_pipeline_ul_ptr = std::make_unique<asim_cuphy::SrsRxPipeline>(
      puschEstParams.chEstDuration, be_config.srs_channel_estimation,
      cuphy_srs_rx_pipeline_stream);

  srsWbSnr.Shallow(matx::make_tensor<float, 1>({numUe}));
  (srsWbSnr = SRS_WB_SNR_INIT).run();

  //------------------  init SRS manager
  //----------------------------------------
  for (uint32_t i = 0; i < numDu; i++) {
    const uint32_t nCellsInDu = duRuAssoc[i].size();
    cumacSrsScheduler::srsSchedulerInitInfo_t srsSchedulerInitInfo = {
        .maxTotalCellsSupported = nCellsInDu, .maxTotalUsersSupported = numUe};
    srsSchedulerApi_ptr.emplace_back(
        std::make_unique<cumacSrsScheduler::srsSchedulerApi>(
            srsSchedulerInitInfo));
    srsScheduler_ptr.emplace_back(
        std::make_unique<cumacSrsScheduler::srsScheduler>(
            be_config, *srsSchedulerApi_ptr[i]));
  }

  //------------------  init cumac ----------------------------------------
  uint8_t numUeSchdPerCellTTI = be_config.ul_max_scheduled_ues;
  constexpr uint32_t maxCoorCellsPerCellGrp = 32;
  cumacScheduler::cuMacInitInfo_t cuMacInitInfoUl = {
      *deploy, maxCoorCellsPerCellGrp,
      std::max(numUe, numUeSchdPerCellTTI * maxCoorCellsPerCellGrp),
      32,                     // maxTotalSelectedUsersPerCell
      maxCoorCellsPerCellGrp, // maxCoorCellsPerCellGrp
      1,                      // maxCoordinatedCellGrps !! only 1 for now
      cuMacPrecodingScheme,   // precoder type: 0 - no precoding, 1 - SVD
                              // precoding
      be_config.nprb_group, numUeSchdPerCellTTI, be_config.ul_harq_enabled,
      postEqSinrArrUl.Data(), wbSinrArrUl.Data(), prioWeightActUeUl.Data(),
      csiActUeUl, srsWbSnr.Data(), blerTargetActUeUl,
      false // is_DL
  };

  cumacScheduler::cuMacInitInfo_t cuMacInitInfoDl = {
      *deploy, maxCoorCellsPerCellGrp,
      std::max(numUe, numUeSchdPerCellTTI * maxCoorCellsPerCellGrp),
      32,                     // maxTotalSelectedUsersPerCell
      maxCoorCellsPerCellGrp, // maxCoorCellsPerCellGrp
      1,                      // maxCoordinatedCellGrps !! only 1 for now
      cuMacPrecodingScheme,   // precoder type: 0 - no precoding, 1 - SVD
                              // precoding
      be_config.nprb_group,
      static_cast<uint8_t>(be_config.dl_max_scheduled_ues),
      be_config.dl_harq_enabled, postEqSinrArr.Data(), wbSinrArr.Data(),
      prioWeightActUe.Data(), csiActUe, srsWbSnr.Data(), blerTargetActUe,
      true // is_DL
  };

  cudaStreamCreateWithFlags(&cumac_drl_stream, cudaStreamNonBlocking);

  const auto initCumacCommon = [this](auto &allApis_ptr, auto &cuMacInitInfo,
                                      auto &mcsApi_ptr, auto &cumacMcs_ptr) {
    for (uint32_t i = 0; i < numDu; i++) {
      allApis_ptr.emplace_back(std::make_unique<cumacScheduler::cuMacAllAPIs>(
          be_config, cuMacInitInfo));
      mcsApi_ptr.emplace_back(std::make_unique<cumacScheduler::cuMacMcsApi>(
          (*allApis_ptr[i]).cellGrpUeStatusGpu, (*allApis_ptr[i]).schdSolGpu,
          (*allApis_ptr[i]).cellGrpPrmsGpu, numUe));
      cumacMcs_ptr.emplace_back(std::make_unique<cumacScheduler::cuMacMcs<0>>(
          be_config, *mcsApi_ptr[i]));
    }
  };

  const auto initCumac4T4R = [this](const auto &allApis_ptr, auto &ueSelect_ptr,
                                    auto &ueSelectApi_ptr,
                                    auto &prbAllocApi_ptr, auto &prbAlloc_ptr,
                                    auto &layersApi_ptr, auto &layerSel_ptr) {
    for (uint32_t i = 0; i < numDu; i++) {
      ueSelectApi_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacUeSelectApi>(
              (*allApis_ptr[i]).cellGrpUeStatusGpu,
              (*allApis_ptr[i]).schdSolGpu, (*allApis_ptr[i]).cellGrpPrmsGpu));
      ueSelect_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacUeSelect<0>>(be_config));
      prbAllocApi_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacPrbAllocApi>(
              (*allApis_ptr[i]).cellGrpUeStatusGpu,
              (*allApis_ptr[i]).schdSolGpu, (*allApis_ptr[i]).cellGrpPrmsGpu));
      prbAlloc_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacPrbAlloc<0>>(
              be_config, *prbAllocApi_ptr[i]));
      layersApi_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacLayerSelApi>(
              (*allApis_ptr[i]).cellGrpUeStatusGpu,
              (*allApis_ptr[i]).schdSolGpu, (*allApis_ptr[i]).cellGrpPrmsGpu));
      layerSel_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacLayerSel<0>>(
              be_config, *layersApi_ptr[i]));
    }
  };

  const auto initCumacMassiveMIMO = [this](
                                        const auto &allApis_ptr,
                                        auto &ueSort_ptr, auto &ueSortApi_ptr,
                                        auto &ueGrpApi_ptr, auto &ueGrp_ptr) {
    for (uint32_t i = 0; i < numDu; i++) {
      ueSortApi_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacUeSortApi>(
              (*allApis_ptr[i]).cellGrpUeStatusGpu,
              (*allApis_ptr[i]).schdSolGpu, (*allApis_ptr[i]).cellGrpPrmsGpu));
      ueSort_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacUeSort>(be_config));
      ueGrpApi_ptr.emplace_back(std::make_unique<cumacScheduler::cuMacUeGrpApi>(
          (*allApis_ptr[i]).cellGrpUeStatusGpu, (*allApis_ptr[i]).schdSolGpu,
          (*allApis_ptr[i]).cellGrpPrmsGpu));
      ueGrp_ptr.emplace_back(
          std::make_unique<cumacScheduler::cuMacUeGrp>(be_config));
    }
  };

  //------------------------------------

  for (uint32_t i = 0; i < numDu; i++) {

    // init DL
    initCumacCommon(allAPIsDl_ptr, cuMacInitInfoDl, mcsApiDl_ptr,
                    cumacMcsDl_ptr);
    if (massiveMimoMode()) {
      initCumacMassiveMIMO(allAPIsDl_ptr, ueSortDl_ptr, ueSortApiDl_ptr,
                           ueGrpApiDl_ptr, ueGrpDl_ptr);
    } else {
      initCumac4T4R(allAPIsDl_ptr, ueSelectDl_ptr, ueSelectApiDl_ptr,
                    prbAllocApiDl_ptr, prbAllocDl_ptr, layersApiDl_ptr,
                    layerSelDl_ptr);
    }

    // init UL
    initCumacCommon(allAPIsUl_ptr, cuMacInitInfoUl, mcsApiUl_ptr,
                    cumacMcsUl_ptr);
    if (massiveMimoMode()) {
      initCumacMassiveMIMO(allAPIsUl_ptr, ueSortUl_ptr, ueSortApiUl_ptr,
                           ueGrpApiUl_ptr, ueGrpUl_ptr);
    } else {
      initCumac4T4R(allAPIsUl_ptr, ueSelectUl_ptr, ueSelectApiUl_ptr,
                    prbAllocApiUl_ptr, prbAllocUl_ptr, layersApiUl_ptr,
                    layerSelUl_ptr);
    }

    if (be_config.MCS_MODE == Config::link_adaptation_mode::DRL) {
      THROW_AERIAL_SIM_EXCEPTION("DRL MCS selection is not supported.");
    }
  }

  cudaStreamSynchronize(cumac_drl_stream);
  cudaDeviceSynchronize();
}

void BECtrl::initCellAssociation(
    std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> &cfr) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  auto region = DeviceRegion();

  // channels from FE (fft_size) in managed memory
  auto channels_fe =
      aerialsim::makeChannels<aerialsim::ChannelsValueType, int, int, 1, 1>(
          cfr, be_config, ueIds, cids, stream);
  // channels for BE (subcarriers)
  bool downsample_dl = false;
  bool downsample_ul = false;
  auto channels = aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                      aerialsim::CfrType::BE>(
      channels_fe, downsample_dl, downsample_ul, stream);

  // dump channels
  // printf("channels_fe %lld %lld %lld %lld %lld \n",
  // channels_fe.data.at(0).Size(0), channels_fe.data.at(0).Size(1),
  // channels_fe.data.at(0).Size(2), channels_fe.data.at(0).Size(3),
  // channels_fe.data.at(0).Size(4));
  // channels_fe.dump("FE_CFR_slot"+std::to_string(slot_idx));
  // slot_idx++;

  // Cell Associations from CFR
  cudaStreamSynchronize(stream); // make sure makeChannels gpu work is done
  std::shared_ptr<Associations<aerialsim::cidType, aerialsim::uidType>>
      init_assoc(new Associations(*deploy, be_config, channels, ueIds, stream));
  cellAssociation = init_assoc;

  for (uint32_t j = 0; j < numRu; j++) {
    uint32_t ues = cellAssociation->get_nusers_cidx(j);
    LOG(DEBUG) << "InitCellAssoc - cell=" << j << " numUes=" << ues
               << " batch=" << batch;
    cellUeAssoc[j].clear();
    cellUeAssoc[j].reserve(ues);
    for (uint32_t k = 0; k < ues; k++) {
      uint32_t uid = cellAssociation->get_uid(j, k);
      cellUeAssoc[j].push_back(uid);
      ueHarqCtxt[uid].setCellId(j);

      LOG(DEBUG) << "InitCellAssoc = cellUeAssoc[" << j << "][" << k
                 << "]=" << uid;
    }
  }
}

/*BECtrl::ueListForPeriodicCfrUpdate - prepares 2 dim array for periodic CFR
updates and returns in the Out parameter periodicCfrUeList. Row dim of
periodicCfrUeList is for tx(gNB) and col dim is for rx(UE). Since the
associations may change after periodicAssociation, this function also remove the
UEs in periodicCfrUeList from cellUeAssoc which is BeCtrl data structure to
maintain current associations
*/
void BECtrl::ueListForPeriodicCfrUpdate(
    std::vector<std::vector<uint32_t>> &periodicCfrUeList) {
  auto region = DeviceRegion();
  THROW_IF_FALSE(periodicCfrUeList.size() == numRu);
  // singleUeList is a 1 dim array containing UEs selected for periodic CFR
  // update from all cells
  std::vector<uint32_t> singleUeList;

  auto num_ues_for_periodic_cfr_update = [&]() {
    if (ENABLE_CQI_CALC_BY_PERIODIC_CFR) {
      // used for DRL CQI update:
      int cqi_period = 20; // each UE feedback every cqi_period ms.
      int num_slot_in_cqi_period = cqi_period * 2;
      int num_ul_slot_per_frame = tddPattern.get_UL_slot_num_per_frame();
      int num_ul_slot_in_cqi_period =
          num_slot_in_cqi_period / (20 / num_ul_slot_per_frame);
      return std::max<int>(numUe / num_ul_slot_in_cqi_period / numRu, 1);
    } else {
      return MAX_NUM_UES_FOR_PERIODIC_CFR_UPDATE;
    }
  }();

  for (uint32_t i = 0; i < numRu; i++) {
    std::vector<uint32_t> ueList = cellUeAssoc[i];
    if (cellUeAssoc[i].size() < num_ues_for_periodic_cfr_update) {
      cellUeAssoc[i].clear();
    } else {
      ueList.resize(num_ues_for_periodic_cfr_update);
      cellUeAssoc[i].erase(cellUeAssoc[i].begin(),
                           cellUeAssoc[i].begin() +
                               num_ues_for_periodic_cfr_update);
      cellUeAssoc[i].resize(cellUeAssoc[i].size());
    }
    singleUeList.insert(singleUeList.end(), ueList.begin(), ueList.end());

    LOG(DEBUG) << "ueListForPeriodicCfrUpdate:";
    uint32_t j = 0;
    while (j < ueList.size())
      LOG(DEBUG) << "cell-" << i << ": UE:" << ueList[j++];
    LOG(DEBUG) << "ueListForPeriodicCfrUpdate : cell-" << i
               << " size:" << cellUeAssoc[i].size();
  }

  // Append non-associated UEs
  singleUeList.insert(singleUeList.end(),
                      cellAssociation->nonAssociatedUids.begin(),
                      cellAssociation->nonAssociatedUids.end());
  if (asim::is_loglevel_enabled(DEBUG)) {
    std::ostringstream non_associated_ues;
    int count = 0; // To count non-assoic UEs to be printed
    for (const auto &ue : cellAssociation->nonAssociatedUids) {
      non_associated_ues << ue << " ";
      count++;

      // Break if we reach max_ue_print UEs
      constexpr int max_ue_print = 20;
      if (count >= max_ue_print) {
        non_associated_ues << "... (only printed first " << max_ue_print
                           << " UEs)";
        break;
      }
    }
    if (cellAssociation->nonAssociatedUids.empty()) {
      non_associated_ues << "None."; // No non-associated UEs appended
    }
    LOG(DEBUG) << "ueListForPeriodicCfrUpdate : Append non-associated UEs: "
               << non_associated_ues.str();
  }

  // We need CFRs for the UEs from all gNB/TX. Hence add singleUeList to each
  // column. Column dim is for TX/gNB
  for (uint32_t i = 0; i < numRu; i++) {
    periodicCfrUeList[i] = singleUeList;
  }
}

void BECtrl::applyTADelay(
    const std::vector<matx::tensor_t<float, 1>> &all_tau_mins,
    std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> &cfr_tensors,
    const std::vector<std::vector<uint32_t>> &selectedRxList) {

  auto region = DeviceRegion();

  THROW_IF_FALSE(cfr_tensors.size() == cids.size());

  auto taMinDelay = matx::make_tensor<float>({cfr_tensors[0].Size(0)});
  std::vector<matx::tensor_t<float, 1>> h_all_tau_mins;
  h_all_tau_mins.resize(cfr_tensors.size());
  for (uint32_t i = 0; i < cfr_tensors.size(); i++) {
    h_all_tau_mins[i].Shallow(
        matx::make_tensor<float>(all_tau_mins[i].Shape()));
    (h_all_tau_mins[i] = all_tau_mins[i]).run(stream);
  }
  cudaStreamSynchronize(stream);

  for (uint32_t i = 0; i < selectedRxList[0].size(); i++) {
    uint32_t parent_cid = getParentCell(selectedRxList[0][i]);
    auto value = h_all_tau_mins[parent_cid](i) * 2 * M_PI;
    taMinDelay(i) = value;
  }

#ifdef DEBUG_BE_DETAIL
// printf("\napplyTADelay:\n");
// matx::print(taMinDelay);
#endif

  float first = -((cfr_tensors[0].Size(2)) / 2.0);
  float step = 1.0;
  auto original_freq = range<0>({cfr_tensors[0].Size(2)}, first, step);

  // printf("\noriginal_freq:\n");
  // matx::print(original_freq);

  auto freq = original_freq * be_config.scs + be_config.fc;

  // printf("\nfreq:\n");
  // matx::print(freq);

  auto product = outer(taMinDelay, freq);

  // printf("\nproduct:\n");
  // matx::print(product);

  auto taMinDelayExp = matx::make_tensor<aerialsim::ChannelsValueType, 2>(
      {taMinDelay.Size(0), freq.Size(0)});
  (taMinDelayExp = expj(product)).run(stream);

#ifdef DEBUG_BE_DETAIL
// printf("\napplyTADelayExp:\n");
// matx::print(taMinDelayExp);
#endif

  for (uint32_t cidx = 0; cidx < cids.size(); cidx++) {
    auto taMinDelayClone = clone<5>(
        taMinDelayExp, {matxKeepDim, cfr_tensors[cidx].Size(1), matxKeepDim,
                        cfr_tensors[cidx].Size(3), cfr_tensors[cidx].Size(4)});
    (cfr_tensors[cidx] = cfr_tensors[cidx] * taMinDelayClone).run(stream);
  }
}

/*BECtrl::periodicAssociation - parameter cfr contains latest CFRs for UEs
selected for periodic CFR update EMSolver returns the CFRs in a sorted order of
rx_indices or global_ue_idx. selectedRxList - it contains the sorted rx_indices
list to help access CFR memory correctly It is a 2 dim array - row dim is for
tx(gNB) and col dim is for rx(UE)

This function performs periodic association update. After association updated,
UEs selected for periodic CFR update are added back cellUeAssoc depending on
their current association. If a UE's association changes, all HARQ processes are
freed.
*/
void BECtrl::periodicAssociation(
    std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> &cfr,
    std::vector<std::vector<uint32_t>> &selectedRxList) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  auto region = DeviceRegion();

  THROW_IF_FALSE(selectedRxList.size() == numRu);
  std::vector<uidType> singleUeList;

  /* Convert 2 dim selectedRxList into a 1 dim Ue list for channels and
  associations In function ueListForPeriodicCfrUpdate, all the selected UEs were
  added for each TX (column) Hence using [0] of selectedRxList is enough*/

  singleUeList.insert(singleUeList.end(), selectedRxList[0].begin(),
                      selectedRxList[0].end());

  // LOG(DEBUG) << "periodicAssociation: singleUeList returned by FE :";
  // for(uint32_t i=0; i < singleUeList.size(); i++)
  //     LOG(DEBUG) << singleUeList[i];

  // Cell Associations from CFR
  // channels from FE (fft_size)
  // use <1, 14> to avoid in-place power adjustment. Better to solve this in FE.
  auto channels_fe =
      aerialsim::makeChannels<aerialsim::ChannelsValueType, int, int, 1, 14>(
          cfr, be_config, singleUeList, cids, stream);

  // channels for BE (subcarriers)
  constexpr bool downsample_dl =
      false; // channels for periodic association do not need downsampled copy
  constexpr bool downsample_ul = false;
  auto channels = aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                      aerialsim::CfrType::BE>(
      channels_fe, downsample_dl, downsample_ul, stream);

  cudaStreamSynchronize(stream);
#ifdef MATX_NVTX_FLAGS
  auto nvtx_periodic = std::make_unique<matx::NvtxEvent>(
      "", "periodicAssociation::Associations", MATX_NVTX_LOG_USER);
#endif
  std::shared_ptr<Associations<aerialsim::cidType, aerialsim::uidType>>
      periodicAssociation(new Associations(*cellAssociation, be_config,
                                           channels, singleUeList, stream));
#ifdef MATX_NVTX_FLAGS
  nvtx_periodic.reset();
#endif

  cellAssociation = periodicAssociation;

  for (auto &rx_list_per_du : selectedRxList) {
    rx_list_per_du.clear();
  }

  for (uint32_t i = 0; i < singleUeList.size(); i++) {
    uidType ueId = singleUeList[i];
    cidType parent_cid = cellAssociation->get_parent_cid_by_uid(ueId);
    if (parent_cid != ueHarqCtxt[ueId].getCellId()) {

      LOG(DEBUG) << "periodicAssociation : batch = " << batch
                 << " slot=" << slot << " ueId = " << ueId
                 << " has changed cell parent_cid = " << parent_cid
                 << "old cid = " << ueHarqCtxt[ueId].getCellId();

      // UE has changed cell
      resetDlUlHarqData(ueId);
      resetDlUlL2Buffers(ueId);

      // Update ueHarqCtxt with new cid
      ueHarqCtxt[ueId].setCellId(parent_cid);
    }
    if (parent_cid != -1) {
      cellUeAssoc[parent_cid].push_back(ueId);

      LOG(DEBUG) << "periodicAssociation : cellUeAssoc[" << parent_cid << "]["
                 << cellUeAssoc[parent_cid].size() - 1 << "]=" << ueId;

      // update selectedRxList, some UEs may have moved out of coverage
      for (auto &rx_list_per_du : selectedRxList) {
        rx_list_per_du.push_back(ueId);
      }
    }
  }

  CUDA_CHECK_LAST_ERROR();
}

void BECtrl::periodicCqiUpdate(
    const std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> &cfr,
    const std::vector<std::vector<uint32_t>> &selectedRxList) {
  auto region = DeviceRegion();

  THROW_IF_FALSE(selectedRxList.size() == numRu);
  std::vector<uidType> singleUeList;

  singleUeList.insert(singleUeList.end(), selectedRxList[0].begin(),
                      selectedRxList[0].end());

  auto channels_fe =
      aerialsim::makeChannels<aerialsim::ChannelsValueType, int, int, 1, 14>(
          cfr, be_config, singleUeList, cids);

  // channels for BE (subcarriers)
  bool downsample_dl = false;
  bool downsample_ul = false;
  auto channels = aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                      aerialsim::CfrType::BE>(
      channels_fe, downsample_dl, downsample_ul);

  std::vector<uidType> ueListForCqiUpdate;
  for (int i = 0; i < singleUeList.size(); i++) {
    uidType ueId = singleUeList[i];
    cidType parent_cid = cellAssociation->get_parent_cid_by_uid(ueId);
    if (parent_cid != -1) {
      ueListForCqiUpdate.push_back(ueId);
    }
  }

  std::vector<csi_data> csi =
      aerialsim::calculate_CQI_RI(be_config, *cellAssociation, channels,
                                  ueListForCqiUpdate, nullptr /*stream*/);

  for (int i = 0; i < ueListForCqiUpdate.size(); i++) {
    auto global_uid = ueListForCqiUpdate[i];
    int uidx_associations = cellAssociation->get_uidx(global_uid);
    int cidx = cellAssociation->assoc_.parentCidxPerUser(uidx_associations);
    auto cid = cellAssociation->assoc_.parentCidPerUser(uidx_associations);
    auto du_idx = asim::ru_to_du(duRuAssoc, cidx);
    if (!du_idx.has_value()) {
      THROW_AERIAL_SIM_EXCEPTION(
          "No DU found for global_uid=" + std::to_string(global_uid) +
          ", cell_idx=" + std::to_string(cidx));
    }
    // update cumac olla, only for dl
    csiActUe.cqiActUe(global_uid) = csi[i].cqi;
    csiActUe.riActUe(global_uid) = csi[i].ri;
    LOG(DEBUG) << "periodicCqiUpdate UID: " << uids_be_ui_mapping[global_uid]
               << ", CQI: " << csi[i].cqi << ", RI: " << csi[i].ri;

    // prepare data for DB
    aerialsim::csiReport csi_data = {
        .batch_id = batch,
        .slot_id = slot,
        .cell_id = static_cast<uint32_t>(cids_be_ui_mapping[cid]),
        .ue_id = static_cast<uint32_t>(uids_be_ui_mapping[global_uid]),
        .cqi = static_cast<uint32_t>(csi[i].cqi),
        .ri = static_cast<uint32_t>(csi[i].ri)};
    csi_report.push_back(csi_data);
  }
  // if(asim::is_loglevel_enabled(DEBUG)){
  //     LOG(DEBUG) << "CQI all:";
  //     matx::print(cqiActUe);
  // }
}

void BECtrl::ueSelection(std::vector<std::vector<uint32_t>> &selectedRxList) {

  auto region = DeviceRegion();

  THROW_IF_FALSE(selectedRxList.size() == numRu);

  auto slot_type = tddPattern.getSlotType(slot);

  for (auto &i : selectedUeList) {
    i.clear();
  }

  if (slot_type == DL || tddPattern.is_PUSCH_slot(slot)) {
    for (uint32_t du_id = 0; du_id < numDu; du_id++) {
      std::vector<std::vector<uint16_t>> ueList{duRuAssoc[du_id].size()};

      bool is_dl = (slot_type == DL);
      ueSelection(du_id, is_dl, ueList);

      for (uint32_t itr = 0; itr < duRuAssoc[du_id].size(); itr++) {
        auto cell_id = duRuAssoc[du_id][itr];
        selectedUeList[cell_id] = ueList[itr];
      }
    }

    // Update the out parameter selectedRxList to now contain the selectedUeList
    // after UE selection module However selectedRxList should contain selected
    // UE for all cells in each index since we need 14 symbol CFRs from all TX
    // for channel emulation for each selected UE
    std::vector<uidType> singleUeList;
    for (uint32_t i = 0; i < numRu; i++) {
      singleUeList.insert(singleUeList.end(), selectedUeList[i].begin(),
                          selectedUeList[i].end());
    }

    for (uint32_t i = 0; i < numRu; i++) {
      selectedRxList[i].clear();
      selectedRxList[i].insert(selectedRxList[i].end(), singleUeList.begin(),
                               singleUeList.end());

      /*LOG(DEBUG) << "selectedRxList[" << i << "]=";
      for(uint32_t j=0; j < selectedRxList[i].size(); j++)
          LOG(DEBUG) << selectedRxList[i][j];*/
    }
  } else if (tddPattern.is_SRS_slot(slot)) {

    // in training mode, only the first SRS of every 10 slots will call SRS
    // scheduler. Other SRS slots will reuse the SRS scheduler solution.
    if ((!enable_training) ||
        (enable_training && tddPattern.is_first_SRS(slot))) {

      srs_manager(*cellAssociation);
    }

    std::vector<uint32_t> singleUeList;

    for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
      auto &srsSchedulerApi = srsSchedulerApi_ptr[du_idx];
      for (uint32_t ru_idx = 0; ru_idx < duRuAssoc[du_idx].size(); ru_idx++) {
        for (uint32_t ue_idx = 0;
             ue_idx <
             srsSchedulerApi->srsSchdSol.nSrsScheduledUePerCell[ru_idx];
             ue_idx++) {
          uint32_t scheduled_ue =
              srsSchedulerApi->srsSchdSol.srsTxUe
                  [ru_idx * srsSchedulerApi->srsCellGrpPrms.nMaxActUePerCell +
                   ue_idx];
          singleUeList.push_back(scheduled_ue);

          LOG(DEBUG) << "ueListForSRS: du-" << du_idx << ", cell-"
                     << duRuAssoc[du_idx][ru_idx] << ", UE:" << scheduled_ue;
        }
      }
    }

    for (uint32_t i = 0; i < numRu; i++) {
      selectedRxList[i].clear();
      selectedRxList[i].insert(selectedRxList[i].end(), singleUeList.begin(),
                               singleUeList.end());
    }
  } else {
    LOG(ERROR) << "Slot type " << slot_type << " not recognized.";
  }
}

std::tuple<std::unordered_map<aerialsim::uidType, aerialsim::fd_signal_type>,
           std::vector<cuphyUeSrsTxPrm_t>>
BECtrl::gen_srs_tx_tf() {

  cudaStream_t srsTxCudaStream = nullptr;

  std::vector<cuphy::tensor_device> data_tx_tensor_cuphy;

  cuphySrsTxDynPrms_t srsTxDynPrms;

  uint32_t nUeSrs = 0;
  for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
    for (uint32_t ru_idx = 0; ru_idx < duRuAssoc[du_idx].size(); ru_idx++) {
      nUeSrs += srsSchedulerApi_ptr[du_idx]
                    ->srsSchdSol.nSrsScheduledUePerCell[ru_idx];
    }
  }

  std::vector<cuphyUeSrsTxPrm_t> ueSrsTxPrms(nUeSrs);

  srsTxDynPrms.cuStream = srsTxCudaStream;
  srsTxDynPrms.chan_graph = nullptr;

  srsTxDynPrms.nSrsUes = nUeSrs;
  srsTxDynPrms.pUeSrsTxPrms = ueSrsTxPrms.data();

  std::vector<cuphyTensorPrm_t> output_tensorPrm(nUeSrs);
  srsTxDynPrms.pTDataSrsTx = output_tensorPrm.data();

  std::vector<matx::tensor_t<cuphy::type_traits<CUPHY_C_16F>::type, 3>>
      data_tx_tensor;

  int ueIdx_all = 0;
  for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
    for (uint32_t ru_idx = 0; ru_idx < duRuAssoc[du_idx].size(); ru_idx++) {
      for (uint32_t ue_idx = 0;
           ue_idx < srsSchedulerApi_ptr[du_idx]
                        ->srsSchdSol.nSrsScheduledUePerCell[ru_idx];
           ue_idx++) {

        int global_uidx =
            srsSchedulerApi_ptr[du_idx]
                ->srsSchdSol
                .srsTxUe[ru_idx * srsSchedulerApi_ptr[du_idx]
                                      ->srsCellGrpPrms.nMaxActUePerCell +
                         ue_idx];

        const auto dim0 = be_config.subcarriers;
        const auto dim1 = be_config.symbols;
        const auto dim2 = be_config.ue_panel_el();

        data_tx_tensor.push_back(
            matx::make_tensor<cuphy::type_traits<CUPHY_C_16F>::type, 3>(
                {dim0, dim1, dim2}, matx::MATX_ASYNC_DEVICE_MEMORY));
        (data_tx_tensor[ueIdx_all] = make_half2(0, 0)).run(srsTxCudaStream);

        data_tx_tensor_cuphy.emplace_back(data_tx_tensor[ueIdx_all].Data(),
                                          CUPHY_C_16F, dim0, dim1, dim2,
                                          cuphy::tensor_flags::align_tight);

        srsTxDynPrms.pTDataSrsTx[ueIdx_all].desc =
            data_tx_tensor_cuphy[ueIdx_all].desc().handle();
        srsTxDynPrms.pTDataSrsTx[ueIdx_all].pAddr =
            data_tx_tensor_cuphy[ueIdx_all].addr();

        // parameters to be replaced by SRS manager solution
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].nAntPorts =
            srsSchedulerApi_ptr[du_idx]
                ->srsCellGrpUeStatus.srsNumAntPorts[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].nSyms =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsNumSymb[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].nRepetitions =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsNumRep[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].combSize =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsCombSize[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].startSym =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsTimeStart[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].sequenceId =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsSequenceId[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].configIdx =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsConfigIndex[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].bandwidthIdx =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsBwIndex[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].combOffset =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsCombOffset[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].cyclicShift =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsCyclicShift[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].frequencyPosition =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsFreqStart[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].frequencyShift =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsFreqShift[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].frequencyHopping =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsFreqHopping[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].resourceType =
            srsSchedulerApi_ptr[du_idx]
                ->srsCellGrpUeStatus.srsResourceType[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].Tsrs = 1;
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].Toffset = 0;
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].groupOrSequenceHopping =
            srsSchedulerApi_ptr[du_idx]
                ->srsSchdSol.srsGroupOrSequenceHopping[global_uidx];
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].idxSlotInFrame = slot % 20;
        srsTxDynPrms.pUeSrsTxPrms[ueIdx_all].idxFrame = slot / 20;

        ueIdx_all += 1;
      }
    }
  }

  cuphy_srs_tx_pipeline_ul_ptr->setup(srsTxDynPrms);
  cudaStreamSynchronize(srsTxCudaStream);

  cuphy_srs_tx_pipeline_ul_ptr->run();
  cudaStreamSynchronize(srsTxCudaStream);

  std::unordered_map<aerialsim::uidType, aerialsim::fd_signal_type>
      tx_fd_signal;

  // convert output to CUPHY_C_32F and permute to row major
  ueIdx_all = 0;
  for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
    for (uint32_t ru_idx = 0; ru_idx < duRuAssoc[du_idx].size(); ru_idx++) {
      for (uint32_t ue_idx = 0;
           ue_idx < srsSchedulerApi_ptr[du_idx]
                        ->srsSchdSol.nSrsScheduledUePerCell[ru_idx];
           ue_idx++) {

        int global_uidx =
            srsSchedulerApi_ptr[du_idx]
                ->srsSchdSol
                .srsTxUe[ru_idx * srsSchedulerApi_ptr[du_idx]
                                      ->srsCellGrpPrms.nMaxActUePerCell +
                         ue_idx];

        auto uid = (*deploy).uids[global_uidx];

        auto &deviceTensor_C_16F = data_tx_tensor_cuphy[ueIdx_all];

        auto xtf1 = matx::make_tensor<ChannelsValueType, 3>(
            {be_config.ue_panel_el(), be_config.symbols, be_config.subcarriers},
            matx::MATX_ASYNC_DEVICE_MEMORY); // reverse order

        cuphy::tensor_device deviceTensor_C_32F = cuphy::tensor_device(
            static_cast<void *>(xtf1.Data()), CUPHY_C_32F,
            be_config.subcarriers, be_config.symbols, be_config.ue_panel_el(),
            cuphy::tensor_flags::align_tight);

        deviceTensor_C_32F.convert(deviceTensor_C_16F, srsTxCudaStream);

        auto xtf2 = matx::make_tensor<ChannelsValueType, 3>(
            {be_config.subcarriers, be_config.symbols, be_config.ue_panel_el()},
            matx::MATX_ASYNC_DEVICE_MEMORY);

        (xtf2 = xtf1.Permute({2, 1, 0})).run(srsTxCudaStream);

        // normalize for subcarriers and layers
        auto norm = matx::make_tensor<ChannelsValueType::value_type, 1>(
            {be_config.symbols}, matx::MATX_ASYNC_DEVICE_MEMORY);
        (norm = matx::sqrt(matx::sum(matx::abs2(xtf2), {0, 2})))
            .run(srsTxCudaStream);

        auto norm_cloned = matx::clone<3>(
            norm, {xtf2.Size(0), matx::matxKeepDim, xtf2.Size(2)});
        matx::IF(norm_cloned > 0, xtf2 = xtf2 / norm_cloned)
            .run(srsTxCudaStream);

        tx_fd_signal.emplace(uid, xtf2);

        ueIdx_all += 1;
      }
    }
  }

  return std::make_tuple(tx_fd_signal, ueSrsTxPrms);
}

void BECtrl::srs_rx(
    const Associations<aerialsim::cidType, aerialsim::uidType> &associations,
    const matx::tensor_t<FiltersValueType, 4> &data_rx,
    const std::vector<cuphyUeSrsTxPrm_t> &ueSrsTxPrms,
    const cudaStream_t &srsRxCudaStream) {

  int nCells = associations.get_nTotalCells();
  int nSrsUes = ueSrsTxPrms.size();
  std::vector<cuphySrsCellPrms_t> srsCellPrms(nCells);
  std::vector<cuphyUeSrsPrm_t> ueSrsPrms(nSrsUes);
  std::vector<uint16_t> nUesPerCellVec(nCells, 0);
  std::vector<uint16_t> targetCell(
      nSrsUes); // currently, srs manager only support estimate UE to 1 cell;
  std::vector<uint16_t> srsUids(nSrsUes);
  std::vector<std::vector<int>> ueIdx_map(
      nCells); // [cidx][uidx within cell] -> uidx in total UE list;

  int srsPrgSize = be_config.subcarriers / be_config.subcarriers_per_prb /
                   be_config.nprb_group; // number of PRBs per PRG for SRS
  int nPrgs = be_config.subcarriers / be_config.subcarriers_per_prb /
              srsPrgSize; // number of prgs

  int ueIdx_all = 0;
  for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
    for (uint32_t ru_idx = 0; ru_idx < duRuAssoc[du_idx].size(); ru_idx++) {
      for (uint32_t ue_idx = 0;
           ue_idx < srsSchedulerApi_ptr[du_idx]
                        ->srsSchdSol.nSrsScheduledUePerCell[ru_idx];
           ue_idx++) {

        int global_uidx =
            srsSchedulerApi_ptr[du_idx]
                ->srsSchdSol
                .srsTxUe[ru_idx * srsSchedulerApi_ptr[du_idx]
                                      ->srsCellGrpPrms.nMaxActUePerCell +
                         ue_idx];
        auto uid = deploy->uids[global_uidx];

        uint16_t cell_idx_in_du =
            srsSchedulerApi_ptr[du_idx]->srsSchdSol.srsRxCell[global_uidx];
        uint16_t cell_idx_global = duRuAssoc[du_idx][cell_idx_in_du];

        targetCell[ueIdx_all] = cell_idx_global;

        nUesPerCellVec[cell_idx_global] += 1;
        ueIdx_map[cell_idx_global].push_back(ueIdx_all);

        srsUids[ueIdx_all] = uid;

        ueIdx_all += 1;
      }
    }
  }

  THROW_IF_FALSE(ueSrsTxPrms.size() == ueIdx_all);

  for (int cellIndx = 0; cellIndx < nCells; cellIndx++) {
    srsCellPrms[cellIndx].slotNum = slot % 20;
    srsCellPrms[cellIndx].frameNum = slot / 20;
    srsCellPrms[cellIndx].srsStartSym = 0;
    srsCellPrms[cellIndx].nSrsSym = 14;
    srsCellPrms[cellIndx].nRxAntSrs = be_config.gnb_panel_el();
    srsCellPrms[cellIndx].mu = 1;
  }

  uint16_t ueIdx_within_cellGrp = 0;

  // find global first and last symbol, will be used for AGC scaling
  uint8_t firstSrsSymbol = 0;
  uint8_t lastSrsSymbol = 0;

  for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
    for (int ueIdx_within_cell = 0; ueIdx_within_cell < nUesPerCellVec[cellIdx];
         ++ueIdx_within_cell) {
      auto ueIdx_in_all = ueIdx_map[cellIdx][ueIdx_within_cell];
      // cuphyUeSrsPrm_t ueSrsPrm;
      ueSrsPrms[ueIdx_within_cellGrp].cellIdx = cellIdx;
      ueSrsPrms[ueIdx_within_cellGrp].nAntPorts =
          ueSrsTxPrms[ueIdx_in_all].nAntPorts;
      ueSrsPrms[ueIdx_within_cellGrp].nSyms = ueSrsTxPrms[ueIdx_in_all].nSyms;
      ueSrsPrms[ueIdx_within_cellGrp].nRepetitions =
          ueSrsTxPrms[ueIdx_in_all].nRepetitions;
      ueSrsPrms[ueIdx_within_cellGrp].combSize =
          ueSrsTxPrms[ueIdx_in_all].combSize;
      ueSrsPrms[ueIdx_within_cellGrp].startSym =
          ueSrsTxPrms[ueIdx_in_all].startSym;
      ueSrsPrms[ueIdx_within_cellGrp].sequenceId =
          ueSrsTxPrms[ueIdx_in_all].sequenceId;
      ueSrsPrms[ueIdx_within_cellGrp].configIdx =
          ueSrsTxPrms[ueIdx_in_all].configIdx;
      ueSrsPrms[ueIdx_within_cellGrp].bandwidthIdx =
          ueSrsTxPrms[ueIdx_in_all].bandwidthIdx;
      ueSrsPrms[ueIdx_within_cellGrp].combOffset =
          ueSrsTxPrms[ueIdx_in_all].combOffset;
      ueSrsPrms[ueIdx_within_cellGrp].cyclicShift =
          ueSrsTxPrms[ueIdx_in_all].cyclicShift;
      ueSrsPrms[ueIdx_within_cellGrp].frequencyPosition =
          ueSrsTxPrms[ueIdx_in_all].frequencyPosition;
      ueSrsPrms[ueIdx_within_cellGrp].frequencyShift =
          ueSrsTxPrms[ueIdx_in_all].frequencyShift;
      ueSrsPrms[ueIdx_within_cellGrp].frequencyHopping =
          ueSrsTxPrms[ueIdx_in_all].frequencyHopping;
      ueSrsPrms[ueIdx_within_cellGrp].resourceType =
          ueSrsTxPrms[ueIdx_in_all].resourceType;
      ueSrsPrms[ueIdx_within_cellGrp].Tsrs = ueSrsTxPrms[ueIdx_in_all].Tsrs;
      ueSrsPrms[ueIdx_within_cellGrp].Toffset =
          ueSrsTxPrms[ueIdx_in_all].Toffset;
      ueSrsPrms[ueIdx_within_cellGrp].groupOrSequenceHopping =
          ueSrsTxPrms[ueIdx_in_all].groupOrSequenceHopping;
      ueSrsPrms[ueIdx_within_cellGrp].chEstBuffIdx = ueIdx_within_cellGrp;
      for (int antPortIdx = 0;
           antPortIdx < ueSrsPrms[ueIdx_within_cellGrp].nAntPorts;
           ++antPortIdx) {
        ueSrsPrms[ueIdx_within_cellGrp].srsAntPortToUeAntMap[antPortIdx] =
            antPortIdx;
      }
      ueSrsPrms[ueIdx_within_cellGrp].rnti = srsUids[ueIdx_in_all];
      ueSrsPrms[ueIdx_within_cellGrp].handle = 0; // TBD
      ueSrsPrms[ueIdx_within_cellGrp].prgSize = srsPrgSize;
      ueSrsPrms[ueIdx_within_cellGrp].usage = 2;

      firstSrsSymbol =
          std::min(firstSrsSymbol, ueSrsPrms[ueIdx_within_cellGrp].startSym);
      lastSrsSymbol = std::max(
          lastSrsSymbol,
          static_cast<uint8_t>(ueSrsPrms[ueIdx_within_cellGrp].startSym +
                               ueSrsPrms[ueIdx_within_cellGrp].nSyms));

      ueIdx_within_cellGrp += 1;
    }
  }

  // permute to col major
  auto mRxSignal2 = matx::make_tensor<aerialsim::FiltersValueType, 4>(
      {nCells, be_config.gnb_panel_el(), be_config.symbols,
       be_config.subcarriers},
      matx::MATX_ASYNC_DEVICE_MEMORY);
  (mRxSignal2 = data_rx.Permute({0, 3, 2, 1})).run(srsRxCudaStream);

  std::thread write_rx_thread;
  WriteThreadSync<UseDeviceSync> write_sync;

  if (!be_config.rx_ft_grid_dump_file.empty()) {
    std::vector<aerialsim::uidType> uids;
    std::vector<aerialsim::cidType> cids;
    for (const auto &uid : srsUids) {
      uids.push_back(static_cast<aerialsim::uidType>(uid));
    }
    for (int cidx = 0; cidx < associations.get_nTotalCells(); cidx++) {
      cids.push_back(associations.get_cid(cidx));
    }

    auto slot_type = tddPattern.getSlotType(slot);
    const auto stream = getStream();

    if (write_sync.is_device_memory()) {

      // Device memory: async GPU copy to host
      auto hdf5_payload = write_sync.prepare(mRxSignal2, srsRxCudaStream);

      // Device memory: use CUDA event for GPU copy
      write_rx_thread = std::thread([this, hdf5_payload, uids, cids, stream,
                                     slot_type,
                                     event = write_sync.get_event()]() {
        write_rx_ft_grid_to_h5(be_config.rx_ft_grid_dump_file, slot, slot_type,
                               hdf5_payload, uids, cids, stream, event);
      });
    } else {
      // Managed/host memory: use promise/future for managed to host copy
      auto hdf5_payload = write_sync.prepare(mRxSignal2);

      write_rx_thread =
          std::thread([this, &hdf5_payload, uids, cids, slot_type]() {
            write_rx_ft_grid_to_h5(be_config.rx_ft_grid_dump_file, slot,
                                   slot_type, hdf5_payload, uids, cids);
          });
    }
  }

  auto rx_slice_symbols =
      matx::slice<4>(mRxSignal2, {0, 0, firstSrsSymbol, 0},
                     {mRxSignal2.Size(0), mRxSignal2.Size(1), lastSrsSymbol,
                      mRxSignal2.Size(3)});

  // Wait for copy to complete before modifying mRxSignal2
  write_sync.wait();

  const auto scale_factor =
      srs_power_scaling(mRxSignal2, ueSrsPrms, srsRxCudaStream);

  // hold mem for cuphy tensor
  std::vector<matx::tensor_t<cuphy::type_traits<CUPHY_C_16F>::type, 3>>
      data_rx_tensor(nCells);

  // setup rx tensor for cuphy
  std::vector<cuphy::tensor_device> data_rx_tensor_cuphy(nCells);
  std::vector<cuphyTensorPrm_t> tDataRx(nCells);
  for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
    data_rx_tensor[cellIdx].Shallow(
        matx::make_tensor<cuphy::type_traits<CUPHY_C_16F>::type, 3>(
            {be_config.subcarriers, be_config.symbols,
             be_config.gnb_panel_el()},
            matx::MATX_ASYNC_DEVICE_MEMORY));

    data_rx_tensor_cuphy[cellIdx] = cuphy::tensor_device(
        data_rx_tensor[cellIdx].Data(), CUPHY_C_16F, be_config.subcarriers,
        be_config.symbols, be_config.gnb_panel_el(),
        cuphy::tensor_flags::align_tight);

    auto input_tensor = cuphy::tensor_device(
        mRxSignal2.Data() + cellIdx * mRxSignal2.Size(1) * mRxSignal2.Size(2) *
                                mRxSignal2.Size(3),
        CUPHY_C_32F, be_config.subcarriers, be_config.symbols,
        be_config.gnb_panel_el(), cuphy::tensor_flags::align_tight);

    data_rx_tensor_cuphy[cellIdx].convert(input_tensor, srsRxCudaStream);

    tDataRx[cellIdx].desc = data_rx_tensor_cuphy[cellIdx].desc().handle();
    tDataRx[cellIdx].pAddr = data_rx_tensor_cuphy[cellIdx].addr();
  }

  cudaStreamSynchronize(srsRxCudaStream);
  LOG(DEBUG) << "Started SRS channel estimate";
  const std::vector<cuphySrsChEstBuffInfo_t> &srsChEstcuPhy =
      cuphy_srs_rx_pipeline_ul_ptr->getSrsChannelEstimator()->estimate(
          tDataRx, nSrsUes, nCells,
          273 / srsPrgSize, // nPrbGrps
          0,                // startPrbGrp
          srsCellPrms, ueSrsPrms);

  cudaStreamSynchronize(srsRxCudaStream);
  LOG(DEBUG) << "Finished SRS channel estimate";

  const cuphySrsReport_t *d_pSrsReports =
      cuphy_srs_rx_pipeline_ul_ptr->getSrsChannelEstimator()->getSrsReport();

  std::vector<cuphySrsReport_t> h_srsReports(nSrsUes);
  CUDA_CHECK(cudaMemcpyAsync(h_srsReports.data(), d_pSrsReports,
                             sizeof(cuphySrsReport_t) * nSrsUes,
                             cudaMemcpyDeviceToHost, srsRxCudaStream));

  cudaStreamSynchronize(srsRxCudaStream);


  // wrap estimated channels into Channels and EstimatedChannels abstraction.
  using ChannelsType =
      Channels<ChannelsValueType, uidType, cidType, CfrType::BE>;
  typename ChannelsType::UserIndexDictType user_idx_map;
  typename ChannelsType::MatXDictType data;
  std::unordered_map<cidType, typename ChannelsType::index_type> cidx_map;
  for (int cellIdx = 0; cellIdx < nCells; cellIdx++) {
    // if a cell has no ues associated with it, we do not insert it in the maps
    if (nUesPerCellVec[cellIdx] > 0) {
      auto cid = deploy->cids[cellIdx];

      data.emplace(cid, matx::make_tensor<aerialsim::FiltersValueType, 5>(
                            {nUesPerCellVec[cellIdx], 1 /*symbol number*/,
                             be_config.subcarriers, be_config.ue_panel_el(),
                             be_config.gnb_panel_el()},
                            matx::MATX_ASYNC_DEVICE_MEMORY));

      cidx_map.emplace(cid, cellIdx);
      user_idx_map.emplace(cid, std::unordered_map<uidType, py::ssize_t>());
    }
  }
  LOG(INFO) << "=====================  SRS results (batch " << batch
            << ", slot " << slot << ")  ==========================";
  for (int ueIdx = 0; ueIdx < nSrsUes; ++ueIdx) {
    auto cidx = targetCell[ueIdx];
    auto cid = deploy->cids[cidx];
    auto uid = srsUids[ueIdx];
    auto global_uidx = deploy->get_uidx(uid);
    auto combSize = ueSrsPrms[ueIdx].combSize;

    int ueIdx_within_cell = user_idx_map[cid].size();

    int num_dims;
    int dims[3];
    CUPHY_CHECK(cuphyGetTensorDescriptor(srsChEstcuPhy[ueIdx].tChEstBuffer.desc,
                                         3, nullptr, &num_dims, dims, nullptr));

    // dimension should be 3. num Prb X num gNB Ant X num UE Ant
    THROW_IF_FALSE(num_dims == 3);
    THROW_IF_FALSE(dims[1] == be_config.gnb_panel_el());
    THROW_IF_FALSE(dims[2] == be_config.ue_panel_el());

    auto tSrsChEst = matx::make_tensor<aerialsim::FiltersValueType, 3>(
        static_cast<aerialsim::FiltersValueType *>(
            srsChEstcuPhy[ueIdx].tChEstBuffer.pAddr),
        {dims[2], dims[1], dims[0]});
    auto tSrsChEst2 = matx::make_tensor<aerialsim::FiltersValueType, 3>(
        {dims[0], dims[2], dims[1]}, matx::MATX_ASYNC_DEVICE_MEMORY);

    // permute to row major, then permute to num Prb X num UE Ant X num gNB Ant,
    // and remove UE power
    auto actualSrsScNumOfTheUe =
        272 * (be_config.subcarriers_per_prb / combSize);
    auto ue_power =
        std::pow(10.f, (be_config.get_ue_power_by_uid(uid) - 30) / 10.f);
    auto remove_ue_power_factor =
        std::sqrt(ue_power / actualSrsScNumOfTheUe / be_config.ue_panel_el());
    (tSrsChEst2 = tSrsChEst.Permute({2, 0, 1}) / remove_ue_power_factor /
                  scale_factor.at(uid))
        .run(srsRxCudaStream);

    // cudaStreamSynchronize(srsRxCudaStream);
    // matx::io::write_mat(tSrsChEst2, "tSrsChEst2_" + std::to_string(ueIdx) +
    // ".mat", "data");

    // broadcast results to subcarrier level (cuPHY to provide subcarrier level
    // results)
    int totalSrsScNum = nPrgs * srsPrgSize * be_config.subcarriers_per_prb;
    auto uid_channel =
        matx::slice<3>(data[cid], {ueIdx_within_cell, 0, 0, 0, 0},
                       {matx::matxDropDim, matx::matxDropDim, totalSrsScNum,
                        matx::matxEnd, matx::matxEnd});
    auto uid_channel_prbg_view = uid_channel.View(
        {static_cast<matx::index_t>(nPrgs), // prbg number
         static_cast<matx::index_t>(
             srsPrgSize *
             be_config.subcarriers_per_prb), // subcarriers per prbg
         uid_channel.Size(1), uid_channel.Size(2)});
    (uid_channel_prbg_view = matx::clone<4>(
         tSrsChEst2, {matx::matxKeepDim, uid_channel_prbg_view.Size(1),
                      matx::matxKeepDim, matx::matxKeepDim}))
        .run(srsRxCudaStream);

    cudaStreamSynchronize(srsRxCudaStream);

    // Handle edge cases for SRS channel estimation
    // 1. extend last prbs when prgSize * nPrbGrps * 12 < subcarriers
    // 2. overwrite prb 272 with last sc of prb 271 when prgSize = 1
    // as SRS does not estimate last prb (returns zeros)
    handle_srs_channel_edge_cases(data[cid], tSrsChEst2, ueIdx_within_cell,
                                  totalSrsScNum, srsPrgSize,
                                  be_config.subcarriers, srsRxCudaStream);

    cudaStreamSynchronize(srsRxCudaStream);

    user_idx_map[cid].emplace(uid, ueIdx_within_cell);
    srsWbSnr(global_uidx) = h_srsReports[ueIdx].widebandSnr;

    LOG(INFO) << "srsUeIdx: " << ueIdx
              << ", ue id: " << uids_be_ui_mapping[srsUids[ueIdx]]
              << ", nPrbGrps: " << dims[0]
              << ", widebandSnr = " << h_srsReports[ueIdx].widebandSnr << " dB";
  }
  LOG(INFO) << "=============================================================="
               "=========";

  if (be_config.beamformers_CSI == Config::CSI_enum::SRS ||
      be_config.MAC_CSI == Config::CSI_enum::SRS) {
    bool downsample_dl = true;
    bool downsample_ul = true;
    auto estChan = ChannelsType(be_config, data, user_idx_map, downsample_dl,
                                downsample_ul);
    estimatedChannels.insert_new_channels(slot, estChan);
  }

  if (write_rx_thread.joinable()) {
    write_rx_thread.join();
  }
}

/*BECtrl::schedule - this functions performs PRB allocation, MCS selection,
Layer selection and channel emulation parameters description - cfr - tensor for
CFR memory for the UEs selected for scheduling in this slot selectedRxList - EM
Solver places the CFR memory in increasing order of rx indices or UEs selected
for scheduling in this slot. This list contains the sorted list of rx_indices.
Use this list to read the CFR memory flag - true = doppler mode / false = hold
mode Hold mode - FE provides 1 symbol CFR samples and BE has to extrapolate 1
symbol to 14 symbols for channel emulation Doppler mode - FE provides 14 symbols
CFR samples and BE can consume it as is*/
std::vector<std::vector<uint32_t>> BECtrl::schedule(
    std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> &cfr,
    const std::vector<std::vector<uint32_t>> &candidateUeList, bool is_14_sym) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  auto region = DeviceRegion();

  std::vector<aerialsim::uidType> singleUeList;
  singleUeList.insert(singleUeList.end(), candidateUeList[0].begin(),
                      candidateUeList[0].end());
#ifdef DEBUG_BE
  printf("\nschedule : makeChannels UE list: ");
  for (uint32_t i = 0; i < singleUeList.size(); i++)
    printf("%d ", singleUeList[i]);
#endif

  if (be_config.MAC_CSI == Config::CSI_enum::CFR) {
    THROW_IF_FALSE(cfr.size() == cids.size());
  } else if (be_config.MAC_CSI == Config::CSI_enum::SRS) {
    THROW_IF_FALSE(cfr.size() == 0);
  } else {
    THROW_AERIAL_SIM_EXCEPTION("Invalid MAC CSI type");
  }

  Channels<aerialsim::ChannelsValueType, int, int, aerialsim::CfrType::BE>
      channels_srs;
  Channels<aerialsim::ChannelsValueType, int, int, aerialsim::CfrType::BE>
      channels_cfr;

  /*Input parameter flag is_14_sym is used as : true = doppler mode / false =
  hold mode Hold mode - FE provides 1 symbol CFR samples and BE has to
  extrapolate 1 symbol to 14 symbols for channel emulation Doppler mode - FE
  provides 14 symbols CFR samples and BE can consume it as is */
  bool is_DL = tddPattern.getSlotType(slot) == DL;
  bool is_UL = tddPattern.getSlotType(slot) == UL;

  // channels for BE (subcarriers)
  if (is_DL ||
      (is_UL &&
       tddPattern.is_PUSCH_slot(
           slot))) { // BE channels for BF and cuMAC only needed in PxSCH slots
    if (be_config.MAC_CSI == Config::CSI_enum::SRS) {
      // use the channel from estimated channel pool
      channels_srs = estimatedChannels.get_latest_channels(
          be_config, *cellAssociation, singleUeList, nullptr /*stream*/);
    }
    if (be_config.MAC_CSI == Config::CSI_enum::CFR) {
      // use channel from true CFR
      Channels<aerialsim::ChannelsValueType, int, int, aerialsim::CfrType::FE>
          channels_fe;

      if (is_14_sym) {

        THROW_IF_FALSE(cfr[0].Size(1) == 14);
        MATX_NVTX_START("BECtrl::schedule - doppler", matx::MATX_NVTX_LOG_USER);
        // channels from FE (fft_size)
        channels_fe = aerialsim::makeChannels<aerialsim::ChannelsValueType, int,
                                              int, 14, 14>(
            cfr, be_config, singleUeList, cids, stream);
      } else {

        THROW_IF_FALSE(cfr[0].Size(1) == 1);
        MATX_NVTX_START("BECtrl::schedule - hold", matx::MATX_NVTX_LOG_USER);
        // channels from FE (fft_size)
        channels_fe = aerialsim::makeChannels<aerialsim::ChannelsValueType, int,
                                              int, 1, 1>(
            cfr, be_config, singleUeList, cids, stream);
      }

      channels_cfr = aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                         aerialsim::CfrType::BE>(
          channels_fe, is_DL, is_UL, stream);
    }
  }

  const auto &mac_channels = (be_config.MAC_CSI == Config::CSI_enum::SRS)
                                 ? channels_srs
                                 : channels_cfr;

  aerialsim::Schedule<int> schedule(*cellAssociation,
                                    stream); // hold output in asim abstraction

  aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                    aerialsim::LayersValueType>
      layers(be_config, cids, numUe, stream);
  aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                   aerialsim::PortsValueType>
      ports(be_config, cids, numUe, stream);
#ifdef MATX_NVTX_FLAGS
  auto debug = std::make_unique<NvtxEvent>("", "debug", MATX_NVTX_LOG_USER);
#endif
  aerialsim::Mcss<int, aerialsim::McssValueType> mcs(be_config,
                                                     *cellAssociation, stream);
#ifdef MATX_NVTX_FLAGS
  debug.reset();
#endif
  layers.update_users_map_and_reset_data(*cellAssociation, stream);
  ports.update_users_map_and_reset_data(*cellAssociation, stream);
  cudaStreamSynchronize(stream);

  if (tddPattern.getSlotType(slot) == DL) {
    for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
      schedule_dl(candidateUeList, du_idx, schedule, mcs, layers, ports,
                  mac_channels);
    }

    // layers.print();
    // ports.print();
    if (be_config.dl_harq_enabled) {
      resetFailedHarqStatus();
    }
  } else if (tddPattern.is_PUSCH_slot(slot)) {
    for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
      schedule_ul(candidateUeList, du_idx, schedule, mcs, layers, ports,
                  mac_channels);
    }

    // layers.print();
    // ports.print();

    if (be_config.ul_harq_enabled) {
      resetFailedHarqStatusUl();
    }
  } else if (tddPattern.is_SRS_slot(slot)) {
    // srs scheduling happened in ue selection. Nothing need to be done here.
    // Will return srsUeListForEM same as candidateUeList later
  } else {
    LOG(ERROR) << "Slot type not recognized.";
  }

  // store the schedule solution for the slot
  schedule_solution = {
      std::make_unique<aerialsim::Schedule<int>>(std::move(schedule)),
      std::make_unique<aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                                         aerialsim::LayersValueType>>(
          std::move(layers)),
      std::make_unique<aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                                        aerialsim::PortsValueType>>(
          std::move(ports)),
      std::make_unique<aerialsim::Mcss<int, aerialsim::McssValueType>>(
          std::move(mcs))};

  // to return the scheduled UEs
  std::vector<uint32_t> scheduledUeList;
  for (uint32_t uidx_global = 0;
       uidx_global < cellAssociation->get_nTotalUsers(); uidx_global++) {

    int uid = deploy->uids[uidx_global];

    if (cellAssociation->get_parent_cid_by_uid(uid) != -1 &&
        (*schedule_solution.schedule)[uid](0) >= 0) {
      scheduledUeList.push_back(uidx_global);
    }
  }

  if (is_DL || (is_UL && tddPattern.is_PUSCH_slot(slot))) {
    // wrap the scheduled UEs for EM (for all cells)
    std::vector<std::vector<uint32_t>> scheduledUeListForEM(numRu);
    for (uint32_t cidx = 0; cidx < scheduledUeListForEM.size(); cidx++) {
      scheduledUeListForEM[cidx] = scheduledUeList;
    }

    return scheduledUeListForEM;

  } else if (tddPattern.is_SRS_slot(slot)) {
    // wrap the SRS UEs for EM (for all cells)
    std::vector<std::vector<uint32_t>> srsUeListForEM(numRu);
    for (uint32_t cidx = 0; cidx < srsUeListForEM.size(); cidx++) {
      srsUeListForEM[cidx].insert(srsUeListForEM[cidx].end(),
                                  singleUeList.begin(), singleUeList.end());
    }

    return srsUeListForEM;
  }

  return {};
}

void BECtrl::runPhyAndChanEmu(
    std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> &cfr,
    const std::vector<std::vector<uint32_t>> &scheduledUeList) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  auto region = DeviceRegion();

  //  ----------- to do: make this part a function? ------------
  Channels<aerialsim::ChannelsValueType, int, int, aerialsim::CfrType::BE>
      channels_srs;
  Channels<aerialsim::ChannelsValueType, int, int, aerialsim::CfrType::BE>
      channels_cfr;
  Channels<aerialsim::ChannelsValueType, int, int, aerialsim::CfrType::FE>
      channels_fe;

  std::vector<aerialsim::uidType> singleUeList;
  singleUeList.insert(singleUeList.end(), scheduledUeList[0].begin(),
                      scheduledUeList[0].end());

  const bool is_14_sym = cfr[0].Size(1) == 14;
  if (is_14_sym) {

    THROW_IF_FALSE(cfr[0].Size(1) == 14);
    MATX_NVTX_START("BECtrl::schedule - doppler", matx::MATX_NVTX_LOG_USER);
    // channels from FE (fft_size)
    channels_fe =
        aerialsim::makeChannels<aerialsim::ChannelsValueType, int, int, 14, 14>(
            cfr, be_config, singleUeList, cids, stream);
  } else {

    THROW_IF_FALSE(cfr[0].Size(1) == 1);
    MATX_NVTX_START("BECtrl::schedule - hold", matx::MATX_NVTX_LOG_USER);
    // channels from FE (fft_size)
    channels_fe =
        aerialsim::makeChannels<aerialsim::ChannelsValueType, int, int, 1, 1>(
            cfr, be_config, singleUeList, cids, stream);
  }

  /*Input parameter flag is_14_sym is used as : true = doppler mode / false =
  hold mode Hold mode - FE provides 1 symbol CFR samples and BE has to
  extrapolate 1 symbol to 14 symbols for channel emulation Doppler mode - FE
  provides 14 symbols CFR samples and BE can consume it as is */
  bool is_DL = tddPattern.getSlotType(slot) == DL;
  bool is_UL = tddPattern.getSlotType(slot) == UL;

  // channels for BE (subcarriers)
  if (is_DL ||
      (is_UL &&
       tddPattern.is_PUSCH_slot(
           slot))) { // BE channels for BF and cuMAC only needed in PxSCH slots
    if (be_config.beamformers_CSI == Config::CSI_enum::SRS) {
      // use the channel from estimated channel pool
      channels_srs = estimatedChannels.get_latest_channels(
          be_config, *cellAssociation, singleUeList, nullptr /*stream*/);
    }
    if (be_config.beamformers_CSI == Config::CSI_enum::CFR) {

      channels_cfr = aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                         aerialsim::CfrType::BE>(
          channels_fe, is_DL, is_UL, stream);
    }
  }

  const auto &bf_channels = (be_config.beamformers_CSI == Config::CSI_enum::SRS)
                                ? channels_srs
                                : channels_cfr;
  // ------------------------------------------------------------

  auto &schedule = *schedule_solution.schedule;
  auto &layers = *schedule_solution.layers;
  auto &ports = *schedule_solution.ports;
  auto &mcs = *schedule_solution.mcss;

  uint16_t nPrbsPerGrp = be_config.subcarriers / be_config.subcarriers_per_prb /
                         be_config.nprb_group;

  if (tddPattern.getSlotType(slot) == DL) {

    channelEmulation(schedule, mcs, layers, ports, bf_channels, channels_fe);

    if (be_config.dl_harq_enabled) {
      // update allocSol, mcsSelSol, lyerSelSol of failed HARQ UEs
      // updateFailedHarqSolParams(cuMacSetupInfo,cumacPrbAllocApi,
      // cumacLayerSelApi, cumacMcsApi);
      for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
        coordinatedCellGrps[0] = duRuAssoc[du_idx];
        PreliminaryBeamformers<aerialsim::ChannelsValueType,
                               aerialsim::Associations<cidType, uidType>>
            preBeamformers;

        aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                            aerialsim::CfrType::BE>
            null_channels;
        cumacScheduler::cuMacSetupInfo_t cuMacSetupInfo = {
            schedulerMode, *cellAssociation, *deploy, null_channels,
            preBeamformers, ueTputInfo, nPrbsPerGrp,
            coordinatedCellGrps, // e.g.,  coordinatedCellGrps[0] = [3,4,5] ->
                                 // cells 3,4,5 are coordinated
            selectedUeList, // first/second round UE selection for each cell.
                            // selectedUes[global_cidx] = list of global_uidx
            1,              //  DL: 1, UL: 0
            failedHarqStatusMap, tbErrLast_guidx,
            stream // cudaStream_t strm;
        };

        // update allocSol, mcsSelSol, lyerSelSol of failed HARQ UEs
        updateFailedHarqSolParams(cuMacSetupInfo, allAPIsDl_ptr[du_idx],
                                  crcFailedUeList);
      }
    }
  } else if (tddPattern.is_PUSCH_slot(slot)) {

    channelEmulationPyUl(schedule, mcs, layers, ports, bf_channels,
                         channels_fe);

    if (be_config.ul_harq_enabled) {
      for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
        coordinatedCellGrps[0] = duRuAssoc[du_idx];
        PreliminaryBeamformers<aerialsim::ChannelsValueType,
                               aerialsim::Associations<cidType, uidType>>
            preBeamformers;
        aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                            aerialsim::CfrType::BE>
            null_channels;
        cumacScheduler::cuMacSetupInfo_t cuMacSetupInfo = {
            schedulerMode, *cellAssociation, *deploy, null_channels,
            preBeamformers, ueTputInfo, nPrbsPerGrp,
            coordinatedCellGrps, // e.g.,  coordinatedCellGrps[0] = [3,4,5] ->
                                 // cells 3,4,5 are coordinated
            selectedUeList, // first/second round UE selection for each cell.
                            // selectedUes[global_cidx] = list of global_uidx
            0,              //  DL: 1, UL: 0
            failedHarqStatusMapUl, tbErrLastUl_guidx,
            stream // cudaStream_t strm;
        };

        // update allocSol, mcsSelSol, lyerSelSol of failed HARQ UEs
        updateFailedHarqSolParams(cuMacSetupInfo, allAPIsUl_ptr[du_idx],
                                  crcFailedUeListUl);
      }
    }
  } else if (tddPattern.is_SRS_slot(
                 slot)) { // TODO: may break up channelEmulationPyUl and combine
                          // with S

    // for (auto & [cid, chn] : channels_fe.data){
    //     matx::io::write_mat(chn, "channels_fe" + std::to_string(cid) +
    //     ".mat", "data");
    // }

    auto [uid_fd_signal, ueSrsTxPrms] = gen_srs_tx_tf();

    Filters<cidType> filters(be_config, channels_fe, cids, be_config.fft_size,
                             stream);
    auto rx_fd_signal_all = prepare_ul(be_config, *cellAssociation, schedule,
                                       filters, uid_fd_signal,
                                       be_config.fft_size, // fs,
                                       seed_.gen(),        // seed
                                       true,               // bool td_channel,
                                       false,              // bool is_disable,
                                       false,              // bool disableNoise
                                       stream);

    srs_rx(*cellAssociation, rx_fd_signal_all, ueSrsTxPrms,
           cuphy_srs_rx_pipeline_stream); // stream
  } else {
    LOG(ERROR) << "Slot type not recognized.";
  }

  estimatedChannels.remove_outdated_channels(slot);
  // reset SRS WB SNR for UEs that no longer have estimated channels
  // to revisit when having genie SRS
  if (be_config.beamformers_CSI == Config::CSI_enum::SRS ||
      be_config.MAC_CSI == Config::CSI_enum::SRS) {
    for (int ueIdx = 0; ueIdx < cellAssociation->assoc_.nTotalAssociatedUsers;
         ueIdx++) {
      auto uid = cellAssociation->get_uid(ueIdx);
      auto uidx_global = deploy->get_uidx(uid);
      auto parent_cid = cellAssociation->get_parent_cid_by_uid(uid);
      if (!estimatedChannels.has_channels(parent_cid, uid)) {
        srsWbSnr(uidx_global) = SRS_WB_SNR_INIT;
      }
    }
  }
}

// calling SRS manager, results are scheduled UEs and their configurations,
// stored in srsSchedulerApi_ptr
void BECtrl::srs_manager(
    const Associations<aerialsim::cidType, aerialsim::uidType> &associations) {

  for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
    uint16_t nMaxActUePerCell = 0;
    for (uint32_t ru_idx = 0; ru_idx < duRuAssoc[du_idx].size(); ru_idx++) {
      uint32_t nUes = cellAssociation->get_nusers_cidx(ru_idx);
      nMaxActUePerCell = nMaxActUePerCell > nUes ? nMaxActUePerCell : nUes;
    }
    cumacSrsScheduler::srsSchedulerSetupInfo_t srsSchdSetupInfo = {
        .associations = associations,
        .nMaxActUePerCell = nMaxActUePerCell,
        .coordinatedCells = duRuAssoc[du_idx],
        .cumacAllApis = allAPIsDl_ptr[du_idx].get(),
        .strm = nullptr};
    srsScheduler_ptr[du_idx]->Setup(srsSchdSetupInfo);

    cumacSrsScheduler::srsSchedulerRunInfo_t srsSchdRunInfo = {.strm = nullptr};

    srsScheduler_ptr[du_idx]->Run(srsSchdRunInfo);
  }
}

void BECtrl::schedule_dl(
    const std::vector<std::vector<uint32_t>> &selectedRxList,
    const uint32_t du_idx, Schedule<int> &schedule,
    Mcss<int, McssValueType> &mcss,
    Layers<cidType, uidType, LayersValueType> &layers,
    Ports<aerialsim::cidType, aerialsim::uidType, aerialsim::PortsValueType>
        &ports,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels) {

  /* EM Solver returns a sorted list of selected RX indices / UE indices and the
  CFRs are placed in memory in the order of UEs/RX indices present in this
  sorted list. BE needs CFRs for the selected UEs from all gNB/TX. As such each
  element in the array selected_tx_indices*/
  MATX_NVTX_START("BECtrl::schedule_dl", matx::MATX_NVTX_LOG_USER);
  std::vector<uidType> singleUeList;
  singleUeList.insert(singleUeList.end(), selectedRxList[0].begin(),
                      selectedRxList[0].end());

  PreliminaryBeamformers<aerialsim::ChannelsValueType,
                         aerialsim::Associations<cidType, uidType>>
      preBeamformers(be_config, *cellAssociation, channels, singleUeList,
                     be_config.nprb_group, true /*is_DL*/, stream);

  cudaStreamSynchronize(stream);

  coordinatedCellGrps[0].clear();
  coordinatedCellGrps[0] = duRuAssoc[du_idx];

#ifdef MATX_NVTX_FLAGS
  auto nvtx_cumac_dl =
      std::make_unique<NvtxEvent>("", "cumac_dl", MATX_NVTX_LOG_USER);
#endif

#ifdef DEBUG_BE
  for (uint32_t i = 0; i < numRu; i++) {
    printf("\nschedule : Cell-%d selectedUeList =", i);
    for (uint32_t j = 0; j < selectedUeList[i].size(); j++)
      printf(" %d", selectedUeList[i][j]);
  }
#endif
  uint16_t nPrbsPerGrp = be_config.subcarriers / be_config.subcarriers_per_prb /
                         be_config.nprb_group;
  cumacScheduler::cuMacSetupInfo_t cuMacSetupInfo = {schedulerMode,
                                                     *cellAssociation,
                                                     *deploy,
                                                     channels,
                                                     preBeamformers,
                                                     ueTputInfo,
                                                     nPrbsPerGrp,
                                                     coordinatedCellGrps,
                                                     selectedUeList,
                                                     1,
                                                     failedHarqStatusMap,
                                                     tbErrLast_guidx,
                                                     stream};

  cumacScheduler::cuMacRunInfo_t cuMacRunInfo = {
      schedulerMode, *cellAssociation, *deploy, nPrbsPerGrp,
      stream // cudaStream_t strm;
  };

  if (be_config.dl_harq_enabled) {
    // Reset HARQ memorized cumac data
    allAPIsDl_ptr[du_idx]->resetCumacULHarqData(cuMacSetupInfo);
  }

  // setup phase2 and run remaining modules
  allAPIsDl_ptr[du_idx]->setup_phase2(be_config, cuMacSetupInfo);
  cudaStreamSynchronize(cuMacSetupInfo.strm);

  if (massiveMimoMode()) {
    // cumac UE grouping, returns prb allocation and layer selection
    ueGrpDl_ptr[du_idx]->Setup(cuMacSetupInfo, (*ueGrpApiDl_ptr[du_idx]));
    ueGrpDl_ptr[du_idx]->Run(cuMacRunInfo, (*ueGrpApiDl_ptr[du_idx]));

    if (asim_constants::enable_cumac_bf) {
      allAPIsDl_ptr[du_idx]->mcBeamform[du_idx]->setup(
          allAPIsDl_ptr[du_idx]->cellGrpUeStatusGpu[0],
          allAPIsDl_ptr[du_idx]->schdSolGpu[0],
          allAPIsDl_ptr[du_idx]->cellGrpPrmsGpu[0], cuMacSetupInfo.strm);
      CUDA_CHECK_LAST_ERROR();

      allAPIsDl_ptr[du_idx]->mcBeamform[du_idx]->run(cuMacRunInfo.strm);
      CUDA_CHECK_LAST_ERROR();
    }
  } else {
    // PRB allocation
    prbAllocDl_ptr[du_idx]->Setup(cuMacSetupInfo);
    prbAllocDl_ptr[du_idx]->Run(schedule, cuMacRunInfo);

    // Layer selection
    layerSelDl_ptr[du_idx]->Setup(cuMacSetupInfo, (*layersApiDl_ptr[du_idx]),
                                  schedule);
    layerSelDl_ptr[du_idx]->Run(cuMacRunInfo, (*layersApiDl_ptr[du_idx]));
  }

  // convert results from cuMac to aodt abstractions
  prbAllocAdapter(schedule, *allAPIsDl_ptr[du_idx], be_config, *cellAssociation,
                  *deploy);

  cudaDeviceSynchronize();
#ifdef DEBUG_BE_DETAIL
// printf("\nLayers and ports: \n");
// layers.print(); // add some assertion?
// ports.print();
#endif

  if (be_config.MCS_MODE == Config::link_adaptation_mode::OLLA) {
    uint8_t lbMcs = 0;
    uint8_t ubMcs = 27;
    cumacMcsDl_ptr[du_idx]->Setup(cuMacSetupInfo, (*mcsApiDl_ptr[du_idx]),
                                  schedule, layers, lbMcs, ubMcs);
    cumacMcsDl_ptr[du_idx]->Run(cuMacRunInfo, (*mcsApiDl_ptr[du_idx]));

    cudaDeviceSynchronize();
  } else {
    THROW_AERIAL_SIM_EXCEPTION("MCS mode error: must be OLLA.");
  }

  // layer adapter needs to be called after MCS module as it may change layers
  layersAdapter(layers, ports, schedule, *allAPIsDl_ptr[du_idx], be_config,
                *cellAssociation, *deploy, cuMacSetupInfo.in_DL);
  cumacScheduler::mcsAdapter(mcss, schedule, *allAPIsDl_ptr[du_idx], be_config,
                             *cellAssociation, *deploy);

  // display integrated L2 results for debugging before full slot finished
  // cumacScheduler::display_mac_results(slot, *cellAssociation, schedule,
  // layers,
  //                                     ports, mcss);

#ifdef MATX_NVTX_FLAGS
  nvtx_cumac_dl.reset();
#endif
}

// Update throughput for UEs that were not scheduled in this slot
void BECtrl::updateUeThroughput(std::vector<bool> &crc_success_ue_list) {
#ifdef DEBUG_BE_DETAIL
  printf("\nUpdated avg throughput:");
#endif

  for (uint32_t global_ue_idx = 0; global_ue_idx < numUe; global_ue_idx++) {
    // if(crc_success_ue_list.end() == std::find(crc_success_ue_list.begin(),
    // crc_success_ue_list.end(), global_ue_idx)) {
    if (crc_success_ue_list.at(global_ue_idx) == 0) {
      ueTputInfo[global_ue_idx].update_dl_tput(
          0, tddPattern.get_slot_duration(be_config.scs));
      LOG(VERBOSE) << "UE-" << global_ue_idx
                   << " avgTput:" << ueTputInfo[global_ue_idx].dlAvgTput;
    }
  }
}

void BECtrl::channelEmulation(
    const Schedule<int> &schedule_, const Mcss<int, McssValueType> &mcss_,
    const Layers<cidType, uidType, LayersValueType> &layers_,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports_,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels_be,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::FE> &channels_fe) {

  MATX_NVTX_START("BECtrl::channelEmulation", matx::MATX_NVTX_LOG_USER);
  cudaStreamSynchronize(prepareDL->streams_[0]);

  Associations<cidType, uidType> updated_associations(*cellAssociation,
                                                      schedule_, stream);
  aerialsim::Prbs<aerialsim::cidType, int> prbs =
      makePrbs(be_config, updated_associations, schedule_, stream);

  auto mPrbTensor = make_tensor<int, 3>(
      {static_cast<int>(updated_associations.get_nTotalCells()),
       be_config.subcarriers / SUBCARRIERS_PER_PRB,
       be_config.dl_max_ue_per_prb});
  (mPrbTensor = -1).run(prepareDL->streams_[0]);
  cudaStreamSynchronize(prepareDL->streams_[0]);

  int nUsersPreviousCells = 0;
  for (int c = 0; c < updated_associations.get_nTotalCells(); c++) {
    for (int k_prb = 0; k_prb < subcarriers / SUBCARRIERS_PER_PRB; k_prb++) {
      int u_in_prb = 0;
      for (int u_in_c = 0; u_in_c < updated_associations.uidx_in_cidx[c].size();
           u_in_c++) {
        int uidx = nUsersPreviousCells + u_in_c;
        int uid = updated_associations.get_uid(uidx);
        if (schedule_.data(uidx, 0) >= 0 && k_prb >= schedule_.data(uidx, 0) &&
            k_prb < schedule_.data(uidx, 1)) {
          mPrbTensor(c, k_prb, u_in_prb) = uid;
          u_in_prb++;
        }
      }
    }
    nUsersPreviousCells += updated_associations.uidx_in_cidx[c].size();
  }

  auto mSchedule_for_layers = matx::make_tensor<int, 2>(
      {static_cast<int>(updated_associations.get_nTotalUsers()), 2});
  auto mNUsersInPrb = make_tensor<uint32_t, 1>(
      {static_cast<int>(updated_associations.get_nTotalUsers())});
  auto mChCidUidx_for_layers = matx::make_tensor<int, 2>(
      {static_cast<int>(updated_associations.get_nTotalUsers()), 2});
  auto mUidxInTotal2UidxInActive = matx::make_tensor<int, 1>(
      {static_cast<int>(updated_associations.get_nTotalUsers())});
  int total_scheduled_prbs = 0;
  int uidx_for_layers = 0;

  for (int uidx = 0; uidx < updated_associations.get_nTotalUsers(); uidx++) {
    int cid = updated_associations.assoc_.parentCidPerUser(uidx);
    int cidx = updated_associations.assoc_.parentCidxPerUser(uidx);

    if (updated_associations.assoc_.activeIndicator(uidx)) {
      int uid = updated_associations.get_uid(uidx);

      mChCidUidx_for_layers(uidx_for_layers, 0) = cidx;
      mChCidUidx_for_layers(uidx_for_layers, 1) =
          channels_be.user_idx_map.at(cid).at(uid);

      mUidxInTotal2UidxInActive(uidx) = uidx_for_layers;

      total_scheduled_prbs += schedule_[uid](1) - schedule_[uid](0);

      mSchedule_for_layers(uidx_for_layers, 0) = schedule_[uid](0);
      mSchedule_for_layers(uidx_for_layers, 1) = schedule_[uid](1);

      int nPrb = 0;
      for (int i = 0; i < be_config.dl_max_ue_per_prb; i++) {
        if (mPrbTensor(cidx, schedule_[uid](0), i) >= 0) {
          nPrb++;
        }
      }
      mNUsersInPrb(uidx_for_layers) = nPrb;
      uidx_for_layers++;
    } else {
      mUidxInTotal2UidxInActive(uidx) = -1;
    }
  }

  // aerialsim::Beamformers<aerialsim::BeamformersValueType,
  // aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>,gNB>
  // beamformers_(be_config, updated_associations);
  prepareDL->beamformers_.clear();
  prepareDL->beamformers_.emplace_back(be_config, updated_associations, stream);

  // cumac beamforming
  if (asim_constants::enable_cumac_bf && be_config.gnb_panel_el() == 64) {
    (prepareDL->beamformers_[0].data() = 0).run(stream);
    for (uint32_t du_idx = 0; du_idx < numDu; du_idx++) {
      beamformerAdapter(prepareDL->beamformers_[0], ports_, schedule_,
                        *allAPIsDl_ptr[du_idx], be_config, updated_associations,
                        *deploy, stream);
    }
    CUDA_CHECK_LAST_ERROR();

  } else { // aodt beamforming

#ifdef MATX_NVTX_FLAGS
    auto nvtx_bmdl =
        std::make_unique<matx::NvtxEvent>("", "bmdl", MATX_NVTX_LOG_USER);
#endif
    // bmdl
    prepareDL->bmdl.setup(layers_, ports_, channels_be, mChCidUidx_for_layers,
                          mPrbTensor, updated_associations, bf_type);

    if (bf_type == ASIM_BF_SVD) {
      std::string svd_algo = "SVDBPI";
      uint32_t svd_iterations = 25;
      // aerialsim::Beamformers<aerialsim::BeamformersValueType,
      // aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, UE>
      // beamformersUe_(be_config, updated_associations);
      prepareDL->beamformersUe_.clear();
      prepareDL->beamformersUe_.emplace_back(be_config, updated_associations);

      prepareDL->bmdl.runSVD(updated_associations, prepareDL->beamformers_[0],
                             prepareDL->beamformersUe_[0],
                             be_config.get_gnb_power(), svd_algo,
                             svd_iterations);
    } else if (bf_type == ASIM_BF_ZF) {
      float noise_var_dbm = -174 + 10 * log10(be_config.bw) + be_config.gnb_nf;
      float noise_pwr_mw_sc =
          pow(10, noise_var_dbm / 10) / be_config.subcarriers;
      float rho = noise_pwr_mw_sc;
      uint16_t nPrbsPerGrp = be_config.subcarriers /
                             be_config.subcarriers_per_prb /
                             be_config.nprb_group;

      if (be_config.bf_grp_level == Config::bf_group_level_enum::SC) {
        aerialsim::BeamformingScLevelGroups<
            aerialsim::cidType,
            Associations<aerialsim::cidType, aerialsim::uidType>>
            beamgroups(be_config, updated_associations);
        prepareDL->bmdl.runZF(be_config, updated_associations, beamgroups, rho,
                              bfPwrAllc_t::WATER_FILLING,
                              prepareDL->beamformers_[0]);
      } else if (be_config.bf_grp_level == Config::bf_group_level_enum::PRBG) {
        aerialsim::BeamformingPrbgLevelGroups<
            aerialsim::cidType,
            Associations<aerialsim::cidType, aerialsim::uidType>>
            beamgroups(be_config, updated_associations, nPrbsPerGrp);
        prepareDL->bmdl.runZF(be_config, updated_associations, beamgroups, rho,
                              bfPwrAllc_t::WATER_FILLING,
                              prepareDL->beamformers_[0]);
      } else if (be_config.bf_grp_level == Config::bf_group_level_enum::UEG) {
        aerialsim::BeamformingUegLevelGroups<
            aerialsim::cidType,
            Associations<aerialsim::cidType, aerialsim::uidType>>
            beamgroups(be_config, updated_associations, schedule_);
        prepareDL->bmdl.runZF(be_config, updated_associations, beamgroups, rho,
                              bfPwrAllc_t::WATER_FILLING,
                              prepareDL->beamformers_[0]);
      } else {
        THROW_AERIAL_SIM_EXCEPTION("bf_grp_level not supported!");
      }

    } else if (bf_type == ASIM_BF_NO_PREC) {

      prepareDL->bmdl.runNoPrec(be_config, updated_associations,
                                prepareDL->beamformers_[0], prbs, layers_);
    } else {
      THROW_AERIAL_SIM_EXCEPTION("Beamforming type not supported!");
    }
#ifdef MATX_NVTX_FLAGS
    nvtx_bmdl.reset();
#endif
  }

  CUDA_CHECK_LAST_ERROR();
  for (auto stream : prepareDL->streams_) {
    cudaStreamSynchronize(stream);
  }

  uint16_t nPrbsPerGrp = be_config.subcarriers / be_config.subcarriers_per_prb /
                         be_config.nprb_group;
  prepareDL->cuphy_pdsch_pipeline.set_pdsch_dyn_para(
      updated_associations, schedule_, layers_, ports_, mcss_, nPrbsPerGrp);

  std::vector<uint8_t *> tbBuffer(
      prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara.size(), nullptr);
  for (uint32_t u_idx = 0;
       u_idx < prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara.size();
       u_idx++) {
    uint8_t rvIndex = 0;
    uint8_t rv[4] = {0, 2, 3, 1};
    uint16_t global_uid =
        prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.uePara[u_idx].rnti;

    if (be_config.dl_harq_enabled) {
      auto global_uidx = (*deploy).get_uidx(global_uid);
      uint8_t TxType = getTxTypeFromTbErrLastInfo(global_uidx, &rvIndex);
#ifdef DEBUG_BE_DETAIL
      printf("\nPDSCH TX global_uid = %u TxType = %u old rv = %u new rv = %u\n",
             global_uid, TxType,
             prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[u_idx].rv,
             rv[rvIndex]);
#endif
    }

    prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[u_idx].rv =
        rv[rvIndex];

    if (ueHarqCtxt[prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi
                       .uePara[u_idx]
                       .rnti]
            .tbBuffer != nullptr) {
      tbBuffer[u_idx] =
          ueHarqCtxt[prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi
                         .uePara[u_idx]
                         .rnti]
              .tbBuffer;
#ifdef DEBUG_BE_DETAIL
      printf(
          "\nTB buffer found %p for rnti=%d", tbBuffer[u_idx],
          prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.uePara[u_idx].rnti);
#endif
    } else {
      auto cellId = ueHarqCtxt[prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi
                                   .uePara[u_idx]
                                   .rnti]
                        .getCellId();
      cudaMallocAsync(
          &tbBuffer[u_idx],
          prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[u_idx]
              .tbSize,
          prepareDL->streams_[cellId]);
      auto randTbDataView = matx::make_tensor<float, 1>(
          {prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[u_idx]
               .tbSize},
          matx::MATX_ASYNC_DEVICE_MEMORY);
      (randTbDataView = matx::random<float, 1>(
           {prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[u_idx]
                .tbSize},
           matx::UNIFORM, seed_.gen()))
          .run(prepareDL->streams_[cellId]);
      auto temp = make_tensor<uint8_t, 1>(
          tbBuffer[u_idx],
          {prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[u_idx]
               .tbSize});
      (temp = as_uint8(floor(randTbDataView * 256)))
          .run(prepareDL->streams_[cellId]);
      // printf("\nPrint TB\n");
      // matx::print(temp);

      CUDA_CHECK(cudaStreamSynchronize(prepareDL->streams_[cellId]));
#ifdef DEBUG_BE_DETAIL
      printf(
          "\nAllocate TB buffer for cell=%d rnti=%d, tbSize=%d bfr=%p", cellId,
          prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.uePara[u_idx].rnti,
          prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[u_idx]
              .tbSize,
          tbBuffer[u_idx]);
#endif
    }
  }

  prepareDL->prepareTB(tbBuffer, slot);

  if (be_config.dl_harq_enabled) {
    for (uint32_t i = 0;
         i < prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara.size();
         i++) {
      ueHarqCtxt[prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.uePara[i]
                     .rnti]
          .tbBuffer = tbBuffer[i];
#ifdef DEBUG_BE_DETAIL
      printf("\nSet TB buffer %p for rnti=%d", tbBuffer[i],
             prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.uePara[i].rnti);
#endif
    }
  }

  prepareDL->cuphy_pdsch_pipeline.setupPdschTx(
      prepareDL->streams_[0],
      prepareDL->cuphy_pdsch_pipeline
          .asimPdschCuphyApi); // reuse prepare_dl stream
  cudaStreamSynchronize(prepareDL->streams_[0]);

  prepareDL->cuphy_pdsch_pipeline.runPdschTx();

#ifdef DEBUG_MODE
  printf("------------------ complete cuphy pdsch ------------------ \n");
#endif

  // ------ end pdsch cuphy -----------
  using complex = aerialsim::ChannelsValueType;
  // convert device tensor from CUPHY_C_16F to CUPHY_C_32F, and pass to
  // prepare_dl
  cudaStreamSynchronize(prepareDL->streams_[0]);

  cuphy::tensor_device
      deviceTensor_C_16F[updated_associations.get_nActiveCells()];
  cuphy::tensor_device
      deviceTensor_C_32F[updated_associations.get_nActiveCells()];

  auto xtf1 = matx::make_tensor<complex, 4>(
      {static_cast<int>(updated_associations.get_nActiveCells()),
       be_config.max_dmrs_ports(), be_config.symbols, be_config.subcarriers},
      matx::MATX_ASYNC_DEVICE_MEMORY); // reverse order

  for (int c = 0; c < updated_associations.get_nActiveCells(); c++) {
    deviceTensor_C_16F[c] = cuphy::tensor_device(
        (void *)(prepareDL->dOutputDataPtr_ + subcarriers * be_config.symbols *
                                                  be_config.max_dmrs_ports() *
                                                  c),
        CUPHY_C_16F, subcarriers, be_config.symbols, be_config.max_dmrs_ports(),
        cuphy::tensor_flags::align_tight);

    deviceTensor_C_32F[c] = cuphy::tensor_device(
        (void *)(xtf1.Data() + subcarriers * be_config.symbols *
                                   be_config.max_dmrs_ports() * c),
        CUPHY_C_32F, subcarriers, be_config.symbols, be_config.max_dmrs_ports(),
        cuphy::tensor_flags::align_tight);

    deviceTensor_C_32F[c].convert(deviceTensor_C_16F[c],
                                  prepareDL->streams_[c]);
  }

  for (auto stream : prepareDL->streams_) {
    cudaStreamSynchronize(stream);
  }
  CUDA_CHECK_LAST_ERROR();

  // permutate xtf layout needed for prepare_dl (cuphy is col major, MatX and
  // python is row major)

  auto mTxSignals = matx::make_tensor<complex, 4>(
      prepareDL->dTxSignalsPtr_,
      {static_cast<int>(updated_associations.get_nActiveCells()), subcarriers,
       be_config.symbols, be_config.max_dmrs_ports()});

  (mTxSignals = xtf1.Permute({0, 3, 2, 1})).run(prepareDL->streams_[0]);

  cudaStreamSynchronize(prepareDL->streams_[0]);

  // need to copy here, dTxSignalsPtr_ will be overwritten later
  /*if (copyXtfToCpu){
  cudaMemcpyAsync(hOutputDataPtr_, dTxSignalsPtr_,
                sizeof(complex) * updated_associations.get_nTotalCells() *
  be_config.symbols * be_config.dl_max_gnb_layers * be_config.subcarriers,
                cudaMemcpyDeviceToHost, streams_[0]);
  }*/

  /*** PREPARE DL ***/ //

  bool disableNoise = false;
  bool disableInt = false;
  uint32_t filterSize =
      be_config.fft_size; // fft_size - comes from FE ? be_config.fft_size
  bool copyXtfToCpu = false;

  Filters<cidType> filters_(be_config, channels_fe, cids, be_config.fft_size,
                            stream);

  // input and output are both held in the pointer dTxSignalsPtr_:  auto
  // mRxSignal = matx::make_tensor<complex, 4>(dTxSignalsPtr_,
  // {updated_associations.get_nvirtual_cell(),  be_config.subcarriers,
  // be_config.symbols, be_config.ue_panel_el()});
  prepareDL->prepare_dl_chanemu(
      updated_associations, filters_, schedule_, prepareDL->beamformers_[0],
      layers_, filterSize, bf_type, disableInt, disableNoise, copyXtfToCpu);

  /*** cuPHY PUSCH ***/
  prepareDL->cuphy_pusch_pipeline.reset_buffer();

  // need to permute mRxSignal for cuphy, can I avoid this?
  auto mRxSignal1 = matx::make_tensor<complex, 4>(
      prepareDL->dTxSignalsPtr_,
      {static_cast<int>(updated_associations.get_nvirtual_cell()),
       be_config.subcarriers, be_config.symbols, be_config.ue_panel_el()});
  auto mRxSignal2 = matx::make_tensor<complex, 4>(
      {static_cast<int>(updated_associations.get_nvirtual_cell()),
       be_config.ue_panel_el(), be_config.symbols, be_config.subcarriers},
      MATX_ASYNC_DEVICE_MEMORY);

  (mRxSignal2 = mRxSignal1.Permute({0, 3, 2, 1})).run(prepareDL->streams_[0]);

  prepareDL->syncCells(updated_associations);

  // check
  std::thread write_rx_thread;
  WriteThreadSync<aerialsim::UseDeviceSync> write_sync;

  if (!be_config.rx_ft_grid_dump_file.empty()) {
    auto slot_type = tddPattern.getSlotType(slot);
    const auto stream = getStream();

    if (write_sync.is_device_memory()) {
      // Device memory: async GPU copy to host
      auto hdf5_payload =
          write_sync.prepare(mRxSignal2, prepareDL->streams_[0]);

      // Device memory: use CUDA event for GPU copy
      write_rx_thread =
          std::thread([this, hdf5_payload, &updated_associations, stream,
                       slot_type, event = write_sync.get_event()]() {
            write_rx_ft_grid_to_h5(
                be_config.rx_ft_grid_dump_file, slot, slot_type, hdf5_payload,
                updated_associations.get_ActiveUsers(),
                updated_associations.get_ActiveCells(), stream, event);
          });
    } else {
      // Managed/host memory: use promise/future for CPU copy
      auto hdf5_payload = write_sync.prepare(mRxSignal2);

      write_rx_thread =
          std::thread([this, hdf5_payload, &updated_associations, slot_type]() {
            write_rx_ft_grid_to_h5(be_config.rx_ft_grid_dump_file, slot,
                                   slot_type, hdf5_payload,
                                   updated_associations.get_ActiveUsers(),
                                   updated_associations.get_ActiveCells());
          });
    }
  }

  // rx_power_scaling(mRxSignal2, stream);
  auto is_dl = true;
  auto ueg_prbs_and_layers = derive_ueg_prbs_and_layers(
      updated_associations, prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi,
      schedule_, is_dl);
  const bool is_beamformed_to_layers = false; // DL UE is not beamformed

  // Wait for copy to complete before modifying mRxSignal2
  write_sync.wait();

  rx_power_scaling_by_ueg(mRxSignal2, ueg_prbs_and_layers,
                          is_beamformed_to_layers, stream);

  /*
  print(matx::slice<1>(mRxSignal2, {0, 0, 5, 0}, {matx::matxDropDim,
  matx::matxDropDim, matx::matxDropDim, 12}));

  {
      auto res = make_tensor<bool>({});
      (res = matx::any(matx::isnan(mRxSignal2))).run();
      cudaDeviceSynchronize();

      if (res() == true){
          printf(" see nan  %s:%d \n", __func__, __LINE__);
          matx::io::write_mat(mRxSignal2, "rx.mat", "data");
      }

      (res = matx::any(mRxSignal2.RealView() > 1e15)).run();
      cudaDeviceSynchronize();

      if (res() == true){
          printf(" see large number  %s:%d \n", __func__, __LINE__);
          matx::io::write_mat(mRxSignal2, "rx.mat", "data");
      }
  }
  */

  // ------ start pusch cuphy -----------
  prepareDL->cuphy_pusch_pipeline.set_pusch_dyn_para_dl_ue(
      be_config, updated_associations,
      prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi, mRxSignal2,
      prepareDL->streams_);

  // phase 1 setup
  prepareDL->cuphy_pusch_pipeline.setupPuschRx(
      prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi,
      cuphyPuschSetupPhase_t::PUSCH_SETUP_PHASE_1, prepareDL->streams_[0]);
  cudaStreamSynchronize(prepareDL->streams_[0]);

  cuphyPuschDynPrms_t &dyn_params =
      prepareDL->cuphy_pusch_pipeline.puschDynParams;
  std::vector<HarqBuffer *> hbList;
  uint32_t totNumTbs =
      prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi.dataOut.totNumTbs;
  prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi.dataInOut.harqBuffersInOut
      .resize(totNumTbs);

  for (uint16_t ueIdx = 0; ueIdx < dyn_params.pCellGrpDynPrm->nUes; ueIdx++) {
    uint64_t cell_idx = dyn_params.pCellGrpDynPrm->pUePrms[ueIdx]
                            .pUeGrpPrm->pCellPrm->cellPrmStatIdx;
    auto global_uid =
        dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rnti; // Need to use this
    if (!be_config.dl_harq_enabled) {
      HarqBuffer *hb_ptr = nullptr;
      // For HARQ Retx disabled, use NDI=1 and HPID=0
      dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].ndi = 1;
      dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId = 0;
      if (dlHpMgr->bucketAllocateBuffer(
              (HarqBuffer **)&hb_ptr,
              dyn_params.pDataOut->h_harqBufferSizeInBytes[ueIdx],
              dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rnti,
              dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId,
              &dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].ndi, cell_idx)) {
        printf("\nbucketAllocateBuffer returned error");
        return;
      }
      // dyn_params.pDataInOut->pHarqBuffersInOut[ueIdx] = hb_ptr->getAddr();
      prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi.dataInOut
          .harqBuffersInOut[ueIdx] = hb_ptr->getAddr();
      hbList.push_back(hb_ptr);
    } else {
      uint8_t rv[4] = {0, 2, 3, 1};
      uint8_t rvIndex = 0;
      auto global_uidx = (*deploy).get_uidx(global_uid);

      uint8_t TxType = getTxTypeFromTbErrLastInfo(global_uidx, &rvIndex);
      dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].ndi = TxType;
      dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rv = rv[rvIndex];
      if (TxType == TX_TYPE_NEW) {
        HarqBuffer *hb_ptr = nullptr;
        dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId =
            ueHarqCtxt[global_uid].getFreeHarqProcess(0);
        if (dlHpMgr->bucketAllocateBuffer(
                (HarqBuffer **)&hb_ptr,
                dyn_params.pDataOut->h_harqBufferSizeInBytes[ueIdx],
                dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rnti,
                dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId,
                &dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].ndi, cell_idx)) {
          printf("\n\nbucketAllocateBuffer returned error \n");
          return;
        }
        // dyn_params.pDataInOut->pHarqBuffersInOut[ueIdx] = hb_ptr->getAddr();
        prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi.dataInOut
            .harqBuffersInOut[ueIdx] = hb_ptr->getAddr();
        ueHarqCtxt[global_uid].setHarqBuffer(
            0, dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId, hb_ptr);
        ueHarqCtxt[global_uid].dlHpId =
            dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId;
#ifdef DEBUG_BE_DETAIL
        printf("\nNew Tx global_uid = %u HPID = %u hb_ptr = %p addr = %p "
               "cell_idx = %lu\n",
               global_uid,
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId, hb_ptr,
               hb_ptr->getAddr(), cell_idx);
        printf("\nNEW TX dyn_params rnti %u hpId = %u ndi = %u rv = %u\n",
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rnti,
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId,
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].ndi,
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rv);
#endif
      } else {
        HarqBuffer *hb_ptr_reTx = nullptr;
        dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId =
            ueHarqCtxt[global_uid].dlHpId;
        hb_ptr_reTx = ueHarqCtxt[global_uid].getHarqBuffer(
            0, dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId);
        if (hb_ptr_reTx) {
          // printf("\nRe Tx global_uid = %u HPID = %u hb_ptr = %p addr = %p\n",
          //   global_uid,
          //   dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId,
          //   hb_ptr_reTx, hb_ptr_reTx->getAddr());
          prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi.dataInOut
              .harqBuffersInOut[ueIdx] = hb_ptr_reTx->getAddr();
        }
#ifdef DEBUG_BE_DETAIL
        printf("\nRE  TX dyn_params rnti %u hpId = %u ndi = %u rv = %u\n",
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rnti,
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId,
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].ndi,
               dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rv);
#endif
      }
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(prepareDL->streams_[0]));

  // phase 2 setup
  prepareDL->cuphy_pusch_pipeline.setupPuschRx(
      prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi,
      cuphyPuschSetupPhase_t::PUSCH_SETUP_PHASE_2, prepareDL->streams_[0]);
  CUDA_CHECK(cudaStreamSynchronize(prepareDL->streams_[0]));

  prepareDL->cuphy_pusch_pipeline.runPuschRx(prepareDL->streams_[0]);
  CUDA_CHECK(cudaStreamSynchronize(prepareDL->streams_[0]));

  cudaStreamSynchronize(prepareDL->streams_[0]);
  // print results
  prepareDL->be_ctrl_print_results(
      "DL", batch, slot, prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi,
      prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi, updated_associations,
      prepareDL->cuphy_pusch_pipeline.puschDataOutBuffers, cids_be_ui_mapping,
      uids_be_ui_mapping);

  // prepareDL->cuphy_pusch_pipeline.writeDbgBufSynch(0);

  if (!be_config.dl_harq_enabled) {
    for (uint32_t i = 0; i < hbList.size(); i++) {
      if (dlHpMgr->bucketReleaseBuffer(hbList[i])) {
        printf("\nbucketReleaseBuffer returned error");
        return;
      }
    }
    for (uint32_t i = 0; i < tbBuffer.size(); i++) {
      auto cellId =
          ueHarqCtxt[prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.uePara[i]
                         .rnti]
              .getCellId();
      cudaFreeAsync(tbBuffer[i], prepareDL->streams_[cellId]);
#ifdef DEBUG_BE_DETAIL
      printf("\nHarq disabled mode : Free tbBuffer %p", tbBuffer[i]);
#endif
    }
  }
  std::vector<bool> crc_success_ue_list(numUe, 0);
  // Check CRC status of all the UEs
  for (uint16_t ueIdx = 0; ueIdx < dyn_params.pCellGrpDynPrm->nUes; ueIdx++) {
    // uint64_t cell_idx =
    // dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].pUeGrpPrm->pCellPrm->cellPrmStatIdx;
    //  Need information: Under which coordinated cell index, this cell index
    //  belongs.
    auto global_uid =
        dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].rnti; // Need to use this
    auto global_uidx = (*deploy).get_uidx(global_uid);

    uint32_t offsetsTbCrc = dyn_params.pDataOut->pStartOffsetsTbCrc[ueIdx];
    uint32_t crc_value = dyn_params.pDataOut->pTbCrcs[offsetsTbCrc];
    uint8_t tb_crc_status = !(crc_value == 0);

    if (crc_value == 0) {
      ueTputInfo[global_uidx].update_dl_tput(
          prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi.cwPara[ueIdx]
              .tbSize,
          tddPattern.get_slot_duration(be_config.scs));
      LOG(VERBOSE) << "CRC success for UE-" << global_uidx
                   << ", ueIdx=" << ueIdx << ", updated avg throughput:"
                   << ueTputInfo[global_uidx].dlAvgTput << " bps";
      crc_success_ue_list.at(global_uidx) = 1;
    }
#ifdef DEBUG_BE_DETAIL
    else
      printf("\nCRC fail for UE-%d, ueIdx=%d", global_uidx, ueIdx);
#endif

    if (be_config.dl_harq_enabled) {
      /* CRC status: store info to fill tbErrLast */
      uint8_t tx_count = updateTbErrLastInfo(global_uidx, tb_crc_status);

#ifdef DEBUG_BE_DETAIL
      printf("\ntx_count = %u global_uidx = %d HPID = %u\n", tx_count,
             global_uidx,
             dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId);
#endif

      if ((tx_count == MAX_HARQ_RE_TX_COUNT) || (!tb_crc_status)) {
        /* CRC pass or MAX HARQ reTX case : Free the HARQ buffer and HARQ Proc
         * ID*/
#ifdef DEBUG_BE_DETAIL
        printf("\nReleasing HARQ global_uid = %u\n", global_uid);
#endif
        ueHarqCtxt[global_uid].freeHarqProcess(
            0, dyn_params.pCellGrpDynPrm->pUePrms[ueIdx].harqProcessId,
            dlHpMgr.get());
        // dyn_params.pDataInOut->pHarqBuffersInOut[ueIdx] = nullptr;
        /* Remove it from the global map, so the newDataActUe can be filled as
         * new-tx next time */
        failedHarqStatusMap.erase(global_uidx);
        ueHarqCtxt[global_uid].dlHpId = -1;
#ifdef DEBUG_BE_DETAIL
        printf("\n Free TB buffer %p for global_uid=%d", tbBuffer[ueIdx],
               global_uid);
#endif
        auto cellId = ueHarqCtxt[global_uidx].getCellId();
        cudaFreeAsync(tbBuffer[ueIdx], prepareDL->streams_[cellId]);
        ueHarqCtxt[global_uidx].tbBuffer = nullptr;
      } else {
        // CRC Fail
        // capture HARQ failures for next tick in cuMAC
        addFailedHarqInfo(global_uidx);
      }
    } else {
      tbErrLast_guidx[global_uidx].lastTxType = TX_TYPE_NEW;
      tbErrLast_guidx[global_uidx].txType = TX_TYPE_NEW;
      tbErrLast_guidx[global_uidx].lastTxStatus = tb_crc_status;
      tbErrLast_guidx[global_uidx].txStatus = tb_crc_status;
      tbErrLast_guidx[global_uidx].tx_count = 1; /* First transmission */
      tbErrLast_guidx[global_uidx].rvIndex = 0;
#ifdef DEBUG_BE_DETAIL
      printf("\nDL:after CRC check rnti = %u tbErrLast_guidx[%d] = %u\n",
             global_uid, global_uidx, tb_crc_status);
#endif
    }
  }

  updateUeThroughput(crc_success_ue_list);

  if (asim_constants::CUMAC_WBSINR_MODE() == cumacWbSinrMode_t::L1_REPORT) {
    updateWbSinrFromL1(
        DirectionAttribute::DL,
        prepareDL->cuphy_pusch_pipeline.asimPuschCuphyApi,
        prepareDL->cuphy_pusch_pipeline.puschDataOutBuffers,
        (*(prepareDL->cuphy_pusch_pipeline.getPuschStatPrms().pCellStatPrms))
            .nRxAnt);
  }

  trace_logging(trace, slot, "DL",
                prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi);

  if (write_rx_thread.joinable()) {
    write_rx_thread.join();
  }
  CUDA_CHECK_LAST_ERROR();
}

void BECtrl::ueSelection(uint32_t du_id, const bool is_dl,
                         std::vector<std::vector<uint16_t>> &ueList) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  uint16_t nPrbsPerGrp = be_config.subcarriers / be_config.subcarriers_per_prb /
                         be_config.nprb_group;
  // std::vector<std::vector<uint16_t>> coordinatedCellGrps;
  coordinatedCellGrps[0].clear();
  coordinatedCellGrps[0] = duRuAssoc[du_id];

  /* Channels and PreliminaryBeamformers are input paraemters to
  cuMacSetupInfo_t for cuMac SINR module They are unused in ueSelection module
  and will be removed after SRS is integrated and cuMac SINR module is
  completely removed. Currently cuMac SINR calls are present for some
  measurements */

  Channels<aerialsim::ChannelsValueType, int, int, aerialsim::CfrType::BE>
      channels;
  PreliminaryBeamformers<aerialsim::ChannelsValueType,
                         aerialsim::Associations<cidType, uidType>>
      preBeamformers;
  //-------------- setup and run -------------------

  cumacScheduler::cuMacSetupInfo_t cuMacSetupInfo = {
      schedulerMode, // SINR module will overwrite this, always use GPU
      *cellAssociation,
      *deploy,
      channels,
      preBeamformers,
      ueTputInfo,
      nPrbsPerGrp,
      coordinatedCellGrps,
      {},    // first/second round UE selection for each cell.
             // selectedUes[global_cidx] = list of global_uidx
      is_dl, // DL
      is_dl ? failedHarqStatusMap : failedHarqStatusMapUl,
      is_dl ? tbErrLast_guidx : tbErrLastUl_guidx,
      stream // cudaStream_t strm;
  };

  cumacScheduler::cuMacRunInfo_t cuMacRunInfo = {
      schedulerMode, // SINR module always use GPU
      *cellAssociation, *deploy, nPrbsPerGrp,
      stream // cudaStream_t strm;
  };

  const auto setupAndRun4T4R{
      [&](auto &allApis_ptr, auto &ueSelect_ptr, auto &ueSelectApi_ptr) {
        allApis_ptr[du_id]->setup_phase1(be_config, cuMacSetupInfo);
        CUDA_CHECK_LAST_ERROR();
        ueSelect_ptr[du_id]->Setup(cuMacSetupInfo, *ueSelectApi_ptr[du_id]);
        CUDA_CHECK_LAST_ERROR();
        ueSelect_ptr[du_id]->Run(cuMacRunInfo, *ueSelectApi_ptr[du_id],
                                 cuMacSetupInfo, ueList);
        CUDA_CHECK_LAST_ERROR();
      }};

  const auto setupAndRunMassiveMIMO{
      [&](auto &allApis_ptr, auto &ueSort_ptr, auto &ueSortApi_ptr) {
        allApis_ptr[du_id]->setup_phase1(be_config, cuMacSetupInfo);
        CUDA_CHECK_LAST_ERROR();

        ueSort_ptr[du_id]->Setup(cuMacSetupInfo, *ueSortApi_ptr[du_id]);
        CUDA_CHECK_LAST_ERROR();

        ueSort_ptr[du_id]->Run(cuMacRunInfo, *ueSortApi_ptr[du_id], ueList);
        CUDA_CHECK_LAST_ERROR();
      }};

  if (massiveMimoMode()) {
    is_dl
        ? setupAndRunMassiveMIMO(allAPIsDl_ptr, ueSortDl_ptr, ueSortApiDl_ptr)
        : setupAndRunMassiveMIMO(allAPIsUl_ptr, ueSortUl_ptr, ueSortApiUl_ptr);
  } else {
    is_dl ? setupAndRun4T4R(allAPIsDl_ptr, ueSelectDl_ptr, ueSelectApiDl_ptr)
          : setupAndRun4T4R(allAPIsUl_ptr, ueSelectUl_ptr, ueSelectApiUl_ptr);
  }
  CUDA_CHECK_LAST_ERROR();

  LOG(DEBUG) << "SelectedUeList:";
  for (int c = 0; c < ueList.size(); c++) {
    for (int u = 0; u < ueList[c].size(); u++) {
      LOG(DEBUG) << "DU-ID:" << du_id << " CELL: " << duRuAssoc[du_id][c]
                 << " UE: " << ueList[c][u];
    }
  }
}

void BECtrl::schedule_ul(
    const std::vector<std::vector<uint32_t>> &selectedRxList,
    const uint32_t du_idx, Schedule<int> &schedule,
    Mcss<int, McssValueType> &mcss,
    Layers<cidType, uidType, LayersValueType> &layers,
    Ports<aerialsim::cidType, aerialsim::uidType, aerialsim::PortsValueType>
        &ports,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels) {

  MATX_NVTX_START("BECtrl::schedule_ul", matx::MATX_NVTX_LOG_USER);
  uint16_t nPrbsPerGrp = be_config.subcarriers / be_config.subcarriers_per_prb /
                         be_config.nprb_group;

  std::vector<aerialsim::uidType> singleUeList;
  singleUeList.insert(singleUeList.end(), selectedRxList[0].begin(),
                      selectedRxList[0].end());

  auto error = cudaGetLastError();
  if (error != cudaSuccess) {
    std::cerr << cudaGetErrorString(error) << std::endl;
  }

  // construct pre beamformers
  aerialsim::PreliminaryBeamformers<
      aerialsim::ChannelsValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>
      preBeamformers(be_config, *cellAssociation, channels, singleUeList,
                     be_config.nprb_group, false /*is_DL*/, stream);

  cudaStreamSynchronize(stream);

#ifdef MATX_NVTX_FLAGS
  auto nvtx_cumac_ul =
      std::make_unique<matx::NvtxEvent>(" ", "cumac_ul", MATX_NVTX_LOG_USER);
#endif

  coordinatedCellGrps[0].clear();
  coordinatedCellGrps[0] = duRuAssoc[du_idx];
  cumacScheduler::cuMacSetupInfo_t cuMacSetupInfo = {
      schedulerMode, *cellAssociation, *deploy, channels, preBeamformers,
      ueTputInfo, nPrbsPerGrp,
      coordinatedCellGrps, // e.g.,  coordinatedCellGrps[0] = [3,4,5] -> cells
                           // 3,4,5 are coordinated
      selectedUeList,      // first/second round UE selection for each cell.
                           // selectedUes[global_cidx] = list of global_uidx
      0,                   //  DL: 1, UL: 0
      failedHarqStatusMapUl, tbErrLastUl_guidx,
      stream // cudaStream_t strm;
  };

  cumacScheduler::cuMacRunInfo_t cuMacRunInfo = {
      schedulerMode, *cellAssociation, *deploy, nPrbsPerGrp,
      stream // cudaStream_t strm;
  };

  if (be_config.ul_harq_enabled) {
    // Reset HARQ memorized cumac data
    (*allAPIsUl_ptr[du_idx]).resetCumacULHarqData(cuMacSetupInfo);
  }

  // setup phase2 and run remaining modules
  (*allAPIsUl_ptr[du_idx]).setup_phase2(be_config, cuMacSetupInfo);

  cudaStreamSynchronize(cuMacSetupInfo.strm);

  // print_associations();

  if (massiveMimoMode()) {
    // cumac UE grouping, returns prb allocation and layer selection
    ueGrpUl_ptr[du_idx]->Setup(cuMacSetupInfo, (*ueGrpApiUl_ptr[du_idx]));
    ueGrpUl_ptr[du_idx]->Run(cuMacRunInfo, (*ueGrpApiUl_ptr[du_idx]));
  } else {
    // prb allocation
    prbAllocUl_ptr[du_idx]->Setup(cuMacSetupInfo);
    prbAllocUl_ptr[du_idx]->Run(schedule, cuMacRunInfo);

    // layer selection
    layerSelUl_ptr[du_idx]->Setup(cuMacSetupInfo, (*layersApiUl_ptr[du_idx]),
                                  schedule);
    layerSelUl_ptr[du_idx]->Run(cuMacRunInfo, (*layersApiUl_ptr[du_idx]));
  }

  cudaStreamSynchronize(stream);

  // convert results from cuMac to aodt abstractions
  prbAllocAdapter(schedule, *allAPIsUl_ptr[du_idx], be_config, *cellAssociation,
                  *deploy);

  // layers.print();
  // ports.print();

  // mcs selection
  uint8_t lbMcs = 0;
  uint8_t ubMcs = 27;
  cumacMcsUl_ptr[du_idx]->Setup(cuMacSetupInfo, (*mcsApiUl_ptr[du_idx]),
                                schedule, layers, lbMcs, ubMcs);
  cumacMcsUl_ptr[du_idx]->Run(cuMacRunInfo, (*mcsApiUl_ptr[du_idx]));

  // std::string TV_name = "cumacTV_ul_controller";
  // if (!TV_name.empty()){
  //     for (int coorCellGrpIdx = 0; coorCellGrpIdx <
  //     (*allAPIs_ptr).cellGrpPrmsGpu.size(); coorCellGrpIdx++){
  //         cumac::cumacCellGrpUeStatus*       cellGrpUeStatus =
  //         (*allAPIs_ptr).cellGrpUeStatusGpu[coorCellGrpIdx];
  //         cumac::cumacCellGrpPrms*           cellGrpPrms =
  //         (*allAPIs_ptr).cellGrpPrmsGpu[coorCellGrpIdx]; cumac::cumacSchdSol*
  //         schdSol = (*allAPIs_ptr).schdSolGpu[coorCellGrpIdx];
  //         saveToH5_Asim(TV_name + "_cgrp" + std::to_string(coorCellGrpIdx) +
  //         ".h5", cellGrpUeStatus, cellGrpPrms, schdSol);
  //     }
  // }

  // Extract MCS for channel emulation
  // Mcss<int, aerialsim::McssValueType> mcs(be_config, *cellAssociation,0);

  cudaStreamSynchronize(cuMacRunInfo.strm);

  // layer adapter needs to be called after MCS module as it may change layers
  layersAdapter(layers, ports, schedule, *allAPIsUl_ptr[du_idx], be_config,
                *cellAssociation, *deploy, cuMacSetupInfo.in_DL);
  cumacScheduler::mcsAdapter(mcss, schedule, *allAPIsUl_ptr[du_idx], be_config,
                             *cellAssociation, *deploy);

  // display integrated L2 results for debugging before full slot finished
  // cumacScheduler::display_mac_results(slot, *cellAssociation, schedule,
  // layers,
  //                                     ports, mcss);

#ifdef MATX_NVTX_FLAGS
  nvtx_cumac_ul.reset();
#endif

#ifdef DEBUG_BE_DETAIL
  print(mcss.data);
#endif
}

void BECtrl::channelEmulationPyUl(
    const Schedule<int> &schedule, const Mcss<int, McssValueType> &mcss,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels_be,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::FE> &channels_fe) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  Associations<aerialsim::cidType, aerialsim::uidType> updated_associations(
      *cellAssociation, schedule, stream);

#ifdef DEBUG_BE_DETAIL
// updated_associations.Print();
#endif

  Filters<cidType> filters(be_config, channels_fe, cids, be_config.fft_size,
                           stream);

  aerialsim::Beamformers<
      BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, gNB, UL>
      beamformers_gnb(be_config, updated_associations, stream);
  aerialsim::Beamformers<
      BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, UE, UL>
      beamformers_ue(be_config, updated_associations, stream);

  aerialsim::Prbs<aerialsim::cidType, int> prbs =
      makePrbs<aerialsim::cidType, aerialsim::uidType>(
          be_config, updated_associations, schedule, stream);
  aerialsim::UserSnr<aerialsim::cidType, UserSnrValueType,
                     Associations<aerialsim::cidType, aerialsim::uidType>,
                     ASIM_BF_SVD>
      usersnr(be_config, updated_associations);

  // print(prbs.nue_per_prb);
  // print(prbs.users_per_prb);

  if (bf_type == ASIM_BF_SVD) {
    bmul_svd(updated_associations, be_config, channels_be, layers, prbs,
             beamformers_gnb, beamformers_ue, usersnr, stream);
  } else if (bf_type == ASIM_BF_ZF) {
    aerialsim::UserSnr<aerialsim::cidType, UserSnrValueType,
                       Associations<aerialsim::cidType, aerialsim::uidType>,
                       ASIM_BF_ZF>
        usersnr_zf(be_config, updated_associations);

    uint16_t nPrbsPerGrp = be_config.subcarriers /
                           be_config.subcarriers_per_prb / be_config.nprb_group;

    float noise_var_dbm = -174 + 10 * log10(be_config.bw) + be_config.gnb_nf;
    float noise_pwr_mw_sc = pow(10, noise_var_dbm / 10) / be_config.subcarriers;
    float rho = noise_pwr_mw_sc;

    if (be_config.bf_grp_level == Config::bf_group_level_enum::SC) {
      aerialsim::BeamformingScLevelGroups<
          aerialsim::cidType,
          Associations<aerialsim::cidType, aerialsim::uidType>>
          beamgroups(be_config, updated_associations);
      bmul_zf(updated_associations, be_config, channels_be, layers, prbs, ports,
              beamgroups, rho, beamformers_gnb, usersnr_zf, stream);
    } else if (be_config.bf_grp_level == Config::bf_group_level_enum::PRBG) {
      aerialsim::BeamformingPrbgLevelGroups<
          aerialsim::cidType,
          Associations<aerialsim::cidType, aerialsim::uidType>>
          beamgroups(be_config, updated_associations, nPrbsPerGrp);
      bmul_zf(updated_associations, be_config, channels_be, layers, prbs, ports,
              beamgroups, rho, beamformers_gnb, usersnr_zf, stream);
    } else if (be_config.bf_grp_level == Config::bf_group_level_enum::UEG) {
      aerialsim::BeamformingUegLevelGroups<
          aerialsim::cidType,
          Associations<aerialsim::cidType, aerialsim::uidType>>
          beamgroups(be_config, updated_associations, schedule);
      bmul_zf(updated_associations, be_config, channels_be, layers, prbs, ports,
              beamgroups, rho, beamformers_gnb, usersnr_zf, stream);
    } else {
      THROW_AERIAL_SIM_EXCEPTION("bf_grp_level not supported!");
    }
  } else if (bf_type == ASIM_BF_NO_PREC) {
    bmul_no_prec(updated_associations, be_config, channels_be, layers, prbs,
                 beamformers_gnb, beamformers_ue, usersnr, stream);
  }

  uint16_t nPrbsPerGrp = be_config.subcarriers / be_config.subcarriers_per_prb /
                         be_config.nprb_group;
  cuphy_pdsch_pipeline_ul.set_pdsch_dyn_para(updated_associations, schedule,
                                             layers, ports, mcss, nPrbsPerGrp);
  asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi =
      cuphy_pdsch_pipeline_ul.asimPdschCuphyApi;
  for (int u_idx = 0; u_idx < asimPdschCuphyApi.cwPara.size(); u_idx++) {
    uint8_t rvIndex = 0;
    uint8_t rv[4] = {0, 2, 3, 1};
    uint16_t global_uid = asimPdschCuphyApi.uePara[u_idx].rnti;
    uint8_t TxType = TX_TYPE_NEW;

    if (be_config.ul_harq_enabled) {
      auto global_uidx = (*deploy).get_uidx(global_uid);
      TxType = getTxTypeFromTbErrLastInfoUl(global_uidx, &rvIndex);
    }

    LOG(DEBUG) << "PDSCH-UL TX global_uid = " << static_cast<int>(global_uid)
               << " TxType = " << static_cast<int>(TxType) << " old rv = "
               << static_cast<int>(asimPdschCuphyApi.cwPara[u_idx].rv)
               << " new rv = " << static_cast<int>(rv[rvIndex]);

    // UPDATE PDSCH RV
    asimPdschCuphyApi.cwPara[u_idx].rv = rv[rvIndex];

    if (TxType == TX_TYPE_NEW) {
      int ueGrpPrmIdx = asimPdschCuphyApi.uePara[u_idx].ueGrpPrmIdx;
      int cellPrmIdx = asimPdschCuphyApi.ueGrpPara[ueGrpPrmIdx].cellPrmIdx;

      // Generate and store a Random TB_buff
      auto randTbDataView =
          matx::make_tensor<float, 1>({asimPdschCuphyApi.cwPara[u_idx].tbSize},
                                      matx::MATX_ASYNC_DEVICE_MEMORY);
      (randTbDataView =
           matx::random<float, 1>({asimPdschCuphyApi.cwPara[u_idx].tbSize},
                                  matx::UNIFORM, seed_.gen()))
          .run(stream);
      if (ueHarqCtxt[global_uid].randTbBuffUL.Data() != nullptr) {
        std::string errorMsg = "\nUL rnti " + std::to_string(global_uid) +
                               " should not have allocated randTbBuffUL\n\n";
        THROW_AERIAL_SIM_EXCEPTION(errorMsg);
      }
      matx::make_tensor(ueHarqCtxt[global_uid].randTbBuffUL,
                        {asimPdschCuphyApi.cwPara[u_idx].tbSize},
                        matx::MATX_ASYNC_DEVICE_MEMORY, stream);
      (ueHarqCtxt[global_uid].randTbBuffUL =
           as_uint8(floor(randTbDataView * 256)))
          .run(stream);

      LOG(DEBUG) << "UL Random TB buff generated for ue id = "
                 << static_cast<int>(global_uid) << " tbOffset = "
                 << asimPdschCuphyApi.cwPara[u_idx].tbStartOffset
                 << " tbSize = " << asimPdschCuphyApi.cwPara[u_idx].tbSize
                 << " tbBuffer = "
                 << static_cast<void *>(
                        ueHarqCtxt[global_uid].randTbBuffUL.Data())
                 << " stream";
    }
  }
  cudaStreamSynchronize(stream);


  // ------------  setup TB buffer and cuphy output buffer ------------ //  May
  // wrap into function Can change DL too.

  std::vector<matx::tensor_t<uint8_t, 1>> tb_buffer(
      cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.nCells);
  std::vector<matx::tensor_t<float, 3>> cuphy_output_tensor(
      cuphy_pdsch_pipeline_ul.asimPdschCuphyApi
          .nCells); // CUPHY_C_16F actually, but failed to compile, I just need
                    // to allocate memory for cuphy //
                    // cuphy::type_traits<CUPHY_C_16F>::type, 3>
  std::vector<cuphyTensorPrm_t> output_data_tensor_prm(
      cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.nCells);

  for (int c = 0; c < cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.nCells; c++) {

    tb_buffer[c].Shallow(matx::make_tensor<uint8_t, 1>(
        {cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.tbSizePerCell[c]},
        matx::MATX_ASYNC_DEVICE_MEMORY));

    for (int u_idx = 0; u_idx < asimPdschCuphyApi.cwPara.size(); u_idx++) {
      int ueGrpPrmIdx = asimPdschCuphyApi.uePara[u_idx].ueGrpPrmIdx;
      int cellPrmIdx = asimPdschCuphyApi.ueGrpPara[ueGrpPrmIdx].cellPrmIdx;
      if (c == cellPrmIdx) {
        uint16_t global_uid = asimPdschCuphyApi.uePara[u_idx].rnti;
        uint32_t tbStartIndex = asimPdschCuphyApi.cwPara[u_idx].tbStartOffset;
        uint32_t tbEndIndex = asimPdschCuphyApi.cwPara[u_idx].tbStartOffset +
                              asimPdschCuphyApi.cwPara[u_idx].tbSize;

        LOG(DEBUG) << "UL: TB buff conctenating CellIdx = " << c
                   << " global_uid = " << static_cast<int>(global_uid)
                   << " tbStartIndex = " << tbStartIndex
                   << " tbEndIndex = " << tbEndIndex
                   << " tbSize = " << asimPdschCuphyApi.cwPara[u_idx].tbSize
                   << " size = " << ueHarqCtxt[global_uid].randTbBuffUL.Size(0)
                   << " tbBuffer = "
                   << static_cast<void *>(
                          ueHarqCtxt[global_uid].randTbBuffUL.Data());

        (matx::slice<1>(tb_buffer[c], {tbStartIndex}, {tbEndIndex}) =
             ueHarqCtxt[global_uid].randTbBuffUL)
            .run(stream);
      }
    }
    cudaStreamSynchronize(stream);

    cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.tbInputPtr[c] =
        tb_buffer[c].Data();

    // output tensor:
    cuphy_output_tensor[c].Shallow(matx::make_tensor<float, 3>(
        {be_config.max_dmrs_ports(), be_config.symbols, be_config.subcarriers},
        matx::MATX_ASYNC_DEVICE_MEMORY, stream));
    (cuphy_output_tensor[c] = 0).run(stream);
    output_data_tensor_prm[c].desc =
        cuphy::tensor_desc(CUPHY_C_16F, be_config.subcarriers,
                           be_config.symbols, be_config.max_dmrs_ports(),
                           cuphy::tensor_flags::align_tight)
            .handle();
    output_data_tensor_prm[c].pAddr = cuphy_output_tensor[c].Data();
    cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.outputTensorPrm[c] =
        output_data_tensor_prm[c];
  }
  cudaStreamSynchronize(stream);

  cuphy_pdsch_pipeline_ul.setupPdschTx(
      stream, cuphy_pdsch_pipeline_ul.asimPdschCuphyApi);
  cudaStreamSynchronize(stream);
  cuphy_pdsch_pipeline_ul.runPdschTx();
  cudaStreamSynchronize(stream);

  // ---------- end pdsch cuphy -----------

  // convert device tensor from CUPHY_C_16F to CUPHY_C_32F
  std::vector<cuphy::tensor_device> deviceTensor_C_16F(
      cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.nCells);
  std::vector<cuphy::tensor_device> deviceTensor_C_32F(
      cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.nCells);

  std::unordered_map<aerialsim::cidType, aerialsim::fd_signal_type>
      tx_fd_signal;

  THROW_IF_FALSE(updated_associations.get_nActiveCells() ==
                 cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.nCells);
  int offset = 0;
  for (int c = 0; c < cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.nCells; c++) {
    deviceTensor_C_16F[c] = cuphy::tensor_device(
        (void *)cuphy_output_tensor[c].Data(), CUPHY_C_16F,
        be_config.subcarriers, be_config.symbols, be_config.max_dmrs_ports(),
        cuphy::tensor_flags::align_tight);

    auto temp = matx::make_tensor<aerialsim::FiltersValueType, 3>(
        {be_config.max_dmrs_ports(), be_config.symbols, be_config.subcarriers},
        matx::MATX_ASYNC_DEVICE_MEMORY, stream);
    deviceTensor_C_32F[c] = cuphy::tensor_device(
        (void *)temp.Data(), CUPHY_C_32F, be_config.subcarriers,
        be_config.symbols, be_config.max_dmrs_ports(),
        cuphy::tensor_flags::align_tight);

    deviceTensor_C_32F[c].convert(deviceTensor_C_16F[c], stream);

    while (((c + offset) < updated_associations.get_nTotalCells()) &&
           updated_associations.assoc_.nActiveUsersInCell(c + offset) == 0) {
      offset++;
    }
    cidType cid = updated_associations.assoc_.cids(c + offset);
    tx_fd_signal.emplace(
        cid,
        matx::make_tensor<aerialsim::FiltersValueType, 3>(
            {be_config.subcarriers, be_config.symbols,
             be_config.max_dmrs_ports()})); // matx::MATX_ASYNC_DEVICE_MEMORY
    (tx_fd_signal[cid] = temp.Permute({2, 1, 0})).run(stream);
  }

  // debug
  // cudaDeviceSynchronize();
  // print(matx::slice<3>(tx_fd_signal[0], {0, 0, 0}, {12, matx::matxEnd,
  // matx::matxEnd}));

  std::unordered_map<aerialsim::cidType, aerialsim::fd_signal_type>
      tx_fd_signal_after_ue_bf;
  if (bf_type == ASIM_BF_SVD) {
    // To revisit when enable UE beamforming
    // this may not work for non-sequential ports
    tx_fd_signal_after_ue_bf =
        generate_after_ue_bf(be_config, updated_associations, schedule,
                             tx_fd_signal, beamformers_ue, stream);
  } else if (bf_type == ASIM_BF_ZF ||
             bf_type ==
                 ASIM_BF_NO_PREC) { // To do: refactor this, let ZF BF also be
                                    // taken care by by beamformers_ue.
    tx_fd_signal_after_ue_bf = tx_fd_signal;
  }

  // extract pusch tf grid for each user based on ports
  // if (pusch)
  auto uid_fd_signal = prepare_tx_tf_pusch(
      be_config, updated_associations, tx_fd_signal_after_ue_bf, schedule,
      filters, layers, ports, bf_type, stream);

  // if (srs)
  // uid_fd_signal += prepare_tx_tf_srs()

  auto rx_fd_signal_all = prepare_ul(be_config, updated_associations, schedule,
                                     filters, uid_fd_signal,
                                     be_config.fft_size, // fs,
                                     seed_.gen(),        // seed
                                     true,               // bool td_channel,
                                     false,              // bool is_disable,
                                     false,              // bool disableNoise
                                     stream);

  auto mRxSignal1 =
      apply_gnb_bf(be_config, updated_associations, rx_fd_signal_all,
                   beamformers_gnb, bf_type, stream);

  CUDA_CHECK_LAST_ERROR();

  // ------------------  cuphy pusch ---------------------- //

  cuphy_pusch_pipeline_ul.reset_buffer();

  // when 4T4R, use all ant for L1 Rx, when 64TR, use max ul stream num for Rx
  auto cuphyRxNum = be_config.getL1PuschRxAntNum();

  // need to permute mRxSignal for cuphy
  auto mRxSignal2 = matx::make_tensor<aerialsim::FiltersValueType, 4>(
      {static_cast<int>(updated_associations.get_nActiveCells()), cuphyRxNum,
       be_config.symbols, be_config.subcarriers},
      matx::MATX_ASYNC_DEVICE_MEMORY, stream); // ,

  if (updated_associations.get_nActiveCells() <
      updated_associations.get_nTotalCells()) {
    MATX_NVTX_START("squeeze", matx::MATX_NVTX_LOG_USER);
    auto squeezed = matx::make_tensor<aerialsim::FiltersValueType, 4>(
        {updated_associations.get_nActiveCells(), be_config.subcarriers,
         be_config.symbols, cuphyRxNum}, // should use ant for 4T4R?
        matx::MATX_ASYNC_DEVICE_MEMORY);

    int active_cidx = 0;
    for (int cidx = 0; cidx < updated_associations.get_nTotalCells(); cidx++) {
      auto cid = updated_associations.get_cid(cidx);

      // Remove cells without any users
      if (updated_associations.assoc_.nUsersInCell(
              updated_associations.get_cidx(cid)) > 0) {
        (matx::slice<3>(
             squeezed, {active_cidx, 0, 0, 0},
             {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd}) =
             matx::slice<3>(mRxSignal1, {cidx, 0, 0, 0},
                            {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                             matx::matxEnd}))
            .run(stream);
        active_cidx++;
      }
    }
    (mRxSignal2 = squeezed.Permute({0, 3, 2, 1})).run(stream);
  } else {
    (mRxSignal2 = mRxSignal1.Permute({0, 3, 2, 1})).run(stream);
  }

  // cudaDeviceSynchronize(); // needed to sync all streams(default_streams[0]);
  // cudaStreamSynchronize(default_streams[0]);

  std::thread write_rx_thread;
  WriteThreadSync<aerialsim::UseDeviceSync> write_sync;

  if (!be_config.rx_ft_grid_dump_file.empty()) {
    auto slot_type = tddPattern.getSlotType(slot);
    const auto stream = getStream();

    if (write_sync.is_device_memory()) {
      // Device memory: async GPU copy to host
      auto hdf5_payload = write_sync.prepare(mRxSignal2, stream);

      // Device memory: use CUDA event for GPU copy
      write_rx_thread =
          std::thread([this, hdf5_payload, &updated_associations, stream,
                       slot_type, event = write_sync.get_event()]() {
            write_rx_ft_grid_to_h5(
                be_config.rx_ft_grid_dump_file, slot, slot_type, hdf5_payload,
                updated_associations.get_ActiveUsers(),
                updated_associations.get_ActiveCells(), stream, event);
          });
    } else {
      // Managed/host memory: use promise/future for CPU copy
      auto hdf5_payload = write_sync.prepare(mRxSignal2);

      write_rx_thread =
          std::thread([this, hdf5_payload, &updated_associations, slot_type]() {
            write_rx_ft_grid_to_h5(be_config.rx_ft_grid_dump_file, slot,
                                   slot_type, hdf5_payload,
                                   updated_associations.get_ActiveUsers(),
                                   updated_associations.get_ActiveCells());
          });
    }
  }

  auto firstPuschSymbol = 2;
  auto lastPuschSymbol = 14;
  auto rx_slice_symbols =
      matx::slice<4>(mRxSignal2, {0, 0, firstPuschSymbol, 0},
                     {matxEnd, matxEnd, lastPuschSymbol, matxEnd});

  // auto rx_pwr_scale_factor = rx_power_scaling(rx_slice_symbols, stream);
  auto is_dl = false;
  auto ueg_prbs_and_layers = derive_ueg_prbs_and_layers(
      updated_associations, cuphy_pdsch_pipeline_ul.asimPdschCuphyApi, schedule,
      is_dl);
  const bool is_beamformed_to_layers =
      bf_type == ASIM_BF_NO_PREC ? false : true;

  // Wait for copy to complete before modifying mRxSignal2
  write_sync.wait();

  auto rx_pwr_scale_factor = rx_power_scaling_by_ueg(
      mRxSignal2, ueg_prbs_and_layers, is_beamformed_to_layers, stream);

  // dynamic param update at phase 1
  std::vector<cudaStream_t> streams(updated_associations.get_nActiveCells(),
                                    stream);
  pycuphy_pusch_pipeline->buildPuschRxInputData(mRxSignal2, streams);

  std::vector<cuphyPuschDmrsPrm_t> dmrsPrmVec(
      cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.ueGrpPara.size());
  // configure pusch dmrs params here. To be configured via yaml
  for (int ueGrpIdx = 0; ueGrpIdx < dmrsPrmVec.size(); ueGrpIdx++) {
    dmrsPrmVec[ueGrpIdx].dmrsAddlnPos = 1;
    dmrsPrmVec[ueGrpIdx].dmrsMaxLen = 2;
    dmrsPrmVec[ueGrpIdx].nDmrsCdmGrpsNoData = 2;
  }
  pycuphy_pusch_pipeline->setupPyAerialPuschDynParamsPhase1(
      be_config, cuphy_pdsch_pipeline_ul.asimPdschCuphyApi, dmrsPrmVec);

  // harq buffer
  cuphyPuschUePrm_t *pUePrms = pycuphy_pusch_pipeline->getCuphyPuschUePrm();
  const cuphyPuschDataOut_t *pCuphyPuschDataOut =
      pycuphy_pusch_pipeline->getCuphyPuschDataOut();
  uint32_t totNumTbs = pCuphyPuschDataOut->totNumTbs;

  // LOG(DEBUG) << "totNumTbs " << totNumTbs
  //             << " totNumCbs " << pCuphyPuschDataOut->totNumCbs
  //             << " totNumPayloadBytes " <<
  //             pCuphyPuschDataOut->totNumPayloadBytes
  //             << " totNumUciSegs " << pCuphyPuschDataOut->totNumUciSegs;

  std::vector<uint8_t *> harqBuffersInOut(totNumTbs);
  uint16_t nUes = cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.uePara.size();
  for (uint16_t ueIdx = 0; ueIdx < nUes; ueIdx++) {
    MATX_NVTX_START("harq buffer ue loop", matx::MATX_NVTX_LOG_USER);
    uint64_t cell_idx = pUePrms[ueIdx].pUeGrpPrm->pCellPrm->cellPrmStatIdx;
    auto global_uid = pUePrms[ueIdx].rnti;
    uint8_t rv[4] = {0, 2, 3, 1};
    uint8_t rvIndex = 0;

    pUePrms[ueIdx].ndi = TX_TYPE_NEW;
    pUePrms[ueIdx].rv = rv[rvIndex];

    if (be_config.ul_harq_enabled) {
      auto global_uidx = (*deploy).get_uidx(global_uid);
      uint8_t TxTypeUl = getTxTypeFromTbErrLastInfoUl(global_uidx, &rvIndex);
      pUePrms[ueIdx].ndi = TxTypeUl;
      pUePrms[ueIdx].rv = rv[rvIndex];

      LOG(DEBUG) << "getTxTypeFromTbErrLastInfoUl global_uidx = " << global_uidx
                 << " rnti = " << global_uid
                 << " TxTypeUl = " << static_cast<int>(TxTypeUl)
                 << " rvIndex = " << static_cast<int>(rvIndex)
                 << " RV = " << static_cast<int>(rv[rvIndex]);
    }

    if (pUePrms[ueIdx].ndi == TX_TYPE_NEW) {
      // Allocate HARQ buffer
      HarqBuffer *hb_ptr = nullptr;
      pUePrms[ueIdx].harqProcessId =
          ueHarqCtxt[global_uid].getFreeHarqProcess(1);

      LOG(DEBUG) << "Allocate HARQ global_uid = " << global_uid
                 << " ueIdx = " << ueIdx
                 << " pid = " << static_cast<int>(pUePrms[ueIdx].harqProcessId)
                 << " h_harqBufferSizeInBytes "
                 << pCuphyPuschDataOut->h_harqBufferSizeInBytes[ueIdx];

      if (ulHpMgr->bucketAllocateBuffer(
              (HarqBuffer **)&hb_ptr,
              pCuphyPuschDataOut->h_harqBufferSizeInBytes[ueIdx],
              pUePrms[ueIdx].rnti, pUePrms[ueIdx].harqProcessId,
              &pUePrms[ueIdx].ndi, cell_idx)) {
        LOG(ERROR) << "bucketAllocateBuffer returned error ueIdx = "
                   << static_cast<int>(ueIdx);
        return;
      }

      // Store the harq buffer address
      harqBuffersInOut[ueIdx] = hb_ptr->getAddr();

      // Update harq context
      ueHarqCtxt[global_uid].setHarqBuffer(1, pUePrms[ueIdx].harqProcessId,
                                           hb_ptr);
      ueHarqCtxt[global_uid].ulHpId =
          pUePrms[ueIdx].harqProcessId; // Store HPID

      LOG(DEBUG) << "New Tx UL global_uid = " << global_uid
                 << " HPID = " << static_cast<int>(pUePrms[ueIdx].harqProcessId)
                 << "  hb_ptr = " << static_cast<void *>(hb_ptr)
                 << " addr = " << static_cast<void *>(hb_ptr->getAddr());

    } else {
      // Re TX
      HarqBuffer *hb_ptr_reTx = nullptr;
      pUePrms[ueIdx].harqProcessId =
          ueHarqCtxt[global_uid].ulHpId; // Retrieve HPID
      hb_ptr_reTx =
          ueHarqCtxt[global_uid].getHarqBuffer(1, pUePrms[ueIdx].harqProcessId);
      if (hb_ptr_reTx) {
        harqBuffersInOut[ueIdx] = hb_ptr_reTx->getAddr();
      } else if (be_config.ul_harq_enabled) {
        LOG(ERROR) << "re-tx HARQ buffer is null for rnti " << global_uid;
        THROW_AERIAL_SIM_EXCEPTION("re-tx HARQ buffer is null for rnti " +
                                   std::to_string(global_uid));
      }
      LOG(DEBUG) << "RE  TX UL dyn_params rnti " << pUePrms[ueIdx].rnti
                 << " hpId = " << static_cast<int>(pUePrms[ueIdx].harqProcessId)
                 << " ndi = " << static_cast<int>(pUePrms[ueIdx].ndi)
                 << " rv = " << static_cast<int>(pUePrms[ueIdx].rv)
                 << " hb_ptr_reTx= " << static_cast<void *>(hb_ptr_reTx);
    }
  }

  // dynamic param update at phase 2
  // LOG(DEBUG) << "setupPyAerialPuschDynParamsPhase2";
  pycuphy_pusch_pipeline->setupPyAerialPuschDynParamsPhase2(harqBuffersInOut);

  // Run estimator
  LOG(DEBUG) << "Running Pyaerial PUSCH Channel estimator";
  pycuphy_pusch_pipeline->runEstimator();
  // Pyaerial based pusch chEst
  const std::vector<cuphy::tensor_ref> &puschChEst =
      pycuphy_pusch_pipeline->getPuschcuPhyChChEst();
  const std::vector<cuphy::tensor_ref> &puschLsChEst =
      pycuphy_pusch_pipeline->getPuschcuPhyChLsChEst();
  const std::vector<cuphy::tensor_ref> &puschDmrsDelayMean =
      pycuphy_pusch_pipeline->getPuschcuPhyChDmrsDelayMean();


  // Run noise estimator
  LOG(DEBUG) << "Running Pyaerial PUSCH Noise estimator";
  pycuphy_pusch_pipeline->runNoiseEstimator();
  // Pyaerial based pusch Noise Estimate
  const cuphy::tensor_ref &puschNoiseVarPreEq =
      pycuphy_pusch_pipeline->getPuschNoiseVarPreEq();
  const cuphy::tensor_ref &puschNoiseIntfEstInterCtaSyncCnt =
      pycuphy_pusch_pipeline->getPuschNoiseIntfEstInterCtaSyncCnt();
  const std::vector<cuphy::tensor_ref> &puschLwInv =
      pycuphy_pusch_pipeline->getPuschLwInv();

  // Run Channel CFo TA estimator
  LOG(DEBUG) << "Running Pyaerial PUSCH CFO TA estimator";
  pycuphy_pusch_pipeline->runCfoTaEstimator();
  // Pyaerial based pusch CFo TA estimations
  const std::vector<cuphy::tensor_ref> &pycuPhyTCfoEstVec =
      pycuphy_pusch_pipeline->getpycuPhyTCfoEstVec();
  const cuphy::tensor_ref &pycuPhytCfoHz =
      pycuphy_pusch_pipeline->getpycuPhytCfoHz();
  const cuphy::tensor_ref &pycuPhytTaEst =
      pycuphy_pusch_pipeline->getpycuPhytTaEst();
  const cuphy::tensor_ref &pycuPhytCfoPhaseRot =
      pycuphy_pusch_pipeline->getpycuPhytCfoPhaseRot();
  const cuphy::tensor_ref &pycuPhytTaPhaseRot =
      pycuphy_pusch_pipeline->getpycuPhytTaPhaseRot();

  // Run channel equalizer
  LOG(DEBUG) << "Running Pyaerial PUSCH Channel equalizer";
  pycuphy_pusch_pipeline->runEqualizer();

  // Pyaerial based pusch equalizer results
  const std::vector<cuphy::tensor_ref> &puschCoef =
      pycuphy_pusch_pipeline->getPuschChEqCoef();
  const std::vector<cuphy::tensor_ref> &puschReeDiagInv =
      pycuphy_pusch_pipeline->getPuschReeDiagInv();
  const std::vector<cuphy::tensor_ref> &puschDataEq =
      pycuphy_pusch_pipeline->getPuschDataEq();
  const std::vector<cuphy::tensor_ref> &puschLLR =
      pycuphy_pusch_pipeline->getPuschLlr();
  const std::vector<cuphy::tensor_ref> &puschLLRCdm1 =
      pycuphy_pusch_pipeline->getPuschLlrCdm1();

  // Run Derate matcher
  LOG(DEBUG) << "Running Pyaerial De Rate Matcher";
  pycuphy_pusch_pipeline->runDeRateMatcher();

  // Run LDPC Decoder
  LOG(DEBUG) << "Running Pyaerial LDPC Decoder";
  void *ldpcDecoderOutput = pycuphy_pusch_pipeline->runLDPCDecoder();

  // Run CRC Checker
  LOG(DEBUG) << "Running Pyaerial CRC Checker";
  pycuphy_pusch_pipeline->runCrcChecker();

  // Run RSRP estimator
  LOG(DEBUG) << "Running Pyaerial RSRP estimator";
  pycuphy_pusch_pipeline->runRsrpEstimator();
  // Get RSRP estimation results
  const cuphy::tensor_ref &pycuPhyRsrp =
      pycuphy_pusch_pipeline->getpycuPhyRsrp();
  cuphy::typed_tensor<CUPHY_R_32F, cuphy::pinned_alloc> tRsrp(
      pycuPhyRsrp.desc().get_info().layout());
  tRsrp.convert(pycuPhyRsrp, pycuphy_pusch_pipeline_stream);

  const cuphy::tensor_ref &pycuPhyNoiseIntVarPostEq =
      pycuphy_pusch_pipeline->getpycuPhyNoiseIntVarPostEq();

  const cuphy::tensor_ref &pycuPhySinrPreEq =
      pycuphy_pusch_pipeline->getpycuPhySinrPreEq();
  cuphy::typed_tensor<CUPHY_R_32F, cuphy::pinned_alloc> tSinrPreEq(
      pycuPhySinrPreEq.desc().get_info().layout());
  tSinrPreEq.convert(pycuPhySinrPreEq, pycuphy_pusch_pipeline_stream);

  const cuphy::tensor_ref &pycuPhySinrPostEq =
      pycuphy_pusch_pipeline->getpycuPhySinrPostEq();
  cuphy::typed_tensor<CUPHY_R_32F, cuphy::pinned_alloc> tSinrPostEq(
      pycuPhySinrPostEq.desc().get_info().layout());
  tSinrPostEq.convert(pycuPhySinrPostEq, pycuphy_pusch_pipeline_stream);

  // copy sinr results to pCuphyPuschDataOut, ideally this is done by pyaerial.
  cudaStreamSynchronize(pycuphy_pusch_pipeline_stream);
  for (uint16_t ueIdx = 0; ueIdx < nUes; ueIdx++) {
    pCuphyPuschDataOut->pSinrPreEq[ueIdx] = tSinrPreEq(ueIdx);
    pCuphyPuschDataOut->pSinrPostEq[ueIdx] = tSinrPostEq(ueIdx);
    LOG(DEBUG) << "ueIdx " << static_cast<int>(ueIdx) << " SinrPreEq "
               << pCuphyPuschDataOut->pSinrPreEq[ueIdx] << " SinrPostEq "
               << pCuphyPuschDataOut->pSinrPostEq[ueIdx] << " RSRP "
               << tRsrp(ueIdx);
  }

  // To dump a particuler slot in Pyaerial PUSCH pipeline
  // if(slot == 29)
  //{
  //  pycuphy_pusch_pipeline->debugDump(slot);
  //}

  // update avg data rate
  std::vector<bool> update_flag(ueTputInfo.size(), 0);

  // Handle the CRC
  for (uint16_t ueIdx = 0; ueIdx < nUes; ueIdx++) {
    MATX_NVTX_START("updateTbErrLastInfoUl", matx::MATX_NVTX_LOG_USER);
    auto global_uid = pUePrms[ueIdx].rnti;
    auto global_ueIdx = (*deploy).get_uidx(global_uid);
    uint32_t offsetsTbCrc = pCuphyPuschDataOut->pStartOffsetsTbCrc[ueIdx];
    uint32_t crc = pCuphyPuschDataOut->pTbCrcs[offsetsTbCrc];
    uint8_t tb_crc_status = !(crc == 0);

    if (be_config.ul_harq_enabled) {
      uint8_t tx_count = updateTbErrLastInfoUl(global_ueIdx, tb_crc_status);

      LOG(DEBUG) << "UL tx_count = " << static_cast<int>(tx_count)
                 << " global_uidx = " << static_cast<int>(global_ueIdx)
                 << " HPID = "
                 << static_cast<int>(pUePrms[ueIdx].harqProcessId);

      if ((tx_count == MAX_HARQ_RE_TX_COUNT) || (!tb_crc_status)) {
        /* CRC pass or MAX HARQ reTX case : Free the HARQ buffer and HARQ Proc
         * ID*/
        LOG(DEBUG) << "Releasing UL HARQ global_uid = "
                   << static_cast<int>(global_uid)
                   << " global_ueIdx = " << static_cast<int>(global_ueIdx);
        ueHarqCtxt[global_uid].freeHarqProcess(1, pUePrms[ueIdx].harqProcessId,
                                               ulHpMgr.get());
        /* Remove it from the global map, so the newDataActUe can be filled as
         * new-tx next time */
        failedHarqStatusMapUl.erase(global_ueIdx);
        ueHarqCtxt[global_uid].ulHpId = -1;
        ueHarqCtxt[global_uid].randTbBuffUL.Reset(nullptr);
      } else {
        // CRC Fail
        addFailedHarqInfoUl(global_ueIdx);
      }

      LOG(DEBUG) << "UL rnti = " << global_uid << " ulTbBuffer = "
                 << static_cast<void *>(
                        ueHarqCtxt[global_uid].randTbBuffUL.Data());

      LOG(DEBUG) << "UL rnti = " << global_uid
                 << " tbErrLastUl_guidx lastTxType = "
                 << static_cast<int>(tbErrLastUl_guidx[global_ueIdx].lastTxType)
                 << " txType = "
                 << static_cast<int>(tbErrLastUl_guidx[global_ueIdx].txType)
                 << " lastTxStatus = "
                 << static_cast<int>(
                        tbErrLastUl_guidx[global_ueIdx].lastTxStatus)
                 << " txStatus = "
                 << static_cast<int>(tbErrLastUl_guidx[global_ueIdx].txStatus)
                 << " tx_count = "
                 << static_cast<int>(tbErrLastUl_guidx[global_ueIdx].tx_count)
                 << " rvIndex = "
                 << static_cast<int>(tbErrLastUl_guidx[global_ueIdx].rvIndex);

    } else {
      ueHarqCtxt[global_uid].freeHarqProcess(1, pUePrms[ueIdx].harqProcessId,
                                             ulHpMgr.get());
      ueHarqCtxt[global_uid].ulHpId = -1;
      ueHarqCtxt[global_uid].randTbBuffUL.Reset(nullptr);
      tbErrLastUl_guidx[global_ueIdx].lastTxType = TX_TYPE_NEW;
      tbErrLastUl_guidx[global_ueIdx].txType = TX_TYPE_NEW;
      tbErrLastUl_guidx[global_ueIdx].lastTxStatus = tb_crc_status;
      tbErrLastUl_guidx[global_ueIdx].txStatus = tb_crc_status;
      tbErrLastUl_guidx[global_ueIdx].tx_count = 1; /* First transmission */
      tbErrLastUl_guidx[global_ueIdx].rvIndex = 0;
    }

    if (crc == 0) {
      ueTputInfo[global_ueIdx].update_ul_tput(
          cuphy_pdsch_pipeline_ul.asimPdschCuphyApi.cwPara[ueIdx].tbSize,
          tddPattern.get_slot_duration(be_config.scs));
      LOG(DEBUG) << "UL CRC success for UE-" << static_cast<int>(global_ueIdx)
                 << " , ueIdx= " << static_cast<int>(ueIdx)
                 << " , updated avg throughput: "
                 << static_cast<int>(ueTputInfo[global_ueIdx].ulAvgTput)
                 << " bps";

    } else {
      ueTputInfo[global_ueIdx].update_ul_tput(
          0, tddPattern.get_slot_duration(be_config.scs));
      LOG(DEBUG) << "UL CRC FAIL for UE-" << static_cast<int>(global_ueIdx)
                 << " , ueIdx= " << static_cast<int>(ueIdx)
                 << " , updated avg throughput: "
                 << static_cast<int>(ueTputInfo[global_ueIdx].ulAvgTput)
                 << " bps";
    }
    update_flag[global_ueIdx] = 1;
  }

  for (int global_ueIdx = 0; global_ueIdx < ueTputInfo.size(); global_ueIdx++) {
    if (update_flag[global_ueIdx] == 0) {
      ueTputInfo[global_ueIdx].update_ul_tput(
          0, tddPattern.get_slot_duration(be_config.scs));
    }
  }

  if (asim_constants::CUMAC_WBSINR_MODE() == cumacWbSinrMode_t::L1_REPORT) {
    updateWbSinrFromL1(DirectionAttribute::UL, nUes, pUePrms,
                       pCuphyPuschDataOut);
  }

  if (write_rx_thread.joinable()) {
    write_rx_thread.join();
  }

  pycuphy_pusch_pipeline->printSlotResults(
      "UL", batch, slot, cuphy_pdsch_pipeline_ul.asimPdschCuphyApi,
      updated_associations, pCuphyPuschDataOut, cids_be_ui_mapping,
      uids_be_ui_mapping);
  pycuphy_pusch_pipeline->cleanup();
  trace_logging(trace, slot, "UL", cuphy_pdsch_pipeline_ul.asimPdschCuphyApi);
  LOG(INFO) << "============== Finish slot " << slot << "  ==============";
}

void BECtrl::addFailedHarqInfo(int crc_failed_global_ueIdx) {
  crcFailedUeList.emplace_back(crc_failed_global_ueIdx);
}

void BECtrl::resetFailedHarqStatus() { crcFailedUeList.clear(); }

/* txType = 0 (re-tx), txType = 1 (New-tx)
 * tb_crc_status = 0 - CRC decoded correctly, 1 - CRC decoding error
 */

uint8_t BECtrl::updateTbErrLastInfo(int global_ueIdx, uint8_t tb_crc_status) {
  uint8_t tx_count = 0;
  if (tbErrLast_guidx.find(global_ueIdx) == tbErrLast_guidx.end()) {
    std::string errorMsg = "\n\nglobal_ueIdx " + std::to_string(global_ueIdx) +
                           " absent in tbErrLast_guidx\n\n";
    THROW_AERIAL_SIM_EXCEPTION(errorMsg);
  }

  // As the transmission is completed increment the tx_count
  tbErrLast_guidx[global_ueIdx].tx_count++;
  tx_count = tbErrLast_guidx[global_ueIdx].tx_count;
  // Update the CRC status
  tbErrLast_guidx[global_ueIdx].txStatus = tb_crc_status;

  // store the last tx Info to fill the tbErrLast for next slot
  tbErrLast_guidx[global_ueIdx].lastTxType =
      tbErrLast_guidx[global_ueIdx].txType;
  tbErrLast_guidx[global_ueIdx].lastTxStatus =
      tbErrLast_guidx[global_ueIdx].txStatus;

  if (tbErrLast_guidx[global_ueIdx].txStatus == TX_STATUS_PASS) {
    // CRC pass
    tbErrLast_guidx[global_ueIdx].txType = TX_TYPE_NEW;
    tbErrLast_guidx[global_ueIdx].tx_count = 0;
    tbErrLast_guidx[global_ueIdx].rvIndex = 0;
  } else {
    // CRC fail
    if (tbErrLast_guidx[global_ueIdx].tx_count < MAX_HARQ_RE_TX_COUNT) {
      tbErrLast_guidx[global_ueIdx].txType = TX_TYPE_RE_TX;
      tbErrLast_guidx[global_ueIdx].rvIndex =
          (tbErrLast_guidx[global_ueIdx].rvIndex + 1) % 4;
    } else // if(tbErrLast_guidx[global_ueIdx].tx_count == MAX_HARQ_RE_TX_COUNT)
    {
      // reached max re-transmissions
      tbErrLast_guidx[global_ueIdx].txType = TX_TYPE_NEW;
      tbErrLast_guidx[global_ueIdx].tx_count = 0;
      tbErrLast_guidx[global_ueIdx].rvIndex = 0;
    }
  }
  return tx_count;
}

uint8_t BECtrl::getTxTypeFromTbErrLastInfo(int global_ueIdx,
                                           uint8_t *pRvIndex) {
  if (tbErrLast_guidx.find(global_ueIdx) == tbErrLast_guidx.end()) {
#ifdef DEBUG_BE_DETAIL
    printf("\nABSENT global_ueIdx = %u in tbErrLast_guidx\n", global_ueIdx);
#endif
    /* rnti Doesn't exists */
    tbErrLast_guidx[global_ueIdx].lastTxType = TX_TYPE_INVALID;
    tbErrLast_guidx[global_ueIdx].txType = TX_TYPE_NEW;
    tbErrLast_guidx[global_ueIdx].lastTxStatus = TX_STATUS_INVALID;
    // tbErrLast_guidx[global_ueIdx].txStatus to be updated after CRC check
    // later
    tbErrLast_guidx[global_ueIdx].tx_count = 0; // Not transmitted yet
    tbErrLast_guidx[global_ueIdx].rvIndex = 0;
  }

  *pRvIndex = tbErrLast_guidx[global_ueIdx].rvIndex;

  return tbErrLast_guidx[global_ueIdx].txType;
}

void BECtrl::telemetryLogging() {

  auto region = DeviceRegion();

  // for UL or DL only
  if (tddPattern.getSlotType(slot) == DL ||
      tddPattern.getSlotType(slot) == UL) {
    bool is_DL = tddPattern.getSlotType(slot) == DL ? 1 : 0;
    asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi =
        is_DL ? prepareDL->cuphy_pdsch_pipeline.asimPdschCuphyApi
              : cuphy_pdsch_pipeline_ul.asimPdschCuphyApi;
    const cuphyPuschDataOut_t *pCuphyPuschDataOut =
        is_DL ? prepareDL->cuphy_pusch_pipeline.getCuphyPuschDataOut()
              : pycuphy_pusch_pipeline->getCuphyPuschDataOut();

    telemetry_logging(be_config, *cellAssociation, telemetry, batch, slot,
                      is_DL, asimPdschCuphyApi, pCuphyPuschDataOut,
                      cids_be_ui_mapping, uids_be_ui_mapping);
  }
}

uint8_t BECtrl::getTxTypeFromTbErrLastInfoUl(int global_ueIdx,
                                             uint8_t *pRvIndex) {
  if (tbErrLastUl_guidx.find(global_ueIdx) == tbErrLastUl_guidx.end()) {
#ifdef DEBUG_BE_DETAIL
    printf("\nUL ABSENT global_ueIdx = %u in tbErrLastUl_guidx\n",
           global_ueIdx);
#endif
    /* rnti Doesn't exists */
    tbErrLastUl_guidx[global_ueIdx].lastTxType = TX_TYPE_INVALID;
    tbErrLastUl_guidx[global_ueIdx].txType = TX_TYPE_NEW;
    tbErrLastUl_guidx[global_ueIdx].lastTxStatus = TX_STATUS_INVALID;
    // tbErrLast_guidx[global_ueIdx].txStatus to be updated after CRC check
    // later
    tbErrLastUl_guidx[global_ueIdx].tx_count = 0; // Not transmitted yet
    tbErrLastUl_guidx[global_ueIdx].rvIndex = 0;
  }

  *pRvIndex = tbErrLastUl_guidx[global_ueIdx].rvIndex;

  return tbErrLastUl_guidx[global_ueIdx].txType;
}

uint8_t BECtrl::updateTbErrLastInfoUl(int global_ueIdx,
                                      uint8_t l1_tb_crc_status) {
  uint8_t tx_count = 0;
  if (tbErrLastUl_guidx.find(global_ueIdx) == tbErrLastUl_guidx.end()) {
    std::string errorMsg = "\n\n UL global_ueIdx " +
                           std::to_string(global_ueIdx) +
                           " absent in tbErrLastUl_guidx\n\n";
    THROW_AERIAL_SIM_EXCEPTION(errorMsg);
  }

  // As the transmission is completed increment the tx_count
  tbErrLastUl_guidx[global_ueIdx].tx_count++;
  tx_count = tbErrLastUl_guidx[global_ueIdx].tx_count;
  // Update the CRC status
  tbErrLastUl_guidx[global_ueIdx].txStatus = l1_tb_crc_status;

  // store the last tx Info to fill the tbErrLast for next slot
  tbErrLastUl_guidx[global_ueIdx].lastTxType =
      tbErrLastUl_guidx[global_ueIdx].txType;
  tbErrLastUl_guidx[global_ueIdx].lastTxStatus =
      tbErrLastUl_guidx[global_ueIdx].txStatus;

  if (tbErrLastUl_guidx[global_ueIdx].lastTxStatus == TX_STATUS_PASS) {
    // CRC PASS
    tbErrLastUl_guidx[global_ueIdx].txType = TX_TYPE_NEW;
    tbErrLastUl_guidx[global_ueIdx].tx_count = 0;
    tbErrLastUl_guidx[global_ueIdx].rvIndex = 0;
  } else {
    // CRC Fail
    if (tbErrLastUl_guidx[global_ueIdx].tx_count < MAX_HARQ_RE_TX_COUNT) {
      tbErrLastUl_guidx[global_ueIdx].txType = TX_TYPE_RE_TX;
      tbErrLastUl_guidx[global_ueIdx].rvIndex =
          (tbErrLastUl_guidx[global_ueIdx].rvIndex + 1) % 4;
    } else {
      // reached max re-transmissions
      tbErrLastUl_guidx[global_ueIdx].txType = TX_TYPE_NEW;
      tbErrLastUl_guidx[global_ueIdx].tx_count = 0;
      tbErrLastUl_guidx[global_ueIdx].rvIndex = 0;
    }
  }

  return tx_count;
}

void BECtrl::addFailedHarqInfoUl(int crc_failed_global_ueIdx) {
  crcFailedUeListUl.emplace_back(crc_failed_global_ueIdx);
}

void BECtrl::resetFailedHarqStatusUl() { crcFailedUeListUl.clear(); }

/* from crcFailedUeListUl update failedHarqStatusMap */
void BECtrl::updateFailedHarqSolParams(
    const cumacScheduler::cuMacSetupInfo_t &cuMacSetupInfo,
    const std::unique_ptr<cumacScheduler::cuMacAllAPIs> &cumacAllAPIs_ptr,
    const std::vector<int> &crcFailedUeList) {

  MATX_NVTX_START("BECtrl::updateFailedHarqSolParams",
                  matx::MATX_NVTX_LOG_USER);

  for (auto &it : crcFailedUeList) {
    int nCoorCellGrps = cuMacSetupInfo.coordinatedCellGrps.size();

    int crc_failed_global_ueIdx = it;

    /* search crc_failed_global_ueIdx in cumacLayerSelApi->setSchdUePerCellTTI
     * to get the mapping in the current slot */
    for (int coor_idx = 0; coor_idx < nCoorCellGrps; coor_idx++) {

      uint8_t numUeSchdPerCellTTI =
          cumacAllAPIs_ptr->cellGrpPrmsGpu[coor_idx]->numUeSchdPerCellTTI;
      uint8_t numUeForGrpPerCell =
          cumacAllAPIs_ptr->cellGrpPrmsGpu[coor_idx]->numUeForGrpPerCell;
      uint16_t nCell = cumacAllAPIs_ptr->cellGrpPrmsGpu[coor_idx]->nCell;

      auto setSchdUePerCellTTI_sizePerCell = [&]() {
        if (massiveMimoMode()) {
          return numUeForGrpPerCell;
        } else {
          return numUeSchdPerCellTTI;
        }
      }();

      for (uint16_t cellIdx = 0; cellIdx < nCell; cellIdx++) {
        for (uint8_t ueIdx_in_tti = 0;
             ueIdx_in_tti < setSchdUePerCellTTI_sizePerCell; ueIdx_in_tti++) {
          /* search the global ue Idx stored in setSchdUePerCellTTI */
          if (cumacAllAPIs_ptr->schdSolGpu[coor_idx]->setSchdUePerCellTTI
                  [cellIdx * setSchdUePerCellTTI_sizePerCell + ueIdx_in_tti] ==
              crc_failed_global_ueIdx) {

            auto searchIndex = [this, crc_failed_global_ueIdx, cellIdx,
                                numUeSchdPerCellTTI,
                                ueIdx_in_tti]() -> uint32_t {
              if (massiveMimoMode()) { // 64TR, cumac uses globle index
                return crc_failed_global_ueIdx;
              } else { // 4TR, cumac uses cellIdx * numUeSchdPerCellTTI +
                       // userIdx
                return cellIdx * numUeSchdPerCellTTI + ueIdx_in_tti;
              }
            }();

            /* Validation with previous failed transmission*/
            if (mapContainsKey(cuMacSetupInfo.failedHarqStatusMap,
                               crc_failed_global_ueIdx)) {
              if ((cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                       .allocSol[1] -
                   cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                       .allocSol[0]) != (cumacAllAPIs_ptr->schdSolGpu[coor_idx]
                                             ->allocSol[2 * searchIndex + 1] -
                                         cumacAllAPIs_ptr->schdSolGpu[coor_idx]
                                             ->allocSol[2 * searchIndex])) {
                const aerialsim::DeploymentInformation<
                    aerialsim::cidType, aerialsim::uidType> &deployment =
                    cuMacSetupInfo.depolyment;
                int global_uid = deployment.uids[crc_failed_global_ueIdx];
                std::string errorMsg = "\nRe-tx rnti " +
                                       std::to_string(global_uid) +
                                       " has PRB allocation mismatch with "
                                       "previous transmission\n\n";
                THROW_AERIAL_SIM_EXCEPTION(errorMsg);
              }
              if (cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                      .mcsSol != cumacAllAPIs_ptr->schdSolGpu[coor_idx]
                                     ->mcsSelSol[searchIndex]) {
                const aerialsim::DeploymentInformation<
                    aerialsim::cidType, aerialsim::uidType> &deployment =
                    cuMacSetupInfo.depolyment;
                int global_uid = deployment.uids[crc_failed_global_ueIdx];
                std::string errorMsg = "\nRe-tx rnti " +
                                       std::to_string(global_uid) +
                                       " has mcs allocation mismatch with "
                                       "previous transmission\n\n";
                THROW_AERIAL_SIM_EXCEPTION(errorMsg);
              }
              if (cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                      .layerSol != cumacAllAPIs_ptr->schdSolGpu[coor_idx]
                                       ->layerSelSol[searchIndex]) {
                const aerialsim::DeploymentInformation<
                    aerialsim::cidType, aerialsim::uidType> &deployment =
                    cuMacSetupInfo.depolyment;
                int global_uid = deployment.uids[crc_failed_global_ueIdx];
                std::string errorMsg = "\nRe-tx rnti " +
                                       std::to_string(global_uid) +
                                       " has layer allocation mismatch with "
                                       "previous transmission\n\n";
                THROW_AERIAL_SIM_EXCEPTION(errorMsg);
              }
            }
            cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                .allocSol[0] = cumacAllAPIs_ptr->schdSolGpu[coor_idx]
                                   ->allocSol[2 * searchIndex];
            cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                .allocSol[1] = cumacAllAPIs_ptr->schdSolGpu[coor_idx]
                                   ->allocSol[2 * searchIndex + 1];
            cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx].mcsSol =
                cumacAllAPIs_ptr->schdSolGpu[coor_idx]->mcsSelSol[searchIndex];
            cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                .layerSol = cumacAllAPIs_ptr->schdSolGpu[coor_idx]
                                ->layerSelSol[searchIndex];
#ifdef DEBUG_BE_DETAIL
            printf("\nUpdate failedHarqStatusMap CRC cellIdx = %u global_ueIdx "
                   "= %u PRGIdx( %d, %d)\n",
                   cellIdx, crc_failed_global_ueIdx,
                   cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                       .allocSol[0],
                   cuMacSetupInfo.failedHarqStatusMap[crc_failed_global_ueIdx]
                       .allocSol[1]);
#endif
            break;
          }
        }
      }
    }
  }
}

// Reset per UE HARQ data
void BECtrl::resetDlUlHarqData(uidType global_ueId) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  ueHarqCtxt[global_ueId].freeAllHarqProcess(dlHpMgr.get(), ulHpMgr.get());
  auto global_ueIdx = (*deploy).get_uidx(global_ueId);
  // DL Intermediate HARQ data reset
  ueHarqCtxt[global_ueId].dlHpId = -1;
  if (ueHarqCtxt[global_ueId].tbBuffer != nullptr) {
    auto cellId = ueHarqCtxt[global_ueId].getCellId();
    cudaFreeAsync(ueHarqCtxt[global_ueId].tbBuffer,
                  prepareDL->streams_[cellId]);
    ueHarqCtxt[global_ueId].tbBuffer = nullptr;
  }
  tbErrLast_guidx.erase(global_ueIdx);
  failedHarqStatusMap.erase(global_ueIdx);
  // UL Intermediate HARQ data reset
  ueHarqCtxt[global_ueId].ulHpId = -1;
  ueHarqCtxt[global_ueId].randTbBuffUL.Reset(nullptr);
  tbErrLastUl_guidx.erase(global_ueIdx);
  failedHarqStatusMapUl.erase(global_ueIdx);
}

void BECtrl::resetDlUlL2Buffers(uidType global_ueId) {

  ueTputInfo[global_ueId].clear();

  // reset SRS WB SNR
  srsWbSnr(global_ueId) = SRS_WB_SNR_INIT;

  // reset cuPHY reported wbSinrArr and wbSinrArrUl
  int start_idx = global_ueId * be_config.ue_panel_el();
  for (int idx = 0; idx < be_config.ue_panel_el(); idx++) {
    if (idx % be_config.ue_panel_el() == 0) {
      wbSinrArr(start_idx + idx) = MCS0_SINR;
      wbSinrArrUl(start_idx + idx) = MCS0_SINR;
    } else {
      wbSinrArr(start_idx + idx) = 0;
      wbSinrArrUl(start_idx + idx) = 0;
    }
  }

  // reset cuMAC buffers
  for (auto &cuMacApis : allAPIsDl_ptr) {
    cuMacApis->reset_buffer_by_uidx(global_ueId, be_config.nprb_group);
  }
  for (auto &cuMacApis : allAPIsUl_ptr) {
    cuMacApis->reset_buffer_by_uidx(global_ueId, be_config.nprb_group);
  }
}
// cleanup entire HARQ data
void BECtrl::eraseDlUlHarqData() {
  for (uint32_t ue_index = 0; ue_index < numUe; ue_index++) {
    // DL Intermediate HARQ data reset
    ueHarqCtxt[ue_index].dlHpId = -1;
    if (ueHarqCtxt[ue_index].tbBuffer != nullptr) {
      auto cellId = ueHarqCtxt[ue_index].getCellId();
      cudaFreeAsync(ueHarqCtxt[ue_index].tbBuffer, prepareDL->streams_[cellId]);
      ueHarqCtxt[ue_index].tbBuffer = nullptr;
    }
    // UL Intermediate HARQ data reset
    ueHarqCtxt[ue_index].ulHpId = -1;
    ueHarqCtxt[ue_index].randTbBuffUL.Reset(nullptr);

    ueTputInfo[ue_index].clear();
    ueHarqCtxt[ue_index].clear(dlHpMgr.get(), ulHpMgr.get());
  }
  tbErrLast_guidx.clear();
  failedHarqStatusMap.clear();

  tbErrLastUl_guidx.clear();
  failedHarqStatusMapUl.clear();
}

void BECtrl::updateWbSinrFromL1(DirectionAttribute slotType,
                                asim_cuphy::getCuphyPuschApi &asimPuschCuphyApi,
                                asim_cuphy::_puschDataOutBuffers &dataOut,
                                int cuphyRxAnt) {

  for (int u_idx = 0; u_idx < asimPuschCuphyApi.uePara.size(); u_idx++) {

    int global_uidx = asimPuschCuphyApi.uePara[u_idx].rnti;

    // re-interpret the SINR reported by cuphy
    float sinrPostEq = dataOut.bSinrPostEq[u_idx];

    if (slotType == DL) {
      wbSinrArr(global_uidx * be_config.ue_panel_el()) =
          pow(10.0, sinrPostEq / 10);
    } else if (slotType == UL) {
      wbSinrArrUl(global_uidx * be_config.ue_panel_el()) =
          pow(10.0, sinrPostEq / 10);
    } else {
      THROW_AERIAL_SIM_EXCEPTION("Slot Type not supported!");
    }
  }
}

void BECtrl::updateWbSinrFromL1(DirectionAttribute slotType, uint32_t numUEs,
                                cuphyPuschUePrm_t *pUePrms,
                                const cuphyPuschDataOut_t *pCuphyPuschDataOut) {
  for (int u_idx = 0; u_idx < numUEs; u_idx++) {
    uint16_t global_uidx = pUePrms[u_idx].rnti;

    // re-interpret the SINR reported by cuphy
    float sinrPostEq = pCuphyPuschDataOut->pSinrPostEq[u_idx];
    // LOG(DEBUG) << "updateWbSinrFromL1 : rnti " <<
    // static_cast<int>(global_uidx) << " sinrPostEq " << sinrPostEq;

    if (slotType == DL) {
      wbSinrArr(global_uidx * be_config.ue_panel_el()) =
          pow(10.0, sinrPostEq / 10);
    } else if (slotType == UL) {
      wbSinrArrUl(global_uidx * be_config.ue_panel_el()) =
          pow(10.0, sinrPostEq / 10);
    } else {
      THROW_AERIAL_SIM_EXCEPTION("Slot Type not supported!");
    }
  }
}

void BECtrl::batchBoundaryCleanup() {

  auto region = DeviceRegion();

#ifdef DEBUG_BE_DETAIL
  printf("\nExecuting batchBoundaryCleanup\n");
#endif
  /* Initialize memory & data structures*/
  eraseDlUlHarqData();
  cellAssociation.reset();

  (postEqSinrArr = MCS0_SINR).run();
  (postEqSinrArrUl = MCS0_SINR).run();

  (srsWbSnr = SRS_WB_SNR_INIT).run();

  for (int idx = 0; idx < numUe * be_config.ue_panel_el(); idx++) {
    // wbSinr[uIdx*nUeAnt + 0] entries should be initialized to 0.3491. But for
    // the rest wbSinr[uIdx*nUeAnt + layerIdx], layerIdx = 1, …, nUeAnt-1 assign
    // to 0
    if (idx % be_config.ue_panel_el() == 0) {
      wbSinrArr(idx) = MCS0_SINR; // only set SINR
      wbSinrArrUl(idx) = MCS0_SINR;
    } else {
      wbSinrArr(idx) = 0;
      wbSinrArrUl(idx) = 0;
    }
  }

  (prioWeightActUe = 0).run();
  (prioWeightActUeUl = 0).run();
  csiActUe.reset(nullptr);
  csiActUeUl.reset(nullptr);

  estimatedChannels.reset();

  cudaDeviceSynchronize();
}

aerialsim::ranConfigDb BECtrl::getRanConfigDb() const {
  ranConfigDb ran_config_db;
  ran_config_db.tdd_pattern = tddPattern.get_pattern_str();

  const uint32_t slot_num = tddPattern.get_pattern_str().size();
  for (int slot = 0; slot < slot_num; slot++) {
    if (tddPattern.is_SRS_slot(slot)) {
      ran_config_db.srs_slots.push_back(slot);
    }
    if (tddPattern.is_PUSCH_slot(slot)) {
      ran_config_db.pusch_slots.push_back(slot);
    }
  }
  ran_config_db.dl_harq_enabled = be_config.dl_harq_enabled;
  ran_config_db.ul_harq_enabled = be_config.ul_harq_enabled;
  ran_config_db.beamforming_csi =
      be_config.csi_type_to_string(be_config.beamformers_CSI);
  ran_config_db.mac_csi = be_config.csi_type_to_string(be_config.MAC_CSI);
  ran_config_db.pusch_channel_est =
      be_config.pusch_ch_est_type_to_string(be_config.pusch_channel_estimation);
  ran_config_db.srs_channel_est = be_config.enumToString(
      be_config.srs_channel_estimation, be_config.srsChEstEnumMap);
  ran_config_db.scheduler_mode =
      be_config.mcs_mode_to_string(be_config.MCS_MODE);
  ran_config_db.mu_mimo_enabled = massiveMimoMode();
  ran_config_db.dl_srs_snr_thr = be_config.dl_srs_snr_thr;
  ran_config_db.ul_srs_snr_thr = be_config.ul_srs_snr_thr;
  ran_config_db.dl_chan_corr_thr = be_config.dl_chan_corr_thr;
  ran_config_db.ul_chan_corr_thr = be_config.ul_chan_corr_thr;
  ran_config_db.beamforming_enabled = massiveMimoMode();
  ran_config_db.bf_grp_level =
      be_config.bf_grp_level_type_to_string(be_config.bf_grp_level);

  return ran_config_db;
};
