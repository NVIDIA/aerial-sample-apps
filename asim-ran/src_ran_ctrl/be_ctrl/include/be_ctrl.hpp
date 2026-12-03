// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ASIM_BE_CTRL_H
#define ASIM_BE_CTRL_H

#include <cstdint>
#include <string>
#include <vector>
#include "ue_harq_info.hpp"
#include "asim.hpp"
#include "asim_build.hpp"
#include "prepare_dl_gpu.h"

#include "trace_logging.hpp"
#include "asim_pycuphy_pusch.hpp"
#include "generate_schedule_gpu.h"
#include "prepare_ul.hpp"
#include "logger.hpp"
#include "asim_srs_scheduler.hpp"
#include "asim_common_utils.hpp"
#include "srs_utils.hpp"
#include "be_ctrl_utils.hpp"

namespace py = pybind11;

namespace aerialsim {

struct uegPrbsAndLayers final {
  int virtual_cidx{};
  int ueg_idx_in_cidx{};
  int start_prb{};
  int end_prb{};
  int n_layers{}; // total number of layers in the UEG
};

auto ASIM_EXPORT derive_ueg_prbs_and_layers(
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations,
    const asim_cuphy::getCuphyPdschApi &asimPdschApi,
    const aerialsim::Schedule<int> &schedule, const bool is_dl);

std::vector<std::vector<float>> ASIM_EXPORT rx_power_scaling_by_ueg(
    matx::tensor_t<aerialsim::ChannelsValueType, 4> &mRxSignal,
    const std::vector<std::vector<uegPrbsAndLayers>> &ueg_prbs_and_layers,
    const bool is_beamformed_to_layers, cudaStream_t stream = nullptr);

class TDDPattern {
public:
  /* Read only first 10 chars. If a char is not D/d, S/s nor U/u, set as D*/
  void setPattern(std::string &s, const bool enable_training) {
    allDownlink = true;
    allUplink = true;
    if (s.size() > 10)
      s.resize(10);

    uint32_t i = 0;
    for (; i < s.size(); i++) {
      if (s[i] == 'U' || (s[i] == 'u')) {
        pattern[i] = pattern[i + 10] = UL;
        allDownlink = false;
      } else if (s[i] == 'S' || s[i] == 's') {
        pattern[i] = pattern[i + 10] = S;
        allDownlink = false;
        allUplink = false;
      } else {
        pattern[i] = pattern[i + 10] = DL;
        allUplink = false;
      }
    }
    while (i < 10) {
      pattern[i] = DL;
      pattern[i + 10] = DL;
      i++;
      allUplink = false;
    }

    if (enable_training) {
      validate_pattern_for_training();
    }

    // In non-training mode: all S slots for SRS and all U slots for PUSCH
    // in training mode, the first SU or UU slots are for SRS.
    int index = -1; // index of first S or U slot
    for (i = 0; i < 10; i++) {
      if ((pattern[i] == S || pattern[i] == UL) && index == -1) {
        index = i;
      }
      if (pattern[i] == S) {
        has_srs[i] = has_srs[i + 10] = true;
      } else if (pattern[i] == UL) {
        if (enable_training && ((i == index + 1) || (i == index))) {
          has_srs[i] = has_srs[i + 10] = true;
        } else {
          has_pusch[i] = has_pusch[i + 10] = true;
        }
      }
    }
  }

  [[nodiscard]] uint8_t getSlotType(const uint32_t slot) const {
    return pattern[slot % pattern.size()];
  }

  [[nodiscard]] std::string get_pattern_str() const {
    std::string temp;
    for (const auto i : pattern) {
      switch (i) {
      default:
        THROW_AERIAL_SIM_EXCEPTION(
            fmt::format("{}: Invalid pattern type: {}", __FUNCTION__, i));
      case UL:
        temp += "U";
        break;
      case DL:
        temp += "D";
        break;
      case S:
        temp += "S";
      }
    }
    return temp;
  }

  void printPattern() const {

    std::string srs;
    for (const auto i : has_srs) {
      srs += (i ? '1' : '0');
    }
    std::string pusch;
    for (const auto i : has_pusch) {
      pusch += (i ? '1' : '0');
    }
    LOG(INFO) << "TDD pattern: " << get_pattern_str();
    LOG(INFO) << "SRS slot:    " << srs;
    LOG(INFO) << "PUSCH slot:  " << pusch;
  }

  // when training enabled, need to have at least 2 consecutive U slots or S + U
  // in every 10 slots for SRS
  void validate_pattern_for_training() const {
    bool valid = false;
    for (int i = 0; i < 10; i++) {
      if (pattern[i] == S && pattern[i + 1] == UL) {
        valid = true;
        break;
      }
      if (pattern[i] == UL && pattern[i + 1] == UL) {
        valid = true;
        break;
      }
    }
    if (!valid) {
      LOG(ERROR) << "Training enabled, need to have at least 2 consecutive U "
                    "slots, or consecutive S and U in every 10 slots";
    }
  }

  [[nodiscard]] bool is_SRS_slot(const uint32_t slot) const {
    return has_srs[slot % has_srs.size()];
  }
  [[nodiscard]] bool is_PUSCH_slot(const uint32_t slot) const {
    return has_pusch[slot % has_srs.size()];
  }

  // check if "slot" is the first SRS slot in a subframe (10 slots)
  [[nodiscard]] bool is_first_SRS(const uint32_t slot) const {

    const uint32_t slotInSubrame = slot % 10;
    THROW_IF_FALSE(has_srs[slotInSubrame] == true);

    bool first_s = true;
    for (int i = 0; i < slotInSubrame; i++) {
      if (has_srs[i]) {
        first_s = false;
        break;
      }
    }
    return first_s;
  }

  [[nodiscard]] uint32_t get_UL_slot_num_per_frame() const {
    uint32_t cnt = 0;
    THROW_IF_FALSE(pattern.size() == 20);
    for (const auto i : pattern) {
      if (i == UL) {
        cnt++;
      }
    }
    return cnt;
  }

  [[nodiscard]] uint32_t get_SRS_slot_num_per_frame() const {
    uint32_t cnt = 0;
    THROW_IF_FALSE(has_srs.size() == 20);
    for (auto &i : has_srs) {
      if (i) {
        cnt++;
      }
    }
    return cnt;
  }

  [[nodiscard]] float get_slot_duration(const float scs) const {

    THROW_IF_FALSE(scs == 30000); // Assumption: only for numerology 1
    return 0.0005;
  }

  bool allDownlink = false;
  bool allUplink = false;

private:
  std::array<uint8_t, 20> pattern{};
  std::array<bool, 20> has_srs{};
  std::array<bool, 20> has_pusch{};
};

struct FeConfig final {
  uint32_t numTx{};
  uint32_t numRx{};
  uint32_t numBatch{};
  uint32_t numSlots{};
  float subcarrierSpacing{};
  float frequencyCenter{};
  std::vector<float> gnbPower;
  uint32_t gnbBw{};
  std::vector<float> uePower;
  int gnb_panel_nh{};
  int gnb_panel_nv{};
  int ue_panel_nh{};
  int ue_panel_nv{};
  int fftSize{};
  bool enable_training{};
  uint32_t samples_per_slot = 1;
  std::vector<std::vector<uint16_t>> duRuAssoc;
  std::vector<uint32_t> cids_be_ui_mapping;
  std::vector<uint32_t> uids_be_ui_mapping;
  std::vector<uint32_t> duids_be_ui_mapping;
  std::vector<float> bler_target;
  bool dual_polarized_rx{};
  bool dual_polarized_tx{};
  uint32_t max_num_paths_per_ant_pair{};
};

// new type for region control
struct BEDeviceRegion final {
  int device{}; // other device
  int be_device{};
  bool same{}; // are the devices the same
  explicit BEDeviceRegion(int be_dev, int current_device = -1)
      : device(current_device), be_device(be_dev) {
    // if no device is selected we'll find the current device and store it
    if (device == -1) {
      auto error = cudaGetDevice(&device);
      THROW_IF_FALSE(error == cudaSuccess);
    }

    // set the device to the designated device if they are not the same
    same = device == be_device;
    if (!same)
      cudaSetDevice(be_device);
  }

  ~BEDeviceRegion() {
    if (!same)
      cudaSetDevice(device);
  }

  struct devices {
    int fe_device = -1;
    int be_device = -1;
  };

  [[nodiscard]] auto get_devices() {
    devices dev = {.fe_device = device, .be_device = be_device};

    THROW_IF_FALSE(dev.fe_device != -1 && dev.be_device != -1);

    return dev;
  }

  template <typename T, int rank, typename SourceType>
  [[nodiscard]] auto make_boundary_tensor(SourceType *source_data,
                                          const matx::index_t (&size)[rank]) {
    if (same) {
      // make tensor on same device
      return matx::make_tensor<T, rank>(
          reinterpret_cast<T *>(source_data), // data pointer
          size);
    }
    // make tensor on the backend device
    auto ret = matx::make_tensor<T, rank>(size);
    if (const auto result = cudaMemcpyPeerAsync(
            ret.Data(), be_device, source_data, device, ret.Bytes());
        result != cudaSuccess) {
      THROW_AERIAL_SIM_EXCEPTION(
          fmt::format("Failed to cudaMemcpyPeerAsync in make_boundary_tensor, "
                      "cuda error {}",
                      +result));
    }
    cudaDeviceSynchronize();
    return ret;
  }
};

ASIM_EXPORT void logGPUMemUsage(const std::string &log_prefix,
                                const BEDeviceRegion::devices &dev = {});

void ASIM_EXPORT checkEmpiricalMemUsage(
    const Config &be_config, const TDDPattern &tddPattern, uint32_t numRu,
    uint32_t numUe, uint32_t samples_per_slot, const bool dual_polarized_rx,
    const bool dual_polarized_tx, const uint32_t max_num_paths_per_ant_pair,
    size_t free_byte, size_t total_byte);

class BECtrl final {
public:
  TDDPattern tddPattern;
  Config be_config{};
  std::vector<telemetryData> telemetry;
  std::vector<csiReport> csi_report;

  ASIM_EXPORT explicit BECtrl(const FeConfig &feConfig,
                               const std::string &ctrl_config_path);
  // rule of 5 since we define a custom destructor
  ASIM_EXPORT ~BECtrl();
  BECtrl(const BECtrl &) = delete;
  BECtrl &operator=(const BECtrl &) = delete;
  BECtrl(BECtrl &&) = delete;
  BECtrl &&operator=(BECtrl &&) = delete;

  void ASIM_EXPORT setup();
  ASIM_EXPORT ranConfigDb getRanConfigDb() const;
  void ASIM_EXPORT
  initCellAssociation(std::vector<matx::tensor_t<ChannelsValueType, 5>> &cfr);
  void ASIM_EXPORT
  periodicAssociation(std::vector<matx::tensor_t<ChannelsValueType, 5>> &cfr,
                      std::vector<std::vector<uint32_t>> &selectedRxList);
  void ASIM_EXPORT periodicCqiUpdate(
      const std::vector<matx::tensor_t<ChannelsValueType, 5>> &cfr,
      const std::vector<std::vector<uint32_t>> &selectedRxList);
  void ASIM_EXPORT
  ueSelection(std::vector<std::vector<uint32_t>> &selectedRxList);
  void ASIM_EXPORT ueListForPeriodicCfrUpdate(
      std::vector<std::vector<uint32_t>> &periodicCfrList);
  std::vector<std::vector<uint32_t>> ASIM_EXPORT schedule(
      std::vector<matx::tensor_t<ChannelsValueType, 5>> &cfr,
      const std::vector<std::vector<uint32_t>> &candidateUeList, bool flag);
  void ASIM_EXPORT
  runPhyAndChanEmu(std::vector<matx::tensor_t<ChannelsValueType, 5>> &cfr,
                   const std::vector<std::vector<uint32_t>> &scheduledRxList);
  void schedule_dl(
      const std::vector<std::vector<uint32_t>> &selectedRxList, uint32_t du_idx,
      Schedule<int> &schedule, Mcss<int, McssValueType> &mcss,
      Layers<cidType, uidType, LayersValueType> &layers,
      Ports<cidType, uidType, PortsValueType> &ports,
      const Channels<ChannelsValueType, int, int, CfrType::BE> &channels);
  void schedule_ul(
      const std::vector<std::vector<uint32_t>> &selectedRxList, uint32_t du_idx,
      Schedule<int> &schedule, Mcss<int, McssValueType> &mcss,
      Layers<cidType, uidType, LayersValueType> &layers,
      Ports<cidType, uidType, PortsValueType> &ports,
      const Channels<ChannelsValueType, int, int, CfrType::BE> &channels);
  void ASIM_EXPORT
  srs_manager(const Associations<cidType, uidType> &associations);
  std::tuple<std::unordered_map<uidType, fd_signal_type>,
             std::vector<cuphyUeSrsTxPrm_t>>
      ASIM_EXPORT gen_srs_tx_tf();
  void srs_rx(const Associations<cidType, uidType> &associations,
              const matx::tensor_t<FiltersValueType, 4> &data_rx,
              const std::vector<cuphyUeSrsTxPrm_t> &ueSrsTxPrm,
              const cudaStream_t &srsRxCudaStream);
  void channelEmulation(
      const Schedule<int> &schedule_, const Mcss<int, McssValueType> &mcss_,
      const Layers<cidType, uidType, LayersValueType> &layers_,
      const Ports<cidType, uidType, PortsValueType> &ports_,
      const Channels<ChannelsValueType, int, int, CfrType::BE> &channels_be,
      const Channels<ChannelsValueType, int, int, CfrType::FE> &channels_fe);
  void channelEmulationPyUl(
      const Schedule<int> &schedule, const Mcss<int, McssValueType> &mcss,
      const Layers<cidType, uidType, LayersValueType> &layers,
      const Ports<cidType, uidType, PortsValueType> &ports,
      const Channels<ChannelsValueType, int, int, CfrType::BE> &channels_be,
      const Channels<ChannelsValueType, int, int, CfrType::FE> &channels_fe);
  void updateUeThroughput(std::vector<bool> &crc_success_ue_list);
  void addFailedHarqInfo(int crc_failed_global_ueIdx);
  void resetFailedHarqStatus();
  [[nodiscard]] uint8_t updateTbErrLastInfo(int global_ueIdx,
                                            uint8_t l1_tb_crc_status);
  [[nodiscard]] uint8_t getTxTypeFromTbErrLastInfo(int global_ueIdx,
                                                   uint8_t *pRvIndex);
  void ASIM_EXPORT telemetryLogging();
  void ASIM_EXPORT batchBoundaryCleanup();
  [[nodiscard]] uint8_t getTxTypeFromTbErrLastInfoUl(int global_ueIdx,
                                                     uint8_t *pRvIndex);
  [[nodiscard]] uint8_t updateTbErrLastInfoUl(int global_ueIdx,
                                              uint8_t l1_tb_crc_status);
  void addFailedHarqInfoUl(int crc_failed_global_ueIdx);
  void resetFailedHarqStatusUl();
  void updateFailedHarqSolParams(
      const cumacScheduler::cuMacSetupInfo_t &cuMacSetupInfo,
      const std::unique_ptr<cumacScheduler::cuMacAllAPIs> &cumacAllAPIs_ptr,
      const std::vector<int> &crcFailedUeList);
  // Reset per UE HARQ data
  void resetDlUlHarqData(uidType global_ueId);
  // Reset per UE L2 buffers
  void resetDlUlL2Buffers(uidType global_ueId);
  // cleanup entire HARQ data
  void eraseDlUlHarqData();

  void updateWbSinrFromL1(DirectionAttribute slotType,
                          asim_cuphy::getCuphyPuschApi &asimPuschCuphyApi,
                          asim_cuphy::_puschDataOutBuffers &dataOut,
                          int cuphyRxAnt);
  void updateWbSinrFromL1(DirectionAttribute slotType, uint32_t numUEs,
                          cuphyPuschUePrm_t *pUePrms,
                          const cuphyPuschDataOut_t *pCuphyPuschDataOut);
  void print_associations() const { (*cellAssociation).Print(); }
  [[nodiscard]] uint32_t getTotalAssociatedUsers() const {
    return cellAssociation->assoc_.nTotalAssociatedUsers;
  }
  [[nodiscard]] int32_t getParentCell(uint32_t ueId) {
    return ueHarqCtxt[ueId].getCellId();
  }
  [[nodiscard]] int getRanGpuId() const { return BEDevice; }
  auto DeviceRegion() const { return BEDeviceRegion(BEDevice, originalDevice); }

  [[nodiscard]] uint32_t ASIM_EXPORT getNumUe() const { return numUe; }
  void ASIM_EXPORT applyTADelay(
      const std::vector<matx::tensor_t<float, 1>> &all_tau_mins,
      std::vector<matx::tensor_t<aerialsim::ChannelsValueType, 5>> &cfr_tensors,
      const std::vector<std::vector<uint32_t>> &selectedRxList);
  void ASIM_EXPORT setSlot(const uint32_t s) { slot = s; }
  void ASIM_EXPORT setBatch(const uint32_t b) { batch = b; }
  [[nodiscard]] uint32_t ASIM_EXPORT getBatch() const { return batch; }
  void dump_trace(const std::string &filename) const {
    std::ofstream file(filename);
    file << trace.dump(
        4); // '4' specifies indentation level for pretty printing
    file.close();
  }
  [[nodiscard]] bool ASIM_EXPORT periodicCfrUpdateRequired() const {

    // If all D or all U, return true only for slot=0/1. Else return true for
    // all U slots
    return ((tddPattern.allDownlink || tddPattern.allUplink) &&
            (slot % 20 == 0 || slot % 20 == 1)) ||
           (!tddPattern.allUplink && tddPattern.getSlotType(slot) == UL);
  }
  void ueSelection(uint32_t du_id, const bool is_dl,
                   std::vector<std::vector<uint16_t>> &ueList);
  void printBeUiMapping() const noexcept;

  [[nodiscard]] cudaStream_t getStream() const { return stream; }

  [[nodiscard]] bool massiveMimoMode() const {
    return (be_config.gnb_panel_el() == 64);
  }

  [[nodiscard]] bool use_single_antenna_pair_for_periodic_cfrs() {
    if (ENABLE_CQI_CALC_BY_PERIODIC_CFR) {
      return false;
    } else {
      // DRL MCS selection requires periodic CFRs for CQI updates
      return be_config.MCS_MODE != Config::link_adaptation_mode::DRL;
    }
  }

  void run_periodic_cqi_update(
      const std::vector<matx::tensor_t<ChannelsValueType, 5>> &periodicCfr,
      const std::vector<std::vector<uint32_t>> &selected_rx_indices) {
    if (ENABLE_CQI_CALC_BY_PERIODIC_CFR) {
      RETHROW_IF_EXCEPTION(periodicCqiUpdate(periodicCfr, selected_rx_indices));
    }
  }

private:
  int BEDevice = 0;
  int originalDevice = 0;
  uint32_t slotsPerDuration = 0;
  uint32_t batch = 0;
  uint32_t slot = 0;
  uint32_t numUe = 0;
  uint32_t numRu = 0;
  uint32_t numDu = 0;
  uint32_t numPrbGrps = 0;
  uint32_t subcarriers = 0;
  uint32_t gnbBw = 0;
  asimBeamformingMethod_t bf_type{};
  std::vector<cidType> cids;
  std::vector<uidType> ueIds;
  std::vector<UeHarqContext> ueHarqCtxt;
  std::unique_ptr<HarqPoolManager> dlHpMgr;
  std::unique_ptr<HarqPoolManager> ulHpMgr;

  asimSchedulerMode_t schedulerMode = CUMAC_SCHEDULER_PF;

  uint8_t cuMacPrecodingScheme{};

  std::vector<std::vector<uint32_t>> cellUeAssoc;
  std::shared_ptr<Associations<cidType, uidType>> cellAssociation;
  std::unique_ptr<DeploymentInformation<uidType, uidType>> deploy;
  std::unique_ptr<PrepareDl> prepareDL;
  matx::tensor_t<float, 1> postEqSinrArr;
  matx::tensor_t<float, 1> wbSinrArr;
  matx::tensor_t<uint16_t, 1> prioWeightActUe;
  cumac_csi_buffer csiActUe;
  std::vector<float> blerTargetActUe;

  std::vector<UeTputInfo> ueTputInfo;
  std::vector<std::vector<uint16_t>> selectedUeList;
  std::vector<std::vector<uint16_t>> duRuAssoc; //[du_idx][ru_idx]

  std::vector<std::vector<uint16_t>> coordinatedCellGrps;

  nlohmann::json trace;

  // DL HARQ intermediate data structures
  std::vector<int> crcFailedUeList;
  // map {global ue index ->  HarqData{ allocSol, mcsSelSol, layerSelSol}}
  std::unordered_map<int, HarqData> failedHarqStatusMap;
  // map {global ueIdx -> TxData{Tx type (0 = re-tx, 1 = new-Tx),tx status (0 -
  // CRC decoded correctly, 1 - CRC decoding error)) for the UEs with CRC Error
  std::unordered_map<uint32_t, TxData> tbErrLast_guidx;

  // UL HARQ intermediate data structures
  std::vector<int> crcFailedUeListUl;
  // map {global ue index ->  HarqData{ allocSol, mcsSelSol, layerSelSol}}
  std::unordered_map<int, HarqData> failedHarqStatusMapUl;
  // map {global ueIdx -> TxData{Tx type (0 = re-tx, 1 = new-Tx),tx status (0 -
  // CRC decoded correctly, 1 - CRC decoding error)) for the UEs with CRC Error
  std::unordered_map<uint32_t, TxData> tbErrLastUl_guidx;

  // the schedule solution per slot
  struct schedule_solution_t {
    std::unique_ptr<aerialsim::Schedule<int>> schedule;
    std::unique_ptr<aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                                      aerialsim::LayersValueType>>
        layers;
    std::unique_ptr<aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                                     aerialsim::PortsValueType>>
        ports;
    std::unique_ptr<aerialsim::Mcss<int, aerialsim::McssValueType>> mcss;
  } schedule_solution;

  //---------------  UL -------------------------------
  // buffers for cuMAC
  matx::tensor_t<float, 1> postEqSinrArrUl;
  matx::tensor_t<float, 1> wbSinrArrUl;
  matx::tensor_t<uint16_t, 1> prioWeightActUeUl;
  cumac_csi_buffer csiActUeUl;
  matx::tensor_t<float, 1> srsWbSnr;
  std::vector<float> blerTargetActUeUl;

  asim_cuphy::PdschPipeline cuphy_pdsch_pipeline_ul =
      asim_cuphy::PdschPipeline();
  asim_cuphy::PuschPipeline cuphy_pusch_pipeline_ul =
      asim_cuphy::PuschPipeline();

  cudaStream_t pycuphy_pusch_pipeline_stream = nullptr;
  std::unique_ptr<asim_cuphy::PycuphyPuschPipeline> pycuphy_pusch_pipeline;

  std::unique_ptr<asim_cuphy::SrsTxPipeline> cuphy_srs_tx_pipeline_ul_ptr;
  std::unique_ptr<asim_cuphy::SrsRxPipeline> cuphy_srs_rx_pipeline_ul_ptr;
  cudaStream_t cuphy_srs_rx_pipeline_stream = nullptr;

  cudaStream_t cumac_drl_stream = nullptr;

  // ------------ cuMac UL-------------------------------
  // all modules uses 1 set APIs
  std::vector<std::unique_ptr<cumacScheduler::cuMacAllAPIs>> allAPIsUl_ptr;

  // 4T4R: ueSelect, prbAlloc, layers
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSelectApi>>
      ueSelectApiUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSelect<0>>> ueSelectUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacPrbAllocApi>>
      prbAllocApiUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacPrbAlloc<0>>> prbAllocUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacLayerSelApi>>
      layersApiUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacLayerSel<0>>> layerSelUl_ptr;

  // 64T64R: ueSort, ueGrp
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSortApi>> ueSortApiUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSort>> ueSortUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeGrpApi>> ueGrpApiUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeGrp>> ueGrpUl_ptr;

  // common
  std::vector<std::unique_ptr<cumacScheduler::cuMacMcsApi>> mcsApiUl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacMcs<0>>> cumacMcsUl_ptr;
  //------------------------------------------------------

  // ------------ cuMac DL-------------------------------
  std::vector<std::unique_ptr<cumacScheduler::cuMacAllAPIs>> allAPIsDl_ptr;

  // 4T4R: ueSelect, prbAlloc, layers
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSelectApi>>
      ueSelectApiDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSelect<0>>> ueSelectDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacPrbAllocApi>>
      prbAllocApiDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacPrbAlloc<0>>> prbAllocDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacLayerSelApi>>
      layersApiDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacLayerSel<0>>> layerSelDl_ptr;

  // 64T64R: ueSort, ueGrp
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSortApi>> ueSortApiDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeSort>> ueSortDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeGrpApi>> ueGrpApiDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacUeGrp>> ueGrpDl_ptr;

  // common:
  std::vector<std::unique_ptr<cumacScheduler::cuMacMcsApi>> mcsApiDl_ptr;
  std::vector<std::unique_ptr<cumacScheduler::cuMacMcs<0>>> cumacMcsDl_ptr;


  // ------------ SRS manager-----------------------------
  std::vector<std::unique_ptr<cumacSrsScheduler::srsSchedulerApi>>
      srsSchedulerApi_ptr;
  std::vector<std::unique_ptr<cumacSrsScheduler::srsScheduler>>
      srsScheduler_ptr;
  EstimatedChannels<Channels<ChannelsValueType, uidType, cidType, CfrType::BE>>
      estimatedChannels;

  //------------------------------------------------------
  std::vector<uint32_t> cids_be_ui_mapping;
  std::vector<uint32_t> uids_be_ui_mapping;
  std::vector<uint32_t> duids_be_ui_mapping;
  bool enable_training{};
  asim::seed_generator<uint64_t> seed_{1};
  cudaStream_t stream{};
};
} // namespace aerialsim
#endif
