// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <unordered_map>
#include <cuda/std/complex>
#include "matx.h"
#include "asim.h"
#include "asim_build.hpp"

// macro for attribute to turn on visibility of particular symbol
#ifndef ASIM_EXPORT
#define ASIM_EXPORT __attribute__((visibility("default")))
#endif
#ifndef ASIM_STRINGIFY
#define ASIM_STRINGIFY(s) #s
#endif

#ifndef CUDA_CHECK_LAST_ERROR
#define CUDA_CHECK_LAST_ERROR MATX_CUDA_CHECK_LAST_ERROR
#endif

#define THROW_IF_FALSE(condition)                                              \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::string message = "Assertion '" +                                    \
                            std::string(ASIM_STRINGIFY(condition)) +           \
                            "' failed.";                                       \
      THROW_AERIAL_SIM_EXCEPTION(message);                                     \
    }                                                                          \
  } while (false)

#define THROW_IF_FALSE_MSG(condition, msg)                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::string message = "Assertion '" +                                    \
                            std::string(ASIM_STRINGIFY(condition)) +           \
                            "' failed. " + std::string(msg);                   \
      THROW_AERIAL_SIM_EXCEPTION(message);                                     \
    }                                                                          \
  } while (false)

#define RETHROW_IF_EXCEPTION(func)                                             \
  do {                                                                         \
    try {                                                                      \
      func;                                                                    \
    } catch (const std::runtime_error &e) {                                    \
      THROW_AERIAL_SIM_EXCEPTION("Caught a runtime_error exception: " +        \
                                 std::string(ASIM_STRINGIFY(func)) +           \
                                 e.what());                                    \
    } catch (const std::exception &e) {                                        \
      THROW_AERIAL_SIM_EXCEPTION(                                              \
          "Caught an exception: " + std::string(ASIM_STRINGIFY(func)) +        \
          std::string(e.what()));                                              \
    } catch (...) {                                                            \
      THROW_AERIAL_SIM_EXCEPTION("Caught an unknown exception!" +              \
                                 std::string(ASIM_STRINGIFY(func)));           \
    }                                                                          \
  } while (false)

constexpr float MCS0_SINR = 0.3491;
constexpr float SRS_WB_SNR_INIT = -100;

namespace py = pybind11;

namespace aerialsim {

// workaround when matx creating cache plan on stream
inline void move_destroyed_stream(cudaStream_t stream,
                                  cudaStream_t stream_replace = 0) {
  auto &allocator = matx::GetAllocMap();
  auto &allocationMap = allocator.allocationMap;
  for (const auto [ptr, info] : allocationMap) {
    if (stream == info.stream) {
      allocator.update_stream(ptr, stream_replace);
    }
  }
}

/// Put main abstractions here and generate pybind
using cidType = int;
using uidType = int;
using ChannelsValueType = cuda::std::complex<float>;
using LayersValueType = int;
using PortsValueType = int;
using PrbValueType = int;
using BeamformersValueType = ChannelsValueType;
using UserSnrValueType = BeamformersValueType::value_type;
using SinrsValueType = float;
using FiltersValueType = cuda::std::complex<float>;
using SymbolType = int;
using McssValueType = int;

template <typename T> struct invalid_sentinel {
  static T value() { return T(); }
};

template <> struct invalid_sentinel<bool> {
  static constexpr bool value() { return false; }
};

template <> struct invalid_sentinel<int> {
  static constexpr int value() { return -1; }
};

template <> struct invalid_sentinel<unsigned int> {
  static constexpr unsigned int value() {
    return std::numeric_limits<unsigned int>::max();
  }
};

template <> struct invalid_sentinel<float> {
  static constexpr float value() {
    return std::numeric_limits<float>::quiet_NaN();
  }
};

template <> struct invalid_sentinel<std::string> {
  static std::string value() { return ""; }
};

template <typename T> bool is_invalid(T data) {
  return (data == invalid_sentinel<T>::value());
}

template <typename cidType, typename uidType> class Associations;

constexpr int INVALID_SYMBOL = -1;

template <typename dataType>
using py_ndarray =
    py::array_t<dataType, py::array::c_style | py::array::forcecast>;

template <typename uidType>
using UserMapValueType = std::unordered_map<uidType, py::ssize_t>;

template <typename UM>
bool mapContainsKey(const UM &map, typename UM::key_type key) {
#if __cplusplus >= 202002L
  return map.contains(key);
#else
  return (map.find(key) != map.end());
#endif
}

class AerialSimException : public std::exception {
  std::string message;

public:
  AerialSimException(const std::string &msg, const char *func, int line)
      : message(std::string(func) + ":" + std::to_string(line) + ": " + msg) {}

  AerialSimException(const char *msg, const char *func, int line)
      : message(std::string(func) + ":" + std::to_string(line) + ": " +
                std::string(msg)) {}

  const char *what() const noexcept { return message.c_str(); }
};

#define THROW_AERIAL_SIM_EXCEPTION(msg)                                        \
  throw aerialsim::AerialSimException(msg, __func__, __LINE__)

template <typename TensorType>
auto import_numpy(const pybind11::object &py_array) {
  auto pb = std::make_unique<matx::detail::MatXPybind>();

  return pb->NumpyToTensorView<TensorType>(py_array);
}

template <typename KeyType, typename TensorType>
auto import_numpy_dict(const py::dict &py_dict, cudaStream_t stream = 0) {
  std::unordered_map<KeyType, TensorType> map;
  for (auto &[py_key, py_val] : py_dict) {
    auto key = py::cast<KeyType>(py_key);
    map.emplace(key, import_numpy<TensorType>(py::cast<py::object>(py_val)));
    THROW_IF_FALSE(map[key].Data() != nullptr);
    map[key].PrefetchDevice(stream);
  }
  return map;
}

template <typename KeyType, typename ValueType>
auto import_dict(const py::dict &dict) {
  std::unordered_map<KeyType, ValueType> map;
  for (auto &[py_key, py_value] : dict) {
    auto key = py::cast<KeyType>(py_key);
    auto value = py::cast<ValueType>(py_value);
    map.emplace(key, value);
  }
  return map;
}

template <typename T>
static void pyimport(const py::object &config, std::string attr, T &data) {
  data = config.attr(attr.c_str()).cast<T>();
}

template <typename T>
static void pyimport_dictfield(const py::object &config, std::string attr,
                               T &data) {
  if (config.contains(attr)) {
    data = config[attr.c_str()].cast<T>();
  } else {
    // Set an "invalid" or default value based on the type directly
    data = invalid_sentinel<T>::value();
  }
}

namespace pickle {

static auto load(const std::string &ifile_name) {
  std::cout << "loading " << ifile_name << std::endl;
  auto p = py::module_::import("pickle");
  auto builtin = py::module_::import("builtins");
  auto ifile = builtin.attr("open")(ifile_name, "rb");
  return p.attr("load")(ifile);
}

static auto dump(const py::object &obj, const std::string &ofile_name) {
  using namespace py::literals;
  auto p = py::module_::import("pickle");
  auto builtin = py::module_::import("builtins");
  auto ofile = builtin.attr("open")(ofile_name, "wb");
  return p.attr("dump")(obj, ofile, "protocol"_a = p.attr("HIGHEST_PROTOCOL"));
}
} // namespace pickle

template <typename TensorType> auto get_initial_size(const TensorType &tensor) {
  return tensor.Shape();
}

/// A "resizable" tensor. We just keep track of the allocated max size
template <typename T, typename SizesType> struct ResizableData {
  using type = T;
  using sizes_type = SizesType;
  T data;
  SizesType max_sizes;

  // get sizes from the type directly
  template <typename... InitArgs>
  ResizableData(InitArgs... args)
      : data(args...), max_sizes(get_initial_size(data)) {}

  ResizableData() = default;

  // Assuming we're using a matx::tensor
  void UpdateSize(const SizesType &new_sizes) {
    [[maybe_unused]] bool valid = true;
    for (std::size_t i = 0; i < size(new_sizes); i++) {
      if (new_sizes[i] > max_sizes[i]) {
        valid = false;
        break;
      }
    }

    THROW_IF_FALSE(valid);

    data.Shallow(data.Slice(SizesType(), new_sizes));
  }
};

// alias to make it less cumbersome to define Resizable Data for matx::tensor_t
// stuff
template <typename T>
using ResizableTensorData =
    ResizableData<matx::tensor_t<typename T::type, T::Rank()>,
                  std::array<typename T::shape_type, T::Rank()>>;

struct py_cuphy_stats_prm {

  py::object cuphy_stats_prm;
  py::module py_pusch_stat_params_module;

  py_cuphy_stats_prm(const std::string &link, int numTx,
                     std::vector<int> phyCellIds, int rxAnt) {

    std::string asim_root_dir = ASIM_ROOT_DIR;
    py::module_ sys = py::module_::import("sys");
    py::list sys_path = sys.attr("path");
    sys_path.append(asim_root_dir);

    if (link == "DL") {
      py_pusch_stat_params_module = py::module::import(
          "src_ran_ctrl.cuphy_params.pusch_stat_params_dl_ue");
      cuphy_stats_prm = py_pusch_stat_params_module.attr("get_pusch_stat_prms")(
          numTx, phyCellIds, rxAnt);
    } else if (link == "UL") {
      py_pusch_stat_params_module = py::module::import(
          "src_ran_ctrl.cuphy_params.pusch_stat_params_ul_gnb");
      cuphy_stats_prm = py_pusch_stat_params_module.attr("get_pusch_stat_prms")(
          numTx, phyCellIds, rxAnt);
    } else {
      THROW_AERIAL_SIM_EXCEPTION("Link type error.");
    }
  }

  ~py_cuphy_stats_prm() {
    py_pusch_stat_params_module.attr("release_pusch_stat_prms")(
        cuphy_stats_prm);
  }
};

#define ASIM_PYIMPORT(config, name) pyimport(config, #name, name)

struct Config {

  enum class CSI_enum { CFR, SRS };

  enum class link_adaptation_mode { OLLA, DRL };

  enum class bf_group_level_enum { SC, PRBG, UEG };

  std::unordered_map<std::string, CSI_enum> csiEnumMap = {
      {"CFR", CSI_enum::CFR}, {"SRS", CSI_enum::SRS}};

  std::unordered_map<std::string, link_adaptation_mode> mcsEnumMap = {
      {"OLLA", link_adaptation_mode::OLLA}, {"DRL", link_adaptation_mode::DRL}};

  std::unordered_map<std::string, bf_group_level_enum> bfGrpLevelEnumMap = {
      {"SC", bf_group_level_enum::SC},
      {"PRBG", bf_group_level_enum::PRBG},
      {"UEG", bf_group_level_enum::UEG}};

  template <typename EnumType>
  EnumType
  stringToEnum(const std::string &str,
               const std::unordered_map<std::string, EnumType> &enumMap) const {
    auto it = enumMap.find(str);
    if (it != enumMap.end()) {
      return it->second;
    } else {
      // Collect all supported input strings
      std::vector<std::string> supportedStrings;
      for (const auto &pair : enumMap) {
        supportedStrings.push_back(pair.first);
      }

      // Throw an exception with supported strings
      std::string errorMessage =
          "Invalid config input: " + str + ". Supported strings: ";
      for (size_t i = 0; i < supportedStrings.size(); ++i) {
        errorMessage += supportedStrings[i];
        if (i < supportedStrings.size() - 1) {
          errorMessage += ", ";
        }
      }
      THROW_AERIAL_SIM_EXCEPTION(errorMessage);
    }
  }

  template <typename EnumType>
  std::string
  enumToString(const EnumType enumValue,
               const std::unordered_map<std::string, EnumType> &enumMap) const {
    for (const auto &pair : enumMap) {
      if (pair.second == enumValue) {
        return pair.first;
      }
    }
    throw std::invalid_argument("Invalid enum value for string conversion.");
  }

  enum class PUSCH_ch_est_enum { MMSE, ML };
  enum class PUSCH_mmse_ch_est_duration_enum {
    MMSE_1us = 1,
    MMSE_2us = 2,
    MMSE_unsupported = 3
  };

  enum class SRS_ch_est_enum { MMSE, RKHS, ML };

  std::unordered_map<std::string, SRS_ch_est_enum> srsChEstEnumMap = {
      {"MMSE", SRS_ch_est_enum::MMSE},
      {"RKHS", SRS_ch_est_enum::RKHS},
      {"ML", SRS_ch_est_enum::ML}};

  Config() = default;

  // construct config with heterogeneous gnb and ue power
  Config(std::string json_file,
         const std::unordered_map<cidType, float> &gnb_power_input,
         const std::unordered_map<uidType, float> &ue_power_input)
      : gnb_power(gnb_power_input), ue_power(ue_power_input) {

    fill_config_from_json(json_file);
  }

  // construct config with homogeneous gnb and ue power
  Config(std::string json_file, const std::vector<cidType> &cids,
         const std::vector<uidType> &uids) {

    fill_config_from_json(json_file);

    set_homogeneous_gnb_power_from_json(json_file, cids);
    set_homogeneous_ue_power_from_json(json_file, uids);
  }

  void fill_config_from_json(std::string json_file) {

    auto pb = std::make_unique<matx::detail::MatXPybind>();
    auto builtin = py::module_::import("builtins");
    auto json = py::module_::import("json");
    auto ifile = builtin.attr("open")(json_file, "rb");
    auto data = json.attr("load")(ifile);

    pyimport_dictfield(data, "FFT size", fft_size); // = data["FFT size"];
    pyimport_dictfield(data, "Subcarrier spacing",
                       scs); // = data["Subcarrier spacing"];
    pyimport_dictfield(data, "Carrier bandwidth", bw);
    pyimport_dictfield(data, "Cyclic prefix", cp);
    pyimport_dictfield(data, "Carrier frequency", fc);
    pyimport_dictfield(data, "Symbols per slot", symbols);
    pyimport_dictfield(data, "Initial slot", init_slot);
    pyimport_dictfield(data, "Subcarriers", subcarriers);
    pyimport_dictfield(data, "Subcarriers per PRB", subcarriers_per_prb);
    pyimport_dictfield(data, "gNB max layers - dl", dl_max_gnb_layers);
    pyimport_dictfield(data, "UE max layers - dl", dl_max_ue_layers);
    pyimport_dictfield(data, "gNB max layers - ul", ul_max_gnb_layers);
    pyimport_dictfield(data, "UE max layers - ul", ul_max_ue_layers);

    pyimport_dictfield(data, "gNB panel - nh", gnb_panel_nh);
    pyimport_dictfield(data, "gNB panel - nv", gnb_panel_nv);
    pyimport_dictfield(data, "gNB panel - dhv", gnb_panel_d);

    pyimport_dictfield(data, "UE panel - nh", ue_panel_nh);
    pyimport_dictfield(data, "UE panel - nv", ue_panel_nv);
    pyimport_dictfield(data, "UE panel - dhv", ue_panel_d);

    pyimport_dictfield(data, "DMRS positions", dmrs);

    pyimport_dictfield(data, "gNB noise figure", gnb_nf);
    pyimport_dictfield(data, "UE noise figure", ue_nf);

    pyimport_dictfield(data, "Max UE per PRB - dl", dl_max_ue_per_prb);
    pyimport_dictfield(data, "Max UE per PRB - ul", ul_max_ue_per_prb);
    pyimport_dictfield(data, "nPrbGroup", nprb_group);
    pyimport_dictfield(data, "Channel distortion", dist);
    pyimport_dictfield(data, "DL HARQ enabled", dl_harq_enabled);
    pyimport_dictfield(data, "UL HARQ enabled", ul_harq_enabled);
    pyimport_dictfield(data, "TDD patterns", tdd_patterns);
    pyimport_dictfield(data, "Simulation pattern", simulation_pattern);
    pyimport_dictfield(data, "Max scheduled UEs per TTI - dl",
                       dl_max_scheduled_ues);
    pyimport_dictfield(data, "Max scheduled UEs per TTI - ul",
                       ul_max_scheduled_ues);
    pyimport_dictfield(data, "Scheduler Mode", scheduler_mode);
    pyimport_dictfield(data, "RX FT filename", rx_ft_grid_dump_file);
    // Redirect HDF5 output to AODT_HDF5_OUTPUT_DIR if set (runtime container),
    // otherwise write to CWD (devel container).
    if (!rx_ft_grid_dump_file.empty()) {
      const char *output_dir = std::getenv("AODT_HDF5_OUTPUT_DIR");
      if (output_dir && output_dir[0] != '\0') {
        auto pos = rx_ft_grid_dump_file.find_last_of('/');
        if (pos != std::string::npos) {
          rx_ft_grid_dump_file = rx_ft_grid_dump_file.substr(pos + 1);
        }
        rx_ft_grid_dump_file =
            std::string(output_dir) + "/" + rx_ft_grid_dump_file;
      }
    }

    beamformers_CSI = stringToEnum<CSI_enum>(
        data["Beamformers CSI"].cast<std::string>(), csiEnumMap);
    MAC_CSI =
        stringToEnum<CSI_enum>(data["MAC CSI"].cast<std::string>(), csiEnumMap);
    MCS_MODE = stringToEnum<link_adaptation_mode>(
        data["MCS selection mode"].cast<std::string>(), mcsEnumMap);
    bf_grp_level = stringToEnum<bf_group_level_enum>(
        data["Beamforming Grp Level"].cast<std::string>(), bfGrpLevelEnumMap);

    if (data["pusch channel estimation"].cast<std::string>() == "MMSE") {
      pusch_channel_estimation = PUSCH_ch_est_enum::MMSE;
      pusch_channel_est_duration = [&]() {
        int duration;
        pyimport_dictfield(data, "channel estimation duration", duration);
        switch (duration) {
        case asim_constants::CHEST_DURATION_2US:
          return PUSCH_mmse_ch_est_duration_enum::MMSE_2us;
        case asim_constants::CHEST_DURATION_1US:
          return PUSCH_mmse_ch_est_duration_enum::MMSE_1us;
        default:
          THROW_AERIAL_SIM_EXCEPTION(
              "channel estimation duration must be 1 or 2");
        }
      }();
    } else if (data["pusch channel estimation"].cast<std::string>() == "ML") {
      pusch_channel_estimation = PUSCH_ch_est_enum::ML;
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "PUSCH Channel Estimation must be \"MMSE\" or \"ML\".");
    }

    srs_channel_estimation = stringToEnum<SRS_ch_est_enum>(
        data["srs channel estimation"].cast<std::string>(), srsChEstEnumMap);

    pyimport_dictfield(data, "SRS SNR threshold for MU-MIMO feasibility - dl",
                       dl_srs_snr_thr);
    pyimport_dictfield(data, "SRS SNR threshold for MU-MIMO feasibility - ul",
                       ul_srs_snr_thr);
    pyimport_dictfield(
        data, "Channel correlation threshold for MU-MIMO grouping - dl",
        dl_chan_corr_thr);
    pyimport_dictfield(
        data, "Channel correlation threshold for MU-MIMO grouping - ul",
        ul_chan_corr_thr);

    dl_fixed_ue_layers = FixedUELayerConfig(data, "dl");
    ul_fixed_ue_layers = FixedUELayerConfig(data, "ul");
  }

  int fft_size;            // = data["FFT size"]
  float scs;               // = data["Subcarrier spacing"]
  float bw;                // = data["Carrier bandwidth"]
  int cp;                  // = data["Cyclic prefix"]
  float fc;                // = data["Carrier frequency"]
  int symbols;             // = data["Symbols per slot"]
  int init_slot;           // = data["Initial slot"]
  int subcarriers;         // = data["Subcarriers"]
  int subcarriers_per_prb; // = data["Subcarriers per PRB"]
  int dl_max_gnb_layers;   // = data["gNB max layers - dl"]
  int dl_max_ue_layers;    // = data["UE max layers - dl"]
  int ul_max_gnb_layers;   // = data["gNB max layers - ul"]
  int ul_max_ue_layers;    // = data["UE max layers - ul"]

  int gnb_panel_nh;  // = data["gNB panel - nh"]
  int gnb_panel_nv;  // = data["gNB panel - nv"]
  float gnb_panel_d; // = data["gNB panel - dhv"]

  [[nodiscard]] int gnb_panel_el() const { return gnb_panel_nh * gnb_panel_nv; }

  int ue_panel_nh;  // = data["UE panel - nh"]
  int ue_panel_nv;  // = data["UE panel - nv"]
  float ue_panel_d; // = data["UE panel - dhv"]

  [[nodiscard]] int ue_panel_el() const { return ue_panel_nh * ue_panel_nv; }

  [[nodiscard]] int max_dmrs_ports() const {
    if (gnb_panel_el() == 64) {
      return 16;
    } else if (gnb_panel_el() == 4) {
      return 8;
    } else if (gnb_panel_el() == 16) { // a few unit tests have 16 ant
      return 16;
    } else {
      THROW_AERIAL_SIM_EXCEPTION("Only support 4 or 64 antennas at RU.");
    }
  }

  std::vector<int> dmrs; // = data["DMRS positions"]

private:
  std::unordered_map<cidType, float> gnb_power;
  std::unordered_map<uidType, float> ue_power;

public:
  // in some tests, gnb power is set homogeneously from json file
  void set_homogeneous_gnb_power_from_json(const std::string json_file,
                                           const std::vector<cidType> &cids) {

    auto pb = std::make_unique<matx::detail::MatXPybind>();
    auto builtin = py::module_::import("builtins");
    auto json = py::module_::import("json");
    auto ifile = builtin.attr("open")(json_file, "rb");
    auto data = json.attr("load")(ifile);

    float gnb_power_value;
    pyimport_dictfield(data, "gNB power", gnb_power_value);
    for (const auto &cid : cids) {
      this->gnb_power[cid] = gnb_power_value;
    }
  }
  // in some tests, ue power is set homogeneously from json file
  void set_homogeneous_ue_power_from_json(const std::string json_file,
                                          const std::vector<uidType> &uids) {
    auto pb = std::make_unique<matx::detail::MatXPybind>();
    auto builtin = py::module_::import("builtins");
    auto json = py::module_::import("json");
    auto ifile = builtin.attr("open")(json_file, "rb");
    auto data = json.attr("load")(ifile);

    float ue_power_value;
    pyimport_dictfield(data, "UE power", ue_power_value);
    for (const auto &uid : uids) {
      this->ue_power[uid] = ue_power_value;
    }
  }
  [[nodiscard]] const std::unordered_map<cidType, float> &
  get_gnb_power() const {
    return gnb_power;
  }
  [[nodiscard]] const std::unordered_map<uidType, float> &get_ue_power() const {
    return ue_power;
  }
  [[nodiscard]] float get_gnb_power_by_cid(cidType cid) const {
    auto it = gnb_power.find(cid);
    if (it == gnb_power.end()) {
      std::cout << "cid: " << cid << " not found in gnb_power" << std::endl;
      throw std::out_of_range("cid not found in gnb_power");
    }
    return it->second;
  }
  [[nodiscard]] float get_ue_power_by_uid(uidType uid) const {
    auto it = ue_power.find(uid);
    if (it == ue_power.end()) {
      std::cout << "uid: " << uid << " not found in ue_power" << std::endl;
      throw std::out_of_range("uid not found in ue_power");
    }
    return it->second;
  }

  float gnb_nf; // = data["gNB noise figure"]
  float ue_nf;  // = data["UE noise figure"]

  int dl_max_ue_per_prb; // = data["Max UE per PRB - dl"]
  int ul_max_ue_per_prb; // = data["Max UE per PRB - ul"]
  uint nprb_group;       // = data["nPrbGroup"]
  std::string dist;      // = data["Channel distortion"]
  bool dl_harq_enabled;  // = data["DL HARQ enabled"]
  bool ul_harq_enabled;  // = data["UL HARQ enabled"]
  [[nodiscard]] bool dl_harq() const { return dl_harq_enabled; }
  [[nodiscard]] bool ul_harq() const { return ul_harq_enabled; }

  std::unordered_map<std::string, std::string> tdd_patterns;
  int simulation_pattern;
  int dl_max_scheduled_ues;
  int ul_max_scheduled_ues;
  std::string scheduler_mode;
  std::string rx_ft_grid_dump_file{}; /// filename for rx_ft_grid
  CSI_enum beamformers_CSI{};
  CSI_enum MAC_CSI{};
  bf_group_level_enum bf_grp_level{};
  link_adaptation_mode MCS_MODE{};
  PUSCH_ch_est_enum pusch_channel_estimation = PUSCH_ch_est_enum::MMSE;
  PUSCH_mmse_ch_est_duration_enum pusch_channel_est_duration =
      PUSCH_mmse_ch_est_duration_enum::MMSE_2us;
  SRS_ch_est_enum srs_channel_estimation = SRS_ch_est_enum::MMSE;

  float dl_srs_snr_thr{}; // cuMac SRS SNR threshold for MU-MIMO feasibility
  float ul_srs_snr_thr{};
  float dl_chan_corr_thr{}; // cuMac channel correlation threshold for MU-MIMO
                            // grouping
  float ul_chan_corr_thr{};

  struct FixedUELayerConfig final {
    bool enable_fixed_layers{};
    int fixed_layers{};

    FixedUELayerConfig() = default;

    FixedUELayerConfig(py::object data, std::string direction) {
      std::unordered_map<std::string, int> layer_config;
      pyimport_dictfield(data, "Fixed UE layers - " + direction, layer_config);

      enable_fixed_layers = layer_config["Enable fixed layers"];
      fixed_layers = layer_config["Fixed layers"];
    }
  };

  FixedUELayerConfig dl_fixed_ue_layers;
  FixedUELayerConfig ul_fixed_ue_layers;

  [[nodiscard]] auto n_prbs() const {
    return subcarriers / subcarriers_per_prb;
  }

  [[nodiscard]] auto csi_type_to_string(const CSI_enum csi) const {
    if (csi == CSI_enum::CFR) {
      return std::string("CFR (perfect channel)");
    } else if (csi == CSI_enum::SRS) {
      return std::string("SRS estimated channel");
    } else {
      return std::string("Unknown CSI type");
    }
  }

  [[nodiscard]] auto
  bf_grp_level_type_to_string(const bf_group_level_enum bgl) const {
    if (bgl == bf_group_level_enum::SC) {
      return std::string("Subcarrier level ZF beamforming");
    } else if (bgl == bf_group_level_enum::PRBG) {
      return std::string("PRBG level ZF beamforming");
    } else if (bgl == bf_group_level_enum::UEG) {
      return std::string("UEG level ZF beamforming");
    }
    { return std::string("Unknown beamforming group level"); }
  }

  [[nodiscard]] auto
  mcs_mode_to_string(const link_adaptation_mode MCS_MODE) const {
    return enumToString<link_adaptation_mode>(MCS_MODE, mcsEnumMap);
  }

  [[nodiscard]] auto
  pusch_ch_est_type_to_string(const PUSCH_ch_est_enum ch_est) const {
    std::string ch_est_str;
    switch (ch_est) {
    case PUSCH_ch_est_enum::MMSE:
      ch_est_str = "Multi-stage MMSE Channel Estimation";
      break;
    case PUSCH_ch_est_enum::ML:
      ch_est_str = "Machine Learning Channel Estimation";
      break;
    default:
      ch_est_str = "Unknown channel estimation type";
    }
    return ch_est_str;
  }

  auto getL1PuschRxAntNum() const {
    // when 4T4R, use all ant for L1 Rx, when 64TR, use max ul stream num for Rx
    const auto gnb_ant_num = gnb_panel_el();
    if (gnb_ant_num == 64) {
      return ul_max_gnb_layers;
    } else if (gnb_ant_num == 4) {
      return gnb_ant_num;
    } else if (gnb_ant_num == 16) { // a few unit tests have 16 ant
      return ul_max_gnb_layers;
    } else {
      THROW_AERIAL_SIM_EXCEPTION("Only support 4 or 64 antennas at RU.");
    }
  }
};

enum DirectionAttribute { DL, UL, S };
enum NodeType { gNB, UE };

template <typename uidType> class Schedule {
public:
  using value_type = int; // -1 means None allocation
  using data_type = matx::tensor_t<value_type, 2>;
  using ueg_idx_tpye = matx::tensor_t<value_type, 1>;
  using index_type = int;
  using user_idx_map_type = std::unordered_map<uidType, index_type>;

  /// data[nUe][2]
  data_type data; // uidx -> start prb, end prb

  user_idx_map_type user_idx_map; // uid -> uidx

  ueg_idx_tpye ueg_idx;     // uidx -> its UEG idx
  ueg_idx_tpye uidx_in_ueg; // uidx -> its idx in a UEG

  Schedule() = default;

  Schedule(const Associations<cidType, uidType> &associations,
           cudaStream_t stream)
      : data(matx::make_tensor<value_type, 2>(
            {static_cast<int>(associations.get_nTotalUsers()), 2},
            matx::MATX_MANAGED_MEMORY, stream)),
        ueg_idx(matx::make_tensor<value_type, 1>(
            {static_cast<int>(associations.get_nTotalUsers())},
            matx::MATX_MANAGED_MEMORY, stream)),
        uidx_in_ueg(matx::make_tensor<value_type, 1>(
            {static_cast<int>(associations.get_nTotalUsers())},
            matx::MATX_MANAGED_MEMORY, stream)) {
    user_idx_map.clear();
    for (int u = 0; u < associations.get_nTotalUsers(); u++) {
      uidType uid = associations.get_uid(u);
      user_idx_map.emplace(uid, u);
    }

    (data = -1).run(stream);
  }

  Schedule(const py::dict &py_user_map, const py::object &py_sched,
           const py::object &py_ueg_idx, const py::object &py_uidx_in_ueg)
      : data(import_numpy<data_type>(py_sched)),
        ueg_idx(import_numpy<ueg_idx_tpye>(py_ueg_idx)),
        uidx_in_ueg(import_numpy<ueg_idx_tpye>(py_uidx_in_ueg)),
        user_idx_map(import_dict<uidType, index_type>(py_user_map)) {}

  Schedule(const user_idx_map_type &user_map, const data_type &sched,
           const ueg_idx_tpye &ueg_idx_input,
           const ueg_idx_tpye &uidx_in_ueg_input)
      : data(sched), ueg_idx(ueg_idx_input), uidx_in_ueg(uidx_in_ueg_input),
        user_idx_map(user_map) {}

  auto operator[](uidType uid) const {
    auto uidx = user_idx_map.at(uid);
    return matx::slice<1>(data, {uidx, 0}, {matx::matxDropDim, matx::matxEnd});
  }

  inline auto get_ueg_idx(uidType uid) const {
    auto uidx = user_idx_map.at(uid);
    return ueg_idx(uidx);
  }

  inline auto get_uidx_in_ueg(uidType uid) const {
    auto uidx = user_idx_map.at(uid);
    return uidx_in_ueg(uidx);
  }

  operator py::dict() const {
    py::dict dict;
    for (auto [uid, uidx] : user_idx_map) {
      dict[py::int_(uid)] = std::list<int>{static_cast<int>(data(uidx, 0)),
                                           static_cast<int>(data(uidx, 1))};
    }
    return dict;
  }
};

enum CfrType {
  FE, // data[cid][uidx, 14, subcarriers, ue_panel_el, gnb_panel_el]
  BE  // data[cid][uidx, 14, fft_size, ue_panel_el, gnb_panel_el]
};

template <typename dataType, typename cidType, typename uidType,
          CfrType cfr_type>
class Channels {
public:
  using ChannelsTensorType = matx::tensor_t<dataType, 5>;
  using MatXDictType = std::unordered_map<cidType, ChannelsTensorType>;
  using index_type = std::size_t;
  // channels from FE: data[cid][uidx, 1 or 14, fft_size, ue_panel_el,
  // gnb_panel_el] channels in most modules of BE: data[cid][uidx, 1 or 14,
  // subcarriers, ue_panel_el, gnb_panel_el]
  MatXDictType data;

  // downsampled channels: [cid][uidx, prb group, ue ant, gnb ant]
  std::unordered_map<cidType, matx::tensor_t<dataType, 4>> subchannel_dl;
  std::unordered_map<cidType, matx::tensor_t<dataType, 4>> subchannel_ul;

  using UserIndexDictType =
      std::unordered_map<cidType, std::unordered_map<uidType, py::ssize_t>>;
  // maps users_map[cid][uid] -> uidx
  UserIndexDictType user_idx_map;

  // maps cid to cidx , mostly just for iterating since storage is actually an
  // unordered map
  std::unordered_map<cidType, index_type> cidx_map;

  // pointers to channel coefficients // to remove?
  std::vector<dataType *> pChannels;

  bool downsample_performed_dl =
      false; // helper to debug if downsample for DL has been performed and/or
             // duplicatedly performed
  bool downsample_performed_ul =
      false; // helper to debug if downsample for UL has been performed and/or
             // duplicatedly performed

  std::set<std::pair<cidType, uidType>>
      is_srs_ch; // Used when SRS enabled for cuMac. If [cid, uid] exists,
                 // indicating there is [cid, uid] channel available sounded
                 // from SRS

  cudaStream_t stream = 0;

  // AerialSim config
  Config config;

  Channels() = default;

  Channels(const Config &cfg, MatXDictType &channels, UserIndexDictType &users,
           bool downsample_dl, bool downsample_ul, cudaStream_t str = nullptr)
      : data(channels), user_idx_map(users), config(cfg), stream(str) {
    THROW_IF_FALSE(get_symbol_num() == 1 or get_symbol_num() == 14);

    int cidx = 0;
    for (auto [cid, _] : data) {
      cidx_map.emplace(cid, cidx++);
      THROW_IF_FALSE(get_symbol_num() == data.at(cid).Size(1));
    }

    if (downsample_dl)
      downsample(DirectionAttribute::DL, stream);
    if (downsample_ul)
      downsample(DirectionAttribute::UL, stream);
  }

  Channels(std::string ifile) {
    auto pyuser_map = pickle::load(ifile + ".user_idx_map.dat");
    user_idx_map =
        import_dict<cidType, std::unordered_map<uidType, py::ssize_t>>(
            pyuser_map);
    int cidx = 0;
    for (const auto &[cid, users] : user_idx_map) {
      std::cout << "reading " << cid << std::endl;
      auto mtx = matx::io::read_mat<matx::tensor_t<dataType, 5>>(
          std::string(ifile + ".mat"), std::to_string(cid));
      std::cout << "done reading " << cid << std::endl;
      data.emplace(cid, mtx);
      cidx_map.emplace(cid, cidx++);
    }
  }

  Channels(Config cfg, py::dict &py_channels, const py::dict &py_users_map,
           const bool downsample_dl, const bool downsample_ul,
           cudaStream_t str = nullptr)
      : data(import_numpy_dict<cidType, ChannelsTensorType>(py_channels)),
        stream(str), config(cfg) {
    THROW_IF_FALSE(py::len(py_users_map) == py::len(py_channels));
    user_idx_map =
        import_dict<cidType, std::unordered_map<uidType, py::ssize_t>>(
            py_users_map);
    int cidx = 0;
    for (auto [cid, _] : data) {
      cidx_map.emplace(cid, cidx++);
    }
    if (downsample_dl)
      downsample(DirectionAttribute::DL, stream);
    if (downsample_ul)
      downsample(DirectionAttribute::UL, stream);
  }

  // a copy constructor to get BE Channels from FE Channels. (fft_size ->
  // subcarriers)
  Channels(
      const Channels<dataType, cidType, uidType, CfrType::FE> &orig_channels,
      bool downsample_dl, bool downsample_ul, cudaStream_t str = nullptr)
      : config(orig_channels.config), user_idx_map(orig_channels.user_idx_map),
        cidx_map(orig_channels.cidx_map), stream(str) {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
    static_assert(cfr_type == BE, "Copy constructor only supported for BE CFR");

    // FE: data[cid][uidx, 14, fft_size,   ue_panel_el, gnb_panel_el]
    // BE: data[cid][uidx, 14, subcarriers, ue_panel_el, gnb_panel_el]
    for (auto &[cid, cid_channel] : orig_channels.data) {
      data.emplace(cid,
                   matx::slice<5>(
                       cid_channel,
                       {0, 0, (config.fft_size - config.subcarriers) / 2, 0, 0},
                       {matx::matxEnd, matx::matxEnd,
                        (config.fft_size + config.subcarriers) / 2,
                        matx::matxEnd, matx::matxEnd}));
    }
    if (downsample_dl)
      downsample(DirectionAttribute::DL, stream);
    if (downsample_ul)
      downsample(DirectionAttribute::UL, stream);
  }

  int get_symbol_num() const {
    for (auto [cid, _] : data) {
      return data.at(cid).Size(1);
    }
    return 0;
  }

  const dataType *get_addr(std::vector<cidType> &cids) {
    pChannels.reserve(cids.size());
    pChannels.resize(cids.size());

    for (int cidx = 0; cidx < cids.size(); cidx++) {

      auto cid = cids[cidx];
      if (data.find(cid) != data.end()) {
        auto &mtx = data.at(cid);
        pChannels[cidx] = mtx.Data();
      } else {
        THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) +
                                   " not found in channels");
      }
    }

    return pChannels.data();
  }

  template <bool avg = false>
  auto downsample(DirectionAttribute direction, cudaStream_t stream = nullptr) {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
    std::unordered_map<cidType, matx::tensor_t<dataType, 4>> *subchannel{};
    if (direction == DL) {
      if (downsample_performed_dl) {
        THROW_AERIAL_SIM_EXCEPTION("downsample is already performed!");
      }
      subchannel = &subchannel_dl;
    } else if (direction == UL) {
      if (downsample_performed_ul) {
        THROW_AERIAL_SIM_EXCEPTION("downsample is already performed!");
      }
      subchannel = &subchannel_ul;
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "Link direction must be DL or UL in downsample()!");
    }

    THROW_IF_FALSE(config.nprb_group > 0);
    int subcarriers_per_prbg = config.subcarriers / config.nprb_group;
    float noise_figure = (direction == DL) ? config.ue_nf : config.gnb_nf;
    float noise_var_dbm =
        -174 + 10 * log10(config.fft_size * config.scs) + noise_figure;
    float noise_std = sqrt(pow(10, (noise_var_dbm - 30) / 10));

    subchannel->clear();
    if (avg == true) { // average across subcarriers in PRB group // verified
                       // both cid_subchannel and norm
      for (auto &[cid, cid_channel] : data) {

        int nPrbg = cid_channel.Size(2) / subcarriers_per_prbg;

        // cuMAC always uses DL layout for 64T64R
        if (direction == DL || config.gnb_panel_el() == 64) {
          subchannel->emplace(
              cid,
              matx::make_tensor<dataType>(
                  {cid_channel.Size(0), nPrbg, config.ue_panel_el(),
                   config.gnb_panel_el()})); // , matx::MATX_ASYNC_DEVICE_MEMORY
        } else {                             // permute H for 4T4R UL for cumac
          subchannel->emplace(
              cid,
              matx::make_tensor<dataType>(
                  {cid_channel.Size(0), nPrbg, config.gnb_panel_el(),
                   config.ue_panel_el()})); // , matx::MATX_ASYNC_DEVICE_MEMORY
        }
        // [uidx, 14, subcarriers, ue_panel_el, gnb_panel_el]

        // [prb group, ue ant, gnb ant] // prb g, ue, cell, gnb ant, ue ant

        auto sliced_channel = matx::make_tensor<dataType, 4>(
            {cid_channel.Size(0), nPrbg * subcarriers_per_prbg,
             cid_channel.Size(3), cid_channel.Size(4)},
            matx::MATX_ASYNC_DEVICE_MEMORY);

        (sliced_channel = matx::slice<4>(cid_channel, {0, 0, 0, 0, 0},
                                         {matx::matxEnd, matx::matxDropDim,
                                          nPrbg * subcarriers_per_prbg,
                                          matx::matxEnd, matx::matxEnd}))
            .run(stream);

        auto prbg_view = sliced_channel.View(
            {sliced_channel.Size(0), static_cast<matx::index_t>(nPrbg),
             static_cast<matx::index_t>(subcarriers_per_prbg),
             sliced_channel.Size(2), sliced_channel.Size(3)});

        // cuMAC always uses DL layout for 64T64R
        if (direction == DL || config.gnb_panel_el() == 64) {
          (matx::slice<4>((*subchannel)[cid], {0, 0, 0, 0},
                          {matx::matxEnd, nPrbg, matx::matxEnd,
                           matx::matxEnd}) = matx::mean(prbg_view, {2}))
              .run(stream);
        } else { // permute H for 4T4R UL for cumac
          auto temp = matx::make_tensor<dataType>(
              {cid_channel.Size(0), nPrbg, config.ue_panel_el(),
               config.gnb_panel_el()},
              matx::MATX_ASYNC_DEVICE_MEMORY);
          (temp = matx::mean(prbg_view, {2})).run(stream);
          ((*subchannel)[cid] = matx::hermitianT(temp)).run(stream);
        }
      }
    } else { // direct exatraction // not verified
      for (auto &[cid, cid_channel] : data) {

        int nPrbg = cid_channel.Size(2) / subcarriers_per_prbg;

        subchannel->emplace(cid,
                            matx::make_tensor<dataType>(
                                {cid_channel.Size(0), nPrbg,
                                 config.ue_panel_el(), config.gnb_panel_el()},
                                matx::MATX_ASYNC_DEVICE_MEMORY));

        auto sliced_channel = matx::slice<4>(cid_channel, {0, 0, 0, 0, 0},
                                             {matx::matxEnd, matx::matxDropDim,
                                              nPrbg * subcarriers_per_prbg,
                                              matx::matxEnd, matx::matxEnd});

        auto subcarrier_indices = matx::range<0>(
            {nPrbg}, subcarriers_per_prbg / 2, subcarriers_per_prbg);

        ((*subchannel)[cid] =
             matx::remap<1>(sliced_channel, subcarrier_indices))
            .run(stream);
      }
    }

    // cumac only wants normalized power for 4T4R
    if (config.gnb_panel_el() == 4) {

      float scalingfactor =
          (1.0f * asim_constants::AFTER_SCALING_SIGMA_CONST()) / noise_std;

      for (auto &[cid, _] : data) {
        auto &cid_subchannel = subchannel->at(cid);

        float Pt_PerAnt = 0;
        if (direction == DL) {
          float tx_power =
              pow(10, (config.get_gnb_power_by_cid(cid) - 30) / 10);
          Pt_PerAnt = sqrt(
              tx_power /
              config.gnb_panel_el()); // both tx power and noise are full band

          (cid_subchannel = cid_subchannel * (Pt_PerAnt * scalingfactor))
              .run(stream);
        } else {
          for (auto &[uid, uidx] : user_idx_map.at(cid)) {
            float ue_power =
                pow(10, (config.get_ue_power_by_uid(uid) - 30) / 10);
            Pt_PerAnt = sqrt(ue_power / config.ue_panel_el());
            auto cid_uid_subchannel =
                matx::slice<3>(cid_subchannel, {uidx, 0, 0, 0},
                               {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                                matx::matxEnd});
            (cid_uid_subchannel =
                 cid_uid_subchannel * (Pt_PerAnt * scalingfactor))
                .run(stream);
          }
        }
      }
    }

    cudaStreamSynchronize(stream);

    if (direction == DL) {
      downsample_performed_dl = true;
    } else {
      downsample_performed_ul = true;
    }

    return;
  }

  template <bool skip = true>
  auto get(cidType cid, uidType uid, int sample, int k) const {
    if (skip || data.find(cid) != data.end() &&
                    user_idx_map.find(cid) != user_idx_map.end()) {
      if (skip ||
          user_idx_map.at(cid).find(uid) != user_idx_map.at(cid).end()) {
        auto uidx = user_idx_map.at(cid).at(uid);
        auto &mtx = data.at(cid);
        return matx::slice<2>(mtx, {uidx, sample, k, 0, 0},
                              {matx::matxDropDim, matx::matxDropDim,
                               matx::matxDropDim, matx::matxEnd,
                               matx::matxEnd});
      }
      THROW_AERIAL_SIM_EXCEPTION("uid=" + std::to_string(uid) + " not found");
    }
    THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) + " not found");
  }

  bool has_channel(cidType cid, uidType uid) const {
    if (user_idx_map.find(cid) == user_idx_map.end()) {
      return false;
    }
    if (user_idx_map.at(cid).find(uid) == user_idx_map.at(cid).end()) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool is_from_srs_channel(cidType cid, uidType uid) const {
    return is_srs_ch.find({cid, uid}) != is_srs_ch.end();
  }

  // get a chunk of <cid, uid> channel, output will be a 4D tensor
  template <bool skip = true> auto get(cidType cid, uidType uid) const {
    if (skip || data.find(cid) != data.end() &&
                    user_idx_map.find(cid) != user_idx_map.end()) {
      if (skip ||
          user_idx_map.at(cid).find(uid) != user_idx_map.at(cid).end()) {
        auto uidx = user_idx_map.at(cid).at(uid);
        auto &mtx = data.at(cid);
        return matx::slice<4>(mtx, {uidx, 0, 0, 0, 0},
                              {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                               matx::matxEnd, matx::matxEnd});
      }
      THROW_AERIAL_SIM_EXCEPTION("uid=" + std::to_string(uid) + " not found");
    }
    THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) + " not found");
  }

  // get a chunk of <cid, uid> sub-channel, output will be a 3D tensor
  template <bool skip = true>
  auto get_subchannel(cidType cid, uidType uid, bool is_DL) const {

    const std::unordered_map<cidType, matx::tensor_t<dataType, 4>> *subchannel;
    if (is_DL) {
      subchannel = &subchannel_dl;
      if (!downsample_performed_dl) {
        THROW_AERIAL_SIM_EXCEPTION("downsample has not been performed!");
      }
    } else {
      if (!downsample_performed_ul) {
        THROW_AERIAL_SIM_EXCEPTION("downsample has not been performed!");
      }
      subchannel = &subchannel_ul;
    }

    if (skip || subchannel->find(cid) != subchannel->end() &&
                    user_idx_map.find(cid) != user_idx_map.end()) {
      if (skip ||
          user_idx_map.at(cid).find(uid) != user_idx_map.at(cid).end()) {
        auto uidx = user_idx_map.at(cid).at(uid);
        auto &mtx = subchannel->at(cid);
        return matx::slice<3>(
            mtx, {uidx, 0, 0, 0},
            {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
      }
      THROW_AERIAL_SIM_EXCEPTION("uid=" + std::to_string(uid) + " not found");
    }
    THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) + " not found");
  }

  template <bool skip = true> const auto operator()(cidType cid) const {
    if (skip || data.find(cid) != data.end() &&
                    user_idx_map.find(cid) != user_idx_map.end()) {
      auto &mtx = data.at(cid);
      return mtx;
    }
    THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) + " not found");
  }

  template <bool skip = true> auto operator()(cidType cid) {
    if (skip || data.find(cid) != data.end() &&
                    user_idx_map.find(cid) != user_idx_map.end()) {
      auto &mtx = data[cid];
      return mtx;
    }
    THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) + " not found");
  }

  // Save both user_idx_map as well as data
  int dump(std::string ofile) const {
    using namespace py::literals;

    auto py_user_idx_map = py::dict{};
    for (auto [cid, users_cid] : user_idx_map) {
      auto py_cid = py::int_{cid};
      py_user_idx_map[py_cid] = py::dict{};
      for (auto [uid, uidx] : users_cid) {
        auto py_uid = py::int_{uid};
        py_user_idx_map[py_cid][py_uid] = py::int_{uidx};
      }
    }

    // dump python object
    pickle::dump(py_user_idx_map, ofile + ".user_idx_map.dat");

    auto pb = std::make_unique<matx::detail::MatXPybind>();
    auto np = py::module_::import("numpy");
    auto sp = py::module_::import("scipy.io");
    auto td = py::dict{};
    for (const auto &[cid, _] : data) {
      std::cout << "writing mat " << cid << std::endl;
      // currently matx::io::WriteMAT only supports writing one variable per
      // file.. need to modify `mdict` matx::io::WriteMAT(data.at(cid), ofile +
      // "_" + std::to_string(cid) + ".mat", std::to_string(cid)); copied from
      // matx::io::WriteMAT

      auto np_ten = pb->TensorViewToNumpy<ChannelsTensorType>(data.at(cid));
      td[std::to_string(cid).c_str()] = np_ten;
    }
    auto obj =
        sp.attr("savemat")("file_name"_a = ofile + ".mat", "mdict"_a = td);

    return 0;
  }

  py::dict toPython() const {
    py::dict pydata;

    for (auto &[cid, cid_data] : data) {

      auto pb = std::make_unique<matx::detail::MatXPybind>();
      auto np = pb->TensorViewToNumpy(cid_data);
      pydata[py::int_(cid)] = std::move(np);
    }

    pydata["user_idx_map"] = user_idx_map;

    return pydata;
  }

  index_type get_cidx(cidType cid) { return cidx_map[cid]; }

  // Generate channels_assoc_map indirection array
  // Maps the user association_uidx(ue) -> channel_uidx(ue)
  template <typename AssociationsType>
  std::vector<matx::tensor_t<int, 1>>
  get_association_map(const AssociationsType &assoc) const {
    std::vector<matx::tensor_t<int, 1>> channels_assoc_map(
        assoc.get_nTotalCells());
    for (std::size_t ccidx = 0; ccidx < assoc.get_nTotalCells(); ++ccidx) {
      const auto cid = assoc.get_cid(ccidx);
      if (mapContainsKey(user_idx_map, cid)) {
        const auto nusers = assoc.get_nusers_cidx(ccidx);
        // Note: there can possibly be no users in a cid
        if (nusers > 0) {
          auto channels_assoc_map_cid = matx::make_tensor<int>({nusers});
          for (int i = 0; i < nusers; ++i) {
            const auto uid = assoc.get_uid(ccidx, i);
            if (mapContainsKey(user_idx_map.at(cid), uid)) {
              channels_assoc_map_cid(i) = user_idx_map.at(cid).at(uid);
            } else {
              channels_assoc_map_cid(i) = -1;
            }
          }
          channels_assoc_map[ccidx].Shallow(channels_assoc_map_cid);
        }
      }
    }
    return channels_assoc_map;
  }

  // Generate ue_power in W, in an array corresponding to channels uidx
  // dimension
  std::vector<matx::tensor_t<float, 1>>
  get_ue_power_dbm_by_channels(const Config &config) const {
    auto nCells = cidx_map.size();
    std::vector<matx::tensor_t<float, 1>> ue_power_dbm_by_channels(nCells);
    for (auto &[cid, _] : user_idx_map) {
      auto cidx = cidx_map.at(cid);
      uint32_t nUsersInCell = user_idx_map.at(cid).size();
      ue_power_dbm_by_channels[cidx].Shallow(
          matx::make_tensor<float, 1>({nUsersInCell}));
      for (auto &[uid, uidx] : user_idx_map.at(cid)) {
        ue_power_dbm_by_channels[cidx](uidx) = config.get_ue_power_by_uid(uid);
      }
    }
    return ue_power_dbm_by_channels;
  }
};

// Channels factory from take CFR from FE
template <typename dataType, typename uidType, typename cidType,
          int FEsymbolNum, int BEsymbolNum>
static auto makeChannels(std::vector<matx::tensor_t<dataType, 5>> cfr_tensors,
                         const Config &config, const std::vector<uidType> &uids,
                         const std::vector<cidType> &cids,
                         cudaStream_t stream = 0) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  using ChannelsType = Channels<dataType, uidType, cidType, CfrType::FE>;

  typename ChannelsType::UserIndexDictType user_idx_map;
  typename ChannelsType::MatXDictType data; // currently in managed memory
  [[maybe_unused]] std::unordered_map<cidType,
                                      typename ChannelsType::index_type>
      cidx_map;

  THROW_IF_FALSE(cfr_tensors.size() == cids.size());

  for (int cidx = 0; cidx < cids.size(); cidx++) {

    cidType cid = cids[cidx];

    const float tx_power =
        pow(10, (config.get_gnb_power_by_cid(cid) - 30) / 10);
    const int fft_size = cfr_tensors[cidx].Size(2);
    const int gnb_panel_el = cfr_tensors[cidx].Size(4);

    THROW_IF_FALSE(cfr_tensors[cidx].Size(0) == uids.size());
    THROW_IF_FALSE(cfr_tensors[cidx].Size(1) == FEsymbolNum);
    THROW_IF_FALSE(cfr_tensors[cidx].Size(2) == config.fft_size);

    if (FEsymbolNum ==
        BEsymbolNum) { // both are 1 or 14 symbols for source (FE channel) and
                       // output (BE channel), directly using FE memory
      data.emplace(cid,
                   matx::make_tensor<dataType, 5>(
                       cfr_tensors[cidx].Data(),
                       // {static_cast<int>(uids.size()), BEsymbolNum, fft_size,
                       // config.ue_panel_el(),      gnb_panel_el}
                       {cfr_tensors[cidx].Size(0), cfr_tensors[cidx].Size(1),
                        cfr_tensors[cidx].Size(2), cfr_tensors[cidx].Size(3),
                        cfr_tensors[cidx].Size(4)}));
    } else if (FEsymbolNum == 1 &&
               BEsymbolNum == 14) { // create 14 symbols CFR for BE, duplicate
                                    // the data from 1 symbol
      auto FE_CFR = matx::make_tensor<dataType, 5>(
          cfr_tensors[cidx].Data(),
          // {static_cast<int>(uids.size()), FEsymbolNum, fft_size,
          // config.ue_panel_el(),      gnb_panel_el}
          {cfr_tensors[cidx].Size(0), FEsymbolNum, cfr_tensors[cidx].Size(2),
           cfr_tensors[cidx].Size(3), cfr_tensors[cidx].Size(4)});
      data.emplace(cid,
                   matx::make_tensor<dataType, 5>(
                       {cfr_tensors[cidx].Size(0), BEsymbolNum,
                        cfr_tensors[cidx].Size(2), cfr_tensors[cidx].Size(3),
                        cfr_tensors[cidx].Size(4)}));

      (data[cid] = matx::repmat(matx::slice<5>(FE_CFR, {0, 0, 0, 0, 0},
                                               {matx::matxEnd, 1, matx::matxEnd,
                                                matx::matxEnd, matx::matxEnd}),
                                {1, BEsymbolNum, 1, 1, 1}))
          .run(stream);
    } else {
      THROW_AERIAL_SIM_EXCEPTION(
          "symbol input for makeChannels is not correct");
    }

    (data[cid] = data[cid] / sqrt(tx_power / fft_size / gnb_panel_el))
        .run(stream);

    auto insert_result = cidx_map.emplace(cid, cidx);
    THROW_IF_FALSE(insert_result.second == true);

    std::unordered_map<uidType, py::ssize_t> user_idx_map_this_cell;
    for (int uidx = 0; uidx < uids.size(); uidx++) {
      uidType uid = uids[uidx]; // convention if input uids is 0 based
      user_idx_map_this_cell.emplace(uid, uidx);
    }
    user_idx_map.emplace(cid, user_idx_map_this_cell);
  }

  constexpr bool downsample_dl = false;
  constexpr bool downsample_ul = false;
  return ChannelsType(config, data, user_idx_map, downsample_dl, downsample_ul,
                      stream);
}

template <typename cidType, typename uidType> class DeploymentInformation {
public:
  DeploymentInformation(const std::vector<cidType> &cids,
                        const std::vector<uidType> &uids)
      : cids(cids), uids(uids) {}

  DeploymentInformation(const DeploymentInformation<cidType, uidType> &d)
      : cids(d.cids), uids(d.uids) {}

  std::vector<cidType> cids;
  std::vector<uidType> uids;

  inline int get_cidx(cidType cid) const {
    auto it = std::find(cids.begin(), cids.end(), cid);
    if (it != cids.end()) {
      return it - cids.begin();
    }
    THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) + " not found");
  }

  inline int get_uidx(uidType uid) const {
    auto it = std::find(uids.begin(), uids.end(), uid);
    if (it != uids.end()) {
      return it - uids.begin();
    }
    THROW_AERIAL_SIM_EXCEPTION("uid=" + std::to_string(uid) + " not found");
  }
};

template <typename cidType, typename uidType> class Associations {
public:
  using index_type = uint32_t;
  using cid_type = cidType;
  using uid_type = uidType;

  // maps cid to cidx
  std::unordered_map<cidType, index_type> cidx_map;

  // maps uid to relative index within a cidx: uidx_in_cidx[1][1004] = 2 (2nd ue
  // in cell 1)
  std::vector<std::map<uidType, index_type>> uidx_in_cidx;

  std::vector<cidType> virtual_cidx; // used in DL MU-MIMO case, for user side
                                     // cuphy. uidx -> virtaul cidx

  std::vector<uidType> nonAssociatedUids;

protected:
  const DeploymentInformation<cidType, uidType> deploy_;

public:
  // def gpu accessible associations
  struct associations_t {
    index_type nCells = 0;
    index_type nTotalAssociatedUsers = 0; // total associated UEs
    index_type nActiveCells = 0;
    index_type nActiveUsers = 0; // total UEs with PRB allocation

    // binary matrix indication: used for cuMac and ease of generate
    // associations
    matx::tensor_t<uint8_t, 2>
        cellAssocIndicator; // if cidx * nUes + uidx = 1, then uidx is
                            // associated with cidx; otherwise = 0.

    matx::tensor_t<index_type, 1> nUsersInCell;
    matx::tensor_t<index_type, 1> nActiveUsersInCell;
    matx::tensor_t<index_type, 1> activeIndicator;
    matx::tensor_t<cidType, 1> cids;
    matx::tensor_t<uidType, 1> uids;
    matx::tensor_t<cidType, 1> parentCidPerUser;
    matx::tensor_t<index_type, 1> parentCidxPerUser;
    matx::tensor_t<index_type, 1> uidx_in_cidx;
    matx::tensor_t<index_type, 1> cid_offsets;

    associations_t() = default;

    /// Copy constructor
    associations_t(const associations_t &orig_assoc,
                   cudaStream_t stream = nullptr)
        : nCells(orig_assoc.nCells),
          nTotalAssociatedUsers(orig_assoc.nTotalAssociatedUsers),
          nActiveCells(orig_assoc.nActiveCells),
          nActiveUsers(orig_assoc.nActiveUsers),
          nUsersInCell(orig_assoc.nUsersInCell),
          cellAssocIndicator(
              matx::make_tensor<typename decltype(cellAssocIndicator)::type>(
                  orig_assoc.cellAssocIndicator.Shape())),
          nActiveUsersInCell(
              matx::make_tensor<typename decltype(nActiveUsersInCell)::type>(
                  orig_assoc.nActiveUsersInCell.Shape())),
          activeIndicator(
              matx::make_tensor<typename decltype(activeIndicator)::type>(
                  orig_assoc.activeIndicator.Shape())),
          cids(matx::make_tensor<typename decltype(cids)::type>(
              orig_assoc.cids.Shape())),
          uids(matx::make_tensor<typename decltype(uids)::type>(
              orig_assoc.uids.Shape())),
          parentCidPerUser(
              matx::make_tensor<typename decltype(parentCidPerUser)::type>(
                  orig_assoc.parentCidPerUser.Shape())),
          parentCidxPerUser(
              matx::make_tensor<typename decltype(parentCidxPerUser)::type>(
                  orig_assoc.parentCidxPerUser.Shape())),
          uidx_in_cidx(matx::make_tensor<typename decltype(uidx_in_cidx)::type>(
              orig_assoc.uidx_in_cidx.Shape())),
          cid_offsets(matx::make_tensor<typename decltype(cid_offsets)::type>(
              orig_assoc.cid_offsets.Shape())) {
      matx::copy(cellAssocIndicator, orig_assoc.cellAssocIndicator, stream);
      matx::copy(nActiveUsersInCell, orig_assoc.nActiveUsersInCell, stream);
      matx::copy(activeIndicator, orig_assoc.activeIndicator, stream);
      matx::copy(cids, orig_assoc.cids, stream);
      matx::copy(uids, orig_assoc.uids, stream);
      matx::copy(parentCidPerUser, orig_assoc.parentCidPerUser, stream);
      matx::copy(parentCidxPerUser, orig_assoc.parentCidxPerUser, stream);
      matx::copy(uidx_in_cidx, orig_assoc.uidx_in_cidx, stream);
      matx::copy(cid_offsets, orig_assoc.cid_offsets, stream);
    }

    __host__ void PrefetchDevice(cudaStream_t stream = 0) {
      nUsersInCell.PrefetchDevice(stream);
      nActiveUsersInCell.PrefetchDevice(stream);
      activeIndicator.PrefetchDevice(stream);
      cids.PrefetchDevice(stream);
      uids.PrefetchDevice(stream);
      parentCidPerUser.PrefetchDevice(stream);
      parentCidxPerUser.PrefetchDevice(stream);
      uidx_in_cidx.PrefetchDevice(stream);
      cid_offsets.PrefetchDevice(stream);
      cellAssocIndicator.PrefetchDevice(stream);
    }
  } assoc_;

  // helper for initializing Associations
  void initAssociations(
      const std::vector<cidType> &cids, const std::vector<uidType> &uids,
      const std::vector<std::map<uidType, index_type>> &uidx_in_cidx,
      cudaStream_t stream = nullptr) {
    // temporary compatibility until merge is complete
    init(size(cids), uids.size(), stream);

    THROW_IF_FALSE(size(uidx_in_cidx) == size(cids));
    index_type uidx_global = 0;
    assoc_.cid_offsets(0) = 0;
    for (int cidx = 0; cidx < size(cids); ++cidx) {
      for (const auto &[uid, uidx] : uidx_in_cidx[cidx]) {
        assoc_.uids(uidx_global) = uid;
        assoc_.parentCidPerUser(uidx_global) = cids[cidx];
        assoc_.parentCidxPerUser(uidx_global) = cidx;
        assoc_.uidx_in_cidx(uidx_global) = uidx_in_cidx[cidx].at(uid);
        assoc_.cellAssocIndicator(deploy_.get_cidx(cids[cidx]),
                                  deploy_.get_uidx(uid)) = 1;
        uidx_global++;
      }
      assoc_.cids(cidx) = cids[cidx];
      assoc_.nUsersInCell(cidx) = size(uidx_in_cidx[cidx]);
      assoc_.cid_offsets(1 + cidx) =
          assoc_.cid_offsets(cidx) + size(uidx_in_cidx[cidx]);
    }

    assoc_.nCells = size(cids);
    assoc_.nTotalAssociatedUsers = uidx_global;
  }

  Associations(const DeploymentInformation<cidType, uidType> &deploy,
               const decltype(uidx_in_cidx) &new_uidx_in_cidx,
               cudaStream_t stream = nullptr)
      : deploy_(deploy) {
    for (int cidx = 0; cidx < size(deploy.cids); ++cidx) {
      cidx_map[deploy.cids[cidx]] = cidx;
    }

    initAssociations(deploy.cids, deploy.uids, new_uidx_in_cidx, stream);

    update();
    assoc_.PrefetchDevice(stream);
  }

  Associations() = default;

  /**
      Copy constructor
  */
  Associations(const Associations<cidType, uidType> &orig_assoc)
      : uidx_in_cidx(orig_assoc.uidx_in_cidx), cidx_map(orig_assoc.cidx_map),
        virtual_cidx(orig_assoc.virtual_cidx), assoc_(orig_assoc.assoc_),
        deploy_(orig_assoc.deploy_) {}

  /**
      Generate the associations map between gnb and users
      We assume channels contains all relevant cids
  */
  Associations(const DeploymentInformation<cidType, uidType> &deploy,
               const Config &config,
               const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                         aerialsim::CfrType::BE> &channels,
               const std::vector<uidType> &slot_uid,
               cudaStream_t stream = nullptr)
      : uidx_in_cidx(size(deploy.cids)), deploy_(deploy) {

    for (int cidx = 0; cidx < size(deploy.cids); ++cidx) {
      cidx_map[deploy.cids[cidx]] = cidx;
    }

    initAssociations(deploy.cids, deploy.uids, uidx_in_cidx, stream);
    cudaStreamSynchronize(stream);

    const int nCells = size(channels.user_idx_map);
    THROW_IF_FALSE(nCells == size(cidx_map));

    // temporarily create one streamEvent per cid
    std::vector<cudaStream_t> streams(nCells);
    for (int i = 0; i < nCells; ++i) {
      cudaStreamCreate(&streams[i]);
    }
    std::vector<cudaEvent_t> streamEvents(nCells);
    for (int i = 0; i < nCells; ++i) {
      cudaEventCreateWithFlags(&streamEvents[i], cudaEventDisableTiming);
    }

    auto &self = *this;
    generate_associations(self, config, deploy, channels, slot_uid, streams,
                          streamEvents);

    for (auto &stream : streams) {
      cudaStreamDestroy(stream);
    }

    for (auto &event : streamEvents) {
      cudaEventDestroy(event);
    }
  }

  /**
      Generate the associations map between gnb and users
      We assume channels contains all relevant cids
  */
  Associations(const Associations<cidType, uidType> &orig_assoc,
               const Config &config,
               const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                         aerialsim::CfrType::BE> &channels,
               const std::vector<uidType> &slot_uidx,
               cudaStream_t stream = nullptr)
      : uidx_in_cidx(orig_assoc.uidx_in_cidx), cidx_map(orig_assoc.cidx_map),
        virtual_cidx(orig_assoc.virtual_cidx),
        assoc_(orig_assoc.assoc_, stream), deploy_(orig_assoc.deploy_) {

    const int nCells = size(channels.user_idx_map);
    THROW_IF_FALSE(nCells == size(cidx_map));

    // temporarily create one streamEvent per cid
    std::vector<cudaStream_t> streams(nCells);
    for (int i = 0; i < nCells; ++i) {
      cudaStreamCreate(&streams[i]);
    }
    std::vector<cudaEvent_t> streamEvents(nCells);
    for (int i = 0; i < nCells; ++i) {
      cudaEventCreateWithFlags(&streamEvents[i], cudaEventDisableTiming);
    }

    cudaStreamSynchronize(
        stream); // wait for assoc_ copy constructor to finish on GPU

    auto &self = *this;
    generate_associations(self, config, deploy_, channels, slot_uidx, streams,
                          streamEvents);

    for (auto &stream : streams) {
      cudaStreamDestroy(stream);
    }

    for (auto &event : streamEvents) {
      cudaEventDestroy(event);
    }
  }

  Associations(const Associations<cidType, uidType> &orig_assoc,
               const Schedule<uidType> &schedule, cudaStream_t stream = nullptr)
      : uidx_in_cidx(orig_assoc.uidx_in_cidx), cidx_map(orig_assoc.cidx_map),
        virtual_cidx(orig_assoc.virtual_cidx),
        assoc_(orig_assoc.assoc_, stream), deploy_(orig_assoc.deploy_) {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
    this->update_by_schedule(schedule, stream);
  }

  inline uidType get_uid(index_type cidx, index_type uidx_in_cidx) const {
    const auto uidx = assoc_.cid_offsets(cidx) + uidx_in_cidx;
    return assoc_.uids(uidx);
  }

  inline uidType get_uid(index_type global_uidx) const {
    return assoc_.uids(global_uidx);
  }

  inline cidType get_cid(index_type cidx) const { return assoc_.cids(cidx); }

  inline index_type get_cidx(cidType cid) const {
    if (cidx_map.find(cid) != cidx_map.end()) {
      return cidx_map.at(cid);
    }
    THROW_AERIAL_SIM_EXCEPTION("cid=" + std::to_string(cid) + " not found");
  }

  inline index_type get_uidx(uidType uid) const {
    for (index_type uidx = 0; uidx < assoc_.uids.Size(0); uidx++) {
      if (uid == assoc_.uids(uidx)) {
        return uidx;
      }
    }
    THROW_AERIAL_SIM_EXCEPTION("uid=" + std::to_string(uid) + " not found");
  }

  inline int get_parent_cid_by_uid(uidType uid) const {
    for (index_type uidx = 0; uidx < assoc_.nTotalAssociatedUsers; uidx++) {
      if (uid == assoc_.uids(uidx)) {
        return assoc_.parentCidPerUser(uidx);
      }
    }
    return -1;
  }

  inline index_type get_uidx_in_cidx(index_type cidx, uidType uid) const {
    return uidx_in_cidx.at(cidx).at(uid);
  }

  inline uint32_t get_nusers_cidx(index_type cidx) const {
    return assoc_.cid_offsets(cidx + 1) - assoc_.cid_offsets(cidx);
  }

  inline uint32_t get_nvirtual_cell() const {
    uint32_t virtual_cell_num = 0;
    for (auto c : virtual_cidx) {
      virtual_cell_num =
          virtual_cell_num > (c + 1) ? virtual_cell_num : (c + 1);
    }
    return virtual_cell_num;
  }

  inline auto get_nTotalCells() const { return assoc_.cids.Size(0); }

  inline auto get_nTotalUsers() const { return assoc_.uids.Size(0); }

  inline auto get_nActiveCells() const { return assoc_.nActiveCells; }

  auto get_ActiveCells() const {
    std::vector<cidType> active_cid;
    for (int c = 0; c < assoc_.nCells; c++) {
      if (assoc_.nActiveUsersInCell(c) > 0) {
        active_cid.push_back(assoc_.cids(c));
      }
    }
    assert(get_nActiveCells() == size(active_cid));
    return active_cid;
  }

  auto get_ActiveUsers() const {
    auto active_cells = get_ActiveCells();

    std::vector<cidType> active_users;
    for (const auto cid : active_cells) {
      auto cidx = cidx_map.at(cid);
      for (int uidx_in_cidx = 0; uidx_in_cidx < assoc_.nUsersInCell(cidx);
           ++uidx_in_cidx) {
        auto uid = get_uid(cidx, uidx_in_cidx);
        auto uidx = get_uidx(uid);
        if (assoc_.activeIndicator(uidx) > 0) {
          active_users.push_back(uid);
        }
      }
    }
    assert(get_nActiveUsers() == size(active_users));
    return active_users;
  }

  inline auto get_nActiveUsers() const { return assoc_.nActiveUsers; }

  void init(uint32_t maxTotalCellsSupported, uint32_t maxTotalUsersSupported,
            cudaStream_t stream = nullptr) {
    MATX_NVTX_START("Associations::init", matx::MATX_NVTX_LOG_USER);
    assoc_.nCells = 0;
    assoc_.nTotalAssociatedUsers = 0;

    assoc_.nUsersInCell.Shallow(
        matx::make_tensor<typename decltype(assoc_.nUsersInCell)::type, 1>(
            {maxTotalCellsSupported}));
    assoc_.nActiveUsersInCell.Shallow(
        matx::make_tensor<typename decltype(assoc_.nActiveUsersInCell)::type,
                          1>({maxTotalCellsSupported}));
    assoc_.cids.Shallow(
        matx::make_tensor<typename decltype(assoc_.cids)::type, 1>(
            {maxTotalCellsSupported}));
    assoc_.uids.Shallow(
        matx::make_tensor<typename decltype(assoc_.uids)::type, 1>(
            {maxTotalUsersSupported}));
    assoc_.parentCidPerUser.Shallow(
        matx::make_tensor<typename decltype(assoc_.parentCidPerUser)::type, 1>(
            {maxTotalUsersSupported}));
    assoc_.parentCidxPerUser.Shallow(
        matx::make_tensor<typename decltype(assoc_.parentCidxPerUser)::type, 1>(
            {maxTotalUsersSupported}));
    assoc_.uidx_in_cidx.Shallow(
        matx::make_tensor<typename decltype(assoc_.uidx_in_cidx)::type, 1>(
            {maxTotalUsersSupported}));
    assoc_.activeIndicator.Shallow(
        matx::make_tensor<typename decltype(assoc_.activeIndicator)::type, 1>(
            {maxTotalUsersSupported}));
    assoc_.cid_offsets.Shallow(
        matx::make_tensor<typename decltype(assoc_.cid_offsets)::type, 1>(
            {maxTotalCellsSupported + 1}));
    assoc_.cellAssocIndicator.Shallow(
        matx::make_tensor<typename decltype(assoc_.cellAssocIndicator)::type,
                          2>({maxTotalCellsSupported, maxTotalUsersSupported}));

    (assoc_.nActiveUsersInCell = 0).run(stream);
    (assoc_.activeIndicator = 0).run(stream);
    (assoc_.cellAssocIndicator = 0).run(stream);

    cudaStreamSynchronize(stream);
  }

  // Checks if Associations has been scheduled
  bool isScheduled() const { return (assoc_.nActiveUsers > 0); }

private:
  // update based on assoc_
  void update() {
    std::vector<cidType> parentCidPerUser(assoc_.parentCidPerUser.Data(),
                                          assoc_.parentCidPerUser.Data() +
                                              assoc_.nTotalAssociatedUsers);

    assoc_.cid_offsets(0) = 0;
    for (int c = 0; c < get_nTotalCells(); c++) {
      assoc_.cid_offsets(1 + c) =
          assoc_.cid_offsets(c) + assoc_.nUsersInCell(c);
    }

    // compute cid to cidx mapping
    for (std::size_t cidx = 0; cidx < assoc_.cids.Size(0); cidx++) {
      const auto cid = assoc_.cids(cidx);
      cidx_map[cid] = cidx;
    }

    // compute uidx_in_cidx
    uidx_in_cidx.clear();
    uidx_in_cidx.resize(assoc_.nCells);
    std::size_t uidx = 0;
    for (auto cid : parentCidPerUser) {
      auto uid = get_uid(uidx);
      uidx_in_cidx[cidx_map[cid]][uid] = assoc_.uidx_in_cidx(uidx);
      uidx++;
    }

    nonAssociatedUids.clear();
    for (auto &uid : deploy_.uids) {
      if (get_parent_cid_by_uid(uid) == -1) {
        nonAssociatedUids.push_back(uid);
      }
    }
  }

  void update_by_schedule(const Schedule<uidType> &schedule,
                          cudaStream_t stream = nullptr) {

    // update virtual_cidx, split users in a UEG into different virtual cells
    virtual_cidx.resize(assoc_.nTotalAssociatedUsers);
    (assoc_.nActiveUsersInCell = 0).run(stream);
    cudaStreamSynchronize(stream);
    int pre_cidx = 0;
    int offset = 0;
    int max_ueg_idx = -1;
    assoc_.nActiveCells = 0;
    assoc_.nActiveUsers = 0;
    for (int uidx = 0; uidx < assoc_.nTotalAssociatedUsers; uidx++) {

      int c = assoc_.parentCidxPerUser(uidx);

      if (c > pre_cidx) { // enter another cell

        offset += max_ueg_idx + 1;
        max_ueg_idx = -1;
        pre_cidx = c;
      }

      virtual_cidx[uidx] = offset + schedule.get_uidx_in_ueg(assoc_.uids(uidx));

      if (schedule.data(uidx, 0) >= 0) {
        max_ueg_idx = max_ueg_idx > schedule.get_uidx_in_ueg(assoc_.uids(uidx))
                          ? max_ueg_idx
                          : schedule.get_uidx_in_ueg(assoc_.uids(uidx));
        assoc_.nActiveUsers++;
        assoc_.nActiveUsersInCell(c)++;
        assoc_.activeIndicator(uidx) = 1;
      } else {
        assoc_.activeIndicator(uidx) = 0;
        virtual_cidx[uidx] = -1;
      }
    }

    for (int c = 0; c < assoc_.nCells; c++) {
      if (assoc_.nActiveUsersInCell(c) > 0)
        assoc_.nActiveCells++;
    }
  }

  void reset() {
    uidx_in_cidx.clear();
    cidx_map.clear();
    virtual_cidx.clear();
  }

  /**
      generate_associations uses deploy because selAssociations is correlation
     map from all cids to all uids. Associations do not contain all of this
     information.
  */
  static void generate_associations(
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations, // output
      const Config &config,
      const aerialsim::DeploymentInformation<aerialsim::cidType,
                                             aerialsim::uidType> &deploy,
      const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                aerialsim::CfrType::BE> &channels,
      const std::vector<int> &rx_idx_list,
      const std::vector<cudaStream_t> &streams,
      const std::vector<cudaEvent_t> &streamEvents) {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
    THROW_IF_FALSE(size(deploy.cids) <= size(streamEvents));

    const int total_cells = size(deploy.cids);
    const int total_users = size(deploy.uids);

    const int nUsers = rx_idx_list.size(); // user number in this update

    auto mNormSums = matx::make_tensor<float, 2>({total_cells, nUsers});
    auto RSSI =
        matx::make_tensor<float, 1>({nUsers}, matx::MATX_ASYNC_DEVICE_MEMORY);

    (mNormSums = 0).run(streams[0]);

    for (int c = 0; c < total_cells; c++) {

      int cid = deploy.cids[c];

      float tx_power = pow(10, (config.get_gnb_power_by_cid(cid) - 30) / 10);

      auto mChannels = channels(cid);
      auto mChannels_slice =
          matx::slice<4>(mChannels, {0, 0, 0, 0, 0},
                         {matx::matxEnd, matx::matxDropDim, matx::matxEnd,
                          matx::matxEnd, matx::matxEnd});

      auto mNorms = matx::make_tensor<float, 1>({mChannels_slice.Size(0)});
      (mNorms = matx::sum(matx::abs2(mChannels_slice), {1, 2, 3}) * tx_power)
          .run(streams[c]);

      cudaStreamSynchronize(streams[c]);

      for (int u = 0; u < rx_idx_list.size(); u++) {
        int uid = rx_idx_list[u];
        if (channels.user_idx_map.at(cid).find(uid) !=
            channels.user_idx_map.at(cid).end()) {
          int uidx_in_channels = channels.user_idx_map.at(cid).at(uid);
          mNormSums(c, u) = mNorms(uidx_in_channels);
        }
      }
    }

    for (int i = 1; i < total_cells; i++) {
      cudaEventRecord(streamEvents[i], streams[i]);
      cudaStreamWaitEvent(streams[0], streamEvents[i]);
    }

    auto maxNorm = matx::make_tensor<float, 1>({nUsers});
    auto maxIdx = matx::make_tensor<matx::index_t, 1>({nUsers});
    auto RSRQ_update = matx::make_tensor<float, 2>({total_cells, nUsers});

    float noise_var_dbm = -174.0 + 10.0 * log10(config.bw) + config.ue_nf;
    float noise_pwr = pow(10.0, (noise_var_dbm - 30) / 10);

    (matx::mtie(maxNorm, maxIdx) = matx::argmax(mNormSums, {0}))
        .run(streams[0]);
    (maxIdx = maxIdx % mNormSums.Size(0)).run(streams[0]);
    (RSSI = matx::sum(mNormSums, {0}) + noise_pwr).run(streams[0]);
    (RSRQ_update =
         mNormSums / matx::clone<2>(RSSI, {total_cells, matx::matxKeepDim}))
        .run(streams[0]);

    // print(mNormSums);
    // print(RSRQ_update);

    matx::IFELSE(RSRQ_update > 0, RSRQ_update = 10 * matx::log10(RSRQ_update),
                 RSRQ_update = std::numeric_limits<float>::lowest())
        .run(streams[0]);

    // flag if a UE is currently connected to a cell.
    auto was_connected = matx::make_tensor<int, 1>(
        {associations.assoc_.cellAssocIndicator.Size(1)});
    (was_connected = matx::sum(associations.assoc_.cellAssocIndicator, {0}))
        .run(streams[0]);
    cudaStreamSynchronize(streams[0]);

    for (int u = 0; u < nUsers; u++) {
      matx::index_t global_u = deploy.get_uidx((rx_idx_list[u]));

      matx::index_t c = maxIdx(u);

      if (RSRQ_update(c, u) < -12) { // do not associate with any cell
        (matx::slice<1>(associations.assoc_.cellAssocIndicator, {0, global_u},
                        {matx::matxEnd, matx::matxDropDim}) = 0)
            .run(streams[0]);
        cudaStreamSynchronize(streams[0]);
      } else if (was_connected(global_u) ==
                 0) { // was not connected to any cell, now connect to strongest
        (matx::slice<1>(associations.assoc_.cellAssocIndicator, {0, global_u},
                        {matx::matxEnd, matx::matxDropDim}) = 0)
            .run(streams[0]);
        cudaStreamSynchronize(streams[0]);
        associations.assoc_.cellAssocIndicator(c, global_u) =
            1; // cidx * nUes + uidx
      } else {

        auto max = matx::make_tensor<int>({});
        auto previous_connected_c = matx::make_tensor<matx::index_t>({});
        (matx::mtie(max, previous_connected_c) = matx::argmax(
             matx::slice<1>(associations.assoc_.cellAssocIndicator,
                            {0, global_u}, {matx::matxEnd, matx::matxDropDim})))
            .run(streams[0]);
        cudaStreamSynchronize(streams[0]);

        if (std::abs(RSRQ_update(c, u) -
                         RSRQ_update(previous_connected_c(), u) >
                     0.5)) { // change greater than 0.5 dB, connect to new cell
          (matx::slice<1>(associations.assoc_.cellAssocIndicator, {0, global_u},
                          {matx::matxEnd, matx::matxDropDim}) = 0)
              .run(streams[0]);
          cudaStreamSynchronize(streams[0]);
          associations.assoc_.cellAssocIndicator(c, global_u) =
              1; // cidx * nUes + uidx
        }
      }
    }

    // update associations.assoc_ according to the binary matrix
    associations.assoc_.nCells = 0;
    associations.assoc_.nTotalAssociatedUsers = 0;
    associations.assoc_.nActiveCells = 0;

    for (int c = 0; c < total_cells; c++) {
      int cid = deploy.cids[c];
      associations.cidx_map[cid] = c;
      associations.assoc_.cids(associations.assoc_.nCells) = cid;
      associations.assoc_.nUsersInCell(associations.assoc_.nCells) = 0;
      for (int u = 0; u < total_users; u++) {
        int uid = deploy.uids[u];
        if (associations.assoc_.cellAssocIndicator(c, deploy.get_uidx(uid)) ==
            1) {
          associations.assoc_.uids(associations.assoc_.nTotalAssociatedUsers) =
              uid;
          associations.assoc_.parentCidPerUser(
              associations.assoc_.nTotalAssociatedUsers) = cid;
          associations.assoc_.parentCidxPerUser(
              associations.assoc_.nTotalAssociatedUsers) =
              associations.assoc_.nCells;
          associations.assoc_.uidx_in_cidx(
              associations.assoc_.nTotalAssociatedUsers) =
              associations.assoc_.nUsersInCell(associations.assoc_.nCells);
          associations.assoc_.nUsersInCell(associations.assoc_.nCells)++;
          associations.assoc_.nTotalAssociatedUsers++;
        }
      }
      associations.assoc_.nCells++;

      // nActiveCells can be derived once association happens and is updated in
      // case we want to reduce sparsity
      if (associations.assoc_.nUsersInCell(c) > 0) {
        associations.assoc_.nActiveCells++;
      }
    }

    associations.update();
  }

public:
  void Print() const {

    printf("-----------------associations------------------\n");
    printf("Total number cells: %zu %zu\n",
           static_cast<std::size_t>(get_nTotalCells()),
           static_cast<std::size_t>(assoc_.nCells));
    printf("Total number users: %zu \n",
           static_cast<std::size_t>(get_nTotalUsers()));
    int uidx = 0;
    for (int c = 0; c < get_nTotalCells(); c++) {
      printf("-------------------------------------------------\n");

      printf("Cell %d, cid: %d, nUsers in cell: %zu  \n", c, get_cid(c),
             uidx_in_cidx[c].size());
      for (int u = 0; u < uidx_in_cidx[c].size(); u++) {
        if (virtual_cidx.size() > u) {
          if (virtual_cidx[uidx] >= 0)
            printf("User %d, uid: %d, parent cid: %d, virtual cidx:%d \n", u,
                   assoc_.uids(uidx), assoc_.parentCidPerUser(uidx),
                   virtual_cidx[uidx]);
          else
            printf("User %d, uid: %d, parent cid: %d, virtual cidx:%d (not "
                   "scheduled) \n",
                   u, assoc_.uids(uidx), assoc_.parentCidPerUser(uidx),
                   virtual_cidx[uidx]);
        } else
          printf("User %d, uid: %d, parent cid: %d \n", u, assoc_.uids(uidx),
                 assoc_.parentCidPerUser(uidx));
        uidx++;
      }
    }
    printf("-------------------------------------------------\n");
  }

  py::dict toPython() const {
    py::dict data;

    auto pb = std::make_unique<matx::detail::MatXPybind>();
    auto np = pb->TensorViewToNumpy(assoc_.uids);
    data["uids"] = std::move(np);

    auto pb2 = std::make_unique<matx::detail::MatXPybind>();
    auto np2 = pb2->TensorViewToNumpy(assoc_.parentCidPerUser);
    data["parentCids"] = std::move(np2);

    return data;
  }
};

template <typename cidType, typename uidType, typename ValueType>
class DictByCidUid_Array {
public:
  using uid_type = uidType;
  using cid_type = cidType;
  using value_type = ValueType;

  /// number of items per user per
  std::unordered_map<cidType, matx::tensor_t<ValueType, 1>>
      nitems_per_user_per_cid;

  // items per user per cid
  std::unordered_map<cidType, matx::tensor_t<ValueType, 2>>
      items_per_user_per_cid;

  // users per cid
  std::unordered_map<cidType, UserMapValueType<uidType>> users_map;

  DictByCidUid_Array() = default;

  DictByCidUid_Array(
      const decltype(nitems_per_user_per_cid) &nitems,
      const decltype(items_per_user_per_cid) &items,
      const std::unordered_map<cidType, UserMapValueType<uidType>> &users)
      : nitems_per_user_per_cid(nitems), items_per_user_per_cid(items),
        users_map(users) {}

  virtual const matx::tensor_t<ValueType, 1> operator()(cidType cid,
                                                        uidType uid) const {
    auto uidx = users_map.at(cid).at(uid);
    auto &mtx = items_per_user_per_cid.at(cid);
    return matx::slice<1>(
        mtx, {uidx, 0},
        {matx::matxDropDim, nitems_per_user_per_cid.at(cid)(uidx)});
  }

  virtual matx::tensor_t<ValueType, 1> operator()(cidType cid, uidType uid) {
    auto uidx = users_map[cid][uid];
    auto &mtx = items_per_user_per_cid[cid];
    return matx::slice<1>(
        mtx, {uidx, 0},
        {matx::matxDropDim, nitems_per_user_per_cid.at(cid)(uidx)});
  }

  virtual ValueType &operator()(cidType cid, uidType uid, int idx) {
    auto uidx = users_map[cid][uid];
    auto &mtx = items_per_user_per_cid[cid];
    return mtx(uidx, idx);
  }
};

template <typename cidType, typename uidType, typename ValueType>
class Ports : public DictByCidUid_Array<cidType, uidType, ValueType> {
public:
  static int constexpr INVALID = -1;

  Ports() = default;

  // init layers with max size
  Ports(const Config &cfg, std::vector<int> &cids, const int max_n_users,
        cudaStream_t stream = nullptr) {
    for (auto cid : cids) {
      this->nitems_per_user_per_cid.emplace(
          cid, matx::make_tensor<ValueType, 1>({max_n_users}));
      this->items_per_user_per_cid.emplace(
          cid, matx::make_tensor<ValueType, 2>(
                   {max_n_users, cfg.dl_max_gnb_layers}));

      (this->nitems_per_user_per_cid.at(cid) = 0).run(stream);
      (this->items_per_user_per_cid.at(cid) = INVALID).run(stream);
    }
  }

  Ports(const py::dict &py_nports_user_cids, const py::dict &py_ports,
        const py::dict &py_users_map) {
    this->users_map =
        import_dict<cidType, UserMapValueType<uidType>>(py_users_map);
    this->nitems_per_user_per_cid =
        import_numpy_dict<cidType, matx::tensor_t<int, 1>>(py_nports_user_cids);
    this->items_per_user_per_cid =
        import_numpy_dict<cidType, matx::tensor_t<int, 2>>(py_ports);
  }

  void update_users_map_and_reset_data(
      const Associations<cidType, uidType> &associations, cudaStream_t stream) {
    this->users_map.clear();

    for (int uidx = 0; uidx < associations.assoc_.nTotalAssociatedUsers;
         uidx++) {

      auto uid = associations.get_uid(uidx);
      auto cid = associations.assoc_.parentCidPerUser(uidx);
      auto cidx = associations.assoc_.parentCidxPerUser(uidx);
      auto uidx_in_cidx = associations.get_uidx_in_cidx(cidx, uid);

      this->users_map[cid][uid] = uidx_in_cidx;
    }

    for (auto &[cid, ports_tensor] : this->items_per_user_per_cid) {
      (ports_tensor = INVALID).run(stream);
    }

    for (auto &[cid, nports_tensor] : this->nitems_per_user_per_cid) {
      (nports_tensor = 0).run(stream);
    }
    cudaStreamSynchronize(stream);
  }

  void reset_data(cudaStream_t stream) {
    for (auto &[cid, ports_tensor] : this->items_per_user_per_cid) {
      (ports_tensor = INVALID).run(stream);
    }
    for (auto &[cid, nports_tensor] : this->nitems_per_user_per_cid) {
      (nports_tensor = 0).run(stream);
    }
  }

  const auto nports_per_user(cidType cid) const {
    return this->nitems_per_user_per_cid.at(cid);
  }

  const auto ports_per_user(cidType cid, int uidx_in_cid) const {
    auto ports_tensor = this->items_per_user_per_cid.at(cid);
    return matx::slice<1>(
        ports_tensor, {uidx_in_cid, 0},
        {matx::matxDropDim, nports_per_user(cid)(uidx_in_cid)});
  }

  void print() const {
    for (auto &[cid, ports_tensor] : this->items_per_user_per_cid) {
      printf("ports cid %d \n", cid);
      matx::print(ports_tensor);
    }
    for (auto &[cid, nports_tensor] : this->nitems_per_user_per_cid) {
      printf("nports cid %d \n", cid);
      matx::print(nports_tensor);
    }
  }

  py::dict toPython() const {
    py::dict data;

    for (auto &[cid, layers_tensor] : this->items_per_user_per_cid) {
      auto pb = std::make_unique<matx::detail::MatXPybind>();
      auto np = pb->TensorViewToNumpy(this->items_per_user_per_cid.at(cid));
      data[py::int_(cid)] = std::any_cast<decltype(np)>(std::move(np));
    }

    return data;
  }
};

template <typename cidType, typename uidType, typename ValueType>
class Layers : public DictByCidUid_Array<cidType, uidType, ValueType> {
public:
  static int constexpr INVALID = -1;

  Layers() = default;

  // init layers with max size
  Layers(const Config &cfg, std::vector<int> &cids, const int max_n_users,
         cudaStream_t stream = nullptr) {
    for (auto cid : cids) {
      this->nitems_per_user_per_cid.emplace(
          cid, matx::make_tensor<ValueType, 1>({max_n_users}));
      this->items_per_user_per_cid.emplace(
          cid,
          matx::make_tensor<ValueType, 2>({max_n_users, cfg.dl_max_ue_layers}));

      (this->nitems_per_user_per_cid.at(cid) = 0).run(stream);
      (this->items_per_user_per_cid.at(cid) = INVALID).run(stream);
    }
  }

  Layers(const py::dict &py_nlayers_user_cids, const py::dict &py_layers,
         const py::dict &py_users_map)
      : DictByCidUid_Array<cidType, uidType, ValueType>(
            import_numpy_dict<cidType, matx::tensor_t<int, 1>>(
                py_nlayers_user_cids),
            import_numpy_dict<cidType, matx::tensor_t<int, 2>>(py_layers),
            import_dict<cidType, UserMapValueType<uidType>>(py_users_map)) {}

  Layers(
      const std::unordered_map<cidType, matx::tensor_t<ValueType, 1>>
          &nlayers_user_cids,
      const std::unordered_map<cidType, matx::tensor_t<ValueType, 2>> &layers,
      const std::unordered_map<cidType, UserMapValueType<uidType>> &users_map)
      : DictByCidUid_Array<cidType, uidType, ValueType>(nlayers_user_cids,
                                                        layers, users_map) {}

  const auto nlayers_per_user(cidType cid) const {
    return this->nitems_per_user_per_cid.at(cid);
  }

  const auto layers_per_user(cidType cid, int uidx_in_cid) const {
    auto layers_tensor = this->items_per_user_per_cid.at(cid);
    return matx::slice<1>(
        layers_tensor, {uidx_in_cid, 0},
        {matx::matxDropDim, nlayers_per_user(cid)(uidx_in_cid)});
  }

  void update_users_map_and_reset_data(
      const Associations<cidType, uidType> &associations, cudaStream_t stream) {
    this->users_map.clear();
    for (int uidx = 0; uidx < associations.assoc_.nTotalAssociatedUsers;
         uidx++) {

      auto uid = associations.get_uid(uidx);
      auto cid = associations.assoc_.parentCidPerUser(uidx);
      auto cidx = associations.assoc_.parentCidxPerUser(uidx);
      auto uidx_in_cidx = associations.get_uidx_in_cidx(cidx, uid);

      this->users_map[cid][uid] = uidx_in_cidx;
    }

    for (auto &[cid, layers_tensor] : this->items_per_user_per_cid) {
      (layers_tensor = INVALID).run(stream);
    }

    for (auto &[cid, nlayers_tensor] : this->nitems_per_user_per_cid) {
      (nlayers_tensor = 0).run(stream);
    }
    cudaStreamSynchronize(stream);
  }

  void print() const {
    for (auto &[cid, layers_tensor] : this->items_per_user_per_cid) {
      printf("layers cid %d \n", cid);
      matx::print(layers_tensor);
    }
    for (auto &[cid, nlayers_tensor] : this->nitems_per_user_per_cid) {
      printf("nlayers cid %d \n", cid);
      matx::print(nlayers_tensor);
    }
  }

  py::dict toPython() const {
    py::dict data;

    for (auto &[cid, layers_tensor] : this->items_per_user_per_cid) {
      auto pb = std::make_unique<matx::detail::MatXPybind>();
      auto np = pb->TensorViewToNumpy(this->items_per_user_per_cid.at(cid));
      data[py::int_(cid)] = std::any_cast<decltype(np)>(std::move(np));
    }

    return data;
  }
};

// Returns ue per PRB
template <typename cidType, typename ValueType> class Prbs {
public:
  using UsersTensorType = matx::tensor_t<ValueType, 3>;
  using NUsersType = matx::tensor_t<int, 2>;
  using index_type = uint32_t;
  using uidType = int;

  static int constexpr INVALID = -1;

  // user_idx relative to cid[cidx, prb, max_ue_per_prb] stores uidx in cidx in
  // prb
  UsersTensorType users_per_prb;

  // cid_idx_map[cid] -> cidx
  std::unordered_map<cidType, index_type> cid_idx_map;

  // number of users[cidx, prb]
  NUsersType nue_per_prb;

  Prbs(const py::array &py_nue_per_prb_cids, const py::array &py_users_per_prb,
       const py::dict &cid_map)
      : users_per_prb(import_numpy<UsersTensorType>(py_users_per_prb)),
        cid_idx_map(import_dict<cidType, index_type>(cid_map)),
        nue_per_prb(import_numpy<NUsersType>(py_nue_per_prb_cids)) {
    THROW_IF_FALSE(users_per_prb.Size(1) == nue_per_prb.Size(1));
  }

  Prbs(const NUsersType &nue, const UsersTensorType &users_per_prb,
       const Associations<cidType, uidType> &assoc)
      : users_per_prb(users_per_prb), cid_idx_map(assoc.cidx_map),
        nue_per_prb(nue) {}

  __host__ const auto operator()(index_type cidx, index_type i) const {
    return matx::slice<1>(
        users_per_prb, {cidx, i, 0},
        {matx::matxDropDim, matx::matxDropDim, matx::matxEnd});
  }

  __host__ const auto operator()(index_type cidx) const {
    return matx::slice<2>(users_per_prb, {cidx, 0, 0},
                          {matx::matxDropDim, matx::matxEnd, matx::matxEnd});
  }

  const auto nusers_cid(index_type cidx) const {
    return matx::slice<1>(nue_per_prb, {cidx, 0},
                          {matx::matxDropDim, matx::matxEnd});
  }
};

// Prbs factory from schedule
template <typename cidType, typename uidType>
static auto
makePrbs(const Config &config, const Associations<cidType, uidType> &assoc,
         const Schedule<uidType> &schedule, cudaStream_t stream = nullptr) {

  typename Prbs<cidType, int>::NUsersType nue_per_prb =
      matx::make_tensor<int, 2>(
          {assoc.get_nTotalCells(),
           config.subcarriers / config.subcarriers_per_prb});
  typename Prbs<cidType, int>::UsersTensorType users_per_prb =
      matx::make_tensor<int, 3>(
          {assoc.get_nTotalCells(),
           config.subcarriers / config.subcarriers_per_prb,
           std::max(config.dl_max_ue_per_prb, config.ul_max_ue_per_prb)});

  (nue_per_prb = 0).run(stream);
  (users_per_prb = Prbs<cidType, int>::INVALID).run(stream);

  cudaStreamSynchronize(stream);

  for (int uidx = 0; uidx < assoc.assoc_.nTotalAssociatedUsers; uidx++) {
    int uid = assoc.assoc_.uids(uidx);
    int c = assoc.assoc_.parentCidxPerUser(uidx);
    for (int prb_idx = schedule[uid](0); prb_idx < schedule[uid](1);
         prb_idx++) {
      users_per_prb(c, prb_idx, nue_per_prb(c, prb_idx)) =
          assoc.get_uidx_in_cidx(c, uid);
      nue_per_prb(c, prb_idx) += 1;
    }
  }

  return Prbs<cidType, int>(nue_per_prb, users_per_prb, assoc);
};

template <typename T>
std::unordered_map<T, int> list_to_index_map(const std::vector<T> &list) {
  std::unordered_map<T, int> map;
  for (int i = 0; i < size(list); ++i) {
    map[list[i]] = i;
  }
  return map;
}

// this abstraction is the beamformers used for SINR estimation right after CFR
// updates. It's not the final beamformers
template <typename ValueType, typename AssociationsType>
class PreliminaryBeamformers {
public:
  using PrebeamformersTensorType = matx::tensor_t<ValueType, 4>;
  using SinglarValueType = matx::tensor_t<float, 3>;
  using cidType = typename AssociationsType::cid_type;
  using index_type = std::size_t;

  Config config;

  // maps users_map[cid][uid] -> uidx
  std::unordered_map<cidType, std::unordered_map<uidType, py::ssize_t>>
      user_idx_map;

  // data[cid][uidx, prb group idx, tx ant num, tx ant num]
  std::unordered_map<cidType, PrebeamformersTensorType>
      data_V; // pre beamformers: V

  std::unordered_map<cidType, SinglarValueType>
      singular_values; // singular values

  std::unordered_map<cidType, PrebeamformersTensorType> data_U; //

  PreliminaryBeamformers() = default;

  PreliminaryBeamformers(Config cfg, py::dict &py_prebeamformers_V,
                         py::dict &py_singular_values,
                         py::dict &py_prebeamformers_U,
                         const py::dict &py_users_map)
      : data_V(import_numpy_dict<cidType, PrebeamformersTensorType>(
            py_prebeamformers_V)),
        singular_values(
            import_numpy_dict<cidType, SinglarValueType>(py_singular_values)),
        data_U(import_numpy_dict<cidType, PrebeamformersTensorType>(
            py_prebeamformers_U)),
        config(cfg) {
    THROW_IF_FALSE(py::len(py_users_map) == py::len(py_prebeamformers_V));
    user_idx_map =
        import_dict<cidType, std::unordered_map<uidType, py::ssize_t>>(
            py_users_map);
  }

  PreliminaryBeamformers(
      Config config,
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                aerialsim::CfrType::BE> &channels,
      const std::vector<int> &uids_list, const int nPrbGrp, const bool is_DL,
      cudaStream_t stream = nullptr)
      : config(config) {

    generate_prebeamformers(associations, channels, uids_list, nPrbGrp, is_DL,
                            {stream});
  }

  void generate_prebeamformers(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                aerialsim::CfrType::BE> &channels,
      const std::vector<int> &uids_list, const int nPrbGrp, const bool is_DL,
      std::vector<cudaStream_t> streams = {}) {

    int total_cells = associations.get_nTotalCells();
    [[maybe_unused]] int svd_iterations = 60;

    std::vector<cudaStream_t> streams_(total_cells);
    for (int c = 0; c < total_cells; c++) {
      if (streams.size() == 0) {
        streams_[c] = 0; // use default stream
      } else if (streams.size() == 1) {
        streams_[c] = streams[0];
      } else {
        streams_[c] = streams[c];
      }
    }

    // assuming config.ue_panel_el() <= config.gnb_panel_el();
    THROW_IF_FALSE(config.ue_panel_el() <= config.gnb_panel_el());

    int tx_ant_num = 0;
    int rx_ant_num = 0;
    if (is_DL || config.gnb_panel_el() ==
                     64) { // cumac 64T64R channel use the same layout as DL
      tx_ant_num = config.gnb_panel_el();
      rx_ant_num = config.ue_panel_el();
    } else {
      tx_ant_num = config.ue_panel_el();
      rx_ant_num = config.gnb_panel_el();
    }

    user_idx_map.clear();
    for (int c = 0; c < total_cells; c++) {

      // int cid = cid_convention(c);
      int cid = associations.get_cid(c);

      // may have better structure to avoid loops?
      int cid_user_num_under_rx_list = 0;
      for (int u = 0; u < uids_list.size(); u++) {
        int uid = uids_list[u];
        if (associations.get_parent_cid_by_uid(uid) == cid) {
          cid_user_num_under_rx_list++;
        }
      }

      if (!cid_user_num_under_rx_list)
        continue;

      data_V.emplace(cid, matx::make_tensor<aerialsim::ChannelsValueType, 4>(
                              {cid_user_num_under_rx_list, nPrbGrp, tx_ant_num,
                               tx_ant_num}));
      singular_values.emplace(
          cid, matx::make_tensor<float, 3>({cid_user_num_under_rx_list, nPrbGrp,
                                            config.ue_panel_el()}));
      data_U.emplace(cid, matx::make_tensor<aerialsim::ChannelsValueType, 4>(
                              {cid_user_num_under_rx_list, nPrbGrp, rx_ant_num,
                               rx_ant_num}));

      auto mH_batch = matx::make_tensor<aerialsim::ChannelsValueType, 4>(
          {cid_user_num_under_rx_list, nPrbGrp, rx_ant_num, tx_ant_num},
          matx::MATX_ASYNC_DEVICE_MEMORY, streams_[c]);

      auto &U = data_U.at(cid);
      auto &S = singular_values.at(cid);
      auto VT = matx::make_tensor<aerialsim::ChannelsValueType, 4>(
          {cid_user_num_under_rx_list, nPrbGrp, tx_ant_num, tx_ant_num},
          matx::MATX_ASYNC_DEVICE_MEMORY, streams_[c]);

      // find the UEs associated with this cell
      int uidx_in_cidx = 0;
      for (int u = 0; u < uids_list.size(); u++) {
        int uid = uids_list[u];
        if (associations.get_parent_cid_by_uid(uid) == cid) {
          // copy channel for batch SVD
          (matx::slice<3>(mH_batch, {uidx_in_cidx, 0, 0, 0},
                          {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                           matx::matxEnd}) =
               channels.get_subchannel(cid, uid, is_DL))
              .run(streams_[c]);
          user_idx_map[cid][uid] = uidx_in_cidx;
          uidx_in_cidx++;
        }
      }

      (U = 0).run(streams_[c]);
      (S = 0).run(streams_[c]);
      (VT = 0).run(streams_[c]);

      auto VT_svd = matx::slice(VT, {0, 0, 0, 0},
                                {matx::matxEnd, matx::matxEnd,
                                 std::min(mH_batch.Size(2), mH_batch.Size(3)),
                                 matx::matxEnd});
      auto U_svd = matx::slice(U, {0, 0, 0, 0},
                               {matx::matxEnd, matx::matxEnd, matx::matxEnd,
                                std::min(mH_batch.Size(2), mH_batch.Size(3))});
      // (matx::mtie(U_svd, S, VT_svd) =
      //      matx::svd(mH_batch, matx::SVDMode::REDUCED))
      //     .run(streams_[c]);
      (matx::mtie(U_svd, S, VT_svd) = matx::svdbpi(mH_batch, svd_iterations))
          .run(streams_[c]);

      (data_V[cid] = matx::hermitianT(VT)).run(streams_[c]);
      cudaStreamSynchronize(streams_[c]);
    }
  }

  auto get_prebeamformers_V(cidType cid, uidType uid) const {

    auto uidx = user_idx_map.at(cid).at(uid);
    auto &mtx = data_V.at(cid);
    return matx::slice<3>(
        mtx, {uidx, 0, 0, 0},
        {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
  }

  auto get_prebeamformers_U(cidType cid, uidType uid) const {

    auto uidx = user_idx_map.at(cid).at(uid);
    auto &mtx = data_U.at(cid);
    return matx::slice<3>(
        mtx, {uidx, 0, 0, 0},
        {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
  }

  auto get_singular_values(cidType cid, uidType uid) const {

    auto uidx = user_idx_map.at(cid).at(uid);
    auto &mtx = singular_values.at(cid);
    return matx::slice<2>(mtx, {uidx, 0, 0},
                          {matx::matxDropDim, matx::matxEnd, matx::matxEnd});
  }

  py::dict toPython() const {
    py::dict pydata;

    for (auto &[cid, cid_data] : data_V) {
      auto pb = std::make_unique<matx::detail::MatXPybind>();
      auto np = pb->TensorViewToNumpy(cid_data);
      pydata[py::int_(cid)] = std::move(np);
    }

    pydata["user_idx_map"] = user_idx_map;

    return pydata;
  }
};

template <typename ValueType, typename AssociationsType, NodeType node_type,
          DirectionAttribute direction>
class Beamformers {
public:
  using value_type = ValueType;
  using cidType = typename AssociationsType::cid_type;
  static constexpr NodeType nodeType = node_type;
  std::unordered_map<cidType, uint32_t> cid_idx_map;

  // data[cidx, k, total_layers_per_prb < ue_panel_el < gnb_panel_el,
  // gnb_panel_el]
  matx::tensor_t<ValueType, 4> beamformers;

  // This is used for DL, in corner cases some cell does not have any users,
  // still store the beamformers consecutively. Not sure if it is compatible
  // with UL
  Beamformers(const Config &cfg, const AssociationsType &associations,
              cudaStream_t stream = nullptr)
      : beamformers(initializeTensor(cfg, associations)) {
    (beamformers = 0.).run(stream);

    if constexpr (direction == DL) {
      int active_cidx = 0;
      cid_idx_map.clear();
      for (int c = 0; c < associations.get_nTotalCells(); c++) {
        cidType cid = associations.assoc_.cids(c);
        if (associations.assoc_.nActiveUsersInCell(c) > 0) {
          cid_idx_map[cid] = active_cidx;
          active_cidx++;
        }
      }
    }
  }

  static matx::tensor_t<ValueType, 4>
  initializeTensor(const Config &cfg, const AssociationsType &associations) {

    // Note: the DL BF dimension is up to max_dmrs_ports, to directly support
    // cuphy's TF layout when having non-sequential ports. BF cal is designed
    // corresponding to ports.
    // TODO: may think about refactoring dimension up to max_layers, and extract
    // corresponding TFs. Which might be cleaner and save memory.
    if constexpr (direction == DL) {
      if constexpr (node_type == NodeType::gNB) {
        // JW: if get_nActiveCells is 0, we need to call schedule first
        THROW_IF_FALSE(associations.get_nActiveCells() > 0);
        return matx::make_tensor<ValueType>(
            {associations.get_nActiveCells(), cfg.subcarriers,
             cfg.gnb_panel_el(), cfg.max_dmrs_ports()});
      } else {
        return matx::make_tensor<ValueType>(
            {associations.get_nActiveCells(), cfg.subcarriers,
             cfg.ue_panel_el(),
             cfg.ue_panel_el()}); // To revisit when having UE beamforming
      }
    } else {
      // UL direction
      if constexpr (node_type == NodeType::gNB) {
        return matx::make_tensor<ValueType>(
            {static_cast<int>(associations.get_nTotalCells()), cfg.subcarriers,
             cfg.ul_max_gnb_layers, cfg.gnb_panel_el()});
      } else {
        return matx::make_tensor<ValueType>(
            {static_cast<int>(associations.get_nTotalCells()), cfg.subcarriers,
             cfg.ul_max_ue_layers, cfg.ue_panel_el()});
      }
    }
  }

  auto &operator=(const py::object &matx_beamformer) {
    auto tensor =
        import_numpy<decltype(beamformers)>(matx_beamformer.attr("data"));
    THROW_IF_FALSE(tensor.Shape() == beamformers.Shape());
    beamformers.Shallow(tensor);
    return *this;
  }

  auto &data() { return beamformers; }

  const auto &data() const { return beamformers; }

  auto get_cidx(int cidx) {
    return matx::slice<3>(
        beamformers, {cidx, 0, 0, 0},
        {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
  }

  auto get_cidx(int cidx) const {
    return matx::slice<3>(
        beamformers, {cidx, 0, 0, 0},
        {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
  }

  const pybind11::array_t<matx::detail::matx_convert_complex_type<ValueType>>
  toPython() const {
    auto pb = std::make_unique<matx::detail::MatXPybind>();
    return std::move(pb->TensorViewToNumpy(beamformers));
  }
};

enum ReductionType { AVERAGING, MIDDLE };

template <typename cidType, typename AssociationsType,
          ReductionType RT = ReductionType::AVERAGING>
class BeamformingScLevelGroups {
public:
  static constexpr ReductionType reductionType = RT;
  int subcarriers_per_group = -1;
  std::unordered_map<cidType, matx::tensor_t<int, 2>> subcarrier_ranges;

  BeamformingScLevelGroups(const Config &config,
                           const AssociationsType &assoc) {
    for (int c = 0; c < assoc.assoc_.nCells; c++) {
      cidType cid = assoc.assoc_.cids(c);
      auto ranges = matx::make_tensor<int, 2>({config.subcarriers, 2});
      for (int i = 0; i < config.subcarriers; ++i) {
        ranges(i, 0) = i;
        ranges(i, 1) = i + 1;
      }
      subcarrier_ranges[cid].Shallow(ranges);
    }
    subcarriers_per_group = 1;
  }

  const auto &operator[](const cidType &cid) const {
    return subcarrier_ranges.at(cid);
  }

  const auto getGroupCnt(const cidType &cid) const {
    return subcarrier_ranges.at(cid).Size(0);
  }
};

template <typename cidType, typename AssociationsType,
          ReductionType RT = ReductionType::MIDDLE>
class BeamformingPrbgLevelGroups {
public:
  static constexpr ReductionType reductionType = RT;
  int subcarriers_per_group = -1;
  std::unordered_map<cidType, matx::tensor_t<int, 2>> subcarrier_ranges;

  BeamformingPrbgLevelGroups(const Config &config,
                             const AssociationsType &assoc, int prbgSize) {
    subcarriers_per_group = 12 * prbgSize;
    for (int c = 0; c < assoc.assoc_.nCells; c++) {
      cidType cid = assoc.assoc_.cids(c);
      auto ranges = matx::make_tensor<int, 2>(
          {config.subcarriers / subcarriers_per_group, 2});
      for (int i = 0; i < config.subcarriers / subcarriers_per_group; ++i) {
        ranges(i, 0) = i * subcarriers_per_group;
        ranges(i, 1) = (i + 1) * subcarriers_per_group;
      }
      subcarrier_ranges[cid].Shallow(ranges);
    }
  }

  const auto &operator[](const cidType &cid) const {
    return subcarrier_ranges.at(cid);
  }

  const auto getGroupCnt(const cidType &cid) const {
    return subcarrier_ranges.at(cid).Size(0);
  }
};

template <typename cidType, typename AssociationsType,
          ReductionType RT = ReductionType::MIDDLE>
class BeamformingUegLevelGroups {
public:
  static constexpr ReductionType reductionType = RT;
  int subcarriers_per_group = -1; // not a constant for different groups
  std::unordered_map<cidType, matx::tensor_t<int, 2>> subcarrier_ranges;

  BeamformingUegLevelGroups(const Config &config, const AssociationsType &assoc,
                            const Schedule<uidType> &schedule) {
    for (int cidx = 0; cidx < assoc.assoc_.nCells; cidx++) {
      cidType cid = assoc.assoc_.cids(cidx);
      int nUEG = 0;
      for (const auto &[uid, uidx] : assoc.uidx_in_cidx[cidx]) {
        nUEG = max(schedule.get_ueg_idx(uid) + 1, nUEG);
      }
      if (nUEG > 0) {
        auto ranges = matx::make_tensor<int, 2>({nUEG, 2});
        for (const auto &[uid, uidx] : assoc.uidx_in_cidx[cidx]) {
          if (schedule[uid](0) >= 0) {
            ranges(schedule.get_ueg_idx(uid), 0) =
                schedule[uid](0) * config.subcarriers_per_prb;
            ranges(schedule.get_ueg_idx(uid), 1) =
                schedule[uid](1) * config.subcarriers_per_prb;
          }
        }
        subcarrier_ranges[cid].Shallow(ranges);
      }
    }
  }

  const auto &operator[](const cidType &cid) const {
    return subcarrier_ranges.at(cid);
  }

  const auto getGroupCnt(const cidType &cid) const {
    return subcarrier_ranges.at(cid).Size(0);
  }
};

template <typename cidType, typename ValueType, typename AssociationsType,
          asimBeamformingMethod_t algorithm>
class UserSnr {
public:
  // data[cid, prb, ue]
  matx::tensor_t<ValueType, 3> data;

  std::unordered_map<cidType, uint32_t> cid_idx_map;

  UserSnr(const Config &cfg, const AssociationsType &assoc)
      : data(matx::make_tensor<ValueType>(
            {static_cast<int>(assoc.get_nTotalCells()),
             cfg.subcarriers / cfg.subcarriers_per_prb,
             algorithm == ASIM_BF_ZF
                 ? std::max(cfg.dl_max_ue_per_prb, cfg.ul_max_ue_per_prb)
                 : 1})),
        cid_idx_map(assoc.cidx_map) {}

  const auto toPython() const {
    auto pb = std::make_unique<matx::detail::MatXPybind>();
    return std::move(pb->TensorViewToNumpy(data));
  }
};

template <typename uidType, typename ValueType> class Sinrs {
public:
  // data[uidx, prb]
  matx::tensor_t<ValueType, 2> data;

  // avg sinr over scheduled prbs
  matx::tensor_t<ValueType, 1> avg;

  Sinrs() = default;

  Sinrs(const Config &cfg, const Associations<cidType, uidType> &associations)
      : data(matx::make_tensor<ValueType>(
            {static_cast<int>(associations.get_nTotalUsers()),
             cfg.subcarriers / cfg.subcarriers_per_prb})),
        avg(matx::make_tensor<ValueType>(
            {static_cast<int>(associations.get_nTotalUsers())})) {}

  const auto toPython() const {
    auto pb = std::make_unique<matx::detail::MatXPybind>();
    return std::move(pb->TensorViewToNumpy(data));
  }
};

template <typename uidType, typename McsValueType> class Mcss {
public:
  using index_type = int;

  // data[uidx]
  matx::tensor_t<McsValueType, 1> data;

  Mcss() = default;

  Mcss(const Config &cfg, const Associations<cidType, uidType> &associations,
       cudaStream_t stream = 0)
      : data(matx::make_tensor<McsValueType>(
            {static_cast<int>(associations.get_nTotalUsers())}))
  // , uid_idx_map (assoc.cidx_map)  // use Association class later
  {
    (data = -1).run(stream);
  }

  const auto &operator()(index_type uidx) const { return data(uidx); }

  const auto toPython() const {
    auto pb = std::make_unique<matx::detail::MatXPybind>();
    return std::move(pb->TensorViewToNumpy(data));
  }
};

template <typename cidType> class Filters {
public:
  int fs_;
  const Config config_;

  using value_type = FiltersValueType;
  using TensorType = matx::tensor_t<value_type, 7>;

  // filters[cid][uidx, s, k1, k2, k3, k4, fs]: k1: gnb_h, k2: gnb_v, k3: ue_h,
  // k4: ue_v
  std::vector<TensorType> data;
  std::vector<int> cids;
  std::vector<std::vector<int>> uids;

  Filters() = default;

  Filters(const Config &config, const py::dict &filter_data,
          const std::vector<int> &filter_cids,
          const std::vector<std::vector<int>> &filter_uids, const int fs)
      : fs_(fs), config_(config), cids(filter_cids), uids(filter_uids) {
    THROW_IF_FALSE(cids.size() == py::len(filter_data));
    for (auto &[py_key, py_value] : filter_data) {
      data.push_back(import_numpy<TensorType>(
          py::reinterpret_borrow<py::object>(py_value)));
    }
  }

  // constructing CIRs from CFRs from FE
  Filters(
      const Config &config,
      const Channels<ChannelsValueType, cidType, uidType, CfrType::FE> &CFRs,
      const std::vector<int> &reqested_cids, int fs, cudaStream_t stream = 0)
      : fs_(fs), config_(config), cids(reqested_cids) {
    uids.resize(reqested_cids.size());
    data.resize(reqested_cids.size());

    THROW_IF_FALSE(CFRs.get_symbol_num() == 1 ||
                   CFRs.get_symbol_num() == config_.symbols);

    for (std::size_t cidx = 0; cidx < reqested_cids.size(); ++cidx) {

      int cid = reqested_cids[cidx];

      uids[cidx].resize(CFRs.user_idx_map.at(cid).size());
      for (auto &[uid, uidx] : CFRs.user_idx_map.at(cid)) {
        uids[cidx][uidx] = uid;
      }

      // input is FE cfr format.
      auto cid_channel = CFRs(cid); // channels data[cid][uidx, 14, fft_size,
                                    // ue_panel_el, gnb_panel_el]

      auto nues = cid_channel.Size(0);

      // to feed Filters.
      data[cidx].Shallow(matx::make_tensor<value_type, 7>(
          {nues, config_.symbols, config_.gnb_panel_nh, config_.gnb_panel_nv,
           config_.ue_panel_nh, config_.ue_panel_nv, fs},
          matx::MATX_ASYNC_DEVICE_MEMORY, stream));

      auto cid_channel_permute = matx::make_tensor<value_type, 5>(
          {nues, cid_channel.Size(1), cid_channel.Size(4), cid_channel.Size(3),
           cid_channel.Size(2)},
          matx::MATX_ASYNC_DEVICE_MEMORY, stream);

      (cid_channel_permute = cid_channel.Permute({0, 1, 4, 3, 2})).run(stream);

      auto cid_channel_reshape = cid_channel_permute.View(
          {cid_channel_permute.Size(0) * cid_channel_permute.Size(1) *
               cid_channel_permute.Size(2) * cid_channel_permute.Size(3),
           static_cast<matx::index_t>(config_.fft_size)});

      auto cir_slice = matx::slice<7>(
          data[cidx], {0, 0, 0, 0, 0, 0, 0},
          {matx::matxEnd, CFRs.get_symbol_num(), matx::matxEnd, matx::matxEnd,
           matx::matxEnd, matx::matxEnd, matx::matxEnd});
      auto cir_reshape = matx::reshape(
          cir_slice, {cid_channel_reshape.Size(0),
                      static_cast<matx::index_t>(config_.fft_size)});

      THROW_IF_FALSE(cir_reshape.Shape() == cid_channel_reshape.Shape());

      MATX_NVTX_START("debug 2", matx::MATX_NVTX_LOG_USER);
      (cir_reshape =
           matx::ifft(matx::ifftshift1D(cid_channel_reshape), config_.fft_size))
          .run(stream);

      // if 1-symobl CFR, copy the CIRs to all 14 symbols
      if (CFRs.get_symbol_num() == 1) {
        auto cir_1_symbol = matx::slice<6>(
            data[cidx], {0, 0, 0, 0, 0, 0, 0},
            {matx::matxEnd, matx::matxDropDim, matx::matxEnd, matx::matxEnd,
             matx::matxEnd, matx::matxEnd, matx::matxEnd});
        (data[cidx] =
             matx::clone<7>(cir_1_symbol, {matx::matxKeepDim, config_.symbols,
                                           matx::matxKeepDim, matx::matxKeepDim,
                                           matx::matxKeepDim, matx::matxKeepDim,
                                           matx::matxKeepDim}))
            .run(stream);
      }
    }

    // TODO :: remove this?
    cudaStreamSynchronize(stream);
  }

  int get_cid(cidType cidx) const { return cids[cidx]; }

  int get_cidx(cidType cid) const {
    auto it = find(cids.begin(), cids.end(), cid);
    if (it == cids.end())
      return -1; // not found
    else
      return it - cids.begin();
  }

  int get_uid(cidType cidx, int uidx) const { return uids[cidx][uidx]; }

  int get_uidx(cidType cidx, int uid) const {
    auto it = find(uids[cidx].begin(), uids[cidx].end(), uid);
    if (it == uids[cidx].end())
      return -1; // not found
    else
      return it - uids[cidx].begin();
  }

  auto get_filter(cidType cidx) { return data[cidx]; }

  const auto get_filter(cidType cidx) const { return data[cidx]; }

  auto get_filter(cidType cidx, int uidx) {
    return matx::slice<6>(data[cidx], {uidx, 0, 0, 0, 0, 0, 0},
                          {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                           matx::matxEnd, matx::matxEnd, matx::matxEnd,
                           matx::matxEnd});
  }

  auto get_filter_cpu(cidType cidx, int uidx, cudaStream_t stream = 0) {
    auto filter = matx::slice<6>(data[cidx], {uidx, 0, 0, 0, 0, 0, 0},
                                 {matx::matxDropDim, matx::matxEnd,
                                  matx::matxEnd, matx::matxEnd, matx::matxEnd,
                                  matx::matxEnd, matx::matxEnd});
    auto filter_cpu = matx::make_tensor<ChannelsValueType>(
        filter.Shape(), matx::MATX_HOST_MALLOC_MEMORY);
    cudaMemcpyAsync(filter_cpu.Data(), filter.Data(), filter.Bytes(),
                    cudaMemcpyDefault);
    cudaStreamSynchronize(stream);
    return filter_cpu;
  }

  const auto get_filter(cidType cidx, int uidx) const {
    return matx::slice<6>(data[cidx], {uidx, 0, 0, 0, 0, 0, 0},
                          {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                           matx::matxEnd, matx::matxEnd, matx::matxEnd,
                           matx::matxEnd});
  }

  auto get_filter_prepare_permute(cidType cidx, int uidx) {
    return get_filter(cidx, uidx).Permute({1, 2, 3, 4, 0, 5});
  }
};

// class to manage the estimated channel from SRS pipeline
template <typename ChannelsType> class EstimatedChannels final {
private:
  std::map<uint16_t, ChannelsType>
      data; // slot and estimated channels in this slot

  constexpr static int EST_CHAN_LIFETIME_IN_SLOTS = 40;

public:
  EstimatedChannels() {}

  void reset() { data.clear(); }

  void insert_new_channels(const uint16_t slot, ChannelsType channels) {
    auto result = data.emplace(slot, channels);
    if (!result.second) {
      THROW_AERIAL_SIM_EXCEPTION(
          "Est Channle insertion error! Key already exists.");
    }
  }

  auto get_latest_channels(const Config &config,
                           const Associations<cidType, uidType> &associations,
                           const std::vector<uidType> &uids,
                           const cudaStream_t stream) const {

    const auto nUes = uids.size();

    // create tensor for all cids to all users in uids
    typename ChannelsType::UserIndexDictType user_idx_map;
    typename ChannelsType::MatXDictType channel;
    std::unordered_map<cidType, typename ChannelsType::index_type> cidx_map;
    std::set<std::pair<cidType, uidType>> is_srs_ch;

    const auto total_cells = associations.get_nTotalCells();
    for (int cidx = 0; cidx < total_cells; cidx++) {
      const auto cid = associations.get_cid(cidx);
      auto insert_result = channel.emplace(
          cid, matx::make_tensor<ChannelsValueType, 5>(
                   {static_cast<int>(nUes), 1 /*symbol*/, config.subcarriers,
                    config.ue_panel_el(), config.gnb_panel_el()},
                   matx::MATX_ASYNC_DEVICE_MEMORY));
      THROW_IF_FALSE(insert_result.second == true);

      (channel[cid] = 0).run(stream);

      // find the latest channel for each user
      for (int uidx = 0; uidx < nUes; uidx++) {
        auto uid = uids[uidx];

        // Iterate over the map in reverse order using reverse iterators
        for (auto rit = data.rbegin(); rit != data.rend(); ++rit) {
          const auto &[_, chanType] = *rit;
          if (chanType.has_channel(
                  cid,
                  uid)) { // found the channel in the estimated channel pool
            auto uid_channel = chanType.get(cid, uid);
            (matx::slice<4>(channel[cid], {uidx, 0, 0, 0, 0},
                            {matx::matxDropDim, matx::matxEnd, matx::matxEnd,
                             matx::matxEnd, matx::matxEnd}) = uid_channel)
                .run(stream);
            is_srs_ch.emplace(cid, uid);
            break;
          }
          // if not found, remain them as zeros.
        }
      }
      cidx_map.emplace(cid, cidx);
      std::unordered_map<uidType, py::ssize_t> user_idx_map_this_cell;
      for (int uidx = 0; uidx < uids.size(); uidx++) {
        uidType uid = uids[uidx];
        user_idx_map_this_cell.emplace(uid, uidx);
      }
      user_idx_map.emplace(cid, user_idx_map_this_cell);
    }

    cudaStreamSynchronize(stream);

    constexpr bool downsample_dl = true;
    constexpr bool downsample_ul = true;
    auto channels = ChannelsType(config, channel, user_idx_map, downsample_dl,
                                 downsample_ul);
    channels.is_srs_ch = is_srs_ch; // to add to constructor?
    return channels;
  }

  auto &get_channel_by_slot_num(const uint16_t slot) const {
    return data.at(slot);
  }

  // remove estimated channels that are outdated, the lifetime is define by
  // EST_CHAN_LIFETIME_IN_SLOTS.
  void remove_outdated_channels(const uint16_t slot) {
    for (auto it = data.begin(); it != data.end();) {
      if (static_cast<int>(it->first) <=
          static_cast<int>(slot) - EST_CHAN_LIFETIME_IN_SLOTS) {
        it = data.erase(it); // Erase returns the iterator to the next element
      } else {
        ++it; // Move to the next element
      }
    }
  }

  [[nodiscard]] bool has_channels(cidType cid, uidType uid) const {
    for (const auto &[slot, channels] : data) {
      if (channels.has_channel(cid, uid)) {
        return true;
      }
    }
    return false;
  }

  void write_channels_to_mat(const uint16_t slot) const {

    auto channels = data.at(slot);
    for (const auto &[cid, chn] : channels.data) {
      printf("Dumping channels cid: %d \n", cid);

      auto channel_cid = matx::make_tensor<ChannelsValueType>(chn.Shape());
      (channel_cid = chn).run();
      cudaStreamSynchronize(nullptr);
      matx::io::write_mat(channel_cid,
                          "estCh_slot" + std::to_string(slot) + "_cid" +
                              std::to_string(cid) + ".mat",
                          "data");
    }
  }
};

class UeTputInfo {
public:
  static float constexpr TPUT_COEFFICIENT = 0.01;
  float dlAvgTput;
  float ulAvgTput;

  UeTputInfo() : ulAvgTput(1), dlAvgTput(1) {}

  void clear() {
    dlAvgTput = 1;
    ulAvgTput = 1;
  }

  void update_dl_tput(const uint32_t tb_size, const float slot_duration) {
    dlAvgTput = tb_size / slot_duration * TPUT_COEFFICIENT +
                (1 - TPUT_COEFFICIENT) * dlAvgTput;
  }

  void update_ul_tput(const uint32_t tb_size, const float slot_duration) {
    ulAvgTput = tb_size / slot_duration * TPUT_COEFFICIENT +
                (1 - TPUT_COEFFICIENT) * ulAvgTput;
  }
};

template <typename uidType> class UeCumacInfo {
public:
  using UserMapType = std::unordered_map<uidType, std::size_t>;

  std::vector<UeTputInfo> data;
  UserMapType users_map; // uid -> uidx in data

  UeCumacInfo() = default;

  UeCumacInfo(const int nUsers) { data.resize(nUsers); }

  UeCumacInfo(const Associations<cidType, uidType> &associations,
              const int nPrbGrp, const int nUeAnt) {
    // compute uid to uidx mapping
    for (std::size_t uidx = 0; uidx < associations.assoc_.uids.Size(0);
         uidx++) {
      auto uid = associations.assoc_.uids(uidx);
      users_map[uid] = uidx;
    }

    int nUsers = users_map.size();
    data.resize(nUsers);
  }

  inline UeTputInfo get(uidType uid) const {
    // return data.at(users_map.at(uid));
    return data.at(uid);
  }
};

struct cumac_csi_buffer final {
  matx::tensor_t<int8_t, 1> cqiActUe;
  matx::tensor_t<int8_t, 1> riActUe;
  matx::tensor_t<int8_t, 1> pmiActUe;

  void create(uint32_t nActUe, cudaStream_t strm) {
    cqiActUe.Shallow(matx::make_tensor<int8_t, 1>({nActUe}));
    riActUe.Shallow(matx::make_tensor<int8_t, 1>({nActUe}));
    pmiActUe.Shallow(matx::make_tensor<int8_t, 1>({nActUe}));

    reset(strm);
  }

  void reset(cudaStream_t strm) {
    if (cqiActUe.Data()) {
      (cqiActUe = -1).run(strm);
    }
    if (riActUe.Data()) {
      (riActUe = 1).run(strm);
    }
    if (pmiActUe.Data()) {
      (pmiActUe = -1).run(strm);
    }

    cudaStreamSynchronize(strm);
  }
};
} // namespace aerialsim

#undef ASIM_PYIMPORT
