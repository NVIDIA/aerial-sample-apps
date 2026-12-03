// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <filesystem>

#include "asim_build.hpp"
#include "asim_common_utils.hpp"
#include "asim.h"

namespace {
[[nodiscard]] std::filesystem::path get_exe_path() {
#ifdef __linux__
  std::array<char, PATH_MAX> result{};
  const auto count = readlink("/proc/self/exe", result.data(), result.size());
  return std::string(result.data(), (count > 0) ? count : 0);
#else
#error "getting executable path only supported on linux"
#endif
}

template <std::size_t N>
const std::string
find_path_to_file(const std::string &filename,
                  const std::array<std::filesystem::path, N> &file_paths) {

  std::stringstream ss;
  ss << "File " << filename << "does not exist in the paths: ";

  using std::filesystem::path;

  for (const auto &file_path : file_paths) {
    if (std::filesystem::exists(file_path)) {
      return file_path.string();
    }
    ss << file_path.string() << ", ";
  }

  throw std::runtime_error(ss.str() + ".  Please check your installation.");
}

} // namespace

namespace asim {
[[nodiscard]] std::optional<int32_t>
ru_to_du(const std::vector<std::vector<uint16_t>> &du_to_ru_assoc,
         int32_t ru_id) {
  int32_t du = 0;
  for (auto &ru_list : du_to_ru_assoc) {
    if (std::find(ru_list.cbegin(), ru_list.cend(), ru_id) != ru_list.cend()) {
      return du;
    }
    ++du;
  }

  return std::nullopt;
}
} // namespace asim

namespace asim_cuphy {
void h5DatasetToTensorDevice(hdf5hpp::hdf5_file &fInput, const char *dataset,
                             const cuphyDataType_t convertToType,
                             cuphy::tensor_device &td, cuphyTensorPrm_t &tp,
                             cuphyTensorPrm_t *&p, cudaStream_t strm) {
  td = tensor_from_dataset(fInput.open_dataset(dataset), convertToType,
                           cuphy::tensor_flags::align_tight, strm);
  tp.desc = td.desc().handle();
  tp.pAddr = td.addr();
  p = &tp;
}

const std::string path_to_channel_estimation_coefficients(int chEstDuration) {
  const auto exe = get_exe_path();
  if (exe.empty()) {
    throw std::runtime_error("Error getting path of executable");
  }

  const std::string filename = [chEstDuration]() -> std::string {
    switch (chEstDuration) {
    case asim_constants::CHEST_DURATION_1US:
      return "cuPhyChEstCoeffs.h5";
    case asim_constants::CHEST_DURATION_2US:
      return "cuPhyChEstCoeffs_2us.h5";
    default:
      throw std::runtime_error("Error: unsupported filter type " +
                               std::to_string(chEstDuration));
    }
  }();
  using std::filesystem::path;
  const auto dir = std::filesystem::weakly_canonical(exe).parent_path();
  const std::array h5_file_paths{
      path(dir) / path("test_vectors") / filename,
      path(ASIM_ROOT_DIR "/external/cuBB/testVectors") / filename,
      path(ASIM_ROOT_DIR "/src_ran_ctrl/cuphy_params") / filename};
  const std::string file = find_path_to_file(filename, h5_file_paths);
  return file;
}
} // namespace asim_cuphy

