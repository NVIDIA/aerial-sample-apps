// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>
#include <array>
#include <iostream>
#include <sstream>
#include <string>
#include <complex>
#include <cuda_runtime.h>

const float M_PI_F = static_cast<float>(M_PI);
const int SPEED_OF_LIGHT = 299792458;

namespace aerialsim {
#define ASIM_STRINGIFY(s) #s

#define LOG_AND_GOTO_CLEANUP_IF_FALSE(condition)                               \
  do {                                                                         \
    if (!(condition)) {                                                        \
      LOG(ERROR) << "Assertion '" ASIM_STRINGIFY(condition) "' failed.";       \
      goto cleanup;                                                            \
    }                                                                          \
  } while (false)

#define LOG_AND_GOTO_CLEANUP_IF_STATEMENT_THROWS(statement)                    \
  try {                                                                        \
    statement;                                                                 \
  } catch (const AerialSimException &e) {                                      \
    LOG(ERROR) << "Statement '" ASIM_STRINGIFY(                                \
                      statement) "' threw exception '"                         \
               << e.what() << "'";                                             \
    ret = -1;                                                                  \
    goto cleanup;                                                              \
  }

#define LOG_AND_GOTO_CLEANUP_IF_NONZERO_RETURN(statement)                      \
  do {                                                                         \
    ret = statement;                                                           \
    if (ret != 0) {                                                            \
      LOG(ERROR) << "Statement '" ASIM_STRINGIFY(statement) "' returned "      \
                 << ret;                                                       \
      goto cleanup;                                                            \
    }                                                                          \
  } while (false)

#define ASIM_CUDA_CHECK(A)                                                     \
  do {                                                                         \
    cudaError_t err = A;                                                       \
    if (err != cudaSuccess) {                                                  \
      throw std::runtime_error(cudaGetErrorString(err));                       \
    }                                                                          \
  } while (false)

#define CUDA_CHECK_NOEXCEPT(A)                                                 \
  do {                                                                         \
    cudaError_t err = A;                                                       \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA_CHECK_ERROR!: %s\n", cudaGetErrorString(err));     \
    }                                                                          \
  } while (false)
} // namespace aerialsim
namespace aerialsim {
struct telemetryData final {
  uint32_t batch_id{};
  uint32_t slot_id{};
  std::string link{};
  uint32_t cell_id{};
  uint32_t ue_id{};
  uint32_t startPrb{};
  uint32_t nPrb{};
  uint8_t mcs{};
  uint8_t layers{};
  uint32_t tb_size{}; // in byte
  uint8_t rv{};
  uint32_t outcome{}; // 1: transmission success, 0: fail
  float scs{};
  float preEqSinr{};
  float postEqSinr{};
};

struct csiReport final {
  uint32_t batch_id{};
  uint32_t slot_id{};
  uint32_t cell_id{};
  uint32_t ue_id{};
  uint32_t cqi{};
  uint32_t ri{};
};

struct ranConfigDb final {
  std::string tdd_pattern;
  std::vector<uint32_t> srs_slots;
  std::vector<uint32_t> pusch_slots;
  uint8_t dl_harq_enabled{};
  uint8_t ul_harq_enabled{};
  std::string beamforming_csi;
  std::string mac_csi;
  std::string pusch_channel_est;
  std::string srs_channel_est;
  std::string scheduler_mode;
  bool mu_mimo_enabled{};
  float dl_srs_snr_thr{};
  float ul_srs_snr_thr{};
  float dl_chan_corr_thr{};
  float ul_chan_corr_thr{};
  bool beamforming_enabled{};
  std::string bf_grp_level;
};
} // namespace aerialsim
