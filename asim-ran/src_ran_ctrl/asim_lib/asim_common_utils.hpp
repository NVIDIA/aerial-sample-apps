// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include "aerial_export.hpp"
#include "cuphy.hpp"
#include "cuphy_hdf5.hpp"
#include "logger.hpp"
#include "yaml.hpp"

namespace asim_cuphy {
void h5DatasetToTensorDevice(hdf5hpp::hdf5_file &fInput, const char *dataset,
                             const cuphyDataType_t convertToType,
                             cuphy::tensor_device &td, cuphyTensorPrm_t &tp,
                             cuphyTensorPrm_t *&p, cudaStream_t strm = 0);

/**
 * Find path to channel estimation coefficients file.
 * Throws if unable to find the file in the expected path.
 * @return path to channel estimation coefficients h5 file
 */
[[nodiscard]] ASIM_EXPORT const std::string
path_to_channel_estimation_coefficients(
    int chEstDuration); // default 2 us filter

/**
 * check if a key exists in yaml file. Then assign
 * it to output.
 */
template <typename T>
void assignIfExists(yaml::node &cfg_node, const char *key, T &output) {
  if (cfg_node.has_key(key)) // If the key exists in the YAML node
  {
    output = cfg_node[key].as<T>(); // Assign value with correct type
  } else {
    LOG(DEBUG) << key << " is set with default values";
  }
}
} // namespace asim_cuphy

namespace asim {
template <typename T> class seed_generator {
public:
  explicit seed_generator(T seed)
      : seed_{seed}, gen_(seed_),
        dis_(std::numeric_limits<T>::min(), std::numeric_limits<T>::max()) {}
  explicit seed_generator()
      : gen_(rd_()),
        dis_(std::numeric_limits<T>::min(), std::numeric_limits<T>::max()) {}
  [[nodiscard]] T gen() { return dis_(gen_); }

private:
  std::random_device rd_;
  std::seed_seq seed_;
  std::mt19937 gen_;
  std::uniform_int_distribution<T> dis_;
};


/**
 * Map an RU index to the DU that owns it in the DU-to-RU association.
 * @return the DU index, or nullopt when the RU is in no DU's list
 */
[[nodiscard]] ASIM_EXPORT std::optional<int32_t>
ru_to_du(const std::vector<std::vector<uint16_t>> &du_to_ru_assoc,
         int32_t ru_id);
} // namespace asim
