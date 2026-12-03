// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ASIM_BE_CTRL_UTILS_H
#define ASIM_BE_CTRL_UTILS_H

#include "matx.h"

constexpr uint8_t TX_TYPE_RE_TX = 0;
constexpr uint8_t TX_TYPE_NEW = 1;
constexpr uint8_t TX_TYPE_INVALID = 2;

constexpr uint8_t TX_STATUS_PASS = 0;
constexpr uint8_t TX_STATUS_FAIL = 1;
constexpr uint8_t TX_STATUS_INVALID = 2;

constexpr uint8_t MAX_HARQ_RE_TX_COUNT = 4;

struct TxData {
  // 0 = re-tx, 1 = new-Tx. Inline with cuphy_api.h cuphyPuschUePrm_t ndi;  1 -
  // new data, 0 - retx // ndi is updated in setupCmnPhase2() after HARQ buffer
  // allocation instead of setupCmnPhase1()
  uint8_t lastTxType;
  uint8_t txType;
  // 0 - CRC decoded correctly, 1 - CRC decoding error. Inline with cumac api.h
  // tbErrLast
  uint8_t lastTxStatus;
  uint8_t txStatus;
  // number of tx counter to check max HARQ re-transmissions
  uint8_t tx_count;
  uint8_t rvIndex;
};

struct HarqData {
  std::array<int16_t, 2> allocSol;
  int16_t mcsSol;
  uint8_t layerSol;
};

namespace aerialsim {
float scale_tensor_to_target_ave_exp(
    matx::tensor_t<cuda::std::complex<float>, 3> &REs, cudaStream_t stream,
    const int target_ave_exp);
} // namespace aerialsim

#ifdef DEBUG_BE_DETAIL
template <typename T>
void printArray(const std::string &description, const T *arr,
                std::size_t size) {
  if (arr == nullptr)
    return;
  std::cout << "\n--------------------------------------\n";
  std::cout << "\t" << description << " : ";
  for (std::size_t i = 0; i < size; ++i) {
    // Cast each element to int before printing
    std::cout << static_cast<int>(arr[i]);
    if (i != size - 1) {
      std::cout << ", ";
    }
  }
  std::cout << "\n--------------------------------------\n";
}
#endif

#endif