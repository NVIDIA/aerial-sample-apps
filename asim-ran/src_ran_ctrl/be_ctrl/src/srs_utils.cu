// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "srs_utils.hpp"
namespace aerialsim {

auto ASIM_EXPORT
srs_power_scaling(matx::tensor_t<ChannelsValueType, 4> &mRxSignal,
                  const std::vector<cuphyUeSrsPrm_t> &ueSrsPrms,
                  cudaStream_t stream) -> std::unordered_map<int, float> {

  std::unordered_map<int, float> scale_factor_all(ueSrsPrms.size());

  for (const auto &srsPrm : ueSrsPrms) {
    int uid = srsPrm.rnti;
    int cellIdx = srsPrm.cellIdx;
    int symbol = srsPrm.startSym;
    int combOffset = srsPrm.combOffset;
    int combSize = srsPrm.combSize; // stride

    int n_subcarriers = mRxSignal.Size(3) / combSize;
    int n_ant = mRxSignal.Size(1);

    LOG(VERBOSE) << "uid: " << uid << ", symbol: " << symbol
                 << ", combOffset: " << combOffset;

    // extract REs for this UE
    // assumption: full band SRS, orthogonal REs among UEs
    auto REs = matx::slice<3>(
        mRxSignal, {cellIdx, 0 /*ant*/, symbol, combOffset},
        {matx::matxDropDim, matx::matxEnd, symbol + 1, matx::matxEnd},
        {1, 1, 1, combSize} // stride
    );

    THROW_IF_FALSE(REs.Size(0) == n_ant);
    THROW_IF_FALSE(REs.Size(1) == 1); // only one symbol
    THROW_IF_FALSE(REs.Size(2) == n_subcarriers);

    auto target_ave_exp = -7; // target average exponent instructed by cuPHY
    auto scale_factor =
        scale_tensor_to_target_ave_exp(REs, stream, target_ave_exp);

    scale_factor_all[uid] = scale_factor;
  }

  if (asim::is_loglevel_enabled(VERBOSE)) {
    for (auto &pair : scale_factor_all) {
      LOG(VERBOSE) << "uid: " << pair.first << ", scale: " << pair.second;
    }
  }

  return scale_factor_all;
}

void ASIM_EXPORT handle_srs_channel_edge_cases(
    matx::tensor_t<ChannelsValueType, 5> &data,
    const matx::tensor_t<ChannelsValueType, 3> &tSrsChEst2,
    const int ueIdx_within_cell, const int totalSrsScNum, const int srsPrgSize,
    const int subcarriers, cudaStream_t srsRxCudaStream) {

  // extend last prbs when prgSize * nPrbGrps * 12 < subcarriers
  if (totalSrsScNum < subcarriers) {
    auto uid_channel_full_sc =
        matx::slice<3>(data, {ueIdx_within_cell, 0, 0, 0, 0},
                       {matx::matxDropDim, matx::matxDropDim, matx::matxEnd,
                        matx::matxEnd, matx::matxEnd});
    auto est_last_prbg =
        matx::slice<2>(tSrsChEst2, {tSrsChEst2.Size(0) - 1, 0, 0},
                       {matx::matxDropDim, matx::matxEnd, matx::matxEnd});
    (matx::slice<3>(uid_channel_full_sc, {totalSrsScNum, 0, 0},
                    {matx::matxEnd, matx::matxEnd, matx::matxEnd}) =
         matx::clone<3>(est_last_prbg, {subcarriers - totalSrsScNum,
                                        matx::matxKeepDim, matx::matxKeepDim}))
        .run(srsRxCudaStream);
  }

  // overwrite prb 272 with last sc of prb 271 when prgSize = 1
  // as SRS does not estimate last prb (returns zeros)
  // assumption: full band (272 prbs) SRS for each UE
  if (srsPrgSize == 1) {
    auto last_prb =
        matx::slice<3>(data, {ueIdx_within_cell, 0, 272 * 12, 0, 0},
                       {matx::matxDropDim, matx::matxDropDim, matx::matxEnd,
                        matx::matxEnd, matx::matxEnd});
    auto last_sc_prb_271 =
        matx::slice<2>(data, {ueIdx_within_cell, 0, 272 * 12 - 1, 0, 0},
                       {matx::matxDropDim, matx::matxDropDim, matx::matxDropDim,
                        matx::matxEnd, matx::matxEnd});
    (last_prb = matx::clone<3>(last_sc_prb_271,
                               {12, matx::matxKeepDim, matx::matxKeepDim}))
        .run(srsRxCudaStream);
  }
}

} // namespace aerialsim