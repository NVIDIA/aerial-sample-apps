// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "be_ctrl_utils.hpp"

namespace aerialsim {

/**
 * Scales tensor values to achieve a target average exponent.
 * This helps maintain numerical stability in subsequent computations.
 *
 * @param REs Input/output tensor to be scaled
 * @param stream CUDA stream for execution
 * @param target_ave_exp Target average exponent
 * @return Scaling factor
 */
float scale_tensor_to_target_ave_exp(
    matx::tensor_t<cuda::std::complex<float>, 3> &REs, cudaStream_t stream,
    const int target_ave_exp) {

  // Create operators for fractional and integer parts
  auto tofrac_real =
      matx::make_tensor<float>(REs.Shape(), matx::MATX_ASYNC_DEVICE_MEMORY);
  auto tofrac_imag =
      matx::make_tensor<float>(REs.Shape(), matx::MATX_ASYNC_DEVICE_MEMORY);
  auto toint_real =
      matx::make_tensor<int>(REs.Shape(), matx::MATX_ASYNC_DEVICE_MEMORY);
  auto toint_imag =
      matx::make_tensor<int>(REs.Shape(), matx::MATX_ASYNC_DEVICE_MEMORY);

  // Decompose into fractional and integer parts
  const auto [ofrac_real, oint_real, ofrac_imag, oint_imag] = matx::frexpc(REs);

  // Copy to temporary tensors
  (tofrac_real = ofrac_real, toint_real = oint_real, tofrac_imag = ofrac_imag,
   toint_imag = oint_imag)
      .run(stream);

  // Calculate mean exponent
  auto mean_exp = matx::mean(toint_real + toint_imag) / 2.0;

  // Calculate and apply scaling factor
  auto scale_factor = matx::make_tensor<float>({});
  (scale_factor = matx::pow(2, target_ave_exp - matx::round(mean_exp)))
      .run(stream);
  (REs = REs * scale_factor).run(stream);

  cudaStreamSynchronize(stream);

  return scale_factor();
}

} // namespace aerialsim